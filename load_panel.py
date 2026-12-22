"""Interactive surface loading. All FE work runs outside the rendering thread."""

import threading
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

import numpy as np
import vtk
from PySide6 import QtCore as C
from PySide6 import QtWidgets as Q

from desktop_ui import PanelComboBox, PanelDecimal, PanelSlider
from livefea import MovingLoad


def _release_unused(future):
    if not future.cancelled() and future.exception() is None:
        future.result().close()


class Solver(C.QThread):
    ready = C.Signal(str)
    solved = C.Signal(object)
    failed = C.Signal(str)

    def __init__(self, mesh, material, parent):
        super().__init__(parent)
        self.mesh, self.material = mesh, material
        self.cv = threading.Condition()
        self.pending = None
        self.stopping = False

    def submit(self, request):
        with self.cv:
            # Keep just the most recent pointer position, never a trail of old clicks.
            self.pending = request
            self.cv.notify()

    def stop(self):
        with self.cv:
            self.stopping = True
            self.cv.notify()

    def run(self):
        engine = upgrade = None
        attempted = False
        try:
            start = perf_counter()
            engine = MovingLoad(self.mesh, self.material)
            self.ready.emit(
                f"{engine.backend}   ·   준비 {perf_counter() - start:.2f}초"
            )
            while True:
                with self.cv:
                    self.cv.wait_for(lambda: self.stopping or self.pending is not None)
                    if self.stopping:
                        return
                    req, self.pending = self.pending, None
                if upgrade is not None and upgrade.done():
                    if upgrade.exception() is None:
                        direct = upgrade.result()
                        direct.cache, engine.cache = engine.cache, direct.cache
                        direct.last = engine.last
                        engine.close()
                        engine = direct
                        self.ready.emit(engine.backend + "   ·   연속 계산")
                    upgrade = None
                seq, face, radius, force, final = req
                try:
                    started = perf_counter()
                    fields, summary = engine.solve(face, radius, force, final)
                    summary["elapsed_ms"] = 1000 * (perf_counter() - started)
                    self.solved.emit((seq, fields, summary, final, None))
                    # Pay for cuDSS only on repeated moves. PCG remains available
                    # until the new solver has completed its own factorization.
                    if (
                        not attempted
                        and not self.stopping
                        and engine.pcg is not None
                        and len(engine.cache) >= 2
                    ):
                        attempted = True
                        pool = ThreadPoolExecutor(1)
                        upgrade = pool.submit(
                            MovingLoad, self.mesh, self.material, "direct_gpu"
                        )
                        pool.shutdown(wait=False)
                except (ValueError, ArithmeticError, RuntimeError) as exc:
                    self.solved.emit((seq, None, None, final, str(exc)))
        except Exception as exc:
            self.failed.emit(str(exc))
        finally:
            if upgrade is not None:
                upgrade.add_done_callback(_release_unused)
            if engine is not None:
                engine.close()


class LoadPanel(Q.QWidget):
    def __init__(self, host):
        super().__init__()
        self.host = host
        self.worker = None
        self.threads = set()
        self.seq = 0
        self.face = None
        self.dragging = False
        self.final_pending = False
        self.active = False
        self.setObjectName("forcePanel")
        layout = Q.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.button = Q.QPushButton("모델에서 힘 이동")
        self.button.setObjectName("action")
        self.button.setCheckable(True)
        self.button.setEnabled(False)
        self.button.toggled.connect(self.toggle)
        layout.addWidget(self.button)
        self.options = Q.QWidget()
        inner = Q.QVBoxLayout(self.options)
        inner.setContentsMargins(0, 2, 0, 6)
        self.axis = PanelComboBox()
        self.axis.addItems(["원래 방향", "+X", "−X", "+Y", "−Y", "+Z", "−Z"])
        self.mag = PanelDecimal()
        self.mag.setDecimals(4)
        self.mag.setRange(0.0001, 1e6)
        self.mag.setSuffix(" N")
        self.mag.setKeyboardTracking(False)
        self.radius = PanelDecimal()
        self.radius.setDecimals(3)
        self.radius.setRange(0, 1000)
        self.radius.setSuffix(" mm")
        self.radius.setSpecialValueText("면 1개")
        self.radius.setKeyboardTracking(False)
        fields = Q.QFormLayout()
        fields.addRow("힘 방향", self.axis)
        fields.addRow("힘 크기", self.mag)
        fields.addRow("접촉 반경", self.radius)
        inner.addLayout(fields)
        self.dial = PanelSlider(C.Qt.Horizontal)
        self.dial.setRange(1, 300)
        self.dial.setTracking(True)
        inner.addWidget(self.dial)
        self.hint = Q.QLabel()
        self.hint.setWordWrap(True)
        self.hint.setStyleSheet("color:#84e5d1;font-weight:bold;padding:3px")
        inner.addWidget(self.hint)
        self.position = Q.QLabel()
        self.position.setWordWrap(True)
        self.position.setStyleSheet(
            "background:#12293b;color:#d9ebff;border-radius:5px;padding:8px"
        )
        self.mag.setMinimumWidth(138)
        self.radius.setMinimumWidth(138)
        self.axis.setSizeAdjustPolicy(Q.QComboBox.AdjustToMinimumContentsLengthWithIcon)
        inner.addWidget(self.position)
        self.options.hide()
        layout.addWidget(self.options)
        self.dial.valueChanged.connect(self.slide)
        self.dial.sliderReleased.connect(self.request)
        self.mag.valueChanged.connect(self.magnitude)
        self.axis.currentIndexChanged.connect(self.request)
        self.radius.valueChanged.connect(self.request)
        host.vtk.installEventFilter(self)

    def slide(self, n):
        with C.QSignalBlocker(self.mag):
            self.mag.setValue(self.reference * n / 100)
        self.request(final=not self.dial.isSliderDown())

    def magnitude(self):
        with C.QSignalBlocker(self.dial):
            self.dial.setValue(round(100 * self.mag.value() / self.reference))
        self.request()

    def reset(self):
        self.button.setChecked(False)
        self.original = self.picker = self.picked_model = None
        if self.worker:
            self.worker.stop()
            self.worker = None
        self.button.setEnabled(not self.threads)

    def toggle(self, enabled):
        w = self.host
        self.options.setVisible(enabled)
        self.button.setText("원래 하중으로 돌아가기" if enabled else "모델에서 힘 이동")
        self.active = enabled
        self.dragging = False
        self.seq += 1
        self.face = None
        w.mode.setEnabled(
            not enabled and "weak_ratio" in w.raw and "weak_direction" in w.base
        )
        for obj in (w.cut, w.slider, w.jump, w.hotspots):
            obj.setEnabled(not enabled)
        w.tip.setText(
            "표면 드래그로 하중 이동   ·   Shift + 드래그로 이동   ·   우클릭으로 지점 확인"
            if enabled
            else "드래그로 회전   ·   휠로 확대   ·   우클릭으로 지점 확인"
        )
        self.final_pending = True
        if not enabled:
            # Geometry, material and constraints have not changed. A sleeping worker
            # keeps this factorization until the user switches models or exits.
            w.change_case()
            return
        w.cut.setValue(w.cut.maximum())
        force = np.asarray(w.report.get("patch_forces_N", [w.report["force_N"]]), float)
        force = force[np.argmax(np.linalg.norm(force, axis=1))]
        self.reference = np.linalg.norm(force) or 1.0
        self.direction = force / self.reference if force.any() else np.array([0, 0, -1])
        self.original = w.m
        self.original_forces = np.asarray(
            w.report.get("patch_forces_N", [w.report["force_N"]]), float
        )
        self.resetting = True
        self.axis.setCurrentIndex(0)
        self.axis.setItemText(
            0, "원래 방향  " + " ".join(f"{v:.2g}" for v in self.direction)
        )
        self.mag.setValue(self.reference)
        self.dial.setValue(100)
        self.radius.setValue(max(w.raw["size"]) * 2)
        self.radius.setSingleStep(max(w.raw["size"]))
        self.resetting = False
        self.position.setText(
            "지금 크기를 바꾸면 원래 하중 전체에 비례 적용됩니다. 표면을 선택하면 새 하중 하나로 대체합니다."
        )
        if self.worker:
            return
        self.hint.setText("계산 준비 중   ·   지금 표면을 선택할 수 있습니다.")
        worker = self.worker = Solver(w.raw, w.base["material"], self)
        self.threads.add(worker)
        worker.ready.connect(self.ready)
        worker.solved.connect(self.complete)
        worker.failed.connect(self.failure)
        worker.finished.connect(self.cleanup)
        worker.start()

    def cleanup(self):
        worker = self.sender()
        self.threads.discard(worker)
        if not self.threads:
            self.button.setEnabled(True)
        worker.deleteLater()

    def ready(self, backend):
        if self.sender() is self.worker:
            self.hint.setText(backend)

    def failure(self, message):
        if self.sender() is self.worker:
            self.worker = None
            self.button.setChecked(False)
            self.button.setEnabled(not self.threads)
            self.host.status.setText("하중 계산 준비 실패 · " + message)

    def request(self, *_, final=True):
        if not self.active or getattr(self, "resetting", False) or not self.worker:
            return
        if self.face is None:
            if self.axis.currentIndex():
                self.position.setText(
                    "새 방향을 적용할 표면을 선택하세요. 선택 전까지 이전 결과를 표시합니다."
                )
            else:
                self.scale_original()
            return
        self.seq += 1
        self.final_pending = final
        i = self.axis.currentIndex() - 1
        direction = (
            self.direction if i < 0 else np.eye(3)[i // 2] * (-1 if i % 2 else 1)
        )
        self.worker.submit(
            (
                self.seq,
                self.face,
                self.radius.value(),
                direction * self.mag.value(),
                final,
            )
        )

    def scale_original(self):
        # Positive multiples preserve the sign of each interlayer opening.
        w = self.host
        scale = self.mag.value() / self.reference
        loads = self.original_forces * scale
        w.m = dict(self.original)
        for key in ("u", "normal", "shear", "ratio", "vm", "bulk_ratio", "stress"):
            if key in self.original:
                w.m[key] = self.original[key] * scale
        w.report = {
            "patch_forces_N": loads.tolist(),
            "force_N": loads.sum(axis=0).tolist(),
        }
        self.position.setText(
            f"기존 하중 {scale:.4g}배 · 표면을 선택하면 새 위치에 단일 하중을 적용합니다."
        )
        w.info.setText(
            "기존 위치의 하중 XYZ (N)\n"
            + "\n".join("  ".join(f"{v:+.4g}" for v in f) for f in loads)
        )
        w.picktext.setText("모델을 우클릭하면 해당 지점의 응력과 안전율이 표시됩니다.")
        w.hotspots.clear()
        w.draw()

    def complete(self, result):
        seq, fields, summary, final, error = result
        if (
            not self.active
            or self.face is None
            or self.sender() is not self.worker
            or (seq != self.seq and (self.final_pending or final or error))
        ):
            return
        if error:
            self.position.setText(error + " · 직전 결과 유지")
            return
        w = self.host
        w.m = {**w.raw, **fields}
        w.report = summary
        w.spots = [int(fields["ratio"].argmax())] if len(fields["ratio"]) else []
        w.hotspots.clear()
        w.info.setText(
            "단일 하중  ·  " + "  ".join(f"{v:+.3g}" for v in summary["force_N"]) + " N"
        )
        w.picktext.setText("모델을 우클릭하면 해당 지점의 응력과 안전율이 표시됩니다.")
        xyz = "  ".join(f"{v:.2f}" for v in summary["location"])
        label = "반력·잔차 확인" if final else "이동 중"
        self.position.setText(
            f"{label}   ·   {summary['elapsed_ms']:.0f} ms   ·   {summary['area']:.3g} mm²\nXYZ   {xyz} mm"
        )
        w.draw()

    def pick(self, event, final):
        w = self.host
        pos = event.position() * w.vtk.devicePixelRatioF()
        if getattr(self, "picked_model", None) is not w.model_actor:
            self.picked_model = w.model_actor
            self.picker = vtk.vtkCellPicker()
            self.picker.PickFromListOn()
            self.picker.AddPickList(w.model_actor)
            self.picker.SetTolerance(0.0002)
            locator = vtk.vtkStaticCellLocator()
            locator.SetDataSet(w.poly)
            locator.BuildLocator()
            self.picker.AddLocator(locator)
        picker = self.picker
        h = w.vtk.GetRenderWindow().GetSize()[1]
        if (
            not picker.Pick(pos.x(), h - 1 - pos.y(), 0, w.ren)
            or picker.GetCellId() < 0
        ):
            if final and self.face is not None:
                self.request()
            return
        face = picker.GetCellId()
        if face >= len(w.raw["q"]):
            return
        if face != self.face or final:
            self.face = face
            self.request(final=final)

    def eventFilter(self, obj, e):
        if not self.active or not self.host.model_actor:
            return False
        t = e.type()
        if (
            t == C.QEvent.MouseButtonPress
            and e.button() == C.Qt.LeftButton
            and not e.modifiers() & C.Qt.ShiftModifier
        ):
            self.dragging = True
            self.pick(e, False)
            return True
        if self.dragging and t == C.QEvent.MouseMove:
            self.pick(e, False)
            return True
        if (
            self.dragging
            and t == C.QEvent.MouseButtonRelease
            and e.button() == C.Qt.LeftButton
        ):
            self.dragging = False
            self.pick(e, True)
            return True
        return False

    def shutdown(self):
        self.active = False
        self.worker = None
        for worker in list(self.threads):
            worker.stop()
            worker.wait()
