"""Latest-event CUDA preview during a drag. Exact LayerFEA jobs remain separate."""

import json
import sys
import threading
import time
from pathlib import Path

from dragviewer import AXES, C, DragView, DragWindow, W, create_app, force_text, np
from live_preview import Preview
from live_surface import LiveScene, gl
from overview import envelope

PREVIEW_STEPS = 3 * 24


class PreviewThread(C.QThread):
    ready = C.Signal(str)
    problem = C.Signal(int, str)
    available = C.Signal()

    def __init__(self, geo, parent):
        super().__init__(parent)
        self.geo = geo
        self.cv = threading.Condition()
        self.job = self.frame = None
        self.ticket = 0
        self.active = False
        self.init_error = None

    def request(self, hit=None, radius=0, trial=None, field=0):
        with self.cv:
            if hit is None:
                self.ticket += 1
                self.frame = self.job = None
            else:
                self.job = (self.ticket, hit, radius, trial, field)
            self.cv.notify()

    def take(self):
        with self.cv:
            result, self.frame = self.frame, None
            return result

    def stop(self):
        self.requestInterruption()
        self.request()
        self.wait()

    def run(self):
        loader = None
        try:
            engine = Preview(self.geo)
            warm = np.zeros(engine.sys.n, dtype="f")
            engine.sys.cycle(0, engine.cp.asarray(warm))
            del warm
            engine.cp.cuda.get_current_stream().synchronize()
            self.active = True
            self.ready.emit("CUDA 준비 완료")

            def load():
                try:
                    # Warm contact lookups separately. The viewer can already use PCG.
                    for i in range(1, engine.g["shape"][2] + 1):
                        if self.isInterruptionRequested():
                            return
                        (engine.src / f"{i:04}.npz").read_bytes()
                    with engine.cp.cuda.Stream(non_blocking=True):
                        engine.preload(self.isInterruptionRequested)
                    if engine.saved is not None:
                        self.ready.emit(
                            f"CUDA 준비 완료  ·  {len(engine.saved)}개 응답 사용"
                        )
                except Exception as ex:  # noqa: BLE001 - optional basis preload; retain PCG
                    self.ready.emit("CUDA 반복 해석 사용")
                    print("Basis fallback", repr(ex), flush=True)

            loader = threading.Thread(target=load, daemon=True)
            loader.start()
            last = -1
            trial = None
            frame_time = 0.0
            refine_time = 0.0
            while not self.isInterruptionRequested():
                with self.cv:
                    refine = (
                        last == self.ticket
                        and trial is not None
                        and engine.steps < PREVIEW_STEPS
                    )
                    if self.job is None and not refine:
                        self.cv.wait_for(
                            lambda: (
                                self.job is not None or self.isInterruptionRequested()
                            )
                        )
                    if self.isInterruptionRequested():
                        break
                    job, self.job = self.job, None
                serial = last
                try:
                    if job:
                        serial, hit, radius, trial, field = job
                        if serial != last:
                            engine.start(*hit, radius)
                            last = serial
                            if not engine.approx and engine.steps < 3:
                                for i in range(3):
                                    engine.correct(i)
                            refine_time = time.monotonic()
                        if trial is None:
                            continue
                        if (
                            engine.steps < PREVIEW_STEPS
                            and time.monotonic() - refine_time > 0.065
                        ):
                            engine.correct(engine.steps % 3)
                            refine_time = time.monotonic()
                    elif refine:
                        engine.correct(engine.steps % 3)
                        refine_time = time.monotonic()
                        if engine.steps % 3 or (
                            engine.steps < PREVIEW_STEPS
                            and time.monotonic() - frame_time < 0.08
                        ):
                            continue
                    else:
                        continue
                    with self.cv:
                        if last != self.ticket:
                            continue
                        if self.job is not None:
                            _, _, _, trial, field = self.job
                            self.job = None
                        if trial is None:
                            continue
                    direction, mag = trial
                    mx, texture = engine.frame(direction, field)
                    frame_time = time.monotonic()
                    with self.cv:
                        if last != self.ticket:
                            continue
                        notify = self.frame is None
                        self.frame = (
                            last,
                            direction,
                            mag,
                            field,
                            mx,
                            texture,
                            engine.steps,
                        )
                    if notify:
                        self.available.emit()
                except Exception as ex:  # noqa: BLE001 - surface failures must not kill the GPU worker
                    trial = None
                    self.problem.emit(serial, str(ex))
        except Exception as ex:  # noqa: BLE001 - report GPU initialization failure to the window
            self.init_error = str(ex) or type(ex).__name__
            self.problem.emit(-1, self.init_error)
        finally:
            self.active = False
            self.requestInterruption()
            if loader:
                loader.join()


class LiveView(DragView):
    def initializeGL(self):
        self.ctx = gl.create_context()
        self.scene = LiveScene(self.ctx, self.win.path())
        self.scene.set_field(self.win.field.currentIndex())
        self.win.initialize_case()

    def preview(self, pos):
        if not self.win.previewing:
            self.start_force = self.win.mult.value()
            self.win.begin_drag()
        super().preview(pos)
        self.scene.cached = True
        with C.QSignalBlocker(self.win.mult):
            self.win.mult.setValue(
                self.trial[1] if self.trial is not None else self.start_force
            )
        if self.trial is not None:
            self.win.notice.setText(f"실시간 근사   ·   {self.trial[1]:.3f} N")
        self.win.preview.request(
            self.contact,
            self.win.radius.value(),
            self.trial,
            self.win.field.currentIndex(),
        )

    def cancel(self):
        with C.QSignalBlocker(self.win.mult):
            self.win.mult.setValue(self.start_force)
        self.win.previewing = False
        self.win.preview.request()
        self.scene.cached = False
        super().cancel()
        if self.win.target is not None:
            self.win.apply_at(*self.win.target)
        else:
            self.win.restore()

    def mouseReleaseEvent(self, e):
        # DragView commits a click or a drag through exactly one call to apply_at.
        # Keep the latest texture after release, including a still-pending first frame.
        super().mouseReleaseEvent(e)


class Window(DragWindow):
    def __init__(self, source, overview=None):
        super().__init__(source, overview)
        self.live = None
        self.previewing = False
        self.choices = []
        self.groups = {}
        self.files = list(self.files)
        source = Path(source)
        roots = {path.parent.parent for path in self.files}
        selected = next(
            (root for root in roots if root == source or root in source.parents),
            self.files[0].parent.parent,
        )
        if overview is not None:
            selected = overview[0]
            overview[1].setdefault(
                "label",
                "저장된 하중 조건 %d개"
                % sum(path.parent.parent == selected for path in self.files),
            )
            self.groups[selected] = overview
        files, labels = [], []
        for root in sorted(roots, key=lambda r: r != selected):
            group = [path for path in self.files if path.parent.parent == root]
            prefix = (root.name + "  ·  ") if len(roots) > 1 else ""
            quick = (
                len(group) == 1
                and group[0].parent.name == "overview"
                and (
                    json.loads(group[0].read_text(encoding="utf8")).get("mode")
                    == "approximate"
                )
            )
            if len(group) > 1 or quick or root in self.groups:
                files.append(group[0])
                labels.append(prefix + "취약부 전체")
                self.choices.append(group)
            if not quick:
                for path in group:
                    files.append(path)
                    labels.append(prefix + path.parent.name.split("·  최소")[0].strip())
                    self.choices.append(None)
        self.files = files
        self.cases.clear()
        self.cases.addItems(labels)
        self.cases.setCurrentIndex(0)
        self.cases.setEnabled(len(files) > 1)
        self.field.setCurrentIndex(8)
        self._set_overview()
        old = self.view
        self.view = LiveView(self)
        self.layout().replaceWidget(old, self.view)
        old.hide()
        old.deleteLater()
        self.precision = W.QCheckBox("정밀 모드  ·  반력 검증")
        self.precision.setToolTip(
            "기본은 실시간 근사입니다. 켜면 선택한 지점의 하중을 정밀 계산합니다."
        )
        panel = self.notice.parentWidget().layout()
        panel.insertWidget(panel.indexOf(self.notice), self.precision)
        self.precision.toggled.connect(self.switch_mode)
        self.setWindowTitle("LayerFEA  ·  실시간 하중")
        self.help_text = "실시간 근사   ·   GPU 준비 중"
        self._start_preview()

    def _set_overview(self):
        group = self.choices[self.cases.currentIndex()]
        root = self.path().parent.parent
        if group and root not in self.groups:
            self.groups[root] = envelope(group)
        self.overview = self.groups.get(root) if group else None
        self.combined = self.overview is not None
        self.undo.setText("취약부 전체로 복원" if self.combined else "원래 하중 복원")

    def _start_preview(self):
        self.preview = PreviewThread(self.path().parent.parent, self)
        self.preview.available.connect(self.show_frame)
        self.preview.problem.connect(self.on_error)
        self.preview.ready.connect(self.on_ready)
        self.preview.start()

    def on_ready(self, message):
        if self.sender() is not self.preview:
            return
        self.help_text = "실시간 근사   ·   클릭 또는 드래그"
        if (
            not self.busy
            and self.view.contact is None
            and self.target is None
            and not self.precision.isChecked()
        ):
            self.notice.setText(self.help_text)

    def on_error(self, serial, message):
        if self.sender() is not self.preview or serial not in (-1, self.preview.ticket):
            return
        if not self.precision.isChecked():
            self.notice.setText("근사 계산 불가   ·   이전 결과")
            self.sample.setText(message[:110])
            self.sample.show()

    def invalidate(self):
        self.preview.request()
        if self.worker:
            self.serial = self.worker.submit()
        self.busy = False
        self.committed = None

    def begin_drag(self):
        self.invalidate()
        self.previewing = True
        if self.field.currentIndex() == 6:
            self.field.setCurrentIndex(8)

    def switch_mode(self, exact):
        self.invalidate()
        self.previewing = False
        if self.target is not None:
            self.apply_at(*self.target)
        else:
            self.notice.setText(
                "정밀 모드   ·   힘점을 선택하세요" if exact else self.help_text
            )

    def queue_frame(self):
        if self.mark is None:
            return
        if self.preview.init_error:
            self.notice.setText("근사 계산 불가   ·   이전 결과")
            self.sample.setText(self.preview.init_error[:110])
            self.sample.show()
            return
        self.preview.request()
        self.preview.request(
            self.target,
            self.radius.value(),
            (self.mark[2], self.mult.value()),
            self.field.currentIndex(),
        )

    def apply_at(self, xyz, layer):
        self.previewing = False
        self.view.scene.cached = False
        if self.field.currentIndex() == 6:
            self.field.setCurrentIndex(8)
        self.preview.request()
        if self.precision.isChecked():
            super().apply_at(xyz, layer)
            return
        self.committed = None
        self.target = (np.asarray(xyz, float), layer)
        self.mark = (
            *self.target,
            np.array(AXES[self.axis.currentIndex()] or self.direction, float),
        )
        self.sample.setText(f"{layer}층   ·   선택됨")
        self.sample.setToolTip("XYZ   " + "   ".join(f"{v:.2f}" for v in xyz) + " mm")
        self.sample.show()
        self.load.setText(force_text([self.mark[2] * self.mult.value()])[0])
        self.notice.setText(
            "실시간 근사   ·   계산 중" if self.preview.active else "GPU 준비 중"
        )
        self.queue_frame()
        self.view.update()

    def show_frame(self):
        if self.sender() not in (None, self.preview):
            return
        frame = self.preview.take()
        if frame is None:
            return
        serial, direction, mag, field, mx, texture, steps = frame
        s = self.view.scene
        if not s or serial != self.preview.ticket or field != self.field.currentIndex():
            return
        if not self.previewing:
            if (
                self.precision.isChecked()
                or self.mark is None
                or not np.allclose(direction, self.mark[2])
            ):
                return
            mag = self.mult.value()
        elif self.view.trial is None:
            return
        self.view.makeCurrent()
        try:
            s.tex.write(texture)
            s.field = field
        finally:
            self.view.doneCurrent()
        self.live = (mx, direction)
        self.refining = steps < PREVIEW_STEPS
        self.live_stats(mag)
        if not self.previewing:
            self.notice.setText(
                "실시간 근사   ·   계산 중"
                if self.refining
                else "실시간 근사   ·   하중 유지"
            )
        self.view.update()

    def live_stats(self, mag):
        s = self.view.scene
        mx, direction = self.live
        s.multiplier = mag
        vm, motion, bond = mx[:3] * mag
        bulk = s.g["material"]["bulk"]
        idx = (None, 2, 3, 4, 0, 1, None, None, None, 2)[s.field]
        s.cap = float(
            mx[idx]
            if idx is not None
            else (mx[0] / bulk if s.field == 7 else max(mx[0] / bulk, mx[2]))
        )
        self.strip.refresh(
            s.field, vm, bulk, bond, motion, s.g.get("bonds", 1) > 0, provisional=True
        )
        if self.busy:
            self.strip.summary.setText("정밀 계산 중   ·   이전 근사 결과")
        elif self.refining:
            self.strip.summary.setText("근사 계산 중   ·   잠정값")
        label, hint = force_text([direction * mag])
        self.load.setText(label)
        self.load.setToolTip(hint)
        self.sync_dial()
        self.sync_display(s, mag)
        self.peak.setText("실시간 근사  ·  반력 미검증")
        self.extra.setText("정밀 모드를 켜면 선택한 위치의 반력과 잔차를 확인합니다.")
        self.hot.setEnabled(False)

    def sync(self, *args):
        if self.live is not None:
            self.live_stats(self.mult.value())
            return
        super().sync(*args)

    def change(self, *a):
        if (
            self.live is not None
            and not self.precision.isChecked()
            and self.mark is not None
        ):
            self.queue_frame()
        elif self.live is not None and self.busy:
            self.notice.setText("정밀 계산 후 표시 항목을 바꿉니다.")
        else:
            super().change(*a)
            if self.mark is not None and not self.precision.isChecked():
                self.queue_frame()

    def completed(self, serial, result):
        if serial != self.serial or not self.precision.isChecked() or not self.busy:
            return
        self.preview.request()
        self.live = None
        if super().completed(serial, result):
            self.notice.setText("정밀 해석   ·   반력 검증 완료")

    def failed(self, serial, text):
        if serial != self.serial or not self.precision.isChecked():
            return
        self.busy = False
        self.committed = None
        self.notice.setText("정밀 계산 실패   ·   이전 분포 유지")
        self.sample.setText(text[:95])
        self.sample.show()

    def select(self, *_, reset=True):
        self.invalidate()
        self.live = None
        self.previewing = False
        self._set_overview()
        if self.preview.geo != self.path().parent.parent:
            self.preview.stop()
            self.preview.deleteLater()
            self._start_preview()
        super().select(reset=reset)

    def restore(self, *args):
        self.invalidate()
        self.live = None
        self.previewing = False
        self.field.setCurrentIndex(8)
        super().restore(*args)

    def closeEvent(self, e):
        self.preview.stop()
        super().closeEvent(e)


if __name__ == "__main__":
    app = create_app()
    win = Window(Path(sys.argv[1]))
    win.show()
    sys.exit(app.exec())
