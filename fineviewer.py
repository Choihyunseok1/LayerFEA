"""Full-resolution results and interactive surface loads."""

import os
import sys
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "4")

import moderngl
import numpy as np
from PySide6 import QtCore as C
from PySide6 import QtGui as G
from PySide6 import QtWidgets as W
from PySide6.QtOpenGLWidgets import QOpenGLWidget

from desktop_ui import (
    HeatScale,
    PanelComboBox,
    PanelDecimal,
    PanelSlider,
    PanelSpin,
    ResultStrip,
    add_header,
    create_app,
    force_text,
)
from roadview import Scene, camera
from safety import display_factor


def catalog(path):
    path = Path(path)
    if path.is_file():
        path = path.parent
    if (path.parent / "surface.json").exists():
        path = path.parent
    if (path / "surface.json").exists() and sum(
        1 for _ in path.parent.glob("*/surface.json")
    ) > 1:
        path = path.parent
    return [
        p
        for p in sorted(
            [*path.glob("*/result.json"), *path.glob("*/*/result.json")],
            key=lambda p: p.parent.name,
        )
        if (p.parent / "surface_fields.npy").is_file()
        and (p.parent.parent / "surface.json").is_file()
    ]


class View(QOpenGLWidget):
    def __init__(self, window):
        super().__init__()
        self.win = window
        self.scene = None
        self.setMinimumSize(500, 325)
        self.anchor = None
        self.setCursor(C.Qt.CrossCursor)
        fmt = G.QSurfaceFormat()
        fmt.setDepthBufferSize(24)
        fmt.setVersion(3, 3)
        fmt.setProfile(G.QSurfaceFormat.CoreProfile)
        self.setFormat(fmt)

    def initializeGL(self):
        self.ctx = moderngl.create_context()
        self.scene = Scene(self.ctx, self.win.path())
        self.scene.set_field(self.win.field.currentIndex())
        self.win.initialize_case()

    def paintGL(self):
        if self.scene:
            fb = self.ctx.detect_framebuffer(self.defaultFramebufferObject())
            self.scene.render(fb, curve=self.win.curve(), cap=self.win.cap())

            if self.win.mark is not None:
                self.draw_force()

    def draw_force(self):
        scene = self.scene
        point, layer, direction = self.win.mark
        if not scene.first <= layer <= scene.last:
            return
        r, u, _ = camera(scene.az, scene.el)
        axes = np.array([r, -u])
        pixel = axes @ (point - scene.center) * self.height() / scene.span
        center = C.QPointF(self.width() / 2 + pixel[0], self.height() / 2 + pixel[1])
        v = axes @ direction
        color = G.QColor("#ffc653" if self.win.busy else "#59ffe3")
        painter = G.QPainter(self)
        try:
            painter.setRenderHint(G.QPainter.Antialiasing)
            painter.setBrush(G.QColor("#092037"))
            painter.setPen(G.QPen(color, 3))
            painter.drawEllipse(center, 7.0, 7.0)
            if np.linalg.norm(v) > 0.08:
                v = v / np.linalg.norm(v)
                d = C.QPointF(*v)
                normal = C.QPointF(-v[1], v[0])
                for c, w in [(G.QColor("#091427"), 7), (color, 3)]:
                    painter.setPen(G.QPen(c, w, C.Qt.SolidLine, C.Qt.RoundCap))
                    painter.drawLine(center - 52 * d, center - 11 * d)
                    for a in [-1, 1]:
                        painter.drawLine(
                            center - 11 * d, center - 22 * d + (7 * a) * normal
                        )
            else:
                painter.drawPoint(center)
        finally:
            painter.end()

    def mousePressEvent(self, e):
        self.pos = self.anchor = e.position()
        self.moved = False

    def mouseReleaseEvent(self, e):
        if not self.scene or self.anchor is None:
            return
        dragged = self.moved or (self.anchor - e.position()).manhattanLength() > 4
        self.anchor = None
        if dragged or e.button() not in (C.Qt.LeftButton, C.Qt.RightButton):
            return
        self.pick(e.position().x(), e.position().y(), e.button() == C.Qt.LeftButton)

    def pick(self, x, y, apply):
        self.makeCurrent()
        try:
            hit = self.scene.inspect(x, y, self.width(), self.height(), contact=apply)
        finally:
            self.doneCurrent()
        self.win.sample.show()
        if hit is None:
            self.win.sample.setText("모델 표면을 선택하세요.")
        elif apply:
            self.win.apply_at(*hit)
        else:
            x, y, layer, value = hit
            k = self.scene.field
            if k == 6:
                text = "압출 경로"
            elif value < 0:
                text = "격자 밖"
            elif k >= 7:
                text = "안전율 " + display_factor(value)
            else:
                unit = ["", "", " MPa", " MPa", " MPa", " mm"][k]
                text = f"{value:.4g}{unit}"
            self.win.sample.setText(f"{layer}층   ·   {text}")
            self.win.sample.setToolTip(f"X {x:.2f}  Y {y:.2f} mm")
        self.update()

    def mouseMoveEvent(self, e):
        if not e.buttons() or not self.scene or self.anchor is None:
            return
        if not self.moved and (self.anchor - e.position()).manhattanLength() <= 4:
            return
        self.moved = True
        s = self.scene
        delta = e.position() - self.pos
        self.pos = e.position()
        if e.buttons() & C.Qt.LeftButton:
            s.az -= delta.x() * 0.45
            s.el = np.clip(s.el + delta.y() * 0.4, -89.99, 89.99)
        else:
            r, u, _ = camera(s.az, s.el)
            s.center += (u * delta.y() - r * delta.x()) * s.span / self.height()
        self.update()

    def wheelEvent(self, e):
        s = self.scene
        before = s.span
        s.span = np.clip(
            s.span * 1.19 ** (-e.angleDelta().y() / 120), 0.3, s.radius * 3.0
        )
        r, u, _ = camera(s.az, s.el)
        s.center += (
            (before - s.span)
            * (
                (e.position().x() - self.width() / 2) * r
                + (self.height() / 2 - e.position().y()) * u
            )
            / self.height()
        )
        self.update()


class Window(W.QWidget):
    def __init__(self, source):
        super().__init__()
        self.worker = None
        self.serial = 0
        self.busy = False
        self.mark = self.target = None
        self.reference = None
        self.files = catalog(source)
        if not self.files:
            raise ValueError("No full-resolution results")
        self.setWindowTitle("LayerFEA  ·  G-code 3D")
        self.resize(1320, 850)
        self.setStyleSheet("""
            QWidget{background:#0b1320;color:#e6f2ff;font:10.5pt 'Malgun Gothic'}
            QComboBox,QPushButton,QSpinBox,QDoubleSpinBox{background:#1b3045;border:1px solid #304961;border-radius:5px;padding:6px}
            QPushButton:hover{background:#255375}
            QLabel#header{color:#60e4d6;font:bold 16pt 'Segoe UI'}
            QLabel#peak{color:#ffca74;font:bold 11pt 'Malgun Gothic'}
            QSlider::groove:horizontal{background:#304961;height:6px}
            QSlider::handle:horizontal{background:#5ce4d6;width:15px;margin:-5px 0;border-radius:6px}
        """)
        main = W.QHBoxLayout(self)
        panel = W.QWidget()
        panel.setFixedWidth(344)
        box = W.QVBoxLayout(panel)
        box.setSpacing(10)

        def label(text, name=None):
            t = W.QLabel(text)
            if name:
                t.setObjectName(name)
            t.setWordWrap(True)
            box.addWidget(t)
            return t

        add_header(box, "LayerFEA   /   3D")
        self.notice = label("표면 클릭   ·   하중 적용")
        self.notice.setStyleSheet(
            "font:bold 13pt 'Malgun Gothic';color:#70f5de;padding:8px 0"
        )
        self.sample = label("")
        self.sample.hide()
        self.sample.setStyleSheet("color:#8bdeff")

        self.cases = PanelComboBox()
        self.cases.addItems(
            [p.parent.name.split("·  최소")[0].strip() for p in self.files]
        )
        if Path(source) in self.files:
            self.cases.setCurrentIndex(self.files.index(Path(source)))
        box.addWidget(self.cases)
        self.info = label("")
        self.info.setStyleSheet("color:#97afc7")
        self.strip = ResultStrip((4, 7, 9, 5))
        self.strip.selected.connect(self.choose)
        self.strip.hide()
        self.ramp = HeatScale()
        self.ramp.hide()
        form = W.QFormLayout()
        self.mult = PanelDecimal()
        self.mult.setRange(0.0001, 1e6)
        self.mult.setDecimals(4)
        self.mult.setSingleStep(0.1)
        self.mult.setSuffix(" N")
        self.mult.setKeyboardTracking(False)
        self.mult.valueChanged.connect(self.sync)
        form.addRow("힘", self.mult)
        self.axis = PanelComboBox()
        self.axis.addItems(
            ["기존 방향", "↓ 누르기   −Z", "↑ 당기기   +Z", "+X", "−X", "+Y", "−Y"]
        )
        self.axis.currentIndexChanged.connect(self.reapply)
        form.addRow("방향", self.axis)
        self.radius = PanelDecimal()
        self.radius.setRange(0, 10)
        self.radius.setSingleStep(0.1)
        self.radius.setSuffix(" mm")
        self.radius.setSpecialValueText("면 1개")
        self.radius.setKeyboardTracking(False)
        self.radius.valueChanged.connect(self.reapply)
        form.addRow("접촉 반경", self.radius)
        box.addLayout(form)
        self.dial = PanelSlider(C.Qt.Horizontal)
        self.dial.setRange(1, 300)
        self.dial.valueChanged.connect(
            lambda v: self.mult.setValue(self.nominal * v / 100)
        )
        box.addWidget(self.dial)
        self.load = label("")
        self.load.setStyleSheet("color:#b9d2e9")
        self.undo = W.QPushButton("원래 하중 복원")
        self.undo.clicked.connect(self.restore)
        box.addWidget(self.undo)
        label("결과").setStyleSheet(
            "font:bold 11pt 'Malgun Gothic';color:#70f5de;padding-top:6px"
        )
        self.field = PanelComboBox()
        self.field.addItems(
            [
                "층간 · 재료 통합 지수",
                "층간 파손 지수",
                "층간 인장 응력  ·  MPa",
                "층간 전단 응력  ·  MPa",
                "von Mises 응력  ·  MPa",
                "최대 변위  ·  mm",
                "압출 경로만 보기",
                "안전율  ·  재료",
                "안전율  ·  재료와 층간 중 최솟값",
                "안전율  ·  층간",
            ]
        )
        self.field.setCurrentIndex(4)
        box.addWidget(self.field)
        self.scale = PanelComboBox()
        self.scale.addItems(
            [
                "저응력 확대  ·  로그 색상",
                "선형  ·  부품 최대값",
                "선형  ·  지수 기준 1.0",
            ]
        )
        box.addWidget(self.scale)
        self.home = self.strip.home
        self.hot = self.strip.peak
        self.home.clicked.connect(self.fit)
        self.hot.clicked.connect(self.focus)
        self.more = W.QPushButton("＋  단면 · 상세")
        self.more.setCheckable(True)
        box.addWidget(self.more)
        self.details = W.QWidget()
        self.details.hide()
        box.addWidget(self.details)
        main_box = box
        box = W.QVBoxLayout(self.details)
        box.setContentsMargins(0, 4, 0, 0)
        self.more.toggled.connect(self.details.setVisible)
        self.more.toggled.connect(
            lambda on: self.more.setText(("−" if on else "＋") + "  단면 · 상세")
        )
        self.slice = label("")
        self.peak = label("", "peak")
        self.controls = []
        for i, name in enumerate(("시작층", "끝 층")):
            row = W.QHBoxLayout()
            row.addWidget(W.QLabel(name))
            bar = PanelSlider(C.Qt.Horizontal)
            spin = PanelSpin()
            bar.valueChanged.connect(spin.setValue)
            spin.valueChanged.connect(bar.setValue)
            spin.valueChanged.connect(lambda v, k=i: self.cut(k, v))
            row.addWidget(bar, 1)
            row.addWidget(spin)
            box.addLayout(row)
            self.controls.append((bar, spin))
        self.single = W.QPushButton("현재 끝 층 한 장만")
        self.single.clicked.connect(lambda: self.cut(0, self.view.scene.last))
        box.addWidget(self.single)
        self.extra = label("")
        main_box.addStretch()
        wrap = W.QScrollArea()
        wrap.setWidgetResizable(True)
        wrap.setWidget(panel)
        wrap.setFixedWidth(373)
        wrap.setFrameShape(W.QFrame.NoFrame)
        main.addWidget(wrap)
        self.view = View(self)
        stage = W.QVBoxLayout()
        stage.addWidget(self.strip)
        stage.addWidget(self.view, 1)
        stage.addWidget(self.ramp)
        note = W.QLabel(
            "클릭   하중 적용      /      드래그   회전      /      우클릭   수치 확인      /      휠   확대"
        )
        note.setStyleSheet("color:#c0d5ec;padding:3px")
        note.setAlignment(C.Qt.AlignCenter)
        stage.addWidget(note)
        main.addLayout(stage, 1)
        self.cases.activated.connect(self.select)
        self.field.activated.connect(self.change)
        self.scale.activated.connect(self.sync)

    def path(self):
        return self.files[self.cases.currentIndex()]

    def cap(self):
        s = self.view.scene
        return (
            1.0
            if self.scale.currentIndex() == 2 and s.field <= 1
            else s.cap * s.multiplier
        )

    def curve(self):
        return 100.0 if self.scale.currentIndex() == 0 else 0.0

    def initialize_case(self):
        s = self.view.scene
        vectors = np.asarray(s.report["loads_N"], float)
        original = vectors[np.linalg.norm(vectors, axis=1).argmax()]
        self.reference = self.nominal = float(np.linalg.norm(original)) or 1.0
        self.direction = (
            original / self.reference if original.any() else np.array([0.0, 0.0, -1.0])
        )
        self.busy = False
        self.mark = self.target = None
        for ctl, val in ((self.mult, self.nominal), (self.radius, 2 * max(s.size))):
            with C.QSignalBlocker(ctl):
                ctl.setValue(val)
        with C.QSignalBlocker(self.axis):
            self.axis.setCurrentIndex(0)
        self.sample.hide()
        self.notice.setText("표면 클릭   ·   하중 적용")
        self.mult.setToolTip("여러 하중은 가장 큰 힘을 기준으로 비례 조절합니다.")
        self.sync()

    def restore(self, *_):
        self.select(reset=False)

    def select(self, *_, reset=True):
        if self.worker:
            self.serial = self.worker.submit()
        self.install_result(None, reset)
        self.initialize_case()

    def install_result(self, result, reset=False):
        v = self.view
        v.makeCurrent()
        try:
            limits = v.scene.first, v.scene.last
            v.scene.set_case(
                self.path(), computed=result, field=self.field.currentIndex()
            )
            if reset:
                v.scene.reset()
            else:
                v.scene.first, v.scene.last = limits
        finally:
            v.doneCurrent()

    def reapply(self, *_):
        if self.target is not None:
            self.apply_at(*self.target)
        else:
            self.notice.setText("힘을 줄 표면을 클릭하세요")

    def apply_at(self, xyz, layer):
        from fine_worker import FullWorker

        if self.field.currentIndex() == 6:
            self.choose(4)
        if self.worker is None:
            self.worker = FullWorker(self)
            self.worker.status.connect(self.progress)
            self.worker.result.connect(self.completed)
            self.worker.failure.connect(self.failed)
            self.worker.start()
        i = self.axis.currentIndex()
        direction = (
            self.direction,
            [0, 0, -1],
            [0, 0, 1],
            [1, 0, 0],
            [-1, 0, 0],
            [0, 1, 0],
            [0, -1, 0],
        )[i]
        self.target = (np.asarray(xyz), layer)
        self.mark = (*self.target, np.array(direction))
        self.busy = True
        self.serial = self.worker.submit(
            (self.path().parent.parent, *self.target, self.radius.value(), direction)
        )
        self.sample.show()
        self.sample.setText(f"{layer}층   ·   선택됨")
        self.sample.setToolTip("XYZ   " + "   ".join(f"{v:.2f}" for v in xyz) + " mm")
        self.progress(self.serial, "하중 적용 중")
        self.sync()

    def progress(self, serial, text):
        if serial == self.serial:
            self.notice.setText(text)

    def completed(self, serial, result):
        if serial != self.serial:
            return
        try:
            self.install_result(result)
        except (OSError, ValueError, RuntimeError) as exc:
            self.failed(serial, str(exc))
            return
        self.reference = 1.0
        self.busy = False
        report = result[1]
        self.mark = (np.asarray(report["contact_mm"]), self.target[1], self.mark[2])
        self.sample.setText(
            f"{self.target[1]}층   ·   {report['area_mm2']:.3g} mm²   ·   {report['side']}면"
        )
        self.sample.setToolTip(
            "XYZ   " + "   ".join(f"{v:.2f}" for v in self.mark[0]) + " mm"
        )
        self.notice.setText(
            "하중 적용 완료" if not report["rebuilt"] else "완료  ·  저장 경로로 재계산"
        )
        self.sync()
        return True

    def failed(self, serial, text):
        if serial != self.serial:
            return
        self.busy = False
        self.mark = self.target = None
        with C.QSignalBlocker(self.mult):
            self.mult.setValue(self.view.scene.multiplier * self.reference)
        self.notice.setText("적용 실패  ·  이전 결과 유지")
        self.sample.show()
        self.sample.setToolTip(text)
        self.sample.setText(text[:72])
        self.sync()

    def choose(self, i):
        if i != self.field.currentIndex():
            self.field.setCurrentIndex(i)
            self.change()

    def change(self, *_):
        v = self.view
        v.makeCurrent()
        v.scene.set_field(self.field.currentIndex())
        v.doneCurrent()
        self.sync()

    def fit(self):
        self.view.scene.reset()
        self.sync()

    def focus(self):
        self.view.scene.zoom_peak()
        self.sync()

    def cut(self, k, v):
        s = self.view.scene
        if not s:
            return
        if k == 0:
            s.first = v
            s.last = max(s.last, v)
        else:
            s.last = v
            s.first = min(s.first, v)
        self.sync()

    def sync(self, *_):
        s = self.view.scene
        if not s:
            return
        g = s.g
        self.info.setText(f"{s.shape[2]}층   ·   {g['elements']:,} 요소")
        self.info.setToolTip(
            f"{g['source'].get('printer_model', '')}   ·   {g['segments']:,} 경로"
        )
        h = s.report
        if self.reference is None:
            self.initialize_case()
            return
        if not self.busy:
            s.multiplier = self.mult.value() / self.reference
        scale = s.multiplier
        with C.QSignalBlocker(self.dial):
            self.dial.setValue(round(100 * self.mult.value() / self.nominal))
        vm, motion, index = np.array(h["maxima"][:3]) * scale
        limit = g["material"]["bulk"]
        self.strip.show()
        self.strip.refresh(
            s.field, vm, limit, index, motion, g.get("bonds", 1) > 0,
            provisional=h.get("approximate", False),
        )
        label, hint = force_text(np.array(h["loads_N"]) * scale)
        if self.busy:
            label, hint = force_text([self.mark[2] * self.mult.value()])
            self.strip.summary.setText("새 하중 계산 중   ·   이전 결과")
        self.load.setText(label)
        self.load.setToolTip(hint)
        self.extra.setText(
            f"층간 지수 면적 가중 99백분위   {h['interface_area_p99']:.4g}\n층간 기준 초과 면적   {h['area_above_one_mm2']:.5g} mm²\n최대점 담당 면적   {h['critical_tributary_mm2']:.5g} mm²"
        )
        if scale != 1:
            self.extra.setText(
                f"선형 정적 하중 {scale:g}배   ·   층간 지수 면적 가중 99백분위 {scale * h['interface_area_p99']:.4g}"
            )
        self.sync_display(s, scale)

    def sync_display(self, s, scale):
        tint = s.field != 6
        self.ramp.setVisible(tint)
        self.hot.setEnabled(tint)
        self.scale.setEnabled(tint and s.field < 7)
        self.peak.setText(
            ("최대 %.5g    |    XYZ  %.2f, %.2f, %.2f mm" % (s.cap * scale, *s.peak))
            if tint
            else "압출 경로 원형 확인"
        )
        ticks = np.linspace(0.0, 1.0, 5)
        if self.curve():
            ticks = np.expm1(ticks * np.log1p(self.curve())) / self.curve()
        self.hot.setText("최소점 확대" if s.field >= 7 else "최대점 확대")
        if s.field >= 7:
            stops = [
                (0, (0.98, 0.17, 0.18)),
                (0.2, (0.984, 0.297, 0.176)),
                (1 / 3, (1, 0.76, 0.16)),
                (2 / 3, (0.14, 0.86, 0.69)),
                (1, (0.11, 0.37, 0.87)),
            ]
            self.ramp.set_scale(
                self.field.currentText() + "    /    1 미만은 기준 초과",
                stops,
                ["0", "1", "2", "3+"],
            )
            minimum = display_factor(1 / (s.cap * scale) if s.cap else None)
            self.peak.setText(
                f"최소 안전율   {minimum}\nXYZ   "
                + ", ".join(f"{x:.2f}" for x in s.peak)
                + " mm"
            )
        else:
            stops = list(
                zip(
                    np.linspace(0, 1, 6),
                    [
                        (0.09, 0.22, 0.52),
                        (0.055, 0.46, 0.79),
                        (0.045, 0.78, 0.75),
                        (0.83, 0.91, 0.32),
                        (1.0, 0.57, 0.11),
                        (0.97, 0.11, 0.16),
                    ],
                )
            )
            self.ramp.set_scale(
                self.field.currentText() + ("    /    로그" if self.curve() else ""),
                stops,
                [f"{v:.3g}" for v in ticks * self.cap()],
            )
        self.slice.setText(
            "%d – %d층     Z  %.2f – %.2f mm"
            % (s.first, s.last, (s.first - 1) * s.size[2], s.last * s.size[2])
        )
        for pair, val in zip(self.controls, [s.first, s.last]):
            for ctl in pair:
                with C.QSignalBlocker(ctl):
                    ctl.setRange(1, int(s.shape[2]))
                    ctl.setValue(int(val))
        self.view.update()

    def closeEvent(self, event):
        if self.worker:
            self.serial = self.worker.submit()
            self.worker.shutdown()
        if self.view.scene:
            self.view.makeCurrent()
            self.view.scene.close()
            self.view.scene = None
            self.view.doneCurrent()
        super().closeEvent(event)


if __name__ == "__main__":
    app = create_app()
    if len(sys.argv) < 2:
        sys.exit("Specify a result folder or result.json")
    from realtime_viewer import Window as LiveWindow
    win = LiveWindow(sys.argv[1])
    win.show()
    sys.exit(app.exec())
