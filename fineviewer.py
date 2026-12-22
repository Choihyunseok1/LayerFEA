"""Offline viewer for LayerFEA full-plate results."""

import sys
from pathlib import Path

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
        self.setMinimumSize(500, 440)
        fmt = G.QSurfaceFormat()
        fmt.setDepthBufferSize(24)
        fmt.setVersion(3, 3)
        fmt.setProfile(G.QSurfaceFormat.CoreProfile)
        self.setFormat(fmt)

    def initializeGL(self):
        self.ctx = moderngl.create_context()
        self.scene = Scene(self.ctx, self.win.path())
        self.scene.set_field(self.win.field.currentIndex())
        self.win.sync()

    def paintGL(self):
        if self.scene:
            fb = self.ctx.detect_framebuffer(self.defaultFramebufferObject())
            self.scene.render(fb, curve=self.win.curve(), cap=self.win.cap())

    def mousePressEvent(self, e):
        self.pos = self.anchor = e.position()

    def mouseReleaseEvent(self, e):
        if (
            e.button() != C.Qt.LeftButton
            or (self.anchor - e.position()).manhattanLength() > 3
        ):
            return
        self.makeCurrent()
        hit = self.scene.inspect(
            e.position().x(), e.position().y(), self.width(), self.height()
        )
        self.doneCurrent()
        if hit is None:
            self.win.sample.setText("압출선을 클릭하면 해당 위치의 값이 나옵니다.")
        else:
            x, y, layer, value = hit
            v = (
                "격자 밖"
                if value < 0
                else display_factor(value)
                if self.scene.field >= 7
                else f"{value:.5g}"
            )
            if self.scene.field == 6:
                v = "압출 경로"
            self.win.sample.setText(
                f"{layer}층    X {x:.2f}   Y {y:.2f} mm    |    {v}"
            )
        self.update()

    def mouseMoveEvent(self, e):
        if not e.buttons() or not self.scene:
            return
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

    def mouseDoubleClickEvent(self, e):
        self.win.fit()


class Window(W.QWidget):
    def __init__(self, source):
        super().__init__()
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
        self.cases = PanelComboBox()
        self.cases.addItems([p.parent.name for p in self.files])
        if Path(source) in self.files:
            self.cases.setCurrentIndex(self.files.index(Path(source)))
        box.addWidget(self.cases)
        self.info = label("")
        self.strip = ResultStrip((4, 7, 9, 5))
        self.strip.selected.connect(self.choose)
        self.strip.hide()
        self.ramp = HeatScale()
        self.ramp.hide()
        row = W.QHBoxLayout()
        row.addWidget(W.QLabel("하중 배율"))
        self.mult = PanelDecimal()
        self.mult.setRange(0.01, 100)
        self.mult.setSingleStep(0.1)
        self.mult.setValue(1.0)
        self.mult.setSuffix(" ×")
        self.mult.setKeyboardTracking(False)
        self.mult.valueChanged.connect(self.sync)
        row.addWidget(self.mult)
        self.dial = PanelSlider(C.Qt.Horizontal)
        self.dial.setRange(1, 300)
        self.dial.setValue(100)
        self.dial.valueChanged.connect(lambda v: self.mult.setValue(v / 100))
        row.addWidget(self.dial, 1)
        box.addLayout(row)
        label(
            "모든 하중의 크기를 비례 조절합니다. 위치는 저장된 정밀 해석 조건을 유지합니다."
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
        self.peak = label("", "peak")
        self.extra = label("")
        self.load = label("")
        self.sample = label("압출선을 클릭하면 해당 위치의 값이 나옵니다.")
        self.sample.setStyleSheet("color:#65ddd1")
        self.home = self.strip.home
        self.hot = self.strip.peak
        self.home.clicked.connect(self.fit)
        self.hot.clicked.connect(self.focus)
        self.slice = label("")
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
        box.addStretch()
        label(
            "왼쪽 드래그 회전   ·   오른쪽 이동   ·   휠 확대\n베드 좌표 기준   ·   회색은 격자 밖의 선 가장자리"
        )
        label(
            "슬라이스의 선폭·높이로 재구성한 형상입니다. 지수 1 이상은 가정한 강도 초과입니다. 실물 파단 여부는 시험으로 확인해야 합니다."
        )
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

    def select(self, *_):
        v = self.view
        v.makeCurrent()
        v.scene.set_case(self.path())
        v.scene.reset()
        v.doneCurrent()
        self.change()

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
        self.info.setText(
            f"{g['source'].get('printer_model', '')}   ·   {s.shape[2]}층   ·   {g['elements']:,} 요소\n격자  %.3f × %.3f × %.2f mm   |   %s 경로"
            % (*s.size, format(g["segments"], ","))
        )
        h = s.report
        scale = s.multiplier = self.mult.value()
        with C.QSignalBlocker(self.dial):
            self.dial.setValue(round(100 * scale))
        vm, motion, index = np.array(h["maxima"][:3]) * scale
        limit = g["material"]["bulk"]
        self.strip.show()
        self.strip.refresh(s.field, vm, limit, index, motion, g.get("bonds", 1) > 0)
        self.load.setText(
            "베드 XYZ 하중 (N)\n"
            + "    ".join(
                "(%+.2f, %+.2f, %+.2f)" % tuple(np.array(f) * scale)
                for f in h["loads_N"]
            )
        )
        self.sample.setText("압출선을 클릭하면 해당 위치의 값이 나옵니다.")
        self.extra.setText(
            f"층간 지수 면적 가중 99백분위   {h['interface_area_p99']:.4g}\n층간 기준 초과 면적   {h['area_above_one_mm2']:.5g} mm²\n최대점 담당 면적   {h['critical_tributary_mm2']:.5g} mm²"
        )
        if scale != 1:
            self.extra.setText(
                f"선형 정적 하중 {scale:g}배   ·   층간 지수 면적 가중 99백분위 {scale * h['interface_area_p99']:.4g}"
            )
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
    win = Window(sys.argv[1])
    win.show()
    sys.exit(app.exec())
