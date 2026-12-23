"""LayerFEA full-grid viewer with screen-space traction gestures."""

import sys
from pathlib import Path

from fineviewer import C, G, View, W, create_app, force_text, np
from fineviewer import Window as StaticWindow
from roadview import camera

PX_PER_N = 80.0
AXES = (None, (0, 0, -1), (0, 0, 1), (1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0))
HELP = "표면 드래그   힘   /   드래그 중 휠   깊이   /   빈 곳 또는 Shift + 드래그   회전   /   우클릭   수치"


def traction(az, el, dx, dy, depth, axis):
    right, up, normal = camera(az, el)
    vector = dx * right - dy * up + depth * normal
    length = float(np.linalg.norm(vector))
    if length < 4:
        return None
    return (np.array(AXES[axis], float) if axis else vector / length), length / PX_PER_N


class DragView(View):
    contact = None
    trial = None

    def __init__(self, window):
        super().__init__(window)
        self.setFocusPolicy(C.Qt.StrongFocus)

    def mousePressEvent(self, e):
        if self.contact is not None:
            return
        super().mousePressEvent(e)
        if (
            not self.scene
            or e.button() != C.Qt.LeftButton
            or e.modifiers() & C.Qt.ShiftModifier
        ):
            return
        self.makeCurrent()
        try:
            hit = self.scene.inspect(
                self.anchor.x(),
                self.anchor.y(),
                self.width(),
                self.height(),
                contact=True,
            )
        finally:
            self.doneCurrent()
        if hit is None:
            return
        self.contact = hit
        self.depth = 0.0
        self.setFocus()
        self.preview(self.anchor)

    def preview(self, pos):
        self.pos = pos
        delta = pos - self.anchor
        self.trial = traction(
            self.scene.az,
            self.scene.el,
            delta.x(),
            delta.y(),
            self.depth,
            self.win.axis.currentIndex(),
        )
        if self.trial is not None:
            direction, mag = self.trial
            self.win.notice.setText(f"드래그   {mag:.3f} N")
            self.win.load.setText(force_text([direction * mag])[0])
        else:
            self.win.notice.setText("힘점 선택   ·   끌어서 방향과 힘 설정")
        self.update()

    def mouseMoveEvent(self, e):
        if self.contact is not None:
            self.preview(e.position())
        else:
            super().mouseMoveEvent(e)

    def wheelEvent(self, e):
        if self.contact is None:
            return super().wheelEvent(e)
        if not self.win.axis.currentIndex():
            self.depth += e.angleDelta().y() / 120 * PX_PER_N * 0.25
            self.preview(self.pos)
        e.accept()

    def cancel(self):
        self.contact = self.trial = self.anchor = None
        self.win.sync()
        self.win.notice.setText("드래그 취소")
        self.update()

    def keyPressEvent(self, e):
        if self.contact is not None and e.key() == C.Qt.Key_Escape:
            self.cancel()
        else:
            super().keyPressEvent(e)

    def mouseReleaseEvent(self, e):
        if self.contact is None:
            if e.button() == C.Qt.LeftButton:
                self.anchor = None
                return
            return super().mouseReleaseEvent(e)
        if e.button() != C.Qt.LeftButton:
            return
        self.preview(e.position())
        hit, trial = self.contact, self.trial
        self.contact = self.trial = self.anchor = None
        if trial is not None:
            direction, mag = trial
            if not self.win.axis.currentIndex():
                self.win.direction = direction
            with C.QSignalBlocker(self.win.mult):
                self.win.mult.setValue(mag)
        self.win.apply_at(*hit)
        self.update()

    def paintGL(self):
        if not self.scene:
            return
        self.scene.render(
            self.ctx.detect_framebuffer(self.defaultFramebufferObject()),
            curve=self.win.curve(),
            cap=self.win.cap(),
        )
        if self.contact is None and self.win.mark is None:
            return
        if self.contact is not None:
            origin = self.anchor
            trial = self.trial
        else:
            point, layer, direction = self.win.mark
            if not self.scene.first <= layer <= self.scene.last:
                return
            r, u, _ = camera(self.scene.az, self.scene.el)
            x, y = (
                np.array([r, -u])
                @ (point - self.scene.center)
                * self.height()
                / self.scene.span
            )
            origin = C.QPointF(self.width() / 2 + x, self.height() / 2 + y)
            trial = (direction, self.win.mult.value())
        painter = G.QPainter(self)
        try:
            self.arrow(painter, origin, trial)
        finally:
            painter.end()

    def arrow(self, p, origin, trial):
        p.setRenderHint(G.QPainter.Antialiasing)
        colour = G.QColor(
            "#ffcd5f" if self.win.busy and self.contact is None else "#4affe0"
        )
        # A crosshair identifies the actual pressed surface without covering it.
        p.setPen(G.QPen(colour, 2))
        for d in (C.QPointF(7, 0), C.QPointF(0, 7)):
            p.drawLine(origin - d, origin + d)
        if trial is None:
            return
        direction, mag = trial
        r, u, normal = camera(self.scene.az, self.scene.el)
        v = np.array([r, -u]) @ direction
        projected = float(np.linalg.norm(v))
        tip = origin
        if projected > 1e-6:
            unit = C.QPointF(*(v / projected))
            perp = C.QPointF(-unit.y(), unit.x())
            length = min(
                mag * PX_PER_N * projected, 0.85 * max(self.width(), self.height())
            )
            tip = origin + unit * length
            head = min(length * 0.55, 14)
            for col, width in [(G.QColor("#071424"), 6), (colour, 3)]:
                p.setPen(G.QPen(col, width, C.Qt.SolidLine, C.Qt.RoundCap))
                p.drawLine(origin, tip)
                for side in (-1, 1):
                    p.drawLine(tip, tip - unit * head + perp * (side * 0.46 * head))
        text = f"{mag:.3g} N"
        if projected < 0.08:
            text += "  ⊙" if direction @ normal > 0 else "  ⊗"
        width = p.fontMetrics().horizontalAdvance(text) + 22
        box = C.QRectF(
            max(2, min(tip.x() + 10, self.width() - width - 3)),
            max(2, min(tip.y() - 34, self.height() - 30)),
            width,
            28,
        )
        p.setPen(G.QPen(colour, 1))
        p.setBrush(G.QColor("#091728"))
        p.drawRoundedRect(box, 5, 5)
        p.setPen(colour)
        p.drawText(box, C.Qt.AlignCenter, text)


class DragWindow(StaticWindow):
    def __init__(self, source, overview=None):
        self.overview = overview
        self.combined = overview is not None
        self.committed = None
        super().__init__(source)
        old = self.view
        self.view = DragView(self)
        self.layout().replaceWidget(old, self.view)
        old.hide()
        old.deleteLater()
        for label in self.findChildren(W.QLabel):
            if "드래그" in label.text() and "회전" in label.text():
                label.setText(HELP)
        self.axis.setItemText(0, "자유 드래그")
        self.axis.setToolTip(
            "자유 드래그는 화면 기준입니다. 축을 고르면 방향이 고정됩니다."
        )
        self.mult.setRange(0.0001, 1e6)
        self.dial.setRange(1, 1000)
        self.scale.setItemText(0, "고정 색상 범위  ·  로그")
        self.scale.setItemText(1, "현재 최댓값  ·  선형")
        self.field.setItemText(0, "통합 파손 지수")

        self.dial.setToolTip("힘 조절  ·  1 N 기준 최대 10 N, 더 큰 힘은 숫자로 입력")
        self.scale.setItemText(2, "선형  ·  지수 1 기준")
        self.setWindowTitle("LayerFEA  ·  드래그 하중")
        if overview is not None:
            self.undo.setText("취약부 전체로 복원")
            self.field.setCurrentIndex(8)
        self.help_text = "표면을 누른 채 끌기   ·   80 px당 1 N"

    def initialize_case(self):
        self.committed = None
        if self.overview is None:
            super().initialize_case()
        else:
            self.combined = True
            s = self.view.scene
            s.set_case(
                self.path(), computed=self.overview, field=self.field.currentIndex()
            )
            self.reference = self.nominal = float(
                self.overview[1].get("force_N") or 1.0
            )
            self.direction = np.array([0.0, 0.0, -1.0])
            self.busy = False
            self.target = self.mark = None
            for ctl, value in (
                (self.mult, self.reference),
                (self.radius, 2 * max(s.size)),
            ):
                with C.QSignalBlocker(ctl):
                    ctl.setValue(value)
            with C.QSignalBlocker(self.axis):
                self.axis.setCurrentIndex(0)
            self.fit()
        self.notice.setText(self.help_text)
        self.mult.setToolTip("드래그 또는 숫자로 힘을 설정합니다.")

    def fit(self):
        s = self.view.scene
        s.reset()
        self.sync()

    def restore(self, *_):
        if self.overview is None:
            return super().restore()
        if self.worker:
            self.serial = self.worker.submit()
        self.view.makeCurrent()
        try:
            self.initialize_case()
        finally:
            self.view.doneCurrent()
        self.sample.hide()

    def cap(self):
        s = self.view.scene
        if self.scale.currentIndex() == 0:
            return 1.0 if s.field <= 1 else s.cap
        return super().cap()

    def curve(self):
        return 250.0 if self.scale.currentIndex() == 0 else 0.0

    def apply_at(self, xyz, layer):
        axis = self.axis.currentIndex()
        direction = np.asarray(AXES[axis] if axis else self.direction)
        if self.committed is not None and not self.busy:
            p, k, r, v = self.committed
            if (
                k == layer
                and r == self.radius.value()
                and np.allclose(p, xyz, rtol=0, atol=1e-5)
                and np.allclose(v, direction, rtol=0, atol=1e-8)
            ):
                self.notice.setText("같은 위치와 방향   ·   힘 변경")
                self.sync()
                return
        super().apply_at(xyz, layer)

    def completed(self, serial, result):
        if serial != self.serial:
            return
        prior = self.combined
        self.combined = False
        self.previous_combined = prior
        if not super().completed(serial, result):
            self.combined = prior
            return False
        self.committed = (*self.target, self.radius.value(), self.mark[2].copy())
        self.previous_combined = False
        return True

    def failed(self, serial, text):
        if serial != self.serial:
            return
        self.committed = None
        if getattr(self, "previous_combined", False):
            self.combined = True
        super().failed(serial, text)

    def sync(self, *_):
        s = self.view.scene
        if s is None:
            return
        if self.combined:
            # The envelope has no single force vector or common peak area.
            # Adapt metadata only for the base window's numeric widgets.
            h = s.report
            s.report = dict(
                h,
                loads_N=[],
                interface_area_p99=0,
                area_above_one_mm2=0,
                critical_tributary_mm2=0,
            )
            try:
                super().sync()
            finally:
                s.report = h
            self.extra.setText(
                "각 요소에서 가장 불리한 조건을 표시합니다. 동시 하중은 아닙니다."
            )
            if not self.busy:
                label = h.get("label", "저장된 조건별 최약 방향")
                strength = (
                    f"각 {self.mult.value():.4g} N"
                    if h.get("force_N", 1.0)
                    else f"저장 하중 × {self.mult.value():.4g}"
                )
                self.load.setText(f"{label}   ·   {strength}")
                self.strip.summary.setText(
                    label + "   /   " + self.strip.summary.text()
                )
        else:
            super().sync()
        self.sync_dial()
        if self.mark is not None:
            self.load.setText(force_text([self.mark[2] * self.mult.value()])[0])
        if s.field == 0 and self.scale.currentIndex() == 0:
            self.ramp.set_scale(
                "통합 파손 지수   /   1 이상은 기준 초과",
                self.ramp.stops,
                [*self.ramp.labels[:-1], "1 이상"],
            )
        self.view.update()

    def sync_dial(self):
        value = self.mult.value() / self.nominal * 100
        with C.QSignalBlocker(self.dial):
            self.dial.setMaximum(
                min(1_000_000_000, max(1000, int(np.ceil(value / 100)) * 100))
            )
            self.dial.setValue(min(round(value), self.dial.maximum()))


def Window(source, overview=None):
    """Keep existing launchers on the same live viewer as the desktop entry."""
    from realtime_viewer import Window as LiveWindow

    return LiveWindow(source, overview)


if __name__ == "__main__":
    app = create_app()
    w = Window(Path(sys.argv[1]))
    w.show()
    sys.exit(app.exec())
