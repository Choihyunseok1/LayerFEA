"""Common desktop identity and controls for both LayerFEA viewers."""

import sys
from pathlib import Path

from PySide6 import QtCore, QtGui, QtWidgets


def create_app():
    if sys.platform == "win32":
        import ctypes

        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(
            "LayerFEA.Desktop"
        )
    app = QtWidgets.QApplication(sys.argv)
    app.setApplicationName("LayerFEA")
    app.setWindowIcon(QtGui.QIcon(str(Path(__file__).with_name("LayerFEA.ico"))))
    return app


def add_header(layout, text):
    row = QtWidgets.QHBoxLayout()
    logo = QtWidgets.QLabel()
    logo.setPixmap(QtWidgets.QApplication.windowIcon().pixmap(36, 36))
    title = QtWidgets.QLabel(text)
    title.setObjectName("header")
    row.addWidget(logo)
    row.addWidget(title, 1)
    layout.addLayout(row)


class PanelComboBox(QtWidgets.QComboBox):
    """Keep wheel input on the panel. The popup list handles its own scrolling."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFocusPolicy(QtCore.Qt.FocusPolicy.StrongFocus)

    def wheelEvent(self, event):
        event.ignore()


class PanelSpin(QtWidgets.QSpinBox):
    def wheelEvent(self, event):
        event.ignore()


class PanelDecimal(QtWidgets.QDoubleSpinBox):
    def wheelEvent(self, event):
        event.ignore()

    def textFromValue(self, value):
        text = super().textFromValue(value)
        point = self.locale().decimalPoint()
        return text.rstrip("0").rstrip(point) if point in text else text


class PanelSlider(QtWidgets.QSlider):
    def wheelEvent(self, event):
        event.ignore()


class _MetricLabel(QtWidgets.QLabel):
    """Keep engineering notation and units together even on a narrow work area."""

    def __init__(self, text):
        super().__init__(text)
        self.setSizePolicy(
            QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred
        )
        self.setAttribute(QtCore.Qt.WA_TransparentForMouseEvents)

    def paintEvent(self, event):
        rect = self.contentsRect()
        actual = self.fontMetrics().horizontalAdvance(self.text())
        if actual <= rect.width():
            return super().paintEvent(event)
        painter = QtGui.QPainter(self)
        try:
            font = self.font()
            font.setPointSizeF(
                max(7.0, font.pointSizeF() * (rect.width() - 1) / actual)
            )
            painter.setFont(font)
            painter.setPen(self.palette().color(self.foregroundRole()))
            painter.drawText(
                rect, QtCore.Qt.AlignLeft | QtCore.Qt.AlignVCenter, self.text()
            )
        finally:
            painter.end()


class ResultStrip(QtWidgets.QWidget):
    """Consistent field selectors and a global material/bond verdict for both views."""

    selected = QtCore.Signal(int)

    def __init__(self, fields):
        super().__init__()
        self.fields = fields
        self.setObjectName("results")
        self.setStyleSheet("""
        QWidget#results { background:transparent }
        QAbstractButton#metric { background:#172c42; border:1px solid #2b435b;
             border-radius:8px; text-align:left; padding:0; }
        QAbstractButton#metric:hover {background:#203d56;border-color:#6394b6;}
        QAbstractButton#metric:checked {background:#103c47;border:2px solid #53e0c7;}
        QLabel#key {color:#c1d6e9; background:transparent;font:10pt 'Malgun Gothic'}
        QLabel#number {background:transparent;color:#edf7ff;font:bold 15pt 'Segoe UI'}
        QPushButton#peak,QPushButton#home {
            padding:7px 12px;border-radius:6px;font:bold 10pt 'Malgun Gothic'}
        QPushButton#peak {background:#64e4d0;color:#04282b;border:none}
        QPushButton#peak:hover {background:#9cf2e6}
        QPushButton#home {background:#1c3348;color:#deedfa;border:1px solid #3f5c75}
        QPushButton#home:hover {background:#2d4c69}
        QPushButton#peak:disabled {color:#9aafc1;background:#263c50}
        """)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)
        buttons = QtWidgets.QHBoxLayout()
        buttons.setSpacing(7)
        self.buttons = []
        self.stats = []
        for i, (title, tip) in enumerate(
            [
                ("von Mises 최대", "재료 등가응력 분포 · MPa"),
                ("재료 최소 안전율", "재료 기준 강도 ÷ von Mises 응력"),
                ("층간 최소 안전율", "인장과 전단을 합친 층간 파손 지수의 역수"),
                ("최대 변위", "정적 하중에 의한 변위 분포 · mm"),
            ]
        ):
            card = QtWidgets.QPushButton()
            card.setObjectName("metric")
            card.setCheckable(True)
            card.setCursor(QtCore.Qt.PointingHandCursor)
            card.setAccessibleName(title)
            card.setToolTip(tip)
            card.setSizePolicy(
                QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed
            )
            col = QtWidgets.QVBoxLayout(card)
            col.setContentsMargins(12, 8, 10, 8)
            col.setSpacing(2)
            name = _MetricLabel(title)
            name.setObjectName("key")
            val = _MetricLabel("—")
            val.setObjectName("number")
            for label in (name, val):
                col.addWidget(label)
            self.stats.append(val)
            self.buttons.append(card)
            card.setFixedHeight(max(72, col.sizeHint().height() + 4))
            card.setMinimumWidth(124)
            card.clicked.connect(lambda _, n=i: self.choose(n))
            buttons.addWidget(card, 1)
        layout.addLayout(buttons)
        line = QtWidgets.QHBoxLayout()
        self.summary = QtWidgets.QLabel()
        self.summary.setWordWrap(True)
        self.summary.setMinimumWidth(120)
        self.summary.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        self.peak = QtWidgets.QPushButton("극값 확대")
        self.home = QtWidgets.QPushButton("전체 보기")
        self.peak.setObjectName("peak")
        self.home.setObjectName("home")
        line.addWidget(self.summary, 1)
        line.addWidget(self.peak)
        line.addWidget(self.home)
        layout.addLayout(line)

    def choose(self, i):
        self.buttons[i].setChecked(True)
        self.selected.emit(self.fields[i])

    def refresh(self, field, vm, limit, bond, motion, has_bond=True, *, provisional=False):
        from safety import display_factor, margins

        sf = margins(vm, limit, bond)
        low = sf["combined_min"]
        fail = low is not None and low < 1
        kind = {"interface": "층간", "material": "재료", None: "무부하"}[
            sf["governing"]
        ]
        verdict = "기준 초과" if fail else "기준 이내"
        self.summary.setText(
            f"통합 최소 안전율  {display_factor(low)}     ·     {kind} {verdict}"
        )
        self.summary.setToolTip(
            f"재료 기준 {limit:g} MPa · 재료와 층간 안전율 중 낮은 쪽 · 선형 정적 해석"
        )
        color, bg = ("#ffac94", "#40272c") if fail else ("#8af4d7", "#103637")
        if provisional:
            color, bg = "#c0d9f9", "#203650"
            self.summary.setText(f"통합 최소 안전율 추정  {display_factor(low)}")
        style = f"background:{bg};color:{color};font:bold 11pt 'Malgun Gothic';padding:7px 12px;border-radius:6px"
        if self.summary.styleSheet() != style:
            self.summary.setStyleSheet(style)
        values = (
            f"{vm:.4g} MPa",
            display_factor(sf["material_min"]),
            display_factor(sf["interface_min"]) if has_bond else "—",
            f"{motion:.4g} mm",
        )
        for i, (button, label, value) in enumerate(
            zip(self.buttons, self.stats, values)
        ):
            button.setChecked(field == self.fields[i])
            label.setText(value)
            label.setToolTip(value)
            button.setAccessibleDescription(value)
            warn = not provisional and i in (1, 2) and (vm > limit if i == 1 else bond > 1)
            tint = "#ff987e" if warn else "#f3faff"
            style = f"color:{tint};font:bold {13 if len(value) > 9 else 15}pt 'Segoe UI';background:transparent"
            if label.styleSheet() != style:
                label.setStyleSheet(style)
            button.setEnabled(i != 2 or has_bond)


class HeatScale(QtWidgets.QWidget):
    """Paint a labeled color scale outside the 3D view, in logical pixels."""

    def __init__(self):
        super().__init__()
        self.setFixedHeight(58)
        self.title = ""
        self.labels = []
        self.stops = []
        self.setAccessibleName("결과 색상 범례")

    def set_scale(self, title, stops, labels):
        self.title, self.stops, self.labels = title, stops, labels
        self.setAccessibleDescription(title + "  " + "  ".join(labels))
        self.update()

    def paintEvent(self, event):
        if not self.labels:
            return
        painter = QtGui.QPainter(self)
        try:
            painter.setRenderHint(QtGui.QPainter.Antialiasing)
            painter.setPen(QtGui.QColor("#dfeefb"))
            painter.setFont(QtGui.QFont("Malgun Gothic", 10, QtGui.QFont.Bold))
            painter.drawText(4, 17, self.title)
            tick_font = QtGui.QFont("Segoe UI", 10)
            metrics = QtGui.QFontMetrics(tick_font)
            widest = max(metrics.horizontalAdvance(t) for t in self.labels)
            budget = max(1, self.width() // len(self.labels) - 6)
            if widest > budget:
                tick_font.setPointSizeF(max(7.0, 10 * budget / widest))
                metrics = QtGui.QFontMetrics(tick_font)
                widest = max(metrics.horizontalAdvance(t) for t in self.labels)
            margin = max(24, (widest + 1) // 2 + 3)
            length = self.width() - 2 * margin
            gradient = QtGui.QLinearGradient(margin, 0, margin + length, 0)
            for v, color in self.stops:
                gradient.setColorAt(v, QtGui.QColor.fromRgbF(*color))
            painter.setPen(QtCore.Qt.NoPen)
            painter.setBrush(gradient)
            painter.drawRoundedRect(QtCore.QRectF(margin, 24, length, 10), 4, 4)
            painter.setPen(QtGui.QColor("#d8e7f5"))
            painter.setFont(tick_font)
            for i, text in enumerate(self.labels):
                x = margin + round(i * length / (len(self.labels) - 1))
                painter.drawText(
                    QtCore.QRect(x - margin, 35, margin * 2, 22),
                    QtCore.Qt.AlignCenter,
                    text,
                )
        finally:
            painter.end()


def force_text(loads):
    """Ignore zero placeholders, never cancel opposite forces into a false zero."""
    import numpy as np

    vectors = np.asarray(loads, dtype=float).reshape(-1, 3)
    active = vectors[np.any(vectors != 0, axis=1)]

    def line(v):
        return "   ".join(f"{a} {f:+.3g}" for a, f in zip("XYZ", v) if f != 0) + " N"

    if not len(active):
        return "0 N", ""
    if len(active) == 1:
        return line(active[0]), ""
    return (
        f"{len(active)}곳  ·  힘 크기 합 {np.linalg.norm(active, axis=1).sum():.3g} N",
        "\n".join(map(line, active)),
    )
