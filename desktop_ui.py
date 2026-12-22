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


class PanelSlider(QtWidgets.QSlider):
    def wheelEvent(self, event):
        event.ignore()
