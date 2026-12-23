"""Desktop tool and 3D result viewer. Accept Bambu slices and saved analysis results."""

import json
import os
import sys
import uuid
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "4")

import numpy as np
import vtk
from PySide6 import QtCore as C
from PySide6 import QtGui as G
from PySide6 import QtWidgets as Q
from vtk.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray
from vtkmodules.qt.QVTKRenderWindowInteractor import QVTKRenderWindowInteractor

from desktop_ui import (
    HeatScale,
    PanelComboBox,
    PanelSlider,
    PanelSpin,
    ResultStrip,
    add_header,
    create_app,
)
from load_panel import LoadPanel
from slice_input import SLICE_SUFFIXES, inspect_slice
from safety import bond_demand, display_factor, factor

HERE = Path(__file__).resolve().parent
FIELDS = [
    "층간 파손 지수",
    "층간 인장 응력  ·  MPa",
    "층간 전단 응력  ·  MPa",
    "von Mises 응력  ·  MPa",
    "변위  ·  mm",
    "압출선 점유율",
    "고정면과 하중면",
    "층간 · 재료 통합 지수",
    "안전율  ·  재료",
    "안전율  ·  재료와 층간 중 최솟값",
    "안전율  ·  층간",
]
UNITS = [
    "Bond index",
    "Opening (MPa)",
    "Shear (MPa)",
    "von Mises (MPa)",
    "Motion (mm)",
    "Fill",
    "Boundary",
    "Peak index",
    "SF / Material",
    "SF / Combined",
    "SF / Bond",
]
SIDES = ["X-", "X+", "Y-", "Y+", "Z-", "Z+"]


def scalar(m, k):
    if k in (7, 8, 9, 10):
        if k == 8:
            return factor(m["bulk_ratio"])
        bond = bond_demand(m)
        if k == 10:
            return factor(bond)
        both = np.maximum(bond, m["bulk_ratio"])
        return factor(both) if k == 9 else both
    if k < 3:
        source = [m["ratio"], np.maximum(m["normal"], 0), m["shear"]][k]
        v = np.zeros(len(m["p"]))
        for x in m["bond"].T:
            np.maximum.at(v, x, source)
        return v[m["t"]].max(1)
    if k == 3:
        return m["vm"]
    if k == 4:
        return np.linalg.norm(m["u"], axis=1)[m["t"]].mean(1)
    return m["frac"].sum(1)


def surface(m, k, cut, scale):
    points = m["p"] + scale * m["u"]
    active = m["layer"][m["owner"]] <= cut
    quads = m["q"][active]
    owners = m["owner"][active]
    if k == 6:
        values = (m["fixed"].astype(float) + m["loaded"] * 2)[active]
    else:
        data = scalar(m, k)
        values = data[m["owner"][active]]
    if cut < m["layer"].max():
        cap = m["layer"] == cut
        outer = m["owner"][m["side"] == 1]
        cap[outer] = False
        owners = np.r_[owners, np.flatnonzero(cap)]
        quads = np.vstack((quads, m["t"][cap, 4:]))
        values = np.r_[values, np.zeros(cap.sum()) if k == 6 else data[cap]]
    if k >= 8:
        values = np.minimum(values, 3.0)
    poly = vtk.vtkPolyData()
    pts = vtk.vtkPoints()
    pts.SetData(numpy_to_vtk(np.ascontiguousarray(points), deep=True))
    poly.SetPoints(pts)
    cells = vtk.vtkCellArray()
    cells.SetData(
        numpy_to_vtkIdTypeArray(
            np.arange(len(quads) + 1, dtype=np.int64) * 4, deep=True
        ),
        numpy_to_vtkIdTypeArray(quads.ravel().astype(np.int64), deep=True),
    )
    poly.SetPolys(cells)
    poly.GetCellData().SetScalars(numpy_to_vtk(np.ascontiguousarray(values), deep=True))
    ids = numpy_to_vtk(np.ascontiguousarray(owners, dtype=np.int64), deep=True)
    ids.SetName("element")
    poly.GetCellData().AddArray(ids)
    face_ids = np.full(len(quads), -1, dtype=np.int64)
    indices = np.flatnonzero(active)
    face_ids[: len(indices)] = indices
    faces = numpy_to_vtk(face_ids, deep=True)
    faces.SetName("surface_face")
    poly.GetCellData().AddArray(faces)
    return poly


def combo(items, start=0):
    widget = PanelComboBox()
    widget.addItems(items)
    widget.setCurrentIndex(start)
    return widget


class Window(Q.QMainWindow):
    def __init__(self):
        super().__init__()
        self.m = self.report = self.job = None
        self.road_windows = set()
        self.resize(1380, 890)
        self.setWindowTitle("LayerFEA    ·    적층 출력물 해석")
        host = Q.QWidget()
        row = Q.QHBoxLayout(host)
        self.setCentralWidget(host)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(0)
        sidebar = Q.QWidget()
        sidebar.setFixedWidth(362)
        row.addWidget(sidebar)
        nav = Q.QVBoxLayout(sidebar)
        nav.setContentsMargins(14, 14, 14, 12)
        nav.setSpacing(10)
        self.setStyleSheet("""
            QWidget {background:#101c2b;color:#e8f2fa;font:10.5pt 'Malgun Gothic'}
            QLabel#header {font:bold 18pt 'Segoe UI';color:#f2f7ff}
            QLabel#subtle {color:#b4cada;font-size:10pt}
            QLabel#section {color:#83ecdc;font:bold 11pt 'Malgun Gothic';margin-top:5px}
            QLabel#tip {background:#14283b;color:#acc5da;padding:10px;border-radius:6px}
            QToolTip {background:#edf8ff;color:#122438;border:1px solid #92a9ba;padding:4px}
            QLabel#readout {color:#c1f6ef;background:#142e3d;border-radius:6px;padding:8px}
            QPushButton#action {min-height:24px}
            QComboBox {min-height:21px}
            QLineEdit,QSpinBox,QDoubleSpinBox,QComboBox,QPushButton {
                border:1px solid #304660;padding:6px;background:#192d43;border-radius:5px}
            QComboBox QAbstractItemView {selection-background-color:#23516c;padding:4px}
            QPushButton:hover,QComboBox:hover {background:#244762}
            QPushButton:disabled,QComboBox:disabled {color:#7790a7}
            QPushButton#action {color:#8df5df;border:1px solid #288a89;font-weight:bold}
            QPushButton#action:checked,QPushButton#run,QPushButton#primary {
                background:#53e2c7;color:#06282e;font-weight:bold;border:none;padding:9px}
            QTabWidget::pane,QScrollArea {border:none}
            QTabBar::tab {border-bottom:2px solid #263950;color:#9eb4c9;padding:9px 20px}
            QTabBar::tab:selected {color:#63e5ca;border-color:#63e5ca;font-weight:bold}
            QScrollBar:vertical {background:#101c2b;width:10px}
            QScrollBar::handle:vertical {background:#38546c;border-radius:4px;min-height:36px}
            QScrollBar::add-line:vertical,QScrollBar::sub-line:vertical {height:0}
            QGroupBox {padding-top:18px;margin-top:10px;border:1px solid #30495d}
            QGroupBox::title {subcontrol-origin:margin;left:8px;color:#73dece}
            QSlider::groove:horizontal {background:#34536b;height:5px;border-radius:2px}
            QSlider::handle:horizontal {background:#58dfca;width:14px;margin:-5px 0;border-radius:7px}
        """)
        add_header(nav, "LayerFEA")
        self.tabs = Q.QTabWidget()

        def page(name):
            form = Q.QWidget()
            content = Q.QVBoxLayout(form)
            content.setContentsMargins(1, 8, 9, 6)
            content.setSpacing(8)
            scroll = Q.QScrollArea()
            scroll.setWidgetResizable(True)
            scroll.setWidget(form)
            self.tabs.addTab(scroll, name)
            return content

        bar = page("해석 결과")
        settings = page("새 해석")

        def section(text):
            label = Q.QLabel(text)
            label.setObjectName("section")
            bar.addWidget(label)

        self.status = Q.QLabel(
            "Bambu Studio에서 내보낸 슬라이스 또는 저장된 해석 결과를 여세요."
        )
        self.status.setWordWrap(True)
        self.status.setObjectName("subtle")
        nav.addWidget(self.status)
        btn = Q.QPushButton("해석 결과 열기")
        btn.clicked.connect(self.open_result)
        btn.setObjectName("primary")
        nav.addWidget(btn)
        nav.addWidget(self.tabs, 1)
        self.vtk = QVTKRenderWindowInteractor(host)
        self.model_actor = None
        self.loader = LoadPanel(self)
        self.catalog = combo([])
        self.catalog.activated.connect(self.select_result)
        self.catalog.setVisible(False)
        bar.addWidget(self.catalog)
        self.mode = combo(["사용 하중", "반대 방향", "가장 약한 방향 · 같은 힘"])
        self.mode.setEnabled(False)
        self.mode.currentIndexChanged.connect(self.change_case)
        section("표면 클릭   ·   하중 적용")
        bar.addWidget(self.mode)
        bar.addWidget(self.loader)
        section("표시할 값")
        self.field = combo(FIELDS, 9)
        self.field.setSizeAdjustPolicy(
            Q.QComboBox.AdjustToMinimumContentsLengthWithIcon
        )
        bar.addWidget(self.field)
        self.scale_note = Q.QLabel()
        self.scale_note.setWordWrap(True)
        self.scale_note.setObjectName("subtle")
        self.scale_note.hide()

        self.picktext = Q.QLabel("모델을 우클릭해 수치를 확인하세요.")
        self.picktext.setWordWrap(True)
        self.picktext.setTextInteractionFlags(C.Qt.TextSelectableByMouse)
        self.picktext.setObjectName("readout")
        bar.addWidget(self.picktext)
        self.info = Q.QLabel("")
        self.info.setWordWrap(True)
        self.info.setTextInteractionFlags(C.Qt.TextSelectableByMouse)
        more = Q.QPushButton("＋  단면 · 변형 · 상세")
        more.setCheckable(True)
        bar.addWidget(more)
        details = Q.QWidget()
        details.hide()
        bar.addWidget(details)
        more.toggled.connect(details.setVisible)
        more.toggled.connect(
            lambda on: more.setText(("−" if on else "＋") + "  단면 · 변형 · 상세")
        )
        main_bar = bar
        bar = Q.QVBoxLayout(details)
        bar.setContentsMargins(0, 0, 0, 0)
        self.scale_note.show()
        bar.addWidget(self.scale_note)
        options = Q.QFormLayout()
        bar.addLayout(options)
        self.cut = PanelSpin()
        self.cut.setRange(1, 1)
        options.addRow("마지막 표시 층", self.cut)
        self.scale = combo(["0", "1", "5", "10", "25", "50"])
        options.addRow("변형 배율", self.scale)
        jump = Q.QPushButton("최대 지수 층에서 자르기")
        jump.clicked.connect(self.critical)
        self.jump = jump
        bar.addWidget(jump)
        self.focus = Q.QCheckBox("현재 분포의 극값 위치 표시")
        self.focus.setChecked(True)
        bar.addWidget(self.focus)
        self.field.currentIndexChanged.connect(self.draw)
        self.scale.currentIndexChanged.connect(self.draw)
        self.slider = PanelSlider(C.Qt.Horizontal)
        self.slider.setTracking(False)
        self.slider.valueChanged.connect(self.cut.setValue)
        self.cut.valueChanged.connect(self.slider.setValue)
        self.cut.valueChanged.connect(self.draw)
        bar.addWidget(self.slider)
        self.hotspots = combo([])
        self.hotspots.activated.connect(self.zoom_spot)
        bar.addWidget(self.hotspots)
        self.autoscale = Q.QCheckBox("색 범위를 이 부품의 최대값에 맞춤")
        self.autoscale.toggled.connect(self.draw)
        bar.addWidget(self.autoscale)
        self.focus.toggled.connect(self.draw)
        bar.addWidget(self.info)
        bar = main_bar
        panel = Q.QGroupBox("새 해석  /  베드 좌표 mm")
        settings.addWidget(panel)
        layout = Q.QFormLayout(panel)
        layout.setRowWrapPolicy(Q.QFormLayout.WrapLongRows)
        layout.setFieldGrowthPolicy(Q.QFormLayout.AllNonFixedFieldsGrow)
        file = Q.QPushButton("슬라이스 선택")
        file.clicked.connect(self.pick)
        self.file = Q.QLineEdit()
        self.file.setReadOnly(True)
        layout.addRow(file, self.file)
        self.plate = combo(["1"])
        self.plate.activated.connect(self.select_plate)
        layout.addRow("플레이트", self.plate)
        self.obj = combo([])
        self.obj.setSizeAdjustPolicy(Q.QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.obj.currentIndexChanged.connect(self.select_object)
        layout.addRow("부품", self.obj)
        self.slice = None
        self.method = combo(["실시간 근사 · 취약부 전체", "정밀 해석 · 반력 검증", "기존 해석 · 구간 지정"])
        layout.addRow("해석 모드", self.method)
        self.quick_note = Q.QLabel("기본은 베드면 고정 · 윗면 최대 6곳 × 6방향\n입력한 힘의 크기로 위치별 최소 안전율을 표시합니다.")
        self.quick_note.setObjectName("subtle")
        self.quick_note.setWordWrap(True)
        layout.addRow(self.quick_note)
        self.method.setToolTip(
            "출력물의 모든 층을 유지합니다. CUDA 12와 requirements-gpu.txt가 필요합니다."
        )
        self.fine_hint = Q.QLabel(
            "고정 범위 안의 모든 절점을 고정합니다. 비우면 베드면을 고정합니다. 하중은 Z± 노출면을 선택하세요. 힘의 방향은 자유입니다."
        )
        self.fine_hint.setWordWrap(True)
        self.fine_hint.hide()
        layout.addRow(self.fine_hint)
        self.bounds = Q.QLineEdit()
        self.bounds.setPlaceholderText("전체 또는 6개 수치")
        layout.addRow("해석 영역", self.bounds)
        self.fix = Q.QLineEdit("Z-")
        layout.addRow("고정면", self.fix)
        self.load = combo(SIDES, 5)
        layout.addRow("하중면", self.load)
        self.patch = Q.QLineEdit()
        self.patch.setPlaceholderText("면 전체 또는 6개 수치")
        layout.addRow("하중 범위", self.patch)
        self.force = Q.QLineEdit("0 0 1")
        layout.addRow("힘 XYZ  ·  N", self.force)
        self.fixture = Q.QLineEdit()
        self.fixture.setPlaceholderText("선택한 고정면의 범위")
        layout.addRow("고정 범위", self.fixture)
        self.opposite = Q.QLineEdit()
        self.opposite.setPlaceholderText("비틀림용 반대 힘 영역")
        layout.addRow("반대 하중 범위", self.opposite)
        self.rootbox = Q.QLineEdit()
        self.rootbox.setPlaceholderText("뿌리의 국부 최대값 별도 계산")
        layout.addRow("뿌리 범위", self.rootbox)
        self.travel = Q.QLineEdit()
        self.travel.setPlaceholderText("스냅 해제량 · 비우면 힘으로 계산")
        layout.addRow("해제 변위 mm", self.travel)
        self.probe = Q.QLineEdit()
        self.probe.setPlaceholderText("걸림턱 위치 · 생략 시 하중면")
        layout.addRow("걸림턱 범위", self.probe)
        self.probe_side = combo(["하중면과 같음", *SIDES])
        layout.addRow("걸림턱 방향", self.probe_side)
        hint = Q.QLabel(
            "영역과 범위는 최소 X Y Z, 최대 X Y Z 순서입니다. 고정면은 X- Y+ Z-처럼 공백으로 구분합니다. 범위가 없는 면은 가장 바깥 평면입니다. 해제 변위 입력 시 힘은 방향만 사용합니다."
        )
        hint.setWordWrap(True)
        layout.addRow(hint)
        self.props = {}
        for name, label, value in [
            ("pitch", "격자 간격 mm", 1),
            ("sub", "세부 표본 수", 10),
            ("neck", "선폭 대비 접합 폭", 1.0),
            ("modulus", "기본 탄성률 MPa", 1800),
            ("poisson", "포아송비", 0.32),
            ("along", "경로 추가 탄성률 MPa", 650),
            ("kn", "수직 강성 N/mm³", 15000),
            ("kt", "전단 강성 N/mm³", 5500),
            ("tensile", "층간 인장 한계 MPa", 8),
            ("shear", "층간 전단 한계 MPa", 5),
            ("bulk", "재료 기준 MPa", 16),
        ]:
            self.props[name] = Q.QLineEdit(str(value))
            layout.addRow(label, self.props[name])
        warning = Q.QLabel(
            "초기값은 예시입니다. 실제 시험편으로 보정하세요. 계산은 선형 정적 하중에 한정됩니다."
        )
        warning.setWordWrap(True)
        layout.addRow(warning)
        self.method.currentIndexChanged.connect(self.large_mode)
        self.large_mode(0)
        self.run = Q.QPushButton("해석 실행")
        self.run.setObjectName("run")
        self.run.clicked.connect(self.solve)
        settings.insertWidget(0, self.run)
        bar.addStretch()
        panel = Q.QWidget()
        panel.setStyleSheet("QWidget#stage {background:#0b1623}")
        panel.setObjectName("stage")
        row.addWidget(panel, 1)
        stage = Q.QVBoxLayout(panel)
        stage.setContentsMargins(12, 12, 12, 10)
        self.strip = ResultStrip((3, 8, 10, 4))
        self.strip.selected.connect(self.field.setCurrentIndex)
        self.stats = self.strip.stats
        self.summary = self.strip.summary
        self.peak_button = self.strip.peak
        self.peak_button.clicked.connect(self.find_peak)
        self.strip.home.clicked.connect(self.full_view)
        self.strip.hide()
        stage.addWidget(self.strip)
        self.stage = Q.QStackedWidget()
        start = Q.QWidget()
        welcome = Q.QVBoxLayout(start)
        welcome.addStretch()
        logo = Q.QLabel()
        logo.setPixmap(Q.QApplication.windowIcon().pixmap(88, 88))
        logo.setAlignment(C.Qt.AlignCenter)
        welcome.addWidget(logo)
        welcome.addSpacing(16)
        heading = Q.QLabel("적층 출력물의 응력과 안전율")
        heading.setAlignment(C.Qt.AlignCenter)
        heading.setObjectName("header")
        welcome.addWidget(heading)
        sub = Q.QLabel("3D 모델에서 힘을 옮기고 가장 약한 지점을 찾으세요.")
        sub.setAlignment(C.Qt.AlignCenter)
        sub.setObjectName("subtle")
        welcome.addWidget(sub)
        welcome.addSpacing(18)
        for text, fn in (
            ("샘플 슬라이스 열기", self.open_samples),
            ("예제로 힘 이동 체험", self.example),
            ("결과 열기", self.open_result),
            ("G-code · 3MF 새 해석", self.new_case),
        ):
            action = Q.QPushButton(text)
            action.setFixedSize(276, 42)
            if fn == self.open_samples:
                action.setObjectName("primary")
            action.clicked.connect(fn)
            welcome.addWidget(action, 0, C.Qt.AlignHCenter)
        welcome.addStretch()
        self.stage.addWidget(start)
        self.stage.addWidget(self.vtk)
        self.preview = Q.QWidget()
        center = Q.QVBoxLayout(self.preview)
        center.addStretch()
        self.thumbnail = Q.QLabel()
        self.slice_title = Q.QLabel()
        self.slice_title.setObjectName("header")
        self.slice_info = Q.QLabel()
        self.slice_info.setObjectName("subtle")
        for label in (self.thumbnail, self.slice_title, self.slice_info):
            label.setTextFormat(C.Qt.PlainText)
            label.setAlignment(C.Qt.AlignCenter)
            label.setWordWrap(True)
            center.addWidget(label)
        self.slice_action = Q.QPushButton("해석 실행")
        self.slice_action.setObjectName("primary")
        self.slice_action.setFixedSize(260, 42)
        self.slice_action.clicked.connect(self.start_slice)
        center.addSpacing(18)
        center.addWidget(self.slice_action, 0, C.Qt.AlignHCenter)
        center.addStretch()
        self.stage.addWidget(self.preview)
        stage.addWidget(self.stage, 1)
        self.ramp = HeatScale()
        self.ramp.hide()
        stage.addWidget(self.ramp)
        self.tip = Q.QLabel(
            "클릭   하중 적용      /      드래그   회전      /      Shift + 드래그   힘 이동      /      우클릭   수치"
        )
        self.tip.setObjectName("subtle")
        self.tip.hide()
        self.tip.setWordWrap(True)
        stage.addWidget(self.tip)
        self.tabs.setCurrentIndex(1)
        self.ren = vtk.vtkRenderer()
        self.ren.SetBackground(0.04, 0.075, 0.12)
        self.ren.SetBackground2(0.095, 0.158, 0.222)
        self.ren.GradientBackgroundOn()
        self.vtk.GetRenderWindow().AddRenderer(self.ren)
        self.vtk.SetInteractorStyle(vtk.vtkInteractorStyleTrackballCamera())
        self.vtk.Initialize()
        self.axes = vtk.vtkOrientationMarkerWidget()
        self.axes.SetOrientationMarker(vtk.vtkAxesActor())
        self.axes.SetInteractor(self.vtk.GetRenderWindow().GetInteractor())
        self.axes.SetViewport(0.01, 0.01, 0.17, 0.17)
        self.axes.SetEnabled(1)
        self.axes.InteractiveOff()
        self.vtk.GetRenderWindow().GetInteractor().AddObserver(
            "RightButtonPressEvent", self.inspect, 1.0
        )

    def example(self):
        if self.job and self.job.state() != C.QProcess.NotRunning:
            return
        import tempfile

        self.example_dir = tempfile.TemporaryDirectory(prefix="layerfea-example-")
        self.file.setText(str(HERE / "coupon.gcode"))
        self.out = Path(self.example_dir.name) / "example"
        self.launch(
            [
                str(HERE / "layerfea.py"),
                "solve",
                self.file.text(),
                "--fix",
                "X-",
                "--load",
                "X+",
                "--force",
                "0",
                "0",
                "-0.5",
                "--pitch",
                "0.2",
                "--sub",
                "6",
                "--bounds",
                "0",
                "0",
                "0",
                "4",
                "2",
                "0.6",
                "-o",
                str(self.out),
            ]
        )

    def new_case(self):
        self.tabs.setCurrentIndex(1)
        self.pick()

    def open_samples(self):
        src = Q.QFileDialog.getOpenFileName(
            self, "샘플 슬라이스", str(HERE / "samples"), "Bambu Studio (*.gcode.3mf)"
        )[0]
        if src:
            self.open_slice(Path(src))

    def pick(self):
        src = Q.QFileDialog.getOpenFileName(
            self, "Bambu Studio", "", "Bambu Studio (*.3mf *.gcode)"
        )[0]
        if src:
            self.open_slice(Path(src))

    def select_plate(self, *_):
        if self.slice:
            self.open_slice(self.slice.path, int(self.plate.currentText()))

    def select_object(self, *_):
        if not self.slice:
            return
        ready = self.obj.currentData() is not None
        self.run.setEnabled(ready)
        self.slice_action.setEnabled(ready)
        self.status.setText("하중을 설정하고 해석을 실행하세요." if ready else "해석할 부품을 선택하세요.")
        self.slice_title.setText(self.obj.currentText() if ready and self.slice.objects else self.slice.path.name)
        self.slice_action.setText("해석 실행" if ready else "부품 선택 필요")

    def start_slice(self):
        if self.slice is not None:
            self.solve()
        elif self.linked_slice:
            self.open_slice(self.linked_slice)
        else:
            self.pick()

    def open_slice(self, path, plate=None):
        from zipfile import BadZipFile

        if self.job and self.job.state() != C.QProcess.NotRunning:
            self.status.setText("현재 해석이 끝난 후 파일을 여세요.")
            return
        path = Path(path).resolve()
        self.slice = self.linked_slice = None
        self.file.setText(str(path))
        self.file.setToolTip(str(path))
        self.setWindowTitle(f"LayerFEA   /   {path.name}")
        self.tabs.setCurrentIndex(1)
        self.stage.setCurrentWidget(self.preview)
        self.strip.hide()
        self.tip.hide()
        self.ramp.hide()
        self.obj.clear()
        self.run.setEnabled(False)
        self.slice_action.setEnabled(True)
        self.thumbnail.setPixmap(Q.QApplication.windowIcon().pixmap(96, 96))
        try:
            data = inspect_slice(path, plate)
        except (OSError, BadZipFile, ValueError, RuntimeError, EOFError) as exc:
            self.slice_title.setText(path.name)
            self.slice_info.setText(str(exc))
            self.status.setText("슬라이스 파일을 확인하세요.")
            sibling = path.with_suffix(".gcode.3mf")
            if path.suffix.lower() == ".3mf" and not path.name.lower().endswith(".gcode.3mf") and sibling.is_file():
                self.linked_slice = sibling
            self.slice_action.setText("같은 이름의 슬라이스 열기" if self.linked_slice else "슬라이스 선택")
            self.slice_action.setToolTip(str(self.linked_slice or ""))
            if plate is None:
                self.plate.clear()
            return
        self.slice = data
        self.slice_action.setToolTip("")
        self.plate.clear()
        self.plate.addItems([str(i) for i in data.plates])
        self.plate.setCurrentText(str(data.plate))
        self.plate.setEnabled(len(data.plates) > 1)
        if len(data.objects) > 1:
            self.obj.addItem("부품 선택", None)
        for key, name in data.objects.items():
            self.obj.addItem(f"{name}   ·   {key}" if len(data.objects) > 1 else name, key)
        if not data.objects:
            self.obj.addItem("전체 모델", "")
        self.obj.setEnabled(len(data.objects) > 1)
        image = G.QPixmap()
        if data.preview and image.loadFromData(data.preview, "PNG"):
            self.thumbnail.setPixmap(image.scaled(360, 360, C.Qt.KeepAspectRatio, C.Qt.SmoothTransformation))
        self.slice_info.setText(data.info)
        self.select_object()

    def open_result(self):
        path = Q.QFileDialog.getOpenFileName(
            self, "LayerFEA", "", "result.json (result.json)"
        )[0]
        if path:
            self.read(Path(path))

    def select_result(self, i):
        if i >= 0:
            self.read(Path(self.catalog.itemData(i)))

    def change_case(self, *_):
        if not hasattr(self, "raw"):
            return
        ix = self.mode.currentIndex()
        prefix = ["", "reverse_", "weak_"][ix]
        base = self.base
        rep = (
            base
            if ix == 0
            else (base["reverse"] if ix == 1 else base["weak_direction"]["case"])
        )
        self.report = rep
        self.m = self.raw.copy()
        if prefix:
            for k in ("u", "vm", "ratio", "normal", "shear", "bulk_ratio"):
                self.m[k] = self.raw[prefix + k]
            self.m.pop("stress", None)
        m = self.m
        forces = np.array(rep.get("patch_forces_N", [rep["force_N"]]))
        force = forces[np.linalg.norm(forces, axis=1).argmax()]
        i = rep["interface"]
        info = [
            "주 하중 XYZ   " + "  ".join(f"{v:.2f}" for v in force) + " N",
            f"최대 변위   {rep['max_displacement_mm']:.3g} mm    재료 지수   {rep['bulk_max_index']:.2f}",
        ]
        if i:
            info.append(
                f"층간 최대   {i['max_index']:.3f}     면적 P99   {i['area_p99_index']:.3f}"
            )
            info.append(
                "최대 위치   %d → %d층   ·   Z %.2f mm"
                % (*i["critical_layers"], i["critical_xyz_mm"][2])
            )
        if ix == 0 and base.get("snap"):
            snap = base["snap"]
            info.append(
                f"해제 {snap['travel_mm']:.2f} mm   ·   누름 {snap['press_N']:.2f} N"
            )
            info.append(f"최대 주인장 변형률   {snap['peak_tensile_strain_pct']:.3f}%")
        if i:
            if "over_limit_area_mm2" in i:
                info.append(
                    f"기준 이상 접합 면적 합   {i['over_limit_area_mm2']:.4g} mm²"
                )
            if i.get("near_constraints"):
                info.append("⚠ 고정면 또는 하중면에 인접한 최대값")
            if i.get("very_small_sample"):
                info.append("⚠ 매우 작은 면적의 최대값 · 격자 확인 필요")
        if rep.get("root"):
            info.append(f"뿌리 최대 등가 응력   {rep['root']['bulk_vm_MPa']:.2f} MPa")
        if rep.get("couple_Nmm"):
            info.append(f"모멘트   {np.linalg.norm(rep['couple_Nmm']):.2f} N·mm")
        info.append(f"접합 폭 가정   {base.get('neck', 1) * 100:g}%  ·  선형 해석")
        self.info.setText("\n".join(info))
        self.picktext.setText("우클릭으로 지점 확인")
        self.spots = []
        self.hotspots.clear()
        if len(m["ratio"]):
            XYZ = m["p"][m["bond"][:, 0]]
            distance = max(1.0, 2 * max(m["size"]))
            for j in np.argsort(-m["ratio"]):
                if all(np.linalg.norm(XYZ[j] - XYZ[h]) >= distance for h in self.spots):
                    self.spots.append(j)
                    self.hotspots.addItem(
                        f"층간 {len(self.spots)}위   ·   {m['pairs'][j, 0]}층   ·   {m['ratio'][j]:.3f}"
                    )
                    if len(self.spots) == 5:
                        break
        self.cut.blockSignals(True)
        self.cut.setValue(self.cut.maximum())
        self.cut.blockSignals(False)
        self.slider.setValue(self.cut.maximum())
        self.draw()

    def zoom_spot(self, i):
        if i < 0 or not self.spots:
            return
        j = self.spots[i]
        self.hotspots.setCurrentIndex(i)
        self.cut.setValue(int(self.m["pairs"][j, 0]))
        self.field.setCurrentIndex(0)
        self.focus.setChecked(True)
        self.scale.setCurrentIndex(0)
        pt = self.m["p"][self.m["bond"][j, 0]]
        self.picktext.setText(
            "XYZ  %.2f  %.2f  %.2f mm\n수직 %.3f  ·  전단 %.3f MPa"
            % (*pt, self.m["normal"][j], self.m["shear"][j])
        )
        self.draw()
        cam = self.ren.GetActiveCamera()
        cam.SetFocalPoint(*pt)
        cam.SetPosition(*(pt + [0, 0, 100]))
        cam.SetViewUp(0, 1, 0)
        cam.ParallelProjectionOn()
        cam.SetParallelScale(max(7, 4 * max(self.m["size"])))
        self.ren.ResetCameraClippingRange()
        self.vtk.GetRenderWindow().Render()

    def inspect(self, caller, event):
        if self.model_actor is None:
            return
        picker = vtk.vtkCellPicker()
        picker.PickFromListOn()
        picker.AddPickList(self.model_actor)
        picker.SetTolerance(0.0003)
        if not picker.Pick(*caller.GetEventPosition(), 0, self.ren):
            return
        i = picker.GetCellId()
        if i < 0:
            return
        e = int(self.poly.GetCellData().GetArray("element").GetTuple1(i))
        m = self.m
        pos = m["p"][m["t"][e]].mean(0)
        bond = scalar(m, 0)[e]
        mat = m["bulk_ratio"][e]
        self.picktext.setText(
            f"{m['layer'][e]}층    XYZ  {pos[0]:.2f}  {pos[1]:.2f}  {pos[2]:.2f} mm\n"
            f"von Mises   {m['vm'][e]:.4g} MPa   ·   점유율 {m['frac'][e].sum() * 100:.0f}%\n"
            f"안전율   재료 {display_factor(factor(mat))}   ·   층간 {display_factor(factor(bond))}\n"
            f"통합 안전율   {display_factor(factor(max(mat, bond)))}"
        )

    def read(self, path):
        try:
            if path.is_dir():
                path = next(
                    iter(sorted(path.glob("*/result.json"))), path / "result.json"
                )
            if (path.parent / "surface_fields.npy").exists():
                from realtime_viewer import Window as RoadWindow

                viewer = RoadWindow(path)
                self.road_windows.add(viewer)
                viewer.setAttribute(C.Qt.WA_DeleteOnClose)
                viewer.destroyed.connect(lambda: self.road_windows.discard(viewer))
                viewer.show()
                self.status.setText("해석 결과를 별도 3D 창에서 열었습니다.")
                return
            files = sorted(path.parent.parent.glob("*/result.json"))
            self.catalog.clear()
            for f in files:
                if (f.parent / "fields.npz").is_file():
                    self.catalog.addItem(f.parent.name, str(f))
            self.catalog.setVisible(self.catalog.count() > 1)
            self.catalog.setCurrentIndex(self.catalog.findData(str(path)))
            report = json.loads(path.read_text(encoding="utf8"))
            with np.load(path.with_name("fields.npz"), allow_pickle=False) as data:
                m = dict(data)
            self.loader.reset()
            self.raw = m
            self.base = report
            self.mode.blockSignals(True)
            self.mode.setCurrentIndex(0)
            self.mode.blockSignals(False)
            self.mode.setEnabled("weak_direction" in report and "weak_ratio" in m)
            self.mode.setVisible(self.mode.isEnabled())
            self.strip.show()
            self.tip.show()
            self.setWindowTitle("LayerFEA   /   " + path.parent.name)
            self.status.setText(
                f"{report['source'].get('printer_model', 'Bambu Studio')}    /    {report['layers']}개 층   ·   {report['elements']:,}요소"
            )
            self.travel.setText(str((report.get("snap") or {}).get("travel_mm", "")))
            opt = report.get("options", {})
            self.fix.setText(" ".join(opt.get("fix", [])))
            for widget, key in [
                (self.opposite, "opposite"),
                (self.rootbox, "root"),
                (self.fixture, "fixture_patch"),
            ]:
                widget.setText(" ".join(map(str, opt.get(key) or [])))
            self.probe.setText(" ".join(map(str, opt.get("probe") or [])))
            self.probe_side.setCurrentText(opt.get("probe_side") or "하중면과 같음")
            self.load.setCurrentText(opt.get("load", "Z+"))
            self.patch.setText(" ".join(map(str, opt.get("patch") or [])))
            self.bounds.setText(" ".join(map(str, opt.get("bounds") or [])))
            forces = np.asarray(report.get("patch_forces_N", [report["force_N"]]))
            self.force.setText(
                " ".join(map(str, forces[np.linalg.norm(forces, axis=1).argmax()]))
            )
            self.file.clear()
            self.slice = None
            self.plate.clear()
            self.plate.addItem(str(report["source"]["plate"]))
            self.obj.clear()
            self.obj.addItem(str(report["source"].get("object_id") or ""))
            for key, field in self.props.items():
                item = report["material"].get(key, report.get(key))
                if item is not None:
                    field.setText(str(item))
            self.cut.blockSignals(True)
            self.cut.setRange(int(m["layer"].min()), int(m["layer"].max()))
            self.cut.setValue(self.cut.maximum())
            self.cut.blockSignals(False)
            self.slider.blockSignals(True)
            self.slider.setRange(self.cut.minimum(), self.cut.maximum())
            self.slider.blockSignals(False)
            self.tabs.setCurrentIndex(0)
            self.stage.setCurrentIndex(1)
            self.change_case()
            self.fit()
        except Exception as exc:
            Q.QMessageBox.warning(self, "결과 읽기", str(exc))

    def large_mode(self, index):
        quick, precise = index == 0, index == 1
        self.fine_hint.setVisible(precise)
        self.quick_note.setVisible(quick)
        for field in (self.load, self.patch, self.opposite):
            field.setEnabled(not quick)
        for field in (
            self.fix,
            self.bounds,
            self.rootbox,
            self.travel,
            self.probe,
            self.probe_side,
            self.props["neck"],
        ):
            field.setEnabled(index == 2)
        if not hasattr(self, "resolution"):
            self.resolution = [("0.8", "6"), ("0.32", "8"), ("1", "10")]
        else:
            self.resolution[self.previous_method] = (self.props["pitch"].text(), self.props["sub"].text())
        self.previous_method = index
        for key, value in zip(("pitch", "sub"), self.resolution[index]):
            self.props[key].setText(value)

    def full_arguments(self):
        quick = self.method.currentIndex() == 0
        side = "Z+" if quick else self.load.currentText()
        if side not in ("Z-", "Z+"):
            raise ValueError(
                "정밀 해석의 하중면은 Z- 또는 Z+를 선택하세요. 힘은 XYZ 방향으로 줄 수 있습니다."
            )

        def numbers(field, n):
            result = list(map(float, field.text().split()))
            if len(result) != n or not np.isfinite(result).all():
                raise ValueError(f"수치 {n}개를 입력하세요.")
            return result

        fixture = (
            numbers(self.fixture, 6)
            if self.fixture.text().strip()
            else [-1e6, -1e6, 0, 1e6, 1e6, 0]
        )
        forces = [numbers(self.force, 3)]
        patch = numbers(self.patch, 6) if not quick and self.patch.text().strip() else None
        loads = [dict(side=side, box=patch)]
        if not quick and self.opposite.text().strip():
            if not patch:
                raise ValueError(
                    "비틀림은 하중 범위와 반대 하중 범위를 모두 입력하세요."
                )
            loads.append(dict(side=side, box=numbers(self.opposite, 6)))
            forces.append([-v for v in forces[0]])
        props = {
            k: float(w.text())
            for k, w in self.props.items()
            if k not in ("sub", "pitch", "neck")
        }
        spec = dict(
            fix=[dict(box=fixture)],
            loads=loads,
            cases=dict(load=forces),
            material=props,
        )
        self.settings = C.QTemporaryFile(self)
        if not self.settings.open():
            raise OSError(self.settings.errorString())
        self.settings.write(json.dumps(spec, allow_nan=False).encode())
        self.settings.close()
        args = [
            str(HERE / "layerfea.py"),
            "full",
            self.file.text(),
            self.settings.fileName(),
            "--plate",
            self.plate.currentText(),
            "--pitch",
            str(float(self.props["pitch"].text())),
            "--sub",
            str(int(self.props["sub"].text())),
            "-o",
            str(self.out),
        ]
        if quick:
            args[:2] = [str(HERE / "quick_slice.py")]
        if self.obj.currentData():
            args += ["--object-id", self.obj.currentData()]
        return args

    def solve(self):
        if not Path(self.file.text()).is_file():
            self.pick()
        if not self.slice or self.obj.currentData() is None or not Path(self.file.text()).is_file():
            return
        root = Q.QFileDialog.getExistingDirectory(self, "새 결과 폴더를 만들 위치")
        if not root:
            return
        self.out = Path(root) / ("LayerFEA-" + uuid.uuid4().hex[:8])
        args = [
            str(HERE / "layerfea.py"),
            "solve",
            self.file.text(),
            "--plate",
            self.plate.currentText(),
            "--fix",
            *self.fix.text().split(),
            "--load",
            self.load.currentText(),
            "--force",
            *self.force.text().split(),
            "-o",
            str(self.out),
        ]
        if self.probe_side.currentIndex() > 0:
            args += ["--probe-side", self.probe_side.currentText()]
        for k, w in [
            ("fixture-patch", self.fixture),
            ("opposite", self.opposite),
            ("root", self.rootbox),
            ("travel", self.travel),
            ("probe", self.probe),
            ("bounds", self.bounds),
            ("patch", self.patch),
            *self.props.items(),
        ]:
            if w.text().strip():
                args += ["--" + k, *w.text().split()]
        if self.obj.currentData():
            args += ["--object-id", self.obj.currentData()]
        if self.method.currentIndex() != 2:
            try:
                args = self.full_arguments()
            except (ValueError, OSError) as exc:
                Q.QMessageBox.warning(self, "해석 조건", str(exc))
                return
        self.launch(args)

    def launch(self, args):
        if self.job and self.job.state() != C.QProcess.NotRunning:
            return
        self.job = C.QProcess(self)
        self.job.finished.connect(self.done)
        self.job.errorOccurred.connect(self.problem)
        self.run.setEnabled(False)
        self.slice_action.setEnabled(False)
        self.plate.setEnabled(False)
        self.obj.setEnabled(False)
        self.status.setText("해석 중입니다. 완료 시 결과가 열립니다.")
        interpreter = Path(sys.executable)
        if os.name == "nt" and interpreter.with_name("pythonw.exe").exists():
            interpreter = interpreter.with_name("pythonw.exe")
        self.job.start(str(interpreter), args)

    def unlock(self):
        self.run.setEnabled(True)
        self.slice_action.setEnabled(True)
        self.plate.setEnabled(self.plate.count() > 1)
        self.obj.setEnabled(self.obj.count() > 1)

    def problem(self, *_):
        self.unlock()
        self.status.setText(self.job.errorString())

    def done(self, code, *_):
        self.unlock()
        if code:
            ev = self.out / "event.json"
            msg = json.loads(ev.read_text(encoding="utf8")) if ev.is_file() else {}
            text = (msg.get("cases") or [msg])[0].get("detail") or bytes(
                self.job.readAllStandardError()
            ).decode("utf8", "replace")
            self.status.setText("해석 실패")
            Q.QMessageBox.warning(
                self, "해석 실패", text or "입력한 범위와 단위를 확인하세요."
            )
        else:
            self.read(
                self.out
                if (self.out / "surface.json").exists()
                else self.out / "result.json"
            )

    def find_peak(self):
        if self.m is None:
            return
        m = self.m
        k = self.field.currentIndex()
        demand = scalar(m, k)
        i = int(np.argmin(demand) if k >= 8 else np.argmax(demand))
        xyz = m["p"][m["t"][i]].mean(0)
        z = int(m["layer"][i])
        if not self.loader.active:
            self.cut.setValue(z)
        cam = self.ren.GetActiveCamera()
        cam.SetFocalPoint(*xyz)
        cam.SetPosition(*(xyz + [0, 0, 100]))
        cam.SetViewUp(0, 1, 0)
        cam.ParallelProjectionOn()
        cam.SetParallelScale(
            max(
                5 * max(m["size"]),
                min(12, np.linalg.norm(np.ptp(m["p"], axis=0)) * 0.35),
            )
        )
        self.picktext.setText(
            f"{z}층   ·   XYZ  %.2f  %.2f  %.2f mm\n" % tuple(xyz)
            + f"{self.field.currentText()}   {display_factor(demand[i])}"
        )
        self.draw()

    def update_metrics(self):
        m = self.m
        vm = float(m["vm"].max())
        limit = self.base["material"]["bulk"]
        bond = float(m["ratio"].max(initial=0))
        motion = np.linalg.norm(m["u"], axis=1).max()
        self.strip.refresh(
            self.field.currentIndex(), vm, limit, bond, motion, bool(len(m["ratio"]))
        )
        k = self.field.currentIndex()
        self.scale_note.setText(
            f"재료 기준 {limit:g} MPa   ·   안전율 1 미만은 기준 초과"
            if k >= 8
            else "청록은 고정면, 주황은 하중면입니다."
            if k == 6
            else "청록 윤곽은 고정면, 주황 윤곽은 하중면입니다."
        )
        self.autoscale.setEnabled(k in (0, 7))
        self.peak_button.setEnabled(
            k not in (5, 6) and (bool(len(m["ratio"])) or k not in (0, 1, 2, 10))
        )
        self.peak_button.setText("최소점 확대" if k >= 8 else "최대점 확대")

    def critical(self):
        if self.m is not None and self.spots:
            self.zoom_spot(0)

    def full_view(self):
        self.cut.setValue(self.cut.maximum())
        self.fit()

    def fit(self):
        cam = self.ren.GetActiveCamera()
        cam.SetPosition(1.25, -0.85, 0.68)
        cam.SetFocalPoint(0, 0, 0)
        cam.SetViewUp(0, 0, 1)
        cam.ParallelProjectionOn()
        self.ren.ResetCamera()
        if self.model_actor is not None:
            direction = np.array(cam.GetDirectionOfProjection())
            right = np.cross(direction, cam.GetViewUp())
            right /= np.linalg.norm(right)
            up = np.cross(right, direction)
            extent = (
                self.m["p"]
                + float(self.scale.currentText()) * self.m["u"]
                - cam.GetFocalPoint()
            )
            aspect = self.vtk.width() / max(1, self.vtk.height())
            size = max(
                np.max(abs(extent @ up)), np.max(abs(extent @ right)) / max(0.1, aspect)
            )
            if size > 0:
                cam.SetParallelScale(size * 1.23)
                self.ren.ResetCameraClippingRange()
        self.vtk.GetRenderWindow().Render()

    def draw(self, *_):
        if self.m is None:
            return
        m = self.m
        k = self.field.currentIndex()
        scale = float(self.scale.currentText())
        self.update_metrics()
        poly = surface(m, k, self.cut.value(), scale)
        self.ren.RemoveAllViewProps()
        lut = vtk.vtkColorTransferFunction()
        self.ramp.setVisible(k != 6)
        hi = max(poly.GetScalarRange()[1], 1e-8)
        if k == 6:
            for i, col in enumerate(
                [(0.49, 0.57, 0.65), (0.08, 0.93, 0.77), (1.0, 0.48, 0.16)]
            ):
                lut.AddRGBPoint(i, *col)
        else:
            if k == 5 or (k in [0, 7] and not self.autoscale.isChecked()):
                hi = 1.0
            if k >= 8:
                hi = 3.0
                stops = [
                    (0, (0.95, 0.11, 0.14)),
                    (0.29, (1, 0.28, 0.12)),
                    (1 / 3, (1, 0.76, 0.16)),
                    (2 / 3, (0.14, 0.86, 0.69)),
                    (1, (0.11, 0.37, 0.87)),
                ]
            else:
                stops = [
                    (0, (0.1, 0.27, 0.56)),
                    (0.2, (0.04, 0.68, 0.78)),
                    (0.5, (0.45, 0.87, 0.66)),
                    (0.75, (1, 0.83, 0.34)),
                    (1, (1, 0.22, 0.16)),
                ]
            for fraction, col in stops:
                lut.AddRGBPoint(fraction * hi, *col)
            ticks = (
                ["0", "1", "2", "3+"]
                if k >= 8
                else [f"{v:.3g}" for v in np.linspace(0, hi, 6)]
            )
            title = FIELDS[k] + ("    /    낮을수록 위험" if k >= 8 else "")
            self.ramp.set_scale(title, stops, ticks)
        mapper = vtk.vtkPolyDataMapper()
        mapper.SetInputData(poly)
        mapper.SetLookupTable(lut)
        mapper.UseLookupTableScalarRangeOn()
        mapper.SetScalarModeToUseCellData()
        actor = vtk.vtkActor()
        actor.SetMapper(mapper)
        actor.GetProperty().SetAmbient(0.64)
        actor.GetProperty().SetDiffuse(0.36)
        self.ren.AddActor(actor)
        self.poly = poly
        self.model_actor = actor
        # Show applied forces at their own patches, including opposite forces in a couple.
        if "load_masks" in m:
            patches = m["load_masks"]
        else:
            patches = [m["loaded"]]
        forces = self.report.get("patch_forces_N", [self.report["force_N"]])
        for mask, force in zip(patches, forces):
            mag = np.linalg.norm(force)
            if not mag or not mask.any():
                continue
            start = np.asarray(
                self.report.get("location", m["p"][m["q"][mask]].mean(axis=(0, 1)))
            )
            if (
                start[2]
                > m["p"][m["t"][m["layer"] <= self.cut.value(), 4], 2].max() + 1e-5
            ):
                continue
            direction = np.array(force) / mag
            length = 0.17 * np.linalg.norm(np.ptp(m["p"], axis=0))
            arrow = vtk.vtkArrowSource()
            trans = vtk.vtkTransform()
            trans.Translate(*(start - direction * length))
            angle = np.degrees(np.arccos(np.clip(direction[0], -1, 1)))
            axis = np.cross([1.0, 0, 0], direction)
            trans.RotateWXYZ(
                angle, *(axis if np.linalg.norm(axis) > 1e-9 else [0, 0, 1])
            )
            trans.Scale(length, length, length)
            mapper = vtk.vtkPolyDataMapper()
            mapper.SetInputConnection(arrow.GetOutputPort())
            pointer = vtk.vtkActor()
            pointer.SetMapper(mapper)
            pointer.SetUserTransform(trans)
            pointer.GetProperty().SetColor(1.0, 0.79, 0.25)
            pointer.PickableOff()
            self.ren.AddActor(pointer)
        if self.focus.isChecked() and k not in (5, 6):
            values = scalar(m, k)
            ix = int(np.argmin(values) if k >= 8 else np.argmax(values))
            pos = (m["p"][m["t"][ix]] + scale * m["u"][m["t"][ix]]).mean(axis=0)
            if k == 0 and self.spots:
                node = m["bond"][self.spots[max(0, self.hotspots.currentIndex())], 0]
                pos = m["p"][node] + scale * m["u"][node]
            if (
                pos[2]
                <= m["p"][m["t"][m["layer"] <= self.cut.value(), 4], 2].max() + 1e-6
            ):
                src = vtk.vtkSphereSource()
                src.SetCenter(*pos)
                src.SetRadius(
                    min(
                        max(0.08, np.linalg.norm(np.ptp(m["p"], axis=0)) * 0.014),
                        max(1.0, max(m["size"]) * 0.7),
                    )
                )
                marker = vtk.vtkPolyDataMapper()
                marker.SetInputConnection(src.GetOutputPort())
                dot = vtk.vtkActor()
                dot.SetMapper(marker)
                dot.GetProperty().SetColor(1, 0.1, 0.53)
                dot.GetProperty().SetRepresentationToWireframe()
                self.ren.AddActor(dot)
        if k != 6:
            for mask, color in (
                (m["fixed"], (0.14, 0.96, 0.9)),
                (m["loaded"], (1.0, 0.60, 0.12)),
            ):
                ids = np.flatnonzero(
                    mask & (m["layer"][m["owner"]] <= self.cut.value())
                )
                if not len(ids):
                    continue
                # A thin outline keeps stress colors visible at the loaded and fixed faces.
                subset = vtk.vtkPolyData()
                subset.SetPoints(poly.GetPoints())
                cells = vtk.vtkCellArray()
                cells.SetData(
                    numpy_to_vtkIdTypeArray(
                        np.arange(len(ids) + 1, dtype=np.int64) * 4, deep=True
                    ),
                    numpy_to_vtkIdTypeArray(
                        m["q"][ids].astype(np.int64).ravel(), deep=True
                    ),
                )
                subset.SetPolys(cells)
                edges = vtk.vtkFeatureEdges()
                edges.SetInputData(subset)
                edges.FeatureEdgesOff()
                edges.NonManifoldEdgesOff()
                edges.ManifoldEdgesOff()
                edges.BoundaryEdgesOn()
                edge_map = vtk.vtkPolyDataMapper()
                edge_map.SetInputConnection(edges.GetOutputPort())
                edge_map.ScalarVisibilityOff()
                edge_actor = vtk.vtkActor()
                edge_actor.SetMapper(edge_map)
                edge_actor.GetProperty().SetColor(*color)
                edge_actor.GetProperty().SetLineWidth(2)
                edge_actor.GetProperty().LightingOff()
                edge_actor.PickableOff()
                self.ren.AddActor(edge_actor)
        self.ren.ResetCameraClippingRange()
        self.vtk.GetRenderWindow().Render()

    def closeEvent(self, event):
        if self.job and self.job.state() != C.QProcess.NotRunning:
            event.ignore()
            self.status.setText("해석이 끝난 후 닫을 수 있습니다.")
            return
        self.loader.shutdown()
        self.vtk.Finalize()
        super().closeEvent(event)


def open_path(path=None):
    if path and path.suffix.lower() in SLICE_SUFFIXES and not path.is_dir():
        window = Window()
        window.open_slice(path)
        return window
    if path and (
        (path.is_file() and (path.parent / "surface_fields.npy").exists())
        or (
            path.is_dir()
            and ((path / "surface.json").exists() or any(path.glob("*/surface.json")))
        )
    ):
        from realtime_viewer import Window as RoadWindow

        window = RoadWindow(path)
    else:
        window = Window()
        if path:
            window.read(path)
    return window


if __name__ == "__main__":
    app = create_app()
    window = open_path(Path(sys.argv[1]) if len(sys.argv) > 1 else None)
    window.show()
    sys.exit(app.exec())
