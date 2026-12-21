"""Desktop tool and 3D result viewer. Double-click or pass a result.json path."""

import json
import os
import sys
import uuid
from pathlib import Path

import numpy as np
import vtk
from PySide6 import QtCore as C
from PySide6 import QtWidgets as Q
from vtk.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray
from vtkmodules.qt.QVTKRenderWindowInteractor import QVTKRenderWindowInteractor

HERE = Path(__file__).resolve().parent
FIELDS = [
    "층간 파손 지수",
    "층간 인장 응력  ·  MPa",
    "층간 전단 응력  ·  MPa",
    "재료 등가 응력  ·  MPa",
    "변위  ·  mm",
    "압출선 점유율",
    "고정면과 하중면",
]
UNITS = [
    "Bond index",
    "Opening (MPa)",
    "Shear (MPa)",
    "von Mises (MPa)",
    "Motion (mm)",
    "Fill",
    "Boundary",
]
SIDES = ["X-", "X+", "Y-", "Y+", "Z-", "Z+"]


def scalar(m, k):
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
    if k == 6:
        values = (m["fixed"].astype(float) + m["loaded"] * 2)[active]
    else:
        data = scalar(m, k)
        values = data[m["owner"][active]]
    if cut < m["layer"].max():
        cap = m["layer"] == cut
        outer = m["owner"][m["side"] == 1]
        cap[outer] = False
        quads = np.vstack((quads, m["t"][cap, 4:]))
        values = np.r_[values, np.zeros(cap.sum()) if k == 6 else data[cap]]
    poly = vtk.vtkPolyData()
    pts = vtk.vtkPoints()
    pts.SetData(numpy_to_vtk(np.ascontiguousarray(points), deep=True))
    poly.SetPoints(pts)
    cells = vtk.vtkCellArray()
    cells.SetData(
        numpy_to_vtkIdTypeArray(np.arange(len(quads) + 1, dtype=np.int64) * 4, deep=True),
        numpy_to_vtkIdTypeArray(quads.ravel().astype(np.int64), deep=True),
    )
    poly.SetPolys(cells)
    poly.GetCellData().SetScalars(numpy_to_vtk(np.ascontiguousarray(values), deep=True))
    return poly


def combo(items, start=0):
    widget = Q.QComboBox()
    widget.addItems(items)
    widget.setCurrentIndex(start)
    return widget


class Window(Q.QMainWindow):
    def __init__(self):
        super().__init__()
        self.m = self.report = self.job = None
        self.resize(1280, 855)
        self.setWindowTitle("LayerFEA    ·    적층 출력물 해석")
        host = Q.QWidget()
        row = Q.QHBoxLayout(host)
        self.setCentralWidget(host)
        form = Q.QWidget()
        bar = Q.QVBoxLayout(form)
        scroll = Q.QScrollArea()
        scroll.setWidget(form)
        scroll.setWidgetResizable(True)
        scroll.setFixedWidth(360)
        row.addWidget(scroll)
        self.setStyleSheet("""
        QWidget {background:#101a29; color:#dfebf2; font: 10pt 'Malgun Gothic'}
        QLineEdit,QSpinBox,QComboBox,QPushButton {border:1px solid #344c60; padding:5px; background:#1b2c40; border-radius:4px}
        QPushButton:hover {background:#235071} QPushButton:disabled {color:#688298}
        QLabel#header {font:bold 19pt 'Segoe UI';color:#63e5ca}
        QPushButton#run {background:#15b399;color:#071e25;font-weight:bold}
        QGroupBox {padding-top:17px;margin-top:7px;border:1px solid #30495d}
        QGroupBox::title {subcontrol-origin:margin;left:9px;color:#73dece}
        """)
        title = Q.QLabel("LayerFEA")
        title.setObjectName("header")
        bar.addWidget(title)
        self.status = Q.QLabel("Bambu Studio에서 내보낸 슬라이스 또는 저장된 해석 결과를 여세요.")
        self.status.setWordWrap(True)
        bar.addWidget(self.status)
        btn = Q.QPushButton("저장한 결과 열기  ·  result.json")
        btn.clicked.connect(self.open_result)
        bar.addWidget(btn)
        self.info = Q.QLabel("")
        self.info.setWordWrap(True)
        self.info.setTextInteractionFlags(C.Qt.TextSelectableByMouse)
        bar.addWidget(self.info)
        self.field = combo(FIELDS)
        bar.addWidget(self.field)
        options = Q.QFormLayout()
        bar.addLayout(options)
        self.cut = Q.QSpinBox()
        self.cut.setRange(1, 1)
        options.addRow("마지막 표시 층", self.cut)
        self.scale = combo(["0", "1", "5", "10", "25", "50"])
        options.addRow("변형 배율", self.scale)
        jump = Q.QPushButton("최대 지수 층에서 자르기")
        jump.clicked.connect(self.critical)
        bar.addWidget(jump)
        self.focus = Q.QCheckBox("최대 층간 지수 위치 표시")
        self.focus.setChecked(True)
        bar.addWidget(self.focus)
        self.field.currentIndexChanged.connect(self.draw)
        self.scale.currentIndexChanged.connect(self.draw)
        self.cut.valueChanged.connect(self.draw)
        self.focus.toggled.connect(self.draw)
        fit = Q.QPushButton("3D 보기 초기화")
        fit.clicked.connect(self.fit)
        bar.addWidget(fit)
        text = Q.QLabel(
            "층간 지수는 요소에 닿는 접합점의 최대값입니다. 1 이상은 입력한 강도 기준 초과입니다."
        )
        text.setWordWrap(True)
        bar.addWidget(text)
        panel = Q.QGroupBox("새 해석  /  베드 좌표 mm")
        bar.addWidget(panel)
        layout = Q.QFormLayout(panel)
        file = Q.QPushButton("슬라이스 선택")
        file.clicked.connect(self.pick)
        self.file = Q.QLineEdit()
        layout.addRow(file, self.file)
        self.plate = Q.QSpinBox()
        self.plate.setRange(1, 999)
        layout.addRow("플레이트", self.plate)
        self.obj = Q.QLineEdit()
        self.obj.setPlaceholderText("한 부품이면 비움")
        layout.addRow("OBJECT_ID", self.obj)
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
        hint = Q.QLabel(
            "영역과 범위는 최소 X Y Z, 최대 X Y Z 순서입니다. 고정면은 X- Y+ Z-처럼 공백으로 구분합니다. 가장 바깥 평면을 선택합니다."
        )
        hint.setWordWrap(True)
        layout.addRow(hint)
        self.props = {}
        for name, label, value in [
            ("pitch", "격자 간격 mm", 1),
            ("sub", "세부 표본 수", 10),
            ("neck", "접합 폭 비율", 0.8),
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
        self.run = Q.QPushButton("해석 실행")
        self.run.setObjectName("run")
        self.run.clicked.connect(self.solve)
        bar.addWidget(self.run)
        bar.addStretch()
        self.vtk = QVTKRenderWindowInteractor(host)
        row.addWidget(self.vtk, 1)
        self.ren = vtk.vtkRenderer()
        self.ren.SetBackground(0.045, 0.085, 0.135)
        self.vtk.GetRenderWindow().AddRenderer(self.ren)
        self.vtk.SetInteractorStyle(vtk.vtkInteractorStyleTrackballCamera())
        self.vtk.Initialize()
        self.axes = vtk.vtkOrientationMarkerWidget()
        self.axes.SetOrientationMarker(vtk.vtkAxesActor())
        self.axes.SetInteractor(self.vtk.GetRenderWindow().GetInteractor())
        self.axes.SetViewport(0.01, 0.01, 0.17, 0.17)
        self.axes.SetEnabled(1)
        self.axes.InteractiveOff()

    def pick(self):
        src = Q.QFileDialog.getOpenFileName(
            self, "Bambu Studio", "", "Sliced (*.gcode.3mf *.gcode)"
        )[0]
        if src:
            self.file.setText(src)

    def open_result(self):
        path = Q.QFileDialog.getOpenFileName(self, "LayerFEA", "", "result.json (result.json)")[0]
        if path:
            self.read(Path(path))

    def read(self, path):
        try:
            report = json.loads(path.read_text(encoding="utf8"))
            with np.load(path.with_name("fields.npz"), allow_pickle=False) as data:
                m = dict(data)
            self.report = report
            self.m = m
            self.status.setText(
                f"{report['source'].get('printer_model', 'Bambu Studio')}    /    {report['layers']}개 층   ·   {report['elements']:,}요소"
            )
            i = report["interface"]
            txt = f"최대 변위   {report['max_displacement_mm']:.4g} mm\n"
            if i:
                txt += f"층간 최대 지수   {i['max_index']:.3f}   /   면적 P99   {i['area_p99_index']:.3f}\n"
                txt += "최대 위치   %d → %d층   ·   Z %.2f mm" % (
                    *i["critical_layers"],
                    i["critical_xyz_mm"][2],
                )
            self.info.setText(txt)
            opt = report.get("options", {})
            self.fix.setText(" ".join(opt.get("fix", [])))
            self.load.setCurrentText(opt.get("load", "Z+"))
            self.patch.setText(" ".join(map(str, opt.get("patch") or [])))
            self.bounds.setText(" ".join(map(str, opt.get("bounds") or [])))
            self.force.setText(" ".join(map(str, report["force_N"])))
            self.file.clear()
            self.plate.setValue(int(report["source"]["plate"]))
            self.obj.setText(str(report["source"].get("object_id") or ""))
            for key, field in self.props.items():
                item = report["material"].get(key, report.get(key))
                if item is not None:
                    field.setText(str(item))
            self.cut.blockSignals(True)
            self.cut.setRange(int(m["layer"].min()), int(m["layer"].max()))
            self.cut.setValue(self.cut.maximum())
            self.cut.blockSignals(False)
            self.draw()
            self.fit()
        except Exception as exc:
            Q.QMessageBox.warning(self, "결과 읽기", str(exc))

    def solve(self):
        if not Path(self.file.text()).is_file():
            self.pick()
        if not Path(self.file.text()).is_file():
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
            str(self.plate.value()),
            "--fix",
            *self.fix.text().split(),
            "--load",
            self.load.currentText(),
            "--force",
            *self.force.text().split(),
            "-o",
            str(self.out),
        ]
        for k, w in [
            ("object-id", self.obj),
            ("bounds", self.bounds),
            ("patch", self.patch),
            *self.props.items(),
        ]:
            if w.text().strip():
                args += ["--" + k, *w.text().split()]
        self.job = C.QProcess(self)
        self.job.finished.connect(self.done)
        self.job.errorOccurred.connect(self.problem)
        self.run.setEnabled(False)
        self.status.setText("해석 중입니다. 완료 시 결과가 열립니다.")
        interpreter = Path(sys.executable)
        if os.name == "nt" and interpreter.with_name("pythonw.exe").exists():
            interpreter = interpreter.with_name("pythonw.exe")
        self.job.start(str(interpreter), args)

    def problem(self, *_):
        self.run.setEnabled(True)
        self.status.setText(self.job.errorString())

    def done(self, code, *_):
        self.run.setEnabled(True)
        if code:
            ev = self.out / "event.json"
            msg = json.loads(ev.read_text(encoding="utf8")) if ev.is_file() else {}
            text = (msg.get("cases") or [msg])[0].get("detail") or bytes(
                self.job.readAllStandardError()
            ).decode("utf8", "replace")
            self.status.setText("해석 실패")
            Q.QMessageBox.warning(self, "해석 실패", text or "입력한 범위와 단위를 확인하세요.")
        else:
            self.read(self.out / "result.json")

    def critical(self):
        if not self.report or not self.report["interface"]:
            return
        self.cut.setValue(self.report["interface"]["critical_layers"][0])
        self.field.setCurrentIndex(0)
        self.focus.setChecked(True)
        self.scale.setCurrentIndex(0)
        cam = self.ren.GetActiveCamera()
        cam.SetFocalPoint(0, 0, 0)
        cam.SetPosition(0, 0, 1)
        cam.SetViewUp(0, 1, 0)
        cam.ParallelProjectionOn()
        self.ren.ResetCamera()
        self.vtk.GetRenderWindow().Render()

    def fit(self):
        cam = self.ren.GetActiveCamera()
        cam.SetPosition(1.25, -0.85, 0.68)
        cam.SetFocalPoint(0, 0, 0)
        cam.SetViewUp(0, 0, 1)
        cam.ParallelProjectionOn()
        self.ren.ResetCamera()
        self.vtk.GetRenderWindow().Render()

    def draw(self, *_):
        if self.m is None:
            return
        m = self.m
        k = self.field.currentIndex()
        scale = float(self.scale.currentText())
        poly = surface(m, k, self.cut.value(), scale)
        self.ren.RemoveAllViewProps()
        lut = vtk.vtkColorTransferFunction()
        hi = max(poly.GetScalarRange()[1], 1e-8)
        if k == 6:
            for i, col in enumerate([(0.49, 0.57, 0.65), (0.08, 0.93, 0.77), (1.0, 0.48, 0.16)]):
                lut.AddRGBPoint(i, *col)
        else:
            if k in [0, 5]:
                hi = 1.0
            for fraction, col in [
                (0, (0.1, 0.27, 0.56)),
                (0.2, (0.04, 0.68, 0.78)),
                (0.5, (0.45, 0.87, 0.66)),
                (0.75, (1.0, 0.83, 0.34)),
                (1, (1.0, 0.22, 0.16)),
            ]:
                lut.AddRGBPoint(fraction * hi, *col)
            legend = vtk.vtkScalarBarActor()
            legend.SetLookupTable(lut)
            legend.SetTitle(UNITS[k])
            legend.SetPosition(0.82, 0.15)
            legend.SetWidth(0.16)
            legend.SetHeight(0.65)
            legend.SetNumberOfLabels(6)
            legend.SetLabelFormat("%.3g")
            self.ren.AddActor2D(legend)
        mapper = vtk.vtkPolyDataMapper()
        mapper.SetInputData(poly)
        mapper.SetLookupTable(lut)
        mapper.UseLookupTableScalarRangeOn()
        mapper.SetScalarModeToUseCellData()
        actor = vtk.vtkActor()
        actor.SetMapper(mapper)
        actor.GetProperty().SetAmbient(0.42)
        actor.GetProperty().SetDiffuse(0.58)
        self.ren.AddActor(actor)
        if self.focus.isChecked() and len(m["ratio"]):
            node = m["bond"][m["ratio"].argmax(), 0]
            if m["p"][node, 2] <= m["p"][m["t"][m["layer"] <= self.cut.value(), 4], 2].max() + 1e-6:
                pos = m["p"][node] + scale * m["u"][node]
                src = vtk.vtkSphereSource()
                src.SetCenter(*pos)
                src.SetRadius(np.linalg.norm(np.ptp(m["p"], axis=0)) * 0.024)
                marker = vtk.vtkPolyDataMapper()
                marker.SetInputConnection(src.GetOutputPort())
                dot = vtk.vtkActor()
                dot.SetMapper(marker)
                dot.GetProperty().SetColor(1, 0.1, 0.53)
                dot.GetProperty().SetRepresentationToWireframe()
                self.ren.AddActor(dot)
        self.ren.ResetCameraClippingRange()
        self.vtk.GetRenderWindow().Render()

    def closeEvent(self, event):
        if self.job and self.job.state() != C.QProcess.NotRunning:
            event.ignore()
            self.status.setText("해석이 끝난 후 닫을 수 있습니다.")
            return
        self.vtk.Finalize()
        super().closeEvent(event)


if __name__ == "__main__":
    app = Q.QApplication(sys.argv)
    window = Window()
    window.show()
    if len(sys.argv) > 1:
        window.read(Path(sys.argv[1]))
    sys.exit(app.exec())
