from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
from pathlib import Path

os.environ.setdefault("QT_API", "pyqt5")

import numpy as np
import pandas as pd
import vtk
import yaml
from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtWidgets import (
    QApplication,
    QButtonGroup,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QSlider,
    QVBoxLayout,
    QWidget,
)
from vtk.util.numpy_support import numpy_to_vtk, vtk_to_numpy
from vtkmodules.qt.QVTKRenderWindowInteractor import QVTKRenderWindowInteractor

from .project_paths import REFERENCE_COORDINATE_FILE, dataset_root, output_folder
from .visualize_xpbd import _clipped_mesh_actor, _korean_font
from .vtk_loader import grid_points_m, load_reference_points, read_unstructured_grid, result_path

MODULI = (206, 268, 350, 680, 1640)
PRESSURES = (20, 30, 35)
COLOR_MAX_FLOOR_MM = 3.0
COLOR_MAX_CEILING_MM = 8.0
QSS = """
QMainWindow, QWidget { background: #0b1220; color: #e8eef8; font-family: 'Malgun Gothic'; }
QLabel { color: #e8eef8; }
QLabel[muted="true"] { color: #93a0b5; font-size: 12px; }
QComboBox, QLineEdit {
  background: #182234; color: #e8eef8; border: 1px solid #243044; border-radius: 8px; padding: 6px 8px;
}
QPushButton {
  background: #182234; color: #e8eef8; border: 1px solid #243044; border-radius: 10px; padding: 10px 12px;
}
QPushButton:checked, QPushButton#primary { background: #3d7eff; border: 0; font-weight: 700; }
QFrame#card { background: #121a2b; border: 1px solid #243044; border-radius: 14px; }
QSlider::groove:horizontal { height: 6px; background: #243044; border-radius: 3px; }
QSlider::handle:horizontal { width: 16px; margin: -6px 0; background: #3d7eff; border-radius: 8px; }
"""


def _surface(grid: vtk.vtkUnstructuredGrid) -> vtk.vtkPolyData:
    geometry = vtk.vtkDataSetSurfaceFilter()
    geometry.SetInputData(grid)
    geometry.Update()
    return geometry.GetOutput()


def _color_displacement(grid: vtk.vtkUnstructuredGrid, rest_m: np.ndarray) -> None:
    points_m = grid_points_m(grid)
    magnitude_mm = np.linalg.norm(points_m - rest_m, axis=1) * 1.0e3
    array = numpy_to_vtk(magnitude_mm, deep=True)
    array.SetName("Displacement_mm")
    grid.GetPointData().AddArray(array)
    grid.GetPointData().SetActiveScalars("Displacement_mm")


class PulseWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("폐동맥 변형 보기")
        self.resize(1440, 900)
        self.code_root = Path(__file__).resolve().parents[1]
        self.config_path = self.code_root / "config.yaml"
        self.config = yaml.safe_load(self.config_path.read_text(encoding="utf-8"))
        self.data_root = dataset_root(self.config_path, self.config)
        self.stage_root = output_folder(self.config_path, self.config, "stages")
        self.vtk_out = output_folder(self.config_path, self.config, "vtk")
        self.patient_id = 1
        self.modulus = 206
        self.pressure = 20
        self.mode = "fem"
        self.cache: dict = {}
        self.rms_cache: dict = {}
        self.fem_poly = None
        self.xpbd_poly = None
        self.fem_grid = None
        self.xpbd_grid = None
        self.busy_condition = None
        self._pending_result = None
        self.rest_m = self._load_rest(1)
        self.patients = self._load_patients()
        self._build_ui()
        self._build_vtk()
        QTimer.singleShot(0, lambda: self.reload(reset_camera=True))
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._poll_compute)
        self.timer.start(250)

    def _load_rest(self, patient_id: int) -> np.ndarray:
        return load_reference_points(self.data_root / REFERENCE_COORDINATE_FILE, patient_id)

    def _load_patients(self) -> list[dict]:
        table = pd.read_excel(self.data_root / "05_환자특성_60명" / "Patient_Characteristics.xlsx")
        rows = []
        for _, row in table.iterrows():
            ident = int(str(row["patient"]).replace("Patient", ""))
            rows.append(
                {
                    "id": ident,
                    "sex": str(row["sex"]).lower(),
                    "age": int(round(float(row["age in cmr"]))),
                }
            )
        return rows

    def _build_ui(self) -> None:
        root = QWidget()
        self.setCentralWidget(root)
        layout = QHBoxLayout(root)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(12)

        left = QWidget()
        left.setFixedWidth(320)
        left_l = QVBoxLayout(left)
        title = QLabel("이 환자의 폐동맥이\n단단할 때 / 압력이 높을 때\n어떻게 달라지는지 봅니다")
        title.setWordWrap(True)
        title.setStyleSheet("font-size: 22px; font-weight: 700;")
        lead = QLabel(
            "오른쪽에서 강성과 압력을 고릅니다.\n"
            "정답(FEM)은 이미 있는 파일입니다. 우리 계산(XPBD)은 같은 조건을 우리가 다시 푼 결과입니다."
        )
        lead.setProperty("muted", True)
        lead.setWordWrap(True)
        left_l.addWidget(title)
        left_l.addWidget(lead)

        left_l.addWidget(QLabel("1. 환자 선택"))
        self.patient_box = QComboBox()
        for row in self.patients:
            sex = "F" if row["sex"] == "f" else "M"
            self.patient_box.addItem(f"환자 {row['id']:02d}  |  {sex}  |  {row['age']}Y", row["id"])
        self.patient_box.currentIndexChanged.connect(self._on_patient)
        left_l.addWidget(self.patient_box)

        left_l.addWidget(QLabel("2. 화면에서 볼 것"))
        self.mode_group = QButtonGroup(self)
        self.mode_buttons = {}
        for key, label, sub in (
            ("fem", "정답만 보기", "색 = 얼마나 부풀었는지. 파일이 있어 바로 바뀝니다."),
            ("xpbd", "우리 계산만 보기", "같은 조건으로 우리가 푼 모양입니다."),
            ("overlay", "겹쳐보기", "파랑=정답, 빨강=우리 계산. 두 껍질이 어긋난 곳이 차이입니다."),
            ("diff", "차이 보기", "두 모양이 몇 mm 다른지. 빨강일수록 다릅니다."),
            ("stiff", "단단함 비교", "파란 반투명이 가장 부드러운 206 kPa 정답입니다."),
            ("clip", "내벽 보기", "속을 잘라 피가 미는 안쪽 벽을 봅니다."),
        ):
            btn = QPushButton(f"{label}\n{sub}")
            btn.setCheckable(True)
            btn.setStyleSheet("text-align: left;")
            btn.clicked.connect(lambda _=False, mode=key: self._set_mode(mode))
            self.mode_group.addButton(btn)
            self.mode_buttons[key] = btn
            left_l.addWidget(btn)
        self.mode_buttons["fem"].setChecked(True)
        left_l.addStretch(1)
        layout.addWidget(left)

        center = QWidget()
        center_l = QVBoxLayout(center)
        center_l.setContentsMargins(0, 0, 0, 0)
        tools = QHBoxLayout()
        self.reset_btn = QPushButton("처음 각도")
        self.reset_btn.clicked.connect(self._reset_camera)
        tools.addStretch(1)
        tools.addWidget(self.reset_btn)
        center_l.addLayout(tools)
        self.vtk_widget = QVTKRenderWindowInteractor(center)
        center_l.addWidget(self.vtk_widget, 1)
        self.status = QLabel("불러오는 중...")
        self.status.setWordWrap(True)
        self.status.setProperty("muted", True)
        center_l.addWidget(self.status)
        layout.addWidget(center, 1)

        right = QWidget()
        right.setFixedWidth(300)
        right_l = QVBoxLayout(right)
        right_l.addWidget(QLabel("강성·압력은 여기에서만 바꿉니다"))
        card = QFrame()
        card.setObjectName("card")
        card_l = QVBoxLayout(card)
        card_l.addWidget(QLabel("강성 (벽의 단단함)"))
        self.mod_slider = QSlider(Qt.Horizontal)
        self.mod_slider.setRange(0, len(MODULI) - 1)
        self.mod_slider.valueChanged.connect(self._on_modulus_slider)
        card_l.addWidget(self.mod_slider)
        ends = QLabel("206 부드러움                    1640 단단함")
        ends.setProperty("muted", True)
        card_l.addWidget(ends)
        self.mod_value = QLabel("206 kPa")
        self.mod_value.setStyleSheet("color:#6ea0ff; font-weight:700;")
        card_l.addWidget(self.mod_value)
        right_l.addWidget(card)

        card2 = QFrame()
        card2.setObjectName("card")
        card2_l = QVBoxLayout(card2)
        card2_l.addWidget(QLabel("압력 (혈류 압력)"))
        self.press_slider = QSlider(Qt.Horizontal)
        self.press_slider.setRange(0, len(PRESSURES) - 1)
        self.press_slider.valueChanged.connect(self._on_pressure_slider)
        card2_l.addWidget(self.press_slider)
        self.press_value = QLabel("20 mmHg")
        self.press_value.setStyleSheet("color:#6ea0ff; font-weight:700;")
        card2_l.addWidget(self.press_value)
        extra = QLabel("기준 모양은 이미 약 10 mmHg입니다. 고른 값에서 10을 뺀 만큼만 추가로 가합니다.")
        extra.setProperty("muted", True)
        extra.setWordWrap(True)
        card2_l.addWidget(extra)
        right_l.addWidget(card2)

        note = QLabel("정답만/우리 계산만: 색은 온도가 아닙니다. 파랑=거의 그대로, 빨강=많이 부풂. 차이 보기에서만 빨강이 ‘다를수록’입니다.")
        note.setProperty("muted", True)
        note.setWordWrap(True)
        right_l.addWidget(note)

        self.metrics = QLabel("정답과 우리 계산의 부푼 양이 여기에 나옵니다.")
        self.metrics.setWordWrap(True)
        right_l.addWidget(self.metrics)
        self.compute_help = QLabel("")
        self.compute_help.setProperty("muted", True)
        self.compute_help.setWordWrap(True)
        right_l.addWidget(self.compute_help)
        self.compute_btn = QPushButton("이 조건으로 우리 계산 만들기")
        self.compute_btn.setObjectName("primary")
        self.compute_btn.clicked.connect(self._compute)
        right_l.addWidget(self.compute_btn)
        right_l.addStretch(1)
        layout.addWidget(right)

    def _build_vtk(self) -> None:
        self.renderer = vtk.vtkRenderer()
        self.renderer.SetBackground(0.025, 0.035, 0.055)
        self.window = self.vtk_widget.GetRenderWindow()
        self.window.AddRenderer(self.renderer)
        self.interactor = self.window.GetInteractor()
        self.interactor.SetInteractorStyle(vtk.vtkInteractorStyleTrackballCamera())
        self.fem_actor = vtk.vtkActor()
        self.xpbd_actor = vtk.vtkActor()
        self.ghost_actor = vtk.vtkActor()
        self.clip_actor = vtk.vtkActor()
        for actor in (self.fem_actor, self.xpbd_actor, self.ghost_actor, self.clip_actor):
            self.renderer.AddActor(actor)
        self.lookup = vtk.vtkLookupTable()
        self.lookup.SetHueRange(0.67, 0.0)
        self.lookup.SetSaturationRange(0.9, 0.9)
        self.lookup.SetValueRange(0.85, 0.95)
        self.lookup.SetRange(0.0, COLOR_MAX_FLOOR_MM)
        self.lookup.Build()
        self.scalar_bar = vtk.vtkScalarBarActor()
        self.scalar_bar.SetLookupTable(self.lookup)
        self.scalar_bar.SetTitle("부푼 정도 mm")
        self.scalar_bar.SetNumberOfLabels(5)
        font = _korean_font()
        if font:
            for prop in (self.scalar_bar.GetTitleTextProperty(), self.scalar_bar.GetLabelTextProperty()):
                prop.SetFontFamily(vtk.VTK_FONT_FILE)
                prop.SetFontFile(font)
        self.renderer.AddViewProp(self.scalar_bar)
        self.scalar_bar.SetPosition(0.88, 0.22)
        self.scalar_bar.SetWidth(0.10)
        self.scalar_bar.SetHeight(0.56)
        self.legend = vtk.vtkTextActor()
        self.legend.SetPosition(18, 18)
        prop = self.legend.GetTextProperty()
        prop.SetFontSize(16)
        prop.SetColor(0.92, 0.95, 1.0)
        if font:
            prop.SetFontFamily(vtk.VTK_FONT_FILE)
            prop.SetFontFile(font)
        self.renderer.AddViewProp(self.legend)
        self.vtk_widget.Initialize()
        self.vtk_widget.Start()

    def _xpbd_candidates(self, modulus: int, pressure: int) -> list[Path]:
        name = f"XPBD_PATIENT_{self.patient_id:02d}_MODULUS_{modulus}_PRESSURE_{pressure}.vtk"
        return [
            self.stage_root / f"patient_{self.patient_id:02d}" / name,
            self.vtk_out / name,
        ]

    def _has_xpbd(self) -> bool:
        return any(path.exists() for path in self._xpbd_candidates(self.modulus, self.pressure))

    def _xpbd_path(self) -> Path:
        for path in self._xpbd_candidates(self.modulus, self.pressure):
            if path.exists():
                return path
        return self._xpbd_candidates(self.modulus, self.pressure)[0]

    def _fem_path(self, modulus: int | None = None, pressure: int | None = None) -> Path:
        return result_path(
            self.data_root,
            self.patient_id,
            self.modulus if modulus is None else modulus,
            self.pressure if pressure is None else pressure,
        )

    def _on_patient(self) -> None:
        self.patient_id = int(self.patient_box.currentData())
        self.cache.clear()
        self.rms_cache.clear()
        self.rest_m = self._load_rest(self.patient_id)
        self.reload(reset_camera=True)

    def _on_modulus_slider(self, index: int) -> None:
        self.modulus = MODULI[index]
        self.mod_value.setText(f"{self.modulus} kPa")
        self.reload()

    def _on_pressure_slider(self, index: int) -> None:
        self.pressure = PRESSURES[index]
        self.press_value.setText(f"{self.pressure} mmHg")
        self.reload()

    def _set_mode(self, mode: str) -> None:
        self.mode = mode
        for key, button in self.mode_buttons.items():
            button.setChecked(key == mode)
        self._apply_mode()
        self.window.Render()

    def _color_max(self, extra_poly=None) -> float:
        peak = COLOR_MAX_FLOOR_MM
        for poly in (self.fem_poly, self.xpbd_poly, extra_poly):
            if poly is None:
                continue
            array = poly.GetPointData().GetArray("Displacement_mm")
            if array is None:
                continue
            peak = max(peak, float(np.max(vtk_to_numpy(array))))
        return min(COLOR_MAX_CEILING_MM, peak)

    def _set_color_scale(self, extra_poly=None, title: str = "부푼 정도 mm") -> float:
        maximum = self._color_max(extra_poly)
        self.lookup.SetRange(0.0, maximum)
        self.lookup.Build()
        self.scalar_bar.SetLookupTable(self.lookup)
        self.scalar_bar.SetTitle(title)
        return maximum

    def _mapper(self, poly: vtk.vtkPolyData, colored: bool, array_name: str = "Displacement_mm") -> vtk.vtkPolyDataMapper:
        mapper = vtk.vtkPolyDataMapper()
        mapper.SetInputData(poly)
        if colored:
            mapper.SetScalarModeToUsePointFieldData()
            mapper.SelectColorArray(array_name)
            mapper.SetScalarRange(self.lookup.GetRange())
            mapper.SetLookupTable(self.lookup)
        else:
            mapper.ScalarVisibilityOff()
        return mapper

    def _load_grid(self, kind: str, modulus: int, pressure: int):
        key = (kind, modulus, pressure, self.patient_id)
        cached = self.cache.get(key)
        if cached is not None:
            return cached
        path = self._fem_path(modulus, pressure) if kind == "fem" else None
        if kind == "xpbd":
            found = None
            for candidate in self._xpbd_candidates(modulus, pressure):
                if candidate.exists():
                    found = candidate
                    break
            path = found
        if path is None or not path.exists():
            return None, None
        grid = read_unstructured_grid(path)
        _color_displacement(grid, self.rest_m)
        poly = _surface(grid)
        self.cache[key] = (poly, grid)
        return poly, grid

    def _difference_poly(self):
        if self.fem_grid is None or self.xpbd_grid is None:
            return None
        fem = grid_points_m(self.fem_grid)
        xpbd = grid_points_m(self.xpbd_grid)
        if fem.shape != xpbd.shape:
            return None
        delta_mm = np.linalg.norm(xpbd - fem, axis=1) * 1.0e3
        grid = vtk.vtkUnstructuredGrid()
        grid.DeepCopy(self.fem_grid)
        array = numpy_to_vtk(delta_mm, deep=True)
        array.SetName("Difference_mm")
        grid.GetPointData().AddArray(array)
        grid.GetPointData().SetActiveScalars("Difference_mm")
        return _surface(grid)

    def _rms(self, poly) -> float | None:
        if poly is None:
            return None
        array = poly.GetPointData().GetArray("Displacement_mm")
        if array is None:
            return None
        values = np.asarray(vtk_to_numpy(array), dtype=np.float64)
        return float(np.sqrt(np.mean(values**2)))

    def _fem_rms(self, modulus: int, pressure: int) -> float | None:
        key = (self.patient_id, modulus, pressure)
        if key in self.rms_cache:
            return self.rms_cache[key]
        path = self._fem_path(modulus, pressure)
        if not path.exists():
            return None
        points = grid_points_m(read_unstructured_grid(path))
        rms = float(np.sqrt(np.mean(np.linalg.norm(points - self.rest_m, axis=1) ** 2)) * 1.0e3)
        self.rms_cache[key] = rms
        return rms

    def reload(self, reset_camera: bool = False) -> None:
        self.status.setText("불러오는 중...")
        QApplication.processEvents()
        self.fem_poly, self.fem_grid = self._load_grid("fem", self.modulus, self.pressure)
        self.xpbd_poly, self.xpbd_grid = self._load_grid("xpbd", self.modulus, self.pressure)
        if self.fem_poly is None:
            self.status.setText("이 환자의 정답(FEM) 파일을 찾지 못했습니다.")
            return
        self._apply_mode()
        self._refresh_text()
        if reset_camera:
            self._reset_camera()
        self.window.Render()

    def _hide_all(self) -> None:
        self.fem_actor.SetVisibility(False)
        self.xpbd_actor.SetVisibility(False)
        self.ghost_actor.SetVisibility(False)
        self.clip_actor.SetVisibility(False)

    def _apply_mode(self) -> None:
        self._hide_all()
        has_xpbd = self.xpbd_poly is not None
        extra = None
        if self.mode == "stiff":
            extra, _ = self._load_grid("fem", 206, self.pressure)
        if self.mode == "diff" and has_xpbd:
            diff = self._difference_poly()
            if diff is not None:
                peak = float(np.max(vtk_to_numpy(diff.GetPointData().GetArray("Difference_mm"))))
                self.lookup.SetRange(0.0, max(0.5, peak))
                self.lookup.Build()
                self.scalar_bar.SetLookupTable(self.lookup)
                self.scalar_bar.SetTitle("정답과 차이 mm")
                self.scalar_bar.SetVisibility(True)
                self.xpbd_actor.SetMapper(self._mapper(diff, True, "Difference_mm"))
                self.xpbd_actor.GetProperty().SetOpacity(1.0)
                self.xpbd_actor.SetVisibility(True)
                self.legend.SetInput("색 = 정답과 우리 계산이 몇 mm 다른지")
                return
        self._set_color_scale(extra)
        if self.mode == "stiff":
            self.scalar_bar.SetVisibility(True)
            self.fem_actor.SetMapper(self._mapper(self.fem_poly, True))
            self.fem_actor.GetProperty().SetOpacity(1.0)
            self.fem_actor.SetVisibility(True)
            if extra is not None and self.modulus != 206:
                self.ghost_actor.SetMapper(self._mapper(extra, False))
                self.ghost_actor.GetProperty().SetColor(0.15, 0.55, 1.0)
                self.ghost_actor.GetProperty().SetOpacity(0.28)
                self.ghost_actor.SetVisibility(True)
                self.legend.SetInput("색 = 지금 정답의 부풂    파란 껍질 = 206 kPa 정답")
            else:
                self.legend.SetInput("가장 부드러운 206 kPa 정답입니다")
            return
        if self.mode == "clip":
            grid = self.xpbd_grid if has_xpbd else self.fem_grid
            self.scalar_bar.SetVisibility(False)
            if grid is not None:
                self.clip_actor.SetMapper(_clipped_mesh_actor(grid).GetMapper())
                self.clip_actor.GetProperty().SetColor(0.82, 0.86, 0.92)
                self.clip_actor.GetProperty().EdgeVisibilityOn()
                self.clip_actor.GetProperty().SetEdgeColor(0.08, 0.12, 0.18)
                self.clip_actor.SetVisibility(True)
            who = "우리 계산" if has_xpbd else "정답"
            self.legend.SetInput(f"{who}의 속을 잘라 내벽을 봅니다")
            return
        if self.mode == "overlay":
            self.scalar_bar.SetVisibility(False)
            self.fem_actor.SetMapper(self._mapper(self.fem_poly, False))
            self.fem_actor.GetProperty().SetColor(0.12, 0.45, 0.95)
            self.fem_actor.GetProperty().SetOpacity(0.45)
            self.fem_actor.SetVisibility(True)
            if has_xpbd:
                self.xpbd_actor.SetMapper(self._mapper(self.xpbd_poly, False))
                self.xpbd_actor.GetProperty().SetColor(0.92, 0.22, 0.28)
                self.xpbd_actor.GetProperty().SetOpacity(0.55)
                self.xpbd_actor.SetVisibility(True)
                self.legend.SetInput("파랑 = 정답(FEM)    빨강 = 우리 계산(XPBD)    어긋난 띠가 차이")
            else:
                self.legend.SetInput("우리 계산이 없어 정답만 파랑으로 보입니다. 오른쪽에서 계산을 만들 수 있습니다")
            return
        self.scalar_bar.SetVisibility(True)
        self.scalar_bar.SetTitle("부푼 정도 mm")
        if self.mode == "xpbd" and has_xpbd:
            self.xpbd_actor.SetMapper(self._mapper(self.xpbd_poly, True))
            self.xpbd_actor.GetProperty().SetOpacity(1.0)
            self.xpbd_actor.SetVisibility(True)
            self.legend.SetInput("우리 계산만 봅니다. 색 = 기준 모양에서 부푼 정도")
            return
        self.fem_actor.SetMapper(self._mapper(self.fem_poly, True))
        self.fem_actor.GetProperty().SetOpacity(1.0)
        self.fem_actor.SetVisibility(True)
        if self.mode == "xpbd" and not has_xpbd:
            self.legend.SetInput("이 조건의 우리 계산이 아직 없습니다. 정답을 보여 줍니다")
        else:
            self.legend.SetInput("정답(FEM)만 봅니다. 색 = 기준 모양에서 부푼 정도")

    def _refresh_text(self) -> None:
        extra = max(0, self.pressure - 10)
        fem_rms = self._rms(self.fem_poly)
        xpbd_rms = self._rms(self.xpbd_poly)
        soft = self._fem_rms(206, self.pressure)
        stiff = self._fem_rms(1640, self.pressure)
        lines = [
            f"같은 {self.pressure} mmHg 정답: 206 kPa {soft:.2f} mm → 1640 kPa {stiff:.2f} mm"
            if soft is not None and stiff is not None
            else "정답 부푼 양을 읽는 중"
        ]
        if fem_rms is not None:
            lines.append(f"지금 정답 평균 {fem_rms:.2f} mm")
        if self.modulus == 268:
            lines.append("268 kPa 정답은 원본에서 350 kPa보다 덜 부풉니다.")
        if xpbd_rms is not None and fem_rms:
            percent = 100 * xpbd_rms / fem_rms
            lines.append(f"우리 계산 평균 {xpbd_rms:.2f} mm (정답의 {percent:.0f}%)")
            if 50 <= percent <= 150:
                lines.append("이 정도면 1단계 규모 기준 안입니다. 색이 같아 보여도 평균 mm로 차이를 봅니다.")
            else:
                lines.append("아직 정답과 부푼 양 차이가 큽니다.")
        else:
            lines.append("우리 계산은 아직 없습니다. 정답 파일만으로도 강성·압력은 볼 수 있습니다.")
        report = (
            self.stage_root
            / f"patient_{self.patient_id:02d}"
            / f"stage3_PATIENT_{self.patient_id:02d}_MODULUS_{self.modulus}_PRESSURE_{self.pressure}.json"
        )
        if report.exists():
            gate = json.loads(report.read_text(encoding="utf-8")).get("foundation_gate") or {}
            if gate:
                text = "  ".join(
                    f"{name} {'통과' if gate.get(key) else '아직'}"
                    for name, key in (
                        ("구조", "structure_pass"),
                        ("크기", "magnitude_pass"),
                        ("방향", "direction_pass"),
                        ("평형", "equilibrium_pass"),
                    )
                )
                overall = (
                    "완료"
                    if gate.get("stage1_complete")
                    else "기초 통과" if gate.get("stage1_foundation_pass") else "미통과"
                )
                lines.append(f"1단계 {overall}: {text}")
        self.metrics.setText("\n".join(lines))
        missing = self.xpbd_poly is None
        self.compute_btn.setVisible(missing)
        if missing:
            self.compute_help.setText(
                "정답(FEM)은 이미 있습니다. 우리 방법(XPBD)이 같은 환자·강성·압력에서 "
                "얼마나 비슷한지 보려면 한 번 계산이 필요합니다. 약 45초 걸립니다."
            )
        else:
            self.compute_help.setText(
                "이 조건의 우리 계산이 있습니다. 왼쪽에서 ‘우리 계산만’ 또는 ‘겹쳐보기·차이 보기’를 누르면 됩니다."
            )
        if self.busy_condition == (self.modulus, self.pressure):
            self.status.setText("정답을 보여 주는 동안 우리 계산을 만들고 있습니다. 약 45초.")
        elif self.mode == "clip":
            self.status.setText("고정된 방향으로 속을 잘라 내벽을 봅니다. 드래그: 회전, 휠: 확대")
        elif self.mode == "overlay":
            self.status.setText("파란 껍질이 정답, 빨간 껍질이 우리 계산입니다. 두 색이 겹쳐 보라처럼 보이면 거의 같습니다.")
        else:
            self.status.setText(
                f"강성·압력은 오른쪽 막대만 사용합니다. 추가 압력 {extra} mmHg. 드래그: 회전, 휠: 확대"
            )

    def _compute(self) -> None:
        if self._has_xpbd() or self.busy_condition is not None:
            return
        self.busy_condition = (self.modulus, self.pressure)
        self._refresh_text()
        patient, modulus, pressure = self.patient_id, self.modulus, self.pressure

        def worker() -> None:
            process = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "src.run_stages_1_to_3",
                    "--patient",
                    str(patient),
                    "--modulus",
                    str(modulus),
                    "--pressure",
                    str(pressure),
                ],
                cwd=self.code_root,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            self._pending_result = (modulus, pressure, process.returncode)

        threading.Thread(target=worker, daemon=True).start()

    def _poll_compute(self) -> None:
        if self._pending_result is None:
            return
        modulus, pressure, code = self._pending_result
        self._pending_result = None
        self.busy_condition = None
        self.cache.pop(("xpbd", modulus, pressure, self.patient_id), None)
        if code == 0:
            self.reload()
        else:
            self.status.setText("계산에 실패했습니다. 정답만 표시합니다.")

    def _reset_camera(self) -> None:
        self.renderer.ResetCamera()
        camera = self.renderer.GetActiveCamera()
        camera.Azimuth(-28)
        camera.Elevation(16)
        camera.Zoom(1.05)
        self.renderer.ResetCameraClippingRange()
        self.window.Render()


def main() -> None:
    app = QApplication.instance() or QApplication(sys.argv)
    app.setStyleSheet(QSS)
    window = PulseWindow()
    window.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
