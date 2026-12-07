from __future__ import annotations

import argparse
import json
import subprocess
import sys
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import vtk
import yaml
from vtk.util.numpy_support import numpy_to_vtk, vtk_to_numpy

from .project_paths import REFERENCE_COORDINATE_FILE, dataset_root, output_folder
from .visualize_xpbd import _clipped_mesh_actor, _korean_font, _style_text
from .vtk_loader import (
    grid_points_m,
    load_reference_points,
    read_unstructured_grid,
    result_path,
)

MODULI = (206, 268, 350, 680, 1640)
PRESSURES = (20, 30, 35)
COLOR_MAX_MM = 3.0


@dataclass
class HudButton:
    key: str
    value: object
    label: str
    actor: vtk.vtkTextActor
    box: tuple[int, int, int, int] = (0, 0, 0, 0)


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


class InteractiveViewer:
    def __init__(self, patient_id: int, config_path: Path) -> None:
        self.patient_id = patient_id
        self.config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        self.config_path = config_path
        self.code_root = config_path.parent
        self.data_root = dataset_root(config_path, self.config)
        self.stage_root = output_folder(config_path, self.config, "stages")
        self.vtk_out = output_folder(config_path, self.config, "vtk")
        self.rest_m = load_reference_points(
            self.data_root / REFERENCE_COORDINATE_FILE, patient_id
        )
        self.modulus = 206
        self.pressure = 20
        self.mode = "xpbd"
        self.busy_condition: tuple[int, int] | None = None
        self._pending_result = None
        self._queued: list[tuple[int, int]] = []
        self.cache: dict[tuple[str, int, int], vtk.vtkPolyData] = {}
        self.fem_poly = None
        self.xpbd_poly = None
        self.fem_grid = None
        self.xpbd_grid = None
        self.rms_cache: dict[tuple[int, int], float] = {}
        self.buttons: list[HudButton] = []
        self._hud_click = False

        self.lookup = vtk.vtkLookupTable()
        self.lookup.SetHueRange(0.67, 0.0)
        self.lookup.SetSaturationRange(0.9, 0.9)
        self.lookup.SetValueRange(0.85, 0.95)
        self.lookup.SetRange(0.0, COLOR_MAX_MM)
        self.lookup.Build()

        self.renderer = vtk.vtkRenderer()
        self.renderer.SetBackground(0.025, 0.035, 0.055)
        self.window = vtk.vtkRenderWindow()
        self.window.SetSize(1280, 800)
        self.window.AddRenderer(self.renderer)
        self.interactor = vtk.vtkRenderWindowInteractor()
        self.interactor.SetRenderWindow(self.window)
        style = vtk.vtkInteractorStyleTrackballCamera()
        style.AddObserver("LeftButtonPressEvent", self._on_press, 1.0)
        style.AddObserver("LeftButtonReleaseEvent", self._on_release, 1.0)
        self.interactor.SetInteractorStyle(style)

        self.fem_actor = vtk.vtkActor()
        self.xpbd_actor = vtk.vtkActor()
        self.ghost_actor = vtk.vtkActor()
        self.clip_actor = vtk.vtkActor()
        self.renderer.AddActor(self.fem_actor)
        self.renderer.AddActor(self.xpbd_actor)
        self.renderer.AddActor(self.ghost_actor)
        self.renderer.AddActor(self.clip_actor)

        self.title = vtk.vtkTextActor()
        self.subtitle = vtk.vtkTextActor()
        self.lesson = vtk.vtkTextActor()
        self.status = vtk.vtkTextActor()
        self.mod_caption = vtk.vtkTextActor()
        self.press_caption = vtk.vtkTextActor()
        for actor in (
            self.title,
            self.subtitle,
            self.lesson,
            self.status,
            self.mod_caption,
            self.press_caption,
        ):
            self.renderer.AddViewProp(actor)

        self.scalar_bar = vtk.vtkScalarBarActor()
        self.scalar_bar.SetLookupTable(self.lookup)
        self.color_caption = vtk.vtkTextActor()
        self.renderer.AddViewProp(self.color_caption)
        self.scalar_bar.SetTitle("부푼 정도")
        self.scalar_bar.SetNumberOfLabels(5)
        font = _korean_font()
        if font:
            for prop in (
                self.scalar_bar.GetTitleTextProperty(),
                self.scalar_bar.GetLabelTextProperty(),
            ):
                prop.SetFontFamily(vtk.VTK_FONT_FILE)
                prop.SetFontFile(font)
        self.renderer.AddViewProp(self.scalar_bar)

        self._build_buttons()
        self.window.AddObserver("WindowResizeEvent", lambda *_: self._layout())
        self.interactor.AddObserver("TimerEvent", self._on_timer)
        self._load_current(start_compute=False)
        self._layout()
        self._reset_camera()

    def _make_text(self, bold: bool = False) -> vtk.vtkTextActor:
        actor = vtk.vtkTextActor()
        self.renderer.AddViewProp(actor)
        return actor

    def _build_buttons(self) -> None:
        specs = [
            *[("modulus", value, f"{value}") for value in MODULI],
            *[("pressure", value, f"{value}") for value in PRESSURES],
            ("mode", "fem", "정답 FEM"),
            ("mode", "xpbd", "우리 계산"),
            ("mode", "overlay", "겹쳐보기"),
            ("compute", "run", "이 조건 계산하기"),
            ("view", "reset", "처음 각도로"),
            ("mode", "stiff", "단단함 비교"),
            ("mode", "clip", "내벽 보기"),
        ]
        self.buttons = []
        for key, value, label in specs:
            actor = self._make_text()
            actor.SetInput(label)
            self.buttons.append(HudButton(key, value, label, actor))

    def _xpbd_candidates(self, modulus: int, pressure: int) -> list[Path]:
        name = f"XPBD_PATIENT_{self.patient_id:02d}_MODULUS_{modulus}_PRESSURE_{pressure}.vtk"
        return [
            self.stage_root / f"patient_{self.patient_id:02d}" / name,
            self.vtk_out / name,
        ]

    def _has_xpbd(self, modulus: int | None = None, pressure: int | None = None) -> bool:
        modulus = self.modulus if modulus is None else modulus
        pressure = self.pressure if pressure is None else pressure
        return any(path.exists() for path in self._xpbd_candidates(modulus, pressure))

    def _xpbd_path(self, modulus: int | None = None, pressure: int | None = None) -> Path:
        modulus = self.modulus if modulus is None else modulus
        pressure = self.pressure if pressure is None else pressure
        for path in self._xpbd_candidates(modulus, pressure):
            if path.exists():
                return path
        return self._xpbd_candidates(modulus, pressure)[0]

    def _fem_path(self, modulus: int | None = None, pressure: int | None = None) -> Path:
        modulus = self.modulus if modulus is None else modulus
        pressure = self.pressure if pressure is None else pressure
        return result_path(self.data_root, self.patient_id, modulus, pressure)

    def _style_button(self, button: HudButton, selected: bool, waiting: bool, size: int) -> None:
        prop = button.actor.GetTextProperty()
        font = _korean_font()
        if font:
            prop.SetFontFamily(vtk.VTK_FONT_FILE)
            prop.SetFontFile(font)
        prop.SetFontSize(size)
        prop.SetJustificationToCentered()
        prop.SetVerticalJustificationToCentered()
        prop.BoldOn()
        prop.SetFrame(1)
        prop.SetFrameWidth(1)
        if waiting:
            prop.SetColor(1.0, 1.0, 1.0)
            prop.SetBackgroundRGBA(0.72, 0.47, 0.12, 0.94)
        elif selected:
            prop.SetColor(1.0, 1.0, 1.0)
            prop.SetBackgroundRGBA(0.24, 0.48, 0.98, 0.94)
        else:
            prop.SetColor(0.92, 0.94, 0.98)
            prop.SetBackgroundRGBA(0.16, 0.21, 0.30, 0.94)

    def _layout(self) -> None:
        width, height = self.window.GetSize()
        if width < 8 or height < 8:
            return
        scale = max(0.55, min(width / 1280.0, height / 800.0))
        title_size = max(16, int(24 * scale))
        body_size = max(12, int(15 * scale))
        button_size = max(12, int(16 * scale))
        pad = int(16 * scale)
        gap = int(8 * scale)
        row_h = int(40 * scale)
        bottom = int(18 * scale)
        modulus_y = bottom + int(108 * scale)
        pressure_y = bottom + int(58 * scale)

        self.title.SetPosition(pad, height - int(44 * scale))
        self.subtitle.SetPosition(pad, height - int(70 * scale))
        self.lesson.SetPosition(pad, height - int(98 * scale))
        self.status.SetPosition(pad, bottom)
        self.mod_caption.SetInput("단단함")
        self.press_caption.SetInput("압력")
        self.mod_caption.SetPosition(pad, modulus_y + int(10 * scale))
        self.press_caption.SetPosition(pad, pressure_y + int(10 * scale))
        _style_text(self.title, title_size)
        _style_text(self.subtitle, body_size)
        _style_text(self.lesson, max(11, int(14 * scale)))
        _style_text(self.status, body_size)
        _style_text(self.mod_caption, body_size)
        _style_text(self.press_caption, body_size)
        self.scalar_bar.SetPosition(0.86, 0.32)
        self.scalar_bar.SetWidth(0.12)
        self.scalar_bar.SetHeight(0.38)
        self.scalar_bar.GetTitleTextProperty().SetFontSize(max(11, int(14 * scale)))
        self.scalar_bar.GetLabelTextProperty().SetFontSize(max(10, int(12 * scale)))
        font = _korean_font()
        if font:
            for prop in (
                self.scalar_bar.GetTitleTextProperty(),
                self.scalar_bar.GetLabelTextProperty(),
            ):
                prop.SetFontFamily(vtk.VTK_FONT_FILE)
                prop.SetFontFile(font)
                prop.SetColor(0.94, 0.95, 0.98)
        self.color_caption.SetInput("빨강: 많이 부풂\n노랑: 중간\n파랑: 거의 그대로\n단위 mm")
        self.color_caption.GetPositionCoordinate().SetCoordinateSystemToNormalizedDisplay()
        self.color_caption.GetPositionCoordinate().SetValue(0.86, 0.22)
        _style_text(self.color_caption, max(11, int(13 * scale)))

        x = pad + int(90 * scale)
        button_w = int(92 * scale)
        for index, value in enumerate(MODULI):
            self._place_button(
                self._find("modulus", value),
                x + index * (button_w + gap),
                modulus_y,
                button_w,
                row_h,
                button_size,
                selected=value == self.modulus,
                waiting=self.busy_condition == (value, self.pressure),
            )
        x = pad + int(90 * scale)
        for index, value in enumerate(PRESSURES):
            self._place_button(
                self._find("pressure", value),
                x + index * (button_w + gap),
                pressure_y,
                button_w,
                row_h,
                button_size,
                selected=value == self.pressure,
                waiting=self.busy_condition == (self.modulus, value),
            )
        mode_x = x + 3 * (button_w + gap) + int(18 * scale)
        mode_w = int(110 * scale)
        for index, value in enumerate(("fem", "xpbd", "overlay")):
            self._place_button(
                self._find("mode", value),
                mode_x + index * (mode_w + gap),
                pressure_y,
                mode_w,
                row_h,
                button_size,
                selected=value == self.mode,
                waiting=False,
            )
        compute = self._find("compute", "run")
        missing = not self._has_xpbd()
        compute.actor.SetVisibility(missing)
        self._place_button(
            compute,
            mode_x,
            modulus_y,
            int(168 * scale),
            row_h,
            button_size,
            selected=False,
            waiting=self.busy_condition == (self.modulus, self.pressure),
        )
        self._place_button(
            self._find("view", "reset"),
            mode_x + int(176 * scale),
            modulus_y,
            int(110 * scale),
            row_h,
            button_size,
            selected=False,
            waiting=False,
        )
        extra_y = modulus_y
        extra_x = mode_x + int(294 * scale)
        self._place_button(
            self._find("mode", "stiff"),
            extra_x,
            extra_y,
            int(110 * scale),
            row_h,
            button_size,
            selected=self.mode == "stiff",
            waiting=False,
        )
        self._place_button(
            self._find("mode", "clip"),
            extra_x + int(118 * scale),
            extra_y,
            int(100 * scale),
            row_h,
            button_size,
            selected=self.mode == "clip",
            waiting=False,
        )
        self._refresh_labels()

    def _find(self, key: str, value: object) -> HudButton:
        for button in self.buttons:
            if button.key == key and button.value == value:
                return button
        raise KeyError((key, value))

    def _place_button(
        self,
        button: HudButton,
        x: int,
        y: int,
        width: int,
        height: int,
        size: int,
        selected: bool,
        waiting: bool,
    ) -> None:
        extra = ""
        if button.key in {"modulus", "pressure"} and self._has_xpbd(
            button.value if button.key == "modulus" else self.modulus,
            button.value if button.key == "pressure" else self.pressure,
        ):
            extra = " ✓"
        if waiting:
            extra = " …"
        if button.key == "modulus":
            names = {206: "가장 부드러움", 1640: "가장 단단함"}
            suffix = names.get(int(button.value), "")
            button.actor.SetInput(f"{button.label}\n{suffix}{extra}" if suffix else f"{button.label}{extra}")
        elif button.key == "pressure":
            names = {20: "조금", 30: "중간", 35: "많이"}
            button.actor.SetInput(f"{button.label}  {names[int(button.value)]}{extra}")
        elif button.key == "compute" and waiting:
            button.actor.SetInput("계산하는 중…")
        else:
            button.actor.SetInput(button.label)
        button.actor.SetPosition(x + width // 2, y + height // 2)
        button.box = (x, y, x + width, y + height)
        self._style_button(button, selected, waiting, size)

    def _hit(self) -> HudButton | None:
        x, y = self.interactor.GetEventPosition()
        for button in self.buttons:
            if not button.actor.GetVisibility():
                continue
            x0, y0, x1, y1 = button.box
            if x0 <= x <= x1 and y0 <= y <= y1:
                return button
        return None

    def _on_press(self, obj, _event) -> None:
        hit = self._hit()
        self._hud_click = hit is not None
        if hit is None:
            obj.OnLeftButtonDown()
            return
        if hit.key == "modulus":
            self.modulus = int(hit.value)
            self._load_current(start_compute=False)
        elif hit.key == "pressure":
            self.pressure = int(hit.value)
            self._load_current(start_compute=False)
        elif hit.key == "mode":
            self.mode = str(hit.value)
            self._apply_mode()
            self._layout()
            self.window.Render()
        elif hit.key == "compute":
            self._start_compute(self.modulus, self.pressure)
            self._layout()
            self.window.Render()
        elif hit.key == "view":
            self._reset_camera()
            self.window.Render()

    def _on_release(self, obj, _event) -> None:
        if self._hud_click:
            self._hud_click = False
            return
        obj.OnLeftButtonUp()

    def _refresh_labels(self) -> None:
        extra = max(0, self.pressure - 10)
        self.window.SetWindowName(
            f"환자 {self.patient_id:02d} | 강성 {self.modulus} kPa | 압력 {self.pressure} mmHg"
        )
        self.title.SetInput(
            f"환자 {self.patient_id:02d}   단단함 {self.modulus} kPa   압력 {self.pressure} mmHg"
        )
        self.subtitle.SetInput(
            "단단함은 벽 색이 아니라, 같은 압력에서 얼마나 덜 부푸는지로 봅니다. "
            "압력은 바깥이 아니라 안쪽 빈 공간에서 내벽을 밉니다."
        )
        self.lesson.SetInput(self._lesson_line(extra))
        if self.busy_condition == (self.modulus, self.pressure):
            self.status.SetInput("지금은 정답(FEM)을 보여 줍니다. 우리 계산은 약 30~40초 걸립니다.")
        elif self.xpbd_poly is None:
            self.status.SetInput(
                f"정답(FEM)입니다. 우리 계산은 아직 없습니다. "
                f"(XPBD는 {self.pressure} mmHg 중 {extra} mmHg만 추가로 가합니다)"
            )
        else:
            self.status.SetInput(self._comparison_status())

    def _rms_mm(self, poly: vtk.vtkPolyData | None) -> float | None:
        if poly is None:
            return None
        array = poly.GetPointData().GetArray("Displacement_mm")
        if array is None:
            return None
        values = np.asarray(vtk_to_numpy(array), dtype=np.float64)
        return float(np.sqrt(np.mean(values**2)))

    def _stage3_json(self) -> dict | None:
        path = (
            self.stage_root
            / f"patient_{self.patient_id:02d}"
            / f"stage3_PATIENT_{self.patient_id:02d}_MODULUS_{self.modulus}_PRESSURE_{self.pressure}.json"
        )
        if not path.exists():
            return None
        return json.loads(path.read_text(encoding="utf-8"))

    def _fem_rms(self, modulus: int, pressure: int) -> float | None:
        key = (modulus, pressure)
        cached = self.rms_cache.get(key)
        if cached is not None:
            return cached
        if modulus == self.modulus and self.fem_poly is not None:
            rms = self._rms_mm(self.fem_poly)
        else:
            path = self._fem_path(modulus, pressure)
            if not path.exists():
                return None
            points = grid_points_m(read_unstructured_grid(path))
            rms = float(np.sqrt(np.mean(np.linalg.norm(points - self.rest_m, axis=1) ** 2)) * 1.0e3)
        if rms is not None:
            self.rms_cache[key] = rms
        return rms

    def _lesson_line(self, extra: int) -> str:
        soft = self._fem_rms(206, self.pressure)
        stiff = self._fem_rms(1640, self.pressure)
        now = self._fem_rms(self.modulus, self.pressure)
        bits = [f"같은 {self.pressure} mmHg에서 정답(FEM) 평균 부풂:"]
        if soft is not None:
            bits.append(f"206 kPa {soft:.2f} mm")
        if now is not None and self.modulus not in {206, 1640}:
            bits.append(f"지금 {self.modulus} kPa {now:.2f} mm")
        if stiff is not None:
            bits.append(f"1640 kPa {stiff:.2f} mm")
        bits.append(f"→ 오른쪽일수록 단단해서 덜 부풉니다. 추가는 {extra} mmHg입니다.")
        return "  ".join(bits)

    def _comparison_status(self) -> str:
        fem_rms = self._rms_mm(self.fem_poly)
        xpbd_rms = self._rms_mm(self.xpbd_poly)
        extra = max(0, self.pressure - 10)
        parts: list[str] = []
        if fem_rms is not None and xpbd_rms is not None:
            ratio = 100.0 * xpbd_rms / fem_rms if fem_rms > 0 else 0.0
            parts.append(
                f"정답은 평균 {fem_rms:.2f} mm, 우리 계산은 {xpbd_rms:.2f} mm 부픕니다 (정답의 {ratio:.0f}%)."
            )
        report = self._stage3_json()
        gate = (report or {}).get("foundation_gate") or {}
        if gate:
            marks = [
                ("구조", gate.get("structure_pass")),
                ("크기", gate.get("magnitude_pass")),
                ("방향", gate.get("direction_pass")),
                ("평형", gate.get("equilibrium_pass")),
            ]
            text = "  ".join(
                f"{name} {'통과' if ok else '아직'}" for name, ok in marks
            )
            overall = "기초 통과" if gate.get("stage1_foundation_pass") else "기초 미통과"
            parts.append(f"1단계 {overall}: {text}.")
        if self.mode == "overlay":
            parts.append("반투명이 정답, 색깔 있는 쪽이 우리 계산입니다.")
        elif self.mode == "stiff":
            parts.append("파란 반투명은 206 kPa 정답입니다. 지금이 그보다 작으면 벽이 더 단단한 것입니다.")
        elif self.mode == "clip":
            parts.append("자른 안쪽이 피가 차서 밀어내는 내벽입니다. 바깥 겉면이 아닙니다.")
        parts.append(f"XPBD는 {self.pressure} mmHg 중 {extra} mmHg만 추가로 가합니다.")
        return " ".join(parts)

    def _mapper(self, poly: vtk.vtkPolyData, colored: bool) -> vtk.vtkPolyDataMapper:
        mapper = vtk.vtkPolyDataMapper()
        mapper.SetInputData(poly)
        if colored:
            mapper.SetScalarModeToUsePointFieldData()
            mapper.SelectColorArray("Displacement_mm")
            mapper.SetScalarRange(0.0, COLOR_MAX_MM)
            mapper.SetLookupTable(self.lookup)
        else:
            mapper.ScalarVisibilityOff()
        return mapper

    def _load_grid(self, kind: str, modulus: int, pressure: int) -> vtk.vtkPolyData | None:
        key = (kind, modulus, pressure)
        cached = self.cache.get(key)
        if cached is not None:
            return cached
        path = self._fem_path(modulus, pressure) if kind == "fem" else self._xpbd_path(modulus, pressure)
        if not path.exists():
            return None
        grid = read_unstructured_grid(path)
        _color_displacement(grid, self.rest_m)
        poly = _surface(grid)
        self.cache[key] = poly
        self.cache[("grid", kind, modulus, pressure)] = grid
        return poly

    def _cached_grid(self, kind: str, modulus: int, pressure: int):
        self._load_grid(kind, modulus, pressure)
        return self.cache.get(("grid", kind, modulus, pressure))

    def _load_current(self, start_compute: bool) -> None:
        self.fem_poly = self._load_grid("fem", self.modulus, self.pressure)
        self.xpbd_poly = self._load_grid("xpbd", self.modulus, self.pressure)
        self.fem_grid = self.cache.get(("grid", "fem", self.modulus, self.pressure))
        self.xpbd_grid = self.cache.get(("grid", "xpbd", self.modulus, self.pressure))
        if self.fem_poly is None:
            self.status.SetInput("이 환자의 정답(FEM) 파일을 찾지 못했습니다.")
            self.window.Render()
            return
        self._fem_rms(self.modulus, self.pressure)
        if self.xpbd_poly is None and start_compute:
            self._start_compute(self.modulus, self.pressure)
        self._apply_mode()
        self._layout()
        self.window.Render()

    def _apply_mode(self) -> None:
        has_xpbd = self.xpbd_poly is not None
        self.ghost_actor.SetVisibility(False)
        self.clip_actor.SetVisibility(False)
        if self.mode == "stiff":
            ghost = self._load_grid("fem", 206, self.pressure)
            current = self.fem_poly
            if ghost is None or current is None:
                self.mode = "fem"
            else:
                self.fem_actor.SetMapper(self._mapper(current, True))
                self.fem_actor.GetProperty().SetOpacity(1.0)
                self.fem_actor.SetVisibility(True)
                self.xpbd_actor.SetVisibility(False)
                self.ghost_actor.SetMapper(self._mapper(ghost, False))
                self.ghost_actor.GetProperty().SetColor(0.15, 0.55, 1.0)
                self.ghost_actor.GetProperty().SetOpacity(0.28)
                self.ghost_actor.SetVisibility(self.modulus != 206)
                return
        if self.mode == "clip":
            grid = self.xpbd_grid if has_xpbd else self.fem_grid
            if grid is None:
                self.mode = "fem"
            else:
                self.fem_actor.SetVisibility(False)
                self.xpbd_actor.SetVisibility(False)
                self.clip_actor.SetMapper(_clipped_mesh_actor(grid).GetMapper())
                self.clip_actor.GetProperty().SetColor(0.82, 0.86, 0.92)
                self.clip_actor.GetProperty().SetEdgeColor(0.08, 0.12, 0.18)
                self.clip_actor.GetProperty().EdgeVisibilityOn()
                self.clip_actor.SetVisibility(True)
                return
        if self.mode == "overlay" and has_xpbd:
            self.fem_actor.SetMapper(self._mapper(self.fem_poly, False))
            self.fem_actor.GetProperty().SetColor(0.15, 0.45, 0.95)
            self.fem_actor.GetProperty().SetOpacity(0.35)
            self.fem_actor.SetVisibility(True)
            self.xpbd_actor.SetMapper(self._mapper(self.xpbd_poly, True))
            self.xpbd_actor.GetProperty().SetOpacity(0.78)
            self.xpbd_actor.SetVisibility(True)
            return
        if self.mode == "xpbd" and has_xpbd:
            self.fem_actor.SetVisibility(False)
            self.xpbd_actor.SetMapper(self._mapper(self.xpbd_poly, True))
            self.xpbd_actor.GetProperty().SetOpacity(1.0)
            self.xpbd_actor.SetVisibility(True)
            return
        self.fem_actor.SetMapper(self._mapper(self.fem_poly, True))
        self.fem_actor.GetProperty().SetOpacity(1.0)
        self.fem_actor.SetVisibility(True)
        self.xpbd_actor.SetVisibility(False)

    def _start_compute(self, modulus: int, pressure: int) -> None:
        if self._has_xpbd(modulus, pressure):
            return
        if self.busy_condition is not None:
            job = (modulus, pressure)
            if job != self.busy_condition and job not in self._queued:
                self._queued.append(job)
            return
        self.busy_condition = (modulus, pressure)
        self._pending_result = None
        patient = self.patient_id
        code_root = self.code_root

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
                cwd=code_root,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            self._pending_result = (modulus, pressure, process.returncode)

        threading.Thread(target=worker, daemon=True).start()

    def _on_timer(self, *_args) -> None:
        if self._pending_result is None:
            return
        modulus, pressure, code = self._pending_result
        self._pending_result = None
        self.busy_condition = None
        self.cache.pop(("xpbd", modulus, pressure), None)
        if code == 0 and self._has_xpbd(modulus, pressure):
            if (modulus, pressure) == (self.modulus, self.pressure):
                self.xpbd_poly = self._load_grid("xpbd", modulus, pressure)
                self._apply_mode()
        self._layout()
        self.window.Render()
        if self._queued:
            nxt = self._queued.pop(0)
            self._start_compute(*nxt)

    def _reset_camera(self) -> None:
        self.renderer.ResetCamera()
        camera = self.renderer.GetActiveCamera()
        camera.Azimuth(-28)
        camera.Elevation(16)
        camera.Zoom(1.05)
        self.renderer.ResetCameraClippingRange()

    def start(self) -> None:
        self.interactor.Initialize()
        self.interactor.CreateRepeatingTimer(250)
        self._layout()
        self.window.Render()
        self.interactor.Start()


def main() -> None:
    parser = argparse.ArgumentParser(description="환자별 강성·압력 조절 3D 보기")
    parser.add_argument("--patient", type=int, default=1)
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    args = parser.parse_args()
    viewer = InteractiveViewer(args.patient, args.config.resolve())
    viewer.start()


if __name__ == "__main__":
    main()
