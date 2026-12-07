from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import vtk
from vtk.util.numpy_support import numpy_to_vtk, vtk_to_numpy

from .vtk_loader import read_unstructured_grid


def _surface(grid: vtk.vtkUnstructuredGrid) -> vtk.vtkPolyData:
    geometry = vtk.vtkDataSetSurfaceFilter()
    geometry.SetInputData(grid)
    geometry.Update()
    return geometry.GetOutput()


def _add_displacement_mm(grid: vtk.vtkUnstructuredGrid) -> tuple[float, float]:
    array = grid.GetPointData().GetArray("XPBD_Displacement_m")
    if array is None:
        raise KeyError("XPBD_Displacement_m 배열이 결과 VTK에 없습니다.")
    vectors = np.asarray(vtk_to_numpy(array), dtype=np.float64)
    magnitude_mm = np.linalg.norm(vectors, axis=1) * 1.0e3
    vtk_array = numpy_to_vtk(magnitude_mm, deep=True)
    vtk_array.SetName("XPBD_Displacement_mm")
    grid.GetPointData().AddArray(vtk_array)
    grid.GetPointData().SetActiveScalars("XPBD_Displacement_mm")
    return float(magnitude_mm.mean()), float(magnitude_mm.max())


def _lookup_table(maximum: float) -> vtk.vtkLookupTable:
    table = vtk.vtkLookupTable()
    table.SetHueRange(0.67, 0.0)
    table.SetSaturationRange(0.9, 0.9)
    table.SetValueRange(0.85, 0.95)
    table.SetRange(0.0, max(maximum, 1.0e-6))
    table.Build()
    return table


def _solid_actor(
    surface: vtk.vtkPolyData, table: vtk.vtkLookupTable
) -> vtk.vtkActor:
    mapper = vtk.vtkPolyDataMapper()
    mapper.SetInputData(surface)
    mapper.SetScalarModeToUsePointFieldData()
    mapper.SelectColorArray("XPBD_Displacement_mm")
    mapper.SetScalarRange(table.GetRange())
    mapper.SetLookupTable(table)
    actor = vtk.vtkActor()
    actor.SetMapper(mapper)
    actor.GetProperty().SetInterpolationToPhong()
    return actor


def _plain_actor(
    surface: vtk.vtkPolyData,
    color: tuple[float, float, float],
    opacity: float,
) -> vtk.vtkActor:
    mapper = vtk.vtkPolyDataMapper()
    mapper.SetInputData(surface)
    mapper.ScalarVisibilityOff()
    actor = vtk.vtkActor()
    actor.SetMapper(mapper)
    actor.GetProperty().SetColor(*color)
    actor.GetProperty().SetOpacity(opacity)
    actor.GetProperty().SetInterpolationToPhong()
    return actor


def _clipped_mesh_actor(grid: vtk.vtkUnstructuredGrid) -> vtk.vtkActor:
    bounds = grid.GetBounds()
    centre = (
        (bounds[0] + bounds[1]) * 0.5,
        (bounds[2] + bounds[3]) * 0.5,
        (bounds[4] + bounds[5]) * 0.5,
    )
    plane = vtk.vtkPlane()
    plane.SetOrigin(*centre)
    plane.SetNormal(1.0, 0.15, 0.0)

    clip = vtk.vtkClipDataSet()
    clip.SetInputData(grid)
    clip.SetClipFunction(plane)
    clip.InsideOutOn()

    geometry = vtk.vtkDataSetSurfaceFilter()
    geometry.SetInputConnection(clip.GetOutputPort())

    mapper = vtk.vtkPolyDataMapper()
    mapper.SetInputConnection(geometry.GetOutputPort())
    mapper.ScalarVisibilityOff()
    actor = vtk.vtkActor()
    actor.SetMapper(mapper)
    actor.GetProperty().SetColor(0.82, 0.86, 0.92)
    actor.GetProperty().SetEdgeColor(0.08, 0.12, 0.18)
    actor.GetProperty().EdgeVisibilityOn()
    actor.GetProperty().SetLineWidth(0.6)
    return actor


def _korean_font() -> str | None:
    candidate = Path(r"C:\Windows\Fonts\malgun.ttf")
    return str(candidate) if candidate.exists() else None


def parse_condition(path: Path) -> tuple[int, int, int] | None:
    match = re.search(
        r"PATIENT_(\d+)_MODULUS_(\d+)_PRESSURE_(\d+)", path.name, re.IGNORECASE
    )
    if not match:
        return None
    return int(match.group(1)), int(match.group(2)), int(match.group(3))


def _style_text(actor: vtk.vtkTextActor, size: int) -> None:
    prop = actor.GetTextProperty()
    prop.SetFontSize(size)
    prop.SetColor(0.94, 0.95, 0.98)
    font = _korean_font()
    if font:
        prop.SetFontFamily(vtk.VTK_FONT_FILE)
        prop.SetFontFile(font)


def _add_title(renderer: vtk.vtkRenderer, title: str, y: int = 22, size: int = 18) -> None:
    text = vtk.vtkTextActor()
    text.SetInput(title)
    text.SetPosition(16, y)
    _style_text(text, size)
    renderer.AddViewProp(text)


def visualize(
    xpbd_path: Path,
    fem_path: Path,
    image_path: Path,
    report_path: Path,
    interactive: bool,
) -> dict:
    xpbd = read_unstructured_grid(xpbd_path)
    fem = read_unstructured_grid(fem_path)
    if xpbd.GetNumberOfPoints() != fem.GetNumberOfPoints():
        raise ValueError("FEM과 XPBD의 노드 수가 달라 1:1 비교할 수 없습니다.")

    mean_displacement, max_displacement = _add_displacement_mm(xpbd)
    xpbd_surface = _surface(xpbd)
    fem_surface = _surface(fem)
    table = _lookup_table(max_displacement)
    condition = parse_condition(xpbd_path)
    if condition:
        patient_id, modulus_kpa, pressure_mmhg = condition
        window_title = (
            f"XPBD 비교 | 환자 {patient_id:02d} | 강성 {modulus_kpa} kPa | "
            f"압력 {pressure_mmhg} mmHg"
        )
        condition_line = (
            f"이 화면은 환자 {patient_id:02d}, 강성 {modulus_kpa} kPa, "
            f"압력 {pressure_mmhg} mmHg 로 계산한 결과입니다."
        )
    else:
        window_title = "XPBD 비교"
        condition_line = "파일명에서 환자·강성·압력 조건을 읽지 못했습니다."

    render_window = vtk.vtkRenderWindow()
    render_window.SetSize(1800, 720)
    render_window.SetWindowName(window_title)
    if not interactive:
        render_window.SetOffScreenRendering(1)

    backgrounds = (0.025, 0.035, 0.055)
    renderers: list[vtk.vtkRenderer] = []
    for index in range(3):
        renderer = vtk.vtkRenderer()
        renderer.SetViewport(index / 3.0, 0.0, (index + 1) / 3.0, 1.0)
        renderer.SetBackground(*backgrounds)
        render_window.AddRenderer(renderer)
        renderers.append(renderer)

    renderers[0].AddActor(_solid_actor(xpbd_surface, table))
    _add_title(renderers[0], "1) XPBD 결과 표면", y=48, size=20)
    _add_title(
        renderers[0],
        f"색 = 이동량  {mean_displacement:.2f}~{max_displacement:.2f} mm",
        y=22,
        size=15,
    )
    scalar_bar = vtk.vtkScalarBarActor()
    scalar_bar.SetLookupTable(table)
    scalar_bar.SetTitle("mm")
    scalar_bar.SetNumberOfLabels(5)
    scalar_bar.SetPosition(0.80, 0.16)
    scalar_bar.SetWidth(0.12)
    scalar_bar.SetHeight(0.66)
    scalar_bar.GetTitleTextProperty().SetColor(0.95, 0.95, 0.95)
    scalar_bar.GetLabelTextProperty().SetColor(0.95, 0.95, 0.95)
    renderers[0].AddViewProp(scalar_bar)

    renderers[1].AddActor(_plain_actor(fem_surface, (0.05, 0.45, 0.95), 0.40))
    renderers[1].AddActor(_plain_actor(xpbd_surface, (0.95, 0.16, 0.08), 0.66))
    _add_title(renderers[1], "2) 겹쳐보기", y=48, size=20)
    _add_title(renderers[1], "파랑 FEM 정답 / 빨강 XPBD 계산", y=22, size=15)

    renderers[2].AddActor(_clipped_mesh_actor(xpbd))
    _add_title(renderers[2], "3) 내부를 잘라 본 체적 격자", y=48, size=20)
    _add_title(renderers[2], "겉면이 아니라 벽 두께와 요소", y=22, size=15)

    banner = vtk.vtkTextActor()
    banner.SetInput(condition_line + "  마우스 드래그: 회전  |  휠: 확대")
    banner.SetPosition(18, 8)
    _style_text(banner, 16)
    renderers[0].AddViewProp(banner)

    for renderer in renderers:
        renderer.ResetCamera()
        camera = renderer.GetActiveCamera()
        camera.Azimuth(-28)
        camera.Elevation(16)
        camera.Zoom(1.16)
        renderer.ResetCameraClippingRange()

    render_window.Render()

    image_path.parent.mkdir(parents=True, exist_ok=True)
    capture = vtk.vtkWindowToImageFilter()
    capture.SetInput(render_window)
    capture.SetScale(1)
    capture.ReadFrontBufferOff()
    capture.Update()
    writer = vtk.vtkPNGWriter()
    writer.SetFileName(str(image_path))
    writer.SetInputConnection(capture.GetOutputPort())
    writer.Write()
    if not image_path.exists():
        raise OSError(f"PNG 저장 실패: {image_path}")

    cell_types = sorted(
        {
            int(xpbd.GetCellType(index))
            for index in range(xpbd.GetNumberOfCells())
        }
    )
    report = {
        "python_reopen_success": True,
        "xpbd_vtk": str(xpbd_path.resolve()),
        "fem_vtk": str(fem_path.resolve()),
        "points": xpbd.GetNumberOfPoints(),
        "volume_cells": xpbd.GetNumberOfCells(),
        "vtk_cell_type_ids": cell_types,
        "vtk_cell_type_meaning": "13 = vtkWedge (6절점 프리즘)",
        "surface_points": xpbd_surface.GetNumberOfPoints(),
        "surface_polygons": xpbd_surface.GetNumberOfPolys(),
        "mean_xpbd_displacement_mm": mean_displacement,
        "maximum_xpbd_displacement_mm": max_displacement,
        "image": str(image_path.resolve()),
        "interpretation": (
            "결과 VTK는 변형 좌표가 적용된 체적 프리즘 메쉬이며, "
            "Python에서 다시 읽어 표면·FEM 중첩·절단 체적 격자를 표시했다."
        ),
    }
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=True, indent=2))

    if interactive:
        interactor = vtk.vtkRenderWindowInteractor()
        interactor.SetRenderWindow(render_window)
        interactor.Initialize()
        interactor.Start()
    else:
        render_window.Finalize()

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Python에서 XPBD VTK 3D 결과 검증")
    parser.add_argument("--xpbd", type=Path, required=True)
    parser.add_argument("--fem", type=Path, required=True)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--interactive", action="store_true")
    args = parser.parse_args()
    visualize(
        args.xpbd.resolve(),
        args.fem.resolve(),
        args.image.resolve(),
        args.report.resolve(),
        args.interactive,
    )


if __name__ == "__main__":
    main()
