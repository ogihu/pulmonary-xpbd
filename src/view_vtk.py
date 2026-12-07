from __future__ import annotations

import argparse
from pathlib import Path

import vtk

from .visualize_xpbd import _add_title, _clipped_mesh_actor, _korean_font, _plain_actor, _style_text, _surface
from .vtk_loader import read_unstructured_grid


def _reset_shared_camera(left: vtk.vtkRenderer, right: vtk.vtkRenderer, bounds) -> None:
    camera = vtk.vtkCamera()
    left.SetActiveCamera(camera)
    right.SetActiveCamera(camera)
    left.ResetCamera(bounds)
    camera.Azimuth(-28)
    camera.Elevation(16)
    camera.Zoom(1.12)
    left.ResetCameraClippingRange(bounds)
    right.ResetCameraClippingRange(bounds)


def view_vtk(path: Path, title: str) -> None:
    grid = read_unstructured_grid(path)
    surface = _surface(grid)
    bounds = grid.GetBounds()

    window = vtk.vtkRenderWindow()
    window.SetSize(1280, 720)
    window.SetWindowName(title)

    left = vtk.vtkRenderer()
    left.SetViewport(0.0, 0.0, 0.5, 1.0)
    left.SetBackground(0.025, 0.035, 0.055)
    left.AddActor(_plain_actor(surface, (0.12, 0.55, 0.96), 1.0))
    _add_title(left, "왼쪽: 겉모습", y=52, size=20)
    _add_title(left, "같은 모델입니다. 크기와 방향도 오른쪽과 같습니다.", y=24, size=14)

    right = vtk.vtkRenderer()
    right.SetViewport(0.5, 0.0, 1.0, 1.0)
    right.SetBackground(0.025, 0.035, 0.055)
    right.AddActor(_clipped_mesh_actor(grid))
    _add_title(right, "오른쪽: 속을 잘라 본 격자", y=52, size=20)
    _add_title(right, "다른 물체가 아니라, 겉을 잘라 벽 두께를 본 것입니다.", y=24, size=14)

    reset = vtk.vtkTextActor()
    reset.SetInput("처음 각도로")
    left.AddViewProp(reset)

    def layout(*_args) -> None:
        width, height = window.GetSize()
        scale = max(0.55, min(width / 1280.0, height / 720.0))
        reset.SetPosition(int(16 * scale), int(16 * scale))
        _style_text(reset, max(13, int(16 * scale)))
        prop = reset.GetTextProperty()
        font = _korean_font()
        if font:
            prop.SetFontFamily(vtk.VTK_FONT_FILE)
            prop.SetFontFile(font)
        prop.SetBackgroundRGBA(0.24, 0.48, 0.98, 0.94)
        prop.SetFrame(1)
        prop.BoldOn()

    window.AddRenderer(left)
    window.AddRenderer(right)
    _reset_shared_camera(left, right, bounds)
    window.AddObserver("WindowResizeEvent", layout)

    interactor = vtk.vtkRenderWindowInteractor()
    interactor.SetRenderWindow(window)
    style = vtk.vtkInteractorStyleTrackballCamera()
    hud_click = {"on": False}

    def on_press(obj, _event) -> None:
        x, y = interactor.GetEventPosition()
        rx, ry = reset.GetPosition()
        scale = max(0.55, min(window.GetSize()[0] / 1280.0, window.GetSize()[1] / 720.0))
        if rx <= x <= rx + int(140 * scale) and ry <= y <= ry + int(36 * scale):
            hud_click["on"] = True
            _reset_shared_camera(left, right, bounds)
            window.Render()
            return
        hud_click["on"] = False
        obj.OnLeftButtonDown()

    def on_release(obj, _event) -> None:
        if hud_click["on"]:
            hud_click["on"] = False
            return
        obj.OnLeftButtonUp()

    style.AddObserver("LeftButtonPressEvent", on_press, 1.0)
    style.AddObserver("LeftButtonReleaseEvent", on_release, 1.0)
    interactor.SetInteractorStyle(style)
    interactor.Initialize()
    layout()
    window.Render()
    interactor.Start()


def main() -> None:
    parser = argparse.ArgumentParser(description="FEM/XPBD VTK 대화형 3D 보기")
    parser.add_argument("--vtk", type=Path, required=True)
    parser.add_argument("--title", default="PULSE VTK Viewer")
    args = parser.parse_args()
    view_vtk(args.vtk.resolve(), args.title)


if __name__ == "__main__":
    main()
