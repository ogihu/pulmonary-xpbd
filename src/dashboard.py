from __future__ import annotations

import json
import subprocess
import sys
import threading
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
import pandas as pd
import vtk
import yaml
from vtk.util.numpy_support import numpy_to_vtk, vtk_to_numpy

from .project_paths import REFERENCE_COORDINATE_FILE, dataset_root, output_folder
from .vtk_loader import grid_points_m, load_reference_points, read_unstructured_grid, result_path

UI_DIR = Path(__file__).resolve().parent / "dashboard_ui"
MODULI = (206, 268, 350, 680, 1640)
PRESSURES = (20, 30, 35)
COLOR_MAX_MM = 3.0
HOST = "127.0.0.1"
PORT = 8765


class AppState:
    def __init__(self) -> None:
        self.code_root = Path(__file__).resolve().parents[1]
        self.config_path = self.code_root / "config.yaml"
        self.config = yaml.safe_load(self.config_path.read_text(encoding="utf-8"))
        self.data_root = dataset_root(self.config_path, self.config)
        self.stage_root = output_folder(self.config_path, self.config, "stages")
        self.vtk_out = output_folder(self.config_path, self.config, "vtk")
        self.rest: dict[int, np.ndarray] = {}
        self.mesh_cache: dict[tuple, dict] = {}
        self.rms_cache: dict[tuple, float] = {}
        self.compute_lock = threading.Lock()
        self.patients = self._patients()

    def _patients(self) -> list[dict]:
        table = pd.read_excel(
            self.data_root / "05_환자특성_60명" / "Patient_Characteristics.xlsx"
        )
        rows = []
        for _, row in table.iterrows():
            ident = int(str(row["patient"]).replace("Patient", ""))
            rows.append(
                {
                    "id": ident,
                    "sex": str(row["sex"]).lower(),
                    "age": int(round(float(row["age in cmr"]))),
                    "group": str(row["group"]),
                }
            )
        return rows

    def rest_points(self, patient_id: int) -> np.ndarray:
        if patient_id not in self.rest:
            self.rest[patient_id] = load_reference_points(
                self.data_root / REFERENCE_COORDINATE_FILE, patient_id
            )
        return self.rest[patient_id]

    def fem_path(self, patient_id: int, modulus: int, pressure: int) -> Path:
        return result_path(self.data_root, patient_id, modulus, pressure)

    def xpbd_path(self, patient_id: int, modulus: int, pressure: int) -> Path | None:
        name = f"XPBD_PATIENT_{patient_id:02d}_MODULUS_{modulus}_PRESSURE_{pressure}.vtk"
        for path in (
            self.stage_root / f"patient_{patient_id:02d}" / name,
            self.vtk_out / name,
        ):
            if path.exists():
                return path
        return None

    def displacement_rms(self, path: Path, rest: np.ndarray) -> float:
        key = (str(path), path.stat().st_mtime)
        cached = self.rms_cache.get(key)
        if cached is not None:
            return cached
        points = grid_points_m(read_unstructured_grid(path))
        rms = float(np.sqrt(np.mean(np.linalg.norm(points - rest, axis=1) ** 2)) * 1.0e3)
        self.rms_cache[key] = rms
        return rms


STATE = AppState()


def _surface(grid: vtk.vtkUnstructuredGrid) -> vtk.vtkPolyData:
    geometry = vtk.vtkDataSetSurfaceFilter()
    geometry.SetInputData(grid)
    geometry.Update()
    triangles = vtk.vtkTriangleFilter()
    triangles.SetInputConnection(geometry.GetOutputPort())
    triangles.Update()
    cells = max(1, triangles.GetOutput().GetNumberOfCells())
    if cells <= 28000:
        return triangles.GetOutput()
    decimate = vtk.vtkDecimatePro()
    decimate.SetInputConnection(triangles.GetOutputPort())
    decimate.SetTargetReduction(max(0.0, min(0.85, 1.0 - 28000 / cells)))
    decimate.PreserveTopologyOn()
    try:
        decimate.Update()
        output = decimate.GetOutput()
        if output.GetNumberOfPoints() > 100:
            return output
    except Exception:
        pass
    return triangles.GetOutput()


def mesh_payload(path: Path, rest: np.ndarray) -> dict:
    cache_key = (str(path), path.stat().st_mtime)
    cached = STATE.mesh_cache.get(cache_key)
    if cached is not None:
        return cached
    grid = read_unstructured_grid(path)
    points_m = grid_points_m(grid)
    displacement = np.linalg.norm(points_m - rest, axis=1) * 1.0e3
    array = numpy_to_vtk(displacement, deep=True)
    array.SetName("Displacement_mm")
    grid.GetPointData().AddArray(array)
    grid.GetPointData().SetActiveScalars("Displacement_mm")
    surface = _surface(grid)
    points = vtk_to_numpy(surface.GetPoints().GetData()).astype(np.float32)
    polys = vtk_to_numpy(surface.GetPolys().GetData())
    triangles: list[int] = []
    index = 0
    while index < len(polys):
        count = int(polys[index])
        ids = [int(v) for v in polys[index + 1 : index + 1 + count]]
        if count == 3:
            triangles.extend(ids)
        elif count == 4:
            triangles.extend([ids[0], ids[1], ids[2], ids[0], ids[2], ids[3]])
        index += count + 1
    disp = vtk_to_numpy(surface.GetPointData().GetArray("Displacement_mm")).astype(np.float32)
    payload = {
        "points": points.reshape(-1).tolist(),
        "triangles": triangles,
        "displacement": disp.tolist(),
        "rms_mm": float(np.sqrt(np.mean(np.square(disp)))),
        "max_mm": float(np.max(disp)),
    }
    STATE.mesh_cache[cache_key] = payload
    return payload


def slice_payload(path: Path, rest: np.ndarray) -> list[dict]:
    grid = read_unstructured_grid(path)
    surface = _surface(grid)
    bounds = surface.GetBounds()
    planes = [
        ("Axial 1", ((bounds[0] + bounds[1]) * 0.5, (bounds[2] + bounds[3]) * 0.5, bounds[4] + (bounds[5] - bounds[4]) * 0.2), (0, 0, 1)),
        ("Axial 2", ((bounds[0] + bounds[1]) * 0.5, (bounds[2] + bounds[3]) * 0.5, bounds[4] + (bounds[5] - bounds[4]) * 0.4), (0, 0, 1)),
        ("Axial 3", ((bounds[0] + bounds[1]) * 0.5, (bounds[2] + bounds[3]) * 0.5, bounds[4] + (bounds[5] - bounds[4]) * 0.6), (0, 0, 1)),
        ("Axial 4", ((bounds[0] + bounds[1]) * 0.5, (bounds[2] + bounds[3]) * 0.5, bounds[4] + (bounds[5] - bounds[4]) * 0.8), (0, 0, 1)),
        ("Sagittal", ((bounds[0] + bounds[1]) * 0.5, (bounds[2] + bounds[3]) * 0.5, (bounds[4] + bounds[5]) * 0.5), (1, 0, 0)),
    ]
    slices = []
    for name, origin, normal in planes:
        plane = vtk.vtkPlane()
        plane.SetOrigin(*origin)
        plane.SetNormal(*normal)
        cutter = vtk.vtkCutter()
        cutter.SetCutFunction(plane)
        cutter.SetInputData(surface)
        cutter.Update()
        cut = cutter.GetOutput()
        if cut.GetNumberOfPoints() == 0:
            slices.append({"name": name, "points": []})
            continue
        pts = vtk_to_numpy(cut.GetPoints().GetData())
        if abs(normal[2]) > 0.5:
            points2d = pts[:, :2].tolist()
        else:
            points2d = pts[:, 1:3].tolist()
        slices.append({"name": name, "points": points2d})
    return slices


def json_bytes(data: dict, code: int = 200) -> tuple[int, bytes, str]:
    return code, json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode("utf-8"), "application/json; charset=utf-8"


def handle_api(path: str, method: str, body: bytes) -> tuple[int, bytes, str]:
    parsed = urlparse(path)
    query = {key: values[0] for key, values in parse_qs(parsed.query).items()}
    if parsed.path == "/api/bootstrap":
        return json_bytes({"patients": STATE.patients, "moduli": MODULI, "pressures": PRESSURES})
    if parsed.path == "/api/scene":
        patient = int(query["patient"])
        modulus = int(query["modulus"])
        pressure = int(query["pressure"])
        rest = STATE.rest_points(patient)
        fem = STATE.fem_path(patient, modulus, pressure)
        xpbd = STATE.xpbd_path(patient, modulus, pressure)
        if not fem.exists():
            return json_bytes({"error": "정답 FEM 파일이 없습니다."}, 404)
        payload = {
            "fem": mesh_payload(fem, rest),
            "xpbd": mesh_payload(xpbd, rest) if xpbd else None,
            "slices": slice_payload(fem, rest),
            "soft_rms": STATE.displacement_rms(STATE.fem_path(patient, 206, pressure), rest),
            "stiff_rms": STATE.displacement_rms(STATE.fem_path(patient, 1640, pressure), rest),
            "extra_mmhg": max(0, pressure - 10),
        }
        return json_bytes(payload)
    if parsed.path == "/api/compute" and method == "POST":
        data = json.loads(body.decode("utf-8"))
        patient = int(data["patient"])
        modulus = int(data["modulus"])
        pressure = int(data["pressure"])
        with STATE.compute_lock:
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
                cwd=STATE.code_root,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
        if process.returncode != 0:
            return json_bytes({"error": process.stderr[-500:] or "계산 실패"}, 500)
        return json_bytes({"ok": True})
    return json_bytes({"error": "알 수 없는 API"}, 404)


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(UI_DIR), **kwargs)

    def log_message(self, format: str, *args) -> None:
        sys.stderr.write("%s - %s\n" % (self.address_string(), format % args))

    def _send(self, code: int, payload: bytes, content_type: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self) -> None:
        if self.path.startswith("/api/"):
            code, payload, content_type = handle_api(self.path, "GET", b"")
            self._send(code, payload, content_type)
            return
        if self.path == "/":
            self.path = "/index.html"
        super().do_GET()

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length)
        code, payload, content_type = handle_api(self.path, "POST", body)
        self._send(code, payload, content_type)


def main() -> None:
    from .desktop_app import main as desktop_main

    desktop_main()


if __name__ == "__main__":
    main()
