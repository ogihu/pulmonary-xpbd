from __future__ import annotations

from pathlib import Path


FEM_VTK_FOLDER = "01_FEM_변형_체적_VTK_900개"
REFERENCE_COORDINATE_FILE = (
    Path("02_XPBD_기준_체적좌표_60명") / "flattenedReferenceConf.txt"
)

OUTPUT_FOLDERS = {
    "summary": "00_전체요약",
    "data_qc": "01_원본데이터_QC",
    "stages": "02_4.1-4.3_단일예제",
    "vtk": "03_XPBD_VTK_30조건",
    "baseline": "04_초기_XPBD_baseline",
    "continuum": "05_연속체_XPBD_continuum",
    "calibration": "06_계수보정_calibration",
    "validation": "07_검증_validation",
    "benchmark": "08_FEM-XPBD_정확도비교",
}


def dataset_root(config_path: Path, config: dict) -> Path:
    return (config_path.parent / config["dataset"]["root"]).resolve()


def output_root(config_path: Path, config: dict) -> Path:
    return (config_path.parent / config["output"]["directory"]).resolve()


def output_folder(config_path: Path, config: dict, key: str) -> Path:
    return output_root(config_path, config) / OUTPUT_FOLDERS[key]
