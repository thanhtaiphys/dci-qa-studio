"""Generic open-format dose loaders: 2D CSV/TSV/TXT axis-header matrices and 2D/3D NumPy (.npz/.npy)."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from ..models import DoseData


def load_generic_csv(path: Path) -> DoseData:
    """Load generic 2D planar CSV/TSV/TXT (row 0 = X coords in mm, col 0 = Y coords in mm, body = dose)."""
    lines = [ln.strip() for ln in path.read_text(encoding="utf-8-sig", errors="replace").splitlines() if ln.strip()]
    if len(lines) < 3:
        raise ValueError(f"Generic tabular file too short: {path.name}")

    # Detect delimiter (comma, semicolon, tab, or whitespace)
    sample = lines[min(2, len(lines) - 1)]
    if "\t" in sample:
        delim = "\t"
    elif ";" in sample and "," not in sample:
        delim = ";"
    elif "," in sample:
        delim = ","
    else:
        delim = None

    def _split(ln: str) -> list[str]:
        if delim is None:
            return [t for t in re.split(r"\s+", ln.strip()) if t]
        return [t.strip() for t in ln.split(delim)]

    # Scan first 10 lines for X header
    x_mm: np.ndarray | None = None
    start_row = 0
    for idx in range(min(10, len(lines))):
        toks = _split(lines[idx])
        # Drop empty or label top-left corner cell
        cand = toks[1:] if toks and (toks[0] == "" or not _is_float(toks[0])) else toks
        cand = [t for t in cand if t != ""]
        if len(cand) >= 3 and all(_is_float(t) for t in cand):
            vals = np.array([float(t) for t in cand], dtype=np.float64)
            diffs = np.diff(vals)
            if np.all(diffs > 0) or np.all(diffs < 0):
                x_mm = vals
                start_row = idx + 1
                break

    if x_mm is None:
        # Pure matrix without coordinate headers -> assume 1.0 mm spacing centered at 0
        mat_rows = []
        for ln in lines:
            toks = [t for t in _split(ln) if t != ""]
            if toks and all(_is_float(t) for t in toks):
                mat_rows.append([float(t) for t in toks])
        if len(mat_rows) < 2:
            raise ValueError(f"Could not parse numeric matrix from {path.name}")
        dose = np.array(mat_rows, dtype=np.float64)
        ny, nx = dose.shape
        x_mm = (np.arange(nx, dtype=np.float64) - 0.5 * (nx - 1))
        y_mm = (np.arange(ny, dtype=np.float64) - 0.5 * (ny - 1))
        return DoseData(
            ndim=2, dose_gy=dose, x_mm=x_mm, y_mm=y_mm, spacing_mm=(1.0, 1.0),
            source_format="Generic 2D Numeric Matrix", vendor="Generic",
            detector_model=f"2D Grid ({ny}×{nx}, assumed 1.0 mm)", original_dose_unit="Gy",
            source_files=[path.name],
            warnings=["No axis coordinate headers detected; assumed centered 1.0 mm pixel spacing."],
        )

    y_vals: list[float] = []
    rows: list[list[float]] = []
    for ln in lines[start_row:]:
        toks = _split(ln)
        if len(toks) >= x_mm.size + 1 and _is_float(toks[0]):
            try:
                y_vals.append(float(toks[0]))
                rows.append([float(v) for v in toks[1 : x_mm.size + 1]])
            except ValueError:
                continue

    if len(y_vals) < 2:
        raise ValueError(f"Insufficient valid rows in {path.name}")

    y_mm = np.array(y_vals, dtype=np.float64)
    dose = np.array(rows, dtype=np.float64)
    if x_mm[0] > x_mm[-1]:
        x_mm = x_mm[::-1].copy()
        dose = dose[:, ::-1].copy()
    if y_mm[0] > y_mm[-1]:
        y_mm = y_mm[::-1].copy()
        dose = dose[::-1, :].copy()

    dx = float(np.median(np.diff(x_mm)))
    dy = float(np.median(np.diff(y_mm)))
    return DoseData(
        ndim=2, dose_gy=dose, x_mm=x_mm, y_mm=y_mm, spacing_mm=(abs(dy), abs(dx)),
        source_format="Generic 2D CSV/TSV Dose Grid", vendor="Generic",
        detector_model=f"Planar Grid ({dose.shape[0]}×{dose.shape[1]}, {0.5*(abs(dx)+abs(dy)):.2f} mm)",
        original_dose_unit="Gy", source_files=[path.name],
    )


def load_numpy_dose(path: Path) -> DoseData:
    """Load 2D or 3D dose array from NumPy `.npz` or `.npy`."""
    if path.suffix.lower() == ".npy":
        arr = np.load(str(path)).astype(np.float64)
        spacing = (1.0,) * arr.ndim
        x_mm = (np.arange(arr.shape[-1], dtype=np.float64) - 0.5 * (arr.shape[-1] - 1)) * spacing[-1]
        y_mm = (np.arange(arr.shape[-2], dtype=np.float64) - 0.5 * (arr.shape[-2] - 1)) * spacing[-2]
        z_mm = (np.arange(arr.shape[0], dtype=np.float64) - 0.5 * (arr.shape[0] - 1)) * spacing[0] if arr.ndim == 3 else None
        return DoseData(
            ndim=arr.ndim, dose_gy=arr, x_mm=x_mm, y_mm=y_mm, z_mm=z_mm, spacing_mm=spacing,
            source_format=f"NumPy .npy ({arr.ndim}D)", vendor="Generic",
            detector_model=f"NumPy Array {arr.shape}", original_dose_unit="Gy",
            plane_orientation="3D" if arr.ndim == 3 else "2D", source_files=[path.name],
        )

    data = np.load(str(path), allow_pickle=False)
    arr_key = next((k for k in ("dose_gy", "dose", "arr_0") if k in data.files), data.files[0])
    arr = np.asarray(data[arr_key], dtype=np.float64)
    if arr.ndim not in (2, 3):
        raise ValueError(f"Expected 2D or 3D array in {path.name}, got {arr.ndim}D")

    if "spacing_mm" in data.files:
        spacing = tuple(float(v) for v in np.asarray(data["spacing_mm"]).ravel())
    else:
        spacing = (3.0, 3.0, 3.0) if arr.ndim == 3 else (1.0, 1.0)

    x_mm = np.asarray(data["x_mm"], dtype=np.float64) if "x_mm" in data.files else (np.arange(arr.shape[-1]) - 0.5 * (arr.shape[-1] - 1)) * spacing[-1]
    y_mm = np.asarray(data["y_mm"], dtype=np.float64) if "y_mm" in data.files else (np.arange(arr.shape[-2]) - 0.5 * (arr.shape[-2] - 1)) * spacing[-2]
    z_mm = None
    if arr.ndim == 3:
        z_mm = np.asarray(data["z_mm"], dtype=np.float64) if "z_mm" in data.files else (np.arange(arr.shape[0]) - 0.5 * (arr.shape[0] - 1)) * spacing[0]

    return DoseData(
        ndim=arr.ndim, dose_gy=arr, x_mm=x_mm, y_mm=y_mm, z_mm=z_mm, spacing_mm=spacing,
        source_format=f"NumPy .npz ({arr.ndim}D)", vendor="Generic",
        detector_model=f"NumPy Archive {arr.shape}", original_dose_unit="Gy",
        plane_orientation="3D" if arr.ndim == 3 else "2D", source_files=[path.name],
    )


def _is_float(s: str) -> bool:
    try:
        float(s)
        return True
    except ValueError:
        return False
