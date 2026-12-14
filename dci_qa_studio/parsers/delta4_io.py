"""ScandiDos Delta4 / Delta4+ planar wing diode export parser (.txt / .csv)."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from ..models import DoseData


def is_delta4_text(text_head: str) -> bool:
    low = text_head.lower()
    return ("scandidos" in low) or ("delta4" in low) or ("wing 1" in low and "wing 2" in low)


def load_delta4_file(path: Path) -> DoseData:
    """Parse ScandiDos Delta4 / Delta4+ planar ASCII/CSV wing dose matrix (auto-converting cGy/cm -> Gy/mm)."""
    lines = path.read_text(encoding="utf-8-sig", errors="replace").splitlines()
    head_low = "\n".join(lines[:40]).lower()

    dose_scale, dose_unit = (0.01, "cGy") if "cgy" in head_low else ((0.001, "mGy") if "mgy" in head_low else (1.0, "Gy"))
    len_scale, len_unit = (10.0, "cm") if re.search(r"\bcm\b", head_low) and not re.search(r"\bmm\b", head_low) else (1.0, "mm")

    x_mm: np.ndarray | None = None
    y_vals: list[float] = []
    rows: list[list[float]] = []

    for ln in lines:
        s = ln.strip()
        if not s or s.startswith("#"):
            continue
        toks = [t.strip() for t in re.split(r"[\t,; ]+", s) if t.strip()]
        if x_mm is None:
            cand = list(toks)
            while cand:
                try:
                    float(cand[0])
                    break
                except ValueError:
                    cand.pop(0)
            if len(cand) >= 3:
                try:
                    vals = np.array([float(v) for v in cand], dtype=np.float64)
                    diffs = np.diff(vals)
                    if np.all(diffs > 0) or np.all(diffs < 0):
                        x_mm = vals * len_scale
                        continue
                except ValueError:
                    pass
        else:
            if len(toks) >= x_mm.size + 1:
                try:
                    y_vals.append(float(toks[0]) * len_scale)
                    rows.append([float(v) * dose_scale for v in toks[1 : x_mm.size + 1]])
                except ValueError:
                    if rows:
                        break
                    continue

    if x_mm is None or len(y_vals) < 2:
        raise ValueError(f"Could not parse 2D matrix from ScandiDos Delta4 file {path.name}")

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
        ndim=2,
        dose_gy=dose,
        x_mm=x_mm,
        y_mm=y_mm,
        spacing_mm=(abs(dy), abs(dx)),
        source_format="ScandiDos Delta4 Wing Plane (.txt/.csv)",
        vendor="ScandiDos AB",
        detector_model=f"ScandiDos Delta4 Diode Wing ({dose.shape[0]}×{dose.shape[1]}, {0.5*(abs(dx)+abs(dy)):.1f} mm)",
        original_dose_unit=dose_unit,
        plane_orientation="2D Delta4 Wing Plane",
        source_files=[path.name],
        warnings=[
            "ScandiDos Delta4 planar wing export loaded; ensure the paired TPS dose plane matches the corresponding Delta4 detector wing orientation."
        ],
        metadata={"original_length_unit": len_unit},
    )
