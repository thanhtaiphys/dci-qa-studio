"""IBA Dosimetry parsers: myQA Patients CSV, OmniPro-I'mRT OPG, and IBA ASCII planar exports.

Strictly strips PHI from the IBA 'Name:' metadata line.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from ..models import DoseData

_UNIT_SCALE_GY = {"gy": 1.0, "cgy": 0.01, "mgy": 0.001}
_LEN_SCALE_MM = {"mm": 1.0, "cm": 10.0}


def _infer_iba_detector(shape: tuple[int, int], spacing_mm: float) -> str:
    if shape == (39, 39) or abs(spacing_mm - 6.50) < 0.25:
        return "IBA MatriXX Resolution (6.50 mm)"
    if shape == (32, 32) or abs(spacing_mm - 7.62) < 0.25:
        return "IBA MatriXX Evolution / FFF (7.62 mm)"
    if abs(spacing_mm - 1.0) < 0.15:
        return "IBA myQA TPS Reference Plane (1.0 mm)"
    return f"IBA Planar Array ({shape[0]}×{shape[1]}, {spacing_mm:.2f} mm)"


def is_iba_csv(text_head: str) -> bool:
    low = text_head.lower()
    return ("length unit:" in low and "dose unit:" in low) or ("omnipro" in low and "," in low)


def is_iba_opg(text_head: str) -> bool:
    low = text_head.lower()
    return "<opimrtascii>" in low or "<asciiheader>" in low or "<asciibody>" in low


def load_iba_csv(path: Path) -> DoseData:
    """Parse IBA myQA Patients / OmniPro-I'mRT 2D CSV dose plane (auto-converting units to mm & Gy)."""
    lines = path.read_text(encoding="utf-8-sig", errors="replace").splitlines()
    if len(lines) < 3:
        raise ValueError(f"IBA CSV file too short: {path.name}")

    header = lines[0]  # Deliberately NOT storing Name field to prevent PHI exposure
    m_len = re.search(r"length\s*unit\s*:\s*([a-zA-Z]+)", header, re.I)
    m_dose = re.search(r"dose\s*unit\s*:\s*([a-zA-Z]+)", header, re.I)
    len_unit = m_len.group(1).lower() if m_len else "mm"
    dose_unit = m_dose.group(1).lower() if m_dose else "mgy"
    len_scale = _LEN_SCALE_MM.get(len_unit, 1.0)
    dose_scale = _UNIT_SCALE_GY.get(dose_unit, 0.001)

    # Find X-axis row (first row with >= 3 numeric tokens)
    x_idx = 1
    x_mm = np.empty(0, dtype=np.float64)
    for idx in range(1, min(len(lines), 10)):
        toks = [t.strip() for t in lines[idx].split(",") if t.strip() != ""]
        try:
            vals = [float(t) for t in toks]
            if len(vals) >= 3:
                x_mm = np.array(vals, dtype=np.float64) * len_scale
                x_idx = idx
                break
        except ValueError:
            continue

    if x_mm.size < 2:
        raise ValueError(f"Could not locate X-axis coordinates in IBA CSV {path.name}")

    y_vals: list[float] = []
    rows: list[list[float]] = []
    for line in lines[x_idx + 1 :]:
        s = line.strip()
        if not s:
            continue
        parts = [p.strip() for p in s.split(",")]
        if len(parts) < x_mm.size + 1:
            continue
        try:
            y_vals.append(float(parts[0]) * len_scale)
            rows.append([float(v) * dose_scale for v in parts[1 : x_mm.size + 1]])
        except ValueError:
            continue

    if len(y_vals) < 2:
        raise ValueError(f"No valid dose rows parsed in IBA CSV {path.name}")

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
    sp_avg = 0.5 * (dx + dy)

    return DoseData(
        ndim=2,
        dose_gy=dose,
        x_mm=x_mm,
        y_mm=y_mm,
        spacing_mm=(dy, dx),
        source_format="IBA myQA Patients CSV",
        vendor="IBA Dosimetry",
        detector_model=_infer_iba_detector(dose.shape, sp_avg),
        original_dose_unit=dose_unit.upper(),
        plane_orientation="2D Coronal/Planar",
        source_files=[path.name],
        metadata={"original_length_unit": len_unit},
    )


def load_iba_opg(path: Path) -> DoseData:
    """Parse IBA OmniPro-I'mRT `.opg` ASCII 2D dose matrix."""
    lines = path.read_text(encoding="utf-8-sig", errors="replace").splitlines()
    data_factor = 1.0
    dose_unit = "cgy"
    len_unit = "cm"
    in_body = False
    x_mm: np.ndarray | None = None
    y_vals: list[float] = []
    rows: list[list[float]] = []

    for line in lines:
        s = line.strip()
        low = s.lower()
        if not s:
            continue
        if "<asciibody>" in low:
            in_body = True
            continue
        if "</asciibody>" in low:
            break
        if not in_body:
            if low.startswith("data factor:"):
                try:
                    data_factor = float(s.split(":", 1)[1].strip())
                except ValueError:
                    pass
            elif low.startswith("data unit:"):
                u = s.split(":", 1)[1].strip().lower()
                if "mgy" in u:
                    dose_unit = "mgy"
                elif "cgy" in u:
                    dose_unit = "cgy"
                elif "gy" in u:
                    dose_unit = "gy"
            elif "length unit" in low:
                u = s.split(":", 1)[1].strip().lower()
                if "mm" in u:
                    len_unit = "mm"
                elif "cm" in u:
                    len_unit = "cm"
            continue

        # Inside <asciibody>
        if low.startswith("x[") or low.startswith("x("):
            if "mm" in low:
                len_unit = "mm"
            elif "cm" in low:
                len_unit = "cm"
            after = re.sub(r"^x\s*[\[\(][^\]\)]*[\]\)]\s*:?\s*", "", s, flags=re.I)
            toks = [t for t in re.split(r"[\s,;]+", after.strip()) if t]
            x_mm = np.array([float(t) for t in toks], dtype=np.float64) * _LEN_SCALE_MM.get(len_unit, 10.0)
            continue
        if low.startswith("y[") or low.startswith("y("):
            if "mm" in low:
                len_unit = "mm"
            elif "cm" in low:
                len_unit = "cm"
            continue

        if x_mm is not None:
            toks = [t for t in re.split(r"[\s,;]+", s) if t]
            if len(toks) >= x_mm.size + 1:
                try:
                    y_vals.append(float(toks[0]) * _LEN_SCALE_MM.get(len_unit, 10.0))
                    rows.append([float(v) for v in toks[1 : x_mm.size + 1]])
                except ValueError:
                    continue

    if x_mm is None or len(y_vals) < 2:
        raise ValueError(f"Could not parse valid 2D matrix from IBA OPG file {path.name}")

    dose_scale = _UNIT_SCALE_GY.get(dose_unit, 0.01) * data_factor
    y_mm = np.array(y_vals, dtype=np.float64)
    dose = np.array(rows, dtype=np.float64) * dose_scale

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
        spacing_mm=(dy, dx),
        source_format="IBA OmniPro-I'mRT OPG",
        vendor="IBA Dosimetry",
        detector_model=_infer_iba_detector(dose.shape, 0.5 * (dx + dy)),
        original_dose_unit=dose_unit.upper(),
        plane_orientation="2D Coronal/Planar",
        source_files=[path.name],
        metadata={"data_factor": data_factor, "original_length_unit": len_unit},
    )
