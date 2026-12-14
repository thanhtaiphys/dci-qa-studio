"""Sun Nuclear Corporation (SNC) parsers: MapCHECK / MapCHECK 2 / 3 / SRS MapCHECK & ArcCHECK.

Supports standard SNC Patient ASCII `.txt` / `.snc` and ArcCHECK `.acm` exports:
  - Auto-selects 'Dose Interpolated' (preferred), 'Dose Measured', 'Corrected', or 'Dose Counts'.
  - Auto-converts cm -> mm and cGy/mGy -> Gy.
  - Strictly strips any patient/plan PHI header strings.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from ..models import DoseData


def is_sunnuclear_text(text_head: str) -> bool:
    low = text_head.lower()
    markers = (
        "sun nuclear", "snc patient", "mapcheck", "arccheck",
        "dose interpolated", "dose counts", "raw counts", "dose measured",
        "detector type:", "snc:",
    )
    return any(m in low for m in markers)


def load_sunnuclear_txt(path: Path) -> DoseData:
    """Parse Sun Nuclear MapCHECK (.txt/.snc) or ArcCHECK (.acm/.txt) ASCII dose exports."""
    lines = path.read_text(encoding="utf-8-sig", errors="replace").splitlines()
    full_low = "\n".join(lines[:80]).lower()

    is_arccheck = "arccheck" in full_low or path.suffix.lower() == ".acm"
    detector = "Sun Nuclear ArcCHECK (Cylindrical Diode Array)" if is_arccheck else "Sun Nuclear MapCHECK Diode Array"
    if "mapcheck 3" in full_low or "mapcheck3" in full_low:
        detector = "Sun Nuclear MapCHECK 3"
    elif "mapcheck 2" in full_low or "mapcheck2" in full_low:
        detector = "Sun Nuclear MapCHECK 2"
    elif "srs mapcheck" in full_low:
        detector = "Sun Nuclear SRS MapCHECK"

    # Detect dose unit (SNC Patient default is cGy unless Gy or mGy explicitly stated)
    dose_unit = "cGy"
    dose_scale = 0.01
    for ln in lines[:80]:
        ll = ln.lower()
        if "unit" in ll or "dose" in ll:
            if re.search(r"\bmgy\b", ll):
                dose_unit, dose_scale = "mGy", 0.001
                break
            if re.search(r"\bcgy\b", ll):
                dose_unit, dose_scale = "cGy", 0.01
                break
            if re.search(r"\bgy\b", ll):
                dose_unit, dose_scale = "Gy", 1.0
                break

    # Detect coordinate length unit (SNC exports typically use cm unless mm specified)
    len_scale = 10.0  # cm -> mm
    len_unit = "cm"
    for ln in lines[:80]:
        ll = ln.lower()
        if ("x-axis" in ll or "y-axis" in ll or "position" in ll or "grid" in ll or "col" in ll) and "(mm)" in ll:
            len_scale, len_unit = 1.0, "mm"
            break

    # Find best dose block ('Dose Interpolated' > 'Dose Measured' > 'Corrected' > 'Dose Counts' > generic matrix)
    block_priority = [
        "dose interpolated",
        "interpolated dose",
        "dose measured",
        "corrected",
        "dose counts",
        "dose:",
    ]
    start_idx = 0
    chosen_section = "Primary Matrix"
    for marker in block_priority:
        for i, ln in enumerate(lines):
            if marker in ln.lower() and not ln.strip().startswith("#"):
                start_idx = i + 1
                chosen_section = ln.strip()
                break
        if start_idx > 0:
            break

    # Parse X-axis header row & data rows after start_idx
    x_vals: np.ndarray | None = None
    y_vals: list[float] = []
    rows: list[list[float]] = []

    for ln in lines[start_idx:]:
        s = ln.strip()
        if not s:
            if rows:
                break
            continue
        low = s.lower()
        # Stop if a new non-numeric section header starts after data rows have been read
        if rows and any(k in low for k in ("dose ", "raw ", "statistics", "summary", "profile", "corrected")):
            break

        # Check explicit unit hints on axis header line
        if x_vals is None:
            if "mm" in low and ("x" in low or "y" in low or "col" in low):
                len_scale, len_unit = 1.0, "mm"
            elif "cm" in low and ("x" in low or "y" in low or "col" in low):
                len_scale, len_unit = 10.0, "cm"

            # Extract numeric tokens from X-axis header (drop non-numeric leading labels without eating '-' signs!)
            raw_toks = [t.strip() for t in re.split(r"[\t,; ]+", s) if t.strip()]
            while raw_toks:
                try:
                    float(raw_toks[0])
                    break
                except ValueError:
                    raw_toks.pop(0)
            nums = []
            ok = True
            for t in raw_toks:
                try:
                    nums.append(float(t))
                except ValueError:
                    ok = False
                    break
            if ok and len(nums) >= 3:
                # Verify monotonic X coordinates
                diffs = np.diff(nums)
                if np.all(diffs > 0) or np.all(diffs < 0):
                    x_vals = np.array(nums, dtype=np.float64) * len_scale
                    continue
        else:
            toks = [t for t in re.split(r"[\t,; ]+", s) if t]
            if len(toks) >= x_vals.size + 1:
                try:
                    yv = float(toks[0]) * len_scale
                    vals = [float(v) * dose_scale for v in toks[1 : x_vals.size + 1]]
                    y_vals.append(yv)
                    rows.append(vals)
                except ValueError:
                    continue

    if x_vals is None or len(y_vals) < 2:
        raise ValueError(f"Could not parse 2D dose matrix from Sun Nuclear file {path.name}")

    x_mm = x_vals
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

    warnings: list[str] = []
    if is_arccheck:
        warnings.append(
            "ArcCHECK cylindrical export detected: coordinates represent the unwrapped cylindrical diode surface; pair with ArcCHECK-projected planned dose plane."
        )

    return DoseData(
        ndim=2,
        dose_gy=dose,
        x_mm=x_mm,
        y_mm=y_mm,
        spacing_mm=(abs(dy), abs(dx)),
        source_format="Sun Nuclear ArcCHECK (.acm/.txt)" if is_arccheck else "Sun Nuclear MapCHECK (.txt/.snc)",
        vendor="Sun Nuclear Corporation",
        detector_model=detector,
        original_dose_unit=dose_unit,
        plane_orientation="2D Cylindrical Unwrapped" if is_arccheck else "2D Coronal/Planar",
        source_files=[path.name],
        warnings=warnings,
        metadata={"section_parsed": chosen_section, "original_length_unit": len_unit},
    )
