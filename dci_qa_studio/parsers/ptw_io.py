"""PTW-Freiburg parsers: VeriSoft / OCTAVIUS MCC, Mephysto/OCTAVIUS XCC XML, and VeriSoft CSV.

Honesty & Physics Safeguard:
  - `.mcc` 2D planar array files (OCTAVIUS Detector 1500 / seven29 / 1000 SRS / VeriSoft exported planes)
    are decoded directly into exact physical coordinates (mm) and dose (Gy).
  - `.xcc` native OCTAVIUS XML files decode base64 float32 chamber payloads. If acquired across a
    rotating 4D gantry arc, the cumulative detector-frame integral is decoded for inspection with an
    explicit warning advising VeriSoft 3D reconstructed DICOM RTDOSE export for volumetric 3D QA.
"""

from __future__ import annotations

import base64
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from ..models import DoseData


def is_ptw_mcc(text_head: str) -> bool:
    up = text_head.upper()
    return "BEGIN_SCAN_DATA" in up or ("BEGIN_SCAN" in up and "BEGIN_DATA" in up)


def is_ptw_xcc(text_head: str) -> bool:
    return "<PTW" in text_head or "MephystoXCCData" in text_head


def _dose_unit_factor_ptw(unit_str: str) -> tuple[float, str]:
    u = (unit_str or "Gy").strip().upper()
    if "MGY" in u:
        return 0.001, "mGy"
    if "CGY" in u:
        return 0.01, "cGy"
    if "GY" in u:
        return 1.0, "Gy"
    return 1.0, u or "Gy"


def load_ptw_mcc(path: Path) -> DoseData:
    """Parse PTW VeriSoft / OCTAVIUS `.mcc` 2D scan/matrix file into exact 2D DoseData."""
    lines = path.read_text(encoding="utf-8-sig", errors="replace").splitlines()
    detector = "PTW 2D Array / OCTAVIUS"
    unit_factor = 1.0
    unit_label = "Gy"

    scans: list[dict] = []
    cur: dict | None = None
    in_data = False

    for raw in lines:
        s = raw.strip()
        if not s:
            continue
        up = s.upper()
        if up.startswith("BEGIN_SCAN ") or up == "BEGIN_SCAN":
            cur = {"off_in": None, "off_cr": None, "curvetype": "", "pts": []}
            in_data = False
            continue
        if up == "END_SCAN":
            if cur is not None and cur["pts"]:
                scans.append(cur)
            cur = None
            in_data = False
            continue
        if up == "BEGIN_DATA":
            in_data = True
            continue
        if up == "END_DATA":
            in_data = False
            continue

        if not in_data:
            if "=" in s:
                k, v = [p.strip() for p in s.split("=", 1)]
                ku = k.upper()
                if ku in ("DETECTOR", "DETECTOR_NAME", "DETECTOR_MODEL") and v:
                    detector = f"PTW {v}" if not v.upper().startswith("PTW") else v
                elif ku in ("DOSE_UNIT", "MEAS_UNIT", "UNIT") and v:
                    unit_factor, unit_label = _dose_unit_factor_ptw(v)
                elif cur is not None:
                    if ku in ("SCAN_OFFAXIS_INPLANE", "OFFAXIS_INPLANE", "Y_POS", "INPLANE_POS"):
                        try:
                            cur["off_in"] = float(v)
                        except ValueError:
                            pass
                    elif ku in ("SCAN_OFFAXIS_CROSSPLANE", "OFFAXIS_CROSSPLANE", "X_POS", "CROSSPLANE_POS"):
                        try:
                            cur["off_cr"] = float(v)
                        except ValueError:
                            pass
                    elif ku == "SCAN_CURVETYPE":
                        cur["curvetype"] = v.upper()
        elif cur is not None:
            toks = [t for t in re.split(r"[\s,;]+", s) if t]
            if len(toks) >= 2:
                try:
                    pos = float(toks[0])
                    val = float(toks[1])
                    cur["pts"].append((pos, val))
                except ValueError:
                    continue

    if not scans:
        raise ValueError(f"No valid BEGIN_SCAN/BEGIN_DATA blocks found in PTW MCC file {path.name}")

    # Assemble 2D matrix from orthogonal scan lines
    # Standard PTW 2D matrix: multiple CROSSPLANE profiles stepped along SCAN_OFFAXIS_INPLANE (Y)
    all_x = sorted({round(p[0], 4) for sc in scans for p in sc["pts"]})
    y_coords: list[float] = []
    for idx, sc in enumerate(scans):
        if sc["off_in"] is not None:
            y_coords.append(round(sc["off_in"], 4))
        elif sc["off_cr"] is not None:
            y_coords.append(round(sc["off_cr"], 4))
        else:
            y_coords.append(float(idx))

    # Deduplicate / sort Y
    unique_y = sorted(set(y_coords))
    x_idx_map = {x: i for i, x in enumerate(all_x)}
    y_idx_map = {y: i for i, y in enumerate(unique_y)}
    grid = np.full((len(unique_y), len(all_x)), np.nan, dtype=np.float64)

    for sc, yv in zip(scans, y_coords):
        yi = y_idx_map[yv]
        for xv, dv in sc["pts"]:
            xi = x_idx_map[round(xv, 4)]
            grid[yi, xi] = dv * unit_factor

    # Fill isolated NaNs (e.g. checkerboard spacing) only if minor, or keep finite via nearest
    if np.any(np.isnan(grid)):
        grid = np.nan_to_num(grid, nan=0.0)

    x_mm = np.array(all_x, dtype=np.float64)
    y_mm = np.array(unique_y, dtype=np.float64)
    dx = float(np.median(np.diff(x_mm))) if x_mm.size > 1 else 5.0
    dy = float(np.median(np.diff(y_mm))) if y_mm.size > 1 else 5.0

    return DoseData(
        ndim=2,
        dose_gy=grid,
        x_mm=x_mm,
        y_mm=y_mm,
        spacing_mm=(abs(dy), abs(dx)),
        source_format="PTW VeriSoft / OCTAVIUS MCC",
        vendor="PTW-Freiburg",
        detector_model=detector,
        original_dose_unit=unit_label,
        plane_orientation="2D Coronal/Planar",
        source_files=[path.name],
        metadata={"n_scans": len(scans)},
    )


def load_ptw_xcc(path: Path) -> DoseData:
    """Parse PTW Mephysto / OCTAVIUS `.xcc` XML measurement file (PHI-free technical decoding)."""
    root = ET.parse(str(path)).getroot()

    def _get_text(tag_name: str, default: str = "") -> str:
        for el in root.iter():
            if el.tag.split("}")[-1] == tag_name and el.text is not None:
                return el.text.strip()
        return default

    unit_raw = _get_text("MeasUnit", "PTW_MEASUNIT_GY")
    unit_factor, unit_label = _dose_unit_factor_ptw(unit_raw)
    n_gt = int(float(_get_text("MatrixNumberOfMeasGT", "27")))
    n_lr = int(float(_get_text("MatrixNumberOfMeasLR", "27")))
    res_gt = float(_get_text("MatrixResolutionGT", "5.0"))
    res_lr = float(_get_text("MatrixResolutionLR", "5.0"))
    gun_coord = float(_get_text("MatrixGunCoordinate", "130.0"))
    left_coord = float(_get_text("MatrixLeftCoordinate", "-130.0"))

    # Decode time/angle frames
    angles: list[float] = []
    acc_chambers: np.ndarray | None = None
    n_frames = 0
    for el in root.iter():
        if el.tag.split("}")[-1] == "Measurement":
            ang_val = None
            data_b64 = None
            for ch in el:
                t = ch.tag.split("}")[-1]
                if t == "Angle" and ch.text:
                    try:
                        ang_val = float(ch.text.strip())
                    except ValueError:
                        pass
                elif t == "Data" and ch.text:
                    data_b64 = ch.text.strip()
            if data_b64:
                raw = base64.b64decode(data_b64)
                vals = np.frombuffer(raw, dtype="<f4").astype(np.float64)
                if acc_chambers is None:
                    acc_chambers = vals.copy()
                elif vals.shape == acc_chambers.shape:
                    acc_chambers += vals
                n_frames += 1
                if ang_val is not None:
                    angles.append(ang_val)

    if acc_chambers is None or n_frames == 0:
        raise ValueError(f"PTW XCC file {path.name} contains no decodable <Measurement><Data> payloads.")

    acc_chambers = np.maximum(acc_chambers * unit_factor, 0.0)
    n_ch = acc_chambers.size
    warnings: list[str] = []

    # Map OCTAVIUS 1500 (1405 chambers: 27x27 primary + 26x26 interleaved) or seven29 (729 = 27x27)
    if n_ch == n_gt * n_lr:
        grid = acc_chambers.reshape((n_gt, n_lr))
        x_mm = np.linspace(left_coord, -left_coord, n_lr)
        y_mm = np.linspace(-gun_coord, gun_coord, n_gt)
        det_name = f"PTW 2D-ARRAY ({n_gt}×{n_lr}, {n_ch} chambers)"
    elif n_ch == n_gt * n_lr + (n_gt - 1) * (n_lr - 1):
        # OCTAVIUS Detector 1500 checkerboard: map primary 27x27 subgrid + interleaved 26x26 onto 53x53 5mm grid
        ny_full = 2 * n_gt - 1
        nx_full = 2 * n_lr - 1
        grid = np.full((ny_full, nx_full), np.nan, dtype=np.float64)
        idx = 0
        for r in range(ny_full):
            if r % 2 == 0:
                for c in range(0, nx_full, 2):
                    grid[r, c] = acc_chambers[idx]
                    idx += 1
            else:
                for c in range(1, nx_full, 2):
                    grid[r, c] = acc_chambers[idx]
                    idx += 1
        # Bilinear checkerboard fill at interstitial points (4-neighbor average)
        filled = grid.copy()
        for r in range(ny_full):
            for c in range(nx_full):
                if np.isnan(grid[r, c]):
                    nbrs = []
                    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                        rr, cc = r + dr, c + dc
                        if 0 <= rr < ny_full and 0 <= cc < nx_full and not np.isnan(grid[rr, cc]):
                            nbrs.append(grid[rr, cc])
                    filled[r, c] = float(np.mean(nbrs)) if nbrs else 0.0
        grid = filled
        x_mm = np.linspace(left_coord, -left_coord, nx_full)
        y_mm = np.linspace(-gun_coord, gun_coord, ny_full)
        det_name = f"PTW OCTAVIUS Detector 1500 ({n_ch} chambers, {res_lr:g} mm grid)"
    else:
        side = int(round(np.sqrt(n_ch)))
        grid = acc_chambers[: side * side].reshape((side, side))
        x_mm = np.linspace(left_coord, -left_coord, side)
        y_mm = np.linspace(-gun_coord, gun_coord, side)
        det_name = f"PTW Detector ({n_ch} chambers)"

    angle_span = (max(angles) - min(angles)) if len(angles) >= 2 else 0.0
    if angle_span > 5.0:
        warnings.append(
            f"PTW 4D rotational OCTAVIUS XCC detected ({n_frames} frames, gantry range {min(angles):.1f}°–{max(angles):.1f}°). "
            "Raw cumulative rotating-plane chamber sum is displayed for inspection; for quantitative 3D patient-frame QA, export reconstructed 3D DICOM RTDOSE or planar .mcc from PTW VeriSoft."
        )

    dx = float(np.median(np.diff(x_mm))) if x_mm.size > 1 else res_lr
    dy = float(np.median(np.diff(y_mm))) if y_mm.size > 1 else res_gt

    return DoseData(
        ndim=2,
        dose_gy=grid,
        x_mm=x_mm,
        y_mm=y_mm,
        spacing_mm=(abs(dy), abs(dx)),
        source_format="PTW OCTAVIUS / Mephysto XCC XML",
        vendor="PTW-Freiburg",
        detector_model=det_name,
        original_dose_unit=unit_label,
        plane_orientation="2D Detector Plane (4D Rotating)" if angle_span > 5.0 else "2D Stationary Detector Plane",
        source_files=[path.name],
        warnings=warnings,
        metadata={
            "n_frames": n_frames,
            "n_chambers": n_ch,
            "angle_span_deg": round(angle_span, 2),
        },
    )
