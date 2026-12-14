"""PHI-free DICOM RTSTRUCT parser, 3D mask rasterizer, and per-ROI Gamma / DCI / DVH evaluator."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from matplotlib.path import Path as MplPath

from .dicom_io import _safe_dcmread


@dataclass
class ROIStructure:
    roi_number: int
    name: str
    roi_type: str  # PTV, CTV, GTV, ORGAN, EXTERNAL, etc.
    color_rgb: tuple[int, int, int] = (59, 130, 246)
    contours_mm: list[np.ndarray] = field(default_factory=list)  # list of (M, 3) [x, y, z] arrays


@dataclass
class RTStructData:
    structure_set_label: str
    rois: list[ROIStructure] = field(default_factory=list)
    source_file: str = ""
    warnings: list[str] = field(default_factory=list)

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "structure_set_label": self.structure_set_label,
            "n_rois": len(self.rois),
            "roi_names": [r.name for r in self.rois],
            "source_file": self.source_file,
            "warnings": self.warnings,
        }


def load_dicom_rtstruct(path: Path) -> RTStructData:
    """Parse de-identified contour geometry from a DICOM RTSTRUCT file."""
    ds = _safe_dcmread(
        path,
        stop_before_pixels=True,
        specific_tags=[
            "Modality", "SOPClassUID", "StructureSetLabel",
            "StructureSetROISequence", "ROIContourSequence", "RTROIObservationsSequence",
        ],
    )
    mod = str(getattr(ds, "Modality", "")).upper()
    if mod != "RTSTRUCT":
        raise ValueError(f"Expected DICOM RTSTRUCT, got Modality={mod!r} in {path.name}")

    name_map: dict[int, str] = {}
    for item in getattr(ds, "StructureSetROISequence", []):
        num = int(getattr(item, "ROINumber", -1))
        name_map[num] = str(getattr(item, "ROIName", f"ROI_{num}"))

    type_map: dict[int, str] = {}
    for obs in getattr(ds, "RTROIObservationsSequence", []):
        num = int(getattr(obs, "ReferencedROINumber", -1))
        type_map[num] = str(getattr(obs, "RTROIInterpretedType", "ORGAN")).upper()

    rois: list[ROIStructure] = []
    for rc in getattr(ds, "ROIContourSequence", []):
        num = int(getattr(rc, "ReferencedROINumber", -1))
        name = name_map.get(num, f"ROI_{num}")
        rtype = type_map.get(num, "PTV" if "PTV" in name.upper() else "ORGAN")
        col_raw = getattr(rc, "ROIDisplayColor", [59, 130, 246])
        col = tuple(int(c) for c in col_raw[:3]) if len(col_raw) >= 3 else (59, 130, 246)

        contours: list[np.ndarray] = []
        for cs in getattr(rc, "ContourSequence", []):
            cd = getattr(cs, "ContourData", None)
            if cd is not None and len(cd) >= 9:
                pts = np.asarray([float(v) for v in cd], dtype=np.float64).reshape(-1, 3)
                contours.append(pts)
        if contours:
            rois.append(ROIStructure(roi_number=num, name=name, roi_type=rtype, color_rgb=col, contours_mm=contours))

    return RTStructData(
        structure_set_label=str(getattr(ds, "StructureSetLabel", "RTSTRUCT")),
        rois=rois,
        source_file=path.name,
    )


def rasterize_roi_mask_3d(
    roi: ROIStructure,
    x_mm: np.ndarray,
    y_mm: np.ndarray,
    z_mm: np.ndarray,
) -> np.ndarray:
    """Rasterize closed axial RTSTRUCT polygons onto a 3D (nz, ny, nx) boolean voxel mask."""
    nz, ny, nx = z_mm.size, y_mm.size, x_mm.size
    mask = np.zeros((nz, ny, nx), dtype=bool)
    if not roi.contours_mm:
        return mask

    dz = float(np.median(np.diff(z_mm))) if nz > 1 else 3.0
    yy, xx = np.meshgrid(y_mm, x_mm, indexing="ij")
    grid_xy = np.column_stack([xx.ravel(), yy.ravel()])

    for pts in roi.contours_mm:
        z_c = float(np.median(pts[:, 2]))
        iz = int(np.argmin(np.abs(z_mm - z_c)))
        if abs(float(z_mm[iz]) - z_c) > 0.75 * abs(dz) + 1e-3:
            continue
        poly = MplPath(pts[:, :2])
        inside = poly.contains_points(grid_xy).reshape((ny, nx))
        # XOR handles concentric holes cleanly
        mask[iz] ^= inside
    return mask


def compute_dvh_curve(dose_vals: np.ndarray, d_max_axis: float, n_bins: int = 100) -> tuple[list[float], list[float]]:
    """Compute cumulative DVH / DAH curve (% volume >= D) across [0, d_max_axis]."""
    vals = dose_vals[np.isfinite(dose_vals)]
    bins = np.linspace(0.0, max(d_max_axis, 1e-6), n_bins + 1)
    if vals.size == 0:
        return [round(float(b), 3) for b in bins], [0.0] * bins.size
    s = np.sort(vals)
    n = s.size
    pct = 100.0 * (n - np.searchsorted(s, bins, side="left")) / n
    return [round(float(b), 3) for b in bins], [round(float(p), 2) for p in pct]


def evaluate_roi_masks(
    roi_masks: dict[str, dict[str, Any]],
    ref_dose: np.ndarray,
    eval_dose: np.ndarray,
    gamma_map: np.ndarray,
    voxel_vol_cc: float,
    dci_fn,
    delta_d_pct: float = 2.0,
    d_high_pct: float = 95.0,
) -> list[dict[str, Any]]:
    """Compute structure-specific Gamma, DCI, and DVH metrics (D98, D95, Dmean, D2, Dmax) per ROI."""
    d_axis_max = max(float(np.nanmax(ref_dose)), float(np.nanmax(eval_dose)), 1e-6) * 1.04
    results: list[dict[str, Any]] = []

    for name, info in roi_masks.items():
        mask = info["mask"]
        n_vox = int(np.sum(mask))
        if n_vox < 3:
            continue
        r_v = ref_dose[mask]
        e_v = eval_dose[mask]
        g_v = gamma_map[mask]
        g_fin = g_v[np.isfinite(g_v)]

        gpr = float(100.0 * np.mean(g_fin <= 1.0)) if g_fin.size else float("nan")
        g95 = float(np.percentile(g_fin, 95.0)) if g_fin.size else float("nan")
        g999 = float(np.percentile(g_fin, 99.9)) if g_fin.size else float("nan")
        gmax = float(np.max(g_fin)) if g_fin.size else float("nan")

        # Per-ROI DCI (safe try if ROI dose is very low)
        dci_pr, dci_95 = None, None
        if float(np.max(r_v)) > 1e-6:
            try:
                dm = dci_fn(r_v, e_v, delta_d_pct=delta_d_pct, d_high_pct=d_high_pct, method="sorted")
                dci_pr = None if np.isnan(dm.dci_pass_rate) else round(float(dm.dci_pass_rate), 2)
                dci_95 = "Inf" if np.isposinf(dm.p95_dci) else (None if np.isnan(dm.p95_dci) else round(float(dm.p95_dci), 3))
            except Exception:
                pass

        d98_r, d95_r, dmean_r, d2_r, dmax_r = (
            float(np.percentile(r_v, 2.0)),
            float(np.percentile(r_v, 5.0)),
            float(np.mean(r_v)),
            float(np.percentile(r_v, 98.0)),
            float(np.max(r_v)),
        )
        d98_e, d95_e, dmean_e, d2_e, dmax_e = (
            float(np.percentile(e_v, 2.0)),
            float(np.percentile(e_v, 5.0)),
            float(np.mean(e_v)),
            float(np.percentile(e_v, 98.0)),
            float(np.max(e_v)),
        )
        d_bins, r_dvh = compute_dvh_curve(r_v, d_axis_max, n_bins=80)
        _, e_dvh = compute_dvh_curve(e_v, d_axis_max, n_bins=80)

        def _safe_rel_pct(ev_v: float, ref_v: float) -> float | None:
            # Avoid division blowup when reference dose is near zero (<2% of max axis dose)
            if ref_v < 0.02 * d_axis_max:
                return None
            return round(100.0 * (ev_v - ref_v) / ref_v, 2)

        results.append({
            "name": name,
            "roi_type": info.get("roi_type", "ORGAN"),
            "color_rgb": list(info.get("color_rgb", (59, 130, 246))),
            "n_voxels": n_vox,
            "volume_cc": round(n_vox * voxel_vol_cc, 2),
            "gpr_pct": None if np.isnan(gpr) else round(gpr, 2),
            "gamma_95": None if np.isnan(g95) else round(g95, 3),
            "gamma_999": None if np.isnan(g999) else round(g999, 3),
            "gamma_max": None if np.isnan(gmax) else round(gmax, 3),
            "dci_pr_pct": dci_pr,
            "dci_95": dci_95,
            "ref_d98_gy": round(d98_r, 3),
            "ref_d95_gy": round(d95_r, 3),
            "ref_dmean_gy": round(dmean_r, 3),
            "ref_d2_gy": round(d2_r, 3),
            "ref_dmax_gy": round(dmax_r, 3),
            "eval_d95_gy": round(d95_e, 3),
            "eval_dmean_gy": round(dmean_e, 3),
            "eval_d2_gy": round(d2_e, 3),
            "delta_d95_pct": _safe_rel_pct(d95_e, d95_r),
            "delta_dmean_pct": _safe_rel_pct(dmean_e, dmean_r),
            "delta_d2_pct": _safe_rel_pct(d2_e, d2_r),
            "dvh_dose_gy": d_bins,
            "dvh_ref_pct": r_dvh,
            "dvh_eval_pct": e_dvh,
        })
    return results
