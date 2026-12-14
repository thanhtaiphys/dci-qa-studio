"""Coordinate harmonization, detector orientation correction, 3D->2D slicing, 2D/3D auto-align, and normalization."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import rotate as ndi_rotate
from scipy.optimize import minimize

from .models import AnalysisConfig, DoseData, RTPlanSummary


def apply_2d_detector_orientation(
    dose_obj: DoseData,
    flip_x: bool = False,
    flip_y: bool = False,
    rot90_k: int = 0,
    rot_deg: float = 0.0,
) -> tuple[DoseData, list[str]]:
    """Apply detector Flip X/Y, 90-degree rotations, and fine in-plane rotation to a 2D DoseData."""
    if dose_obj.ndim != 2:
        return dose_obj, []
    arr = dose_obj.dose_gy.copy()
    x_mm = dose_obj.x_mm.copy()
    y_mm = dose_obj.y_mm.copy()
    ops: list[str] = []

    k = int(rot90_k) % 4
    if k != 0:
        arr = np.rot90(arr, k=k)
        if k % 2 == 1:
            x_mm, y_mm = y_mm.copy(), x_mm.copy()
        ops.append(f"Rot90×{k}")

    if flip_x:
        arr = arr[:, ::-1].copy()
        ops.append("FlipX")
    if flip_y:
        arr = arr[::-1, :].copy()
        ops.append("FlipY")

    if abs(float(rot_deg)) > 1e-4:
        arr = ndi_rotate(arr, angle=float(rot_deg), reshape=False, order=1, mode="constant", cval=0.0)
        ops.append(f"Rot {float(rot_deg):+.2f}°")

    if not ops:
        return dose_obj, []

    dx = float(np.median(np.diff(x_mm))) if x_mm.size > 1 else 1.0
    dy = float(np.median(np.diff(y_mm))) if y_mm.size > 1 else 1.0
    updated = DoseData(
        ndim=2, dose_gy=arr, x_mm=x_mm, y_mm=y_mm, spacing_mm=(abs(dy), abs(dx)),
        source_format=dose_obj.source_format, vendor=dose_obj.vendor,
        detector_model=dose_obj.detector_model, original_dose_unit=dose_obj.original_dose_unit,
        plane_orientation=dose_obj.plane_orientation, isocenter_mm=dose_obj.isocenter_mm,
        source_files=list(dose_obj.source_files), warnings=list(dose_obj.warnings),
        metadata=dict(dose_obj.metadata),
    )
    return updated, ops


def extract_2d_slice_from_3d(
    vol: DoseData,
    plane: str = "coronal",
    coord_mm: float | None = None,
    isocenter_mm: tuple[float, float, float] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, str]:
    """Extract an exact interpolated 2D dose plane from a 3D DoseData volume."""
    if vol.ndim != 3 or vol.z_mm is None:
        raise ValueError("extract_2d_slice_from_3d requires a 3D DoseData volume.")

    plane_l = plane.strip().lower()
    iso = isocenter_mm or vol.isocenter_mm or (
        float(0.5 * (vol.x_mm[0] + vol.x_mm[-1])),
        float(0.5 * (vol.y_mm[0] + vol.y_mm[-1])),
        float(0.5 * (vol.z_mm[0] + vol.z_mm[-1])),
    )

    interp = RegularGridInterpolator(
        (vol.z_mm, vol.y_mm, vol.x_mm), vol.dose_gy,
        method="linear", bounds_error=False, fill_value=0.0,
    )

    if plane_l == "axial":
        z_target = float(iso[2]) if coord_mm is None else float(coord_mm)
        z_clamped = float(np.clip(z_target, vol.z_mm[0], vol.z_mm[-1]))
        yy, xx = np.meshgrid(vol.y_mm, vol.x_mm, indexing="ij")
        zz = np.full_like(xx, z_clamped)
        sl = interp(np.column_stack([zz.ravel(), yy.ravel(), xx.ravel()])).reshape(yy.shape)
        return vol.x_mm - iso[0], vol.y_mm - iso[1], sl, z_clamped, "Axial (XY @ Z)"

    if plane_l == "sagittal":
        x_target = float(iso[0]) if coord_mm is None else float(coord_mm)
        x_clamped = float(np.clip(x_target, vol.x_mm[0], vol.x_mm[-1]))
        zz, yy = np.meshgrid(vol.z_mm, vol.y_mm, indexing="ij")
        xx = np.full_like(yy, x_clamped)
        sl = interp(np.column_stack([zz.ravel(), yy.ravel(), xx.ravel()])).reshape(zz.shape)
        return vol.y_mm - iso[1], vol.z_mm - iso[2], sl, x_clamped, "Sagittal (YZ @ X)"

    y_target = float(iso[1]) if coord_mm is None else float(coord_mm)
    y_clamped = float(np.clip(y_target, vol.y_mm[0], vol.y_mm[-1]))
    zz, xx = np.meshgrid(vol.z_mm, vol.x_mm, indexing="ij")
    yy = np.full_like(xx, y_clamped)
    sl = interp(np.column_stack([zz.ravel(), yy.ravel(), xx.ravel()])).reshape(zz.shape)
    return vol.x_mm - iso[0], vol.z_mm - iso[2], sl, y_clamped, "Coronal (XZ @ Y)"


def _apply_normalization(
    ref_arr: np.ndarray,
    eval_arr: np.ndarray,
    mode: str,
    eval_native_dose: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, float]:
    mode_l = (mode or "absolute").strip().lower()
    scale = 1.0
    if mode_l == "global_max":
        r_max = float(np.nanmax(ref_arr))
        e_max = float(np.nanmax(eval_arr))
        if r_max > 0 and e_max > 0:
            scale = r_max / e_max
    elif mode_l == "isocenter":
        sl_ref = tuple(slice(max(0, s // 2 - 1), min(s, s // 2 + 2)) for s in ref_arr.shape)
        r_c = float(np.nanmean(ref_arr[sl_ref]))
        e_c = float(np.nanmean(eval_arr[sl_ref]))
        if r_c > 0 and e_c > 0:
            scale = r_c / e_c

    eval_scaled = eval_arr * scale
    native_scaled = eval_native_dose * scale if eval_native_dose is not None else None
    return ref_arr, eval_scaled, native_scaled, float(scale)


def _optimize_2d_shift(
    ref_x: np.ndarray,
    ref_y: np.ndarray,
    ref_d: np.ndarray,
    eval_interp: RegularGridInterpolator,
    max_shift_mm: float,
) -> tuple[float, float]:
    """Bounded 2D translational alignment minimizing RMSE inside >= 10% dose region."""
    mask = np.isfinite(ref_d) & (ref_d >= 0.10 * float(np.nanmax(ref_d)))
    if np.sum(mask) < 10:
        return 0.0, 0.0
    yy, xx = np.meshgrid(ref_y, ref_x, indexing="ij")
    pts_y, pts_x, tgt = yy[mask], xx[mask], ref_d[mask]

    def loss(vec):
        dy, dx = float(vec[0]), float(vec[1])
        ev = eval_interp(np.column_stack([pts_y - dy, pts_x - dx]))
        diff = ev - tgt
        return float(np.mean(diff * diff))

    res = minimize(
        loss, x0=[0.0, 0.0], method="Powell",
        bounds=[(-max_shift_mm, max_shift_mm), (-max_shift_mm, max_shift_mm)],
        options={"xtol": 0.05, "ftol": 1e-6, "maxiter": 60},
    )
    return float(res.x[1]), float(res.x[0])


def _optimize_3d_shift(
    ref_obj: DoseData,
    eval_interp: RegularGridInterpolator,
    max_shift_mm: float,
) -> tuple[float, float, float]:
    """Fast subsampled 3D translational alignment minimizing RMSE inside >= 10% dose volume."""
    rd = ref_obj.dose_gy
    mask = np.isfinite(rd) & (rd >= 0.10 * float(np.nanmax(rd)))
    idx = np.argwhere(mask)
    if idx.shape[0] < 20:
        return 0.0, 0.0, 0.0
    # Subsample up to 4,000 evenly spaced active voxels for sub-second Powell optimization
    stride = max(1, idx.shape[0] // 4000)
    idx_s = idx[::stride]
    pz = ref_obj.z_mm[idx_s[:, 0]]
    py = ref_obj.y_mm[idx_s[:, 1]]
    px = ref_obj.x_mm[idx_s[:, 2]]
    tgt = rd[idx_s[:, 0], idx_s[:, 1], idx_s[:, 2]]

    def loss(vec):
        dz, dy, dx = float(vec[0]), float(vec[1]), float(vec[2])
        ev = eval_interp(np.column_stack([pz - dz, py - dy, px - dx]))
        diff = ev - tgt
        return float(np.mean(diff * diff))

    res = minimize(
        loss, x0=[0.0, 0.0, 0.0], method="Powell",
        bounds=[(-max_shift_mm, max_shift_mm)] * 3,
        options={"xtol": 0.08, "ftol": 1e-5, "maxiter": 50},
    )
    return float(res.x[2]), float(res.x[1]), float(res.x[0])


def align_dose_pair(
    rtdose: DoseData,
    measurement: DoseData,
    rtplan: RTPlanSummary | None,
    config: AnalysisConfig,
) -> dict[str, Any]:
    """Harmonize RTDOSE and Measurement into matched 2D or 3D evaluation grids."""
    warnings: list[str] = []
    iso = (
        rtplan.primary_isocenter_mm
        if (rtplan is not None and rtplan.primary_isocenter_mm is not None)
        else (rtdose.isocenter_mm or measurement.isocenter_mm)
    )

    # Apply 2D detector orientation adjustments (Flip X/Y, Rot90, fine rot_deg) to measurement
    orient_ops: list[str] = []
    if measurement.ndim == 2 and (config.flip_x or config.flip_y or (config.rot90_k % 4) != 0 or abs(config.rot_deg) > 1e-4):
        measurement, orient_ops = apply_2d_detector_orientation(
            measurement,
            flip_x=config.flip_x,
            flip_y=config.flip_y,
            rot90_k=config.rot90_k,
            rot_deg=config.rot_deg,
        )

    # Case A: 3D RTDOSE vs 3D Measurement
    if rtdose.ndim == 3 and measurement.ndim == 3:
        ref_obj = measurement if config.reference_role == "measurement" else rtdose
        eval_obj = rtdose if config.reference_role == "measurement" else measurement

        sx, sy, sz = float(config.shift_x_mm), float(config.shift_y_mm), float(config.shift_z_mm)
        interp3 = RegularGridInterpolator(
            (eval_obj.z_mm, eval_obj.y_mm, eval_obj.x_mm), eval_obj.dose_gy,
            method="linear", bounds_error=False, fill_value=0.0,
        )
        if config.auto_align_shift:
            ox, oy, oz = _optimize_3d_shift(ref_obj, interp3, float(config.auto_align_max_mm))
            sx, sy, sz = sx + ox, sy + oy, sz + oz

        same_grid = (
            ref_obj.shape == eval_obj.shape
            and np.allclose(ref_obj.x_mm, eval_obj.x_mm, atol=1e-3)
            and np.allclose(ref_obj.y_mm, eval_obj.y_mm, atol=1e-3)
            and np.allclose(ref_obj.z_mm, eval_obj.z_mm, atol=1e-3)
            and abs(sx) < 1e-9 and abs(sy) < 1e-9 and abs(sz) < 1e-9
        )

        if same_grid:
            eval_aligned = eval_obj.dose_gy.copy()
            resampled = False
        else:
            zz, yy, xx = np.meshgrid(ref_obj.z_mm - sz, ref_obj.y_mm - sy, ref_obj.x_mm - sx, indexing="ij")
            eval_aligned = interp3(np.column_stack([zz.ravel(), yy.ravel(), xx.ravel()])).reshape(ref_obj.shape)
            resampled = True

        ref_arr, eval_arr, _, norm_scale = _apply_normalization(ref_obj.dose_gy, eval_aligned, config.dose_norm_mode)
        spacing = tuple(float(s) for s in ref_obj.spacing_mm)
        return {
            "ndim": 3,
            "ref_dose": ref_arr,
            "eval_dose": eval_arr,
            "eval_for_gamma_2d": None,
            "x_mm": ref_obj.x_mm,
            "y_mm": ref_obj.y_mm,
            "z_mm": ref_obj.z_mm,
            "spacing_mm": spacing,
            "warnings": warnings,
            "info": {
                "mode": "3D Volumetric Comparison",
                "reference_role": config.reference_role,
                "auto_aligned": bool(config.auto_align_shift),
                "resampled_to_reference_grid": resampled,
                "orientation_ops": orient_ops,
                "applied_shift_mm": [round(sx, 3), round(sy, 3), round(sz, 3)],
                "dose_norm_mode": config.dose_norm_mode,
                "dose_scale_factor": round(norm_scale, 5),
                "isocenter_used_mm": [round(v, 2) for v in iso] if iso else None,
            },
        }

    # Case B: 3D paired with 2D
    if rtdose.ndim == 3 and measurement.ndim == 2:
        rx, ry, rsl, sl_coord, sl_desc = extract_2d_slice_from_3d(
            rtdose, plane=config.slice_plane, coord_mm=config.slice_offset_mm, isocenter_mm=iso,
        )
        rtdose_2d = DoseData(
            ndim=2, dose_gy=rsl, x_mm=rx, y_mm=ry,
            spacing_mm=(float(np.median(np.diff(ry))) if ry.size > 1 else 1.0, float(np.median(np.diff(rx))) if rx.size > 1 else 1.0),
            source_format=f"{rtdose.source_format} -> 2D {sl_desc}",
            vendor=rtdose.vendor, detector_model=rtdose.detector_model,
            original_dose_unit=rtdose.original_dose_unit, plane_orientation=sl_desc,
        )
        slice_note = f"Extracted {sl_desc} at {sl_coord:.2f} mm from 3D RTDOSE"
    elif rtdose.ndim == 2 and measurement.ndim == 3:
        mx, my, msl, sl_coord, sl_desc = extract_2d_slice_from_3d(
            measurement, plane=config.slice_plane, coord_mm=config.slice_offset_mm, isocenter_mm=iso,
        )
        measurement = DoseData(
            ndim=2, dose_gy=msl, x_mm=mx, y_mm=my,
            spacing_mm=(float(np.median(np.diff(my))) if my.size > 1 else 1.0, float(np.median(np.diff(mx))) if mx.size > 1 else 1.0),
            source_format=f"{measurement.source_format} -> 2D {sl_desc}",
            vendor=measurement.vendor, detector_model=measurement.detector_model,
            original_dose_unit=measurement.original_dose_unit, plane_orientation=sl_desc,
        )
        rtdose_2d = rtdose
        slice_note = f"Extracted {sl_desc} at {sl_coord:.2f} mm from 3D Measurement"
    else:
        rtdose_2d = rtdose
        slice_note = "Native 2D Planar Comparison"

    # Case C: 2D vs 2D alignment
    ref_obj = measurement if config.reference_role == "measurement" else rtdose_2d
    eval_obj = rtdose_2d if config.reference_role == "measurement" else measurement

    rx_c = 0.5 * (ref_obj.x_mm[0] + ref_obj.x_mm[-1])
    ry_c = 0.5 * (ref_obj.y_mm[0] + ref_obj.y_mm[-1])
    ex_c = 0.5 * (eval_obj.x_mm[0] + eval_obj.x_mm[-1])
    ey_c = 0.5 * (eval_obj.y_mm[0] + eval_obj.y_mm[-1])

    ex_adj = eval_obj.x_mm.copy()
    ey_adj = eval_obj.y_mm.copy()
    overlap_x = min(ref_obj.x_mm[-1], ex_adj[-1]) - max(ref_obj.x_mm[0], ex_adj[0])
    overlap_y = min(ref_obj.y_mm[-1], ey_adj[-1]) - max(ref_obj.y_mm[0], ey_adj[0])
    if overlap_x <= 0.0 or overlap_y <= 0.0:
        ex_adj = ex_adj - (ex_c - rx_c)
        ey_adj = ey_adj - (ey_c - ry_c)
        warnings.append(
            f"Disjoint coordinate origins detected; recentered evaluated plane by ({-(ex_c-rx_c):.1f}, {-(ey_c-ry_c):.1f}) mm to overlap reference detector frame."
        )

    eval_interp = RegularGridInterpolator(
        (ey_adj, ex_adj), eval_obj.dose_gy,
        method="linear", bounds_error=False, fill_value=0.0,
    )

    sx, sy = float(config.shift_x_mm), float(config.shift_y_mm)
    if config.auto_align_shift:
        opt_x, opt_y = _optimize_2d_shift(
            ref_obj.x_mm, ref_obj.y_mm, ref_obj.dose_gy, eval_interp, float(config.auto_align_max_mm)
        )
        sx, sy = sx + opt_x, sy + opt_y

    ex_shifted = ex_adj + sx
    ey_shifted = ey_adj + sy
    interp_shifted = RegularGridInterpolator(
        (ey_shifted, ex_shifted), eval_obj.dose_gy,
        method="linear", bounds_error=False, fill_value=0.0,
    )
    rxx, ryy = np.meshgrid(ref_obj.x_mm, ref_obj.y_mm)
    eval_on_ref = interp_shifted(np.column_stack([ryy.ravel(), rxx.ravel()])).reshape(ref_obj.shape)

    ref_arr, eval_on_ref_s, eval_native_s, norm_scale = _apply_normalization(
        ref_obj.dose_gy, eval_on_ref, config.dose_norm_mode, eval_native_dose=eval_obj.dose_gy
    )

    return {
        "ndim": 2,
        "ref_dose": ref_arr,
        "eval_dose": eval_on_ref_s,
        "eval_for_gamma_2d": {
            "x_mm": ex_shifted,
            "y_mm": ey_shifted,
            "dose": eval_native_s,
        },
        "x_mm": ref_obj.x_mm,
        "y_mm": ref_obj.y_mm,
        "z_mm": None,
        "spacing_mm": tuple(float(s) for s in ref_obj.spacing_mm),
        "warnings": warnings,
        "info": {
            "mode": slice_note,
            "reference_role": config.reference_role,
            "auto_aligned": bool(config.auto_align_shift),
            "orientation_ops": orient_ops,
            "applied_shift_mm": [round(sx, 3), round(sy, 3), 0.0],
            "dose_norm_mode": config.dose_norm_mode,
            "dose_scale_factor": round(norm_scale, 5),
            "isocenter_used_mm": [round(v, 2) for v in iso] if iso else None,
        },
    }
