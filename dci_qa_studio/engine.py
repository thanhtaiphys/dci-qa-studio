"""Verified numerical engines for DCI-QA Studio v2.0 Pro (2D/3D Signed & Unsigned Gamma, Linear DCI, DVH, RTSTRUCT)."""

from __future__ import annotations

import dataclasses
import math
import time
from typing import Any

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import zoom

from .models import AnalysisConfig, DCIMetrics, DoseData, GammaMetrics, QAResult, RTPlanSummary
from .parsers.rtstruct_io import RTStructData, compute_dvh_curve, evaluate_roi_masks, rasterize_roi_mask_3d
from .registration import align_dose_pair

try:
    from numba import njit, prange
    HAS_NUMBA = True
except Exception:  # pragma: no cover
    HAS_NUMBA = False
    njit = None
    prange = range


# ===========================================================================
# 1. Numba Kernels — Direct On-the-Fly 2D (0.10mm) & 3D Gamma (Unsigned + Signed) + Linear DCI
# ===========================================================================

if HAS_NUMBA:

    @njit(cache=False)
    def _build_2d_offsets_numba(step_mm: float, dta_mm: float, max_search_factor: float):
        radius = max_search_factor * dta_mm
        rad_sq = radius * radius + 1e-12
        inv_dta_sq = 1.0 / (dta_mm * dta_mm)
        rm = int(math.floor(radius / step_mm))

        count = 0
        for oy in range(-rm, rm + 1):
            y_sq = (oy * step_mm) ** 2
            if y_sq > rad_sq:
                continue
            for ox in range(-rm, rm + 1):
                if y_sq + (ox * step_mm) ** 2 <= rad_sq:
                    count += 1

        dist_terms = np.empty(count, dtype=np.float64)
        dys = np.empty(count, dtype=np.float64)
        dxs = np.empty(count, dtype=np.float64)
        idx = 0
        for oy in range(-rm, rm + 1):
            dy_mm = oy * step_mm
            y_sq = dy_mm * dy_mm
            if y_sq > rad_sq:
                continue
            for ox in range(-rm, rm + 1):
                dx_mm = ox * step_mm
                d_sq = y_sq + dx_mm * dx_mm
                if d_sq <= rad_sq:
                    dist_terms[idx] = d_sq * inv_dta_sq
                    dys[idx] = dy_mm
                    dxs[idx] = dx_mm
                    idx += 1

        order = np.argsort(dist_terms)
        return dist_terms[order], dys[order], dxs[order]

    @njit(parallel=True, cache=False)
    def _gamma_2d_onthefly_numba(
        rx: np.ndarray,
        ry: np.ndarray,
        rd: np.ndarray,
        ex: np.ndarray,
        ey: np.ndarray,
        ed: np.ndarray,
        gamma_map: np.ndarray,
        gamma_signed: np.ndarray,
        thresh_val: float,
        dd_frac: float,
        inv_global_dd_sq: float,
        global_norm: bool,
        dist_terms: np.ndarray,
        dys: np.ndarray,
        dxs: np.ndarray,
    ) -> None:
        ny_r, nx_r = rd.shape
        ny_e, nx_e = ed.shape
        ex0 = ex[0]
        ex_max = ex[nx_e - 1]
        ey0 = ey[0]
        ey_max = ey[ny_e - 1]
        inv_dx_e = (nx_e - 1) / (ex_max - ex0) if nx_e > 1 else 0.0
        inv_dy_e = (ny_e - 1) / (ey_max - ey0) if ny_e > 1 else 0.0
        n_off = dist_terms.shape[0]

        for iy in prange(ny_r):
            py = ry[iy]
            for ix in range(nx_r):
                px = rx[ix]
                d_ref = rd[iy, ix]
                if (
                    (not math.isfinite(d_ref))
                    or d_ref < thresh_val
                    or px < ex0 - 1e-9
                    or px > ex_max + 1e-9
                    or py < ey0 - 1e-9
                    or py > ey_max + 1e-9
                ):
                    gamma_map[iy, ix] = np.nan
                    gamma_signed[iy, ix] = np.nan
                    continue

                if global_norm:
                    inv_dd2 = inv_global_dd_sq
                else:
                    denom = dd_frac * d_ref
                    if denom < 1e-12:
                        denom = 1e-12
                    inv_dd2 = 1.0 / (denom * denom)

                best = 1e300
                best_diff = 0.0
                for m in range(n_off):
                    dt = dist_terms[m]
                    if dt >= best:
                        break
                    qx = px + dxs[m]
                    qy = py + dys[m]
                    if qx < ex0:
                        qx = ex0
                    elif qx > ex_max:
                        qx = ex_max
                    if qy < ey0:
                        qy = ey0
                    elif qy > ey_max:
                        qy = ey_max

                    fx = (qx - ex0) * inv_dx_e
                    fy = (qy - ey0) * inv_dy_e
                    x0 = int(math.floor(fx))
                    y0 = int(math.floor(fy))
                    if x0 >= nx_e - 1:
                        x0 = nx_e - 2 if nx_e >= 2 else 0
                    if y0 >= ny_e - 1:
                        y0 = ny_e - 2 if ny_e >= 2 else 0
                    x1 = x0 + 1 if x0 + 1 < nx_e else nx_e - 1
                    y1 = y0 + 1 if y0 + 1 < ny_e else ny_e - 1
                    wx = fx - x0
                    wy = fy - y0
                    if wx < 0.0:
                        wx = 0.0
                    elif wx > 1.0:
                        wx = 1.0
                    if wy < 0.0:
                        wy = 0.0
                    elif wy > 1.0:
                        wy = 1.0

                    c0 = ed[y0, x0] * (1.0 - wx) + ed[y0, x1] * wx
                    c1 = ed[y1, x0] * (1.0 - wx) + ed[y1, x1] * wx
                    d_ev = c0 * (1.0 - wy) + c1 * wy

                    diff = d_ev - d_ref
                    cand = dt + diff * diff * inv_dd2
                    if cand < best:
                        best = cand
                        best_diff = diff

                g_val = math.sqrt(best)
                gamma_map[iy, ix] = g_val
                gamma_signed[iy, ix] = g_val if best_diff >= 0.0 else -g_val

    @njit(cache=False)
    def _build_3d_offsets_numba(
        dz: float, dy: float, dx: float, k: int, dta_mm: float, max_search_factor: float
    ):
        dz_e = dz / k
        dy_e = dy / k
        dx_e = dx / k
        radius = max_search_factor * dta_mm
        rad_sq = radius * radius + 1e-12
        inv_dta_sq = 1.0 / (dta_mm * dta_mm)
        rz = int(math.floor(radius / dz_e))
        ry = int(math.floor(radius / dy_e))
        rx = int(math.floor(radius / dx_e))

        count = 0
        for oz in range(-rz, rz + 1):
            z_sq = (oz * dz_e) ** 2
            for oy in range(-ry, ry + 1):
                zy_sq = z_sq + (oy * dy_e) ** 2
                if zy_sq > rad_sq:
                    continue
                for ox in range(-rx, rx + 1):
                    if zy_sq + (ox * dx_e) ** 2 <= rad_sq:
                        count += 1

        dist_terms = np.empty(count, dtype=np.float64)
        ozs = np.empty(count, dtype=np.int32)
        oys = np.empty(count, dtype=np.int32)
        oxs = np.empty(count, dtype=np.int32)
        idx = 0
        for oz in range(-rz, rz + 1):
            z_sq = (oz * dz_e) ** 2
            for oy in range(-ry, ry + 1):
                zy_sq = z_sq + (oy * dy_e) ** 2
                if zy_sq > rad_sq:
                    continue
                for ox in range(-rx, rx + 1):
                    d_sq = zy_sq + (ox * dx_e) ** 2
                    if d_sq <= rad_sq:
                        dist_terms[idx] = d_sq * inv_dta_sq
                        ozs[idx] = oz
                        oys[idx] = oy
                        oxs[idx] = ox
                        idx += 1

        order = np.argsort(dist_terms)
        return dist_terms[order], ozs[order], oys[order], oxs[order]

    @njit(parallel=True, cache=False)
    def _gamma_3d_onthefly_mt(
        rd: np.ndarray,
        ed: np.ndarray,
        gamma_map: np.ndarray,
        gamma_signed: np.ndarray,
        thresh_val: float,
        dd_frac: float,
        inv_global_dd_sq: float,
        global_norm: bool,
        k: int,
        dist_terms: np.ndarray,
        ozs: np.ndarray,
        oys: np.ndarray,
        oxs: np.ndarray,
    ) -> int:
        nz, ny, nx = rd.shape
        max_ez = (nz - 1) * k
        max_ey = (ny - 1) * k
        max_ex = (nx - 1) * k
        inv_k = 1.0 / k
        n_off = dist_terms.shape[0]
        total_eval = 0

        for iz in prange(nz):
            ez0 = iz * k
            slice_eval = 0
            for iy in range(ny):
                ey0 = iy * k
                for ix in range(nx):
                    d_ref = rd[iz, iy, ix]
                    if d_ref < thresh_val:
                        gamma_map[iz, iy, ix] = np.nan
                        gamma_signed[iz, iy, ix] = np.nan
                        continue
                    slice_eval += 1
                    if global_norm:
                        inv_dd2 = inv_global_dd_sq
                    else:
                        denom = dd_frac * d_ref
                        if denom < 1e-12:
                            denom = 1e-12
                        inv_dd2 = 1.0 / (denom * denom)

                    ex0 = ix * k
                    best = 1e300
                    best_diff = 0.0
                    for m in range(n_off):
                        dt = dist_terms[m]
                        if dt >= best:
                            break
                        ez = ez0 + ozs[m]
                        if ez < 0:
                            ez = 0
                        elif ez > max_ez:
                            ez = max_ez
                        ey = ey0 + oys[m]
                        if ey < 0:
                            ey = 0
                        elif ey > max_ey:
                            ey = max_ey
                        ex = ex0 + oxs[m]
                        if ex < 0:
                            ex = 0
                        elif ex > max_ex:
                            ex = max_ex

                        z0 = ez // k
                        rz_i = ez - z0 * k
                        z1 = z0 + 1 if z0 + 1 < nz else nz - 1
                        wz = rz_i * inv_k

                        y0 = ey // k
                        ry_i = ey - y0 * k
                        y1 = y0 + 1 if y0 + 1 < ny else ny - 1
                        wy = ry_i * inv_k

                        x0 = ex // k
                        rx_i = ex - x0 * k
                        x1 = x0 + 1 if x0 + 1 < nx else nx - 1
                        wx = rx_i * inv_k

                        omz = 1.0 - wz
                        omy = 1.0 - wy
                        omx = 1.0 - wx

                        c00 = ed[z0, y0, x0] * omx + ed[z0, y0, x1] * wx
                        c01 = ed[z0, y1, x0] * omx + ed[z0, y1, x1] * wx
                        c10 = ed[z1, y0, x0] * omx + ed[z1, y0, x1] * wx
                        c11 = ed[z1, y1, x0] * omx + ed[z1, y1, x1] * wx
                        d_ev = (c00 * omy + c01 * wy) * omz + (c10 * omy + c11 * wy) * wz

                        diff = d_ev - d_ref
                        cand = dt + diff * diff * inv_dd2
                        if cand < best:
                            best = cand
                            best_diff = diff

                    g_val = math.sqrt(best)
                    gamma_map[iz, iy, ix] = g_val
                    gamma_signed[iz, iy, ix] = g_val if best_diff >= 0.0 else -g_val
            total_eval += slice_eval
        return total_eval

    @njit(parallel=False, cache=False)
    def _gamma_3d_onthefly_1t(
        rd: np.ndarray,
        ed: np.ndarray,
        gamma_map: np.ndarray,
        gamma_signed: np.ndarray,
        thresh_val: float,
        dd_frac: float,
        inv_global_dd_sq: float,
        global_norm: bool,
        k: int,
        dist_terms: np.ndarray,
        ozs: np.ndarray,
        oys: np.ndarray,
        oxs: np.ndarray,
    ) -> int:
        nz, ny, nx = rd.shape
        max_ez = (nz - 1) * k
        max_ey = (ny - 1) * k
        max_ex = (nx - 1) * k
        inv_k = 1.0 / k
        n_off = dist_terms.shape[0]
        total_eval = 0

        for iz in range(nz):
            ez0 = iz * k
            for iy in range(ny):
                ey0 = iy * k
                for ix in range(nx):
                    d_ref = rd[iz, iy, ix]
                    if d_ref < thresh_val:
                        gamma_map[iz, iy, ix] = np.nan
                        gamma_signed[iz, iy, ix] = np.nan
                        continue
                    total_eval += 1
                    if global_norm:
                        inv_dd2 = inv_global_dd_sq
                    else:
                        denom = dd_frac * d_ref
                        if denom < 1e-12:
                            denom = 1e-12
                        inv_dd2 = 1.0 / (denom * denom)

                    ex0 = ix * k
                    best = 1e300
                    best_diff = 0.0
                    for m in range(n_off):
                        dt = dist_terms[m]
                        if dt >= best:
                            break
                        ez = ez0 + ozs[m]
                        if ez < 0:
                            ez = 0
                        elif ez > max_ez:
                            ez = max_ez
                        ey = ey0 + oys[m]
                        if ey < 0:
                            ey = 0
                        elif ey > max_ey:
                            ey = max_ey
                        ex = ex0 + oxs[m]
                        if ex < 0:
                            ex = 0
                        elif ex > max_ex:
                            ex = max_ex

                        z0 = ez // k
                        rz_i = ez - z0 * k
                        z1 = z0 + 1 if z0 + 1 < nz else nz - 1
                        wz = rz_i * inv_k

                        y0 = ey // k
                        ry_i = ey - y0 * k
                        y1 = y0 + 1 if y0 + 1 < ny else ny - 1
                        wy = ry_i * inv_k

                        x0 = ex // k
                        rx_i = ex - x0 * k
                        x1 = x0 + 1 if x0 + 1 < nx else nx - 1
                        wx = rx_i * inv_k

                        omz = 1.0 - wz
                        omy = 1.0 - wy
                        omx = 1.0 - wx

                        c00 = ed[z0, y0, x0] * omx + ed[z0, y0, x1] * wx
                        c01 = ed[z0, y1, x0] * omx + ed[z0, y1, x1] * wx
                        c10 = ed[z1, y0, x0] * omx + ed[z1, y0, x1] * wx
                        c11 = ed[z1, y1, x0] * omx + ed[z1, y1, x1] * wx
                        d_ev = (c00 * omy + c01 * wy) * omz + (c10 * omy + c11 * wy) * wz

                        diff = d_ev - d_ref
                        cand = dt + diff * diff * inv_dd2
                        if cand < best:
                            best = cand
                            best_diff = diff

                    g_val = math.sqrt(best)
                    gamma_map[iz, iy, ix] = g_val
                    gamma_signed[iz, iy, ix] = g_val if best_diff >= 0.0 else -g_val
        return total_eval

    @njit(cache=False)
    def _dci_linear_hist_numba(
        d1_flat: np.ndarray,
        d2_flat: np.ndarray,
        d_ref: float,
        bin_pct: float,
        max_pct: float,
    ):
        n_bins = int(math.ceil(max_pct / bin_pct)) + 2
        h_min = np.zeros(n_bins, dtype=np.int64)
        h_max = np.zeros(n_bins, dtype=np.int64)
        h_d1 = np.zeros(n_bins, dtype=np.int64)
        h_d2 = np.zeros(n_bins, dtype=np.int64)

        scale = 100.0 / (d_ref * bin_pct)
        last = n_bins - 1
        n = d1_flat.shape[0]

        for i in range(n):
            v1 = d1_flat[i]
            v2 = d2_flat[i]
            if not (math.isfinite(v1) and math.isfinite(v2)):
                continue
            b1 = int(math.floor(v1 * scale + 1e-9))
            b2 = int(math.floor(v2 * scale + 1e-9))
            if b1 < 0:
                b1 = 0
            elif b1 > last:
                b1 = last
            if b2 < 0:
                b2 = 0
            elif b2 > last:
                b2 = last
            h_d1[b1] += 1
            h_d2[b2] += 1
            if b1 <= b2:
                h_min[b1] += 1
                h_max[b2] += 1
            else:
                h_min[b2] += 1
                h_max[b1] += 1

        for b in range(last - 1, -1, -1):
            h_min[b] += h_min[b + 1]
            h_max[b] += h_max[b + 1]
            h_d1[b] += h_d1[b + 1]
            h_d2[b] += h_d2[b + 1]

        return h_min, h_max, h_d1, h_d2


# ===========================================================================
# 2. Continuous Gamma Helpers & 2D / 3D Entry Points
# ===========================================================================

def _extract_gamma_tail_stats(gamma_act: np.ndarray, signed_act: np.ndarray) -> dict[str, float]:
    if gamma_act.size == 0:
        return {
            "gamma_pass_rate": np.nan,
            "mean_gamma": np.nan,
            "median_gamma": np.nan,
            "gamma_95": np.nan,
            "gamma_99": np.nan,
            "gamma_999": np.nan,
            "max_gamma": np.nan,
            "pct_hot_fail": 0.0,
            "pct_cold_fail": 0.0,
        }
    return {
        "gamma_pass_rate": float(100.0 * np.mean(gamma_act <= 1.0)),
        "mean_gamma": float(np.mean(gamma_act)),
        "median_gamma": float(np.median(gamma_act)),
        "gamma_95": float(np.percentile(gamma_act, 95.0)),
        "gamma_99": float(np.percentile(gamma_act, 99.0)),
        "gamma_999": float(np.percentile(gamma_act, 99.9)),
        "max_gamma": float(np.max(gamma_act)),
        "pct_hot_fail": float(100.0 * np.mean(signed_act > 1.0)),
        "pct_cold_fail": float(100.0 * np.mean(signed_act < -1.0)),
    }


def _compute_gamma_histogram(gamma_act: np.ndarray) -> dict[str, Any]:
    """Compute crisp 30-bin gamma histogram over [0, 3.0+] for interactive analytics."""
    edges = np.linspace(0.0, 3.0, 31)
    if gamma_act.size == 0:
        return {"bin_centers": [round(float(0.5 * (edges[i] + edges[i + 1])), 2) for i in range(30)], "pct_counts": [0.0] * 30}
    clipped = np.clip(gamma_act, 0.0, 2.9999)
    counts, _ = np.histogram(clipped, bins=edges)
    pct = 100.0 * counts / max(gamma_act.size, 1)
    centers = [round(float(0.5 * (edges[i] + edges[i + 1])), 2) for i in range(30)]
    return {"bin_centers": centers, "pct_counts": [round(float(v), 2) for v in pct]}


def compute_gamma_2d(
    ref_x_mm: np.ndarray,
    ref_y_mm: np.ndarray,
    ref_dose: np.ndarray,
    eval_x_mm: np.ndarray,
    eval_y_mm: np.ndarray,
    eval_dose: np.ndarray,
    dd_pct: float = 3.0,
    dta_mm: float = 2.0,
    threshold_pct: float = 10.0,
    global_norm: bool = True,
    search_step_mm: float = 0.10,
    max_search_factor: float = 2.5,
) -> GammaMetrics:
    """Compute exact 2D Continuous Unsigned & Signed Gamma Index (Numba JIT 0.10 mm on-the-fly)."""
    t0 = time.perf_counter()

    rx = np.ascontiguousarray(ref_x_mm, dtype=np.float64)
    ry = np.ascontiguousarray(ref_y_mm, dtype=np.float64)
    rd = np.ascontiguousarray(ref_dose, dtype=np.float64)
    ex = np.ascontiguousarray(eval_x_mm, dtype=np.float64)
    ey = np.ascontiguousarray(eval_y_mm, dtype=np.float64)
    ed = np.ascontiguousarray(eval_dose, dtype=np.float64)

    d_norm = float(np.nanmax(rd)) if rd.size else 0.0
    if not np.isfinite(d_norm) or d_norm <= 0.0:
        raise ValueError("Reference dose maximum must be positive and finite.")
    thresh_val = (float(threshold_pct) / 100.0) * d_norm
    step = max(float(search_step_mm), 0.05)

    # Check if evaluated axes are uniform for direct O(1)-lookup Numba on-the-fly bilinear kernel!
    ex_uniform = ex.size >= 2 and np.allclose(np.diff(ex), (ex[-1] - ex[0]) / (ex.size - 1), atol=1e-2)
    ey_uniform = ey.size >= 2 and np.allclose(np.diff(ey), (ey[-1] - ey[0]) / (ey.size - 1), atol=1e-2)

    if HAS_NUMBA and ex_uniform and ey_uniform:
        dist_terms, dys, dxs = _build_2d_offsets_numba(step, float(dta_mm), float(max_search_factor))
        gamma_map = np.empty(rd.shape, dtype=np.float64)
        gamma_signed = np.empty(rd.shape, dtype=np.float64)
        dd_frac = float(dd_pct) / 100.0
        inv_global_dd_sq = 1.0 / ((dd_frac * d_norm) ** 2)
        _gamma_2d_onthefly_numba(
            rx, ry, rd, ex, ey, ed, gamma_map, gamma_signed,
            thresh_val, dd_frac, inv_global_dd_sq, bool(global_norm),
            dist_terms, dys, dxs,
        )
        mask = ~np.isnan(gamma_map)
        n_eval = int(np.count_nonzero(mask))
        g_act = gamma_map[mask] if n_eval > 0 else np.empty(0, dtype=np.float64)
        s_act = gamma_signed[mask] if n_eval > 0 else np.empty(0, dtype=np.float64)
        stats = _extract_gamma_tail_stats(g_act, s_act)
        return GammaMetrics(
            dd_pct=float(dd_pct), dta_mm=float(dta_mm), threshold_pct=float(threshold_pct),
            global_norm=bool(global_norm), n_evaluated=n_eval,
            elapsed_ms=(time.perf_counter() - t0) * 1000.0, backend=f"2d_numba_otf_{step:g}mm",
            gamma_map=gamma_map, gamma_signed_map=gamma_signed, **stats,
        )

    # Fallback for non-uniform evaluated axes or no Numba
    rxx, ryy = np.meshgrid(rx, ry)
    in_bounds = (rxx >= ex[0] - 1e-9) & (rxx <= ex[-1] + 1e-9) & (ryy >= ey[0] - 1e-9) & (ryy <= ey[-1] + 1e-9)
    active_mask = np.isfinite(rd) & (rd >= thresh_val) & in_bounds
    gamma_map = np.full(rd.shape, np.nan, dtype=np.float64)
    gamma_signed = np.full(rd.shape, np.nan, dtype=np.float64)
    if not np.any(active_mask):
        stats = _extract_gamma_tail_stats(np.empty(0), np.empty(0))
        return GammaMetrics(
            dd_pct=float(dd_pct), dta_mm=float(dta_mm), threshold_pct=float(threshold_pct),
            global_norm=bool(global_norm), n_evaluated=0,
            elapsed_ms=(time.perf_counter() - t0) * 1000.0, backend="2d_bilinear_wendling",
            gamma_map=gamma_map, gamma_signed_map=gamma_signed, **stats,
        )

    nx_f = max(int(round((ex[-1] - ex[0]) / step)) + 1, 2)
    ny_f = max(int(round((ey[-1] - ey[0]) / step)) + 1, 2)
    fx = np.linspace(ex[0], ex[-1], nx_f, dtype=np.float64)
    fy = np.linspace(ey[0], ey[-1], ny_f, dtype=np.float64)
    step_x, step_y = float(fx[1] - fx[0]), float(fy[1] - fy[0])
    interp = RegularGridInterpolator((ey, ex), ed, method="linear", bounds_error=False, fill_value=0.0)
    fxx, fyy = np.meshgrid(fx, fy)
    eval_fine = interp(np.column_stack([fyy.ravel(), fxx.ravel()])).reshape(fyy.shape)

    search_radius = float(max_search_factor) * float(dta_mm)
    rad_sq = search_radius * search_radius + 1e-12
    inv_dta_sq = 1.0 / (float(dta_mm) ** 2)
    rx_i, ry_i = int(math.floor(search_radius / step_x)), int(math.floor(search_radius / step_y))
    offsets = []
    for oy in range(-ry_i, ry_i + 1):
        y_sq = (oy * step_y) ** 2
        if y_sq > rad_sq:
            continue
        for ox in range(-rx_i, rx_i + 1):
            d_sq = y_sq + (ox * step_x) ** 2
            if d_sq <= rad_sq:
                offsets.append((d_sq * inv_dta_sq, oy, ox))
    offsets.sort(key=lambda t: t[0])

    iy_act, ix_act = np.nonzero(active_mask)
    act_d = rd[iy_act, ix_act]
    ey0 = np.rint((ry[iy_act] - fy[0]) / step_y).astype(np.int64)
    ex0 = np.rint((rx[ix_act] - fx[0]) / step_x).astype(np.int64)
    inv_dd_sq = (
        np.full(act_d.shape, 1.0 / (((float(dd_pct) / 100.0) * d_norm) ** 2), dtype=np.float64)
        if global_norm
        else 1.0 / (np.maximum((float(dd_pct) / 100.0) * act_d, 1e-12) ** 2)
    )
    min_g2 = np.full(act_d.shape, np.inf, dtype=np.float64)
    best_diff = np.zeros(act_d.shape, dtype=np.float64)
    for dt, oy, ox in offsets:
        need = min_g2 > dt
        if not np.any(need):
            break
        idx = np.nonzero(need)[0]
        ty = np.clip(ey0[idx] + oy, 0, ny_f - 1)
        tx = np.clip(ex0[idx] + ox, 0, nx_f - 1)
        diff = eval_fine[ty, tx] - act_d[idx]
        cand = dt + (diff * diff) * inv_dd_sq[idx]
        better = cand < min_g2[idx]
        if np.any(better):
            min_g2[idx[better]] = cand[better]
            best_diff[idx[better]] = diff[better]

    g_act = np.sqrt(min_g2)
    s_act = np.where(best_diff >= 0.0, g_act, -g_act)
    gamma_map[iy_act, ix_act] = g_act
    gamma_signed[iy_act, ix_act] = s_act
    stats = _extract_gamma_tail_stats(g_act, s_act)
    return GammaMetrics(
        dd_pct=float(dd_pct), dta_mm=float(dta_mm), threshold_pct=float(threshold_pct),
        global_norm=bool(global_norm), n_evaluated=int(g_act.size),
        elapsed_ms=(time.perf_counter() - t0) * 1000.0, backend="2d_bilinear_wendling",
        gamma_map=gamma_map, gamma_signed_map=gamma_signed, **stats,
    )


def compute_gamma_3d(
    ref_dose: np.ndarray,
    eval_dose: np.ndarray,
    spacing_mm: tuple[float, float, float],
    dd_pct: float = 3.0,
    dta_mm: float = 2.0,
    threshold_pct: float = 10.0,
    global_norm: bool = True,
    interp_factor: int = 5,
    max_search_factor: float = 2.0,
    backend: str = "auto",
) -> GammaMetrics:
    """Compute exact 3D Continuous Unsigned & Signed Gamma Index."""
    t0 = time.perf_counter()

    rd = np.asarray(ref_dose, dtype=np.float64)
    ed = np.asarray(eval_dose, dtype=np.float64)
    if rd.ndim != 3 or ed.ndim != 3 or rd.shape != ed.shape:
        raise ValueError(f"Expected matching 3D arrays, got {rd.shape} and {ed.shape}")

    dz, dy, dx = float(spacing_mm[0]), float(spacing_mm[1]), float(spacing_mm[2])
    d_norm = float(np.nanmax(rd))
    if not np.isfinite(d_norm) or d_norm <= 0.0:
        raise ValueError("Reference 3D dose maximum must be positive and finite.")
    thresh_val = (float(threshold_pct) / 100.0) * d_norm
    k = max(int(interp_factor), 1)

    use_backend = ("numba_onthefly" if HAS_NUMBA else "numpy_upsampled") if backend == "auto" else backend
    if use_backend in ("numba_onthefly", "numba_onthefly_1t") and not HAS_NUMBA:
        use_backend = "numpy_upsampled"

    if use_backend in ("numba_onthefly", "numba_onthefly_1t"):
        dist_terms, ozs, oys, oxs = _build_3d_offsets_numba(
            dz, dy, dx, k, float(dta_mm), float(max_search_factor)
        )
        rd_c = np.ascontiguousarray(rd, dtype=np.float64)
        ed_c = np.ascontiguousarray(ed, dtype=np.float64)
        gamma_map = np.empty(rd_c.shape, dtype=np.float64)
        gamma_signed = np.empty(rd_c.shape, dtype=np.float64)
        dd_frac = float(dd_pct) / 100.0
        inv_global_dd_sq = 1.0 / ((dd_frac * d_norm) ** 2)
        fn = _gamma_3d_onthefly_mt if use_backend == "numba_onthefly" else _gamma_3d_onthefly_1t
        n_eval = int(
            fn(
                rd_c, ed_c, gamma_map, gamma_signed, thresh_val, dd_frac,
                inv_global_dd_sq, bool(global_norm), k, dist_terms, ozs, oys, oxs,
            )
        )
        mask = ~np.isnan(gamma_map)
        g_act = gamma_map[mask] if n_eval > 0 else np.empty(0, dtype=np.float64)
        s_act = gamma_signed[mask] if n_eval > 0 else np.empty(0, dtype=np.float64)
        stats = _extract_gamma_tail_stats(g_act, s_act)
        return GammaMetrics(
            dd_pct=float(dd_pct), dta_mm=float(dta_mm), threshold_pct=float(threshold_pct),
            global_norm=bool(global_norm), n_evaluated=n_eval,
            elapsed_ms=(time.perf_counter() - t0) * 1000.0, backend=use_backend,
            gamma_map=gamma_map, gamma_signed_map=gamma_signed, **stats,
        )

    # Pure NumPy/SciPy reference fallback
    active_mask = np.isfinite(rd) & (rd >= thresh_val)
    gamma_map = np.full(rd.shape, np.nan, dtype=np.float64)
    gamma_signed = np.full(rd.shape, np.nan, dtype=np.float64)
    if not np.any(active_mask):
        stats = _extract_gamma_tail_stats(np.empty(0), np.empty(0))
        return GammaMetrics(
            dd_pct=float(dd_pct), dta_mm=float(dta_mm), threshold_pct=float(threshold_pct),
            global_norm=bool(global_norm), n_evaluated=0,
            elapsed_ms=(time.perf_counter() - t0) * 1000.0, backend="numpy_upsampled",
            gamma_map=gamma_map, gamma_signed_map=gamma_signed, **stats,
        )

    iz, iy, ix = np.nonzero(active_mask)
    act_d = rd[iz, iy, ix]
    inv_dd_sq = (
        np.full(act_d.shape, 1.0 / (((float(dd_pct) / 100.0) * d_norm) ** 2), dtype=np.float64)
        if global_norm
        else 1.0 / (np.maximum((float(dd_pct) / 100.0) * act_d, 1e-12) ** 2)
    )

    if k > 1:
        zoom_factors = tuple(((n - 1) * k + 1) / n for n in ed.shape)
        ed_use = zoom(ed, zoom=zoom_factors, order=1, grid_mode=False)
        dz_e, dy_e, dx_e = dz / k, dy / k, dx / k
    else:
        ed_use = ed
        dz_e, dy_e, dx_e = dz, dy, dx

    search_radius = float(max_search_factor) * float(dta_mm)
    rz, ry, rx = int(math.floor(search_radius / dz_e)), int(math.floor(search_radius / dy_e)), int(math.floor(search_radius / dx_e))
    inv_dta_sq = 1.0 / (float(dta_mm) ** 2)
    offsets = []
    for oz in range(-rz, rz + 1):
        z_sq = (oz * dz_e) ** 2
        for oy in range(-ry, ry + 1):
            zy_sq = z_sq + (oy * dy_e) ** 2
            if zy_sq > search_radius**2 + 1e-12:
                continue
            for ox in range(-rx, rx + 1):
                d_sq = zy_sq + (ox * dx_e) ** 2
                if d_sq <= search_radius**2 + 1e-12:
                    offsets.append((d_sq * inv_dta_sq, oz, oy, ox))
    offsets.sort(key=lambda item: item[0])

    ez0, ey0, ex0 = iz * k, iy * k, ix * k
    nz_e, ny_e, nx_e = ed_use.shape
    min_g2 = np.full(act_d.shape, np.inf, dtype=np.float64)
    best_diff = np.zeros(act_d.shape, dtype=np.float64)
    for dt, oz, oy, ox in offsets:
        need = min_g2 > dt
        if not np.any(need):
            break
        idx = np.nonzero(need)[0]
        tz = np.clip(ez0[idx] + oz, 0, nz_e - 1)
        ty = np.clip(ey0[idx] + oy, 0, ny_e - 1)
        tx = np.clip(ex0[idx] + ox, 0, nx_e - 1)
        diff = ed_use[tz, ty, tx] - act_d[idx]
        cand = dt + (diff * diff) * inv_dd_sq[idx]
        better = cand < min_g2[idx]
        if np.any(better):
            min_g2[idx[better]] = cand[better]
            best_diff[idx[better]] = diff[better]

    g_act = np.sqrt(min_g2)
    s_act = np.where(best_diff >= 0.0, g_act, -g_act)
    gamma_map[iz, iy, ix] = g_act
    gamma_signed[iz, iy, ix] = s_act
    stats = _extract_gamma_tail_stats(g_act, s_act)
    return GammaMetrics(
        dd_pct=float(dd_pct), dta_mm=float(dta_mm), threshold_pct=float(threshold_pct),
        global_norm=bool(global_norm), n_evaluated=int(g_act.size),
        elapsed_ms=(time.perf_counter() - t0) * 1000.0, backend="numpy_upsampled",
        gamma_map=gamma_map, gamma_signed_map=gamma_signed, **stats,
    )


# ===========================================================================
# 3. Exact Dose Congruency Index (DCI)
# ===========================================================================

def _order_statistic_quantile_ext(values: np.ndarray, q: float) -> float:
    vals = values[~np.isnan(values)]
    if vals.size == 0:
        return np.nan
    s = np.sort(vals)
    pos = q * (s.size - 1)
    lo, hi = int(math.floor(pos)), int(math.ceil(pos))
    if lo == hi:
        return float(s[lo])
    if np.isposinf(s[lo]) or np.isposinf(s[hi]):
        return float(np.inf)
    frac = pos - lo
    return float((1.0 - frac) * s[lo] + frac * s[hi])


def compute_dci(
    dose_1: np.ndarray,
    dose_2: np.ndarray,
    delta_d_pct: float = 2.0,
    formulation: str = "asymmetric",
    d_low_pct: float = 10.0,
    d_high_pct: float = 95.0,
    step_pct: float = 1.0,
    method: str = "auto",
    bin_pct: float = 0.01,
    min_shell_threshold: int = 5,
) -> DCIMetrics:
    """Compute exact Dose Congruency Index (Kuperman & Altundal 2025 Eq. 2 & Eq. 7)."""
    t0 = time.perf_counter()

    d1 = np.asarray(dose_1, dtype=np.float64).ravel()
    d2 = np.asarray(dose_2, dtype=np.float64).ravel()
    if d1.shape != d2.shape:
        raise ValueError(f"DCI requires matching shapes, got {dose_1.shape} vs {dose_2.shape}")

    valid_mask = np.isfinite(d1) & np.isfinite(d2)
    d1, d2 = d1[valid_mask], d2[valid_mask]
    if formulation == "reversed":
        d1, d2 = d2, d1

    d_ref = float(np.max(d1)) if d1.size else 0.0
    if not np.isfinite(d_ref) or d_ref <= 0.0:
        raise ValueError("Reference dose maximum must be positive for DCI calculation.")

    n_steps = int(round((d_high_pct - d_low_pct) / step_pct)) + 1
    levels_pct = np.round(np.linspace(d_low_pct, d_high_pct, n_steps), 6)

    can_linear = HAS_NUMBA and (float(levels_pct[0]) - float(delta_d_pct) >= bin_pct - 1e-9)
    if can_linear:
        all_q = np.concatenate([levels_pct, levels_pct - delta_d_pct, levels_pct + delta_d_pct])
        ratios = all_q / bin_pct
        can_linear = bool(np.all(np.abs(ratios - np.rint(ratios)) <= 1e-6))

    if method == "auto":
        use_method = "numba_linear" if (can_linear and d1.size >= 4096) else "sorted"
    elif method == "numba_linear":
        use_method = "numba_linear" if (HAS_NUMBA and can_linear) else "sorted"
    else:
        use_method = "sorted"

    if use_method == "numba_linear":
        max_pct = max(150.0, float(np.max(np.maximum(d1, d2)) / d_ref * 100.0) + delta_d_pct + 2.0)
        h_min, h_max, h_d1, h_d2 = _dci_linear_hist_numba(d1, d2, d_ref, float(bin_pct), float(max_pct))
        n_b = h_min.shape[0]
        b_l = np.clip(np.rint(levels_pct / bin_pct).astype(np.int64), 0, n_b - 1)
        b_lo = np.clip(np.rint((levels_pct - delta_d_pct) / bin_pct).astype(np.int64), 0, n_b - 1)
        b_hi = np.clip(np.rint((levels_pct + delta_d_pct) / bin_pct).astype(np.int64), 0, n_b - 1)
        numer = (h_max[b_l] - h_min[b_l]).astype(np.float64)
        shell_1 = (h_d1[b_lo] - h_d1[b_hi]).astype(np.float64)
        shell_2 = (h_d2[b_lo] - h_d2[b_hi]).astype(np.float64)
    else:
        levels_gy = (levels_pct / 100.0) * d_ref
        lo_gy = ((levels_pct - delta_d_pct) / 100.0) * d_ref
        hi_gy = ((levels_pct + delta_d_pct) / 100.0) * d_ref
        s_min = np.sort(np.minimum(d1, d2))
        s_max = np.sort(np.maximum(d1, d2))
        s_d1 = np.sort(d1)
        n = d1.size
        numer = ((n - np.searchsorted(s_max, levels_gy, side="left")) - (n - np.searchsorted(s_min, levels_gy, side="left"))).astype(np.float64)
        shell_1 = ((n - np.searchsorted(s_d1, lo_gy, side="left")) - (n - np.searchsorted(s_d1, hi_gy, side="left"))).astype(np.float64)
        if formulation == "symmetric":
            s_d2 = np.sort(d2)
            shell_2 = ((n - np.searchsorted(s_d2, lo_gy, side="left")) - (n - np.searchsorted(s_d2, hi_gy, side="left"))).astype(np.float64)
        else:
            shell_2 = shell_1

    denom = 0.5 * (shell_1 + shell_2) if formulation == "symmetric" else shell_1
    shell_counts = np.rint(denom).astype(np.int64)
    dci_vals = np.full(levels_pct.shape, np.nan, dtype=np.float64)
    pos_denom = denom > 0.0
    dci_vals[pos_denom] = numer[pos_denom] / denom[pos_denom]
    dci_vals[(~pos_denom) & (numer > 0.0)] = np.inf

    valid_dci = dci_vals[~np.isnan(dci_vals)]
    finite_dci = dci_vals[np.isfinite(dci_vals)]
    n_nan = int(np.sum(np.isnan(dci_vals)))
    n_inf = int(np.sum(np.isposinf(dci_vals)))
    n_valid = int(valid_dci.size)
    n_low_shell = int(np.sum(denom < float(min_shell_threshold)))
    min_shell = int(np.min(shell_counts)) if shell_counts.size else 0

    dci_pr = float(100.0 * np.mean(valid_dci <= 1.0)) if n_valid > 0 else np.nan
    mean_dci = float(np.mean(finite_dci)) if finite_dci.size > 0 else (np.inf if n_inf > 0 else np.nan)
    median_dci = _order_statistic_quantile_ext(dci_vals, 0.50)
    p95_dci = _order_statistic_quantile_ext(dci_vals, 0.95)
    max_dci = float(np.max(valid_dci)) if n_valid > 0 else np.nan

    def _band_pr(lo_b: float, hi_b: float) -> float:
        m = (levels_pct >= lo_b) & (levels_pct <= hi_b) & (~np.isnan(dci_vals))
        return float(100.0 * np.mean(dci_vals[m] <= 1.0)) if np.any(m) else np.nan

    return DCIMetrics(
        delta_d_pct=float(delta_d_pct), formulation=formulation,
        d_low_pct=float(d_low_pct), d_high_pct=float(d_high_pct), step_pct=float(step_pct),
        dci_pass_rate=dci_pr, mean_dci=mean_dci, median_dci=median_dci, p95_dci=p95_dci, max_dci=max_dci,
        low_dose_pr=_band_pr(10.0, 30.0), mid_dose_pr=_band_pr(31.0, 70.0), high_dose_pr=_band_pr(71.0, d_high_pct),
        n_levels_total=int(levels_pct.size), n_valid=n_valid, n_nan=n_nan, n_inf=n_inf,
        n_low_shell=n_low_shell, min_shell_count=min_shell,
        elapsed_ms=(time.perf_counter() - t0) * 1000.0, method=use_method,
        levels_pct=levels_pct, dci_values=dci_vals, shell_counts=shell_counts,
    )


# ===========================================================================
# 4. End-to-End Orchestrated QA Analysis Pipeline (v2.0 Pro)
# ===========================================================================

def run_qa_analysis(
    rtdose: DoseData,
    measurement: DoseData,
    rtplan: RTPlanSummary | None = None,
    rtstruct: RTStructData | None = None,
    prebuilt_roi_masks: dict[str, dict[str, Any]] | None = None,
    config: AnalysisConfig | None = None,
    case_id: str = "PSQA_Case",
) -> QAResult:
    """Run complete synchronized Gamma + Signed Gamma + Multi-DCI + DVH + RTSTRUCT ROI evaluation."""
    cfg = config or AnalysisConfig()
    warnings: list[str] = list(rtdose.warnings) + list(measurement.warnings)
    if rtplan is not None:
        warnings.extend(rtplan.warnings)
    if rtstruct is not None:
        warnings.extend(rtstruct.warnings)

    aligned = align_dose_pair(rtdose=rtdose, measurement=measurement, rtplan=rtplan, config=cfg)
    warnings.extend(aligned["warnings"])

    ndim = aligned["ndim"]
    ref_arr = aligned["ref_dose"]
    eval_arr = aligned["eval_dose"]
    eval_native = aligned["eval_for_gamma_2d"]
    ax_x, ax_y, ax_z = aligned["x_mm"], aligned["y_mm"], aligned["z_mm"]

    d_max_ref = float(np.nanmax(ref_arr))
    thresh_val = (cfg.threshold_pct / 100.0) * d_max_ref
    act = np.isfinite(ref_arr) & np.isfinite(eval_arr) & (ref_arr >= thresh_val)
    diff_pct = np.where(np.isfinite(ref_arr) & np.isfinite(eval_arr), 100.0 * (eval_arr - ref_arr) / max(d_max_ref, 1e-12), np.nan)
    act_diff = diff_pct[act] if np.any(act) else np.array([0.0])
    dose_diff_stats = {
        "n_active_points": int(np.sum(act)),
        "active_fraction_pct": round(float(100.0 * np.mean(act)), 2),
        "ref_max_gy": round(d_max_ref, 5),
        "eval_max_gy": round(float(np.nanmax(eval_arr)), 5),
        "mean_signed_diff_pct": round(float(np.mean(act_diff)), 3),
        "sd_diff_pct": round(float(np.std(act_diff)), 3),
        "mae_pct": round(float(np.mean(np.abs(act_diff))), 3),
        "rmse_pct": round(float(np.sqrt(np.mean(act_diff ** 2))), 3),
        "p95_abs_diff_pct": round(float(np.percentile(np.abs(act_diff), 95.0)), 3),
        "max_abs_diff_pct": round(float(np.max(np.abs(act_diff))), 3),
    }

    # Primary Gamma (Unsigned + Signed)
    if ndim == 2:
        primary_gamma = compute_gamma_2d(
            ref_x_mm=ax_x, ref_y_mm=ax_y, ref_dose=ref_arr,
            eval_x_mm=eval_native["x_mm"], eval_y_mm=eval_native["y_mm"], eval_dose=eval_native["dose"],
            dd_pct=cfg.dd_pct, dta_mm=cfg.dta_mm, threshold_pct=cfg.threshold_pct,
            global_norm=cfg.global_norm, search_step_mm=cfg.gamma_search_step_2d_mm,
            max_search_factor=max(cfg.gamma_max_search_factor, 2.5),
        )
    else:
        primary_gamma = compute_gamma_3d(
            ref_dose=ref_arr, eval_dose=eval_arr, spacing_mm=aligned["spacing_mm"],
            dd_pct=cfg.dd_pct, dta_mm=cfg.dta_mm, threshold_pct=cfg.threshold_pct,
            global_norm=cfg.global_norm, interp_factor=cfg.gamma_interp_factor_3d,
            max_search_factor=cfg.gamma_max_search_factor, backend=cfg.gamma_backend,
        )

    # Primary DCI
    primary_dci = compute_dci(
        dose_1=ref_arr, dose_2=eval_arr,
        delta_d_pct=cfg.dci_delta_d_pct, formulation=cfg.dci_formulation,
        d_low_pct=cfg.dci_d_low_pct, d_high_pct=cfg.dci_d_high_pct,
        step_pct=cfg.dci_step_pct, method=cfg.dci_method,
    )

    # AAPM TG-218 Before-vs-After Shift Audit whenever shift/auto-align was applied
    unshifted_comparison: dict[str, Any] | None = None
    applied_sh = aligned["info"]["applied_shift_mm"]
    if cfg.auto_align_shift or any(abs(v) > 1e-4 for v in applied_sh):
        raw_cfg = dataclasses.replace(
            cfg, shift_x_mm=0.0, shift_y_mm=0.0, shift_z_mm=0.0, auto_align_shift=False, run_multi_criteria=False
        )
        raw_al = align_dose_pair(rtdose=rtdose, measurement=measurement, rtplan=rtplan, config=raw_cfg)
        if ndim == 2:
            raw_g = compute_gamma_2d(
                raw_al["x_mm"], raw_al["y_mm"], raw_al["ref_dose"],
                raw_al["eval_for_gamma_2d"]["x_mm"], raw_al["eval_for_gamma_2d"]["y_mm"], raw_al["eval_for_gamma_2d"]["dose"],
                dd_pct=cfg.dd_pct, dta_mm=cfg.dta_mm, threshold_pct=cfg.threshold_pct,
                global_norm=cfg.global_norm, search_step_mm=cfg.gamma_search_step_2d_mm,
            )
        else:
            raw_g = compute_gamma_3d(
                raw_al["ref_dose"], raw_al["eval_dose"], raw_al["spacing_mm"],
                dd_pct=cfg.dd_pct, dta_mm=cfg.dta_mm, threshold_pct=cfg.threshold_pct,
                global_norm=cfg.global_norm, interp_factor=cfg.gamma_interp_factor_3d,
                max_search_factor=cfg.gamma_max_search_factor, backend=cfg.gamma_backend,
            )
        raw_d = compute_dci(
            raw_al["ref_dose"], raw_al["eval_dose"], delta_d_pct=cfg.dci_delta_d_pct,
            formulation=cfg.dci_formulation, d_low_pct=cfg.dci_d_low_pct, d_high_pct=cfg.dci_d_high_pct,
            step_pct=cfg.dci_step_pct, method=cfg.dci_method,
        )
        unshifted_comparison = {
            "applied_shift_mm": applied_sh,
            "unshifted_gpr_pct": round(float(raw_g.gamma_pass_rate), 2),
            "shifted_gpr_pct": round(float(primary_gamma.gamma_pass_rate), 2),
            "delta_gpr_pp": round(float(primary_gamma.gamma_pass_rate - raw_g.gamma_pass_rate), 2),
            "unshifted_dci_pr_pct": round(float(raw_d.dci_pass_rate), 2),
            "shifted_dci_pr_pct": round(float(primary_dci.dci_pass_rate), 2),
            "delta_dci_pr_pp": round(float(primary_dci.dci_pass_rate - raw_d.dci_pass_rate), 2),
        }

    # Multi-criterion sweeps + Multi-tolerance DCI curves for overlay plotting!
    multi_gamma: list[dict[str, Any]] = []
    multi_dci: list[dict[str, Any]] = []
    multi_dci_curves: dict[str, list[float | str | None]] = {}
    if cfg.run_multi_criteria:
        gamma_crit = [(3.0, 3.0), (3.0, 2.0), (2.0, 2.0), (2.0, 1.0), (1.0, 1.0)]
        if (cfg.dd_pct, cfg.dta_mm) not in gamma_crit:
            gamma_crit.append((cfg.dd_pct, cfg.dta_mm))
        for dd, dta in gamma_crit:
            if abs(dd - cfg.dd_pct) < 1e-9 and abs(dta - cfg.dta_mm) < 1e-9:
                multi_gamma.append(primary_gamma.to_dict())
            elif ndim == 2:
                gm = compute_gamma_2d(
                    ax_x, ax_y, ref_arr,
                    eval_native["x_mm"], eval_native["y_mm"], eval_native["dose"],
                    dd_pct=dd, dta_mm=dta, threshold_pct=cfg.threshold_pct,
                    global_norm=cfg.global_norm, search_step_mm=cfg.gamma_search_step_2d_mm,
                )
                multi_gamma.append(gm.to_dict())
            else:
                gm = compute_gamma_3d(
                    ref_arr, eval_arr, aligned["spacing_mm"],
                    dd_pct=dd, dta_mm=dta, threshold_pct=cfg.threshold_pct,
                    global_norm=cfg.global_norm, interp_factor=cfg.gamma_interp_factor_3d,
                    max_search_factor=cfg.gamma_max_search_factor, backend=cfg.gamma_backend,
                )
                multi_gamma.append(gm.to_dict())

        for d_tol in (0.5, 1.0, 1.5, 2.0, 2.5, 3.0):
            dm = primary_dci if abs(d_tol - cfg.dci_delta_d_pct) < 1e-9 else compute_dci(
                ref_arr, eval_arr, delta_d_pct=d_tol, formulation=cfg.dci_formulation,
                d_low_pct=cfg.dci_d_low_pct, d_high_pct=cfg.dci_d_high_pct,
                step_pct=cfg.dci_step_pct, method=cfg.dci_method,
            )
            d_dict = dm.to_dict()
            if d_tol in (1.0, 1.5, 2.0, 3.0):
                multi_dci_curves[f"{d_tol:g}%"] = d_dict["dci_values"]
            d_dict.pop("levels_pct", None)
            d_dict.pop("dci_values", None)
            d_dict.pop("shell_counts", None)
            multi_dci.append(d_dict)

    # Gamma histogram & Global cumulative DVH / DAH (inside >= threshold active region)
    g_fin = primary_gamma.gamma_map[~np.isnan(primary_gamma.gamma_map)]
    gamma_histogram = _compute_gamma_histogram(g_fin)
    d_axis_max = max(float(np.nanmax(ref_arr)), float(np.nanmax(eval_arr)), 1e-6) * 1.04
    dvh_dose, dvh_ref = compute_dvh_curve(ref_arr[act], d_axis_max, n_bins=80)
    _, dvh_eval = compute_dvh_curve(eval_arr[act], d_axis_max, n_bins=80)
    global_dvh = {
        "label": "Active Volume DVH (≥ Threshold)" if ndim == 3 else "Active Area DAH (≥ Threshold)",
        "dose_gy": dvh_dose,
        "ref_pct": dvh_ref,
        "eval_pct": dvh_eval,
    }

    # Optional RTSTRUCT or Prebuilt Demo ROI Structure-Specific Gamma, DCI & DVH!
    roi_metrics: list[dict[str, Any]] = []
    rtstruct_summary = rtstruct.to_summary_dict() if rtstruct is not None else None
    roi_masks_to_eval: dict[str, dict[str, Any]] = {}
    if ndim == 3 and rtstruct is not None and ax_z is not None:
        for roi in rtstruct.rois:
            m = rasterize_roi_mask_3d(roi, ax_x, ax_y, ax_z)
            if int(np.sum(m)) >= 3:
                roi_masks_to_eval[roi.name] = {"mask": m, "roi_type": roi.roi_type, "color_rgb": roi.color_rgb}
    elif prebuilt_roi_masks:
        roi_masks_to_eval = prebuilt_roi_masks
        if rtstruct_summary is None:
            rtstruct_summary = {
                "structure_set_label": "Synthetic Clinical Structures (Demo)",
                "n_rois": len(prebuilt_roi_masks),
                "roi_names": list(prebuilt_roi_masks.keys()),
                "source_file": "demo_rtstruct.dcm",
                "warnings": [],
            }

    if roi_masks_to_eval:
        sp = aligned["spacing_mm"]
        vox_cc = (sp[0] * sp[1] * sp[2] / 1000.0) if ndim == 3 else (sp[0] * sp[1] / 100.0)
        roi_metrics = evaluate_roi_masks(
            roi_masks_to_eval, ref_arr, eval_arr, primary_gamma.gamma_map,
            voxel_vol_cc=vox_cc, dci_fn=compute_dci,
            delta_d_pct=cfg.dci_delta_d_pct, d_high_pct=cfg.dci_d_high_pct,
        )

    # Diagnostic Flags
    gpr = primary_gamma.gamma_pass_rate
    tg218_status = (
        "PASS (Tolerance ≥ 95%)" if (np.isfinite(gpr) and gpr >= 95.0)
        else ("BORDERLINE (Action 90–95%)" if (np.isfinite(gpr) and gpr >= 90.0) else "ACTION REQUIRED (< 90%)")
    )
    dci_flag = bool(
        (np.isfinite(primary_dci.dci_pass_rate) and primary_dci.dci_pass_rate < 90.0)
        or (np.isfinite(primary_dci.p95_dci) and primary_dci.p95_dci > 1.5)
        or np.isposinf(primary_dci.p95_dci)
    )
    if np.isfinite(gpr) and gpr >= 95.0 and not dci_flag:
        discordance = "Concordant Pass"
    elif np.isfinite(gpr) and gpr >= 95.0 and dci_flag:
        discordance = "Type A Discordance (Gamma Pass / DCI Flag)"
    elif (not np.isfinite(gpr) or gpr < 95.0) and not dci_flag:
        discordance = "Type B Discordance (Gamma Fail / DCI Pass)"
    else:
        discordance = "Concordant Fail"

    high_dose_advisory = (
        "Recommended: raise D_high to 98–99% in 3D volumetric DCI to avoid >95% target-overdose blind spot."
        if (ndim == 3 and cfg.dci_d_high_pct <= 95.0)
        else "D_high upper cutoff covers high-dose target core."
    )

    clinical_flags = {
        "tg218_status": tg218_status,
        "dci_flag": dci_flag,
        "discordance_class": discordance,
        "hot_cold_summary": f"Hot fails (+γ>1): {primary_gamma.pct_hot_fail:.2f}% · Cold fails (−γ<−1): {primary_gamma.pct_cold_fail:.2f}%",
        "stratified_gamma_note": (
            f"Continuous tail: γ95 = {primary_gamma.gamma_95:.3f}, γ99.9 = {primary_gamma.gamma_999:.3f}, γmax = {primary_gamma.max_gamma:.3f}"
            if np.isfinite(primary_gamma.gamma_95) else "Insufficient active points"
        ),
        "sparse_shell_warning": (
            f"{primary_dci.n_low_shell}/{primary_dci.n_levels_total} dose levels have <5 reference elements (min shell = {primary_dci.min_shell_count})."
            if primary_dci.n_low_shell > 0 else "Zero sparse dose shells (<5 elements)."
        ),
        "high_dose_advisory": high_dose_advisory,
    }

    return QAResult(
        case_id=case_id,
        analysis_ndim=ndim,
        config=cfg,
        rtdose_summary=rtdose.to_summary_dict(),
        measurement_summary=measurement.to_summary_dict(),
        rtplan_summary=rtplan.to_dict() if rtplan is not None else None,
        rtstruct_summary=rtstruct_summary,
        registration_info=aligned["info"],
        primary_gamma=primary_gamma,
        primary_dci=primary_dci,
        multi_gamma=multi_gamma,
        multi_dci=multi_dci,
        multi_dci_curves=multi_dci_curves,
        gamma_histogram=gamma_histogram,
        global_dvh=global_dvh,
        roi_metrics=roi_metrics,
        unshifted_comparison=unshifted_comparison,
        dose_diff_stats=dose_diff_stats,
        clinical_flags=clinical_flags,
        warnings=warnings,
        aligned_ref=ref_arr,
        aligned_eval=eval_arr,
        aligned_diff_pct=diff_pct,
        aligned_x_mm=ax_x,
        aligned_y_mm=ax_y,
        aligned_z_mm=ax_z,
    )
