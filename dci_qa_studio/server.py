"""Offline-first FastAPI backend for DCI-QA Studio v2.0 Pro (Signed Gamma, RTSTRUCT, Batch Cohort QA)."""

from __future__ import annotations

import json
import tempfile
import uuid
from collections import OrderedDict
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from . import __version__
from .engine import HAS_NUMBA, compute_dci, compute_gamma_2d, compute_gamma_3d, run_qa_analysis
from .models import AnalysisConfig, QAResult
from .parsers import SUPPORTED_FORMATS, inspect_file, load_dose_files, load_rtplan, load_rtstruct
from .reporting import export_dci_curve_csv, export_excel_workbook, export_pdf_report, export_summary_json
from .synthetic import DEMO_PRESETS, build_demo_bundle

WEB_DIR = Path(__file__).resolve().parent.parent / "web"


@asynccontextmanager
async def _lifespan(_app: FastAPI):
    """Pre-compile Numba 2D/3D Gamma & Linear DCI kernels once at boot so first UI click runs in milliseconds."""
    if HAS_NUMBA:
        try:
            ax = np.linspace(-12.0, 12.0, 9)
            d2 = np.ones((9, 9), dtype=np.float64)
            d3 = np.ones((7, 7, 7), dtype=np.float64)
            compute_gamma_2d(ax, ax, d2, ax, ax, d2, dd_pct=3.0, dta_mm=2.0, search_step_mm=0.5)
            compute_gamma_3d(d3, d3, (3.0, 3.0, 3.0), dd_pct=3.0, dta_mm=2.0, interp_factor=2)
            compute_dci(d3, d3, delta_d_pct=2.0, method="numba_linear")
        except Exception:
            pass
    yield


app = FastAPI(
    title="DCI-QA Studio v2.0 Pro — Offline Radiotherapy PSQA Workstation",
    version=__version__,
    docs_url="/api/docs",
    lifespan=_lifespan,
)

_MAX_SESSIONS = 48
_MAX_UPLOAD_BYTES = 50 * 1024 * 1024  # 50 MB per uploaded file safeguard for multi-user beta testing
_SESSIONS: OrderedDict[str, QAResult] = OrderedDict()


async def _read_upload_bounded(uf: UploadFile) -> bytes:
    data = await uf.read(_MAX_UPLOAD_BYTES + 1)
    if len(data) > _MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail=f"File '{uf.filename}' exceeds 50 MB upload limit.")
    return data


def _store_session(res: QAResult) -> str:
    sid = uuid.uuid4().hex[:12]
    _SESSIONS[sid] = res
    _SESSIONS.move_to_end(sid)
    while len(_SESSIONS) > _MAX_SESSIONS:
        _SESSIONS.popitem(last=False)
    return sid


def _get_session(sid: str) -> QAResult:
    if sid not in _SESSIONS:
        raise HTTPException(status_code=404, detail="Session expired or not found. Please re-run analysis.")
    _SESSIONS.move_to_end(sid)
    return _SESSIONS[sid]


def _parse_config_json(config_json: str | None) -> AnalysisConfig:
    if not config_json:
        return AnalysisConfig()
    try:
        raw = json.loads(config_json)
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=400, detail=f"Invalid config JSON: {exc}") from exc

    valid_fields = set(AnalysisConfig.__dataclass_fields__.keys())
    filtered = {k: v for k, v in raw.items() if k in valid_fields and v is not None}
    for k in ("dd_pct", "dta_mm", "threshold_pct", "gamma_search_step_2d_mm", "gamma_max_search_factor",
              "dci_delta_d_pct", "dci_d_low_pct", "dci_d_high_pct", "dci_step_pct",
              "rot_deg", "shift_x_mm", "shift_y_mm", "shift_z_mm", "auto_align_max_mm"):
        if k in filtered:
            filtered[k] = float(filtered[k])
    if "slice_offset_mm" in filtered and filtered["slice_offset_mm"] != "":
        filtered["slice_offset_mm"] = float(filtered["slice_offset_mm"])
    elif "slice_offset_mm" in filtered:
        filtered["slice_offset_mm"] = None
    for k in ("gamma_interp_factor_3d", "rot90_k"):
        if k in filtered:
            filtered[k] = int(filtered[k])
    for k in ("global_norm", "flip_x", "flip_y", "auto_align_shift", "run_multi_criteria"):
        if k in filtered:
            filtered[k] = bool(filtered[k])
    return AnalysisConfig(**filtered)


def _serialize_slice_payload(res: QAResult, plane: str = "axial", index: int | None = None) -> dict[str, Any]:
    sg_full = res.primary_gamma.gamma_signed_map if res.primary_gamma.gamma_signed_map is not None else res.primary_gamma.gamma_map
    if res.analysis_ndim == 2:
        ref2, ev2, df2 = res.aligned_ref, res.aligned_eval, res.aligned_diff_pct
        gm2, sgm2 = res.primary_gamma.gamma_map, sg_full
        ax_h, ax_v = res.aligned_x_mm, res.aligned_y_mm
        h_lbl, v_lbl = "X (mm)", "Y (mm)"
        n_slices, cur_idx, coord_mm, plane_used = 1, 0, 0.0, "2D"
    else:
        p = plane.strip().lower()
        nz, ny, nx = res.aligned_ref.shape
        pk_z, pk_y, pk_x = np.unravel_index(int(np.nanargmax(res.aligned_ref)), res.aligned_ref.shape)
        if p == "coronal":
            n_slices, cur_idx = ny, int(np.clip(pk_y if index is None else index, 0, ny - 1))
            ref2, ev2, df2 = res.aligned_ref[:, cur_idx, :], res.aligned_eval[:, cur_idx, :], res.aligned_diff_pct[:, cur_idx, :]
            gm2, sgm2 = res.primary_gamma.gamma_map[:, cur_idx, :], sg_full[:, cur_idx, :]
            ax_h, ax_v, h_lbl, v_lbl = res.aligned_x_mm, res.aligned_z_mm, "X (mm)", "Z (mm)"
            coord_mm, plane_used = float(res.aligned_y_mm[cur_idx]), "coronal"
        elif p == "sagittal":
            n_slices, cur_idx = nx, int(np.clip(pk_x if index is None else index, 0, nx - 1))
            ref2, ev2, df2 = res.aligned_ref[:, :, cur_idx], res.aligned_eval[:, :, cur_idx], res.aligned_diff_pct[:, :, cur_idx]
            gm2, sgm2 = res.primary_gamma.gamma_map[:, :, cur_idx], sg_full[:, :, cur_idx]
            ax_h, ax_v, h_lbl, v_lbl = res.aligned_y_mm, res.aligned_z_mm, "Y (mm)", "Z (mm)"
            coord_mm, plane_used = float(res.aligned_x_mm[cur_idx]), "sagittal"
        else:
            n_slices, cur_idx = nz, int(np.clip(pk_z if index is None else index, 0, nz - 1))
            ref2, ev2, df2 = res.aligned_ref[cur_idx, :, :], res.aligned_eval[cur_idx, :, :], res.aligned_diff_pct[cur_idx, :, :]
            gm2, sgm2 = res.primary_gamma.gamma_map[cur_idx, :, :], sg_full[cur_idx, :, :]
            ax_h, ax_v, h_lbl, v_lbl = res.aligned_x_mm, res.aligned_y_mm, "X (mm)", "Y (mm)"
            coord_mm, plane_used = float(res.aligned_z_mm[cur_idx]), "axial"

    def _to_json_2d(arr: np.ndarray, decimals: int = 3) -> list[list[float | None]]:
        rounded = np.round(arr, decimals)
        return [[None if not np.isfinite(v) else float(v) for v in row] for row in rounded]

    return {
        "plane": plane_used,
        "slice_index": cur_idx,
        "n_slices": n_slices,
        "slice_coord_mm": round(coord_mm, 2),
        "shape": [int(ref2.shape[0]), int(ref2.shape[1])],
        "h_axis_mm": [round(float(v), 2) for v in ax_h],
        "v_axis_mm": [round(float(v), 2) for v in ax_v],
        "h_label": h_lbl,
        "v_label": v_lbl,
        "dose_max_gy": round(float(max(np.nanmax(ref2), np.nanmax(ev2), 1e-6)), 5),
        "ref_dose": _to_json_2d(ref2, 4),
        "eval_dose": _to_json_2d(ev2, 4),
        "diff_pct": _to_json_2d(df2, 2),
        "gamma_map": _to_json_2d(gm2, 3),
        "gamma_signed": _to_json_2d(sgm2, 3),
    }


def _build_api_response(sid: str, res: QAResult) -> dict[str, Any]:
    return {
        "session_id": sid,
        "case_id": res.case_id,
        "analysis_ndim": res.analysis_ndim,
        "rtdose": res.rtdose_summary,
        "measurement": res.measurement_summary,
        "rtplan": res.rtplan_summary,
        "rtstruct": res.rtstruct_summary,
        "registration": res.registration_info,
        "primary_gamma": res.primary_gamma.to_dict(),
        "primary_dci": res.primary_dci.to_dict(),
        "multi_gamma": res.multi_gamma,
        "multi_dci": res.multi_dci,
        "multi_dci_curves": res.multi_dci_curves,
        "gamma_histogram": res.gamma_histogram,
        "global_dvh": res.global_dvh,
        "roi_metrics": res.roi_metrics,
        "unshifted_comparison": res.unshifted_comparison,
        "dose_diff_stats": res.dose_diff_stats,
        "clinical_flags": res.clinical_flags,
        "warnings": res.warnings,
        "initial_slice": _serialize_slice_payload(res, plane="axial"),
    }


@app.get("/api/health")
def api_health():
    return {
        "status": "ok",
        "version": __version__,
        "numba_accelerated": HAS_NUMBA,
        "offline_mode": True,
        "supported_formats": SUPPORTED_FORMATS,
        "demo_presets": DEMO_PRESETS,
    }


@app.post("/api/inspect")
async def api_inspect(file: UploadFile = File(...)):
    with tempfile.TemporaryDirectory() as td:
        safe_name = Path(file.filename or "upload.bin").name
        p = Path(td) / safe_name
        p.write_bytes(await _read_upload_bounded(file))
        try:
            return inspect_file(p)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Failed to parse {safe_name}: {exc}") from exc


@app.post("/api/analyze")
async def api_analyze(
    rtdose_files: list[UploadFile] = File(...),
    measurement_files: list[UploadFile] = File(...),
    rtplan_file: UploadFile | None = File(default=None),
    rtstruct_file: UploadFile | None = File(default=None),
    case_id: str = Form(default="PSQA_Case"),
    config_json: str = Form(default="{}"),
):
    cfg = _parse_config_json(config_json)
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        rtd_dir, meas_dir = root / "rtdose", root / "measurement"
        rtd_dir.mkdir()
        meas_dir.mkdir()

        rtd_paths: list[Path] = []
        for idx, uf in enumerate(rtdose_files):
            dst = rtd_dir / f"{idx:02d}_{Path(uf.filename or f'rtdose_{idx}.dcm').name}"
            dst.write_bytes(await _read_upload_bounded(uf))
            rtd_paths.append(dst)

        meas_paths: list[Path] = []
        for idx, uf in enumerate(measurement_files):
            dst = meas_dir / f"{idx:02d}_{Path(uf.filename or f'meas_{idx}.csv').name}"
            dst.write_bytes(await _read_upload_bounded(uf))
            meas_paths.append(dst)

        rtplan_summary = None
        if rtplan_file is not None and rtplan_file.filename:
            rtp_path = root / Path(rtplan_file.filename).name
            rtp_path.write_bytes(await _read_upload_bounded(rtplan_file))
            try:
                rtplan_summary = load_rtplan(rtp_path)
            except Exception as exc:
                raise HTTPException(status_code=400, detail=f"RTPLAN parse error: {exc}") from exc

        rtstruct_obj = None
        if rtstruct_file is not None and rtstruct_file.filename:
            rts_path = root / Path(rtstruct_file.filename).name
            rts_path.write_bytes(await _read_upload_bounded(rtstruct_file))
            try:
                rtstruct_obj = load_rtstruct(rts_path)
            except Exception as exc:
                raise HTTPException(status_code=400, detail=f"RTSTRUCT parse error: {exc}") from exc

        try:
            rtdose_obj = load_dose_files(rtd_paths)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"RTDOSE parse error: {exc}") from exc

        try:
            meas_obj = load_dose_files(meas_paths)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Measurement parse error: {exc}") from exc

        try:
            res = run_qa_analysis(
                rtdose_obj, meas_obj, rtplan=rtplan_summary, rtstruct=rtstruct_obj,
                config=cfg, case_id=case_id.strip() or "PSQA_Case",
            )
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"QA calculation error: {exc}") from exc

    sid = _store_session(res)
    return JSONResponse(_build_api_response(sid, res))


@app.post("/api/demo/{preset_id}")
async def api_demo(preset_id: str, config_json: str = Form(default="{}")):
    cfg = _parse_config_json(config_json)
    if preset_id not in {p["id"] for p in DEMO_PRESETS}:
        raise HTTPException(status_code=404, detail=f"Unknown demo preset: {preset_id}")
    b = build_demo_bundle(preset_id)
    res = run_qa_analysis(
        b["rtdose"], b["measurement"], rtplan=b["rtplan"],
        prebuilt_roi_masks=b["roi_masks"], config=cfg, case_id=b["case_id"],
    )
    sid = _store_session(res)
    return JSONResponse(_build_api_response(sid, res))


@app.post("/api/batch-demo")
async def api_batch_demo(config_json: str = Form(default="{}")):
    """Run all 4 multi-vendor zero-PHI presets as an instant cohort batch QA audit."""
    cfg = _parse_config_json(config_json)
    cfg.run_multi_criteria = False
    rows = []
    for p in DEMO_PRESETS:
        b = build_demo_bundle(p["id"])
        res = run_qa_analysis(
            b["rtdose"], b["measurement"], rtplan=b["rtplan"],
            prebuilt_roi_masks=b["roi_masks"], config=cfg, case_id=b["case_id"],
        )
        sid = _store_session(res)
        g = res.primary_gamma.to_dict()
        d = res.primary_dci.to_dict()
        rows.append({
            "session_id": sid,
            "preset_id": p["id"],
            "case_id": res.case_id,
            "ndim": f"{res.analysis_ndim}D",
            "vendor": res.measurement_summary["vendor"],
            "detector": res.measurement_summary["detector_model"],
            "gpr_pct": g["gamma_pass_rate"],
            "gamma_95": g["gamma_95"],
            "gamma_999": g["gamma_999"],
            "pct_hot_fail": g["pct_hot_fail"],
            "pct_cold_fail": g["pct_cold_fail"],
            "dci_pr_pct": d["dci_pass_rate"],
            "dci_95": d["p95_dci"],
            "tg218_status": res.clinical_flags["tg218_status"],
            "discordance": res.clinical_flags["discordance_class"],
            "runtime_ms": round(g["elapsed_ms"] + d["elapsed_ms"], 1),
        })
    return JSONResponse({"n_cases": len(rows), "cases": rows})


@app.get("/api/session/{session_id}/slice")
def api_get_slice(session_id: str, plane: str = Query(default="axial"), index: int | None = Query(default=None)):
    res = _get_session(session_id)
    return JSONResponse(_serialize_slice_payload(res, plane=plane, index=index))


@app.get("/api/session/{session_id}/export/{fmt}")
def api_export(session_id: str, fmt: str):
    res = _get_session(session_id)
    f = fmt.strip().lower()
    cid = "".join(c if c.isalnum() or c in "-_" else "_" for c in res.case_id)
    if f == "pdf":
        return Response(content=export_pdf_report(res), media_type="application/pdf", headers={"Content-Disposition": f'attachment; filename="{cid}_QA_Report.pdf"'})
    if f == "xlsx":
        return Response(
            content=export_excel_workbook(res),
            media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            headers={"Content-Disposition": f'attachment; filename="{cid}_QA_Results.xlsx"'},
        )
    if f == "csv":
        return Response(content=export_dci_curve_csv(res).encode("utf-8"), media_type="text/csv", headers={"Content-Disposition": f'attachment; filename="{cid}_DCI_Curve.csv"'})
    if f == "json":
        return Response(content=export_summary_json(res).encode("utf-8"), media_type="application/json", headers={"Content-Disposition": f'attachment; filename="{cid}_QA_Summary.json"'})
    raise HTTPException(status_code=400, detail=f"Unsupported export format: {fmt}")


if WEB_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")


@app.get("/")
def serve_index():
    idx = WEB_DIR / "index.html"
    if not idx.is_file():
        raise HTTPException(status_code=500, detail="Web UI assets not found.")
    return FileResponse(str(idx))


@app.get("/{asset_name}")
def serve_root_web_asset(asset_name: str):
    """Serve relative web assets (styles.css, app.js, local_engine.js) cleanly for FastAPI + static Pages parity."""
    if asset_name in {"styles.css", "app.js", "local_engine.js"}:
        p = WEB_DIR / asset_name
        if p.is_file():
            return FileResponse(str(p))
    raise HTTPException(status_code=404, detail="Not found")
