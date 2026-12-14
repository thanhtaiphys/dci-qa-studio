"""Command-line interface for DCI-QA Studio: Web server, single-case analysis, batch folder QA, & inspection."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import webbrowser
from pathlib import Path

from .engine import run_qa_analysis
from .models import AnalysisConfig
from .parsers import inspect_file, load_dose_files, load_rtplan, load_rtstruct
from .reporting import export_excel_workbook, export_pdf_report, export_summary_json
from .synthetic import write_synthetic_vendor_files


def _find_available_port(host: str, start_port: int, max_tries: int = 20) -> int:
    import socket
    for p in range(start_port, start_port + max_tries):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind((host, p))
                return p
            except OSError:
                continue
    return start_port


def cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn
    port = _find_available_port(args.host, int(args.port))
    url = f"http://{args.host}:{port}"
    print(f"[DCI-QA Studio] Starting offline PSQA server at {url} (Press Ctrl+C to stop)")
    if not args.no_browser:
        import threading, time
        def _open():
            time.sleep(1.0)
            webbrowser.open(url)
        threading.Thread(target=_open, daemon=True).start()
    uvicorn.run("dci_qa_studio.server:app", host=args.host, port=port, log_level="warning")
    return 0


def cmd_inspect(args: argparse.Namespace) -> int:
    info = inspect_file(Path(args.file))
    print(json.dumps(info, indent=2))
    return 0


def cmd_analyze(args: argparse.Namespace) -> int:
    rtdose = load_dose_files([Path(p) for p in args.rtdose])
    meas = load_dose_files([Path(p) for p in args.measurement])
    rtplan = load_rtplan(Path(args.rtplan)) if args.rtplan else None
    rtstruct = load_rtstruct(Path(args.rtstruct)) if args.rtstruct else None

    cfg = AnalysisConfig(
        dd_pct=args.dd,
        dta_mm=args.dta,
        threshold_pct=args.threshold,
        global_norm=not args.local_norm,
        reference_role=args.reference,
        dci_delta_d_pct=args.dci_delta,
        dci_formulation=args.dci_formulation,
        dci_d_high_pct=args.dci_high,
        slice_plane=args.plane,
        dose_norm_mode=args.norm_mode,
        auto_align_shift=args.auto_align,
    )
    res = run_qa_analysis(rtdose, meas, rtplan=rtplan, rtstruct=rtstruct, config=cfg, case_id=args.case_id)

    print(f"=== DCI-QA Studio Result: {res.case_id} ({res.analysis_ndim}D) ===")
    print(f"  Gamma ({cfg.dd_pct:g}%/{cfg.dta_mm:g} mm): GPR={res.primary_gamma.gamma_pass_rate:.2f}% | "
          f"mean={res.primary_gamma.mean_gamma:.3f} | g95={res.primary_gamma.gamma_95:.3f} | "
          f"g99.9={res.primary_gamma.gamma_999:.3f} | max={res.primary_gamma.max_gamma:.3f} ({res.primary_gamma.elapsed_ms:.1f} ms)")
    print(f"  DCI ({cfg.dci_formulation}, dD={cfg.dci_delta_d_pct:g}%, Dhigh={cfg.dci_d_high_pct:g}%): "
          f"DCI-PR={res.primary_dci.dci_pass_rate:.2f}% | mean={res.primary_dci.mean_dci:.3f} | "
          f"DCI95={res.primary_dci.p95_dci:.3f} | low_shells={res.primary_dci.n_low_shell} ({res.primary_dci.elapsed_ms:.1f} ms)")
    print(f"  Advisory: {res.clinical_flags['tg218_status']} | {res.clinical_flags['discordance_class']}")

    if args.out_dir:
        od = Path(args.out_dir)
        od.mkdir(parents=True, exist_ok=True)
        (od / f"{res.case_id}_summary.json").write_text(export_summary_json(res), encoding="utf-8")
        export_pdf_report(res, od / f"{res.case_id}_report.pdf")
        export_excel_workbook(res, od / f"{res.case_id}_results.xlsx")
        print(f"  Exported PDF, XLSX, and JSON -> {od}")
    return 0


def cmd_batch(args: argparse.Namespace) -> int:
    """Batch process a CSV manifest with columns: case_id,rtdose,measurement,rtplan."""
    manifest = Path(args.manifest)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_rows = []

    with open(manifest, "r", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            cid = row["case_id"].strip()
            rtd_paths = [Path(p.strip()) for p in row["rtdose"].split(";") if p.strip()]
            meas_paths = [Path(p.strip()) for p in row["measurement"].split(";") if p.strip()]
            rtp_path = Path(row["rtplan"].strip()) if row.get("rtplan", "").strip() else None
            rts_path = Path(row["rtstruct"].strip()) if row.get("rtstruct", "").strip() else None

            rtd = load_dose_files(rtd_paths)
            meas = load_dose_files(meas_paths)
            rtp = load_rtplan(rtp_path) if rtp_path else None
            rts = load_rtstruct(rts_path) if rts_path else None
            cfg = AnalysisConfig(dd_pct=args.dd, dta_mm=args.dta, dci_delta_d_pct=args.dci_delta, dci_d_high_pct=args.dci_high)
            res = run_qa_analysis(rtd, meas, rtplan=rtp, rtstruct=rts, config=cfg, case_id=cid)
            if args.pdf:
                export_pdf_report(res, out_dir / f"{cid}_report.pdf")
            summary_rows.append({
                "case_id": cid,
                "ndim": res.analysis_ndim,
                "rtdose_format": res.rtdose_summary["source_format"],
                "measurement_format": res.measurement_summary["source_format"],
                "gpr_pct": res.primary_gamma.gamma_pass_rate,
                "gamma_95": res.primary_gamma.gamma_95,
                "gamma_999": res.primary_gamma.gamma_999,
                "gamma_max": res.primary_gamma.max_gamma,
                "dci_pr_pct": res.primary_dci.dci_pass_rate,
                "dci_mean": res.primary_dci.mean_dci,
                "dci_95": res.primary_dci.p95_dci,
                "dci_low_shells": res.primary_dci.n_low_shell,
                "tg218_status": res.clinical_flags["tg218_status"],
                "discordance": res.clinical_flags["discordance_class"],
            })
            print(f"  [OK] {cid}: GPR={res.primary_gamma.gamma_pass_rate:.2f}% | DCI-PR={res.primary_dci.dci_pass_rate:.2f}%")

    out_csv = out_dir / "batch_qa_summary.csv"
    if summary_rows:
        with open(out_csv, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(summary_rows[0].keys()))
            w.writeheader()
            w.writerows(summary_rows)
    print(f"Batch complete ({len(summary_rows)} cases) -> {out_csv}")
    return 0


def cmd_demo_files(args: argparse.Namespace) -> int:
    paths = write_synthetic_vendor_files(Path(args.out_dir))
    for k, p in paths.items():
        print(f"  Created {k}: {p}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="dci-qa-studio", description="Offline Multi-Vendor Gamma & DCI PSQA Workstation")
    sub = parser.add_subparsers(dest="command", required=True)

    p_srv = sub.add_parser("serve", help="Start offline local web application")
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8785)
    p_srv.add_argument("--no-browser", action="store_true")
    p_srv.set_defaults(func=cmd_serve)

    p_ins = sub.add_parser("inspect", help="Inspect any DICOM, IBA, PTW, or Sun Nuclear QA file")
    p_ins.add_argument("file")
    p_ins.set_defaults(func=cmd_inspect)

    p_an = sub.add_parser("analyze", help="Analyze RTDOSE + Measurement (+ optional RTPLAN)")
    p_an.add_argument("--rtdose", nargs="+", required=True, help="One or more RTDOSE/TPS dose files")
    p_an.add_argument("--measurement", nargs="+", required=True, help="One or more measurement files (IBA/PTW/SNC/DICOM)")
    p_an.add_argument("--rtplan", default=None, help="Optional DICOM RTPLAN file")
    p_an.add_argument("--rtstruct", default=None, help="Optional DICOM RTSTRUCT file for per-ROI Gamma/DCI/DVH")
    p_an.add_argument("--case-id", default="PSQA_Case")
    p_an.add_argument("--dd", type=float, default=3.0)
    p_an.add_argument("--dta", type=float, default=2.0)
    p_an.add_argument("--threshold", type=float, default=10.0)
    p_an.add_argument("--local-norm", action="store_true")
    p_an.add_argument("--reference", choices=["measurement", "rtdose"], default="measurement")
    p_an.add_argument("--dci-delta", type=float, default=2.0)
    p_an.add_argument("--dci-formulation", choices=["asymmetric", "symmetric", "reversed"], default="asymmetric")
    p_an.add_argument("--dci-high", type=float, default=95.0)
    p_an.add_argument("--plane", choices=["coronal", "axial", "sagittal"], default="coronal")
    p_an.add_argument("--norm-mode", choices=["absolute", "global_max", "isocenter"], default="absolute")
    p_an.add_argument("--auto-align", action="store_true")
    p_an.add_argument("--out-dir", default=None)
    p_an.set_defaults(func=cmd_analyze)

    p_bat = sub.add_parser("batch", help="Batch analyze cases from a CSV manifest")
    p_bat.add_argument("--manifest", required=True)
    p_bat.add_argument("--out-dir", required=True)
    p_bat.add_argument("--dd", type=float, default=3.0)
    p_bat.add_argument("--dta", type=float, default=2.0)
    p_bat.add_argument("--dci-delta", type=float, default=2.0)
    p_bat.add_argument("--dci-high", type=float, default=95.0)
    p_bat.add_argument("--pdf", action="store_true")
    p_bat.set_defaults(func=cmd_batch)

    p_dem = sub.add_parser("demo-data", help="Generate zero-PHI synthetic vendor test files (IBA/PTW/Sun Nuclear)")
    p_dem.add_argument("--out-dir", default="sample_vendor_files")
    p_dem.set_defaults(func=cmd_demo_files)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
