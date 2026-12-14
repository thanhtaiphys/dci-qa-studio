"""Publication-grade PDF, Excel (.xlsx), CSV, and JSON report generators for DCI-QA Studio v2.0 Pro."""

from __future__ import annotations

import datetime
import io
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import openpyxl
from openpyxl.styles import Alignment, Border, Font, Side
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Image as RLImage, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from .models import QAResult


def _extract_central_2d_views(result: QAResult):
    if result.analysis_ndim == 2:
        return (
            result.aligned_ref, result.aligned_eval, result.aligned_diff_pct,
            result.primary_gamma.gamma_signed_map if result.primary_gamma.gamma_signed_map is not None else result.primary_gamma.gamma_map,
            result.aligned_x_mm, result.aligned_y_mm, "2D Evaluation Plane",
        )
    pk_z = int(np.unravel_index(int(np.nanargmax(result.aligned_ref)), result.aligned_ref.shape)[0])
    z_mm = float(result.aligned_z_mm[pk_z]) if result.aligned_z_mm is not None else float(pk_z)
    gm = result.primary_gamma.gamma_signed_map if result.primary_gamma.gamma_signed_map is not None else result.primary_gamma.gamma_map
    return (
        result.aligned_ref[pk_z], result.aligned_eval[pk_z], result.aligned_diff_pct[pk_z],
        gm[pk_z], result.aligned_x_mm, result.aligned_y_mm, f"3D Axial Peak Slice (Z = {z_mm:.1f} mm)",
    )


def _render_report_figure_png(result: QAResult) -> bytes:
    ref2, eval2, diff2, sgam2, x_mm, y_mm, sl_lbl = _extract_central_2d_views(result)
    extent = [float(x_mm[0]), float(x_mm[-1]), float(y_mm[0]), float(y_mm[-1])]
    dmax = max(float(np.nanmax(ref2)), float(np.nanmax(eval2)), 1e-6)

    fig = plt.figure(figsize=(10.6, 6.4), dpi=220, facecolor="white")
    gs = fig.add_gridspec(2, 3, height_ratios=[1.05, 0.95], hspace=0.40, wspace=0.32)

    ax1 = fig.add_subplot(gs[0, 0])
    im1 = ax1.imshow(ref2, origin="lower", extent=extent, cmap="viridis", vmin=0, vmax=dmax, aspect="equal")
    ax1.set_title(f"Reference Dose ({result.config.reference_role.title()})", fontsize=8.8, fontweight="bold")
    ax1.set_xlabel("X (mm)", fontsize=8)
    ax1.set_ylabel("Y (mm)", fontsize=8)
    fig.colorbar(im1, ax=ax1, fraction=0.046, pad=0.04).set_label("Gy", fontsize=7.5)

    ax2 = fig.add_subplot(gs[0, 1])
    im2 = ax2.imshow(diff2, origin="lower", extent=extent, cmap="coolwarm", vmin=-5.0, vmax=5.0, aspect="equal")
    ax2.set_title("Signed Dose Diff (% Dmax)", fontsize=8.8, fontweight="bold")
    ax2.set_xlabel("X (mm)", fontsize=8)
    fig.colorbar(im2, ax=ax2, fraction=0.046, pad=0.04).set_label("%", fontsize=7.5)

    ax3 = fig.add_subplot(gs[0, 2])
    im3 = ax3.imshow(sgam2, origin="lower", extent=extent, cmap="coolwarm", vmin=-2.0, vmax=2.0, aspect="equal")
    ax3.set_title(f"Signed Gamma ({result.config.dd_pct:g}%/{result.config.dta_mm:g} mm, +Hot/−Cold)", fontsize=8.5, fontweight="bold")
    ax3.set_xlabel("X (mm)", fontsize=8)
    fig.colorbar(im3, ax=ax3, fraction=0.046, pad=0.04).set_label("±γ", fontsize=7.5)

    ax4 = fig.add_subplot(gs[1, :2])
    lv = result.primary_dci.levels_pct
    dv = result.primary_dci.dci_values
    finite = np.isfinite(dv)
    if np.any(finite):
        ax4.plot(lv[finite], dv[finite], color="#0B5CAD", lw=1.9, label=f"DCI ({result.primary_dci.formulation}, δD={result.primary_dci.delta_d_pct:g}%)")
        ax4.fill_between(lv[finite], 0, np.minimum(dv[finite], 1.0), color="#0B5CAD", alpha=0.10)
    ax4.axhline(1.0, color="#C62828", ls="--", lw=1.2, label="Threshold (DCI = 1.0)")
    ax4.set_title(f"DCI Curve — DCI-PR = {result.primary_dci.dci_pass_rate:.2f}% | DCI₉₅ = {result.primary_dci.p95_dci:.3f}", fontsize=8.8, fontweight="bold")
    ax4.set_xlabel("Dose Level (% D_ref)", fontsize=8.2)
    ax4.set_ylabel("DCI(D, δD)", fontsize=8.2)
    ax4.grid(True, ls=":", alpha=0.55)
    ax4.legend(fontsize=7.3, loc="upper right", framealpha=0.92)

    ax5 = fig.add_subplot(gs[1, 2])
    gdvh = result.global_dvh
    ax5.plot(gdvh["dose_gy"], gdvh["ref_pct"], color="#0B5CAD", lw=1.8, label="Ref")
    ax5.plot(gdvh["dose_gy"], gdvh["eval_pct"], color="#E65100", lw=1.5, ls="--", label="Eval")
    ax5.set_title("Cumulative DVH / DAH", fontsize=8.8, fontweight="bold")
    ax5.set_xlabel("Dose (Gy)", fontsize=8.2)
    ax5.set_ylabel("Volume / Area (%)", fontsize=8.2)
    ax5.grid(True, ls=":", alpha=0.55)
    ax5.legend(fontsize=7.5, loc="best")

    for ax in (ax1, ax2, ax3, ax4, ax5):
        ax.tick_params(labelsize=7.4)

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return buf.getvalue()


def export_pdf_report(result: QAResult, out_path: str | Path | None = None, author: str = "Thanh Tai Duong") -> bytes:
    """Build a clinical-grade PDF PSQA report with clean Thanh Tai Duong metadata."""
    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf, pagesize=letter,
        leftMargin=0.55 * inch, rightMargin=0.55 * inch, topMargin=0.5 * inch, bottomMargin=0.5 * inch,
        title=f"DCI-QA Studio Report - {result.case_id}",
        author=author, creator=author,
        subject="Radiotherapy Patient-Specific Quality Assurance (Continuous Signed Gamma & DCI)",
    )
    styles = getSampleStyleSheet()
    title_s = ParagraphStyle("QATitle", parent=styles["Heading1"], fontName="Times-Bold", fontSize=13.5, textColor=colors.black, spaceAfter=3)
    sub_s = ParagraphStyle("QASub", parent=styles["Normal"], fontName="Times-Roman", fontSize=9.0, textColor=colors.HexColor("#333333"), spaceAfter=7)
    h2_s = ParagraphStyle("QAH2", parent=styles["Heading2"], fontName="Times-Bold", fontSize=10.5, textColor=colors.black, spaceBefore=7, spaceAfter=3)
    body_s = ParagraphStyle("QABody", parent=styles["Normal"], fontName="Times-Roman", fontSize=8.8, leading=12.0, textColor=colors.black)
    disc_s = ParagraphStyle("QADisc", parent=styles["Normal"], fontName="Times-Italic", fontSize=8.0, leading=10.5, textColor=colors.HexColor("#555555"))

    story: list[Any] = []
    ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    story.append(Paragraph(f"DCI-QA Studio v2.0 Pro — Radiotherapy PSQA Verification Report ({result.case_id})", title_s))
    story.append(Paragraph(
        f"Generated: {ts} | Mode: {result.analysis_ndim}D ({result.registration_info.get('mode', '')}) | "
        f"RTDOSE: {result.rtdose_summary['source_format']} | Measurement: {result.measurement_summary['source_format']}",
        sub_s,
    ))

    g = result.primary_gamma
    d = result.primary_dci
    kpi_data = [
        ["Metric Category", "Primary Criterion", "Pass Rate", "Mean / Median", "95th / 99.9th / Max", "Hot / Cold Fail"],
        [
            "Continuous Gamma",
            f"{g.dd_pct:g}% / {g.dta_mm:g} mm ({'Global' if g.global_norm else 'Local'}, ≥{g.threshold_pct:g}%)",
            f"{g.gamma_pass_rate:.2f}%",
            f"{g.mean_gamma:.3f} / {g.median_gamma:.3f}",
            f"{g.gamma_95:.3f} / {g.gamma_999:.3f} / {g.max_gamma:.3f}",
            f"+{g.pct_hot_fail:.2f}% / −{g.pct_cold_fail:.2f}%",
        ],
        [
            f"DCI ({d.formulation.title()})",
            f"δD = {d.delta_d_pct:g}% ({d.d_low_pct:g}–{d.d_high_pct:g}% D_ref)",
            f"{d.dci_pass_rate:.2f}%",
            f"{d.mean_dci:.3f} / {d.median_dci:.3f}",
            f"P95={d.p95_dci:.3f} / Max={d.max_dci:.3f}",
            f"<5 shells: {d.n_low_shell} (+∞: {d.n_inf})",
        ],
    ]
    t_kpi = Table(kpi_data, colWidths=[1.15 * inch, 1.55 * inch, 0.78 * inch, 1.05 * inch, 1.45 * inch, 1.32 * inch])
    t_kpi.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (-1, 0), "Times-Bold"), ("FONTNAME", (0, 1), (-1, -1), "Times-Roman"),
        ("FONTSIZE", (0, 0), (-1, -1), 8.0),
        ("LINEABOVE", (0, 0), (-1, 0), 1.0, colors.black), ("LINEBELOW", (0, 0), (-1, 0), 0.7, colors.black),
        ("LINEBELOW", (0, -1), (-1, -1), 1.0, colors.black), ("ALIGN", (2, 0), (-1, -1), "CENTER"),
        ("TOPPADDING", (0, 0), (-1, -1), 3.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
    ]))
    story.append(t_kpi)
    story.append(Spacer(1, 5))

    shift_txt = ""
    if result.unshifted_comparison:
        uc = result.unshifted_comparison
        shift_txt = (
            f"<br/><b>TG-218 Shift Transparency Audit:</b> Applied shift {uc['applied_shift_mm']} mm changed "
            f"GPR from {uc['unshifted_gpr_pct']:.2f}% → {uc['shifted_gpr_pct']:.2f}% ({uc['delta_gpr_pp']:+.2f} pp) "
            f"and DCI-PR from {uc['unshifted_dci_pr_pct']:.2f}% → {uc['shifted_dci_pr_pct']:.2f}% ({uc['delta_dci_pr_pp']:+.2f} pp)."
        )
    story.append(Paragraph(
        f"<b>TG-218 Advisory:</b> {result.clinical_flags['tg218_status']} &nbsp;|&nbsp; "
        f"<b>Gamma–DCI Concordance:</b> {result.clinical_flags['discordance_class']} &nbsp;|&nbsp; "
        f"<b>Dose Diff:</b> Signed {result.dose_diff_stats['mean_signed_diff_pct']:+.2f}%, RMSE {result.dose_diff_stats['rmse_pct']:.2f}%"
        + shift_txt,
        body_s,
    ))
    story.append(Spacer(1, 5))

    story.append(RLImage(io.BytesIO(_render_report_figure_png(result)), width=7.3 * inch, height=4.4 * inch))
    story.append(Spacer(1, 5))

    if result.roi_metrics:
        story.append(Paragraph("Anatomy-Aware Per-Structure QA & DVH Summary (RTSTRUCT ROIs)", h2_s))
        roi_rows = [["Structure", "Type", "Vol (cc)", "GPR (%)", "γ95 / γ99.9", "DCI-PR (%)", "Ref D95 / Dmean (Gy)", "ΔD95 / ΔDmean (%)"]]
        for r in result.roi_metrics[:10]:
            d95_s = "—" if r["delta_d95_pct"] is None else f"{r['delta_d95_pct']:+.2f}%"
            dmn_s = "—" if r["delta_dmean_pct"] is None else f"{r['delta_dmean_pct']:+.2f}%"
            roi_rows.append([
                r["name"][:18], r["roi_type"], f"{r['volume_cc']:.1f}",
                f"{r['gpr_pct']}", f"{r['gamma_95']} / {r['gamma_999']}", f"{r['dci_pr_pct']}",
                f"{r['ref_d95_gy']:.2f} / {r['ref_dmean_gy']:.2f}", f"{d95_s} / {dmn_s}",
            ])
        t_roi = Table(roi_rows, colWidths=[1.15 * inch, 0.55 * inch, 0.62 * inch, 0.68 * inch, 1.00 * inch, 0.72 * inch, 1.32 * inch, 1.26 * inch])
        t_roi.setStyle(TableStyle([
            ("FONTNAME", (0, 0), (-1, 0), "Times-Bold"), ("FONTNAME", (0, 1), (-1, -1), "Times-Roman"),
            ("FONTSIZE", (0, 0), (-1, -1), 7.8),
            ("LINEABOVE", (0, 0), (-1, 0), 0.9, colors.black), ("LINEBELOW", (0, 0), (-1, 0), 0.6, colors.black),
            ("LINEBELOW", (0, -1), (-1, -1), 0.9, colors.black), ("ALIGN", (1, 0), (-1, -1), "CENTER"),
        ]))
        story.append(t_roi)

    if result.multi_gamma:
        story.append(Paragraph("Multi-Criterion Continuous Gamma Summary", h2_s))
        mg_rows = [["Criterion", "GPR (%)", "Mean γ", "γ95", "γ99.9", "γmax", "+Hot / −Cold Fail (%)"]]
        for r in result.multi_gamma:
            mg_rows.append([
                f"{r['dd_pct']:g}%/{r['dta_mm']:g} mm",
                f"{r['gamma_pass_rate']:.2f}", f"{r['mean_gamma']:.3f}",
                f"{r['gamma_95']:.3f}", f"{r['gamma_999']:.3f}", f"{r['max_gamma']:.3f}",
                f"+{r['pct_hot_fail']:.2f} / −{r['pct_cold_fail']:.2f}",
            ])
        t_mg = Table(mg_rows, colWidths=[1.15 * inch, 0.85 * inch, 0.85 * inch, 0.85 * inch, 0.85 * inch, 0.85 * inch, 1.90 * inch])
        t_mg.setStyle(TableStyle([
            ("FONTNAME", (0, 0), (-1, 0), "Times-Bold"), ("FONTNAME", (0, 1), (-1, -1), "Times-Roman"),
            ("FONTSIZE", (0, 0), (-1, -1), 8.0),
            ("LINEABOVE", (0, 0), (-1, 0), 0.9, colors.black), ("LINEBELOW", (0, 0), (-1, 0), 0.6, colors.black),
            ("LINEBELOW", (0, -1), (-1, -1), 0.9, colors.black), ("ALIGN", (1, 0), (-1, -1), "CENTER"),
        ]))
        story.append(t_mg)

    story.append(Spacer(1, 6))
    story.append(Paragraph(
        "<b>References & Governance Disclaimer:</b> Low et al. (Med. Phys. 1998); Wendling et al. (Med. Phys. 2007); "
        "AAPM TG-218 (Miften et al., Med. Phys. 2018); Kuperman & Altundal (Med. Phys. 2025;52:4804–4814). "
        "NON-CLINICAL DISCLAIMER: Open-source research and secondary-verification software; NOT FDA/CE cleared for clinical release.",
        disc_s,
    ))

    doc.build(story)
    pdf_bytes = buf.getvalue()
    if out_path is not None:
        Path(out_path).write_bytes(pdf_bytes)
    return pdf_bytes


def export_excel_workbook(result: QAResult, out_path: str | Path | None = None, author: str = "Thanh Tai Duong") -> bytes:
    """Export structured multi-sheet Excel workbook (.xlsx) with clean author metadata."""
    wb = openpyxl.Workbook()
    now = datetime.datetime.now(datetime.timezone.utc).replace(tzinfo=None)
    wb.properties.creator = author
    wb.properties.lastModifiedBy = author
    wb.properties.created = now
    wb.properties.modified = now
    wb.properties.title = f"DCI-QA Studio Results - {result.case_id}"
    wb.properties.description = ""

    hdr_font = Font(name="Times New Roman", size=11, bold=True)
    body_font = Font(name="Times New Roman", size=11)
    thin = Side(style="thin", color="000000")
    hdr_border = Border(top=thin, bottom=thin)

    def _style(ws):
        for cell in ws[1]:
            cell.font = hdr_font
            cell.border = hdr_border
            cell.alignment = Alignment(horizontal="center")
        for row in ws.iter_rows(min_row=2):
            for cell in row:
                cell.font = body_font
        for col in ws.columns:
            ws.column_dimensions[col[0].column_letter].width = min(max(len(str(c.value or "")) for c in col) + 4, 42)

    ws1 = wb.active
    ws1.title = "Summary"
    ws1.append(["Parameter", "Value"])
    g = result.primary_gamma.to_dict()
    d = result.primary_dci.to_dict()
    for k, v in [
        ("Case ID", result.case_id),
        ("Dimension", f"{result.analysis_ndim}D"),
        ("RTDOSE Format", result.rtdose_summary["source_format"]),
        ("Measurement Format", result.measurement_summary["source_format"]),
        ("Gamma Criterion", f"{g['dd_pct']}%/{g['dta_mm']} mm ({'Global' if g['global_norm'] else 'Local'})"),
        ("Gamma Pass Rate (%)", g["gamma_pass_rate"]),
        ("Gamma Hot / Cold Fail (%)", f"+{g['pct_hot_fail']} / -{g['pct_cold_fail']}"),
        ("Gamma 95 / 99.9 / Max", f"{g['gamma_95']} / {g['gamma_999']} / {g['max_gamma']}"),
        ("DCI Pass Rate (%)", d["dci_pass_rate"]),
        ("DCI Mean / P95 / Max", f"{d['mean_dci']} / {d['p95_dci']} / {d['max_dci']}"),
        ("TG-218 Advisory", result.clinical_flags["tg218_status"]),
        ("Concordance", result.clinical_flags["discordance_class"]),
    ]:
        ws1.append([k, v])
    if result.unshifted_comparison:
        uc = result.unshifted_comparison
        ws1.append(["Unshifted -> Shifted GPR (%)", f"{uc['unshifted_gpr_pct']} -> {uc['shifted_gpr_pct']} ({uc['delta_gpr_pp']:+.2f} pp)"])
    _style(ws1)

    ws2 = wb.create_sheet("Multi_Gamma")
    ws2.append(["dd_pct", "dta_mm", "gamma_pass_rate", "mean_gamma", "gamma_95", "gamma_999", "max_gamma", "pct_hot_fail", "pct_cold_fail", "elapsed_ms", "backend"])
    for r in result.multi_gamma:
        ws2.append([r[k] for k in ("dd_pct", "dta_mm", "gamma_pass_rate", "mean_gamma", "gamma_95", "gamma_999", "max_gamma", "pct_hot_fail", "pct_cold_fail", "elapsed_ms", "backend")])
    _style(ws2)

    ws3 = wb.create_sheet("Multi_DCI")
    ws3.append(["delta_d_pct", "formulation", "dci_pass_rate", "low_dose_pr", "mid_dose_pr", "high_dose_pr", "mean_dci", "p95_dci", "max_dci", "n_low_shell", "n_inf"])
    for r in result.multi_dci:
        ws3.append([r[k] for k in ("delta_d_pct", "formulation", "dci_pass_rate", "low_dose_pr", "mid_dose_pr", "high_dose_pr", "mean_dci", "p95_dci", "max_dci", "n_low_shell", "n_inf")])
    _style(ws3)

    ws4 = wb.create_sheet("DCI_Curve")
    ws4.append(["dose_level_pct", "dci_value", "ref_shell_count"])
    for lv, dv, sc in zip(d["levels_pct"], d["dci_values"], d["shell_counts"]):
        ws4.append([lv, dv, sc])
    _style(ws4)

    if result.roi_metrics:
        ws5 = wb.create_sheet("RTSTRUCT_ROIs")
        ws5.append(["name", "roi_type", "volume_cc", "gpr_pct", "gamma_95", "gamma_999", "dci_pr_pct", "dci_95", "ref_d95_gy", "eval_d95_gy", "delta_d95_pct", "ref_dmean_gy", "delta_dmean_pct"])
        for r in result.roi_metrics:
            ws5.append([r[k] for k in ("name", "roi_type", "volume_cc", "gpr_pct", "gamma_95", "gamma_999", "dci_pr_pct", "dci_95", "ref_d95_gy", "eval_d95_gy", "delta_d95_pct", "ref_dmean_gy", "delta_dmean_pct")])
        _style(ws5)

    buf = io.BytesIO()
    wb.save(buf)
    raw = buf.getvalue()
    if out_path is not None:
        Path(out_path).write_bytes(raw)
    return raw


def export_dci_curve_csv(result: QAResult) -> str:
    d = result.primary_dci.to_dict()
    lines = ["dose_level_pct,dci_value,ref_shell_count,low_shell_flag"]
    for lv, dv, sc in zip(d["levels_pct"], d["dci_values"], d["shell_counts"]):
        lines.append(f"{lv},{'' if dv is None else dv},{sc},{1 if sc < 5 else 0}")
    return "\n".join(lines) + "\n"


def export_summary_json(result: QAResult) -> str:
    payload = {
        "case_id": result.case_id,
        "analysis_ndim": result.analysis_ndim,
        "rtdose": result.rtdose_summary,
        "measurement": result.measurement_summary,
        "rtplan": result.rtplan_summary,
        "rtstruct": result.rtstruct_summary,
        "registration": result.registration_info,
        "primary_gamma": result.primary_gamma.to_dict(),
        "primary_dci": result.primary_dci.to_dict(),
        "multi_gamma": result.multi_gamma,
        "multi_dci": result.multi_dci,
        "roi_metrics": [{k: v for k, v in r.items() if not k.startswith("dvh_")} for r in result.roi_metrics],
        "unshifted_comparison": result.unshifted_comparison,
        "dose_diff_stats": result.dose_diff_stats,
        "clinical_flags": result.clinical_flags,
        "warnings": result.warnings,
    }
    return json.dumps(payload, indent=2)
