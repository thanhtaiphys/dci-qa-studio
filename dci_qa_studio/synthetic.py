"""Zero-PHI synthetic vendor presets (with 3D PTV/OAR ROIs) and multi-vendor sample file generators."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import gaussian_filter, shift as ndi_shift

from .models import BeamSummary, DoseData, RTPlanSummary


DEMO_PRESETS = [
    {
        "id": "iba_2d_passing",
        "title": "IBA MatriXX 2D — Clinical Passing VMAT",
        "dimension": "2D",
        "vendor": "IBA Dosimetry",
        "description": "Realistic 2D MatriXX Resolution (6.50 mm) vs. 1.0 mm TPS plane with 0.4% detector noise and subtle 0.4 mm setup jitter (Concordant Pass).",
    },
    {
        "id": "mapcheck_2d_focal",
        "title": "Sun Nuclear MapCHECK 2D — Focal +14% Hot Spot (Type B Discordance)",
        "dimension": "2D",
        "vendor": "Sun Nuclear Corporation",
        "description": "Pelvis IMRT plane with localized +14% hot spot: illustrates focal Gamma failure (elevated γ99.9) while global DCI area cancellation passes.",
    },
    {
        "id": "ptw_mcc_2d_drift",
        "title": "PTW OCTAVIUS 2D — Output +2.4% Drift & 1.8 mm Shift",
        "dimension": "2D",
        "vendor": "PTW-Freiburg",
        "description": "Thorax 2D array measurement with systematic +2.4% output offset and 1.8 mm lateral shift; test Auto-Align Shift & Before-vs-After Audit.",
    },
    {
        "id": "vmat_3d_dicom",
        "title": "3D VMAT DICOM + Dual-Arc RTPLAN + PTV/OAR ROIs (65³ @ 3.0 mm)",
        "dimension": "3D",
        "vendor": "DICOM RTDOSE / RTPLAN / RTSTRUCT",
        "description": "Full 3D VMAT SIB volume with PTV_60Gy, SIB_Boost_66Gy, OAR_SpinalCord & OAR_Parotid_L contours, correlated 0.8% RMS noise, and +15% focal hot spot.",
    },
]


def _make_2d_imrt_field(x_mm: np.ndarray, y_mm: np.ndarray, peak_gy: float = 2.0) -> np.ndarray:
    """Grid-resolution-invariant 2D IMRT fluence field sampled accurately at arbitrary detector coordinates."""
    gx = np.linspace(-150.0, 150.0, 301)
    gy = np.linspace(-150.0, 150.0, 301)
    xx, yy = np.meshgrid(gx, gy)
    lobe1 = np.exp(-(((xx + 18.0) / 36.0) ** 4 + ((yy - 5.0) / 48.0) ** 4))
    lobe2 = np.exp(-(((xx - 22.0) / 32.0) ** 4 + ((yy + 8.0) / 42.0) ** 4))
    bridge = np.exp(-((xx / 34.0) ** 4 + ((yy - 26.0) / 22.0) ** 4))
    notch = 1.0 - 0.52 * np.exp(-((xx / 15.0) ** 2 + ((yy + 18.0) / 16.0) ** 2))
    raw = np.maximum.reduce([lobe1, lobe2, 0.92 * bridge]) * notch
    smooth = gaussian_filter(raw, sigma=2.2)  # Always 2.2 mm physical penumbra!
    field_1mm = peak_gy * smooth / max(float(np.max(smooth)), 1e-12)
    interp = RegularGridInterpolator((gy, gx), field_1mm, bounds_error=False, fill_value=0.0)
    qx, qy = np.meshgrid(x_mm, y_mm)
    return interp(np.stack([qy, qx], axis=-1))


def _make_demo_rtplan(label: str, tech: str, n_beams: int = 2) -> RTPlanSummary:
    beams = []
    if tech == "VMAT":
        arcs = [(181.0, 179.0, 15.0, 312.4, 1.02), (179.0, 181.0, 345.0, 298.7, 0.98)]
        for i, (g0, g1, col, mu, bd) in enumerate(arcs[:n_beams], 1):
            beams.append(
                BeamSummary(
                    beam_number=i, beam_name=f"Arc {i} ({'CW' if i == 1 else 'CCW'})",
                    beam_type="DYNAMIC", radiation_type="PHOTON", energy_mv="6 MV",
                    technique="VMAT", gantry_start_deg=g0, gantry_stop_deg=g1,
                    collimator_deg=col, couch_deg=0.0, n_control_points=178,
                    meterset_mu=mu, beam_dose_gy=bd, isocenter_mm=(0.0, 0.0, 0.0), mlc_leaf_pairs=80,
                )
            )
    else:
        angles = [0.0, 52.0, 104.0, 156.0, 208.0, 260.0, 312.0][:n_beams]
        for i, ga in enumerate(angles, 1):
            beams.append(
                BeamSummary(
                    beam_number=i, beam_name=f"IMRT_G{int(ga)}",
                    beam_type="DYNAMIC", radiation_type="PHOTON", energy_mv="6 MV",
                    technique="IMRT", gantry_start_deg=ga, gantry_stop_deg=ga,
                    collimator_deg=0.0, couch_deg=0.0, n_control_points=42,
                    meterset_mu=115.0 + 7.5 * i, beam_dose_gy=round(2.0 / len(angles), 3),
                    isocenter_mm=(0.0, 0.0, 0.0), mlc_leaf_pairs=60,
                )
            )
    return RTPlanSummary(
        plan_label=label, plan_geometry="PATIENT", delivery_technique=tech,
        n_beams=len(beams), n_fractions=30, prescription_dose_gy=60.0,
        total_mu=round(sum(b.meterset_mu or 0.0 for b in beams), 2),
        primary_isocenter_mm=(0.0, 0.0, 0.0), machine_name="Synthetic_Linac_6MV",
        beams=beams, source_file=f"{label}_RTPLAN.dcm",
    )


def build_demo_bundle(preset_id: str) -> dict[str, Any]:
    """Generate deterministic zero-PHI synthetic demo bundle (rtdose, meas, rtplan, roi_masks, case_id)."""
    rng = np.random.default_rng(202604)

    if preset_id == "iba_2d_passing":
        x_tps = np.linspace(-130.0, 130.0, 261)
        y_tps = np.linspace(-130.0, 130.0, 261)
        d_tps = _make_2d_imrt_field(x_tps, y_tps, peak_gy=2.05)

        x_det = np.linspace(-123.5, 123.5, 39)
        y_det = np.linspace(-123.5, 123.5, 39)
        d_meas_clean = _make_2d_imrt_field(x_det - 0.35, y_det + 0.25, peak_gy=2.05)
        d_meas = np.maximum(d_meas_clean * 1.003 + rng.normal(0.0, 0.004 * 2.05, d_meas_clean.shape), 0.0)

        rtdose = DoseData(
            ndim=2, dose_gy=d_tps, x_mm=x_tps, y_mm=y_tps, spacing_mm=(1.0, 1.0),
            source_format="IBA myQA TPS Plane (Synthetic Demo)", vendor="TPS Reference",
            detector_model="1.0 mm Verification Plane", original_dose_unit="Gy",
            source_files=["demo_iba_tps_1mm.csv"],
        )
        meas = DoseData(
            ndim=2, dose_gy=d_meas, x_mm=x_det, y_mm=y_det, spacing_mm=(6.5, 6.5),
            source_format="IBA myQA Patients CSV (Synthetic Demo)", vendor="IBA Dosimetry",
            detector_model="IBA MatriXX Resolution (6.50 mm)", original_dose_unit="mGy",
            source_files=["demo_iba_matrixx_res.csv"],
        )
        return {"rtdose": rtdose, "measurement": meas, "rtplan": _make_demo_rtplan("DEMO_IBA_HN_VMAT", "VMAT", 2), "roi_masks": None, "case_id": "DEMO_IBA_2D_PASS"}

    if preset_id == "mapcheck_2d_focal":
        x_tps = np.linspace(-110.0, 110.0, 221)
        y_tps = np.linspace(-110.0, 110.0, 221)
        d_tps = _make_2d_imrt_field(x_tps, y_tps, peak_gy=2.20)

        x_det = np.linspace(-110.0, 110.0, 45)
        y_det = np.linspace(-110.0, 110.0, 45)
        d_meas = _make_2d_imrt_field(x_det, y_det, peak_gy=2.20)
        xx, yy = np.meshgrid(x_det, y_det)
        hotspot = 0.14 * 2.20 * np.exp(-(((xx + 20.0) ** 2 + (yy - 10.0) ** 2) / (2.0 * 7.5**2)))
        d_meas = np.maximum(d_meas + hotspot + rng.normal(0.0, 0.004 * 2.20, d_meas.shape), 0.0)

        rtdose = DoseData(
            ndim=2, dose_gy=d_tps, x_mm=x_tps, y_mm=y_tps, spacing_mm=(1.0, 1.0),
            source_format="DICOM RTDOSE 2D Plane (Synthetic Demo)", vendor="TPS Reference",
            detector_model="1.0 mm TPS Dose Plane", original_dose_unit="Gy",
            source_files=["demo_pelvis_rtdose_2d.dcm"],
        )
        meas = DoseData(
            ndim=2, dose_gy=d_meas, x_mm=x_det, y_mm=y_det, spacing_mm=(5.0, 5.0),
            source_format="Sun Nuclear MapCHECK (.txt Synthetic Demo)", vendor="Sun Nuclear Corporation",
            detector_model="Sun Nuclear MapCHECK 2 (5.0 mm interp.)", original_dose_unit="cGy",
            source_files=["demo_mapcheck2_focal.txt"],
        )
        return {"rtdose": rtdose, "measurement": meas, "rtplan": _make_demo_rtplan("DEMO_SNC_PELVIS_IMRT", "IMRT", 7), "roi_masks": None, "case_id": "DEMO_MAPCHECK_FOCAL"}

    if preset_id == "ptw_mcc_2d_drift":
        x_tps = np.linspace(-130.0, 130.0, 261)
        y_tps = np.linspace(-130.0, 130.0, 261)
        d_tps = _make_2d_imrt_field(x_tps, y_tps, peak_gy=2.00)

        x_det = np.linspace(-130.0, 130.0, 53)
        y_det = np.linspace(-130.0, 130.0, 53)
        d_meas_shifted = _make_2d_imrt_field(x_det - 1.8, y_det + 0.6, peak_gy=2.00) * 1.024
        d_meas = np.maximum(d_meas_shifted + rng.normal(0.0, 0.005 * 2.00, d_meas_shifted.shape), 0.0)

        rtdose = DoseData(
            ndim=2, dose_gy=d_tps, x_mm=x_tps, y_mm=y_tps, spacing_mm=(1.0, 1.0),
            source_format="DICOM RTDOSE 2D Plane (Synthetic Demo)", vendor="TPS Reference",
            detector_model="1.0 mm TPS Plane", original_dose_unit="Gy",
            source_files=["demo_thorax_rtdose.dcm"],
        )
        meas = DoseData(
            ndim=2, dose_gy=d_meas, x_mm=x_det, y_mm=y_det, spacing_mm=(5.0, 5.0),
            source_format="PTW VeriSoft MCC (Synthetic Demo)", vendor="PTW-Freiburg",
            detector_model="PTW OCTAVIUS Detector 1500 (5.0 mm)", original_dose_unit="Gy",
            source_files=["demo_ptw_octavius1500.mcc"],
        )
        return {"rtdose": rtdose, "measurement": meas, "rtplan": _make_demo_rtplan("DEMO_PTW_THORAX_VMAT", "VMAT", 2), "roi_masks": None, "case_id": "DEMO_PTW_2D_DRIFT"}

    # Full 3D VMAT Volumetric DICOM + Dual-Arc RTPLAN + Synthetic Anatomical ROIs (PTV/SIB/OARs!)
    n = 65
    coords = (np.arange(n, dtype=np.float64) - n // 2) * 3.0
    zz, yy, xx = np.meshgrid(coords, coords, coords, indexing="ij")
    r_ell = np.sqrt((xx / 44.0) ** 2 + (yy / 36.0) ** 2 + (zz / 48.0) ** 2)
    base_3d = 60.0 / (1.0 + np.exp((r_ell - 1.0) / 0.14))
    sib = 6.0 * np.exp(-(((xx - 8.0) ** 2 + (yy + 4.0) ** 2 + zz**2) / (2.0 * 16.0**2)))
    oar_notch = 1.0 - 0.35 * np.exp(-(((xx + 24.0) ** 2 + (yy - 16.0) ** 2 + (zz / 1.4) ** 2) / (2.0 * 14.0**2)))
    d_tps_3d = np.maximum((base_3d + sib) * oar_notch, 0.0)

    raw_n = gaussian_filter(rng.normal(0.0, 1.0, d_tps_3d.shape), sigma=2.0)
    act = d_tps_3d >= 0.10 * float(np.max(d_tps_3d))
    rms = float(np.sqrt(np.mean(raw_n[act] ** 2)))
    corr_noise = raw_n / max(rms, 1e-12) * (0.008 * float(np.max(d_tps_3d)))
    pk_idx = np.unravel_index(int(np.argmax(d_tps_3d)), d_tps_3d.shape)
    pk_z, pk_y, pk_x = coords[pk_idx[0]], coords[pk_idx[1]], coords[pk_idx[2]]
    hotspot_3d = 0.15 * float(np.max(d_tps_3d)) * np.exp(-(((xx - pk_x) ** 2 + (yy - pk_y) ** 2 + (zz - pk_z) ** 2) / (2.0 * 6.0**2)))
    d_meas_3d = np.maximum(ndi_shift(d_tps_3d, (0.0, 0.15, -0.20), order=1) + corr_noise + hotspot_3d, 0.0)

    roi_masks = {
        "PTV_60Gy": {"mask": r_ell <= 0.85, "roi_type": "PTV", "color_rgb": (220, 38, 38)},
        "SIB_Boost_66Gy": {"mask": (((xx - 8.0) / 18.0) ** 2 + ((yy + 4.0) / 18.0) ** 2 + (zz / 18.0) ** 2) <= 1.0, "roi_type": "GTV", "color_rgb": (234, 88, 12)},
        "OAR_SpinalCord": {"mask": ((((xx + 24.0) / 10.0) ** 2 + ((yy - 16.0) / 10.0) ** 2) <= 1.0) & (np.abs(zz) <= 44.0), "roi_type": "ORGAN", "color_rgb": (16, 185, 129)},
        "OAR_Parotid_L": {"mask": (((xx - 44.0) / 14.0) ** 2 + ((yy - 6.0) / 16.0) ** 2 + (zz / 22.0) ** 2) <= 1.0, "roi_type": "ORGAN", "color_rgb": (59, 130, 246)},
    }

    rtdose = DoseData(
        ndim=3, dose_gy=d_tps_3d, x_mm=coords, y_mm=coords, z_mm=coords,
        spacing_mm=(3.0, 3.0, 3.0), source_format="DICOM RTDOSE 3D (Synthetic Demo)",
        vendor="TPS Reference", detector_model="3D Volumetric DICOM Grid (3.0 mm)",
        original_dose_unit="Gy", plane_orientation="3D", isocenter_mm=(0.0, 0.0, 0.0),
        source_files=["demo_3d_vmat_rtdose.dcm"],
    )
    meas = DoseData(
        ndim=3, dose_gy=d_meas_3d, x_mm=coords, y_mm=coords, z_mm=coords,
        spacing_mm=(3.0, 3.0, 3.0), source_format="3D Reconstructed Phantom RTDOSE (Synthetic Demo)",
        vendor="PTW / Sun Nuclear 3D QA", detector_model="3D Reconstructed Phantom Grid (3.0 mm)",
        original_dose_unit="Gy", plane_orientation="3D", isocenter_mm=(0.0, 0.0, 0.0),
        source_files=["demo_3d_reconstructed_meas.dcm"],
    )
    return {"rtdose": rtdose, "measurement": meas, "rtplan": _make_demo_rtplan("DEMO_3D_VMAT_SIB", "VMAT", 2), "roi_masks": roi_masks, "case_id": "DEMO_3D_VMAT_VOLUMETRIC"}


def build_demo_dataset(preset_id: str) -> tuple[DoseData, DoseData, RTPlanSummary, str]:
    """Backward-compatible tuple accessor for demo presets."""
    b = build_demo_bundle(preset_id)
    return b["rtdose"], b["measurement"], b["rtplan"], b["case_id"]


def write_synthetic_vendor_files(out_dir: str | Path) -> dict[str, Path]:
    """Export parseable sample files in IBA CSV, IBA OPG, PTW MCC, Sun Nuclear MapCHECK, and ScandiDos Delta4."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}

    x_mm = np.linspace(-60.0, 60.0, 25)
    y_mm = np.linspace(-60.0, 60.0, 25)
    d_gy = _make_2d_imrt_field(x_mm, y_mm, peak_gy=2.0)
    d_gy = d_gy * (2.0 / max(float(np.max(d_gy)), 1e-12))

    iba_csv = out / "sample_iba_matrixx.csv"
    with open(iba_csv, "w", encoding="utf-8") as fh:
        fh.write("Name: Synthetic_Phantom_QA, Length unit: mm, Dose unit: mGy\n")
        fh.write("," + ",".join(f"{x:.1f}" for x in x_mm) + "\n")
        for j, y in enumerate(y_mm):
            fh.write(f"{y:.1f}," + ",".join(f"{d_gy[j, i]*1000.0:.3f}" for i in range(x_mm.size)) + "\n")
    paths["iba_csv"] = iba_csv

    iba_opg = out / "sample_iba_omnipro.opg"
    with open(iba_opg, "w", encoding="utf-8") as fh:
        fh.write("<opimrtascii>\n<asciiheader>\nFile Version: 3\nData Unit: cGy\nData Factor: 0.01\n")
        fh.write(f"No. of Columns: {x_mm.size}\nNo. of Rows: {y_mm.size}\n</asciiheader>\n<asciibody>\n")
        fh.write("X[cm]: " + " ".join(f"{x/10.0:.2f}" for x in x_mm) + "\nY[cm]\n")
        for j, y in enumerate(y_mm):
            fh.write(f"{y/10.0:.2f} " + " ".join(f"{int(round(d_gy[j, i]*10000.0))}" for i in range(x_mm.size)) + "\n")
        fh.write("</asciibody>\n</opimrtascii>\n")
    paths["iba_opg"] = iba_opg

    ptw_mcc = out / "sample_ptw_octavius.mcc"
    with open(ptw_mcc, "w", encoding="utf-8") as fh:
        fh.write("BEGIN_SCAN_DATA\n  VERSION=1.00\n  DETECTOR=OCTAVIUS_1500\n  DOSE_UNIT=Gy\n")
        for j, y in enumerate(y_mm):
            fh.write(f"  BEGIN_SCAN {j+1}\n    SCAN_CURVETYPE=CROSSPLANE_PROFILE\n    SCAN_OFFAXIS_INPLANE={y:.2f}\n    BEGIN_DATA\n")
            for i, x in enumerate(x_mm):
                fh.write(f"      {x:.2f}  {d_gy[j, i]:.5f}\n")
            fh.write("    END_DATA\n  END_SCAN\n")
        fh.write("END_SCAN_DATA\n")
    paths["ptw_mcc"] = ptw_mcc

    snc_txt = out / "sample_sunnuclear_mapcheck.txt"
    with open(snc_txt, "w", encoding="utf-8") as fh:
        fh.write("Sun Nuclear Corporation - SNC Patient Export\nDetector Type: MapCHECK 2\nDose Units: cGy\n\nDose Interpolated\n")
        fh.write("Ycm\\Xcm\t" + "\t".join(f"{x/10.0:.2f}" for x in x_mm) + "\n")
        for j, y in enumerate(y_mm):
            fh.write(f"{y/10.0:.2f}\t" + "\t".join(f"{d_gy[j, i]*100.0:.3f}" for i in range(x_mm.size)) + "\n")
    paths["sunnuclear_txt"] = snc_txt

    d4_txt = out / "sample_scandidos_delta4.txt"
    with open(d4_txt, "w", encoding="utf-8") as fh:
        fh.write("# ScandiDos Delta4+ Wing 1 Measured Dose Export\n# Units: cGy, mm\n")
        fh.write("Y\\X\t" + "\t".join(f"{x:.1f}" for x in x_mm) + "\n")
        for j, y in enumerate(y_mm):
            fh.write(f"{y:.1f}\t" + "\t".join(f"{d_gy[j, i]*100.0:.3f}" for i in range(x_mm.size)) + "\n")
    paths["delta4_txt"] = d4_txt

    return paths
