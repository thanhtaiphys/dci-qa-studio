"""Comprehensive automated test suite for DCI-QA Studio (parsers, engines, API, exports, real data)."""

from __future__ import annotations

import base64
import io
import json
import os
import zipfile
from pathlib import Path

import numpy as np
import openpyxl
import pydicom
import pytest
from fastapi.testclient import TestClient
from pydicom.dataset import Dataset, FileDataset, FileMetaDataset
from pydicom.sequence import Sequence
from pydicom.uid import ExplicitVRLittleEndian, generate_uid
from pypdf import PdfReader

from dci_qa_studio import (
    HAS_NUMBA,
    AnalysisConfig,
    compute_dci,
    compute_gamma_2d,
    compute_gamma_3d,
    load_dose_files,
    load_rtplan,
    load_rtstruct,
    run_qa_analysis,
)
from dci_qa_studio.reporting import export_excel_workbook, export_pdf_report
from dci_qa_studio.server import app
from dci_qa_studio.synthetic import DEMO_PRESETS, build_demo_bundle, build_demo_dataset, write_synthetic_vendor_files


# ---------------------------------------------------------------------------
# Helpers to create valid synthetic DICOM RTDOSE / RTPLAN / RTIMAGE files
# ---------------------------------------------------------------------------

def _write_synthetic_rtdose(path: Path, dose_gy: np.ndarray, spacing_mm=(3.0, 3.0, 3.0), beam_type="PLAN"):
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.481.2"
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds = FileDataset(str(path), {}, file_meta=meta, preamble=b"\0" * 128)
    ds.Modality = "RTDOSE"
    ds.SOPClassUID = meta.MediaStorageSOPClassUID
    ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
    ds.DoseUnits = "GY"
    ds.DoseType = "PHYSICAL"
    ds.DoseSummationType = beam_type
    max_d = max(float(np.max(dose_gy)), 1e-6)
    scale = max_d / 60000.0
    ds.DoseGridScaling = scale
    ds.BitsAllocated = 16
    ds.BitsStored = 16
    ds.HighBit = 15
    ds.PixelRepresentation = 0
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    if dose_gy.ndim == 3:
        nz, ny, nx = dose_gy.shape
        ds.NumberOfFrames = nz
        ds.Rows = ny
        ds.Columns = nx
        ds.PixelSpacing = [spacing_mm[1], spacing_mm[2]]
        ds.ImagePositionPatient = [-0.5 * (nx - 1) * spacing_mm[2], -0.5 * (ny - 1) * spacing_mm[1], -0.5 * (nz - 1) * spacing_mm[0]]
        ds.GridFrameOffsetVector = [float(i * spacing_mm[0]) for i in range(nz)]
    else:
        ny, nx = dose_gy.shape
        ds.Rows = ny
        ds.Columns = nx
        ds.PixelSpacing = [spacing_mm[0], spacing_mm[1]]
        ds.ImagePositionPatient = [-0.5 * (nx - 1) * spacing_mm[1], -0.5 * (ny - 1) * spacing_mm[0], 0.0]
    ds.ImageOrientationPatient = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
    pix = np.rint(dose_gy / scale).astype(np.uint16)
    ds.PixelData = pix.tobytes()
    pydicom.dcmwrite(str(path), ds, enforce_file_format=True)


def _write_synthetic_rtplan(path: Path):
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.481.5"
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds = FileDataset(str(path), {}, file_meta=meta, preamble=b"\0" * 128)
    ds.Modality = "RTPLAN"
    ds.SOPClassUID = meta.MediaStorageSOPClassUID
    ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
    ds.RTPlanLabel = "SYNTH_VMAT_QA"
    ds.RTPlanGeometry = "PATIENT"

    b1 = Dataset()
    b1.BeamNumber = 1
    b1.BeamName = "VMAT_Arc1"
    b1.BeamType = "DYNAMIC"
    b1.RadiationType = "PHOTON"
    b1.TreatmentDeliveryType = "TREATMENT"
    b1.TreatmentMachineName = "UnitTest_Linac"
    bld = Dataset()
    bld.RTBeamLimitingDeviceType = "MLCX"
    bld.NumberOfLeafJawPairs = 80
    b1.BeamLimitingDeviceSequence = Sequence([bld])
    cps = []
    for ga in (180.0, 90.0, 0.0, 270.0):
        cp = Dataset()
        cp.NominalBeamEnergy = 6.0
        cp.GantryAngle = ga
        cp.BeamLimitingDeviceAngle = 15.0
        cp.PatientSupportAngle = 0.0
        cp.IsocenterPosition = [0.0, 0.0, 0.0]
        cps.append(cp)
    b1.ControlPointSequence = Sequence(cps)
    ds.BeamSequence = Sequence([b1])

    fg = Dataset()
    fg.NumberOfFractionsPlanned = 30
    rb = Dataset()
    rb.ReferencedBeamNumber = 1
    rb.BeamMeterset = 315.4
    rb.BeamDose = 2.0
    fg.ReferencedBeamSequence = Sequence([rb])
    ds.FractionGroupSequence = Sequence([fg])
    pydicom.dcmwrite(str(path), ds, enforce_file_format=True)


def _write_synthetic_rtimage(path: Path, arr: np.ndarray):
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.481.1"
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds = FileDataset(str(path), {}, file_meta=meta, preamble=b"\0" * 128)
    ds.Modality = "RTIMAGE"
    ds.SOPClassUID = meta.MediaStorageSOPClassUID
    ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
    ds.Rows, ds.Columns = arr.shape
    ds.BitsAllocated = 16
    ds.BitsStored = 16
    ds.HighBit = 15
    ds.PixelRepresentation = 0
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.ImagePlanePixelSpacing = [1.5, 1.5]
    ds.RTImageSID = 1500.0
    ds.RadiationMachineSAD = 1000.0
    ds.RescaleSlope = 0.001
    ds.RescaleIntercept = 0.0
    ds.PixelData = np.rint(arr / 0.001).astype(np.uint16).tobytes()
    pydicom.dcmwrite(str(path), ds, enforce_file_format=True)


# ---------------------------------------------------------------------------
# 1. Multi-Vendor Parser Tests (IBA, PTW, Sun Nuclear, DICOM, Generic)
# ---------------------------------------------------------------------------

def test_01_iba_csv_and_opg_parsers(tmp_path):
    files = write_synthetic_vendor_files(tmp_path)
    d_csv = load_dose_files(files["iba_csv"])
    d_opg = load_dose_files(files["iba_opg"])
    assert d_csv.vendor == "IBA Dosimetry"
    assert d_opg.vendor == "IBA Dosimetry"
    assert d_csv.shape == (25, 25)
    assert np.allclose(d_csv.dose_gy, d_opg.dose_gy, atol=2e-3)
    assert np.allclose(d_csv.x_mm, d_opg.x_mm, atol=1e-3)


def test_02_ptw_mcc_and_xcc_parsers(tmp_path):
    files = write_synthetic_vendor_files(tmp_path)
    d_mcc = load_dose_files(files["ptw_mcc"])
    assert d_mcc.vendor == "PTW-Freiburg"
    assert d_mcc.shape == (25, 25)
    assert abs(d_mcc.max_dose_gy - 2.0) < 1e-3

    # Build a synthetic PTW XCC XML with 1,405 chambers & 2 rotating angles to test 4D safeguard
    vals = np.linspace(0.0, 1.0, 1405, dtype="<f4")
    b64 = base64.b64encode(vals.tobytes()).decode("ascii")
    xcc = tmp_path / "synth_octavius4d.xcc"
    xcc.write_text(
        f'<?xml version="1.0"?><PTW><Content><MeasUnit>PTW_MEASUNIT_GY</MeasUnit>'
        f'<MatrixNumberOfMeasGT>27</MatrixNumberOfMeasGT><MatrixNumberOfMeasLR>27</MatrixNumberOfMeasLR>'
        f'<MatrixResolutionGT>5</MatrixResolutionGT><MatrixResolutionLR>5</MatrixResolutionLR>'
        f'<MatrixGunCoordinate>130</MatrixGunCoordinate><MatrixLeftCoordinate>-130</MatrixLeftCoordinate>'
        f'<MeasData><Measurement><Angle>10.0</Angle><Data>{b64}</Data></Measurement>'
        f'<Measurement><Angle>170.0</Angle><Data>{b64}</Data></Measurement></MeasData></Content></PTW>',
        encoding="utf-8",
    )
    d_xcc = load_dose_files(xcc)
    assert d_xcc.vendor == "PTW-Freiburg"
    assert d_xcc.shape == (53, 53)
    assert any("4D rotational" in w for w in d_xcc.warnings)


def test_03_sunnuclear_mapcheck_and_arccheck_parsers(tmp_path):
    files = write_synthetic_vendor_files(tmp_path)
    d_mc = load_dose_files(files["sunnuclear_txt"])
    assert d_mc.vendor == "Sun Nuclear Corporation"
    assert d_mc.shape == (25, 25)
    assert abs(d_mc.max_dose_gy - 2.0) < 1e-3

    acm = tmp_path / "sample_arccheck.acm"
    acm.write_text(files["sunnuclear_txt"].read_text(encoding="utf-8").replace("MapCHECK 2", "ArcCHECK"), encoding="utf-8")
    d_ac = load_dose_files(acm)
    assert "ArcCHECK" in d_ac.source_format
    assert any("cylindrical" in w.lower() for w in d_ac.warnings)


def test_04_dicom_rtdose_multibeam_rtplan_rtimage_and_zip(tmp_path):
    arr3 = np.zeros((15, 17, 17), dtype=np.float64)
    zz, yy, xx = np.meshgrid(np.linspace(-21, 21, 15), np.linspace(-24, 24, 17), np.linspace(-24, 24, 17), indexing="ij")
    arr3 = 1.5 * np.exp(-(xx**2 + yy**2 + zz**2) / (2.0 * 12.0**2))

    b1 = tmp_path / "beam1.dcm"
    b2 = tmp_path / "beam2.dcm"
    rp = tmp_path / "plan.dcm"
    ep = tmp_path / "epid.dcm"
    _write_synthetic_rtdose(b1, arr3, beam_type="BEAM")
    _write_synthetic_rtdose(b2, 0.5 * arr3, beam_type="BEAM")
    _write_synthetic_rtplan(rp)
    _write_synthetic_rtimage(ep, arr3[7])

    summed = load_dose_files([b1, b2])
    assert summed.ndim == 3
    assert abs(summed.max_dose_gy - 1.5 * float(np.max(arr3))) < 1e-3

    plan = load_rtplan(rp)
    assert plan.delivery_technique == "VMAT"
    assert plan.n_beams == 1
    assert plan.beams[0].mlc_leaf_pairs == 80
    assert plan.primary_isocenter_mm == (0.0, 0.0, 0.0)

    epid = load_dose_files(ep)
    assert epid.ndim == 2
    assert "EPID" in epid.source_format
    assert np.allclose(epid.spacing_mm, (1.0, 1.0), atol=1e-4)  # 1.5 * (1000/1500) = 1.0 mm

    # Test ZIP bundle containing both RTPLAN and multi-beam RTDOSE
    zb = tmp_path / "bundle.zip"
    with zipfile.ZipFile(zb, "w") as zf:
        zf.write(b1, "beam1.dcm")
        zf.write(b2, "beam2.dcm")
        zf.write(rp, "plan.dcm")
    z_dose = load_dose_files(zb)
    z_plan = load_rtplan(zb)
    assert z_dose.ndim == 3 and abs(z_dose.max_dose_gy - summed.max_dose_gy) < 1e-4
    assert z_plan.plan_label == "SYNTH_VMAT_QA"


# ---------------------------------------------------------------------------
# 2. Numerical Engine & 3D->2D Slicing Verification
# ---------------------------------------------------------------------------

def test_05_identical_distribution_zero_error_2d_and_3d():
    rtd, _, rp, _ = build_demo_dataset("vmat_3d_dicom")
    res = run_qa_analysis(rtd, rtd, rtplan=rp, config=AnalysisConfig(run_multi_criteria=False))
    assert res.primary_gamma.gamma_pass_rate == 100.0
    assert res.primary_gamma.max_gamma == 0.0
    assert res.primary_dci.dci_pass_rate == 100.0
    assert res.primary_dci.max_dci == 0.0


@pytest.mark.skipif(not HAS_NUMBA, reason="Numba required")
def test_06_3d_gamma_onthefly_matches_naive_and_linear_dci_matches_sorted():
    rtd, meas, _, _ = build_demo_dataset("vmat_3d_dicom")
    sub_r = rtd.dose_gy[20:42, 20:42, 20:42]
    sub_m = meas.dose_gy[20:42, 20:42, 20:42]
    g_otf = compute_gamma_3d(sub_m, sub_r, (3.0, 3.0, 3.0), interp_factor=3, backend="numba_onthefly")
    g_1t = compute_gamma_3d(sub_m, sub_r, (3.0, 3.0, 3.0), interp_factor=3, backend="numba_onthefly_1t")
    g_ref = compute_gamma_3d(sub_m, sub_r, (3.0, 3.0, 3.0), interp_factor=3, backend="numpy_upsampled")
    mask = ~np.isnan(g_ref.gamma_map)
    assert float(np.max(np.abs(g_otf.gamma_map[mask] - g_ref.gamma_map[mask]))) <= 1e-13
    assert float(np.max(np.abs(g_1t.gamma_map[mask] - g_ref.gamma_map[mask]))) <= 1e-13

    d_lin = compute_dci(sub_m, sub_r, delta_d_pct=2.0, d_high_pct=99.0, method="numba_linear")
    d_srt = compute_dci(sub_m, sub_r, delta_d_pct=2.0, d_high_pct=99.0, method="sorted")
    assert np.allclose(d_lin.dci_values, d_srt.dci_values, equal_nan=True, atol=1e-12)


def test_07_3d_rtdose_paired_with_2d_detector_and_auto_align():
    rtd3, _, rp3, _ = build_demo_dataset("vmat_3d_dicom")
    _, meas2, _, _ = build_demo_dataset("ptw_mcc_2d_drift")
    res_slice = run_qa_analysis(rtd3, meas2, rtplan=rp3, config=AnalysisConfig(slice_plane="coronal", dose_norm_mode="global_max", run_multi_criteria=False))
    assert res_slice.analysis_ndim == 2
    assert "Coronal" in res_slice.registration_info["mode"]

    # Auto-align improves GPR on shifted PTW 2D drift preset
    rtd2, meas2, rp2, _ = build_demo_dataset("ptw_mcc_2d_drift")
    r_raw = run_qa_analysis(rtd2, meas2, rtplan=rp2, config=AnalysisConfig(auto_align_shift=False, run_multi_criteria=False))
    r_aln = run_qa_analysis(rtd2, meas2, rtplan=rp2, config=AnalysisConfig(auto_align_shift=True, run_multi_criteria=False))
    assert r_aln.primary_gamma.gamma_pass_rate > r_raw.primary_gamma.gamma_pass_rate


# ---------------------------------------------------------------------------
# 3. FastAPI Endpoints & PDF / Excel Export Metadata Hygiene
# ---------------------------------------------------------------------------

def test_08_fastapi_demos_upload_slicing_and_exports(tmp_path):
    client = TestClient(app)

    h = client.get("/api/health")
    assert h.status_code == 200
    assert h.json()["offline_mode"] is True

    # Run all 4 demo presets + 3D slice navigation + PDF/XLSX/CSV/JSON exports
    for p in DEMO_PRESETS:
        r = client.post(f"/api/demo/{p['id']}", data={"config_json": "{}"})
        assert r.status_code == 200
        body = r.json()
        sid = body["session_id"]
        if p["dimension"] == "3D":
            for pl in ("axial", "coronal", "sagittal"):
                sr = client.get(f"/api/session/{sid}/slice", params={"plane": pl, "index": 32})
                assert sr.status_code == 200
                assert sr.json()["plane"] == pl

            # Export PDF & Excel and verify clean 'Thanh Tai Duong' metadata (zero reportlab/openpyxl branding!)
            pdf_r = client.get(f"/api/session/{sid}/export/pdf")
            assert pdf_r.status_code == 200 and pdf_r.content.startswith(b"%PDF")
            reader = PdfReader(io.BytesIO(pdf_r.content))
            assert reader.metadata.get("/Author") == "Thanh Tai Duong"

            xl_r = client.get(f"/api/session/{sid}/export/xlsx")
            assert xl_r.status_code == 200
            wb = openpyxl.load_workbook(io.BytesIO(xl_r.content))
            assert wb.properties.creator == "Thanh Tai Duong"
            assert wb.properties.lastModifiedBy == "Thanh Tai Duong"
            assert (wb.properties.description or "") == ""
            assert "Summary" in wb.sheetnames and "DCI_Curve" in wb.sheetnames

            csv_r = client.get(f"/api/session/{sid}/export/csv")
            assert csv_r.status_code == 200 and "dose_level_pct" in csv_r.text
            js_r = client.get(f"/api/session/{sid}/export/json")
            assert js_r.status_code == 200 and json.loads(js_r.text)["case_id"] == "DEMO_3D_VMAT_VOLUMETRIC"

    # Multipart upload test with synthetic IBA CSV + Sun Nuclear TXT
    files = write_synthetic_vendor_files(tmp_path)
    with open(files["iba_csv"], "rb") as f1, open(files["sunnuclear_txt"], "rb") as f2:
        up = client.post(
            "/api/analyze",
            files=[
                ("rtdose_files", ("tps_iba.csv", f1, "text/csv")),
                ("measurement_files", ("meas_snc.txt", f2, "text/plain")),
            ],
            data={"case_id": "UPLOAD_CROSS_VENDOR", "config_json": json.dumps({"dd_pct": 3.0, "dta_mm": 2.0})},
        )
    assert up.status_code == 200
    assert up.json()["primary_gamma"]["gamma_pass_rate"] == 100.0


# ---------------------------------------------------------------------------
# 4. Optional Local Clinical Benchmark Tests (Env-Var Gated, Skipped in CI)
# ---------------------------------------------------------------------------

def test_09_optional_local_clinical_vendor_files():
    """Optional read-only smoke test on local de-identified clinical exports (set DCI_QA_LOCAL_IBA_DIR / DCI_QA_LOCAL_DICOM_DIR)."""
    iba_root = os.environ.get("DCI_QA_LOCAL_IBA_DIR")
    if iba_root and Path(iba_root).is_dir():
        cals = sorted(Path(iba_root).rglob("cal.csv"))
        meass = sorted(Path(iba_root).rglob("meas.csv"))
        if cals and meass:
            rtd = load_dose_files(cals[0])
            ms = load_dose_files(meass[0])
            res = run_qa_analysis(rtd, ms, config=AnalysisConfig(dd_pct=3.0, dta_mm=2.0, dci_delta_d_pct=2.0), case_id="LOCAL_IBA_CASE1")
            assert res.analysis_ndim == 2
            assert 80.0 <= res.primary_gamma.gamma_pass_rate <= 100.0
            assert res.primary_dci.n_valid == 86

    dcm_root = os.environ.get("DCI_QA_LOCAL_DICOM_DIR")
    if dcm_root and Path(dcm_root).is_dir():
        xccs = sorted(Path(dcm_root).rglob("*.xcc"))
        if xccs:
            xcc_d = load_dose_files(xccs[0])
            assert xcc_d.vendor == "PTW-Freiburg"
            assert any("4D rotational" in w for w in xcc_d.warnings)


# ---------------------------------------------------------------------------
# 5. v2.0 Pro Capabilities: Delta4, RTSTRUCT ROIs, Signed Gamma, Orientation,
#    3D Auto-Align, Before-vs-After Audit, Batch Endpoint & IBA Parity
# ---------------------------------------------------------------------------

def _write_synthetic_rtstruct(path: Path, z_slices_mm: list[float], radius_mm: float = 24.0):
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.481.3"
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds = FileDataset(str(path), {}, file_meta=meta, preamble=b"\0" * 128)
    ds.Modality = "RTSTRUCT"
    ds.SOPClassUID = meta.MediaStorageSOPClassUID
    ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
    ds.StructureSetLabel = "SYNTH_PRO_ROIS"

    sroi = Dataset()
    sroi.ROINumber = 1
    sroi.ROIName = "PTV_Synth"
    ds.StructureSetROISequence = Sequence([sroi])

    obs = Dataset()
    obs.ReferencedROINumber = 1
    obs.RTROIInterpretedType = "PTV"
    ds.RTROIObservationsSequence = Sequence([obs])

    rc = Dataset()
    rc.ReferencedROINumber = 1
    rc.ROIDisplayColor = [220, 38, 38]
    theta = np.linspace(0.0, 2.0 * np.pi, 32, endpoint=False)
    cseq = []
    for z in z_slices_mm:
        c = Dataset()
        c.ContourGeometricType = "CLOSED_PLANAR"
        c.NumberOfContourPoints = len(theta)
        pts = []
        for t in theta:
            pts.extend([float(radius_mm * np.cos(t)), float(radius_mm * np.sin(t)), float(z)])
        c.ContourData = pts
        cseq.append(c)
    rc.ContourSequence = Sequence(cseq)
    ds.ROIContourSequence = Sequence([rc])
    pydicom.dcmwrite(str(path), ds, enforce_file_format=True)


def test_10_scandidos_delta4_and_dicom_rtstruct_roi_evaluation(tmp_path):
    files = write_synthetic_vendor_files(tmp_path)
    d4 = load_dose_files(files["delta4_txt"])
    assert "ScandiDos" in d4.vendor
    assert d4.shape == (25, 25)
    assert abs(d4.max_dose_gy - 2.0) < 1e-3

    # Build a synthetic DICOM RTSTRUCT aligned to the 3D VMAT demo volume
    b = build_demo_bundle("vmat_3d_dicom")
    rts_path = tmp_path / "synth_rtstruct.dcm"
    _write_synthetic_rtstruct(rts_path, z_slices_mm=[float(z) for z in range(-18, 21, 3)], radius_mm=28.0)
    rts = load_rtstruct(rts_path)
    assert rts.structure_set_label == "SYNTH_PRO_ROIS"
    assert len(rts.rois) == 1 and rts.rois[0].name == "PTV_Synth"

    res = run_qa_analysis(
        b["rtdose"], b["measurement"], rtplan=b["rtplan"], rtstruct=rts,
        config=AnalysisConfig(dd_pct=3.0, dta_mm=2.0, dci_delta_d_pct=2.0, run_multi_criteria=False),
        case_id="TEST_RTSTRUCT_3D",
    )
    assert res.rtstruct_summary is not None and res.rtstruct_summary["n_rois"] == 1
    assert len(res.roi_metrics) == 1
    rm = res.roi_metrics[0]
    assert rm["name"] == "PTV_Synth" and rm["n_voxels"] > 500
    assert 0.0 <= rm["gpr_pct"] <= 100.0
    assert rm["ref_d95_gy"] > 40.0 and rm["ref_dmean_gy"] > 50.0
    assert len(rm["dvh_dose_gy"]) == len(rm["dvh_ref_pct"]) > 10

    # Verify PDF & Excel export include RTSTRUCT_ROIs sheet + clean Thanh Tai Duong metadata
    pdf_p = tmp_path / "v2_pro_report.pdf"
    xl_p = tmp_path / "v2_pro_report.xlsx"
    export_pdf_report(res, pdf_p)
    export_excel_workbook(res, xl_p)
    reader = PdfReader(str(pdf_p))
    assert reader.metadata.get("/Author") == "Thanh Tai Duong"
    wb = openpyxl.load_workbook(str(xl_p))
    assert wb.properties.creator == "Thanh Tai Duong"
    assert wb.properties.lastModifiedBy == "Thanh Tai Duong"
    assert (wb.properties.description or "") == ""
    assert "RTSTRUCT_ROIs" in wb.sheetnames


def test_11_signed_gamma_hot_cold_orientation_3d_autoalign_and_batch_api():
    # 1. Signed gamma on focal hot spot detects hot fails (+gamma > 1) and returns multi-DCI curves & histogram
    b_hot = build_demo_bundle("mapcheck_2d_focal")
    r_hot = run_qa_analysis(
        b_hot["rtdose"], b_hot["measurement"], rtplan=b_hot["rtplan"],
        config=AnalysisConfig(dd_pct=2.0, dta_mm=2.0, reference_role="rtdose", run_multi_criteria=True),
        case_id="TEST_SIGNED_HOT",
    )
    assert r_hot.primary_gamma.gamma_signed_map is not None
    assert r_hot.primary_gamma.pct_hot_fail > 0.0
    assert float(np.nanmax(r_hot.primary_gamma.gamma_signed_map)) > 1.0
    assert len(r_hot.gamma_histogram["pct_counts"]) == 30
    assert {"1%", "1.5%", "2%", "3%"}.issubset(set(r_hot.multi_dci_curves.keys()))

    # 2. Orientation controls (FlipX + Rot90*4 roundtrip preserves exact 100% pass on identical field)
    b_pass = build_demo_bundle("iba_2d_passing")
    r_id = run_qa_analysis(
        b_pass["rtdose"], b_pass["rtdose"],
        config=AnalysisConfig(flip_x=False, rot90_k=0, run_multi_criteria=False),
    )
    r_rot = run_qa_analysis(
        b_pass["rtdose"], b_pass["rtdose"],
        config=AnalysisConfig(flip_x=True, flip_y=False, rot90_k=0, run_multi_criteria=False),
    )
    assert r_id.primary_gamma.gamma_pass_rate == 100.0
    assert r_rot.primary_gamma.gamma_pass_rate < 100.0  # Asymmetric field changes under flip_x!

    # 3. 2D Auto-Align Before-vs-After Transparency Audit (TG-218 safeguard)
    b_drift = build_demo_bundle("ptw_mcc_2d_drift")
    r_aln = run_qa_analysis(
        b_drift["rtdose"], b_drift["measurement"], rtplan=b_drift["rtplan"],
        config=AnalysisConfig(auto_align_shift=True, run_multi_criteria=False),
    )
    assert r_aln.unshifted_comparison is not None
    assert r_aln.unshifted_comparison["delta_gpr_pp"] > 1.0

    # 4. 3D Auto-Align Shift + Before-vs-After Audit
    b_3d = build_demo_bundle("vmat_3d_dicom")
    r_3d_aln = run_qa_analysis(
        b_3d["rtdose"], b_3d["measurement"], rtplan=b_3d["rtplan"], prebuilt_roi_masks=b_3d["roi_masks"],
        config=AnalysisConfig(auto_align_shift=True, gamma_interp_factor_3d=3, run_multi_criteria=False),
    )
    assert r_3d_aln.unshifted_comparison is not None
    assert len(r_3d_aln.roi_metrics) == 4
    assert r_3d_aln.primary_gamma.gamma_signed_map is not None

    # 5. FastAPI /api/batch-demo + signed slice payload
    client = TestClient(app)
    br = client.post("/api/batch-demo", data={"config_json": json.dumps({"dd_pct": 3.0, "dta_mm": 2.0})})
    assert br.status_code == 200
    rows = br.json()["cases"]
    assert len(rows) == 4
    sid_3d = next(r["session_id"] for r in rows if r["preset_id"] == "vmat_3d_dicom")
    sl = client.get(f"/api/session/{sid_3d}/slice", params={"plane": "axial", "index": 32})
    assert sl.status_code == 200 and "gamma_signed" in sl.json()


def test_12_optional_commercial_iba_myqa_parity_benchmark():
    """Verify v2.0 Pro 0.10 mm Numba 2D Gamma matches commercial IBA myQA reports when DCI_QA_LOCAL_IBA_DIR is set."""
    iba_root = os.environ.get("DCI_QA_LOCAL_IBA_DIR")
    if not iba_root:
        pytest.skip("Optional local clinical parity cohort not configured (set DCI_QA_LOCAL_IBA_DIR)")
    pt_root = Path(iba_root)
    xlsx = pt_root / "Summary data update.xlsx"
    if not xlsx.is_file():
        pytest.skip("Commercial reference workbook not found in DCI_QA_LOCAL_IBA_DIR")

    # Read strictly de-identified clinical myQA GPR columns (STT, 3%/3mm, 2%/2mm) — zero PHI
    wb = openpyxl.load_workbook(xlsx, data_only=True, read_only=True)
    clinical = {}
    try:
        sheet = wb["All patients"]
        for row in sheet.iter_rows(min_row=3, values_only=True):
            if row and len(row) >= 9 and row[1] is not None:
                stt = int(row[1])
                if 1 <= stt <= 10:
                    clinical[stt] = (float(row[5]), float(row[6]))
    finally:
        wb.close()

    myqa_33, calc_33, myqa_22, calc_22, times_ms = [], [], [], [], []
    for stt in range(1, 11):
        pdir = pt_root / f"Patient {stt}"
        cal = next(pdir.rglob("cal.csv"))
        meas = next(pdir.rglob("meas.csv"))
        rtd = load_dose_files(cal)
        ms = load_dose_files(meas)
        # Commercial IBA myQA setting: 5% low-dose threshold, Global normalization, 0.10 mm sub-pixel search
        res33 = run_qa_analysis(
            rtd, ms,
            config=AnalysisConfig(dd_pct=3.0, dta_mm=3.0, threshold_pct=5.0, gamma_search_step_2d_mm=0.10, run_multi_criteria=False),
            case_id=f"PT_{stt:03d}",
        )
        res22 = run_qa_analysis(
            rtd, ms,
            config=AnalysisConfig(dd_pct=2.0, dta_mm=2.0, threshold_pct=5.0, gamma_search_step_2d_mm=0.10, run_multi_criteria=False),
            case_id=f"PT_{stt:03d}",
        )
        myqa_33.append(clinical[stt][0])
        calc_33.append(res33.primary_gamma.gamma_pass_rate)
        myqa_22.append(clinical[stt][1])
        calc_22.append(res22.primary_gamma.gamma_pass_rate)
        times_ms.append(res33.primary_gamma.elapsed_ms)

    mae_33 = float(np.mean(np.abs(np.array(calc_33) - np.array(myqa_33))))
    mae_22 = float(np.mean(np.abs(np.array(calc_22) - np.array(myqa_22))))
    r_33 = float(np.corrcoef(calc_33, myqa_33)[0, 1])
    r_22 = float(np.corrcoef(calc_22, myqa_22)[0, 1])
    print(f"\n[Commercial IBA myQA Parity PT_001..PT_010] 3%/3mm: r={r_33:.5f}, MAE={mae_33:.3f}% | 2%/2mm: r={r_22:.5f}, MAE={mae_22:.3f}% | median 2D Gamma={np.median(times_ms):.1f} ms")
    assert r_33 > 0.995 and mae_33 < 0.50
    assert r_22 > 0.995 and mae_22 < 0.75
