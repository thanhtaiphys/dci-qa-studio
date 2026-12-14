"""Universal DICOM RT parser (RTDOSE 2D/3D/multi-beam, RTPLAN, RTIMAGE EPID).

Follows strict pydicom privacy hygiene:
  - Never logs, prints, or returns PatientName, PatientID, PatientBirthDate,
    PatientSex, or InstitutionName.
  - Supports both standard Part-10 DICOM files and preamble-less TPS exports
    (safe force=False -> validated force=True fallback).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pydicom
from pydicom.dataset import FileMetaDataset
from pydicom.errors import InvalidDicomError
from pydicom.uid import ExplicitVRBigEndian, ExplicitVRLittleEndian, ImplicitVRLittleEndian

from ..models import BeamSummary, DoseData, RTPlanSummary

_RT_MODALITIES = {"RTDOSE", "RTPLAN", "RTIMAGE", "RTSTRUCT"}

_DOSE_UNIT_TO_GY = {
    "GY": 1.0,
    "CGY": 0.01,
    "MGY": 0.001,
    "RELATIVE": 1.0,
}


def is_dicom_file(path: Path) -> bool:
    """Fast content-sniffing check for Part-10 DICOM or preamble-less RT DICOM."""
    if not path.is_file() or path.stat().st_size < 132:
        return False
    try:
        with open(path, "rb") as fh:
            head = fh.read(132)
        if len(head) >= 132 and head[128:132] == b"DICM":
            return True
    except OSError:
        return False
    # Check extensionless or .dcm preamble-less RT DICOM files safely
    if path.suffix.lower() in (".dcm", ".ima", ""):
        try:
            ds = pydicom.dcmread(str(path), stop_before_pixels=True, force=True, specific_tags=["Modality", "SOPClassUID"])
            mod = str(getattr(ds, "Modality", "")).upper()
            sop = str(getattr(ds, "SOPClassUID", ""))
            return mod in _RT_MODALITIES or sop.startswith("1.2.840.10008.5.1.4.1.1.481.")
        except Exception:
            return False
    return False


def _ensure_transfer_syntax(ds):
    """Populate TransferSyntaxUID on preamble-less DICOM files so pydicom 3.x pixel decoding succeeds."""
    fm = getattr(ds, "file_meta", None)
    if fm is None:
        fm = FileMetaDataset()
        ds.file_meta = fm
    if "TransferSyntaxUID" not in fm or not fm.TransferSyntaxUID:
        orig_imp = getattr(ds, "original_implicit_vr", True)
        orig_le = getattr(ds, "original_little_endian", True)
        if orig_imp:
            fm.TransferSyntaxUID = ImplicitVRLittleEndian
        elif orig_le:
            fm.TransferSyntaxUID = ExplicitVRLittleEndian
        else:
            fm.TransferSyntaxUID = ExplicitVRBigEndian
    return ds


def _safe_dcmread(path: Path, stop_before_pixels: bool = False, specific_tags: list[str] | None = None):
    try:
        ds = pydicom.dcmread(str(path), stop_before_pixels=stop_before_pixels, specific_tags=specific_tags)
        return _ensure_transfer_syntax(ds)
    except InvalidDicomError:
        ds = pydicom.dcmread(str(path), stop_before_pixels=stop_before_pixels, force=True, specific_tags=specific_tags)
        mod = str(getattr(ds, "Modality", "")).upper()
        sop = str(getattr(ds, "SOPClassUID", ""))
        if mod not in _RT_MODALITIES and not sop.startswith("1.2.840.10008.5.1.4.1.1.481."):
            raise ValueError(f"{path.name} is not a recognized DICOM RT file.")
        return _ensure_transfer_syntax(ds)


def peek_dicom_modality(path: Path) -> str:
    ds = _safe_dcmread(path, stop_before_pixels=True, specific_tags=["Modality", "SOPClassUID"])
    mod = str(getattr(ds, "Modality", "")).upper()
    if mod:
        return mod
    sop = str(getattr(ds, "SOPClassUID", ""))
    if sop == "1.2.840.10008.5.1.4.1.1.481.2":
        return "RTDOSE"
    if sop == "1.2.840.10008.5.1.4.1.1.481.5":
        return "RTPLAN"
    if sop == "1.2.840.10008.5.1.4.1.1.481.1":
        return "RTIMAGE"
    return "UNKNOWN"


def load_dicom_rtdose(paths: Path | Sequence[Path]) -> DoseData:
    """Load a single DICOM RTDOSE (2D or 3D) or sum a multi-beam RTDOSE series."""
    file_list = [Path(paths)] if isinstance(paths, (str, Path)) else [Path(p) for p in paths]
    if not file_list:
        raise ValueError("No DICOM RTDOSE files supplied.")

    acc_dose: np.ndarray | None = None
    ref_x: np.ndarray | None = None
    ref_y: np.ndarray | None = None
    ref_z: np.ndarray | None = None
    ref_spacing: tuple[float, ...] = ()
    ndim = 3
    unit_orig = "GY"
    warnings: list[str] = []
    summation_types: list[str] = []
    meta_vendor = "DICOM RTDOSE"

    for fpath in file_list:
        ds = _safe_dcmread(fpath, stop_before_pixels=False)
        mod = str(getattr(ds, "Modality", "")).upper()
        if mod == "RTIMAGE":
            return load_dicom_rtimage(fpath)
        if mod != "RTDOSE":
            raise ValueError(f"Expected DICOM RTDOSE, got Modality={mod!r} in {fpath.name}")

        scaling = float(getattr(ds, "DoseGridScaling", 1.0))
        unit_raw = str(getattr(ds, "DoseUnits", "GY")).strip().upper()
        unit_factor = _DOSE_UNIT_TO_GY.get(unit_raw, 1.0)
        if unit_raw == "RELATIVE":
            warnings.append(f"{fpath.name} stores RELATIVE dose units (normalized without absolute Gy scaling).")

        arr = ds.pixel_array.astype(np.float64) * scaling * unit_factor
        ps = [float(v) for v in getattr(ds, "PixelSpacing", [1.0, 1.0])]
        dy, dx = ps[0], ps[1]
        ipp = [float(v) for v in getattr(ds, "ImagePositionPatient", [0.0, 0.0, 0.0])]
        iop = [float(v) for v in getattr(ds, "ImageOrientationPatient", [1.0, 0.0, 0.0, 0.0, 1.0, 0.0])]
        row_dir = np.array(iop[:3], dtype=np.float64)
        col_dir = np.array(iop[3:6], dtype=np.float64)
        slice_dir = np.cross(row_dir, col_dir)

        summation_types.append(str(getattr(ds, "DoseSummationType", "PLAN")))
        mfg = str(getattr(ds, "Manufacturer", "")).strip()
        if mfg:
            meta_vendor = mfg

        if arr.ndim == 2:
            ndim_i = 2
            ny, nx = arr.shape
            # Determine primary physical axis projections
            x_sign = 1.0 if row_dir[int(np.argmax(np.abs(row_dir)))] >= 0 else -1.0
            y_sign = 1.0 if col_dir[int(np.argmax(np.abs(col_dir)))] >= 0 else -1.0
            x_mm = ipp[0] + x_sign * np.arange(nx, dtype=np.float64) * dx
            y_mm = ipp[1] + y_sign * np.arange(ny, dtype=np.float64) * dy
            z_mm = None
            if x_mm.size > 1 and x_mm[0] > x_mm[-1]:
                x_mm = x_mm[::-1].copy()
                arr = arr[:, ::-1].copy()
            if y_mm.size > 1 and y_mm[0] > y_mm[-1]:
                y_mm = y_mm[::-1].copy()
                arr = arr[::-1, :].copy()
            sp_i: tuple[float, ...] = (dy, dx)
        elif arr.ndim == 3:
            ndim_i = 3
            nz, ny, nx = arr.shape
            gfov = getattr(ds, "GridFrameOffsetVector", None)
            if gfov is not None and len(gfov) == nz:
                offsets = np.array([float(v) for v in gfov], dtype=np.float64)
            else:
                st = float(getattr(ds, "SliceThickness", dy))
                offsets = np.arange(nz, dtype=np.float64) * st
            z_sign = 1.0 if slice_dir[int(np.argmax(np.abs(slice_dir)))] >= 0 else -1.0
            x_sign = 1.0 if row_dir[int(np.argmax(np.abs(row_dir)))] >= 0 else -1.0
            y_sign = 1.0 if col_dir[int(np.argmax(np.abs(col_dir)))] >= 0 else -1.0

            x_mm = ipp[0] + x_sign * np.arange(nx, dtype=np.float64) * dx
            y_mm = ipp[1] + y_sign * np.arange(ny, dtype=np.float64) * dy
            # Standard DICOM RTDOSE uses GridFrameOffsetVector along slice normal from IPP[2]
            z_mm = ipp[2] + (offsets if abs(slice_dir[2]) < 1e-6 else z_sign * offsets)

            if x_mm.size > 1 and x_mm[0] > x_mm[-1]:
                x_mm = x_mm[::-1].copy()
                arr = arr[:, :, ::-1].copy()
            if y_mm.size > 1 and y_mm[0] > y_mm[-1]:
                y_mm = y_mm[::-1].copy()
                arr = arr[:, ::-1, :].copy()
            if z_mm.size > 1 and z_mm[0] > z_mm[-1]:
                z_mm = z_mm[::-1].copy()
                arr = arr[::-1, :, :].copy()

            dz = float(np.median(np.diff(z_mm))) if z_mm.size > 1 else float(getattr(ds, "SliceThickness", dy))
            sp_i = (abs(dz), abs(dy), abs(dx))
        else:
            raise ValueError(f"Unsupported RTDOSE pixel array ndim={arr.ndim} in {fpath.name}")

        if acc_dose is None:
            acc_dose = arr
            ref_x, ref_y, ref_z = x_mm, y_mm, z_mm
            ref_spacing = sp_i
            ndim = ndim_i
            unit_orig = unit_raw
        else:
            if arr.shape != acc_dose.shape:
                raise ValueError(
                    f"Cannot sum multi-beam RTDOSE files with mismatched shapes: {acc_dose.shape} vs {arr.shape} ({fpath.name})"
                )
            if not (np.allclose(x_mm, ref_x, atol=1e-2) and np.allclose(y_mm, ref_y, atol=1e-2)):
                raise ValueError(f"Cannot sum multi-beam RTDOSE with mismatched spatial grids ({fpath.name}).")
            acc_dose = acc_dose + arr

    assert acc_dose is not None and ref_x is not None and ref_y is not None
    if len(file_list) > 1:
        warnings.append(f"Summed {len(file_list)} DICOM RTDOSE files ({', '.join(set(summation_types))}) on matched grid.")

    return DoseData(
        ndim=ndim,
        dose_gy=acc_dose,
        x_mm=ref_x,
        y_mm=ref_y,
        z_mm=ref_z,
        spacing_mm=ref_spacing,
        source_format="DICOM RTDOSE (3D)" if ndim == 3 else "DICOM RTDOSE (2D)",
        vendor=meta_vendor,
        detector_model="TPS / Volumetric DICOM Grid",
        original_dose_unit=unit_orig,
        plane_orientation="3D" if ndim == 3 else "2D",
        source_files=[p.name for p in file_list],
        warnings=warnings,
        metadata={
            "n_summed_files": len(file_list),
            "dose_summation_types": sorted(set(summation_types)),
        },
    )


def load_dicom_rtimage(path: Path) -> DoseData:
    """Load a DICOM RTIMAGE (EPID Portal Dosimetry 2D dose plane) projected to isocenter plane."""
    ds = _safe_dcmread(path, stop_before_pixels=False)
    arr = ds.pixel_array.astype(np.float64)
    slope = float(getattr(ds, "RescaleSlope", getattr(ds, "DoseGridScaling", 1.0)))
    intercept = float(getattr(ds, "RescaleIntercept", 0.0))
    arr = arr * slope + intercept

    # Scale pixel spacing from detector plane (SID) to isocenter plane (SAD) when tags are present
    ips = [float(v) for v in getattr(ds, "ImagePlanePixelSpacing", getattr(ds, "PixelSpacing", [1.0, 1.0]))]
    dy_det, dx_det = ips[0], ips[1]
    sid = float(getattr(ds, "RTImageSID", 0.0) or 0.0)
    sad = float(getattr(ds, "RadiationMachineSAD", 1000.0) or 1000.0)
    mag = (sad / sid) if (sid > 100.0 and sad > 100.0) else 1.0
    dy = dy_det * mag
    dx = dx_det * mag

    ny, nx = arr.shape[:2]
    if arr.ndim == 3:
        arr = arr[0]
    pos = getattr(ds, "RTImagePosition", None)
    if pos is not None and len(pos) >= 2:
        x0 = float(pos[0]) * mag
        y0 = float(pos[1]) * mag
        x_mm = x0 + np.arange(nx, dtype=np.float64) * dx
        y_mm = y0 - np.arange(ny, dtype=np.float64) * dy
    else:
        x_mm = (np.arange(nx, dtype=np.float64) - 0.5 * (nx - 1)) * dx
        y_mm = (np.arange(ny, dtype=np.float64) - 0.5 * (ny - 1)) * dy

    if x_mm.size > 1 and x_mm[0] > x_mm[-1]:
        x_mm = x_mm[::-1].copy()
        arr = arr[:, ::-1].copy()
    if y_mm.size > 1 and y_mm[0] > y_mm[-1]:
        y_mm = y_mm[::-1].copy()
        arr = arr[::-1, :].copy()

    warnings: list[str] = []
    if sid > 100.0:
        warnings.append(f"EPID RTIMAGE scaled from SID={sid:.0f} mm to SAD={sad:.0f} mm (mag={mag:.4f}).")

    return DoseData(
        ndim=2,
        dose_gy=arr,
        x_mm=x_mm,
        y_mm=y_mm,
        spacing_mm=(dy, dx),
        source_format="DICOM RTIMAGE (EPID Portal Dosimetry)",
        vendor=str(getattr(ds, "Manufacturer", "DICOM EPID")),
        detector_model=str(getattr(ds, "ManufacturerModelName", "EPID Portal Imager")),
        original_dose_unit="CU/Gy",
        plane_orientation="2D (EPID Isocenter Plane)",
        source_files=[path.name],
        warnings=warnings,
        metadata={"sid_mm": sid, "sad_mm": sad, "magnification": round(mag, 5)},
    )


def load_dicom_rtplan(path: Path) -> RTPlanSummary:
    """Parse de-identified technical metadata from a DICOM RTPLAN file."""
    ds = _safe_dcmread(
        path,
        stop_before_pixels=True,
        specific_tags=[
            "Modality", "SOPClassUID", "RTPlanLabel", "RTPlanGeometry",
            "BeamSequence", "FractionGroupSequence", "DoseReferenceSequence",
        ],
    )
    mod = str(getattr(ds, "Modality", "")).upper()
    if mod != "RTPLAN":
        raise ValueError(f"Expected DICOM RTPLAN, got Modality={mod!r} in {path.name}")

    # Fraction group -> beam MU & beam doses
    mu_map: dict[int, float] = {}
    bdose_map: dict[int, float] = {}
    n_fractions: int | None = None
    rx_dose: float | None = None
    fseq = getattr(ds, "FractionGroupSequence", [])
    if fseq:
        fg0 = fseq[0]
        if hasattr(fg0, "NumberOfFractionsPlanned"):
            n_fractions = int(fg0.NumberOfFractionsPlanned)
        for rb in getattr(fg0, "ReferencedBeamSequence", []):
            bn = int(getattr(rb, "ReferencedBeamNumber", -1))
            if hasattr(rb, "BeamMeterset"):
                mu_map[bn] = float(rb.BeamMeterset)
            if hasattr(rb, "BeamDose"):
                bdose_map[bn] = float(rb.BeamDose)

    # Prescription dose from DoseReferenceSequence if present
    for dr in getattr(ds, "DoseReferenceSequence", []):
        if hasattr(dr, "TargetPrescriptionDose"):
            rx_dose = float(dr.TargetPrescriptionDose)
            break
    if rx_dose is None and bdose_map and n_fractions:
        rx_dose = float(sum(bdose_map.values())) * n_fractions

    beams: list[BeamSummary] = []
    primary_iso: tuple[float, float, float] | None = None
    machine_name = "Unspecified"
    techniques_seen: set[str] = set()

    for b in getattr(ds, "BeamSequence", []):
        td = str(getattr(b, "TreatmentDeliveryType", "TREATMENT")).upper()
        if td == "SETUP":
            continue
        bnum = int(getattr(b, "BeamNumber", len(beams) + 1))
        bname = str(getattr(b, "BeamName", f"Beam {bnum}"))
        btype = str(getattr(b, "BeamType", "STATIC")).upper()
        rad = str(getattr(b, "RadiationType", "PHOTON")).upper()
        if machine_name == "Unspecified" and hasattr(b, "TreatmentMachineName"):
            machine_name = str(b.TreatmentMachineName)

        cps = getattr(b, "ControlPointSequence", [])
        n_cps = len(cps)
        en = f"{float(cps[0].NominalBeamEnergy):g} MV" if (cps and hasattr(cps[0], "NominalBeamEnergy")) else "N/A"
        g_angles = [float(cp.GantryAngle) for cp in cps if hasattr(cp, "GantryAngle")]
        g_start = g_angles[0] if g_angles else None
        g_stop = g_angles[-1] if g_angles else None
        col = float(cps[0].BeamLimitingDeviceAngle) if (cps and hasattr(cps[0], "BeamLimitingDeviceAngle")) else None
        couch = float(cps[0].PatientSupportAngle) if (cps and hasattr(cps[0], "PatientSupportAngle")) else None

        iso = None
        if cps and hasattr(cps[0], "IsocenterPosition"):
            vals = [float(v) for v in cps[0].IsocenterPosition]
            if len(vals) == 3:
                iso = (vals[0], vals[1], vals[2])
                if primary_iso is None:
                    primary_iso = iso

        # Detect MLC leaf pair count
        mlc_pairs = None
        for bld in getattr(b, "BeamLimitingDeviceSequence", []):
            bld_type = str(getattr(bld, "RTBeamLimitingDeviceType", "")).upper()
            if "MLC" in bld_type and hasattr(bld, "NumberOfLeafJawPairs"):
                mlc_pairs = int(bld.NumberOfLeafJawPairs)
                break

        # Technique inference
        g_span = len({round(a, 1) for a in g_angles}) if g_angles else 0
        if btype == "DYNAMIC" and g_span > 2:
            tech = "VMAT"
        elif btype == "DYNAMIC" or n_cps > 4:
            tech = "IMRT"
        else:
            tech = "3DCRT"
        techniques_seen.add(tech)

        beams.append(
            BeamSummary(
                beam_number=bnum,
                beam_name=bname,
                beam_type=btype,
                radiation_type=rad,
                energy_mv=en,
                technique=tech,
                gantry_start_deg=g_start,
                gantry_stop_deg=g_stop,
                collimator_deg=col,
                couch_deg=couch,
                n_control_points=n_cps,
                meterset_mu=mu_map.get(bnum),
                beam_dose_gy=bdose_map.get(bnum),
                isocenter_mm=iso,
                mlc_leaf_pairs=mlc_pairs,
            )
        )

    total_mu = float(sum(b.meterset_mu for b in beams if b.meterset_mu is not None)) if any(b.meterset_mu is not None for b in beams) else None
    overall_tech = " / ".join(sorted(techniques_seen)) if techniques_seen else "Unknown"

    return RTPlanSummary(
        plan_label=str(getattr(ds, "RTPlanLabel", "Unnamed_Plan")),
        plan_geometry=str(getattr(ds, "RTPlanGeometry", "PATIENT")),
        delivery_technique=overall_tech,
        n_beams=len(beams),
        n_fractions=n_fractions,
        prescription_dose_gy=rx_dose,
        total_mu=total_mu,
        primary_isocenter_mm=primary_iso,
        machine_name=machine_name,
        beams=beams,
        source_file=path.name,
    )
