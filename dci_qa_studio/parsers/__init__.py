"""Unified auto-detecting multi-vendor QA file dispatcher (DICOM, IBA, PTW, Sun Nuclear, Delta4, Generic)."""

from __future__ import annotations

import tempfile
import zipfile
from pathlib import Path
from typing import Any, Sequence

from ..models import DoseData, RTPlanSummary
from .delta4_io import is_delta4_text, load_delta4_file
from .dicom_io import is_dicom_file, load_dicom_rtimage, load_dicom_rtplan, load_dicom_rtdose, peek_dicom_modality
from .generic_io import load_generic_csv, load_numpy_dose
from .iba_io import is_iba_csv, is_iba_opg, load_iba_csv, load_iba_opg
from .ptw_io import is_ptw_mcc, is_ptw_xcc, load_ptw_mcc, load_ptw_xcc
from .rtstruct_io import RTStructData, load_dicom_rtstruct
from .sunnuclear_io import is_sunnuclear_text, load_sunnuclear_txt

SUPPORTED_FORMATS = [
    {"vendor": "DICOM RT", "formats": "RTDOSE (2D/3D, multi-beam auto-sum, preamble-less TPS), RTPLAN (beams/arcs/MU/MLC/iso), RTSTRUCT (PTV/OAR per-ROI Gamma, DCI & DVH), RTIMAGE (EPID)", "extensions": ".dcm, .ima, .zip"},
    {"vendor": "IBA Dosimetry", "formats": "myQA Patients CSV, OmniPro-I'mRT OPG, MatriXX Resolution/Evolution/FFF planar exports", "extensions": ".csv, .opg, .asc, .txt"},
    {"vendor": "PTW-Freiburg", "formats": "VeriSoft / OCTAVIUS 2D/4D MCC, Mephysto/OCTAVIUS XCC XML (1,405/729 chambers), VeriSoft CSV/TXT", "extensions": ".mcc, .xcc, .csv, .txt"},
    {"vendor": "Sun Nuclear (SNC)", "formats": "MapCHECK / MapCHECK 2 / 3 / SRS MapCHECK ASCII, ArcCHECK / 3DVH unwrapped exports", "extensions": ".txt, .snc, .acm, .csv"},
    {"vendor": "ScandiDos AB", "formats": "Delta4 / Delta4+ diode wing ASCII & CSV planar exports", "extensions": ".txt, .csv"},
    {"vendor": "Open / Research", "formats": "Generic 2D axis-header CSV/TSV/TXT, NumPy 2D/3D archives, multi-DICOM ZIP bundles", "extensions": ".csv, .tsv, .txt, .npz, .npy, .zip"},
]


def _read_text_head(path: Path, max_bytes: int = 8192) -> str:
    try:
        return path.read_bytes()[:max_bytes].decode("utf-8-sig", errors="replace")
    except OSError:
        return ""


def _expand_zips(paths: Sequence[Path], tmp_dir: Path) -> list[Path]:
    expanded: list[Path] = []
    for p in paths:
        if p.suffix.lower() == ".zip" and zipfile.is_zipfile(p):
            sub = tmp_dir / p.stem
            sub.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(p) as zf:
                for member in zf.infolist():
                    if member.is_dir():
                        continue
                    safe_name = Path(member.filename).name
                    if not safe_name or safe_name.startswith("."):
                        continue
                    out = sub / safe_name
                    with zf.open(member) as src, open(out, "wb") as dst:
                        dst.write(src.read())
                    expanded.append(out)
        else:
            expanded.append(p)
    return expanded


def load_dose_files(paths: str | Path | Sequence[str | Path]) -> DoseData:
    """Auto-detect vendor & file format and load 2D or 3D DoseData (auto-summing multi-beam RTDOSE)."""
    raw_paths = [Path(paths)] if isinstance(paths, (str, Path)) else [Path(p) for p in paths]
    if not raw_paths:
        raise ValueError("No input dose file provided.")

    with tempfile.TemporaryDirectory() as td:
        expanded = _expand_zips(raw_paths, Path(td))
        dcm_dose_files: list[Path] = []
        other_files: list[Path] = []
        for p in expanded:
            if not p.is_file():
                continue
            if is_dicom_file(p):
                mod = peek_dicom_modality(p)
                if mod in ("RTDOSE", "RTIMAGE"):
                    dcm_dose_files.append(p)
            else:
                other_files.append(p)

        if dcm_dose_files:
            if len(dcm_dose_files) == 1 and peek_dicom_modality(dcm_dose_files[0]) == "RTIMAGE":
                return load_dicom_rtimage(dcm_dose_files[0])
            return load_dicom_rtdose(dcm_dose_files)

        if not other_files:
            raise ValueError("No supported dose files found in the uploaded selection.")

        p = other_files[0]
        ext = p.suffix.lower()
        if ext in (".npz", ".npy"):
            return load_numpy_dose(p)

        head = _read_text_head(p)
        if ext == ".opg" or is_iba_opg(head):
            return load_iba_opg(p)
        if ext == ".mcc" or is_ptw_mcc(head):
            return load_ptw_mcc(p)
        if ext == ".xcc" or is_ptw_xcc(head):
            return load_ptw_xcc(p)
        if is_delta4_text(head):
            return load_delta4_file(p)
        if ext in (".acm", ".snc") or is_sunnuclear_text(head):
            return load_sunnuclear_txt(p)
        if is_iba_csv(head):
            return load_iba_csv(p)
        return load_generic_csv(p)


def load_rtplan(path: str | Path) -> RTPlanSummary:
    """Load a DICOM RTPLAN file (directly or extracted from a ZIP archive)."""
    p = Path(path)
    if p.suffix.lower() == ".zip" and zipfile.is_zipfile(p):
        with tempfile.TemporaryDirectory() as td:
            expanded = _expand_zips([p], Path(td))
            for f in expanded:
                if is_dicom_file(f) and peek_dicom_modality(f) == "RTPLAN":
                    return load_dicom_rtplan(f)
        raise ValueError(f"No DICOM RTPLAN found inside archive {p.name}")
    return load_dicom_rtplan(p)


def load_rtstruct(path: str | Path) -> RTStructData:
    """Load a DICOM RTSTRUCT file (directly or extracted from a ZIP archive)."""
    p = Path(path)
    if p.suffix.lower() == ".zip" and zipfile.is_zipfile(p):
        with tempfile.TemporaryDirectory() as td:
            expanded = _expand_zips([p], Path(td))
            for f in expanded:
                if is_dicom_file(f) and peek_dicom_modality(f) == "RTSTRUCT":
                    return load_dicom_rtstruct(f)
        raise ValueError(f"No DICOM RTSTRUCT found inside archive {p.name}")
    return load_dicom_rtstruct(p)


def inspect_file(path: str | Path) -> dict[str, Any]:
    """Inspect any QA file and return its detected vendor, format, and technical summary (PHI-free)."""
    p = Path(path)
    if is_dicom_file(p):
        mod = peek_dicom_modality(p)
        if mod == "RTPLAN":
            return {"role": "RTPLAN", "summary": load_dicom_rtplan(p).to_dict()}
        if mod == "RTSTRUCT":
            return {"role": "RTSTRUCT", "summary": load_dicom_rtstruct(p).to_summary_dict()}
        if mod in ("RTDOSE", "RTIMAGE"):
            return {"role": "DOSE", "summary": load_dose_files(p).to_summary_dict()}
        return {"role": mod, "summary": {"source_file": p.name, "modality": mod}}
    dose = load_dose_files(p)
    return {"role": "DOSE", "summary": dose.to_summary_dict()}
