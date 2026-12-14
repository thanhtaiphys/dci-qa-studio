"""DCI-QA Studio v2.0 Pro — Offline Multi-Vendor Radiotherapy PSQA Workstation (Gamma & DCI)."""

from __future__ import annotations

__version__ = "2.0.0"

from .models import (
    AnalysisConfig,
    BeamSummary,
    DCIMetrics,
    DoseData,
    GammaMetrics,
    QAResult,
    RTPlanSummary,
)
from .engine import (
    HAS_NUMBA,
    compute_dci,
    compute_gamma_2d,
    compute_gamma_3d,
    run_qa_analysis,
)
from .parsers import (
    SUPPORTED_FORMATS,
    inspect_file,
    load_dose_files,
    load_rtplan,
    load_rtstruct,
)

__all__ = [
    "__version__",
    "HAS_NUMBA",
    "SUPPORTED_FORMATS",
    "AnalysisConfig",
    "BeamSummary",
    "DCIMetrics",
    "DoseData",
    "GammaMetrics",
    "QAResult",
    "RTPlanSummary",
    "compute_dci",
    "compute_gamma_2d",
    "compute_gamma_3d",
    "inspect_file",
    "load_dose_files",
    "load_rtplan",
    "load_rtstruct",
    "run_qa_analysis",
]
