"""Unified data models for DCI-QA Studio v2.0 Pro (strictly PHI-free technical metadata)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class DoseData:
    """Unified representation for 2D planar or 3D volumetric dose distributions.

    All internal coordinates are strictly ascending in millimeters (mm),
    and all physical doses are normalized to Gray (Gy) unless unit == 'RELATIVE'.
    """

    ndim: int  # 2 or 3
    dose_gy: np.ndarray  # shape (ny, nx) for 2D; (nz, ny, nx) for 3D; float64
    x_mm: np.ndarray  # ascending (nx,)
    y_mm: np.ndarray  # ascending (ny,)
    z_mm: np.ndarray | None = None  # ascending (nz,) for 3D, else None
    spacing_mm: tuple[float, ...] = ()  # (dy, dx) for 2D; (dz, dy, dx) for 3D
    source_format: str = "Unknown"
    vendor: str = "Generic"
    detector_model: str = "Unknown"
    original_dose_unit: str = "Gy"
    plane_orientation: str = "2D"
    isocenter_mm: tuple[float, float, float] | None = None
    source_files: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(int(s) for s in self.dose_gy.shape)

    @property
    def max_dose_gy(self) -> float:
        return float(np.nanmax(self.dose_gy)) if self.dose_gy.size else 0.0

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "ndim": self.ndim,
            "shape": list(self.shape),
            "spacing_mm": [round(float(s), 4) for s in self.spacing_mm],
            "x_range_mm": [round(float(self.x_mm[0]), 2), round(float(self.x_mm[-1]), 2)] if self.x_mm.size else [],
            "y_range_mm": [round(float(self.y_mm[0]), 2), round(float(self.y_mm[-1]), 2)] if self.y_mm.size else [],
            "z_range_mm": [round(float(self.z_mm[0]), 2), round(float(self.z_mm[-1]), 2)] if self.z_mm is not None and self.z_mm.size else None,
            "max_dose_gy": round(self.max_dose_gy, 5),
            "min_dose_gy": round(float(np.nanmin(self.dose_gy)), 5) if self.dose_gy.size else 0.0,
            "source_format": self.source_format,
            "vendor": self.vendor,
            "detector_model": self.detector_model,
            "original_dose_unit": self.original_dose_unit,
            "plane_orientation": self.plane_orientation,
            "isocenter_mm": [round(float(v), 2) for v in self.isocenter_mm] if self.isocenter_mm else None,
            "source_files": self.source_files,
            "warnings": self.warnings,
            "metadata": self.metadata,
        }


@dataclass
class BeamSummary:
    beam_number: int
    beam_name: str
    beam_type: str
    radiation_type: str
    energy_mv: str
    technique: str
    gantry_start_deg: float | None
    gantry_stop_deg: float | None
    collimator_deg: float | None
    couch_deg: float | None
    n_control_points: int
    meterset_mu: float | None
    beam_dose_gy: float | None
    isocenter_mm: tuple[float, float, float] | None
    mlc_leaf_pairs: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "beam_number": self.beam_number,
            "beam_name": self.beam_name,
            "beam_type": self.beam_type,
            "radiation_type": self.radiation_type,
            "energy_mv": self.energy_mv,
            "technique": self.technique,
            "gantry_start_deg": round(self.gantry_start_deg, 2) if self.gantry_start_deg is not None else None,
            "gantry_stop_deg": round(self.gantry_stop_deg, 2) if self.gantry_stop_deg is not None else None,
            "collimator_deg": round(self.collimator_deg, 2) if self.collimator_deg is not None else None,
            "couch_deg": round(self.couch_deg, 2) if self.couch_deg is not None else None,
            "n_control_points": self.n_control_points,
            "meterset_mu": round(self.meterset_mu, 2) if self.meterset_mu is not None else None,
            "beam_dose_gy": round(self.beam_dose_gy, 4) if self.beam_dose_gy is not None else None,
            "isocenter_mm": [round(float(v), 2) for v in self.isocenter_mm] if self.isocenter_mm else None,
            "mlc_leaf_pairs": self.mlc_leaf_pairs,
        }


@dataclass
class RTPlanSummary:
    """De-identified technical summary of a DICOM RTPLAN file."""

    plan_label: str
    plan_geometry: str
    delivery_technique: str
    n_beams: int
    n_fractions: int | None
    prescription_dose_gy: float | None
    total_mu: float | None
    primary_isocenter_mm: tuple[float, float, float] | None
    machine_name: str
    beams: list[BeamSummary] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    source_file: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "plan_label": self.plan_label,
            "plan_geometry": self.plan_geometry,
            "delivery_technique": self.delivery_technique,
            "n_beams": self.n_beams,
            "n_fractions": self.n_fractions,
            "prescription_dose_gy": round(self.prescription_dose_gy, 4) if self.prescription_dose_gy is not None else None,
            "total_mu": round(self.total_mu, 2) if self.total_mu is not None else None,
            "primary_isocenter_mm": [round(float(v), 2) for v in self.primary_isocenter_mm] if self.primary_isocenter_mm else None,
            "machine_name": self.machine_name,
            "beams": [b.to_dict() for b in self.beams],
            "warnings": self.warnings,
            "source_file": self.source_file,
        }


@dataclass
class AnalysisConfig:
    """User-configurable QA evaluation parameters (AAPM TG-218 + Kuperman 2025 + Pro Geometry)."""

    # Primary Gamma criteria
    dd_pct: float = 3.0
    dta_mm: float = 2.0
    threshold_pct: float = 10.0
    global_norm: bool = True
    gamma_search_step_2d_mm: float = 0.10  # Commercial-grade 0.10 mm sub-pixel Numba search!
    gamma_interp_factor_3d: int = 5
    gamma_max_search_factor: float = 2.5
    gamma_backend: str = "auto"

    # Reference selection
    reference_role: str = "measurement"

    # DCI parameters
    dci_delta_d_pct: float = 2.0
    dci_formulation: str = "asymmetric"
    dci_d_low_pct: float = 10.0
    dci_d_high_pct: float = 95.0
    dci_step_pct: float = 1.0
    dci_method: str = "auto"

    # Registration, Orientation & Alignment
    dose_norm_mode: str = "absolute"  # absolute | global_max | isocenter
    slice_plane: str = "coronal"  # axial | coronal | sagittal
    slice_offset_mm: float | None = None
    flip_x: bool = False
    flip_y: bool = False
    rot90_k: int = 0  # 0, 1, 2, 3 (counter-clockwise 90-deg turns of measurement)
    rot_deg: float = 0.0  # Fine in-plane rotation in degrees (-5..+5 deg)
    shift_x_mm: float = 0.0
    shift_y_mm: float = 0.0
    shift_z_mm: float = 0.0
    auto_align_shift: bool = False
    auto_align_max_mm: float = 3.0

    # Multi-criterion sweep
    run_multi_criteria: bool = True


@dataclass
class GammaMetrics:
    dd_pct: float
    dta_mm: float
    threshold_pct: float
    global_norm: bool
    n_evaluated: int
    gamma_pass_rate: float
    mean_gamma: float
    median_gamma: float
    gamma_95: float
    gamma_99: float
    gamma_999: float
    max_gamma: float
    pct_hot_fail: float
    pct_cold_fail: float
    elapsed_ms: float
    backend: str
    gamma_map: np.ndarray | None = None
    gamma_signed_map: np.ndarray | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "dd_pct": self.dd_pct,
            "dta_mm": self.dta_mm,
            "threshold_pct": self.threshold_pct,
            "global_norm": self.global_norm,
            "n_evaluated": self.n_evaluated,
            "gamma_pass_rate": _clean_float(self.gamma_pass_rate, 3),
            "mean_gamma": _clean_float(self.mean_gamma, 4),
            "median_gamma": _clean_float(self.median_gamma, 4),
            "gamma_95": _clean_float(self.gamma_95, 4),
            "gamma_99": _clean_float(self.gamma_99, 4),
            "gamma_999": _clean_float(self.gamma_999, 4),
            "max_gamma": _clean_float(self.max_gamma, 4),
            "pct_hot_fail": _clean_float(self.pct_hot_fail, 2),
            "pct_cold_fail": _clean_float(self.pct_cold_fail, 2),
            "elapsed_ms": round(self.elapsed_ms, 2),
            "backend": self.backend,
        }


@dataclass
class DCIMetrics:
    delta_d_pct: float
    formulation: str
    d_low_pct: float
    d_high_pct: float
    step_pct: float
    dci_pass_rate: float
    mean_dci: float
    median_dci: float
    p95_dci: float
    max_dci: float
    low_dose_pr: float
    mid_dose_pr: float
    high_dose_pr: float
    n_levels_total: int
    n_valid: int
    n_nan: int
    n_inf: int
    n_low_shell: int
    min_shell_count: int
    elapsed_ms: float
    method: str
    levels_pct: np.ndarray = field(default_factory=lambda: np.empty(0))
    dci_values: np.ndarray = field(default_factory=lambda: np.empty(0))
    shell_counts: np.ndarray = field(default_factory=lambda: np.empty(0))

    def to_dict(self) -> dict[str, Any]:
        return {
            "delta_d_pct": self.delta_d_pct,
            "formulation": self.formulation,
            "d_low_pct": self.d_low_pct,
            "d_high_pct": self.d_high_pct,
            "step_pct": self.step_pct,
            "dci_pass_rate": _clean_float(self.dci_pass_rate, 3),
            "mean_dci": _clean_float(self.mean_dci, 4),
            "median_dci": _clean_float(self.median_dci, 4),
            "p95_dci": _clean_float(self.p95_dci, 4),
            "max_dci": _clean_float(self.max_dci, 4),
            "low_dose_pr": _clean_float(self.low_dose_pr, 2),
            "mid_dose_pr": _clean_float(self.mid_dose_pr, 2),
            "high_dose_pr": _clean_float(self.high_dose_pr, 2),
            "n_levels_total": self.n_levels_total,
            "n_valid": self.n_valid,
            "n_nan": self.n_nan,
            "n_inf": self.n_inf,
            "n_low_shell": self.n_low_shell,
            "min_shell_count": self.min_shell_count,
            "elapsed_ms": round(self.elapsed_ms, 2),
            "method": self.method,
            "levels_pct": [round(float(v), 2) for v in self.levels_pct],
            "dci_values": [_clean_float(float(v), 4) for v in self.dci_values],
            "shell_counts": [int(v) for v in self.shell_counts],
        }


@dataclass
class QAResult:
    case_id: str
    analysis_ndim: int
    config: AnalysisConfig
    rtdose_summary: dict[str, Any]
    measurement_summary: dict[str, Any]
    rtplan_summary: dict[str, Any] | None
    rtstruct_summary: dict[str, Any] | None
    registration_info: dict[str, Any]
    primary_gamma: GammaMetrics
    primary_dci: DCIMetrics
    multi_gamma: list[dict[str, Any]]
    multi_dci: list[dict[str, Any]]
    multi_dci_curves: dict[str, list[float | str | None]]
    gamma_histogram: dict[str, Any]
    global_dvh: dict[str, Any]
    roi_metrics: list[dict[str, Any]]
    unshifted_comparison: dict[str, Any] | None
    dose_diff_stats: dict[str, Any]
    clinical_flags: dict[str, Any]
    warnings: list[str]
    aligned_ref: np.ndarray | None = None
    aligned_eval: np.ndarray | None = None
    aligned_diff_pct: np.ndarray | None = None
    aligned_x_mm: np.ndarray | None = None
    aligned_y_mm: np.ndarray | None = None
    aligned_z_mm: np.ndarray | None = None


def _clean_float(val: float, ndigits: int = 4) -> float | str | None:
    if val is None or np.isnan(val):
        return None
    if np.isposinf(val):
        return "Inf"
    if np.isneginf(val):
        return "-Inf"
    return round(float(val), ndigits)
