"""Plug-and-play strictly causal SO(3) Geodesic ADRC-MiniLag filter for HMR."""
from .filter import (
    CritDampedVecFilter,
    MiniLagV3SO3,
    OneEuroFilter,
    filter_smpl_sequence,
    so3_exp,
    so3_log,
)
from .metrics import (
    compute_classic_metrics,
    compute_dynamic_distortion_metrics,
    detect_abrupt_stop_events,
    detect_prominent_excursion_peaks,
)

__all__ = [
    "MiniLagV3SO3",
    "CritDampedVecFilter",
    "OneEuroFilter",
    "filter_smpl_sequence",
    "so3_exp",
    "so3_log",
    "compute_classic_metrics",
    "compute_dynamic_distortion_metrics",
    "detect_abrupt_stop_events",
    "detect_prominent_excursion_peaks",
]
