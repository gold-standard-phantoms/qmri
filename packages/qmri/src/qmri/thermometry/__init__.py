"""MR thermometry models.

This module provides functions for:

- Proton Resonance Frequency (PRF) thermometry
- Multi-echo dual-resonance thermometry (ethylene glycol phantoms)
"""

from qmri.thermometry.multiecho import (
    ALIAS_AMBIGUITY_SIGMAS,
    AMBIGUOUS_RESULT_POLICY,
    BOOTSTRAP_REJECTED_LIMIT,
    BOOTSTRAP_SD_RATIO_LIMIT,
    DEFAULT_PLAUSIBLE_TEMPERATURE_RANGE,
    DF_AT_BOUND_RELATIVE_TOLERANCE,
    MAD_TO_SD,
    MIN_ECHOES_BOOTSTRAP,
    MIN_ECHOES_FIT,
    R_SQUARED_THRESHOLD,
    RANDOM_SEED,
    AmbiguityResolution,
    BootstrapScheme,
    DfInitMethod,
    MultiEchoResult,
    RegionAnalysisMethod,
    RegionThermometryResult,
    ThermometryResultWarning,
    calculate_df_from_temperature,
    calculate_temperature_from_df,
    calculate_temperature_uncertainty,
    fit_multiecho_thermometry,
    fit_multiecho_thermometry_image,
    identifiable_df_band,
    lsq_fit_thermometry_signal_model,
    thermometry_signal_model,
)
from qmri.thermometry.prf import (
    PRF_THERMAL_COEFFICIENT,
    PRFResult,
    calculate_temperature,
    signal_phase_shift,
)

__all__ = [
    # PRF thermometry
    "PRF_THERMAL_COEFFICIENT",
    "PRFResult",
    "calculate_temperature",
    "signal_phase_shift",
    # Multi-echo thermometry
    "AMBIGUOUS_RESULT_POLICY",
    "DF_AT_BOUND_RELATIVE_TOLERANCE",
    "AmbiguityResolution",
    "ThermometryResultWarning",
    "ALIAS_AMBIGUITY_SIGMAS",
    "DEFAULT_PLAUSIBLE_TEMPERATURE_RANGE",
    "BOOTSTRAP_REJECTED_LIMIT",
    "BOOTSTRAP_SD_RATIO_LIMIT",
    "MAD_TO_SD",
    "MIN_ECHOES_BOOTSTRAP",
    "MIN_ECHOES_FIT",
    "R_SQUARED_THRESHOLD",
    "RANDOM_SEED",
    "BootstrapScheme",
    "DfInitMethod",
    "MultiEchoResult",
    "RegionAnalysisMethod",
    "RegionThermometryResult",
    "calculate_df_from_temperature",
    "calculate_temperature_from_df",
    "calculate_temperature_uncertainty",
    "fit_multiecho_thermometry",
    "fit_multiecho_thermometry_image",
    "identifiable_df_band",
    "lsq_fit_thermometry_signal_model",
    "thermometry_signal_model",
]
