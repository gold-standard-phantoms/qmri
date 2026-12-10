# Changelog

All notable changes to qmri will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Changed

- **Thermometry bootstrap (behaviour change).** `fit_multiecho_thermometry(method="bootstrap")`
  now reports the single best fit's temperature, Δf, R² and parameters, not the resample mean.
  The uncertainty comes from a residual bootstrap at the measured echo times (or a wild bootstrap
  with `bootstrap_scheme="wild"`), refitted from the single fit, and is 1.4826 × MAD of the
  accepted resample temperatures. Echo resampling is removed. `regionwise_bootstrap` reports the
  region-mean fit and a robust SD.
- `temperature_uncertainty` is documented as the fit (statistical) component of the uncertainty
  only, not the combined standard uncertainty of the temperature.
- Fits with fewer than 6 echoes (7 for the bootstrap), non-finite echo times or a non-finite
  signal now raise `ValueError` instead of returning a value or a SciPy error; in the image fit
  a non-finite voxel gives NaN for that fit.

- **Thermometry Δf bound (behaviour change).** `lsq_fit_thermometry_signal_model` bounded Δf
  to 0–1000 Hz; it now bounds it to `identifiable_df_band(echo_times)` by default (or the
  `df_bounds` passed), moving an out-of-band fit to its exact in-band alias. The fit functions
  bound Δf to `plausible_temperature_range` (default 273–416 K). Results already inside the band
  are unchanged.
- **Ambiguous thermometry results (behaviour change, proposed).** When `alias_ambiguous` is set
  and neither `expected_temperature_celsius` nor the plausible range excludes the other
  candidate, `temperature` is NaN and both candidates are in `candidate_temperatures`.
  `AMBIGUOUS_RESULT_POLICY = "report_fit"` restores the fitted value.
- The thermometry pipeline uses a sidecar's `ImagingFrequency` directly as the centre frequency.

### Added

- Thermometry alias handling: `identifiable_df_band`, `plausible_temperature_range`,
  `expected_temperature_celsius`, and the result fields `alias_ambiguous`, `alias_df`,
  `alias_temperature`, `df_bounds`, `fitted_temperature`, `candidate_temperatures`,
  `ambiguity_resolution`, `df_at_bound`, `r_squared_below_threshold` and `flagged`;
  `ThermometryResultWarning` for flagged results; the pipeline's `flagged_regions`.
- CLI options `--plausible-range`, `--no-plausible-range`, `--expected-temperature` and
  `--imaging-frequency` for `qmri thermometry multiecho`.
- `imaging_frequency_mhz` (DICOM `ImagingFrequency`) as an alternative to
  `magnetic_field_tesla` in the thermometry conversions and fits.
- Bootstrap result fields `temperature_uncertainty_sd`, `bootstrap_rejected_fraction`,
  `bootstrap_temperatures` and `bootstrap_spread_flag`.
- `scripts/thermometry_model_error.py`: the bootstrap uncertainty against the real spread under
  model error.

## [0.1.0] - Unreleased

Initial release of qmri, providing pure MRI signal models and fitting algorithms for quantitative MRI analysis.

### Added

#### Core (`qmri`)

- **Diffusion imaging**
    - ADC (Apparent Diffusion Coefficient) fitting with multiple methods:
        - LLS (Linear Least Squares)
        - WLLS (Weighted Linear Least Squares)
        - IWLLS (Iterative Weighted Linear Least Squares)
    - DWI signal generation from ADC values
    - Support for single voxel and volumetric data

- **Relaxometry**
    - T1 mapping with multiple acquisition methods:
        - IR (Inversion Recovery with finite TR correction)
        - IR Classical (Inversion Recovery assuming TR >> T1)
        - VTR (Variable TR for spoiled gradient echo)
    - T2 mapping from multi-echo spin echo data:
        - Full model (with offset term)
        - Reduced model (pure mono-exponential)
    - Signal generation functions for both T1 and T2

- **Perfusion**
    - ASL (Arterial Spin Labelling) quantification
    - GKM (General Kinetic Model) for DCE-MRI

- **Thermometry**
    - PRF (Proton Resonance Frequency) shift method for MR thermometry

- **Fitting utilities**
    - Least squares algorithms
    - Bootstrap uncertainty estimation

- **Error metrics**
    - R-squared (coefficient of determination)
    - RMSE (Root Mean Square Error)
    - Uncertainty propagation

- **Constants**
    - Physical constants for MRI calculations

#### I/O (`qmri-io`)

- NIfTI file reading and writing via nibabel
- Affine and header preservation
- BIDS-compatible file handling utilities

#### CLI (`qmri-cli`)

- `qmri diffusion adc` command for ADC fitting
- `qmri relaxometry t1` command for T1 mapping
- `qmri relaxometry t2` command for T2 mapping
- `qmri info` command for version information
- Global options for verbosity and output directory
- Rich console output with progress indicators

#### Visualisation (`qmri-viz`)

- Parameter map plotting utilities
- Diagnostic visualisation tools
- Custom colourmaps for quantitative MRI

### Dependencies

- Core package (`qmri`): NumPy, SciPy only
- I/O package (`qmri-io`): + nibabel
- CLI package (`qmri-cli`): + Click, Rich
- Visualisation package (`qmri-viz`): + Matplotlib

### Notes

- Python 3.10+ required
- Full type annotations throughout
- NumPy-style docstrings
- UK English spelling used throughout
