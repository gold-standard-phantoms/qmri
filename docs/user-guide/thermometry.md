# MR Thermometry

This guide covers MR thermometry methods using the `qmri.thermometry` module.

## Overview

MR thermometry enables non-invasive temperature measurement. The `qmri.thermometry` module provides two methods:

- **Multi-echo dual-resonance**: Absolute temperature from ethylene glycol phantoms
- **PRF shift**: Relative temperature changes for in-vivo thermal therapy monitoring

## Multi-Echo Dual-Resonance Thermometry

The multi-echo method is designed for **ethylene glycol phantom thermometry**, providing absolute temperature measurements from multi-echo magnitude data.

### Overview

Unlike PRF thermometry which measures relative temperature changes from phase, the dual-resonance method:

- Uses **magnitude** data (not phase)
- Provides **absolute** temperature (not relative change)
- Is calibrated for **ethylene glycol** phantoms
- Requires **multiple echoes** to fit the signal model

This method is ideal for phantom calibration and validation studies.

### Physical Principle

Ethylene glycol contains two distinct chemical species (CH₂ and OH groups) that produce a characteristic beat pattern in the multi-echo signal. The frequency of this beat pattern depends on temperature, allowing absolute temperature measurement.

### Basic Usage

```python
import numpy as np
from qmri.thermometry import multiecho

# Example: Fit synthetic data at known temperature
magnetic_field = 3.0  # Tesla
temperature_true = 25.0  # Celsius

# Generate echo times (24 echoes from 1-24 ms)
echo_times = np.linspace(0.001, 0.024, 24)

# Calculate expected frequency difference for this temperature
df = multiecho.calculate_df_from_temperature(temperature_true, magnetic_field)

# Generate synthetic signal
signal = multiecho.thermometry_signal_model(
    t=echo_times,
    amplitude_1=1.0,
    amplitude_2=0.5,
    r2star_1=30.0,
    r2star_2=40.0,
    df=df,
    dphi_deg=0.0,
)

# Fit the model to recover temperature
result = multiecho.fit_multiecho_thermometry(
    signal, echo_times, magnetic_field, method="single"
)

print(f"Fitted temperature: {result.temperature:.1f} °C")
print(f"True temperature: {temperature_true:.1f} °C")
print(f"R²: {result.r_squared:.4f}")
```

### Signal Model Visualisation

The dual-resonance signal shows a characteristic oscillating decay:

```python
import numpy as np
import matplotlib.pyplot as plt
from qmri.thermometry import multiecho

# Parameters
echo_times = np.linspace(0.001, 0.050, 200)
magnetic_field = 3.0

# Generate signals at different temperatures
temperatures = [20, 25, 30, 35]
plt.figure(figsize=(10, 6))

for temp in temperatures:
    df = multiecho.calculate_df_from_temperature(temp, magnetic_field)
    signal = multiecho.thermometry_signal_model(
        echo_times, 1.0, 0.5, 30.0, 40.0, df, 0.0
    )
    plt.plot(echo_times * 1000, signal, label=f"{temp}°C")

plt.xlabel("Echo Time (ms)")
plt.ylabel("Signal")
plt.title("Dual-Resonance Signal at Different Temperatures")
plt.legend()
plt.grid(True)
plt.show()
```

### Temperature-Frequency Conversion

The calibration is specific to ethylene glycol. It is the relation of Ammann et
al. (reference 2), T(K) = 466.5 − 102.00·Δδ with Δδ the chemical-shift
difference in ppm, stated for 273–416 K. qmri uses it in the form of
Sprinkhuizen et al. (reference 1, Eq. 2), T[°C] = 193.35 − 1.02 × 10⁸ · |Δf| / f₀,
which is the same relation in °C and Hz. Neither Ammann et al. nor the
independent calibration of Van Geet (reference 4) states the sample
composition or water content. Ethylene glycol is hygroscopic (reference 3),
and we have no source for the effect of water content on the relation, so the
error for a phantom whose glycol has taken up water is unknown.

```python
from qmri.thermometry import multiecho

# Convert temperature to frequency difference
temperature = 25.0
b0 = 3.0  # Tesla

df = multiecho.calculate_df_from_temperature(temperature, b0)
print(f"At {temperature}°C and {b0}T: Δf = {df:.1f} Hz")

# Convert back
recovered_temp = multiecho.calculate_temperature_from_df(df, b0)
print(f"Recovered temperature: {recovered_temp:.1f}°C")
```

### MultiEchoResult Dataclass

```python
@dataclass(frozen=True)
class MultiEchoResult:
    temperature: float              # reported °C; NaN if ambiguous and unresolved
    temperature_uncertainty: float  # fit (statistical) component only, °C
    df: float                       # Fitted frequency difference in Hz
    r_squared: float                # Coefficient of determination
    fitted_params: NDArray          # All fitted parameters
    n_bootstrap: int | None         # Number of bootstrap samples (if used)
    # Bootstrap only (None for method="single"):
    temperature_uncertainty_sd: float | None    # plain SD of bootstrap temperatures
    bootstrap_rejected_fraction: float | None   # fraction below the R² threshold
    bootstrap_temperatures: NDArray | None      # accepted bootstrap temperatures
    # Alias check (see "Aliasing Near the Nyquist Frequency"):
    alias_ambiguous: bool                       # competing alias not excluded
    alias_df: float | None                      # competing alias (Hz)
    alias_temperature: float | None             # its temperature (°C)
    df_bounds: tuple[float, float] | None       # Δf band the fit was bounded to
    bootstrap_spread_flag: bool | None          # tail or rejections: inspect
    # Reported value of an ambiguous fit, and the range and fit flags:
    fitted_temperature: float                   # the branch the fit found (°C)
    candidate_temperatures: tuple[float, float] | None  # (fitted, alias) °C
    ambiguity_resolution: str | None            # withheld / expected_temperature /
                                                # plausible_range / fit
    df_at_bound: bool                           # fit ended at a range bound
    r_squared_below_threshold: bool             # poor single fit
    # result.flagged is True if any flag above is set
```

### What the Uncertainty Covers

`temperature_uncertainty` is the **fit (statistical) component** of the
uncertainty only: the spread of the temperature caused by noise in the fitted
signal, from the fit covariance or the bootstrap. In the terms of the GUM (reference 12, JCGM
100:2008) it is a Type A evaluation (2.3.2, 4.2) of one component, not the
combined standard uncertainty of the temperature (2.3.4, 7.2.1). It leaves out:

- the uncertainty of the calibration relation itself. Ammann et al.
  (reference 2) give none for their coefficients; their ±0.5 K is agreement
  with Van Geet's results, not an uncertainty;
- the uncertainty of the centre frequency f₀ (`ImagingFrequency`), or of the
  field strength when B0 is passed;
- partial volume, and any signal in the region other than the two glycol
  resonances;
- the water content of the glycol, whose effect is unknown (see above).

Under model error the bootstrap value also contains the misfit, and it does not
estimate the bias (see Bootstrap Uncertainty). A combined uncertainty for a
reported phantom temperature needs a budget that adds these components. That
budget belongs to the application that reports the temperature, for example a
phantom QA pipeline, not to the fit. Do not quote `temperature_uncertainty`
as the uncertainty of the phantom temperature.

### Field Strength and Centre Frequency

The calibration needs the scanner's actual centre frequency, $f_0 = \gamma B_0$.
Pass the DICOM `ImagingFrequency` (MHz) as `imaging_frequency_mhz` where you
have it; no gyromagnetic ratio is then needed. `magnetic_field_tesla` still
works, but it must be the actual field, not the nominal one. A Siemens "3 T"
scanner runs at about 2.89 T (about 123.2 MHz). On one UK Biobank Siemens data
set (2025-10-17), passing the nominal 3.0 T read the ethylene glycol 18.9 °C
against 12.6 °C with the centre frequency. That 6 °C gap is an observed example;
the error depends on the scanner and the temperature.

<figure markdown="span">
  ![Temperature error against the assumed field, and an observed UK Biobank example](img/thermometry-b0-error.png)
  <figcaption>With the true centre frequency at 123.2 MHz (f0/γ = 2.894 T), converting with the nominal 3.0 T reads the phantom 4.7–6.9 °C warm across 0–60 °C (A), in line with the 6.3 °C gap seen on one UK Biobank data set (B).</figcaption>
</figure>

```python
result = multiecho.fit_multiecho_thermometry(
    signal, echo_times, imaging_frequency_mhz=123.2, method="bootstrap"
)
```

### Bootstrap Uncertainty

`method="bootstrap"` reports the temperature of the single best fit, and a
residual bootstrap for its uncertainty. Each resample keeps the measured echo
times: it is the fitted signal plus resampled, leverage-adjusted residuals of
the fit, and it is refitted from the single fit's parameters. The uncertainty is
1.4826 × the median absolute deviation of the resample temperatures that pass the
R² threshold, a standard deviation that is robust to outliers (1.4826 makes the
MAD consistent for a normal standard deviation; reference 11). The plain standard
deviation and the fraction of rejected resamples are also reported.
`bootstrap_scheme="wild"` multiplies each echo's residual by a random sign
instead, which tolerates noise whose spread changes along the echo train. Random
signs assume the noise at each echo is symmetric about zero (reference 9,
§7(i)); magnitude noise near the noise floor (Rician) is not.

The robust value is reported because it ignores a small tail of resamples on
another alias branch. The GUM Monte Carlo supplement (reference 13, 7.6) would
take the plain standard deviation. The two agree for a Gaussian bulk, so
`bootstrap_spread_flag` is set when the plain SD is more than 1.5 times the
robust one, when more than 10 % of resamples were rejected, or when none was
accepted; then look at `bootstrap_temperatures`.

The reported spread has its own sampling error. The MAD has 37 % Gaussian
efficiency (reference 11), so at the default `n_bootstrap=100` the spread is
uncertain by about ±12 % (1σ), and by about ±6 % at 400.

Resampling centred residuals with the design held fixed is Freedman's
bootstrap for the regression model (reference 8; see also 5 and 6). Freedman
treats linear models with p fixed and n large; applying it to this nonlinear
fit, with n = 32 echoes and p = 6 parameters in the tests, is our extension,
and the result is an approximation. For the residual scheme the residuals are
divided by √(1 − h) for their leverage h and then centred, as in Fox and
Weisberg (reference 5, after Davison and Hinkley's Algorithm 6.3). The wild
scheme is Wu's resampling (reference 9, §7), with its r/√(1 − w), later named
the wild bootstrap by Mammen (reference 10). It uses Rademacher (±1) weights,
as used by Cameron et al. (reference 7), not Mammen's two-point weights.

The echoes themselves are not resampled, and every resample starts from the
single fit. Release v0.1.0 resampled echoes and refitted each resample from
scratch. With evenly spaced echoes, a beat at Δf and one at 1/ΔTE − Δf give the
same magnitude samples on the full train and on any subset of it (see the
warning below), and the beat often sits close to the Nyquist frequency of the
train (about 215 Hz for a 15 °C phantom at 123.2 MHz, against 231 Hz for 32
echoes at 2.16 ms spacing). A fresh fit therefore sometimes landed on the other
branch, with an R² near 1, and that resample entered the mean and SD. Dropping
and duplicating echoes can open further aliases (panel B of the figure), but
only for extreme draws.

!!! warning "The bootstrap cannot tell you the branch is right"
    Because every resample is refitted from the single fit's parameters, the
    bootstrap uncertainty is the noise within whichever branch of the beat the
    single fit chose. If the single fit is on the alias, the bootstrap reports
    a small uncertainty around the wrong temperature. A small "±" is not
    evidence that the branch is right.

    This happens on the simulated signal above. For the noise draw with seed
    102 (otherwise as in the figure), observed with NumPy 2.4.1 and SciPy
    1.17.0, the single fit lands on the alias: the bootstrap reports
    −11.66 °C with a robust SD of 0.099 °C (plain SD 0.104 °C, R² 0.998),
    26.7 °C from the truth. With SciPy 1.18.1 the same draw fits 15.07 °C;
    which draws land on the alias depends on the SciPy version and the
    machine. Only bounding the fit to a plausible temperature range excludes
    this alias: with the default range the same draw reads 15.07 °C (see
    "Aliasing Near the Nyquist Frequency").

!!! note "Why residuals and not cases, and what that costs"
    Fox and Weisberg (reference 5, §3.4) caution: "if the model is incorrectly
    specified — for example, if there is unmodeled nonlinearity, non-constant
    error variance, or outliers — these characteristics will not carry over
    into the resampled data sets. For this reason, it may be preferable to
    perform random-x resampling even when it makes sense to think of the model
    matrix as fixed." qmri does not follow that recommendation. Here the
    design points are fixed and sampling-critical: the echo times are set by
    the acquisition and are the sampling grid of an oscillation near its
    Nyquist frequency. Resampling them duplicates and drops echoes, which
    changes that grid and can admit aliases that the full train rules out
    (panel B of the figure below).

    The cost is the behaviour under model error. The residual bootstrap
    resamples the misfit as if it were noise, so the reported spread includes
    the misfit and does not estimate the bias. In a simulation
    (`scripts/thermometry_model_error.py`; 15 °C, 123.2 MHz, 32 echoes at
    2.16 ms, noise SD 0.01, 40 realisations, n_bootstrap = 100; fits that
    landed on the alias of the beat are left out of the real SD):

    | Scenario | Real SD (°C) | Bias (°C) | Bootstrap u (°C) | u / real SD |
    |---|---|---|---|---|
    | Correct model, white noise | 0.054 | 0.00 | 0.068 | 1.2 |
    | Gaussian (inhomogeneous-field) decay | 0.060 | +0.48 | 0.70 | 11.5 |
    | Small third (water) resonance | 0.053 | +0.11 | 0.20 | 3.8 |

    A bootstrap value much larger than the covariance value, or a low R², is a
    hint of model error, not of noise.

<figure markdown="span">
  ![Bootstrap resample temperatures from echo resampling and from the residual bootstrap, and an echo resample that admits an alias](img/thermometry-bootstrap-before-after.png)
  <figcaption>Simulated signal: one train of 32 echoes from 1.0 ms at 2.16 ms spacing, a 15 °C phantom at 123.2 MHz, amplitudes 1.0 and 0.5, R2* 20 and 25 s⁻¹, Δφ 30°, Gaussian noise of SD 0.01 (SNR about 150 at the first echo), seed 101. (A) 200 resamples each. The bulk of the two clouds has about the same width, and both reach beyond the shaded ±1 SD band (0.081 °C over 200 noise realisations), as about a third of draws should. One v0.1.0 echo resample in 200 was refitted onto the full-grid alias 1/ΔTE − Δf (reads −11.7 °C, an offset of −26.7 °C, R² 0.998); that single resample carries v0.1.0's plain SD to 1.89 °C (26.7/√200 ≈ 1.89), while its robust SD is 0.086 °C. PR #8 gives a plain SD of 0.087 °C and a robust SD of 0.092 °C: its refits start from the single fit, so none changes branch. Which v0.1.0 resamples alias depends on the optimiser path, so the count varies with the SciPy version and machine (this run: SciPy 1.17). (B) A constructed, extreme case resample, every second echo from the 1st drawn twice and none of the others (probability about 3 × 10⁻¹⁸), fitted from an alias start: a 15.9 Hz (180 °C) beat fits the retained echoes as well as the truth (R² 0.999) but scores R² 0.36 on all 32 echoes. Real protocols (for example two interleaved 12-echo trains, or capillary fits with R² as low as 0.74) are noisier and shorter than this simulation, so alias rates are higher there.</figcaption>
</figure>

### Aliasing Near the Nyquist Frequency

<figure markdown="span">
  ![The true beat and its alias pass through the same echo samples](img/thermometry-alias-pair.png)
  <figcaption>With 32 echoes 2.16 ms apart, the true 215.4 Hz beat (15.0 °C) and its alias at 1/ΔTE − Δf = 247.5 Hz (−11.6 °C) pass through every echo (A), and they differ by at most 2e−15 at the 32 echoes (B), so the magnitude data alone cannot choose between them.</figcaption>
</figure>

!!! warning "Evenly spaced echoes cannot tell Δf from 1/ΔTE − Δf"
    With evenly spaced echoes, a beat at Δf and one at 1/ΔTE − Δf give the
    same magnitude samples (the free phase term absorbs the difference), so
    the data cannot choose between them. At 2.16 ms spacing and 123.2 MHz,
    215 Hz (15 °C) and 248 Hz (about −12 °C) fit equally well. The bootstrap
    describes the noise around the single fit and cannot detect this, so the
    fit applies prior knowledge instead:

    - **Plausible range.** The fit is bounded to the beat frequencies of
      `plausible_temperature_range`, by default 273–416 K (about 0 to
      143 °C), the range for which Ammann et al. (reference 2) give the
      calibration; Spees et al. (reference 3) also state it. Pass a
      tighter `(low, high)` range in °C where the phantom temperature is
      better known, or `None` to bound the fit to the
      band the echo times can identify (`identifiable_df_band`) instead:
      [0, 1/(2ΔTE)] for one train. With a range given (the default), the
      fit is bounded to the range's Δf band alone, not to the identifiable
      band: at 123.2 MHz the default band is 61.0–233.7 Hz, which crosses
      the 231.5 Hz fold of a 2.16 ms train and the 200 Hz fold of a 2.5 ms
      train. A fit that lands outside the band is moved to its in-band alias,
      and where the band crosses a fold the alias check below flags the
      result.
    - **Alias check.** Every result carries `alias_ambiguous` and
      `alias_temperature` (the competing candidate). The flag is set when the
      alias lies inside the plausible range too, or when the fitted beat is so
      close to the Nyquist frequency that the two candidates are within noise
      or within the echo train's frequency resolution (1 / span) of each
      other. On a 32-echo 2.16 ms train at 123.2 MHz that is below about 8 °C;
      the 0 °C end of the default range (about 233.7 Hz) even lies above the
      231.5 Hz Nyquist frequency, so a phantom near 0 °C has both candidates
      inside the range. See "Ambiguous results" below for what is reported.
    - **Range limit.** A range that excludes the true temperature returns its
      bound, not the truth: with the range (10, 20) °C, a 25 °C phantom reads
      20.000 °C. Such a result sets `df_at_bound`, and a single fit with R²
      below `r_squared_threshold` sets `r_squared_below_threshold`.

    The default range is the calibration's outer validity limit, not an
    expected phantom temperature. It decides some results on its own: on a
    single 2.16 ms train a 15 °C phantom reads 15 °C rather than −11.6 °C only
    because −11.6 °C is below the range's 0 °C limit, not because the data
    prefer it. Pipelines that know the site (for example SPIRIT QA and
    vial-readout) should pass a site range, an expected temperature, or both.

    Interleaving two echo trains offset by half a spacing makes the combined
    echo times evenly spaced at ΔTE/2, which doubles the identifiable band to
    [0, 1/ΔTE] and removes the ambiguity for cold phantoms. Other echo-time
    schemes are handled from their sampling pattern; irregular echo times
    have no exact alias and keep the fit's general 0–1000 Hz bound.

    For a single train, the fold 1/(2ΔTE) must lie above the beat at the
    coldest temperature expected, with a margin of several °C: at 123.2 MHz
    the beat at 0 °C is about 233.7 Hz, so ΔTE must be below about 2.14 ms;
    at 63.7 MHz (1.5 T) it is about 121 Hz, so ΔTE must be below about 4.1 ms.

#### Ambiguous results (proposed behaviour, for team review)

When `alias_ambiguous` is set, both candidates are in `candidate_temperatures`
as `(fitted, alias)`, and `fitted_temperature` keeps the branch the optimiser
found. What `temperature` reports is chosen in this order:

1. With `expected_temperature_celsius`, the candidate nearer to it
   (`ambiguity_resolution == "expected_temperature"`).
2. If the plausible range excludes the alias, the fitted branch
   (`"plausible_range"`).
3. Otherwise no temperature: `temperature` is NaN (`"withheld"`).

The result stays flagged in every case, and a `ThermometryResultWarning` is
emitted (by the library, the pipeline and the CLI) for any flagged result. For
example, on a single 2.5 ms train at 123.2 MHz, phantoms at 5, 10 and 20 °C
used to read 50.5, 45.5 and 35.6 °C, the other branch; they now report NaN
with both candidates, or the true temperature when
`expected_temperature_celsius=20.0` or a range such as `(0.0, 30.0)` is given.

This is a proposal. Setting
`qmri.thermometry.multiecho.AMBIGUOUS_RESULT_POLICY = "report_fit"` restores
the previous value (the fitted branch, still flagged) without other changes.

```python
result = multiecho.fit_multiecho_thermometry(
    signal,
    echo_times,
    imaging_frequency_mhz=123.2,
    plausible_temperature_range=(10.0, 30.0),  # a site range
    expected_temperature_celsius=21.0,  # e.g. the room thermometer
)
if result.alias_ambiguous and result.candidate_temperatures is not None:
    fitted, alias = result.candidate_temperatures
    print(f"Ambiguous: {fitted:.1f} °C or {alias:.1f} °C, reported "
          f"{result.temperature:.1f} °C ({result.ambiguity_resolution})")
if result.flagged:
    print("Check this result before using it.")
```

<figure markdown="span">
  ![Fitted temperatures of a 15 °C phantom from v0.1.0 and from PR #9](img/thermometry-alias-outcomes.png)
  <figcaption>The tests' simulated signal (one 32-echo train from 1.0 ms at 2.16 ms, 15 °C at 123.2 MHz, noise SD 0.01). With Δf bounded only to 0–1000 Hz, the v0.1.0 fit returned the −11.6 °C alias in 10 of 300 noise realisations (observed once with SciPy 1.17; the count varies with the SciPy version and the machine) and in all 10 fits started on the alias, while the PR #9 fit returns 15 °C in every case. At lower SNR, or with fewer echoes, alias rates are higher.</figcaption>
</figure>

<figure markdown="span">
  ![Temperatures at which alias_ambiguous is set, and where no temperature is reported, for four echo-time schemes](img/thermometry-ambiguity-zone.png)
  <figcaption>From fit_multiecho_thermometry with its defaults (PR #9, draft): one noisy signal (SD 0.01, the tests' amplitudes and R2*) per temperature, 0–60 °C in 0.25 °C steps at 123.2 MHz, so the boundaries are one realisation, not a probability, and move out at lower SNR. The flag is set from 0 to 7.75 °C on a single 2.16 ms train, whose 231.5 Hz Nyquist frequency falls at 1.7 °C; below 3.75 °C the alias is also inside the default range and no temperature is reported, above it the alias is below 0 °C and the fitted value is reported. On a 2.5 ms train, whose 200 Hz Nyquist frequency (27.8 °C) lies inside the default range, the flag is set from 0 to 55.5 °C and no temperature is reported anywhere in that zone without an expected temperature or a site range. The 1.8 ms train and the interleaved 2.16 ms pair are never flagged between 0 and 60 °C.</figcaption>
</figure>

### Fit Quality Assessment

Always check the R² value to assess fit quality:

```python
result = multiecho.fit_multiecho_thermometry(signal, echo_times, magnetic_field)

if result.r_squared > 0.95:
    print(f"Good fit: Temperature = {result.temperature:.1f}°C")
elif result.r_squared > 0.9:
    print(f"Acceptable fit: Temperature = {result.temperature:.1f}°C")
else:
    print("Poor fit - check data quality")
```

### Segmentation-Driven Image Fitting

For whole-image phantom data, `fit_multiecho_thermometry_image` fits the
dual-resonance model over a segmented volume. The segmentation defines discrete
regions by integer label (label `0` is background and is ignored), and each
non-zero region is fitted and converted to temperature.

```python
import numpy as np
from qmri.thermometry import multiecho

# 4D multi-echo magnitude volume (nx, ny, nz, n_echoes) and a 3D label map
signal = ...          # shape (nx, ny, nz, n_echoes)
segmentation = ...    # shape (nx, ny, nz), integer labels
echo_times = np.linspace(0.001, 0.024, 24)  # seconds

temperature_map, regions = multiecho.fit_multiecho_thermometry_image(
    signal,
    segmentation,
    echo_times,
    magnetic_field_tesla=3.0,
    method="regionwise",
)

for region in regions:
    print(
        f"region {region.region_id} "
        f"({region.region_size} voxels): "
        f"{region.temperature:.2f} ± {region.temperature_uncertainty:.2f} °C"
    )
```

The `method` argument selects how each region is summarised:

| Method | Behaviour |
|--------|-----------|
| `regionwise` | Fit the mean signal of each region once; uncertainty from the fitted Δf covariance. Fastest. |
| `voxelwise` | Fit every voxel independently; region summary is the inverse-variance weighted mean of voxel temperatures. |
| `regionwise_bootstrap` | Fit the region-mean signal once and report that temperature. For the uncertainty, resample region voxels with replacement, refit each sample's mean signal from the single fit's parameters, and report 1.4826 × the median absolute deviation over samples passing the R² threshold. Treats voxels as independent, so spatially correlated noise makes it underestimate the uncertainty. |

Each entry in the returned list is a `RegionThermometryResult` with per-fit
temperatures, uncertainties, R² values and fitted parameters, plus a
`to_dict()` method for JSON serialisation.

!!! note "Robust starting values (`df_init`)"
    The non-linear fit must be seeded with a starting frequency, and the
    dual-resonance magnitude signal has local minima spaced roughly one over the
    echo-train span apart — so a poor seed can converge to the wrong frequency
    alias (e.g. a 10 °C phantom mis-fitted as ~185 °C on aliasing-prone grids).
    The `df_init` argument (on `fit_multiecho_thermometry`,
    `fit_multiecho_thermometry_image` and the pipeline) selects the strategy:

    - `"multistart"` (default): fit from both a fixed default and a data-driven
      Lomb-Scargle estimate of the beat frequency (from the envelope-removed
      signal), keeping the higher-R² result. Most robust.
    - `"fixed"`: a single fit from the fixed default — cheapest, adequate for
      well-conditioned acquisitions but can alias on cold phantoms.
    - `"lombscargle"`: a single fit seeded from the Lomb-Scargle estimate.

    On well-sampled real phantom data all three typically agree to a few tenths
    of a degree; `multistart` is the default as cheap insurance against aliasing
    on other echo-time schemes.

## End-to-End Pipeline

The `qmri-pipelines` package wraps the segmentation-driven fit into a
file-in / file-out workflow. It loads multi-echo NIfTIs, concatenates and sorts
echoes by echo time, detects the field strength from JSON sidecars, fits, and
writes a temperature-map NIfTI plus a JSON report.

```python
from qmri.pipelines.thermometry import run_multiecho_thermometry

temperature_map, report = run_multiecho_thermometry(
    multiecho_files=["echo_block_1.nii.gz", "echo_block_2.nii.gz"],
    segmentation_file="labels.nii.gz",
    echo_times_files=["te_block_1.txt", "te_block_2.txt"],
    method="regionwise",
    output_dir="results/",
)

for region in report.regions:
    print(f"region {region.region_id}: {region.temperature:.2f} °C")
```

The centre frequency is taken from `imaging_frequency_mhz` if given, else from
`magnetic_field_tesla`, else from the first JSON sidecar's `ImagingFrequency`
(used directly) or `MagneticFieldStrength`. The pipeline also takes
`plausible_temperature_range` and `expected_temperature_celsius`. The report
lists `flagged_regions`, and each region carries its flags and candidates; a
`ThermometryResultWarning` summarises the flagged regions.

The same pipeline is available from the command line — see the
[CLI Reference](../cli.md#qmri-thermometry-multiecho):

```bash
qmri thermometry multiecho echo_block_1.nii.gz echo_block_2.nii.gz \
    -e te_block_1.txt -e te_block_2.txt \
    -s labels.nii.gz --method regionwise -o results/
```

### When to Use Multi-Echo vs PRF

| Use Case | Method |
|----------|--------|
| In-vivo thermal therapy monitoring | PRF |
| Phantom temperature calibration | Multi-echo |
| Relative temperature change | PRF |
| Absolute temperature measurement | Multi-echo |
| Phase-sensitive sequences | PRF |
| Magnitude-only data | Multi-echo |

### Best Practices

1. **Use sufficient echo times**: At least 20+ echoes spanning multiple beat periods
2. **Check R² values**: Values > 0.95 indicate good fits
3. **Verify field strength**: Ensure correct B0 value is used
4. **Temperature range**: Ammann et al. (reference 2) give the ethylene glycol calibration for 273–416 K (about 0 to 143 °C), and the fit is bounded to that range by default; Spees et al. (reference 3) also state it. That is an outer validity limit, not a prior for a phantom: pass a site `plausible_temperature_range` and, where known, `expected_temperature_celsius`.
5. **SNR requirements**: Higher SNR improves fitting accuracy

### References

1. Sprinkhuizen, S.M., Bakker, C.J.G. and Bartels, L.W. "Absolute MR thermometry using time-domain analysis of multi-gradient-echo magnitude images." Magn. Reson. Med. 64:239-248, 2010. [doi:10.1002/mrm.22429](https://doi.org/10.1002/mrm.22429). The method implemented here; its Eq. 2 is the °C/Hz form of the calibration, citing reference 2.
2. Ammann, C., Meier, P. and Merbach, A.E. "A simple multinuclear NMR thermometer." J. Magn. Reson. 46:319-321, 1982. [doi:10.1016/0022-2364(82)90147-0](https://doi.org/10.1016/0022-2364%2882%2990147-0). The source of the calibration, T(K) = 466.5 − 102.00·Δδ (ppm), between 273 and 416 K. It gives no uncertainty for the coefficients and no sample composition; its ±0.5 K is agreement with Van Geet's results, and its ±0.2 K is the reproducibility of its reference thermometer with the sample rotating, not an accuracy of the calibration. It does not name the two resonances (references 1 and 3 do). It cites Raiford, Fisk and Becker (Anal. Chem. 51:2050-2051, 1979) only among earlier calibrations, which have not been checked here.
3. Spees, W.M., Song, S.-K., Garbow, J.R., Neil, J.J. and Ackerman, J.J.H. "Use of ethylene glycol to evaluate gradient performance in gradient-intensive diffusion MR sequences." Magn. Reson. Med. 68:319-324, 2012. [doi:10.1002/mrm.23201](https://doi.org/10.1002/mrm.23201). States the same relation, with the 1H frequency in the magnet as the reference, and attributes it to reference 2. It also states that the thermometer is well characterised over 273–416 K, citing references 4 and 2; that range, from reference 2, is the default `plausible_temperature_range`.
4. Van Geet, A.L. "Calibration of the methanol and glycol nuclear magnetic resonance thermometers with a static thermistor probe." Anal. Chem. 40(14):2227-2229, 1968. [doi:10.1021/ac50158a064](https://doi.org/10.1021/ac50158a064). An independent glycol calibration, T = 466.0 − 1.694·|Δν| (Δν in Hz on a 60 MHz spectrometer), 310–410 K. Taking the spectrometer as 60 MHz, it lies within about 0.3 K of reference 2 over that range (0.30 K at 410 K; our arithmetic).
5. Fox, J. and Weisberg, S. "Bootstrapping Regression Models in R." Appendix to An R Companion to Applied Regression, 3rd ed., 2018, §3.4. Residual against case resampling; the centred, leverage-adjusted residuals of the residual scheme (after Davison and Hinkley 1997, Algorithm 6.3); and the caution that residual resampling does not carry model error into the resamples.
6. Shalizi, C.R. "The Bootstrap." Lecture notes, 36-402 Advanced Data Analysis, Carnegie Mellon University, 2011.
7. Cameron, A.C., Gelbach, J.B. and Miller, D.L. "Bootstrap-based improvements for inference with clustered errors." NBER Technical Working Paper 344, 2007. [doi:10.3386/t0344](https://doi.org/10.3386/t0344) (published in Rev. Econ. Stat. 90(3):414-427, 2008; the working paper is the version read). Uses Rademacher (±1) weights for the wild bootstrap, per cluster; its footnote 8 credits Davidson and Flachaire (2001) for their support. ±1 weights already appear in reference 9, §7(i).
8. Freedman, D.A. "Bootstrapping regression models." Ann. Stat. 9(6):1218-1228, 1981. [doi:10.1214/aos/1176345638](https://doi.org/10.1214/aos/1176345638). Resampling centred residuals in the fixed-design, homoscedastic regression model (linear models, p fixed and n large).
9. Wu, C.F.J. "Jackknife, bootstrap and other resampling methods in regression analysis." Ann. Stat. 14(4):1261-1295, 1986. [doi:10.1214/aos/1176350142](https://doi.org/10.1214/aos/1176350142). Resampling r·t*/√(1 − w), robust to heteroscedastic errors (§7); its §2 residual bootstrap normalises by (1 − k/n)^½ instead.
10. Mammen, E. "Bootstrap and wild bootstrap for high dimensional linear models." Ann. Stat. 21(1):255-285, 1993. [doi:10.1214/aos/1176349025](https://doi.org/10.1214/aos/1176349025). Names the wild bootstrap and proves its consistency for linear models with a random design (Theorem 1).
11. Rousseeuw, P.J. and Croux, C. "Alternatives to the median absolute deviation." J. Am. Stat. Assoc. 88(424):1273-1283, 1993. [doi:10.1080/01621459.1993.10476408](https://doi.org/10.1080/01621459.1993.10476408). The constant 1.4826, and the MAD's 37 % Gaussian efficiency.
12. JCGM 100:2008. *Evaluation of measurement data — Guide to the expression of uncertainty in measurement* (GUM). Standard uncertainty (2.3.1), Type A evaluation (2.3.2, 4.2), combined standard uncertainty (2.3.4, 7.2.1).
13. JCGM 101:2008. *Evaluation of measurement data — Supplement 1 to the GUM: propagation of distributions using a Monte Carlo method*. The standard deviation of the Monte Carlo values as the standard uncertainty (7.6).

---

## PRF Thermometry

The PRF shift method is the most widely used technique for MR-guided thermal interventions.

### Physical Principle

The PRF method exploits the temperature dependence of the water proton resonance frequency. As temperature increases:

1. Hydrogen bonds between water molecules break
2. Electron screening of water protons decreases
3. The local magnetic field experienced by protons changes
4. The resonance frequency shifts (decreases with increasing temperature)

This frequency shift manifests as a phase change in gradient echo images.

### Key Equation

The temperature-induced phase shift is:

$$
\Delta\phi = -\gamma \alpha B_0 \Delta T \cdot TE
$$

And the temperature change can be calculated from the phase difference:

$$
\Delta T = \frac{\Delta\phi}{\gamma \alpha B_0 \cdot TE}
$$

where:

- $\Delta\phi$ is the phase difference (radians)
- $\gamma$ is the gyromagnetic ratio (42.58 MHz/T for protons)
- $\alpha$ is the PRF thermal coefficient (~-0.01 ppm/degC)
- $B_0$ is the magnetic field strength (T)
- $TE$ is the echo time (s)
- $\Delta T$ is the temperature change (degC)

### PRF Thermal Coefficient

The PRF thermal coefficient for water is approximately **-0.01 ppm/degC**. The negative sign indicates that:

- Increasing temperature causes a negative phase shift
- The resonance frequency decreases with increasing temperature

```python
from qmri.thermometry.prf import PRF_THERMAL_COEFFICIENT

print(f"PRF coefficient: {PRF_THERMAL_COEFFICIENT * 1e6:.3f} ppm/°C")
# PRF coefficient: -0.010 ppm/°C
```

## Calculating Temperature from Phase

### Basic Usage

```python
import numpy as np
from qmri.thermometry import prf

# Measured phase difference (radians)
# Negative phase = temperature increase
phase_difference = -0.16  # radians

# Calculate temperature change
result = prf.calculate_temperature(
    phase_difference=phase_difference,
    echo_time=0.020,      # 20 ms
    magnetic_field=3.0,   # 3 Tesla
)

print(f"Temperature change: {result.temperature_change:.1f} °C")
```

### With Baseline Temperature

By default, the calculation assumes a baseline temperature of 37degC (body temperature). You can specify a different baseline:

```python
result = prf.calculate_temperature(
    phase_difference=-0.16,
    echo_time=0.020,
    magnetic_field=3.0,
    baseline_temperature=25.0  # Room temperature baseline
)

absolute_temperature = 25.0 + result.temperature_change
print(f"Absolute temperature: {absolute_temperature:.1f} °C")
```

### Volume Processing

The functions handle multi-dimensional data:

```python
import numpy as np
from qmri.thermometry import prf

# Phase maps from baseline and heated states
phase_baseline = np.random.rand(128, 128) * 2 * np.pi - np.pi
phase_heated = phase_baseline - 0.1  # Simulated heating

# Calculate phase difference
phase_diff = phase_heated - phase_baseline

# Calculate temperature map
result = prf.calculate_temperature(
    phase_difference=phase_diff,
    echo_time=0.015,
    magnetic_field=1.5
)

print(f"Temperature map shape: {result.temperature_change.shape}")
print(f"Mean temperature change: {np.nanmean(result.temperature_change):.1f} °C")
```

## Simulating Phase Shifts

Use `signal_phase_shift()` to calculate the expected phase shift for a given temperature change:

```python
import numpy as np
from qmri.thermometry import prf

# Calculate phase shift for various temperature changes
temperatures = np.array([1, 5, 10, 20, 30])  # °C

phase_shifts = prf.signal_phase_shift(
    temperature_change=temperatures,
    echo_time=0.020,      # 20 ms
    magnetic_field=3.0    # 3T
)

for t, phi in zip(temperatures, phase_shifts):
    print(f"ΔT = {t:2d} °C → Δφ = {np.degrees(phi):6.2f}° ({phi:.3f} rad)")
```

Expected output at 3T with TE=20ms:

| Temperature Change | Phase Shift |
|-------------------|-------------|
| 1 degC | ~0.8 deg |
| 5 degC | ~4 deg |
| 10 degC | ~8 deg |
| 20 degC | ~16 deg |

## PRFResult Dataclass

```python
@dataclass(frozen=True)
class PRFResult:
    temperature_change: NDArray[np.floating]   # Temperature change in °C
    phase_difference: NDArray[np.floating]     # Phase difference in radians
```

## Considerations for Accuracy

### 1. Phase Wrapping

Phase values are typically wrapped to [-pi, pi]. For large temperature changes (>20-30degC at typical parameters), phase unwrapping may be required:

```python
import numpy as np

def unwrap_phase_2d(wrapped_phase):
    """Simple 2D phase unwrapping."""
    return np.unwrap(np.unwrap(wrapped_phase, axis=0), axis=1)

# Apply unwrapping before temperature calculation
unwrapped_diff = unwrap_phase_2d(phase_heated - phase_baseline)
result = prf.calculate_temperature(unwrapped_diff, echo_time=0.02, magnetic_field=3.0)
```

### 2. Fat Tissue

**Important**: Fat does not exhibit PRF temperature sensitivity because:

- Fat protons have different chemical environment
- Hydrogen bonding structure differs from water

This means:

- Fat regions show no temperature change (useful as reference)
- Fat suppression or water-fat separation is often used
- Fat can be used for drift correction

### 3. Field Drift

B0 field drift over time causes apparent temperature changes:

```python
# Example: Using a reference region for drift correction
def correct_drift(temp_map, reference_mask):
    """Correct field drift using a reference region."""
    drift = np.nanmean(temp_map[reference_mask])
    return temp_map - drift

# Use subcutaneous fat or an unheated region as reference
corrected_temp = correct_drift(result.temperature_change, fat_mask)
```

### 4. Motion

Motion between baseline and heated acquisitions causes artefacts. Strategies include:

- **Registration**: Align images before subtraction
- **Multi-baseline**: Acquire multiple baselines and select best match
- **Referenceless methods**: Estimate background phase from heated image

### 5. Susceptibility Effects

Magnetic susceptibility changes with temperature, causing additional phase shifts. This is typically a small effect but may be relevant for:

- High-precision measurements
- Interfaces between tissues
- Regions near air-tissue boundaries

### 6. Echo Time Selection

The choice of TE involves a trade-off:

| Longer TE | Shorter TE |
|-----------|------------|
| Larger phase shift | Smaller phase shift |
| Lower SNR | Higher SNR |
| More T2* decay | Less T2* decay |
| Better temperature sensitivity | More robust signal |

**Recommendation**: TE ~ 10-20 ms at 1.5T-3T provides a good balance.

## Complete Example: Thermal Ablation Monitoring

```python
import numpy as np
from qmri.thermometry import prf

# Acquisition parameters
te = 0.012  # 12 ms
b0 = 3.0    # 3 Tesla

# Simulate a focal heating pattern
x = np.linspace(-32, 32, 128)
y = np.linspace(-32, 32, 128)
X, Y = np.meshgrid(x, y)

# Gaussian heating pattern (focal ablation)
sigma = 5  # mm
peak_temp_rise = 30  # °C
temp_true = peak_temp_rise * np.exp(-(X**2 + Y**2) / (2 * sigma**2))

# Calculate expected phase shift
phase_shift_true = prf.signal_phase_shift(
    temperature_change=temp_true,
    echo_time=te,
    magnetic_field=b0
)

# Add noise (typical phase noise ~0.05 rad)
noise_std = 0.05
phase_shift_noisy = phase_shift_true + np.random.normal(0, noise_std, phase_shift_true.shape)

# Recover temperature
result = prf.calculate_temperature(
    phase_difference=phase_shift_noisy,
    echo_time=te,
    magnetic_field=b0,
    baseline_temperature=37.0
)

# Calculate statistics
temp_recovered = result.temperature_change
max_temp = np.max(temp_recovered)
max_true = np.max(temp_true)

print(f"Peak temperature rise:")
print(f"  True: {max_true:.1f} °C")
print(f"  Measured: {max_temp:.1f} °C")
print(f"  Error: {max_temp - max_true:+.1f} °C")

# Calculate temperature uncertainty from phase noise
# dT/dphi = 1 / (gamma * alpha * B0 * TE)
temp_uncertainty = noise_std / (2 * np.pi * 42.58e6 * (-0.01e-6) * b0 * te)
print(f"Temperature uncertainty (1 SD): ~{abs(temp_uncertainty):.1f} °C")
```

## Temperature Sensitivity Analysis

```python
import numpy as np
from qmri.thermometry import prf

# Compare sensitivity at different field strengths and echo times
field_strengths = [1.5, 3.0, 7.0]  # Tesla
echo_times = [0.010, 0.015, 0.020]  # seconds

print("Phase shift (degrees) for 10°C temperature change:")
print("-" * 50)
print(f"{'TE (ms)':<10}", end="")
for b0 in field_strengths:
    print(f"{b0:.1f}T{'':<8}", end="")
print()

for te in echo_times:
    print(f"{te*1000:<10.0f}", end="")
    for b0 in field_strengths:
        phi = prf.signal_phase_shift(
            temperature_change=10.0,
            echo_time=te,
            magnetic_field=b0
        )
        print(f"{np.degrees(phi):<12.1f}", end="")
    print()
```

## Best Practices

### Acquisition

1. **Use gradient echo sequences** (spoiled GRE recommended).

2. **Select appropriate TE**: 10-20 ms provides good sensitivity.

3. **Acquire fat-suppressed or water-selective images** if possible.

4. **Include reference regions** (unheated tissue or fat) for drift correction.

5. **Use fast imaging** for real-time monitoring (EPI, spiral).

### Processing

1. **Always correct for field drift** using reference regions.

2. **Apply spatial filtering** to reduce noise (but preserves edges).

3. **Use phase unwrapping** for large temperature changes.

4. **Mask regions with low SNR** (typically where magnitude < threshold).

5. **Monitor for motion** and re-register if necessary.

### Quality Control

1. **Verify baseline stability** before heating.

2. **Check reference region temperatures** remain constant.

3. **Monitor for phase wrapping** in regions of rapid temperature change.

4. **Validate with fibre optic thermometry** when possible.

## Typical Temperature Sensitivity

At 3T with TE = 15 ms:

- Phase shift: ~1.2 deg/degC
- With phase noise of 5 deg: Temperature uncertainty ~4degC
- With phase noise of 1 deg: Temperature uncertainty ~0.8degC

## References

1. Ishihara, Y., et al. "A precise and fast temperature mapping using water proton chemical shift." MRM 34(6):814-823, 1995.

2. Rieke, V. and Butts Pauly, K. "MR thermometry." J Magn Reson Imaging 27(2):376-390, 2008.

3. De Poorter, J., et al. "Noninvasive MRI thermometry with the proton resonance frequency method: study of susceptibility effects." MRM 34(3):359-367, 1995.

4. Quesson, B., et al. "Magnetic resonance temperature imaging for guidance of thermotherapy." J Magn Reson Imaging 12(4):525-533, 2000.
