r"""Multi-echo dual-resonance thermometry for ethylene glycol phantoms.

This module provides functions for MR thermometry using the dual-resonance
model, designed for ethylene glycol phantom calibration and validation.

Theory:
    The dual-resonance model describes the multi-echo magnitude signal from
    a sample containing two chemical species with different resonance frequencies
    (e.g., the CH₂ and OH groups in ethylene glycol).

    The signal model is:

    $$S(t) = \sqrt{A_1^2 e^{-2R_{2,1}^* t} + A_2^2 e^{-2R_{2,2}^* t}
           + 2 A_1 A_2 e^{-(R_{2,1}^* + R_{2,2}^*) t}
           \cos(2\pi \Delta f_{12} t + \Delta\phi_{12})}$$

    where:

    - $A_1, A_2$ are the amplitudes of the two resonance peaks
    - $R_{2,1}^*, R_{2,2}^*$ are the R2* relaxation rates (1/s)
    - $\Delta f_{12}$ is the frequency difference between the peaks (Hz)
    - $\Delta\phi_{12}$ is the initial phase difference (radians)

    For ethylene glycol, the frequency difference is related to temperature by:

    $$T[°C] = 193.35 - 1.02 \times 10^8 \cdot \frac{|\Delta f_{12}|}{f_0}$$

    where $f_0 = \gamma B_0$ is the scanner's proton centre frequency in Hz.

Field strength and centre frequency:
    The calibration needs the *actual* centre frequency, not the nominal field
    strength. Pass the scanner centre frequency (DICOM ``ImagingFrequency``,
    tag (0018,0084), in MHz) as ``imaging_frequency_mhz`` where it is known;
    it is the recommended input, because no gyromagnetic ratio is then needed.
    ``magnetic_field_tesla`` is kept for compatibility. For example, a Siemens
    "3 T" scanner runs at about 2.89 T (an ``ImagingFrequency`` of about
    123.2 MHz). Passing the nominal 3.0 T reads ethylene glycol warm: on one
    UK Biobank Siemens data set (2025-10-17) the reading was 18.9 °C with
    3.0 T and 12.6 °C with the centre frequency, about 6 °C apart. The size of
    the error depends on the scanner and on the temperature, so treat that
    figure as an observed example, not as a constant correction.

Uncertainty:
    ``method="bootstrap"`` estimates the uncertainty with a residual bootstrap
    over the fixed echo times (see :func:`fit_multiecho_thermometry`), and
    refits every resample from the single fit's parameters.

    Release v0.1.0 resampled echoes and refitted each resample from scratch.
    With evenly spaced echoes the magnitude signal cannot tell a beat at Δf
    from one at 1/ΔTE - Δf (the free phase absorbs the difference), on the
    full train and on every subset of it. The beat sits near the Nyquist
    frequency of a typical train (about 215 Hz for a phantom at 15 °C on a
    scanner at 123.2 MHz, against 231 Hz for a 2.16 ms spacing), where both
    branches are plausible, so a fresh fit sometimes lands on the other
    branch. Such a resample has an R² near 1, passes the R² filter, and
    enters the mean and SD: one resample in 200 on the alias raised the plain
    SD from about 0.09 °C to 1.89 °C in the user guide's example. Duplicating
    and dropping echoes can also open further aliases on the sub-grid that a
    resample keeps, but that needs extreme draws.

    Because each residual resample is refitted from the single fit, the
    reported uncertainty is the noise within whichever branch the single fit
    chose. It cannot reveal that the single fit is on the wrong branch.

What ``temperature_uncertainty`` covers:
    Every ``temperature_uncertainty`` this module reports is the **fit
    (statistical) component** only: the spread of the temperature caused by
    the noise in the fitted signal, as the fit or the bootstrap sees it. It is
    a Type A evaluation (GUM, JCGM 100:2008, 2.3.2 and 4.2 [12]) of one input,
    not the combined standard uncertainty of the temperature (GUM 2.3.4 and
    7.2.1). It excludes:

    - the uncertainty of the calibration relation itself: [2] gives none for
      its coefficients, and its ±0.5 K is agreement with Van Geet, not an
      uncertainty;
    - the uncertainty of the centre frequency f0 (``ImagingFrequency``), or
      of the field strength when B0 is passed instead;
    - partial volume, and any signal in the region other than the two
      ethylene glycol resonances;
    - the water content of the ethylene glycol, whose effect on the relation
      is unknown (see "Limits of the calibration" below).

    Under model error the bootstrap value also contains the misfit, but it
    does not estimate the bias that the misfit causes (see
    :func:`fit_multiecho_thermometry`). A combined uncertainty for a reported
    phantom temperature needs a full budget that adds these components; it
    belongs to the application that reports the temperature (for example a
    phantom QA pipeline), not to this fit.

Aliasing of the beat frequency:
    Only the magnitude is fitted, and the phase offset $\Delta\phi$ is free.
    If the echo times all lie on a grid $t_n = t_0 + m_n g$, then for any
    integer $k$ the frequency $\Delta f' = k/g \pm \Delta f$ with the phase
    $\Delta\phi' = \pm\Delta\phi - 2\pi k t_0 / g$ gives
    $\cos(2\pi \Delta f' t_n + \Delta\phi') = \cos(2\pi \Delta f t_n +
    \Delta\phi)$ at every echo, so the two fits have exactly the same
    residuals. The data cannot tell them apart; only prior knowledge can.
    The frequencies are folded at multiples of $1/(2g)$, so the beat is
    identifiable only within $[0, 1/(2g)]$, the Nyquist band of the grid.

    - Evenly spaced echoes (one train, spacing $\Delta TE$): $g = \Delta TE$,
      and the band is the usual Nyquist band $[0, 1/(2\Delta TE)]$. With
      32 echoes from 1.0 ms at 2.16 ms (231.5 Hz) and a 215.4 Hz beat
      (15 °C at 123.2 MHz), the alias 1/ΔTE − Δf = 247.6 Hz reads −11.6 °C
      and fits equally well.
    - Two interleaved trains offset by half a spacing: the combined echo
      times are evenly spaced at $\Delta TE/2$, so the band doubles to
      $[0, 1/\Delta TE]$. At $k/\Delta TE$ with $k$ odd the two trains see
      the beat in antiphase, so that alias is broken.
    - In general the alias period $s$ is found from the sampling window
      $W(s) = |\frac{1}{N}\sum_n e^{2\pi i s t_n}|$: a shift of the beat by
      $s$ leaves all echoes in phase with each other exactly when
      $W(s) = 1$. The smallest $s > 0$ beyond the central lobe with
      $W(s) \geq 0.9$ is taken as the alias period, and is refined to the
      best-fitting grid spacing $g = 1/s$. A threshold below 1 also catches
      near-grids (for example rounded echo times, or two trains offset by a
      small fraction of a spacing) whose alias fits almost as well; it
      errs towards the narrower band. Echo times with no such $s$ below
      2000 Hz (irregular sampling) have no exact alias; the fit keeps its
      former 0–1000 Hz bound there.

    Two constraints use this:

    - ``plausible_temperature_range`` (default
      :data:`DEFAULT_PLAUSIBLE_TEMPERATURE_RANGE`, 273–416 K, the range for
      which [2] gives the calibration, also stated by [3]) is converted to a
      Δf band through the calibration and the centre frequency, and the fit
      is bounded to it. ``None`` switches it off, and the fit is bounded to the
      identifiable band $[0, 1/(2g)]$ instead.
    - Every fit is checked for an alias it cannot exclude. If an alias of the
      fitted Δf lies inside the band (possible when the band crosses a fold,
      for example a phantom near 0 °C at 123.2 MHz with 2.16 ms spacing,
      where the 0 °C end of the default band, about 233.7 Hz, lies above the
      231.5 Hz Nyquist frequency), or if the fitted Δf is close to a fold,
      the result sets ``alias_ambiguous`` and gives the other candidate in
      ``alias_temperature``. Close means within
      :data:`ALIAS_AMBIGUITY_SIGMAS` standard uncertainties, or closer than
      half the frequency resolution of the echo train, 1 / (2 × span): the
      beat and its mirror image are then less than one cycle over the train
      apart, the beat shows only as a slow modulation that the fit confounds
      with R2* decay, and the covariance uncertainty understates the error.
      For the 2.16 ms train above (span 67 ms) that is within 7.5 Hz of
      231.5 Hz, below about 8 °C at 123.2 MHz.

    What an ambiguous result reports is set by :data:`AMBIGUOUS_RESULT_POLICY`
    (proposed for team review): the candidate nearer
    ``expected_temperature_celsius`` if given; else the fitted branch if the
    plausible range excludes the alternative; else no temperature (NaN), with
    both candidates in ``candidate_temperatures``. A fit that ends at a bound
    of the range sets ``df_at_bound``: a range that excludes the truth returns
    its bound, not the truth. Every flagged result emits a
    :class:`ThermometryResultWarning`.

    The sampling argument above is ours, from the signal model; it is
    checked by the tests rather than taken from the references. The band
    detection has been run on real echo times from two sites: a single
    2.156 ms train gives the expected 231.9 Hz band; a four-train Philips set
    is classed as irregular (0-1000 Hz); and a UK Biobank pair offset by 0.374
    of a spacing is classed as a near-grid with a 629.8 Hz band, which the
    default range (61-234 Hz at 123.26 MHz) overrides.

References:
    .. [1] Sprinkhuizen, S.M., Bakker, C.J.G. and Bartels, L.W. (2010),
           Absolute MR thermometry using time-domain analysis of multi-gradient-echo
           magnitude images. Magn. Reson. Med., 64: 239-248.
           https://doi.org/10.1002/mrm.22429
           The method implemented here. Its Eq. 2 (p. 240) is the form of the
           calibration used here, T[°C] = 193.35 - 1.02e8 * df / (gamma * B0),
           for the hydroxyl-methylene frequency difference of ethylene glycol,
           and it cites [2] for it.

    .. [2] Ammann, C., Meier, P. and Merbach, A.E. (1982), A simple multinuclear
           NMR thermometer. J. Magn. Reson., 46: 319-321.
           https://doi.org/10.1016/0022-2364(82)90147-0
           The source of the calibration (p. 321): "T (K) (ethylene glycol) =
           466.5 - 102.00 dd, between 273 and 416 K", with dd the chemical-shift
           difference in ppm. Since 466.5 K = 193.35 °C and 102.00 per ppm is
           1.02e8 per unit df / f0, the form in [1] is the same relation. Its
           ±0.2 K (p. 319) is the reproducibility of its reference
           thermometer (a Pt-100 sensor in an NMR tube) with the sample
           rotating, ±1 K without rotation; it is not an accuracy of the
           ethylene glycol calibration. It reports agreement to within
           ±0.5 K with Van Geet's results (p. 321; its ref. 5 is Van Geet
           1970, not [4]), but no uncertainty for the coefficients. It does
           not name the two resonances; [1] and [3] do (hydroxyl and
           methylene). It cites Raiford, Fisk and Becker,
           Anal. Chem. 51: 2050-2051 (1979) only among earlier calibration
           equations; that earlier calibration has not been checked here.

    .. [3] Spees, W.M., Song, S.-K., Garbow, J.R., Neil, J.J. and Ackerman, J.J.H.
           (2012), Use of ethylene glycol to evaluate gradient performance in
           gradient-intensive diffusion MR sequences. Magn. Reson. Med., 68:
           319-324. https://doi.org/10.1002/mrm.23201
           States the same relation as T(K) = 466.5 - 102.00 * (dv / v0 * 1e6),
           with v0 the 1H resonance frequency in the magnet, and attributes it
           to [2]. Its samples were anhydrous ethylene glycol of at least 99.8 %
           purity. It also states, citing [4] and [2], that "Over the range from
           273 to 416 K, this NMR chemical-shift thermometer is well-characterized
           and accurately measures temperature to within ± 0.5 °C"; the range is
           given first-hand by [2], which is the source of the default plausible
           range.

    .. [4] Van Geet, A.L. (1968), Calibration of the methanol and glycol nuclear
           magnetic resonance thermometers with a static thermistor probe.
           Analytical Chemistry 40(14): 2227-2229.
           https://doi.org/10.1021/ac50158a064
           An independent glycol calibration (p. 2228, Eq. 4): T = 466.0 -
           1.694 |dv|, dv in Hz on a 60 MHz spectrometer, 310-410 K, fit error
           0.3 K. Taking the spectrometer as 60 MHz, it lies within about
           0.3 K of [2] over that range, the largest difference being 0.30 K
           at 410 K (our arithmetic, not a statement of either paper).

    .. [5] Fox, J. and Weisberg, S. (2018), Bootstrapping Regression Models in R.
           Appendix to An R Companion to Applied Regression, 3rd ed., §3.4.
           Residual (fixed-x) against case (random-x) resampling, and the
           centred, leverage-adjusted residuals e / sqrt(1 - h) - mean of its
           residual method (after Davison and Hinkley 1997, Alg. 6.3), which
           is the residual scheme used here. Its caveat, in full: "if the
           model is incorrectly specified — for example, if there is
           unmodeled nonlinearity, non-constant error variance, or outliers —
           these characteristics will not carry over into the resampled data
           sets. For this reason, it may be preferable to perform random-x
           resampling even when it makes sense to think of the model matrix
           as fixed." This module does not follow that recommendation; see
           :func:`fit_multiecho_thermometry` for why, and for what the
           residual bootstrap reports under model error.

    .. [6] Shalizi, C.R. (2011), The Bootstrap. Lecture notes, 36-402 Advanced
           Data Analysis, Carnegie Mellon University. Resampling residuals with
           the design held fixed.

    .. [7] Cameron, A.C., Gelbach, J.B. and Miller, D.L. (2007), Bootstrap-based
           improvements for inference with clustered errors. NBER Technical
           Working Paper 344. https://doi.org/10.3386/t0344 (published in
           Rev. Econ. Stat. 90(3): 414-427, 2008; the working paper is the
           version read). Uses Rademacher weights (+1 or -1, each with
           probability 0.5), applied per cluster, and calls them by that name
           (§3.2); its footnote 8 credits Davidson and Flachaire (2001) for
           support of these weights when the errors are asymmetric. ±1
           weights are older: [9] §7(i) already uses them.

    .. [8] Freedman, D.A. (1981), Bootstrapping regression models. Ann. Stat.,
           9(6): 1218-1228. https://doi.org/10.1214/aos/1176345638
           In the regression model the design is fixed and the errors are
           homoscedastic, and "it is appropriate to resample the centered
           residuals" (p. 1220); without centring "the bootstrap will usually
           fail". It treats linear least squares only, with p fixed and n
           large (p. 1218); here n is the number of echoes (32 in the tests)
           and p = 6, so its results are a guide, not a guarantee.

    .. [9] Wu, C.F.J. (1986), Jackknife, bootstrap and other resampling methods
           in regression analysis. Ann. Stat., 14(4): 1261-1295.
           https://doi.org/10.1214/aos/1176350142
           Shows that the plain residual bootstrap (which normalises the
           residuals by (1 - k/n)^(1/2), not by each leverage) is biased and
           inconsistent for heteroscedastic errors (§2), and proposes (§7)
           resampling y* = fitted + r t* / sqrt(1 - w), with w the leverage
           and t* of mean 0 and variance 1, which keeps each residual at its
           own observation and is robust to heteroscedasticity. Linear
           models. Of its §7(i) ±1 weights it notes that they "seem to assume
           the symmetry of the underlying errors".

    .. [10] Mammen, E. (1993), Bootstrap and wild bootstrap for high dimensional
            linear models. Ann. Stat., 21(1): 255-285.
            https://doi.org/10.1214/aos/1176349025
            Names the "wild bootstrap" (p. 257) and proves its consistency for
            linear models with a random design, (X, Y) pairs drawn i.i.d.
            (Theorem 1, p. 259). Its two-point weights are not the ones used
            here; see [7].

    .. [11] Rousseeuw, P.J. and Croux, C. (1993), Alternatives to the median
            absolute deviation. J. Am. Stat. Assoc., 88(424): 1273-1283.
            https://doi.org/10.1080/01621459.1993.10476408
            For the MAD to be consistent for the standard deviation of a
            Gaussian, "we need to set b = 1.4826" (p. 1273). The MAD has a Gaussian
            efficiency of 37 %, so at n_bootstrap = 100 the reported spread
            itself has a relative standard error of about sqrt(1.36 / 100),
            about 12 % (our arithmetic); n_bootstrap = 400 gives about 6 %.

    .. [12] JCGM 100:2008, Evaluation of measurement data - Guide to the
            expression of uncertainty in measurement (GUM). Standard
            uncertainty (2.3.1), Type A evaluation (2.3.2, 4.2), combined
            standard uncertainty (2.3.4) and reporting it (7.2.1).

    .. [13] JCGM 101:2008, GUM Supplement 1, Propagation of distributions
            using a Monte Carlo method. Takes the plain standard deviation of
            the Monte Carlo values as the standard uncertainty (7.6).

    Limits of the calibration: neither [2] nor [4] states the sample
    composition (neat or diluted ethylene glycol, or its water content), and
    [1] does not state the water content of its sample. Ethylene glycol is
    hygroscopic ([3]), and we have no source for the effect of water content
    on the relation, so the error for a phantom whose glycol has taken up
    water is unknown.

    How the bootstrap uses these sources: the residual scheme resamples
    centred residuals with the echo times held fixed, as [8] does for linear
    regression (see also [5] and [6]); applying it to this nonlinear fit, with
    leverages from the Jacobian at the fit, is our extension. For the residual
    scheme the residuals are divided by sqrt(1 - h) and then centred, as in
    [5] (Davison and Hinkley's Alg. 6.3); the wild scheme's r / sqrt(1 - w)
    is that of [9] §7. The wild scheme is the resampling of [9] §7, named the
    wild bootstrap in [10]; it uses Rademacher (±1) weights, as used by [7],
    not the two-point weights of [10], and they meet the mean-0, variance-1
    condition of [9]. The argument that resampling echoes breaks the sampling
    of the beat is ours (see "Uncertainty" above), shown by the regression
    test rather than taken from these sources. 1.4826 * MAD follows [11]; [13]
    would take the plain standard deviation instead (see
    :data:`BOOTSTRAP_SD_RATIO_LIMIT` for why the robust value is reported).
"""

import warnings
from dataclasses import dataclass, replace
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from qmri.constants import GAMMA_H
from qmri.errors.metrics import r_squared as calculate_r_squared
from scipy.optimize import curve_fit
from scipy.signal import lombscargle

__all__ = [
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
    "thermometry_signal_model",
    "calculate_df_from_temperature",
    "calculate_temperature_from_df",
    "calculate_temperature_uncertainty",
    "lsq_fit_thermometry_signal_model",
    "fit_multiecho_thermometry",
    "fit_multiecho_thermometry_image",
    "identifiable_df_band",
]

# Constants
R_SQUARED_THRESHOLD: float = 0.9
"""Default threshold for acceptable fit quality (R² > 0.9)."""

RANDOM_SEED: int = 840275920
"""Fixed seed for reproducibility of bootstrap sampling."""

MAD_TO_SD: float = 1.4826
"""Factor that turns a median absolute deviation into a robust standard deviation.

It is 1 / Φ⁻¹(0.75), so that 1.4826 × MAD equals the standard deviation for
normally distributed values (Rousseeuw and Croux 1993, p. 1273; reference [11]
of the module).
"""

_LEVERAGE_MAX: float = 0.99
"""Upper limit on a leverage value, so that 1 / sqrt(1 - h) stays finite.

A design choice, not taken from a source: any value below 1 keeps the
adjustment finite, and 0.99 caps it at a factor of 10. With 32 echoes and six
parameters the leverages sum to 6 and none comes near the cap
(``test_leverages_sum_to_parameter_count``).
"""

MIN_ECHOES_FIT: int = 6
"""Fewest echoes accepted for a fit: one per parameter of the signal model."""

MIN_ECHOES_BOOTSTRAP: int = 7
"""Fewest echoes accepted for ``method="bootstrap"``.

With only as many echoes as parameters the fit passes through every echo, the
residuals are zero and the bootstrap would report no spread at all.
"""

BOOTSTRAP_SD_RATIO_LIMIT: float = 1.5
"""Plain-to-robust SD ratio above which ``bootstrap_spread_flag`` is set.

The headline bootstrap uncertainty is 1.4826 × MAD, which is robust to a tail
of resamples on another alias branch; GUM Supplement 1 (7.6, reference [13]
of the module) would take the plain SD. For a Gaussian bulk the two agree, so
a plain SD more than 1.5 times the robust one shows a tail the robust value
hides. The limit is a design choice; at n_bootstrap = 100 the ratio of the two
estimates scatters by roughly ±15 % on well-behaved data, well inside it.
"""

BOOTSTRAP_REJECTED_LIMIT: float = 0.1
"""Rejected fraction above which ``bootstrap_spread_flag`` is set.

More than 10 % of resamples failing the fit or the R² threshold means the
spread was summarised over a selected subset. A design choice.
"""

BootstrapScheme = Literal["residual", "wild"]
"""How :func:`fit_multiecho_thermometry` forms each bootstrap resample.

Both schemes keep the measured echo times and add resampled residuals of the
single best fit to its fitted signal.

- ``"residual"`` (default): draw the centred, leverage-adjusted residuals
  with replacement. Assumes the noise has the same spread at every echo.
- ``"wild"``: multiply each echo's leverage-adjusted residual by a random
  sign (Rademacher weights). Keeps each residual at its own echo, so it
  tolerates noise whose spread changes along the echo train. Random signs
  assume the noise at each echo is symmetric about zero (Wu 1986 §7(i),
  reference [9] of the module). Magnitude noise at low SNR (Rician, near the
  noise floor in late echoes) is not symmetric.

Both schemes assume the signal model is right. Under model error they treat
the misfit as noise (see :func:`fit_multiecho_thermometry`).
"""

_DF_UPPER_BOUND: float = 1000.0
"""Upper bound on the fitted frequency difference (Hz)."""

_DEFAULT_DF_GUESS: float = 100.0
"""Fallback starting value for the frequency difference (Hz)."""

DEFAULT_PLAUSIBLE_TEMPERATURE_RANGE: tuple[float, float] = (
    273.0 - 273.15,
    416.0 - 273.15,
)
"""Default plausible temperature range (°C): 273-416 K, about 0 to 143 °C.

The range for which Ammann et al. 1982 give the ethylene glycol calibration,
"between 273 and 416 K" (p. 321; reference [2] of the module). Spees et al.
2012 ([3]) also state it, citing Van Geet 1968 ([4]) and [2]. The
beat-frequency fit is bounded to the corresponding Δf band.

This is an outer validity limit of the calibration, not an expected phantom
temperature. A scanner phantom is far more tightly constrained (typically
room temperature, give or take a few degrees). With this default, protocols
whose identifiable band straddles a fold inside the range (for example a
single 2.5 ms train at 123.2 MHz) flag every room-temperature result as
ambiguous. Pipelines that know the site (for example SPIRIT QA and
vial-readout) should pass a site range, ``expected_temperature_celsius``, or
both.
"""

ALIAS_AMBIGUITY_SIGMAS: float = 2.0
"""Distance from a fold, in standard uncertainties of Δf, that flags an alias.

When the fitted Δf lies within this many standard uncertainties of a folding
frequency (a multiple of the Nyquist frequency of the echo-time grid), noise
alone could have carried the beat across the fold, and the result sets
``alias_ambiguous``. The flag is also set, whatever the uncertainty, when
the fitted Δf is within half the frequency resolution of the echo train,
1 / (2 × span), of a fold; see the module notes on aliasing.

A design choice, not taken from a source: 2 standard uncertainties is a
conventional "could be noise" distance (about 95 % for a normal error). It is
pinned by ``test_noise_test_flags_a_wide_uncertainty``; the resolution test
by ``test_flag_fires_near_nyquist`` and ``test_flag_stays_clear_far_from_nyquist``.
"""

AMBIGUOUS_RESULT_POLICY: Literal["withhold", "report_fit"] = "withhold"
"""What to report as ``temperature`` when an ambiguity is not resolved.

**Proposed for team review; switch to ``"report_fit"`` to revert.** When
``alias_ambiguous`` is set and neither ``expected_temperature_celsius`` nor
the plausible range excludes the competing candidate:

- ``"withhold"`` (default): ``temperature`` is NaN. Both candidates are in
  ``candidate_temperatures``, the fitted branch stays in
  ``fitted_temperature``, and a :class:`ThermometryResultWarning` is emitted.
- ``"report_fit"``: ``temperature`` is the branch the optimiser found (the
  behaviour before this switch), still flagged and warned.

An expected temperature, or a range that excludes the other candidate,
resolves the ambiguity under either setting. The value is read when a fit
runs, so it can be changed at run time
(``qmri.thermometry.multiecho.AMBIGUOUS_RESULT_POLICY = "report_fit"``).
"""

DF_AT_BOUND_RELATIVE_TOLERANCE: float = 1e-4
"""Distance from an end of the Δf band, as a fraction of its width, that counts
as "at the bound" for ``df_at_bound``.

A design choice: the bounded optimiser stops within about 1e-8 of an active
bound, so 1e-4 of the band (0.017 Hz, about 0.014 °C, for the default band
at 123.2 MHz) catches a fit pinned at the bound without catching a fit that
merely lies near it. Pinned by ``TestRangeAndFitFlags``.
"""


class ThermometryResultWarning(UserWarning):
    """A thermometry result is flagged: ambiguous, range-limited or poor.

    Emitted by :func:`fit_multiecho_thermometry` and
    :func:`fit_multiecho_thermometry_image` when a result sets any of
    ``alias_ambiguous``, ``df_at_bound``, ``r_squared_below_threshold`` or
    ``bootstrap_spread_flag``. Filter it with :mod:`warnings` to silence it;
    the flags stay on the result.
    """


_ABSOLUTE_ZERO_CELSIUS: float = -273.15
"""Absolute zero in °C; the lowest temperature a plausible range may start at."""

_CALIBRATION_ZERO_DF_CELSIUS: float = 193.35
"""Temperature (°C) at which the calibration gives Δf = 0."""

_ALIAS_WINDOW_THRESHOLD: float = 0.9
"""Sampling-window value |W(s)| at or above which a shift s counts as an alias.

A design choice, not taken from a source: 1 would accept only exact grids;
0.9 also accepts near-grids (rounded echo times, two trains offset by a small
fraction of a spacing) whose alias fits almost as well, and errs towards the
narrower band. Pinned by ``TestIdentifiableBand`` (even spacing, half-offset
interleave, a small offset that keeps the single-train band, rounding).
Checked so far only on synthetic echo times.
"""

_DUPLICATE_ECHO_TIME_S: float = 1e-6
"""Echo times closer than this (seconds) are treated as the same echo time."""

DfInitMethod = Literal["multistart", "fixed", "lombscargle"]
"""Strategy for choosing the frequency-difference starting value of the fit.

- ``"multistart"`` (default): fit from both the fixed default and the
  data-driven Lomb-Scargle estimate, and keep the highest-R² result. Most
  robust against frequency aliasing.
- ``"fixed"``: a single fit from the fixed default starting value
  (:data:`_DEFAULT_DF_GUESS`). Cheapest; can alias on cold phantoms.
- ``"lombscargle"``: a single fit seeded from the Lomb-Scargle estimate,
  falling back to the fixed default when no estimate can be made.
"""


def thermometry_signal_model(
    t: NDArray[np.floating],
    amplitude_1: float,
    amplitude_2: float,
    r2star_1: float,
    r2star_2: float,
    df: float | NDArray[np.floating],
    dphi_deg: float,
) -> NDArray[np.floating]:
    r"""Calculate the dual-resonance signal at time t.

    Implements the signal model equation:

    $$S(t) = \sqrt{A_1^2 e^{-2R_{2,1}^* t} + A_2^2 e^{-2R_{2,2}^* t}
           + 2 A_1 A_2 e^{-(R_{2,1}^* + R_{2,2}^*) t}
           \cos(2\pi \Delta f t + \Delta\phi)}$$

    Args:
        t: Echo times in seconds.
        amplitude_1: Amplitude of the first signal component.
        amplitude_2: Amplitude of the second signal component.
        r2star_1: R2* relaxation rate of the first component (1/s).
        r2star_2: R2* relaxation rate of the second component (1/s).
        df: Frequency difference between the two components (Hz).
        dphi_deg: Phase difference between the components (degrees).

    Returns:
        Signal magnitude at each echo time.

    Example:
        ```python
        import numpy as np
        from qmri.thermometry.multiecho import thermometry_signal_model

        echo_times = np.linspace(0.001, 0.024, 24)
        signal = thermometry_signal_model(
            t=echo_times,
            amplitude_1=1.0,
            amplitude_2=0.5,
            r2star_1=50.0,
            r2star_2=100.0,
            df=200.0,
            dphi_deg=45.0,
        )
        ```
    """
    dphi_rad = np.deg2rad(dphi_deg)
    radicand: NDArray[np.float64] = (
        amplitude_1**2 * np.exp(-2 * r2star_1 * t)
        + amplitude_2**2 * np.exp(-2 * r2star_2 * t)
        + 2
        * amplitude_1
        * amplitude_2
        * np.exp(-(r2star_1 + r2star_2) * t)
        * np.cos(2 * np.pi * df * t + dphi_rad)
    )
    # Prevent negative values under the square root
    radicand = np.maximum(radicand, 0)
    return np.sqrt(radicand)


def _centre_frequency_hz(
    magnetic_field_tesla: float | None,
    imaging_frequency_mhz: float | None,
) -> float:
    """Return the proton centre frequency f0 = γB0 in Hz.

    Exactly one of the two inputs must be given. The centre frequency is taken
    directly when given; otherwise it is computed from the field strength with
    :data:`qmri.constants.GAMMA_H`.

    Args:
        magnetic_field_tesla: Magnetic field strength B0 in tesla, or ``None``.
        imaging_frequency_mhz: Scanner centre frequency in MHz (DICOM
            ``ImagingFrequency``), or ``None``.

    Returns:
        The centre frequency in Hz.

    Raises:
        ValueError: If both or neither input is given, or if the resulting
            frequency is not a finite positive number.
    """
    if (magnetic_field_tesla is None) == (imaging_frequency_mhz is None):
        msg = "Give exactly one of magnetic_field_tesla or imaging_frequency_mhz."
        raise ValueError(msg)
    if imaging_frequency_mhz is not None:
        centre_frequency_hz = float(imaging_frequency_mhz) * 1e6
    else:
        assert magnetic_field_tesla is not None  # guaranteed by the check above
        centre_frequency_hz = GAMMA_H * float(magnetic_field_tesla)
    if not np.isfinite(centre_frequency_hz) or centre_frequency_hz <= 0:
        msg = (
            "The centre frequency must be a finite positive number, got "
            f"{centre_frequency_hz} Hz."
        )
        raise ValueError(msg)
    return centre_frequency_hz


def calculate_df_from_temperature(
    temperature_celsius: float | NDArray[np.floating],
    magnetic_field_tesla: float | None = None,
    *,
    imaging_frequency_mhz: float | None = None,
) -> float | NDArray[np.floating]:
    r"""Calculate frequency difference from temperature for ethylene glycol.

    Uses the empirical relationship:

    $$\Delta f = \frac{(193.35 - T) \cdot f_0}{1.02 \times 10^8}$$

    where $f_0 = \gamma B_0$ is the centre frequency in Hz. This relationship
    is specific to ethylene glycol and should not be used for other substances
    without recalibration.

    The relation is that of Ammann et al. 1982 ([2] in the module
    references), stated for 273-416 K, in the form given by Sprinkhuizen
    et al. 2010 ([1]). See the module references for its limits.

    Args:
        temperature_celsius: Temperature in degrees Celsius.
        magnetic_field_tesla: Magnetic field strength in tesla. Give this or
            ``imaging_frequency_mhz``, not both.
        imaging_frequency_mhz: Scanner centre frequency in MHz (DICOM
            ``ImagingFrequency``). Recommended over ``magnetic_field_tesla``;
            see the module notes on field strength.

    Returns:
        Frequency difference in Hz.

    Raises:
        ValueError: If both or neither of ``magnetic_field_tesla`` and
            ``imaging_frequency_mhz`` are given, or the frequency is not positive.

    Example:
        ```python
        from qmri.thermometry.multiecho import calculate_df_from_temperature

        # At 37°C on a scanner with a centre frequency of 123.2 MHz
        df = calculate_df_from_temperature(37.0, imaging_frequency_mhz=123.2)
        print(f"Frequency difference: {df:.1f} Hz")
        ```
    """
    centre_frequency_hz = _centre_frequency_hz(
        magnetic_field_tesla, imaging_frequency_mhz
    )
    return ((193.35 - temperature_celsius) * centre_frequency_hz) / 1.02e8


def calculate_temperature_from_df(
    df: float | NDArray[np.floating],
    magnetic_field_tesla: float | None = None,
    *,
    imaging_frequency_mhz: float | None = None,
) -> float | NDArray[np.floating]:
    r"""Calculate temperature from frequency difference for ethylene glycol.

    Uses the empirical relationship:

    $$T[°C] = 193.35 - \frac{1.02 \times 10^8 \cdot |\Delta f|}{f_0}$$

    where $f_0 = \gamma B_0$ is the centre frequency in Hz. Since $\gamma B_0$
    is the centre frequency, no gyromagnetic ratio is needed when
    ``imaging_frequency_mhz`` is given. This relationship is specific to
    ethylene glycol and should not be used for other substances without
    recalibration.

    A Siemens "3 T" scanner runs at about 2.89 T (about 123.2 MHz); passing
    the nominal 3.0 T instead reads ethylene glycol warm (by about 6 °C on one
    UK Biobank data set; see the module notes). Pass ``ImagingFrequency``.

    The relation is that of Ammann et al. 1982 ([2] in the module
    references), stated for 273-416 K, in the form given by Sprinkhuizen
    et al. 2010 ([1]). See the module references for its limits.

    Args:
        df: Frequency difference in Hz.
        magnetic_field_tesla: Magnetic field strength in tesla. Give this or
            ``imaging_frequency_mhz``, not both.
        imaging_frequency_mhz: Scanner centre frequency in MHz (DICOM
            ``ImagingFrequency``). Recommended over ``magnetic_field_tesla``.

    Returns:
        Temperature in degrees Celsius.

    Raises:
        ValueError: If both or neither of ``magnetic_field_tesla`` and
            ``imaging_frequency_mhz`` are given, or the frequency is not positive.

    Example:
        ```python
        from qmri.thermometry.multiecho import calculate_temperature_from_df

        # Convert a 216 Hz frequency difference at a centre frequency of 123.2 MHz
        temperature = calculate_temperature_from_df(216.0, imaging_frequency_mhz=123.2)
        print(f"Temperature: {temperature:.1f} °C")
        ```
    """
    centre_frequency_hz = _centre_frequency_hz(
        magnetic_field_tesla, imaging_frequency_mhz
    )
    return 193.35 - (1.02e8 * np.abs(df)) / centre_frequency_hz


def calculate_temperature_uncertainty(
    df_uncertainty: float,
    magnetic_field_tesla: float | None = None,
    *,
    imaging_frequency_mhz: float | None = None,
) -> float:
    r"""Calculate temperature uncertainty from frequency difference uncertainty.

    Uses uncertainty propagation:

    $$u(T) = \frac{1.02 \times 10^8 \cdot u(\Delta f)}{f_0}$$

    where $f_0 = \gamma B_0$ is the centre frequency in Hz.

    Args:
        df_uncertainty: Uncertainty in frequency difference (Hz).
        magnetic_field_tesla: Magnetic field strength in tesla. Give this or
            ``imaging_frequency_mhz``, not both.
        imaging_frequency_mhz: Scanner centre frequency in MHz (DICOM
            ``ImagingFrequency``). Recommended over ``magnetic_field_tesla``.

    Returns:
        Uncertainty in temperature (°C).

    Raises:
        ValueError: If both or neither of ``magnetic_field_tesla`` and
            ``imaging_frequency_mhz`` are given, or the frequency is not positive.

    Example:
        ```python
        from qmri.thermometry.multiecho import calculate_temperature_uncertainty

        # 1 Hz uncertainty in frequency at a centre frequency of 123.2 MHz
        temp_uncertainty = calculate_temperature_uncertainty(
            1.0, imaging_frequency_mhz=123.2
        )
        print(f"Temperature uncertainty: {temp_uncertainty:.2f} °C")
        ```
    """
    centre_frequency_hz = _centre_frequency_hz(
        magnetic_field_tesla, imaging_frequency_mhz
    )
    return (1.02e8 * df_uncertainty) / centre_frequency_hz


def _check_echo_times(echo_times: NDArray[np.floating], min_echoes: int) -> None:
    """Raise ``ValueError`` for echo times that no fit can use.

    Args:
        echo_times: Echo times in seconds, shape ``(n_echoes,)``.
        min_echoes: Fewest echoes accepted.

    Raises:
        ValueError: If the echo times are not 1D, contain a non-finite value,
            or number fewer than ``min_echoes``.
    """
    if echo_times.ndim != 1:
        msg = f"echo_times must be 1D, got {echo_times.ndim}D."
        raise ValueError(msg)
    if not np.all(np.isfinite(echo_times)):
        msg = "echo_times contains non-finite values (NaN or inf)."
        raise ValueError(msg)
    if echo_times.shape[0] < min_echoes:
        msg = (
            f"At least {min_echoes} echoes are needed, got {echo_times.shape[0]}: "
            f"the signal model has {MIN_ECHOES_FIT} parameters"
            + (
                ", and the bootstrap needs residuals to resample."
                if min_echoes > MIN_ECHOES_FIT
                else "."
            )
        )
        raise ValueError(msg)


def _sampling_window(
    times: NDArray[np.floating], shifts: NDArray[np.floating]
) -> NDArray[np.float64]:
    """Return |mean exp(2πi s t)| over the echo times for each shift s (Hz)."""
    phase = 2.0 * np.pi * np.outer(shifts, times)
    window: NDArray[np.float64] = np.abs(np.mean(np.exp(1j * phase), axis=1))
    return window


def _alias_period_hz(echo_times: NDArray[np.floating]) -> float | None:
    """Return the alias period of the echo-time sampling, or ``None``.

    The alias period is the smallest shift s > 0 (outside the central lobe of
    the sampling window) at which every echo time sees the same phase, so
    that Δf and s ± Δf fit the magnitude data equally well. For evenly spaced
    echoes it is 1 / ΔTE. It is found as the first peak of the sampling
    window that reaches :data:`_ALIAS_WINDOW_THRESHOLD`, and refined by a
    least-squares fit of the echo times to a grid t0 + m g, s = 1 / g. See the
    module notes on aliasing.

    Args:
        echo_times: Echo times in seconds.

    Returns:
        The alias period in Hz, or ``None`` if there are fewer than two
        distinct echo times or no alias period up to twice the Δf upper bound
        (irregular sampling).
    """
    times = np.sort(np.asarray(echo_times, dtype=np.float64).ravel())
    times = times[np.isfinite(times)]
    if times.size < 2:
        return None
    distinct = np.concatenate(([True], np.diff(times) > _DUPLICATE_ECHO_TIME_S))
    offsets = times[distinct] - times[distinct][0]
    if offsets.size < 2:
        return None
    # The window's peaks are about 1 / span wide, so sample it ten times finer.
    step = 0.1 / float(offsets[-1])
    shifts = np.arange(step, 2.0 * _DF_UPPER_BOUND + step, step)
    window = _sampling_window(offsets, shifts)
    below = np.flatnonzero(window < _ALIAS_WINDOW_THRESHOLD)
    if below.size == 0:
        return None
    above = np.flatnonzero(window[below[0] :] >= _ALIAS_WINDOW_THRESHOLD)
    if above.size == 0:
        return None
    start = int(below[0] + above[0])
    end = start
    while end + 1 < window.size and window[end + 1] >= _ALIAS_WINDOW_THRESHOLD:
        end += 1
    peak = start + int(np.argmax(window[start : end + 1]))
    coarse = float(shifts[peak])
    # Refine: least-squares grid spacing for the grid indices at this shift.
    multiples = np.round(offsets * coarse)
    refined = 1.0 / (float(multiples @ offsets) / float(multiples @ multiples))
    if _sampling_window(offsets, np.array([refined]))[0] >= window[peak]:
        return refined
    return coarse


def identifiable_df_band(echo_times: NDArray[np.floating]) -> tuple[float, float]:
    """Return the beat-frequency band the echo times can identify (Hz).

    With echo times on a grid of spacing g, a beat at Δf and its aliases at
    k / g ± Δf fit the magnitude data equally well, so Δf is identifiable
    only within the Nyquist band [0, 1 / (2 g)] (see the module notes on
    aliasing). For evenly spaced echoes this is [0, 1 / (2 ΔTE)]; for two
    trains interleaved by half a spacing, [0, 1 / ΔTE]. Irregular echo times
    with no alias give the fit's general bound, [0, 1000] Hz.

    Args:
        echo_times: Echo times in seconds.

    Returns:
        The (lower, upper) band in Hz; the upper end is at most 1000 Hz.

    Example:
        ```python
        import numpy as np
        from qmri.thermometry.multiecho import identifiable_df_band

        echo_times = 1.0e-3 + 2.16e-3 * np.arange(32)
        print(identifiable_df_band(echo_times))  # (0.0, 231.48...)
        ```
    """
    period = _alias_period_hz(np.asarray(echo_times, dtype=np.float64))
    if period is None:
        return 0.0, _DF_UPPER_BOUND
    return 0.0, min(period / 2.0, _DF_UPPER_BOUND)


def _validate_temperature_range(
    temperature_range: tuple[float, float],
) -> tuple[float, float]:
    """Check a plausible temperature range and return it as two floats.

    Args:
        temperature_range: ``(low, high)`` in °C.

    Returns:
        ``(low, high)`` as floats.

    Raises:
        ValueError: If the range is not a pair of finite numbers with
            low < high, if low is below absolute zero, or if high is at or
            above 193.35 °C, where the calibration gives Δf <= 0.
    """
    try:
        low, high = (float(value) for value in temperature_range)
    except (TypeError, ValueError) as error:
        msg = (
            "plausible_temperature_range must be a (low, high) pair of "
            f"temperatures in °C, got {temperature_range!r}."
        )
        raise ValueError(msg) from error
    if not (np.isfinite(low) and np.isfinite(high)) or low >= high:
        msg = (
            "plausible_temperature_range must be finite with low < high, got "
            f"{temperature_range!r}."
        )
        raise ValueError(msg)
    if low < _ABSOLUTE_ZERO_CELSIUS or high >= _CALIBRATION_ZERO_DF_CELSIUS:
        msg = (
            "plausible_temperature_range must lie between "
            f"{_ABSOLUTE_ZERO_CELSIUS} °C and {_CALIBRATION_ZERO_DF_CELSIUS} °C "
            f"(where the calibration gives Δf = 0), got {temperature_range!r}."
        )
        raise ValueError(msg)
    return low, high


def _df_bounds(
    echo_times: NDArray[np.floating],
    plausible_temperature_range: tuple[float, float] | None,
    centre_frequency_mhz: float,
) -> tuple[float, float]:
    """Return the Δf band (Hz) that the fit is bounded to.

    Args:
        echo_times: Echo times in seconds.
        plausible_temperature_range: ``(low, high)`` in °C, or ``None`` for the
            identifiable band of the echo times.
        centre_frequency_mhz: Scanner centre frequency in MHz.

    Returns:
        ``(lower, upper)`` in Hz. The high temperature gives the lower end.
    """
    if plausible_temperature_range is None:
        return identifiable_df_band(echo_times)
    low, high = _validate_temperature_range(plausible_temperature_range)
    return (
        float(
            calculate_df_from_temperature(
                high, imaging_frequency_mhz=centre_frequency_mhz
            )
        ),
        float(
            calculate_df_from_temperature(
                low, imaging_frequency_mhz=centre_frequency_mhz
            )
        ),
    )


@dataclass(frozen=True)
class _AliasCheck:
    """Outcome of checking a fitted Δf for aliases it cannot exclude.

    Attributes:
        ambiguous: Whether an alias cannot be excluded.
        alternative_df: The competing alias (Hz), or ``None`` without an
            alias period or a finite Δf.
    """

    ambiguous: bool
    alternative_df: float | None


@dataclass(frozen=True)
class _EchoSampling:
    """Sampling properties of the echo times used by the alias check.

    Attributes:
        alias_period: Alias period s (Hz), or ``None`` (irregular sampling).
        span: Last minus first echo time (s).
    """

    alias_period: float | None
    span: float


def _echo_sampling(echo_times: NDArray[np.floating]) -> _EchoSampling:
    """Return the alias period and the span of the echo times."""
    times = np.asarray(echo_times, dtype=np.float64)
    span = float(np.max(times) - np.min(times)) if times.size else 0.0
    return _EchoSampling(_alias_period_hz(times), span)


def _check_alias(
    df: float,
    df_uncertainty: float,
    df_bounds: tuple[float, float],
    sampling: _EchoSampling,
) -> _AliasCheck:
    """Check a fitted Δf against its aliases.

    The aliases of Δf are |k s ± Δf| for integer k, with s the alias period.
    If any of them lies inside the fit's Δf band, the band cannot exclude it:
    the result is ambiguous and the nearest such alias is the alternative.
    Otherwise the alternative is the mirror image of Δf about the nearest
    fold f_k = k s / 2 (k >= 1), 2 f_k - Δf, and the result is ambiguous when
    the distance d from Δf to that fold is small, by either of two tests:

    - noise: d <= :data:`ALIAS_AMBIGUITY_SIGMAS` × ``df_uncertainty``;
    - resolution: the pair, 2 d apart, is closer than the frequency
      resolution of the echo train, 1 / span, so d < 1 / (2 span). Near a
      fold the beat appears in the samples as a slow modulation at d, under
      half a cycle over the train, which the fit confounds with the R2*
      decay. The covariance uncertainty then understates the error, so the
      noise test alone misses it. The factor 1/2 is a design choice (our
      sampling argument, not from a source), pinned by
      ``test_flag_fires_near_nyquist``.

    Args:
        df: Fitted frequency difference (Hz).
        df_uncertainty: Its standard uncertainty (Hz); NaN never flags by
            the noise test.
        df_bounds: The band the fit was bounded to (Hz).
        sampling: Alias period and span of the echo times.

    Returns:
        The ambiguity flag and the alternative Δf.
    """
    alias_period = sampling.alias_period
    if alias_period is None or not np.isfinite(df):
        return _AliasCheck(False, None)
    lower, upper = df_bounds
    tolerance = 1e-9 * alias_period
    n_max = int(np.ceil((upper + df) / alias_period)) + 1
    in_band = [
        candidate
        for k in range(-n_max, n_max + 1)
        for candidate in (abs(k * alias_period + df), abs(k * alias_period - df))
        if abs(candidate - df) > tolerance
        and lower - tolerance <= candidate <= upper + tolerance
    ]
    if in_band:
        return _AliasCheck(True, min(in_band, key=lambda c: abs(c - df)))
    fold_index = max(1, round(2.0 * df / alias_period))
    alternative = fold_index * alias_period - df
    distance_to_fold = abs(df - fold_index * alias_period / 2.0)
    unresolved = sampling.span > 0 and distance_to_fold < 0.5 / sampling.span
    within_noise = distance_to_fold <= ALIAS_AMBIGUITY_SIGMAS * df_uncertainty
    return _AliasCheck(bool(unresolved or within_noise), alternative)


def _fit_bounds(
    max_amplitude: float,
    df_bounds: tuple[float, float] = (0.0, _DF_UPPER_BOUND),
) -> tuple[list[float], list[float]]:
    """Return the (lower, upper) parameter bounds of the signal-model fit.

    Args:
        max_amplitude: Largest signal value, which scales the amplitude bounds.
        df_bounds: ``(lower, upper)`` bounds on the frequency difference (Hz).

    Returns:
        Lower and upper bounds for [A1, A2, R2*1, R2*2, df, dphi_deg].
    """
    lower = [0.0, 0.0, 1e-3, 1e-3, float(df_bounds[0]), -360.0]
    upper = [
        10 * max_amplitude,
        10 * max_amplitude,
        1000.0,
        1000.0,
        float(df_bounds[1]),
        360.0,
    ]
    return lower, upper


def lsq_fit_thermometry_signal_model(
    echo_times: NDArray[np.floating],
    signal_values: NDArray[np.floating],
    initial_guess: list[float],
    *,
    df_bounds: tuple[float, float] | None = None,
) -> tuple[NDArray[np.floating], NDArray[np.floating], float]:
    """Perform least squares fit of the dual-resonance signal model.

    Fits the signal data to the thermometry signal model using
    scipy.optimize.curve_fit with bounded parameters. The returned frequency
    difference lies in ``df_bounds``; by default that is the band the echo
    times can identify (:func:`identifiable_df_band`), so the fit does not
    return an alias above the Nyquist frequency of the echo-time grid.

    The fit is first run with the general bounds (Δf in [0, 1000] Hz, or up
    to the band's upper end if that is higher), so a fit that lands in
    ``df_bounds`` is the same as without them. A fit that lands outside is
    moved into the band: on an echo-time grid, to its exact alias in the
    band (same residuals; see the module notes), polished with Δf bounded to
    the band; otherwise, and as a competing candidate, by a refit with Δf
    bounded to the band from the starting values. The best in-band candidate
    by R² is returned. Starting from the alias avoids the fit sticking at
    the band edge when the data's optimum lies just across a fold.

    Args:
        echo_times: Array of echo times in seconds.
        signal_values: Array of signal values at each echo time.
        initial_guess: Initial parameter estimates
            [amplitude_1, amplitude_2, r2star_1, r2star_2, df, dphi_deg].
        df_bounds: ``(lower, upper)`` bounds on the frequency difference in
            Hz, or ``None`` (default) for :func:`identifiable_df_band`.

    Returns:
        Tuple containing:
            - popt: Optimal parameters [A1, A2, R2*1, R2*2, df, dphi].
            - pcov: Covariance matrix of the parameters.
            - r_squared: Coefficient of determination (R²) of the fit.

    If the fit fails to converge, returns arrays of NaN values.

    Example:
        ```python
        import numpy as np
        from qmri.thermometry.multiecho import (
            thermometry_signal_model,
            lsq_fit_thermometry_signal_model,
        )

        # Generate synthetic data
        echo_times = np.linspace(0.001, 0.024, 24)
        true_params = [1.0, 0.5, 50.0, 100.0, 200.0, 45.0]
        signal = thermometry_signal_model(echo_times, *true_params)

        # Fit the model
        initial_guess = [0.8, 0.4, 40.0, 80.0, 180.0, 30.0]
        popt, pcov, r2 = lsq_fit_thermometry_signal_model(
            echo_times, signal, initial_guess
        )
        print(f"R²: {r2:.4f}")
        ```
    """
    echo_times = np.asarray(echo_times, dtype=np.float64)
    signal_values = np.asarray(signal_values, dtype=np.float64)
    if df_bounds is None:
        df_bounds = identifiable_df_band(echo_times)
    band = (float(df_bounds[0]), float(df_bounds[1]))
    max_signal = float(np.max(signal_values))
    general = (0.0, max(_DF_UPPER_BOUND, band[1]))

    popt, pcov = _curve_fit_or_nan(
        echo_times,
        signal_values,
        [float(value) for value in initial_guess],
        _fit_bounds(max_signal, general),
    )
    if np.all(np.isfinite(popt)) and not _df_in_band(float(popt[4]), band):
        band_bounds = _fit_bounds(max_signal, band)
        starts: list[list[float]] = []
        alias_period = _alias_period_hz(echo_times)
        if alias_period is not None:
            aliased = _alias_params_in_band(
                popt, float(np.min(echo_times)), alias_period, band
            )
            if aliased is not None:
                starts.append(aliased)
        starts.append(
            [
                float(value)
                for value in np.clip(initial_guess, band_bounds[0], band_bounds[1])
            ]
        )
        best: tuple[NDArray[np.floating], NDArray[np.floating], float] | None = None
        for start in starts:
            candidate, candidate_cov = _curve_fit_or_nan(
                echo_times, signal_values, start, band_bounds
            )
            candidate_r2 = _r_squared_or_nan(echo_times, signal_values, candidate)
            if best is None or (
                np.isfinite(candidate_r2)
                and (not np.isfinite(best[2]) or candidate_r2 > best[2])
            ):
                best = (candidate, candidate_cov, candidate_r2)
        assert best is not None  # starts is never empty
        return best

    return popt, pcov, _r_squared_or_nan(echo_times, signal_values, popt)


def _curve_fit_or_nan(
    echo_times: NDArray[np.floating],
    signal_values: NDArray[np.floating],
    start: list[float],
    bounds: tuple[list[float], list[float]],
) -> tuple[NDArray[np.floating], NDArray[np.floating]]:
    """Run the bounded curve fit, returning NaN arrays if it does not converge."""
    try:
        popt, pcov, *_ = curve_fit(
            thermometry_signal_model,
            echo_times,
            signal_values,
            p0=start,
            bounds=bounds,
            maxfev=10000,
        )
    except RuntimeError:
        popt = np.array([np.nan] * len(start), dtype=np.float64)
        pcov = np.full((len(start), len(start)), np.nan)
    return popt, pcov


def _r_squared_or_nan(
    echo_times: NDArray[np.floating],
    signal_values: NDArray[np.floating],
    params: NDArray[np.floating],
) -> float:
    """Return the R² of the model with ``params`` (NaN for NaN parameters)."""
    return float(
        calculate_r_squared(
            signal_values, thermometry_signal_model(echo_times, *params)
        )
    )


def _df_in_band(df: float, band: tuple[float, float]) -> bool:
    """Whether ``df`` lies in ``band``, allowing for rounding at the ends."""
    tolerance = 1e-9 * max(abs(band[1]), 1.0)
    return band[0] - tolerance <= df <= band[1] + tolerance


def _alias_params_in_band(
    params: NDArray[np.floating],
    reference_time: float,
    alias_period: float,
    band: tuple[float, float],
) -> list[float] | None:
    """Return the parameters of the exact alias of a fit inside a band.

    With echo times on a grid t0 + m / s (s the alias period), the beat
    Δf' = k s + σ Δf (k an integer, σ = ±1) with phase
    Δφ' = σ Δφ - 2π k s t0 gives the same magnitude at every echo (see the
    module notes). Amplitudes and R2* values are unchanged.

    Args:
        params: Fitted parameters [A1, A2, R2*1, R2*2, df, dphi_deg].
        reference_time: An echo time on the grid (t0), in seconds.
        alias_period: The alias period s (Hz).
        band: ``(lower, upper)`` Δf band (Hz).

    Returns:
        The aliased parameters with Δf in the band, choosing the alias
        nearest the fitted Δf and the phase wrapped into [-180, 180)
        degrees, or ``None`` if no alias lies in the band.
    """
    df = float(params[4])
    n_max = int(np.ceil((band[1] + df) / alias_period)) + 1
    best: tuple[float, float] | None = None
    for k in range(-n_max, n_max + 1):
        for sign in (1.0, -1.0):
            alias_df = k * alias_period + sign * df
            if alias_df < 0 or (k == 0 and sign > 0):
                continue
            if not _df_in_band(alias_df, band):
                continue
            phase = sign * float(params[5]) - 360.0 * k * alias_period * reference_time
            if best is None or abs(alias_df - df) < abs(best[0] - df):
                best = (alias_df, phase)
    if best is None:
        return None
    alias_df, phase = best
    aliased = [float(value) for value in params]
    aliased[4] = float(np.clip(alias_df, band[0], band[1]))
    aliased[5] = float((phase + 180.0) % 360.0 - 180.0)
    return aliased


def _estimate_df_guess(
    echo_times: NDArray[np.floating],
    signal_values: NDArray[np.floating],
    df_bounds: tuple[float, float] | None = None,
) -> float | None:
    """Estimate the beat frequency directly from the data.

    The dual-resonance magnitude signal oscillates at the frequency
    difference about a decaying envelope. Removing a log-linear envelope
    estimate and locating the dominant peak of a Lomb-Scargle periodogram
    gives a starting value close to the global minimum, keeping the
    non-linear fit out of the local minima (spaced roughly one over the
    echo-train span apart) that a fixed starting value can fall into.

    The periodogram is searched from half a cycle over the echo train up to
    the Nyquist frequency of the smallest echo spacing, restricted to
    ``df_bounds``. If fewer than two of those search frequencies lie inside
    ``df_bounds`` (a band beyond that Nyquist frequency), the band itself is
    searched; on an echo-time grid the periodogram there repeats its values
    below the fold, so its peak is the alias of the beat inside the band.

    Args:
        echo_times: Array of echo times in seconds.
        signal_values: Array of signal values at each echo time.
        df_bounds: ``(lower, upper)`` band to search (Hz), or ``None``.

    Returns:
        Estimated frequency difference in Hz, or None when no usable
        estimate can be made (e.g. non-positive signal or a degenerate
        echo-time grid).
    """
    positive = signal_values > 0
    if np.count_nonzero(positive) < 4:
        return None
    envelope_coeffs = np.polyfit(
        echo_times[positive], np.log(signal_values[positive]), deg=1
    )
    residual = signal_values - np.exp(np.polyval(envelope_coeffs, echo_times))
    residual = residual - float(np.mean(residual))
    if not np.any(residual):
        return None

    sorted_times = np.sort(echo_times)
    spacings = np.diff(sorted_times)
    spacings = spacings[spacings > 0]
    span = float(sorted_times[-1] - sorted_times[0])
    if spacings.size == 0 or span <= 0:
        return None
    # Search from half a cycle over the echo train up to the Nyquist limit.
    frequency_min = 0.5 / span
    frequency_max = min(0.5 / float(np.min(spacings)), _DF_UPPER_BOUND)
    frequencies = (
        np.linspace(frequency_min, frequency_max, 256)
        if frequency_max > frequency_min
        else np.empty(0)
    )
    if df_bounds is not None:
        lower, upper = (float(value) for value in df_bounds)
        # A relative tolerance keeps the grid's end point when the band ends
        # at the same Nyquist frequency up to rounding.
        inside = (frequencies >= lower * (1 - 1e-9)) & (
            frequencies <= upper * (1 + 1e-9)
        )
        frequencies = frequencies[inside]
        if frequencies.size < 2:
            band_min = max(lower, frequency_min)
            frequencies = (
                np.linspace(band_min, upper, 256) if upper > band_min else np.empty(0)
            )
    if frequencies.size == 0:
        return None
    power = lombscargle(echo_times, residual, 2 * np.pi * frequencies)
    return float(frequencies[int(np.argmax(power))])


def _default_df_guess(df_bounds: tuple[float, float] | None) -> float:
    """Return the fixed starting value, or the band centre if it is outside."""
    if df_bounds is None or df_bounds[0] <= _DEFAULT_DF_GUESS <= df_bounds[1]:
        return _DEFAULT_DF_GUESS
    return 0.5 * (float(df_bounds[0]) + float(df_bounds[1]))


def _df_start_values(
    echo_times: NDArray[np.floating],
    signal_values: NDArray[np.floating],
    df_init: DfInitMethod,
    df_bounds: tuple[float, float] | None = None,
) -> list[float]:
    """Return the frequency-difference starting values for the chosen strategy.

    See :data:`DfInitMethod` for the meaning of each strategy. The fixed default
    is always used as a fallback when a Lomb-Scargle estimate cannot be made, so
    the returned list is never empty. With ``df_bounds`` the Lomb-Scargle
    search is restricted to the band, and the fixed default is replaced by the
    band centre when it lies outside the band.
    """
    default = _default_df_guess(df_bounds)
    guesses: list[float] = []
    if df_init in ("lombscargle", "multistart"):
        estimate = _estimate_df_guess(echo_times, signal_values, df_bounds)
        if estimate is not None:
            guesses.append(estimate)
    if df_init in ("fixed", "multistart"):
        guesses.append(default)
    if not guesses:  # lombscargle requested but no estimate was possible
        guesses.append(default)
    # Drop near-duplicate starts so multistart does not refit the same basin.
    unique: list[float] = []
    for guess in guesses:
        if not any(abs(guess - kept) <= 1.0 for kept in unique):
            unique.append(guess)
    return unique


def _fit_thermometry(
    echo_times: NDArray[np.floating],
    signal_values: NDArray[np.floating],
    df_init: DfInitMethod = "multistart",
    df_bounds: tuple[float, float] | None = None,
) -> tuple[NDArray[np.floating], NDArray[np.floating], float]:
    """Fit the signal model, seeding the frequency per the chosen strategy.

    Runs :func:`lsq_fit_thermometry_signal_model` once per candidate
    frequency-difference starting value selected by ``df_init`` and returns the
    fit with the highest R². For the single-start strategies (``"fixed"`` and
    ``"lombscargle"``) this is just that one fit.

    Args:
        echo_times: Array of echo times in seconds.
        signal_values: Array of signal values at each echo time.
        df_init: Frequency starting-value strategy (see :data:`DfInitMethod`).
        df_bounds: ``(lower, upper)`` band for Δf (Hz), or ``None`` for
            :func:`identifiable_df_band`.

    Returns:
        Tuple of (popt, pcov, r_squared) for the best fit, or NaN arrays and
        a NaN R² when the signal contains a non-finite value.
    """
    if df_bounds is None:
        df_bounds = identifiable_df_band(echo_times)
    if not np.all(np.isfinite(signal_values)):
        # A bad voxel in an image fit gives NaN for that fit, not an abort.
        n_params = 6
        return (
            np.full(n_params, np.nan),
            np.full((n_params, n_params), np.nan),
            float("nan"),
        )
    max_signal = float(np.max(signal_values))
    df_guesses = _df_start_values(
        echo_times, signal_values, df_init, df_bounds=df_bounds
    )

    best: tuple[NDArray[np.floating], NDArray[np.floating], float] | None = None
    for df_guess in df_guesses:
        initial_guess = [
            max_signal / 2.0,
            max_signal / 2.0,
            10.0,
            10.0,
            df_guess,
            0.0,
        ]
        popt, pcov, r_squared_val = lsq_fit_thermometry_signal_model(
            echo_times, signal_values, initial_guess, df_bounds=df_bounds
        )
        if best is None or (
            not np.isnan(r_squared_val)
            and (np.isnan(best[2]) or r_squared_val > best[2])
        ):
            best = (popt, pcov, r_squared_val)
    assert best is not None  # df_guesses is never empty
    return best


def _refit_from(
    echo_times: NDArray[np.floating],
    signal_values: NDArray[np.floating],
    start: NDArray[np.floating],
    df_init: DfInitMethod,
    df_bounds: tuple[float, float],
) -> tuple[NDArray[np.floating], NDArray[np.floating], float]:
    """Refit a bootstrap resample, starting from a reference fit.

    Starting every resample from the reference fit's parameters keeps the
    resamples in the reference fit's beat-frequency basin, so that they do not
    wander between aliases of the beat. If the reference fit failed (non-finite
    parameters) or the resample's signal is not finite, the resample is fitted
    from scratch with ``df_init`` instead (which gives a NaN fit for a
    non-finite signal).

    Args:
        echo_times: Echo times in seconds.
        signal_values: Resampled signal values.
        start: Reference fit parameters [A1, A2, R2*1, R2*2, df, dphi_deg].
        df_init: Fallback frequency starting-value strategy.
        df_bounds: ``(lower, upper)`` band for Δf (Hz), as in the reference fit.

    Returns:
        Tuple of (popt, pcov, r_squared) for the resample.
    """
    if not (np.all(np.isfinite(start)) and np.all(np.isfinite(signal_values))):
        return _fit_thermometry(echo_times, signal_values, df_init, df_bounds)
    lower, upper = _fit_bounds(float(np.max(signal_values)), df_bounds)
    initial_guess = np.clip(start, lower, upper)
    return lsq_fit_thermometry_signal_model(
        echo_times,
        signal_values,
        [float(value) for value in initial_guess],
        df_bounds=df_bounds,
    )


def _leverages(
    echo_times: NDArray[np.floating],
    params: NDArray[np.floating],
) -> NDArray[np.float64]:
    """Return the leverage of each echo for the fit linearised at ``params``.

    The leverages are the diagonal of the hat matrix J (JᵀJ)⁻¹ Jᵀ, where J is
    the Jacobian of :func:`thermometry_signal_model` with respect to its six
    parameters, computed by central differences. Columns are scaled to unit
    norm and near-zero singular values are dropped, so a parameter that the
    data do not determine does not inflate the leverages.

    Args:
        echo_times: Echo times in seconds.
        params: Fitted parameters [A1, A2, R2*1, R2*2, df, dphi_deg].

    Returns:
        Leverage of each echo, clipped to ``[0, _LEVERAGE_MAX]``.
    """
    params = np.asarray(params, dtype=np.float64)
    jacobian = np.empty((echo_times.shape[0], params.shape[0]), dtype=np.float64)
    for index in range(params.shape[0]):
        step = 1e-6 * max(abs(float(params[index])), 1.0)
        upper = params.copy()
        lower = params.copy()
        upper[index] += step
        lower[index] -= step
        jacobian[:, index] = (
            thermometry_signal_model(echo_times, *upper)
            - thermometry_signal_model(echo_times, *lower)
        ) / (2 * step)
    norms = np.linalg.norm(jacobian, axis=0)
    jacobian = jacobian[:, norms > 0] / norms[norms > 0]
    if jacobian.shape[1] == 0:
        return np.zeros(echo_times.shape[0], dtype=np.float64)
    left, singular, _ = np.linalg.svd(jacobian, full_matrices=False)
    tolerance = singular[0] * max(jacobian.shape) * np.finfo(np.float64).eps
    basis = left[:, singular > tolerance]
    leverage: NDArray[np.float64] = np.clip(
        np.sum(basis**2, axis=1), 0.0, _LEVERAGE_MAX
    )
    return leverage


def _residual_bootstrap(
    echo_times: NDArray[np.floating],
    signal_values: NDArray[np.floating],
    params: NDArray[np.floating],
    n_bootstrap: int,
    scheme: BootstrapScheme,
    rng: np.random.Generator,
    df_init: DfInitMethod,
    df_bounds: tuple[float, float],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Run a residual (or wild) bootstrap of the signal-model fit.

    Each resample keeps the measured echo times. Its signal is the fitted
    signal of the reference fit plus resampled residuals of that fit. The
    residuals are divided by sqrt(1 - h), where h is each echo's leverage,
    to undo the shrinkage that fitting causes. For the residual scheme they
    are then centred and drawn with replacement; for the wild scheme each
    echo keeps its own residual, multiplied by a random sign. Each resample is
    refitted from the reference parameters (:func:`_refit_from`).

    Args:
        echo_times: Echo times in seconds.
        signal_values: Measured signal values.
        params: Reference fit parameters [A1, A2, R2*1, R2*2, df, dphi_deg].
        n_bootstrap: Number of resamples.
        scheme: ``"residual"`` or ``"wild"``; see :data:`BootstrapScheme`.
        rng: Random number generator.
        df_init: Fallback frequency starting-value strategy for
            :func:`_refit_from`.
        df_bounds: ``(lower, upper)`` band for Δf (Hz).

    Returns:
        Tuple of (fitted_params, r_squared): the fitted parameters of each
        resample, shape ``(n_bootstrap, 6)``, and the R² of each resample,
        shape ``(n_bootstrap,)``.
    """
    fitted = thermometry_signal_model(echo_times, *params)
    residuals = signal_values - fitted
    adjusted = residuals / np.sqrt(1.0 - _leverages(echo_times, params))
    if scheme == "residual":
        adjusted = adjusted - float(np.mean(adjusted))

    n_points = echo_times.shape[0]
    fitted_params = np.full((n_bootstrap, params.shape[0]), np.nan)
    r_squared = np.full(n_bootstrap, np.nan)
    for index in range(n_bootstrap):
        if scheme == "residual":
            noise = rng.choice(adjusted, size=n_points, replace=True)
        else:
            noise = adjusted * rng.choice(np.array([-1.0, 1.0]), size=n_points)
        popt, _, r_squared_value = _refit_from(
            echo_times, fitted + noise, params, df_init, df_bounds
        )
        fitted_params[index] = popt
        r_squared[index] = r_squared_value
    return fitted_params, r_squared


@dataclass(frozen=True)
class _BootstrapSummary:
    """Spread of bootstrap temperatures that pass the R² threshold.

    Attributes:
        robust_sd: 1.4826 × the median absolute deviation (°C), or NaN.
        sd: Sample standard deviation (°C), or NaN.
        rejected_fraction: Fraction of resamples rejected because their fit
            failed or their R² was below the threshold.
        accepted: Boolean mask of the accepted resamples.
        spread_flag: Whether the summary needs inspecting; see
            :data:`BOOTSTRAP_SD_RATIO_LIMIT` and :data:`BOOTSTRAP_REJECTED_LIMIT`.
    """

    robust_sd: float
    sd: float
    rejected_fraction: float
    accepted: NDArray[np.bool_]
    spread_flag: bool


def _summarise_bootstrap(
    temperatures: NDArray[np.floating],
    r_squared: NDArray[np.floating],
    r_squared_threshold: float,
) -> _BootstrapSummary:
    """Summarise the spread of the accepted bootstrap temperatures.

    Args:
        temperatures: Temperature of each resample (°C).
        r_squared: R² of each resample.
        r_squared_threshold: Minimum R² for a resample to be accepted.

    Returns:
        The robust and plain standard deviations of the accepted temperatures
        and the fraction of resamples rejected.
    """
    accepted = (
        np.isfinite(temperatures)
        & np.isfinite(r_squared)
        & (r_squared >= r_squared_threshold)
    )
    n_total = temperatures.shape[0]
    rejected_fraction = (
        float(1.0 - np.count_nonzero(accepted) / n_total) if n_total else float("nan")
    )
    kept = temperatures[accepted]
    if kept.size == 0:
        return _BootstrapSummary(
            float("nan"), float("nan"), rejected_fraction, accepted, True
        )
    median = float(np.median(kept))
    robust_sd = MAD_TO_SD * float(np.median(np.abs(kept - median)))
    sd = float(np.std(kept, ddof=1)) if kept.size > 1 else float("nan")
    spread_flag = bool(
        rejected_fraction > BOOTSTRAP_REJECTED_LIMIT
        or (np.isfinite(sd) and sd > BOOTSTRAP_SD_RATIO_LIMIT * robust_sd and sd > 0)
    )
    return _BootstrapSummary(robust_sd, sd, rejected_fraction, accepted, spread_flag)


AmbiguityResolution = Literal[
    "withheld", "expected_temperature", "plausible_range", "fit"
]
"""How the reported temperature of an ambiguous result was chosen.

- ``"withheld"``: neither candidate could be excluded, and
  :data:`AMBIGUOUS_RESULT_POLICY` is ``"withhold"``; ``temperature`` is NaN.
- ``"expected_temperature"``: the candidate nearer
  ``expected_temperature_celsius`` was reported.
- ``"plausible_range"``: the other candidate lies outside the plausible range,
  so the fitted branch was reported.
- ``"fit"``: :data:`AMBIGUOUS_RESULT_POLICY` is ``"report_fit"``; the fitted
  branch was reported without a resolution.
"""


@dataclass(frozen=True)
class _Resolution:
    """The reported temperature of a possibly ambiguous fit.

    Attributes:
        temperature: The reported temperature (°C), NaN if withheld.
        candidates: ``(fitted, alternative)`` temperatures (°C) when the fit
            is ambiguous, else ``None``.
        resolution: How ``temperature`` was chosen, or ``None`` when the fit
            is not ambiguous.
    """

    temperature: float
    candidates: tuple[float, float] | None
    resolution: AmbiguityResolution | None


def _resolve_ambiguity(
    fitted_temperature: float,
    alias: _AliasCheck,
    centre_frequency_mhz: float,
    plausible_temperature_range: tuple[float, float] | None,
    expected_temperature_celsius: float | None,
) -> _Resolution:
    """Choose the temperature to report for a fit and its alias check.

    See :data:`AMBIGUOUS_RESULT_POLICY` and :data:`AmbiguityResolution`.

    Args:
        fitted_temperature: Temperature of the fitted branch (°C).
        alias: The alias check of the fit.
        centre_frequency_mhz: Scanner centre frequency in MHz.
        plausible_temperature_range: The caller's range in °C, or ``None``
            (then only the calibration's limits, absolute zero to 193.35 °C,
            can exclude a candidate).
        expected_temperature_celsius: The caller's expected temperature, or
            ``None``.

    Returns:
        The reported temperature, the candidates and the resolution.
    """
    if not alias.ambiguous or alias.alternative_df is None:
        return _Resolution(fitted_temperature, None, None)
    alternative = float(
        calculate_temperature_from_df(
            alias.alternative_df, imaging_frequency_mhz=centre_frequency_mhz
        )
    )
    candidates = (fitted_temperature, alternative)
    if not np.isfinite(fitted_temperature):
        return _Resolution(fitted_temperature, candidates, None)
    if expected_temperature_celsius is not None:
        nearer = min(
            candidates, key=lambda value: abs(value - expected_temperature_celsius)
        )
        return _Resolution(nearer, candidates, "expected_temperature")
    low, high = (
        (_ABSOLUTE_ZERO_CELSIUS, _CALIBRATION_ZERO_DF_CELSIUS)
        if plausible_temperature_range is None
        else plausible_temperature_range
    )
    tolerance = 1e-6 * max(abs(low), abs(high), 1.0)
    if not (low - tolerance <= alternative <= high + tolerance):
        return _Resolution(fitted_temperature, candidates, "plausible_range")
    if AMBIGUOUS_RESULT_POLICY == "withhold":
        return _Resolution(float("nan"), candidates, "withheld")
    return _Resolution(fitted_temperature, candidates, "fit")


def _df_at_bound(df: float, df_bounds: tuple[float, float]) -> bool:
    """Whether a fitted Δf sits at an end of the band it was bounded to."""
    if not np.isfinite(df):
        return False
    lower, upper = df_bounds
    tolerance = DF_AT_BOUND_RELATIVE_TOLERANCE * max(upper - lower, 1e-12)
    return bool(abs(df - lower) <= tolerance or abs(df - upper) <= tolerance)


def _flag_reasons(
    alias_ambiguous: bool,
    df_at_bound: bool,
    r_squared_below_threshold: bool,
    bootstrap_spread_flag: bool | None,
) -> list[str]:
    """Return a short reason for each flag that is set."""
    reasons = []
    if alias_ambiguous:
        reasons.append("an alias of the beat cannot be excluded")
    if df_at_bound:
        reasons.append(
            "the fit ended at a bound of the plausible range (the truth may lie "
            "outside it)"
        )
    if r_squared_below_threshold:
        reasons.append("the fit's R² is below the threshold")
    if bootstrap_spread_flag:
        reasons.append("the bootstrap spread has a tail or many rejected resamples")
    return reasons


def _warn_flagged(
    where: str,
    reasons: list[str],
    resolution: _Resolution,
    fitted_temperature: float,
    stacklevel: int,
) -> None:
    """Emit a :class:`ThermometryResultWarning` if any flag is set."""
    if not reasons:
        return
    message = f"{where}: " + "; ".join(reasons) + "."
    if resolution.candidates is not None:
        first, second = resolution.candidates
        message += (
            f" Candidate temperatures {first:.2f} °C (fitted) and "
            f"{second:.2f} °C (alias)"
        )
        if resolution.resolution == "withheld":
            message += (
                "; no temperature is reported. Pass expected_temperature_celsius "
                "or a plausible_temperature_range that excludes one of them."
            )
        elif resolution.resolution == "expected_temperature":
            message += (
                f"; reported {resolution.temperature:.2f} °C, the one nearer the "
                "expected temperature."
            )
        elif resolution.resolution == "plausible_range":
            message += (
                f"; reported {resolution.temperature:.2f} °C, as the alias is "
                "outside the plausible range."
            )
        else:
            message += f"; reported the fitted {fitted_temperature:.2f} °C."
    warnings.warn(message, ThermometryResultWarning, stacklevel=stacklevel + 1)


@dataclass(frozen=True)
class MultiEchoResult:
    """Result of multi-echo dual-resonance thermometry fitting.

    Attributes:
        temperature: The reported temperature in degrees Celsius. It is the
            single best fit's (``fitted_temperature``, for both methods)
            unless the fit is ambiguous: then it is the candidate chosen by
            ``expected_temperature_celsius`` or the plausible range, or NaN
            when neither resolves it (see ``ambiguity_resolution`` and
            :data:`AMBIGUOUS_RESULT_POLICY`).
        temperature_uncertainty: Fit (statistical) component of the
            standard uncertainty of the temperature (°C), a Type A
            evaluation. It is not the combined standard uncertainty: it
            excludes the calibration relation, the centre frequency, partial
            volume and the glycol's water content (see the module notes).
            For single fits, from the covariance matrix. For bootstrap fits, a
            robust standard deviation of the bootstrap temperatures:
            1.4826 × their median absolute deviation (:data:`MAD_TO_SD`),
            over the resamples that pass the R² threshold.
            It applies to either candidate of an ambiguous fit.
        df: Fitted frequency difference in Hz, from the single best fit.
        r_squared: Coefficient of determination (R²) of the single best fit.
        fitted_params: Fitted parameters [A1, A2, R2*1, R2*2, df, dphi_deg]
            of the single best fit. ``df``, ``fitted_params`` and the
            bootstrap fields always describe the fitted branch, even when
            ``temperature`` is the other candidate.
        n_bootstrap: Number of bootstrap samples (None for single fit).
        temperature_uncertainty_sd: Bootstrap only: the plain sample standard
            deviation of the accepted bootstrap temperatures (°C). It is not
            robust to a tail of aliased resamples; compare it with
            ``temperature_uncertainty`` to see whether there is one.
        bootstrap_rejected_fraction: Bootstrap only: fraction of resamples
            rejected because their fit failed or their R² was below the
            threshold.
        bootstrap_temperatures: Bootstrap only: temperatures of the accepted
            resamples (°C).
        alias_ambiguous: ``True`` when an alias of the fitted Δf fits the
            data as well and cannot be excluded: it lies inside the fit's Δf
            band, or the fitted Δf is within :data:`ALIAS_AMBIGUITY_SIGMAS`
            standard uncertainties, or within 1 / (2 × echo-train span), of a
            fold. See the module notes on aliasing.
        alias_df: The competing alias of ``df`` (Hz): the nearest alias inside
            the band if there is one, otherwise the mirror image of ``df``
            about the nearest fold. ``None`` for irregular echo times (no
            exact alias) or a failed fit.
        alias_temperature: Temperature of ``alias_df`` (°C), or ``None``
            (also when it would be below absolute zero).
        df_bounds: The ``(lower, upper)`` band (Hz) the Δf fit was bounded to.
        bootstrap_spread_flag: Bootstrap only: ``True`` when the plain SD is
            more than :data:`BOOTSTRAP_SD_RATIO_LIMIT` times the robust one,
            or more than :data:`BOOTSTRAP_REJECTED_LIMIT` of the resamples
            were rejected, or no resample was accepted. Then the robust
            value hides a tail or a selection, and the resample temperatures
            should be inspected.
        fitted_temperature: Temperature of the single best fit (°C), the
            branch the optimiser found. Equal to ``temperature`` unless an
            ambiguity was resolved to the other candidate or withheld.
        candidate_temperatures: ``(fitted, alternative)`` temperatures (°C)
            when ``alias_ambiguous`` is set, else ``None``.
        ambiguity_resolution: How ``temperature`` was chosen for an ambiguous
            fit (:data:`AmbiguityResolution`), or ``None``.
        df_at_bound: ``True`` when the fitted Δf sits at an end of
            ``df_bounds``. A range that excludes the truth returns its
            bound, not the truth, so the temperature is then a limit.
        r_squared_below_threshold: ``True`` when the single fit's R² is below
            ``r_squared_threshold`` (or NaN).
    """

    temperature: float
    temperature_uncertainty: float
    df: float
    r_squared: float
    fitted_params: NDArray[np.floating]
    n_bootstrap: int | None = None
    temperature_uncertainty_sd: float | None = None
    bootstrap_rejected_fraction: float | None = None
    bootstrap_temperatures: NDArray[np.floating] | None = None
    alias_ambiguous: bool = False
    alias_df: float | None = None
    alias_temperature: float | None = None
    df_bounds: tuple[float, float] | None = None
    bootstrap_spread_flag: bool | None = None
    fitted_temperature: float = float("nan")
    candidate_temperatures: tuple[float, float] | None = None
    ambiguity_resolution: AmbiguityResolution | None = None
    df_at_bound: bool = False
    r_squared_below_threshold: bool = False

    @property
    def flagged(self) -> bool:
        """Whether any flag is set: ambiguous, at a bound, poor fit or spread."""
        return bool(
            self.alias_ambiguous
            or self.df_at_bound
            or self.r_squared_below_threshold
            or self.bootstrap_spread_flag
        )


def _alias_temperature(check: _AliasCheck, centre_frequency_mhz: float) -> float | None:
    """Return the temperature of the alternative Δf of an alias check, if any.

    ``None`` without an alternative, or when the alternative's temperature is
    below absolute zero (an alias far beyond the calibration, for example
    about a fold of an interleaved train), where it means nothing.
    """
    if check.alternative_df is None:
        return None
    temperature = float(
        calculate_temperature_from_df(
            check.alternative_df, imaging_frequency_mhz=centre_frequency_mhz
        )
    )
    if temperature < _ABSOLUTE_ZERO_CELSIUS:
        return None
    return temperature


def _df_uncertainty_from_temperature(
    temperature_uncertainty: float, centre_frequency_mhz: float
) -> float:
    """Convert a temperature uncertainty (°C) to a Δf uncertainty (Hz)."""
    per_hz = calculate_temperature_uncertainty(
        1.0, imaging_frequency_mhz=centre_frequency_mhz
    )
    return float(temperature_uncertainty) / per_hz


def fit_multiecho_thermometry(
    signal: NDArray[np.floating],
    echo_times: NDArray[np.floating],
    magnetic_field_tesla: float | None = None,
    method: Literal["single", "bootstrap"] = "single",
    n_bootstrap: int = 100,
    r_squared_threshold: float = R_SQUARED_THRESHOLD,
    df_init: DfInitMethod = "multistart",
    *,
    imaging_frequency_mhz: float | None = None,
    bootstrap_scheme: BootstrapScheme = "residual",
    plausible_temperature_range: tuple[float, float]
    | None = DEFAULT_PLAUSIBLE_TEMPERATURE_RANGE,
    expected_temperature_celsius: float | None = None,
) -> MultiEchoResult:
    """Fit multi-echo signal to dual-resonance model for thermometry.

    This function fits the dual-resonance signal model to multi-echo
    magnitude data and converts the fitted frequency difference to
    temperature using the ethylene glycol calibration.

    The reported temperature is always that of the single best fit. With
    ``method="bootstrap"`` the uncertainty comes from a residual bootstrap:

    1. Fit once, and take the residuals of that fit.
    2. Divide each residual by sqrt(1 - h), where h is the echo's leverage in
       the fit, and (for ``bootstrap_scheme="residual"``) centre them.
    3. Form each resample as the fitted signal plus resampled residuals, at
       the measured echo times. ``"residual"`` draws the residuals with
       replacement; ``"wild"`` multiplies each echo's residual by a random
       sign.
    4. Refit each resample, starting from the single fit's parameters, so
       that resamples stay in the same beat-frequency basin.
    5. Report 1.4826 × the median absolute deviation of the resample
       temperatures that pass ``r_squared_threshold``.

    The echoes are not resampled, and each resample starts from the single
    fit. With evenly spaced echoes a beat at Δf and one at 1/ΔTE - Δf give
    the same magnitude samples, on the full train and on any subset of it,
    and the ethylene glycol beat is often close to the Nyquist frequency of
    the train (about 215 Hz for a 15 °C phantom at 123.2 MHz, against 231 Hz
    for 2.16 ms echo spacing). Release v0.1.0 refitted each echo resample
    from scratch, so a resample could land on the other branch with an R²
    near 1, pass the R² threshold and inflate the spread (see the module
    notes).

    Fox and Weisberg ([5], §3.4) warn that residual resampling does not carry
    model error into the resamples: "if the model is incorrectly specified —
    for example, if there is unmodeled nonlinearity, non-constant error
    variance, or outliers — these characteristics will not carry over into
    the resampled data sets. For this reason, it may be preferable to perform
    random-x resampling even when it makes sense to think of the model matrix
    as fixed." This function does not follow that recommendation, because
    here the design points are fixed and sampling-critical: the echo times
    are set by the acquisition and are the sampling grid of an oscillation
    near its Nyquist frequency. Resampling them (random-x, or case,
    resampling) duplicates and drops echoes, which changes that grid and can
    admit aliases that the full train rules out (the constructed case in
    ``test_regression_case_resampling_aliases_residual_does_not``).

    The price is the behaviour under model error. The residual bootstrap
    resamples the misfit as if it were noise: the reported spread then
    includes the misfit, and it does not estimate the bias that the misfit
    causes. In a simulation (``scripts/thermometry_model_error.py``: 15 °C,
    123.2 MHz, 32 echoes at 2.16 ms, noise SD 0.01, 40 noise realisations,
    n_bootstrap = 100) the reported uncertainty was about 11 times the real
    spread of the estimate for a Gaussian (inhomogeneous-field) decay
    envelope (0.70 °C against 0.06 °C, with a bias of +0.48 °C), and about 4
    times for a small third (water) resonance (0.20 °C against 0.05 °C, bias
    +0.11 °C). With the correct model it was within 1.0-1.6 times the real
    spread. ``test_misspecified_model_inflates_bootstrap_spread`` pins the
    direction of this behaviour. Freedman's results [8] also assume p fixed
    and n large; here n is the number of echoes (often 32) and p = 6, so the
    bootstrap is an approximation, not an asymptotic guarantee.

    The bootstrap describes the noise around the single fit. Every resample
    is refitted from the single fit's parameters (:func:`_refit_from`), so the
    reported uncertainty is the noise within whichever branch of the beat the
    single fit chose. It cannot detect that the single fit itself is on an
    aliased branch: a fit on the alias gets a tight uncertainty around the
    wrong temperature. On the user guide's simulated signal with noise seed
    102 (NumPy 2.4.1, SciPy 1.17.0) the unbounded fit reads -11.66 °C with a
    robust SD of 0.099 °C, 26.7 °C from the truth; with SciPy 1.18.1 it reads
    15.07 °C. The plausible-range bound and the alias check below handle
    this: with the default range the same draw reads 15.07 °C.

    The reported uncertainty is the fit (statistical) component only: see
    "What ``temperature_uncertainty`` covers" in the module notes for what it
    excludes (the calibration relation, the centre frequency, partial volume
    and the water content of the glycol).

    Aliasing: on an echo-time grid, a beat and its aliases fit the magnitude
    data exactly as well (see the module notes). The fit is therefore bounded
    to the Δf band of ``plausible_temperature_range`` (by default 273-416 K),
    or with ``None`` to the band the echo times can identify
    (:func:`identifiable_df_band`). If an alias still cannot be excluded,
    because it lies inside that band or because the fitted Δf is close to a
    fold (within :data:`ALIAS_AMBIGUITY_SIGMAS` standard uncertainties, or
    within half the echo train's frequency resolution), the result sets
    ``alias_ambiguous`` and gives the alternative in ``alias_temperature``.
    The noise test uses the reported uncertainty (covariance or bootstrap).

    Ambiguous results (proposed policy, :data:`AMBIGUOUS_RESULT_POLICY`): the
    candidates are in ``candidate_temperatures``. With
    ``expected_temperature_celsius`` the nearer one is reported; otherwise,
    if the plausible range excludes the alternative, the fitted branch is
    reported; otherwise ``temperature`` is NaN. The result stays flagged in
    every case, and a :class:`ThermometryResultWarning` is emitted for any
    flagged result (ambiguous, ``df_at_bound``, ``r_squared_below_threshold``
    or ``bootstrap_spread_flag``).

    Sources (module references): resampling centred residuals with the
    design held fixed follows [8], which treats linear models (the extension
    to this nonlinear fit is ours), with [5] and [6]; the sqrt(1 - h)
    adjustment of the residual scheme follows [5] (Davison and Hinkley's
    Alg. 6.3) and that of the wild scheme [9] §7; the wild scheme is that of
    [9] and [10], with Rademacher weights as used by [7]; 1.4826 follows
    [11].

    Args:
        signal: Multi-echo magnitude signal array. Shape should be (n_echoes,).
        echo_times: Array of echo times in seconds.
        magnetic_field_tesla: Magnetic field strength in tesla. Give this or
            ``imaging_frequency_mhz``, not both. Use the actual field, not the
            nominal one: a Siemens "3 T" scanner runs at about 2.89 T, and
            passing 3.0 T reads ethylene glycol warm (by about 6 °C on one
            UK Biobank data set; see the module notes).
        method: Fitting method. Options:
            - "single": Single least-squares fit (default).
            - "bootstrap": Single fit, with a residual bootstrap for the
              uncertainty.
        n_bootstrap: Number of bootstrap samples (default 100).
            Only used when method="bootstrap". Must be at least 2. The
            reported spread itself carries a sampling error of about ±12 %
            (1σ) at 100 and about ±6 % at 400 (see reference [11]).
        r_squared_threshold: Minimum R² for accepting a fit (default 0.9).
            For bootstrap, resamples below threshold are excluded from the
            uncertainty, and their fraction is reported.
        df_init: Frequency starting-value strategy for the single fit —
            ``"multistart"`` (default), ``"fixed"`` or ``"lombscargle"``. See
            :data:`DfInitMethod`.
        imaging_frequency_mhz: Scanner centre frequency in MHz (DICOM
            ``ImagingFrequency``). Recommended: it is γB0 directly, so no
            gyromagnetic ratio or field strength is needed.
        bootstrap_scheme: ``"residual"`` (default) or ``"wild"``. See
            :data:`BootstrapScheme`.
        plausible_temperature_range: ``(low, high)`` temperatures in °C that
            the phantom can plausibly be at. The Δf fit is bounded to the
            corresponding band through the calibration and the centre
            frequency. Default :data:`DEFAULT_PLAUSIBLE_TEMPERATURE_RANGE`
            (273-416 K, the range Ammann et al. 1982 give for the
            calibration); pass a tighter range where the phantom temperature
            is better known, or ``None`` to bound the fit to the identifiable
            band of the echo times instead. The default is an outer validity
            limit of the calibration, not an expected temperature (see
            :data:`DEFAULT_PLAUSIBLE_TEMPERATURE_RANGE`). A range that
            excludes the truth returns its bound (``df_at_bound``), not the
            truth.
        expected_temperature_celsius: The temperature the phantom is
            expected to be at (°C), for example from a room or probe
            reading. Used only to choose between the candidates of an
            ambiguous fit: the nearer one is reported. ``None`` (default)
            gives no preference.

    Returns:
        MultiEchoResult containing temperature, uncertainty, fit parameters
        and the alias check.

    Warns:
        ThermometryResultWarning: When the result is flagged (see
            :attr:`MultiEchoResult.flagged`).

    Raises:
        ValueError: If signal and echo_times have different lengths, if
            either contains a non-finite value, if there are fewer than
            :data:`MIN_ECHOES_FIT` echoes (:data:`MIN_ECHOES_BOOTSTRAP` for
            the bootstrap), if both or neither of ``magnetic_field_tesla`` and
            ``imaging_frequency_mhz`` are given, if ``method`` or
            ``bootstrap_scheme`` is not recognised, if ``n_bootstrap`` is
            less than 2 for the bootstrap method, or if
            ``plausible_temperature_range`` is not a finite (low, high) pair
            with low < high between -273.15 °C and 193.35 °C.

    Example:
        ```python
        import numpy as np
        from qmri.thermometry.multiecho import (
            thermometry_signal_model,
            calculate_df_from_temperature,
            fit_multiecho_thermometry,
        )

        # Generate synthetic data at 25°C on a scanner at 123.2 MHz
        centre_frequency_mhz = 123.2
        echo_times = np.linspace(0.001, 0.024, 24)
        df_true = calculate_df_from_temperature(
            25.0, imaging_frequency_mhz=centre_frequency_mhz
        )
        signal = thermometry_signal_model(
            echo_times, 1.0, 0.5, 50.0, 100.0, df_true, 45.0
        )
        signal = signal + np.random.default_rng(0).normal(0, 0.01, signal.shape)

        # Fit the model
        result = fit_multiecho_thermometry(
            signal, echo_times, imaging_frequency_mhz=centre_frequency_mhz
        )
        temp = result.temperature
        uncert = result.temperature_uncertainty
        print(f"Temperature: {temp:.1f} ± {uncert:.2f} °C")
        print(f"R²: {result.r_squared:.4f}")

        # With bootstrap uncertainty
        result_bs = fit_multiecho_thermometry(
            signal,
            echo_times,
            imaging_frequency_mhz=centre_frequency_mhz,
            method="bootstrap",
            n_bootstrap=50,
        )
        print(f"Bootstrap uncertainty: {result_bs.temperature_uncertainty:.2f} °C")
        ```

    Note:
        The temperature-frequency calibration is specific to ethylene glycol.
        For other substances, the fitted frequency difference (df) can still
        be used, but the temperature conversion will not be valid.
    """
    signal = np.asarray(signal, dtype=np.float64)
    echo_times = np.asarray(echo_times, dtype=np.float64)

    if len(signal) != len(echo_times):
        msg = (
            f"Signal length ({len(signal)}) must match "
            f"echo_times length ({len(echo_times)})"
        )
        raise ValueError(msg)
    if method not in ("single", "bootstrap"):
        msg = f"Unknown method: {method!r}. Use 'single' or 'bootstrap'."
        raise ValueError(msg)
    if bootstrap_scheme not in ("residual", "wild"):
        msg = (
            f"Unknown bootstrap_scheme: {bootstrap_scheme!r}. Use 'residual' or 'wild'."
        )
        raise ValueError(msg)
    if method == "bootstrap" and n_bootstrap < 2:
        msg = f"n_bootstrap must be at least 2, got {n_bootstrap}."
        raise ValueError(msg)
    _check_echo_times(
        echo_times, MIN_ECHOES_BOOTSTRAP if method == "bootstrap" else MIN_ECHOES_FIT
    )
    if not np.all(np.isfinite(signal)):
        msg = "signal contains non-finite values (NaN or inf)."
        raise ValueError(msg)
    centre_frequency_mhz = (
        _centre_frequency_hz(magnetic_field_tesla, imaging_frequency_mhz) / 1e6
    )
    df_bounds = _df_bounds(
        echo_times, plausible_temperature_range, centre_frequency_mhz
    )
    sampling = _echo_sampling(echo_times)

    popt, pcov, r_squared_val = _fit_thermometry(echo_times, signal, df_init, df_bounds)
    df = float(popt[4])
    temperature = float(
        calculate_temperature_from_df(df, imaging_frequency_mhz=centre_frequency_mhz)
    )

    if method == "single":
        # Calculate uncertainty from covariance matrix
        df_uncertainty = float(np.sqrt(np.diag(pcov))[4])
        temp_uncertainty = calculate_temperature_uncertainty(
            df_uncertainty, imaging_frequency_mhz=centre_frequency_mhz
        )
        alias = _check_alias(df, df_uncertainty, df_bounds, sampling)
        return _finish_result(
            MultiEchoResult(
                temperature=temperature,
                temperature_uncertainty=temp_uncertainty,
                df=df,
                r_squared=r_squared_val,
                fitted_params=popt,
                n_bootstrap=None,
                alias_ambiguous=alias.ambiguous,
                alias_df=alias.alternative_df,
                alias_temperature=_alias_temperature(alias, centre_frequency_mhz),
                df_bounds=df_bounds,
            ),
            alias,
            centre_frequency_mhz,
            plausible_temperature_range,
            expected_temperature_celsius,
            r_squared_threshold,
        )

    rng = np.random.default_rng(seed=RANDOM_SEED)
    if np.all(np.isfinite(popt)):
        bootstrap_params, bootstrap_r_squared = _residual_bootstrap(
            echo_times,
            signal,
            popt,
            n_bootstrap,
            bootstrap_scheme,
            rng,
            df_init,
            df_bounds,
        )
    else:  # the single fit failed, so there is nothing to resample around
        bootstrap_params = np.full((n_bootstrap, popt.shape[0]), np.nan)
        bootstrap_r_squared = np.full(n_bootstrap, np.nan)
    bootstrap_temperatures = np.asarray(
        calculate_temperature_from_df(
            bootstrap_params[:, 4], imaging_frequency_mhz=centre_frequency_mhz
        ),
        dtype=np.float64,
    )
    summary = _summarise_bootstrap(
        bootstrap_temperatures, bootstrap_r_squared, r_squared_threshold
    )
    alias = _check_alias(
        df,
        _df_uncertainty_from_temperature(summary.robust_sd, centre_frequency_mhz),
        df_bounds,
        sampling,
    )

    return _finish_result(
        MultiEchoResult(
            temperature=temperature,
            temperature_uncertainty=summary.robust_sd,
            df=df,
            r_squared=r_squared_val,
            fitted_params=popt,
            n_bootstrap=n_bootstrap,
            temperature_uncertainty_sd=summary.sd,
            bootstrap_rejected_fraction=summary.rejected_fraction,
            bootstrap_temperatures=bootstrap_temperatures[summary.accepted],
            alias_ambiguous=alias.ambiguous,
            alias_df=alias.alternative_df,
            alias_temperature=_alias_temperature(alias, centre_frequency_mhz),
            df_bounds=df_bounds,
            bootstrap_spread_flag=summary.spread_flag,
        ),
        alias,
        centre_frequency_mhz,
        plausible_temperature_range,
        expected_temperature_celsius,
        r_squared_threshold,
    )


def _finish_result(
    result: MultiEchoResult,
    alias: _AliasCheck,
    centre_frequency_mhz: float,
    plausible_temperature_range: tuple[float, float] | None,
    expected_temperature_celsius: float | None,
    r_squared_threshold: float,
) -> MultiEchoResult:
    """Resolve an ambiguity, set the range and fit flags, and warn if flagged.

    Args:
        result: The result with the single fit's temperature.
        alias: The alias check of the fit.
        centre_frequency_mhz: Scanner centre frequency in MHz.
        plausible_temperature_range: The caller's range (°C), or ``None``.
        expected_temperature_celsius: The caller's expected temperature, or
            ``None``.
        r_squared_threshold: The R² threshold of the fit.

    Returns:
        The result with the reported temperature and the flags.
    """
    fitted_temperature = result.temperature
    resolution = _resolve_ambiguity(
        fitted_temperature,
        alias,
        centre_frequency_mhz,
        plausible_temperature_range,
        expected_temperature_celsius,
    )
    at_bound = result.df_bounds is not None and _df_at_bound(
        result.df, result.df_bounds
    )
    poor_fit = not (result.r_squared >= r_squared_threshold)
    finished = replace(
        result,
        temperature=resolution.temperature,
        fitted_temperature=fitted_temperature,
        candidate_temperatures=resolution.candidates,
        ambiguity_resolution=resolution.resolution,
        df_at_bound=at_bound,
        r_squared_below_threshold=poor_fit,
    )
    _warn_flagged(
        "fit_multiecho_thermometry",
        _flag_reasons(
            finished.alias_ambiguous,
            at_bound,
            poor_fit,
            finished.bootstrap_spread_flag,
        ),
        resolution,
        fitted_temperature,
        stacklevel=3,
    )
    return finished


RegionAnalysisMethod = Literal["regionwise", "voxelwise", "regionwise_bootstrap"]
"""Analysis methods for image-based (segmentation-driven) thermometry fitting."""


@dataclass(frozen=True)
class RegionThermometryResult:
    """Per-region results from segmentation-driven multi-echo thermometry.

    A "region" is the set of voxels sharing a single non-zero integer label in
    the segmentation image. The interpretation of the per-fit arrays depends on
    the analysis method:

    - ``regionwise``: a single fit of the region-mean signal (arrays length 1).
    - ``voxelwise``: one fit per voxel (arrays length ``region_size``).
    - ``regionwise_bootstrap``: one fit per bootstrap sample (arrays length
      ``n_bootstrap``). The single fit of the region-mean signal that gives
      ``temperature`` is not in the arrays.

    Attributes:
        region_id: The integer label of the region in the segmentation.
        region_size: Number of voxels in the region.
        temperature: Representative region temperature in °C. For ``voxelwise``
            this is the inverse-variance weighted mean of the reported voxel
            temperatures; for both region methods it is the temperature of the
            single fit of the region-mean signal. If the region's fit is
            ambiguous it is resolved as in :class:`MultiEchoResult`, and is
            NaN when withheld (see ``ambiguity_resolution``).
        temperature_uncertainty: Fit (statistical) component of the
            standard uncertainty of ``temperature`` in °C, with coverage
            factor ``coverage_factor``. It is not the combined standard
            uncertainty: it excludes the calibration relation, the centre
            frequency, partial volume and the glycol's water content (see the
            module notes). For ``regionwise_bootstrap`` it is 1.4826 × the
            median absolute deviation of the bootstrap temperatures passing
            the R² threshold.
        coverage_factor: Coverage factor k for ``temperature_uncertainty`` (k=1).
        temperature_values: Temperature estimate from each individual fit (°C).
        temperature_uncertainty_values: Per-fit fit (statistical) component
            of the standard uncertainty in °C, derived from the fitted Δf
            covariance.
        r_squared: Coefficient of determination R² for each individual fit.
        fitted_params: Fitted parameters per fit, shape ``(n_fits, 6)``.
        mean_fitted_params: Mean of ``fitted_params`` over fits passing the R²
            threshold, shape ``(6,)`` (NaN if no fit passes).
        signal_values: Signal values fed to each fit, shape ``(n_fits, n_echoes)``.
        temperature_uncertainty_sd: ``regionwise_bootstrap`` only: the plain
            sample standard deviation of the bootstrap temperatures passing the
            R² threshold (°C); ``None`` for the other methods.
        bootstrap_rejected_fraction: ``regionwise_bootstrap`` only: fraction of
            bootstrap fits that failed or fell below the R² threshold; ``None``
            for the other methods.
        alias_ambiguous: ``True`` when an alias of the region's beat cannot be
            excluded (see :class:`MultiEchoResult` and the module notes). For
            the region methods it is checked on the region-mean fit, with the
            reported uncertainty; for ``voxelwise`` it is set if any voxel fit
            or the region summary is ambiguous.
        alias_temperature: Temperature (°C) of the competing alias of the
            region temperature, or ``None`` for irregular echo times or a
            failed fit.
        bootstrap_spread_flag: ``regionwise_bootstrap`` only: as
            :attr:`MultiEchoResult.bootstrap_spread_flag`; ``None`` for the
            other methods.
        fitted_temperature: The region temperature before any ambiguity was
            resolved (°C).
        candidate_temperatures: ``(fitted, alternative)`` region temperatures
            (°C) when ``alias_ambiguous`` is set and there is an alternative,
            else ``None``.
        ambiguity_resolution: As :attr:`MultiEchoResult.ambiguity_resolution`,
            for the region temperature.
        df_at_bound: For the region methods, whether the region-mean fit sits
            at an end of the Δf band; for ``voxelwise``, whether any voxel fit
            does.
        r_squared_below_threshold: For the region methods, whether the
            region-mean fit's R² is below the threshold; for ``voxelwise``,
            whether the median voxel R² is.
    """

    region_id: int
    region_size: int
    temperature: float
    temperature_uncertainty: float
    coverage_factor: float
    temperature_values: NDArray[np.floating]
    temperature_uncertainty_values: NDArray[np.floating]
    r_squared: NDArray[np.floating]
    fitted_params: NDArray[np.floating]
    mean_fitted_params: NDArray[np.floating]
    signal_values: NDArray[np.floating]
    temperature_uncertainty_sd: float | None = None
    bootstrap_rejected_fraction: float | None = None
    alias_ambiguous: bool = False
    alias_temperature: float | None = None
    bootstrap_spread_flag: bool | None = None
    fitted_temperature: float = float("nan")
    candidate_temperatures: tuple[float, float] | None = None
    ambiguity_resolution: AmbiguityResolution | None = None
    df_at_bound: bool = False
    r_squared_below_threshold: bool = False

    @property
    def flagged(self) -> bool:
        """Whether any flag is set: ambiguous, at a bound, poor fit or spread."""
        return bool(
            self.alias_ambiguous
            or self.df_at_bound
            or self.r_squared_below_threshold
            or self.bootstrap_spread_flag
        )

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serialisable dictionary of the region results."""
        return {
            "id": self.region_id,
            "temperature": self.temperature,
            "temperature_uncertainty": [
                self.temperature_uncertainty,
                self.coverage_factor,
            ],
            "region_size": self.region_size,
            "mean_fitted_params": self.mean_fitted_params.tolist(),
            "region_temperature_values": self.temperature_values.tolist(),
            "region_temperature_uncertainty_values": (
                self.temperature_uncertainty_values.tolist()
            ),
            "fitted_params": self.fitted_params.tolist(),
            "signal_values": self.signal_values.tolist(),
            "r_squared": self.r_squared.tolist(),
            "temperature_uncertainty_sd": self.temperature_uncertainty_sd,
            "bootstrap_rejected_fraction": self.bootstrap_rejected_fraction,
            "alias_ambiguous": self.alias_ambiguous,
            "alias_temperature": self.alias_temperature,
            "bootstrap_spread_flag": self.bootstrap_spread_flag,
            "fitted_temperature": self.fitted_temperature,
            "candidate_temperatures": (
                list(self.candidate_temperatures)
                if self.candidate_temperatures is not None
                else None
            ),
            "ambiguity_resolution": self.ambiguity_resolution,
            "df_at_bound": self.df_at_bound,
            "r_squared_below_threshold": self.r_squared_below_threshold,
            "flagged": self.flagged,
        }


def fit_multiecho_thermometry_image(
    signal: NDArray[np.floating],
    segmentation: NDArray[np.floating],
    echo_times: NDArray[np.floating],
    magnetic_field_tesla: float | None = None,
    method: RegionAnalysisMethod = "regionwise",
    n_bootstrap: int = 100,
    r_squared_threshold: float = R_SQUARED_THRESHOLD,
    df_init: DfInitMethod = "multistart",
    *,
    imaging_frequency_mhz: float | None = None,
    plausible_temperature_range: tuple[float, float]
    | None = DEFAULT_PLAUSIBLE_TEMPERATURE_RANGE,
    expected_temperature_celsius: float | None = None,
) -> tuple[NDArray[np.floating], list[RegionThermometryResult]]:
    r"""Fit multi-echo thermometry over a segmented image volume.

    The segmentation defines discrete regions by integer label; label ``0`` is
    treated as background and ignored. Each non-zero region is fitted with the
    dual-resonance model and the fitted frequency difference is converted to
    temperature with the ethylene-glycol calibration.

    The arrays must be co-located in world space: ``signal`` is the 4D
    magnitude volume ``(nx, ny, nz, n_echoes)`` and ``segmentation`` is the 3D
    label map ``(nx, ny, nz)``. ``echo_times`` must have length ``n_echoes`` and
    be in seconds.

    Args:
        signal: Multi-echo magnitude data, shape ``(nx, ny, nz, n_echoes)``.
        segmentation: Integer label map, shape ``(nx, ny, nz)``.
        echo_times: Echo times in seconds, shape ``(n_echoes,)``.
        magnetic_field_tesla: Magnetic field strength $B_0$ in tesla. Give this
            or ``imaging_frequency_mhz``, not both. Use the actual field, not
            the nominal one (see the module notes on field strength).
        method: Analysis method:

            - ``"regionwise"``: fit the mean signal within each region once and
              assign the resulting temperature to every voxel in the region.
              Uncertainty comes from the fitted Δf covariance.
            - ``"voxelwise"``: fit each voxel independently; the region summary
              is an inverse-variance weighted mean of voxel temperatures.
            - ``"regionwise_bootstrap"``: fit the mean signal within each
              region once, as ``"regionwise"``, and report that temperature.
              For the uncertainty, resample the region's voxels with
              replacement (every echo of a voxel is kept), fit each sample's
              mean signal starting from the single fit's parameters, and
              report 1.4826 × the median absolute deviation of the sample
              temperatures with $R^2 \geq$ ``r_squared_threshold``. The
              voxel bootstrap treats voxels as independent; spatially
              correlated noise (for example from interpolation or
              filtering) makes it underestimate the uncertainty.
        n_bootstrap: Number of bootstrap samples (``regionwise_bootstrap``
            only). Must be at least 2.
        r_squared_threshold: Minimum R² for a fit to contribute to
            ``mean_fitted_params`` and to bootstrap summaries.
        df_init: Frequency starting-value strategy — ``"multistart"`` (default),
            ``"fixed"`` or ``"lombscargle"``. See :data:`DfInitMethod`.
        imaging_frequency_mhz: Scanner centre frequency in MHz (DICOM
            ``ImagingFrequency``). Recommended over ``magnetic_field_tesla``.
        plausible_temperature_range: ``(low, high)`` in °C; every fit's Δf is
            bounded to the corresponding band. Default
            :data:`DEFAULT_PLAUSIBLE_TEMPERATURE_RANGE` (273-416 K); ``None``
            bounds it to :func:`identifiable_df_band` instead. See
            :func:`fit_multiecho_thermometry` and the module notes on
            aliasing; each region reports ``alias_ambiguous`` and
            ``alias_temperature``.
        expected_temperature_celsius: Expected phantom temperature (°C),
            used only to choose between the candidates of an ambiguous fit
            (per voxel for ``voxelwise``, and for each region). See
            :func:`fit_multiecho_thermometry` and
            :data:`AMBIGUOUS_RESULT_POLICY`; a withheld region gets NaN in
            the map.

    Returns:
        A tuple ``(temperature_map, results)`` where ``temperature_map`` is a 3D
        array of temperatures in °C co-located with the segmentation, and
        ``results`` is a list of :class:`RegionThermometryResult`, one per
        non-empty region (in ascending label order).

    Raises:
        ValueError: If the array dimensions or echo-time length are inconsistent,
            if ``method`` is not recognised, if both or neither of
            ``magnetic_field_tesla`` and ``imaging_frequency_mhz`` are given, or
            if ``n_bootstrap`` is less than 2 for ``regionwise_bootstrap``, or
            if ``plausible_temperature_range`` is invalid.

    Warns:
        ThermometryResultWarning: Once per flagged region (see
            :attr:`RegionThermometryResult.flagged`).
    """
    signal = np.asarray(signal, dtype=np.float64)
    segmentation = np.asarray(segmentation)
    echo_times = np.asarray(echo_times, dtype=np.float64)

    if signal.ndim != 4:
        msg = f"signal must be 4D (nx, ny, nz, n_echoes), got {signal.ndim}D"
        raise ValueError(msg)
    if segmentation.ndim != 3:
        msg = f"segmentation must be 3D (nx, ny, nz), got {segmentation.ndim}D"
        raise ValueError(msg)
    if segmentation.shape != signal.shape[:3]:
        msg = (
            "segmentation shape must match the spatial shape of signal: "
            f"{segmentation.shape} != {signal.shape[:3]}"
        )
        raise ValueError(msg)
    if echo_times.shape[0] != signal.shape[-1]:
        msg = (
            f"echo_times length ({echo_times.shape[0]}) must match the number "
            f"of echoes ({signal.shape[-1]})"
        )
        raise ValueError(msg)
    if method not in ("regionwise", "voxelwise", "regionwise_bootstrap"):
        msg = (
            f"Unknown method: {method!r}. Use 'regionwise', 'voxelwise', or "
            "'regionwise_bootstrap'."
        )
        raise ValueError(msg)
    if method == "regionwise_bootstrap" and n_bootstrap < 2:
        msg = f"n_bootstrap must be at least 2, got {n_bootstrap}."
        raise ValueError(msg)
    _check_echo_times(echo_times, MIN_ECHOES_FIT)
    centre_frequency_mhz = (
        _centre_frequency_hz(magnetic_field_tesla, imaging_frequency_mhz) / 1e6
    )
    df_bounds = _df_bounds(
        echo_times, plausible_temperature_range, centre_frequency_mhz
    )
    sampling = _echo_sampling(echo_times)

    n_echoes = signal.shape[-1]
    n_params = 6

    temperature_map: NDArray[np.float64] = np.zeros(
        segmentation.shape, dtype=np.float64
    )

    regions = np.unique(segmentation)
    regions = regions[regions != 0]  # exclude background
    results: list[RegionThermometryResult] = []

    for region in regions:
        region_mask = segmentation == region
        region_size = int(np.sum(region_mask))
        if region_size == 0:
            continue

        temperature_values_list: list[float] = []
        uncertainty_values_list: list[float] = []
        fitted_params_list: list[NDArray[np.floating]] = []
        signal_values_list: list[NDArray[np.floating]] = []
        r_squared_list: list[float] = []

        region_temperature: float = float("nan")
        region_uncertainty: float = float("nan")
        region_uncertainty_sd: float | None = None
        region_rejected_fraction: float | None = None
        region_alias = _AliasCheck(False, None)
        region_spread_flag: bool | None = None
        region_at_bound = False
        region_poor_fit = False

        if method == "regionwise":
            region_signal = np.array(
                [
                    float(np.mean(signal[..., echo][region_mask]))
                    for echo in range(n_echoes)
                ]
            )
            popt, pcov, r_squared_value = _fit_thermometry(
                echo_times, region_signal, df_init, df_bounds
            )
            df = float(popt[4])
            df_uncertainty = float(np.sqrt(np.diag(pcov))[4])
            region_alias = _check_alias(df, df_uncertainty, df_bounds, sampling)
            region_at_bound = _df_at_bound(df, df_bounds)
            region_poor_fit = not (r_squared_value >= r_squared_threshold)
            region_temperature = float(
                calculate_temperature_from_df(
                    df, imaging_frequency_mhz=centre_frequency_mhz
                )
            )
            region_uncertainty = calculate_temperature_uncertainty(
                df_uncertainty, imaging_frequency_mhz=centre_frequency_mhz
            )

            temperature_values_list.append(region_temperature)
            uncertainty_values_list.append(region_uncertainty)
            fitted_params_list.append(popt)
            signal_values_list.append(region_signal)
            r_squared_list.append(r_squared_value)

        elif method == "voxelwise":
            any_voxel_ambiguous = False
            for index in np.argwhere(region_mask):
                i, j, k = (int(index[0]), int(index[1]), int(index[2]))
                voxel_signal = signal[i, j, k, :]
                popt, pcov, r_squared_value = _fit_thermometry(
                    echo_times, voxel_signal, df_init, df_bounds
                )
                df = float(popt[4])
                df_uncertainty = float(np.sqrt(np.diag(pcov))[4])
                voxel_alias = _check_alias(df, df_uncertainty, df_bounds, sampling)
                any_voxel_ambiguous |= voxel_alias.ambiguous
                region_at_bound |= _df_at_bound(df, df_bounds)
                # Each voxel reports its resolved temperature (NaN if withheld).
                voxel_temperature = _resolve_ambiguity(
                    float(
                        calculate_temperature_from_df(
                            df, imaging_frequency_mhz=centre_frequency_mhz
                        )
                    ),
                    voxel_alias,
                    centre_frequency_mhz,
                    plausible_temperature_range,
                    expected_temperature_celsius,
                ).temperature
                voxel_uncertainty = calculate_temperature_uncertainty(
                    df_uncertainty, imaging_frequency_mhz=centre_frequency_mhz
                )
                temperature_map[i, j, k] = voxel_temperature

                temperature_values_list.append(voxel_temperature)
                uncertainty_values_list.append(voxel_uncertainty)
                fitted_params_list.append(popt)
                signal_values_list.append(voxel_signal)
                r_squared_list.append(r_squared_value)

            uncertainty_values = np.array(uncertainty_values_list)
            voxel_temperatures = np.array(temperature_values_list)
            # Failed voxel fits (NaN) carry no weight.
            usable = (
                np.isfinite(uncertainty_values)
                & np.isfinite(voxel_temperatures)
                & (uncertainty_values != 0)
            )
            weights = np.divide(
                1.0,
                uncertainty_values**2,
                where=usable,
                out=np.zeros_like(uncertainty_values),
            )
            weight_sum = float(np.sum(weights))
            if weight_sum > 0:
                region_temperature = float(
                    np.sum(weights[usable] * voxel_temperatures[usable]) / weight_sum
                )
                region_uncertainty = float(np.sqrt(1.0 / weight_sum))
            else:
                region_temperature = float("nan")
                region_uncertainty = float("nan")
            region_check = _check_alias(
                float(
                    calculate_df_from_temperature(
                        region_temperature, imaging_frequency_mhz=centre_frequency_mhz
                    )
                ),
                _df_uncertainty_from_temperature(
                    region_uncertainty, centre_frequency_mhz
                ),
                df_bounds,
                sampling,
            )
            region_alias = _AliasCheck(
                region_check.ambiguous or any_voxel_ambiguous,
                region_check.alternative_df,
            )
            voxel_r_squared = np.array(r_squared_list)
            finite_r_squared = voxel_r_squared[np.isfinite(voxel_r_squared)]
            region_poor_fit = not (
                finite_r_squared.size > 0
                and float(np.median(finite_r_squared)) >= r_squared_threshold
            )

        else:  # regionwise_bootstrap
            flat_signal = signal.reshape(-1, n_echoes)
            region_flat_indices = np.where(region_mask.flatten())[0]
            # The reported temperature is the single fit of the region mean;
            # the voxel bootstrap only supplies its uncertainty.
            full_signal = np.mean(flat_signal[region_flat_indices], axis=0)
            full_popt, _, full_r_squared = _fit_thermometry(
                echo_times, full_signal, df_init, df_bounds
            )
            region_at_bound = _df_at_bound(float(full_popt[4]), df_bounds)
            region_poor_fit = not (full_r_squared >= r_squared_threshold)
            region_temperature = float(
                calculate_temperature_from_df(
                    full_popt[4], imaging_frequency_mhz=centre_frequency_mhz
                )
            )

            rng = np.random.default_rng(seed=RANDOM_SEED)
            for _ in range(n_bootstrap):
                sampled_indices = rng.choice(
                    region_flat_indices, size=region_size, replace=True
                )
                region_signal = np.mean(flat_signal[sampled_indices], axis=0)
                popt, pcov, r_squared_value = _refit_from(
                    echo_times, region_signal, full_popt, df_init, df_bounds
                )
                df = float(popt[4])
                df_uncertainty = float(np.sqrt(np.diag(pcov))[4])
                temperature_values_list.append(
                    float(
                        calculate_temperature_from_df(
                            df, imaging_frequency_mhz=centre_frequency_mhz
                        )
                    )
                )
                uncertainty_values_list.append(
                    calculate_temperature_uncertainty(
                        df_uncertainty, imaging_frequency_mhz=centre_frequency_mhz
                    )
                )
                fitted_params_list.append(popt)
                signal_values_list.append(region_signal)
                r_squared_list.append(r_squared_value)

            summary = _summarise_bootstrap(
                np.array(temperature_values_list),
                np.array(r_squared_list),
                r_squared_threshold,
            )
            region_uncertainty = summary.robust_sd
            region_uncertainty_sd = summary.sd
            region_rejected_fraction = summary.rejected_fraction
            region_alias = _check_alias(
                float(full_popt[4]),
                _df_uncertainty_from_temperature(
                    summary.robust_sd, centre_frequency_mhz
                ),
                df_bounds,
                sampling,
            )
            region_spread_flag = summary.spread_flag

        fitted_region_temperature = region_temperature
        resolution = _resolve_ambiguity(
            fitted_region_temperature,
            region_alias,
            centre_frequency_mhz,
            plausible_temperature_range,
            expected_temperature_celsius,
        )
        region_temperature = resolution.temperature
        if method != "voxelwise":
            temperature_map[region_mask] = region_temperature
        _warn_flagged(
            f"fit_multiecho_thermometry_image, region {int(region)}",
            _flag_reasons(
                region_alias.ambiguous,
                region_at_bound,
                region_poor_fit,
                region_spread_flag,
            ),
            resolution,
            fitted_region_temperature,
            stacklevel=2,
        )

        r_squared = np.array(r_squared_list)
        fitted_params = np.array(fitted_params_list)
        passing_mask = r_squared >= r_squared_threshold
        if fitted_params.size > 0 and np.any(passing_mask):
            mean_fitted_params = np.mean(fitted_params[passing_mask], axis=0)
        else:
            mean_fitted_params = np.full(n_params, np.nan)

        results.append(
            RegionThermometryResult(
                region_id=int(region),
                region_size=region_size,
                temperature=region_temperature,
                temperature_uncertainty=region_uncertainty,
                coverage_factor=1.0,
                temperature_values=np.array(temperature_values_list),
                temperature_uncertainty_values=np.array(uncertainty_values_list),
                r_squared=r_squared,
                fitted_params=fitted_params,
                mean_fitted_params=mean_fitted_params,
                signal_values=np.array(signal_values_list),
                temperature_uncertainty_sd=region_uncertainty_sd,
                bootstrap_rejected_fraction=region_rejected_fraction,
                alias_ambiguous=region_alias.ambiguous,
                alias_temperature=_alias_temperature(
                    region_alias, centre_frequency_mhz
                ),
                bootstrap_spread_flag=region_spread_flag,
                fitted_temperature=fitted_region_temperature,
                candidate_temperatures=resolution.candidates,
                ambiguity_resolution=resolution.resolution,
                df_at_bound=region_at_bound,
                r_squared_below_threshold=region_poor_fit,
            )
        )

    return temperature_map, results
