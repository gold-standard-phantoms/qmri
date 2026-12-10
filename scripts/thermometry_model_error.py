"""Compare the bootstrap uncertainty with the real spread, with and without model error.

The residual bootstrap of :func:`qmri.thermometry.fit_multiecho_thermometry`
assumes the signal model is right. This script measures what it reports when
the model is wrong, and prints one row per scenario:

- ``gaussian``: the model, with white Gaussian noise (no model error);
- ``hetero``: the model, with noise whose SD grows fourfold along the train;
- ``rician``: magnitude of a complex two-peak signal with complex noise at low
  SNR (late echoes near the noise floor);
- ``gaussdecay``: model error, a Gaussian (inhomogeneous-field) envelope
  instead of the exponential one;
- ``water``: model error, a small third resonance 0.6 ppm from the hydroxyl.

For each scenario, 40 noise realisations of a 15 °C phantom at 123.2 MHz
(32 echoes from 1.0 ms at 2.16 ms spacing, noise SD 0.01) are fitted with the
residual and wild bootstraps (n_bootstrap = 100) and with the single fit. The
"real" spread is the SD of the 40 fitted temperatures. Fits more than 5 °C
from the truth are on the alias of the beat (see the user guide); they are
counted and left out of the real spread, so that it measures the noise.

The numbers depend slightly on the NumPy and SciPy versions.

Usage:
    uv run python scripts/thermometry_model_error.py            # every scenario
    uv run python scripts/thermometry_model_error.py water      # one scenario
"""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING

import numpy as np
from qmri.thermometry import multiecho

if TYPE_CHECKING:
    from numpy.typing import NDArray

CENTRE_FREQUENCY_MHZ = 123.2
ECHO_TIMES = 1.0e-3 + 2.16e-3 * np.arange(32)
TRUE_TEMPERATURE = 15.0
N_REALISATIONS = 40
N_BOOTSTRAP = 100
ALIAS_DISTANCE = 5.0
SCENARIOS = ("gaussian", "hetero", "rician", "gaussdecay", "water")

DF = float(
    multiecho.calculate_df_from_temperature(
        TRUE_TEMPERATURE, imaging_frequency_mhz=CENTRE_FREQUENCY_MHZ
    )
)
PARAMS = np.array([1.0, 0.5, 20.0, 25.0, DF, 30.0])
CLEAN = multiecho.thermometry_signal_model(ECHO_TIMES, *PARAMS)


def simulate(scenario: str, rng: np.random.Generator) -> NDArray[np.float64]:
    """Return one noisy signal for ``scenario``."""
    t = ECHO_TIMES
    beat = np.exp(1j * (2 * np.pi * DF * t + np.deg2rad(30)))
    if scenario == "gaussian":
        return CLEAN + rng.normal(0, 0.01, t.shape)
    if scenario == "hetero":
        sd = 0.005 * (1 + 3 * (t - t[0]) / (t[-1] - t[0]))
        return CLEAN + rng.normal(0, 1, t.shape) * sd
    if scenario == "rician":
        sd = 0.05
        complex_signal = 1.0 * np.exp(-20 * t) + 0.5 * np.exp(-25 * t) * beat
        noise = rng.normal(0, sd, t.shape) + 1j * rng.normal(0, sd, t.shape)
        return np.abs(complex_signal + noise)
    if scenario == "gaussdecay":
        envelope = np.exp(-((t / 0.04) ** 2))
        return np.abs(envelope * (1.0 + 0.5 * beat)) + rng.normal(0, 0.01, t.shape)
    if scenario == "water":
        water = (
            0.05
            * np.exp(-15 * t)
            * np.exp(1j * 2 * np.pi * (DF + 0.6 * CENTRE_FREQUENCY_MHZ) * t)
        )
        complex_signal = 1.0 * np.exp(-20 * t) + 0.5 * np.exp(-25 * t) * beat + water
        return np.abs(complex_signal) + rng.normal(0, 0.01, t.shape)
    msg = f"Unknown scenario: {scenario!r}. Use one of {SCENARIOS}."
    raise SystemExit(msg)


def run(scenario: str) -> str:
    """Return the summary row for ``scenario``."""
    rng = np.random.default_rng(7)
    temperatures, u_residual, u_wild, u_covariance = [], [], [], []
    for _ in range(N_REALISATIONS):
        signal = simulate(scenario, rng)
        common = {"imaging_frequency_mhz": CENTRE_FREQUENCY_MHZ}
        residual = multiecho.fit_multiecho_thermometry(
            signal, ECHO_TIMES, method="bootstrap", n_bootstrap=N_BOOTSTRAP, **common
        )
        wild = multiecho.fit_multiecho_thermometry(
            signal,
            ECHO_TIMES,
            method="bootstrap",
            n_bootstrap=N_BOOTSTRAP,
            bootstrap_scheme="wild",
            **common,
        )
        single = multiecho.fit_multiecho_thermometry(signal, ECHO_TIMES, **common)
        temperatures.append(residual.temperature)
        u_residual.append(residual.temperature_uncertainty)
        u_wild.append(wild.temperature_uncertainty)
        u_covariance.append(single.temperature_uncertainty)
    t = np.array(temperatures)
    keep = np.abs(t - TRUE_TEMPERATURE) < ALIAS_DISTANCE
    t_kept = t[keep]
    real_sd = float(np.std(t_kept, ddof=1))
    bias = float(np.mean(t_kept) - TRUE_TEMPERATURE)
    u_res = float(np.median(np.array(u_residual)[keep]))
    return (
        f"| {scenario} | {real_sd:.3f} | {bias:+.3f} | {u_res:.3f} "
        f"| {np.median(np.array(u_wild)[keep]):.3f} "
        f"| {np.median(np.array(u_covariance)[keep]):.3f} "
        f"| {u_res / real_sd:.1f} | {int(np.count_nonzero(~keep))} |"
    )


def main() -> None:
    """Print the table for the scenarios named on the command line (or all)."""
    scenarios = sys.argv[1:] or list(SCENARIOS)
    print(
        "| Scenario | Real SD (°C) | Bias (°C) | Residual u | Wild u "
        "| Covariance u | Residual u / real SD | Alias fits left out |"
    )
    print("|---|---|---|---|---|---|---|---|")
    for scenario in scenarios:
        print(run(scenario), flush=True)


if __name__ == "__main__":
    main()
