"""Draw the thermometry uncertainty-budget figure for the user guide.

The figure sets the "±" that qmri reports for multi-echo ethylene-glycol (EG)
thermometry beside the terms that the "±" leaves out. Every value is synthetic
or taken from published literature; no scanner data is used.

- **Fit "±"**: synthetic magnitude signals from
  :func:`qmri.thermometry.thermometry_signal_model`, with Gaussian noise added,
  are fitted with :func:`qmri.thermometry.fit_multiecho_thermometry`. The bar is
  the median of the reported ``temperature_uncertainty``; the script also prints
  the standard deviation of the fitted temperatures as a cross-check.
- **Calibration**: the difference, at 10, 20 and 25 °C, between the relation
  qmri uses and other published EG calibrations: Van Geet (1968), Neuman as
  quoted by Van Geet (1968), and a straight line fitted here to the glycol data
  in Table I of Raiford, Fisk and Becker (1979).
- **Readout chemical-shift displacement**: a worked example of
  ``(1.02e8 / f0) * G * df / BW`` with an assumed readout bandwidth and an
  assumed B0 gradient. The size depends on both.
- **Water in the EG** and **partial volume** have no published size and are
  drawn as "not quantified" markers.

Run from the repository root::

    uv run python scripts/thermometry_uncertainty_budget.py

References:
    Van Geet AL. Calibration of the methanol and glycol nuclear magnetic
    resonance thermometers with a static thermistor probe. Anal Chem
    1968;40(14):2227-2229. doi:10.1021/ac50158a064

    Raiford DS, Fisk CL, Becker ED. Calibration of methanol and ethylene glycol
    nuclear magnetic resonance thermometers. Anal Chem 1979;51(12):2050-2051.
    doi:10.1021/ac50048a040
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch
from qmri.constants import GAMMA_H
from qmri.thermometry import (
    calculate_df_from_temperature,
    fit_multiecho_thermometry,
    thermometry_signal_model,
)

OUTPUT = (
    Path(__file__).resolve().parent.parent
    / "docs"
    / "user-guide"
    / "img"
    / "thermometry-uncertainty-budget.png"
)

# --- Synthetic acquisition for the fit "±" ---------------------------------
FIELD_TESLA = 3.0
TEMPERATURE_C = 20.0
ECHO_TIMES_S = np.arange(1, 49) * 1.0e-3  # 48 echoes, 1-48 ms, 1 ms apart
AMPLITUDES = (1.0, 0.5)  # CH2 : OH protons are 4 : 2
R2STAR_PER_S = (30.0, 40.0)
SNR = 100.0  # first-echo signal divided by the noise standard deviation
N_REALISATIONS = 1000
SEED = 20261210

# --- Calibration comparison ------------------------------------------------
# qmri's relation in kelvin: T = 466.5 - 102.00 * dd, with dd in ppm.
QMRI_INTERCEPT_K = 466.5
QMRI_SLOPE_K_PER_PPM = 102.00
CALIBRATION_TEMPERATURES_C = (10.0, 20.0, 25.0)
VAN_GEET_MHZ = 60.0  # both 1968 relations are in Hz at 60 MHz
# Raiford et al. (1979) Table I, glycol, 220 MHz: T (K) and dv (Hz).
# Duplicate readings (two Varian samples) are averaged.
RAIFORD_MHZ = 220.0
RAIFORD_T_K = np.array([303.4, 314.4, 327.6, 339.9, 352.8, 372.4])
RAIFORD_DV_HZ = np.array(
    [(353.3 + 353.2) / 2, 330.0, (300.1 + 300.0) / 2, 279.0, 246.8, 202.5]
)

# --- Readout chemical-shift displacement: ASSUMED values -------------------
READOUT_BANDWIDTH_HZ_PER_PIXEL = 500.0
B0_GRADIENT_HZ_PER_PIXEL = 1.0

# --- Colours (validated categorical slots 1 and 2, light mode) -------------
BLUE = "#257de0"
ORANGE = "#f47230"
TEXT = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#e5e5e5"


def fit_uncertainty() -> tuple[float, float, int]:
    """Return the median reported "±", the SD of fitted temperatures, and failures.

    Fits that land more than 5 K from the true temperature (a wrong frequency
    alias) are counted and left out of both statistics.
    """
    rng = np.random.default_rng(SEED)
    df = calculate_df_from_temperature(TEMPERATURE_C, FIELD_TESLA)
    clean = thermometry_signal_model(
        ECHO_TIMES_S,
        AMPLITUDES[0],
        AMPLITUDES[1],
        R2STAR_PER_S[0],
        R2STAR_PER_S[1],
        df,
        0.0,
    )
    sigma = clean[0] / SNR
    temperatures = np.empty(N_REALISATIONS)
    reported = np.empty(N_REALISATIONS)
    for i in range(N_REALISATIONS):
        noisy = clean + rng.normal(0.0, sigma, clean.size)
        result = fit_multiecho_thermometry(noisy, ECHO_TIMES_S, FIELD_TESLA)
        temperatures[i] = result.temperature
        reported[i] = result.temperature_uncertainty
    good = np.abs(temperatures - TEMPERATURE_C) <= 5.0
    return (
        float(np.median(reported[good])),
        float(np.std(temperatures[good], ddof=1)),
        int(np.sum(~good)),
    )


def calibration_differences() -> dict[str, np.ndarray]:
    """Return each published calibration minus qmri's, in K, at 10, 20 and 25 °C."""
    t_k = np.array(CALIBRATION_TEMPERATURES_C) + 273.15
    dd_ppm = (QMRI_INTERCEPT_K - t_k) / QMRI_SLOPE_K_PER_PPM
    dv60 = dd_ppm * VAN_GEET_MHZ
    van_geet = 466.0 - 1.694 * dv60
    neuman = 466.5 - 1.691 * dv60
    slope, intercept = np.polyfit(RAIFORD_DV_HZ / RAIFORD_MHZ, RAIFORD_T_K, 1)
    raiford_fit = intercept + slope * dd_ppm
    return {
        "Van Geet 1968": van_geet - t_k,
        "Neuman, quoted by Van Geet 1968": neuman - t_k,
        "line fitted to Raiford et al. 1979": raiford_fit - t_k,
    }


def readout_bias() -> tuple[float, float]:
    """Return the worked-example displacement (pixels) and temperature bias (K)."""
    df = calculate_df_from_temperature(TEMPERATURE_C, FIELD_TESLA)
    f0 = GAMMA_H * FIELD_TESLA
    displacement = df / READOUT_BANDWIDTH_HZ_PER_PIXEL
    bias = 1.02e8 / f0 * B0_GRADIENT_HZ_PER_PIXEL * displacement
    return float(displacement), float(bias)


def main() -> None:
    """Compute the terms, print them, and write the figure."""
    fit_pm, fit_sd, failures = fit_uncertainty()
    calibrations = calibration_differences()
    displacement, bias = readout_bias()

    print(f"Fit '±' (median reported): {fit_pm:.3f} K")
    print(f"SD of fitted temperatures: {fit_sd:.3f} K")
    print(f"Fits off by more than 5 K: {failures} of {N_REALISATIONS}")
    for name, values in calibrations.items():
        print(f"{name}: " + " / ".join(f"{v:+.2f}" for v in values) + " K")
    print(f"Readout displacement {displacement:.2f} pixel, bias {bias:.2f} K")

    rows = [
        "Fit ± (what qmri reports)",
        "Calibration relation",
        "Readout chemical-shift\ndisplacement",
        "Water in the EG",
        "Partial volume",
    ]
    y = np.arange(len(rows))[::-1]
    height = 0.5

    fig, ax = plt.subplots(figsize=(8.0, 4.2), dpi=150)
    ax.set_facecolor("white")
    fig.patch.set_facecolor("white")

    # Row 0: the fit "±".
    ax.barh(y[0], fit_pm, height=height, color=BLUE, edgecolor="white")
    ax.text(
        fit_pm + 0.03,
        y[0],
        f"{fit_pm:.2f} K  synthetic fit, {len(ECHO_TIMES_S)} echoes, SNR {SNR:.0f}",
        va="center",
        color=TEXT,
        fontsize=9,
    )

    # Row 1: calibration spread, range across 10-25 °C, dots at 20 °C.
    all_values = np.concatenate(list(calibrations.values()))
    low, high = float(all_values.min()), float(all_values.max())
    ax.barh(
        y[1],
        high - low,
        left=low,
        height=height,
        color=ORANGE,
        alpha=0.35,
        edgecolor="white",
    )
    at_20 = [values[1] for values in calibrations.values()]
    ax.plot(at_20, [y[1]] * len(at_20), "o", color=ORANGE, markersize=6, mec="white")
    ax.text(
        high + 0.03,
        y[1],
        f"{low:.1f}–{high:.1f} K  published calibrations,\n10–25 °C (dots: 20 °C)",
        va="center",
        color=TEXT,
        fontsize=9,
    )

    # Row 2: readout bias, worked example with assumed values.
    ax.barh(
        y[2],
        bias,
        height=height,
        color="white",
        edgecolor=ORANGE,
        hatch="///",
        linewidth=1.2,
    )
    ax.text(
        bias + 0.03,
        y[2],
        f"{bias:.2f} K  worked example, ASSUMED: {READOUT_BANDWIDTH_HZ_PER_PIXEL:.0f}"
        f" Hz/pixel,\nB0 gradient {B0_GRADIENT_HZ_PER_PIXEL:.0f} Hz/pixel;"
        " depends on bandwidth and shim",
        va="center",
        color=TEXT,
        fontsize=9,
    )

    # Rows 3-4: no published size.
    for row in (3, 4):
        ax.plot(0.02, y[row], marker="x", color=TEXT_SECONDARY, markersize=8, mew=1.5)
        ax.text(
            0.07,
            y[row],
            "not quantified: no published size",
            va="center",
            color=TEXT_SECONDARY,
            fontsize=9,
            style="italic",
        )

    ax.set_yticks(y)
    ax.set_yticklabels(rows, color=TEXT, fontsize=9.5)
    ax.set_xlim(0.0, 2.6)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_xlabel(
        "Size (K): standard uncertainty for the fit, offset for the other terms",
        color=TEXT,
        fontsize=9.5,
    )
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(TEXT_SECONDARY)
    ax.tick_params(axis="x", colors=TEXT_SECONDARY, labelsize=9)
    ax.tick_params(axis="y", length=0)

    ax.legend(
        handles=[
            Patch(color=BLUE, label="included in the ±"),
            Patch(color=ORANGE, alpha=0.6, label="left out of the ±"),
        ],
        loc="lower right",
        frameon=False,
        fontsize=9,
    )
    ax.set_title(
        "EG thermometry at 3 T, 20 °C: the fit ± beside the terms it leaves out",
        color=TEXT,
        fontsize=10.5,
        loc="left",
    )
    fig.text(
        0.01,
        0.01,
        "Synthetic and literature values only. Not shown: the centre-frequency"
        " value, which moves T by (193.35 − T) × its relative error.",
        color=TEXT_SECONDARY,
        fontsize=8,
    )
    fig.tight_layout(rect=(0.0, 0.04, 1.0, 1.0))
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT)
    print(f"Wrote {OUTPUT}")


if __name__ == "__main__":
    main()
