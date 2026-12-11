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
  quoted by Van Geet (1968), and straight lines fitted here to the glycol data
  in Table I of Raiford, Fisk and Becker (1979). The Raiford line depends on
  which points are fitted, so it is drawn as the range over several choices.
- **Centre frequency**: the shift from supplying a nominal 3.0 T on a scanner
  whose field is 2.89 T, which is off the scale of the figure.
- **Readout chemical-shift displacement**: a worked example of
  ``(1.02e8 / f0) * G * df / BW`` with an assumed readout bandwidth and an
  assumed B0 gradient. The size depends on both.
- **Water in the EG** and **partial volume** are not quantified and are drawn
  as markers.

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
# Raiford et al. (1979) Table I, glycol, 220 MHz: T (K) and dv (Hz). Two
# temperatures have duplicate readings (two Varian samples).
RAIFORD_MHZ = 220.0
RAIFORD_T_K = np.array([303.4, 303.4, 314.4, 327.6, 327.6, 339.9, 352.8, 372.4])
RAIFORD_DV_HZ = np.array([353.3, 353.2, 330.0, 300.1, 300.0, 279.0, 246.8, 202.5])

# --- Centre frequency: nominal 3.0 T supplied for a 2.89 T scanner ---------
NOMINAL_FIELD_TESLA = 3.0
ACTUAL_FIELD_TESLA = 2.89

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


def _raiford_lines(dd_ppm: np.ndarray, t_k: np.ndarray) -> dict[str, np.ndarray]:
    """Return lines fitted to Raiford et al.'s glycol data, minus qmri's, in K.

    The offset depends on which points are fitted, so several reasonable
    choices are returned: duplicates averaged, all readings, the 339.9 K point
    (the largest residual) dropped, and only the points below 345 K.
    """
    temps = np.unique(RAIFORD_T_K)
    averaged = np.array(
        [RAIFORD_DV_HZ[np.isclose(RAIFORD_T_K, t)].mean() for t in temps]
    )
    choices = {
        "duplicates averaged": (temps, averaged),
        "all readings": (RAIFORD_T_K, RAIFORD_DV_HZ),
        "339.9 K dropped": (temps[temps != 339.9], averaged[temps != 339.9]),
        "below 345 K": (temps[temps < 345.0], averaged[temps < 345.0]),
    }
    out = {}
    for name, (t_fit, dv_fit) in choices.items():
        slope, intercept = np.polyfit(dv_fit / RAIFORD_MHZ, t_fit, 1)
        out[name] = intercept + slope * dd_ppm - t_k
    return out


def calibration_differences() -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Return published calibrations minus qmri's, in K, at 10, 20 and 25 °C.

    Returns:
        The Van Geet and Neuman relations, then the Raiford lines (one per
        fitting choice).
    """
    t_k = np.array(CALIBRATION_TEMPERATURES_C) + 273.15
    dd_ppm = (QMRI_INTERCEPT_K - t_k) / QMRI_SLOPE_K_PER_PPM
    dv60 = dd_ppm * VAN_GEET_MHZ
    van_geet = 466.0 - 1.694 * dv60
    neuman = 466.5 - 1.691 * dv60
    relations = {
        "Van Geet 1968": van_geet - t_k,
        "Neuman, quoted by Van Geet 1968": neuman - t_k,
    }
    return relations, _raiford_lines(dd_ppm, t_k)


def centre_frequency_bias() -> float:
    """Return the shift (K) from supplying the nominal field for the actual one.

    With a relative error eps in f0, T moves by (193.35 - T) * eps / (1 + eps);
    a too-high f0 reads warm.
    """
    eps = NOMINAL_FIELD_TESLA / ACTUAL_FIELD_TESLA - 1.0
    return float((193.35 - TEMPERATURE_C) * eps / (1.0 + eps))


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
    relations, raiford = calibration_differences()
    displacement, bias = readout_bias()
    f0_bias = centre_frequency_bias()

    print(f"Fit '±' (median reported): {fit_pm:.3f} K")
    print(f"SD of fitted temperatures: {fit_sd:.3f} K")
    print(f"Fits off by more than 5 K: {failures} of {N_REALISATIONS}")
    for name, values in relations.items():
        print(f"{name}: " + " / ".join(f"{v:+.2f}" for v in values) + " K")
    for name, values in raiford.items():
        print(
            f"Raiford line, {name}: " + " / ".join(f"{v:+.2f}" for v in values) + " K"
        )
    print(f"Readout displacement {displacement:.2f} pixel, bias {bias:.2f} K")
    print(
        f"Centre frequency, {NOMINAL_FIELD_TESLA} T supplied for"
        f" {ACTUAL_FIELD_TESLA} T: {f0_bias:+.2f} K"
    )

    rows = [
        "Fit ± (what qmri reports)",
        "Calibration relation",
        "Centre-frequency value",
        "Readout chemical-shift\ndisplacement",
        "Water in the EG",
        "Partial volume",
    ]
    y = np.arange(len(rows))[::-1]
    height = 0.5

    fig, ax = plt.subplots(figsize=(8.6, 4.8), dpi=150)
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

    # Row 1: calibration spread, range across 10-25 °C and fitting choices;
    # dots and the Raiford range at 20 °C.
    all_values = np.concatenate([*relations.values(), *raiford.values()])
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
    for label, values in zip(("VG", "N"), relations.values(), strict=True):
        ax.plot(values[1], y[1], "o", color=ORANGE, markersize=6, mec="white")
        ax.text(values[1], y[1] + 0.3, label, ha="center", color=TEXT, fontsize=8)
    r_20 = [values[1] for values in raiford.values()]
    ax.plot(
        [min(r_20), max(r_20)], [y[1] - 0.12] * 2, "|-", color=ORANGE, linewidth=1.5
    )
    ax.text(
        (min(r_20) + max(r_20)) / 2,
        y[1] - 0.42,
        "R",
        ha="center",
        color=TEXT,
        fontsize=8,
    )
    ax.text(
        high + 0.03,
        y[1],
        f"{low:+.1f} to {high:+.1f} K  published calibrations, 10–25 °C\n"
        "(at 20 °C: VG Van Geet, N Neuman, R Raiford line)",
        va="center",
        color=TEXT,
        fontsize=9,
    )

    # Row 2: centre frequency, off the scale.
    x_max = 3.0
    ax.annotate(
        "",
        xy=(x_max, y[2]),
        xytext=(0.0, y[2]),
        arrowprops={"arrowstyle": "-|>", "color": ORANGE, "linewidth": 2.0},
    )
    ax.text(
        0.05,
        y[2] - 0.12,
        f"{f0_bias:+.1f} K (off scale) if {NOMINAL_FIELD_TESLA:.1f} T is supplied for"
        f" a {ACTUAL_FIELD_TESLA} T scanner;\nnegligible when read from"
        " ImagingFrequency",
        va="top",
        color=TEXT,
        fontsize=9,
    )

    # Row 3: readout bias, worked example with assumed values.
    ax.barh(
        y[3],
        bias,
        height=height,
        color="white",
        edgecolor=ORANGE,
        hatch="///",
        linewidth=1.2,
    )
    ax.text(
        bias + 0.03,
        y[3],
        f"±{bias:.2f} K  worked example, ASSUMED: {READOUT_BANDWIDTH_HZ_PER_PIXEL:.0f}"
        f" Hz/pixel,\nB0 gradient {B0_GRADIENT_HZ_PER_PIXEL:.0f} Hz/pixel;"
        " either sign, depends on bandwidth and shim",
        va="center",
        color=TEXT,
        fontsize=9,
    )

    # Rows 4-5: not quantified.
    for row, note in (
        (4, "not quantified: expected to read warm; no published size found"),
        (5, "not quantified: depends on the fraction of surrounding fluid"),
    ):
        ax.plot(0.02, y[row], marker="x", color=TEXT_SECONDARY, markersize=8, mew=1.5)
        ax.text(
            0.07,
            y[row],
            note,
            va="center",
            color=TEXT_SECONDARY,
            fontsize=9,
            style="italic",
        )

    ax.set_yticks(y)
    ax.set_yticklabels(rows, color=TEXT, fontsize=9.5)
    ax.set_xlim(min(-0.7, low - 0.1), x_max)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_xlabel(
        "Size (K): standard uncertainty for the fit; offset (warm positive) for the"
        " other terms",
        color=TEXT,
        fontsize=9.5,
    )
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(TEXT_SECONDARY)
    ax.axvline(0.0, color=TEXT_SECONDARY, linewidth=0.8)
    ax.tick_params(axis="x", colors=TEXT_SECONDARY, labelsize=9)
    ax.tick_params(axis="y", length=0)

    ax.legend(
        handles=[
            Patch(color=BLUE, label="included in the ±"),
            Patch(color=ORANGE, alpha=0.6, label="left out of the ±"),
        ],
        loc="upper right",
        bbox_to_anchor=(1.0, 1.0),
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
        "Synthetic and literature values only. The fit ± says nothing about a fit"
        " that lands on a wrong frequency alias.",
        color=TEXT_SECONDARY,
        fontsize=8,
    )
    fig.tight_layout(rect=(0.0, 0.04, 1.0, 1.0))
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT)
    print(f"Wrote {OUTPUT}")


if __name__ == "__main__":
    main()
