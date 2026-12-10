"""Draw the figure for the thermometry bootstrap statistic.

Synthetic data only, from the module's own signal model, with fixed seeds: one
32-echo train at 2.16 ms spacing, ethylene glycol at 15 °C, 123.2 MHz, Gaussian
noise SD 0.01 against a peak amplitude A1 + A2 = 1.5.

Panel A shows the noisy train, the single fit to all echoes, and the fit to one
aliased echo resample. Panel B shows the resample temperatures with the old
summary (mean ± plain SD) and the new one (single fit ± 1.4826 × MAD), against
the empirical noise SD of the fitted temperature.

The script repeats the bootstrap's resampling (same seed, same draws) so that it
can show the individual resamples, and checks that its spreads equal those
returned by ``fit_multiecho_thermometry``. Whether a resample refitted from
scratch lands on an alias depends on the optimiser's path. If none does, the
script substitutes a constructed alias (the even echoes, each drawn twice, fitted
from the exact alias at 1/(2 ΔTE) - Δf) for the first resample and says so.

Run from the repository root:

    uv run python scripts/thermometry_bootstrap_figure.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from qmri.constants import GAMMA_H
from qmri.thermometry import multiecho

OUTPUT = (
    Path(__file__).resolve().parents[1]
    / "docs/user-guide/img/thermometry-bootstrap-statistic.png"
)

B0 = 123.2e6 / GAMMA_H
SPACING = 2.16e-3
ECHO_TIMES = 1.0e-3 + SPACING * np.arange(32)
TEMPERATURE = 15.0
NOISE_SD = 0.01
NOISE_SEED = 110
N_BOOTSTRAP = 100
ALIAS_THRESHOLD = 5.0  # °C from the single fit

BLUE = "#257de0"  # the single fit and the new summary
ORANGE = "#f47230"  # the aliased resample and the old summary
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"
BAND = "#d9d9d9"


def true_params() -> np.ndarray:
    """Return the true model parameters."""
    df = multiecho.calculate_df_from_temperature(TEMPERATURE, B0)
    return np.array([1.0, 0.5, 20.0, 25.0, float(df), 30.0])


def to_temperature(df: float) -> float:
    """Convert a frequency difference to temperature at this field."""
    return float(multiecho.calculate_temperature_from_df(df, B0))


def mirror_alias(params: np.ndarray, first_echo: float, rate: float) -> np.ndarray:
    """Return the exact alias at Δf' = rate - Δf on the grid t0 + m / rate."""
    alias = np.array(params, dtype=np.float64)
    alias[4] = rate - params[4]
    phase = -params[5] - 360.0 * rate * first_echo
    alias[5] = (phase + 180.0) % 360.0 - 180.0
    return alias


def empirical_sd(n_realisations: int = 500, seed: int = 7) -> float:
    """Return the SD of the fitted temperature over independent noise draws."""
    params = true_params()
    clean = multiecho.thermometry_signal_model(ECHO_TIMES, *params)
    rng = np.random.default_rng(seed)
    temperatures = []
    for _ in range(n_realisations):
        noisy = clean + rng.normal(0, NOISE_SD, clean.shape)
        popt, _, _ = multiecho.lsq_fit_thermometry_signal_model(
            ECHO_TIMES, noisy, list(params)
        )
        temperatures.append(to_temperature(popt[4]))
    return float(np.std(temperatures, ddof=1))


def main() -> None:
    """Compute the bootstrap and draw the figure."""
    params = true_params()
    clean = multiecho.thermometry_signal_model(ECHO_TIMES, *params)
    signal = clean + np.random.default_rng(NOISE_SEED).normal(0, NOISE_SD, clean.shape)

    single = multiecho.fit_multiecho_thermometry(
        signal, ECHO_TIMES, B0, method="single"
    )
    bootstrap = multiecho.fit_multiecho_thermometry(
        signal, ECHO_TIMES, B0, method="bootstrap", n_bootstrap=N_BOOTSTRAP
    )

    # Repeat the bootstrap's draws to see the individual resamples.
    rng = np.random.default_rng(multiecho.RANDOM_SEED)
    resamples = []
    for _ in range(N_BOOTSTRAP):
        indices = np.sort(rng.choice(ECHO_TIMES.size, size=ECHO_TIMES.size))
        popt, _, r_squared = multiecho._fit_thermometry(
            ECHO_TIMES[indices], signal[indices]
        )
        resamples.append((indices, popt, r_squared))
    temperatures = np.array([to_temperature(p[4]) for _, p, _ in resamples])
    accepted = np.array([r >= multiecho.R_SQUARED_THRESHOLD for *_, r in resamples])
    assert np.isclose(
        multiecho._robust_sd(temperatures[accepted]),
        bootstrap.temperature_uncertainty,
    )
    assert np.isclose(np.std(temperatures[accepted]), bootstrap.temperature_plain_sd)

    aliased = np.flatnonzero(
        accepted & (np.abs(temperatures - single.temperature) > ALIAS_THRESHOLD)
    )
    constructed = aliased.size == 0
    if constructed:
        indices = np.repeat(np.arange(0, ECHO_TIMES.size, 2), 2)
        start = mirror_alias(params, ECHO_TIMES[0], 0.5 / SPACING)
        popt, _, r_squared = multiecho.lsq_fit_thermometry_signal_model(
            ECHO_TIMES[indices], signal[indices], list(start)
        )
        resamples[0] = (indices, popt, r_squared)
        temperatures[0] = to_temperature(popt[4])
        accepted[0] = r_squared >= multiecho.R_SQUARED_THRESHOLD
        aliased = np.array([0])
        robust_sd = multiecho._robust_sd(temperatures[accepted])
        plain_sd = float(np.std(temperatures[accepted]))
    else:
        robust_sd = bootstrap.temperature_uncertainty
        plain_sd = float(bootstrap.temperature_plain_sd or np.nan)
    old_mean = float(np.mean(temperatures[accepted]))
    # Show the alias furthest from the truth.
    shown = int(aliased[np.argmax(np.abs(temperatures[aliased] - TEMPERATURE))])
    shown_indices, shown_popt, shown_r2 = resamples[shown]
    noise_sd = empirical_sd()

    summary = {
        "single fit (°C)": single.temperature,
        "robust SD (°C)": robust_sd,
        "old mean (°C)": old_mean,
        "plain SD (°C)": plain_sd,
        "empirical noise SD (°C)": noise_sd,
        "accepted resamples": int(accepted.sum()),
        "aliased resamples (°C)": [round(t, 1) for t in temperatures[aliased]],
        "shown alias: unique echoes": int(np.unique(shown_indices).size),
        "shown alias: R² on its resample": shown_r2,
        "constructed": constructed,
    }
    for key, value in summary.items():
        print(f"{key}: {value}")

    plt.rcParams.update(
        {
            "font.size": 9,
            "text.color": TEXT,
            "axes.labelcolor": TEXT,
            "axes.edgecolor": TEXT_2,
            "xtick.color": TEXT_2,
            "ytick.color": TEXT_2,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    fig = plt.figure(figsize=(11.0, 4.4), dpi=150)
    grid = fig.add_gridspec(1, 3, width_ratios=[1.45, 1.0, 1.0], wspace=0.38)
    ax_a = fig.add_subplot(grid[0])
    ax_b = fig.add_subplot(grid[1])
    ax_c = fig.add_subplot(grid[2])

    # Panel A: the train, the single fit and the aliased resample's fit.
    fine = np.linspace(0.0, ECHO_TIMES[-1] + 0.5e-3, 2000)
    in_resample = np.isin(np.arange(ECHO_TIMES.size), shown_indices)
    ax_a.plot(
        fine * 1e3,
        multiecho.thermometry_signal_model(fine, *single.fitted_params),
        color=BLUE,
        lw=2,
        label=f"single fit, all echoes: {single.temperature:.2f} °C",
        zorder=2,
    )
    ax_a.plot(
        fine * 1e3,
        multiecho.thermometry_signal_model(fine, *shown_popt),
        color=ORANGE,
        lw=2,
        ls=(0, (4, 2)),
        label=f"fit to one resample: {temperatures[shown]:.1f} °C",
        zorder=3,
    )
    ax_a.scatter(
        ECHO_TIMES[~in_resample] * 1e3,
        signal[~in_resample],
        s=30,
        facecolors="white",
        edgecolors=TEXT_2,
        lw=1.2,
        label="echo not drawn in that resample",
        zorder=4,
    )
    ax_a.scatter(
        ECHO_TIMES[in_resample] * 1e3,
        signal[in_resample],
        s=30,
        color=TEXT,
        edgecolors="white",
        lw=0.8,
        label="echo drawn in that resample",
        zorder=5,
    )
    ax_a.set_xlabel("Echo time (ms)")
    ax_a.set_ylabel("Magnitude signal (a.u.)")
    ax_a.set_title(
        "A  One echo train and an aliased resample", loc="left", fontweight="bold"
    )
    ax_a.grid(color=GRID, lw=0.6)
    ax_a.set_axisbelow(True)
    ax_a.legend(frameon=False, fontsize=8, loc="upper right")

    # Panel B: all accepted resamples on the full temperature range.
    rng_jitter = np.random.default_rng(0)
    accepted_t = temperatures[accepted]
    jitter = rng_jitter.uniform(-0.18, 0.18, accepted_t.size)
    labels = ["resamples", "old", "new"]
    for ax in (ax_b, ax_c):
        band_label = f"true 15 °C ± empirical noise SD ({noise_sd:.2f} °C)"
        ax.axhspan(
            TEMPERATURE - noise_sd,
            TEMPERATURE + noise_sd,
            color=BAND,
            lw=0,
            label=band_label,
            zorder=0,
        )
        ax.scatter(
            jitter,
            accepted_t,
            s=12,
            color=TEXT_2,
            alpha=0.6,
            lw=0,
            label=f"accepted resamples (n = {accepted_t.size})",
            zorder=2,
        )
        ax.errorbar(
            1,
            old_mean,
            yerr=plain_sd,
            fmt="o",
            color=ORANGE,
            ms=7,
            lw=2,
            capsize=5,
            mec="white",
            label=f"old: resample mean ± plain SD, {old_mean:.2f} ± {plain_sd:.2f} °C",
            zorder=3,
        )
        ax.errorbar(
            2,
            single.temperature,
            yerr=robust_sd,
            fmt="o",
            color=BLUE,
            ms=7,
            lw=2,
            capsize=5,
            mec="white",
            label=(
                "new: single fit ± 1.4826 × MAD, "
                f"{single.temperature:.2f} ± {robust_sd:.2f} °C"
            ),
            zorder=3,
        )
        ax.set_xticks([0, 1, 2], labels, fontsize=8)
        ax.set_xlim(-0.6, 2.6)
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        ax.set_ylabel("Temperature (°C)")
    ax_b.set_title("B  Resample temperatures", loc="left", fontweight="bold")
    ax_c.set_title("Same, zoomed to 14–16.6 °C", loc="left", color=TEXT_2)
    ax_c.set_ylim(14.0, 16.6)
    off_scale = int(np.sum((accepted_t < 14.0) | (accepted_t > 16.6)))
    ax_c.text(
        0.02,
        0.02,
        f"{off_scale} resamples\noff this scale",
        transform=ax_c.transAxes,
        fontsize=7.5,
        color=TEXT_2,
    )
    handles, legend_labels = ax_b.get_legend_handles_labels()
    fig.legend(
        handles,
        legend_labels,
        loc="lower left",
        ncol=2,
        frameon=False,
        fontsize=8,
        bbox_to_anchor=(0.40, 0.0),
    )
    caption = (
        "Simulated: 32 echoes at 2.16 ms, 15 °C, 123.2 MHz, noise SD 0.01 "
        f"(peak amplitude 1.5), noise seed {NOISE_SEED}, {N_BOOTSTRAP} echo "
        "resamples."
    )
    if constructed:
        caption += (
            " No random resample aliased on this machine; resample 1 is a "
            "constructed alias (even echoes, each drawn twice)."
        )
    fig.text(0.01, 0.995, caption, fontsize=7.5, color=TEXT_2, va="top")
    fig.subplots_adjust(left=0.06, right=0.99, top=0.88, bottom=0.25)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT, dpi=150, facecolor="white")
    print(f"wrote {OUTPUT}")


if __name__ == "__main__":
    main()
