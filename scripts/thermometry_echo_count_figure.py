"""Plot what the multi-echo thermometry fit returns as the echo count falls.

Generates ``docs/user-guide/img/thermometry-echo-count.png`` for the
thermometry user guide. The signal is synthetic: the module's own
dual-resonance model for ethylene glycol at 25 °C and 3 T, sampled at 1 ms
echo spacing, fitted noiseless and with 20 seeded Gaussian-noise realisations.

The fit is run through the internal ``_fit_thermometry`` so that echo counts
below the floor (:data:`qmri.thermometry.multiecho._MIN_ECHOES`), which the
public functions now reject, still show what the unchecked fit returned.

Run from the repository root::

    uv run python scripts/thermometry_echo_count_figure.py
"""

import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from qmri.thermometry import multiecho  # noqa: E402

OUTPUT = (
    Path(__file__).resolve().parent.parent
    / "docs"
    / "user-guide"
    / "img"
    / "thermometry-echo-count.png"
)

B0_TESLA = 3.0
TRUE_TEMPERATURE = 25.0
ECHO_SPACING_S = 0.001
ECHO_COUNTS = [32, 24, 12, 8, 7, 6, 4, 2, 1]
NOISE_SD = 0.01  # 1 % of the larger amplitude
N_REALISATIONS = 20
SEED = 20261210
TEMPERATURE_LIMITS = (-20.0, 180.0)

# Reference categorical slots 1 and 2, and neutral inks.
COLOUR_NOISELESS = "#257de0"
COLOUR_NOISY = "#f47230"
INK = "#191919"
INK_SECONDARY = "#666666"
GRID = "#e6e6e6"
REJECTED_FILL = "#f2f2f2"


def fit(signal: np.ndarray, echo_times: np.ndarray) -> tuple[float, float]:
    """Return the temperature and R² of the unchecked single fit."""
    with warnings.catch_warnings():
        # Below seven echoes curve_fit cannot estimate the covariance.
        warnings.simplefilter("ignore")
        popt, _, r_squared = multiecho._fit_thermometry(echo_times, signal)
    temperature = float(multiecho.calculate_temperature_from_df(popt[4], B0_TESLA))
    return temperature, r_squared


def main() -> None:
    """Fit each echo count and save the figure."""
    max_echoes = max(ECHO_COUNTS)
    echo_times = ECHO_SPACING_S * np.arange(1, max_echoes + 1)
    df_true = multiecho.calculate_df_from_temperature(TRUE_TEMPERATURE, B0_TESLA)
    clean = multiecho.thermometry_signal_model(
        echo_times, 1.0, 0.5, 30.0, 40.0, df_true, 0.0
    )
    rng = np.random.default_rng(SEED)
    noisy = clean + rng.normal(0.0, NOISE_SD, size=(N_REALISATIONS, max_echoes))

    x = np.arange(len(ECHO_COUNTS), dtype=float)
    clean_fits = np.array([fit(clean[:n], echo_times[:n]) for n in ECHO_COUNTS])
    noisy_fits = np.array(
        [[fit(row[:n], echo_times[:n]) for row in noisy] for n in ECHO_COUNTS]
    )  # (n_counts, n_realisations, 2)

    fig, (ax_t, ax_r) = plt.subplots(
        2,
        1,
        figsize=(7.0, 5.6),
        sharex=True,
        gridspec_kw={"height_ratios": [3, 2], "hspace": 0.12},
    )
    floor_index = ECHO_COUNTS.index(multiecho._MIN_ECHOES)
    jitter = np.linspace(-0.18, 0.18, N_REALISATIONS)

    for ax in (ax_t, ax_r):
        ax.axvspan(floor_index + 0.5, len(ECHO_COUNTS) - 0.5, color=REJECTED_FILL)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(INK_SECONDARY)
        ax.tick_params(colors=INK_SECONDARY, labelcolor=INK, labelsize=9)

    # Temperature panel: noisy fits, clipped at the axis with a marker.
    low, high = TEMPERATURE_LIMITS
    for i in range(len(ECHO_COUNTS)):
        temps = noisy_fits[i, :, 0]
        inside = (temps >= low) & (temps <= high)
        ax_t.scatter(
            x[i] + jitter[inside],
            temps[inside],
            s=14,
            color=COLOUR_NOISY,
            alpha=0.75,
            linewidths=0,
            label="with noise (20 seeded realisations)" if i == 0 else None,
            zorder=2,
        )
        for j in np.flatnonzero(~inside):
            edge = low if temps[j] < low else high
            ax_t.scatter(
                x[i] + jitter[j],
                edge,
                marker="v" if edge == low else "^",
                s=30,
                color=COLOUR_NOISY,
                clip_on=False,
                zorder=3,
            )
            ax_t.annotate(
                f"{temps[j]:.0f} °C",
                (x[i] + jitter[j], edge),
                xytext=(6, 4 if edge == low else -10),
                textcoords="offset points",
                fontsize=8,
                color=INK,
            )
    ax_t.plot(
        x,
        clean_fits[:, 0],
        color=COLOUR_NOISELESS,
        linewidth=2,
        marker="o",
        markersize=7,
        markeredgecolor="white",
        markeredgewidth=1.5,
        label="noiseless",
        zorder=4,
    )
    ax_t.axhline(TRUE_TEMPERATURE, color=INK_SECONDARY, linewidth=1, linestyle="--")
    ax_t.annotate(
        f"true {TRUE_TEMPERATURE:.0f} °C",
        (1.5, TRUE_TEMPERATURE),
        xytext=(0, 5),
        textcoords="offset points",
        ha="center",
        fontsize=8,
        color=INK_SECONDARY,
    )
    ax_t.set_ylim(low, high)
    ax_t.set_ylabel("Fitted temperature (°C)", color=INK, fontsize=10)
    ax_t.text(
        (floor_index + 0.5 + len(ECHO_COUNTS) - 0.5) / 2,
        low + 4,
        f"now rejected\n(fewer than {multiecho._MIN_ECHOES} echoes)",
        ha="center",
        va="bottom",
        fontsize=8.5,
        color=INK,
    )
    ax_t.legend(loc="upper left", frameon=False, fontsize=8.5, labelcolor=INK)

    # R² panel.
    for i in range(len(ECHO_COUNTS)):
        ax_r.scatter(
            x[i] + jitter,
            noisy_fits[i, :, 1],
            s=14,
            color=COLOUR_NOISY,
            alpha=0.75,
            linewidths=0,
            zorder=2,
        )
    ax_r.plot(
        x,
        clean_fits[:, 1],
        color=COLOUR_NOISELESS,
        linewidth=2,
        marker="o",
        markersize=7,
        markeredgecolor="white",
        markeredgewidth=1.5,
        zorder=4,
    )
    ax_r.set_ylim(-0.05, 1.08)
    ax_r.set_ylabel("R²", color=INK, fontsize=10)
    ax_r.set_xticks(x, [str(n) for n in ECHO_COUNTS])
    ax_r.set_xlabel("Number of echoes (1 ms spacing)", color=INK, fontsize=10)

    fig.suptitle(
        "Temperature and R² returned by the unchecked fit, by echo count",
        x=0.06,
        ha="left",
        fontsize=11.5,
        color=INK,
    )
    fig.text(
        0.06,
        0.925,
        "Synthetic ethylene glycol signal, 25 °C at 3 T; noise SD 1 % of the "
        f"larger amplitude, seed {SEED}",
        fontsize=8.5,
        color=INK_SECONDARY,
    )
    fig.subplots_adjust(left=0.1, right=0.97, top=0.89, bottom=0.1)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT, dpi=150, facecolor="white")

    print("echoes  noiseless T (°C)  noiseless R²  noisy T median [min, max]")
    for i, n in enumerate(ECHO_COUNTS):
        temps = noisy_fits[i, :, 0]
        print(
            f"{n:>6}  {clean_fits[i, 0]:>16.2f}  {clean_fits[i, 1]:>12.4f}  "
            f"{np.median(temps):.2f} [{temps.min():.1f}, {temps.max():.1f}]"
        )
    print(f"saved {OUTPUT}")


if __name__ == "__main__":
    main()
