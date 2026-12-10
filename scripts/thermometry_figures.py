"""Regenerate the multi-echo thermometry figures in the user guide.

Every figure is computed by qmri itself, with fixed seeds; nothing is drawn by
hand. Where a figure shows the behaviour of release v0.1.0, it runs that code:
the ``multiecho`` module as it is on ``main`` at :data:`MAIN_SHA` (the
thermometry code is unchanged since the v0.1.0 tag), loaded from git with
``git show`` (so the repository's history must be available), not a
re-implementation of it. Figures label it "v0.1.0 / main" and the code of this
branch by its draft pull request.

The signal is the one the tests use (``tests/test_thermometry/test_multiecho.py``):
32 echoes from 1.0 ms at 2.16 ms spacing, a 15 °C ethylene glycol phantom at a
centre frequency of 123.2 MHz (a 215.4 Hz beat, against a Nyquist frequency of
231.5 Hz), and Gaussian noise of SD 0.01 against a peak signal of 1.5.

Usage:
    uv run python scripts/thermometry_figures.py            # every figure
    uv run python scripts/thermometry_figures.py bootstrap  # one figure

The PNGs are written to ``docs/user-guide/img/`` unless ``--out`` is given.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import types
import warnings
from pathlib import Path
from typing import TYPE_CHECKING

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from qmri.constants import GAMMA_H
from qmri.errors.metrics import r_squared
from qmri.thermometry import multiecho

if TYPE_CHECKING:
    from collections.abc import Callable

    from matplotlib.axes import Axes
    from numpy.typing import NDArray

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT_DIR = REPO_ROOT / "docs" / "user-guide" / "img"

MAIN_SHA = "d17cfc75368cdcfb87f879c5b241ca8b23eb1838"
"""``main`` before the thermometry fixes; its thermometry code is that of v0.1.0."""
MAIN_MODULE_PATH = "packages/qmri/src/qmri/thermometry/multiecho.py"

# The near-Nyquist case of the tests.
CENTRE_FREQUENCY_MHZ = 123.2  # Siemens "3 T": about 2.89 T
ECHO_SPACING_S = 2.16e-3
ECHO_TIMES = 1.0e-3 + ECHO_SPACING_S * np.arange(32)
TRUE_TEMPERATURE = 15.0
NOISE_SD = 0.01
SIGNAL_SEED = 101  # the tests' seed for the single signal
EMPIRICAL_SEED = 20261210  # the tests' seed for the noise realisations
N_RESAMPLES = 200
N_REALISATIONS = 200

# Palette: the dataviz reference palette (light surface), validated for these
# pairs. Text always wears the inks, never a series colour.
SURFACE = "#ffffff"
INK = "#191919"
INK_SECONDARY = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
BLUE = "#257de0"  # this pull request, or the true beat
ORANGE = "#f47230"  # v0.1.0 / main, or the alias
BLUE_WASH = "#cce3fd"
ORDINAL_BLUES = ("#84b9f3", "#338ced", "#2370cd", "#1757ac", "#0e3d7e")


def _style() -> None:
    """Set the shared figure style: recessive axes, inks for all text."""
    plt.rcParams.update(
        {
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "savefig.facecolor": SURFACE,
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.titlecolor": INK,
            "axes.titlelocation": "left",
            "axes.labelcolor": INK_SECONDARY,
            "axes.edgecolor": AXIS,
            "axes.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "grid.linestyle": "-",
            "xtick.color": AXIS,
            "ytick.color": AXIS,
            "xtick.labelcolor": INK_SECONDARY,
            "ytick.labelcolor": INK_SECONDARY,
            "lines.linewidth": 2.0,
            "lines.solid_capstyle": "round",
            "lines.solid_joinstyle": "round",
            "legend.frameon": False,
        }
    )


def load_main_multiecho() -> types.ModuleType:
    """Return the ``multiecho`` module as it is on ``main`` at :data:`MAIN_SHA`.

    Returns:
        The former module, executed from its source in git.
    """
    source = subprocess.run(
        ["git", "show", f"{MAIN_SHA}:{MAIN_MODULE_PATH}"],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    name = "qmri_thermometry_multiecho_main"
    module = types.ModuleType(name)
    module.__file__ = f"{MAIN_SHA[:7]}:{MAIN_MODULE_PATH}"
    sys.modules[name] = module  # dataclasses look the module up by name
    exec(compile(source, module.__file__, "exec"), module.__dict__)
    return module


def true_params(temperature: float = TRUE_TEMPERATURE) -> NDArray[np.float64]:
    """Return the tests' true model parameters at a temperature (123.2 MHz).

    Args:
        temperature: Phantom temperature in °C.

    Returns:
        [A1, A2, R2*1, R2*2, Δf, Δφ] as in the tests.
    """
    df = multiecho.calculate_df_from_temperature(
        temperature, imaging_frequency_mhz=CENTRE_FREQUENCY_MHZ
    )
    return np.array([1.0, 0.5, 20.0, 25.0, float(df), 30.0])


def temperature_of(df: float) -> float:
    """Return the temperature (°C) of a beat frequency at 123.2 MHz."""
    return float(
        multiecho.calculate_temperature_from_df(
            df, imaging_frequency_mhz=CENTRE_FREQUENCY_MHZ
        )
    )


def mirror_alias(
    params: NDArray[np.float64], reference_time: float, alias_period: float
) -> NDArray[np.float64]:
    """Return the alias Δf' = s - Δf of a fit for echo times t0 + m / s.

    The same construction as ``_mirror_alias`` in the tests: with
    Δφ' = -Δφ - 360° s t0 the alias gives the same magnitude at every echo
    on the grid.

    Args:
        params: Model parameters [A1, A2, R2*1, R2*2, Δf, Δφ].
        reference_time: An echo time on the grid (s).
        alias_period: The alias period s (Hz).

    Returns:
        The aliased parameters.
    """
    alias = np.array(params, dtype=np.float64)
    alias[4] = alias_period - params[4]
    phase = -params[5] - 360.0 * alias_period * reference_time
    alias[5] = (phase + 180.0) % 360.0 - 180.0
    return alias


def _minus(text: str) -> str:
    """Replace hyphen-minus signs with true minus signs (U+2212)."""
    return text.replace("-", "\u2212")


def _panel_label(ax: Axes, text: str) -> None:
    """Title a panel, left-aligned."""
    ax.set_title(text, pad=10)


def _save(fig: plt.Figure, path: Path) -> None:
    """Save a figure as PNG at 150 dpi and close it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    print(f"wrote {path}")


# --- Figure 1: the bootstrap, before and after -------------------------------------


def _former_echo_resampling(
    main: types.ModuleType, signal: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Run the former bootstrap's resampling loop and return every resample.

    The loop is that of ``fit_multiecho_thermometry(method="bootstrap")`` on
    ``main`` at :data:`MAIN_SHA` (same seed, same draws, same fit), which
    returned only the mean and SD; here each resample's temperature and R² is
    kept for plotting.

    Args:
        main: The former module, from :func:`load_main_multiecho`.
        signal: The noisy signal at :data:`ECHO_TIMES`.

    Returns:
        The resample temperatures (°C) and their R² values.
    """
    b0 = CENTRE_FREQUENCY_MHZ * 1e6 / GAMMA_H
    rng = np.random.default_rng(seed=main.RANDOM_SEED)
    temperatures, r2_values = [], []
    for _ in range(N_RESAMPLES):
        indices = rng.choice(signal.size, size=signal.size, replace=True)
        times, values = ECHO_TIMES[indices], signal[indices]
        order = np.argsort(times)
        popt, _, r2 = main._fit_thermometry(times[order], values[order], "multistart")
        temperatures.append(float(main.calculate_temperature_from_df(popt[4], b0)))
        r2_values.append(r2)
    return np.array(temperatures), np.array(r2_values)


def _empirical_sd(clean: NDArray[np.float64], params: NDArray[np.float64]) -> float:
    """Return the SD of fitted temperatures over independent noise realisations.

    As in the regression test: each realisation is fitted from the true
    parameters, so the SD measures the noise, not which alias a fit finds.
    """
    rng = np.random.default_rng(EMPIRICAL_SEED)
    fitted = []
    for _ in range(N_REALISATIONS):
        noisy = clean + rng.normal(0, NOISE_SD, clean.shape)
        popt, _, _ = multiecho.lsq_fit_thermometry_signal_model(
            ECHO_TIMES, noisy, list(params)
        )
        fitted.append(temperature_of(float(popt[4])))
    return float(np.std(fitted, ddof=1))


def robust_sd(values: NDArray[np.float64]) -> float:
    """Return 1.4826 × the median absolute deviation of ``values``."""
    return multiecho.MAD_TO_SD * float(np.median(np.abs(values - np.median(values))))


def figure_bootstrap(main: types.ModuleType, out_dir: Path) -> None:
    """Figure 1: echo resampling against the residual bootstrap.

    Args:
        main: The former module, from :func:`load_main_multiecho`.
        out_dir: Directory for the PNG.
    """
    params = true_params()
    clean = multiecho.thermometry_signal_model(ECHO_TIMES, *params)
    signal = clean + np.random.default_rng(SIGNAL_SEED).normal(0, NOISE_SD, clean.shape)

    former_t, former_r2 = _former_echo_resampling(main, signal)
    accepted = former_r2 >= main.R_SQUARED_THRESHOLD
    former_mean = float(np.mean(former_t[accepted]))
    # v0.1.0 reported np.std (ddof=0) of the accepted resamples.
    former_sd = float(np.std(former_t[accepted]))
    former_robust = robust_sd(former_t[accepted])
    current = multiecho.fit_multiecho_thermometry(
        signal,
        ECHO_TIMES,
        imaging_frequency_mhz=CENTRE_FREQUENCY_MHZ,
        method="bootstrap",
        n_bootstrap=N_RESAMPLES,
    )
    assert current.bootstrap_temperatures is not None
    empirical_sd = _empirical_sd(clean, params)

    # Panel B: the explicit case resample of the regression test.
    indices = np.repeat(np.arange(0, ECHO_TIMES.size, 2), 2)
    times, values = ECHO_TIMES[indices], signal[indices]
    alias_start = mirror_alias(params, float(times[0]), 0.5 / ECHO_SPACING_S)
    on_alias, _, alias_r2 = main.lsq_fit_thermometry_signal_model(
        times, values, list(alias_start)
    )
    _, _, truth_r2 = main.lsq_fit_thermometry_signal_model(times, values, list(params))
    full_r2 = float(
        r_squared(signal, multiecho.thermometry_signal_model(ECHO_TIMES, *on_alias))
    )
    alias_temperature = temperature_of(float(on_alias[4]))

    print(
        f"  v0.1.0 / main: n={former_t.size}, accepted={int(accepted.sum())}, "
        f"mean {former_mean:.3f} °C, SD {former_sd:.3f} °C, "
        f"robust SD {former_robust:.3f} °C, "
        f"min {former_t.min():.2f} °C, max {former_t.max():.2f} °C"
    )
    print(
        f"  PR #8: fit {current.temperature:.3f} °C, robust SD "
        f"{current.temperature_uncertainty:.3f} °C, plain SD "
        f"{current.temperature_uncertainty_sd:.3f} °C; empirical SD "
        f"{empirical_sd:.3f} °C"
    )
    print(
        f"  every-second-echo resample (1st, 3rd, ...): alias {on_alias[4]:.1f} Hz = "
        f"{alias_temperature:.1f} °C, R² {alias_r2:.4f} (truth {truth_r2:.4f}), "
        f"R² on all 32 echoes {full_r2:.3f}"
    )

    fig, (ax_a, ax_b) = plt.subplots(
        2, 1, figsize=(8.6, 8.4), gridspec_kw={"height_ratios": [1.0, 1.25]}
    )
    fig.subplots_adjust(hspace=0.5)

    # Panel A: resample temperatures, as deviations on a symmetric-log axis.
    jitter = np.random.default_rng(0)
    rows = [
        (1.0, former_t[accepted] - TRUE_TEMPERATURE, ORANGE),
        (0.0, current.bootstrap_temperatures - TRUE_TEMPERATURE, BLUE),
    ]
    ax_a.axvspan(-empirical_sd, empirical_sd, color=BLUE_WASH, lw=0, zorder=0)
    ax_a.axvline(0.0, color=INK, lw=1.0, zorder=2)
    for y, deviations, colour in rows:
        ax_a.scatter(
            deviations,
            y + jitter.uniform(-0.17, 0.17, deviations.size),
            s=22,
            color=colour,
            alpha=0.75,
            edgecolors=SURFACE,
            linewidths=0.6,
            zorder=3,
        )
    ax_a.set_xscale("symlog", linthresh=0.5, linscale=1.6)
    ax_a.set_xlim(-40, 40)
    ticks = [-30, -10, -3, -1, -0.25, 0, 0.25, 1, 3, 10, 30]
    ax_a.set_xticks(ticks, [_minus(f"{t:g}") for t in ticks])
    ax_a.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax_a.set_ylim(-0.6, 1.75)
    ax_a.set_yticks(
        [1.0, 0.0],
        [
            "Echo resampling\n(v0.1.0 / main)",
            "Residual bootstrap\n(PR #8, draft)",
        ],
    )
    ax_a.tick_params(axis="y", length=0, labelcolor=INK, labelsize=10)
    ax_a.grid(axis="y", visible=False)
    ax_a.set_xlabel("Resample temperature − true 15 °C (°C, symmetric-log axis)")
    _panel_label(ax_a, f"A  Bootstrap of one noisy signal, {N_RESAMPLES} resamples")

    outlier = int(np.argmin(former_t[accepted]))
    outlier_t = float(former_t[accepted][outlier])
    outlier_r2 = float(former_r2[accepted][outlier])
    if outlier_t - TRUE_TEMPERATURE < -5.0:
        ax_a.annotate(
            _minus(
                f"reads {outlier_t:.1f} °C (offset "
                f"{outlier_t - TRUE_TEMPERATURE:.1f} °C), R² {outlier_r2:.3f}:\n"
            )
            + "the full-grid alias 1/ΔTE − Δf",
            xy=(outlier_t - TRUE_TEMPERATURE, 1.0),
            xytext=(-30, 1.48),
            ha="left",
            va="center",
            color=INK,
            fontsize=9,
            arrowprops={"arrowstyle": "-", "color": INK_SECONDARY, "lw": 0.8},
        )
    ax_a.text(
        39,
        1.38,
        f"plain SD {former_sd:.2f} °C, robust SD {former_robust:.3f} °C",
        ha="right",
        va="center",
        color=INK,
        fontsize=9,
    )
    ax_a.text(
        39,
        0.38,
        f"plain SD {current.temperature_uncertainty_sd:.3f} °C, "
        f"robust SD {current.temperature_uncertainty:.3f} °C",
        ha="right",
        va="center",
        color=INK,
        fontsize=9,
    )
    ax_a.text(
        39,
        -0.48,
        f"shaded: ±1 SD, {N_REALISATIONS} noise realisations ({empirical_sd:.3f} °C)",
        ha="right",
        va="center",
        color=INK_SECONDARY,
        fontsize=8,
    )

    # Panel B: the even-echo resample, the true beat and the alias.
    t_fine = np.linspace(0.0, ECHO_TIMES[-1] + 1e-3, 4000)
    ax_b.plot(
        t_fine * 1e3,
        multiecho.thermometry_signal_model(t_fine, *params),
        color=BLUE,
        lw=1.0,
        alpha=0.8,
        zorder=2,
    )
    ax_b.plot(
        t_fine * 1e3,
        multiecho.thermometry_signal_model(t_fine, *on_alias),
        color=ORANGE,
        lw=2.0,
        zorder=3,
    )
    even = np.arange(0, ECHO_TIMES.size, 2)
    odd = np.arange(1, ECHO_TIMES.size, 2)
    ax_b.scatter(
        ECHO_TIMES[even] * 1e3,
        signal[even],
        s=34,
        color=INK,
        edgecolors=SURFACE,
        linewidths=1.2,
        zorder=5,
    )
    ax_b.scatter(
        ECHO_TIMES[odd] * 1e3,
        signal[odd],
        s=34,
        facecolors=SURFACE,
        edgecolors=INK,
        linewidths=1.2,
        zorder=5,
    )
    ax_b.set_xlim(0, ECHO_TIMES[-1] * 1e3 + 1.0)
    ax_b.set_xlabel("Echo time (ms)")
    ax_b.set_ylabel("Magnitude signal (a.u.)")
    _panel_label(
        ax_b,
        "B  A constructed, extreme case resample (every second echo from the\n"
        "    1st, each twice; probability about 3e-18), fitted from an alias start",
    )

    ax_b.text(
        0.99,
        0.97,
        f"alias ({alias_temperature:.0f} °C): R² {alias_r2:.3f} on the resample, "
        f"{full_r2:.2f} on all 32 echoes\n"
        f"true beat ({TRUE_TEMPERATURE:.0f} °C): R² {truth_r2:.3f} on the resample",
        transform=ax_b.transAxes,
        ha="right",
        va="top",
        color=INK,
        fontsize=9,
        linespacing=1.5,
    )
    # Key for the curves and echoes, drawn as short marks beside ink text.
    key_x, key_y = 0.60, 0.80
    for i, (handle, text) in enumerate(
        [
            ("line_orange", f"alias, {on_alias[4]:.1f} Hz"),
            ("line_blue", f"true beat, {params[4]:.1f} Hz"),
            ("filled", "retained echoes (1st, 3rd, 5th, …)"),
            ("hollow", "dropped echoes (2nd, 4th, 6th, …)"),
        ]
    ):
        y = key_y - i * 0.065
        if handle.startswith("line"):
            ax_b.plot(
                [key_x, key_x + 0.035],
                [y, y],
                transform=ax_b.transAxes,
                color=ORANGE if handle == "line_orange" else BLUE,
                lw=2.0 if handle == "line_orange" else 1.2,
                clip_on=False,
            )
        else:
            ax_b.scatter(
                [key_x + 0.0175],
                [y],
                transform=ax_b.transAxes,
                s=34,
                facecolors=INK if handle == "filled" else SURFACE,
                edgecolors=INK if handle == "hollow" else SURFACE,
                linewidths=1.2,
                clip_on=False,
            )
        ax_b.text(
            key_x + 0.05,
            y,
            text,
            transform=ax_b.transAxes,
            va="center",
            color=INK,
            fontsize=9,
        )

    _save(fig, out_dir / "thermometry-bootstrap-before-after.png")


# --- Figure 2: the error from the nominal field ------------------------------------


def figure_b0_error(out_dir: Path) -> None:
    """Figure 2: temperature error from an assumed B0, true f0 = 123.2 MHz.

    Analytic: the beat is Δf = (193.35 − T)·f0 / 1.02e8, read back with
    T' = 193.35 − 1.02e8·Δf / (γ B0'), so the error is
    T' − T = (193.35 − T)·(1 − f0 / (γ B0')).

    Args:
        out_dir: Directory for the PNG.
    """
    f0 = CENTRE_FREQUENCY_MHZ * 1e6
    true_b0 = f0 / GAMMA_H
    assumed_b0 = np.linspace(2.87, 3.02, 301)
    temperatures = (0.0, 15.0, 30.0, 45.0, 60.0)

    def error(
        temperature: float, b0: NDArray[np.float64] | float
    ) -> NDArray[np.float64]:
        df = multiecho.calculate_df_from_temperature(
            temperature, imaging_frequency_mhz=CENTRE_FREQUENCY_MHZ
        )
        read = [
            multiecho.calculate_temperature_from_df(df, magnetic_field_tesla=float(b))
            for b in np.atleast_1d(b0)
        ]
        return np.asarray(read, dtype=np.float64) - temperature

    fig, (ax_a, ax_b) = plt.subplots(
        1, 2, figsize=(10.0, 4.4), gridspec_kw={"width_ratios": [1.9, 1.0]}
    )
    fig.subplots_adjust(wspace=0.32)

    ax_a.axhline(0.0, color=AXIS, lw=0.8, zorder=1)
    for temperature, colour in zip(temperatures, ORDINAL_BLUES, strict=True):
        errors = error(temperature, assumed_b0)
        ax_a.plot(assumed_b0, errors, color=colour, zorder=3)
        ax_a.text(
            assumed_b0[-1] + 0.002,
            float(errors[-1]),
            f"{temperature:.0f} °C",
            va="center",
            color=INK,
            fontsize=9,
        )
    ax_a.axvline(3.0, color=INK_SECONDARY, lw=0.8, zorder=2)
    ax_a.axvline(true_b0, color=INK_SECONDARY, lw=0.8, zorder=2)
    at_nominal = float(error(TRUE_TEMPERATURE, 3.0)[0])
    ax_a.scatter(
        [3.0],
        [at_nominal],
        s=40,
        color=INK,
        edgecolors=SURFACE,
        linewidths=1.5,
        zorder=5,
    )
    ax_a.annotate(
        f"nominal 3.0 T: {at_nominal:+.1f} °C\nat {TRUE_TEMPERATURE:.0f} °C",
        xy=(3.0, at_nominal),
        xytext=(2.955, 7.6),
        ha="center",
        color=INK,
        fontsize=9,
        arrowprops={"arrowstyle": "-", "color": INK_SECONDARY, "lw": 0.8},
    )
    ax_a.text(
        true_b0 + 0.002,
        -1.6,
        f"f0/γ = {true_b0:.3f} T:\nno error",
        ha="left",
        va="top",
        color=INK,
        fontsize=9,
    )
    ax_a.set_xlim(2.87, 3.035)
    ax_a.set_ylim(-3.5, 9.5)
    ax_a.set_xlabel("B0 assumed in the conversion (T)")
    ax_a.set_ylabel("Temperature read − true temperature (°C)")
    _panel_label(ax_a, "A  Error from the assumed field, true f0 = 123.2 MHz")
    ax_a.text(
        0.01,
        0.98,
        "lines: true phantom temperature",
        transform=ax_a.transAxes,
        ha="left",
        va="top",
        color=INK_SECONDARY,
        fontsize=8.5,
    )

    # Panel B: the observed UK Biobank example quoted in the module notes.
    nominal_reading, centre_reading = 18.9, 12.6
    ax_b.plot(
        [centre_reading, nominal_reading], [0.0, 0.0], color=AXIS, lw=1.0, zorder=1
    )
    for label, value in (
        ("ImagingFrequency", centre_reading),
        ("nominal 3.0 T", nominal_reading),
    ):
        ax_b.scatter(
            [value],
            [0.0],
            s=48,
            color=INK,
            edgecolors=SURFACE,
            linewidths=1.5,
            zorder=3,
        )
        ax_b.text(
            value,
            0.22,
            f"{label}\n{value:.1f} °C",
            ha="center",
            va="bottom",
            color=INK,
            fontsize=9,
        )
    ax_b.text(
        0.5 * (centre_reading + nominal_reading),
        -0.15,
        f"{nominal_reading - centre_reading:.1f} °C apart",
        ha="center",
        va="top",
        color=INK,
        fontsize=9,
    )
    predicted = float(error(centre_reading, 3.0)[0])
    ax_b.text(
        0.0,
        0.04,
        "UK Biobank Siemens data,\n2025-10-17, run 2: one\n"
        f"observed example. Panel A\n(123.2 MHz) predicts {predicted:+.1f} °C\n"
        f"at {centre_reading:.1f} °C.",
        transform=ax_b.transAxes,
        ha="left",
        va="bottom",
        color=INK_SECONDARY,
        fontsize=8.5,
        linespacing=1.4,
    )
    ax_b.set_xlim(10.5, 21.0)
    ax_b.set_ylim(-1.6, 1.0)
    ax_b.set_yticks([])
    ax_b.spines["left"].set_visible(False)
    ax_b.grid(axis="y", visible=False)
    ax_b.set_xlabel("Temperature read (°C)")
    _panel_label(ax_b, "B  An observed example")
    print(
        f"  true B0 {true_b0:.4f} T; error at 3.0 T: "
        + ", ".join(f"{t:.0f} °C {float(error(t, 3.0)[0]):+.2f}" for t in temperatures)
    )

    _save(fig, out_dir / "thermometry-b0-error.png")


# --- Figure 3: the alias pair ------------------------------------------------------


def _draw_key(
    ax: Axes, x: float, y: float, entries: list[tuple[str, str, str]]
) -> None:
    """Draw a key of short marks beside ink text, in axes coordinates.

    Args:
        ax: The axes.
        x: Left edge of the key (axes fraction).
        y: Centre of the first entry (axes fraction).
        entries: (kind, colour, text) per entry; kind is ``"line"``,
            ``"filled"`` or ``"hollow"``.
    """
    for i, (kind, colour, text) in enumerate(entries):
        row = y - i * 0.075
        if kind == "line":
            ax.plot(
                [x, x + 0.035],
                [row, row],
                transform=ax.transAxes,
                color=colour,
                lw=2.0,
                clip_on=False,
            )
        else:
            ax.scatter(
                [x + 0.0175],
                [row],
                transform=ax.transAxes,
                s=34,
                facecolors=colour if kind == "filled" else SURFACE,
                edgecolors=SURFACE if kind == "filled" else colour,
                linewidths=1.2,
                clip_on=False,
            )
        ax.text(
            x + 0.05,
            row,
            text,
            transform=ax.transAxes,
            va="center",
            color=INK,
            fontsize=9,
        )


def figure_alias_pair(out_dir: Path) -> None:
    """Figure 3: the true beat and its alias give identical magnitude samples.

    Args:
        out_dir: Directory for the PNG.
    """
    params = true_params()
    alias = mirror_alias(params, float(ECHO_TIMES[0]), 1.0 / ECHO_SPACING_S)
    true_samples = multiecho.thermometry_signal_model(ECHO_TIMES, *params)
    alias_samples = multiecho.thermometry_signal_model(ECHO_TIMES, *alias)
    max_difference = float(np.max(np.abs(alias_samples - true_samples)))
    true_temperature = temperature_of(float(params[4]))
    alias_temperature = temperature_of(float(alias[4]))
    print(
        f"  true {params[4]:.1f} Hz = {true_temperature:.2f} °C; alias "
        f"{alias[4]:.1f} Hz = {alias_temperature:.2f} °C; max |difference| at "
        f"the echoes {max_difference:.1e}"
    )

    fig, (ax_a, ax_b) = plt.subplots(
        2, 1, figsize=(8.6, 7.6), gridspec_kw={"height_ratios": [1.35, 1.0]}
    )
    fig.subplots_adjust(hspace=0.5)

    # Panel A: the first echoes, both model curves and the samples.
    zoom_ms = 24.0
    t_zoom = np.linspace(0.0, zoom_ms * 1e-3, 2000)
    ax_a.plot(
        t_zoom * 1e3,
        multiecho.thermometry_signal_model(t_zoom, *params),
        color=BLUE,
        zorder=3,
    )
    ax_a.plot(
        t_zoom * 1e3,
        multiecho.thermometry_signal_model(t_zoom, *alias),
        color=ORANGE,
        zorder=2,
    )
    echo_times_ms = ECHO_TIMES * 1e3
    shown = echo_times_ms <= zoom_ms
    ax_a.scatter(
        ECHO_TIMES[shown] * 1e3,
        true_samples[shown],
        s=40,
        color=INK,
        edgecolors=SURFACE,
        linewidths=1.5,
        zorder=5,
    )
    ax_a.set_xlim(0, zoom_ms)
    ax_a.set_ylim(0.3, 1.75)
    ax_a.set_xlabel("Echo time (ms)")
    ax_a.set_ylabel("Magnitude signal (a.u.)")
    _panel_label(
        ax_a, f"A  Both models through the first {int(shown.sum())} of 32 echoes"
    )
    _draw_key(
        ax_a,
        0.50,
        0.92,
        [
            (
                "line",
                BLUE,
                f"true beat {params[4]:.1f} Hz: {true_temperature:.1f} °C",
            ),
            (
                "line",
                ORANGE,
                _minus(f"alias 1/ΔTE − Δf = {alias[4]:.1f} Hz: ")
                + _minus(f"{alias_temperature:.1f} °C"),
            ),
            ("filled", INK, "echoes: the same value under both"),
        ],
    )

    # Panel B: the difference between the curves over the whole train.
    t_full = np.linspace(0.0, ECHO_TIMES[-1] + 1e-3, 6000)
    difference = multiecho.thermometry_signal_model(
        t_full, *alias
    ) - multiecho.thermometry_signal_model(t_full, *params)
    ax_b.axhline(0.0, color=AXIS, lw=0.8, zorder=1)
    ax_b.plot(t_full * 1e3, difference, color=INK_SECONDARY, lw=1.0, zorder=2)
    ax_b.scatter(
        ECHO_TIMES * 1e3,
        alias_samples - true_samples,
        s=40,
        color=INK,
        edgecolors=SURFACE,
        linewidths=1.5,
        zorder=5,
    )
    ax_b.set_xlim(0, ECHO_TIMES[-1] * 1e3 + 1.0)
    ax_b.set_xlabel("Echo time (ms)")
    ax_b.set_ylabel("Alias − true beat (a.u.)")
    _panel_label(ax_b, "B  Alias minus true beat over all 32 echoes")
    ax_b.text(
        0.99,
        0.96,
        f"largest difference at an echo: {max_difference:.0e}".replace("e-", "e−"),
        transform=ax_b.transAxes,
        ha="right",
        va="top",
        color=INK,
        fontsize=9,
    )

    _save(fig, out_dir / "thermometry-alias-pair.png")


# --- Figure 4: where the fits land, before and after -------------------------------

N_SEEDS = 3
N_PER_SEED = 100
ALIAS_START_SEED = 1  # the seed of the explicit alias-start test
N_ALIAS_START = 10


def figure_alias_outcomes(main: types.ModuleType, out_dir: Path) -> None:
    """Figure 4: fitted temperatures over noise realisations, v0.1.0 and PR #9.

    The v0.1.0 fit is ``_fit_thermometry(..., "multistart")`` from ``main`` at
    :data:`MAIN_SHA` (Δf bounded to 0-1000 Hz); the PR #9 fit is
    :func:`multiecho.fit_multiecho_thermometry` with its defaults (its
    ``fitted_temperature``, the branch the fit found). The second
    group repeats the explicit construction of the regression test: each fit
    starts on the alias.

    Args:
        main: The former module, from :func:`load_main_multiecho`.
        out_dir: Directory for the PNG.
    """
    params = true_params()
    clean = multiecho.thermometry_signal_model(ECHO_TIMES, *params)
    b0 = CENTRE_FREQUENCY_MHZ * 1e6 / GAMMA_H
    alias = mirror_alias(params, float(ECHO_TIMES[0]), 1.0 / ECHO_SPACING_S)
    alias_temperature = temperature_of(float(alias[4]))

    former, current = [], []
    for seed in range(N_SEEDS):
        rng = np.random.default_rng(seed)
        for _ in range(N_PER_SEED):
            signal = clean + rng.normal(0, NOISE_SD, clean.shape)
            popt, _, _ = main._fit_thermometry(ECHO_TIMES, signal, "multistart")
            former.append(float(main.calculate_temperature_from_df(popt[4], b0)))
            current.append(
                multiecho.fit_multiecho_thermometry(
                    signal, ECHO_TIMES, imaging_frequency_mhz=CENTRE_FREQUENCY_MHZ
                ).fitted_temperature
            )

    former_started, current_started = [], []
    rng = np.random.default_rng(ALIAS_START_SEED)
    for _ in range(N_ALIAS_START):
        signal = clean + rng.normal(0, NOISE_SD, clean.shape)
        popt, _, _ = main.lsq_fit_thermometry_signal_model(
            ECHO_TIMES, signal, list(alias)
        )
        former_started.append(float(main.calculate_temperature_from_df(popt[4], b0)))
        popt, _, _ = multiecho.lsq_fit_thermometry_signal_model(
            ECHO_TIMES, signal, list(alias)
        )
        current_started.append(temperature_of(float(popt[4])))

    columns = [
        (0.0, np.array(former), ORANGE, "v0.1.0 / main"),
        (1.0, np.array(current), BLUE, "PR #9 (draft)"),
        (2.6, np.array(former_started), ORANGE, "v0.1.0 / main"),
        (3.6, np.array(current_started), BLUE, "PR #9 (draft)"),
    ]

    def on_alias(values: NDArray[np.float64]) -> int:
        return int(np.sum(np.abs(values - alias_temperature) < 1.0))

    for x, values, _, label in columns:
        off_truth = np.abs(values - TRUE_TEMPERATURE) >= 1.0
        print(
            f"  {label} (x={x}): n={values.size}, on the alias {on_alias(values)}, "
            f"elsewhere {int(np.sum(off_truth)) - on_alias(values)}"
        )

    fig, ax = plt.subplots(figsize=(8.6, 5.2))
    jitter = np.random.default_rng(0)
    ax.hlines(TRUE_TEMPERATURE, -0.55, 4.2, color=INK, lw=1.0, zorder=2)
    ax.hlines(alias_temperature, -0.55, 4.2, color=INK_SECONDARY, lw=1.0, zorder=2)
    for x, values, colour, _ in columns:
        ax.scatter(
            x + jitter.uniform(-0.28, 0.28, values.size),
            values,
            s=22,
            color=colour,
            alpha=0.75,
            edgecolors=SURFACE,
            linewidths=0.6,
            zorder=3,
        )
        count = on_alias(values)
        at_truth = int(np.sum(np.abs(values - TRUE_TEMPERATURE) < 1.0))
        ax.text(
            x,
            alias_temperature - 2.2,
            f"{count} of {values.size}",
            ha="center",
            va="top",
            color=INK,
            fontsize=9,
        )
        ax.text(
            x,
            TRUE_TEMPERATURE + 2.2,
            f"{at_truth} of {values.size}",
            ha="center",
            va="bottom",
            color=INK,
            fontsize=9,
        )
    ax.text(
        4.35,
        TRUE_TEMPERATURE,
        f"true\n{TRUE_TEMPERATURE:.0f} °C",
        va="center",
        color=INK,
        fontsize=9,
    )
    ax.text(
        4.35,
        alias_temperature,
        _minus(f"alias\n{alias_temperature:.1f} °C"),
        va="center",
        color=INK,
        fontsize=9,
    )
    ax.set_xticks(
        [x for x, *_ in columns],
        [
            "v0.1.0 /\nmain",
            "PR #9\n(draft)",
            "v0.1.0 /\nmain",
            "PR #9\n(draft)",
        ],
    )
    ax.tick_params(axis="x", length=0, labelcolor=INK, labelsize=10)
    for x_centre, text in (
        (0.5, f"{N_SEEDS * N_PER_SEED} noise realisations,\nmultistart fit"),
        (3.1, f"{N_ALIAS_START} noise realisations,\nfit started on the alias"),
    ):
        ax.text(
            x_centre,
            -0.1,
            text,
            transform=ax.get_xaxis_transform(),
            ha="center",
            va="top",
            color=INK_SECONDARY,
            fontsize=9,
        )
    ax.axvline(1.8, color=GRID, lw=0.8)
    ax.grid(axis="x", visible=False)
    ax.set_xlim(-0.55, 4.95)
    ax.set_ylim(-20, 24)
    ax.set_ylabel("Fitted temperature (°C)")
    _panel_label(ax, "Fitted temperature of a 15 °C phantom, 2.16 ms spacing")

    _save(fig, out_dir / "thermometry-alias-outcomes.png")


# --- Figure 5: where the ambiguity flag is set -------------------------------------

AMBIGUITY_TEMPERATURES = np.arange(0.0, 60.0 + 1e-9, 0.25)
AMBIGUITY_SEED = 0


def _single_train(spacing_s: float) -> NDArray[np.float64]:
    """Return 32 echo times from 1.0 ms at a spacing (s)."""
    return 1.0e-3 + spacing_s * np.arange(32)


def _interleaved_pair(spacing_s: float) -> NDArray[np.float64]:
    """Return two 16-echo trains from 1.0 ms, offset by half a spacing (s)."""
    return np.sort(
        np.concatenate(
            [
                1.0e-3 + spacing_s * np.arange(16),
                1.0e-3 + spacing_s / 2 + spacing_s * np.arange(16),
            ]
        )
    )


def figure_ambiguity_zone(out_dir: Path) -> None:
    """Figure 5: where ``alias_ambiguous`` is set, and what is then reported.

    Each temperature gets one noisy signal (SD 0.01, the same seed throughout)
    fitted by :func:`multiecho.fit_multiecho_thermometry` with its defaults,
    so the boundaries are one realisation, not a probability. A flagged
    result is either withheld (temperature NaN: both candidates lie in the
    default range) or resolved because the alias lies outside it.

    Args:
        out_dir: Directory for the PNG.
    """
    schemes = [
        ("1.8 ms, one train", _single_train(1.8e-3)),
        ("2.16 ms, one train", _single_train(2.16e-3)),
        ("2.5 ms, one train", _single_train(2.5e-3)),
        ("2.16 ms, two trains\ninterleaved", _interleaved_pair(2.16e-3)),
    ]
    low, high = multiecho.DEFAULT_PLAUSIBLE_TEMPERATURE_RANGE
    step = float(AMBIGUITY_TEMPERATURES[1] - AMBIGUITY_TEMPERATURES[0])

    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    rows = np.arange(len(schemes))[::-1].astype(float)
    for y, (name, echo_times) in zip(rows, schemes, strict=True):
        flags, withheld_flags = [], []
        for temperature in AMBIGUITY_TEMPERATURES:
            params = true_params(float(temperature))
            signal = multiecho.thermometry_signal_model(
                echo_times, *params
            ) + np.random.default_rng(AMBIGUITY_SEED).normal(
                0, NOISE_SD, echo_times.shape
            )
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", multiecho.ThermometryResultWarning)
                result = multiecho.fit_multiecho_thermometry(
                    signal, echo_times, imaging_frequency_mhz=CENTRE_FREQUENCY_MHZ
                )
            flags.append(result.alias_ambiguous)
            withheld_flags.append(result.ambiguity_resolution == "withheld")
        flagged = AMBIGUITY_TEMPERATURES[np.array(flags, dtype=bool)]
        withheld = AMBIGUITY_TEMPERATURES[np.array(withheld_flags, dtype=bool)]
        nyquist = multiecho.identifiable_df_band(echo_times)[1]
        nyquist_temperature = temperature_of(nyquist)
        ax.broken_barh(
            [(t - step / 2, step) for t in flagged],
            (y - 0.16, 0.32),
            facecolors=BLUE,
            edgecolors="none",
            zorder=3,
        )
        ax.broken_barh(
            [(t - step / 2, step) for t in withheld],
            (y - 0.16, 0.32),
            facecolors=ORANGE,
            edgecolors="none",
            zorder=4,
        )
        ax.plot(
            [AMBIGUITY_TEMPERATURES[0], AMBIGUITY_TEMPERATURES[-1]],
            [y, y],
            color=AXIS,
            lw=0.8,
            zorder=2,
        )
        if flagged.size:
            summary = _minus(f"flagged {flagged.min():.2f}–{flagged.max():.2f} °C")
            if withheld.size:
                summary += _minus(
                    f"; withheld {withheld.min():.2f}–{withheld.max():.2f} °C"
                )
        else:
            summary = "never flagged"
        if low <= nyquist_temperature <= high:
            where = f"Nyquist {nyquist:.1f} Hz, at {nyquist_temperature:.1f} °C"
        else:
            where = f"Nyquist {nyquist:.1f} Hz: fold outside the plausible range"
        ax.text(
            61.0,
            y + 0.1,
            summary,
            va="bottom",
            color=INK,
            fontsize=9,
        )
        ax.text(
            61.0,
            y - 0.1,
            _minus(where),
            va="top",
            color=INK_SECONDARY,
            fontsize=8.5,
        )
        if AMBIGUITY_TEMPERATURES[0] <= nyquist_temperature <= 60.0:
            ax.plot(
                [nyquist_temperature] * 2,
                [y - 0.3, y + 0.3],
                color=INK,
                lw=1.2,
                zorder=4,
            )
        print(
            f"  {name.replace(chr(10), ' ')}: band 0-{nyquist:.1f} Hz "
            f"(Nyquist at {nyquist_temperature:.2f} °C); "
            + (
                f"flagged {flagged.size} of {AMBIGUITY_TEMPERATURES.size}, "
                f"{flagged.min():.2f}-{flagged.max():.2f} °C; withheld "
                f"{withheld.size}"
                + (
                    f", {withheld.min():.2f}-{withheld.max():.2f} °C"
                    if withheld.size
                    else ""
                )
                if flagged.size
                else "never flagged"
            )
        )

    # The default plausible range, which runs on beyond the axis.
    y_range = rows[0] + 0.85
    ax.plot([low, 60.0], [y_range, y_range], color=INK_SECONDARY, lw=2.0)
    ax.plot([low, low], [y_range - 0.12, y_range + 0.12], color=INK_SECONDARY, lw=2.0)
    ax.text(
        61.0,
        y_range,
        _minus(f"default plausible range\n{low:.2f} to {high:.2f} °C (273–416 K) →"),
        va="center",
        color=INK,
        fontsize=9,
    )
    ax.set_yticks(rows, [name for name, _ in schemes])
    ax.tick_params(axis="y", length=0, labelcolor=INK, labelsize=9.5)
    ax.grid(axis="y", visible=False)
    ax.set_xlim(-2.0, 60.5)
    ax.set_ylim(rows[-1] - 0.6, y_range + 0.45)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Phantom temperature (°C), centre frequency 123.2 MHz")
    _panel_label(
        ax, "Where alias_ambiguous is set (PR #9, draft): 32 echoes from 1.0 ms"
    )
    ax.text(
        0.0,
        -0.2,
        "blue: flagged, alias outside the range, fitted value reported;  "
        "orange: flagged, no temperature reported;\nblack tick: the Nyquist "
        "frequency.  One noise draw (SD 0.01) per temperature.",
        transform=ax.transAxes,
        ha="left",
        va="top",
        color=INK_SECONDARY,
        fontsize=8.5,
    )

    _save(fig, out_dir / "thermometry-ambiguity-zone.png")


FIGURES: dict[str, Callable[[types.ModuleType, Path], None]] = {
    "bootstrap": figure_bootstrap,
    "b0-error": lambda _main, out: figure_b0_error(out),
    "alias-pair": lambda _main, out: figure_alias_pair(out),
    "alias-outcomes": figure_alias_outcomes,
    "ambiguity-zone": lambda _main, out: figure_ambiguity_zone(out),
}


def main() -> None:
    """Parse the command line and write the requested figures."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "figures",
        nargs="*",
        metavar="FIGURE",
        help=f"Figures to write: {', '.join(FIGURES)} (default: all).",
    )
    parser.add_argument(
        "--out", type=Path, default=DEFAULT_OUT_DIR, help="Output directory."
    )
    args = parser.parse_args()
    unknown = sorted(set(args.figures) - set(FIGURES))
    if unknown:
        parser.error(f"unknown figure(s): {', '.join(unknown)}")
    _style()
    main_module = load_main_multiecho()
    for name in args.figures or list(FIGURES):
        print(f"{name}:")
        FIGURES[name](main_module, args.out)


if __name__ == "__main__":
    main()
