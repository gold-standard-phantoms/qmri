"""Draw the ethylene glycol calibration comparison in the thermometry user guide.

qmri converts the ethylene glycol (EG) beat frequency to temperature with the
relation of Ammann, Meier and Merbach (1982), T(K) = 466.5 - 102.00 Δδ, measured
over 273-416 K. This script plots how far three other published EG calibrations
read from it, from 0 to 60 °C. Every number is a literature value; there is no
measured data and nothing is simulated.

- Van Geet (1968), Equation 4: T = 466.0 - 1.694 |Δν|, Δν in Hz at 60 MHz,
  fitted over 310-410 K.
- Neuman, a private communication quoted by Van Geet (1968):
  T = 466.5 - 1.691 |Δν|, also at 60 MHz; no range is stated.
- Raiford, Fisk and Becker (1979): their own glycol equation was not available
  for this comparison, so the line is an ordinary least-squares straight line
  fitted here to the glycol data of their Table I (220 MHz, 303.4-372.4 K),
  with the two paired readings averaged. It gives T = 466.2 - 101.10 Δδ.

Each calibration is evaluated at the chemical-shift difference that Ammann's
relation maps to each temperature. Solid line segments lie inside the range
each calibration was measured over; dashed segments are extrapolated (or, for
Neuman, of unstated range).

Usage:
    uv run python scripts/thermometry_calibrations.py

The PNG is written to ``docs/user-guide/img/`` unless ``--out`` is given.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

if TYPE_CHECKING:
    from numpy.typing import NDArray

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT_DIR = REPO_ROOT / "docs" / "user-guide" / "img"
FILENAME = "thermometry-eg-calibrations.png"

KELVIN_OFFSET = 273.15

# Ammann, Meier and Merbach (1982): T(K) = 466.5 - 102.00 Δδ (Δδ in ppm).
AMMANN_INTERCEPT_K = 466.5
AMMANN_SLOPE_K_PER_PPM = 102.00

# Raiford, Fisk and Becker (1979), Table I, glycol column: T (K) and the
# CH2-OH separation (Hz at 220 MHz). Two Varian samples were read at 303.4 K
# and at 327.6 K; their values are averaged here.
RAIFORD_FREQUENCY_MHZ = 220.0
RAIFORD_TABLE_I_K = np.array([303.4, 314.4, 327.6, 339.9, 352.8, 372.4])
RAIFORD_TABLE_I_HZ = np.array(
    [(353.3 + 353.2) / 2, 330.0, (300.1 + 300.0) / 2, 279.0, 246.8, 202.5]
)

# Van Geet (1968) and Neuman: Hz at 60 MHz (a Varian A60).
VAN_GEET_FREQUENCY_MHZ = 60.0

TEMPERATURE_RANGE_C = (0.0, 60.0)
PHANTOM_BAND_C = (10.0, 25.0)

# Palette: the dataviz reference palette (light surface), categorical slots 1-3
# validated together. Text always wears the inks, never a series colour.
SURFACE = "#ffffff"
INK = "#191919"
INK_SECONDARY = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
BAND = "#f2f2f2"
BLUE = "#257de0"
ORANGE = "#f47230"
AQUA = "#00b894"


@dataclass(frozen=True)
class Calibration:
    """A straight-line EG calibration, T(K) = intercept - slope * Δδ (ppm).

    Attributes:
        label: Name shown on the figure.
        intercept_k: Temperature at zero shift difference (K).
        slope_k_per_ppm: Temperature change per ppm of shift difference (K/ppm).
        measured_range_k: Temperatures the calibration was measured over (K),
            or ``None`` where the source does not state them.
        colour: Line colour.
    """

    label: str
    intercept_k: float
    slope_k_per_ppm: float
    measured_range_k: tuple[float, float] | None
    colour: str

    def temperature_k(self, shift_ppm: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return the calibration's temperature for a shift difference.

        Args:
            shift_ppm: CH2-OH chemical-shift difference (ppm).

        Returns:
            Temperature (K).
        """
        return self.intercept_k - self.slope_k_per_ppm * shift_ppm


def raiford_table_fit() -> tuple[float, float]:
    """Fit a straight line to the glycol data of Raiford et al. (1979), Table I.

    Returns:
        The intercept (K) and slope (K/ppm) of T = intercept - slope * Δδ.
    """
    shift_ppm = RAIFORD_TABLE_I_HZ / RAIFORD_FREQUENCY_MHZ
    gradient, intercept = np.polyfit(shift_ppm, RAIFORD_TABLE_I_K, 1)
    return float(intercept), float(-gradient)


def calibrations() -> list[Calibration]:
    """Return the calibrations compared with Ammann et al. (1982).

    Returns:
        Van Geet (1968), Neuman (quoted by Van Geet) and the Raiford Table I fit.
    """
    raiford_intercept, raiford_slope = raiford_table_fit()
    return [
        Calibration(
            label="Van Geet 1968",
            intercept_k=466.0,
            slope_k_per_ppm=1.694 * VAN_GEET_FREQUENCY_MHZ,
            measured_range_k=(310.0, 410.0),
            colour=BLUE,
        ),
        Calibration(
            label="Neuman (range not stated)",
            intercept_k=466.5,
            slope_k_per_ppm=1.691 * VAN_GEET_FREQUENCY_MHZ,
            measured_range_k=None,
            colour=ORANGE,
        ),
        Calibration(
            label="Raiford et al. 1979, Table I fit",
            intercept_k=raiford_intercept,
            slope_k_per_ppm=raiford_slope,
            measured_range_k=(
                float(RAIFORD_TABLE_I_K.min()),
                float(RAIFORD_TABLE_I_K.max()),
            ),
            colour=AQUA,
        ),
    ]


def ammann_shift_ppm(temperature_c: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return the shift difference that Ammann et al. (1982) assign a temperature.

    Args:
        temperature_c: Temperature (°C).

    Returns:
        CH2-OH chemical-shift difference (ppm).
    """
    temperature_k = temperature_c + KELVIN_OFFSET
    return (AMMANN_INTERCEPT_K - temperature_k) / AMMANN_SLOPE_K_PER_PPM


def difference_from_ammann(
    calibration: Calibration, temperature_c: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Return how far a calibration reads above Ammann et al. (1982).

    Args:
        calibration: The calibration to compare.
        temperature_c: Temperature by Ammann's relation (°C).

    Returns:
        Calibration temperature minus Ammann temperature (K).
    """
    shift = ammann_shift_ppm(temperature_c)
    return calibration.temperature_k(shift) - (temperature_c + KELVIN_OFFSET)


def _style() -> None:
    """Set the figure style: recessive axes, inks for all text."""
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
            "lines.dash_capstyle": "round",
            "legend.frameon": False,
        }
    )


def draw(out_dir: Path) -> Path:
    """Draw the comparison and write it as a PNG.

    Args:
        out_dir: Directory to write the PNG to.

    Returns:
        Path of the PNG written.
    """
    _style()
    temperature_c = np.linspace(*TEMPERATURE_RANGE_C, 601)
    fig, ax = plt.subplots(figsize=(8.6, 4.8))

    ax.axvspan(*PHANTOM_BAND_C, color=BAND, zorder=0, linewidth=0)
    ax.text(
        sum(PHANTOM_BAND_C) / 2,
        1.62,
        "10–25 °C",
        ha="center",
        va="bottom",
        color=INK_SECONDARY,
        fontsize=9,
    )
    ax.axhline(0.0, color=INK_SECONDARY, linewidth=1.2, zorder=1)
    ax.text(
        TEMPERATURE_RANGE_C[0] + 0.8,
        -0.06,
        "Ammann et al. 1982, the reference (stated range 0–143 °C)",
        va="top",
        color=INK,
        fontsize=9,
    )

    for calibration in calibrations():
        difference = difference_from_ammann(calibration, temperature_c)
        own_temperature_k = temperature_c + KELVIN_OFFSET + difference
        if calibration.measured_range_k is None:
            measured = np.zeros_like(temperature_c, dtype=bool)
        else:
            low, high = calibration.measured_range_k
            measured = (own_temperature_k >= low) & (own_temperature_k <= high)
        ax.plot(
            temperature_c,
            np.where(measured, np.nan, difference),
            color=calibration.colour,
            linestyle=(0, (4, 3)),
            zorder=2,
        )
        ax.plot(
            temperature_c,
            np.where(measured, difference, np.nan),
            color=calibration.colour,
            zorder=3,
        )
        ax.text(
            TEMPERATURE_RANGE_C[1] + 0.8,
            difference[-1],
            calibration.label,
            va="center",
            color=INK,
            fontsize=9,
        )

    ax.set_xlim(*TEMPERATURE_RANGE_C)
    ax.set_ylim(-0.25, 1.8)
    ax.set_xlabel("Temperature by Ammann et al.'s relation (°C)")
    ax.set_ylabel("Difference from Ammann et al. (K)")
    ax.set_title(
        "Published ethylene glycol calibrations against Ammann et al. 1982", pad=12
    )
    ax.legend(
        handles=[
            Line2D([], [], color=INK_SECONDARY, label="inside measured range"),
            Line2D(
                [],
                [],
                color=INK_SECONDARY,
                linestyle=(0, (4, 3)),
                label="extrapolated or range not stated",
            ),
        ],
        loc="upper right",
        fontsize=9,
        labelcolor=INK,
    )
    fig.text(
        0.01,
        -0.02,
        "Literature values only. Van Geet and Neuman are in Hz at 60 MHz, converted "
        "to ppm. Raiford et al.'s own glycol equation was\nnot available: their line "
        "is a least-squares fit to their Table I (220 MHz, 303–372 K).",
        color=INK_SECONDARY,
        fontsize=8,
        va="top",
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / FILENAME
    fig.savefig(path, dpi=150, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    return path


def main() -> None:
    """Parse the arguments and draw the figure."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--out", type=Path, default=DEFAULT_OUT_DIR, help="output directory"
    )
    args = parser.parse_args()
    temperatures = np.array([10.0, 20.0, 25.0])
    for calibration in calibrations():
        differences = difference_from_ammann(calibration, temperatures)
        values = " / ".join(f"{value:+.2f}" for value in differences)
        print(f"{calibration.label}: {values} K at 10 / 20 / 25 °C")
    print(draw(args.out))


if __name__ == "__main__":
    main()
