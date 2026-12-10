"""Thermometry commands for qmri CLI.

This module provides commands for MR temperature mapping, wrapping the
pipelines in :mod:`qmri.pipelines.thermometry`.
"""

import warnings
from typing import TYPE_CHECKING, cast

import click
from qmri.cli._utils import console, create_progress, error_handler

if TYPE_CHECKING:
    from qmri.thermometry import (
        DfInitMethod,
        RegionAnalysisMethod,
        RegionThermometryResult,
    )

__all__ = ["thermometry"]


@click.group(name="thermometry")
def thermometry() -> None:
    r"""Thermometry analysis commands.

    Commands for MR temperature mapping.

    \b
    Examples:
        qmri thermometry multiecho echoes.nii.gz -e echo_times.txt \
            -s labels.nii.gz -o results/
    """
    pass


@thermometry.command(name="multiecho")
@click.argument(
    "multiecho_niftis", nargs=-1, required=True, type=click.Path(exists=True)
)
@click.option(
    "-s",
    "--segmentation",
    required=True,
    type=click.Path(exists=True),
    help="Segmentation/label-map NIfTI (3D).",
)
@click.option(
    "-e",
    "--echo-times",
    "echo_times_files",
    multiple=True,
    required=True,
    type=click.Path(exists=True),
    help="Echo-time text file (seconds), one per multi-echo image, in order.",
)
@click.option(
    "--method",
    type=click.Choice(
        ["regionwise", "voxelwise", "regionwise_bootstrap"], case_sensitive=False
    ),
    default="regionwise",
    help="Analysis method (default: regionwise).",
)
@click.option(
    "--n-bootstrap",
    type=int,
    default=100,
    help=(
        "Number of bootstrap iterations (regionwise_bootstrap only). The "
        "reported spread has a sampling error of about ±12 % at 100 and ±6 % "
        "at 400."
    ),
)
@click.option(
    "--df-init",
    type=click.Choice(["multistart", "fixed", "lombscargle"], case_sensitive=False),
    default="multistart",
    help=(
        "Frequency starting-value strategy for the fit (default: multistart). "
        "'fixed' uses a single fixed guess; 'lombscargle' seeds from the data; "
        "'multistart' tries both and keeps the best fit."
    ),
)
@click.option(
    "-b",
    "--field-strength",
    "field_strength",
    type=float,
    default=None,
    help=(
        "Actual magnetic field strength in Tesla (ImagingFrequency / γ), not the "
        "nominal one. Prefer --imaging-frequency. Overrides JSON sidecar "
        "detection."
    ),
)
@click.option(
    "--imaging-frequency",
    "imaging_frequency",
    type=float,
    default=None,
    help=(
        "Scanner centre frequency in MHz (DICOM ImagingFrequency). Takes "
        "precedence over --field-strength and the JSON sidecar."
    ),
)
@click.option(
    "--plausible-range",
    "plausible_range",
    type=float,
    nargs=2,
    default=None,
    metavar="LOW HIGH",
    help=(
        "Temperatures (°C) the phantom can plausibly be at; the beat-frequency "
        "fit is bounded to them. Default 0 to 143 °C (273-416 K), the "
        "calibration's validity range, which is not a prior for a phantom: pass "
        "a site range."
    ),
)
@click.option(
    "--no-plausible-range",
    is_flag=True,
    default=False,
    help=(
        "Bound the fit only to the band the echo times can identify, not to a "
        "temperature range."
    ),
)
@click.option(
    "--expected-temperature",
    "expected_temperature",
    type=float,
    default=None,
    help=(
        "Expected phantom temperature (°C). Used only to choose between the two "
        "candidates of an ambiguous (aliased) fit."
    ),
)
@click.option(
    "-o",
    "--output-dir",
    type=click.Path(file_okay=False),
    default=None,
    help="Output directory (default: directory of the first input image).",
)
@click.option(
    "--output-prefix",
    default=None,
    help="Output filename prefix (default: stem of the first input image).",
)
@click.pass_context
@error_handler
def multiecho(
    ctx: click.Context,
    multiecho_niftis: tuple[str, ...],
    segmentation: str,
    echo_times_files: tuple[str, ...],
    method: str,
    n_bootstrap: int,
    df_init: str,
    field_strength: float | None,
    imaging_frequency: float | None,
    plausible_range: tuple[float, float] | None,
    no_plausible_range: bool,
    expected_temperature: float | None,
    output_dir: str | None,
    output_prefix: str | None,
) -> None:
    r"""Estimate temperature from multi-echo magnitude images and a segmentation.

    MULTIECHO_NIFTIS are one or more 4D multi-echo magnitude NIfTI files (the
    echo dimension must be the last axis). Provide one ``--echo-times`` file per
    image, in the same order. Echoes from all images are concatenated and sorted
    by echo time before fitting.

    The temperature calibration is specific to ethylene glycol. The magnetic
    field strength is read from a JSON sidecar (``ImagingFrequency`` or
    ``MagneticFieldStrength``) unless ``--field-strength`` is given.
    ``ImagingFrequency`` is preferred: ``MagneticFieldStrength`` and a nominal
    ``--field-strength 3.0`` can read ethylene glycol several degrees warm.

    The beat-frequency fit is bounded to a plausible temperature range. With
    evenly spaced echoes a beat and its alias fit equally well; if both lie in
    the range, the region is flagged and no temperature is reported unless
    ``--expected-temperature`` or a narrower ``--plausible-range`` resolves it.
    Flagged regions are listed as warnings.

    The ± value printed and written to the report is the fit (statistical)
    component of the uncertainty only. It excludes the calibration relation,
    the centre frequency, partial volume and the glycol's water content, so it
    is not the uncertainty of the phantom temperature.

    \b
    Examples:
        # Single multi-echo image, region-wise fit
        qmri thermometry multiecho echoes.nii.gz -e echo_times.txt \
            -s labels.nii.gz -o results/

        # Two echo blocks, bootstrap uncertainty, explicit field strength
        qmri thermometry multiecho block1.nii.gz block2.nii.gz \
            -e te1.txt -e te2.txt -s labels.nii.gz \
            --method regionwise_bootstrap --n-bootstrap 200 \
            --imaging-frequency 123.2 --plausible-range 15 30 -o results/
    """
    from qmri.pipelines.thermometry import run_multiecho_thermometry
    from qmri.thermometry import (
        DEFAULT_PLAUSIBLE_TEMPERATURE_RANGE,
        ThermometryResultWarning,
    )

    verbose: bool = ctx.obj.get("verbose", False) if ctx.obj else False

    if len(multiecho_niftis) != len(echo_times_files):
        msg = (
            f"Number of images ({len(multiecho_niftis)}) must match the number "
            f"of --echo-times files ({len(echo_times_files)})."
        )
        raise click.UsageError(msg)

    if no_plausible_range and plausible_range is not None:
        msg = "Give --plausible-range or --no-plausible-range, not both."
        raise click.UsageError(msg)
    temperature_range: tuple[float, float] | None
    if no_plausible_range:
        temperature_range = None
    elif plausible_range is not None:
        temperature_range = (float(plausible_range[0]), float(plausible_range[1]))
    else:
        temperature_range = DEFAULT_PLAUSIBLE_TEMPERATURE_RANGE

    analysis_method = cast("RegionAnalysisMethod", method.lower())
    df_init_method = cast("DfInitMethod", df_init.lower())
    console.print(f"[bold]Multi-echo thermometry ({analysis_method})[/]")
    if verbose and field_strength is not None:
        console.print(f"[dim]Field strength: {field_strength} T[/]")

    with (
        create_progress("Fitting thermometry") as progress,
        warnings.catch_warnings(),
    ):
        # The flags are printed below, per region, instead.
        warnings.simplefilter("ignore", ThermometryResultWarning)
        task = progress.add_task("Processing...", total=None)
        _, report = run_multiecho_thermometry(
            multiecho_files=list(multiecho_niftis),
            segmentation_file=segmentation,
            echo_times_files=list(echo_times_files),
            method=analysis_method,
            n_bootstrap=n_bootstrap,
            df_init=df_init_method,
            magnetic_field_tesla=field_strength,
            imaging_frequency_mhz=imaging_frequency,
            plausible_temperature_range=temperature_range,
            expected_temperature_celsius=expected_temperature,
            output_dir=output_dir,
            output_prefix=output_prefix,
            save_outputs=True,
        )
        progress.update(task, completed=True)

    if report.imaging_frequency_mhz is not None:
        console.print(
            f"[green]Centre frequency:[/] {report.imaging_frequency_mhz:.4f} MHz "
            f"({report.magnetic_field_tesla:.4f} T)"
        )
    else:
        console.print(f"[green]Field strength:[/] {report.magnetic_field_tesla:.3f} T")
    if report.output_file is not None:
        console.print(f"[green]Saved temperature map to:[/] {report.output_file}")

    console.print()
    console.print(
        "[bold]Per-region temperature[/] (± is the fit component of the "
        "uncertainty only):"
    )
    for region in report.regions:
        console.print(
            f"  region {region.region_id}: "
            f"{region.temperature:.2f} ± {region.temperature_uncertainty:.2f} °C "
            f"({region.region_size} voxels)"
        )
        for line in _region_warnings(region):
            console.print(f"  [yellow]Warning: region {region.region_id}: {line}[/]")


def _region_warnings(region: "RegionThermometryResult") -> list[str]:
    """Return one line per flag set on a region result."""
    lines: list[str] = []
    if region.alias_ambiguous:
        if region.candidate_temperatures is not None:
            fitted, alternative = region.candidate_temperatures
            text = (
                f"ambiguous beat: {fitted:.2f} °C (fitted) or {alternative:.2f} °C "
                "(alias) fit equally well"
            )
        else:
            text = "ambiguous beat: an alias cannot be excluded"
        if region.ambiguity_resolution == "withheld":
            text += (
                "; no temperature reported. Pass --expected-temperature or a "
                "narrower --plausible-range."
            )
        elif region.ambiguity_resolution == "expected_temperature":
            text += "; reported the one nearer --expected-temperature."
        elif region.ambiguity_resolution == "plausible_range":
            text += "; the alias is outside the plausible range."
        lines.append(text)
    if region.df_at_bound:
        lines.append(
            "the fit ended at a bound of the plausible range; the temperature may "
            "lie outside it."
        )
    if region.r_squared_below_threshold:
        lines.append("the fit's R² is below the threshold.")
    if region.bootstrap_spread_flag:
        lines.append(
            "the bootstrap spread has a tail or many rejected resamples; inspect "
            "the report."
        )
    return lines
