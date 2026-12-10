"""Tests for the thermometry CLI commands."""

from pathlib import Path

import numpy as np
from click.testing import CliRunner
from qmri.cli.main import cli
from qmri.io import save_nifti
from qmri.thermometry import multiecho


def _write_phantom(directory: Path, temperature: float, f0_mhz: float) -> list[str]:
    """Write a one-region multi-echo image, segmentation and echo-times file."""
    echo_times = np.linspace(0.001, 0.024, 24)
    df = multiecho.calculate_df_from_temperature(
        temperature, imaging_frequency_mhz=f0_mhz
    )
    region = multiecho.thermometry_signal_model(
        echo_times, 1.0, 0.5, 30.0, 40.0, df, 0.0
    )
    shape = (2, 2, 1)
    image_path = directory / "echoes.nii.gz"
    seg_path = directory / "labels.nii.gz"
    te_path = directory / "echo_times.txt"
    save_nifti(np.broadcast_to(region, (*shape, 24)).copy(), image_path)
    save_nifti(np.ones(shape), seg_path)
    np.savetxt(te_path, echo_times)
    return [str(image_path), "-s", str(seg_path), "-e", str(te_path)]


class TestMultiechoCommand:
    """Tests for the `thermometry multiecho` command."""

    def test_help_lists_imaging_frequency(self) -> None:
        """The help offers --imaging-frequency next to --field-strength."""
        result = CliRunner().invoke(cli, ["thermometry", "multiecho", "--help"])

        assert result.exit_code == 0
        assert "--imaging-frequency" in result.output
        assert "--field-strength" in result.output

    def test_imaging_frequency_sets_the_calibration(self, tmp_path: Path) -> None:
        """--imaging-frequency is used as the centre frequency of the fit."""
        args = _write_phantom(tmp_path, 12.6, 123.2)

        result = CliRunner().invoke(
            cli,
            [
                "thermometry",
                "multiecho",
                *args,
                "--imaging-frequency",
                "123.2",
                "-o",
                str(tmp_path / "out"),
            ],
        )

        assert result.exit_code == 0, result.output
        assert "region 1: 12.60" in result.output
