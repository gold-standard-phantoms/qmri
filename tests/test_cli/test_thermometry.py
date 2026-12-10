"""Tests for the multi-echo thermometry CLI command."""

import json
from pathlib import Path

import numpy as np
from click.testing import CliRunner
from qmri.cli.main import cli
from qmri.io import save_nifti
from qmri.thermometry import multiecho

CENTRE_FREQUENCY_MHZ = 123.2
# A single 2.5 ms train: Nyquist 200 Hz (27.8 °C at 123.2 MHz) lies inside the
# default plausible range, so a 10 °C phantom is ambiguous with 45.5 °C.
ECHO_TIMES = 2.5e-3 + 2.5e-3 * np.arange(32)


def _write_dataset(directory: Path, temperature: float) -> tuple[Path, Path, Path]:
    """Write a one-region multi-echo image, its labels and echo times."""
    df = multiecho.calculate_df_from_temperature(
        temperature, imaging_frequency_mhz=CENTRE_FREQUENCY_MHZ
    )
    region = multiecho.thermometry_signal_model(
        ECHO_TIMES, 1.0, 0.5, 20.0, 25.0, float(df), 30.0
    )
    rng = np.random.default_rng(0)
    signal = region + rng.normal(0, 0.005, (2, 2, 2, ECHO_TIMES.size))
    image_path = directory / "echoes.nii.gz"
    seg_path = directory / "labels.nii.gz"
    te_path = directory / "echo_times.txt"
    save_nifti(signal, image_path, affine=np.eye(4))
    save_nifti(np.ones((2, 2, 2)), seg_path, affine=np.eye(4))
    np.savetxt(te_path, ECHO_TIMES)
    return image_path, seg_path, te_path


class TestMultiechoCommand:
    """Tests for `thermometry multiecho`."""

    def test_help_lists_the_new_options(self) -> None:
        """The help shows the range, expected-temperature and frequency options."""
        result = CliRunner().invoke(cli, ["thermometry", "multiecho", "--help"])
        assert result.exit_code == 0
        for option in (
            "--plausible-range",
            "--no-plausible-range",
            "--expected-temperature",
            "--imaging-frequency",
        ):
            assert option in result.output

    def test_ambiguous_region_is_withheld_and_warned(self, tmp_path: Path) -> None:
        """Without a resolution the region gets no temperature and a warning."""
        image, seg, te = _write_dataset(tmp_path, 10.0)
        result = CliRunner().invoke(
            cli,
            [
                "thermometry",
                "multiecho",
                str(image),
                "-e",
                str(te),
                "-s",
                str(seg),
                "--imaging-frequency",
                str(CENTRE_FREQUENCY_MHZ),
                "-o",
                str(tmp_path),
            ],
        )
        assert result.exit_code == 0, result.output
        assert "Warning: region 1" in result.output
        assert "no temperature reported" in result.output
        payload = json.loads((tmp_path / "echoes_report.json").read_text())
        assert payload["imaging_frequency_mhz"] == CENTRE_FREQUENCY_MHZ
        assert payload["flagged_regions"] == [1]
        (region,) = payload["report"]
        assert region["ambiguity_resolution"] == "withheld"
        assert region["temperature"] is None or np.isnan(region["temperature"])

    def test_expected_temperature_resolves_it(self, tmp_path: Path) -> None:
        """--expected-temperature reports the nearer candidate."""
        image, seg, te = _write_dataset(tmp_path, 10.0)
        result = CliRunner().invoke(
            cli,
            [
                "thermometry",
                "multiecho",
                str(image),
                "-e",
                str(te),
                "-s",
                str(seg),
                "--imaging-frequency",
                str(CENTRE_FREQUENCY_MHZ),
                "--expected-temperature",
                "20",
                "-o",
                str(tmp_path),
            ],
        )
        assert result.exit_code == 0, result.output
        (region,) = json.loads((tmp_path / "echoes_report.json").read_text())["report"]
        assert region["ambiguity_resolution"] == "expected_temperature"
        assert abs(region["temperature"] - 10.0) < 0.5

    def test_plausible_range_resolves_it(self, tmp_path: Path) -> None:
        """A site range that excludes the alias gives an unflagged result."""
        image, seg, te = _write_dataset(tmp_path, 10.0)
        result = CliRunner().invoke(
            cli,
            [
                "thermometry",
                "multiecho",
                str(image),
                "-e",
                str(te),
                "-s",
                str(seg),
                "--imaging-frequency",
                str(CENTRE_FREQUENCY_MHZ),
                "--plausible-range",
                "0",
                "25",
                "-o",
                str(tmp_path),
            ],
        )
        assert result.exit_code == 0, result.output
        (region,) = json.loads((tmp_path / "echoes_report.json").read_text())["report"]
        assert abs(region["temperature"] - 10.0) < 0.5
        assert not region["alias_ambiguous"]

    def test_range_options_are_exclusive(self, tmp_path: Path) -> None:
        """--plausible-range and --no-plausible-range cannot both be given."""
        image, seg, te = _write_dataset(tmp_path, 10.0)
        result = CliRunner().invoke(
            cli,
            [
                "thermometry",
                "multiecho",
                str(image),
                "-e",
                str(te),
                "-s",
                str(seg),
                "--imaging-frequency",
                str(CENTRE_FREQUENCY_MHZ),
                "--plausible-range",
                "0",
                "25",
                "--no-plausible-range",
            ],
        )
        assert result.exit_code != 0
