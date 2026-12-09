"""Tests for the relaxometry CLI commands (T1 VFA)."""

from pathlib import Path

import nibabel as nib
import numpy as np
from click.testing import CliRunner
from numpy.testing import assert_allclose
from qmri.cli.main import cli
from qmri.relaxometry import t1

FA = np.array([2.0, 5.0, 10.0, 16.0])
TR_MS = 25.0


def _write(path: Path, data: np.ndarray) -> Path:
    nib.save(nib.Nifti1Image(data.astype(np.float32), np.eye(4)), str(path))
    return path


def _vfa_volume(t1_s: np.ndarray, b1: np.ndarray | float = 1.0) -> np.ndarray:
    return t1.signal_vfa(
        1000.0, t1_s[..., None], FA, TR_MS / 1000.0, b1=np.asarray(b1)[..., None]
    )


class TestT1VFACommand:
    """Tests for `qmri relaxometry t1 --method vfa`."""

    def test_help_lists_vfa_options(self) -> None:
        """The help text documents the VFA method and its options."""
        result = CliRunner().invoke(cli, ["relaxometry", "t1", "--help"])
        assert result.exit_code == 0
        assert "vfa" in result.output
        assert "--fa" in result.output
        assert "--b1" in result.output

    def test_vfa_fits_t1_map(self, tmp_path: Path) -> None:
        """A synthetic VFA volume gives the true T1 map, in ms."""
        t1_map = np.array([[[0.4, 0.9], [1.4, 2.0]]])
        source = _write(tmp_path / "vfa.nii.gz", _vfa_volume(t1_map))
        out = tmp_path / "t1.nii.gz"
        result = CliRunner().invoke(
            cli,
            [
                "relaxometry",
                "t1",
                str(source),
                "--method",
                "vfa",
                "--fa",
                "2,5,10,16",
                "--tr",
                str(TR_MS),
                "-o",
                str(out),
                "--save-s0",
            ],
        )
        assert result.exit_code == 0, result.output
        fitted = np.asarray(nib.load(str(out)).dataobj)
        assert_allclose(fitted, t1_map * 1000.0, rtol=1e-3)
        m0 = np.asarray(nib.load(str(tmp_path / "t1_s0.nii.gz")).dataobj)
        assert_allclose(m0, 1000.0, rtol=1e-3)

    def test_vfa_b1_map_in_percent(self, tmp_path: Path) -> None:
        """A B1 map in percent with --b1-scale 0.01 corrects the flip angles."""
        t1_map = np.full((1, 2, 2), 1.0)
        b1_map = np.array([[[0.85, 0.95], [1.05, 1.15]]])
        source = _write(tmp_path / "vfa.nii.gz", _vfa_volume(t1_map, b1_map))
        b1_file = _write(tmp_path / "b1.nii.gz", b1_map * 100.0)
        out = tmp_path / "t1.nii.gz"
        result = CliRunner().invoke(
            cli,
            [
                "relaxometry",
                "t1",
                str(source),
                "--method",
                "vfa",
                "--fa",
                "2 5 10 16",
                "--tr",
                str(TR_MS),
                "--b1",
                str(b1_file),
                "--b1-scale",
                "0.01",
                "-o",
                str(out),
            ],
        )
        assert result.exit_code == 0, result.output
        fitted = np.asarray(nib.load(str(out)).dataobj)
        assert_allclose(fitted, 1000.0, rtol=1e-3)

    def test_vfa_requires_fa(self, tmp_path: Path) -> None:
        """--method vfa without --fa is a usage error."""
        source = _write(tmp_path / "vfa.nii.gz", _vfa_volume(np.ones((1, 1, 1))))
        result = CliRunner().invoke(
            cli,
            [
                "relaxometry",
                "t1",
                str(source),
                "--method",
                "vfa",
                "--tr",
                "25",
                "-o",
                str(tmp_path / "t1.nii.gz"),
            ],
        )
        assert result.exit_code != 0
        assert "--fa" in result.output

    def test_vfa_requires_tr(self, tmp_path: Path) -> None:
        """--method vfa without --tr is a usage error."""
        source = _write(tmp_path / "vfa.nii.gz", _vfa_volume(np.ones((1, 1, 1))))
        result = CliRunner().invoke(
            cli,
            [
                "relaxometry",
                "t1",
                str(source),
                "--method",
                "vfa",
                "--fa",
                "2,5,10,16",
                "-o",
                str(tmp_path / "t1.nii.gz"),
            ],
        )
        assert result.exit_code != 0
        assert "--tr" in result.output

    def test_ir_still_requires_ti(self, tmp_path: Path) -> None:
        """Non-VFA methods still need --ti, and reject --fa."""
        source = _write(tmp_path / "ir.nii.gz", np.ones((1, 1, 1, 4)))
        out = str(tmp_path / "t1.nii.gz")
        missing = CliRunner().invoke(
            cli, ["relaxometry", "t1", str(source), "--tr", "5000", "-o", out]
        )
        assert missing.exit_code != 0
        assert "--ti" in missing.output
        wrong = CliRunner().invoke(
            cli,
            [
                "relaxometry",
                "t1",
                str(source),
                "--ti",
                "100,500,1000,2000",
                "--tr",
                "5000",
                "--fa",
                "2,5,10,16",
                "-o",
                out,
            ],
        )
        assert wrong.exit_code != 0
        assert "vfa" in wrong.output


class TestT1VFAB1Checks:
    """Checks on the B1 map options."""

    def _vfa(self, tmp_path: Path) -> Path:
        return _write(tmp_path / "vfa.nii.gz", _vfa_volume(np.ones((1, 2, 2))))

    def test_b1_scale_without_b1_is_refused(self, tmp_path: Path) -> None:
        """--b1-scale on its own is a usage error."""
        result = CliRunner().invoke(
            cli,
            [
                "relaxometry",
                "t1",
                str(self._vfa(tmp_path)),
                "--method",
                "vfa",
                "--fa",
                "2,5,10,16",
                "--tr",
                "25",
                "--b1-scale",
                "0.01",
                "-o",
                str(tmp_path / "t1.nii.gz"),
            ],
        )
        assert result.exit_code != 0
        assert "--b1-scale" in result.output

    def test_b1_on_a_different_grid_is_refused(self, tmp_path: Path) -> None:
        """A B1 map with a different affine is an error, even with the same shape."""
        affine = np.eye(4)
        affine[0, 3] = 5.0
        b1_file = tmp_path / "b1.nii.gz"
        nib.save(nib.Nifti1Image(np.ones((1, 2, 2), np.float32), affine), str(b1_file))
        result = CliRunner().invoke(
            cli,
            [
                "relaxometry",
                "t1",
                str(self._vfa(tmp_path)),
                "--method",
                "vfa",
                "--fa",
                "2,5,10,16",
                "--tr",
                "25",
                "--b1",
                str(b1_file),
                "-o",
                str(tmp_path / "t1.nii.gz"),
            ],
        )
        assert result.exit_code != 0

    def test_percent_map_without_scale_warns(self, tmp_path: Path) -> None:
        """A B1 map in percent passed without --b1-scale prints a units warning."""
        b1_file = _write(tmp_path / "b1.nii.gz", np.full((1, 2, 2), 100.0))
        result = CliRunner().invoke(
            cli,
            [
                "relaxometry",
                "t1",
                str(self._vfa(tmp_path)),
                "--method",
                "vfa",
                "--fa",
                "2,5,10,16",
                "--tr",
                "25",
                "--b1",
                str(b1_file),
                "-o",
                str(tmp_path / "t1.nii.gz"),
            ],
        )
        assert "median B1" in result.output
