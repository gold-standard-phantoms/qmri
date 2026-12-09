"""Tests for variable flip angle (DESPOT1) T1 fitting."""

import numpy as np
import pytest
from numpy.testing import assert_allclose
from qmri.relaxometry import t1

FA = np.array([2.0, 5.0, 10.0, 16.0])
TR = 0.025


class TestSignalVFA:
    """Tests for the spoiled gradient echo signal model."""

    def test_matches_ernst_equation(self) -> None:
        """Signal equals the closed-form Ernst equation at each angle."""
        m0, t1_true = 1000.0, 1.2
        signal = t1.signal_vfa(m0, t1_true, FA, TR)
        e1 = np.exp(-TR / t1_true)
        a = np.deg2rad(FA)
        expected = m0 * np.sin(a) * (1 - e1) / (1 - e1 * np.cos(a))
        assert_allclose(signal, expected, rtol=1e-12)

    def test_peak_at_ernst_angle(self) -> None:
        """The signal peaks at the Ernst angle arccos(E1)."""
        t1_true = 0.8
        angles = np.linspace(0.5, 40.0, 4000)
        signal = t1.signal_vfa(1.0, t1_true, angles, TR)
        ernst = np.rad2deg(np.arccos(np.exp(-TR / t1_true)))
        assert abs(angles[np.argmax(signal)] - ernst) < 0.05

    def test_b1_scales_the_flip_angle(self) -> None:
        """b1 = k is the same as nominal angles multiplied by k."""
        assert_allclose(
            t1.signal_vfa(1.0, 1.0, FA, TR, b1=0.9),
            t1.signal_vfa(1.0, 1.0, FA * 0.9, TR),
        )


class TestFitVFA:
    """Tests for fit_vfa."""

    @pytest.mark.parametrize("t1_true", [0.15, 0.4, 0.9, 1.5, 2.3])
    @pytest.mark.parametrize("method", ["nlls", "linear"])
    def test_recovers_t1_noise_free(self, t1_true: float, method: str) -> None:
        """Both methods recover T1 and M0 exactly from noise-free data."""
        signal = t1.signal_vfa(500.0, t1_true, FA, TR)
        result = t1.fit_vfa(signal, FA, TR, method=method)  # type: ignore[arg-type]
        assert_allclose(result.t1, t1_true, rtol=1e-6)
        assert_allclose(result.m0, 500.0, rtol=1e-6)

    def test_b1_correction_recovers_truth(self) -> None:
        """Data acquired at 90 % of the nominal flip angle are corrected by b1=0.9."""
        signal = t1.signal_vfa(1000.0, 1.0, FA, TR, b1=0.9)
        corrected = t1.fit_vfa(signal, FA, TR, b1=0.9)
        assert_allclose(corrected.t1, 1.0, rtol=1e-6)

    def test_uncorrected_under_rotation_lowers_t1_by_b1_squared(self) -> None:
        """Keenan et al. 2021: a 10 % under-rotation lowers VFA T1 by about 20 %.

        In the small-angle, TR << T1 limit the apparent T1 is exactly b1**2 * T1.
        """
        for t1_true in (0.5, 1.0, 2.0):
            signal = t1.signal_vfa(1000.0, t1_true, FA, TR, b1=0.9)
            apparent = float(t1.fit_vfa(signal, FA, TR).t1)
            assert_allclose(apparent / t1_true, 0.81, atol=0.015)

    def test_noisy_fit_is_unbiased_on_average(self) -> None:
        """At SNR ~ 200 the median of many NLLS fits is within 1 % of truth."""
        rng = np.random.default_rng(0)
        clean = t1.signal_vfa(1000.0, 1.0, FA, TR)
        noise = clean.max() / 200
        noisy = clean + rng.normal(0, noise, size=(400, len(FA)))
        result = t1.fit_vfa(noisy, FA, TR)
        assert abs(np.median(result.t1) - 1.0) < 0.01

    def test_map_with_mask_and_b1_map(self) -> None:
        """Voxel-wise fit: masked voxels stay zero; b1 maps apply per voxel."""
        t1_map = np.array([[0.5, 1.0], [1.5, 2.0]])
        b1_map = np.array([[0.9, 1.0], [1.1, 1.0]])
        signal = t1.signal_vfa(1000.0, t1_map[..., None], FA, TR, b1=b1_map[..., None])
        mask = np.array([[True, True], [True, False]])
        result = t1.fit_vfa(signal, FA, TR, b1=b1_map, mask=mask)
        assert_allclose(result.t1[mask], t1_map[mask], rtol=1e-5)
        assert result.t1[1, 1] == 0.0

    def test_dispatch_through_fit(self) -> None:
        """t1.fit(method='vfa') routes to fit_vfa."""
        signal = t1.signal_vfa(1000.0, 1.2, FA, TR)
        result = t1.fit(signal, FA, method="vfa", repetition_times=TR)
        assert isinstance(result, t1.T1VFAResult)
        assert_allclose(result.t1, 1.2, rtol=1e-6)

    def test_rejects_mismatched_angles(self) -> None:
        """A flip-angle count that does not match the signal is an error."""
        with pytest.raises(ValueError, match="flip angles"):
            t1.fit_vfa(np.ones(3), FA, TR)

    def test_rejects_single_angle(self) -> None:
        """One distinct flip angle cannot determine T1."""
        with pytest.raises(ValueError, match="two distinct"):
            t1.fit_vfa(np.ones(2), np.array([5.0, 5.0]), TR)

    def test_dispatch_requires_tr(self) -> None:
        """method='vfa' needs a repetition time."""
        with pytest.raises(ValueError, match="repetition_times"):
            t1.fit(np.ones(4), FA, method="vfa")


class TestOptimalFlipAngles:
    """Tests for Deoni et al. 2003's optimal two-angle DESPOT1 pair."""

    def test_deoni_figure_1a(self) -> None:
        """TR 800 ms, T1 1000 ms: Deoni 2003 Fig. 1a gives 29 and 112 degrees."""
        low, high = t1.optimal_flip_angles(1.0, 0.8)
        assert (round(low), round(high)) == (29, 112)

    def test_deoni_figure_1b(self) -> None:
        """TR 5 ms, T1 1000 ms: Fig. 1b reads 3 and 13 degrees off a contour plot.

        Eq. 11 gives 2.4 and 13.7 degrees; the plot was read at whole degrees, so
        agreement within one degree is what the paper supports.
        """
        low, high = t1.optimal_flip_angles(1.0, 0.005)
        assert_allclose([low, high], [3.0, 13.0], atol=1.0)

    def test_both_signals_are_the_requested_fraction_of_ernst(self) -> None:
        """S(low) = S(high) = 0.71 S(Ernst)."""
        t1_true, tr = 0.8, 0.015
        low, high = t1.optimal_flip_angles(t1_true, tr)
        ernst = np.rad2deg(np.arccos(np.exp(-tr / t1_true)))
        s = t1.signal_vfa(1.0, t1_true, np.array([low, high, ernst]), tr)
        assert_allclose(s[:2] / s[2], 0.71, rtol=1e-9)

    def test_fraction_one_gives_the_ernst_angle(self) -> None:
        """With f = 1 both angles are the Ernst angle."""
        low, high = t1.optimal_flip_angles(1.0, 0.02, signal_fraction=1.0)
        ernst = np.rad2deg(np.arccos(np.exp(-0.02 / 1.0)))
        assert_allclose([low, high], [ernst, ernst], rtol=1e-9)

    def test_rejects_bad_fraction(self) -> None:
        """Fractions outside (0, 1] are rejected."""
        with pytest.raises(ValueError, match="signal_fraction"):
            t1.optimal_flip_angles(1.0, 0.02, signal_fraction=1.2)
