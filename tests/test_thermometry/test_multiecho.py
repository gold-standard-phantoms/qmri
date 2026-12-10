"""Tests for multi-echo dual-resonance thermometry module."""

import numpy as np
import pytest
from numpy.testing import assert_allclose
from qmri.errors.metrics import r_squared as calculate_r_squared
from qmri.thermometry import multiecho

# Constants used in tests
GAMMA_H = 42.577_478_92e6  # Hz/T, same as in qmri.constants


class TestThermometrySignalModel:
    """Tests for the dual-resonance signal model."""

    def test_signal_model_at_t_zero(self) -> None:
        """Test signal at t=0 equals sum of amplitudes (with phase)."""
        t = np.array([0.0])
        amplitude_1 = 1.0
        amplitude_2 = 0.5
        r2star_1 = 50.0
        r2star_2 = 100.0
        df = 200.0
        dphi_deg = 0.0  # Zero phase offset

        signal = multiecho.thermometry_signal_model(
            t, amplitude_1, amplitude_2, r2star_1, r2star_2, df, dphi_deg
        )

        # At t=0 with dphi=0: S = sqrt(A1^2 + A2^2 + 2*A1*A2) = A1 + A2
        expected = amplitude_1 + amplitude_2
        assert_allclose(signal[0], expected, rtol=1e-10)

    def test_signal_model_at_t_zero_with_phase(self) -> None:
        """Test signal at t=0 with non-zero phase offset."""
        t = np.array([0.0])
        amplitude_1 = 1.0
        amplitude_2 = 0.5
        r2star_1 = 50.0
        r2star_2 = 100.0
        df = 200.0
        dphi_deg = 90.0  # 90 degree phase offset

        signal = multiecho.thermometry_signal_model(
            t, amplitude_1, amplitude_2, r2star_1, r2star_2, df, dphi_deg
        )

        # At t=0 with dphi=90: cos(pi/2) = 0, so S = sqrt(A1^2 + A2^2)
        expected = np.sqrt(amplitude_1**2 + amplitude_2**2)
        assert_allclose(signal[0], expected, rtol=1e-10)

    def test_signal_model_decay(self) -> None:
        """Test that signal decays with time due to R2* relaxation."""
        t = np.linspace(0.001, 0.050, 50)
        signal = multiecho.thermometry_signal_model(
            t,
            amplitude_1=1.0,
            amplitude_2=0.5,
            r2star_1=50.0,
            r2star_2=100.0,
            df=200.0,
            dphi_deg=45.0,
        )

        # Signal should generally decay
        assert signal[-1] < signal[0]

    def test_signal_model_oscillation(self) -> None:
        """Test that signal oscillates due to frequency difference."""
        # Use high df to see oscillation
        t = np.linspace(0.001, 0.020, 100)
        signal = multiecho.thermometry_signal_model(
            t,
            amplitude_1=1.0,
            amplitude_2=1.0,
            r2star_1=10.0,  # Low R2* to preserve oscillation
            r2star_2=10.0,
            df=100.0,  # 100 Hz -> 10ms period
            dphi_deg=0.0,
        )

        # Find local maxima
        diff = np.diff(signal)
        maxima_indices = np.where((diff[:-1] > 0) & (diff[1:] < 0))[0] + 1
        assert len(maxima_indices) > 0  # Should have oscillation peaks

    def test_signal_model_non_negative(self) -> None:
        """Test that signal is always non-negative."""
        t = np.linspace(0.001, 0.050, 100)
        signal = multiecho.thermometry_signal_model(
            t,
            amplitude_1=1.0,
            amplitude_2=0.5,
            r2star_1=50.0,
            r2star_2=100.0,
            df=200.0,
            dphi_deg=45.0,
        )
        assert np.all(signal >= 0)

    def test_signal_model_array_df(self) -> None:
        """Test signal model with array-valued df."""
        t = np.array([0.010])
        df_array = np.array([100.0, 150.0, 200.0])

        # df can be broadcast
        signals = multiecho.thermometry_signal_model(
            t,
            amplitude_1=1.0,
            amplitude_2=0.5,
            r2star_1=50.0,
            r2star_2=100.0,
            df=df_array,
            dphi_deg=0.0,
        )
        assert signals.shape == (3,)


class TestTemperatureConversion:
    """Tests for temperature-frequency conversion functions."""

    def test_df_from_temperature_basic(self) -> None:
        """Test basic frequency calculation from temperature."""
        temperature = 37.0  # Body temperature
        b0 = 3.0

        df = multiecho.calculate_df_from_temperature(temperature, b0)

        # df should be positive for temperatures below 193.35
        assert df > 0

    def test_temperature_from_df_basic(self) -> None:
        """Test basic temperature calculation from frequency."""
        df = 200.0  # Hz
        b0 = 3.0

        temperature = multiecho.calculate_temperature_from_df(df, b0)

        # Temperature should be below 193.35 for positive df
        assert temperature < 193.35

    def test_roundtrip_temperature_df_temperature(self) -> None:
        """Test roundtrip: temperature -> df -> temperature."""
        original_temp = 25.0
        b0 = 3.0

        df = multiecho.calculate_df_from_temperature(original_temp, b0)
        recovered_temp = multiecho.calculate_temperature_from_df(df, b0)

        assert_allclose(recovered_temp, original_temp, rtol=1e-10)

    def test_roundtrip_different_temperatures(self) -> None:
        """Test roundtrip for various temperatures."""
        temperatures = np.array([15.0, 20.0, 25.0, 30.0, 37.0, 50.0])
        b0 = 3.0

        for temp in temperatures:
            df = multiecho.calculate_df_from_temperature(temp, b0)
            recovered = multiecho.calculate_temperature_from_df(df, b0)
            assert_allclose(recovered, temp, rtol=1e-10)

    def test_roundtrip_different_field_strengths(self) -> None:
        """Test roundtrip at different field strengths."""
        temperature = 25.0
        field_strengths = [1.5, 3.0, 7.0, 9.4]

        for b0 in field_strengths:
            df = multiecho.calculate_df_from_temperature(temperature, b0)
            recovered = multiecho.calculate_temperature_from_df(df, b0)
            assert_allclose(recovered, temperature, rtol=1e-10)

    def test_df_scales_with_field(self) -> None:
        """Test that df scales linearly with field strength."""
        temperature = 25.0

        df_1p5t = multiecho.calculate_df_from_temperature(temperature, 1.5)
        df_3t = multiecho.calculate_df_from_temperature(temperature, 3.0)

        assert_allclose(df_3t, 2 * df_1p5t, rtol=1e-10)

    def test_temperature_from_negative_df(self) -> None:
        """Test temperature from negative df (uses absolute value)."""
        b0 = 3.0
        df_pos = 200.0
        df_neg = -200.0

        temp_pos = multiecho.calculate_temperature_from_df(df_pos, b0)
        temp_neg = multiecho.calculate_temperature_from_df(df_neg, b0)

        # Both should give same temperature (uses |df|)
        assert_allclose(temp_pos, temp_neg, rtol=1e-10)

    def test_temperature_array_input(self) -> None:
        """Test temperature conversion with array input."""
        temperatures = np.array([20.0, 25.0, 30.0])
        b0 = 3.0

        df_array = multiecho.calculate_df_from_temperature(temperatures, b0)
        assert df_array.shape == (3,)

        recovered = multiecho.calculate_temperature_from_df(df_array, b0)
        assert_allclose(recovered, temperatures, rtol=1e-10)


class TestTemperatureUncertainty:
    """Tests for temperature uncertainty calculation."""

    def test_uncertainty_basic(self) -> None:
        """Test basic uncertainty calculation."""
        df_uncertainty = 1.0  # 1 Hz
        b0 = 3.0

        temp_uncertainty = multiecho.calculate_temperature_uncertainty(
            df_uncertainty, b0
        )

        # Should be positive
        assert temp_uncertainty > 0

    def test_uncertainty_scales_with_df_uncertainty(self) -> None:
        """Test that temperature uncertainty scales with df uncertainty."""
        b0 = 3.0

        uncert_1hz = multiecho.calculate_temperature_uncertainty(1.0, b0)
        uncert_2hz = multiecho.calculate_temperature_uncertainty(2.0, b0)

        assert_allclose(uncert_2hz, 2 * uncert_1hz, rtol=1e-10)

    def test_uncertainty_inversely_proportional_to_field(self) -> None:
        """Test that uncertainty is inversely proportional to field strength."""
        df_uncertainty = 1.0

        uncert_1p5t = multiecho.calculate_temperature_uncertainty(df_uncertainty, 1.5)
        uncert_3t = multiecho.calculate_temperature_uncertainty(df_uncertainty, 3.0)

        assert_allclose(uncert_1p5t, 2 * uncert_3t, rtol=1e-10)

    def test_uncertainty_formula(self) -> None:
        """Test uncertainty matches expected formula."""
        df_uncertainty = 1.0
        b0 = 3.0

        temp_uncertainty = multiecho.calculate_temperature_uncertainty(
            df_uncertainty, b0
        )

        # Expected: u(T) = 1.02e8 * u(df) / (gamma * B0)
        expected = (1.02e8 * df_uncertainty) / (GAMMA_H * b0)
        assert_allclose(temp_uncertainty, expected, rtol=1e-10)


class TestLeastSquaresFit:
    """Tests for the least squares fitting function."""

    def test_fit_ideal_data(self) -> None:
        """Test fitting on ideal (noise-free) data."""
        # Generate synthetic data
        echo_times = np.linspace(0.001, 0.024, 24)
        true_params = [1.0, 0.5, 50.0, 100.0, 200.0, 45.0]
        signal = multiecho.thermometry_signal_model(echo_times, *true_params)

        # Initial guess
        initial_guess = [0.8, 0.4, 40.0, 80.0, 180.0, 30.0]

        popt, pcov, r_squared = multiecho.lsq_fit_thermometry_signal_model(
            echo_times, signal, initial_guess
        )

        # Should recover parameters well
        assert_allclose(popt, true_params, rtol=1e-3)
        assert r_squared > 0.999

    def test_fit_noisy_data(self) -> None:
        """Test fitting on noisy data."""
        rng = np.random.default_rng(42)
        echo_times = np.linspace(0.001, 0.024, 24)
        true_params = [1.0, 0.5, 50.0, 100.0, 200.0, 45.0]
        signal_clean = multiecho.thermometry_signal_model(echo_times, *true_params)
        signal_noisy = signal_clean + rng.normal(0, 0.02, signal_clean.shape)

        initial_guess = [0.8, 0.4, 40.0, 80.0, 180.0, 30.0]

        popt, pcov, r_squared = multiecho.lsq_fit_thermometry_signal_model(
            echo_times, signal_noisy, initial_guess
        )

        # Should still get reasonable fit
        assert r_squared > 0.95
        # df (index 4) should be close to true value
        assert_allclose(popt[4], true_params[4], rtol=0.1)

    def test_fit_returns_covariance(self) -> None:
        """Test that fit returns covariance matrix."""
        echo_times = np.linspace(0.001, 0.024, 24)
        true_params = [1.0, 0.5, 50.0, 100.0, 200.0, 45.0]
        signal = multiecho.thermometry_signal_model(echo_times, *true_params)
        initial_guess = [0.8, 0.4, 40.0, 80.0, 180.0, 30.0]

        popt, pcov, r_squared = multiecho.lsq_fit_thermometry_signal_model(
            echo_times, signal, initial_guess
        )

        assert pcov.shape == (6, 6)
        # Diagonal elements should be non-negative (variances)
        assert np.all(np.diag(pcov) >= 0)

    def test_fit_poor_data_returns_nan(self) -> None:
        """Test that fit returns NaN for unconvergable data."""
        # Random data that doesn't match the model should give poor fit
        rng = np.random.default_rng(123)
        echo_times = np.linspace(0.001, 0.024, 24)
        signal = rng.uniform(0.1, 1.0, size=24)  # Random noise, not a real signal
        initial_guess = [0.8, 0.4, 40.0, 80.0, 180.0, 30.0]

        popt, pcov, r_squared = multiecho.lsq_fit_thermometry_signal_model(
            echo_times, signal, initial_guess
        )

        # Random data should give a poor fit (low R²)
        # Note: may not always be NaN since curve_fit may converge to some solution
        assert np.all(np.isnan(popt)) or r_squared < 0.9


class TestFitMultiechoThermometry:
    """Tests for the main fitting function."""

    def test_fit_single_method(self) -> None:
        """Test single fit method."""
        b0 = 3.0
        temperature_true = 25.0
        df_true = multiecho.calculate_df_from_temperature(temperature_true, b0)

        echo_times = np.linspace(0.001, 0.024, 24)
        signal = multiecho.thermometry_signal_model(
            echo_times, 1.0, 0.5, 50.0, 100.0, df_true, 45.0
        )

        result = multiecho.fit_multiecho_thermometry(
            signal, echo_times, b0, method="single"
        )

        assert_allclose(result.temperature, temperature_true, rtol=0.01)
        assert result.r_squared > 0.99
        assert result.n_bootstrap is None

    def test_fit_bootstrap_method(self) -> None:
        """Test bootstrap fit method returns valid structure.

        The bootstrap resamples residuals at the fixed echo times; the
        statistical behaviour is tested in TestResidualBootstrap.
        """
        b0 = 3.0
        temperature_true = 25.0
        df_true = multiecho.calculate_df_from_temperature(temperature_true, b0)

        echo_times = np.linspace(0.001, 0.024, 24)
        signal = multiecho.thermometry_signal_model(
            echo_times, 1.0, 0.5, 50.0, 100.0, df_true, 45.0
        )

        result = multiecho.fit_multiecho_thermometry(
            signal, echo_times, b0, method="bootstrap", n_bootstrap=20
        )

        # Bootstrap should return valid structure
        assert result.n_bootstrap == 20
        assert not np.isnan(result.temperature) or result.r_squared < 0.9
        assert result.temperature_uncertainty >= 0 or np.isnan(result.temperature)

    def test_fit_different_temperatures(self) -> None:
        """Test fitting at different temperatures."""
        b0 = 3.0
        echo_times = np.linspace(0.001, 0.024, 24)

        for temp_true in [15.0, 25.0, 35.0, 45.0]:
            df_true = multiecho.calculate_df_from_temperature(temp_true, b0)
            signal = multiecho.thermometry_signal_model(
                echo_times, 1.0, 0.5, 50.0, 100.0, df_true, 45.0
            )

            result = multiecho.fit_multiecho_thermometry(
                signal, echo_times, b0, method="single"
            )

            assert_allclose(result.temperature, temp_true, rtol=0.01)

    def test_fit_mismatched_lengths_raises(self) -> None:
        """Test that mismatched signal/echo_times raises ValueError."""
        signal = np.array([1.0, 0.9, 0.8])
        echo_times = np.array([0.001, 0.002])  # Different length

        with pytest.raises(ValueError, match="must match"):
            multiecho.fit_multiecho_thermometry(signal, echo_times, 3.0)

    def test_fit_result_attributes(self) -> None:
        """Test that result has all expected attributes."""
        b0 = 3.0
        echo_times = np.linspace(0.001, 0.024, 24)
        df = multiecho.calculate_df_from_temperature(25.0, b0)
        signal = multiecho.thermometry_signal_model(
            echo_times, 1.0, 0.5, 50.0, 100.0, df, 45.0
        )

        result = multiecho.fit_multiecho_thermometry(signal, echo_times, b0)

        assert hasattr(result, "temperature")
        assert hasattr(result, "temperature_uncertainty")
        assert hasattr(result, "df")
        assert hasattr(result, "r_squared")
        assert hasattr(result, "fitted_params")
        assert hasattr(result, "n_bootstrap")

    def test_fit_noisy_data(self) -> None:
        """Test fitting with noisy data."""
        rng = np.random.default_rng(42)
        b0 = 3.0
        temperature_true = 25.0
        df_true = multiecho.calculate_df_from_temperature(temperature_true, b0)

        echo_times = np.linspace(0.001, 0.024, 24)
        signal_clean = multiecho.thermometry_signal_model(
            echo_times, 1.0, 0.5, 50.0, 100.0, df_true, 45.0
        )
        signal_noisy = signal_clean + rng.normal(0, 0.02, signal_clean.shape)

        result = multiecho.fit_multiecho_thermometry(
            signal_noisy, echo_times, b0, method="single"
        )

        # Should still be within ~1 degree
        assert abs(result.temperature - temperature_true) < 1.0
        assert result.r_squared > 0.9


class TestMultiEchoResult:
    """Tests for MultiEchoResult dataclass."""

    def test_result_frozen(self) -> None:
        """Test that MultiEchoResult is immutable."""
        result = multiecho.MultiEchoResult(
            temperature=25.0,
            temperature_uncertainty=0.1,
            df=200.0,
            r_squared=0.99,
            fitted_params=np.array([1.0, 0.5, 50.0, 100.0, 200.0, 45.0]),
            n_bootstrap=None,
        )
        with pytest.raises(AttributeError):
            result.temperature = 30.0  # type: ignore[misc]

    def test_result_attributes(self) -> None:
        """Test MultiEchoResult attributes."""
        params = np.array([1.0, 0.5, 50.0, 100.0, 200.0, 45.0])
        result = multiecho.MultiEchoResult(
            temperature=25.0,
            temperature_uncertainty=0.1,
            df=200.0,
            r_squared=0.99,
            fitted_params=params,
            n_bootstrap=100,
        )
        assert result.temperature == 25.0
        assert result.temperature_uncertainty == 0.1
        assert result.df == 200.0
        assert result.r_squared == 0.99
        assert_allclose(result.fitted_params, params)
        assert result.n_bootstrap == 100


class TestConstants:
    """Tests for module constants."""

    def test_r_squared_threshold(self) -> None:
        """Test R-squared threshold value."""
        assert multiecho.R_SQUARED_THRESHOLD == 0.9

    def test_random_seed(self) -> None:
        """Test random seed is defined."""
        assert isinstance(multiecho.RANDOM_SEED, int)

    def test_bootstrap_reproducibility(self) -> None:
        """Test that bootstrap results are reproducible."""
        b0 = 3.0
        echo_times = np.linspace(0.001, 0.024, 24)
        df = multiecho.calculate_df_from_temperature(25.0, b0)
        signal = multiecho.thermometry_signal_model(
            echo_times, 1.0, 0.5, 50.0, 100.0, df, 45.0
        )

        result1 = multiecho.fit_multiecho_thermometry(
            signal, echo_times, b0, method="bootstrap", n_bootstrap=10
        )
        result2 = multiecho.fit_multiecho_thermometry(
            signal, echo_times, b0, method="bootstrap", n_bootstrap=10
        )

        # With fixed seed, results should be identical
        assert_allclose(result1.temperature, result2.temperature)


class TestIntegration:
    """Integration tests for the complete thermometry workflow."""

    def test_ethylene_glycol_phantom_workflow(self) -> None:
        """Test complete workflow for ethylene glycol phantom thermometry."""
        # Simulate a phantom at room temperature
        b0 = 3.0
        true_temperature = 22.0  # Room temperature

        # Generate realistic echo times (24 echoes from 1-24 ms)
        echo_times = np.linspace(0.001, 0.024, 24)

        # Calculate expected frequency difference
        df_expected = multiecho.calculate_df_from_temperature(true_temperature, b0)

        # Generate signal with realistic parameters
        signal = multiecho.thermometry_signal_model(
            echo_times,
            amplitude_1=1.0,
            amplitude_2=0.5,
            r2star_1=30.0,  # Typical R2* values for phantom
            r2star_2=40.0,
            df=df_expected,
            dphi_deg=0.0,
        )

        # Fit the model
        result = multiecho.fit_multiecho_thermometry(
            signal, echo_times, b0, method="single"
        )

        # Verify temperature recovery
        assert_allclose(result.temperature, true_temperature, atol=0.5)
        assert result.r_squared > 0.99

    def test_temperature_range_validation(self) -> None:
        """Test that the method works across typical temperature range."""
        b0 = 3.0
        echo_times = np.linspace(0.001, 0.024, 24)

        # Test temperatures from cold to warm (typical phantom range)
        temperatures = [10.0, 20.0, 30.0, 40.0, 50.0]

        for temp in temperatures:
            df = multiecho.calculate_df_from_temperature(temp, b0)
            signal = multiecho.thermometry_signal_model(
                echo_times, 1.0, 0.5, 30.0, 40.0, df, 0.0
            )
            result = multiecho.fit_multiecho_thermometry(
                signal, echo_times, b0, method="single"
            )
            assert_allclose(result.temperature, temp, atol=0.5)


class TestDfInitStrategies:
    """Tests for the frequency starting-condition strategies (df_init)."""

    def test_all_strategies_recover_warm_temperature(self) -> None:
        """At a warm temperature every strategy recovers the temperature."""
        b0 = 3.0
        echo_times = np.linspace(0.001, 0.024, 24)
        temp = 40.0
        df = multiecho.calculate_df_from_temperature(temp, b0)
        signal = multiecho.thermometry_signal_model(
            echo_times, 1.0, 0.5, 30.0, 40.0, df, 0.0
        )
        for df_init in ("fixed", "lombscargle", "multistart"):
            result = multiecho.fit_multiecho_thermometry(
                signal, echo_times, b0, method="single", df_init=df_init
            )
            assert_allclose(result.temperature, temp, atol=0.5)

    def test_multistart_recovers_cold_temperature(self) -> None:
        """At 10 °C the data-driven starts recover the temperature.

        Whether the single fixed start falls into an aliased basin depends on the
        optimiser's path, which changes between SciPy releases (on SciPy 1.15 it
        aliases at 5, 17.5 and 42.5 °C on this grid, on 1.18 nowhere), so the
        test asserts only what multistart guarantees: the right answer, and a fit
        at least as good as the fixed start's.
        """
        b0 = 3.0
        echo_times = np.linspace(0.001, 0.024, 24)
        temp = 10.0
        df = multiecho.calculate_df_from_temperature(temp, b0)
        signal = multiecho.thermometry_signal_model(
            echo_times, 1.0, 0.5, 30.0, 40.0, df, 0.0
        )

        fixed = multiecho.fit_multiecho_thermometry(
            signal, echo_times, b0, method="single", df_init="fixed"
        )
        multistart = multiecho.fit_multiecho_thermometry(
            signal, echo_times, b0, method="single", df_init="multistart"
        )
        lombscargle = multiecho.fit_multiecho_thermometry(
            signal, echo_times, b0, method="single", df_init="lombscargle"
        )

        assert_allclose(multistart.temperature, temp, atol=0.5)
        assert_allclose(lombscargle.temperature, temp, atol=0.5)
        # Multistart never returns a worse fit than the fixed start.
        assert multistart.r_squared >= fixed.r_squared - 1e-12

    def test_multistart_includes_the_fixed_start(self) -> None:
        """Multistart tries the fixed default as well as the data-driven estimate."""
        b0 = 3.0
        echo_times = np.linspace(0.001, 0.024, 24)
        df = multiecho.calculate_df_from_temperature(10.0, b0)
        signal = multiecho.thermometry_signal_model(
            echo_times, 1.0, 0.5, 30.0, 40.0, df, 0.0
        )
        fixed = multiecho._df_start_values(echo_times, signal, "fixed")
        multistart = multiecho._df_start_values(echo_times, signal, "multistart")
        assert fixed == [multiecho._DEFAULT_DF_GUESS]
        assert any(abs(g - multiecho._DEFAULT_DF_GUESS) <= 1.0 for g in multistart)
        assert len(multistart) == 2

    def test_df_init_threads_through_image_fit(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """df_init is honoured by the segmentation-driven image fit."""
        b0 = 3.0
        echo_times = np.linspace(0.001, 0.024, 24)
        signal, segmentation = _make_segmented_volume({1: 10.0}, echo_times, b0)

        seen: list[str] = []
        original = multiecho._df_start_values

        def spy(
            times: np.ndarray,
            values: np.ndarray,
            df_init: multiecho.DfInitMethod,
            df_bounds: tuple[float, float] | None = None,
        ) -> list[float]:
            seen.append(df_init)
            return original(times, values, df_init, df_bounds=df_bounds)

        monkeypatch.setattr(multiecho, "_df_start_values", spy)
        for df_init in ("fixed", "multistart"):
            seen.clear()
            _, results = multiecho.fit_multiecho_thermometry_image(
                signal,
                segmentation,
                echo_times,
                b0,
                method="regionwise",
                df_init=df_init,  # type: ignore[arg-type]
            )
            assert seen and set(seen) == {df_init}
            if df_init == "multistart":
                assert_allclose(results[0].temperature, 10.0, atol=0.5)


def _make_region_signal(
    temperature: float, echo_times: np.ndarray, b0: float
) -> np.ndarray:
    """Return the dual-resonance signal for a given temperature."""
    df = multiecho.calculate_df_from_temperature(temperature, b0)
    return multiecho.thermometry_signal_model(echo_times, 1.0, 0.5, 30.0, 40.0, df, 0.0)


def _make_segmented_volume(
    region_temperatures: dict[int, float],
    echo_times: np.ndarray,
    b0: float,
    shape: tuple[int, int, int] = (4, 4, 2),
) -> tuple[np.ndarray, np.ndarray]:
    """Build a 4D signal volume and a 3D segmentation with known temperatures.

    Voxels are split across the supplied region labels in raster order; any
    remaining voxels are left as background (label 0).
    """
    n_echoes = echo_times.shape[0]
    signal = np.zeros((*shape, n_echoes), dtype=np.float64)
    segmentation = np.zeros(shape, dtype=np.int16)

    flat_indices = list(np.ndindex(shape))
    labels = list(region_temperatures)
    chunk = len(flat_indices) // (len(labels) + 1)  # leave a background chunk
    for label_index, label in enumerate(labels):
        region_signal = _make_region_signal(region_temperatures[label], echo_times, b0)
        start = label_index * chunk
        for i, j, k in flat_indices[start : start + chunk]:
            segmentation[i, j, k] = label
            signal[i, j, k, :] = region_signal
    return signal, segmentation


class TestFitMultiEchoThermometryImage:
    """Tests for segmentation-driven multi-echo thermometry image fitting."""

    def test_regionwise_recovers_region_temperatures(self) -> None:
        """Region-wise fitting recovers per-region temperatures."""
        b0 = 3.0
        echo_times = np.linspace(0.001, 0.024, 24)
        region_temperatures = {1: 20.0, 2: 40.0}
        signal, segmentation = _make_segmented_volume(
            region_temperatures, echo_times, b0
        )

        temperature_map, results = multiecho.fit_multiecho_thermometry_image(
            signal, segmentation, echo_times, b0, method="regionwise"
        )

        assert temperature_map.shape == segmentation.shape
        assert {r.region_id for r in results} == {1, 2}
        for region in results:
            assert_allclose(
                region.temperature, region_temperatures[region.region_id], atol=0.5
            )
            # Every voxel in the region gets the region temperature.
            region_voxels = temperature_map[segmentation == region.region_id]
            assert_allclose(region_voxels, region.temperature, atol=1e-9)
        # Background stays at zero.
        assert_allclose(temperature_map[segmentation == 0], 0.0)

    def test_voxelwise_recovers_region_temperatures(self) -> None:
        """Voxel-wise fitting recovers per-region temperatures."""
        b0 = 3.0
        echo_times = np.linspace(0.001, 0.024, 24)
        region_temperatures = {1: 25.0, 2: 45.0}
        signal, segmentation = _make_segmented_volume(
            region_temperatures, echo_times, b0
        )

        _, results = multiecho.fit_multiecho_thermometry_image(
            signal, segmentation, echo_times, b0, method="voxelwise"
        )

        for region in results:
            assert region.region_size == int(np.sum(segmentation == region.region_id))
            assert region.temperature_values.shape == (region.region_size,)
            assert_allclose(
                region.temperature, region_temperatures[region.region_id], atol=0.5
            )

    def test_regionwise_bootstrap_recovers_temperature(self) -> None:
        """Bootstrap region-wise fitting recovers temperatures with uncertainty."""
        b0 = 3.0
        echo_times = np.linspace(0.001, 0.024, 24)
        region_temperatures = {1: 30.0}
        signal, segmentation = _make_segmented_volume(
            region_temperatures, echo_times, b0
        )

        _, results = multiecho.fit_multiecho_thermometry_image(
            signal,
            segmentation,
            echo_times,
            b0,
            method="regionwise_bootstrap",
            n_bootstrap=20,
        )

        (region,) = results
        assert region.temperature_values.shape == (20,)
        assert_allclose(region.temperature, 30.0, atol=0.5)
        assert region.temperature_uncertainty >= 0.0

    def test_to_dict_is_json_serialisable(self) -> None:
        """RegionThermometryResult.to_dict round-trips through JSON."""
        import json

        b0 = 3.0
        echo_times = np.linspace(0.001, 0.024, 24)
        signal, segmentation = _make_segmented_volume({1: 25.0}, echo_times, b0)

        _, results = multiecho.fit_multiecho_thermometry_image(
            signal, segmentation, echo_times, b0, method="regionwise"
        )

        payload = results[0].to_dict()
        # Should not raise and should preserve the region id.
        restored = json.loads(json.dumps(payload))
        assert restored["id"] == 1

    def test_background_label_is_ignored(self) -> None:
        """An all-background segmentation yields no regions."""
        b0 = 3.0
        echo_times = np.linspace(0.001, 0.024, 24)
        signal = np.zeros((3, 3, 1, echo_times.shape[0]), dtype=np.float64)
        segmentation = np.zeros((3, 3, 1), dtype=np.int16)

        temperature_map, results = multiecho.fit_multiecho_thermometry_image(
            signal, segmentation, echo_times, b0, method="regionwise"
        )

        assert results == []
        assert_allclose(temperature_map, 0.0)

    def test_invalid_dimensions_raise(self) -> None:
        """Inconsistent array shapes raise ValueError."""
        b0 = 3.0
        echo_times = np.linspace(0.001, 0.024, 24)
        signal = np.zeros((4, 4, 2, 24), dtype=np.float64)

        # 2D segmentation.
        with pytest.raises(ValueError, match="segmentation must be 3D"):
            multiecho.fit_multiecho_thermometry_image(
                signal, np.zeros((4, 4)), echo_times, b0
            )
        # Mismatched spatial shape.
        with pytest.raises(ValueError, match="segmentation shape must match"):
            multiecho.fit_multiecho_thermometry_image(
                signal, np.zeros((4, 4, 3)), echo_times, b0
            )
        # Echo-time length mismatch.
        with pytest.raises(ValueError, match="echo_times length"):
            multiecho.fit_multiecho_thermometry_image(
                signal, np.zeros((4, 4, 2)), echo_times[:10], b0
            )

    def test_unknown_method_raises(self) -> None:
        """An unrecognised method raises ValueError."""
        b0 = 3.0
        echo_times = np.linspace(0.001, 0.024, 24)
        signal = np.zeros((2, 2, 1, 24), dtype=np.float64)
        segmentation = np.ones((2, 2, 1), dtype=np.int16)

        with pytest.raises(ValueError, match="Unknown method"):
            multiecho.fit_multiecho_thermometry_image(
                signal,
                segmentation,
                echo_times,
                b0,
                method="nonsense",  # type: ignore[arg-type]
            )


# --- Residual bootstrap and centre-frequency input -------------------------------

# A Siemens "3 T" scanner: ImagingFrequency about 123.2 MHz, B0 about 2.89 T.
SIEMENS_3T_MHZ = 123.2
# 32 echoes at 2.16 ms spacing: the Nyquist frequency of the train is 231 Hz.
ECHO_SPACING_S = 2.16e-3
NEAR_NYQUIST_ECHO_TIMES = 1.0e-3 + ECHO_SPACING_S * np.arange(32)
# At 15 °C and 123.2 MHz the ethylene glycol beat is about 215 Hz.
NEAR_NYQUIST_TEMPERATURE = 15.0
NOISE_SD = 0.01  # against a peak signal of 1.5, as in an ROI-mean signal
# The Δf bounds before the fit was kept in the identifiable band.
FORMER_DF_BOUNDS = (0.0, multiecho._DF_UPPER_BOUND)


def _near_nyquist_params() -> np.ndarray:
    """Return true model parameters for the near-Nyquist test case."""
    df = multiecho.calculate_df_from_temperature(
        NEAR_NYQUIST_TEMPERATURE, imaging_frequency_mhz=SIEMENS_3T_MHZ
    )
    return np.array([1.0, 0.5, 20.0, 25.0, float(df), 30.0])


def _mirror_alias(
    params: np.ndarray, reference_time: float, alias_period: float
) -> np.ndarray:
    """Return the alias of a fit at Δf' = s - Δf for echo times t0 + m / s.

    With Δφ' = -Δφ - 360° s t0, cos(2π Δf' t + Δφ') equals cos(2π Δf t + Δφ)
    at every echo time on the grid, so both give the same magnitude there.
    Amplitudes and R2* values are unchanged.
    """
    alias = np.array(params, dtype=np.float64)
    alias[4] = alias_period - params[4]
    phase = -params[5] - 360.0 * alias_period * reference_time
    alias[5] = (phase + 180.0) % 360.0 - 180.0
    return alias


class TestResidualBootstrap:
    """Tests for the residual bootstrap of fit_multiecho_thermometry."""

    def test_known_answer_at_realistic_snr(self) -> None:
        """The reported temperature is the single fit, and it recovers the truth."""
        params = _near_nyquist_params()
        clean = multiecho.thermometry_signal_model(NEAR_NYQUIST_ECHO_TIMES, *params)
        signal = clean + np.random.default_rng(101).normal(0, NOISE_SD, clean.shape)

        single = multiecho.fit_multiecho_thermometry(
            signal, NEAR_NYQUIST_ECHO_TIMES, imaging_frequency_mhz=SIEMENS_3T_MHZ
        )
        bootstrap = multiecho.fit_multiecho_thermometry(
            signal,
            NEAR_NYQUIST_ECHO_TIMES,
            imaging_frequency_mhz=SIEMENS_3T_MHZ,
            method="bootstrap",
            n_bootstrap=100,
        )

        assert abs(single.temperature - NEAR_NYQUIST_TEMPERATURE) < 0.5
        # The bootstrap reports the single fit, not a mean of resamples.
        assert bootstrap.temperature == single.temperature
        assert bootstrap.df == single.df
        assert bootstrap.r_squared == single.r_squared
        assert_allclose(bootstrap.fitted_params, single.fitted_params)
        # The truth lies within a few standard uncertainties.
        assert bootstrap.temperature_uncertainty > 0
        assert (
            abs(bootstrap.temperature - NEAR_NYQUIST_TEMPERATURE)
            < 4 * bootstrap.temperature_uncertainty
        )

    def test_bootstrap_summary_fields(self) -> None:
        """Bootstrap results carry the plain SD, rejected fraction and samples."""
        params = _near_nyquist_params()
        clean = multiecho.thermometry_signal_model(NEAR_NYQUIST_ECHO_TIMES, *params)
        signal = clean + np.random.default_rng(102).normal(0, NOISE_SD, clean.shape)

        result = multiecho.fit_multiecho_thermometry(
            signal,
            NEAR_NYQUIST_ECHO_TIMES,
            imaging_frequency_mhz=SIEMENS_3T_MHZ,
            method="bootstrap",
            n_bootstrap=50,
        )

        assert result.n_bootstrap == 50
        assert result.bootstrap_rejected_fraction is not None
        assert 0.0 <= result.bootstrap_rejected_fraction <= 1.0
        assert result.bootstrap_temperatures is not None
        n_accepted = round(50 * (1 - result.bootstrap_rejected_fraction))
        assert result.bootstrap_temperatures.shape == (n_accepted,)
        temps = result.bootstrap_temperatures
        robust_sd = multiecho.MAD_TO_SD * np.median(np.abs(temps - np.median(temps)))
        assert_allclose(result.temperature_uncertainty, robust_sd)
        assert result.temperature_uncertainty_sd is not None
        assert_allclose(result.temperature_uncertainty_sd, np.std(temps, ddof=1))

        single = multiecho.fit_multiecho_thermometry(
            signal, NEAR_NYQUIST_ECHO_TIMES, imaging_frequency_mhz=SIEMENS_3T_MHZ
        )
        assert single.temperature_uncertainty_sd is None
        assert single.bootstrap_rejected_fraction is None
        assert single.bootstrap_temperatures is None

    def test_regression_case_resampling_aliases_residual_does_not(self) -> None:
        """Regression test: echo resampling aliases; the residual bootstrap does not.

        32 echoes at 2.16 ms spacing put the Nyquist frequency at 231 Hz, just
        above the 215 Hz beat. The aliasing seen in practice with v0.1.0 was the
        full-grid alias 1/ΔTE - Δf, which fits every subset of an evenly spaced
        train equally well: each echo resample was refitted from scratch and
        occasionally landed on that branch. Which resamples do so depends on
        the optimiser path, so it cannot be tested reliably.

        This test instead pins a further hazard of case resampling, with a
        constructed, extreme draw (probability about 3e-18): every second echo
        from the 1st, each twice, and none of the others. Its echoes lie on a
        4.32 ms grid, on which the beat has an exact alias at
        1/(2 ΔTE) - Δf = 16.1 Hz (180 °C). Fitted from an alias start, that
        alias fits the resample as well as the truth and passes the R² filter,
        although the full echo train rules it out. The construction is explicit,
        so the test does not depend on where an optimiser happens to land.

        The residual bootstrap keeps the measured echo times. It must match the
        empirical spread of the estimator over independent noise realisations
        (fitted from the true parameters, so that the reference measures the
        noise and not which alias branch a fit lands on).
        """
        params = _near_nyquist_params()
        clean = multiecho.thermometry_signal_model(NEAR_NYQUIST_ECHO_TIMES, *params)

        # Empirical truth: SD of fitted temperatures over noise realisations.
        rng = np.random.default_rng(20261210)
        empirical = []
        for _ in range(200):
            noisy = clean + rng.normal(0, NOISE_SD, clean.shape)
            popt, _, _ = multiecho.lsq_fit_thermometry_signal_model(
                NEAR_NYQUIST_ECHO_TIMES, noisy, list(params)
            )
            empirical.append(
                float(
                    multiecho.calculate_temperature_from_df(
                        popt[4], imaging_frequency_mhz=SIEMENS_3T_MHZ
                    )
                )
            )
        empirical_sd = float(np.std(empirical, ddof=1))

        signal = clean + np.random.default_rng(101).normal(0, NOISE_SD, clean.shape)

        # A case resample of every second echo from the 1st, each drawn twice.
        indices = np.repeat(np.arange(0, NEAR_NYQUIST_ECHO_TIMES.size, 2), 2)
        times, values = NEAR_NYQUIST_ECHO_TIMES[indices], signal[indices]
        alias = _mirror_alias(params, float(times[0]), 0.5 / ECHO_SPACING_S)
        # On the retained echoes the alias reproduces the true signal exactly.
        assert_allclose(
            multiecho.thermometry_signal_model(times, *alias),
            multiecho.thermometry_signal_model(times, *params),
            atol=1e-12,
        )
        # The former Δf bounds, as the old scheme refitted with.
        on_alias, _, alias_r2 = multiecho.lsq_fit_thermometry_signal_model(
            times, values, list(alias), df_bounds=FORMER_DF_BOUNDS
        )
        _, _, truth_r2 = multiecho.lsq_fit_thermometry_signal_model(
            times, values, list(params), df_bounds=FORMER_DF_BOUNDS
        )
        alias_temperature = float(
            multiecho.calculate_temperature_from_df(
                on_alias[4], imaging_frequency_mhz=SIEMENS_3T_MHZ
            )
        )
        # A fit 165 °C from the truth, as good as the in-band fit, passes the filter.
        assert abs(alias_temperature - NEAR_NYQUIST_TEMPERATURE) > 100.0
        assert_allclose(alias_r2, truth_r2, atol=1e-8)
        assert alias_r2 >= multiecho.R_SQUARED_THRESHOLD
        # The dropped echoes rule it out: on the full train it fails the filter.
        full_r2 = float(
            calculate_r_squared(
                signal,
                multiecho.thermometry_signal_model(NEAR_NYQUIST_ECHO_TIMES, *on_alias),
            )
        )
        assert full_r2 < multiecho.R_SQUARED_THRESHOLD

        # The residual bootstrap: within a factor of 2 of the empirical SD,
        # with no resample on another alias branch.
        residual = multiecho.fit_multiecho_thermometry(
            signal,
            NEAR_NYQUIST_ECHO_TIMES,
            imaging_frequency_mhz=SIEMENS_3T_MHZ,
            method="bootstrap",
            n_bootstrap=200,
        )
        ratio = residual.temperature_uncertainty / empirical_sd
        assert 0.5 < ratio < 2.0
        assert residual.bootstrap_temperatures is not None
        assert np.all(
            np.abs(residual.bootstrap_temperatures - residual.temperature) < 5.0
        )

    def test_wild_scheme_matches_empirical_spread(self) -> None:
        """The wild (Rademacher) bootstrap gives a spread like the residual one."""
        params = _near_nyquist_params()
        clean = multiecho.thermometry_signal_model(NEAR_NYQUIST_ECHO_TIMES, *params)
        signal = clean + np.random.default_rng(101).normal(0, NOISE_SD, clean.shape)
        common = {
            "imaging_frequency_mhz": SIEMENS_3T_MHZ,
            "method": "bootstrap",
            "n_bootstrap": 100,
        }
        residual = multiecho.fit_multiecho_thermometry(
            signal,
            NEAR_NYQUIST_ECHO_TIMES,
            **common,  # type: ignore[arg-type]
        )
        wild = multiecho.fit_multiecho_thermometry(
            signal,
            NEAR_NYQUIST_ECHO_TIMES,
            bootstrap_scheme="wild",
            **common,  # type: ignore[arg-type]
        )
        assert wild.temperature == residual.temperature
        ratio = wild.temperature_uncertainty / residual.temperature_uncertainty
        assert 0.5 < ratio < 2.0

    def test_invalid_bootstrap_arguments_raise(self) -> None:
        """Unknown methods and schemes, and too few resamples, raise ValueError."""
        signal = multiecho.thermometry_signal_model(
            NEAR_NYQUIST_ECHO_TIMES, *_near_nyquist_params()
        )
        with pytest.raises(ValueError, match="Unknown method"):
            multiecho.fit_multiecho_thermometry(
                signal,
                NEAR_NYQUIST_ECHO_TIMES,
                3.0,
                method="nonsense",  # type: ignore[arg-type]
            )
        with pytest.raises(ValueError, match="Unknown bootstrap_scheme"):
            multiecho.fit_multiecho_thermometry(
                signal,
                NEAR_NYQUIST_ECHO_TIMES,
                3.0,
                method="bootstrap",
                bootstrap_scheme="cases",  # type: ignore[arg-type]
            )
        with pytest.raises(ValueError, match="n_bootstrap"):
            multiecho.fit_multiecho_thermometry(
                signal, NEAR_NYQUIST_ECHO_TIMES, 3.0, method="bootstrap", n_bootstrap=1
            )

    def test_leverages_sum_to_parameter_count(self) -> None:
        """The leverages are a hat-matrix diagonal: they sum to the rank (6)."""
        leverage = multiecho._leverages(NEAR_NYQUIST_ECHO_TIMES, _near_nyquist_params())
        assert leverage.shape == NEAR_NYQUIST_ECHO_TIMES.shape
        assert np.all((leverage >= 0) & (leverage <= 1))
        assert_allclose(np.sum(leverage), 6.0, rtol=1e-4)


class TestCentreFrequencyInput:
    """Tests for giving the scanner centre frequency instead of B0."""

    def test_conversions_match_b0_input(self) -> None:
        """ImagingFrequency input matches B0 input when B0 = f0 / γ."""
        b0 = SIEMENS_3T_MHZ * 1e6 / GAMMA_H
        temperatures = np.array([5.0, 15.0, 25.0, 40.0])

        df_b0 = multiecho.calculate_df_from_temperature(temperatures, b0)
        df_f0 = multiecho.calculate_df_from_temperature(
            temperatures, imaging_frequency_mhz=SIEMENS_3T_MHZ
        )
        assert_allclose(df_f0, df_b0, rtol=1e-12)
        assert_allclose(
            multiecho.calculate_temperature_from_df(
                df_f0, imaging_frequency_mhz=SIEMENS_3T_MHZ
            ),
            multiecho.calculate_temperature_from_df(df_b0, b0),
            rtol=1e-12,
        )
        assert_allclose(
            multiecho.calculate_temperature_uncertainty(
                1.0, imaging_frequency_mhz=SIEMENS_3T_MHZ
            ),
            multiecho.calculate_temperature_uncertainty(1.0, b0),
            rtol=1e-12,
        )

    def test_conversion_needs_no_gyromagnetic_ratio(self) -> None:
        """T = 193.35 - 1.02e8 |Δf| / f0, with f0 in Hz."""
        temperature = multiecho.calculate_temperature_from_df(
            216.0, imaging_frequency_mhz=SIEMENS_3T_MHZ
        )
        assert_allclose(temperature, 193.35 - 1.02e8 * 216.0 / 123.2e6, rtol=1e-12)

    def test_fit_matches_b0_input(self) -> None:
        """Single and bootstrap fits agree between the two inputs."""
        b0 = SIEMENS_3T_MHZ * 1e6 / GAMMA_H
        params = _near_nyquist_params()
        clean = multiecho.thermometry_signal_model(NEAR_NYQUIST_ECHO_TIMES, *params)
        signal = clean + np.random.default_rng(103).normal(0, NOISE_SD, clean.shape)
        for method in ("single", "bootstrap"):
            from_b0 = multiecho.fit_multiecho_thermometry(
                signal, NEAR_NYQUIST_ECHO_TIMES, b0, method=method, n_bootstrap=20
            )
            from_f0 = multiecho.fit_multiecho_thermometry(
                signal,
                NEAR_NYQUIST_ECHO_TIMES,
                imaging_frequency_mhz=SIEMENS_3T_MHZ,
                method=method,
                n_bootstrap=20,
            )
            assert_allclose(from_f0.temperature, from_b0.temperature, rtol=1e-10)
            assert_allclose(
                from_f0.temperature_uncertainty,
                from_b0.temperature_uncertainty,
                rtol=1e-8,
            )

    def test_nominal_field_reads_warm(self) -> None:
        """Passing a nominal 3.0 T for a 2.89 T scanner reads EG warm."""
        df = multiecho.calculate_df_from_temperature(
            12.6, imaging_frequency_mhz=SIEMENS_3T_MHZ
        )
        nominal = multiecho.calculate_temperature_from_df(df, 3.0)
        assert nominal > 12.6 + 5.0

    def test_image_fit_matches_b0_input(self) -> None:
        """The image fit accepts the centre frequency too."""
        b0 = SIEMENS_3T_MHZ * 1e6 / GAMMA_H
        echo_times = np.linspace(0.001, 0.024, 24)
        signal, segmentation = _make_segmented_volume({1: 25.0}, echo_times, b0)
        _, from_b0 = multiecho.fit_multiecho_thermometry_image(
            signal, segmentation, echo_times, b0
        )
        _, from_f0 = multiecho.fit_multiecho_thermometry_image(
            signal, segmentation, echo_times, imaging_frequency_mhz=SIEMENS_3T_MHZ
        )
        assert_allclose(from_f0[0].temperature, from_b0[0].temperature, rtol=1e-10)
        assert_allclose(from_f0[0].temperature, 25.0, atol=0.5)

    @pytest.mark.parametrize(
        ("magnetic_field_tesla", "imaging_frequency_mhz"),
        [(None, None), (2.89, 123.2), (0.0, None), (None, -1.0)],
    )
    def test_exactly_one_positive_input(
        self,
        magnetic_field_tesla: float | None,
        imaging_frequency_mhz: float | None,
    ) -> None:
        """Both, neither, or a non-positive frequency input raise ValueError."""
        with pytest.raises(ValueError):
            multiecho.calculate_temperature_from_df(
                200.0,
                magnetic_field_tesla,
                imaging_frequency_mhz=imaging_frequency_mhz,
            )


class TestRegionwiseBootstrap:
    """Tests for the regionwise_bootstrap analysis method."""

    def test_reports_region_mean_fit_and_robust_spread(self) -> None:
        """The value is the region-mean fit; the spread is a robust SD."""
        params = _near_nyquist_params()
        clean = multiecho.thermometry_signal_model(NEAR_NYQUIST_ECHO_TIMES, *params)
        rng = np.random.default_rng(104)
        signal = clean + rng.normal(0, 0.05, (4, 4, 2, clean.size))
        segmentation = np.ones((4, 4, 2), dtype=np.float64)
        b0 = SIEMENS_3T_MHZ * 1e6 / GAMMA_H

        _, (regionwise,) = multiecho.fit_multiecho_thermometry_image(
            signal, segmentation, NEAR_NYQUIST_ECHO_TIMES, b0, method="regionwise"
        )
        _, (bootstrap,) = multiecho.fit_multiecho_thermometry_image(
            signal,
            segmentation,
            NEAR_NYQUIST_ECHO_TIMES,
            imaging_frequency_mhz=SIEMENS_3T_MHZ,
            method="regionwise_bootstrap",
            n_bootstrap=50,
        )

        # Same region mean up to summation order, so the same fit.
        assert_allclose(bootstrap.temperature, regionwise.temperature, rtol=1e-6)
        assert_allclose(bootstrap.temperature, NEAR_NYQUIST_TEMPERATURE, atol=0.5)
        passing = bootstrap.r_squared >= multiecho.R_SQUARED_THRESHOLD
        temps = bootstrap.temperature_values[passing]
        robust_sd = multiecho.MAD_TO_SD * np.median(np.abs(temps - np.median(temps)))
        assert_allclose(bootstrap.temperature_uncertainty, robust_sd)
        assert bootstrap.temperature_uncertainty > 0
        assert bootstrap.temperature_uncertainty_sd is not None
        assert bootstrap.bootstrap_rejected_fraction is not None
        assert 0.0 <= bootstrap.bootstrap_rejected_fraction <= 1.0
        # No sample wanders onto another alias branch.
        assert np.all(np.abs(temps - bootstrap.temperature) < 5.0)
        payload = bootstrap.to_dict()
        assert "temperature_uncertainty_sd" in payload
        assert "bootstrap_rejected_fraction" in payload
        assert regionwise.temperature_uncertainty_sd is None


# --- Aliasing of the beat frequency ------------------------------------------------

# 32 echoes at 2.16 ms: alias period 1 / 2.16 ms = 463.0 Hz, Nyquist 231.5 Hz.
NEAR_NYQUIST_ALIAS_PERIOD = 1.0 / ECHO_SPACING_S
# Two 16-echo trains offset by half a spacing: combined spacing 1.08 ms.
INTERLEAVED_ECHO_TIMES = np.sort(
    np.concatenate(
        [
            1.0e-3 + ECHO_SPACING_S * np.arange(16),
            1.0e-3 + ECHO_SPACING_S / 2 + ECHO_SPACING_S * np.arange(16),
        ]
    )
)


def _near_nyquist_signal(
    temperature: float, noise_sd: float, seed: int, echo_times: np.ndarray
) -> np.ndarray:
    """Return a noisy dual-resonance signal at a temperature (123.2 MHz)."""
    params = _near_nyquist_params()
    params[4] = float(
        multiecho.calculate_df_from_temperature(
            temperature, imaging_frequency_mhz=SIEMENS_3T_MHZ
        )
    )
    clean = multiecho.thermometry_signal_model(echo_times, *params)
    return clean + np.random.default_rng(seed).normal(0, noise_sd, clean.shape)


class TestIdentifiableBand:
    """Tests for the band of beat frequencies the echo times can identify."""

    def test_even_spacing_gives_the_nyquist_band(self) -> None:
        """Evenly spaced echoes: [0, 1 / (2 ΔTE)], also with rounded times."""
        lower, upper = multiecho.identifiable_df_band(NEAR_NYQUIST_ECHO_TIMES)
        assert lower == 0.0
        assert_allclose(upper, 0.5 / ECHO_SPACING_S, rtol=1e-9)
        # Echo times rounded to 10 µs, as in a DICOM header, are still a grid.
        rounded = np.round(NEAR_NYQUIST_ECHO_TIMES, 5)
        assert_allclose(
            multiecho.identifiable_df_band(rounded)[1], 0.5 / ECHO_SPACING_S, rtol=1e-3
        )

    def test_interleaved_trains_double_the_band(self) -> None:
        """Two trains offset by half a spacing: [0, 1 / ΔTE]."""
        _, upper = multiecho.identifiable_df_band(INTERLEAVED_ECHO_TIMES)
        assert_allclose(upper, 1.0 / ECHO_SPACING_S, rtol=1e-9)

    def test_trains_offset_by_a_small_fraction_keep_the_single_train_band(
        self,
    ) -> None:
        """A near-grid (offset 1/50 of a spacing) still aliases at about 1 / ΔTE."""
        near = np.sort(
            np.concatenate(
                [
                    1.0e-3 + ECHO_SPACING_S * np.arange(16),
                    1.0e-3 + ECHO_SPACING_S / 50 + ECHO_SPACING_S * np.arange(16),
                ]
            )
        )
        _, upper = multiecho.identifiable_df_band(near)
        assert_allclose(upper, 0.5 / ECHO_SPACING_S, rtol=0.01)

    def test_irregular_echo_times_keep_the_general_bound(self) -> None:
        """Irregular echo times have no exact alias: the band is 0-1000 Hz."""
        irregular = np.sort(1e-3 + np.random.default_rng(0).uniform(0, 0.07, 32))
        assert multiecho.identifiable_df_band(irregular) == (
            0.0,
            multiecho._DF_UPPER_BOUND,
        )
        signal = multiecho.thermometry_signal_model(irregular, *_near_nyquist_params())
        result = multiecho.fit_multiecho_thermometry(
            signal, irregular, imaging_frequency_mhz=SIEMENS_3T_MHZ
        )
        assert_allclose(result.temperature, NEAR_NYQUIST_TEMPERATURE, atol=0.1)
        assert result.alias_temperature is None
        assert not result.alias_ambiguous

    def test_lsq_fit_moves_an_alias_into_the_band(self) -> None:
        """Started on the exact alias, the fit returns the in-band beat."""
        params = _near_nyquist_params()
        signal = multiecho.thermometry_signal_model(NEAR_NYQUIST_ECHO_TIMES, *params)
        alias = multiecho._alias_params_in_band(
            params,
            float(NEAR_NYQUIST_ECHO_TIMES[0]),
            NEAR_NYQUIST_ALIAS_PERIOD,
            (240.0, 260.0),
        )
        assert alias is not None
        assert_allclose(alias[4], NEAR_NYQUIST_ALIAS_PERIOD - params[4])
        # The alias fits the samples exactly.
        assert_allclose(
            multiecho.thermometry_signal_model(NEAR_NYQUIST_ECHO_TIMES, *alias),
            signal,
            atol=1e-12,
        )
        popt, _, r_squared = multiecho.lsq_fit_thermometry_signal_model(
            NEAR_NYQUIST_ECHO_TIMES, signal, alias
        )
        assert_allclose(popt[4], params[4], rtol=1e-6)
        assert r_squared > 0.9999


class TestAliasConstraint:
    """Tests that the fit chooses the in-band beat over its alias."""

    def test_no_fit_lands_on_the_alias(self) -> None:
        """Regression: 15 °C near Nyquist no longer reads as -11.6 °C.

        At 123.2 MHz the 15 °C beat is 215.4 Hz; with 2.16 ms spacing its alias
        1/ΔTE - Δf = 247.6 Hz (-11.6 °C) fits equally well. Within the former
        Δf bounds of 0-1000 Hz both are optima with the same R², so which one a
        fit returned depended on the optimiser's path from its start, which
        varies with the noise, the SciPy version and the machine. The test
        therefore starts a fit on the alias explicitly to show that the former
        bounds admit it, and checks that the fit as it is now never returns it.
        """
        rng = np.random.default_rng(1)
        params = _near_nyquist_params()
        clean = multiecho.thermometry_signal_model(NEAR_NYQUIST_ECHO_TIMES, *params)
        signals = [clean + rng.normal(0, NOISE_SD, clean.shape) for _ in range(10)]
        alias_start = multiecho._alias_params_in_band(
            params,
            float(NEAR_NYQUIST_ECHO_TIMES[0]),
            NEAR_NYQUIST_ALIAS_PERIOD,
            (0.5 * NEAR_NYQUIST_ALIAS_PERIOD, FORMER_DF_BOUNDS[1]),
        )
        assert alias_start is not None

        def temperature_of(df: float) -> float:
            return float(
                multiecho.calculate_temperature_from_df(
                    df, imaging_frequency_mhz=SIEMENS_3T_MHZ
                )
            )

        for signal in signals:
            # The former bounds admit the alias: an optimum as good as the truth.
            on_alias, _, alias_r2 = multiecho.lsq_fit_thermometry_signal_model(
                NEAR_NYQUIST_ECHO_TIMES,
                signal,
                alias_start,
                df_bounds=FORMER_DF_BOUNDS,
            )
            in_band, _, in_band_r2 = multiecho.lsq_fit_thermometry_signal_model(
                NEAR_NYQUIST_ECHO_TIMES,
                signal,
                list(params),
                df_bounds=FORMER_DF_BOUNDS,
            )
            assert_allclose(temperature_of(on_alias[4]), -11.6, atol=0.5)
            assert_allclose(temperature_of(in_band[4]), 15.0, atol=0.5)
            assert_allclose(alias_r2, in_band_r2, atol=1e-8)
            assert alias_r2 >= multiecho.R_SQUARED_THRESHOLD

            # Started on the alias, the fit with the default band returns the beat.
            moved, _, _ = multiecho.lsq_fit_thermometry_signal_model(
                NEAR_NYQUIST_ECHO_TIMES, signal, alias_start
            )
            assert_allclose(moved[4], in_band[4], atol=1e-3)

            for temperature_range in (
                multiecho.DEFAULT_PLAUSIBLE_TEMPERATURE_RANGE,
                None,
            ):
                result = multiecho.fit_multiecho_thermometry(
                    signal,
                    NEAR_NYQUIST_ECHO_TIMES,
                    imaging_frequency_mhz=SIEMENS_3T_MHZ,
                    plausible_temperature_range=temperature_range,
                )
                assert abs(result.temperature - NEAR_NYQUIST_TEMPERATURE) < 0.5
                assert not result.alias_ambiguous
                assert result.alias_temperature is not None
                assert_allclose(result.alias_temperature, -11.6, atol=0.5)

    @pytest.mark.parametrize("temperature", [10.0, 15.0, 25.0, 40.0, 60.0])
    def test_in_band_fits_are_unchanged(self, temperature: float) -> None:
        """A fit that already lay in the band gives the same estimate as before.

        The former fit (Δf bounds 0-1000 Hz) can still land on an alias above
        the band, depending on the noise and the optimiser's path; with seed 2
        at 40 °C it read -36.6 °C (277.8 Hz) on some machines. Those fits are
        meant to change: the new fit must be the in-band alias of the former
        one. Every other fit must be unchanged.
        """
        unchanged = 0
        for seed in range(3):
            for echo_times in (NEAR_NYQUIST_ECHO_TIMES, np.linspace(0.001, 0.024, 24)):
                signal = _near_nyquist_signal(temperature, NOISE_SD, seed, echo_times)
                former, _, _ = multiecho._fit_thermometry(
                    echo_times, signal, "multistart", FORMER_DF_BOUNDS
                )
                former_temperature = float(
                    multiecho.calculate_temperature_from_df(
                        former[4], imaging_frequency_mhz=SIEMENS_3T_MHZ
                    )
                )
                for temperature_range in (
                    multiecho.DEFAULT_PLAUSIBLE_TEMPERATURE_RANGE,
                    None,
                ):
                    result = multiecho.fit_multiecho_thermometry(
                        signal,
                        echo_times,
                        imaging_frequency_mhz=SIEMENS_3T_MHZ,
                        plausible_temperature_range=temperature_range,
                    )
                    assert result.df_bounds is not None
                    if multiecho._df_in_band(float(former[4]), result.df_bounds):
                        assert_allclose(
                            result.temperature, former_temperature, atol=1e-3
                        )
                        unchanged += 1
                        continue
                    # The former fit was an alias outside the band: the new
                    # fit is its alias inside the band, near the truth.
                    alias_period = multiecho._alias_period_hz(echo_times)
                    assert alias_period is not None
                    in_band = multiecho._alias_params_in_band(
                        former,
                        float(echo_times[0]),
                        alias_period,
                        result.df_bounds,
                    )
                    assert in_band is not None
                    assert_allclose(result.df, in_band[4], atol=1e-3)
                    assert abs(result.temperature - temperature) < 0.5
        # Six signals, two ranges each: at least half must have been in band
        # before, so that the comparison is not vacuous.
        assert unchanged >= 6

    def test_default_range_is_the_calibration_validity_range(self) -> None:
        """273-416 K, converted to a Δf band through the centre frequency."""
        low, high = multiecho.DEFAULT_PLAUSIBLE_TEMPERATURE_RANGE
        assert_allclose([low, high], [273.0 - 273.15, 416.0 - 273.15])
        signal = _near_nyquist_signal(25.0, NOISE_SD, 0, NEAR_NYQUIST_ECHO_TIMES)
        result = multiecho.fit_multiecho_thermometry(
            signal, NEAR_NYQUIST_ECHO_TIMES, imaging_frequency_mhz=SIEMENS_3T_MHZ
        )
        assert result.df_bounds is not None
        expected = multiecho.calculate_df_from_temperature(
            np.array([high, low]), imaging_frequency_mhz=SIEMENS_3T_MHZ
        )
        assert_allclose(result.df_bounds, expected)
        # The 0 °C end lies above the 231.5 Hz Nyquist frequency of the train.
        assert result.df_bounds[1] > 0.5 / ECHO_SPACING_S


class TestPlausibleTemperatureRange:
    """Tests for the plausible_temperature_range argument."""

    def test_tighter_range_bounds_the_fit(self) -> None:
        """A tight range is converted to a Δf band and bounds the fit."""
        signal = _near_nyquist_signal(15.0, NOISE_SD, 0, NEAR_NYQUIST_ECHO_TIMES)
        result = multiecho.fit_multiecho_thermometry(
            signal,
            NEAR_NYQUIST_ECHO_TIMES,
            imaging_frequency_mhz=SIEMENS_3T_MHZ,
            plausible_temperature_range=(10.0, 20.0),
        )
        assert abs(result.temperature - 15.0) < 0.5
        assert result.df_bounds is not None
        assert_allclose(
            result.df_bounds,
            multiecho.calculate_df_from_temperature(
                np.array([20.0, 10.0]), imaging_frequency_mhz=SIEMENS_3T_MHZ
            ),
        )

    def test_range_selects_the_alias_branch(self) -> None:
        """A range beyond the fold picks the alias: the data fit both equally."""
        signal = _near_nyquist_signal(15.0, NOISE_SD, 0, NEAR_NYQUIST_ECHO_TIMES)
        in_band = multiecho.fit_multiecho_thermometry(
            signal, NEAR_NYQUIST_ECHO_TIMES, imaging_frequency_mhz=SIEMENS_3T_MHZ
        )
        aliased = multiecho.fit_multiecho_thermometry(
            signal,
            NEAR_NYQUIST_ECHO_TIMES,
            imaging_frequency_mhz=SIEMENS_3T_MHZ,
            plausible_temperature_range=(-20.0, -5.0),
        )
        assert_allclose(aliased.temperature, -11.6, atol=0.5)
        assert_allclose(aliased.df, NEAR_NYQUIST_ALIAS_PERIOD - in_band.df, atol=1e-3)
        assert_allclose(aliased.r_squared, in_band.r_squared, atol=1e-9)
        assert aliased.alias_temperature is not None
        assert_allclose(aliased.alias_temperature, in_band.temperature, atol=1e-2)

    def test_range_applies_to_the_image_fit(self) -> None:
        """The image fit accepts the range and reports the alias check."""
        signal, segmentation = _make_segmented_volume(
            {1: 15.0}, NEAR_NYQUIST_ECHO_TIMES, SIEMENS_3T_MHZ * 1e6 / GAMMA_H
        )
        _, (default,) = multiecho.fit_multiecho_thermometry_image(
            signal,
            segmentation,
            NEAR_NYQUIST_ECHO_TIMES,
            imaging_frequency_mhz=SIEMENS_3T_MHZ,
        )
        _, (aliased,) = multiecho.fit_multiecho_thermometry_image(
            signal,
            segmentation,
            NEAR_NYQUIST_ECHO_TIMES,
            imaging_frequency_mhz=SIEMENS_3T_MHZ,
            plausible_temperature_range=(-20.0, -5.0),
        )
        assert_allclose(default.temperature, 15.0, atol=0.1)
        assert_allclose(aliased.temperature, -11.6, atol=0.5)
        assert not default.alias_ambiguous
        payload = default.to_dict()
        assert payload["alias_ambiguous"] is False
        assert isinstance(payload["alias_temperature"], float)

    @pytest.mark.parametrize(
        "bad_range",
        [
            (20.0, 10.0),
            (10.0, 10.0),
            (float("nan"), 20.0),
            (-300.0, 20.0),
            (0.0, 200.0),
            (1.0, 2.0, 3.0),
            "ab",
            None,
        ],
    )
    def test_invalid_range_raises(self, bad_range: object) -> None:
        """Ranges that are not finite (low, high) pairs in the calibration raise."""
        signal = _near_nyquist_signal(15.0, NOISE_SD, 0, NEAR_NYQUIST_ECHO_TIMES)
        if bad_range is None:  # None is valid: it switches the range off
            multiecho.fit_multiecho_thermometry(
                signal,
                NEAR_NYQUIST_ECHO_TIMES,
                imaging_frequency_mhz=SIEMENS_3T_MHZ,
                plausible_temperature_range=None,
            )
            return
        with pytest.raises(ValueError, match="plausible_temperature_range"):
            multiecho.fit_multiecho_thermometry(
                signal,
                NEAR_NYQUIST_ECHO_TIMES,
                imaging_frequency_mhz=SIEMENS_3T_MHZ,
                plausible_temperature_range=bad_range,  # type: ignore[arg-type]
            )
        with pytest.raises(ValueError, match="plausible_temperature_range"):
            multiecho.fit_multiecho_thermometry_image(
                signal.reshape(1, 1, 1, -1),
                np.ones((1, 1, 1)),
                NEAR_NYQUIST_ECHO_TIMES,
                imaging_frequency_mhz=SIEMENS_3T_MHZ,
                plausible_temperature_range=bad_range,  # type: ignore[arg-type]
            )


class TestInterleavedTrains:
    """Tests for two echo trains interleaved by half a spacing."""

    def test_beat_above_single_train_nyquist_is_recovered(self) -> None:
        """A 300 Hz beat is beyond 231.5 Hz but inside the 463 Hz interleaved band."""
        params = _near_nyquist_params()
        params[4] = 300.0
        rng = np.random.default_rng(3)
        for _ in range(5):
            signal = multiecho.thermometry_signal_model(
                INTERLEAVED_ECHO_TIMES, *params
            ) + rng.normal(0, NOISE_SD, INTERLEAVED_ECHO_TIMES.shape)
            result = multiecho.fit_multiecho_thermometry(
                signal,
                INTERLEAVED_ECHO_TIMES,
                imaging_frequency_mhz=SIEMENS_3T_MHZ,
                plausible_temperature_range=None,
            )
            assert_allclose(result.df, 300.0, atol=1.0)
            assert result.df_bounds is not None
            assert_allclose(result.df_bounds[1], 1.0 / ECHO_SPACING_S, rtol=1e-9)
            assert not result.alias_ambiguous
            # The competing alias is about the interleaved fold, not 231.5 Hz.
            assert result.alias_df is not None
            assert_allclose(result.alias_df, 2.0 / ECHO_SPACING_S - 300.0, atol=1.0)
            # Its temperature would be below absolute zero, so none is given.
            assert result.alias_temperature is None

    def test_cold_phantom_is_not_ambiguous_on_interleaved_trains(self) -> None:
        """At 0.5 °C the single train is ambiguous; the interleaved one is not."""
        single = multiecho.fit_multiecho_thermometry(
            _near_nyquist_signal(0.5, NOISE_SD, 0, NEAR_NYQUIST_ECHO_TIMES),
            NEAR_NYQUIST_ECHO_TIMES,
            imaging_frequency_mhz=SIEMENS_3T_MHZ,
        )
        interleaved = multiecho.fit_multiecho_thermometry(
            _near_nyquist_signal(0.5, NOISE_SD, 0, INTERLEAVED_ECHO_TIMES),
            INTERLEAVED_ECHO_TIMES,
            imaging_frequency_mhz=SIEMENS_3T_MHZ,
        )
        assert single.alias_ambiguous
        assert not interleaved.alias_ambiguous
        assert_allclose(interleaved.temperature, 0.5, atol=0.5)


class TestAliasAmbiguity:
    """Tests for the alias_ambiguous flag and the alternative temperature."""

    def test_cold_phantom_flags_both_candidates_in_default_range(self) -> None:
        """0.5 °C at 123.2 MHz: the beat (232.9 Hz) and its alias both fit the range.

        The 0 °C end of the default band (about 233.7 Hz) lies above the
        231.5 Hz Nyquist frequency, so the alias 463.0 - 232.9 = 230.0 Hz
        (about 2.9 °C) is also inside the default range.
        """
        signal = _near_nyquist_signal(0.5, 0.0, 0, NEAR_NYQUIST_ECHO_TIMES)
        result = multiecho.fit_multiecho_thermometry(
            signal, NEAR_NYQUIST_ECHO_TIMES, imaging_frequency_mhz=SIEMENS_3T_MHZ
        )
        assert result.alias_ambiguous
        assert result.alias_temperature is not None
        alternative_df = NEAR_NYQUIST_ALIAS_PERIOD - float(
            multiecho.calculate_df_from_temperature(
                0.5, imaging_frequency_mhz=SIEMENS_3T_MHZ
            )
        )
        alternative = float(
            multiecho.calculate_temperature_from_df(
                alternative_df, imaging_frequency_mhz=SIEMENS_3T_MHZ
            )
        )
        assert_allclose(
            sorted([result.fitted_temperature, result.alias_temperature]),
            [0.5, alternative],
            atol=0.05,
        )
        low, high = multiecho.DEFAULT_PLAUSIBLE_TEMPERATURE_RANGE
        assert low <= result.alias_temperature <= high
        # Both candidates are plausible, so no temperature is reported.
        assert np.isnan(result.temperature)
        assert result.ambiguity_resolution == "withheld"

    @pytest.mark.parametrize("temperature", [0.5, 2.0, 5.0])
    def test_flag_fires_near_nyquist(self, temperature: float) -> None:
        """Within the train's frequency resolution of the fold, the flag is set."""
        for method in ("single", "bootstrap"):
            for temperature_range in (
                multiecho.DEFAULT_PLAUSIBLE_TEMPERATURE_RANGE,
                None,
            ):
                result = multiecho.fit_multiecho_thermometry(
                    _near_nyquist_signal(
                        temperature, NOISE_SD, 4, NEAR_NYQUIST_ECHO_TIMES
                    ),
                    NEAR_NYQUIST_ECHO_TIMES,
                    imaging_frequency_mhz=SIEMENS_3T_MHZ,
                    method=method,
                    n_bootstrap=10,
                    plausible_temperature_range=temperature_range,
                )
                assert result.alias_ambiguous
                assert result.alias_temperature is not None
                # The alternative is the mirror image about the fold.
                assert result.alias_df is not None
                assert_allclose(
                    result.alias_df + result.df, NEAR_NYQUIST_ALIAS_PERIOD, rtol=1e-9
                )

    @pytest.mark.parametrize("temperature", [15.0, 25.0, 60.0])
    def test_flag_stays_clear_far_from_nyquist(self, temperature: float) -> None:
        """Far from the fold, the flag is not set."""
        for seed in range(3):
            result = multiecho.fit_multiecho_thermometry(
                _near_nyquist_signal(
                    temperature, NOISE_SD, seed, NEAR_NYQUIST_ECHO_TIMES
                ),
                NEAR_NYQUIST_ECHO_TIMES,
                imaging_frequency_mhz=SIEMENS_3T_MHZ,
            )
            assert not result.alias_ambiguous

    def test_noise_test_flags_a_wide_uncertainty(self) -> None:
        """The noise test flags a fold within ALIAS_AMBIGUITY_SIGMAS uncertainties."""
        sampling = multiecho._echo_sampling(NEAR_NYQUIST_ECHO_TIMES)
        band = multiecho.identifiable_df_band(NEAR_NYQUIST_ECHO_TIMES)
        df = 215.4  # 16.1 Hz from the fold, beyond the resolution test
        assert not multiecho._check_alias(df, 0.1, band, sampling).ambiguous
        assert multiecho._check_alias(df, 10.0, band, sampling).ambiguous
        assert not multiecho._check_alias(df, float("nan"), band, sampling).ambiguous

    def test_image_methods_report_the_flag(self) -> None:
        """Every image method flags a cold region and clears a warm one."""
        b0 = SIEMENS_3T_MHZ * 1e6 / GAMMA_H
        signal, segmentation = _make_segmented_volume(
            {1: 0.5, 2: 25.0}, NEAR_NYQUIST_ECHO_TIMES, b0
        )
        signal = signal + np.random.default_rng(9).normal(0, 0.02, signal.shape)
        for method in ("regionwise", "voxelwise", "regionwise_bootstrap"):
            _, (cold, warm) = multiecho.fit_multiecho_thermometry_image(
                signal,
                segmentation,
                NEAR_NYQUIST_ECHO_TIMES,
                imaging_frequency_mhz=SIEMENS_3T_MHZ,
                method=method,
                n_bootstrap=10,
            )
            assert cold.alias_ambiguous, method
            assert cold.alias_temperature is not None
            assert not warm.alias_ambiguous, method
            assert warm.alias_temperature is not None
            assert_allclose(warm.alias_temperature, -21.6, atol=0.5)


class TestBootstrapDiagnostics:
    """Tests for the bootstrap spread flag and the model-error behaviour."""

    def test_spread_flag_is_clear_on_well_behaved_data(self) -> None:
        """Robust and plain SDs agree and nothing is rejected: no flag."""
        params = _near_nyquist_params()
        clean = multiecho.thermometry_signal_model(NEAR_NYQUIST_ECHO_TIMES, *params)
        signal = clean + np.random.default_rng(101).normal(0, NOISE_SD, clean.shape)
        result = multiecho.fit_multiecho_thermometry(
            signal,
            NEAR_NYQUIST_ECHO_TIMES,
            imaging_frequency_mhz=SIEMENS_3T_MHZ,
            method="bootstrap",
            n_bootstrap=50,
        )
        assert result.bootstrap_spread_flag is False
        single = multiecho.fit_multiecho_thermometry(
            signal, NEAR_NYQUIST_ECHO_TIMES, imaging_frequency_mhz=SIEMENS_3T_MHZ
        )
        assert single.bootstrap_spread_flag is None

    def test_spread_flag_catches_a_tail(self) -> None:
        """A tail of aliased resamples inflates the plain SD and sets the flag."""
        rng = np.random.default_rng(5)
        bulk = 15.0 + rng.normal(0, 0.1, 95)
        tail = np.full(5, -11.6)
        temperatures = np.concatenate([bulk, tail])
        r_squared = np.full(temperatures.shape, 0.999)
        summary = multiecho._summarise_bootstrap(temperatures, r_squared, 0.9)
        assert summary.sd > multiecho.BOOTSTRAP_SD_RATIO_LIMIT * summary.robust_sd
        assert summary.spread_flag

    def test_spread_flag_catches_rejections(self) -> None:
        """More than BOOTSTRAP_REJECTED_LIMIT rejected sets the flag."""
        temperatures = 15.0 + np.random.default_rng(6).normal(0, 0.1, 100)
        r_squared = np.full(temperatures.shape, 0.999)
        r_squared[:20] = 0.5
        summary = multiecho._summarise_bootstrap(temperatures, r_squared, 0.9)
        assert_allclose(summary.rejected_fraction, 0.2)
        assert summary.spread_flag
        none_kept = multiecho._summarise_bootstrap(
            temperatures, np.zeros_like(r_squared), 0.9
        )
        assert none_kept.spread_flag

    def test_misspecified_model_inflates_bootstrap_spread(self) -> None:
        """Under model error the residual bootstrap counts the misfit as noise.

        Pins the documented behaviour: with a Gaussian (inhomogeneous-field)
        decay envelope, which the model does not describe, and the same noise
        draw, the reported spread is several times that of the correct model.
        The real spread of the estimate is about the same in both cases
        (``scripts/thermometry_model_error.py``), so the inflation is misfit.
        """
        t = NEAR_NYQUIST_ECHO_TIMES
        params = _near_nyquist_params()
        noise = np.random.default_rng(1).normal(0, NOISE_SD, t.shape)
        correct = multiecho.thermometry_signal_model(t, *params)
        beat = np.exp(1j * (2 * np.pi * params[4] * t + np.deg2rad(params[5])))
        misspecified = np.abs(np.exp(-((t / 0.04) ** 2)) * (1.0 + 0.5 * beat))
        common = {
            "imaging_frequency_mhz": SIEMENS_3T_MHZ,
            "method": "bootstrap",
            "n_bootstrap": 50,
        }
        right = multiecho.fit_multiecho_thermometry(
            correct + noise,
            t,
            **common,  # type: ignore[arg-type]
        )
        wrong = multiecho.fit_multiecho_thermometry(
            misspecified + noise,
            t,
            **common,  # type: ignore[arg-type]
        )
        assert wrong.temperature_uncertainty > 4 * right.temperature_uncertainty


class TestInputValidation:
    """Tests for the input checks of the fit functions."""

    @pytest.mark.filterwarnings("ignore::scipy.optimize.OptimizeWarning")
    def test_too_few_echoes_raise(self) -> None:
        """Fewer than six echoes (seven for the bootstrap) raise ValueError."""
        params = _near_nyquist_params()
        t = NEAR_NYQUIST_ECHO_TIMES
        signal = multiecho.thermometry_signal_model(t, *params)
        with pytest.raises(ValueError, match="At least 6 echoes"):
            multiecho.fit_multiecho_thermometry(
                signal[:1], t[:1], imaging_frequency_mhz=SIEMENS_3T_MHZ
            )
        with pytest.raises(ValueError, match="At least 7 echoes"):
            multiecho.fit_multiecho_thermometry(
                signal[:6],
                t[:6],
                imaging_frequency_mhz=SIEMENS_3T_MHZ,
                method="bootstrap",
            )
        # Six echoes are enough for a single fit.
        multiecho.fit_multiecho_thermometry(
            signal[:6], t[:6], imaging_frequency_mhz=SIEMENS_3T_MHZ
        )

    def test_non_finite_inputs_raise(self) -> None:
        """NaN echo times or signal values raise a clear ValueError."""
        params = _near_nyquist_params()
        t = NEAR_NYQUIST_ECHO_TIMES.copy()
        signal = multiecho.thermometry_signal_model(t, *params)
        bad_times = t.copy()
        bad_times[3] = np.nan
        with pytest.raises(ValueError, match="echo_times contains non-finite"):
            multiecho.fit_multiecho_thermometry(
                signal, bad_times, imaging_frequency_mhz=SIEMENS_3T_MHZ
            )
        bad_signal = signal.copy()
        bad_signal[3] = np.nan
        with pytest.raises(ValueError, match="signal contains non-finite"):
            multiecho.fit_multiecho_thermometry(
                bad_signal, t, imaging_frequency_mhz=SIEMENS_3T_MHZ
            )

    def test_image_fit_survives_a_bad_voxel(self) -> None:
        """A NaN voxel gives NaN for that fit and does not abort the image fit."""
        echo_times = np.linspace(0.001, 0.024, 24)
        signal, segmentation = _make_segmented_volume({1: 30.0}, echo_times, 3.0)
        voxel = tuple(int(i) for i in np.argwhere(segmentation == 1)[0])
        signal[voxel][5] = np.nan

        _, (voxelwise,) = multiecho.fit_multiecho_thermometry_image(
            signal, segmentation, echo_times, 3.0, method="voxelwise"
        )
        assert np.count_nonzero(np.isnan(voxelwise.temperature_values)) == 1
        assert_allclose(voxelwise.temperature, 30.0, atol=0.5)

        _, (regionwise,) = multiecho.fit_multiecho_thermometry_image(
            signal, segmentation, echo_times, 3.0, method="regionwise"
        )
        assert np.isnan(regionwise.temperature)

        bad_times = echo_times.copy()
        bad_times[0] = np.nan
        with pytest.raises(ValueError, match="echo_times contains non-finite"):
            multiecho.fit_multiecho_thermometry_image(
                signal, segmentation, bad_times, 3.0
            )


def test_bootstrap_names_are_exported() -> None:
    """The bootstrap constants and scheme type are re-exported by the package."""
    from qmri import thermometry

    for name in (
        "BOOTSTRAP_REJECTED_LIMIT",
        "BOOTSTRAP_SD_RATIO_LIMIT",
        "MAD_TO_SD",
        "MIN_ECHOES_BOOTSTRAP",
        "MIN_ECHOES_FIT",
        "BootstrapScheme",
    ):
        assert hasattr(thermometry, name)
        assert name in thermometry.__all__


# --- Range and fit flags, and the proposed policy for ambiguous results ------------

# A single 2.5 ms train at 123.2 MHz: Nyquist 200 Hz (27.8 °C) lies inside the
# default range, so room-temperature phantoms are ambiguous (review F5).
TRAIN_2P5_MS = 2.5e-3 + 2.5e-3 * np.arange(32)
# Irregular echo times (no grid, so no exact alias), as in the review (F4).
IRREGULAR_ECHO_TIMES = np.sort(1e-3 + np.random.default_rng(0).uniform(0, 0.07, 32))


def _signal_at(temperature: float, echo_times: np.ndarray, seed: int = 0) -> np.ndarray:
    """Return the tests' dual-resonance signal at a temperature, noise SD 0.01."""
    return _near_nyquist_signal(temperature, NOISE_SD, seed, echo_times)


def _mirror_temperature(temperature: float, echo_spacing: float) -> float:
    """Return the temperature of the alias 1/ΔTE - Δf of a beat (123.2 MHz)."""
    df = float(
        multiecho.calculate_df_from_temperature(
            temperature, imaging_frequency_mhz=SIEMENS_3T_MHZ
        )
    )
    return float(
        multiecho.calculate_temperature_from_df(
            1.0 / echo_spacing - df, imaging_frequency_mhz=SIEMENS_3T_MHZ
        )
    )


@pytest.mark.filterwarnings("ignore::qmri.thermometry.ThermometryResultWarning")
class TestRangeAndFitFlags:
    """Tests for df_at_bound and r_squared_below_threshold (review F4)."""

    def test_range_that_excludes_the_truth_is_flagged(self) -> None:
        """Range (10, 20) °C with the phantom at 25 °C returns the bound, flagged."""
        result = multiecho.fit_multiecho_thermometry(
            _signal_at(25.0, NEAR_NYQUIST_ECHO_TIMES),
            NEAR_NYQUIST_ECHO_TIMES,
            imaging_frequency_mhz=SIEMENS_3T_MHZ,
            plausible_temperature_range=(10.0, 20.0),
        )
        assert_allclose(result.temperature, 20.0, atol=1e-3)
        assert result.df_at_bound
        assert result.r_squared_below_threshold
        assert result.flagged
        assert not result.alias_ambiguous

    def test_in_range_fit_is_not_flagged(self) -> None:
        """A phantom well inside the range and the band sets no flag."""
        result = multiecho.fit_multiecho_thermometry(
            _signal_at(20.0, NEAR_NYQUIST_ECHO_TIMES),
            NEAR_NYQUIST_ECHO_TIMES,
            imaging_frequency_mhz=SIEMENS_3T_MHZ,
        )
        assert not result.df_at_bound
        assert not result.r_squared_below_threshold
        assert not result.flagged
        assert result.fitted_temperature == result.temperature
        assert result.candidate_temperatures is None
        assert result.ambiguity_resolution is None

    def test_flagged_result_warns(self) -> None:
        """A flagged fit emits a ThermometryResultWarning."""
        with pytest.warns(multiecho.ThermometryResultWarning, match="bound"):
            multiecho.fit_multiecho_thermometry(
                _signal_at(25.0, NEAR_NYQUIST_ECHO_TIMES),
                NEAR_NYQUIST_ECHO_TIMES,
                imaging_frequency_mhz=SIEMENS_3T_MHZ,
                plausible_temperature_range=(10.0, 20.0),
            )

    @pytest.mark.parametrize("truth", [-5.0, 150.0])
    def test_out_of_range_truth_on_irregular_times(self, truth: float) -> None:
        """Truths outside 0-143 °C on irregular echo times give a poor fit.

        The review saw -5 °C read 79.7 °C at R² 0.903 and 150 °C read 107.6 °C
        at R² 0.919: wrong, and above the default 0.9 threshold. A stricter
        threshold, sensible for ROI-mean signals, flags them; so does the bound
        if the fit ends there instead.
        """
        result = multiecho.fit_multiecho_thermometry(
            _signal_at(truth, IRREGULAR_ECHO_TIMES),
            IRREGULAR_ECHO_TIMES,
            imaging_frequency_mhz=SIEMENS_3T_MHZ,
            r_squared_threshold=0.95,
        )
        assert abs(result.fitted_temperature - truth) > 5.0
        assert result.flagged
        assert result.df_at_bound or result.r_squared_below_threshold

    def test_image_regions_carry_the_flags(self) -> None:
        """The image fit sets the same flags per region, and to_dict has them."""
        import json

        signal, segmentation = _make_segmented_volume(
            {1: 25.0}, NEAR_NYQUIST_ECHO_TIMES, SIEMENS_3T_MHZ * 1e6 / GAMMA_H
        )
        for method in ("regionwise", "voxelwise", "regionwise_bootstrap"):
            _, (region,) = multiecho.fit_multiecho_thermometry_image(
                signal,
                segmentation,
                NEAR_NYQUIST_ECHO_TIMES,
                imaging_frequency_mhz=SIEMENS_3T_MHZ,
                method=method,
                n_bootstrap=10,
                plausible_temperature_range=(10.0, 20.0),
            )
            assert region.df_at_bound, method
            assert region.flagged, method
            payload = json.loads(json.dumps(region.to_dict()))
            assert payload["df_at_bound"] is True
            assert payload["flagged"] is True


@pytest.mark.filterwarnings("ignore::qmri.thermometry.ThermometryResultWarning")
class TestAmbiguityPolicy:
    """Tests for the proposed policy for ambiguous results (review F5)."""

    @pytest.mark.parametrize("truth", [5.0, 10.0, 20.0])
    def test_unresolved_ambiguity_withholds_the_temperature(self, truth: float) -> None:
        """2.5 ms train at 3 T: both branches are plausible, so none is reported.

        The review saw 5, 10 and 20 °C read 50.5, 45.5 and 35.6 °C, the other
        branch. Both candidates are now exposed, and temperature is NaN.
        """
        result = multiecho.fit_multiecho_thermometry(
            _signal_at(truth, TRAIN_2P5_MS),
            TRAIN_2P5_MS,
            imaging_frequency_mhz=SIEMENS_3T_MHZ,
        )
        assert result.alias_ambiguous
        assert np.isnan(result.temperature)
        assert result.ambiguity_resolution == "withheld"
        assert result.candidate_temperatures is not None
        assert_allclose(
            sorted(result.candidate_temperatures),
            sorted([truth, _mirror_temperature(truth, 2.5e-3)]),
            atol=0.3,
        )
        assert result.fitted_temperature in result.candidate_temperatures

    def test_withheld_result_warns_with_both_candidates(self) -> None:
        """The warning names both candidates and says nothing was reported."""
        with pytest.warns(
            multiecho.ThermometryResultWarning, match="no temperature is reported"
        ):
            multiecho.fit_multiecho_thermometry(
                _signal_at(10.0, TRAIN_2P5_MS),
                TRAIN_2P5_MS,
                imaging_frequency_mhz=SIEMENS_3T_MHZ,
            )

    @pytest.mark.parametrize("truth", [5.0, 10.0, 20.0])
    def test_expected_temperature_picks_the_nearer_candidate(
        self, truth: float
    ) -> None:
        """An expected 20 °C reports the true branch, still flagged."""
        result = multiecho.fit_multiecho_thermometry(
            _signal_at(truth, TRAIN_2P5_MS),
            TRAIN_2P5_MS,
            imaging_frequency_mhz=SIEMENS_3T_MHZ,
            expected_temperature_celsius=20.0,
        )
        assert_allclose(result.temperature, truth, atol=0.3)
        assert result.alias_ambiguous
        assert result.ambiguity_resolution == "expected_temperature"

    def test_range_that_excludes_the_alternative_reports_the_fit(self) -> None:
        """On 2.16 ms at 5 °C the alternative (below 0 °C) is outside the range."""
        result = multiecho.fit_multiecho_thermometry(
            _signal_at(5.0, NEAR_NYQUIST_ECHO_TIMES, seed=4),
            NEAR_NYQUIST_ECHO_TIMES,
            imaging_frequency_mhz=SIEMENS_3T_MHZ,
        )
        assert result.alias_ambiguous
        assert result.ambiguity_resolution == "plausible_range"
        assert result.temperature == result.fitted_temperature
        assert result.alias_temperature is not None
        assert result.alias_temperature < 0.0

    def test_policy_switch_reverts_to_the_fitted_branch(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """AMBIGUOUS_RESULT_POLICY = "report_fit" restores the fitted value."""
        monkeypatch.setattr(multiecho, "AMBIGUOUS_RESULT_POLICY", "report_fit")
        result = multiecho.fit_multiecho_thermometry(
            _signal_at(10.0, TRAIN_2P5_MS),
            TRAIN_2P5_MS,
            imaging_frequency_mhz=SIEMENS_3T_MHZ,
        )
        assert result.alias_ambiguous
        assert result.temperature == result.fitted_temperature
        assert result.ambiguity_resolution == "fit"

    def test_image_fit_withholds_ambiguous_regions(self) -> None:
        """A withheld region is NaN in the map and in the result."""
        signal, segmentation = _make_segmented_volume(
            {1: 10.0}, TRAIN_2P5_MS, SIEMENS_3T_MHZ * 1e6 / GAMMA_H
        )
        signal = signal + np.random.default_rng(2).normal(0, NOISE_SD, signal.shape)
        temperature_map, (region,) = multiecho.fit_multiecho_thermometry_image(
            signal,
            segmentation,
            TRAIN_2P5_MS,
            imaging_frequency_mhz=SIEMENS_3T_MHZ,
        )
        assert region.alias_ambiguous
        assert np.isnan(region.temperature)
        assert np.all(np.isnan(temperature_map[segmentation == 1]))
        assert region.candidate_temperatures is not None
        _, (resolved,) = multiecho.fit_multiecho_thermometry_image(
            signal,
            segmentation,
            TRAIN_2P5_MS,
            imaging_frequency_mhz=SIEMENS_3T_MHZ,
            expected_temperature_celsius=20.0,
        )
        assert_allclose(resolved.temperature, 10.0, atol=0.5)
        assert resolved.ambiguity_resolution == "expected_temperature"
