r"""T1 relaxometry fitting and signal models.

This module provides functions for T1 mapping using inversion recovery (IR),
variable repetition time (VTR) and variable flip angle (VFA) methods.

Signal Models

**Inversion Recovery (General)**:

$$S = S_0 \left(1 - 2 \alpha \exp\left(-\frac{TI}{T_1}\right)
+ \exp\left(-\frac{TR}{T_1}\right)\right)$$

where $\alpha$ is the inversion efficiency (ideally 1.0).

**Inversion Recovery (Classical)**:

$$S = S_0 \left(1 - 2 \alpha \exp\left(-\frac{TI}{T_1}\right)\right)$$

This assumes TR >> T1 so the final term is negligible.

**Variable TR (VTR)**:

$$S = M \left(1 - \exp\left(-\frac{TR}{T_1}\right)\right)$$

where M is the equilibrium magnetisation.

**Variable Flip Angle (VFA, DESPOT1)**: spoiled gradient echo at fixed TR,

$$S = M_0 \sin(\kappa\theta)
\frac{1 - E_1}{1 - E_1 \cos(\kappa\theta)}, \qquad E_1 = \exp(-TR/T_1)$$

where $\theta$ is the nominal flip angle and $\kappa$ the relative transmit
field (B1), so $\kappa\theta$ is the flip angle actually achieved.

References:
    .. [1] Barral, J.K., et al. "A robust methodology for in vivo T1 mapping."
           MRM 64(4):1057-67, 2010.
    .. [2] Keenan, K.E., et al. "Multi-site, multi-platform comparison of MRI T1
           measurement using the system phantom." PLoS One 16(6):e0252966, 2021
           (Eq. 4 VFA signal model, Eq. 5 least-squares objective, Table 3
           protocol).
    .. [3] Helms, G., et al. "Identification of signal bias in the variable flip
           angle method by linear display of the algebraic Ernst equation."
           MRM 66(3):669-77, 2011 (Eq. 22 alpha = f(x) alpha_nom; Eq. 23
           T1_app ~ T1 f(x)^2).
    .. [4] Deoni, S.C.L., et al. "Rapid combined T1 and T2 mapping using gradient
           recalled acquisition in the steady state." MRM 49(3):515-26, 2003
           (Eqs. 2-3 DESPOT1; Eq. 11 optimal two-angle pair).
    .. [5] Stikov, N., et al. "On the accuracy of T1 mapping: searching for
           common ground." MRM 73(2):514-22, 2015.
    .. [6] Yarnykh, V.L. "Optimal radiofrequency and gradient spoiling for
           improved accuracy of T1 and B1 measurements using fast steady-state
           techniques." MRM 63(6):1610-26, 2010.
    .. [7] Preibisch, C., Deichmann, R. "Influence of RF spoiling on the
           stability and accuracy of T1 mapping based on spoiled FLASH with
           varying flip angles." MRM 61(1):125-35, 2009.
    .. [8] Chenevert, T.L., et al. "Errors in quantitative image analysis due to
           platform-dependent image scaling." Transl Oncol 7(1):65-71, 2014.
"""

from dataclasses import dataclass
from enum import Enum
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import least_squares

__all__ = [
    "T1Model",
    "T1Result",
    "T1IRResult",
    "T1VFAResult",
    "T1VTRResult",
    "fit",
    "fit_ir",
    "fit_vfa",
    "fit_vtr",
    "optimal_flip_angles",
    "signal_ir",
    "signal_ir_classical",
    "signal_vfa",
    "signal_vtr",
]


class T1Model(str, Enum):
    """Model to use for T1 mapping."""

    GENERAL = "general"
    """General IR model including TR recovery term."""

    CLASSICAL = "classical"
    """Classical IR model assuming TR >> T1."""

    VTR = "vtr"
    """Variable TR saturation recovery model."""


@dataclass(frozen=True)
class T1Result:
    """Base result of T1 fitting.

    Attributes:
        t1: T1 relaxation time in seconds.
    """

    t1: NDArray[np.floating]


@dataclass(frozen=True)
class T1IRResult(T1Result):
    """Result of inversion recovery T1 fitting.

    Attributes:
        t1: T1 relaxation time in seconds.
        s0: Signal amplitude at equilibrium.
        inversion_efficiency: Inversion efficiency (ideally 1.0).
    """

    s0: NDArray[np.floating]
    inversion_efficiency: NDArray[np.floating]


@dataclass(frozen=True)
class T1VTRResult(T1Result):
    """Result of variable TR T1 fitting.

    Attributes:
        t1: T1 relaxation time in seconds.
        m: Equilibrium magnetisation.
    """

    m: NDArray[np.floating]


@dataclass(frozen=True)
class T1VFAResult(T1Result):
    """Result of variable flip angle T1 fitting.

    Attributes:
        t1: T1 relaxation time in seconds (0 where the fit failed).
        m0: Equilibrium signal M0, including receive gain and T2* decay at the
            echo time (0 where the fit failed). Without B1 correction it is
            scaled by the transmit-field error as well.
        r_squared: Coefficient of determination of the fit (NaN where the fit
            failed). With two flip angles the fit is exact and R² is 1.
    """

    m0: NDArray[np.floating]
    r_squared: NDArray[np.floating]


def signal_ir(
    s0: NDArray[np.floating] | float,
    t1: NDArray[np.floating] | float,
    inversion_times: NDArray[np.floating],
    repetition_times: NDArray[np.floating] | float,
    inversion_efficiency: NDArray[np.floating] | float = 1.0,
) -> NDArray[np.floating]:
    r"""Calculate inversion recovery signal (general model).

    Implements the general IR signal equation:

    $$S = S_0 \left(1 - 2 \alpha \exp\left(-\frac{TI}{T_1}\right)
    + \exp\left(-\frac{TR}{T_1}\right)\right)$$

    Args:
        s0: Signal amplitude at equilibrium.
        t1: T1 relaxation time in seconds.
        inversion_times: Inversion times (TI) in seconds.
        repetition_times: Repetition time(s) (TR) in seconds. Can be scalar or array
            matching inversion_times.
        inversion_efficiency: Inversion efficiency (default 1.0).

    Returns:
        Signal intensity at each inversion time.

    Example:
        ```python
        import numpy as np
        from qmri.relaxometry import t1

        ti = np.array([0.1, 0.5, 1.0, 2.0])
        signal = t1.signal_ir(s0=1000, t1=1.0, inversion_times=ti,
                              repetition_times=5.0)
        ```
    """
    s0 = np.asarray(s0)
    t1_val = np.asarray(t1)
    ti = np.asarray(inversion_times)
    tr = np.asarray(repetition_times)
    alpha = np.asarray(inversion_efficiency)

    result: NDArray[np.floating] = s0 * (
        1 - 2 * alpha * np.exp(-ti / t1_val) + np.exp(-tr / t1_val)
    )
    return result


def signal_ir_classical(
    s0: NDArray[np.floating] | float,
    t1: NDArray[np.floating] | float,
    inversion_times: NDArray[np.floating],
    inversion_efficiency: NDArray[np.floating] | float = 1.0,
) -> NDArray[np.floating]:
    r"""Calculate inversion recovery signal (classical model).

    Implements the classical IR signal equation (assumes TR >> T1):

    $$S = S_0 \left(1 - 2 \alpha \exp\left(-\frac{TI}{T_1}\right)\right)$$

    Args:
        s0: Signal amplitude at equilibrium.
        t1: T1 relaxation time in seconds.
        inversion_times: Inversion times (TI) in seconds.
        inversion_efficiency: Inversion efficiency (default 1.0).

    Returns:
        Signal intensity at each inversion time.
    """
    s0 = np.asarray(s0)
    t1_val = np.asarray(t1)
    ti = np.asarray(inversion_times)
    alpha = np.asarray(inversion_efficiency)

    result: NDArray[np.floating] = s0 * (1 - 2 * alpha * np.exp(-ti / t1_val))
    return result


def signal_vtr(
    m: NDArray[np.floating] | float,
    t1: NDArray[np.floating] | float,
    repetition_times: NDArray[np.floating],
) -> NDArray[np.floating]:
    r"""Calculate variable TR signal.

    Implements the VTR signal equation:

    $$S = M \left(1 - \exp\left(-\frac{TR}{T_1}\right)\right)$$

    Args:
        m: Equilibrium magnetisation.
        t1: T1 relaxation time in seconds.
        repetition_times: Repetition times (TR) in seconds.

    Returns:
        Signal intensity at each TR.

    Example:
        ```python
        import numpy as np
        from qmri.relaxometry import t1

        tr = np.array([0.5, 1.0, 2.0, 4.0])
        signal = t1.signal_vtr(m=1000, t1=1.0, repetition_times=tr)
        ```
    """
    m = np.asarray(m)
    t1_val = np.asarray(t1)
    tr = np.asarray(repetition_times)

    result: NDArray[np.floating] = m * (1 - np.exp(-tr / t1_val))
    return result


def _residual_ir_general(
    x: NDArray[np.floating],
    voxel_signal: NDArray[np.floating],
    ti: NDArray[np.floating],
    tr: NDArray[np.floating],
) -> NDArray[np.floating]:
    """Residual function for general IR model."""
    result: NDArray[np.floating] = voxel_signal - x[1] * (
        1 - 2 * x[2] * np.exp(-ti / x[0]) + np.exp(-tr / x[0])
    )
    return result


def _residual_ir_classical(
    x: NDArray[np.floating],
    voxel_signal: NDArray[np.floating],
    ti: NDArray[np.floating],
) -> NDArray[np.floating]:
    """Residual function for classical IR model."""
    result: NDArray[np.floating] = voxel_signal - x[1] * (
        1 - 2 * x[2] * np.exp(-ti / x[0])
    )
    return result


def _fit_ir_voxel(
    signal: NDArray[np.floating],
    inversion_times: NDArray[np.floating],
    repetition_times: NDArray[np.floating] | float,
    model: Literal["general", "classical"],
) -> NDArray[np.floating] | None:
    """Fit IR model to a single voxel with polarity restoration."""
    ti = np.asarray(inversion_times)
    tr = np.asarray(repetition_times)
    n_ti = len(ti)

    best_cost = np.inf
    best_result: NDArray[np.floating] | None = None

    # Try different polarity restoration points
    for restore_idx in range(n_ti + 1):
        # Apply polarity restoration
        voxel_signal = signal.copy()
        voxel_signal[:restore_idx] = -voxel_signal[:restore_idx]

        # Initial guess: T1=1s, S0=last signal, inv_eff=1
        x0 = np.array([1.0, voxel_signal[-1], 1.0])

        try:
            if model == "general":
                result = least_squares(
                    _residual_ir_general,
                    x0,
                    args=(voxel_signal, ti, tr),
                    method="lm",
                    max_nfev=100000,
                )
            else:  # classical
                result = least_squares(
                    _residual_ir_classical,
                    x0,
                    args=(voxel_signal, ti),
                    method="lm",
                    max_nfev=100000,
                )
            if result.success:
                cost = np.sum(np.abs(result.fun))
                if cost < best_cost:
                    best_cost = cost
                    best_result = result.x
        except Exception:  # noqa: BLE001
            continue

    return best_result


def _residual_vtr(
    x: NDArray[np.floating],
    signal: NDArray[np.floating],
    tr: NDArray[np.floating],
) -> NDArray[np.floating]:
    """Residual function for VTR model."""
    result: NDArray[np.floating] = signal - x[1] * (1 - np.exp(-tr / x[0]))
    return result


def _fit_vtr_voxel(
    signal: NDArray[np.floating],
    repetition_times: NDArray[np.floating],
) -> NDArray[np.floating] | None:
    """Fit VTR model to a single voxel."""
    tr = np.asarray(repetition_times)

    # Initial guess: T1=1s, M=first signal
    x0 = np.array([1.0, signal[0]])

    try:
        result = least_squares(
            _residual_vtr,
            x0,
            args=(signal, tr),
            method="lm",
            max_nfev=100000,
        )
        if result.success:
            return_val: NDArray[np.floating] = result.x
            return return_val
    except Exception:  # noqa: BLE001
        pass

    return None


def fit_ir(
    signal: NDArray[np.floating],
    inversion_times: NDArray[np.floating],
    repetition_times: NDArray[np.floating] | float,
    *,
    model: Literal["general", "classical"] = "general",
    mask: NDArray[np.bool_] | None = None,
    max_t1: float = 20.0,
) -> T1IRResult:
    """Fit T1 using inversion recovery.

    Args:
        signal: Signal intensities. Last dimension corresponds to inversion times.
        inversion_times: Inversion times (TI) in seconds, in ascending order.
        repetition_times: Repetition time(s) (TR) in seconds.
        model: IR model to use (default "general").
        mask: Boolean mask for processing.
        max_t1: Maximum valid T1 value in seconds (default 20.0).

    Returns:
        Fitted T1, S0, and inversion efficiency maps.

    Example:
        ```python
        import numpy as np
        from qmri.relaxometry import t1

        ti = np.array([0.1, 0.5, 1.0, 2.0])
        # Generate synthetic data
        signal = t1.signal_ir(s0=1000, t1=1.2, inversion_times=ti,
                              repetition_times=5.0)
        result = t1.fit_ir(signal, ti, repetition_times=5.0)
        print(f"T1 = {result.t1:.2f} s")
        ```
    """
    signal = np.asarray(signal)
    ti = np.asarray(inversion_times)
    tr = np.asarray(repetition_times)

    if signal.shape[-1] != len(ti):
        msg = (
            f"Signal has {signal.shape[-1]} time points, "
            f"but {len(ti)} inversion times provided"
        )
        raise ValueError(msg)

    # Handle 1D case (single voxel)
    if signal.ndim == 1:
        result = _fit_ir_voxel(signal, ti, tr, model)
        if result is None:
            result = np.zeros(3)
        t1_val = np.clip(result[0], 0, max_t1)
        if not np.isfinite(t1_val):
            t1_val = 0.0
        return T1IRResult(
            t1=np.asarray(t1_val),
            s0=np.asarray(result[1]),
            inversion_efficiency=np.asarray(result[2]),
        )

    # Multi-dimensional case
    spatial_shape = signal.shape[:-1]
    flat_signal = signal.reshape(-1, signal.shape[-1])
    n_voxels = flat_signal.shape[0]

    flat_mask = np.ones(n_voxels, dtype=bool)
    if mask is not None:
        flat_mask = mask.reshape(-1)

    # Results array: [T1, S0, inv_eff]
    flat_result = np.zeros((n_voxels, 3), dtype=np.float64)

    for idx in range(n_voxels):
        if not flat_mask[idx]:
            continue
        voxel_result = _fit_ir_voxel(flat_signal[idx], ti, tr, model)
        if voxel_result is not None:
            flat_result[idx] = voxel_result

    # Clean up T1 values
    t1_flat = flat_result[:, 0]
    t1_flat[~np.isfinite(t1_flat)] = 0.0
    t1_flat[t1_flat < 0] = 0.0
    t1_flat[t1_flat > max_t1] = 0.0

    result_shape = spatial_shape
    return T1IRResult(
        t1=t1_flat.reshape(result_shape),
        s0=flat_result[:, 1].reshape(result_shape),
        inversion_efficiency=flat_result[:, 2].reshape(result_shape),
    )


def fit_vtr(
    signal: NDArray[np.floating],
    repetition_times: NDArray[np.floating],
    *,
    mask: NDArray[np.bool_] | None = None,
    max_t1: float = 20.0,
) -> T1VTRResult:
    """Fit T1 using variable TR method.

    Args:
        signal: Signal intensities. Last dimension corresponds to TRs.
        repetition_times: Repetition times (TR) in seconds, in ascending order.
        mask: Boolean mask for processing.
        max_t1: Maximum valid T1 value in seconds (default 20.0).

    Returns:
        Fitted T1 and M maps.

    Example:
        ```python
        import numpy as np
        from qmri.relaxometry import t1

        tr = np.array([0.5, 1.0, 2.0, 4.0])
        signal = t1.signal_vtr(m=1000, t1=1.2, repetition_times=tr)
        result = t1.fit_vtr(signal, tr)
        print(f"T1 = {result.t1:.2f} s")
        ```
    """
    signal = np.asarray(signal)
    tr = np.asarray(repetition_times)

    if signal.shape[-1] != len(tr):
        msg = (
            f"Signal has {signal.shape[-1]} time points, "
            f"but {len(tr)} repetition times provided"
        )
        raise ValueError(msg)

    # Handle 1D case (single voxel)
    if signal.ndim == 1:
        result = _fit_vtr_voxel(signal, tr)
        if result is None:
            result = np.zeros(2)
        t1_val = np.clip(result[0], 0, max_t1)
        if not np.isfinite(t1_val):
            t1_val = 0.0
        return T1VTRResult(
            t1=np.asarray(t1_val),
            m=np.asarray(result[1]),
        )

    # Multi-dimensional case
    spatial_shape = signal.shape[:-1]
    flat_signal = signal.reshape(-1, signal.shape[-1])
    n_voxels = flat_signal.shape[0]

    flat_mask = np.ones(n_voxels, dtype=bool)
    if mask is not None:
        flat_mask = mask.reshape(-1)

    # Results array: [T1, M]
    flat_result = np.zeros((n_voxels, 2), dtype=np.float64)

    for idx in range(n_voxels):
        if not flat_mask[idx]:
            continue
        voxel_result = _fit_vtr_voxel(flat_signal[idx], tr)
        if voxel_result is not None:
            flat_result[idx] = voxel_result

    # Clean up T1 values
    t1_flat = flat_result[:, 0]
    t1_flat[~np.isfinite(t1_flat)] = 0.0
    t1_flat[t1_flat < 0] = 0.0
    t1_flat[t1_flat > max_t1] = 0.0

    result_shape = spatial_shape
    return T1VTRResult(
        t1=t1_flat.reshape(result_shape),
        m=flat_result[:, 1].reshape(result_shape),
    )


def signal_vfa(
    m0: NDArray[np.floating] | float,
    t1: NDArray[np.floating] | float,
    flip_angles: NDArray[np.floating],
    repetition_time: float,
    b1: NDArray[np.floating] | float = 1.0,
) -> NDArray[np.floating]:
    r"""Calculate the spoiled gradient echo signal at variable flip angle.

    Implements the steady-state spoiled gradient echo (Ernst) equation:

    $$S = M_0 \sin(\kappa\theta)
    \frac{1 - E_1}{1 - E_1 \cos(\kappa\theta)}, \qquad E_1 = \exp(-TR/T_1)$$

    T2* decay at the echo time is common to every flip angle and is absorbed
    into $M_0$. Perfect spoiling is assumed.

    Args:
        m0: Equilibrium magnetisation.
        t1: T1 relaxation time in seconds.
        flip_angles: Nominal flip angles in **degrees**.
        repetition_time: Repetition time (TR) in seconds.
        b1: Relative transmit field $\kappa$ (achieved / nominal flip angle).

    Returns:
        Signal intensity at each flip angle.

    Example:
        ```python
        import numpy as np
        from qmri.relaxometry import t1

        fa = np.array([2.0, 5.0, 10.0, 15.0])
        signal = t1.signal_vfa(m0=1000, t1=1.0, flip_angles=fa, repetition_time=0.015)
        ```
    """
    m0_val = np.asarray(m0)
    t1_val = np.asarray(t1)
    alpha = np.deg2rad(np.asarray(flip_angles)) * np.asarray(b1)
    e1 = np.exp(-repetition_time / t1_val)

    result: NDArray[np.floating] = (
        m0_val * np.sin(alpha) * (1 - e1) / (1 - e1 * np.cos(alpha))
    )
    return result


def _vfa_linear(
    signal: NDArray[np.floating],
    alpha: NDArray[np.floating],
    repetition_time: float,
) -> NDArray[np.floating] | None:
    """Linear DESPOT1 estimate: regress S/sin(a) on S/tan(a); slope = E1.

    ``alpha`` is the B1-scaled flip angle in radians. Returns ``[T1, M0]``, or
    None when the regression is undefined or gives a slope outside (0, 1).
    """
    x = signal / np.tan(alpha)
    y = signal / np.sin(alpha)
    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(y))) or np.ptp(x) <= 0:
        return None
    try:
        slope, intercept = np.polyfit(x, y, 1)
    except (np.linalg.LinAlgError, ValueError):
        return None
    if not 0 < slope < 1:
        return None
    t1_val = -repetition_time / np.log(slope)
    m0_val = intercept / (1 - slope)
    return np.array([t1_val, m0_val])


def _residual_vfa(
    x: NDArray[np.floating],
    signal: NDArray[np.floating],
    alpha: NDArray[np.floating],
    tr: float,
) -> NDArray[np.floating]:
    """Residual function for the VFA model (alpha already B1-scaled, radians)."""
    e1 = np.exp(-tr / x[0])
    result: NDArray[np.floating] = signal - x[1] * np.sin(alpha) * (1 - e1) / (
        1 - e1 * np.cos(alpha)
    )
    return result


_FAILED = np.array([0.0, 0.0, np.nan])


def _fit_vfa_voxel(
    signal: NDArray[np.floating],
    alpha: NDArray[np.floating],
    repetition_time: float,
    method: Literal["nlls", "linear"],
    max_t1: float,
) -> NDArray[np.floating]:
    """Fit one voxel; return ``[T1, M0, R²]``, or ``[0, 0, nan]`` on failure.

    A voxel fails when its signal or flip angles are not finite, its signal is
    zero or constant, the fit does not converge, or the fitted T1 is not below
    ``max_t1``.
    """
    if (
        not np.all(np.isfinite(signal))
        or not np.all(np.isfinite(alpha))
        or np.max(signal) <= 0
        or np.ptp(signal) <= 0
    ):
        return _FAILED
    linear = _vfa_linear(signal, alpha, repetition_time)
    if method == "linear":
        params = linear
    else:
        if linear is not None and np.all(np.isfinite(linear)) and linear[1] > 0:
            x0 = np.array([min(linear[0], 0.5 * max_t1), linear[1]])
        else:
            x0 = np.array([min(1.0, 0.5 * max_t1), float(np.max(signal)) * 10.0])
        params = None
        try:
            # Bound well above max_t1 so that a T1 beyond it is detected, not pinned.
            result = least_squares(
                _residual_vfa,
                x0,
                args=(signal, alpha, repetition_time),
                bounds=([1e-6, 0.0], [10.0 * max_t1, np.inf]),
                method="trf",
                max_nfev=10000,
            )
            if result.success:
                params = result.x
        except (ValueError, np.linalg.LinAlgError):
            params = None
    if params is None or not np.all(np.isfinite(params)):
        return _FAILED
    t1_val, m0_val = float(params[0]), float(params[1])
    if not 0 < t1_val < max_t1 or m0_val <= 0:
        return _FAILED
    residual = _residual_vfa(np.array([t1_val, m0_val]), signal, alpha, repetition_time)
    total = float(np.sum((signal - signal.mean()) ** 2))
    r_squared = 1.0 - float(np.sum(residual**2)) / total if total > 0 else np.nan
    return np.array([t1_val, m0_val, r_squared])


def fit_vfa(
    signal: NDArray[np.floating],
    flip_angles: NDArray[np.floating],
    repetition_time: float,
    *,
    b1: NDArray[np.floating] | float = 1.0,
    method: Literal["nlls", "linear"] = "nlls",
    mask: NDArray[np.bool_] | None = None,
    max_t1: float = 20.0,
) -> T1VFAResult:
    """Fit T1 using the variable flip angle (DESPOT1) method.

    The default ``"nlls"`` method fits the spoiled gradient echo signal by
    non-linear least squares, as Keenan et al. (2021, Eqs. 4-5) did, starting
    from the linear DESPOT1 estimate (Deoni et al. 2003, Eqs. 2-3).
    ``"linear"`` returns the linear estimate alone; it is biased at low SNR
    (Stikov et al. 2015), so treat it as an initialiser.

    The fit is only as good as the flip angles. In the small-angle limit the
    apparent T1 is T1 times the square of the ratio of achieved to nominal flip
    angle (Helms et al. 2011, Eq. 23): a 10 % under-rotation reads about 19 %
    low (Keenan et al. 2021: "approximately 20 %"). Pass a B1 map (``b1``,
    achieved / nominal, so the angle is ``b1 * nominal`` as in Helms et al. 2011,
    Eq. 22) to correct for it.

    Incomplete RF spoiling is not modelled, and neither the fit nor B1
    correction removes it. At vendor default RF phase increments (GE 115.4°,
    Philips 150°: Yarnykh 2010; Siemens 50°: Helms et al. 2011) apparent T1 ran
    about 5-28 % high in Yarnykh's long-T2 phantom solution under weak spoiling
    (our reading of his Fig. 4), and 12 % high at 50° in Preibisch & Deichmann's
    phantom after B1 correction. Long-T2 samples such as phantom vials are the
    most affected. Report such results as apparent T1, or use strong spoiling
    (Yarnykh 2010, simulated for brain tissues: TR 15-20 ms, spoiler area
    280-450 mT·ms/m, phase increment 169°, < 2 % error).

    Images acquired as separate series must share the same receive gain, TR and
    TE (Keenan et al. 2021, Table 3: "use Manual Prescan"); on Philips compare
    floating-point values (Chenevert et al. 2014).

    Voxels whose signal or B1 is missing, zero, constant or not finite, whose
    fit fails, or whose T1 is not below ``max_t1`` return T1 = 0, M0 = 0 and
    R² = NaN.

    Args:
        signal: Signal intensities. Last dimension corresponds to flip angles.
        flip_angles: Nominal flip angles in **degrees**, each in (0, 180).
        repetition_time: Repetition time (TR) in seconds.
        b1: Relative transmit field (achieved / nominal flip angle), scalar or
            with the spatial shape of ``signal`` (default 1.0, no correction).
        method: ``"nlls"`` (default) or ``"linear"``.
        mask: Boolean mask with the spatial shape of ``signal``.
        max_t1: T1 values at or above this (seconds) are treated as failures
            (default 20.0).

    Returns:
        Fitted T1, M0 and R².

    Raises:
        ValueError: If the number of flip angles does not match the signal, fewer
            than two distinct flip angles are given, an angle is outside
            (0, 180) degrees, or ``b1`` or ``mask`` has the wrong shape.

    Example:
        ```python
        import numpy as np
        from qmri.relaxometry import t1

        fa = np.array([2.0, 5.0, 10.0, 15.0])
        signal = t1.signal_vfa(m0=1000, t1=1.2, flip_angles=fa, repetition_time=0.015)
        result = t1.fit_vfa(signal, fa, repetition_time=0.015)
        print(f"T1 = {float(result.t1):.2f} s")
        ```
    """
    signal = np.asarray(signal, dtype=np.float64)
    angles = np.asarray(flip_angles, dtype=np.float64)

    if signal.shape[-1] != len(angles):
        msg = (
            f"Signal has {signal.shape[-1]} time points, "
            f"but {len(angles)} flip angles provided"
        )
        raise ValueError(msg)
    if len(np.unique(angles)) < 2:
        msg = "At least two distinct flip angles are required"
        raise ValueError(msg)
    if not np.all((angles > 0) & (angles < 180)):
        msg = "Flip angles must be between 0 and 180 degrees (exclusive)"
        raise ValueError(msg)

    spatial_shape = signal.shape[:-1]
    try:
        b1_arr = np.broadcast_to(np.asarray(b1, dtype=np.float64), spatial_shape)
    except ValueError as error:
        msg = f"b1 shape {np.shape(b1)} does not match spatial shape {spatial_shape}"
        raise ValueError(msg) from error
    if mask is not None and np.shape(mask) != spatial_shape:
        msg = (
            f"mask shape {np.shape(mask)} does not match spatial shape {spatial_shape}"
        )
        raise ValueError(msg)
    alpha_nominal = np.deg2rad(angles)

    flat_signal = signal.reshape(-1, signal.shape[-1])
    flat_b1 = b1_arr.reshape(-1)
    n_voxels = flat_signal.shape[0]
    flat_mask = (
        np.ones(n_voxels, dtype=bool)
        if mask is None
        else np.asarray(mask, dtype=bool).reshape(-1)
    )
    flat_result = np.tile(_FAILED, (n_voxels, 1))

    for idx in range(n_voxels):
        b1_voxel = flat_b1[idx]
        if not flat_mask[idx] or not np.isfinite(b1_voxel) or b1_voxel <= 0:
            continue
        flat_result[idx] = _fit_vfa_voxel(
            flat_signal[idx], alpha_nominal * b1_voxel, repetition_time, method, max_t1
        )

    return T1VFAResult(
        t1=flat_result[:, 0].reshape(spatial_shape),
        m0=flat_result[:, 1].reshape(spatial_shape),
        r_squared=flat_result[:, 2].reshape(spatial_shape),
    )


def optimal_flip_angles(
    t1: float,
    repetition_time: float,
    signal_fraction: float = 0.71,
) -> tuple[float, float]:
    r"""Two-angle DESPOT1 flip angles that maximise T1 precision.

    Deoni et al. (2003) show that the precision of a two-angle VFA measurement is
    best when both signals equal ``signal_fraction`` (0.71) of the signal at the
    Ernst angle. The two angles are (Deoni et al. 2003, Eq. 11)

    $$\alpha = \cos^{-1}\left[\frac{f^2 E_1 \pm (1 - E_1^2)\sqrt{1 - f^2}}
    {1 - E_1^2 (1 - f^2)}\right], \qquad E_1 = \exp(-TR/T_1)$$

    With $f = 1$ both reduce to the Ernst angle.

    Two angles fit the model exactly, so the fit residual cannot reveal a biased
    signal (from spoiling, B1 or scaling between series). Acquire more angles
    when the result will be checked against a reference.

    Args:
        t1: Expected T1 in seconds (choose the middle of the range of interest).
        repetition_time: Repetition time (TR) in seconds.
        signal_fraction: Fraction $f$ of the Ernst-angle signal (default 0.71).

    Returns:
        The low and high flip angles in degrees.

    Raises:
        ValueError: If ``signal_fraction`` is not in (0, 1].

    Example:
        ```python
        from qmri.relaxometry import t1

        low, high = t1.optimal_flip_angles(t1=1.0, repetition_time=0.8)
        # 28.8 and 111.9 degrees (Deoni et al. 2003, Fig. 1a: 29 and 112)
        ```
    """
    if not 0 < signal_fraction <= 1:
        msg = "signal_fraction must be in (0, 1]"
        raise ValueError(msg)
    f = signal_fraction
    e1 = float(np.exp(-repetition_time / t1))
    root = (1 - e1**2) * np.sqrt(1 - f**2)
    denominator = 1 - e1**2 * (1 - f**2)
    high = float(np.degrees(np.arccos((f**2 * e1 - root) / denominator)))
    low = float(np.degrees(np.arccos(np.clip((f**2 * e1 + root) / denominator, -1, 1))))
    return low, high


def fit(
    signal: NDArray[np.floating],
    time_points: NDArray[np.floating],
    *,
    method: Literal["ir", "ir_classical", "vtr", "vfa"] = "ir",
    repetition_times: NDArray[np.floating] | float | None = None,
    mask: NDArray[np.bool_] | None = None,
    max_t1: float = 20.0,
    b1: NDArray[np.floating] | float | None = None,
) -> T1IRResult | T1VTRResult | T1VFAResult:
    """Fit T1 using specified method.

    This is a convenience function that dispatches to the appropriate
    fitting function based on the method parameter.

    Args:
        signal: Signal intensities. Last dimension corresponds to time points.
        time_points: Time points in seconds (TI for IR methods, TR for VTR),
            or nominal flip angles in degrees for VFA.
        method: Fitting method (default "ir").
        repetition_times: TR values for IR methods (required for "ir",
            "ir_classical" and "vfa"; a single TR for "vfa").
        mask: Boolean mask for processing.
        max_t1: Maximum valid T1 value in seconds (default 20.0).
        b1: Relative transmit field for "vfa" (scalar or map); not accepted by
            the other methods.

    Returns:
        Fitted parameters depending on method.
    """
    if b1 is not None and method != "vfa":
        msg = f"b1 applies only to method 'vfa', not '{method}'"
        raise ValueError(msg)
    if method in ("ir", "ir_classical"):
        if repetition_times is None:
            msg = f"repetition_times required for method '{method}'"
            raise ValueError(msg)
        model: Literal["general", "classical"] = (
            "general" if method == "ir" else "classical"
        )
        return fit_ir(
            signal,
            time_points,
            repetition_times,
            model=model,
            mask=mask,
            max_t1=max_t1,
        )
    elif method == "vtr":
        return fit_vtr(signal, time_points, mask=mask, max_t1=max_t1)
    elif method == "vfa":
        if repetition_times is None:
            msg = "repetition_times (a single TR) required for method 'vfa'"
            raise ValueError(msg)
        tr_values = np.atleast_1d(np.asarray(repetition_times, dtype=np.float64))
        if len(np.unique(tr_values)) != 1:
            msg = "method 'vfa' needs one repetition time for every flip angle"
            raise ValueError(msg)
        return fit_vfa(
            signal,
            time_points,
            float(tr_values[0]),
            b1=1.0 if b1 is None else b1,
            mask=mask,
            max_t1=max_t1,
        )
    else:
        msg = f"Unknown method: {method}"
        raise ValueError(msg)
