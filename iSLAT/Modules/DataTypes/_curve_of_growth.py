"""Curve-of-growth integral of isolated lines, and the prefactor that turns it into an intensity.

The single implementation used by every intensity path: ``Intensity._fint_multi``
(lists without blends), ``Intensity.calc_intensity_batch_fast``, the
``curve_growth_no_overlap`` strategy and the isolated lines of the per-line
overlap integral (``_overlap_perline``).

For a line with a Gaussian profile, tau(x) = tau_0 * exp(-x^2) with x the
offset from the line centre in Doppler parameters b = dv / (2 sqrt(ln 2)),
and the line-integrated intensity is

    I = (1 / (2 sqrt(ln 2))) * 1e5 * dv * (nu / c) * S_nu * F(tau_0),
    F(tau_0) = integral (1 - exp(-tau_0 exp(-x^2))) dx,

evaluated here by quadrature: F = sum_q w_q (1 - exp(-tau_0 exp(-x_q^2))).

Both functions work in the precision of their input, so the float32 batch
path and the float64 paths share them.  This module depends on NumPy only, so
``Intensity`` and ``_overlap_perline`` can both import it.
"""
from __future__ import annotations

import numpy as np

__all__ = ["SQRT_LN2_INV", "cog_isolated", "line_prefactor"]

#: 1 / (2 sqrt(ln 2)) ~ 0.6005: Doppler parameter b per unit FWHM.
SQRT_LN2_INV = 1.0 / (2.0 * np.sqrt(np.log(2.0)))


def _quadrature(center_tau: np.ndarray, exp_x2: np.ndarray, w: np.ndarray) -> np.ndarray:
    """``sum_q w_q (1 - exp(-tau exp(-x_q^2)))`` over the last axis added to *center_tau*."""
    tau_exp = center_tau[..., np.newaxis] * exp_x2
    np.negative(tau_exp, out=tau_exp)
    np.expm1(tau_exp, out=tau_exp)
    np.negative(tau_exp, out=tau_exp)
    return tau_exp @ w


def cog_isolated(center_tau: np.ndarray, exp_x2: np.ndarray, w: np.ndarray, *,
                 thin_tau: float | None = None, thin_slope: float | None = None) -> np.ndarray:
    """Curve-of-growth integral F(tau_0) of lines without neighbours.

    Parameters
    ----------
    center_tau : np.ndarray
        Line-centre optical depths, ``(n_cond, n_lines)`` (any shape without
        the thin shortcut).  The result has its shape and dtype.
    exp_x2, w : np.ndarray, shape ``(n_quad,)``
        ``exp(-x_q^2)`` at the quadrature nodes and the quadrature weights.
        They are used in the dtype of *center_tau*.
    thin_tau : float, optional
        Enables the thin-line shortcut: lines whose largest tau over the
        conditions is below *thin_tau* use the linear limit
        ``F = tau_0 * thin_slope`` instead of the quadrature.  ``None`` (the
        default) evaluates the quadrature for every line.
    thin_slope : float, optional
        Slope of the linear limit, ``sum_q w_q exp(-x_q^2)`` (about sqrt(pi)).
        Computed from *exp_x2* and *w* when not given.

    Returns
    -------
    np.ndarray
        F(tau_0), same shape and dtype as *center_tau*.
    """
    dtype = center_tau.dtype
    exp_x2 = np.asarray(exp_x2, dtype=dtype)
    w = np.asarray(w, dtype=dtype)
    if thin_tau is None:
        return _quadrature(center_tau, exp_x2, w)

    if thin_slope is None:
        thin_slope = float(np.dot(w, exp_x2))
    thin_slope = dtype.type(thin_slope)
    thin_tau = dtype.type(thin_tau)

    # Classify each line by its largest tau over the conditions
    tau_max = np.max(center_tau, axis=0) if center_tau.shape[0] > 1 else center_tau[0]
    if tau_max.size == 0:
        return _quadrature(center_tau, exp_x2, w)

    if tau_max.max() < thin_tau:                 # every line thin
        return center_tau * thin_slope
    if tau_max.min() >= thin_tau:                # no line thin
        return _quadrature(center_tau, exp_x2, w)

    # Mixed: linear limit for the thin lines, quadrature for the rest
    fint = np.empty_like(center_tau)
    thin = tau_max < thin_tau
    normal = ~thin
    fint[:, thin] = center_tau[:, thin] * thin_slope
    fint[:, normal] = _quadrature(center_tau[:, normal], exp_x2, w)
    return fint


def line_prefactor(freq_ratio: np.ndarray, source: np.ndarray, dv: np.ndarray,
                   sqrt_ln2_inv: float = SQRT_LN2_INV) -> np.ndarray:
    """``(1 / (2 sqrt(ln 2))) * 1e5 * dv * (nu / c) * S_nu``, shape ``(n_cond, n_lines)``.

    Multiplied by F(tau_0) this is the line-integrated intensity.  The 1e5
    converts dv from km/s to cm/s.  The result is a new array in the dtype of
    ``freq_ratio * source``; *dv* and the constant are cast to it first.

    Parameters
    ----------
    freq_ratio : np.ndarray, shape ``(1, n_lines)``
        ``nu / c`` per line.
    source : np.ndarray, shape ``(n_cond, n_lines)``
        Source function per condition and line (B_nu(T) in LTE).
    dv : np.ndarray, shape ``(n_cond,)``
        Intrinsic line width (FWHM) in km/s per condition.
    sqrt_ln2_inv : float
        ``1 / (2 sqrt(ln 2))``; defaults to :data:`SQRT_LN2_INV`.
    """
    out = np.multiply(freq_ratio, source)
    out *= out.dtype.type(sqrt_ln2_inv * 1e5)
    out *= np.asarray(dv, dtype=out.dtype)[:, np.newaxis]
    return out
