"""Tests for the shared isolated-line curve-of-growth integral (``_curve_of_growth``)."""
from decimal import Decimal, getcontext

import numpy as np
import pytest

from iSLAT.Modules.DataTypes._curve_of_growth import (
    SQRT_LN2_INV,
    cog_isolated,
    line_prefactor,
)
from iSLAT.Modules.DataTypes.Intensity import Intensity


def _rule(n=20, half_width=6.0):
    x, w = np.polynomial.legendre.leggauss(n)
    x, w = half_width * x, half_width * w
    return np.exp(-x * x), w


def _reference(tau, exp_x2, w):
    """sum_q w_q (1 - exp(-tau exp(-x_q^2))) to 50 digits."""
    getcontext().prec = 50
    t = Decimal(float(tau))
    return float(sum(Decimal(float(wq)) * (1 - (-t * Decimal(float(eq))).exp())
                     for wq, eq in zip(w, exp_x2)))


class TestQuadrature:
    @pytest.mark.parametrize("tau", [1e-18, 1e-14, 1e-10, 1e-6, 1e-2, 1.0, 1e2, 1e4])
    def test_matches_high_precision_reference(self, tau):
        """Accurate to rounding at every tau, including very weak lines (no 1 - exp cancellation)."""
        exp_x2, w = _rule()
        got = cog_isolated(np.array([[tau]]), exp_x2, w)[0, 0]
        assert got == pytest.approx(_reference(tau, exp_x2, w), rel=1e-14)

    @pytest.mark.parametrize("dtype", [np.float32, np.float64])
    def test_keeps_dtype_and_shape(self, dtype):
        exp_x2, w = _rule()
        tau = np.logspace(-4, 3, 12, dtype=dtype).reshape(3, 4)
        for kwargs in ({}, {"thin_tau": 0.01}):
            out = cog_isolated(tau, exp_x2, w, **kwargs)
            assert out.dtype == dtype
            assert out.shape == tau.shape

    def test_any_shape_without_shortcut(self):
        exp_x2, w = _rule()
        tau = np.logspace(-3, 2, 24).reshape(2, 3, 4)
        np.testing.assert_array_equal(cog_isolated(tau, exp_x2, w).ravel(),
                                      cog_isolated(tau.reshape(1, -1), exp_x2, w).ravel())

    def test_empty(self):
        exp_x2, w = _rule()
        for kwargs in ({}, {"thin_tau": 0.01}):
            assert cog_isolated(np.empty((2, 0)), exp_x2, w, **kwargs).shape == (2, 0)


class TestThinShortcut:
    def test_all_thin_is_linear(self):
        exp_x2, w = _rule()
        tau = np.array([[1e-5, 3e-3], [2e-4, 9e-3]])
        slope = float(np.dot(w, exp_x2))
        np.testing.assert_array_equal(cog_isolated(tau, exp_x2, w, thin_tau=0.01), tau * slope)

    def test_mixed_classifies_by_largest_tau_over_conditions(self):
        """A line is thin only when it is below the threshold in every condition."""
        exp_x2, w = _rule()
        tau = np.array([[1e-3, 1e-3, 5.0],
                        [2e-3, 0.5, 9.0]])
        out = cog_isolated(tau, exp_x2, w, thin_tau=0.01)
        full = cog_isolated(tau, exp_x2, w)
        slope = float(np.dot(w, exp_x2))
        np.testing.assert_array_equal(out[:, 0], tau[:, 0] * slope)   # thin in both
        np.testing.assert_array_equal(out[:, 1:], full[:, 1:])          # thick somewhere
        assert out[0, 1] == full[0, 1]                                  # tau=1e-3 but not shortcut

    def test_slope_defaults_to_rule_sum(self):
        exp_x2, w = _rule()
        tau = np.array([[1e-4, 2e-3]])
        np.testing.assert_array_equal(
            cog_isolated(tau, exp_x2, w, thin_tau=0.01),
            cog_isolated(tau, exp_x2, w, thin_tau=0.01, thin_slope=float(np.dot(w, exp_x2))))


class TestLinePrefactor:
    def _inputs(self, dtype):
        rng = np.random.default_rng(0)
        freq_ratio = rng.uniform(600.0, 900.0, (1, 7)).astype(dtype)
        source = rng.uniform(1e-6, 1e-3, (3, 7)).astype(dtype)
        dv = np.array([0.7, 1.0, 2.5])
        return freq_ratio, source, dv

    def test_float64_matches_explicit_product(self):
        freq_ratio, source, dv = self._inputs(np.float64)
        expected = np.multiply(freq_ratio, source)
        expected *= SQRT_LN2_INV * 1e5
        expected *= dv[:, None]
        np.testing.assert_array_equal(line_prefactor(freq_ratio, source, dv), expected)

    def test_float32_is_computed_in_float32(self):
        freq_ratio, source, dv = self._inputs(np.float32)
        expected = np.multiply(freq_ratio, source)
        expected *= np.float32(SQRT_LN2_INV * 1e5)
        expected *= dv.astype(np.float32)[:, None]
        got = line_prefactor(freq_ratio, source, dv)
        assert got.dtype == np.float32
        np.testing.assert_array_equal(got, expected)

    def test_intensity_uses_the_shared_constant(self):
        assert Intensity._SQRT_LN2_INV == SQRT_LN2_INV
