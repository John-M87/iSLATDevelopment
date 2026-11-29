"""Tests for the configurable curve-of-growth quadrature rule.

``Intensity.set_quadrature(points, half_width)`` sets the Gauss-Legendre rule
(20 nodes on plus or minus 6 Doppler parameters by default); the user settings
``intensity_quadrature_points`` / ``intensity_quadrature_half_width`` set it
when iSLAT loads its settings.  Covers the default rule (unchanged), the
validation, cache invalidation in ``Intensity`` and ``Molecule``, the core
nodes of the overlap integral, accuracy against adaptive quadrature, and the
settings path.
"""
import json
import os

import numpy as np
import pytest
from scipy.integrate import quad

import iSLAT.Constants as c
from iSLAT.Modules.DataTypes import _overlap_perline
from iSLAT.Modules.DataTypes.Intensity import (
    QUADRATURE_HALF_WIDTH_SETTING_KEY,
    QUADRATURE_POINTS_SETTING_KEY,
    Intensity,
    apply_quadrature_settings,
)
from tests.plotting.test_plot_views import _make_test_line_list, _make_test_molecule

THICK = dict(t_kin=500.0, n_mol=1e22, dv=1.0, method="curve_growth")
TWO_SQRT_LN2 = 2 * np.sqrt(np.log(2))


@pytest.fixture(autouse=True)
def default_rule():
    """Every test starts and ends with the default rule (it is class-level state)."""
    Intensity.set_quadrature(Intensity.DEFAULT_QUADRATURE_POINTS, Intensity.DEFAULT_QUADRATURE_HALF_WIDTH)
    Intensity._initialize_gauss_quad()      # the rule is otherwise built on first use
    yield
    Intensity.set_quadrature(Intensity.DEFAULT_QUADRATURE_POINTS, Intensity.DEFAULT_QUADRATURE_HALF_WIDTH)


def _bare_fint(freq, tau, dv):
    """Curve-of-growth factors from ``_fint_multi`` with unit physical factors."""
    obj = Intensity.__new__(Intensity)
    for slot in Intensity.__slots__:
        setattr(obj, slot, None)
    Intensity._initialize_gauss_quad()
    n = len(freq)
    out = obj._fint_multi(np.asarray(tau, float)[None, :], np.array([float(dv)]), np.ones((1, n)),
                          np.ones((1, n)), Intensity._SQRT_LN2_INV, np.asarray(freq, float))
    return out[0] / (Intensity._SQRT_LN2_INV * 1e5 * dv)


def _exact_isolated(tau):
    return quad(lambda u: -np.expm1(-tau * np.exp(-u * u)), -12, 12, limit=200, epsrel=1e-13, epsabs=0)[0]


def _exact_pair_first(t1, t2, sep_fwhm):
    """Exact share of the first line of a pair *sep_fwhm* FWHM apart."""
    d = sep_fwhm * TWO_SQRT_LN2

    def integrand(u):
        tot = t1 * np.exp(-u * u) + t2 * np.exp(-(u - d) ** 2)
        return t1 * np.exp(-u * u) * (-np.expm1(-tot) / tot)

    return quad(integrand, -14, 14 + d, points=[0, d], limit=400, epsrel=1e-12, epsabs=0)[0]


# ======================================================================
# The rule itself
# ======================================================================
class TestRule:
    def test_default_rule_is_20_gauss_legendre_nodes_on_plus_minus_6(self):
        x, w = np.polynomial.legendre.leggauss(20)
        assert Intensity.quadrature() == (20, 6.0)
        np.testing.assert_array_equal(Intensity._GAUSS_QUAD_X, 6.0 * x)
        np.testing.assert_array_equal(Intensity._GAUSS_QUAD_W, 6.0 * w)
        np.testing.assert_array_equal(Intensity._GAUSS_QUAD_EXP, np.exp(-(6.0 * x) ** 2))

    def test_set_quadrature_builds_the_new_rule(self):
        assert Intensity.set_quadrature(40, 8.0) == (40, 8.0)
        x, w = np.polynomial.legendre.leggauss(40)
        np.testing.assert_array_equal(Intensity._GAUSS_QUAD_X, 8.0 * x)
        np.testing.assert_array_equal(Intensity._GAUSS_QUAD_W, 8.0 * w)
        assert Intensity._GAUSS_QUAD_SQRT_PI_SUM == pytest.approx(np.sqrt(np.pi), rel=1e-9)

    def test_none_keeps_the_current_value(self):
        Intensity.set_quadrature(30, 7.0)
        assert Intensity.set_quadrature(points=50) == (50, 7.0)
        assert Intensity.set_quadrature(half_width=5.0) == (50, 5.0)

    def test_whole_float_points_are_accepted(self):
        assert Intensity.set_quadrature(30.0, 6) == (30, 6.0)

    def test_same_rule_does_not_invalidate_results(self):
        version = Intensity._GAUSS_QUAD_VERSION
        Intensity.set_quadrature(20, 6.0)
        assert Intensity._GAUSS_QUAD_VERSION == version

    @pytest.mark.parametrize("points", [1, 0, -5, 2.5, "20", True, [20]])
    def test_invalid_points_raise(self, points):
        with pytest.raises(ValueError):
            Intensity.set_quadrature(points=points)
        assert Intensity.quadrature() == (20, 6.0)

    @pytest.mark.parametrize("half_width", [0, -1.0, float("nan"), float("inf"), "6", True, [6]])
    def test_invalid_half_width_raises(self, half_width):
        with pytest.raises(ValueError):
            Intensity.set_quadrature(half_width=half_width)
        assert Intensity.quadrature() == (20, 6.0)


# ======================================================================
# Core nodes of the overlap integral
# ======================================================================
class TestCoreNodes:
    def test_default_rule_keeps_the_12_central_nodes(self):
        assert _overlap_perline.core_nodes(Intensity._GAUSS_QUAD_X) == slice(4, 16)

    @pytest.mark.parametrize("points, half_width", [(40, 8.0), (12, 4.0), (64, 10.0)])
    def test_core_is_where_the_profile_is_not_negligible(self, points, half_width):
        Intensity.set_quadrature(points, half_width)
        x = Intensity._GAUSS_QUAD_X
        core = _overlap_perline.core_nodes(x)
        inside = np.zeros(points, bool)
        inside[core] = True
        assert np.all(np.exp(-x[inside] ** 2) > _overlap_perline.CORE_EXP_MIN)
        assert np.all(np.exp(-x[~inside] ** 2) <= _overlap_perline.CORE_EXP_MIN)


# ======================================================================
# Results follow the rule
# ======================================================================
class TestResultsFollowTheRule:
    def test_calc_intensity_recomputes_after_a_rule_change(self):
        inten = Intensity(_make_test_line_list())
        inten.calc_intensity(**THICK)
        before = inten._intensity.copy()

        Intensity.set_quadrature(60, 8.0)
        inten.calc_intensity(**THICK)                 # same parameters: must not be a cache hit
        fresh = Intensity(_make_test_line_list())
        fresh.calc_intensity(**THICK)
        np.testing.assert_array_equal(inten._intensity, fresh._intensity)
        assert not np.array_equal(inten._intensity, before)

        Intensity.set_quadrature(20, 6.0)
        inten.calc_intensity(**THICK)
        np.testing.assert_array_equal(inten._intensity, before)

    def test_molecule_force_recalculate_uses_the_new_rule(self):
        mol = _make_test_molecule()
        mol.n_mol = 1e22
        mol._ensure_intensity_calculated()
        before = mol.intensity._intensity.copy()

        Intensity.set_quadrature(60, 8.0)
        mol.force_recalculate()
        assert not np.array_equal(mol.intensity._intensity, before)

    def test_population_diagram_redraw_key_follows_the_rule(self):
        mol = _make_test_molecule()
        before = mol.line_flux_inputs()
        Intensity.set_quadrature(40, 6.0)
        assert mol.line_flux_inputs() != before

    def test_more_nodes_integrate_thick_isolated_lines_more_accurately(self):
        freq = np.array([1.0e13])
        errors = {}
        for points in (20, 60):
            Intensity.set_quadrature(points, 6.0)
            errors[points] = [abs(_bare_fint(freq, [tau], 2.0)[0] / _exact_isolated(tau) - 1)
                              for tau in (10.0, 100.0)]
        assert max(errors[20]) > 5e-3                     # the default rule's error of about 1 percent
        assert max(errors[60]) < 1e-5

    def test_more_nodes_integrate_overlapping_lines_more_accurately(self):
        dv = 2.0
        freq = 1.0e13 * np.exp(np.array([0.0, 0.5 * dv]) / c.SPEED_OF_LIGHT_KMS)
        exact = _exact_pair_first(100.0, 100.0, 0.5)
        errors = {}
        for points in (20, 60):
            Intensity.set_quadrature(points, 6.0)
            errors[points] = abs(_bare_fint(freq, [100.0, 100.0], dv)[0] / exact - 1)
        assert errors[60] < errors[20]
        assert errors[60] < 1e-4


# ======================================================================
# User settings
# ======================================================================
class TestUserSettings:
    def test_settings_set_the_rule(self):
        assert apply_quadrature_settings({QUADRATURE_POINTS_SETTING_KEY: 40,
                                          QUADRATURE_HALF_WIDTH_SETTING_KEY: 8.0}) == (40, 8.0)
        assert Intensity.quadrature() == (40, 8.0)

    def test_missing_settings_give_the_default_rule(self):
        Intensity.set_quadrature(40, 8.0)
        assert apply_quadrature_settings({}) == (20, 6.0)
        assert apply_quadrature_settings(None) == (20, 6.0)
        assert apply_quadrature_settings({QUADRATURE_POINTS_SETTING_KEY: None}) == (20, 6.0)

    def test_an_invalid_setting_is_reported_and_takes_the_default(self, capsys):
        result = apply_quadrature_settings({QUADRATURE_POINTS_SETTING_KEY: "many",
                                            QUADRATURE_HALF_WIDTH_SETTING_KEY: 8.0})
        assert result == (20, 8.0)
        assert QUADRATURE_POINTS_SETTING_KEY in capsys.readouterr().out

    def test_settings_are_applied_in_one_rule_change(self):
        version = Intensity._GAUSS_QUAD_VERSION
        apply_quadrature_settings({QUADRATURE_POINTS_SETTING_KEY: 40, QUADRATURE_HALF_WIDTH_SETTING_KEY: 8.0})
        assert Intensity._GAUSS_QUAD_VERSION == version + 1

    def test_default_user_settings_file_has_the_default_rule(self):
        from iSLAT.Modules.FileHandling import default_user_settings_file_name, user_configuration_file_path
        with open(os.path.join(user_configuration_file_path, default_user_settings_file_name)) as fh:
            defaults = json.load(fh)
        assert defaults[QUADRATURE_POINTS_SETTING_KEY] == Intensity.DEFAULT_QUADRATURE_POINTS
        assert defaults[QUADRATURE_HALF_WIDTH_SETTING_KEY] == Intensity.DEFAULT_QUADRATURE_HALF_WIDTH

    def test_islat_applies_the_settings_when_it_loads_them(self, monkeypatch):
        import iSLAT.iSLATClass as islat_module
        settings = {"theme": "LightTheme", QUADRATURE_POINTS_SETTING_KEY: 32,
                    QUADRATURE_HALF_WIDTH_SETTING_KEY: 7.0}
        monkeypatch.setattr(islat_module, "load_user_settings", lambda: dict(settings))
        app = islat_module.iSLAT.__new__(islat_module.iSLAT)
        app._user_settings = None
        assert app.user_settings[QUADRATURE_POINTS_SETTING_KEY] == 32
        assert Intensity.quadrature() == (32, 7.0)
