"""Tests for DataProcessing.LineInfo."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest

import iSLAT.Constants as c
from iSLAT.Modules.DataProcessing.LineInfo import (
    FIT_LINE_FIELDS,
    PER_LINE_KEYS,
    SAVED_LINE_FIELDS,
    format_line_info,
    line_info,
    line_record,
    saved_line_fit_inputs,
    beam_solid_angle,
    population_data_for_molecule,
    population_data_length,
    population_diagram_data,
    rotation_diagram_y,
    subset_population_data,
    valid_lines,
)


def _table(intens=(1.0, 2.0, 0.001)):
    n = len(intens)
    return pd.DataFrame({
        "lev_up": ["a"] * n, "lev_low": ["b"] * n,
        "lam": np.linspace(5.0, 5.1, n), "tau": np.full(n, 0.1),
        "intens": np.asarray(intens, dtype=float), "a_stein": np.ones(n),
        "e_up": np.arange(n) * 100.0, "e_low": np.zeros(n),
        "g_up": np.full(n, 3), "g_low": np.ones(n, dtype=int),
    })


class _Intensity:
    def __init__(self, full, active=None):
        self.tables = {True: full, False: full if active is None else active}

    def build_table(self, full_range=False):
        return self.tables[full_range]


class TestPhysics:
    def test_beam_solid_angle(self):
        expected = np.pi * (c.ASTRONOMICAL_UNIT_M * 1e2) ** 2 / (160.0 * c.PARSEC_CM) ** 2
        assert beam_solid_angle(1.0, 160.0) == pytest.approx(expected)

    def test_rotation_diagram_y(self):
        nu = c.SPEED_OF_LIGHT_MICRONS / 5.0
        y = rotation_diagram_y(2.0, 5.0, 0.5, 3)
        assert y == pytest.approx(np.log(4 * np.pi * 2.0 / (0.5 * c.PLANCK_CONSTANT * nu * 3)))

    def test_valid_lines(self):
        np.testing.assert_array_equal(valid_lines([100.0, 2.0, 0.5, np.nan, 0.0]),
                                      [True, True, False, False, False])
        assert not valid_lines([0.0, np.nan]).any()
        assert valid_lines([]).shape == (0,)


class TestPopulationDiagramData:
    def test_keys_and_lengths(self):
        data = population_diagram_data(_Intensity(_table()), 1.0, 160.0)
        assert set(data) == set(PER_LINE_KEYS) | {"beam_s"}
        assert population_data_length(data) == 3
        np.testing.assert_array_equal(data["valid_mask"], [True, True, False])
        assert data["fwhm_instrumental_kms"] is None

    def test_empty_table(self):
        assert population_diagram_data(_Intensity(_table(())), 1.0, 160.0) is None

    def test_fwhm_with_molecule(self):
        mol = SimpleNamespace(instrumental_profile_key="constant", fwhm=30.0, keplerian_fwhm=40.0)
        data = population_diagram_data(_Intensity(_table()), 1.0, 160.0, molecule=mol)
        np.testing.assert_allclose(data["fwhm_convolved_kms"], 50.0)

    def test_intensity_method_delegates(self):
        from iSLAT.Modules.DataTypes.Intensity import Intensity
        fake = _Intensity(_table())
        a = Intensity.get_population_diagram_data(fake, 1.0, 160.0)
        b = population_diagram_data(fake, 1.0, 160.0)
        np.testing.assert_array_equal(a["rd_yax"], b["rd_yax"])


class TestForMolecule:
    def test_calculates_missing_intensity(self):
        mol = SimpleNamespace(intensity=None)
        mol.calculate_intensity = MagicMock(side_effect=lambda: setattr(mol, "intensity", _Intensity(_table())))
        assert population_data_length(population_data_for_molecule(mol, 1.0, 160.0)) == 3
        mol.calculate_intensity.assert_called_once()

    def test_falls_back_to_active_range(self):
        mol = SimpleNamespace(intensity=_Intensity(_table((np.nan,) * 4), active=_table()))
        assert population_data_length(population_data_for_molecule(mol, 1.0, 160.0)) == 3

    def test_keeps_full_range_when_active_also_empty(self):
        mol = SimpleNamespace(intensity=_Intensity(_table((np.nan,) * 4), active=_table((0.0,))))
        assert population_data_length(population_data_for_molecule(mol, 1.0, 160.0)) == 4


class TestSubset:
    def test_mask_recomputes_valid(self):
        data = population_diagram_data(_Intensity(_table((100.0, 1.0, 0.5))), 1.0, 160.0)
        sub = subset_population_data(data, [False, True, True])
        assert population_data_length(sub) == 2
        np.testing.assert_array_equal(sub["valid_mask"], [True, True])
        assert sub["beam_s"] == data["beam_s"]

    def test_bad_mask_length(self):
        data = population_diagram_data(_Intensity(_table()), 1.0, 160.0)
        with pytest.raises(ValueError):
            subset_population_data(data, [True])


def _line(**kw):
    base = dict(lam=5.0, e_up=100.0, e_low=50.0, a_stein=0.1, g_up=3, g_low=1, lev_up="u", lev_low="l")
    return SimpleNamespace(**{**base, **kw})


class TestLineRecord:
    def test_from_object_with_overrides(self):
        rec = line_record(_line(), intens=2.0, tau=None)
        assert rec == {"lev_up": "u", "lev_low": "l", "lam": 5.0, "tau": 0.0, "intens": 2.0,
                       "a_stein": 0.1, "e_up": 100.0, "e_low": 50.0, "g_up": 3, "g_low": 1}

    def test_old_key_names(self):
        rec = line_record({"lam": 5.0, "up_lev": "u", "low_lev": "l", "inten": 4.0, "intensity": 9.0})
        assert (rec["lev_up"], rec["lev_low"], rec["intens"]) == ("u", "l", 4.0)

    def test_missing_and_na_take_defaults(self):
        rec = line_record({"lam": 5.0, "e_low": "N/A", "tau": "N/A", "g_low": None})
        assert (rec["e_low"], rec["tau"], rec["g_low"], rec["a_stein"], rec["lev_up"]) == (0.0, 0.0, 1.0, 0.0, "")

    def test_as_float(self):
        rec = line_record({"lam": "5", "g_up": np.int64(3), "e_up": np.nan}, as_float=True)
        assert rec["lam"] == 5.0 and isinstance(rec["g_up"], float) and rec["e_up"] == 0.0

    def test_field_order(self):
        assert list(line_record(_line(), SAVED_LINE_FIELDS)) == list(SAVED_LINE_FIELDS)


class TestSavedColumnOrder:
    """Saved-line CSVs are appended without a header, so their column order must not change."""

    def test_line_save_service(self):
        from iSLAT.Modules.DataProcessing.LineSaveService import LineSaveService
        rec = LineSaveService().format_line_for_save({"lam": 5.0}, "CO", 4.9, 5.1)
        assert list(rec) == ["species", "lev_up", "lev_low", "lam", "tau", "intens", "a_stein",
                             "e_up", "g_up", "e_low", "g_low", "xmin", "xmax"]

    def test_deblended_component(self):
        from iSLAT.Modules.DataProcessing.DeblendingService import DeblendingService
        comp = {"area": 1.0, "area_stderr": 0.1, "fwhm": 10.0, "fwhm_stderr": 1.0,
                "center": 5.0, "center_stderr": 0.0}
        rec = DeblendingService.format_component_for_save(object.__new__(DeblendingService), comp)
        assert list(rec)[:11] == ["species", "lev_up", "lev_low", "lam", "tau", "intens", "a_stein",
                                  "e_up", "e_low", "g_up", "g_low"]


class TestSavedLineFitInputs:
    def test_row(self):
        row = pd.Series({"species": "CO", "lam": 5.0, "xmin": np.nan, "xmax": 5.2,
                         "lev_up": "u", "lev_low": "l", "a_stein": 0.1, "e_up": np.nan,
                         "e_low": 1.0, "g_up": 3, "g_low": 1, "tau": 0.2})
        lam, xmin, xmax, info = saved_line_fit_inputs(row)
        assert (lam, xmin, xmax) == (5.0, pytest.approx(4.99), 5.2)
        assert list(info)[:9] == ["species", *FIT_LINE_FIELDS]
        assert info["e_up"] == 0.0 and info["g_up"] == 3.0 and info["tau"] == 0.2


class TestLineInfo:
    def test_both_key_names(self):
        info = line_info(_line(), 2.0, 0.5)
        assert info["lev_up"] == info["up_lev"] == "u"
        assert info["intens"] == info["intensity"] == 2.0

    def test_accepts_table_row(self):
        row = pd.Series({"lam": 5.0, "e_up": 100.0, "a_stein": 0.1, "lev_up": "u"})
        info = line_info(row, 2.0)
        assert info["lam"] == 5.0 and info["up_lev"] == "u" and info["tau"] == "N/A"

    def test_text(self):
        info = line_info(_line(), 2.0, 0.5, opacity_in_range=0.25)
        assert info["formatted_text"] == format_line_info(info)
        assert "Wavelength (μm) = 5.000000" in info["formatted_text"]
        assert "Sum of model line-center opacities in range = 0.25" in info["formatted_text"]
