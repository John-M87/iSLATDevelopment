"""The chi-squared of the data against the models over the line inspection selection.

``model_chi2_in_range`` compares the data with the active molecule (unless it is
the only visible one) and with the total of the visible molecules.  The
right-click menu of the line inspection plot prints it to the data field.
"""
import matplotlib

matplotlib.use("Agg")

from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import pytest

from iSLAT.Modules.DataProcessing.ModelChi2 import (
    TOTAL_MODEL,
    ModelChi2,
    format_model_chi2,
    model_chi2_in_range,
)
from iSLAT.Modules.DataProcessing.spectral_utils import chi_squared
from iSLAT.Modules.Plotting.LineInspectionContextMixin import PRINT_CHI2_LABEL

WAVE = np.linspace(5.0, 5.1, 101)            # 0.001 um pixels
FLUX = 1.0 + 0.1 * np.sin(WAVE * 300)
ERR = np.full_like(WAVE, 0.05)


def _active_model(w):
    return np.full_like(np.asarray(w, dtype=float), 0.9)


def _total_model(w):
    return np.full_like(np.asarray(w, dtype=float), 1.0)


class StubMolecule:
    name = "H2O"

    def __init__(self):
        self.grids = []

    def get_flux(self, wavelength_array=None, return_wavelengths=False, interpolate_to_input=False, **_kw):
        assert interpolate_to_input
        self.grids.append(np.asarray(wavelength_array))
        return wavelength_array, _active_model(wavelength_array)


class StubMolecules(dict):
    def __init__(self, visible):
        super().__init__()
        self.visible = set(visible)

    def get_visible_molecules(self, return_objects=False):
        return set(self.visible)

    def get_summed_flux_resampled(self, wave_rest, visible_only=False):
        assert visible_only
        return wave_rest, _total_model(wave_rest)


def _chi2(err=ERR, visible=("H2O", "CO"), xmin=5.02, xmax=5.06, molecule=None):
    molecule = molecule or StubMolecule()
    return model_chi2_in_range(WAVE, FLUX, err, xmin, xmax, molecule=molecule,
                               molecules=StubMolecules(visible)), molecule


def _expected(model, xmin=5.02, xmax=5.06):
    m = (WAVE >= xmin) & (WAVE <= xmax)
    return float(np.sum(((FLUX[m] - model(WAVE[m])) / ERR[m]) ** 2)), int(m.sum())


# ---------------------------------------------------------------------------
# chi_squared
# ---------------------------------------------------------------------------
def test_chi_squared_sums_the_squared_normalised_residuals():
    assert chi_squared([1.0, 2.0, 3.0], [1.0, 1.0, 1.0], [1.0, 0.5, 2.0]) == (0.0 + 4.0 + 1.0, 3)


def test_chi_squared_leaves_out_pixels_without_a_usable_error():
    assert chi_squared([1.0, 2.0, 3.0, 4.0, np.nan], [0.0] * 5, [1.0, 0.0, -1.0, np.nan, 1.0]) == (1.0, 1)
    chi2, n = chi_squared([1.0], [0.0], [0.0])
    assert np.isnan(chi2) and n == 0


# ---------------------------------------------------------------------------
# model_chi2_in_range / format_model_chi2
# ---------------------------------------------------------------------------
def test_active_molecule_and_total_over_the_range():
    results, molecule = _chi2()
    assert [r.name for r in results] == ["H2O", TOTAL_MODEL]
    assert (results[0].chi2, results[0].n) == pytest.approx(_expected(_active_model))
    assert (results[1].chi2, results[1].n) == pytest.approx(_expected(_total_model))
    assert results[1].reduced == pytest.approx(results[1].chi2 / results[1].n)
    # The model was resampled on the range plus one pixel either side
    grid = molecule.grids[-1]
    assert len(grid) == results[0].n + 2 and grid[0] < 5.02 <= grid[1] and grid[-2] <= 5.06 < grid[-1]


def test_active_molecule_left_out_when_it_is_the_only_visible_one():
    results, _ = _chi2(visible=("H2O",))
    assert [r.name for r in results] == [TOTAL_MODEL]


def test_pixels_without_uncertainties_are_counted_out():
    err = ERR.copy()
    err[(WAVE >= 5.02) & (WAVE <= 5.04)] = 0.0
    results, _ = _chi2(err=err)
    assert results[1].n == np.count_nonzero((WAVE > 5.04 + 1e-9) & (WAVE <= 5.06))


def test_nothing_to_compare():
    assert _chi2(err=None)[0] == []                         # no uncertainties
    assert _chi2(xmin=6.0, xmax=7.0)[0] == []               # no pixels in range
    assert model_chi2_in_range(WAVE, FLUX, ERR, 5.02, 5.06, molecules=StubMolecules(())) == []  # no models


def test_format():
    text = format_model_chi2([ModelChi2("H2O", 12.3456, 41), ModelChi2(TOTAL_MODEL, 2.0, 0)], 5.02, 5.06)
    assert text.splitlines() == [
        "χ² over 5.0200 - 5.0600 µm (χ²_ν = χ²/N, N: pixels with flux uncertainties):",
        "  H2O: χ² = 12.35, χ²_ν = 0.301, N = 41",
        "  Total model: no pixels with flux uncertainties",
    ]
    assert format_model_chi2([], 5.02, 5.06, has_errors=False).endswith("the spectrum has no flux uncertainties.")
    assert format_model_chi2([], 5.02, 5.06).endswith("no models or no data in the range.")


# ---------------------------------------------------------------------------
# The right-click menu prints it to the data field
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def tk_root():
    import tkinter as tk
    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip("Tk display not available (headless environment)")
    root.withdraw()
    yield root
    root.destroy()


class DataField:
    def __init__(self):
        self.lines, self.clear_before_next = [], True

    def insert_text(self, content, clear_after=True, **_kw):
        if self.clear_before_next:
            self.lines.clear()
        self.lines.append(content)
        self.clear_before_next = clear_after


def _entry(menu, label):
    end = menu.index("end")
    return next(i for i in range(end + 1) if menu.type(i) != "separator" and menu.entrycget(i, "label") == label)


def test_menu_prints_the_chi2_of_the_selection_below_the_line_printout(tk_root):
    from tests.plotting.test_line_inspection_population_diagram import _build_three_panel_view, _make_molecule

    view, _pm, fig = _build_three_panel_view(_make_molecule())
    islat = view._islat
    islat.err_data = np.full_like(islat.wave_data, 0.05)
    islat.GUI.data_field = field = DataField()

    menu = view._build_line_inspection_menu(tk_root, None)
    assert menu.entrycget(_entry(menu, PRINT_CHI2_LABEL), "state") == "disabled"   # no selection yet

    view.on_selection(11.5, 19.0)
    field.insert_text("line printout")          # as selecting a line does (cleared before the next message)
    menu = view._build_line_inspection_menu(tk_root, None)
    menu.invoke(_entry(menu, PRINT_CHI2_LABEL))

    wave = islat.wave_data
    m = (wave >= 11.5) & (wave <= 19.0)
    idx = np.flatnonzero(m)
    lo, hi = max(idx[0] - 1, 0), min(idx[-1] + 2, len(wave))
    _, total = islat.molecules_dict.get_summed_flux_resampled(wave[lo:hi], visible_only=True)
    chi2, n = chi_squared(islat.flux_data[m], total[m[lo:hi]], islat.err_data[m])
    assert field.lines[0] == "line printout"
    assert field.lines[1].splitlines()[1:] == [
        f"  {TOTAL_MODEL}: χ² = {chi2:.4g}, χ²_ν = {chi2 / n:.3g}, N = {n}"]
    plt.close(fig)


def test_errors_are_reported_not_raised():
    from iSLAT.Modules.Plotting.LineInspectionContextMixin import LineInspectionContextMixin

    class Broken(StubMolecules):
        def get_summed_flux_resampled(self, *a, **k):
            raise RuntimeError("no model")

    field = DataField()
    view = type("V", (LineInspectionContextMixin,), {})()
    view._current_selection = (5.02, 5.06)
    view._islat = SimpleNamespace(wave_data=WAVE, flux_data=FLUX, err_data=ERR, active_molecule=None,
                                  molecules_dict=Broken({"CO"}), GUI=SimpleNamespace(data_field=field))
    assert view._print_selection_chi2() == "χ² could not be computed: no model"
    assert field.lines == ["χ² could not be computed: no model"]
    view._current_selection = None
    assert view._print_selection_chi2() is None
