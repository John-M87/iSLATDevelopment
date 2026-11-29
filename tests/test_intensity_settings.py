"""Tests for choosing the intensity calculation method (Manage Molecules -> Intensity Settings).

Covers the method registry and descriptions, the caches that must follow a
method change (``Intensity`` and ``Molecule``), the propagation through
``MoleculeDict.global_intensity_calculation_method``, the user-setting
mapping, the quadrature rule fields, and the Intensity Settings window.
"""
from types import SimpleNamespace

import numpy as np
import pytest

import iSLAT.Modules.FileHandling.iSLATFileHandling as ifh
from iSLAT.Modules.DataTypes.Intensity import Intensity
from iSLAT.Modules.DataTypes.MoleculeDict import MoleculeDict
from iSLAT.Modules.GUI.Widgets import IntensitySettingsWindow as isw
from tests.plotting.test_plot_views import _make_test_line_list, _make_test_molecule

METHODS = ["curve_growth", "curve_growth_no_overlap", "radex"]
THICK = dict(t_kin=500.0, n_mol=1e22, dv=1.0)  # optically thick: the methods differ


@pytest.fixture(autouse=True)
def _default_quadrature_rule():
    """The quadrature rule is class-level state: every test ends with the default rule."""
    yield
    Intensity.set_quadrature(Intensity.DEFAULT_QUADRATURE_POINTS, Intensity.DEFAULT_QUADRATURE_HALF_WIDTH)


def _fresh_intensity(method):
    inten = Intensity(_make_test_line_list())
    inten.calc_intensity(method=method, **THICK)
    return inten._intensity.copy()


def _thick_molecule(name="H2O"):
    mol = _make_test_molecule(name=name)
    mol.n_mol = 1e22
    return mol


def _molecule_intensity(mol):
    mol._ensure_intensity_calculated()
    return mol.intensity._intensity.copy()


# ======================================================================
# Registry / descriptions
# ======================================================================

class TestRegistry:
    def test_builtin_methods_default_first(self):
        assert Intensity.available_strategies() == METHODS

    def test_custom_strategy_listed_after_builtins(self):
        from iSLAT.Modules.DataTypes._intensity_strategies import RadexStrategy
        Intensity.register_strategy("my_method", RadexStrategy())
        try:
            assert Intensity.available_strategies() == METHODS + ["my_method"]
            assert Intensity.describe_strategy("my_method") == ("my_method", "")
        finally:
            Intensity._strategy_registry.pop("my_method", None)

    def test_descriptions(self):
        for method in METHODS:
            name, description = Intensity.describe_strategy(method)
            assert name and description
        assert "RADEX" in Intensity.describe_strategy("radex")[0]

    def test_methods_really_differ_for_thick_lines(self):
        results = {m: _fresh_intensity(m) for m in METHODS}
        assert not np.allclose(results["radex"], results["curve_growth"])
        assert not np.allclose(results["curve_growth_no_overlap"], results["radex"])


# ======================================================================
# Caches follow the method
# ======================================================================

class TestCaches:
    def test_intensity_cache_is_keyed_on_method(self):
        inten = Intensity(_make_test_line_list())
        inten.calc_intensity(method="curve_growth", **THICK)
        cog = inten._intensity.copy()
        inten.calc_intensity(method="radex", **THICK)  # same T, N, dv: must not be a cache hit
        assert np.allclose(inten._intensity, _fresh_intensity("radex"))
        assert inten._method == "radex"
        inten.calc_intensity(method="curve_growth", **THICK)
        assert np.allclose(inten._intensity, cog)

    def test_molecule_bulk_update_accepts_method_name(self):
        mol = _thick_molecule()
        mol.bulk_update_parameters({"intensity_calculation_method": "radex"})
        assert mol.intensity_calculation_method == "radex"
        assert np.allclose(_molecule_intensity(mol), _fresh_intensity("radex"))

    def test_global_setter_recalculates_every_molecule(self):
        md = MoleculeDict()
        md["H2O"] = _thick_molecule("H2O")
        md["OH"] = _thick_molecule("OH")
        before = {name: _molecule_intensity(mol) for name, mol in md.items()}
        seen = []
        md.add_global_parameter_change_callback(lambda name, old, new: seen.append((name, old, new)))

        md.global_intensity_calculation_method = "radex"

        assert ("intensity_calculation_method", "curve_growth", "radex") in seen
        for name, mol in md.items():
            assert mol.intensity_calculation_method == "radex"
            after = _molecule_intensity(mol)
            assert not np.allclose(after, before[name])
            assert np.allclose(after, _fresh_intensity("radex"))

    def test_full_range_recalculation_uses_the_current_method(self, monkeypatch):
        inten = Intensity(_make_test_line_list())
        inten.calc_intensity(method="radex", **THICK)
        used = []
        original = Intensity.calc_intensity

        def spy(self, *args, **kwargs):
            used.append(kwargs.get("method"))
            return original(self, *args, **kwargs)

        monkeypatch.setattr(Intensity, "calc_intensity", spy)
        inten._compute_full_range_intensity(inten.molecule._raw_lines_data)
        assert used == ["radex"]


# ======================================================================
# User setting
# ======================================================================

class TestUserSetting:
    @pytest.mark.parametrize("value, method", [
        (True, "curve_growth"),
        ("curve_growth", "curve_growth"),
        (False, "curve_growth_no_overlap"),
        ("curve_growth_no_overlap", "curve_growth_no_overlap"),
        ("radex", "radex"),
        (None, "curve_growth"),
        ("bogus", "curve_growth"),
    ])
    def test_setting_maps_to_method(self, value, method):
        assert ifh.intensity_method_from_setting(value) == method

    @pytest.mark.parametrize("method", METHODS)
    def test_saved_choice_is_loaded_next_session(self, tmp_path, method):
        import shutil

        from iSLAT.Modules.FileHandling import user_configuration_file_path
        shutil.copy(user_configuration_file_path / "DefaultUserSettings.json", tmp_path)
        settings = ifh.load_user_settings(file_path=tmp_path, file_name="UserSettings.json")
        assert settings["intensity_calculation_method"] == "curve_growth"  # default: true
        settings[ifh.INTENSITY_METHOD_SETTING_KEY] = method
        settings["intensity_calculation_method"] = method
        ifh.save_user_settings(settings, file_path=tmp_path, file_name="UserSettings.json")
        reloaded = ifh.load_user_settings(file_path=tmp_path, file_name="UserSettings.json")
        assert reloaded["intensity_calculation_method"] == method


# ======================================================================
# Apply logic behind the window
# ======================================================================

def _islat(method="curve_growth"):
    md = MoleculeDict(global_intensity_calculation_method=method)
    md["H2O"] = _make_test_molecule("H2O")
    md["H2O"].intensity_calculation_method = method
    return SimpleNamespace(
        molecules_dict=md,
        user_settings={ifh.INTENSITY_METHOD_SETTING_KEY: True, "intensity_calculation_method": method},
    )


class TestApplyIntensityMethod:
    @pytest.fixture(autouse=True)
    def _no_disk_writes(self, monkeypatch):
        self.saved = []
        monkeypatch.setattr(ifh, "save_user_settings", lambda settings: self.saved.append(dict(settings)))

    def test_apply_sets_method_and_saves_setting(self):
        islat = _islat()
        assert isw.apply_intensity_method(islat, "radex") is True
        assert islat.molecules_dict.global_intensity_calculation_method == "radex"
        assert islat.molecules_dict["H2O"].intensity_calculation_method == "radex"
        assert self.saved[-1][ifh.INTENSITY_METHOD_SETTING_KEY] == "radex"
        assert ifh.intensity_method_from_setting(self.saved[-1][ifh.INTENSITY_METHOD_SETTING_KEY]) == "radex"
        assert islat.user_settings["intensity_calculation_method"] == "radex"

    def test_unchanged_method_does_not_recalculate(self):
        islat = _islat("radex")
        calls = []
        islat.molecules_dict.add_global_parameter_change_callback(lambda *a: calls.append(a))
        assert isw.apply_intensity_method(islat, "radex") is False
        assert calls == []
        assert self.saved  # still stored as the default

    def test_molecule_out_of_step_is_updated(self):
        islat = _islat("radex")
        islat.molecules_dict["H2O"].intensity_calculation_method = "curve_growth"
        assert isw.apply_intensity_method(islat, "radex") is True
        assert islat.molecules_dict["H2O"].intensity_calculation_method == "radex"

    def test_unknown_method_is_rejected(self):
        islat = _islat()
        with pytest.raises(ValueError):
            isw.apply_intensity_method(islat, "bogus")
        assert islat.molecules_dict.global_intensity_calculation_method == "curve_growth"
        assert self.saved == []

    def test_no_save_option(self):
        islat = _islat()
        isw.apply_intensity_method(islat, "curve_growth_no_overlap", save=False)
        assert self.saved == []
        assert islat.user_settings[ifh.INTENSITY_METHOD_SETTING_KEY] == "curve_growth_no_overlap"

    def test_current_method_fallbacks(self):
        assert isw.current_method(_islat("radex")) == "radex"
        assert isw.current_method(SimpleNamespace(user_settings={"intensity_calculation_method": "radex"})) == "radex"
        assert isw.current_method(SimpleNamespace()) == "curve_growth"


class TestApplyQuadrature:
    @pytest.fixture(autouse=True)
    def _no_disk_writes(self, monkeypatch):
        self.saved = []
        monkeypatch.setattr(ifh, "save_user_settings", lambda settings: self.saved.append(dict(settings)))

    @pytest.mark.parametrize("points, half_width, expected", [
        ("40", "8", (40, 8.0)),
        (" 30 ", " 6.5 ", (30, 6.5)),
        ("24.0", 6, (24, 6.0)),
        (40, 8.0, (40, 8.0)),
    ])
    def test_parse_accepts_whole_numbers_and_positive_widths(self, points, half_width, expected):
        assert isw.parse_quadrature(points, half_width) == expected

    @pytest.mark.parametrize("points, half_width", [
        ("abc", "6"), ("1", "6"), ("2.5", "6"), ("", "6"),
        ("20", "abc"), ("20", "0"), ("20", "-1"), ("20", "nan"), ("20", ""),
    ])
    def test_parse_rejects_invalid_input(self, points, half_width):
        with pytest.raises(ValueError):
            isw.parse_quadrature(points, half_width)

    def test_apply_sets_rule_recalculates_and_saves(self):
        islat = _islat()
        mol = islat.molecules_dict["H2O"]
        mol.n_mol = 1e22
        mol._ensure_intensity_calculated()
        before = mol.intensity._intensity.copy()
        calls = []
        islat.molecules_dict.add_global_parameter_change_callback(lambda *a: calls.append(a))

        assert isw.apply_quadrature(islat, "40", "8") is True
        assert Intensity.quadrature() == (40, 8.0)
        assert calls == [("intensity_quadrature", (20, 6.0), (40, 8.0))]
        mol._ensure_intensity_calculated()
        assert not np.array_equal(mol.intensity._intensity, before)
        assert self.saved[-1]["intensity_quadrature_points"] == 40
        assert self.saved[-1]["intensity_quadrature_half_width"] == 8.0

    def test_unchanged_rule_does_not_recalculate(self):
        islat = _islat()
        calls = []
        islat.molecules_dict.add_global_parameter_change_callback(lambda *a: calls.append(a))
        assert isw.apply_quadrature(islat, 20, 6.0) is False
        assert calls == []
        assert self.saved  # still stored as the default

    def test_invalid_rule_changes_nothing(self):
        islat = _islat()
        with pytest.raises(ValueError):
            isw.apply_quadrature(islat, "many", "6")
        assert Intensity.quadrature() == (20, 6.0)
        assert self.saved == []
        assert "intensity_quadrature_points" not in islat.user_settings

    def test_no_notify_and_no_save_options(self):
        islat = _islat()
        calls = []
        islat.molecules_dict.add_global_parameter_change_callback(lambda *a: calls.append(a))
        assert isw.apply_quadrature(islat, 30, 6.0, save=False, notify=False) is True
        assert calls == [] and self.saved == []
        assert islat.user_settings["intensity_quadrature_points"] == 30

    def test_current_and_default_rule(self):
        assert isw.default_quadrature() == (20, 6.0)
        Intensity.set_quadrature(32, 7.0)
        assert isw.current_quadrature() == (32, 7.0)


# ======================================================================
# Window
# ======================================================================

@pytest.fixture
def tk_root():
    import tkinter as tk
    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip("Tk display not available (headless environment)")
    root.withdraw()
    yield root
    root.destroy()


def _walk(widget):
    for child in widget.winfo_children():
        yield child
        yield from _walk(child)


class TestWindow:
    def test_lists_methods_and_applies_choice(self, tk_root, monkeypatch):
        monkeypatch.setattr(ifh, "save_user_settings", lambda settings: None)
        islat = _islat("curve_growth_no_overlap")
        messages = []
        islat.GUI = SimpleNamespace(data_field=SimpleNamespace(insert_text=messages.append))

        window = isw.IntensitySettingsWindow.open(tk_root, islat)
        assert isw.IntensitySettingsWindow.open(tk_root, islat) is window  # singleton
        radios = [w for w in _walk(window._win) if w.winfo_class() == "TRadiobutton"]
        assert [r.cget("value") for r in radios] == METHODS
        assert window._method_var.get() == "curve_growth_no_overlap"

        window._method_buttons["radex"].invoke()
        next(w for w in _walk(window._win) if w.winfo_class() == "TButton" and w.cget("text") == "Apply").invoke()

        assert islat.molecules_dict.global_intensity_calculation_method == "radex"
        assert messages and "RADEX" in messages[-1]
        assert id(islat) not in isw.IntensitySettingsWindow._instances  # closed

    def test_cancel_changes_nothing(self, tk_root, monkeypatch):
        monkeypatch.setattr(ifh, "save_user_settings", lambda settings: pytest.fail("saved on cancel"))
        islat = _islat()
        window = isw.IntensitySettingsWindow.open(tk_root, islat)
        window._method_buttons["radex"].invoke()
        next(w for w in _walk(window._win) if w.winfo_class() == "TButton" and w.cget("text") == "Cancel").invoke()
        assert islat.molecules_dict.global_intensity_calculation_method == "curve_growth"
        assert id(islat) not in isw.IntensitySettingsWindow._instances


    def test_shows_current_rule_and_defaults_button_resets_the_fields(self, tk_root):
        Intensity.set_quadrature(32, 7.5)
        window = isw.IntensitySettingsWindow.open(tk_root, _islat())
        try:
            assert window._points_var.get() == "32"
            assert window._half_width_var.get() == "7.5"
            _button(window, "Defaults").invoke()
            assert (window._points_var.get(), window._half_width_var.get()) == ("20", "6")
            assert Intensity.quadrature() == (32, 7.5)  # only Apply changes the rule
        finally:
            window._on_close()

    def test_apply_sets_rule_and_saves_once(self, tk_root, monkeypatch):
        saved = []
        monkeypatch.setattr(ifh, "save_user_settings", lambda settings: saved.append(dict(settings)))
        islat = _islat()
        messages = []
        islat.GUI = SimpleNamespace(data_field=SimpleNamespace(insert_text=messages.append))
        calls = []
        islat.molecules_dict.add_global_parameter_change_callback(lambda *a: calls.append(a[0]))

        window = isw.IntensitySettingsWindow.open(tk_root, islat)
        window._points_var.set("40")
        window._half_width_var.set("8")
        _button(window, "Apply").invoke()

        assert Intensity.quadrature() == (40, 8.0)
        assert calls == ["intensity_quadrature"]
        assert len(saved) == 1
        assert saved[0]["intensity_quadrature_points"] == 40
        assert saved[0][ifh.INTENSITY_METHOD_SETTING_KEY] == "curve_growth"
        assert "40 points" in messages[-1]
        assert id(islat) not in isw.IntensitySettingsWindow._instances

    def test_method_and_rule_change_redraw_once(self, tk_root, monkeypatch):
        monkeypatch.setattr(ifh, "save_user_settings", lambda settings: None)
        islat = _islat()
        calls = []
        islat.molecules_dict.add_global_parameter_change_callback(lambda *a: calls.append(a[0]))
        window = isw.IntensitySettingsWindow.open(tk_root, islat)
        window._method_buttons["radex"].invoke()
        window._points_var.set("40")
        _button(window, "Apply").invoke()
        assert calls == ["intensity_calculation_method"]
        assert Intensity.quadrature() == (40, 6.0)
        assert islat.molecules_dict.global_intensity_calculation_method == "radex"

    def test_invalid_rule_keeps_window_open_and_changes_nothing(self, tk_root, monkeypatch):
        monkeypatch.setattr(ifh, "save_user_settings", lambda settings: pytest.fail("saved invalid input"))
        islat = _islat()
        messages = []
        islat.GUI = SimpleNamespace(data_field=SimpleNamespace(insert_text=messages.append))
        window = isw.IntensitySettingsWindow.open(tk_root, islat)
        try:
            window._method_buttons["radex"].invoke()
            window._points_var.set("1")
            _button(window, "Apply").invoke()
            assert "points" in messages[-1].lower()
            assert Intensity.quadrature() == (20, 6.0)
            assert islat.molecules_dict.global_intensity_calculation_method == "curve_growth"
            assert id(islat) in isw.IntensitySettingsWindow._instances
        finally:
            window._on_close()

    def test_cancel_keeps_the_rule(self, tk_root, monkeypatch):
        monkeypatch.setattr(ifh, "save_user_settings", lambda settings: pytest.fail("saved on cancel"))
        islat = _islat()
        window = isw.IntensitySettingsWindow.open(tk_root, islat)
        window._points_var.set("40")
        _button(window, "Cancel").invoke()
        assert Intensity.quadrature() == (20, 6.0)


def _button(window, text):
    return next(w for w in _walk(window._win) if w.winfo_class() == "TButton" and w.cget("text") == text)
