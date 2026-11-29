# -*- coding: utf-8 -*-
"""Export Models: the optical depth and hidden molecule options.

"Include optical depth (tau) column" adds a ``tau`` column to single-molecule
and ALL exports.  The summed model has no single optical depth, so SUM never
writes one and the dialog disables the checkbox while SUM is selected.

"Include hidden molecules" makes SUM and ALL use every molecule, not only the
visible ones.  A molecule picked by name is exported whether it is hidden or
not, so the dialog disables the checkbox for single-molecule selections.
"""

import csv
import importlib
import os
from types import SimpleNamespace

import numpy as np
import pytest

from tests.test_pixel_sampling_regression import _FakeDataField, _make_molecule_with_lines


def _read_csv(path):
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    return rows[0], np.array([[float(v) for v in r] for r in rows[1:]])


@pytest.fixture
def two_molecules(tmp_path):
    """A visible and a hidden molecule with the same lines, plus an observed grid."""
    from iSLAT.Modules.DataTypes.MoleculeDict import MoleculeDict
    md = MoleculeDict(global_wavelength_range=(4.9, 5.5), global_model_pixel_res=0.02)
    for name in ("ShownMol", "HiddenMol"):
        md[name] = _make_molecule_with_lines(model_pixel_res=0.02, name=name)
    md["HiddenMol"].is_visible = False
    md.match_spectral_sampling = True
    wave_obs = np.linspace(4.95, 5.45, 173)
    return md, wave_obs, str(tmp_path)


def _export(md, wave_obs, outdir, mol_name, **kwargs):
    from iSLAT.Modules.FileHandling.iSLATFileHandling import generate_csv
    generate_csv(md, mol_name, _FakeDataField(), output_dir=outdir, wave_data=wave_obs, **kwargs)


class TestOpticalDepthOption:
    def test_single_molecule_without_tau(self, two_molecules):
        md, wave_obs, outdir = two_molecules
        _export(md, wave_obs, outdir, "ShownMol", save_tau=False)
        header, _ = _read_csv(os.path.join(outdir, "ShownMol_spec_output.csv"))
        assert header == ["wave", "flux"]

    def test_single_molecule_with_tau(self, two_molecules):
        md, wave_obs, outdir = two_molecules
        _export(md, wave_obs, outdir, "ShownMol", save_tau=True)
        header, data = _read_csv(os.path.join(outdir, "ShownMol_spec_output.csv"))
        assert header == ["wave", "flux", "tau"]
        assert len(data) == len(wave_obs)

    @pytest.mark.parametrize("save_tau, expected", [
        (True, ["wave", "flux", "tau"]),
        (False, ["wave", "flux"]),
    ])
    def test_all_follows_the_option(self, two_molecules, save_tau, expected):
        md, wave_obs, outdir = two_molecules
        _export(md, wave_obs, outdir, "ALL", save_tau=save_tau)
        header, data = _read_csv(os.path.join(outdir, "ShownMol_spec_output.csv"))
        assert header == expected
        assert len(data) == len(wave_obs)

    def test_all_tau_matches_single_molecule_tau(self, two_molecules, tmp_path):
        md, wave_obs, outdir = two_molecules
        single_dir = str(tmp_path / "single")
        _export(md, wave_obs, outdir, "ALL", save_tau=True)
        _export(md, wave_obs, single_dir, "ShownMol", save_tau=True)
        _, from_all = _read_csv(os.path.join(outdir, "ShownMol_spec_output.csv"))
        _, from_single = _read_csv(os.path.join(single_dir, "ShownMol_spec_output.csv"))
        np.testing.assert_allclose(from_all, from_single)

    def test_sum_never_writes_tau(self, two_molecules):
        md, wave_obs, outdir = two_molecules
        _export(md, wave_obs, outdir, "SUM", save_tau=True)
        header, _ = _read_csv(os.path.join(outdir, "SUM_spec_output.csv"))
        assert header == ["wave", "flux"]


class TestHiddenMoleculesOption:
    def test_all_skips_hidden_by_default(self, two_molecules):
        md, wave_obs, outdir = two_molecules
        _export(md, wave_obs, outdir, "ALL")
        assert os.path.exists(os.path.join(outdir, "ShownMol_spec_output.csv"))
        assert not os.path.exists(os.path.join(outdir, "HiddenMol_spec_output.csv"))

    def test_all_includes_hidden_when_asked(self, two_molecules):
        md, wave_obs, outdir = two_molecules
        _export(md, wave_obs, outdir, "ALL", include_hidden=True)
        assert os.path.exists(os.path.join(outdir, "ShownMol_spec_output.csv"))
        assert os.path.exists(os.path.join(outdir, "HiddenMol_spec_output.csv"))

    def test_sum_adds_the_hidden_molecule(self, two_molecules, tmp_path):
        # Both molecules have the same lines, so including the hidden one doubles the sum.
        md, wave_obs, outdir = two_molecules
        with_hidden_dir = str(tmp_path / "with_hidden")
        _export(md, wave_obs, outdir, "SUM")
        _export(md, wave_obs, with_hidden_dir, "SUM", include_hidden=True)
        _, visible_only = _read_csv(os.path.join(outdir, "SUM_spec_output.csv"))
        _, with_hidden = _read_csv(os.path.join(with_hidden_dir, "SUM_spec_output.csv"))
        assert visible_only[:, 1].max() > 0
        np.testing.assert_allclose(with_hidden[:, 1], 2 * visible_only[:, 1], rtol=1e-6)

    def test_sum_in_all_uses_the_same_molecules(self, two_molecules, tmp_path):
        md, wave_obs, outdir = two_molecules
        sum_dir = str(tmp_path / "sum")
        _export(md, wave_obs, outdir, "ALL", include_hidden=True)
        _export(md, wave_obs, sum_dir, "SUM", include_hidden=True)
        _, from_all = _read_csv(os.path.join(outdir, "SUM_spec_output.csv"))
        _, from_sum = _read_csv(os.path.join(sum_dir, "SUM_spec_output.csv"))
        np.testing.assert_allclose(from_all, from_sum)

    def test_hidden_molecule_named_directly_is_exported(self, two_molecules):
        md, wave_obs, outdir = two_molecules
        _export(md, wave_obs, outdir, "HiddenMol")
        assert os.path.exists(os.path.join(outdir, "HiddenMol_spec_output.csv"))

    def test_visibility_is_unchanged_by_export(self, two_molecules):
        md, wave_obs, outdir = two_molecules
        _export(md, wave_obs, outdir, "ALL", include_hidden=True)
        assert md["ShownMol"].is_visible and not md["HiddenMol"].is_visible


# ---------------------------------------------------------------------------
# The dialog
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def tk_root():
    # One root for the module: creating many Tk() instances is flaky on Windows.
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


def _checkbutton(dialog, text_start):
    return next(w for w in _walk(dialog)
                if w.winfo_class() == "TCheckbutton" and w.cget("text").startswith(text_start))


def _top_bar_module():
    return importlib.import_module("iSLAT.Modules.GUI.Widgets.TopBar")


@pytest.fixture
def exports(monkeypatch):
    """The keyword arguments of each generate_csv call the dialog makes."""
    calls = []

    def recording(**kwargs):
        calls.append(kwargs)

    monkeypatch.setattr(_top_bar_module(), "generate_csv", recording)
    return calls


@pytest.fixture
def open_dialog(tk_root):
    """Open Export Models with a plain frame standing in for the top bar."""
    import tkinter as tk
    host = tk.Frame(tk_root)
    molecules = {"ShownMol": object(), "HiddenMol": object()}
    top_bar = SimpleNamespace(
        master=host,
        data_field=_FakeDataField(),
        islat=SimpleNamespace(
            molecules_dict=SimpleNamespace(keys=molecules.keys, match_spectral_sampling=False),
            wave_data_original=np.linspace(4.95, 5.45, 10),
        ),
    )

    def _open():
        _top_bar_module().TopBar.export_models(top_bar)
        dialog = host.winfo_children()[-1]
        dialog.withdraw()
        return dialog

    yield _open
    host.destroy()


def _select(dialog, value):
    combo = next(w for w in _walk(dialog) if w.winfo_class() == "TCombobox")
    combo.set(value)


def _generate(dialog):
    next(w for w in _walk(dialog)
         if w.winfo_class() == "TButton" and w.cget("text") == "Generate CSV").invoke()


class TestDialog:
    def test_defaults(self, open_dialog, exports):
        dialog = open_dialog()
        _generate(dialog)
        (call,) = exports
        assert call["mol_name"] == "ShownMol"
        assert call["save_tau"] is True
        assert call["include_hidden"] is False

    @pytest.mark.parametrize("selection, tau_enabled, hidden_enabled", [
        ("ShownMol", True, False),
        ("SUM", False, True),
        ("ALL", True, True),
    ])
    def test_options_enabled_for_selection(self, open_dialog, selection, tau_enabled, hidden_enabled):
        dialog = open_dialog()
        _select(dialog, selection)
        assert _checkbutton(dialog, "Include optical depth").instate(["!disabled"]) is tau_enabled
        assert _checkbutton(dialog, "Include hidden").instate(["!disabled"]) is hidden_enabled

    def test_hidden_disabled_on_opening(self, open_dialog):
        # The first entry is a molecule, so the hidden option starts disabled.
        dialog = open_dialog()
        assert _checkbutton(dialog, "Include hidden").instate(["disabled"])

    def test_checkboxes_reach_the_export(self, open_dialog, exports):
        dialog = open_dialog()
        _select(dialog, "ALL")
        _checkbutton(dialog, "Include optical depth").invoke()   # turn tau off
        _checkbutton(dialog, "Include hidden").invoke()          # turn hidden on
        _generate(dialog)
        (call,) = exports
        assert call["mol_name"] == "ALL"
        assert call["save_tau"] is False
        assert call["include_hidden"] is True
