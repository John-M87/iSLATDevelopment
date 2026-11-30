"""Molecules added from HITRAN files get colors unlike the loaded molecules' (the theme's colors first)."""
from unittest.mock import MagicMock

import numpy as np
from matplotlib.colors import to_rgb

from iSLAT.Modules.Plotting.ModelOverlays import _MIN_COLOR_DISTANCE, distinct_molecule_colors


def _far_apart(colors):
    rgbs = [np.array(to_rgb(c)) for c in colors]
    return all(np.linalg.norm(a - b) >= _MIN_COLOR_DISTANCE for i, a in enumerate(rgbs) for b in rgbs[i + 1:])


class TestDistinctMoleculeColors:
    def test_palette_order_skipping_colors_in_use(self):
        palette = ["#FF0000", "#00FF00", "#0000FF", "#FFFF00"]
        assert distinct_molecule_colors(2, used=["red", "blue"], palette=palette) == ["#00ff00", "#ffff00"]

    def test_near_duplicates_of_used_colors_are_skipped(self):
        assert distinct_molecule_colors(1, used=["#fe0101"], palette=["#ff0000", "#00ff00"]) == ["#00ff00"]

    def test_new_colors_differ_from_each_other_and_the_used_ones(self):
        used = ["#7B00FF", "green", "teal", "blue", "red", "orangered"]
        colors = distinct_molecule_colors(25, used=used, palette=["#FF0000", "#00FF00", "#0000FF"])
        assert len(colors) == len(set(colors)) == 25
        assert _far_apart(colors + used)

    def test_invalid_and_empty_colors_are_ignored(self):
        assert distinct_molecule_colors(1, used=["", None, "not a color"], palette=["nope", "#123456"]) == ["#123456"]

    def test_always_returns_the_number_asked_for(self):
        assert len(distinct_molecule_colors(300)) == 300


class TestAddMoleculeColors:
    @staticmethod
    def _islat(monkeypatch, existing):
        import iSLAT.iSLATClass as islat_mod
        from iSLAT.Modules.DataTypes.MoleculeDict import MoleculeDict
        monkeypatch.setattr(islat_mod, "read_full_molecule_parameters", lambda: {})
        islat = islat_mod.iSLAT.__new__(islat_mod.iSLAT)
        islat._user_settings = {"theme": {"default_molecule_colors": ["#FF0000", "#00FF00", "#0000FF"]}}
        molecules = MoleculeDict.__new__(MoleculeDict)
        dict.update(molecules, {name: MagicMock(color=color) for name, color in existing.items()})
        molecules.load_molecules = MagicMock(return_value={"success": 1})
        islat.molecules_dict = molecules
        return islat

    def test_each_new_molecule_gets_an_unused_color(self, monkeypatch, tmp_path):
        islat = self._islat(monkeypatch, {"H2O": "red"})
        files = [str(tmp_path / f"m{i}.par") for i in range(2)]
        islat.add_molecule_from_hitran(refresh=False, hitran_files=files, molecule_names=["A", "B"], name_popups=False)
        loaded = islat.molecules_dict.load_molecules.call_args.args[0]
        assert [m["Color"] for m in loaded] == ["#00ff00", "#0000ff"]

    def test_the_next_addition_avoids_the_previous_one(self, monkeypatch, tmp_path):
        islat = self._islat(monkeypatch, {"H2O": "red", "A": "#00ff00"})
        islat.add_molecule_from_hitran(refresh=False, hitran_files=[str(tmp_path / "b.par")],
                                       molecule_names=["B"], name_popups=False)
        (loaded,) = islat.molecules_dict.load_molecules.call_args.args[0]
        assert loaded["Color"] == "#0000ff"
