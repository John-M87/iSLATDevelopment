"""TopBar.toggle_saved_lines opens the line list dialog when no list is loaded."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pandas as pd

import iSLAT.Modules.FileHandling.iSLATFileHandling as ifh
from iSLAT.Modules.GUI.Widgets.TopBar import TopBar


def _fake_bar(input_line_list=None):
    pane = MagicMock()
    islat = SimpleNamespace(input_line_list=input_line_list, GUI=SimpleNamespace(file_interaction_pane=pane))
    main_plot = MagicMock(line_toggle=True)
    return SimpleNamespace(islat=islat, main_plot=main_plot, data_field=MagicMock()), pane


def _lines():
    return pd.DataFrame({"lam": [5.0]})


def test_no_list_opens_dialog_then_shows_lines(monkeypatch):
    bar, pane = _fake_bar()
    pane._load_input_line_list.side_effect = lambda: setattr(bar.islat, "input_line_list", "/x/lines.csv")
    monkeypatch.setattr(ifh, "read_line_saves", lambda file_name: _lines())

    TopBar.toggle_saved_lines(bar)

    pane._load_input_line_list.assert_called_once_with()
    bar.main_plot.toggle_saved_lines.assert_called_once()


def test_no_list_dialog_cancelled_does_nothing(monkeypatch):
    bar, pane = _fake_bar()
    read = MagicMock()
    monkeypatch.setattr(ifh, "read_line_saves", read)

    TopBar.toggle_saved_lines(bar)

    pane._load_input_line_list.assert_called_once_with()
    read.assert_not_called()
    bar.main_plot.toggle_saved_lines.assert_not_called()


def test_loaded_list_skips_dialog(monkeypatch):
    bar, pane = _fake_bar("/x/lines.csv")
    monkeypatch.setattr(ifh, "read_line_saves", lambda file_name: _lines())

    TopBar.toggle_saved_lines(bar)

    pane._load_input_line_list.assert_not_called()
    bar.main_plot.toggle_saved_lines.assert_called_once()
