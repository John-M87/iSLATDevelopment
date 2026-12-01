"""The top bar's menus and toggle buttons are built from TopBarMenus, the data the docs list too.

TopBar._create_buttons is run with recording stand-ins for the Tk menus and buttons: every menu has
exactly the entries of its TopBarMenus spec (labels with their keys, in order, with their tooltips),
the toggle buttons follow the menus, and every entry names a real TopBar method and key action.
"""
import sys
import types
from unittest.mock import MagicMock

import pytest

import iSLAT.Modules.GUI.Widgets.TopBar  # noqa: F401  (the package attribute is the class)
from iSLAT.Modules.GUI.KeyBindings import ACTION_DESCRIPTIONS
from iSLAT.Modules.GUI.TopBarMenus import (
    MANAGE_MODELS_MENU,
    MENUS,
    PARAMETER_FILE_ENTRIES,
    PARAMETER_SETS_MENU_LABEL,
    PARAMETER_SETS_MENU_TIP,
    TOOLBAR_BUTTONS,
    VIEW_ENTRIES,
    Y_DATA_SYNC_MENU_LABEL,
    Y_DATA_SYNC_MENU_TIP,
)

topbar = sys.modules["iSLAT.Modules.GUI.Widgets.TopBar"]
VIEWS = ["Three Panel", "Full Spectrum", "Optical Depth", "Population Diagram", "Line Inspection", "Line Grid",
         "Extra View"]


class RecordingMenu:
    def __init__(self, parent=None, tearoff=0, **options):
        self.parent = parent
        self.labels = []

    def add_command(self, label, command=None, **options):
        self.labels.append(label)

    def add_checkbutton(self, label, variable=None, command=None, **options):
        self.labels.append(label)

    def add_cascade(self, label, menu=None, **options):
        self.labels.append(label)

    def add_separator(self, **options):
        self.labels.append(None)

    def configure(self, **options):
        pass


class MenuButton:
    def __init__(self, title, column):
        self.title, self.column = title, column

    def config(self, menu=None):
        self.menu = menu


class Var:
    def __init__(self, value=None):
        self.value = value

    def get(self):
        return self.value


@pytest.fixture
def built(monkeypatch):
    """Run TopBar._create_buttons on a stand-in TopBar; record its menus, tooltips and buttons."""
    menus, tips, buttons, parameter_set_menus = [], {}, [], []

    def recording_menu(parent=None, **options):
        menu = RecordingMenu(parent)
        menus.append(menu)
        return menu

    def record_button(frame, theme, label, command, row, column, tip_text=None):
        buttons.append((label, column, tip_text))

    def record_sync_menu(menu, variable, command, **options):
        menu.add_cascade(label=Y_DATA_SYNC_MENU_LABEL)

    monkeypatch.setattr(topbar, "tk", types.SimpleNamespace(Menu=recording_menu, BooleanVar=Var, StringVar=Var))
    monkeypatch.setattr(topbar, "ttk", MagicMock())
    monkeypatch.setattr(topbar, "create_menu_btn", lambda frame, theme, title, row, column: MenuButton(title, column))
    monkeypatch.setattr(topbar, "create_button", record_button)
    monkeypatch.setattr(topbar, "MenuToolTip", lambda menu, menu_tips: tips.__setitem__(id(menu), menu_tips))
    monkeypatch.setattr(topbar, "CreateToolTip", lambda *args, **kwargs: None)
    def record_parameter_set_menu(menu, islat, **kwargs):
        # Like ParameterSetMenu with no active set: a cascade keeping its tip under its label.
        menu.add_cascade(label=PARAMETER_SETS_MENU_LABEL)
        kwargs["tips"][PARAMETER_SETS_MENU_LABEL] = kwargs["tip"]
        parameter_set_menus.append((menu, kwargs))
        return MagicMock(name="ParameterSetMenu")

    monkeypatch.setattr(topbar, "ParameterSetMenu", record_parameter_set_menu)
    monkeypatch.setattr(topbar, "ViewsMenuSurface", lambda menu, menu_tips: None)
    monkeypatch.setattr(topbar, "add_y_data_sync_menu", record_sync_menu)
    monkeypatch.setattr(topbar, "menu_colors", lambda theme: {})

    bar = topbar.TopBar.__new__(topbar.TopBar)
    bar.theme, bar.button_frame, bar.islat, bar.master = {}, None, None, None
    bar.main_plot = MagicMock(views=VIEWS)
    topbar.TopBar._create_buttons(bar)
    return {"menus": menus, "tips": tips, "buttons": buttons, "parameter_set_menus": parameter_set_menus,
            "bar": bar}


def _expected(spec):
    """(labels with None for separators, tooltips) the menu *spec* should produce."""
    known = {view.label: view for view in VIEW_ENTRIES}
    labels, tips = [], {}
    for entry in spec.entries:
        if entry.kind == "separator":
            labels.append(None)
            continue
        group = [known.get(name, type(entry)(name)) for name in VIEWS] if entry.kind == "views" else [entry]
        for item in group:
            label = topbar.menu_entry_label(item)
            labels.append(label)
            tip = item.tip if entry.kind == "views" else topbar.menu_entry_tip(item)
            if tip:
                tips[label] = tip
    return labels, tips


def test_each_menu_has_exactly_its_spec_entries(built):
    assert [(menu.parent.title, menu.parent.column) for menu in built["menus"]] == [
        (spec.title, column) for column, spec in enumerate(MENUS)]
    assert all(menu.parent.menu is menu for menu in built["menus"])
    for menu, spec in zip(built["menus"], MENUS):
        labels, tips = _expected(spec)
        assert menu.labels == labels, spec.title
        assert built["tips"][id(menu)] == tips, spec.title


def test_toggle_buttons_follow_the_menus(built):
    assert [(label, column) for label, column, _ in built["buttons"]] == [
        (entry.label, len(MENUS) + index) for index, entry in enumerate(TOOLBAR_BUTTONS)]
    assert all(tip for _, _, tip in built["buttons"])


def test_labels_carry_keys_and_tips_fall_back_to_descriptions(built):
    manage = built["menus"][0]
    assert "Add Molecules (Ctrl+N)" in manage.labels
    assert "Revert Parameters" in manage.labels  # an action without a default key
    assert built["tips"][id(manage)]["Revert Parameters"] == ACTION_DESCRIPTIONS["revert_parameters"]
    assert built["tips"][id(built["menus"][1])]["Center View\u2026 (C)"].endswith("Keybind: C")


def test_parameter_sets_is_a_submenu_of_manage_models_before_the_parameter_files(built):
    """Parameter Sets is a submenu of Manage Models, just above the parameter-file entries."""
    assert MENUS[0] is MANAGE_MODELS_MENU and MANAGE_MODELS_MENU.title == "Manage Models"
    entries = MANAGE_MODELS_MENU.entries
    assert entries[-len(PARAMETER_FILE_ENTRIES):] == PARAMETER_FILE_ENTRIES
    cascade = entries[-len(PARAMETER_FILE_ENTRIES) - 1]
    assert (cascade.kind, cascade.id, cascade.label) == ("cascade", "parameter_sets", PARAMETER_SETS_MENU_LABEL)
    [(menu, options)] = built["parameter_set_menus"]
    assert menu is built["menus"][0]
    assert options["tips"] is built["tips"][id(menu)] and options["tip"] == PARAMETER_SETS_MENU_TIP
    assert options["dialog_parent"] is built["bar"]
    assert built["bar"].parameter_set_menu is not None


def test_every_entry_names_a_topbar_method_and_a_known_action():
    from iSLAT.Modules.GUI.KeyBindings import DEFAULT_KEYMAP
    entries = [entry for spec in MENUS for entry in spec.entries] + list(TOOLBAR_BUTTONS)
    for entry in entries + list(VIEW_ENTRIES):
        if entry.action:
            assert entry.action in DEFAULT_KEYMAP, entry.action
    for entry in entries:
        if entry.kind == "command":  # plain entries and buttons run a TopBar method
            assert callable(getattr(topbar.TopBar, entry.command, None)), entry.label


def test_y_sync_label_and_tip_come_from_the_menu_data():
    sync = sys.modules["iSLAT.Modules.GUI.YAxisDataSync"]
    assert sync.Y_DATA_SYNC_MENU_LABEL is Y_DATA_SYNC_MENU_LABEL
    assert sync.Y_DATA_SYNC_MENU_TIP is Y_DATA_SYNC_MENU_TIP
