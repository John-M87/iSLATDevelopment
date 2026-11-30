"""The docs' GUI reference tables (docs/_ext/gui_reference.py) are built from the GUI code.

The shortcut table has one row per action with a default key (KeyBindings.DEFAULT_KEYMAP order), and
each menu table one row per TopBarMenus entry, with the entry's keys and tooltip text. The extension
loads both files on their own, and also where tkinter is not installed.
"""
import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("docutils")

from iSLAT.Modules.GUI import KeyBindings  # noqa: E402,F401
from iSLAT.Modules.GUI.TopBarMenus import MENUS, TOOLBAR_BUTTONS, VIEW_ENTRIES  # noqa: E402

kb = sys.modules["iSLAT.Modules.GUI.KeyBindings"]
REPO = Path(__file__).resolve().parents[1]
EXTENSION = REPO / "docs" / "_ext" / "gui_reference.py"
SUFFIXES = {"views": " (view)", "check": " (on/off)", "cascade": " (submenu)"}


@pytest.fixture(scope="module")
def ext():
    spec = importlib.util.spec_from_file_location("_docs_gui_reference_ext", EXTENSION)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _keys(action):
    return [kb.format_chord(chord, system="Windows") for chord in kb.DEFAULT_KEYMAP.get(action, ())]


def _row(entry, suffix=""):
    description = entry.tip or kb.ACTION_DESCRIPTIONS.get(entry.action, "")
    return entry.label + suffix, _keys(entry.action), kb.one_line(description)


def test_one_shortcut_row_per_action_with_a_key_in_keymap_order(ext):
    rows = ext.shortcut_rows(ext.load_keybindings())
    keyed = [action_id for action_id, chords in kb.DEFAULT_KEYMAP.items() if chords]
    assert rows == [(_keys(action_id), kb.action_title(action_id), kb.one_line(kb.ACTION_DESCRIPTIONS[action_id]))
                    for action_id in keyed]


def test_keys_are_shown_as_in_the_gui(ext):
    rows = {title: keys for keys, title, _ in ext.shortcut_rows(ext.load_keybindings())}
    assert rows["Output full spectrum"] == ["Ctrl+Shift+F"]
    assert rows["Retreat plot start half"] == ["Shift+<"]
    assert rows["Scroll plot start back"] == ["Ctrl+<", "Ctrl+Shift+<"]


def test_menu_tables_list_every_entry_with_its_key_and_tip(ext):
    for spec in MENUS:
        expected = []
        for entry in spec.entries:
            if entry.kind == "views":
                expected += [_row(view, SUFFIXES["views"]) for view in VIEW_ENTRIES]
            elif entry.kind != "separator":
                expected.append(_row(entry, SUFFIXES.get(entry.kind, "")))
        assert ext.menu_rows(ext.load_keybindings(), ext.load_menus(), spec.title) == expected, spec.title
    toolbar = ext.menu_rows(ext.load_keybindings(), ext.load_menus(), "toolbar")
    assert toolbar == [_row(entry) for entry in TOOLBAR_BUTTONS]


def test_menu_rows_show_keys_and_kinds(ext):
    rows = {item: keys for item, keys, _ in ext.menu_rows(ext.load_keybindings(), ext.load_menus(), "Views")}
    assert rows["Three Panel (view)"] == ["T"]
    assert rows["Show Legend (on/off)"] == ["L"]
    assert rows["Sync Y to Data Min/Max (submenu)"] == []


def test_unknown_menu_is_an_error(ext):
    with pytest.raises(KeyError):
        ext.menu_rows(ext.load_keybindings(), ext.load_menus(), "No Such Menu")


def test_loads_without_tkinter():
    code = (
        "import sys, importlib.util\n"
        "sys.modules['tkinter'] = None  # import tkinter now raises ImportError\n"
        f"spec = importlib.util.spec_from_file_location('ext', {str(EXTENSION)!r})\n"
        "ext = importlib.util.module_from_spec(spec); spec.loader.exec_module(ext)\n"
        "kb, menus = ext.load_keybindings(), ext.load_menus()\n"
        "print(len(ext.shortcut_rows(kb)), len(ext.menu_rows(kb, menus, 'Views')))\n"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr
    assert all(int(n) > 0 for n in result.stdout.split())
