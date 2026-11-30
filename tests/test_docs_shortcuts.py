"""The docs' keyboard-shortcuts table (docs/_ext/shortcuts.py) is built from KeyBindings.DEFAULT_KEYMAP.

Every action with a default key gets one row, in keymap order, with its formatted keys, title and
description. The extension loads KeyBindings.py on its own, and also where tkinter is not installed.
"""
import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("docutils")

REPO = Path(__file__).resolve().parents[1]
EXTENSION = REPO / "docs" / "_ext" / "shortcuts.py"


@pytest.fixture(scope="module")
def shortcuts():
    spec = importlib.util.spec_from_file_location("_docs_shortcuts_ext", EXTENSION)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_one_row_per_action_with_a_key_in_keymap_order(shortcuts):
    from iSLAT.Modules.GUI import KeyBindings  # noqa: F401
    kb = sys.modules["iSLAT.Modules.GUI.KeyBindings"]
    rows = shortcuts.shortcut_rows(shortcuts.load_keybindings())
    keyed = [(action_id, chords) for action_id, chords in kb.DEFAULT_KEYMAP.items() if chords]
    assert len(rows) == len(keyed)
    for (keys, title, description), (action_id, chords) in zip(rows, keyed):
        assert keys == [kb.format_chord(chord, system="Windows") for chord in chords]
        assert title == kb.action_title(action_id)
        assert description == kb.one_line(kb.ACTION_DESCRIPTIONS[action_id])


def test_keys_are_shown_as_in_the_gui(shortcuts):
    rows = {title: keys for keys, title, _ in shortcuts.shortcut_rows(shortcuts.load_keybindings())}
    assert rows["Output full spectrum"] == ["Ctrl+Shift+F"]
    assert rows["Retreat plot start half"] == ["Shift+<"]
    assert rows["Scroll plot start back"] == ["Ctrl+<", "Ctrl+Shift+<"]


def test_loads_without_tkinter():
    code = (
        "import sys, importlib.util\n"
        "sys.modules['tkinter'] = None  # import tkinter now raises ImportError\n"
        f"spec = importlib.util.spec_from_file_location('ext', {str(EXTENSION)!r})\n"
        "ext = importlib.util.module_from_spec(spec); spec.loader.exec_module(ext)\n"
        "print(len(ext.shortcut_rows(ext.load_keybindings())))\n"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr
    assert int(result.stdout.strip()) > 0
