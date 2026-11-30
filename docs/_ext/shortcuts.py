"""Sphinx extension: the ``keyboard-shortcuts`` directive, a table built from iSLAT's DEFAULT_KEYMAP."""
import importlib.util
import sys
import types
from pathlib import Path

from docutils import nodes
from docutils.parsers.rst import Directive

KEYBINDINGS_FILE = Path(__file__).resolve().parents[2] / "iSLAT" / "Modules" / "GUI" / "KeyBindings.py"
_MODULE_NAME = "_islat_docs_keybindings"


def load_keybindings(path=KEYBINDINGS_FILE):
    """Load KeyBindings.py on its own, without the GUI package; tkinter is stubbed when it is not installed."""
    if _MODULE_NAME in sys.modules:
        return sys.modules[_MODULE_NAME]
    try:
        import tkinter  # noqa: F401
        import tkinter.font  # noqa: F401
        import tkinter.ttk  # noqa: F401
    except ImportError:
        # The keymap data and text helpers do not use Tk; the widget classes are never built here.
        tk = types.ModuleType("tkinter")
        tk.font = types.ModuleType("tkinter.font")
        tk.ttk = types.ModuleType("tkinter.ttk")
        tk.__getattr__ = lambda name: type(name, (), {})
        tk.font.__getattr__ = tk.ttk.__getattr__ = tk.__getattr__
        sys.modules.update({"tkinter": tk, "tkinter.font": tk.font, "tkinter.ttk": tk.ttk})
    spec = importlib.util.spec_from_file_location(_MODULE_NAME, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[_MODULE_NAME] = module  # dataclasses look the module up while it executes
    spec.loader.exec_module(module)
    return module


def shortcut_rows(kb):
    """(key texts, action title, description) for every action with a default key, in keymap order."""
    return [
        (
            [kb.format_chord(chord, system="Windows") for chord in chords],
            kb.action_title(action_id),
            kb.one_line(kb.action_description(action_id)),
        )
        for action_id, chords in kb.DEFAULT_KEYMAP.items()
        if chords
    ]


def _entry(*children):
    entry = nodes.entry()
    entry += nodes.paragraph("", "", *children)
    return entry


class KeyboardShortcutsDirective(Directive):
    """Table of the GUI's default keyboard shortcuts."""

    has_content = False

    def run(self):
        table = nodes.table(classes=["keyboard-shortcuts"])
        group = nodes.tgroup(cols=3)
        table += group
        for width in (20, 25, 55):
            group += nodes.colspec(colwidth=width)
        head = nodes.thead()
        head += nodes.row("", *(_entry(nodes.Text(title)) for title in ("Shortcut", "Action", "Description")))
        group += head
        body = nodes.tbody()
        for keys, title, description in shortcut_rows(load_keybindings()):
            key_nodes = []
            for index, key in enumerate(keys):
                if index:
                    key_nodes.append(nodes.Text(" or "))
                key_nodes.append(nodes.literal(key, key))
            body += nodes.row("", _entry(*key_nodes), _entry(nodes.Text(title)), _entry(nodes.Text(description)))
        group += body
        return [table]


def setup(app):
    app.add_directive("keyboard-shortcuts", KeyboardShortcutsDirective)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
