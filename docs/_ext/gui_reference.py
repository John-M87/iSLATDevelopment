"""Sphinx extension: GUI reference tables generated from the GUI code.

``keyboard-shortcuts`` lists KeyBindings.DEFAULT_KEYMAP; ``menu-reference <menu title>`` (or ``toolbar``)
lists a top-bar menu or the toggle buttons from TopBarMenus.
"""
import importlib.util
import sys
import types
from pathlib import Path

from docutils import nodes
from docutils.parsers.rst import Directive

GUI_DIR = Path(__file__).resolve().parents[2] / "iSLAT" / "Modules" / "GUI"
KEYBINDINGS_FILE = GUI_DIR / "KeyBindings.py"
MENUS_FILE = GUI_DIR / "TopBarMenus.py"


def _load(path, module_name):
    """Load one source file as a module of its own, without importing the GUI package."""
    if module_name in sys.modules:
        return sys.modules[module_name]
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module  # dataclasses look the module up while it executes
    spec.loader.exec_module(module)
    return module


def load_keybindings(path=KEYBINDINGS_FILE):
    """Load KeyBindings.py on its own; tkinter is stubbed when it is not installed."""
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
    return _load(path, "_islat_docs_keybindings")


def load_menus(path=MENUS_FILE):
    """Load TopBarMenus.py (pure data) on its own."""
    return _load(path, "_islat_docs_topbarmenus")


def _keys(kb, action):
    return [kb.format_chord(chord, system="Windows") for chord in kb.DEFAULT_KEYMAP.get(action, ())]


def shortcut_rows(kb):
    """(key texts, action title, description) for every action with a default key, in keymap order."""
    return [
        (_keys(kb, action_id), kb.action_title(action_id), kb.one_line(kb.action_description(action_id)))
        for action_id, chords in kb.DEFAULT_KEYMAP.items()
        if chords
    ]


def _menu_row(kb, entry, suffix=""):
    description = entry.tip or (kb.action_description(entry.action) if entry.action else "")
    return entry.label + suffix, _keys(kb, entry.action), kb.one_line(description)


def menu_rows(kb, menus, title):
    """(item, key texts, description) for the menu *title*, or for the toggle buttons when *title* is "toolbar"."""
    if title.lower() == "toolbar":
        return [_menu_row(kb, entry) for entry in menus.TOOLBAR_BUTTONS]
    spec = next((menu for menu in menus.MENUS if menu.title == title), None)
    if spec is None:
        raise KeyError(f"No top-bar menu named {title!r}")
    rows = []
    for entry in spec.entries:
        if entry.kind == "separator":
            continue
        if entry.kind == "views":
            rows.extend(_menu_row(kb, view, " (view)") for view in menus.VIEW_ENTRIES)
            continue
        suffix = {"check": " (on/off)", "cascade": " (submenu)"}.get(entry.kind, "")
        rows.append(_menu_row(kb, entry, suffix))
    return rows


def _entry(*children):
    entry = nodes.entry()
    entry += nodes.paragraph("", "", *children)
    return entry


def _keys_cell(keys):
    children = []
    for index, key in enumerate(keys):
        if index:
            children.append(nodes.Text(" or "))
        children.append(nodes.literal(key, key))
    return _entry(*children)


def _table(headers, widths, rows):
    table = nodes.table(classes=["gui-reference"])
    group = nodes.tgroup(cols=len(headers))
    table += group
    for width in widths:
        group += nodes.colspec(colwidth=width)
    head = nodes.thead()
    head += nodes.row("", *(_entry(nodes.Text(title)) for title in headers))
    group += head
    body = nodes.tbody()
    for cells in rows:
        body += nodes.row("", *cells)
    group += body
    return table


class KeyboardShortcutsDirective(Directive):
    """Table of the GUI's default keyboard shortcuts."""

    has_content = False

    def run(self):
        rows = [(_keys_cell(keys), _entry(nodes.Text(title)), _entry(nodes.Text(description)))
                for keys, title, description in shortcut_rows(load_keybindings())]
        return [_table(("Shortcut", "Action", "Description"), (20, 25, 55), rows)]


class MenuReferenceDirective(Directive):
    """Table of one top-bar menu (its title as the argument) or of the toggle buttons (``toolbar``)."""

    required_arguments = 1
    final_argument_whitespace = True
    has_content = False

    def run(self):
        try:
            items = menu_rows(load_keybindings(), load_menus(), self.arguments[0])
        except KeyError as exc:
            raise self.error(str(exc)) from exc
        rows = [(_entry(nodes.Text(item)), _keys_cell(keys), _entry(nodes.Text(description)))
                for item, keys, description in items]
        return [_table(("Item", "Shortcut", "Description"), (30, 15, 55), rows)]


def setup(app):
    app.add_directive("keyboard-shortcuts", KeyboardShortcutsDirective)
    app.add_directive("menu-reference", MenuReferenceDirective)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
