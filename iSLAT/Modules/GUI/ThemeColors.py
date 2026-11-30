"""ThemeColors - the colours a theme gives classic Tk widgets.

:func:`apply_theme_tree` walks a widget tree and configures every widget
whose Tk class is in :data:`WIDGET_COLORS` (ttk widgets are styled through
``ttk.Style`` instead).  :func:`menu_colors` gives the options of a themed
``tk.Menu``; pass them when creating one (``tk.Menu(parent, **menu_colors(theme))``)
so it matches before the first theme change.
"""
from __future__ import annotations

import tkinter as tk
from collections.abc import Callable
from typing import Any

#: The colour of each theme key the theme leaves out.
_DEFAULTS = {
    "background": "#181A1B",
    "foreground": "#F0F0F0",
    "background_accent_color": "#23272A",
    "data_field_background": "#23272A",
    "selection_color": "#00FF99",
}


def _color(theme: dict[str, Any], key: str) -> str:
    return theme.get(key, _DEFAULTS[key])


def menu_colors(theme: dict[str, Any]) -> dict[str, str]:
    """Options for a themed ``tk.Menu`` (and ``tk.Button``): the theme's default button colours."""
    button = theme.get("buttons", {}).get("DefaultBotton", {})
    return {
        "bg": button.get("background", "lightgray"),
        "fg": _color(theme, "foreground"),
        "activebackground": button.get("active_background", _color(theme, "selection_color")),
        "activeforeground": _color(theme, "foreground"),
    }


def _text_input_colors(theme: dict[str, Any], background_key: str) -> dict[str, str]:
    return {
        "bg": _color(theme, background_key),
        "fg": _color(theme, "foreground"),
        "insertbackground": _color(theme, "foreground"),
        "selectbackground": _color(theme, "selection_color"),
        "selectforeground": _color(theme, "background"),
    }


#: Tk widget class -> the configure options a theme gives it.
WIDGET_COLORS: dict[str, Callable[[dict[str, Any]], dict[str, str]]] = {
    "Frame": lambda t: {"bg": _color(t, "background")},
    "Canvas": lambda t: {"bg": _color(t, "background")},
    "Label": lambda t: {"bg": _color(t, "background"), "fg": _color(t, "foreground")},
    "Button": menu_colors,
    "Menu": menu_colors,
    "Menubutton": lambda t: {**menu_colors(t), "highlightbackground": _color(t, "background")},
    "Entry": lambda t: _text_input_colors(t, "background_accent_color"),
    "Text": lambda t: _text_input_colors(t, "data_field_background"),
    "Listbox": lambda t: {
        "bg": _color(t, "background_accent_color"),
        "fg": _color(t, "foreground"),
        "selectbackground": _color(t, "selection_color"),
        "selectforeground": _color(t, "background"),
    },
    "Checkbutton": lambda t: {
        "bg": _color(t, "background"),
        "fg": _color(t, "foreground"),
        "selectcolor": _color(t, "background_accent_color"),
        "activebackground": _color(t, "background"),
        "activeforeground": _color(t, "foreground"),
    },
}


def _type_name(obj: Any) -> str:
    return type(obj).__name__


def _skips_subtree(widget: tk.Misc) -> bool:
    """Matplotlib canvases are themed by the plot, and walking their many children redraws them."""
    return ("FigureCanvasTkAgg" in _type_name(widget)
            or "FigureCanvasTkAgg" in _type_name(getattr(widget, "master", None)))


def _keeps_own_colors(widget: tk.Misc, widget_class: str) -> bool:
    """Widgets whose colours carry meaning; their children are still themed."""
    if widget_class == "Label":
        return hasattr(widget, "color")  # a ColorButton: its bg is the molecule colour
    if widget_class == "Canvas":
        return "NavigationToolbar2Tk" in _type_name(widget.master)
    return False


def apply_theme_tree(widget: tk.Misc, theme: dict[str, Any]) -> None:
    """Give *widget* and all its descendants the colours of *theme*."""
    colors = {widget_class: options(theme) for widget_class, options in WIDGET_COLORS.items()}

    def walk(w: tk.Misc) -> None:
        if _skips_subtree(w):
            return
        try:
            widget_class = w.winfo_class()
            children = w.winfo_children()
        except tk.TclError:
            return
        options = colors.get(widget_class)
        if options is not None and not _keeps_own_colors(w, widget_class):
            try:
                w.configure(**options)
            except tk.TclError:
                pass
        for child in children:
            walk(child)

    walk(widget)
