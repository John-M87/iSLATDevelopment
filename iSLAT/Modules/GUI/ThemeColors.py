"""ThemeColors - the colours a theme gives classic Tk widgets.

:func:`apply_theme_tree` walks a widget tree and configures every widget
whose Tk class is in :data:`WIDGET_COLORS` (ttk widgets are styled through
``ttk.Style`` instead).  :func:`menu_colors` gives the options of a themed
``tk.Menu``; pass them when creating one (``tk.Menu(parent, **menu_colors(theme))``)
so it matches before the first theme change.

:func:`match_native_appearance` makes macOS draw its native widgets (ttk widgets,
default-coloured Tk widgets, scroll bars, title bars) light or dark to match the
theme, instead of following the system appearance.
"""
from __future__ import annotations

import platform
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


# ---------------------------------------------------------------------------
# macOS native appearance
# ---------------------------------------------------------------------------
#: Tk's appearance names: light, dark, and following the system.
MAC_LIGHT, MAC_DARK, MAC_AUTO = "aqua", "darkaqua", "auto"


def theme_is_dark(theme: dict[str, Any], widget: tk.Misc | None = None) -> bool:
    """Whether *theme*'s background is dark (relative luminance below one half).

    *widget* resolves named colours (e.g. ``"white"``); without it only ``#rgb`` / ``#rrggbb`` are read.
    """
    color = str(_color(theme, "background"))
    try:
        if widget is not None:
            red, green, blue = (value / 65535 for value in widget.winfo_rgb(color))
        else:
            digits = color.lstrip("#")
            if len(digits) == 3:
                digits = "".join(c * 2 for c in digits)
            red, green, blue = (int(digits[i:i + 2], 16) / 255 for i in (0, 2, 4))
    except (ValueError, tk.TclError):
        return False
    return 0.2126 * red + 0.7152 * green + 0.0722 * blue < 0.5


def native_appearance(theme: dict[str, Any], theme_key: Any = None, widget: tk.Misc | None = None) -> str:
    """The macOS appearance for *theme*: ``"auto"`` for the "auto" theme (it follows the system already)."""
    if isinstance(theme_key, str) and theme_key.lower() == "auto":
        return MAC_AUTO
    return MAC_DARK if theme_is_dark(theme, widget) else MAC_LIGHT


def _set_window_appearance(window: tk.Misc, appearance: str) -> None:
    try:
        if str(window.tk.call("::tk::unsupported::MacWindowStyle", "appearance", window)) != appearance:
            window.tk.call("::tk::unsupported::MacWindowStyle", "appearance", window, appearance)
    except tk.TclError:
        pass  # Tk without appearance support, or a window being destroyed


def _on_toplevel_map(event: tk.Event) -> None:
    window = event.widget  # the class binding only fires for Toplevel windows
    appearance = getattr(window._root(), "_islat_mac_appearance", None)
    if appearance:
        _set_window_appearance(window, appearance)


def match_native_appearance(root: tk.Misc, theme: dict[str, Any], theme_key: Any = None) -> str | None:
    """On macOS, draw every window's native widgets light or dark as *theme* is; returns the appearance used.

    Tk's native widgets otherwise follow the system appearance, so a light theme on a
    Mac in dark mode gave dark entries, buttons and frames around light plots.  The
    main window is set now and each window opened later as it is shown.  Native
    dialogs (file pickers, message boxes) and menus still follow the system.
    Does nothing on other systems.
    """
    if platform.system() != "Darwin":
        return None
    root = root._root()
    appearance = native_appearance(theme, theme_key, root)
    first = getattr(root, "_islat_mac_appearance", None) is None
    root._islat_mac_appearance = appearance
    try:
        root.update_idletasks()  # Tk can only set the appearance of a window that exists
    except tk.TclError:
        return None
    _set_window_appearance(root, appearance)
    for child in root.winfo_children():
        if isinstance(child, tk.Toplevel):
            _set_window_appearance(child, appearance)
    if first:
        root.bind_class("Toplevel", "<Map>", _on_toplevel_map, add="+")
    return appearance
