"""ThemeColors: the colours a theme gives classic Tk widgets."""

import pytest

import json
import platform
from pathlib import Path

from iSLAT.Modules.GUI import ThemeColors
from iSLAT.Modules.GUI.ThemeColors import (
    WIDGET_COLORS,
    apply_theme_tree,
    match_native_appearance,
    menu_colors,
    native_appearance,
    theme_is_dark,
)

THEMES = Path(__file__).resolve().parents[1] / "iSLAT" / "DATAFILES" / "CONFIG" / "GUIThemes"

THEME = {
    "background": "#101010",
    "foreground": "#eeeeee",
    "background_accent_color": "#202020",
    "data_field_background": "#303030",
    "selection_color": "#00aa00",
    "buttons": {"DefaultBotton": {"background": "#404040", "active_background": "#505050"}},
}


@pytest.fixture
def tk_root():
    import tkinter as tk
    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip("Tk display not available (headless environment)")
    root.withdraw()
    yield root
    root.destroy()


def test_menu_colors():
    assert menu_colors(THEME) == {"bg": "#404040", "fg": "#eeeeee",
                                  "activebackground": "#505050", "activeforeground": "#eeeeee"}


def test_menu_colors_fall_back_to_the_selection_color():
    assert menu_colors({"selection_color": "#00aa00"})["activebackground"] == "#00aa00"


def test_every_class_entry_is_valid_for_its_widget(tk_root):
    import tkinter as tk
    widgets = {"Frame": tk.Frame, "Canvas": tk.Canvas, "Label": tk.Label, "Button": tk.Button,
               "Menu": tk.Menu, "Menubutton": tk.Menubutton, "Entry": tk.Entry, "Text": tk.Text,
               "Listbox": tk.Listbox, "Checkbutton": tk.Checkbutton}
    assert set(widgets) == set(WIDGET_COLORS)
    for widget_class, options in WIDGET_COLORS.items():
        widget = widgets[widget_class](tk_root)
        assert widget.winfo_class() == widget_class
        widget.configure(**options(THEME))  # raises TclError for an unknown option


def test_tree_is_themed_except_widgets_with_their_own_colors(tk_root):
    import tkinter as tk

    class NavigationToolbar2Tk(tk.Frame):
        pass

    top = tk.Frame(tk_root)
    entry = tk.Entry(tk.Frame(top))  # nested
    text = tk.Text(top)
    color_button = tk.Label(top, bg="#ff0000")
    color_button.color = "#ff0000"
    toolbar = NavigationToolbar2Tk(top)
    toolbar_canvas = tk.Canvas(toolbar, bg="#ffffff")
    toolbar_label = tk.Label(toolbar)

    apply_theme_tree(top, THEME)

    assert top.cget("bg") == "#101010"
    assert entry.cget("bg") == "#202020" and entry.cget("insertbackground") == "#eeeeee"
    assert text.cget("bg") == "#303030"
    assert color_button.cget("bg") == "#ff0000"
    assert toolbar_canvas.cget("bg") == "#ffffff"
    assert toolbar_label.cget("fg") == "#eeeeee"
    top.destroy()


# ---------------------------------------------------------------------------
# macOS native appearance: native widgets follow the theme, not the system
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("background, dark", [
    ("#FFFFFF", False), ("#101010", True), ("#fff", False), ("#000", True), ("#8a9ec8", False), ("bogus", False),
])
def test_theme_is_dark_from_its_background(background, dark):
    assert theme_is_dark({"background": background}) is dark


def test_named_background_colours_need_a_widget(tk_root):
    assert theme_is_dark({"background": "white"}, tk_root) is False
    assert theme_is_dark({"background": "black"}, tk_root) is True


@pytest.mark.parametrize("file_name, appearance", [
    ("LightTheme.json", "aqua"), ("DarkTheme.json", "darkaqua"), ("PastelBlue.json", None)])
def test_shipped_themes(file_name, appearance):
    theme = json.loads((THEMES / file_name).read_text())
    expected = appearance or ("darkaqua" if theme_is_dark(theme) else "aqua")
    assert native_appearance(theme, file_name[:-5]) == expected
    assert native_appearance(theme, "auto") == native_appearance(theme, "AUTO") == "auto"  # follows the system


def test_does_nothing_off_macos(tk_root, monkeypatch):
    monkeypatch.setattr(ThemeColors.platform, "system", lambda: "Windows")
    assert match_native_appearance(tk_root, {"background": "#FFFFFF"}, "LightTheme") is None


@pytest.mark.skipif(platform.system() != "Darwin", reason="macOS appearance")
def test_main_window_and_later_windows_get_the_theme_appearance(tk_root):
    import tkinter as tk

    def appearance(window):
        return str(window.tk.call("::tk::unsupported::MacWindowStyle", "appearance", window))

    assert match_native_appearance(tk_root, {"background": "#FFFFFF"}, "LightTheme") == "aqua"
    assert appearance(tk_root) == "aqua"
    top = tk.Toplevel(tk_root)
    top.update()  # mapped: the <Map> binding sets it
    assert appearance(top) == "aqua"
    # Calling it again (e.g. another theme) updates the open windows, binding only once
    assert match_native_appearance(tk_root, {"background": "#000000"}, "DarkTheme") == "darkaqua"
    assert appearance(tk_root) == appearance(top) == "darkaqua"
    assert tk_root.bind_class("Toplevel", "<Map>").count("_on_toplevel_map") <= 1
    top.destroy()
