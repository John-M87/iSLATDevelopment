"""ThemeColors: the colours a theme gives classic Tk widgets."""

import pytest

from iSLAT.Modules.GUI.ThemeColors import WIDGET_COLORS, apply_theme_tree, menu_colors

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
