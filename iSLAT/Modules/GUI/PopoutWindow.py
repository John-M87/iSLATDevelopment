"""Shared behaviour of iSLAT's popout windows.

* :class:`PopoutWindow` — a ``Toplevel`` that :meth:`~PopoutWindow.open` shows
  once per key (by default per iSLAT instance) and raises when opened again.
* :func:`center_on_screen` / :func:`fit_to_screen` — initial placement, also
  used by dialogs that are not popouts.
* :class:`FigureExportMixin` — "Save Figure…" / "Copy Figure to Clipboard"
  for a window that shows a matplotlib figure.
"""

from __future__ import annotations

import re
import tkinter as tk
from collections.abc import Hashable
from typing import Any, ClassVar, Self


def center_on_screen(win: tk.Wm) -> None:
    """Centre *win* on the screen at its natural (requested) size."""
    win.update_idletasks()
    x = win.winfo_screenwidth() // 2 - win.winfo_width() // 2
    y = win.winfo_screenheight() // 2 - win.winfo_height() // 2
    win.geometry(f"+{max(x, 0)}+{max(y, 0)}")


def fit_to_screen(
    win: tk.Wm,
    max_size: tuple[int, int],
    screen_fraction: tuple[float, float],
    minsize: tuple[int, int],
) -> None:
    """Size *win* to ``min(max_size, screen_fraction * screen)``, centre it, and set its minimum size."""
    sw, sh = win.winfo_screenwidth(), win.winfo_screenheight()
    w = min(max_size[0], int(sw * screen_fraction[0]))
    h = min(max_size[1], int(sh * screen_fraction[1]))
    win.geometry(f"{w}x{h}+{max((sw - w) // 2, 0)}+{max((sh - h) // 2, 0)}")
    win.minsize(*minsize)


class PopoutWindow(tk.Toplevel):
    """A ``Toplevel`` that :meth:`open` shows once per key, raising it when opened again.

    Each subclass keeps its own registry of open windows, ``_instances``.  The
    key is the ``islat`` argument's id (one window per iSLAT instance) unless
    the subclass overrides :meth:`_key_for`.  :meth:`_reopen` lets a window
    refresh itself, or decline to be reused, when it is opened again.
    Closing through the window manager calls :meth:`_on_close`; subclasses
    extend it with their own cleanup and then call ``super()._on_close()``.
    """

    _instances: ClassVar[dict[Hashable, PopoutWindow]] = {}

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        cls._instances = {}

    def __init__(self, parent: tk.Misc, title: str, *, resizable: bool = True) -> None:
        super().__init__(parent)
        self._instance_key: Hashable | None = None
        self.title(title)
        self.resizable(resizable, resizable)
        self.protocol("WM_DELETE_WINDOW", self._on_close)

    @staticmethod
    def _key_for(parent: tk.Misc, islat: Any = None, *args: Any, **kwargs: Any) -> Hashable:
        """Registry key of a window opened with these arguments."""
        return id(islat)

    @classmethod
    def open(cls, *args: Any, **kwargs: Any) -> Self:
        """Open a window for these (constructor) arguments, or raise the one already open."""
        key = cls._key_for(*args, **kwargs)
        existing = cls._instances.get(key)
        if existing is not None:
            try:
                if existing.winfo_exists() and existing._reopen(*args, **kwargs):
                    existing.deiconify()
                    existing.lift()
                    existing.focus_force()
                    return existing
            except Exception:
                pass
            cls._instances.pop(key, None)
        win = cls(*args, **kwargs)
        win._instance_key = key
        cls._instances[key] = win
        return win

    def _reopen(self, *args: Any, **kwargs: Any) -> bool:
        """Refresh this open window before :meth:`open` raises it; ``False`` opens a new one instead."""
        return True

    def _on_close(self) -> None:
        """Drop this window from the registry and destroy it."""
        registry = type(self)._instances
        if registry.get(self._instance_key) is self:
            del registry[self._instance_key]
        try:
            self.destroy()
        except tk.TclError:
            pass


class FigureExportMixin:
    """Save or copy the matplotlib figure ``self._fig`` of a ``Toplevel``.

    Hosts define :meth:`_default_figure_name` (the suggested file name) and
    :meth:`_figure_message` (how outcomes are shown to the user).
    """

    _fig: Any
    _SAVE_FILETYPES = (
        ("PDF files", "*.pdf"), ("PNG files", "*.png"), ("SVG files", "*.svg"),
        ("All files", "*.*"),
    )

    def _default_figure_name(self) -> str:
        """Suggested file name (without extension) for :meth:`save_figure`."""
        return "figure"

    def _figure_message(self, text: str, *, error: bool, title: str) -> None:
        """Show the outcome of a save or copy."""
        print(text)

    def _add_figure_menu_items(self, menu: tk.Menu) -> None:
        menu.add_command(label="Save Figure…", command=self.save_figure)
        menu.add_command(label="Copy Figure to Clipboard", command=self.copy_figure_to_clipboard)

    def save_figure(self, save_path: str | None = None, dpi: int = 300) -> str | None:
        """Save the figure as shown; the format follows the file extension (PDF, PNG, SVG, ...).

        Opens a file dialog when *save_path* is ``None``.  Returns the saved
        path, or ``None`` if cancelled or the save failed.
        """
        if self._fig is None:
            return None
        if save_path is None:
            from tkinter import filedialog
            stem = re.sub(r"[^\w.-]+", "_", self._default_figure_name())
            save_path = filedialog.asksaveasfilename(
                parent=self, title="Save Figure", defaultextension=".pdf",
                initialfile=f"{stem}.pdf", filetypes=self._SAVE_FILETYPES,
            )
        if not save_path:
            return None
        try:
            self._fig.savefig(save_path, bbox_inches="tight", dpi=dpi)
        except Exception as exc:
            self._figure_message(f"Could not save figure: {exc}", error=True, title="Save Error")
            return None
        self._figure_message(f"Figure saved to: {save_path}", error=False, title="Save Complete")
        return str(save_path)

    def copy_figure_to_clipboard(self) -> bool:
        """Copy the figure as shown to the clipboard as a PNG image; ``True`` when copied."""
        if self._fig is None:
            return False
        from iSLAT.Modules.Plotting.FigureClipboard import ClipboardError, copy_figure_to_clipboard
        try:
            copy_figure_to_clipboard(self._fig)
        except ClipboardError as exc:
            self._figure_message(f"Could not copy figure: {exc}", error=True, title="Copy Error")
            return False
        self._figure_message("Figure copied to the clipboard.", error=False, title="Copy Complete")
        return True
