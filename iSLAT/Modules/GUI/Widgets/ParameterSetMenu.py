"""Parameter Sets submenu (in Manage Models): lists the session's parameter sets and switches between them."""

import tkinter as tk
import os
from tkinter import filedialog, messagebox, simpledialog
from typing import Any

from iSLAT.Modules.DataTypes.Molecule import Molecule

from ..KeyBindings import shortcut_text

MODIFIED_MARK = " •"   # shown after a set with unsaved changes
NO_SET_LABEL = "Parameter Sets"
_MAX_LABEL_CHARS = 28
SAVE_JSON_LABEL = "Save All Sets to JSON\u2026"
LOAD_JSON_LABEL = "Load Sets from JSON\u2026"
_JSON_FILETYPES = [("JSON files", "*.json"), ("All files", "*.*")]


class ParameterSetMenu:
    """A submenu of *parent_menu* listing every parameter set to switch to.

    Its label shows the active set and whether it has unsaved changes, e.g. ``Parameter Sets (B •)``.
    *tips* is the parent menu's MenuToolTip dict: *tip* is kept under the current label.
    *dialog_parent* is the widget the name / close dialogs are shown over.
    """

    def __init__(self, parent_menu: tk.Menu, islat: Any, menu_options: dict[str, Any] | None = None,
                 tips: dict[str, str] | None = None, tip: str = "",
                 dialog_parent: tk.Misc | None = None) -> None:
        self.islat = islat
        self.parent_menu = parent_menu
        self.dialog_parent = dialog_parent or parent_menu
        self.menu = tk.Menu(parent_menu, tearoff=0, postcommand=self._rebuild, **(menu_options or {}))
        self._label_text = NO_SET_LABEL
        parent_menu.add_cascade(label=self._label_text, menu=self.menu)
        self._tips = tips if tips is not None else {}
        self._tip = tip
        if tip:
            self._tips[self._label_text] = tip
        self._choice = tk.StringVar(master=parent_menu)
        self._refresh_pending = False

        self.store.add_listener(self.refresh)
        Molecule.add_molecule_parameter_change_callback(self._on_parameter_change)
        try:
            islat.molecules_dict.add_global_parameter_change_callback(self._on_parameter_change)
        except AttributeError:
            pass
        self.refresh()

    @property
    def label(self) -> str:
        """The submenu's label in the parent menu."""
        return self._label_text

    def _cascade_index(self) -> int | None:
        menu = self.parent_menu
        end = menu.index("end")
        for i in range(0 if end is None else end + 1):
            if menu.type(i) == "cascade" and str(menu.entrycget(i, "menu")) == str(self.menu):
                return i
        return None

    @property
    def store(self):
        return self.islat.parameter_sets

    # -- display ---------------------------------------------------------
    def _label(self, name: str) -> str:
        modified = self.store.is_modified(self.islat.molecules_dict, name)
        return name + (MODIFIED_MARK if modified else "")

    def refresh(self) -> None:
        """Show the active set (and whether it has unsaved changes) in the submenu's label."""
        self._refresh_pending = False
        name = self.store.active
        if name is None:
            text = NO_SET_LABEL
        else:
            # Shorten the name, never the unsaved-changes mark
            shown = name if len(name) <= _MAX_LABEL_CHARS else name[:_MAX_LABEL_CHARS - 1] + "…"
            modified = MODIFIED_MARK if self.store.is_modified(self.islat.molecules_dict, name) else ""
            text = f"{NO_SET_LABEL} ({shown}{modified})"
        if text == self._label_text:
            return
        try:
            index = self._cascade_index()
            if index is None:
                return
            self.parent_menu.entryconfigure(index, label=text)
        except tk.TclError:
            return
        if self._tip:
            self._tips.pop(self._label_text, None)
            self._tips[text] = self._tip
        self._label_text = text

    def _on_parameter_change(self, *_args) -> None:
        # Parameter edits arrive in bursts (e.g. typing); refresh once they settle.
        if self._refresh_pending:
            return
        self._refresh_pending = True
        try:
            self.parent_menu.after_idle(self.refresh)
        except tk.TclError:
            self._refresh_pending = False

    def _rebuild(self) -> None:
        """Fill the menu as it opens, so the unsaved-change marks are current."""
        menu, store = self.menu, self.store
        menu.delete(0, "end")
        self._choice.set(store.active or "")
        for name in store.names:
            menu.add_radiobutton(label=self._label(name), variable=self._choice, value=name,
                                 command=lambda n=name: self.switch(n))
        if not store.names:
            menu.add_command(label="No parameter sets yet", state="disabled")
        menu.add_separator()
        many = "normal" if len(store.names) > 1 else "disabled"
        menu.add_command(label="Previous Set", accelerator=shortcut_text("previous_parameter_set"),
                         command=lambda: self.cycle(-1), state=many)
        menu.add_command(label="Next Set", accelerator=shortcut_text("next_parameter_set"),
                         command=lambda: self.cycle(1), state=many)
        menu.add_separator()
        has_active = "normal" if store.active else "disabled"
        menu.add_command(label="New Set from Current Parameters…", command=self.new_set)
        menu.add_command(label="Rename Set…", command=self.rename_set, state=has_active)
        menu.add_command(label="Close Set", command=self.close_set, state=has_active)
        menu.add_separator()
        has_sets = "normal" if store.names or len(getattr(self.islat, "molecules_dict", None) or ()) else "disabled"
        menu.add_command(label=SAVE_JSON_LABEL, command=self.save_sets_to_json, state=has_sets)
        menu.add_command(label=LOAD_JSON_LABEL, command=self.load_sets_from_json)
        self.refresh()

    def _announce(self, message: str) -> None:
        data_field = getattr(getattr(self.islat, "GUI", None), "data_field", None)
        if data_field is not None:
            data_field.insert_text(message, clear_after=True)

    # -- actions ---------------------------------------------------------
    def switch(self, name: str) -> None:
        if name != self.store.active:
            self.islat.switch_parameter_set(name)
            self._announce(f"Showing parameter set: {name}")

    def cycle(self, step: int) -> None:
        if len(self.store.names) > 1:
            name = self.islat.cycle_parameter_set(step)
            self._announce(f"Showing parameter set: {name}")

    def new_set(self) -> str | None:
        name = simpledialog.askstring(
            "New Parameter Set", "Name of a new set holding the current parameters:",
            initialvalue=f"Set {len(self.store.names) + 1}", parent=self.dialog_parent)
        if not name or not name.strip():
            return None
        name = self.store.new(self.islat.molecules_dict, name)
        self._announce(f"Made parameter set: {name}")
        return name

    def rename_set(self) -> str | None:
        old = self.store.active
        if old is None:
            return None
        new = simpledialog.askstring("Rename Parameter Set", "New name:", initialvalue=old, parent=self.dialog_parent)
        if not new or not new.strip():
            return None
        return self.store.rename(old, new)

    def close_set(self) -> None:
        name = self.store.active
        if name is None:
            return
        if self.store.is_modified(self.islat.molecules_dict, name) and messagebox.askquestion(
                "Close Parameter Set", f"Close {name} and discard its unsaved changes?",
                parent=self.dialog_parent) == "no":
            return
        self.islat.close_parameter_set(name)
        shown = self.store.active
        self._announce(f"Closed parameter set: {name}" + (f"; showing {shown}" if shown else ""))

    def _save_folder(self) -> str:
        from iSLAT.Modules.FileHandling import save_folder_path
        return str(save_folder_path)

    def save_sets_to_json(self) -> str | None:
        """Ask for a JSON file and write every set to it (each as its full CSV text)."""
        path = filedialog.asksaveasfilename(
            title="Save All Parameter Sets", parent=self.dialog_parent, initialdir=self._save_folder(),
            initialfile=self.islat.parameter_sets_file_name(), defaultextension=".json",
            filetypes=_JSON_FILETYPES)
        if not path:
            return None
        try:
            self.islat.save_parameter_sets_to(path)
        except Exception as exc:
            self._announce(f"Error saving parameter sets: {exc}")
            return None
        count = len(self.store.names)
        self._announce(f"Saved {count} parameter set{'s' if count != 1 else ''} to: {path}")
        return path

    def load_sets_from_json(self) -> list[str]:
        """Ask for a JSON file written by Save All Sets to JSON and add its sets."""
        path = filedialog.askopenfilename(
            title="Load Parameter Sets", parent=self.dialog_parent, initialdir=self._save_folder(),
            filetypes=_JSON_FILETYPES)
        if not path:
            return []
        self._announce("Loading parameter sets, this may take a moment...")
        try:
            names = self.islat.load_parameter_sets_from(path)
        except Exception as exc:
            self._announce(f"Error loading parameter sets: {exc}")
            return []
        if not names:
            self._announce(f"No parameter sets in {os.path.basename(path)}")
        else:
            self._announce(f"Loaded {len(names)} parameter set{'s' if len(names) != 1 else ''} from "
                           f"{os.path.basename(path)}; showing {self.store.active}")
        return names
