"""Molecule parameter sets (molsave CSV rows) that are applied in place."""

from __future__ import annotations

import csv
import io
import json
import os
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Union

import iSLAT.Constants as c

if TYPE_CHECKING:
    from .Molecule import Molecule
    from .MoleculeDict import MoleculeDict

__all__ = ["APPLIED_PARAMETERS", "PARAMETER_SETS_FORMAT", "SAVE_COLUMNS", "ApplyResult", "ParameterSet",
           "ParameterSetStore", "read_parameter_sets_json", "write_parameter_sets_json", "write_save_rows"]

SAVE_COLUMNS = (
    "Molecule Name", "File Path", "Molecule Label", "Temp", "Rad", "N_Mol", "Color", "Vis",
    "Dist", "StellarRV", "FWHM", "KeplerianFWHM", "InstrumentalProfile", "Broad", "RV Shift",
)

APPLIED_PARAMETERS = (
    "temp", "radius", "n_mol", "distance", "fwhm", "keplerian_fwhm",
    "instrumental_profile_key", "broad", "rv_shift", "is_visible",
)
_DISPLAY_ATTRIBUTES = ("color", "displaylabel")

Rows = Union[Mapping[str, Mapping[str, Any]], Iterable[Mapping[str, Any]]]

#: The "format" of a parameter sets JSON file (see :func:`write_parameter_sets_json`).
PARAMETER_SETS_FORMAT = "iSLAT parameter sets"
PARAMETER_SETS_VERSION = 1

# Values a raw row may leave out (rows captured from molecules have every column).
_ROW_DEFAULTS = {"KeplerianFWHM": 0.0, "InstrumentalProfile": "constant"}


def write_save_rows(stream, rows: Iterable[Mapping[str, Any]], lineterminator: str = "\r\n") -> None:
    """Write molsave CSV *rows* (with the :data:`SAVE_COLUMNS` header) to the text *stream*."""
    writer = csv.writer(stream, lineterminator=lineterminator)
    writer.writerow(SAVE_COLUMNS)
    for row in rows:
        defaults = {**_ROW_DEFAULTS, "Molecule Label": row["Molecule Name"]}
        writer.writerow([row.get(column, defaults.get(column, "")) for column in SAVE_COLUMNS])


@dataclass
class ApplyResult:
    """Molecule names by what :meth:`ParameterSet.apply_to` did to them."""

    updated: list[str] = field(default_factory=list)
    unchanged: list[str] = field(default_factory=list)
    added: list[str] = field(default_factory=list)
    replaced: list[str] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)
    failed: dict[str, str] = field(default_factory=dict)

    @property
    def changed(self) -> bool:
        return bool(self.updated or self.added or self.replaced or self.removed)

    def summary(self) -> str:
        parts = [f"{len(self.unchanged)} unchanged", f"{len(self.updated)} updated"]
        for label, names in (("added", self.added), ("rebuilt", self.replaced),
                             ("removed", self.removed), ("failed", self.failed)):
            if names:
                parts.append(f"{len(names)} {label}")
        return ", ".join(parts)


class ParameterSet:
    """The parameters of a set of molecules, as molsave CSV rows keyed by molecule name."""

    def __init__(self, rows: Rows, name: str = "") -> None:
        values = rows.values() if isinstance(rows, Mapping) else rows
        self.name = name
        self._rows: dict[str, dict[str, Any]] = {
            str(row["Molecule Name"]): dict(row) for row in values if row.get("Molecule Name")
        }

    @classmethod
    def capture(cls, molecules_dict: MoleculeDict, name: str = "") -> ParameterSet:
        return cls((_row_for(n, m, molecules_dict) for n, m in molecules_dict.items()), name=name)

    @classmethod
    def from_csv(cls, file_path: str, update_save_file_names: bool = False,
                 name: str | None = None) -> ParameterSet | None:
        """Read a molsave CSV; ``None`` if it is missing or empty."""
        import os

        from iSLAT.Modules.FileHandling.iSLATFileHandling import read_from_user_csv

        if not os.path.exists(file_path):
            return None
        rows = read_from_user_csv(os.path.dirname(file_path), os.path.basename(file_path),
                                  update_save_file_names=update_save_file_names)
        if not rows:
            return None
        return cls(rows, name=os.path.basename(file_path) if name is None else name)

    @classmethod
    def from_csv_text(cls, text: str, name: str = "", update_save_file_names: bool = False) -> ParameterSet:
        """Parse the full text of a molsave CSV (as :meth:`to_csv_text` writes it)."""
        rows = list(csv.DictReader(io.StringIO(text)))
        if update_save_file_names:  # as read_from_user_csv does, in memory only
            for row in rows:
                if row.get("File Path"):
                    row["File Path"] = row["File Path"].replace("data_Hitran_2020_", "data_Hitran_")
        return cls(rows, name=name)

    def to_csv_text(self) -> str:
        """The full molsave CSV of this set: what Save Parameters To File writes (with ``\\n`` line ends)."""
        stream = io.StringIO()
        write_save_rows(stream, self._rows.values(), lineterminator="\n")
        return stream.getvalue()

    @property
    def names(self) -> list[str]:
        return list(self._rows)

    def rows(self) -> list[dict[str, Any]]:
        return [dict(row) for row in self._rows.values()]

    def __len__(self) -> int:
        return len(self._rows)

    def __contains__(self, molecule_name: object) -> bool:
        return molecule_name in self._rows

    def __repr__(self) -> str:
        return f"ParameterSet(name={self.name!r}, molecules={self.names!r})"

    def apply_to(self, molecules_dict: MoleculeDict,
                 initial_molecule_parameters: Mapping[str, Any] | None = None) -> ApplyResult:
        """Make *molecules_dict* match this set, keeping molecules whose line data is unchanged.

        Kept molecules only get the parameters that differ, so their computed models
        survive.  Other molecules are built from their rows; molecules not in the set
        are removed.  No change notifications are sent: refresh the GUI afterwards.
        """
        initial = initial_molecule_parameters or {}
        result = ApplyResult()
        active_name = getattr(molecules_dict.active_molecule, "name", None)

        globals_changed = False
        if self._rows:
            first = next(iter(self._rows.values()))
            globals_changed = molecules_dict.restore_saved_globals(
                _to_float(first.get("Dist"), c.DEFAULT_DISTANCE),
                _to_float(first.get("StellarRV"), c.DEFAULT_STELLAR_RV),
            )

        to_insert: dict[str, Molecule] = {}
        for mol_name, row in self._rows.items():
            try:
                # Parsing the row like a full load guarantees the same values and defaults.
                fresh = molecules_dict.build_molecule(row, initial)
            except Exception as exc:
                result.failed[mol_name] = str(exc)
                continue
            existing = molecules_dict.get(mol_name)
            if existing is None:
                to_insert[mol_name] = fresh
                result.added.append(mol_name)
            elif not _same_line_data(existing, fresh):
                to_insert[mol_name] = fresh
                result.replaced.append(mol_name)
            elif _copy_parameters(fresh, existing):
                result.updated.append(mol_name)
            else:
                result.unchanged.append(mol_name)

        keep = set(result.updated) | set(result.unchanged)
        for mol_name in list(molecules_dict.keys()):
            if mol_name not in keep:
                del molecules_dict[mol_name]
                if mol_name not in to_insert:
                    result.removed.append(mol_name)
        for mol_name, molecule in to_insert.items():
            molecules_dict[mol_name] = molecule
        molecules_dict.reorder([n for n in self._rows if n in molecules_dict])

        if result.changed or globals_changed:
            molecules_dict.invalidate_summed_flux_cache()
        if active_name in molecules_dict and molecules_dict.active_molecule is not molecules_dict[active_name]:
            molecules_dict.active_molecule = molecules_dict[active_name]
        return result


def _row_for(mol_name: str, molecule: Molecule, molecules_dict: Any) -> dict[str, Any]:
    return {
        "Molecule Name": mol_name,
        "File Path": getattr(molecule, "filepath", getattr(molecule, "hitran_data", "")),
        "Molecule Label": getattr(molecule, "displaylabel", mol_name),
        "Temp": getattr(molecule, "temp", 600),
        "Rad": getattr(molecule, "radius", 0.5),
        "N_Mol": getattr(molecule, "n_mol", 1e17),
        "Color": getattr(molecule, "color", "#FF0000"),
        "Vis": getattr(molecule, "is_visible", True),
        "Dist": getattr(molecules_dict, "_global_dist", 140),
        "StellarRV": getattr(molecules_dict, "_global_stellar_rv", 0),
        "FWHM": getattr(molecule, "fwhm", 200),
        "KeplerianFWHM": getattr(molecule, "keplerian_fwhm", 0.0),
        "InstrumentalProfile": getattr(molecule, "instrumental_profile_key", "constant"),
        "Broad": getattr(molecule, "broad", 2.5),
        "RV Shift": getattr(molecule, "rv_shift", 0),
    }


def _to_float(value: Any, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float(default)


def _same_line_data(existing: Molecule, fresh: Molecule) -> bool:
    # Line data or a partition function replaced this session isn't saved, so rebuild those.
    return (getattr(existing, "filepath", None) == getattr(fresh, "filepath", None)
            and getattr(existing, "_line_list_version", 0) == 0)


def _copy_parameters(source: Molecule, target: Molecule) -> bool:
    # Pass only differing values: setting a parameter marks the models dirty even if unchanged.
    changes = {p: getattr(source, p) for p in APPLIED_PARAMETERS
               if getattr(target, p) != getattr(source, p)}
    if changes:
        target.bulk_update_parameters(changes, skip_notification=True)
    display_changed = False
    for attribute in _DISPLAY_ATTRIBUTES:
        value = getattr(source, attribute, None)
        if getattr(target, attribute, None) != value:
            setattr(target, attribute, value)
            display_changed = True
    return bool(changes) or display_changed


def write_parameter_sets_json(path: str, parameter_sets: Iterable[ParameterSet], active: str | None = None) -> str:
    """Write *parameter_sets* to the JSON file *path*, each as its name and full molsave CSV text.

    *active* names the set shown when they were saved.  The file is replaced only once it is written.
    """
    data = {
        "format": PARAMETER_SETS_FORMAT,
        "version": PARAMETER_SETS_VERSION,
        "active": active,
        "sets": [{"name": pset.name, "csv": pset.to_csv_text()} for pset in parameter_sets],
    }
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    temp_path = f"{path}.tmp"
    try:
        with open(temp_path, "w", encoding="utf-8") as stream:
            json.dump(data, stream, indent=2, ensure_ascii=False)
            stream.write("\n")
        os.replace(temp_path, path)
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)
    return path


def read_parameter_sets_json(path: str, update_save_file_names: bool = False) -> tuple[list[ParameterSet], str | None]:
    """Read a file written by :func:`write_parameter_sets_json`: (the sets, the name of the one shown).

    Raises ``ValueError`` if it is not a parameter sets file.
    """
    with open(path, encoding="utf-8") as stream:
        try:
            data = json.load(stream)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{os.path.basename(path)} is not a JSON file: {exc}") from None
    if not isinstance(data, dict) or data.get("format") != PARAMETER_SETS_FORMAT:
        raise ValueError(f"{os.path.basename(path)} is not an iSLAT parameter sets file")
    if not isinstance(data.get("version"), int) or data["version"] > PARAMETER_SETS_VERSION:
        raise ValueError(f"{os.path.basename(path)} was written by a newer iSLAT (version {data.get('version')})")
    entries = data.get("sets")
    if not isinstance(entries, list):
        raise ValueError(f"{os.path.basename(path)} has no list of sets")
    sets = []
    for index, entry in enumerate(entries, start=1):
        if not isinstance(entry, dict) or not isinstance(entry.get("csv"), str):
            raise ValueError(f"Set {index} of {os.path.basename(path)} has no CSV text")
        name = str(entry.get("name") or f"Set {index}")
        sets.append(ParameterSet.from_csv_text(entry["csv"], name=name,
                                               update_save_file_names=update_save_file_names))
    active = data.get("active")
    return sets, active if isinstance(active, str) else None


class ParameterSetStore:
    """The parameter sets of a session, each with its in-memory edits and last saved version.

    One set is active: the molecules show it.  Opening or switching to another
    set first keeps the active set's current parameters in memory, so no edits
    are lost; saving and reverting work on the active set.  A set is modified
    when its parameters differ from its last saved (or opened) version.
    """

    def __init__(self) -> None:
        self._current: dict[str, ParameterSet] = {}
        self._saved: dict[str, ParameterSet] = {}
        self._paths: dict[str, str | None] = {}
        self.active: str | None = None
        self._listeners: list[Any] = []
        # "Untitled" sets made for parameters that came from no file; one left
        # unchanged is dropped when another set is shown.
        self._scratch: set = set()

    def add_listener(self, callback) -> None:
        """Call *callback()* whenever sets are opened, switched, saved, reverted, renamed or closed."""
        if callback not in self._listeners:
            self._listeners.append(callback)

    def remove_listener(self, callback) -> None:
        if callback in self._listeners:
            self._listeners.remove(callback)

    def _changed(self) -> None:
        for callback in list(self._listeners):
            callback()

    @property
    def names(self) -> list[str]:
        return list(self._current)

    def __contains__(self, name: object) -> bool:
        return name in self._current

    def path(self, name: str | None = None) -> str | None:
        return self._paths.get(name or self.active)

    def find(self, path: str | None) -> str | None:
        """The set opened from or saved to *path*, if any."""
        if not path:
            return None
        key = _path_key(path)
        return next((n for n, p in self._paths.items() if p and _path_key(p) == key), None)

    def is_modified(self, molecules_dict: MoleculeDict | None = None, name: str | None = None) -> bool:
        """Whether set *name* (default: the active one, read from *molecules_dict*) has unsaved changes."""
        name = name or self.active
        if name not in self._saved:
            return False
        if name == self.active and molecules_dict is not None:
            current = ParameterSet.capture(molecules_dict)
        else:
            current = self._current[name]
        return current.rows() != self._saved[name].rows()

    def open(self, parameter_set: ParameterSet, molecules_dict: MoleculeDict, apply,
             path: str | None = None) -> str:
        """Make *parameter_set* (read from *path*) the active set; returns its name.

        A set already opened from *path* is switched to instead, keeping its
        in-memory edits.  A set without a path (e.g. the defaults) is applied
        fresh; it replaces a path-less set of the same name only when that set
        has no unsaved changes.  *apply* applies a set to the molecules
        (``iSLAT.apply_parameter_set``).
        """
        existing = self.find(path)
        if existing:
            self.switch(existing, molecules_dict, apply)
            return existing
        name = parameter_set.name or (os.path.basename(path) if path else "Parameters")
        replace = (not path and name in self._current and self._paths[name] is None
                   and not self.is_modified(molecules_dict, name))
        if not replace:
            name = self._unique_name(name)
        self._stash_active(molecules_dict)
        apply(parameter_set)
        self._set(name, ParameterSet.capture(molecules_dict, name), path)
        self._changed()
        return name

    def ensure_active(self, molecules_dict: MoleculeDict) -> str | None:
        """Put the molecules' parameters in an "Untitled" set if no set is active (e.g. at startup)."""
        if self.active is None and molecules_dict is not None and len(molecules_dict):
            name = self._unique_name(UNTITLED)
            self._set(name, ParameterSet.capture(molecules_dict, name), None)
            self._scratch.add(name)
            self._changed()
        return self.active

    def new(self, molecules_dict: MoleculeDict, name: str | None = None) -> str:
        """Make a new set (not tied to a file) holding the current parameters, and make it active."""
        self._stash_active(molecules_dict)
        name = self._unique_name((name or "").strip() or "Set")
        self._set(name, ParameterSet.capture(molecules_dict, name), None)
        self._changed()
        return name

    def rename(self, old: str, new: str) -> str:
        """Rename set *old*; returns the name used (made unique).  Its file, if any, is unchanged."""
        if old not in self._current:
            raise KeyError(f"No parameter set named {old!r}")
        new = (new or "").strip()
        if not new or new == old:
            return old
        new = self._unique_name(new)
        for table in (self._current, self._saved, self._paths):  # rename in place, keeping the order
            items = list(table.items())
            table.clear()
            table.update((new if n == old else n, value) for n, value in items)
        if self.active == old:
            self.active = new
        if old in self._scratch:  # a named set is the user's, never dropped automatically
            self._scratch.discard(old)
        self._changed()
        return new

    def close(self, name: str, molecules_dict: MoleculeDict, apply) -> None:
        """Forget set *name* (and its unsaved changes); closing the active set shows a neighbour."""
        if name not in self._current:
            raise KeyError(f"No parameter set named {name!r}")
        names = self.names
        if name == self.active:
            others = names[:names.index(name)][-1:] or names[names.index(name) + 1:][:1]
            if others:
                self._scratch.discard(name)  # closing is explicit: never auto-dropped twice
                self.switch(others[0], molecules_dict, apply)
        if name in self._current:
            self._forget(name)
        self._changed()

    def snapshot(self, molecules_dict: MoleculeDict) -> list[ParameterSet]:
        """Every set as it is now, unsaved edits included (the active one read from *molecules_dict*)."""
        return [ParameterSet.capture(molecules_dict, name) if name == self.active and molecules_dict is not None
                else self._current[name] for name in self.names]

    def add(self, parameter_sets: Iterable[ParameterSet], molecules_dict: MoleculeDict, apply,
            active: str | None = None) -> list[str]:
        """Add *parameter_sets* as new sets (not tied to a file); returns their names, made unique.

        Each is applied once so it holds the values the molecules get.  The set named
        *active* (else the first) is shown, and the shown set's edits stay in memory.
        """
        parameter_sets = list(parameter_sets)
        if not parameter_sets:
            return []
        self._stash_active(molecules_dict)
        names = []
        for pset in parameter_sets:
            apply(pset)
            name = self._unique_name(pset.name or "Set")
            self._current[name] = self._saved[name] = ParameterSet.capture(molecules_dict, name)
            self._paths[name] = None
            names.append(name)
        original = [pset.name for pset in parameter_sets]
        shown = names[original.index(active)] if active in original else names[0]
        if shown != names[-1]:
            apply(self._current[shown])
        self.active = shown
        self._changed()
        return names

    def cycle(self, step: int, molecules_dict: MoleculeDict, apply) -> str | None:
        """Switch to the set *step* places after the active one (wrapping); returns its name."""
        names = self.names
        if not names:
            return None
        start = names.index(self.active) if self.active in names else -1 if step > 0 else 0
        name = names[(start + step) % len(names)]
        self.switch(name, molecules_dict, apply)
        return name

    def switch(self, name: str, molecules_dict: MoleculeDict, apply) -> None:
        """Show set *name*, keeping the active set's current parameters in memory."""
        if name not in self._current:
            raise KeyError(f"No parameter set named {name!r}")
        if name == self.active:
            return
        self._stash_active(molecules_dict)
        apply(self._current[name])
        self.active = name
        self._changed()

    def mark_saved(self, molecules_dict: MoleculeDict, path: str) -> str:
        """Record that the molecules' parameters were written to *path*; returns that set's name.

        The set for *path* (created if new) becomes active and unmodified.  When
        another set was active, its edits now live in the saved set, so it goes
        back to its own last saved version.
        """
        target = self.find(path)
        if self.active and self.active != target:
            if self.active in self._scratch:
                self._forget(self.active)
            else:
                self._current[self.active] = self._saved[self.active]
        name = target or self._unique_name(os.path.basename(path))
        self._set(name, ParameterSet.capture(molecules_dict, name), path)
        self._changed()
        return name

    def revert(self, molecules_dict: MoleculeDict, apply) -> bool:
        """Restore the active set's last saved version; returns whether there was one."""
        if self.active not in self._saved:
            return False
        saved = self._saved[self.active]
        apply(saved)
        self._current[self.active] = saved
        self._changed()
        return True

    def _set(self, name: str, snapshot: ParameterSet, path: str | None) -> None:
        self._current[name] = self._saved[name] = snapshot
        self._paths[name] = path
        self.active = name

    def _stash_active(self, molecules_dict: MoleculeDict) -> None:
        """Keep the shown parameters before another set is shown."""
        if self.active is None:
            # Parameters in no set (none opened yet, or the last one closed): keep them.
            if molecules_dict is not None and len(molecules_dict):
                name = self._unique_name(UNTITLED)
                snapshot = ParameterSet.capture(molecules_dict, name)
                self._current[name] = self._saved[name] = snapshot
                self._paths[name] = None
        elif self.active in self._scratch and not self.is_modified(molecules_dict):
            self._forget(self.active)  # an untouched Untitled set holds nothing worth keeping
        elif self.active in self._current:
            self._current[self.active] = ParameterSet.capture(molecules_dict, self.active)

    def _forget(self, name: str) -> None:
        for table in (self._current, self._saved, self._paths):
            del table[name]
        self._scratch.discard(name)
        if self.active == name:
            self.active = None

    def _unique_name(self, name: str) -> str:
        candidate, n = name, 2
        while candidate in self._current:
            candidate, n = f"{name} ({n})", n + 1
        return candidate


UNTITLED = "Untitled"


def _path_key(path: str) -> str:
    return os.path.normcase(os.path.abspath(str(path)))
