"""
Unified registry of line properties.

This is the **single list of line properties** shared by the
population-diagram X / Y axes, color-by and marker-shape settings and by the
line-list filter (:mod:`~iSLAT.Modules.GUI.Widgets.LineListFilterWindow`).
Every property is described by a :class:`PlotAxisEntry` and registered with
the global :class:`PlotAxisRegistry` singleton; the entry says how the plot
reads the property (``resolve_array`` / ``resolve_scalar``) and how the
filter evaluates it (``filter_kind`` / ``filter_field`` / ``filter_state``).

Registration happens in three places:

1. **Standard physics properties** — registered when this module is
   imported, by :func:`register_standard_entries` at the bottom of it
   (e.g. ``eu``, ``rd_yax``, ``a_stein``, …).

2. **Quantum-field properties** — registered automatically inside
   :meth:`~iSLAT.Modules.DataTypes.QuantumStateSchema.QuantumStateRegistry.register`
   whenever a molecule schema is added, producing ``qn_upper:FIELD`` /
   ``qn_lower:FIELD`` keys.

3. **External / plugin entries** — any code can call
   :meth:`PlotAxisRegistry.register` at any time.

Consumers (plot classes, GUI dialogs, the line-list filter) call:

* :meth:`PlotAxisRegistry.get_property_options` — the shared, ordered list.
* :meth:`PlotAxisRegistry.get_axis_options` — properties valid as a plot axis.
* :meth:`PlotAxisRegistry.get_color_options` — properties valid for color-by.
* :meth:`PlotAxisRegistry.resolve_array` — extract a numpy array from a
  component data dict (as produced by ``_compute_component``).
* :meth:`PlotAxisRegistry.resolve_scalar` — extract a float from a single
  ``MoleculeLine`` + ``mol_id``.
* :meth:`PlotAxisRegistry.get_axis_label` — LaTeX / formatted label string.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import (
    TYPE_CHECKING,
    Any,
    ClassVar,
    Literal,
)

import numpy as np

import iSLAT.Constants as c

if TYPE_CHECKING:  # pragma: no cover
    from iSLAT.Modules.DataTypes.MoleculeLine import MoleculeLine

__all__ = ["PlotAxisEntry", "PlotAxisRegistry", "register_standard_entries"]


# ═══════════════════════════════════════════════════════════════════
#  PlotAxisEntry
# ═══════════════════════════════════════════════════════════════════

@dataclass
class PlotAxisEntry:
    """Descriptor for a single plot / info-panel property.

    Parameters
    ----------
    key:
        Internal identifier used in ``set_axes``, ``color_by``, etc.
        (e.g. ``"eu"``, ``"tau"``, ``"qn_upper:J"``).
    display_name:
        Plain-text label for GUI dropdowns / log output.
    label:
        LaTeX / formatted label for plot axes and colorbars.
    kind:
        ``"continuous"`` for numeric (colormap-compatible) properties;
        ``"categorical"`` for string or discrete integer labels.  A
        categorical property on a plot axis is drawn as a category axis.
    available_as_axis:
        Whether this property can be used as a plot axis.  Default ``True``.
    available_as_color:
        Whether this property can be used for color-by.  Default ``True``.
    suggest_log:
        Whether a log color / axis scale is recommended (e.g. for intensity,
        opacity, Einstein-A).  Default ``False``.
    resolve_array:
        ``(cdata: dict) -> Optional[np.ndarray]`` — extracts a per-line
        array from a component data dict.  ``None`` means no bulk resolution
        is possible (e.g. ``component`` identity).
    resolve_scalar:
        ``(line: MoleculeLine, mol_id: Optional[str]) -> Optional[float]``
        — extracts a scalar from a single line.  ``None`` means the property
        cannot be resolved from a bare ``MoleculeLine`` (e.g. ``rd_yax``
        requires ``beam_s``).
    group:
        Optional grouping label for GUI sections (e.g. ``"Physics"``,
        ``"Quantum — upper"``, ``"Quantum — lower"``).
    quantum_field:
        For quantum-number entries, the schema field name this entry reads
        (e.g. ``"J"``).  ``None`` for species-independent properties.  Used
        to scope option lists to the molecules actually on a plot.
    filter_kind:
        How the line-list filter evaluates this property: the
        :class:`~iSLAT.Modules.DataProcessing.LineFilterExpression.Condition`
        kind (``"range"`` on the line-list column *filter_field*,
        ``"derived"`` for a model quantity of the population-diagram data,
        ``"velocity_sep"``, ``"quantum_label"``, ``"quantum_field"``,
        ``"vib_band"`` or ``"species"``).  ``None`` keeps the property out of
        the filter.
    filter_field:
        The condition field: a column name, model-quantity key or quantum
        field name.
    filter_state:
        ``"upper"`` or ``"lower"`` for level-label and quantum-field
        properties.
    """

    key: str
    display_name: str
    label: str
    kind: Literal["continuous", "categorical"]
    available_as_axis: bool = True
    available_as_color: bool = True
    suggest_log: bool = False
    resolve_array: Callable[[dict[str, Any]], np.ndarray | None] | None = field(
        default=None, repr=False
    )
    resolve_scalar: Callable[[MoleculeLine, str | None], float | None] | None = field(
        default=None, repr=False
    )
    group: str = ""
    quantum_field: str | None = None
    filter_kind: str | None = None
    filter_field: str = ""
    filter_state: str = "upper"


# ═══════════════════════════════════════════════════════════════════
#  PlotAxisRegistry
# ═══════════════════════════════════════════════════════════════════

#: Legacy / alternative keys accepted wherever a property key is.
_KEY_ALIASES: dict[str, str] = {
    "lam": "wavelength",
    "e_up": "eu",
    "component": "molecule",
}

class PlotAxisRegistry:
    """Global registry of line properties (plot axes, color-by, marker shape, filter).

    All methods are class-methods — no instantiation is required.

    The registry is ordered by insertion time (Python 3.7+ dict ordering),
    which is the order every option list presents.  Later calls to
    :meth:`register` for the same key overwrite the existing entry
    (idempotent for identical registrations).  Every lookup also accepts the
    legacy keys ``"lam"``, ``"e_up"`` and ``"component"``.
    """

    _entries: ClassVar[dict[str, PlotAxisEntry]] = {}

    # ── Registration ─────────────────────────────────────────────────

    @classmethod
    def register(cls, entry: PlotAxisEntry) -> None:
        """Register *entry* in the global registry.

        If *entry.key* already exists the old entry is replaced.
        """
        cls._entries[entry.key] = entry

    # ── Lookup ───────────────────────────────────────────────────────

    @classmethod
    def canonical_key(cls, key: str) -> str:
        """Return the registered key for *key*, resolving legacy aliases."""
        if key in cls._entries:
            return key
        return _KEY_ALIASES.get(key, key)

    @classmethod
    def get(cls, key: str) -> PlotAxisEntry | None:
        """Return the entry for *key* (or its alias), or ``None`` if not registered."""
        return cls._entries.get(cls.canonical_key(key))

    @classmethod
    def get_axis_label(cls, key: str) -> str:
        """Return the LaTeX axis/colorbar label for *key*.

        Falls back to *key* itself when not registered.
        """
        entry = cls.get(key)
        return entry.label if entry is not None else key

    @classmethod
    def get_display_name(cls, key: str) -> str:
        """Return the plain-text display name for *key*.

        Falls back to *key* itself when not registered.
        """
        entry = cls.get(key)
        return entry.display_name if entry is not None else key

    @classmethod
    def get_kind(cls, key: str) -> str:
        """Return ``"continuous"`` or ``"categorical"`` for *key*.

        Falls back to ``"continuous"`` for unknown keys.
        """
        entry = cls.get(key)
        return entry.kind if entry is not None else "continuous"

    @classmethod
    def suggests_log(cls, key: str) -> bool:
        """Return whether a log scale is suggested for *key*."""
        entry = cls.get(key)
        return entry.suggest_log if entry is not None else False

    # ── Resolution ───────────────────────────────────────────────────

    @classmethod
    def resolve_array(
        cls, key: str, cdata: dict[str, Any]
    ) -> np.ndarray | None:
        """Extract a per-line numpy array from a component data dict.

        Calls ``entry.resolve_array(cdata)`` when registered; falls back to
        ``np.asarray(cdata[key], dtype=float)`` for unknown keys.
        Categorical properties return an object array of labels.

        Returns ``None`` when the property is absent or cannot be resolved.
        """
        key = cls.canonical_key(key)
        entry = cls._entries.get(key)
        if entry is not None and entry.resolve_array is not None:
            return entry.resolve_array(cdata)
        # Generic fallback: direct key lookup
        arr = cdata.get(key)
        if arr is None:
            return None
        try:
            return np.asarray(arr, dtype=float)
        except (ValueError, TypeError):
            return None

    @classmethod
    def resolve_scalar(
        cls,
        key: str,
        line: MoleculeLine,
        mol_id: str | None = None,
    ) -> float | None:
        """Extract a float value from a single ``MoleculeLine``.

        Returns ``None`` when no scalar resolver is registered for *key* or
        when the resolver itself returns ``None``.
        """
        entry = cls.get(key)
        if entry is not None and entry.resolve_scalar is not None:
            return entry.resolve_scalar(line, mol_id)
        return None

    # ── Option lists ─────────────────────────────────────────────────

    @classmethod
    def filter_for_species(
        cls,
        entries: Iterable[PlotAxisEntry],
        species: Iterable[str | None] | None,
    ) -> list[PlotAxisEntry]:
        """Keep only the *entries* that apply to the given *species*.

        Species-independent entries always pass.  A quantum-field entry
        passes only when at least one of the species' registered schemas
        declares that field — the same lookup the line-list filter window
        uses (:meth:`QuantumStateRegistry.get_fields`).  ``species=None``
        disables filtering and returns every entry.
        """
        entries = list(entries)
        if species is None:
            return entries
        from iSLAT.Modules.DataTypes.QuantumStateSchema import QuantumStateRegistry
        allowed = QuantumStateRegistry.get_field_names(species)
        return [e for e in entries
                if e.quantum_field is None or e.quantum_field in allowed]

    @staticmethod
    def _schema_field_order(species: Iterable[str | None]) -> list[str]:
        """Quantum field names declared by *species*' schemas, in schema order."""
        from iSLAT.Modules.DataTypes.QuantumStateSchema import QuantumStateRegistry
        order: list[str] = []
        for mid in species:
            for f in QuantumStateRegistry.get_fields(mid):
                if f.name not in order:
                    order.append(f.name)
        return order

    @classmethod
    def get_property_options(
        cls, species: Iterable[str | None] | None = None,
    ) -> list[PlotAxisEntry]:
        """Return the shared, ordered property list.

        The population-diagram X / Y axis, color-by and marker-shape settings
        all offer exactly this list, and the line-list filter offers the
        entries of it that it can evaluate, so every menu shows the same
        properties under the same names in the same order.

        Species-independent properties come first, in registration order,
        followed by the quantum numbers: every upper-state field, then every
        lower-state field.  When *species* is given only the fields those
        molecules' schemas declare are included, in schema order (see
        :meth:`filter_for_species`).
        """
        species = None if species is None else list(species)
        entries = cls.filter_for_species(cls._entries.values(), species)
        plain = [e for e in entries if e.quantum_field is None]
        quantum = [e for e in entries if e.quantum_field is not None]
        if species is not None:
            rank = {name: i for i, name in enumerate(cls._schema_field_order(species))}
            quantum.sort(key=lambda e: rank.get(e.quantum_field, len(rank)))
        # Stable: keeps the field order within each state.
        quantum.sort(key=lambda e: 0 if e.filter_state == "upper" else 1)
        return plain + quantum

    @classmethod
    def get_axis_options(
        cls, species: Iterable[str | None] | None = None,
    ) -> list[PlotAxisEntry]:
        """Return the :meth:`get_property_options` entries usable as a plot axis."""
        return [e for e in cls.get_property_options(species) if e.available_as_axis]

    @classmethod
    def get_color_options(
        cls, species: Iterable[str | None] | None = None,
    ) -> list[PlotAxisEntry]:
        """Return the :meth:`get_property_options` entries usable for color-by."""
        return [e for e in cls.get_property_options(species) if e.available_as_color]

    @classmethod
    def keys(cls) -> list[str]:
        """Return all registered keys in insertion order."""
        return list(cls._entries.keys())

    @classmethod
    def clear(cls) -> None:
        """Remove all registered entries.  Primarily for testing."""
        cls._entries.clear()


# ═══════════════════════════════════════════════════════════════════
#  Standard line properties
# ═══════════════════════════════════════════════════════════════════
def register_standard_entries() -> None:
    """Register the standard line properties (run on import; call again after :meth:`PlotAxisRegistry.clear`)."""
    def _arr(key):
        """Return a resolve_array callback for a direct component-dict key."""
        def _resolve(cdata, _k=key):
            arr = cdata.get(_k)
            if arr is None:
                return None
            try:
                return np.asarray(arr, dtype=float)
            except (ValueError, TypeError):
                return None
        return _resolve

    def _scalar(attr):
        """Return a resolve_scalar callback for a MoleculeLine attribute."""
        def _resolve(line, _mol_id, _a=attr):
            val = getattr(line, _a, None)
            if val is None:
                return None
            try:
                return float(val)
            except (TypeError, ValueError):
                return None
        return _resolve

    def _labels(key):
        """Return a resolve_array callback for a categorical component-dict key."""
        def _resolve(cdata, _k=key):
            arr = cdata.get(_k)
            if arr is None:
                return None
            return np.asarray(arr, dtype=object)
        return _resolve

    def _freq_array(cdata):
        """Line-list frequencies (Hz), or c/λ when the data carries none."""
        arr = cdata.get("freq")
        if arr is not None:
            return np.asarray(arr, dtype=float)
        wav = cdata.get("wavelength")
        if wav is None:
            return None
        with np.errstate(divide="ignore", invalid="ignore"):
            return c.SPEED_OF_LIGHT_MICRONS / np.asarray(wav, dtype=float)

    def _freq_scalar(line, _mol_id):
        val = getattr(line, "freq", None)
        if val:
            return float(val)
        lam = getattr(line, "lam", None)
        return c.SPEED_OF_LIGHT_MICRONS / float(lam) if lam else None

    def _velocity_sep_array(cdata):
        """Nearest-neighbour separation (km/s), as the line-list filter computes it."""
        arr = cdata.get("velocity_sep_kms")
        if arr is None:
            wav = cdata.get("wavelength")
            if wav is None:
                return None
            from iSLAT.Modules.DataProcessing.LineFilterExpression import (
                nearest_neighbour_separation_kms,
            )
            arr = nearest_neighbour_separation_kms(wav)
        arr = np.asarray(arr, dtype=float)
        # A lone line is infinitely isolated: no finite position on an axis.
        return np.where(np.isinf(arr), np.nan, arr)

    # Levels are read with the plotted molecule's own quantum schema, the
    # same key the quantum-field properties and the line-list filter use.
    def _vib_band_array(cdata):
        up, low = cdata.get("lev_up"), cdata.get("lev_low")
        if up is None or low is None:
            return None
        from iSLAT.Modules.DataProcessing.LineFilterExpression import vib_band_labels
        return vib_band_labels(up, low, cdata.get("molecule_id"))

    def _vib_band_scalar(line, mol_id):
        from iSLAT.Modules.DataProcessing.LineFilterExpression import vib_band_label
        species = mol_id or getattr(line, "molecule_id", None)
        return vib_band_label(getattr(line, "lev_up", ""),
                              getattr(line, "lev_low", ""), species) or None

    def _molecule_array(cdata):
        wav = cdata.get("wavelength")
        n = 0 if wav is None else len(wav)
        return np.full(n, cdata.get("name") or "unknown", dtype=object)

    # The shared property list, in the order every menu shows it.  Each entry
    # also says how the line-list filter evaluates it (filter_kind / field).
    entries = [
        # ---- Line-list columns ------------------------------------------
        PlotAxisEntry(
            key="wavelength",
            display_name="Wavelength (\u00b5m)",
            label=r"$\lambda$ ($\mu$m)",
            kind="continuous",
            resolve_array=_arr("wavelength"),
            resolve_scalar=_scalar("lam"),
            group="Line",
            filter_kind="range",
            filter_field="lam",
        ),
        PlotAxisEntry(
            key="eu",
            display_name="E_up (K)",
            label=r"$E_{u}$ (K)",
            kind="continuous",
            resolve_array=_arr("eu"),
            resolve_scalar=_scalar("e_up"),
            group="Line",
            filter_kind="range",
            filter_field="e_up",
        ),
        PlotAxisEntry(
            key="e_low",
            display_name="E_low (K)",
            label=r"$E_{low}$ (K)",
            kind="continuous",
            resolve_array=_arr("e_low"),
            resolve_scalar=_scalar("e_low"),
            group="Line",
            filter_kind="range",
            filter_field="e_low",
        ),
        PlotAxisEntry(
            key="a_stein",
            display_name="Einstein A (s\u207b\u00b9)",
            label=r"$A_{u}$ (s$^{-1}$)",
            kind="continuous",
            suggest_log=True,
            resolve_array=_arr("a_stein"),
            resolve_scalar=_scalar("a_stein"),
            group="Line",
            filter_kind="range",
            filter_field="a_stein",
        ),
        PlotAxisEntry(
            key="g_up",
            display_name="g_up",
            label=r"$g_{u}$",
            kind="continuous",
            resolve_array=_arr("g_up"),
            resolve_scalar=_scalar("g_up"),
            group="Line",
            filter_kind="range",
            filter_field="g_up",
        ),
        PlotAxisEntry(
            key="g_low",
            display_name="g_low",
            label=r"$g_{low}$",
            kind="continuous",
            resolve_array=_arr("g_low"),
            resolve_scalar=_scalar("g_low"),
            group="Line",
            filter_kind="range",
            filter_field="g_low",
        ),
        PlotAxisEntry(
            key="freq",
            display_name="Frequency (Hz)",
            label=r"$\nu$ (Hz)",
            kind="continuous",
            resolve_array=_freq_array,
            resolve_scalar=_freq_scalar,
            group="Line",
            filter_kind="range",
            filter_field="freq",
        ),
        # ---- Model quantities (follow the molecule's parameters) --------
        PlotAxisEntry(
            key="rd_yax",
            display_name="Pop. diagram Y [ln(4\u03c0F/h\u03bdAg)]",
            label=r"ln(4$\pi$F/(h$\nu$$A_{u}$$g_{u}$))",
            kind="continuous",
            resolve_array=_arr("rd_yax"),
            resolve_scalar=None,  # requires beam_s — not derivable from bare MoleculeLine
            group="Model",
            filter_kind="derived",
            filter_field="rd_yax",
        ),
        PlotAxisEntry(
            key="intens",
            display_name="Line intensity",
            label="Intensity",
            kind="continuous",
            suggest_log=True,
            resolve_array=_arr("intens"),
            resolve_scalar=None,
            group="Model",
            filter_kind="derived",
            filter_field="intens",
        ),
        PlotAxisEntry(
            key="tau",
            display_name="Optical depth (\u03c4)",
            label=r"Opacity ($\tau$)",
            kind="continuous",
            suggest_log=True,
            resolve_array=_arr("tau"),
            resolve_scalar=None,
            group="Model",
            filter_kind="derived",
            filter_field="tau",
        ),
        PlotAxisEntry(
            key="fwhm_instrumental_kms",
            display_name="Instrumental FWHM (km/s)",
            label="Instrumental FWHM (km/s)",
            kind="continuous",
            resolve_array=_arr("fwhm_instrumental_kms"),
            resolve_scalar=None,
            group="Model",
            filter_kind="derived",
            filter_field="fwhm_instrumental_kms",
        ),
        PlotAxisEntry(
            key="fwhm_convolved_kms",
            display_name="Convolved FWHM (km/s)",
            label="Convolved FWHM (km/s)",
            kind="continuous",
            resolve_array=_arr("fwhm_convolved_kms"),
            resolve_scalar=None,
            group="Model",
            filter_kind="derived",
            filter_field="fwhm_convolved_kms",
        ),
        # ---- Derived from the line list ---------------------------------
        PlotAxisEntry(
            key="velocity_sep",
            display_name="Velocity sep. (km/s)",
            label=r"$\Delta v$ to nearest line (km/s)",
            kind="continuous",
            suggest_log=True,
            resolve_array=_velocity_sep_array,
            resolve_scalar=None,  # needs the neighbouring lines
            group="Line",
            filter_kind="velocity_sep",
        ),
        # ---- Labels (categorical) ---------------------------------------
        PlotAxisEntry(
            key="lev_up",
            display_name="Upper level (lev_up)",
            label="Upper level",
            kind="categorical",
            resolve_array=_labels("lev_up"),
            resolve_scalar=lambda line, _mol_id: getattr(line, "lev_up", None),
            group="Labels",
            filter_kind="quantum_label",
            filter_state="upper",
        ),
        PlotAxisEntry(
            key="lev_low",
            display_name="Lower level (lev_low)",
            label="Lower level",
            kind="categorical",
            resolve_array=_labels("lev_low"),
            resolve_scalar=lambda line, _mol_id: getattr(line, "lev_low", None),
            group="Labels",
            filter_kind="quantum_label",
            filter_state="lower",
        ),
        PlotAxisEntry(
            key="vib_band",
            display_name="Vib. band",
            label="Vibrational band",
            kind="categorical",
            resolve_array=_vib_band_array,
            resolve_scalar=_vib_band_scalar,
            group="Labels",
            filter_kind="vib_band",
        ),
        PlotAxisEntry(
            key="molecule",
            display_name="Molecule (species)",
            label="Molecule",
            kind="categorical",
            resolve_array=_molecule_array,
            resolve_scalar=None,
            group="Labels",
            filter_kind="species",
        ),
    ]
    for entry in entries:
        PlotAxisRegistry.register(entry)


register_standard_entries()
