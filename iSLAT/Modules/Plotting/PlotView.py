"""
PlotView - abstract interface for switchable plot views in the iSLAT GUI.
The iSLATPlot controller owns one *active_view* at a time.

Every user-facing action (toggle molecule, toggle summed spectrum, toggle legend, …) is forwarded to the active view's implementation, eliminating scattered ``if is_full_spectrum`` checks throughout the codebase.
"""
from __future__ import annotations

import copy
from abc import ABC, abstractmethod
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Sequence, Tuple

from ..GUI.KeyBindings import with_shortcut
from .ArtistTags import OBSERVED_TAG, SUMMED_TAG, iter_molecule_lines, iter_tagged, set_tagged_visible
from .FigureClipboard import ClipboardError, copy_figure_to_clipboard
from .FigureExport import isolated_axes, save_figure_file
from .PlotDebug import debug_config

if TYPE_CHECKING:
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
    from matplotlib.figure import Figure

    from iSLAT.Modules.DataTypes.Molecule import Molecule
    from iSLAT.Modules.DataTypes.MoleculeDict import MoleculeDict

# ----------------------------------------------------------------------
# Messages to the user and the save dialog
# ----------------------------------------------------------------------
def notify_user(islat: Any, message: str, **kwargs: Any) -> bool:
    """Show *message* in the main window's data field (``islat.GUI.data_field``).

    *kwargs* go to ``DataField.insert_text`` (e.g. ``clear_after=False``).
    Returns ``False`` when there is no data field (scripts, tests) or
    writing to it failed.
    """
    data_field = getattr(getattr(islat, "GUI", None), "data_field", None)
    if data_field is None:
        return False
    try:
        data_field.insert_text(message, **kwargs)
    except Exception as exc:
        debug_config.warning("plot_view", f"Could not write to the data field: {exc}")
        return False
    return True

@dataclass(frozen=True)
class FigurePanel:
    """One panel of a view's figure that can be saved on its own (see :meth:`PlotView.panel_at`).

    Attributes
    ----------
    label : str
        Names the panel in the right-click menu (``"Save <label>…"``).
    file_suffix : str
        Added to the view's :attr:`~PlotView.SAVE_FILE_SUFFIX` in the
        suggested file name.
    axes : tuple of Axes
        The panel's axes in the view's figure.  The default
        :meth:`PlotView._build_panel_export_figure` saves the figure with
        only these shown.
    key : Any
        What else the view needs to rebuild the panel (e.g. its wavelength range).
    """

    label: str
    file_suffix: str
    axes: Tuple[Any, ...] = ()
    key: Any = None

def default_save_name(islat: Any, suffix: str, file_format: str) -> str:
    """``"<loaded spectrum>_<suffix>.<format>"``, or ``"<suffix>.<format>"`` when no spectrum file is known."""
    try:
        stem = Path(islat.loaded_spectrum_file).stem
    except Exception:
        stem = ""
    name = f"{stem}_{suffix}" if stem else suffix
    return f"{name}.{file_format}"

def _file_type_label(file_format: str) -> str:
    """The save dialog's name for *file_format*: ``"PNG files"`` for ``"png"``."""
    return f"{file_format.upper()} files"

def _selected_type_variable(label: str) -> Any:
    """A Tk variable holding the dialog's selected file type, starting at *label*.

    ``None`` when no Tk root exists yet; creating the variable would
    otherwise open an empty root window.
    """
    import tkinter as tk
    root = getattr(tk, "_default_root", None)
    if root is None:
        return None
    try:
        return tk.StringVar(master=root, value=label)
    except Exception:
        return None

def with_format_extension(path: str, file_format: str) -> str:
    """*path* as is when it ends in an extension matplotlib can write, else with ``.<file_format>`` added."""
    from matplotlib.backend_bases import FigureCanvasBase
    ext = Path(path).suffix.lstrip(".").lower()
    if ext and ext in FigureCanvasBase.get_supported_filetypes():
        return path
    return f"{path}.{file_format}"

def ask_save_path(
    title: str,
    file_format: str,
    *,
    initialfile: Optional[str] = None,
    initialdir: Optional[str] = None,
    any_file_type: bool = False,
    formats: Sequence[str] = (),
) -> str:
    """Ask for the file to save to with Tk's save dialog; an empty string when cancelled.

    The dialog offers *file_format*, then the other *formats* (and "All
    files" with *any_file_type*), suggests *initialfile* and opens in
    *initialdir* when they are given.

    With more than one format the "Save as type" choice decides the format:
    the suggested name has no extension, and a name the user leaves without
    one gets the extension of the type selected in the dialog.  A name typed
    with an extension matplotlib can write keeps it.
    """
    from tkinter import filedialog

    offered = [file_format] + [f for f in formats if f != file_format]
    filetypes = [(_file_type_label(f), f"*.{f}") for f in offered]
    if any_file_type:
        filetypes.append(("All files", "*.*"))
    options: Dict[str, Any] = {"title": title, "filetypes": filetypes}
    selected = None
    if len(offered) == 1:
        options["defaultextension"] = f".{file_format}"
    else:
        # No default extension: Tk on Windows would add it whatever type is selected.
        selected = _selected_type_variable(filetypes[0][0])
        if selected is not None:
            options["typevariable"] = selected
        if initialfile and Path(initialfile).suffix.lstrip(".").lower() in offered:
            initialfile = Path(initialfile).stem
    if initialfile:
        options["initialfile"] = initialfile
    if initialdir:
        options["initialdir"] = initialdir
    path = filedialog.asksaveasfilename(**options)
    if not path or len(offered) == 1:
        return path
    chosen = file_format
    if selected is not None:
        labels = {label: f for f, (label, _pattern) in zip(offered, filetypes)}
        try:
            chosen = labels.get(selected.get(), file_format)
        except Exception:
            pass
    return with_format_extension(str(path), chosen)

# ----------------------------------------------------------------------
# User wavelength markers (Shift+M)
# ----------------------------------------------------------------------
WAVELENGTH_MARKER_TAG = "_islat_wavelength_marker"
DEFAULT_WAVELENGTH_MARKER_COLOR = "magenta"
#: Label placement relative to the marker: just left of it, centered on it, or just right of it.
WAVELENGTH_MARKER_LABEL_SIDES = ("left", "center", "right")
DEFAULT_WAVELENGTH_MARKER_LABEL_SIDE = "center"
#: Matplotlib line-style names accepted for marker lines (single marks and range edges).
WAVELENGTH_MARKER_LINESTYLES = ("solid", "dashed", "dotted", "dashdot")
DEFAULT_WAVELENGTH_MARKER_LINESTYLE = "dashed"
#: Marker opacity (0 = invisible, 1 = fully opaque).  It scales the base alphas
#: below, so the default of 1.0 reproduces the original look; labels stay opaque.
DEFAULT_WAVELENGTH_MARKER_OPACITY = 1.0
_SINGLE_LINE_ALPHA = 1.0
_RANGE_EDGE_ALPHA = 0.8
_RANGE_FILL_ALPHA = 0.2
_LINESTYLE_ALIASES = {"-": "solid", "--": "dashed", ":": "dotted", "-.": "dashdot", "dash-dot": "dashdot"}
#: Gap (points) between a side-placed label and its marker.
_LABEL_OFFSET_PTS = 3.0

def make_wavelength_marker(
    start: float,
    end: Optional[float] = None,
    label: str = "",
    color: Optional[str] = None,
    label_side: Optional[str] = None,
    linestyle: Optional[str] = None,
    label_color: Optional[str] = None,
    opacity: Optional[float] = None,
) -> Dict[str, Any]:
    """Return a validated marker dict.

    Keys: ``start``, ``end``, ``label``, ``color`` (line / band),
    ``label_color`` (defaults to ``color``), ``label_side`` (one of
    :data:`WAVELENGTH_MARKER_LABEL_SIDES`) and ``linestyle`` (one of
    :data:`WAVELENGTH_MARKER_LINESTYLES`; ``"-"``, ``"--"``, ``":"`` and
    ``"-."`` are accepted too) and ``opacity`` (0-1, default
    :data:`DEFAULT_WAVELENGTH_MARKER_OPACITY`).  A single wavelength has ``start == end``;
    reversed ranges are swapped.

    Raises
    ------
    ValueError
        If a bound is not a finite number, the opacity is outside 0-1, or a
        color, the label side or the line style is not recognised.
    """
    import numpy as np
    from matplotlib.colors import is_color_like

    start = float(start)
    end = start if end is None else float(end)
    if not (np.isfinite(start) and np.isfinite(end)):
        raise ValueError("Wavelengths must be finite numbers.")
    if end < start:
        start, end = end, start
    color = (color or "").strip() or DEFAULT_WAVELENGTH_MARKER_COLOR
    if not is_color_like(color):
        raise ValueError(f"'{color}' is not a valid color.")
    label_color = (label_color or "").strip() or color
    if not is_color_like(label_color):
        raise ValueError(f"'{label_color}' is not a valid label color.")
    label_side = (label_side or "").strip().lower() or DEFAULT_WAVELENGTH_MARKER_LABEL_SIDE
    if label_side not in WAVELENGTH_MARKER_LABEL_SIDES:
        raise ValueError(f"Label position must be one of: {', '.join(WAVELENGTH_MARKER_LABEL_SIDES)}.")
    linestyle = (linestyle or "").strip().lower() or DEFAULT_WAVELENGTH_MARKER_LINESTYLE
    linestyle = _LINESTYLE_ALIASES.get(linestyle, linestyle)
    if linestyle not in WAVELENGTH_MARKER_LINESTYLES:
        raise ValueError(f"Line style must be one of: {', '.join(WAVELENGTH_MARKER_LINESTYLES)}.")
    opacity = DEFAULT_WAVELENGTH_MARKER_OPACITY if opacity is None else float(opacity)
    if not (np.isfinite(opacity) and 0.0 <= opacity <= 1.0):
        raise ValueError("Opacity must be between 0 and 1.")
    return {
        "start": start, "end": end, "label": str(label or "").strip(), "color": color,
        "label_color": label_color, "label_side": label_side, "linestyle": linestyle,
        "opacity": opacity,
    }

def clear_wavelength_markers(ax: Any) -> None:
    """Remove every wavelength-marker artist from *ax*."""
    for artist in list(ax.get_children()):
        if hasattr(artist, WAVELENGTH_MARKER_TAG):
            artist.remove()

def draw_wavelength_markers(ax: Any, markers: Any) -> None:
    """Draw *markers* on *ax* as vertical lines (single) or shaded bands (ranges).

    Ranges get a translucent fill plus edge lines in the marker's line
    style.  Artists are collections in x-data / y-axes coordinates added
    with ``autolim=False``, so they span the full height and never change
    the axes' limits (``relim`` ignores collections).
    """
    from matplotlib.collections import LineCollection, PolyCollection

    trans = ax.get_xaxis_transform()
    for marker in markers or ():
        try:
            start, end = float(marker["start"]), float(marker["end"])
        except (KeyError, TypeError, ValueError):
            continue
        color = marker.get("color") or DEFAULT_WAVELENGTH_MARKER_COLOR
        linestyle = marker.get("linestyle") or DEFAULT_WAVELENGTH_MARKER_LINESTYLE
        linestyle = _LINESTYLE_ALIASES.get(linestyle, linestyle)
        if linestyle not in WAVELENGTH_MARKER_LINESTYLES:
            linestyle = DEFAULT_WAVELENGTH_MARKER_LINESTYLE
        try:
            opacity = min(max(float(marker.get("opacity", DEFAULT_WAVELENGTH_MARKER_OPACITY)), 0.0), 1.0)
        except (TypeError, ValueError):
            opacity = DEFAULT_WAVELENGTH_MARKER_OPACITY
        if opacity != opacity:  # NaN
            opacity = DEFAULT_WAVELENGTH_MARKER_OPACITY

        artists = []
        if end > start:
            artists.append(PolyCollection(
                [[(start, 0.0), (end, 0.0), (end, 1.0), (start, 1.0)]], transform=trans,
                facecolors=color, edgecolors="none", alpha=_RANGE_FILL_ALPHA * opacity, zorder=0.5,
            ))
            artists.append(LineCollection(
                [[(start, 0.0), (start, 1.0)], [(end, 0.0), (end, 1.0)]], transform=trans,
                colors=color, linestyles=linestyle, linewidths=1.0,
                alpha=_RANGE_EDGE_ALPHA * opacity, zorder=2.5,
            ))
        else:
            artists.append(LineCollection(
                [[(start, 0.0), (start, 1.0)]], transform=trans,
                colors=color, linestyles=linestyle, linewidths=1.2,
                alpha=_SINGLE_LINE_ALPHA * opacity, zorder=2.5,
            ))
        for artist in artists:
            setattr(artist, WAVELENGTH_MARKER_TAG, True)
            ax.add_collection(artist, autolim=False)

        label = marker.get("label")
        if label:
            side = marker.get("label_side") or DEFAULT_WAVELENGTH_MARKER_LABEL_SIDE
            if side == "left":
                x, ha, dx = start, "right", -_LABEL_OFFSET_PTS
            elif side == "right":
                x, ha, dx = end, "left", _LABEL_OFFSET_PTS
            else:
                x, ha, dx = (start + end) / 2.0, "center", 0.0
            text = ax.annotate(
                label, xy=(x, 0.98), xycoords=trans,
                xytext=(dx, 0.0), textcoords="offset points",
                ha=ha, va="top", fontsize=8, color=marker.get("label_color") or color,
                clip_on=True, zorder=3,
            )
            setattr(text, WAVELENGTH_MARKER_TAG, True)

class WavelengthMarkerStoreMixin:
    """Wavelength-marker API for an object holding them in ``self.toggle_state``.

    The host provides ``toggle_state`` (a dict) and
    ``refresh_wavelength_markers()`` (redraw wherever the markers are shown).
    Used by the main plot controller and the Display Full Spectrum window, and
    by the Mark Wavelengths dialog as its *marker store*.
    """
    @property
    def wavelength_markers(self) -> list:
        """The user's wavelength markers (``{"start", "end", "label", "color"}`` dicts)."""
        return self.toggle_state.setdefault("wavelength_markers", [])

    def add_wavelength_marker(
        self,
        start: float,
        end: Optional[float] = None,
        label: str = "",
        color: Optional[str] = None,
        label_side: Optional[str] = None,
        linestyle: Optional[str] = None,
        label_color: Optional[str] = None,
        opacity: Optional[float] = None,
    ) -> dict:
        """Mark a wavelength (*end* omitted / equal) or a range on every wavelength plot.

        *label_side* is ``"left"``, ``"center"`` or ``"right"`` of the marker;
        *linestyle* is ``"solid"``, ``"dashed"``, ``"dotted"`` or ``"dashdot"``;
        *label_color* defaults to *color*; *opacity* (0-1) scales the line / band alpha.
        Raises ``ValueError`` for non-finite bounds or an invalid option.
        """
        marker = make_wavelength_marker(
            start, end, label, color, label_side, linestyle, label_color, opacity
        )
        self.wavelength_markers.append(marker)
        self.refresh_wavelength_markers()
        return marker

    def remove_wavelength_marker(self, index: int) -> None:
        """Remove the marker at *index* (ignored when out of range)."""
        markers = self.wavelength_markers
        if 0 <= index < len(markers):
            del markers[index]
            self.refresh_wavelength_markers()

    def clear_wavelength_markers(self) -> None:
        """Remove every wavelength marker."""
        self.toggle_state["wavelength_markers"] = []
        self.refresh_wavelength_markers()

    def refresh_wavelength_markers(self) -> None:  # pragma: no cover - hosts override
        """Redraw the markers wherever they are shown."""

def fit_y_limits_to_data(ax: Any, wave: Any, flux: Any) -> Optional[Tuple[float, float]]:
    """Return ``(ymin, ymax)`` fitting *flux* inside *ax*'s current x-range.

    This is the historical main-plot auto-scale rule: the minimum and
    maximum observed flux in view, with one-eighth of the peak as headroom.
    When nothing falls in range the whole array's peak is used with a zero
    floor.  Returns ``None`` when there is no usable flux.
    """
    import numpy as np
    if wave is None or flux is None or len(flux) == 0:
        return None
    wave = np.asarray(wave)
    flux = np.asarray(flux)
    wmin, wmax = ax.get_xlim()
    in_range = flux[(wave >= wmin) & (wave <= wmax)]
    if in_range.size == 0:
        top = np.nanmax(flux)
        bottom = 0.0
    else:
        top = np.nanmax(in_range)
        bottom = np.nanmin(in_range)
    if not np.isfinite(top) or not np.isfinite(bottom):
        return None
    return (float(bottom), float(top + top / 8))

def fit_y_limits_to_model(ax: Any) -> Optional[Tuple[float, float]]:
    """Return ``(ymin, ymax)`` fitting the *drawn model* inside *ax*'s x-range.

    Looks at the visible molecule lines (tagged ``_molecule_name``) and the
    summed-model fill (tagged ``_islat_summed``) already on the axes, so it
    reflects exactly what is plotted.  Headroom is one-eighth of the peak,
    as for the data rule.  Returns ``None`` when no model is drawn in range.
    """
    import numpy as np
    wmin, wmax = ax.get_xlim()
    top = -np.inf
    bottom = np.inf
    for line in iter_molecule_lines(ax):
        if not line.get_visible():
            continue
        x, y = line.get_data()
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        sel = (x >= wmin) & (x <= wmax) & np.isfinite(y)
        if np.any(sel):
            top = max(top, float(y[sel].max()))
            bottom = min(bottom, float(y[sel].min()))
    for coll in iter_tagged(ax, SUMMED_TAG, lines=False):
        if not coll.get_visible():
            continue
        for path in coll.get_paths():
            v = np.asarray(path.vertices, dtype=float)
            if v.size == 0:
                continue
            sel = (v[:, 0] >= wmin) & (v[:, 0] <= wmax) & np.isfinite(v[:, 1])
            if np.any(sel):
                top = max(top, float(v[sel, 1].max()))
                bottom = min(bottom, float(v[sel, 1].min()))
    if not np.isfinite(top) or not np.isfinite(bottom) or top <= bottom:
        return None
    return (bottom, top + top / 8)


# ----------------------------------------------------------------------
# Y axis synced to the observed data's min / max
# ----------------------------------------------------------------------
#: Scopes for ``toggle_state["y_data_sync"]``: the whole spectrum, the
#: active view's visible wavelength range (one range shared by all of its
#: panels), or each panel's own wavelength range.
Y_DATA_SYNC_SCOPES: Tuple[str, ...] = ("global", "view", "panel")


def normalize_y_data_sync(value: Any) -> Optional[str]:
    """Return *value* as a Y data-sync scope, or ``None`` when syncing is off.

    Accepts the scopes in :data:`Y_DATA_SYNC_SCOPES` in any case; anything
    else (``None``, ``"off"``, ...) means off.
    """
    if value is None:
        return None
    scope = str(value).strip().lower()
    return scope if scope in Y_DATA_SYNC_SCOPES else None


def data_y_range(
    wave: Any,
    flux: Any,
    x_ranges: Optional[Any] = None,
) -> Optional[Tuple[float, float]]:
    """Return the exact ``(min, max)`` of the finite *flux* values.

    With *x_ranges* (a sequence of ``(start, end)`` wavelength pairs) only
    the points whose wavelength lies in at least one range count.  Unlike
    the auto-scale rules no headroom is added; a flat selection is widened
    slightly, since an axis cannot show a zero-height range.  Returns
    ``None`` when no finite flux is selected.
    """
    import numpy as np
    from matplotlib.transforms import nonsingular
    if flux is None:
        return None
    flux = np.asarray(flux, dtype=float).ravel()
    keep = np.isfinite(flux)
    if x_ranges is not None:
        if wave is None:
            return None
        wave = np.asarray(wave, dtype=float).ravel()
        if wave.shape != flux.shape:
            return None
        in_range = np.zeros(flux.shape, dtype=bool)
        for start, end in x_ranges:
            lo, hi = sorted((float(start), float(end)))
            in_range |= (wave >= lo) & (wave <= hi)
        keep &= in_range
    if not np.any(keep):
        return None
    lo, hi = nonsingular(float(flux[keep].min()), float(flux[keep].max()), expander=0.05)
    return (float(lo), float(hi))


def data_synced_y_limits(
    axes: Any,
    wave: Any,
    flux: Any,
    scope: Any,
) -> List[Optional[Tuple[float, float]]]:
    """Return Y limits that sync each of *axes* to the observed data's min / max.

    * ``"global"``: every axes gets the min / max of all the data.
    * ``"view"``: every axes gets the min / max of the data inside any of
      the axes' x-ranges (one shared range for the whole view).
    * ``"panel"``: each axes gets the min / max inside its own x-range.

    One entry per axes, ``None`` where there is no data (or the scope is off).
    """
    axes = list(axes)
    scope = normalize_y_data_sync(scope)
    if not axes or scope is None:
        return [None] * len(axes)
    if scope == "panel":
        return [data_y_range(wave, flux, [ax.get_xlim()]) for ax in axes]
    x_ranges = None if scope == "global" else [ax.get_xlim() for ax in axes]
    return [data_y_range(wave, flux, x_ranges)] * len(axes)


class PlotView(ABC):
    """
    Abstract base for a swappable plot view inside the main iSLAT window.

    Each view owns a matplotlib *Figure* and a Tk *FigureCanvasTkAgg*.
    The controller (:class:`iSLATPlot`) calls these methods without knowing which concrete view is active.

    Subclasses must implement the lifecycle (:meth:`activate`,
    :meth:`deactivate`), rendering (:meth:`update_model_plot`), molecule
    callbacks, theme and canvas methods.  Selection and overlay-toggle
    methods default to no-ops, so views without those features need not
    override them.
    """

    #: The Tk canvas showing this view (``None`` until built).  Views that
    #: own their canvas assign it; :class:`ThreePanelView` overrides it with a
    #: property returning the controller's canvas.
    _canvas: Optional["FigureCanvasTkAgg"] = None

    #: What the view's last frame was drawn from when it was hidden
    #: (see :meth:`_remember_shown_frame`), or ``None``.
    _shown_inputs: Optional[Tuple[Any, Tuple[Any, ...]]] = None

    #: ``toggle_state`` keys this view's picture does not depend on (a change
    #: to them while it is hidden does not force a redraw).
    _DISPLAY_IGNORED_STATE: frozenset = frozenset()

    def __init__(self, plot_manager: Any) -> None:
        """
        Parameters
        ----------
        plot_manager : iSLATPlot
            The controller that owns this view (or a stand-in providing
            ``islat``, ``theme``, ``toggle_state`` and ``control_bus``).
        """
        self._pm = plot_manager
        self._parent_frame: Any = None  # Tk frame the canvas is packed into
        self._initialised: bool = False  # True once the content has been built
        self._needs_refresh: bool = True  # Data changed since the last render

    @property
    def _islat(self) -> Any:
        """The top-level iSLAT object, read from the controller."""
        return self._pm.islat

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------
    @abstractmethod
    def activate(self, parent_frame: Any) -> None:
        """
        Make this view the visible one.

        Pack / display the view's canvas inside *parent_frame* and ensure the rendered content is up-to-date.
        """
        ...

    @abstractmethod
    def deactivate(self) -> None:
        """
        Hide this view (pack_forget the canvas).

        The view should **not** destroy its resources - it may be reactivated later.
        """
        ...

    # ------------------------------------------------------------------
    # Re-activation without a redraw
    # ------------------------------------------------------------------
    def _display_inputs(self) -> Tuple[Tuple[Any, ...], Tuple[Any, ...]]:
        """``(values, objects)`` this view's picture is drawn from, besides its own figure.

        *values* (compared with ``==``): the controller's toggle state
        (minus :attr:`_DISPLAY_IGNORED_STATE`) and theme, the molecules'
        visibility and colors, the active and comparison molecules.
        *objects* (compared by identity): the fit result, the data arrays and
        the molecule dict.  Subclasses add what else they draw from.
        """
        pm, islat = self._pm, self._islat
        state = {k: v for k, v in dict(getattr(pm, "toggle_state", {}) or {}).items()
                 if k not in self._DISPLAY_IGNORED_STATE}
        mols = getattr(islat, "molecules_dict", None)
        molecules = tuple(
            (name, bool(getattr(mol, "is_visible", False)), str(getattr(mol, "color", None)))
            for name, mol in (mols.items() if hasattr(mols, "items") else ())
        )
        comparison = tuple(getattr(m, "name", None) for m in (getattr(islat, "comparison_molecules", None) or ()))
        values = (
            copy.deepcopy(state),
            copy.deepcopy(dict(getattr(pm, "theme", {}) or {})),
            molecules,
            getattr(getattr(islat, "active_molecule", None), "name", None),
            comparison,
        )
        objects = (
            getattr(pm, "fit_result", None),
            getattr(islat, "wave_data", None),
            getattr(islat, "flux_data", None),
            getattr(islat, "err_data", None),
            mols,
        )
        return values, objects

    def _remember_shown_frame(self) -> None:
        """Remember what the view's last frame was drawn from (call when hiding the view)."""
        try:
            self._shown_inputs = self._display_inputs()
        except Exception:
            self._shown_inputs = None

    def _shown_frame_is_current(self) -> bool:
        """Whether the canvas still shows what re-activating the view would draw.

        True when nothing it is drawn from changed while it was hidden: it is
        not marked for a refresh, its figure was not modified since its last
        draw (``Figure.stale``) and :meth:`_display_inputs` are what
        :meth:`_remember_shown_frame` saw.  The canvas then still holds that
        frame, so activation can skip re-syncing and re-rendering and only
        re-pack the canvas and :meth:`_repaint_shown_frame` (a new size
        redraws through the resize).  Each remembered state is used once.
        """
        shown, self._shown_inputs = self._shown_inputs, None
        if shown is None or self._needs_refresh:
            return False
        try:
            canvas, fig = self.get_canvas(), self.get_figure()
        except Exception:
            return False
        if canvas is None or fig is None or getattr(canvas, "figure", None) is not fig or fig.stale:
            return False
        try:
            values, objects = self._display_inputs()
            return (bool(values == shown[0]) and len(objects) == len(shown[1])
                    and all(a is b for a, b in zip(objects, shown[1])))
        except Exception:
            return False

    def _repaint_shown_frame(self) -> None:
        """Have the re-packed canvas show the frame it holds; call after packing it.

        Without this, Tk on macOS leaves the canvas blank until the mouse
        moves (see :meth:`HoldableFigureCanvasTkAgg.repaint_idle`).  Canvases
        without ``repaint_idle`` (e.g. Agg canvases in tests) are left alone.
        """
        try:
            repaint = getattr(self.get_canvas(), "repaint_idle", None)
        except Exception:
            return
        if callable(repaint):
            repaint()

    # ------------------------------------------------------------------
    # Core rendering
    # ------------------------------------------------------------------
    @abstractmethod
    def update_model_plot(
        self,
        wave_data: Any,
        flux_data: Any,
        molecules_dict: "MoleculeDict",
        error_data: Optional[Any] = None,
        **kwargs: Any,
    ) -> None:
        """
        Full re-render of the model spectrum (observed + molecules + sum).

        Called when a new spectrum is loaded, molecule parameters change globally, or the user switches into this view.
        """
        ...

    @abstractmethod
    def on_molecule_visibility_changed(
        self,
        molecule_name: str,
        is_visible: bool,
        molecules_dict: "MoleculeDict",
        wave_data: Any,
        active_molecule: Optional["Molecule"] = None,
        current_selection: Optional[Tuple[float, float]] = None,
        force_rerender: bool = False,
    ) -> None:
        """
        Lightweight update after a single molecule's visibility is toggled.

        Implementations should **not** reload data from disk - only update the artists that changed.

        Parameters
        ----------
        force_rerender : bool
            When *True* the molecule's artists must be re-rendered from current parameters (e.g. because parameters changed while the molecule was hidden).
            Implementations should remove the stale artists and create fresh ones instead of just toggling visibility.
        """
        ...

    # ------------------------------------------------------------------
    # Selection & line-inspection (no-op defaults)
    # ------------------------------------------------------------------
    def on_selection(self, xmin: float, xmax: float) -> None:
        """Handle a wavelength-range selection (span selector drag).

        The view should render the line inspection panel, populate the population diagram scatter points, and highlight the strongest line.
        The default is a no-op for views that do not support interactive selection (e.g. :class:`FullSpectrumView`).
        """

    def clear_selection(self) -> None:
        """Clear the current line-inspection selection and reset panels.  Default: no-op."""

    def clear_active_lines(self) -> None:
        """Remove all active-line artists (vlines, text, scatter) from the view.  Default: no-op."""

    # ------------------------------------------------------------------
    # Molecule lifecycle callbacks
    # ------------------------------------------------------------------
    @abstractmethod
    def on_active_molecule_changed(
        self,
        new_molecule: Optional["Molecule"] = None,
        current_selection: Optional[Tuple[float, float]] = None,
    ) -> None:
        """The user selected a different active molecule.

        If a selection is active the view should re-run the line inspection / population diagram for the new molecule.
        Otherwise only the population-diagram title and base diagram need updating.
        """
        ...

    @abstractmethod
    def on_molecule_parameter_changed(
        self,
        molecule_name: str,
        parameter_name: str,
        current_selection: Optional[Tuple[float, float]] = None,
    ) -> None:
        """A single molecule's parameter changed (not visibility).

        The view should update the spectrum if the molecule is visible, and refresh the line-inspection / population diagram if the molecule is the active one.
        """
        ...

    @abstractmethod
    def on_molecule_deleted(self, molecule_name: str) -> None:
        """A molecule was removed from the dict - update all panels."""
        ...

    # ------------------------------------------------------------------
    # Theme
    # ------------------------------------------------------------------
    @abstractmethod
    def apply_theme(self, theme: dict) -> None:
        """
        Apply a new theme dictionary to this view.

        Implementations must propagate the theme to every owned figure, axes, canvas widget, and sub-plot delegate so that switching between views always reflects the current theme.

        Called by the controller's :meth:`iSLATPlot.apply_theme` and automatically on :meth:`activate` when the theme has changed since the view was last visible.
        """
        ...

    # ------------------------------------------------------------------
    # Toggle helpers (no-op defaults)
    # ------------------------------------------------------------------
    def sync_toggle_state(self, toggle_state: dict) -> None:
        """
        Reconcile the view's visual state with the canonical *toggle_state* dict from the controller.

        Called by the controller when this view is **activated** so that
        overlays (atomic lines, saved lines, summed spectrum, legend) match
        the state the user set while a different view was visible.
        The default is a no-op for views without such overlays.
        """

    def toggle_summed_spectrum(self, visible: bool) -> None:
        """Show or hide the summed model fill across all relevant axes.  Default: no-op."""

    def toggle_legend(self, visible: Optional[bool] = None) -> None:
        """Toggle the legend visibility on all relevant axes.  Default: no-op."""

    def toggle_saved_lines(self, show: bool, loaded_lines: Any = None) -> None:
        """Add or remove saved line annotations.  Default: no-op."""

    def toggle_atomic_lines(self, show: bool) -> None:
        """Add or remove atomic line annotations.  Default: no-op."""

    # ------------------------------------------------------------------
    # Observed-data visibility and Y-axis policy (shared implementation)
    # ------------------------------------------------------------------
    # Views opt in by yielding axes from the two iterator hooks below.
    # :class:`ToggleMixin` wires both to ``_iter_toggle_axes`` so every
    # toggle-aware view gets the behaviour; views without a spectrum keep
    # the empty defaults and the public methods become no-ops.

    def _iter_observed_axes(self):
        """Yield axes that carry observed-spectrum artists (``_islat_observed``)."""
        return iter(())

    def _iter_y_axes(self):
        """Yield axes governed by the Y auto-scale / manual-limit policy."""
        return iter(())

    def _set_observed_visibility(self, visible: bool, axes=None) -> bool:
        """Show / hide every observed-spectrum artist on *axes*.

        *axes* defaults to :meth:`_iter_observed_axes`.  Returns ``True``
        when at least one artist was found.
        """
        found = False
        for ax in (axes if axes is not None else self._iter_observed_axes()):
            if set_tagged_visible(ax, OBSERVED_TAG, visible):
                found = True
        return found

    def toggle_observed_data(self, visible: bool) -> None:
        """Show or hide the observed spectrum on this view's observed axes."""
        if self._set_observed_visibility(visible):
            self.draw()

    def _y_autoscale_source(self) -> str:
        """``"data"`` (default) or ``"model"``: what the Y auto-scale fits to."""
        pm = getattr(self, "_pm", None)
        state = getattr(pm, "toggle_state", None)
        if isinstance(state, dict) and state.get("y_autoscale_source") == "model":
            return "model"
        return "data"

    def _autoscaled_y_limits_for(self, ax: Any) -> Optional[Tuple[float, float]]:
        """Default auto-scale rule for *ax*.

        Fits the observed flux inside the x-range, or the drawn model when
        the auto-scale source is ``"model"`` (falling back to the data when
        no model is drawn there).
        """
        if self._y_autoscale_source() == "model":
            lims = fit_y_limits_to_model(ax)
            if lims is not None:
                return lims
        islat = getattr(self, "_islat", None)
        return fit_y_limits_to_data(
            ax,
            getattr(islat, "wave_data", None),
            getattr(islat, "flux_data", None),
        )

    def _autoscale_y_axes(self) -> bool:
        """Re-fit every Y axis.  Views with their own layout rules override this."""
        changed = False
        for ax in self._iter_y_axes():
            lims = self._autoscaled_y_limits_for(ax)
            if lims is not None:
                ax.set_ylim(*lims)
                changed = True
        return changed

    # --- Y axis synced to the observed data's min / max -------------------
    def _y_data_sync_scope(self, toggle_state: Optional[dict] = None) -> Optional[str]:
        """The ``y_data_sync`` scope of *toggle_state* (default: the controller's), or ``None``."""
        if not isinstance(toggle_state, dict):
            toggle_state = getattr(getattr(self, "_pm", None), "toggle_state", None)
        if not isinstance(toggle_state, dict):
            return None
        return normalize_y_data_sync(toggle_state.get("y_data_sync"))

    def _y_data_arrays(self) -> Tuple[Any, Any]:
        """``(wave, flux)`` of the observed spectrum in the Y axes' wavelength coordinates."""
        islat = getattr(self, "_islat", None)
        return getattr(islat, "wave_data", None), getattr(islat, "flux_data", None)

    def _iter_y_sync_only_axes(self):
        """Yield extra axes that follow the data min / max sync only.

        Unlike :meth:`_iter_y_axes` they ignore manual limits and the normal
        auto-scale rule, and they do not widen the view's range: for
        ``"global"`` and ``"view"`` they take the same limits as the view's
        Y axes, for ``"panel"`` the data in their own x-range.  Default: none.
        """
        return iter(())

    def _data_synced_y_limits_by_axes(self, scope: str) -> List[Tuple[Any, Optional[Tuple[float, float]]]]:
        """``(axes, limits)`` for every Y axis and sync-only axis under *scope* (``None`` = no data)."""
        axes = list(self._iter_y_axes())
        followers = list(self._iter_y_sync_only_axes())
        wave, flux = self._y_data_arrays()
        limits = data_synced_y_limits(axes, wave, flux, scope)
        if followers:
            if scope == "panel" or not axes:
                limits += data_synced_y_limits(followers, wave, flux, scope)
            else:
                limits += [limits[0]] * len(followers)   # the view's shared range
        return list(zip(axes + followers, limits))

    def _apply_data_synced_y_limits(self, scope: str) -> bool:
        """Set every Y axis (and sync-only axis) to the observed data's min / max for *scope*.

        Axes without data in their range keep their limits.  Returns
        ``True`` when any limits were set.
        """
        changed = False
        for ax, lims in self._data_synced_y_limits_by_axes(scope):
            if lims is not None:
                ax.set_ylim(*lims)
                changed = True
        return changed

    def y_axis_count(self) -> int:
        """Number of Y axes (panels) the data min / max sync applies to."""
        return (sum(1 for _ax in self._iter_y_axes())
                + sum(1 for _ax in self._iter_y_sync_only_axes()))

    def get_data_y_range(self, scope: str = "global") -> Optional[Tuple[float, float]]:
        """The observed data's ``(min, max)`` for *scope*, as one pair of limits.

        ``"global"`` covers the whole spectrum and ``"view"`` the visible
        range of every Y axis.  ``"panel"`` has one range per panel, so it
        only gives a single pair when the view has exactly one panel
        (see :meth:`y_axis_count`).  Returns ``None`` for views without Y
        axes, without data, or for an unknown scope.
        """
        scope = normalize_y_data_sync(scope)
        axes = list(self._iter_y_axes())
        if scope is None or not axes or (scope == "panel" and self.y_axis_count() != 1):
            return None
        wave, flux = self._y_data_arrays()
        if scope == "global":
            return data_y_range(wave, flux)
        return data_y_range(wave, flux, [ax.get_xlim() for ax in axes])

    def apply_y_limits(self, toggle_state: dict, autoscale_now: bool = True) -> bool:
        """Apply the controller's Y-axis policy to this view's Y axes.

        * ``y_autoscale`` on and *autoscale_now*: re-fit the axes - to the
          observed data's min / max when ``y_data_sync`` is set, otherwise
          with the view's auto-scale rule.
        * ``y_autoscale`` on but *autoscale_now* False: leave them alone.
        * ``y_autoscale`` off: pin every Y axis to ``y_limits``.

        Returns ``True`` when any limits were set.
        """
        if not toggle_state.get("y_autoscale", True):
            manual = toggle_state.get("y_limits")
            if manual is None:
                return False
            changed = False
            for ax in self._iter_y_axes():
                ax.set_ylim(*manual)
                changed = True
            return changed
        if not autoscale_now:
            return False
        scope = self._y_data_sync_scope(toggle_state)
        if scope is not None:
            return self._apply_data_synced_y_limits(scope)
        return self._autoscale_y_axes()

    def get_y_limits(self) -> Optional[Tuple[float, float]]:
        """Return ``(ymin, ymax)`` of the first Y axis, or ``None`` if the view has none."""
        for ax in self._iter_y_axes():
            lo, hi = ax.get_ylim()
            return (float(lo), float(hi))
        return None

    def _reapply_display_state(self, toggle_state: dict) -> None:
        """Re-impose observed visibility and manual / data-synced Y limits after a re-render.

        Re-rendering recreates observed artists (visible) and lets the plot
        pick its own Y limits, so these settings must be put back.  Call it
        at the end of every re-render path and from ``sync_toggle_state``.
        """
        if not isinstance(toggle_state, dict):
            return
        self._set_observed_visibility(toggle_state.get("observed", True))
        self.apply_y_limits(toggle_state, autoscale_now=False)
        if toggle_state.get("y_autoscale", True):
            scope = self._y_data_sync_scope(toggle_state)
            if scope is not None:
                self._apply_data_synced_y_limits(scope)
        self._apply_wavelength_markers(toggle_state)

    # ------------------------------------------------------------------
    # User wavelength markers
    # ------------------------------------------------------------------
    def _iter_marker_axes(self):
        """Yield wavelength axes that show user markers (defaults to the observed axes)."""
        return self._iter_observed_axes()

    def _apply_wavelength_markers(self, toggle_state: Optional[dict]) -> None:
        """Redraw ``toggle_state['wavelength_markers']`` on every marker axis."""
        markers = []
        if isinstance(toggle_state, dict):
            markers = toggle_state.get("wavelength_markers") or []
        for ax in self._iter_marker_axes():
            clear_wavelength_markers(ax)
            draw_wavelength_markers(ax, markers)

    def refresh_wavelength_markers(self) -> None:
        """Redraw the controller's wavelength markers on this view and flush the canvas."""
        state = getattr(getattr(self, "_pm", None), "toggle_state", None)
        self._apply_wavelength_markers(state)
        self.draw()

    # ------------------------------------------------------------------
    # File output
    # ------------------------------------------------------------------
    #: Title of the save dialog.
    SAVE_DIALOG_TITLE: str = "Save Figure"
    #: The save dialog suggests ``"<loaded spectrum>_<suffix>.<format>"``; ``None`` suggests no name.
    SAVE_FILE_SUFFIX: Optional[str] = None
    #: Folder the save dialog opens in (``None``: the dialog's default).
    SAVE_INITIAL_DIR: Optional[str] = None
    #: Formats the save dialog offers after the requested one; the selected type decides the format.
    SAVE_FORMATS: Tuple[str, ...] = ("pdf", "png", "svg")
    #: Also offer "All files" in the save dialog, besides the formats.
    SAVE_ANY_FILE_TYPE: bool = False
    #: Data-field message after a successful save (``{path}`` is replaced), or ``None`` for none.
    SAVE_MESSAGE: Optional[str] = None

    def save_figure(
        self,
        save_path: str | None = None,
        file_format: str = "pdf",
        dpi: int | None = None,
        rasterized: bool = False,
        **kwargs,
    ) -> str | None:
        """
        Save the view's figure to a file.

        The steps are always the same: check :meth:`_can_save_figure`, ask
        for a path when *save_path* is ``None`` (:meth:`_ask_save_path`),
        get the figure from :meth:`_build_export_figure`, write it with
        :func:`~iSLAT.Modules.Plotting.FigureExport.save_figure_file`,
        release it, and show :attr:`SAVE_MESSAGE` in the data field.  Views
        change *what* is saved by overriding :meth:`_build_export_figure`
        (e.g. a fresh standalone figure with the toggle state baked in) and
        the ``SAVE_*`` attributes for the dialog and the message.

        Parameters
        ----------
        save_path : str or None
            Destination path.  If *None* a file dialog is opened.
        file_format : str
            Format offered by the dialog, also used when the path has no
            file extension matplotlib knows (``"pdf"``, ``"png"``, ...).
        dpi : int or None
            Resolution.  *None* uses the display settings' export default
            (300 dpi).
        rasterized : bool
            If *True* the axes are rasterized for this save (useful for
            PDFs with very dense data).
        **kwargs
            Extra keyword arguments forwarded to ``fig.savefig()``.

        Returns
        -------
        str or None
            The path that was saved to, or *None* when nothing was saved
            (no figure, or the dialog was cancelled).
        """
        if not self._can_save_figure():
            return None
        return self._save_export(
            self._build_export_figure, self.SAVE_FILE_SUFFIX,
            save_path, file_format, dpi, rasterized, **kwargs,
        )

    def save_panel(
        self,
        panel: FigurePanel,
        save_path: str | None = None,
        file_format: str = "pdf",
        dpi: int | None = None,
        rasterized: bool = False,
        **kwargs,
    ) -> str | None:
        """Save one *panel* of the view (from :meth:`panel_at`) to a file.

        As :meth:`save_figure`, with the figure from
        :meth:`_build_panel_export_figure` and the panel's
        :attr:`~FigurePanel.file_suffix` added to the suggested file name.
        Returns the path saved to, or ``None`` when nothing was saved.
        """
        suffix = "_".join(s for s in (self.SAVE_FILE_SUFFIX, panel.file_suffix) if s) or None
        return self._save_export(
            lambda: self._build_panel_export_figure(panel), suffix,
            save_path, file_format, dpi, rasterized, **kwargs,
        )

    def _save_export(
        self,
        build: Callable[[], Tuple[Optional["Figure"], Optional[Callable[[], None]]]],
        suffix: Optional[str],
        save_path: str | None,
        file_format: str,
        dpi: int | None,
        rasterized: bool,
        **kwargs: Any,
    ) -> str | None:
        """Ask for the path (when *save_path* is ``None``), write the figure *build* returns, release it, notify."""
        if save_path is None:
            save_path = self._ask_save_path(file_format, suffix)
        if not save_path:
            return None
        fig, release = build()
        try:
            if fig is None:
                return None
            saved = save_figure_file(
                fig, save_path,
                file_format=file_format, dpi=dpi, rasterized=rasterized, **kwargs,
            )
        finally:
            if release is not None:
                release()
        if self.SAVE_MESSAGE:
            self._notify_user(self.SAVE_MESSAGE.format(path=saved))
        return saved

    #: Data-field message after the figure was copied to the clipboard.
    COPY_MESSAGE: str = "Figure copied to the clipboard."

    def copy_figure_to_clipboard(self, dpi: int | None = None) -> bool:
        """Copy the view's figure to the clipboard as a PNG image.

        The image is the one :meth:`save_figure` would write
        (:meth:`_build_export_figure`, export resolution unless *dpi* is
        given).  The outcome is shown in the data field.  Returns ``True``
        when the image was copied.
        """
        if not self._can_save_figure():
            return False
        return self._copy_export(self._build_export_figure, dpi)

    def copy_panel_to_clipboard(self, panel: FigurePanel, dpi: int | None = None) -> bool:
        """Copy one *panel* of the view (from :meth:`panel_at`) to the clipboard as a PNG image.

        As :meth:`copy_figure_to_clipboard`, with the figure from
        :meth:`_build_panel_export_figure`.  Returns ``True`` when copied.
        """
        return self._copy_export(lambda: self._build_panel_export_figure(panel), dpi)

    def _copy_export(
        self,
        build: Callable[[], Tuple[Optional["Figure"], Optional[Callable[[], None]]]],
        dpi: int | None,
    ) -> bool:
        """Copy the figure *build* returns to the clipboard, release it, and report the outcome."""
        fig, release = build()
        try:
            if fig is None:
                return False
            copy_figure_to_clipboard(fig, dpi=dpi)
        except ClipboardError as exc:
            debug_config.warning("plot_view", f"Copy to clipboard failed: {exc}")
            self._notify_user(f"Could not copy the figure to the clipboard: {exc}")
            return False
        finally:
            if release is not None:
                release()
        self._notify_user(self.COPY_MESSAGE)
        return True

    def panel_at(self, event: Any) -> Optional[FigurePanel]:
        """The panel under the right-click *event* that can be saved on its own, or ``None``.

        Views made of several panels override this (the default: none), and
        :meth:`_append_save_figure_item` then offers to save just that panel.
        """
        return None

    def _build_panel_export_figure(
        self, panel: FigurePanel,
    ) -> Tuple[Optional["Figure"], Optional[Callable[[], None]]]:
        """Return ``(figure, release)`` for saving *panel* alone.

        The default saves the panel's axes in the figure they are in, with
        everything else hidden (:func:`~iSLAT.Modules.Plotting.FigureExport.isolated_axes`)
        so the tight bounding box crops the save to the panel; *release*
        shows the rest again and redraws the canvas.  Views whose
        :meth:`_build_export_figure` builds a figure of its own override
        this to build one for the panel.
        """
        if not panel.axes:
            return None, None
        fig = panel.axes[0].get_figure(root=True)
        restore = ExitStack()
        restore.enter_context(isolated_axes(fig, panel.axes))

        def release() -> None:
            restore.close()
            canvas = getattr(fig, "canvas", None)
            if canvas is not None:
                canvas.draw_idle()

        return fig, release

    def _can_save_figure(self) -> bool:
        """Whether there is anything to save; checked before the dialog opens.  Default: the view has a figure."""
        return self.get_figure() is not None

    def _build_export_figure(self) -> Tuple[Optional["Figure"], Optional[Callable[[], None]]]:
        """Return ``(figure, release)``: the figure to save and a callable that frees it afterwards.

        The default saves the view's own figure as shown (:meth:`get_figure`)
        and has nothing to release (*release* is ``None``).  Views that
        export a different figure build it here and return its ``close``
        method as *release*.
        """
        return self.get_figure(), None

    def _ask_save_path(self, file_format: str, suffix: Optional[str] = None) -> str:
        """Open the save dialog configured by the ``SAVE_*`` attributes; an empty string when cancelled.

        The suggested name ends in *suffix* (default :attr:`SAVE_FILE_SUFFIX`).
        """
        initialfile = None
        suffix = suffix if suffix is not None else self.SAVE_FILE_SUFFIX
        if suffix:
            initialfile = default_save_name(getattr(self._pm, "islat", None), suffix, file_format)
        return ask_save_path(
            self.SAVE_DIALOG_TITLE, file_format,
            initialfile=initialfile,
            initialdir=self.SAVE_INITIAL_DIR,
            any_file_type=self.SAVE_ANY_FILE_TYPE,
            formats=self.SAVE_FORMATS,
        )

    # ------------------------------------------------------------------
    # Messages
    # ------------------------------------------------------------------
    def _notify_user(self, message: str, **kwargs: Any) -> bool:
        """Show *message* in the main window's data field (see :func:`notify_user`)."""
        return notify_user(getattr(getattr(self, "_pm", None), "islat", None), message, **kwargs)

    # ------------------------------------------------------------------
    # Line-inspection helpers
    # ------------------------------------------------------------------
    def get_selected_line(self) -> Optional[Dict[str, Any]]:
        """Return the currently selected line info dict, or *None*.

        Views that track a selected-line (e.g. :class:`ThreePanelView`)
        should override this.  The default returns *None*.
        """
        return None

    # ------------------------------------------------------------------
    # Interaction context
    # ------------------------------------------------------------------
    def build_context_menu(self, event: Any, canvas_widget: Any) -> Optional[Any]:
        """Build and return a ``tk.Menu`` for a right-click at *event*.

        The default creates a minimal menu containing only "Save Figure" and
        "Copy Figure to Clipboard" (and the same for the panel when
        :meth:`panel_at` finds one).  Views that
        provide additional items should create their own menu, append items,
        and call :meth:`_append_save_figure_item` with the *event* before
        returning.

        Parameters
        ----------
        event :
            The matplotlib ``MouseEvent`` that triggered the right-click.
        canvas_widget :
            The Tk widget backing the active canvas (used to anchor the menu
            and compute screen coordinates).
        """
        try:
            import tkinter as tk
        except ImportError:
            return None
        menu = tk.Menu(canvas_widget, tearoff=0)
        self._append_save_figure_item(menu, event)
        return menu

    def _append_save_figure_item(self, menu: Any, event: Any = None) -> None:
        """Append the save and copy commands to *menu*, for the figure and the panel under *event*.

        ``Save Figure…`` / ``Save <panel>…`` open a file dialog so the user
        can choose the destination and format (:meth:`save_figure`,
        :meth:`save_panel`); ``Copy Figure to Clipboard`` / ``Copy <panel>
        to Clipboard`` put the same image on the clipboard as a PNG
        (:meth:`copy_figure_to_clipboard`, :meth:`copy_panel_to_clipboard`).
        The panel items appear when :meth:`panel_at` finds one under the
        right-click *event*.
        """
        if menu.index("end") is not None:  # nothing to separate from in an empty menu
            menu.add_separator()
        menu.add_command(label="Save Figure…", command=self.save_figure)
        panel = self.panel_at(event) if event is not None else None
        if panel is not None:
            menu.add_command(label=f"Save {panel.label}…", command=lambda: self.save_panel(panel))
        copy_label = "Copy Figure to Clipboard"
        # Ctrl/Cmd+Shift+C copies the main window's active view, so only that view's menu shows it.
        if getattr(getattr(self, "_pm", None), "active_view", None) is self:
            copy_label = with_shortcut(copy_label, "copy_view_to_clipboard")
        menu.add_command(label=copy_label, command=self.copy_figure_to_clipboard)
        if panel is not None:
            menu.add_command(label=f"Copy {panel.label} to Clipboard",
                             command=lambda: self.copy_panel_to_clipboard(panel))

    def _register_control_fields(self) -> None:
        """Register this view's :class:`ControlField` objects on the :class:`ControlBus`.

        Called from :meth:`activate`.  The default is a no-op.  Views that
        expose view-specific controls (e.g. :class:`FullSpectrumView`'s
        n-panels entry) should override this and call
        ``bus.unregister_owner(self)`` in :meth:`deactivate`.
        """

    # ------------------------------------------------------------------
    # Canvas / drawing
    # ------------------------------------------------------------------
    def _notify_canvas_changed(self) -> None:
        """Tell the plot manager this view replaced its canvas or redrew its content.

        Lets the main navigation toolbar follow the new canvas and drop
        view history that no longer applies.
        """
        notify = getattr(getattr(self, "_pm", None), "on_view_canvas_changed", None)
        if callable(notify):
            notify(self)

    @abstractmethod
    def draw(self) -> None:
        """
        Flush all pending changes to the screen (``canvas.draw_idle()``).
        """
        ...

    @abstractmethod
    def get_canvas(self) -> "FigureCanvasTkAgg":
        """Return the Tk canvas widget for this view."""
        ...

    @abstractmethod
    def get_figure(self) -> "Figure":
        """Return the matplotlib Figure for this view."""
        ...