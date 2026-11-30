"""
WavelengthMarkers - user wavelength markers (Shift+M): marker dicts, drawing and the store mixin.
"""
from __future__ import annotations

from typing import Any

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
    end: float | None = None,
    label: str = "",
    color: str | None = None,
    label_side: str | None = None,
    linestyle: str | None = None,
    label_color: str | None = None,
    opacity: float | None = None,
) -> dict[str, Any]:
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
        end: float | None = None,
        label: str = "",
        color: str | None = None,
        label_side: str | None = None,
        linestyle: str | None = None,
        label_color: str | None = None,
        opacity: float | None = None,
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
