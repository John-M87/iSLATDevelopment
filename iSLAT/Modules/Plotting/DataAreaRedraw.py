"""Redraw only an axes' data area when nothing it draws outside that area changed.

Used by :class:`~iSLAT.Modules.Plotting.HoldableCanvas.HoldableFigureCanvasTkAgg`
for model updates: tick labels, titles and legends outside the area keep their
pixels from the last frame; everything inside is drawn again in z-order.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
from matplotlib.axis import Axis
from matplotlib.legend import Legend
from matplotlib.text import Text
from matplotlib.transforms import Bbox

#: Pixels around the axes box included in the data area (spines, tick starts).
MARGIN_PX = 2
#: Pixels around the data area restored after a redraw (what spines and tick marks reach).
SPILL_PX = 24


def inner_box(ax: Any) -> Bbox:
    """The axes box on whole pixels: everything clipped to the axes paints inside it."""
    box = ax.bbox
    return Bbox.from_extents(math.floor(box.x0), math.floor(box.y0), math.ceil(box.x1), math.ceil(box.y1))


def data_area(ax: Any, cell: Bbox | None = None) -> Bbox:
    """The axes box plus :data:`MARGIN_PX`, on whole pixels, within the figure (and *cell*)."""
    inner, full = inner_box(ax), ax.get_figure(root=True).bbox
    limit = full if cell is None else Bbox.intersection(full, cell) or full
    return Bbox.from_extents(
        max(limit.x0, inner.x0 - MARGIN_PX), max(limit.y0, inner.y0 - MARGIN_PX),
        min(limit.x1, inner.x1 + MARGIN_PX), min(limit.y1, inner.y1 + MARGIN_PX),
    )


def _inside(box: Bbox, area: Bbox) -> bool:
    return (np.all(np.isfinite(box.extents)) and box.x0 >= area.x0 and box.y0 >= area.y0
            and box.x1 <= area.x1 and box.y1 <= area.y1)


def _overlaps(box: Bbox, area: Bbox) -> bool:
    return box.x1 >= area.x0 and box.x0 <= area.x1 and box.y1 >= area.y0 and box.y0 <= area.y1


def _clipped_inside(artist: Any, area: Bbox) -> bool:
    """True when *artist* can only paint inside *area* (clipped to a box or path within it)."""
    if not artist.get_clip_on():
        return False
    clip_box = artist.get_clip_box()
    if clip_box is not None:
        return _inside(clip_box, area)
    clip_path = artist.get_clip_path()
    return clip_path is not None and _inside(clip_path.get_fully_transformed_path().get_extents(), area)


def _value(value: Any) -> Any:
    return repr(np.asarray(value).tolist()) if isinstance(value, np.ndarray) else repr(value)


def _style(artist: Any) -> tuple:
    getters = ("get_visible", "get_color", "get_facecolor", "get_edgecolor", "get_alpha",
               "get_linewidth", "get_linestyle", "get_marker", "get_markersize", "get_markeredgewidth")
    return tuple(_value(getattr(artist, name)()) for name in getters if hasattr(artist, name))


def _text_style(text: Text) -> tuple:
    patch = text.get_bbox_patch()
    return (text.get_visible(), text.get_text(), _value(text.get_color()), text.get_alpha(),
            hash(text.get_fontproperties()), text.get_rotation(), text.get_horizontalalignment(),
            text.get_verticalalignment(), None if patch is None else _style(patch))


def _placed_text_key(text: Text) -> tuple:
    try:
        position = tuple(float(v) for v in text.get_position())
    except (TypeError, ValueError):
        position = repr(text.get_position())
    return (_text_style(text), position)


def _axis_key(axis: Axis) -> tuple:
    if not axis.get_visible():
        return ("hidden",)
    ticks = axis._update_ticks()
    labels = tuple((tick.get_loc(), tick.label1.get_visible(), tick.label1.get_text(),
                    tick.label2.get_visible(), tick.label2.get_text()) for tick in ticks)
    first = ticks[0] if ticks else None
    return (
        labels,
        None if first is None else (_text_style(first.label1), _style(first.tick1line), first.gridline.get_visible()),
        repr(sorted(axis.get_tick_params(which="major").items())),
        repr(sorted(axis.get_tick_params(which="minor").items())),
        axis.major.formatter.get_offset(), axis.offsetText.get_visible(),
        _text_style(axis.label), axis.get_label_position(), axis.labelpad,
    )


def _legend_fits_inside(legend: Legend, ax: Any, renderer: Any) -> bool:
    """True when *legend* is anchored in *ax* at a location code and fits there (it cannot reach outside)."""
    if legend._bbox_to_anchor is not None or legend.axes is not ax or not isinstance(legend._loc, (int, np.integer)):
        return False
    box = legend._legend_box.get_bbox(renderer)
    pad = 2 * legend.borderaxespad * renderer.points_to_pixels(legend._fontsize)
    return box.width <= ax.bbox.width - pad and box.height <= ax.bbox.height - pad


def _legend_key(legend: Legend) -> tuple:
    anchor = legend.get_bbox_to_anchor()
    return ("legend", repr(legend._loc), tuple(anchor.bounds), getattr(legend, "_ncols", None),
            _style(legend.get_frame()), tuple(_text_style(t) for t in legend.get_texts()),
            _text_style(legend.get_title()), tuple(_style(h) for h in legend.legend_handles if h is not None))


def placement_key(ax: Any) -> tuple:
    """The cheap first part of :func:`outside_key`: the data area, axes box, view limits and child count."""
    return tuple(data_area(ax).extents), tuple(ax.bbox.bounds), tuple(ax.viewLim.bounds), len(ax.get_children())


def outside_key(ax: Any, renderer: Any) -> tuple | None:
    """Everything *ax* draws outside its :func:`data_area`, or ``None`` when that cannot be told."""
    if (not ax.get_visible() or ax.child_axes or ax.get_images()
            or getattr(ax, "_rasterization_zorder", None) is not None):
        return None
    inner = inner_box(ax)
    key: list[Any] = [
        placement_key(ax), ax.get_xscale(), ax.get_yscale(), ax.axison, ax.get_frame_on(),
        _value(ax.get_figure(root=True).patch.get_facecolor()),
    ]
    for name, spine in ax.spines.items():
        key.append((name, _style(spine), repr(spine.get_position())))
    for axis in ax._axis_map.values():
        key.append(_axis_key(axis))
    skip = {ax.patch, *ax.spines.values(), *ax._axis_map.values()}
    for artist in ax.get_children():
        if artist in skip or artist.get_animated() or _clipped_inside(artist, inner):
            continue
        if not artist.get_visible():
            key.append(("hidden", type(artist).__name__))
        elif isinstance(artist, Text):
            key.append(_placed_text_key(artist))
        elif isinstance(artist, Legend):
            key.append(("legend inside",) if _legend_fits_inside(artist, ax, renderer) else _legend_key(artist))
        elif not _inside(artist.get_window_extent(renderer), inner):
            return None  # unclipped artist reaching outside: no way to tell it is unchanged
    return tuple(key)


def figure_extras_key(figure: Any, renderer: Any) -> tuple | None:
    """Key of the figure's own artists (suptitle, supylabel, figure texts and legends), or ``None``."""
    key = []
    for artist in figure.get_children():
        if artist is figure.patch or artist in figure.axes or not artist.get_visible():
            continue
        if isinstance(artist, Text):
            key.append(_placed_text_key(artist))
        elif isinstance(artist, Legend):
            key.append(_legend_key(artist))
        else:
            return None
    return tuple(key)


def _outside_parts(box: Bbox, area: Bbox) -> list[Bbox]:
    """*box* minus *area*, as up to four whole-pixel boxes."""
    x0, y0 = math.floor(box.x0), math.floor(box.y0)
    x1, y1 = math.ceil(box.x1), math.ceil(box.y1)
    parts = [
        (x0, y0, min(x1, area.x0), y1), (max(x0, area.x1), y0, x1, y1),
        (max(x0, area.x0), y0, min(x1, area.x1), min(y1, area.y0)),
        (max(x0, area.x0), max(y0, area.y1), min(x1, area.x1), y1),
    ]
    return [Bbox.from_extents(*p) for p in parts if p[2] > p[0] and p[3] > p[1]]


def _spill_region(area: Bbox, cell: Bbox, full: Bbox) -> Bbox:
    """The cell plus :data:`SPILL_PX` around *area*, within the figure."""
    grown = Bbox.from_extents(area.x0 - SPILL_PX, area.y0 - SPILL_PX, area.x1 + SPILL_PX, area.y1 + SPILL_PX)
    return Bbox.intersection(Bbox.union([cell, grown]), full) or full


def _draw_axis_lines(axis: Axis, renderer: Any) -> None:
    """The grid lines and tick marks of *axis*, in ``Axis.draw`` order, without any text."""
    for tick in axis._update_ticks():
        if tick.get_visible():
            for line in (tick.gridline, tick.tick1line, tick.tick2line):
                line.draw(renderer)


def _axis_text_overlaps(axis: Axis, renderer: Any, area: Bbox) -> bool:
    texts = [axis.label, axis.offsetText]
    for tick in axis._update_ticks():
        texts += [tick.label1, tick.label2]
    return any(t.get_visible() and t.get_text() and _overlaps(t.get_window_extent(renderer), area)
               for t in texts)


def redraw_data_area(canvas: Any, ax: Any, cell: Bbox, renderer: Any) -> Bbox:
    """Draw *ax*'s data area again as ``Axes.draw`` would; return the area."""
    figure = ax.get_figure(root=True)
    area = data_area(ax, cell)
    artists = [a for a in ax.get_children() if a is not ax.patch and a.get_visible() and not a.get_animated()]
    if not (ax.axison and ax.get_frame_on()):
        artists = [a for a in artists if a not in ax.spines.values()]
    if not ax.axison:
        artists = [a for a in artists if a not in ax._axis_map.values()]
    artists.sort(key=lambda a: a.zorder)

    plan, spill = [], []
    for artist in artists:
        if isinstance(artist, Axis):
            plan.append((artist, "lines" if not _axis_text_overlaps(artist, renderer, area) else "full"))
        elif isinstance(artist, (Text, Legend)):
            extent = artist.get_window_extent(renderer)
            if _overlaps(extent, area):
                plan.append((artist, "full"))
                spill.append(extent)
        else:
            plan.append((artist, "full"))

    kept = [canvas.copy_from_bbox(box)
            for box in _outside_parts(_spill_region(area, cell, figure.bbox), area)
            + [p for e in spill for p in _outside_parts(e, area)]]
    patch = figure.patch
    clip_box, clip_on = patch.get_clip_box(), patch.get_clip_on()
    patch.set_clip_box(area)
    patch.set_clip_on(True)
    try:
        patch.draw(renderer)
    finally:
        patch.set_clip_box(clip_box)
        patch.set_clip_on(clip_on)
        patch.stale = False
    if ax.axison and ax.get_frame_on():
        ax.patch.draw(renderer)
    for artist, how in plan:
        if how == "lines":
            _draw_axis_lines(artist, renderer)
        else:
            artist.draw(renderer)
    for region in kept:
        canvas.restore_region(region)
    return area
