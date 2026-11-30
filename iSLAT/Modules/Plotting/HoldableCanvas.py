"""
HoldableCanvas - the TkAgg canvas used for iSLAT's plots.

:class:`HoldableFigureCanvasTkAgg` adds three things to matplotlib's
``FigureCanvasTkAgg``:

* It can hold its draws until Tk has laid its widget out
  (:meth:`~HoldableFigureCanvasTkAgg.hold_draws_until_laid_out`).  A new
  canvas widget starts at the figure's own size and is resized over the next
  event-loop rounds; every draw before that is at a provisional size.
* It can show its last rendered frame again without re-rendering the figure
  (:meth:`~HoldableFigureCanvasTkAgg.repaint_idle`), for a widget that was
  unpacked and packed again.
* It blits opaque figures to Tk as data without alpha, which spares Tk a
  per-pixel transparency scan (~20% of a full-window blit).
* It redraws only the axes that changed when it can
  (:meth:`~HoldableFigureCanvasTkAgg._draw_changed_axes_only`): a pan or a
  data update in one panel repaints that panel's area, without drawing the
  other panels or laying the figure out again.  An axes whose decorations
  are unchanged has only its data area redrawn (:mod:`.DataAreaRedraw`).
* On a macOS Retina screen it renders at the screen's pixel density and
  shows the result in a :class:`~.RetinaDisplay.RetinaLayer` over the Tk
  widget, which Tk alone would show at half resolution.
"""
from __future__ import annotations

import contextlib
import math
import time
import tkinter as tk
import weakref
from types import SimpleNamespace
from typing import Any

from matplotlib.backend_bases import DrawEvent, MouseEvent, ResizeEvent
from matplotlib.backends import _backend_tk
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.transforms import Bbox

from .CachedLayout import CachedLayoutMixin
from .DataAreaRedraw import (
    data_area,
    figure_extras_key,
    inner_box,
    outside_key,
    placement_key,
    redraw_data_area,
)
from .RetinaDisplay import RetinaLayer, retina_available

#: ``Tk_PhotoImageBlock`` offsets of red, green, blue and alpha in RGBA8888 data.
RGBA_OFFSETS = (0, 1, 2, 3)
#: The same without alpha: an alpha offset outside the 4-byte pixel tells Tk
#: the block is fully opaque.
RGB_OFFSETS = (0, 1, 2, 4)


class HoldableFigureCanvasTkAgg(FigureCanvasTkAgg):
    """FigureCanvasTkAgg that can hold its draws while the window is still being laid out.

    While held, ``draw_idle`` requests (including the ones Tk resizes make)
    are only remembered; resizes still update the figure size.
    :meth:`release_draws` then makes one draw.  Explicit ``draw()`` calls
    are not held.
    """

    #: How often (ms) to check whether Tk has finished laying out the widget ...
    LAYOUT_CHECK_MS = 50
    #: ... and the longest (s) draws are held while waiting for that.
    LAYOUT_MAX_WAIT_S = 2.0

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self._holding_draws = False
        self._draw_requested = False
        self._idle_repaint_id: str | None = None
        self._frame_drawn = False
        self._cells_key: Any = None
        self._cells: dict[Any, Bbox] | None = None
        # outside_key of each axes as shown in the last frame.
        self._outside_keys: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()
        self._figure_extras_key: tuple | None = None
        self._laid_out_engine: Any = None
        self.retina_layer: RetinaLayer | None = None
        super().__init__(*args, **kwargs)
        widget = self.get_tk_widget()
        if retina_available(widget):
            self.retina_layer = RetinaLayer(widget, on_window_change=self._update_device_pixel_ratio)

    # ------------------------------------------------------------------
    # Holding draws
    # ------------------------------------------------------------------
    @property
    def holding_draws(self) -> bool:
        return self._holding_draws

    def hold_draws(self) -> None:
        """Remember draw requests instead of drawing until :meth:`release_draws`."""
        self._holding_draws = True
        # Take over a draw that is already queued.
        queued = getattr(self, "_idle_draw_id", None)
        if queued:
            self.get_tk_widget().after_cancel(queued)
            self._idle_draw_id = None
            self._draw_requested = True

    def release_draws(self) -> None:
        """Stop holding draws; draw once if any draw was requested meanwhile."""
        if not self._holding_draws:
            return
        self._holding_draws = False
        if self._draw_requested:
            self._draw_requested = False
            super().draw_idle()

    def draw_idle(self) -> None:
        if self._holding_draws:
            self._draw_requested = True
            return
        super().draw_idle()

    def hold_draws_until_laid_out(self) -> None:
        """Hold draws until Tk has laid this canvas's widget out, then draw once.

        The widget counts as laid out once it is mapped, the figure has been
        resized to it and its size is unchanged on Tk's next idle pass.  It is
        checked on the widget's ``<Configure>`` and every :attr:`LAYOUT_CHECK_MS`;
        after :attr:`LAYOUT_MAX_WAIT_S` the draws are released anyway.
        """
        self.hold_draws()
        self._layout_wait_started = time.monotonic()
        if not getattr(self, "_layout_check_bound", False):
            try:
                self.get_tk_widget().bind("<Configure>", self._on_configure_while_held, add="+")
                self._layout_check_bound = True
            except tk.TclError:
                pass
        self._release_when_laid_out(self._layout_wait_started, None)

    def _on_configure_while_held(self, _event: Any = None) -> None:
        started = getattr(self, "_layout_wait_started", None)
        if self._holding_draws and started is not None:
            self._release_when_laid_out(started, None)

    def _release_when_laid_out(self, started: float, last_size: tuple[int, int] | None) -> None:
        if not self._holding_draws:
            return  # released meanwhile
        widget = self.get_tk_widget()
        try:
            if not widget.winfo_exists():
                return
            size = (widget.winfo_width(), widget.winfo_height())
            mapped = bool(widget.winfo_ismapped())
            # Scheduled on the toplevel so the check survives the widget being destroyed.
            scheduler = widget.winfo_toplevel()
        except tk.TclError:
            return
        ratio = getattr(self, "_device_pixel_ratio", 1)
        figure_size = tuple(int(round(v / ratio)) for v in self.figure.bbox.size)
        pending = getattr(self, "_layout_check_id", None)
        if pending is not None:
            self._layout_check_id = None
            with contextlib.suppress(tk.TclError):
                scheduler.after_cancel(pending)
        sized = mapped and figure_size == size
        if (sized and size == last_size) or time.monotonic() - started >= self.LAYOUT_MAX_WAIT_S:
            self._layout_wait_started = None
            self.release_draws()
        elif sized:
            # Confirm once Tk has run the layout work queued so far.
            self._layout_check_id = scheduler.after_idle(self._release_when_laid_out, started, size)
        else:
            self._layout_check_id = scheduler.after(self.LAYOUT_CHECK_MS, self._release_when_laid_out, started, size)

    # ------------------------------------------------------------------
    # Showing the last frame again
    # ------------------------------------------------------------------
    def repaint_idle(self) -> None:
        """Show the last rendered frame again once Tk is idle, without re-rendering the figure.

        An unpacked canvas widget keeps its image, but when it is packed
        again Tk on macOS leaves the repaint to the system, which makes it
        only when the next input event (e.g. a mouse move) arrives: until
        then the widget is blank.  Blitting the kept frame changes the image,
        and Tk repaints the widget for that at once.  Call it after packing
        the widget.  Without a frame of the figure's current size this is a
        :meth:`draw_idle`; a draw already due blits anyway.
        """
        if self._holding_draws or getattr(self, "_idle_draw_id", None):
            self.draw_idle()
            return
        if self._idle_repaint_id is None:
            self._idle_repaint_id = self.get_tk_widget().after_idle(self._repaint)

    def _repaint(self) -> None:
        self._idle_repaint_id = None
        if getattr(self, "_idle_draw_id", None):
            return  # a draw was asked for meanwhile; it blits
        try:
            if not self.get_tk_widget().winfo_exists():
                return
        except tk.TclError:
            return
        renderer = getattr(self, "renderer", None)
        size = (*self.figure.bbox.size, self.figure.dpi)
        if renderer is None or (renderer.width, renderer.height, renderer.dpi) != size:
            self.draw_idle()
        else:
            self.blit()

    # ------------------------------------------------------------------
    # Blitting
    # ------------------------------------------------------------------
    def _figure_is_opaque(self) -> bool:
        """True when every pixel is opaque: the figure background is drawn without transparency."""
        patch = self.figure.patch
        return bool(patch.get_visible()) and patch.get_facecolor()[3] >= 1.0

    def blit(self, bbox: Any = None) -> None:
        retina = self.retina_layer
        if retina is not None:
            if self.device_pixel_ratio != 1 and retina.show(
                    self.renderer.buffer_rgba(), self._figure_is_opaque()):
                return
            retina.hide()
        offsets = RGB_OFFSETS if self._figure_is_opaque() else RGBA_OFFSETS
        _backend_tk.blit(self._tkphoto, self.renderer.buffer_rgba(), offsets, bbox=bbox)

    # ------------------------------------------------------------------
    # Retina: figure pixels are device pixels, Tk measures in points
    # ------------------------------------------------------------------
    def _update_device_pixel_ratio(self, event: Any = None) -> None:
        if self.retina_layer is None:
            super()._update_device_pixel_ratio(event)
            return
        if self._set_device_pixel_ratio(self.retina_layer.backing_scale()):
            widget = self.get_tk_widget()
            self._resize_figure_for_canvas_size(widget.winfo_width(), widget.winfo_height())

    def _resize_figure_for_canvas_size(self, width: float, height: float) -> None:
        ratio = self.device_pixel_ratio
        if self.retina_layer is None or ratio == 1:
            super()._resize_figure_for_canvas_size(width, height)
            return
        if width <= 0 or height <= 0:
            return
        points_dpi = self.figure.dpi / ratio
        self.figure.set_size_inches(width / points_dpi, height / points_dpi, forward=False)
        # The Tk image stays at the widget's size, under the layer.
        self._tkcanvas.delete(self._tkcanvas_image_region)
        self._tkphoto.configure(width=int(width), height=int(height))
        self._tkcanvas_image_region = self._tkcanvas.create_image(
            int(width / 2), int(height / 2), image=self._tkphoto)
        ResizeEvent("resize_event", self)._process()
        self.draw_idle()

    def _event_mpl_coords(self, event: Any) -> tuple[float, float]:
        ratio = self.device_pixel_ratio
        height = self.get_width_height(physical=True)[1]
        return (self._tkcanvas.canvasx(event.x) * ratio,
                height - self._tkcanvas.canvasy(event.y) * ratio)

    def scroll_event_windows(self, event: Any) -> None:
        if self.device_pixel_ratio == 1:
            super().scroll_event_windows(event)
            return
        widget = event.widget.winfo_containing(event.x_root, event.y_root)
        if widget != self._tkcanvas:
            return
        x, y = self._event_mpl_coords(SimpleNamespace(
            x=event.x_root - widget.winfo_rootx(), y=event.y_root - widget.winfo_rooty()))
        MouseEvent("scroll_event", self, x, y, step=event.delta / 120,
                   modifiers=self._mpl_modifiers(event), guiEvent=event)._process()

    # ------------------------------------------------------------------
    # Redrawing only the axes that changed
    # ------------------------------------------------------------------
    def draw(self) -> None:
        self._laid_out_engine = None
        if not self._draw_changed_axes_only():
            engine = self._laid_out_engine
            if engine is not None:
                # The partial attempt already laid out this frame: do not check the layout again.
                engine.execute = lambda fig: None
            try:
                super().draw()
            finally:
                if engine is not None:
                    del engine.execute
            self._frame_drawn = True
            self._outside_keys = weakref.WeakKeyDictionary()
            self._remember_outside_keys(self.figure.axes)

    def _remember_outside_keys(self, axes: list[Any]) -> None:
        renderer = self.get_renderer()
        figure = self.figure
        # Reading the keys updates ticks, which marks artists stale: the frame is still current.
        was_stale = figure.stale, [ax.stale for ax in figure.axes]
        try:
            self._figure_extras_key = figure_extras_key(figure, renderer)
        except Exception:
            self._figure_extras_key = None
        for ax in axes:
            try:
                key = outside_key(ax, renderer)
            except Exception:
                key = None
            if key is None:
                self._outside_keys.pop(ax, None)
            else:
                self._outside_keys[ax] = key
        for ax, stale in zip(figure.axes, was_stale[1]):
            if not stale:
                ax.stale = False
        if not was_stale[0]:
            figure.stale = False

    def _may_be_data_area_only(self, ax: Any) -> bool:
        """Cheap first check for :meth:`_data_area_only`."""
        last = self._outside_keys.get(ax)
        return last is not None and placement_key(ax) == last[0]

    def _data_area_only(self, ax: Any, cells: dict[Any, Bbox], renderer: Any) -> bool:
        """Whether only *ax*'s data area needs drawing: its decorations are as in the last frame."""
        cell = cells.get(ax)
        if cell is None or sum(1 for c in cells.values() if c is cell) != 1 or not self._may_be_data_area_only(ax):
            return False
        area, inner = data_area(ax, cell), inner_box(ax)
        if not (area.x0 <= inner.x0 and area.y0 <= inner.y0 and inner.x1 <= area.x1 and inner.y1 <= area.y1):
            return False  # the cell cuts into the axes
        return outside_key(ax, renderer) == self._outside_keys.get(ax)

    def _draw_changed_axes_only(self) -> bool:
        """Repaint only the areas of the axes that changed; ``False`` when a full draw is needed.

        When nothing is stale the last frame is shown again.  A partial
        redraw is used when some (not all) axes are stale, the last frame is still in
        the buffer at the current size, the figure background is opaque, the
        figure has no artists of its own besides its background, and the
        layout keeps every axes where it is.  Each axes owns a cell of the
        figure (:meth:`_axes_cells`); a changed axes' cell is cleared to the
        figure background and the axes drawn into it.  Anything an axes draws
        outside its cell is undone, so the buffer stays exactly the full
        figure.  Listeners get the usual ``draw_event``.

        A stale axes whose decorations are as in the last frame has only its
        data area redrawn; then all axes may be stale, and unchanged figure
        texts are allowed when no cell is redrawn.
        """
        figure = self.figure
        renderer = getattr(self, "renderer", None)
        if (not self._frame_drawn or renderer is None or self.get_renderer() is not renderer
                or not figure.get_visible() or not self._figure_is_opaque()):
            return False
        if not figure.stale:
            # Nothing changed since the last draw (matplotlib marks every
            # change made through its setters): show the frame we have.
            self.blit()
            return True
        axes = list(figure.axes)
        stale = [ax for ax in axes if ax.stale]
        if not stale:
            return False
        candidates = [ax for ax in stale if self._may_be_data_area_only(ax)]
        if not candidates and len(stale) == len(axes):
            return False
        extras = [child for child in figure.get_children()
                  if child is not figure.patch and child not in axes and child.get_visible()]
        if extras and (self._figure_extras_key is None or len(candidates) != len(stale)):
            return False  # suptitle, figure legend, figure text... a cell redraw would clear
        engine = figure.get_layout_engine()
        if engine is not None and not isinstance(engine, CachedLayoutMixin):
            return False
        get_draw_artists = getattr(figure, "_get_draw_artists", None)
        if get_draw_artists is None:
            return False
        try:
            with getattr(figure, "_render_lock", None) or contextlib.nullcontext():
                positions = [ax.get_position().bounds for ax in axes]
                get_draw_artists(renderer)  # applies fixed aspects, as Figure.draw does
                if engine is not None:
                    engine.execute(figure)
                    self._laid_out_engine = engine
                if [ax.get_position().bounds for ax in axes] != positions:
                    return False  # the layout moved something
                cells = self._axes_cells(axes, renderer)
                area_only = [ax for ax in candidates if self._data_area_only(ax, cells, renderer)]
                dirty = list(dict.fromkeys(cells[ax] for ax in stale if ax in cells and ax not in area_only))
                if not area_only and len(dirty) == len(set(cells.values())):
                    return False  # every cell changed: no gain
                if extras and (dirty or figure_extras_key(figure, renderer) != self._figure_extras_key
                               or any(extra.get_window_extent(renderer).overlaps(data_area(ax))
                                      for extra in extras for ax in area_only)):
                    return False  # a cell redraw would clear them, or they changed
                for cell in dirty:
                    self._redraw_cell(cell, [ax for ax in axes if cells.get(ax) is cell], renderer)
                areas = [redraw_data_area(self, ax, cells[ax], renderer) for ax in area_only]
                self._remember_outside_keys([ax for ax in axes if cells.get(ax) in dirty])
                # Reading the positions re-applies aspects, which marks every axes
                # stale; the ones not redrawn did not move, so their pixels are current.
                for ax in axes:
                    ax.stale = False
                figure.stale = False
        except Exception:
            return False  # anything unexpected: the full draw repaints everything
        DrawEvent("draw_event", self, renderer)._process()
        boxes = dirty + areas
        if boxes and self._blits_whole_frame():
            self.blit()  # one upload of the whole frame covers every box
        else:
            for box in boxes:
                self.blit(box)
        return True

    def _blits_whole_frame(self) -> bool:
        """Whether :meth:`blit` shows the whole frame whatever its bbox (the Retina layer)."""
        return self.retina_layer is not None and self.device_pixel_ratio != 1

    def _redraw_cell(self, cell: Bbox, cell_axes: list[Any], renderer: Any) -> None:
        """Clear *cell* to the figure background and draw *cell_axes* in it; leave the rest untouched."""
        figure = self.figure
        full = figure.bbox
        outside = [Bbox.from_extents(*extents) for extents in (
            (full.x0, full.y0, cell.x0, full.y1), (cell.x1, full.y0, full.x1, full.y1),
            (cell.x0, full.y0, cell.x1, cell.y0), (cell.x0, cell.y1, cell.x1, full.y1),
        ) if extents[2] > extents[0] and extents[3] > extents[1]]
        kept = [self.copy_from_bbox(box) for box in outside]
        patch = figure.patch
        clip_box, clip_on = patch.get_clip_box(), patch.get_clip_on()
        patch.set_clip_box(cell)
        patch.set_clip_on(True)
        try:
            patch.draw(renderer)
        finally:
            patch.set_clip_box(clip_box)
            patch.set_clip_on(clip_on)
            patch.stale = False
        for ax in sorted(cell_axes, key=lambda a: (a.get_zorder(), figure.axes.index(a))):
            ax.draw(renderer)
        for region in kept:
            self.restore_region(region)

    def _axes_cells(self, axes: list[Any], renderer: Any) -> dict[Any, Bbox]:
        """Split the figure into one cell per visible axes (overlapping axes share one).

        Cells are measured from the axes' extents with their decorations, and
        reach halfway into the gaps between them, so they never overlap.
        Kept until an axes is added, removed, shown, hidden or moved.
        """
        figure = self.figure
        key = (tuple((id(ax), ax.get_visible(), ax.get_position().bounds) for ax in axes),
               tuple(figure.bbox.bounds), figure.dpi)
        if key == self._cells_key and self._cells is not None:
            return self._cells
        groups: list[tuple[list[Any], Bbox]] = []
        for ax in axes:
            if not ax.get_visible():
                continue
            box = ax.get_tightbbox(renderer)
            if box is None:
                continue
            members = [ax]
            for group in [g for g in groups if g[1].overlaps(box)]:
                groups.remove(group)
                members = group[0] + members
                box = Bbox.union([group[1], box])
            groups.append((members, box))
        full = figure.bbox
        cells: dict[Any, Bbox] = {}
        for members, box in groups:
            x0, y0, x1, y1 = full.extents
            for _, other in (g for g in groups if g[0] is not members):
                gap_x = max(other.x0 - box.x1, box.x0 - other.x1)
                gap_y = max(other.y0 - box.y1, box.y0 - other.y1)
                if gap_x >= gap_y:  # split at a vertical line in the middle of the gap
                    if other.x0 >= box.x1:
                        x1 = min(x1, math.floor((box.x1 + other.x0) / 2))
                    else:
                        x0 = max(x0, math.floor((other.x1 + box.x0) / 2))
                else:
                    if other.y0 >= box.y1:
                        y1 = min(y1, math.floor((box.y1 + other.y0) / 2))
                    else:
                        y0 = max(y0, math.floor((other.y1 + box.y0) / 2))
            cell = Bbox.from_extents(max(x0, full.x0), max(y0, full.y0), min(x1, full.x1), min(y1, full.y1))
            for ax in members:
                cells[ax] = cell
        self._cells_key, self._cells = key, cells
        return cells
