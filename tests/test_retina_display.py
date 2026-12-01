"""Sharp plots on macOS Retina screens: RetinaLayer placement and the canvas hooks.

Native layers, windows and Core Graphics are replaced by fakes, so the
placement math, the canvas's 2x rendering and the point / pixel conversions
are tested on any platform.
"""
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from matplotlib.figure import Figure

import iSLAT.Modules.Plotting.RetinaDisplay as RD

# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------


class FakeLayer:
    def __init__(self):
        self.frame = None
        self.hidden = False
        self.sublayers = []
        self.contents = None
        self.contents_scale = None
        self.values = {}
        self.removed = False

    @classmethod
    def layer(cls):
        return cls()

    def setFrame_(self, frame):
        (x, y), (w, h) = frame
        self.frame = ((x, y), (w, h))

    def setHidden_(self, hidden):
        self.hidden = bool(hidden)

    def isHidden(self):
        return self.hidden

    def setMasksToBounds_(self, flag):
        self.masks = flag

    def setContentsScale_(self, scale):
        self.contents_scale = scale

    def setContents_(self, contents):
        self.contents = contents

    def addSublayer_(self, layer):
        self.sublayers.append(layer)

    def removeFromSuperlayer(self):
        self.removed = True

    def setBorderWidth_(self, width):
        self.border_width = width

    def setValue_forKey_(self, value, key):
        self.values[key] = value

    def isGeometryFlipped(self):
        return False

    def bounds(self):
        return SimpleNamespace(size=SimpleNamespace(width=self.frame[1][0], height=self.frame[1][1]))


class FakeWindow:
    def __init__(self, view_height=400.0, flipped=False, scale=2.0):
        self.root_layer = FakeLayer()
        self.view = SimpleNamespace(
            layer=lambda: self.root_layer,
            frame=lambda: SimpleNamespace(size=SimpleNamespace(height=view_height)),
            isFlipped=lambda: flipped,
        )
        self.scale = scale

    def backingScaleFactor(self):
        return self.scale

    def contentView(self):
        return self.view


class FakeTransaction:
    @staticmethod
    def begin():
        pass

    @staticmethod
    def setDisableActions_(flag):
        pass

    @staticmethod
    def commit():
        pass


def _native(window):
    cg = SimpleNamespace(CGDataProviderCreateWithCFData=lambda data: 2,
                         CGImageCreate=lambda *args: 3,
                         CGDataProviderRelease=MagicMock(), CGImageRelease=MagicMock())
    cf = SimpleNamespace(CFDataCreate=lambda alloc, ptr, n: 1, CFRelease=MagicMock())

    def objc_object(c_void_p):
        return window if c_void_p == "window" else ("image", c_void_p)

    return SimpleNamespace(
        objc=SimpleNamespace(objc_object=objc_object), cg=cg, cf=cf,
        tk_window=lambda wid: "window" if window is not None else 0,
        srgb=None, CALayer=FakeLayer, CATransaction=FakeTransaction, band_color="black",
    )


class FakeWidget:
    """Just enough of a Tk widget: root position, size, viewability, bindings."""

    def __init__(self, rootx, rooty, width, height, master=None, toplevel=None):
        self.rootx, self.rooty, self.width, self.height = rootx, rooty, width, height
        self.master = master
        self._toplevel = toplevel
        self.viewable = True
        self.bindings = {}
        self.afters = []
        self._ids = 0

    def winfo_toplevel(self):
        return self._toplevel or self

    def winfo_rootx(self):
        return self.rootx

    def winfo_rooty(self):
        return self.rooty

    def winfo_width(self):
        return self.width

    def winfo_height(self):
        return self.height

    def winfo_viewable(self):
        return self.viewable

    def winfo_id(self):
        return 7

    def bind(self, sequence, callback=None, add=None):
        if callback is None:
            return "\n".join(f"if {{[{fid}]}}" for fid, _ in self.bindings.get(sequence, []))
        if isinstance(callback, str):  # rebinding the kept script
            kept = [b for b in self.bindings.get(sequence, []) if b[0] in callback]
            self.bindings[sequence] = kept
            return None
        self._ids += 1
        funcid = f"f{id(self)}_{self._ids}"
        self.bindings.setdefault(sequence, []).append((funcid, callback))
        return funcid

    def deletecommand(self, name):
        pass

    def fire(self, sequence, **kw):
        for _, callback in list(self.bindings.get(sequence, [])):
            callback(SimpleNamespace(widget=self, **kw))

    def after(self, ms, fn, *args):
        self.afters.append((ms, fn))
        return f"after{len(self.afters)}"

    def after_cancel(self, job):
        pass


def _tree(widget_root=(110, 80), size=(200, 100), parent=None):
    """toplevel at root (100, 50) > parent > widget."""
    top = FakeWidget(100, 50, 800, 400)
    px, py, pw, ph = parent or (100, 50, 800, 400)
    mid = FakeWidget(px, py, pw, ph, master=top, toplevel=top)
    widget = FakeWidget(*widget_root, *size, master=mid, toplevel=top)
    return top, mid, widget


@pytest.fixture
def window():
    return FakeWindow()


@pytest.fixture
def make_layer(monkeypatch):
    def make(window, **tree):
        monkeypatch.setattr(RD, "_native", lambda: _native(window))
        top, mid, widget = _tree(**tree)
        return RD.RetinaLayer(widget), widget, mid, top
    return make


def _pixels(width=4, height=2):
    import numpy as np
    return np.zeros((height, width, 4), np.uint8)


# ---------------------------------------------------------------------------
# RetinaLayer
# ---------------------------------------------------------------------------


class TestPlacement:
    def test_covers_the_widget_from_the_bottom_left(self, make_layer, window):
        layer, *_ = make_layer(window)
        assert layer.show(_pixels(), opaque=True)
        # Widget at (10, 30) in the window, 200x100; the view is 400 high, y up.
        assert layer._clip.frame == ((10, 270), (200, 100))
        assert layer._image.frame == ((0, 0), (200, 100))
        assert not layer._clip.hidden
        assert layer._image.contents == ("image", 3)
        assert layer._image.contents_scale == 2.0

    def test_flipped_view_measures_from_the_top(self, make_layer):
        layer, *_ = make_layer(FakeWindow(flipped=True))
        layer.show(_pixels(), opaque=True)
        assert layer._clip.frame == ((10, 30), (200, 100))

    def test_clipped_to_what_the_parent_shows(self, make_layer, window):
        # The parent shows window rows 40..100: the widget's top 10 and bottom 30 points are cut off.
        layer, *_ = make_layer(window, parent=(100, 90, 800, 60))
        layer.show(_pixels(), opaque=True)
        assert layer._clip.frame == ((10, 300), (200, 60))
        assert layer._image.frame == ((0, -30), (200, 100))

    def test_hidden_when_the_widget_is_not_viewable(self, make_layer, window):
        layer, widget, *_ = make_layer(window)
        layer.show(_pixels(), opaque=True)
        widget.viewable = False
        widget.fire("<Unmap>")
        assert layer._clip.hidden

    def test_follows_the_widget_when_it_moves(self, make_layer, window):
        layer, widget, *_ = make_layer(window)
        layer.show(_pixels(), opaque=True)
        widget.rootx += 50
        widget.fire("<Configure>")
        assert layer._clip.frame == ((60, 270), (200, 100))

    def test_ancestor_unmap_hides_it(self, make_layer, window):
        layer, widget, mid, _top = make_layer(window)
        layer.show(_pixels(), opaque=True)
        widget.viewable = False
        mid.fire("<Unmap>")
        assert layer._clip.hidden

    def test_poll_catches_changes_no_event_reports(self, make_layer, window):
        layer, widget, *_ = make_layer(window)
        layer.show(_pixels(), opaque=True)
        widget.viewable = False
        _ms, poll = widget.afters[-1]
        poll()
        assert layer._clip.hidden

    def test_hide_and_show_again(self, make_layer, window):
        layer, *_ = make_layer(window)
        layer.show(_pixels(), opaque=True)
        layer.hide()
        assert layer._clip.hidden and not layer.showing
        layer.show(_pixels(), opaque=True)
        assert not layer._clip.hidden and layer.showing

    def test_showing_again_keeps_an_unchanged_placement(self, make_layer, window):
        layer, *_ = make_layer(window)
        layer.show(_pixels(), opaque=True)
        frames = []
        layer._clip.setFrame_ = frames.append
        layer.show(_pixels(), opaque=True)
        assert frames == [] and not layer._clip.hidden
        assert layer._image.contents == ("image", 3)

    def test_showing_again_follows_a_moved_widget(self, make_layer, window):
        layer, widget, *_ = make_layer(window)
        layer.show(_pixels(), opaque=True)
        widget.rootx += 5
        layer.show(_pixels(), opaque=True)
        assert layer._clip.frame == ((15, 270), (200, 100))

    def test_shows_again_after_destroy(self, make_layer, window):
        layer, *_ = make_layer(window)
        layer.show(_pixels(), opaque=True)
        layer.destroy()
        assert layer.show(_pixels(), opaque=True)
        assert not layer._clip.hidden
        assert layer._clip.frame == ((10, 270), (200, 100))

    def test_no_window_yet(self, make_layer):
        layer, *_ = make_layer(None)
        assert not layer.show(_pixels(), opaque=True)
        assert layer.backing_scale() == 1.0

    def test_window_change_updates_scale_and_tells_the_canvas(self, make_layer, window):
        layer, _widget, _mid, top = make_layer(window)
        changed = MagicMock()
        layer._on_window_change = changed
        layer.show(_pixels(), opaque=True)
        window.scale = 1.0
        top.fire("<Configure>")
        changed.assert_called_once_with()
        assert layer._image.contents_scale == 1.0


class TestBand:
    def test_band_in_widget_points(self, make_layer, window):
        layer, *_ = make_layer(window)
        layer.show(_pixels(), opaque=True)
        layer.show_band(5, 10, 50, 20)
        # y up inside the 100-point-high image: top edge at 10 -> bottom edge at 70.
        assert layer._band.frame == ((5, 70), (50, 20))
        assert layer._band.values["borderColor"] == "black"
        layer.hide_band()
        assert layer._band.hidden

    def test_no_band_while_not_showing(self, make_layer, window):
        layer, *_ = make_layer(window)
        layer.show_band(5, 10, 50, 20)
        assert layer._band is None


class TestDestroy:
    def test_removes_the_layer_and_its_bindings(self, make_layer, window):
        layer, widget, mid, top = make_layer(window)
        layer.show(_pixels(), opaque=True)
        clip = layer._clip
        widget.fire("<Destroy>")
        assert clip.removed
        assert not layer.showing
        for w in (widget, mid, top):
            assert not any(w.bindings.values())


class TestAvailability:
    def test_off_when_disabled(self, monkeypatch):
        monkeypatch.setattr(RD, "_enabled", False)
        assert not RD.retina_available(MagicMock())

    def test_off_on_other_platforms(self, monkeypatch):
        monkeypatch.setattr(RD, "_enabled", True)
        monkeypatch.setattr(RD.sys, "platform", "win32")
        assert not RD.retina_available(MagicMock())

    def test_off_with_tk_8(self, monkeypatch):
        monkeypatch.setattr(RD, "_enabled", True)
        monkeypatch.setattr(RD.sys, "platform", "darwin")
        widget = MagicMock()
        widget.tk.call.side_effect = lambda *a: "aqua" if a[1] == "windowingsystem" else "8.6.17"
        assert not RD.retina_available(widget)

    def test_set_enabled(self, monkeypatch):
        monkeypatch.setattr(RD, "_enabled", True)
        RD.set_enabled(False)
        assert RD._enabled is False

    @pytest.mark.skipif(sys.platform != "darwin", reason="macOS only")
    def test_native_pieces_load_on_macos(self):
        pytest.importorskip("AppKit")
        import tkinter as tk
        try:
            root = tk.Tk()
        except tk.TclError:
            pytest.skip("Tk display not available")
        root.withdraw()
        try:
            if int(str(root.tk.call("info", "patchlevel")).split(".")[0]) < 9:
                pytest.skip("Tk 9 only")
            RD._native.cache_clear()
            assert RD._native() is not None
        finally:
            root.destroy()


# ---------------------------------------------------------------------------
# HoldableFigureCanvasTkAgg with a Retina layer
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def tk_root():
    import tkinter as tk
    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip("Tk display not available (headless environment)")
    root.withdraw()
    yield root
    root.destroy()


class FakeRetinaLayer:
    def __init__(self, widget, on_window_change=None):
        self.scale = 2.0
        self.shown = []
        self.hidden = 0
        self.showing = False
        self.result = True

    def backing_scale(self):
        return self.scale

    def show(self, rgba, opaque):
        import numpy as np
        self.shown.append(np.asarray(rgba).shape)
        self.showing = self.result
        return self.result

    def hide(self):
        self.hidden += 1
        self.showing = False


@pytest.fixture
def retina_canvas(tk_root, monkeypatch):
    import iSLAT.Modules.Plotting.HoldableCanvas as HC
    monkeypatch.setattr(HC, "retina_available", lambda widget: True)
    monkeypatch.setattr(HC, "RetinaLayer", FakeRetinaLayer)
    fig = Figure(figsize=(3, 2), dpi=100)
    fig.add_subplot().plot([0, 1], [0, 1])
    canvas = HC.HoldableFigureCanvasTkAgg(fig, master=tk_root)
    widget = canvas.get_tk_widget()
    widget.configure(width=300, height=200)
    widget.pack()
    tk_root.update_idletasks()
    canvas._resize_figure_for_canvas_size(300, 200)
    yield canvas
    widget.destroy()


class TestRetinaCanvas:
    def test_renders_at_the_backing_scale(self, retina_canvas):
        retina_canvas._update_device_pixel_ratio()
        assert retina_canvas.device_pixel_ratio == 2.0
        assert retina_canvas.figure.dpi == 200
        retina_canvas._resize_figure_for_canvas_size(300, 200)
        assert tuple(retina_canvas.figure.bbox.size) == pytest.approx((600, 400))
        assert retina_canvas.figure.get_size_inches() == pytest.approx((3, 2))

    def test_frames_go_to_the_layer(self, retina_canvas, monkeypatch):
        import iSLAT.Modules.Plotting.HoldableCanvas as HC
        tk_blit = MagicMock()
        monkeypatch.setattr(HC._backend_tk, "blit", tk_blit)
        retina_canvas._update_device_pixel_ratio()
        retina_canvas._resize_figure_for_canvas_size(300, 200)
        retina_canvas.draw()
        assert retina_canvas.retina_layer.shown[-1] == (400, 600, 4)
        tk_blit.assert_not_called()

    def test_falls_back_to_tk_when_the_layer_cannot_show(self, retina_canvas, monkeypatch):
        import iSLAT.Modules.Plotting.HoldableCanvas as HC
        tk_blit = MagicMock()
        monkeypatch.setattr(HC._backend_tk, "blit", tk_blit)
        retina_canvas._update_device_pixel_ratio()
        retina_canvas.retina_layer.result = False
        retina_canvas.draw()
        assert retina_canvas.retina_layer.hidden
        tk_blit.assert_called()

    @staticmethod
    def _two_changed_axes(canvas):
        """Draw a three-axes figure, then change the data of two of them."""
        fig = canvas.figure
        fig.clear()
        lines = [fig.add_subplot(1, 3, i + 1).plot([0, 1], [0, 1])[0] for i in range(3)]
        # Apart enough that each axes keeps a cell of its own (a partial redraw).
        fig.subplots_adjust(left=0.1, right=0.95, wspace=1.0)
        canvas.draw()
        for line in lines[:2]:
            line.set_ydata([0.2, 0.8])
        assert sum(ax.stale for ax in fig.axes) == 2

    def test_partial_redraw_shows_the_frame_once(self, retina_canvas, monkeypatch):
        import iSLAT.Modules.Plotting.HoldableCanvas as HC
        tk_blit = MagicMock()
        monkeypatch.setattr(HC._backend_tk, "blit", tk_blit)
        retina_canvas._update_device_pixel_ratio()
        retina_canvas._resize_figure_for_canvas_size(300, 200)
        self._two_changed_axes(retina_canvas)
        shown = len(retina_canvas.retina_layer.shown)
        assert retina_canvas._draw_changed_axes_only()
        assert len(retina_canvas.retina_layer.shown) == shown + 1
        tk_blit.assert_not_called()

    def test_partial_redraw_without_retina_blits_each_box(self, retina_canvas, monkeypatch):
        import iSLAT.Modules.Plotting.HoldableCanvas as HC
        tk_blit = MagicMock()
        monkeypatch.setattr(HC._backend_tk, "blit", tk_blit)
        retina_canvas.retina_layer.scale = 1.0
        retina_canvas._update_device_pixel_ratio()
        self._two_changed_axes(retina_canvas)
        tk_blit.reset_mock()
        assert retina_canvas._draw_changed_axes_only()
        assert tk_blit.call_count == 2
        assert all(call.kwargs["bbox"] is not None for call in tk_blit.call_args_list)

    def test_non_retina_screen_draws_through_tk(self, retina_canvas, monkeypatch):
        import iSLAT.Modules.Plotting.HoldableCanvas as HC
        tk_blit = MagicMock()
        monkeypatch.setattr(HC._backend_tk, "blit", tk_blit)
        retina_canvas.retina_layer.scale = 1.0
        retina_canvas._update_device_pixel_ratio()
        retina_canvas.draw()
        assert retina_canvas.device_pixel_ratio == 1
        assert not retina_canvas.retina_layer.shown
        tk_blit.assert_called()

    def test_mouse_coordinates_are_figure_pixels(self, retina_canvas):
        retina_canvas._update_device_pixel_ratio()
        retina_canvas._resize_figure_for_canvas_size(300, 200)
        x, y = retina_canvas._event_mpl_coords(SimpleNamespace(x=10, y=20))
        assert (x, y) == pytest.approx((20, 400 - 40))

    def test_laid_out_check_compares_in_points(self, retina_canvas):
        retina_canvas._update_device_pixel_ratio()
        retina_canvas._resize_figure_for_canvas_size(300, 200)
        retina_canvas.hold_draws()
        widget = MagicMock()
        widget.winfo_exists.return_value = True
        widget.winfo_width.return_value, widget.winfo_height.return_value = 300, 200
        widget.winfo_ismapped.return_value = True
        retina_canvas.get_tk_widget = lambda: widget
        retina_canvas.release_draws = MagicMock()
        import time
        retina_canvas._release_when_laid_out(time.monotonic(), (300, 200))
        retina_canvas.release_draws.assert_called_once()


# ---------------------------------------------------------------------------
# Point / pixel conversions elsewhere
# ---------------------------------------------------------------------------


def test_toolbar_zoom_rectangle_goes_on_the_layer():
    from iSLAT.Modules.GUI.Widgets.iSLATToolbar import iSLATNavigationToolbar
    layer = MagicMock(showing=True)
    toolbar = SimpleNamespace(canvas=SimpleNamespace(
        retina_layer=layer, device_pixel_ratio=2.0,
        figure=SimpleNamespace(bbox=SimpleNamespace(height=1000))))
    iSLATNavigationToolbar.draw_rubberband(toolbar, None, 300, 500, 100, 300)
    layer.show_band.assert_called_once_with(50, 250, 100, 100)


def test_touchpad_pan_distance_is_scaled_to_figure_pixels():
    from iSLAT.Modules.GUI.TrackpadNavigation import TrackpadNavigator
    nav = TrackpadNavigator.__new__(TrackpadNavigator)
    nav.canvas = SimpleNamespace(device_pixel_ratio=2.0)
    nav.pan_enabled = nav.zoom_enabled = True
    nav._mpl_xy = lambda event: (5.0, 5.0)
    nav.pan_by_pixels = MagicMock(return_value=True)
    delta = (3 << 16) | (4 & 0xFFFF)  # dx = 3, dy = 4 points
    nav._on_touchpad_scroll(SimpleNamespace(delta=delta, state=0))
    nav.pan_by_pixels.assert_called_once_with(5.0, 5.0, 6.0, -8.0)


def test_popup_menu_converts_figure_pixels_to_points():
    from iSLAT.Modules.Plotting.OwnedCanvasMixin import popup_menu
    menu = MagicMock()
    widget = SimpleNamespace(winfo_rootx=lambda: 10, winfo_rooty=lambda: 20, winfo_height=lambda: 300)
    event = SimpleNamespace(x=100, y=50, canvas=SimpleNamespace(device_pixel_ratio=2.0))
    assert popup_menu(menu, widget, event)
    menu.tk_popup.assert_called_once_with(60, 20 + 275)


def test_main_view_right_click_menu_converts_figure_pixels_to_points():
    from iSLAT.Modules.GUI.InteractionHandler import InteractionHandler
    menu = MagicMock()
    widget = SimpleNamespace(winfo_rootx=lambda: 10, winfo_rooty=lambda: 20, winfo_height=lambda: 300)
    handler = InteractionHandler.__new__(InteractionHandler)
    handler.canvas = SimpleNamespace(get_tk_widget=lambda: widget)
    handler.plot_manager = SimpleNamespace(
        active_view=SimpleNamespace(build_context_menu=lambda event, w: menu))
    event = SimpleNamespace(x=100, y=50, canvas=SimpleNamespace(device_pixel_ratio=2.0))
    handler._on_right_click(event)
    menu.tk_popup.assert_called_once_with(60, 20 + 275)
