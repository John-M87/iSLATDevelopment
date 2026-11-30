"""
RetinaDisplay - sharp matplotlib plots on macOS Retina screens.

Tk shows a photo image at one pixel per point, so on a Retina screen macOS
scales a TkAgg figure up and the plots look soft.  :class:`RetinaLayer`
shows the figure, rendered at the screen's backing scale, in a Core
Animation layer laid over the Tk canvas widget.  The widget underneath still
gets every mouse and key event; only the picture comes from the layer.

Needs macOS, Tk 9 and PyObjC (the ``macos`` extra).  Without them, or with
the ``retina_plots`` user setting off, :func:`retina_available` is ``False``
and canvases draw through Tk as before.
"""
from __future__ import annotations

import contextlib
import ctypes
import ctypes.util
import functools
import os
import sys
import tkinter as tk
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

__all__ = ["RetinaLayer", "retina_available", "set_enabled"]

_enabled = True

# CGImage bitmap info: RGBA bytes, alpha ignored / straight alpha.
_ALPHA_NONE_SKIP_LAST = 5
_ALPHA_LAST = 3
#: How often (ms) a shown layer re-checks the widget's place and visibility,
#: for changes no event reports (e.g. an ancestor being unpacked).
SYNC_POLL_MS = 250


def set_enabled(enabled: bool) -> None:
    """Turn Retina plots on or off for canvases created from now on."""
    global _enabled
    _enabled = bool(enabled)


def retina_available(widget: tk.Misc) -> bool:
    """Whether *widget*'s figure can be shown through a :class:`RetinaLayer`."""
    if not _enabled or sys.platform != "darwin":
        return False
    try:
        if widget.tk.call("tk", "windowingsystem") != "aqua":
            return False
        if int(str(widget.tk.call("info", "patchlevel")).split(".")[0]) < 9:
            return False  # only verified with Tk 9's layer-backed windows
    except (tk.TclError, ValueError):
        return False
    return _native() is not None


@functools.cache
def _native() -> SimpleNamespace | None:
    """PyObjC classes and CoreGraphics / Tk functions, or ``None`` when unavailable."""
    try:
        import AppKit  # noqa: F401  (loads QuartzCore)
        import objc
    except ImportError:
        return None
    tk_window = _find_tk_function("Tk_MacOSXGetNSWindowForDrawable")
    cg_path, cf_path = ctypes.util.find_library("CoreGraphics"), ctypes.util.find_library("CoreFoundation")
    if tk_window is None or not cg_path or not cf_path:
        return None
    try:
        cg, cf = ctypes.CDLL(cg_path), ctypes.CDLL(cf_path)
        vp, sz = ctypes.c_void_p, ctypes.c_size_t
        tk_window.restype, tk_window.argtypes = vp, [vp]
        cf.CFDataCreate.restype, cf.CFDataCreate.argtypes = vp, [vp, vp, ctypes.c_long]
        cf.CFRelease.argtypes = [vp]
        cg.CGDataProviderCreateWithCFData.restype = vp
        cg.CGDataProviderCreateWithCFData.argtypes = [vp]
        cg.CGDataProviderRelease.argtypes = [vp]
        cg.CGColorSpaceCreateWithName.restype, cg.CGColorSpaceCreateWithName.argtypes = vp, [vp]
        cg.CGImageCreate.restype = vp
        cg.CGImageCreate.argtypes = [sz, sz, sz, sz, sz, vp, ctypes.c_uint32, vp, vp, ctypes.c_bool, ctypes.c_int]
        cg.CGImageRelease.argtypes = [vp]
        cg.CGColorCreateSRGB.restype = vp
        cg.CGColorCreateSRGB.argtypes = [ctypes.c_double] * 4
        srgb = cg.CGColorSpaceCreateWithName(vp.in_dll(cg, "kCGColorSpaceSRGB"))
        return SimpleNamespace(
            objc=objc, cg=cg, cf=cf, tk_window=tk_window, srgb=srgb,
            CALayer=objc.lookUpClass("CALayer"),
            CATransaction=objc.lookUpClass("CATransaction"),
            band_color=objc.objc_object(c_void_p=cg.CGColorCreateSRGB(0.0, 0.0, 0.0, 1.0)),
        )
    except (AttributeError, ValueError, objc.error):
        return None


def _find_tk_function(name: str) -> Any:
    """*name* from the Tk library tkinter loaded (found through the loaded images)."""
    libc = ctypes.CDLL(None)
    try:
        libc._dyld_image_count.restype = ctypes.c_uint32
        libc._dyld_get_image_name.restype = ctypes.c_char_p
        libc._dyld_get_image_name.argtypes = [ctypes.c_uint32]
        images = [libc._dyld_get_image_name(i) for i in range(libc._dyld_image_count())]
    except AttributeError:
        return None
    for image in images:
        path = os.fsdecode(image or b"")
        base = os.path.basename(path).lower()
        if not (base.startswith(("_tkinter", "libtk", "libtcl")) or base == "tk"):
            continue
        with contextlib.suppress(OSError, AttributeError):
            return getattr(ctypes.CDLL(path), name)
    return None


@contextlib.contextmanager
def _no_animation(native: SimpleNamespace):
    """Apply layer changes at once (layers otherwise animate them)."""
    native.CATransaction.begin()
    native.CATransaction.setDisableActions_(True)
    try:
        yield
    finally:
        native.CATransaction.commit()


class RetinaLayer:
    """A Core Animation layer that shows a figure's pixels over a Tk widget.

    The layer sits in the widget's window, clipped to the part of the widget
    its ancestors leave visible, and hides when the widget is not viewable.
    *on_window_change* runs when the widget is mapped or its window is
    configured (e.g. moved to a screen with another backing scale).
    """

    def __init__(self, widget: tk.Misc, on_window_change: Callable[[], Any] | None = None) -> None:
        self._widget = widget
        self._native = _native()
        self._on_window_change = on_window_change
        self._clip: Any = None    # visible part of the widget
        self._image: Any = None   # the figure, at the widget's full size
        self._band: Any = None    # toolbar zoom rectangle
        self._showing = False
        self._last_geometry: Any = None
        self._poll_id: str | None = None
        self._bound: list[tuple[tk.Misc, str, str]] = []
        self._bind(widget, "<Configure>", lambda _e: self.sync())
        self._bind(widget, "<Map>", lambda _e: self._window_changed())
        self._bind(widget, "<Unmap>", lambda _e: self.sync())
        self._bind(widget, "<Destroy>", self._on_destroy)
        top = widget.winfo_toplevel()
        ancestor = widget.master
        while ancestor is not None and ancestor is not top:
            for sequence in ("<Map>", "<Unmap>", "<Configure>"):
                self._bind(ancestor, sequence, lambda _e: self.sync())
            ancestor = ancestor.master
        self._bind(top, "<Configure>", self._on_toplevel_configure)

    # -- state ---------------------------------------------------------
    @property
    def showing(self) -> bool:
        return self._showing

    def backing_scale(self) -> float:
        """Pixels per point of the widget's window (1.0 before the window exists)."""
        window = self._window()
        try:
            return float(window.backingScaleFactor()) if window is not None else 1.0
        except Exception:
            return 1.0

    # -- showing -------------------------------------------------------
    def show(self, rgba: Any, opaque: bool) -> bool:
        """Show the RGBA pixel buffer *rgba* (rows top first); ``False`` if it could not be."""
        native = self._native
        if native is None or self._window() is None:
            return False
        import numpy as np
        pixels = np.ascontiguousarray(np.asarray(rgba))
        height, width = pixels.shape[:2]
        if not (width and height):
            return False
        cf, cg = native.cf, native.cg
        data = cf.CFDataCreate(None, pixels.ctypes.data, pixels.nbytes)
        provider = cg.CGDataProviderCreateWithCFData(data)
        image = cg.CGImageCreate(width, height, 8, 32, width * 4, native.srgb,
                                 _ALPHA_NONE_SKIP_LAST if opaque else _ALPHA_LAST,
                                 provider, None, False, 0)
        cg.CGDataProviderRelease(provider)
        cf.CFRelease(data)
        if not image:
            return False
        was_showing = self._showing
        try:
            if not self._ensure_layers():
                return False
            with _no_animation(native):
                self._image.setContents_(native.objc.objc_object(c_void_p=image))
            self._showing = True
        finally:
            cg.CGImageRelease(image)
        if not was_showing:
            # Place and unhide the layer even if the widget's geometry matches
            # the last placement (e.g. new layers after destroy()).  While it is
            # showing, sync() only needs to act when the geometry changed.
            self._last_geometry = None
        self.sync()
        self._schedule_poll()
        return True

    def hide(self) -> None:
        """Stop covering the widget (Tk's own drawing shows again)."""
        self._showing = False
        if self._clip is not None:
            with _no_animation(self._native):
                self._clip.setHidden_(True)
        self._last_geometry = None

    def show_band(self, x: float, y: float, width: float, height: float) -> None:
        """Show the zoom rectangle at (*x*, *y*) (widget points, y down)."""
        if self._clip is None or not self._showing:
            return
        native = self._native
        with _no_animation(native):
            if self._band is None:
                self._band = native.CALayer.layer()
                self._band.setBorderWidth_(1.0)
                self._band.setValue_forKey_(native.band_color, "borderColor")
                self._image.addSublayer_(self._band)
            bounds = self._image.bounds()
            flipped = bool(self._image.isGeometryFlipped()) or self._view_flipped()
            by = y if flipped else bounds.size.height - y - height
            self._band.setFrame_(((x, by), (width, height)))
            self._band.setHidden_(False)

    def hide_band(self) -> None:
        if self._band is not None:
            with _no_animation(self._native):
                self._band.setHidden_(True)

    # -- placement -----------------------------------------------------
    def sync(self) -> None:
        """Place the layer over the widget's visible part, or hide it."""
        if self._clip is None:
            return
        geometry = self._geometry() if self._showing else None
        if geometry == self._last_geometry:
            return
        self._last_geometry = geometry
        with _no_animation(self._native):
            if geometry is None:
                self._clip.setHidden_(True)
                return
            (x, y, width, height), (vx0, vy0, vx1, vy1), view_height = geometry
            if self._view_flipped():
                self._clip.setFrame_(((vx0, vy0), (vx1 - vx0, vy1 - vy0)))
                self._image.setFrame_(((x - vx0, y - vy0), (width, height)))
            else:
                self._clip.setFrame_(((vx0, view_height - vy1), (vx1 - vx0, vy1 - vy0)))
                self._image.setFrame_(((x - vx0, vy1 - (y + height)), (width, height)))
            self._clip.setHidden_(False)

    def _geometry(self) -> Any:
        """Widget rect, its visible part (toplevel points, y down) and the view height; ``None`` if hidden."""
        widget = self._widget
        try:
            if not widget.winfo_viewable():
                return None
            top = widget.winfo_toplevel()
            tx, ty = top.winfo_rootx(), top.winfo_rooty()
            x, y = widget.winfo_rootx() - tx, widget.winfo_rooty() - ty
            width, height = widget.winfo_width(), widget.winfo_height()
            vx0, vy0, vx1, vy1 = x, y, x + width, y + height
            ancestor = widget.master
            while ancestor is not None and ancestor is not top:
                ax, ay = ancestor.winfo_rootx() - tx, ancestor.winfo_rooty() - ty
                vx0, vy0 = max(vx0, ax), max(vy0, ay)
                vx1 = min(vx1, ax + ancestor.winfo_width())
                vy1 = min(vy1, ay + ancestor.winfo_height())
                ancestor = ancestor.master
        except tk.TclError:
            return None
        if vx1 <= vx0 or vy1 <= vy0:
            return None
        window = self._window()
        if window is None:
            return None
        view_height = float(window.contentView().frame().size.height)
        return (x, y, width, height), (vx0, vy0, vx1, vy1), view_height

    def _ensure_layers(self) -> bool:
        if self._clip is not None:
            return True
        window = self._window()
        if window is None:
            return False
        view = window.contentView()
        root_layer = view.layer()
        if root_layer is None:
            return False
        native = self._native
        with _no_animation(native):
            self._clip = native.CALayer.layer()
            self._clip.setMasksToBounds_(True)
            self._clip.setHidden_(True)
            self._image = native.CALayer.layer()
            self._image.setContentsScale_(self.backing_scale())
            self._clip.addSublayer_(self._image)
            root_layer.addSublayer_(self._clip)
        return True

    def _view_flipped(self) -> bool:
        window = self._window()
        return bool(window is not None and window.contentView().isFlipped())

    def _window(self) -> Any:
        native = self._native
        if native is None:
            return None
        try:
            pointer = native.tk_window(self._widget.winfo_id())
        except tk.TclError:
            return None
        return native.objc.objc_object(c_void_p=pointer) if pointer else None

    # -- events --------------------------------------------------------
    def _window_changed(self) -> None:
        if self._image is not None:
            with _no_animation(self._native):
                self._image.setContentsScale_(self.backing_scale())
        if self._on_window_change is not None:
            self._on_window_change()
        self.sync()

    def _on_toplevel_configure(self, event: Any) -> None:
        if event.widget is self._widget.winfo_toplevel():
            self._window_changed()
        else:
            self.sync()

    def _schedule_poll(self) -> None:
        if self._poll_id is None:
            with contextlib.suppress(tk.TclError):
                self._poll_id = self._widget.after(SYNC_POLL_MS, self._poll)

    def _poll(self) -> None:
        self._poll_id = None
        if self._showing:
            self.sync()
            self._schedule_poll()

    def _bind(self, widget: tk.Misc, sequence: str, callback: Callable[[Any], Any]) -> None:
        with contextlib.suppress(tk.TclError):
            self._bound.append((widget, sequence, widget.bind(sequence, callback, add="+")))

    def _on_destroy(self, event: Any) -> None:
        if event.widget is self._widget:
            self.destroy()

    def destroy(self) -> None:
        """Remove the layer and the event bindings."""
        self._showing = False
        if self._poll_id is not None:
            with contextlib.suppress(tk.TclError):
                self._widget.after_cancel(self._poll_id)
            self._poll_id = None
        if self._clip is not None:
            with _no_animation(self._native):
                self._clip.removeFromSuperlayer()
            self._clip = self._image = self._band = None
        for widget, sequence, funcid in self._bound:
            with contextlib.suppress(tk.TclError):
                _unbind(widget, sequence, funcid)
        self._bound.clear()


def _unbind(widget: tk.Misc, sequence: str, funcid: str) -> None:
    """Remove one ``bind(..., add="+")`` binding, keeping the widget's others."""
    script = widget.bind(sequence)
    kept = "\n".join(line for line in script.split("\n") if funcid not in line)
    widget.bind(sequence, kept)
    with contextlib.suppress(tk.TclError):
        widget.deletecommand(funcid)
