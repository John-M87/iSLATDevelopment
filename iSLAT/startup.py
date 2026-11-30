"""Application start: the spectrum file dialog opens while iSLAT is still being imported.

Both ``iSLAT-launch.py`` and the ``islat`` console script start here.
"""
import contextlib
import json
import os
import platform
import sys
import threading
from collections.abc import Callable, Iterable

#: Modules imported on the background thread: everything the startup needs
#: after the dialog (the iSLAT class, the plotting package, the GUI).
HEAVY_MODULES = (
    "iSLAT.iSLATClass",
    "iSLAT.Modules.Plotting",
    "iSLAT.Modules.GUI",
    "iSLAT.Modules.Plotting.MainPlot",
)

SPECTRUM_DIALOG_TITLE = "Choose Spectrum Data File"

_dpi_awareness_done = False

def enable_windows_dpi_awareness() -> None:
    """Make the process DPI aware on Windows (per-monitor, else system); once, before any window exists.

    Windows decides how a window is scaled when it is created, so this runs
    before the first Tk window (the startup dialog).  Elsewhere a no-op.
    """
    global _dpi_awareness_done
    if _dpi_awareness_done or platform.system() != "Windows":
        return
    _dpi_awareness_done = True
    try:
        import ctypes
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(2)  # PROCESS_PER_MONITOR_DPI_AWARE
        except Exception:
            try:
                ctypes.windll.shcore.SetProcessDpiAwareness(1)  # PROCESS_SYSTEM_DPI_AWARE
            except Exception:
                ctypes.windll.user32.SetProcessDPIAware()
    except Exception:
        pass

def warm_text_rendering() -> None:
    """Fill matplotlib's font lookup and mathtext caches (~0.2 s of the first draw otherwise)."""
    import matplotlib
    from matplotlib.backends.backend_agg import RendererAgg
    from matplotlib.font_manager import FontProperties

    rc = matplotlib.rcParams
    renderer = RendererAgg(16, 16, rc["figure.dpi"])
    sizes = {FontProperties(size=rc[key]).get_size_in_points()
             for key in ("font.size", "axes.titlesize", "axes.labelsize", "legend.fontsize",
                         "xtick.labelsize", "ytick.labelsize")}
    for size in sorted(sizes):
        prop = FontProperties(size=size)
        renderer.get_text_width_height_descent("x", prop, ismath=False)
        renderer.get_text_width_height_descent("$x_2$", prop, ismath=True)

def warm_retina_display() -> None:
    """Load PyObjC for the Retina plot layer (~0.1 s in the plot's constructor otherwise; macOS)."""
    if sys.platform != "darwin" or "_tkinter" not in sys.modules:
        return  # _native() looks up Tk's library, so tkinter must be loaded first
    from iSLAT.Modules.Plotting.RetinaDisplay import _native
    _native()

def warm_up_startup() -> None:
    """The import thread's warm-up steps; each one that fails is skipped."""
    for step in (warm_text_rendering, warm_retina_display):
        with contextlib.suppress(Exception):
            step()


class BackgroundImports:
    """Import *modules* on a daemon thread; :meth:`wait` joins it and re-raises an import error.

    *warm_up* runs on the same thread after successful imports; its errors are ignored.
    """

    def __init__(self, modules: Iterable[str] = HEAVY_MODULES, warm_up: Callable[[], None] | None = None):
        self.modules = tuple(modules)
        self.warm_up = warm_up
        self.error: BaseException | None = None
        self._thread = threading.Thread(target=self._run, name="iSLAT-imports", daemon=True)

    def start(self) -> "BackgroundImports":
        self._thread.start()
        return self

    def _run(self) -> None:
        import importlib
        try:
            for name in self.modules:
                importlib.import_module(name)
        except BaseException as exc:  # re-raised on the main thread by wait()
            self.error = exc
            return
        if self.warm_up is not None:
            with contextlib.suppress(Exception):
                self.warm_up()

    def wait(self) -> None:
        self._thread.join()
        if self.error is not None:
            raise self.error

def configured_default_spectrum() -> str | None:
    """The ``default_spectra_file_to_load`` user setting, read without loading iSLAT.

    Read from UserSettings.json, or DefaultUserSettings.json when there is no
    user file yet (as the settings loader does).  Only decides whether the
    startup shows the dialog: when it does not, iSLAT reads the settings
    properly and still asks for a file itself if none is configured.
    """
    from iSLAT.Modules.FileHandling import (
        default_user_settings_file_name,
        user_configuration_file_name,
        user_configuration_file_path,
    )
    user_file = os.path.join(user_configuration_file_path, user_configuration_file_name)
    settings_file = user_file if os.path.exists(user_file) else \
        os.path.join(user_configuration_file_path, default_user_settings_file_name)
    try:
        with open(settings_file) as fh:
            return json.load(fh).get("default_spectra_file_to_load") or None
    except (OSError, ValueError, AttributeError):
        return None

def print_banner() -> None:
    from iSLAT import __version__
    print("\n" + "=" * 60)
    print(f"iSLAT {__version__} - interactive Spectral-Line Analysis Tool")
    print("=" * 60)
    print("\n" + "=" * 60)
    print("Please select a spectrum file to load.")
    print("=" * 60)

def hidden_tk_root():
    """A withdrawn Tk root for the startup dialog; the GUI later uses it as its main window."""
    import tkinter as tk
    root = tk.Tk()
    root.withdraw()
    return root

def main() -> None:
    """Start iSLAT: dialog first, imports in the background, then the GUI."""
    enable_windows_dpi_awareness()
    print_banner()
    # Everything the main thread needs before the dialog is imported now,
    # before the import thread starts, so the two never import a module at once.
    from iSLAT.Modules.FileHandling import example_data_folder_path
    from iSLAT.Modules.FileHandling.file_dialogs import file_selector

    imports = BackgroundImports(warm_up=warm_up_startup).start()

    # The GUI's main window, made while the imports run (also with a default
    # spectrum): Tk initialisation costs 0.2-0.3 s, and a root mapped for the
    # first time inside the main loop holds up Tk's timers while it appears.
    tk_root = hidden_tk_root()
    spectrum_file = None
    if configured_default_spectrum() is None:
        spectrum_file = file_selector(title=SPECTRUM_DIALOG_TITLE, initialdir=example_data_folder_path)
        if not spectrum_file:
            print("No spectrum selected. Exiting...")
            tk_root.destroy()
            sys.exit(0)

    imports.wait()
    from iSLAT.iSLATClass import iSLAT
    app = iSLAT()
    app.run(spectrum_file=spectrum_file, show_banner=False, tk_root=tk_root)