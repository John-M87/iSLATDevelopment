"""File-open dialog that needs only tkinter.

Kept out of the GUI package (whose import pulls in matplotlib and the whole
GUI) so the startup can show the spectrum dialog while the rest of iSLAT is
still being imported; see :mod:`iSLAT.startup`.
"""
import os
import platform
import tkinter as tk
from tkinter import filedialog


def activate_macos_app() -> None:
    """Bring this process to the front (``[NSApp activateIgnoringOtherApps:YES]``).

    Called through the Objective-C runtime with ctypes: importing PyObjC's
    AppKit for this costs ~0.1 s before the startup dialog can show.
    """
    import ctypes
    import ctypes.util

    objc = ctypes.CDLL(ctypes.util.find_library("objc"))
    ctypes.CDLL("/System/Library/Frameworks/AppKit.framework/AppKit")
    objc.objc_getClass.restype = objc.sel_registerName.restype = ctypes.c_void_p
    objc.objc_getClass.argtypes = objc.sel_registerName.argtypes = [ctypes.c_char_p]
    send_id = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)(("objc_msgSend", objc))
    send_bool = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_bool)(("objc_msgSend", objc))
    app = send_id(objc.objc_getClass(b"NSApplication"), objc.sel_registerName(b"sharedApplication"))
    if not app:
        raise OSError("NSApplication is not available")
    send_bool(app, objc.sel_registerName(b"activateIgnoringOtherApps:"), True)


def file_selector(title: str = None, filetypes=None, initialdir=None, use_abspath=True, allow_multiple=False):
    """Ask for one file (a path, ``""`` when cancelled) or several (a list).

    Without a Tk root (at startup) a hidden temporary root is made for the
    dialog and destroyed afterwards.
    """
    window_title = title if title else "Select File"
    if use_abspath and initialdir:
        initialdir = os.path.abspath(initialdir)
    elif initialdir is None:
        initialdir = os.getcwd()

    if filetypes is None:
        filetypes = [("All Files", "*.*")]
    elif isinstance(filetypes, str):
        filetypes = [(filetypes, "*.*")]

    # If no Tk root window exists yet (initial launch), create one and
    # bring the app to the foreground so the native file dialog is
    # visible and interactive on macOS.
    temp_root = None
    if tk._default_root is None:
        temp_root = tk.Tk()
        temp_root.withdraw()

    # On macOS, nudge the process to the foreground so the file
    # dialog is not hidden behind other application windows.
    if platform.system() == "Darwin":
        try:
            activate_macos_app()
        except Exception:
            # Objective-C runtime not usable — fall back to osascript
            try:
                import subprocess
                subprocess.Popen(
                    ["osascript", "-e",
                     'tell application "System Events" to set frontmost '
                     'of the first process whose unix id is '
                     + str(os.getpid()) + ' to true'],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
            except Exception:
                pass

    try:
        if allow_multiple:
            file_paths = filedialog.askopenfilenames(
                title=window_title,
                filetypes=filetypes,
                initialdir=initialdir,
            )
            return list(file_paths)

        return filedialog.askopenfilename(
            title=window_title,
            filetypes=filetypes,
            initialdir=initialdir,
        )
    finally:
        if temp_root is not None:
            temp_root.destroy()