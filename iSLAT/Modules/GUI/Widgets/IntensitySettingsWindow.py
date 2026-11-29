"""IntensitySettingsWindow — popout window for the intensity calculation settings.

Lets the user choose the method that turns each line's optical depth into its
intensity (curve of growth with or without line overlap, or the RADEX
``1 - e^-τ`` expression).  The choice applies to every molecule (through
:attr:`MoleculeDict.global_intensity_calculation_method`, which recalculates
the models and redraws the plots) and is saved in the user settings as the
default for future sessions.

It also sets the quadrature rule of the curve of growth integral (the number
of Gauss-Legendre points and the half width of the range, in Doppler widths;
see ``Intensity.set_quadrature``), saved as the user settings
``intensity_quadrature_points`` and ``intensity_quadrature_half_width``.

Usage
-----
    from iSLAT.Modules.GUI.Widgets.IntensitySettingsWindow import IntensitySettingsWindow
    IntensitySettingsWindow.open(parent_widget, islat_instance, theme)
"""
from __future__ import annotations

import tkinter as tk
import tkinter.ttk as ttk
from typing import Any

DEFAULT_METHOD = "curve_growth"


# ----------------------------------------------------------------------
# Logic (no Tk) - also used by the tests
# ----------------------------------------------------------------------
def available_methods() -> list[str]:
    """The intensity calculation methods the user can choose from."""
    from iSLAT.Modules.DataTypes.Intensity import Intensity
    return Intensity.available_strategies()


def describe_method(method: str):
    """``(display_name, description)`` of *method*."""
    from iSLAT.Modules.DataTypes.Intensity import Intensity
    return Intensity.describe_strategy(method)


def current_method(islat: Any) -> str:
    """The method currently in use (the molecules' global setting)."""
    mol_dict = getattr(islat, "molecules_dict", None)
    method = getattr(mol_dict, "global_intensity_calculation_method", None)
    if not method:
        settings = getattr(islat, "user_settings", None)
        if isinstance(settings, dict):
            method = settings.get("intensity_calculation_method")
    return str(method or DEFAULT_METHOD)


def apply_intensity_method(islat: Any, method: str, save: bool = True) -> bool:
    """Use *method* for every molecule's intensity calculation.

    Sets :attr:`MoleculeDict.global_intensity_calculation_method` (which
    recalculates the models and notifies the plots) when the global setting
    or any molecule differs from *method*, and stores *method* in the user
    settings (saved to disk when *save*).

    Returns ``True`` when the models were recalculated.

    Raises
    ------
    ValueError
        If *method* is not a registered intensity calculation method.
    """
    method = str(method)
    if method not in available_methods():
        raise ValueError(
            f"Unknown intensity method {method!r}; "
            f"choose one of: {', '.join(available_methods())}."
        )

    changed = False
    mol_dict = getattr(islat, "molecules_dict", None)
    if mol_dict is not None:
        molecules = list(mol_dict.values()) if hasattr(mol_dict, "values") else []
        stale = (
            getattr(mol_dict, "global_intensity_calculation_method", None) != method
            or any(getattr(mol, "intensity_calculation_method", method) != method for mol in molecules)
        )
        if stale:
            mol_dict.global_intensity_calculation_method = method
            changed = True

    settings = getattr(islat, "user_settings", None)
    if isinstance(settings, dict):
        import iSLAT.Modules.FileHandling.iSLATFileHandling as ifh
        settings[ifh.INTENSITY_METHOD_SETTING_KEY] = method
        settings["intensity_calculation_method"] = method
        if save:
            _save_settings(settings, "the intensity calculation method")
    return changed


def _save_settings(settings: dict, what: str) -> None:
    import iSLAT.Modules.FileHandling.iSLATFileHandling as ifh
    try:
        ifh.save_user_settings(settings)
    except Exception as exc:
        print(f"Could not save {what}: {exc}")


def current_quadrature() -> tuple[int, float]:
    """The quadrature rule in use: ``(points, half_width)``."""
    from iSLAT.Modules.DataTypes.Intensity import Intensity
    return Intensity.quadrature()


def default_quadrature() -> tuple[int, float]:
    """The default quadrature rule: ``(points, half_width)``."""
    from iSLAT.Modules.DataTypes.Intensity import Intensity
    return Intensity.DEFAULT_QUADRATURE_POINTS, Intensity.DEFAULT_QUADRATURE_HALF_WIDTH


def parse_quadrature(points: Any, half_width: Any) -> tuple[int, float]:
    """``(points, half_width)`` from user input (text or numbers).

    Raises
    ------
    ValueError
        If *points* is not a whole number of at least 2, or *half_width* not
        a number above 0.
    """
    from iSLAT.Modules.DataTypes.Intensity import Intensity
    if isinstance(points, str):
        text = points.strip()
        try:
            points = int(text)
        except ValueError:
            try:
                points = float(text)
            except ValueError:
                raise ValueError(f"Points must be a whole number, 2 or more (got {text!r}).") from None
    if isinstance(half_width, str):
        text = half_width.strip()
        try:
            half_width = float(text)
        except ValueError:
            raise ValueError(f"Half width must be a number above 0 (got {text!r}).") from None
    try:
        points = Intensity._check_quadrature_points(points)
    except ValueError:
        raise ValueError(f"Points must be a whole number, 2 or more (got {points!r}).") from None
    try:
        half_width = Intensity._check_quadrature_half_width(half_width)
    except ValueError:
        raise ValueError(f"Half width must be a number above 0 (got {half_width!r}).") from None
    return points, half_width


def apply_quadrature(islat: Any, points: Any, half_width: Any, save: bool = True,
                     notify: bool = True) -> bool:
    """Use a Gauss-Legendre rule of *points* nodes on plus or minus *half_width* Doppler widths.

    Sets :meth:`Intensity.set_quadrature`.  When the rule changed, every
    molecule's cached intensities and spectra are cleared (they recompute
    with the new rule when next needed) and, when *notify*, the plots are
    told through the global parameter callbacks (parameter name
    ``"intensity_quadrature"``), which redraws them.  The rule is stored in
    the user settings (saved to disk when *save*) either way.

    Returns ``True`` when the rule changed.

    Raises
    ------
    ValueError
        If the values are not a valid rule (see :func:`parse_quadrature`);
        nothing is changed then.
    """
    from iSLAT.Modules.DataTypes.Intensity import (
        QUADRATURE_HALF_WIDTH_SETTING_KEY,
        QUADRATURE_POINTS_SETTING_KEY,
        Intensity,
    )
    points, half_width = parse_quadrature(points, half_width)
    old = Intensity.quadrature()
    changed = (points, half_width) != old
    if changed:
        Intensity.set_quadrature(points, half_width)
        mol_dict = getattr(islat, "molecules_dict", None)
        if mol_dict is not None:
            for mol in (list(mol_dict.values()) if hasattr(mol_dict, "values") else []):
                if hasattr(mol, "clear_all_caches"):
                    mol.clear_all_caches()
            if hasattr(mol_dict, "invalidate_summed_flux_cache"):
                mol_dict.invalidate_summed_flux_cache()
            if notify and hasattr(mol_dict, "_notify_global_parameter_change"):
                mol_dict._notify_global_parameter_change("intensity_quadrature", old, (points, half_width))

    settings = getattr(islat, "user_settings", None)
    if isinstance(settings, dict):
        settings[QUADRATURE_POINTS_SETTING_KEY] = points
        settings[QUADRATURE_HALF_WIDTH_SETTING_KEY] = half_width
        if save:
            _save_settings(settings, "the intensity quadrature")
    return changed


# ----------------------------------------------------------------------
# Window
# ----------------------------------------------------------------------
class IntensitySettingsWindow:
    """Singleton popout window for choosing the intensity calculation method."""

    # Class-level registry: one window per (islat instance id)
    _instances: dict[int, IntensitySettingsWindow] = {}

    @classmethod
    def open(
        cls,
        parent: tk.Widget,
        islat: Any,
        theme: dict[str, Any] | None = None,
    ) -> IntensitySettingsWindow:
        """Open (or raise) the intensity settings window for *islat*."""
        key = id(islat)
        existing = cls._instances.get(key)
        if existing is not None:
            try:
                if existing._win.winfo_exists():
                    existing._method_var.set(current_method(islat))
                    existing._set_quadrature_fields(*current_quadrature())
                    existing._win.lift()
                    existing._win.focus_force()
                    return existing
            except Exception:
                pass
            del cls._instances[key]

        instance = cls(parent, islat, theme or {})
        cls._instances[key] = instance
        return instance

    def __init__(self, parent: tk.Widget, islat: Any, theme: dict[str, Any]) -> None:
        self._islat = islat
        self._theme = theme

        self._win = tk.Toplevel(parent)
        self._win.title("Intensity Settings")
        self._win.resizable(False, False)
        self._win.protocol("WM_DELETE_WINDOW", self._on_close)

        self._method_var = tk.StringVar(master=self._win, value=current_method(islat))
        self._points_var = tk.StringVar(master=self._win)
        self._half_width_var = tk.StringVar(master=self._win)
        self._set_quadrature_fields(*current_quadrature())
        self._build_ui()

        # Centre on the screen.
        self._win.update_idletasks()
        x = self._win.winfo_screenwidth() // 2 - self._win.winfo_width() // 2
        y = self._win.winfo_screenheight() // 2 - self._win.winfo_height() // 2
        self._win.geometry(f"+{x}+{y}")

    # ------------------------------------------------------------------
    def _build_ui(self) -> None:
        content = ttk.Frame(self._win)
        content.pack(fill="both", expand=True, padx=12, pady=12)

        methods_frame = ttk.LabelFrame(content, text="Method")
        methods_frame.pack(fill="x")
        self._method_buttons: dict[str, ttk.Radiobutton] = {}
        row = 0
        for method in available_methods():
            name, description = describe_method(method)
            button = ttk.Radiobutton(methods_frame, text=name, value=method, variable=self._method_var)
            button.grid(row=row, column=0, sticky="w", padx=6, pady=(6, 0))
            self._method_buttons[method] = button
            row += 1
            if description:
                ttk.Label(methods_frame, text=description, wraplength=380, foreground="gray").grid(
                    row=row, column=0, sticky="w", padx=(26, 6), pady=(0, 2),
                )
                row += 1

        quad_frame = ttk.LabelFrame(content, text="Curve of growth integration")
        quad_frame.pack(fill="x", pady=(8, 0))
        ttk.Label(quad_frame, text="Points:").grid(row=0, column=0, sticky="w", padx=6, pady=(6, 2))
        self._points_entry = ttk.Spinbox(
            quad_frame, from_=2, to=200, increment=1, width=8, textvariable=self._points_var,
        )
        self._points_entry.grid(row=0, column=1, sticky="w", padx=6, pady=(6, 2))
        ttk.Label(quad_frame, text="Half width (Doppler widths):").grid(row=1, column=0, sticky="w", padx=6, pady=2)
        self._half_width_entry = ttk.Spinbox(
            quad_frame, from_=0.5, to=50.0, increment=0.5, width=8, textvariable=self._half_width_var,
        )
        self._half_width_entry.grid(row=1, column=1, sticky="w", padx=6, pady=2)
        defaults = default_quadrature()
        ttk.Button(quad_frame, text="Defaults", command=lambda: self._set_quadrature_fields(*defaults)).grid(
            row=0, column=2, rowspan=2, sticky="e", padx=6,
        )
        quad_frame.grid_columnconfigure(2, weight=1)
        ttk.Label(
            quad_frame,
            text=(
                "More points are more accurate for optically thick lines, but slower. "
                f"Defaults: {defaults[0]} points, half width {defaults[1]:g}."
            ),
            wraplength=380, foreground="gray",
        ).grid(row=2, column=0, columnspan=3, sticky="w", padx=6, pady=(2, 6))

        ttk.Label(
            content,
            text="Applies to all molecules and is saved for future sessions.",
            wraplength=400,
        ).pack(anchor="w", pady=(8, 8))

        buttons = ttk.Frame(content)
        buttons.pack(anchor="e")
        ttk.Button(buttons, text="Apply", command=self._on_apply).pack(side="right", padx=(4, 0))
        ttk.Button(buttons, text="Cancel", command=self._on_close).pack(side="right", padx=4)

    # ------------------------------------------------------------------
    def _set_quadrature_fields(self, points: int, half_width: float) -> None:
        self._points_var.set(str(points))
        self._half_width_var.set(f"{half_width:g}")

    def _on_apply(self) -> None:
        method = self._method_var.get()
        try:
            # Check the rule first, so invalid input changes nothing.
            points, half_width = parse_quadrature(self._points_var.get(), self._half_width_var.get())
            if method not in available_methods():
                raise ValueError(
                    f"Unknown intensity method {method!r}; "
                    f"choose one of: {', '.join(available_methods())}."
                )
        except ValueError as exc:
            self._report(str(exc))
            return
        try:
            self._win.config(cursor="watch")
            self._win.update_idletasks()
            method_will_change = method != current_method(self._islat)
            # A method change recalculates and redraws everything itself, so
            # the rule change then skips its own redraw.
            quad_changed = apply_quadrature(self._islat, points, half_width, save=False,
                                            notify=not method_will_change)
            changed = apply_intensity_method(self._islat, method, save=False)
            settings = getattr(self._islat, "user_settings", None)
            if isinstance(settings, dict):
                _save_settings(settings, "the intensity settings")
        except ValueError as exc:
            self._report(str(exc))
            return
        finally:
            try:
                self._win.config(cursor="")
            except tk.TclError:
                pass
        name = describe_method(method)[0]
        self._report(
            f"Intensity method: {name}" + ("" if changed else " (unchanged)")
            + f". Integration: {points} points, half width {half_width:g}"
            + ("" if quad_changed else " (unchanged)")
        )
        self._on_close()

    def _report(self, message: str) -> None:
        data_field = getattr(getattr(self._islat, "GUI", None), "data_field", None)
        if data_field is not None and hasattr(data_field, "insert_text"):
            data_field.insert_text(message)
        else:
            print(message)

    def _on_close(self) -> None:
        IntensitySettingsWindow._instances.pop(id(self._islat), None)
        try:
            self._win.destroy()
        except Exception:
            pass
