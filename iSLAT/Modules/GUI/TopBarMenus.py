"""The top bar's menus and toggle buttons as data: labels, keyboard actions and tooltips.

TopBar builds its menus from these entries and the documentation lists them, so both always agree.
No iSLAT or Tk imports: the docs build loads this file on its own.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class MenuEntry:
    """One menu entry or top-bar button.

    *action* is a KeyBindings action ID: its key is added to the label and its description is the
    tooltip unless *tip* is given (*key_in_tip* also adds the key to the tooltip). *command* is the
    TopBar method a plain entry runs. Check-buttons and cascades are wired in TopBar by *id*.
    """

    label: str = ""
    command: str = ""
    action: str = ""
    tip: str = ""
    key_in_tip: bool = False
    kind: str = "command"  # "command", "check", "cascade", "views" (the view list) or "separator"
    id: str = ""


@dataclass(frozen=True)
class TopMenu:
    """A drop-down menu of the top bar."""

    title: str
    entries: tuple[MenuEntry, ...]


SEPARATOR = MenuEntry(kind="separator")

#: The cascade that syncs the Y axis to the data (built by YAxisDataSync.add_y_data_sync_menu).
Y_DATA_SYNC_MENU_LABEL = "Sync Y to Data Min/Max"
Y_DATA_SYNC_MENU_TIP = (
    "Auto-scale the Y axis to the exact\n"
    "min / max of the observed data\n"
    "(no extra headroom), over the whole\n"
    "spectrum, the visible range, or\n"
    "each panel's own range.\n"
    "Choosing a range turns auto-scale on."
)

#: Saving, loading and importing parameter files: the end of the Manage Models menu.
PARAMETER_FILE_ENTRIES = (
    MenuEntry("Save Parameters", "save_parameters", action="save_parameters"),
    MenuEntry("Load Parameters", "load_parameters", action="load_parameters"),
    MenuEntry("Load Parameters From File", "load_parameters_from_file", action="load_parameters_from_file"),
    MenuEntry("Import Parameters From File", "import_parameters_from_file",
              tip="Load molecules from a CSV save file\nand add them to the existing set\n"
                  "without replacing current molecules."),
    MenuEntry("Save Parameters To File", "save_parameters_to_file", action="save_parameters_to_file"),
    MenuEntry("Revert Parameters", "revert_parameters", action="revert_parameters"),
)

#: The Parameter Sets submenu of Manage Models (built by ParameterSetMenu; its label also shows the active set).
PARAMETER_SETS_MENU_LABEL = "Parameter Sets"
PARAMETER_SETS_MENU_TIP = (
    "The parameter sets opened or made this session.\n"
    "Choose one to show it; edits to the others are kept.\n"
    "\u2022 = unsaved changes"
)

MANAGE_MODELS_MENU = TopMenu("Manage Models", (
    MenuEntry("HITRAN Query", "hitran_query",
              tip="Open the HITRAN molecule selector\nto query and add molecules by species."),
    MenuEntry("Default Molecules", "default_molecules",
              tip="Load the default set of molecules\nfor the current spectrum."),
    MenuEntry("Add Molecules", "add_molecule", action="add_molecule"),
    MenuEntry("Sort Molecules", "sort_molecules",
              tip="Sort the molecules in the control panel\nby a chosen property (temperature, radius,\n"
                  "column density, \u2026), ascending or descending."),
    MenuEntry("Bulk Apply Properties", "bulk_apply_properties",
              tip="Set one or more properties on many molecules\nat once, optionally only the visible ones."),
    MenuEntry("Intensity Settings", "intensity_settings",
              tip="Choose how line intensities are calculated\nfrom the optical depth, and the curve of\n"
                  "growth integration points.\nApplies to all molecules."),
    MenuEntry("Export Models", "export_models", action="export_models"),
    SEPARATOR,
    MenuEntry(PARAMETER_SETS_MENU_LABEL, tip=PARAMETER_SETS_MENU_TIP, kind="cascade", id="parameter_sets"),
    *PARAMETER_FILE_ENTRIES,
))

SPECTRAL_FUNCTIONS_MENU = TopMenu("Spectral Functions", (
    MenuEntry("Save Line", "save_line", action="save_line"),
    MenuEntry("Fit Line", "fit_selected_line", action="fit_line"),
    MenuEntry("Fit Saved Lines", "fit_saved_lines", tip="Fit Gaussians to all lines\nin the saved line list."),
    MenuEntry("Fit Saved Lines To Sample", "fit_saved_lines_to_sample",
              tip="Fit saved lines across a sample\nof spectrum files."),
    MenuEntry("Single Slab Fit", "single_slab_fit", action="single_slab_fit"),
    MenuEntry("Line de-Blender", "deblend_selected_line",
              tip="Fit and de-blend overlapping\nspectral lines in the selection."),
    SEPARATOR,
    MenuEntry("Subtract Models from Data", "subtract_models_from_data",
              tip="Subtract all visible molecule models\nfrom the observed spectrum."),
    SEPARATOR,
    MenuEntry("Output Full Spectrum", "output_full_spectrum_file", action="output_full_spectrum"),
    MenuEntry("Full Spectrum Export Settings\u2026", "open_full_spectrum_export_settings",
              tip="Set the exported full-spectrum figure\nwidth, per-panel height and font sizes,\n"
                  "and export a multi-page PDF (one page\nper range). Remembered for this session."),
    MenuEntry("Display Full Spectrum", "display_full_spectrum_window", action="open_full_spectrum_window"),
    SEPARATOR,
    MenuEntry("Center View\u2026", "open_center_view_dialog", action="open_center_view_dialog", key_in_tip=True),
    MenuEntry("Mark Wavelengths\u2026", "open_wavelength_marker_dialog", action="open_wavelength_marker_dialog",
              key_in_tip=True),
    MenuEntry("Find Lines in Range\u2026", "find_lines_in_range",
              tip="List every line in a wavelength range\n(typed in or selected on the plot)\n"
                  "from a chosen set of .par files and\nCSV line lists, in a sortable table\n"
                  "that can be exported to CSV."),
    SEPARATOR,
    MenuEntry("Manage Sample\u2026", "manage_sample", action="open_sample_manager"),
))

#: The plot views listed at the top of the Views menu (the menu lists the plot's views; these add keys and tips).
VIEW_ENTRIES = (
    MenuEntry("Three Panel", action="toggle_three_panel",
              tip="Standard 3-panel layout:\nfull spectrum, line inspection,\nand population diagram."),
    MenuEntry("Full Spectrum", action="toggle_full_spectrum",
              tip="Multi-panel full-spectrum view\nshowing the entire wavelength range."),
    MenuEntry("Optical Depth",
              tip="Multi-panel optical depth \u03c4(\u03bb)\nof the visible molecules over\n"
                  "the entire wavelength range."),
    MenuEntry("Population Diagram", tip="Standalone Boltzmann / rotation\ndiagram for the active molecule."),
    MenuEntry("Line Inspection"),
    MenuEntry("Line Grid", tip="Grid of individual line fits\nfrom the most recent fit run."),
)

VIEWS_MENU = TopMenu("Views", (
    MenuEntry(kind="views"),
    SEPARATOR,
    MenuEntry("Auto-scale Y Axis", action="toggle_y_autoscale", kind="check", id="y_autoscale"),
    MenuEntry("Auto-scale Y to Model Flux", kind="check", id="y_model",
              tip="When auto-scaling, fit the Y axis to the\nplotted model (molecule lines and sum)\n"
                  "instead of the observed data."),
    MenuEntry(Y_DATA_SYNC_MENU_LABEL, tip=Y_DATA_SYNC_MENU_TIP, kind="cascade", id="y_data_sync"),
    MenuEntry("Set Y Limits\u2026", "open_y_limits_dialog", action="open_y_limits_dialog"),
    MenuEntry("Show Observed Data", action="toggle_observed_data", kind="check", id="observed"),
    MenuEntry("Show Total Model", action="toggle_summed_spectrum", kind="check", id="summed"),
    MenuEntry("Show Legend", action="toggle_legend", kind="check", id="legend"),
    SEPARATOR,
    MenuEntry("Show Saved Line Labels", kind="check", id="saved_labels",
              tip="Show / hide the saved-line labels\nin the current view (each view\nremembers its own setting)."),
    MenuEntry("Saved Line Labels\u2026", "open_saved_line_label_dialog",
              tip="Choose which column of the input\nline list labels the saved lines,\n"
                  "with an optional prefix / suffix,\nand the views that show labels."),
))

#: The top bar's drop-down menus, left to right.
MENUS = (MANAGE_MODELS_MENU, SPECTRAL_FUNCTIONS_MENU, VIEWS_MENU)

#: The toggle buttons after the menus, left to right.
TOOLBAR_BUTTONS = (
    MenuEntry("Saved Lines", "toggle_saved_lines", action="toggle_saved_lines"),
    MenuEntry("Atomic Lines", "toggle_atomic_lines", action="toggle_atomic_lines"),
    MenuEntry("Full Spectrum", "toggle_full_spectrum", action="toggle_full_spectrum"),
)
