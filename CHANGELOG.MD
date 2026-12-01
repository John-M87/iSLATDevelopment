# Changelog

## v5.03.06 - November 30, 2026

### New Features

#### Molecules & Intensity
- The curve-of-growth quadrature rule is configurable with the user settings `intensity_quadrature_points` (default 20) and `intensity_quadrature_half_width` (in Doppler widths, default 6); the defaults give the same intensities as before. More points are more accurate for optically thick lines (40 points: about 0.01 percent instead of up to about 1.5 percent) at about 40 percent more calculation time. From code: `Intensity.set_quadrature()` / `Intensity.quadrature()`
- Added both values to the `Intensity Settings` window (`Manage Models` menu), with a `Defaults` button; `Apply` recalculates the models, redraws the plots and saves the values

#### GUI Improvements
- Clicking a control panel label syncs that field to the loaded spectrum: `Plot start:` moves the plot start to the first data wavelength (keeping the plot range), `Plot range:` extends the range to end at the last data wavelength (keeping the plot start), and `Min. Wave:` / `Max. Wave:` set the model wavelength range's minimum / maximum to the data's
- The `Manage Molecules` menu is now called `Manage Models`, and the `Parameter Sets` menu moved from its own top-bar button into it as a submenu, just above the parameter file entries. Its label shows the active set and a • for unsaved changes, e.g. `Parameter Sets (Untitled •)`; the save / load parameter entries are no longer repeated inside it
- Added `Save All Sets to JSON…` and `Load Sets from JSON…` to the `Parameter Sets` submenu: every parameter set of the session (unsaved edits included) is saved to one JSON file, each as its name and the full text of its molsave CSV (the same CSV `Save Parameters To File` writes), along with the set that is shown. Loading adds the file's sets to the ones already open, names made unique, and shows that set. From code: `iSLAT.save_parameter_sets_to()` / `load_parameter_sets_from()`, `write_parameter_sets_json()` / `read_parameter_sets_json()`, `ParameterSet.to_csv_text()` / `from_csv_text()` and `ParameterSetStore.snapshot()` / `add()`

### Bug Fixes
- On macOS, a light theme on a Mac in dark mode (or a dark theme in light mode) no longer gives a dark GUI around light plots: the native widgets (entries, buttons, frames, scroll bars, title bars) of the main window and of every window opened later now follow the chosen theme instead of the system appearance. The `auto` theme still follows the system. Native file pickers, message boxes and menus still follow the system

## v5.03.05 - November 7, 2026

### New Features

#### Plot Views & Y Axis
- Added an `Optical Depth` view to the `Views` menu: a multi-panel plot of the optical depth τ(λ) of the visible molecules over the whole wavelength range (built on `OpticalDepthSpectrumPlot`, as a new `OpticalDepthView`). Like the Full Spectrum view it has `N Panels` and plot start / range controls, saved and atomic lines, wavelength marks, the legend, data-density X scaling and `Save Figure…` (right-click), and dragging a range opens it in the Three Panel view. `Total Model` shows / hides the total τ line. Toggles in the view controls section of the `Views` menu switch to a logarithmic τ axis (`Log τ`), per-line τ stems at the line centres (`τ Stems`) and overlaid instead of stacked molecules (`Stacked τ`), and `Flux Panels` adds a flux panel (observed data, molecule models and total model) directly below each τ panel, sharing its wavelength axis like the residual sub-panels. The `Views` menu Y-axis options (in Jy) and `Show Observed Data` apply to those flux panels, while each τ panel keeps its own scale; dragging or right-clicking works on both. Saved-line labels can be shown or hidden for this view like the other views
- `OpticalDepthSpectrumPlot` gains `show_flux` (and `flux_height_ratio`) to stack a flux sub-panel below each τ panel, plus `get_tau_axes()` / `get_flux_axes()`; see the new example in `Optical_Depth_Examples.ipynb`
- Added a `τ Fraction` toggle to the `Optical Depth` view that plots each molecule's fractional share of the total optical depth per pixel (tau_i / tau_sum, from 0 to 1) instead of tau itself: stacked, the molecule fills add up to 1, so the dominant opacity source is visible at every wavelength (`Stacked τ` off draws one share line per molecule). Pixels with negligible total tau are left blank, the axis is always linear, and it replaces `τ Stems` (the two are exclusive). It works with `Flux Panels`. In the plotting API this is `display_mode="fraction"` on `OpticalDepthPanel` / `OpticalDepthSpectrumPlot` (with `fraction_min_tau`, default 1e-6, for the blank threshold), and `OpticalDepthPanel.compute_fractional_shares()` returns the shares as arrays; see the new example in `Optical_Depth_Examples.ipynb`
- `OpticalDepthSpectrumPlot` now labels its y axis "Optical Depth (τ)" instead of "Flux Density (Jy)", scales stem-mode panels to the per-line τ (previously the stems could be too small to see), draws the total τ line in the theme's foreground color, and gains `update_data()`
- Added Y-axis controls to the `Views` menu in the top bar: an `Auto-scale Y Axis` toggle, an `Auto-scale Y to Model Flux` toggle (fits the axis to the plotted models instead of the observed data), a `Set Y Limits…` dialog for pinning a manual Y range, and a `Show Observed Data` toggle
- Added `Sync Y to Data Min/Max` to the Y-axis options (the `Views` menu, and the `Y Axis` menu of the `Display Full Spectrum` window): while auto-scaling, the Y axis is set to the exact minimum and maximum of the observed data, with no extra headroom, over the whole spectrum (`Global Data`), over the range shown in the active view with one range shared by all of its panels (`Active View`), or over each panel's own range (`Each Panel`, the same as `Active View` for single-panel views). In the `Three Panel` view the line inspection plot follows it too while a range is selected: it shares the main spectrum panel's Y range (`Global Data` / `Active View`) or fits the data in the selected range (`Each Panel`); manual Y limits and the normal auto-scale still leave it alone. The setting follows panning, range and panel-count changes and re-renders, turns auto-scale on, and is exclusive with `Auto-scale Y to Model Flux`; manual Y limits still win while auto-scale is off. The `Set Y Limits...` dialogs gain a `Data min/max` section with the same choice, `Fill Values` (fills Y min / Y max from the data, to edit or apply) and `Keep Synced`. Full-spectrum and optical-depth exports follow the setting
- Plotting API for the above: `iSLATPlot.set_y_data_sync()` / `get_data_y_range()` and `toggle_state["y_data_sync"]` (`None`, `"global"`, `"view"` or `"panel"`); `FullSpectrumPlot` gains `y_data_sync`; the new `data_y_range()` and `data_synced_y_limits()` functions in `PlotView.py` return the exact flux min / max of the data (optionally within wavelength ranges) and the synced limits for a list of axes
- Added new options to the Center View function (center on a wavelength, display an exact wavelength range, or display a fixed number of data points) and added a `Center View… (C)` entry to the Spectral Functions menu. A `Mark center wavelength` toggle (remembered for the session) also adds a wavelength mark at the center
- The view-specific toggles moved from separate buttons on the top bar into a new view controls section at the bottom of the `Views` menu, headed by the active view's name (e.g. `Full Spectrum Controls`): `Residuals` and `Data Density X-Scale` for the `Full Spectrum` view, the optical depth display toggles (log tau axis, tau stems, tau fraction, stacked tau, flux panels) and `Data Density X-Scale` for the `Optical Depth` view, and `Model Lines` for the `Line Grid` view. Each is a check mark showing the current state, including changes made with a keybind (e.g. the residuals toggle)
- Added `Stack Sample Spectra` to the `Full Spectrum Controls` in the `Views` menu: every spectrum of the sample (`Manage Sample...`) is drawn in the full-spectrum panels, each with the models of its own parameter set, the one it gets when it is made active. The active spectrum uses the current parameters; a spectrum with a parameter file uses that file's molecules with its overrides (distance, stellar RV, model pixel resolution) applied on top; a spectrum without one uses the current parameters with its overrides applied. Each spectrum is shown in its own rest frame. `Stack Layout` draws the spectra offset in each panel (the first spectrum of the sample on top, each labelled with its name, weak spectra still getting a readable share of the panel) or in one row per spectrum, each row with its own Y scale (the Y-axis options of the `Views` menu then apply to each row, with that spectrum's data). `Stack Models` shows the data only, the total model (filled) or each molecule plus the total; the control panel's molecule visibility and colors apply to every spectrum. The stack follows parameter edits and changes made in the Sample Manager (spectra added or removed, parameter files, overrides). Right-clicking a stacked spectrum offers `Make <name> the Active Spectrum`, dragging a range still opens it in the Three Panel view, and `Save Figure...` exports the stack. It and `Residuals` turn each other off. Spectra whose file cannot be read are left out with a message
- Plotting API for the above: `SampleStackPlot` (a `FullSpectrumPlot` drawing a list of spectra, with `layout="offset"` or `"rows"` and `model_mode="data"`, `"total"` or `"molecules"`) and `SampleStackBuilder` / `SampleSpectrum` in `iSLAT.Modules.DataProcessing.SampleStack`, which read the sample's spectra and build their parameter sets (cached between renders, kept in step with the live molecules, and built without molecule parameter notifications); `FullSpectrumPlot.molecule_cache()` returns the per-molecule model cache for any molecule set and spectrum
- Added `Panel Ranges...` to the view controls of the `Full Spectrum` and `Optical Depth` views in the `Views` menu: the per-panel wavelength ranges of the Display Full Spectrum window's `Ranges...` dialog for the main plot (one `start end` per line, in any order, overlapping or with gaps; `DATASTART` / `DATAEND` for the first / last observed data point). The ranges stay through residuals, `Stack Sample Spectra`, the optical depth display options, data refreshes and view switches, and are used by `Save Figure...` and `Output Full Spectrum`; `N Panels`, `Plot Start` / `Plot Range` show the resulting panel count and span. `Even Split`, a new panel count or a new plot start / range returns to evenly split panels, and the dialog closes when the view is switched. The Display Full Spectrum window opens with the main view's ranges (unless it is opened with its own panel count or range)
- The `Panel Ranges` dialog (the `Views` menu's `Panel Ranges...` and the Display Full Spectrum window's `Ranges...`) has a `Select on Plot` button for picking the ranges with the mouse: the list is emptied and each drag across a panel adds its range as a line, shaded on the panels, instead of selecting it as usual (no line inspection or view switch). Drags can be made in any panel and in any order, several in the same panel. `Stop Selecting` ends it so the list can be edited (stopping before any drag puts the previous list back), and `Apply` shows the picked ranges. `Apply`, `Even Split` and closing the dialog also end it
- Plotting API for the above: `FullSpectrumView.set_panel_ranges()` / `panel_ranges`, `shown_panel_ranges()`, `observed_data_bounds()`, `open_panel_ranges_dialog()` and `start_range_picking(on_pick)` / `stop_range_picking()` (drags reported as `(start, end)` instead of selections), available to every `FullSpectrumView` subclass. A subclass that overrides `_create_plot()` / `_create_standalone_plot()` and the new `_view_menu_fields()` (its own `Views` menu fields) gets `N Panels`, the plot start / range binding and `Panel Ranges...` without registering them itself

#### Population Diagram
- `PopulationDiagramPlot.color_by()` gains `all_lines`: with `True` every line of the line list is colored, as the uncolored diagram shows them, instead of only the lines above 1 % of the strongest line's flux (`valid_mask`, still the default and what the GUI uses). The color scale then spans every line, so for quantum numbers or other fixed properties it stays the same when a parameter change makes other lines strong. The axis limits do not change. The filtered population diagram window copies the setting with the rest of the color mapping
- Added `PopulationDiagramPlot.size_by()` / `clear_size_mapping()`: the marker size follows a line property (any `color_by` property, e.g. `"tau"`, the line-center optical depth), from `min_size` to `max_size` (points^2) between `vmin` and `vmax` on a linear or log scale (`log_scale`). Values beyond the limits are clipped, and lines without a value get the smallest size. The limits default to the range of every line on the diagram; fixed limits keep a size meaning the same value from one plot to the next. A categorical property gives each category its own size. A legend of example sizes (whole decades on a log scale), in the plot's theme colors, is added in the lower left, beside the color and shape legends. It works with `color_by` (also `all_lines`) and `shape_by`, and overrides `set_marker_size` while on. There is no GUI control for it yet

#### Molecules & Intensity
- Added `Intensity Settings` to the `Manage Molecules` menu: a window for choosing how line intensities are calculated from the optical depth, either curve of growth with line overlap (default), curve of growth without overlap, or RADEX (1 − e^−τ), each with a short description. The choice applies to all molecules (the models are recalculated and the plots redrawn) and is saved in the user settings (`intensity_opacity_overlap_setting`, which now also accepts the method names) as the default for future sessions
- `Intensity.available_strategies()` lists the usable calculation methods (built-ins first, then any added with `Intensity.register_strategy()`), and `Intensity.describe_strategy()` returns a method's display name and description

#### Line Identification
- Added `Find Lines in Range...` to the `Spectral Functions` menu: a window for listing every line in a wavelength range from a chosen set of HITRAN `.par` files and CSV line lists (input line lists, saved-line files, the atomic line list, ...). The range can be typed in or taken from the range selected on the plot (`Use Plot Selection`, or `Follow plot selection` to update it whenever a new range is dragged) or from the plotted range (`Use Plot View`). Files are added one by one, a whole folder at a time (its `.par` files and the CSV files that have a wavelength column), or from the loaded molecules (`Add Molecule Files`); the list starts with the loaded molecules' line lists and is remembered for the session. The search runs in the background (with progress and `Cancel`), and the lines found open in a sortable, searchable table (one row per line, with the file it came from, the species, the upper / lower levels, wavelength, Einstein A, energies and degeneracies, plus any other columns of the CSV files) that can be exported to CSV. Files that cannot be searched are reported without stopping the search, and results of more than 20,000 lines ask before being shown
- The search is also available without the GUI: `LineRangeSearch.search_line_lists(paths, lam_min, lam_max)` (also exported from `iSLAT.Modules.DataProcessing`) returns the lines as a pandas DataFrame sorted by wavelength, with the files searched and any errors. For `.par` files the species is read from the file header
- Added `read_par_lines_in_range()` (and `MolecularDataReader.read_lines_in_range()`) for reading only the lines of a `.par` file in a wavelength range. It parses the wavelength column of every line and the other fields only for the lines in the range, so it is much faster than a full read for a narrow range (about 0.6 s for a 520,000-line file)
- Added `Show <line> in Line List` to the right-click menu of the line inspection plot (in the `Three Panel` and `Line Inspection` views), e.g. `Show H2O 17.2345 um in Line List`: it acts on the line marker under the pointer, or else on the selected (orange) line, and opens the molecule's line list table with that line's row selected and scrolled to. A table of that molecule that is already open (e.g. from the control panel's `View Line List`) is raised and reused instead of opening another; a search that hides the row is cleared
- Right-clicking a row of a line list table (`View Line List`, the input line list, the `Find Lines in Range...` results and the filter window's table) now offers `Show in Spectrum`: it selects the line for inspection in the main window, as dragging across it would, centered on the line in the main spectrum (which keeps its width unless the selection would fill more than half of it), and highlights it in the line inspection plot and population diagram, with its info in the data field. The selection is the row's fit range when it has one (`xmin` / `xmax` of a saved line), otherwise as wide as the current selection (0.03 um without one). Views without line inspection switch to the `Three Panel` view; the `Line Inspection` view stays. A line that is not among the inspected lines (its molecule is not shown, or it is below the line threshold) is still centered and selected, and the data field says why it is not highlighted. Right-clicking a row selects it
- API for the above: `LineRef` and `match_line()` in the new `iSLAT.Modules.DataProcessing.LineIdentity` (also exported from `iSLAT.Modules.DataProcessing`) describe a line and find it again in a list of lines (by wavelength within 1e-6 relative, telling apart lines at the same wavelength by their level labels, and finding a saved line with a fitted wavelength inside its fit range); `iSLATPlot.show_line_in_spectrum(ref)`; `select_line(ref)` on the `ThreePanelView` and `LineInspectionView` and on `LineListViewWindow`; `show_line_in_line_list(ref, islat=...)`. `LineListViewWindow` (and `from_dataframe()`) take `islat=`, and `from_dataframe()` takes `molecule=`; its Treeview rows now use their position in the loaded frame as item ids

#### Full Spectrum Export
- Added a `Multi-page Export` section to `Full Spectrum Export Settings...` in the `Spectral Functions` menu: it saves the full spectrum as one PDF with one page per wavelength range, each page split into stacked panels. Page ranges are typed one `start end` (um) per line, as in the `Ranges...` dialog of the `Display Full Spectrum` window (`DATASTART` / `DATAEND` stand for the first / last observed data point), and `Rows per page` takes one number for every page or one per page (e.g. `8, 8, 6, 10`). The pages follow the same settings as `Output Full Spectrum` (saved / atomic lines, summed model, observed data, Y axis, wavelength marks, export width and panel height), a parameters CSV is written next to the PDF, and the entries are remembered for the session
- Plotting API for the above: `output_full_spectrum_pages(islat, page_ranges, rows_per_page, save_path=...)` in `FullSpectrumView`, and `FigureExport.save_figures_to_pdf()`, which writes figures (e.g. from a generator that builds each page when it is needed) as the pages of one PDF
- `Output Full Spectrum`, the multi-page PDF and the Full Spectrum view's `Save Figure...` now export the kind of plot the Full Spectrum view shows: residual sub-panels while `Residuals` is on, the stacked sample spectra (in the chosen `Stack Layout` and `Stack Models`) while `Stack Sample Spectra` is on, otherwise the plain spectrum, with the data-density X scale while `Data Density X-Scale` is on. Before, `Output Full Spectrum` always drew the plain spectrum and `Save Figure...` drew it without residual panels or data-density scaling. The `Full Spectrum Export Settings` dialog says so. Multi-page PDF pages keep their own ranges and rows per page
- Plotting API for the above: `FullSpectrumView._create_output_plot()` builds and renders these figures for any wavelength range and panel count, or explicit panel ranges, and export size; `output_full_spectrum()` and `output_full_spectrum_pages()` use the GUI's Full Spectrum view for them (a plain `FullSpectrumPlot` without one). `toggle_state_display_kwargs()` adds `x_scaling="data_density"`
- Added a `Font sizes (pt)` section to `Full Spectrum Export Settings...`: sizes for the `Tick labels`, `Axis labels` (including the shared flux label), `Legend` and `Annotations` (saved / atomic line labels, wavelength-mark labels, χ² values and sample names, all set to the one size). Blank fields keep the plot's own sizes (7 pt tick labels, 8–10 pt axis labels, 7–10 pt legend). They apply to `Output Full Spectrum`, the multi-page PDF and the Full Spectrum view's `Save Figure...` / `Save Panel...` for every kind of full-spectrum plot (plain, residual sub-panels, stacked sample spectra). The margins and the gaps between panels grow to fit larger text, and the molecule legend picks its column count again for its new size. Like the size settings, they are remembered for the session, `Reset to Defaults` clears them, and an invalid size is reported in the dialog without saving anything
- The right-click `Save Figure...` and `Save <panel>...` in every plot view (Three Panel, Full Spectrum, Optical Depth, Population Diagram, Line Inspection, fit line grid, the `Display Full Spectrum` window) now let you save as PDF, PNG or SVG. The `Save as type` choice in the dialog sets the format and the file extension; a name typed with its own extension (e.g. `plot.svg`) keeps it. The requested format is still listed first (PNG for the window's `Save as PNG...`). `Output Full Spectrum` in the menu stays PDF only
- Plotting API for the above: `PlotView.SAVE_FORMATS` (default `("pdf", "png", "svg")`) lists the formats a view's save dialog offers; `ask_save_path()` gains `formats`, and `with_format_extension()` adds the selected format's extension to a name without one
- `Output Full Spectrum (Ctrl+Shift+F)` and the `Export...` button of `Full Spectrum Export Settings...` can now save as PNG or SVG as well as PDF, chosen with `Save as type` in the save dialog
- The multi-page export (`Export Pages...`, renamed from `Export Multi-page PDF...`) can now save as PNG or SVG as well: a PDF holds every page, while PNG / SVG write one file per page, `<name>_page1.png`, `<name>_page2.png`, ... (numbers padded so the files sort in page order; a single page is saved under the chosen name). The parameters CSV is named after the chosen name
- Plotting API for the above: `FigureExport.save_figure_pages(figures, path, page_count)` writes figures as one PDF or one file per page in other formats (removing the pages written if one fails), and `page_file_path()` gives the per-page file names; `output_full_spectrum_pages()` picks the format from `save_path`'s extension
- Plotting API for the above: the new `FigureFonts` module, whose `apply_figure_font_sizes(fig, sizes, legend_strategy)` sets the text sizes of any rendered figure by kind of text (`"ticks"`, `"labels"`, `"legend"`, `"text"`), and `validate_font_size()` / `validate_font_sizes()`; `get_export_fonts()` / `set_export_fonts()` in `FullSpectrumView` for the session's sizes; `output_full_spectrum()` and `output_full_spectrum_pages()` gain `font_sizes` (a dict of the kinds to override for that export only), and `FullSpectrumView._create_output_plot()` gains `font_sizes`

#### GUI Themes
- Themes (`DATAFILES/CONFIG/GUIThemes/*.json`) can set the GUI font sizes in a new `fonts` block: `size` for the GUI text (labels, buttons, entries, lists and menus; the other Tk fonts, such as the fixed-width and heading fonts, are scaled by the same factor so their sizes keep their relation), `text_output_size` for the `iSLAT Text Output` pane and `tooltip_size` for tooltips, all in points. `null` or a missing key keeps the default: the platform's own sizes, the fixed-width font at the GUI scale for the text output, and 12 pt for tooltips (as before). The bundled themes have the block, with the defaults. The sizes are applied before the GUI is built and again when the theme follows a change of the macOS appearance. Widgets that use a fixed font of their own (e.g. a few small labels in the Sample Manager) keep it
- GUI API for the above: the new `iSLAT.Modules.GUI.ThemeFonts` module, with `apply_theme_fonts(widget, theme)`, `theme_font_size(theme, key)`, `tooltip_font(theme)` and `text_output_font(widget)`

### Bug Fixes
- Fixed several problems with the gap handling (`GapMode.SKIP`) of the stacked plots (`FullSpectrumPlot`, `ResidualSpectrumPlot`, `OpticalDepthSpectrumPlot`):
  - Gaps that cross a panel boundary were neither marked nor cropped, because only jumps between data points were detected. The new `SpectralPanel.detect_edge_gaps()` finds empty stretches at a panel's edges, and `detect_display_gaps()` combines them with `detect_gaps()` (unchanged) for the markers. Cropping an edge gap no longer also draws a gap marker in the small margin left next to it
  - The break marks and labels were placed for the Y range at the time they were drawn, so changing the Y limits afterwards (e.g. with the Y-axis settings) left the break marks reaching into the neighbouring panels; they are now positioned relative to the axes
  - Skipping gaps replaced the figure height with 1.6 in per panel, ignoring the requested size (the export size settings, or in the GUI the canvas size, where it squeezed the spacing between panels). The requested height is now kept and only reduced in proportion to the panels that are left out
  - In-place updates (after a molecule parameter change, or loading a spectrum into the same layout) kept the gap markers and cropping of the previous data; they are now redrawn, and the plot is rebuilt when the set of panels with data changes. The residual plot re-renders fully in this mode instead of losing its gap markers
  - The molecule legend was missing when the first panel was left out for having no data
- Fixed changing the intensity calculation method after molecules were loaded having no effect: `MoleculeDict.global_intensity_calculation_method` (and `Molecule.bulk_update_parameters`) silently dropped the method name, and `Intensity.calc_intensity` returned its cached result whenever T, N and Δv were unchanged, even when it had been calculated with a different method. The full-line-list recalculation used by the population diagrams also always used the curve of growth; it now uses the molecule's method
- Fixed `Model opacity in range` in the line information output. It integrated the model optical-depth profile as if it were a flux density in Jy (over frequency, times 1e-23), giving meaningless values of ~1e-10. It now integrates the optical-depth profile over wavelength with the new `spectral_utils.opacity_integral()`, which gives the summed line-center optical depth of the active molecule's lines in the selected range, comparable to the `Line center opacity` above it; the label now says so
- Fixed the `Optical Depth` view (and the default `"profile"` mode of `OpticalDepthPanel` / `OpticalDepthSpectrumPlot`) plotting the optical depth per micron under an "Optical Depth (τ)" axis. Every line's line-center τ was spread over a unit-area Gaussian of the instrumental width, so the curve was in 1/μm and an isolated line peaked at τ / (√(2π) σ): several hundred times its τ at MIRI-like resolution (~450× for CO at 4.7 μm with the default 130 km/s FWHM), and more the narrower the instrumental FWHM and the shorter the wavelength. The profile now draws each line as a Gaussian of the instrumental width whose height is its line-center τ, so an isolated line peaks at its τ (the height of its `τ Stems` stem); lines closer together than about the instrumental FWHM add up, so blends are an upper limit. The previous curve is kept as a new `τ per μm` toggle in the view controls of the `Views` menu (`display_mode="density"`), labelled "τ per μm (μm⁻¹)" and exclusive with `τ Stems` and `τ Fraction`. `τ Fraction` now uses the dimensionless τ (the shares are practically unchanged). The manual tau plots in `Optical_Depth_Examples.ipynb` now use the dimensionless τ as well
- API for the above: `Spectrum.tau_peak_profile` (dimensionless τ) and `Spectrum.get_tau_profile(normalization)` next to `Spectrum.tau_profile` (τ per μm, unchanged), and a `normalization` argument (`"area"`, the default, or `"peak"`) on `Molecule.get_tau()`, `BasePlot.get_molecule_tau_data()` and `Spectrum._convol_tau_per_component()`. `tau_normalization()` and `tau_axis_label()` in `OpticalDepthPanel` give each display mode's normalization and y label. `Model opacity in range` keeps integrating the per-micron profile
- Fixed `spectral_utils.flux_integral` pairing each flux value with the wrong frequency (the profile was effectively mirrored across the selected range). The result was only exact for a line centred in the selection; for typical line selections on a MIRI spectrum it was off by up to ~0.3%, and more for wide or strongly off-centre ranges. This affects the `Data / Model flux in range` output and the integrated fluxes (and their uncertainties) saved by line saving and batch fitting. It now also accepts wavelengths in any order
- Fixed a possible error in the Three Panel view's line information output when no range was selected or no molecule was active
- Fixed iSLAT failing to start when the saved molecules file has no molecules (e.g. after deleting every molecule and reopening): the control panel crashed because there was no active molecule. iSLAT now opens with an empty molecule list, and molecules can be added again with `Default Molecules`, `Add Molecules` or `HITRAN Query`. Related fixes for working without molecules:
  - The control panel now builds its global parameter and model wavelength range controls, and follows active-molecule and global parameter changes, even when it starts with no molecules (previously these were missing or stuck for the whole session)
  - Deleting the last molecule, or loading a save file with no molecules, now leaves no active molecule (`Selected Molecule: None`) instead of one that no longer exists; `MoleculeDict` also drops deleted molecules from the comparison molecules
  - Adding a molecule from a HITRAN file when there is no active molecule makes it the active one
- Fixed the intensities of overlapping lines in the default `Curve of growth (with line overlap)` method (`method="curve_growth"`). Lines less than one FWHM apart were chained into groups, and each group was integrated on a single window around its opacity-weighted centre. In groups of up to 32 lines, the lines further than ~3.6 Δv from that centre lost their flux. Larger groups (the Q-branches of HCN, C2H2 and CO2) were integrated as if their lines did not overlap at all, which gave too much flux: +10% and +17% in the HCN and C2H2 Q-branches near 14 μm for a fit with Δv ~ 20 km/s. Every line is now integrated on its own window, with the opacity of all lines within 7 Doppler widths (~4.2 FWHM) summed in (new module `iSLAT.Modules.DataTypes._overlap_perline`). This fixes the too-high HCN / C2H2 / CO2 Q-branches of the GUI models, and the flux lost by the batch path (`Intensity.prepare_overlap_structure()` + `calc_intensity_batch_fast()`), which always used one window per group
  - Lines 1-4 FWHM apart now interact too (the grouping only linked lines less than 1 FWHM apart), so moderately blended lines of other molecules (e.g. H2O, CO2) change slightly. Line lists without any overlapping lines give exactly the same intensities as before
  - In line lists with overlapping lines, optically thin lines (τ < 0.01) are now integrated exactly as well. The linear shortcut they used before is up to 0.35% too high; line lists without any overlap still use it
  - Line-dense molecules take longer per calculation (C2H2 between 10 and 18 μm at Δv ~ 20 km/s: ~18 ms instead of ~6 ms). The overlap integral runs on up to 8 threads; the environment variable `ISLAT_INTENSITY_THREADS` sets another number
  - `ctx['overlap']` from `prepare_overlap_structure()` now holds the per-line neighbour tables (`tables`) and their summary (`n_isolated`, `n_blended_lines`, `mean_neighbors`, `max_neighbors`, `n_slots`) instead of the group structure (`groups`, `size_buckets`, `n_groups`, ...). `all_isolated` is unchanged

### Code Quality
- Bumped version to `v5.03.05`
- The user setting that selects the intensity calculation method is now mapped by `iSLATFileHandling.intensity_method_from_setting()` (same behaviour as before)
- `MolecularDataReader` now splits a `.par` file into header and line sections with shared helpers used by both the full and the wavelength-range reads (same results as before)
- Views register their menu toggles on a new `"views_menu"` ControlBus surface (`ViewsMenuSurface` in `TopBar.py`), which renders them in the `Views` menu; `ControlField` gains `build_menu_entry()` (a check-button entry for `ToggleField`, a submenu of choices for `DropdownField`, nothing for fields without a menu form). The `"top_bar"` surface is still available
- `iSLAT.save_sample_state()`, which every change to the sample goes through, now also notifies the plot (`iSLATPlot.on_sample_changed()`)
- The panel range parser (`parse_panel_ranges()`, `format_panel_ranges()`, `DATA_START_KEYWORD` / `DATA_END_KEYWORD`) and the `Panel Ranges` dialog (`PanelRangesDialog`) moved to the new `iSLAT.Modules.GUI.PanelRanges` module; `FullSpectrumWindow` still re-exports the parser. `ControlField` gains `ActionField` (a button, or a command entry in a menu), and refreshing the plot start / range binding on the control panel surface now re-reads `Plot Start` / `Plot Range`
- Faster observed-spectrum error bars: `SpectrumPanel` (the Three Panel, Full Spectrum, Optical Depth and Line Inspection views and their exports) now draws them with the new `ErrorBars.fast_errorbar()`, which puts every bar in one path (`ErrorBarCollection`) instead of one path per bar as `Axes.errorbar` does. For a MIRI spectrum creating them drops from ~280 ms to ~2 ms and each redraw gets ~40 ms faster, so a distance or RV change, returning to the Three Panel view after a change made in another view, and the first switch to the Full Spectrum view are ~0.2-0.5 s faster. The artists, legend entry, data limits and `get_segments()` are the same as before; on screen at most one color level differs on a few pixels, except where neighbouring bars share a pixel column, which come out slightly lighter. Negative errors are now drawn instead of raising an error
- Fewer layout runs in the Three Panel view: when the cached constrained layout's cheap key (tick label, title and label text, legends, text labels) has changed only in some axes, `CachedConstrainedLayoutEngine` now measures those axes' reach, how far their decorations stick out of them (the new `CachedLayout.axes_reach()`), and keeps the layout when no reach changed: new tick labels of the same width, a renamed title of the same height, or legends and text labels changed or moved inside the axes.
- Faster population-diagram and line-inspection updates after a parameter change with a range selected.
- Switching back to the Full Spectrum, Optical Depth, Population Diagram or Line Inspection view no longer redraws it when nothing it shows changed, also when the stellar RV is non-zero (previously ~0.1-1 s per switch). A Three Panel refresh now keeps `islat.wave_data` when the rest-frame wavelengths are unchanged; before, the stellar RV correction made a new, equal array on every refresh, and the views treated that as new data.
- Showing or hiding atomic lines no longer re-runs the plot layout: the atomic-line labels are now left out of it (`in_layout=False` in `BasePlot._plot_atomic_lines`). The Three Panel view labels every line of the atomic table, most of them outside the shown range, and constrained layout tried to make room for those, failing with "constrained_layout not applied because axes sizes collapsed to zero" each time they were shown. The toggle is ~0.2 s faster in the Three Panel view and ~0.1 s faster in the Full Spectrum and Optical Depth views; the panels are placed exactly as before.

---

## v5.03.04 - October 20, 2026

### New Features

#### Plot Views & Y Axis
- Added `Saved Line Labels…` (in the `Views` menu and the input line list's right-click menu) to choose which column of the input line list CSV labels the saved lines on the plots, with an optional prefix and suffix and a live preview. The default stays `species line`; the setting is saved in the user settings and applies everywhere saved lines are drawn (Three Panel view, which now labels its saved-line markers, Full Spectrum view and window, Line Grid, and full-spectrum output). Labels can be shown or hidden per view with `Views -> Show Saved Line Labels` (for the active view) or the dialog's `Show labels in` checkboxes; they are off by default in the Three Panel view and on in the others. full-spectrum output follows the Full Spectrum view, and the Display Full Spectrum window has its own `Saved Line Labels` toggle
- Added `Shift+M` (and a `Mark Wavelengths… (Shift+M)` entry in the Spectral Functions menu) to mark individual wavelengths (line) or wavelength ranges (shaded band with edge lines) with an optional label, label position (left, center or right of the mark), line color and an independently editable label color (both chosen with color pickers, as for molecule colors), and line style (solid, dashed, dotted or dash-dot). Marks are shown on every wavelength plot (three panel spectrum and line inspection, full spectrum including residual panels, and the line inspection view), persist across re-renders and view switches, and are included in full-spectrum output and the Display Full Spectrum window. Plain `M` still toggles the summed spectrum
- The `Display Full Spectrum (Ctrl+F)` window now embeds the same full spectrum view as the main GUI and offers the same options on a single compact bar above the plot: a `File` menu (save as PDF / PNG, refresh), number of panels, start / end wavelength, Y margin, a `Display` menu (residual sub-panels, data-density X scaling, atomic lines, saved lines, summed spectrum, observed data, legend), a `Y Axis` menu (auto-scale, auto-scale to model flux, `Set Y Limits…`), and `Marks…` (also `Shift+M` while the window has focus) for wavelength marks. It opens with the main GUI's current settings and wavelength marks, but afterwards its options and marks are independent of the main window; `Refresh` reloads data and models while keeping them, and saving writes the figure exactly as shown (including residuals and data-density scaling). The old `Step` setting is replaced by the panel count and start / end range
- Added `Ranges…` to the Display Full Spectrum window for setting explicit per-panel wavelength ranges (one `start end` per line, in any order, overlapping or with gaps); `DATASTART` / `DATAEND` can be used in place of either bound for the first / last observed data point. `Even Split` or applying a panel count / range returns to evenly split panels. `StackedSpectralPanel` gains a matching `panel_ranges` option and `set_panel_ranges()`
- Added the ability to bold a molecule's model line in the plot via a new `Bold on Plot` / `Unbold on Plot` option in the molecule right-click menu
- Updated the population diagram plot to make better use of the quantum state schema module
- Merged the population diagram's `Color By…` and `Axis Settings…` dialogs into a single `Plot Settings…` dialog with `Axes`, `Color` and `Markers` tabs and one Apply (also used by the filtered population diagram window)
- The population diagram's X / Y axes, color-by and marker shape, and the line list filter, now offer one shared list of line properties with the same names in the same order (`PlotAxisRegistry.get_property_options`). The population diagram gains `Frequency`, `Velocity sep.` and `Vib. band`; the filter gains `Pop. diagram Y`, `Instrumental FWHM`, `Convolved FWHM` and `Molecule`. Categorical properties (level labels, vibrational band, molecule, text quantum numbers) can now be used as a category axis

#### Line List Filtering
- Added a new `LineFilterExpression` module for filtering line lists with composable condition groups (value ranges, derived quantities, velocity separation, quantum fields/labels, species) that can be saved to and loaded from JSON
- Added a new `FilteredPopulationDiagramWindow` for displaying population diagrams of filtered line lists
- Added a `Population Diagram` option to the molecule right-click menu in the control panel. It opens a popout population diagram of all of that molecule's lines (one window per molecule) with the same right-click `Plot Settings…` and `Sync Settings` as the filtered population diagram window, and redraws live when the molecule's parameters or the global parameters change
- Added a right-click `Save Figure…` option to the popout population diagram windows (per-molecule and filtered line list); the format follows the chosen file extension (PDF, PNG, SVG, …)
- Updated `LineListMaker` to support filtering based on expressions (`filter_expression`, `filter_any`, `filter_all`, `filter_quantum_field`, `filter_vib_band`)
- Added a velocity separation filter and percentile-based filtering to the line list filter window
- Added the ability to filter by either percentile rank or percentage of the largest value
- Added `Save Line List…` and `Load Line List…` options to the line list filter window
- The line list viewer window can now display the currently loaded line list

#### Partition Functions
- Added a `View Partition Function` option to the molecule right-click menu in the control panel. It opens a window (one per molecule) that plots Q(T) (with log/linear axes, the model temperature marked, and a right-click `Save Figure…`) and lists it in a table
- Added the ability to extend a partition function to lower and/or higher temperatures. Added points are spaced by an adjustable step counted outward from the end of the table (the requested bound is always included) and are previewed live. The only mode for now is `Constant Q(T)`, which holds Q at the nearest tabulated value; new modes can be registered in the new `PartitionFunctionExtender` module (`register_extension_mode`)
- The extended partition function can be applied to the molecule (`Apply to Molecule`), applied to a copy (`Duplicate & Apply`), and/or saved to disk (`Save Partition Function…`): `.par` writes the molecule's full line list with the new partition function (load it with `Change Line List…`), `.csv` writes a `temp,q` table
- Added `Molecule.set_partition_function` / `MoleculeLineList.set_partition_function`, which clear the cached model results and redraw the plots. The `.par` partition function writer now keeps fractional temperatures exact

#### Export & Bulk Apply
- Added the optical depth as a function of wavelength to the CSV output of the Export Models function
- Added the ability to set the file name/location in the Export Models popup window; exports now use the `MoleculeDict` match pixel sampling when writing a model to CSV
- Added the instrumental profile to the Bulk Apply window
- The Bulk Apply window now lets you specify how the properties should be applied (e.g. to visible molecules only)
- Added a `Full Spectrum Export Settings…` dialog to the Spectral Functions menu for overriding the exported full-spectrum figure width (longer panels) and per-panel height; the values are remembered for the session and used by `Output Full Spectrum (Ctrl+Shift+F)` and the Full Spectrum view's `Save Figure…`. `output_full_spectrum` also accepts `figure_width` / `panel_height` overrides, and `FullSpectrumPlot` gains `set_figure_size`

#### Keyboard Shortcuts
- Keyboard shortcuts now match their exact modifiers: a modifier combination that has no binding (e.g. `Ctrl+C`, `Ctrl+A` or `Shift+R`) no longer triggers the plain key's action and is passed on to the focused widget instead. Every existing shortcut keeps its key
- Shortcut hints in the top bar menus and tooltips (and the full spectrum `Residuals` toggle) are now generated from the key bindings, so they always match the real keys and show `Cmd` instead of `Ctrl` on macOS

### Bug Fixes
- Fixed iSLAT raising `TypeError: len() of unsized object` when a model's wavelength range (or a slab fit's wavelength window) contained exactly one line. The single-temperature intensity calculation dropped the line axis along with the temperature axis, leaving 0-d intensity / optical depth arrays
- Fixed molecules added from line lists in a sub-folder of `HITRANdata` (e.g. `HITRANdata/CustomFolder/`) being saved as `HITRANdata/<file>`, which made them fail to load ("No such file or directory") after a save and reload. The sub-folders are now kept, and existing saves with such paths are repaired on load when exactly one file of that name exists under `HITRANdata` (the next save writes the corrected path)
- Fixed `Ctrl+S` / `Cmd+S` in the `View Line List` window also saving the main window's molecule parameters in addition to exporting the CSV
- Fixed the `H` key grid toggle on the main plot raising an error instead of toggling the grid
- Fixed the main plot toolbar's `Pan`, `Zoom`, `Home`, `Back` / `Forward`, `Save` and `Configure Subplots` buttons only acting on the hidden Three Panel plot: they now work in the Line Inspection, Population Diagram and Full Spectrum views. The Pan / Zoom mode stays on when switching views, each view keeps its own Back / Forward history, and `Home` returns to the view's latest rendering after it is redrawn (e.g. a new line inspection selection or population diagram settings)
- Fixed the full spectrum output (`Output Full Spectrum`, the Full Spectrum view's `Save Figure…`, and the `Display Full Spectrum` window) ignoring the `Show Observed Data` and Y-axis settings: exports now hide the observed data when it is hidden in the GUI and follow `Auto-scale Y Axis`, `Auto-scale Y to Model Flux`, and `Set Y Limits…` (annotations are placed against the final Y range)
- Fixed a bug with the model range extension in the spectrum plotting modules: models are now drawn over the full global wavelength range even when `Match Pix. Sampling` resamples them onto a narrower observed grid
- Fixed the per-line FWHM arrays of the population diagram data collapsing to a single value with the constant instrumental profile, which broke plotting on the FWHM properties
- Fixed marker shape-by in the population diagram failing when every plotted line has the same value
- Fixed population diagram quantum numbers being parsed with the schema of whichever molecule registered the field last instead of the plotted molecule's own schema (as the filter does); text-valued quantum numbers can now be used for color and marker shape
- Fixed issues with the dedicated Line Inspection plot view
- Fixed incorrect line picking when multiple molecules are plotted in the line inspection plot
- Fixed a memory leak in the `PopulationDiagramView`
- Fixed the `_compute_intensity_hash` method of the `Molecule` class to use the `INTENSITY_AFFECTING_PARAMS` attribute instead of a hardcoded list of parameters
- Added `model_pixel_res` to the molecule's `SPECTRUM_AFFECTING_PARAMS` list so that pixel resolution changes correctly invalidate cached spectra

### Code Quality
- Changed the weak blend threshold in the `Intensity` class from 4.0 to 0.01
- The `Intensity` line info output now reports line center flux, line center opacity, and model opacity in range
- Updated the population diagram examples notebook to use the new method of setting the active molecule in the grid
- Added tests for the filtered population diagram window, line filter expression module, center view, and model range extension
- Replaced the keyboard shortcut `if/elif` chain in `InteractionHandler` with a declarative keymap: the new `KeyBindings` module holds the default key map (`DEFAULT_KEYMAP`, action ID to key chords), turns key events into chords and formats them for display (`chord_from_event`, `format_chord`, `shortcut_text`), and provides an `ActionRegistry` that dispatches key presses and rejects conflicting bindings. Added tests for the key bindings
- The line list filter's property labels and keys now come from the shared property list (e.g. `Quantum lev_up` is now `Upper level (lev_up)`, `Species` is now `Molecule (species)`, and the table view's added-column keys use the shared keys such as `qn_upper:J`); `vib_band_label` moved to `LineFilterExpression`
- Bumped version to `v5.03.04`

---

## v5.03.03 - August 11, 2026

### New Features

#### GUI Improvements
- Added the ability to sort molecules in the control panel by their properties (new `Sort Molecules` option in the Molecules menu)
- Added a new `Bulk Apply Properties` popout window to the Molecules menu for applying parameter values to many molecules at once
- Added `N Cols` and `N Rows` fields to the control panel when in the Line Grid view
- Updated the Sample Manager window: the loaded sample is now saved to `SampleConfig.json` and can be restored on startup via the new `restore_sample_on_startup` user setting (user settings version bumped to 1.4)
- Clicking on the text label of a line in the line inspection view now also highlights the line
- Added a match sampling toggle to the Residual Spectrum Plot module

#### Keyboard Shortcuts
- Added the `C` key to open the Center View dialog for centering the GUI on a specific wavelength
- Holding `Shift` while advancing or retreating the plot start (`>` / `<`) now moves by half of the current plot range

#### Data
- Updated the list of available HITRAN isotopologues (additional SO2, NO2, OCS, HCOOH, SO and CH3F isotopologues, plus H3+, CH3, S2, COFCl, HONO and ClNO2). Note: the new entries will not work until the `hitran` module of `astroquery` is updated to include them

### Bug Fixes
- Fixed various bugs with the Line Grid view
- Fixed model lines not honoring the pixel sampling setting in the main plot grid
- The Save Line function now uses the actual selection range (`current_selection`) instead of the nearest pixels in the wavelength array (`selected_wave`)
- Fixed an issue with the loading order of the Manage Sample function that caused the control panel to get out of sync

### Code Quality
- Added `SampleConfig.json` to `.gitignore`
- Bumped version to `v5.03.03`

---

## v5.03.02 - June 09, 2026

### New Features

#### GUI Improvements
- Added a new iSLAT logo, now used as the application window icon (WIP)
- Added the ability to drag and drop molecules in the control panel to reorder them
- Added a new `View Line List` window (with search, refresh and `Export CSV…`) opened from the molecule right-click menu
- Added a `Download and Add to iSLAT` button to the HITRAN query window
- Added a new merge molecules function to the GUI and `MoleculeDict` (`Merge Selected` in the molecule right-click menu)
- Added a WIP `SampleManagerWindow` to the Spectral Functions menu (`Manage Sample…`)
- Updated scrolling to work across platforms
- Plot start/range values are now displayed with general (`g`) formatting at 4 significant digits, with increased precision

#### Population Diagram
- Added percentile and exact value options to the population diagram axis settings
- Added a WIP `Shape By` option to the population diagram axis settings menu

#### Keyboard Shortcuts
- Changed the keybind for advancing and retreating the plot start to `>` / `<` instead of `N` / `Shift+N`

#### Plotting API
- The model line width and alpha used by the `SpectrumPanel` generate plot method are now configurable via kwargs, and model lines are more visible in the three panel view

### Bug Fixes
- Fixed a bug where the `Molecule` class would use the wrong pixel resolution when calculating its flux
- Fixed a bug in the `FullSpectrumPlot` where setting the wave min/max overrode the plot range set from the GUI
- The save figure function of the `FullSpectrumView` now uses the wave min/max values from the GUI
- Fixed the legend toggle not syncing, and fixed the toggle legend state not being respected when a molecule's visibility is updated

### Code Quality
- Updated comment/docstring formatting in several files
- Bumped version to `v5.03.02`

---

## v5.03.01 - May 27, 2026

### Plotting System Refactor
- Completed the migration of the GUI plotting onto the view-based architecture: the `PlotRenderer` class has been deleted and `MainPlot` now delegates rendering to the active `PlotView`
- Added a new `CompositePlot` abstract base class; `MainPlotGrid`, `FitLinesPlotGrid` and `StackedSpectralPanel` now inherit from it
- Moved fit rendering from `MainPlotGrid` to the `SpectrumPanel` class, and moved active-line handling onto `BasePlot` (implemented by `LineInspectionPlot` and `PopulationDiagramPlot`)
- Moved the flux integral calculation from `LineAnalyzer` to a new `spectral_utils` module
- Moved line property labels and names into the `MoleculeLine` class
- The `Spectrum` class now owns the Keplerian FWHM

### New Features

#### Plot Views
- Added a new `Views` drop-down menu to the top bar for switching between plot views
- Added new `PopulationDiagramView`, `LineInspectionView`, `SpectrumPanelView` and `FitLinesPlotGridView` ("Line Grid") views
- Views now control their own right-click context menus; added `Switch to …` options to move between views, a `Save Figure…` option on every view's context menu, and `Open in Full Spectrum` / `Open in Three Panel` interactions
- Added a toggle in the GUI to scale the full spectrum view by data density instead of wavelength
- The Line Grid view can toggle the visibility of model lines, and opening a line in the three panel view opens a span that encompasses that line
- Added the `T` key to toggle the three panel view

#### Population Diagram
- Added log scale and percentile cutoff options to the population diagram `Color By…` function, with suggested log scale fields in the color-by window
- Added an `Axis Settings…` dialog to the population diagram right-click menu, including FWHM and quantum-state-label axis options
- Shift-clicking any line on the population diagram now sets the line inspection plot to that line
- Added a `Save Active Lines as Line List…` option to the population diagram context menu

#### Line Inspection
- Added right-click context options to the line inspection plot: save/fit the current line, run the deblender, save all lines in range, hide/show the total model, match the spectrum to the inspection range, and center the spectrum on the inspection location

#### Quantum State Schemas
- Added new `QuantumStateSchema` and `HITRANQuantumSchemas` infrastructure for parsing HITRAN quantum state labels per molecule, used by the population diagram and line list filtering
- Added a new `PlotAxisRegistry` for axis and label specification

#### GUI Improvements
- Added a new `Import Parameters From File` function to the top bar
- Added `Change Line List…` and `Delete` options to the molecule right-click menu; the default active molecule can now be deleted from the control panel
- Removed the plus and x buttons from the `FileInteractionPane` and moved their functionality to the other buttons
- Removed the word "Toggle" from the toggle buttons so they take up less space in the GUI
- Made scrolling work correctly in the control panel

#### Fitting
- Widened the `Slabfit` parameter bounds (`n_mol` upper bound raised to 1e35, log radius upper bound raised to 8.0)

### Bug Fixes
- Fixed a bug where toggling a molecule's visibility ON in the spectrum panel did not plot the molecule if it had no existing artists
- Fixed summed flux not updating correctly in the three panel view
- Fixed `FullSpectrumPlot`/`FullSpectrumView` not updating with molecule parameter changes, and the residual spectrum plot not updating when a new spectrum is loaded
- Fixed residual spectrum plot models and chi² values not updating when control panel fields were changed, and fixed molecule flux still being counted in the residuals regardless of visibility
- Fixed the main plot grid not correctly using the global wavelength range value from the control panel
- Fixed x-axis labels overlapping in the full spectrum view
- Fixed the atomic lines toggle error and the full spectrum view molecule visibility toggle
- Fixed the toggle full spectrum button, click events in the `LineInspectionView`, and the toggle total model function across the different views
- Fixed an error when deleting a molecule that was created via the duplication function
- Fixed an error message from the tooltip code

### Code Quality
- Removed unused code from `MainPlot`, `BasePlot` and other plotting classes
- Updated the README with the Zenodo DOI and citation for version 5
- Bumped version to `v5.03.01`

---

## v5.03.00 - May 03, 2026

### New Features

#### Multiple Active Molecules
- Added the ability to select multiple active molecules; the active set is now managed by `MoleculeDict` (`active_molecule`, `comparison_molecules`, `get_active_set`, `toggle_comparison_molecule`, `promote_to_active_molecule`)
- The line inspection plot and its legend now render all active molecules
- Draft population diagram support for the current set of active molecules from within the UI

#### Instrumental Profiles
- Added the ability to set instrumental profiles for determining the resolving power in the control panel (`Constant FWHM` or `JWST MIRI MRS` wavelength-dependent R(λ)); profiles are defined in the new `InstrumentalProfiles` module
- Split the FWHM control into `Inst. FWHM` and `Kep. FWHM` fields (Keplerian broadening is added in quadrature with the instrumental profile)
- Added a new readout to the data field that displays the instrumental, Keplerian, and convolved FWHM

#### Molecule Right-Click Menu
- Added a new context menu that opens when a molecule name is right-clicked in the control panel, with `Export Model` and `Filter Line List` options
- Added a new `LineListFilterWindow` with tooltips, an `Apply to Molecule` button, and an export to `.par` button

#### Population Diagram & Line Inspection
- Refactored the population diagram plot for more flexible plotting options and added a new `Population_Diagram_Examples.ipynb` notebook
- Added a right-click context menu to the population diagram exposing the color-by functionality, including line center opacity as a color-by option
- Added right-click options to the line inspection plot

#### GUI Improvements
- Moved the plot step controls to the top bar instead of the control panel
- Reorganized the GUI menus and added tooltips to the drop-down menu functions
- Added a drop-down selection to the file interaction pane for switching between spectra when a sample is loaded
- The data field now extends to the bottom of the window automatically
- When a slab fit finishes, the control panel is now updated with the new parameter values
- Added new `ControlField`/`ControlSurface` abstractions that allow GUI components to register fields in various control locations

#### Fitting & Data Processing
- First draft of the `Slabfit` refactor (`SlabModel`, `FitParameter`, `FitResult`, with `from_molecule`/`from_intensity`/`from_line_list`/`from_spectrum` constructors)
- Reworked `MoleculeDict` flux summation to work more consistently with different molecule FWHMs/grid sizes

### Bug Fixes
- Fixed the population diagram rendering with all molecules on launch
- Fixed the line inspection threshold being ignored
- Fixed an issue with the `MoleculeDict` and `FullSpectrumView` residual toggle
- Fixed an incorrect saved lines toggle
- Fixed the active molecule being overridden when multiple molecules are selected
- Fixed an incorrect callback attribute check in the `ControlPanel`
- Fixed an issue with the Subtract Models from Data function and added tests for it

### Code Quality
- Refactored `MainPlot`, `MainPlotGrid` and `ThreePanelView` to make better use of the view and `BasePlot` based infrastructure; `ThreePanelView` now composes a `MainPlotGrid` in the same fashion as `FullSpectrumView`
- Removed old/unused code from the interaction handler, `iSLAT` class, `MainPlot` and `PlotRenderer`
- Bumped version to `v5.03.00`

---

## v5.02.05 - April 12, 2026

### Plotting Module Refactor
- Introduced a new abstract `StackedSpectralPanel` class that composes an arbitrary number of `SpectralPanel` objects, with concrete `SpectrumPanel` and `ResidualPanel` implementations
- Added a new `ResidualSpectrumPlot` class (a subclass of `FullSpectrumPlot`) with an additional residual sub-panel and chi² calculation per panel
- Added new `OpticalDepthPanel` and `OpticalDepthSpectrumPlot` classes for plotting τ(λ), with a new `Optical_Depth_Examples.ipynb` notebook
- Split the `CompositeStackedPanel` class (merged cells from two source plots) into its own file
- `FullSpectrumView` now works with any class that implements `StackedSpectralPanel`
- Added WIP shading for gaps in data (`GapMode`) and a WIP option to scale the x-axis by data density instead of wavelength (`XScaling`)
- Started a legend handling refactor (`LegendStrategy`, `StandardLegend`, `MoleculeColorLegend`)
- `PopulationDiagramPlot` can now be used with bare `Intensity` objects
- Improved `BasePlot` behaviour in notebooks (figure management and embedding)

### New Features

#### Data Types
- Added support for format-neutral line data sources in `Molecule`, `MoleculeDict` and `MoleculeLineList`: a `line_data_source` path plus a `line_format` (`hitran`, `csv`, or `saved`) handled by the new `line_list_readers` module
- Added an experimental wavelength-dependent resolving power to the `Spectrum` class, and a `reset` method for reusing a `Spectrum` object with different parameters
- Added additional batch calculation methods to the `Intensity` class
- `Slabfit` now exports results as JSON by default

#### GUI Improvements
- Experimental residual spectrum toggle in the full spectrum view (`R` key)
- Added a new `Load Parameters From File (Ctrl+Shift+L)` button to let the user select a specific parameter file to load
- Added new buttons/keybinds to advance or reverse the plot start by the current range value
- When a line list is not set when running a slab fit, the user is now prompted to select one
- Refactored the control panel and plot view classes to allow for dynamically created control panel fields

### Performance Improvements
- Reworked many calculations in the `Intensity` and `Spectrum` classes to use in-place operations, vectorized more operations, and reduced the number of temporary arrays created, especially in the blended line processing
- Added a unique-wavelength summarization step to the `Spectrum` class for when multiple intensity components share the same wavelength
- Added `wavelength_range` to the `Intensity`/`Molecule` hash functions to allow caching of intensity arrays for different wavelength ranges
- Improved the startup import call chain to avoid circular imports and speed up startup time

### Bug Fixes
- Fixed the population diagram plot having incorrect lines, and refactored the intensity table methods
- Fixed the full spectrum view theme not persisting
- Fixed annotations and gap detection when the gap mode is set to skip in the residual/full spectrum plots
- Fixed a bug when loading new data in the full spectrum / residual views
- Fixed the distance and stellar RV fields not being visible by default after the control panel changes, and fixed the display range field not syncing between views
- Fixed the attribute assignment for the `spectres` flag in `Molecule.py`
- Fixed a notebook embedding error and pyplot figure management in the `BasePlot` class

### Code Quality
- Added a `pytest` test suite (`tests/`) covering the data types, data processing, plotting and GUI modules
- Added an `__init__` file to the `Widgets` folder
- Updated the plotting example notebooks
- Bumped version to `v5.02.05`

---

## v5.02.04 - April 12, 2026

### New Features
- Updated the `Molecule` and `Spectrum` classes to use flux-conserving resampling in the same fashion as the match pixel sampling function

### Bug Fixes
- Fixed the toggle legend keybind to work correctly
- Fixed the file dialog not opening on top of other windows
- Disabled the data field output when the match spectral sampling button is toggled
- Fixed the `MainPlot` class clearing the line inspection plot when the model pixel resolution is updated

### Code Quality
- Bumped version to `v5.02.04`

---

## v5.02.03 - March 08, 2026

### Plotting System Refactor
- Major refactor of the plotting system to use a modular, view-based architecture with new `PlotView` classes for different plot layouts
- Introduced switchable plot views (`ThreePanelView`, `FullSpectrumView`) eliminating scattered conditional checks throughout the codebase
- Refactored `PlotRenderer` and related plotting classes for more flexible rendering of lines and improved inheritance structure
- Refactored the output full spectrum functionality into `FullSpectrumView`, eliminating the separate `OutputFullSpectrum` module
- Speed improvements to the plotting API
- Updated the full spectrum PDF output to use dynamic tick spacing based on panel width instead of hardcoded 0.25 μm
- Reformatted the `FitLinesPlotGrid` output plot for improved readability and formatting
- Updated the export models window and GUI output

### Theming
- Added automatic system theme syncing — the GUI now detects and updates when the macOS system theme changes
- Removed old theme files and updated `DefaultUserSettings` to use auto theming by default
- Added a new experimental `DisplayConfig` file for plot styling configuration
- Updated theme files to use a wider model line width
- GUI theming adjustments to use `ttk` instead of `tk` in several places for more consistent styling
- Updates to theming of legends and model line width/alpha
- Updates to plotting modules to work with the theming functionality

### New Features

#### Keyboard Shortcuts
- Added `V` key to toggle the visibility of the active molecule
- Added `Shift+V` to toggle all molecule visibilities at once

#### Batch Fitting
- First version of new batch fitting system using a configuration file
- Batch fitting parallelization and debugging improvements
- PDF saving improvements in `BatchFittingService`

#### Data Processing
- Refactored the `DataProcessing` module for more modular and independent operation of the fitting engine and line analyzer, removing direct dependencies on the main iSLAT instance
- Centralized stellar RV application logic to `MoleculeDict.apply_stellar_rv`, ensuring consistent RV correction across the app
- The match spectral sampling button now accounts for both stellar and per-molecule RV when matching, and also matches molecule models in addition to the sum
- Updated the HITRAN download query to use the min and max wavelength settings from user settings
- Added min/max wavelength settings to default and user settings JSON files
- Updated user settings version number to 1.2

#### LineListMaker & Data Export
- Added new `LineListMaker` module and an example notebook
- Updated `LineListMaker` and `MoleculeLineList` modules to accept a DataFrame to override partition function information
- Created two new example notebooks for generating line lists in CSV and Parquet formats
- Made modifications to `MoleculeLineList`, `FileHandling`, and `Hitran_data` modules to support new export functionalities
- Added `get_wavelengths` method to `MoleculeLineList` that returns an array of line wavelengths

#### GUI Improvements
- Updated `ControlPanel` and `FileInteractionPane` formatting
- Adjustments to control panel molecule label formatting
- Windows control panel formatting update
- Made the X buttons use the standard "x" character instead of the Unicode multiplication sign
- Updated the atomic lines load message to use the debug logger module

#### Example Notebooks
- Added `Advanced_Plotting_API.ipynb` — advanced plotting API examples
- Added `Generate_CSV_LineList_Example.ipynb` and `Generate_Parquet_Example.ipynb` — line list export examples
- Added `LineListMaker_Examples.ipynb` — LineListMaker module examples
- Updated and improved existing plotting example notebooks

#### PerformanceLogger
- Experimental update to the `PerformanceLogger` API to enable memory usage tracking

### Bug Fixes
- Fixed the toggle legend button not preserving the on/off state when plots are updated
- Fixed the toggle legend behavior to support the same state persistence as other toggles
- Fixed the atomic/saved lines toggle state not being respected when the plot view was switched
- Fixed overplotting of sample spectra when in the `FullSpectrumPlot` view
- Fixed fits not rendering correctly in the line inspection plot
- Fixed the load spectrum button not opening the file dialog when a default spectra file was set in user settings
- Fixed the output of the full spectrum to PDF
- Fixed the fit saved lines function not using the output file from the GUI correctly
- Fixed line list selection dialogs from fitting functions not correctly updating the GUI with the newly loaded line list
- Fixed line save outputting incorrect fields

### Code Quality
- Removed unused files and cleaned up old modules
- Updated README for version documentation
- Bumped version to `v5.02.03`

---

## v5.02.02 - February 08, 2026

### iSLAT Package
- Added new project toml file to define the package
- As of commit [10eec...](https://github.com/John-M87/iSLATTests/commit/10eec425a25fd7973497b52d9acfad376b0c355c) (Made iSLAT installable as a package) you will need to do one of the follow to run the notebooks on this branch:
    - Run ``pip install -e .`` from the project root (i.e. the directory where the `pyproject.toml` is located)
    - Run ``pip install -e git://github.com/John-M87/iSLATTests.git@{ tag name }#egg={ desired egg name }`` (Untested)
    - In the future you will be able to pip install as usual
- Updated some files (such as iSLAT-launch.py) to remove code that is no longer needed
- Added a new `iSLAT` console command when installed as a package
    - When you type `iSLAT` into the command line it will auto run a start script and launch the GUI
    - Could be used with a bat file if desired

### New Features

#### GUI Improvements
- Added a new plus button next to the load spectrum button
    - Lets you add multiple spectra to be used as a sample
    - When a sample is loaded the Fit Saved Lines to Sample function automatically uses it
    - When a sample is loaded you are also able to use the left and right arrow keys to dynamically move between the loaded spectra

#### Example Notebooks
- Edited all Notebooks to use a regular import for iSLAT instead of the sys path appending method

### Bug Fixes
- Updated HITRANdata file path in the FileHandling module

### Code Quality
- Bumped version to `v5.02.02`

---

## v5.02.01 - February 07, 2026

### New Features

#### User Settings System
- Added a versioning system for user settings (`user_settings_version` field in `DefaultUserSettings.json`)
- User settings are now automatically migrated when the default version is bumped: new fields are added, removed fields are pruned, and key order matches the defaults file
- If `UserSettings.json` does not exist, it is now created from `DefaultUserSettings.json` with `first_startup` set to `true`
- The `first_startup` and `reload_default_files` flags are now correctly persisted back to `false` after the first launch
- Added `save_user_settings()` function for writing settings back to disk while handling theme dict-to-string conversion and stripping runtime-only keys

#### Full Spectrum Plot
- The full spectrum plot now updates automatically when a new spectrum file is loaded
- Wavelength range is recalculated and the figure is recreated when loading data that spans a different range
- The Tk canvas is properly rebuilt when the underlying matplotlib figure changes

#### Plotting Module Refactor
- Added new modular plot classes: `BasePlot`, `FullSpectrumPlot`, `LineInspectionPlot`, `PopulationDiagramPlot`, `MainPlotGrid`
- Refactored `PlotRenderer` and `MainPlot` to use the new plot classes for improved modularity
- Plot classes now clear previous axes with `fig.clf()` so regeneration doesn't stack on top
- Line inspection plot now includes information about lines in the current selection, displayed in the data field

#### GUI Improvements
- Added a toggle for the visibility of all molecules at once by pressing the "On" label in the control panel
- Changed the "Toggle Summed Flux" button label to "Toggle Total Model"
- Repositioned the X buttons for removing input and output files
- Updated tooltips for several control panel items
- First draft of model subtraction from data
- The toggle total model button now toggles the visibility of the total model line in the main plot, and the total model is now included in the full spectrum plot

#### Full Spectrum Mode
- Reworked full spectrum mode to work with instruments other than MIRI (MIRI output remains the same)
- First draft of updated pixel sampling using [spectres](https://github.com/ACCarnall/spectres) adaptation

#### Example Notebooks
- Reorganized example notebooks into `DataTypes`, `Interactive Widgets`, `Plotting`, and `Fitting` folders
- Added `DataTypes_Overview.ipynb` — overview of the data type classes
- Added `Molecule_Examples.ipynb` — examples for the Molecule class
- Added `MoleculeDict_Examples.ipynb` — creating, managing, and visualizing molecular data
- Added `MoleculeLineList_Examples.ipynb` — working with HITRAN line list data
- Added `Plotting_Examples.ipynb` — static plotting examples
- Added `Animated_Parameter_Evolution.ipynb` — animated parameter sweep plots
- Added 10 interactive widget notebooks: Bulk Parameter Explorer, Intensity Parameter Explorer, Full Spectrum Plot, Line Inspection, Molecule Parameters, Low-Level Spectrum Viewer, Molecule Selector Dropdown, Side-by-Side Comparison, Spectrum Builder, and Visibility Toggles

### Bug Fixes
- Fixed `reload_default_files` defaulting to `True` in `check_HITRAN()`, which caused default files to reload on every launch
- Fixed molecule color access when setting molecule from a new load
- Fixed incorrect caching behavior in FileHandling `__init__.py`
- Removed unused import of `defaultdict` from `Molecule.py`

### Code Quality
- Improved type hints in `Molecule` and `MoleculeDict` classes
- Updated `bulk_update_parameters` in `MoleculeDict` to accept multiple kinds of input for specifying which molecules to update
- Updated `safe_float` method in `MoleculeDict` with improved validation
- Added `UserSettings.json` to `.gitignore` and removed it from Git tracking
- Bumped version to `v5.02.01`

---

## v5.02.00 - February 05, 2026

### New Features

#### Keyboard Shortcuts
- Added `Ctrl+S` and `Ctrl+L` shortcuts to save and load spectrum parameters from the top bar menu
- Added `Ctrl+Shift+F` shortcut for Output Full Spectrum
- Added `F` key to toggle full spectrum view
- Added `Ctrl+F` (or `Cmd+F` on Mac) to open the full spectrum in a new window
- Added up/down arrow keys to cycle through molecules in the molecule list

#### Full Spectrum View
- Added the ability to span select on the full spectrum plot, which triggers a switch back to the 3 plot grid
- Made atomic and saved lines toggles work correctly in full spectrum plot mode

#### User Settings
- Added `default_spectra_file_to_load` setting to allow loading a default spectrum file on startup
- Added `save_fit_plot_grid_directly_to_PDF` user setting
- Added setting to update save file names in the user molecules CSV
- Added new default setting for line list file in configuration files
- Added global setting for intensity calculation method (`curve_growth`, `curve_growth_no_overlap`, or `radex`)

#### Batch Fitting
- Implemented multi-processing in batch fitting service using ProcessPoolExecutor for improved performance
- Created new data processing service files for batch fitting, deblending, and line saving
- Reworked TopBar file to use new helper service classes

#### UI Improvements
- Added tooltip to the load spectrum button indicating Ctrl/Cmd click functionality
- Ctrl+clicking the load spectrum button now also loads the spectrum's parameters if they exist
- Added scroll bar to fit lines sample window
- Added minimum size for subplot cells in plot grid window
- When fitting a sample with no input line list, the selection dialog now opens automatically

### Performance Improvements
- Created new PerformanceLogger module to track execution time of key functions
- Integrated PerformanceLogger into iSlat, MoleculeDict, Molecule, Intensity, and MoleculeLineList classes
- Made GUI loading asynchronous on startup
- Added parallelization to spectrum calculations with improved performance logging
- Added caching for HITRAN data files to reduce load times
- Reworked HITRAN caching system
- Optimized the `_get_pandas_dataframe` method of the MoleculeLineList class
- Made optimization changes to the population diagram and line inspection plots
- Population diagram now renders on startup
- Fixed issue where all molecules were being rendered even when not visible

### Bug Fixes
- Fixed minor bug with setting output line measurements
- Fixed batch fitting to output correct columns
- Fixed setting span extent on main plot
- Corrected datatype handling in iSLATFileHandling.py
- Fixed minor bug when exiting the line list selection dialog
- Fixed thermal broadening calculation to properly access molar mass from MoleculeLineList
- Fixed save figure button in plot grid window
- Fixed file path for the example data folder to use the correct variable name

### Data & Configuration Updates
- Updated HITRAN catalog year from 2020 to 2024 in multiple files
- Updated default configuration and molecule list files to remove "2020" from HITRAN data file paths
- Updated default user settings file
- Reformatted output of fit saved lines CSV file to move info fields to after xmin/xmax and before flux/err fields

### Code Quality
- Changed usage of `np.trapz` to `np.trapezoid` for numerical integration (numpy deprecation fix)
- Removed debug print statements from InteractionHandler and other modules
- Cleaned up leftover code
- Updated gitignore to ignore files in the example data folder that are not the provided data files
- Updated the requirements file to specify the minimum version for several packages
- Added a version field to the user settings file, planning to implement version checking and add the file to the gitignore

---

## v5.01.00 - Beta Release

### Key Updates from v5.00.00
- Further improvements in speed and computational efficiency
- The slab model now accounts for line opacity overlap and mutual saturation, which is particularly important in the case of water ortho-para lines that overlap (see Figure 5 in [Banzatti et al. 2025](https://ui.adsabs.harvard.edu/abs/2025AJ....169..165B/abstract))
- New functionality to display and save the full spectrum to obtain something similar to Figures 1-4 in [Banzatti et al. 2025](https://ui.adsabs.harvard.edu/abs/2025AJ....169..165B/abstract) (warning: for now this is optimized for JWST MIRI spectra only!)
    - "Output full spectrum" in the spectrum parameters menu saves the full spectral range as a single-page PDF file that can be directly included in a paper
    - "Display full spectrum" in the spectrum parameters menu opens a new interactive window to view the full spectrum at the same time as the set of plots in the GUI, to display, for instance, on a second large screen
    - "Toggle full spectrum" in the main GUI toggles an interactive view of the full spectrum in the main window, by replacing the default zoomed-in plots
- The thermal broadening is calculated and displayed for reference for each molecule at the temperature set by the user
- The molar mass of each molecule is now saved in their respective HITRAN files

---

## v5.00.00 - Beta Release

### Main Updates from Version 4
- Substantial speed improvement from global refactoring of the code and data architecture
- Improved management of molecular models (now including the option to have individual RV shift and broadening)
- New function to measure line fluxes on a sample rather than on single spectrum ("Fit Saved Lines to sample")
- Several improvements to GUI organization and interactivity