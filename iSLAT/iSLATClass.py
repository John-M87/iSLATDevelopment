# Import necessary modules
import os
import sys
import time
from typing import TYPE_CHECKING

import numpy as np

from . import Constants as c
from .Modules.DataTypes.Molecule import Molecule
from .Modules.DataTypes.MoleculeDict import MoleculeDict
from .Modules.DataTypes.ParameterSet import (
    ApplyResult,
    ParameterSet,
    ParameterSetStore,
    read_parameter_sets_json,
    write_parameter_sets_json,
)

# Performance logging - import early for startup timing
from .Modules.Debug.PerformanceLogger import (
    PerformanceSection,
    get_performance_summary,
    log_timing,
    mark_startup_begin,
    reset_performance_data,
)
from .Modules.FileHandling.iSLATFileHandling import (
    example_data_folder_path,
    hitran_data_folder_path,
    load_control_panel_fields_config,
    load_sample_config,
    load_user_settings,
    molsave_file_name,
    read_default_csv,
    read_default_molecule_parameters,
    read_from_user_csv,
    read_full_molecule_parameters,
    read_initial_molecule_parameters,
    read_spectral_data,
    save_folder_path,
    save_sample_config,
    save_user_settings,
)
from .Modules.FileHandling.line_list_paths import to_portable_line_list_path

if TYPE_CHECKING:
    from os import PathLike

class iSLAT:
    """
    iSLAT class to handle the iSLAT functionalities.
    This class is used to initialize the iSLAT application, load user settings, and manage the main functionalities.
    """

    def __init__(self):
        """
        Initialize the iSLAT application with minimal setup.
        """
        # Start performance tracking
        reset_performance_data()
        mark_startup_begin()
        init_start = time.perf_counter()
        
        # === CORE STATE ===
        self._user_settings = None
        self.GUI = None
        
        # Initialize collections
        self.molecules_dict = MoleculeDict()
        # (active_molecule, comparison_molecules, and their callbacks are
        # owned by self.molecules_dict)
        
        # === LAZY LOADING FLAGS ===
        self._initial_molecule_parameters = None
        self._molecules_parameters_default = None
        self._default_molecule_csv_data = None
        self._user_saved_molecules = None
        self._molecules_data_default = None
        self._molecules_loaded = False  # Track if molecules have been initialized
        
        # === MOLECULE CONSTANTS ===
        # Define molecule constants (use tuples for immutability and performance)
        self.mols = ("H2", "HD", "H2O", "H218O", "CO2", "13CO2", "CO", "13CO", "C18O", "CH4", "HCN", "H13CN", "NH3", "OH", "C2H2", "13CCH2", "C2H4", "C4H2", "C2H6", "HC3N")
        self.basem = ("H2", "H2", "H2O", "H2O", "CO2", "CO2", "CO", "CO", "CO", "CH4", "HCN", "HCN", "NH3", "OH", "C2H2", "C2H2", "C2H4", "C4H2", "C2H6", "HC3N")
        self.isot = (1, 2, 1, 2, 1, 2, 1, 2, 3, 1, 1, 2, 1, 1, 1, 2, 1, 1, 1, 1)

        # === DATA CONTAINERS ===
        self.hitran_data = {}
        #self._hitran_file_cache = {}  # Cache for HITRAN file data to avoid re-reading
        self._input_line_list: str | PathLike | None = self._load_default_line_list()
        self._line_list_change_callbacks: list = []
        self.output_line_measurements = None
        
        # Parameter sets opened or saved this session (see open_parameter_set)
        self.parameter_sets = ParameterSetStore()

        # === SAMPLE SPECTRA ===
        self.sample_spectra: list[str] = []       # file paths of all spectra in the sample
        self.sample_spectra_index: int = 0        # index into sample_spectra for currently displayed spectrum
        self.sample_spectra_params: dict[str, str] = {}  # spectrum path -> parameter file path (optional override)
        self.sample_spectra_overrides: dict[str, dict[str, float]] = {}  # spectrum path -> {global field key -> value}
        self._global_fields_config: dict | None = None  # cached global_fields from ControlPanelFields.json
        self._suppress_sample_save: bool = False  # guard against saving while restoring
        
        # === PERFORMANCE FLAGS ===
        self._use_parallel_processing = False
        
        log_timing("iSLAT.__init__", time.perf_counter() - init_start)

    def _load_default_line_list(self) -> str | None:
        """
        Load the default line list from user settings if configured.
        
        Returns
        -------
        str or None
            Path to the default line list file, or None if not configured or file doesn't exist.
        """
        default_line_list = self.user_settings.get("default_line_list_to_load", None)
        
        if default_line_list is not None:
            if os.path.exists(default_line_list):
                return default_line_list
            else:
                print(f"Warning: Default line list file not found: {default_line_list}")
        
        return None

    # --- input_line_list property -----------------------------------------

    @property
    def input_line_list(self) -> str | None:
        """Path to the currently loaded input line list file."""
        return self._input_line_list

    @input_line_list.setter
    def input_line_list(self, value: str | None) -> None:
        old = self._input_line_list
        self._input_line_list = value
        if old != value:
            for cb in list(self._line_list_change_callbacks):
                try:
                    cb(value)
                except Exception as exc:
                    print(f"iSLAT: line-list callback error: {exc}")

    def add_line_list_change_callback(self, cb) -> None:
        """Register *cb* to be called with the new path when :attr:`input_line_list` changes."""
        if cb not in self._line_list_change_callbacks:
            self._line_list_change_callbacks.append(cb)

    def remove_line_list_change_callback(self, cb) -> None:
        """Unregister a previously registered line-list change callback."""
        try:
            self._line_list_change_callbacks.remove(cb)
        except ValueError:
            pass

    # === MOLECULE MANAGEMENT METHODS ===
    def _set_initial_active_molecule(self):
        """Set the initial active molecule based on user settings and available molecules."""
        active_molecule_name = self.user_settings.get("default_active_molecule", "H2O")
        
        if active_molecule_name in self.molecules_dict:
            self.molecules_dict.active_molecule = self.molecules_dict[active_molecule_name]
        elif len(self.molecules_dict) > 0:
            # Fall back to the first molecule in the dictionary
            first_mol_name = next(iter(self.molecules_dict))
            self.molecules_dict.active_molecule = self.molecules_dict[first_mol_name]
            print(f"Default molecule '{active_molecule_name}' not found, using '{first_mol_name}'")

    def apply_parameter_set(self, parameter_set: ParameterSet) -> ApplyResult:
        """Make the loaded molecules match *parameter_set* in place (see ParameterSet.apply_to)."""
        if not hasattr(self, "molecules_dict"):
            self.molecules_dict = MoleculeDict()
        method = self.user_settings.get("intensity_calculation_method", "curve_growth")
        if self.molecules_dict.global_intensity_calculation_method != method:
            self.molecules_dict.global_intensity_calculation_method = method

        result = parameter_set.apply_to(self.molecules_dict, self.initial_molecule_parameters)
        if self.molecules_dict.active_molecule is None:
            self._set_initial_active_molecule()
        self._molecules_loaded = True

        for name, error in result.failed.items():
            print(f"Error loading molecule '{name}': {error}")
        print(f"Applied parameters {parameter_set.name or ''}: {result.summary()}")
        return result

    def open_parameter_set(self, parameter_set: ParameterSet, path: str | None = None) -> str:
        """Show *parameter_set* (read from *path*) as the active set; returns its name.

        The active set's current parameters stay in memory, so switching never
        loses edits; a set already opened from *path* is switched back to.
        """
        if not hasattr(self, "molecules_dict"):
            self.molecules_dict = MoleculeDict()
        return self.parameter_sets.open(parameter_set, self.molecules_dict, self.apply_parameter_set, path=path)

    def spectrum_parameter_file(self) -> str:
        """The save file of the loaded spectrum's parameters (it may not exist yet)."""
        spectrum_name = getattr(self, 'loaded_spectrum_name', 'unknown')
        base = os.path.splitext(spectrum_name)[0] if spectrum_name != "unknown" else "default"
        save_file = os.path.join(save_folder_path, f"{base}-{molsave_file_name}")
        old_style = os.path.join(save_folder_path, f"{base}.csv-{molsave_file_name}")
        return old_style if not os.path.exists(save_file) and os.path.exists(old_style) else save_file

    def save_parameters_to(self, path: str) -> str | None:
        """Write the molecules' parameters to *path*; that file's set becomes the active, saved set."""
        from .Modules.FileHandling.iSLATFileHandling import write_molecules_to_csv
        saved_file = write_molecules_to_csv(self.molecules_dict, file_path=os.path.dirname(path) or ".",
                                            file_name=os.path.basename(path))
        if saved_file:
            self.parameter_sets.mark_saved(self.molecules_dict, saved_file)
        return saved_file

    def save_parameter_sets_to(self, path: str) -> str:
        """Write every parameter set (unsaved edits included) to the JSON file *path*; returns it.

        Each set is stored as its name and the full molsave CSV text of its parameters.
        The sets stay as they are: this does not save them to their CSV files.
        """
        store = self.parameter_sets
        store.ensure_active(getattr(self, "molecules_dict", None))  # parameters in no set yet
        return write_parameter_sets_json(path, store.snapshot(getattr(self, "molecules_dict", None)), store.active)

    def load_parameter_sets_from(self, path: str) -> list[str]:
        """Add the parameter sets of the JSON file *path* to the session; returns their names.

        The sets already open are kept (clashing names get a number), and the set that
        was shown when the file was saved is shown.  Raises ``ValueError`` for a file
        that is not a parameter sets file.
        """
        sets, active = read_parameter_sets_json(
            path, update_save_file_names=self.user_settings.get("update_save_file_names_in_save_csv", False))
        if not hasattr(self, "molecules_dict"):
            self.molecules_dict = MoleculeDict()
        names = self.parameter_sets.add(sets, self.molecules_dict, self.apply_parameter_set, active=active)
        if names:
            self._refresh_gui_after_parameter_change()
        return names

    def parameter_sets_file_name(self) -> str:
        """A default name for the parameter sets JSON file of the loaded spectrum."""
        spectrum_name = getattr(self, "loaded_spectrum_name", None)
        base = os.path.splitext(spectrum_name)[0] if spectrum_name else "iSLAT"
        return f"{base}-parameter-sets.json"

    def revert_parameters(self) -> bool:
        """Restore the active parameter set to its last saved version; returns whether it did."""
        return self.parameter_sets.revert(self.molecules_dict, self.apply_parameter_set)

    def switch_parameter_set(self, name: str) -> None:
        """Show parameter set *name* (the current set's edits stay in memory) and refresh the GUI."""
        self.parameter_sets.switch(name, self.molecules_dict, self.apply_parameter_set)
        self._refresh_gui_after_parameter_change()

    def cycle_parameter_set(self, step: int) -> str | None:
        """Show the next (*step* > 0) or previous parameter set and refresh the GUI."""
        name = self.parameter_sets.cycle(step, self.molecules_dict, self.apply_parameter_set)
        if name is not None:
            self._refresh_gui_after_parameter_change()
        return name

    def close_parameter_set(self, name: str) -> None:
        """Forget parameter set *name*; closing the shown set shows a neighbouring one."""
        was_active = name == self.parameter_sets.active
        self.parameter_sets.close(name, self.molecules_dict, self.apply_parameter_set)
        if was_active and self.parameter_sets.active is not None:
            self._refresh_gui_after_parameter_change()

    def init_molecules(self, mole_save_data=None, use_parallel=False):
        """
        Initialize molecules with automatic optimization and spectrum-aware loading.
        
        Parameters
        ----------
        mole_save_data : dict, list, or None
            Molecule data to load. If None, loads from user_saved_molecules.
        spectrum_optimized : bool, default False
            If True, optimizes loading for the loaded spectrum's wavelength range.
        use_parallel : bool, default False
            If True, uses parallel processing for loading.
        """
        section = PerformanceSection("iSLAT.init_molecules")
        section.start()
        
        # Use parallel processing setting if not explicitly provided
        if not use_parallel:
            use_parallel = self._use_parallel_processing if hasattr(self, '_use_parallel_processing') else False
        
        # Lazy load user_saved_molecules if needed
        section.mark("load_user_saved_molecules")
        if mole_save_data is None:
            mole_save_data = self.user_saved_molecules

        # Validate and process input data
        if not mole_save_data:
            print("Warning: No molecule data provided for initialization")
            return False

        # Convert to list format efficiently
        section.mark("prepare_molecule_list")
        if isinstance(mole_save_data, dict):
            molecules_list = [mol for mol in mole_save_data.values() if mol.get("Molecule Name") and mol.get("Molecule Name") not in self.molecules_dict]
            parms = self.initial_molecule_parameters
        elif isinstance(mole_save_data, list):
            molecules_list = mole_save_data
            parms = self.initial_molecule_parameters
            parms['default'] = self.molecules_parameters_default

        if not molecules_list:
            print("No new molecules to load.")
            return False

        self.molecules_dict.global_intensity_calculation_method = self.user_settings.get("intensity_calculation_method", "curve_growth")

        if hasattr(self, "wavedata"):
                spectrum_range = (self.wave_data.min(), self.wave_data.max())
                self.molecules_dict.global_wavelength_range = spectrum_range

        try:
            section.mark("load_molecules")
            #start_time = time.time()
            results = self.molecules_dict.load_molecules(
                molecules_list, 
                parms,
            )
            section.mark("load_complete")
            
            #elapsed_time = time.time() - start_time
            #print(f"Loaded {len(results)} molecules in {elapsed_time:.3f}s")
            
            if results["success"] > 0:
                print(f"Loaded {results['success']} molecules")
            
            if results["failed"] > 0:
                print(f"Failed to load {results['failed']} molecules")
                for error in results["errors"]:
                    print(f"  - {error}")

            self._set_initial_active_molecule()
            store = getattr(self, "parameter_sets", None)
            if store is not None:
                store.ensure_active(self.molecules_dict)  # e.g. the startup molecules: "Untitled"
            
            section.end()
            section.get_breakdown(print_output=True)

            return True
                    
        except Exception as e:
            print(f"Error loading molecules: {e}")
            section.end()

    def add_molecule_from_hitran(self, refresh=True, hitran_files=None, molecule_names=None, use_parallel=False, name_popups=True):
        """
        Adds one or more molecules to the iSLAT instance from HITRAN files.
        
        Parameters:
        -----------
        refresh : bool
            Whether to refresh the GUI after adding molecules
        hitran_files : str or list
            Single file path or list of file paths. If None, opens file dialog for multiple selection
        molecule_names : str or list
            Single molecule name or list of molecule names corresponding to files
        use_parallel : bool, default False
            Whether to prefer parallel loading when beneficial
        """
        if hitran_files is None:
            from .Modules.GUI import GUI
            hitran_files = GUI.file_selector(title='Choose HITRAN Data Files (select multiple with Ctrl/Cmd)',
                                                  filetypes=[('PAR Files', '*.par')],
                                                  initialdir=hitran_data_folder_path,
                                                  allow_multiple=True,
                                                  use_abspath=True)
            
        if not hitran_files:
            print("No HITRAN files selected.")
            return False
        
        # Convert single file to list for consistent processing
        if isinstance(hitran_files, str):
            hitran_files = [hitran_files]
        
        # Convert molecule_names to list if provided as single string
        if molecule_names is not None and isinstance(molecule_names, str):
            molecule_names = [molecule_names]

        if molecule_names is None and name_popups:
            # Use popups to get names for each molecule
            from .Modules.GUI import GUI
            molecule_names = []
            for i, hitran_file in enumerate(hitran_files):
                molecule_name = GUI.add_molecule_name_popup(title=f"Assign label for {os.path.basename(hitran_file)}")
                if molecule_name:
                    molecule_names.append(molecule_name)
                else:
                    print(f"No name provided for {hitran_file}, using default.")
                    molecule_names.append(None)
        
        # Prepare molecule data
        molecules_data = []
        for i, hitran_file in enumerate(hitran_files):
            # Get molecule name for this file
            molecule_file_name = os.path.basename(hitran_file)
            # Keep sub-folders (e.g. HITRANdata/Custom/...) so the path still resolves after a save / reload.
            molecule_file_path = to_portable_line_list_path(hitran_file)
            if molecule_names is not None and i < len(molecule_names):
                molecule_label = molecule_names[i]
                
                molecule_name = molecule_names[i].translate({ord(i): None for i in '_$^{}'})
                molecule_name = molecule_name.translate({ord(i): "_" for i in ' -'})
            else:
                # Extract and clean molecule name from file name
                molecule_name = molecule_file_name
                # Clean up the molecule name for use as a Python identifier and display
                molecule_name = molecule_name.translate({ord(i): None for i in '_$^{}'})
                molecule_name = molecule_name.translate({ord(i): "_" for i in ' -'})
                if molecule_name and molecule_name[0].isdigit():
                    molecule_name = 'm_' + molecule_name
                molecule_name = molecule_name.upper()
                molecule_label = molecule_name
            
            # Create molecule data dictionary using existing format
            mol_data = {
                "name": molecule_name,
                "Molecule Name": molecule_name,
                "file": molecule_file_path,
                "hitran_data": hitran_file,
                "label": molecule_label,
                "Molecule Label": molecule_label
            }
            molecules_data.append(mol_data)
            print(f"mol_data is: {mol_data}")

        for mol_data, color in zip(molecules_data, self._new_molecule_colors(len(molecules_data))):
            mol_data["Color"] = color

        print(f"Loading {len(molecules_data)} HITRAN molecule(s)...")
        
        try:
            start_time = time.time()
            results = self.molecules_dict.load_molecules(
                molecules_data, 
                read_full_molecule_parameters(),
                update_global_parameters=False,
                strategy="auto",
                force_multiprocessing=use_parallel or getattr(self, '_use_parallel_processing', False)
            )
            elapsed_time = time.time() - start_time
            
            print(f"Loading completed in {elapsed_time:.3f}s")
            
            success_count = results.get("success", 0)
            if success_count > 0:
                print(f"Successfully loaded {success_count} molecules.")

                # Starting from no molecules (all deleted / empty save), pick an active one
                if self.active_molecule is None:
                    self._set_initial_active_molecule()

                # Refresh GUI if requested using existing GUI methods
                if refresh and hasattr(self, 'GUI') and self.GUI is not None:
                    try:
                        self.GUI.plot.update_model_plot()
                        self.GUI.control_panel.refresh_from_molecules_dict()
                        print("GUI molecule list and plot refreshed.")
                    except Exception as e:
                        print(f"Warning: Could not refresh GUI: {e}")
            else:
                print("No molecules were successfully loaded.")
            
            if results.get("failed", 0) > 0:
                print(f"Failed to load {results['failed']} molecules:")
                for error in results.get("errors", []):
                    print(f"  - {error}")
            
            return success_count > 0
                    
        except Exception as e:
            print(f"Error during molecule loading: {e}")
            print("No molecules were loaded due to the error.")
            return False

    def _new_molecule_colors(self, count: int) -> list[str]:
        """*count* colors for new molecules, unlike the loaded molecules' colors (theme colors first)."""
        from .Modules.Plotting.ModelOverlays import distinct_molecule_colors
        try:
            theme = self.user_settings.get("theme")
        except AttributeError:
            theme = None
        palette = theme.get("default_molecule_colors", ()) if isinstance(theme, dict) else ()
        molecules = getattr(self, "molecules_dict", None)
        used = [getattr(mol, "color", None) for mol in molecules.values()] if isinstance(molecules, dict) else []
        return distinct_molecule_colors(count, used=used, palette=palette)

    def check_HITRAN(self):
        """
        Checks that all expected HITRAN files are present and loads them efficiently.
        Only loads when specifically requested to avoid startup delays.
        """
        if not self.user_settings.get("auto_load_hitran", True):
            print("HITRAN auto-loading disabled. Files will be loaded on demand.")
            return
            
        print("Checking HITRAN files:")

        is_first = self.user_settings.get("first_startup", False)
        reload_files = self.user_settings.get("reload_default_files", False)

        if is_first or reload_files:
            print('First startup or reload_default_files is True. Loading default HITRAN files ...')
            from .Modules.Hitran_data import download_hitran_data
            
            for mol, bm, iso in zip(self.mols, self.basem, self.isot):
                hitran_file = f"DATAFILES/HITRANdata/data_Hitran_{mol}.par"
                if not os.path.exists(hitran_file):
                    print(f"WARNING: HITRAN file for {mol} not found at {hitran_file}")
                    try:
                        missed_mols = download_hitran_data(
                            [bm], [mol], [iso],
                            min_wave=self.user_settings.get("hitran_min_wave", 0.3),
                            max_wave=self.user_settings.get("hitran_max_wave", 1000.0),
                        )
                    except Exception as e:
                        print(f"ERROR: Failed to load HITRAN file for {mol}: {e}")
                    continue

            # Mark first startup as complete so we don't repeat this on next launch
            if is_first:
                self.user_settings["first_startup"] = False
            if reload_files:
                self.user_settings["reload_default_files"] = False
            save_user_settings(self.user_settings)
        else:
            print('Not the first startup and reload_default_files is False. Skipping HITRAN files loading.')

        print("Finished HITRAN file check.\n")
    
    def load_default_molecules(self, reset=True, use_parallel=False): # Needs updated
        """
        Loads default molecules into the molecules_dict with sequential loading by default.
        
        Parameters
        ----------
        reset : bool, optional
            If True, clears existing molecules before loading defaults. Default is True.
        use_parallel : bool, optional
            If True, uses parallel loading. Default is False for sequential loading.
        """
        # Initialize molecules_dict if needed
        if not hasattr(self, "molecules_dict"):
            self.molecules_dict = MoleculeDict()

        try:
            # Lazy load default molecule data
            if self.default_molecule_csv_data is None:
                print("Loading default molecule CSV data...")
                self.default_molecule_csv_data = read_default_csv()

            if not self.default_molecule_csv_data:
                print("Error: Could not load default molecule CSV data.")
                return

            if reset:
                self.open_parameter_set(ParameterSet(self.default_molecule_csv_data, name="Defaults"))
            else:
                use_parallel_loading = use_parallel or self.use_parallel_processing
                self.init_molecules(self.default_molecule_csv_data, use_parallel=use_parallel_loading)
            # Update GUI components
            if hasattr(self, 'GUI'):
                if hasattr(self.GUI, 'plot'):
                    self.GUI.plot.update_all_plots()
                if hasattr(self.GUI, 'control_panel'):
                    self.GUI.control_panel.refresh_from_molecules_dict()
                if hasattr(self.GUI, 'data_field'):
                    self.GUI.data_field.insert_text(
                        'Successfully loaded parameters from defaults',
                        clear_after=True
                    )
            print(f"Successfully loaded {len(self.molecules_dict)} default molecules.")
                
        except Exception as e:
            print(f"Error loading default molecules: {e}")
            raise

    def get_mole_save_data(self, spectrum_name=None):
        # Check to see if a save for the current spectrum file exists
        if spectrum_name is not None:
            file_name = spectrum_name
        elif hasattr(self, 'loaded_spectrum_name'):
            file_name = self.loaded_spectrum_name
        else:
            return None
        
        #if hasattr(self, 'loaded_spectrum_file') and self.loaded_spectrum_file:
        
        spectrum_base_name = os.path.splitext(file_name)[0]
        formatted_mol_save_file_name = f"{spectrum_base_name}-{molsave_file_name}"
        molsave_path = save_folder_path
        full_path = os.path.join(molsave_path, formatted_mol_save_file_name)
        alternative_path = os.path.join(molsave_path, f"{spectrum_base_name}.csv-{molsave_file_name}")
        if os.path.exists(full_path):
            print(f"Loading molecules from saved file: {full_path}")
            mole_save_data = read_from_user_csv(molsave_path, formatted_mol_save_file_name, update_save_file_names=self.user_settings.get("update_save_file_names_in_save_csv", False))
        elif os.path.exists(alternative_path):
            print(f"Loading molecules from old format saved file: {alternative_path}")
            mole_save_data = read_from_user_csv(molsave_path, f"{spectrum_base_name}.csv-{molsave_file_name}", update_save_file_names=self.user_settings.get("update_save_file_names_in_save_csv", False))
        else:
            print(f"Warning: Mole save path does not exist: {molsave_path}")
            mole_save_data = None

        return mole_save_data

    def _initialize_molecules_for_spectrum(self):
        """
        Initialize molecules optimized for the loaded spectrum's wavelength range.
        This method is called automatically after a spectrum is loaded.
        """
        if not hasattr(self, 'wave_data'):
            print("Warning: No spectrum data available for molecule optimization")
            return
            
        # Optimize wavelength range for the loaded spectrum
        spectrum_range = (self.wave_data.min(), self.wave_data.max())
        print(f"Initializing molecules for spectrum range: {spectrum_range[0]:.1f} - {spectrum_range[1]:.1f} µm")

        mole_save_data = self.user_saved_molecules
        
        try:
            # Initialize molecules with spectrum-optimized settings
            #start_time = time.time()
            
            # Use the most efficient initialization method with spectrum optimization
            self.init_molecules(mole_save_data=mole_save_data)

            #elapsed_time = time.time() - start_time
            self._molecules_loaded = True
            
            #print(f"Molecule initialization completed in {elapsed_time:.3f}s")
            #print(f"Loaded {len(self.molecules_dict)} molecules optimized for spectrum")
            
            # Print performance summary
            #self._print_performance_summary(elapsed_time)
                
        except Exception as e:
            print(f"Error initializing molecules for spectrum: {e}")
            self._molecules_loaded = False

    def _load_spectrum_parameters(self):
        """
        Load saved molecule parameters for the current spectrum.
        Looks for a save file matching the spectrum name and loads parameters if found.
        Falls back to default initialization if no save file exists.
        """
        if not hasattr(self, 'loaded_spectrum_name'):
            print("Warning: No spectrum loaded, cannot load parameters")
            self._initialize_molecules_for_spectrum()
            return
        
        save_file = self.spectrum_parameter_file()
        
        if not os.path.exists(save_file):
            print(f"No save file found at: {save_file}")
            print("Loading default molecule parameters instead.")
            # Notify GUI if available
            if hasattr(self, 'GUI') and self.GUI is not None:
                if hasattr(self.GUI, 'data_field') and self.GUI.data_field is not None:
                    self.GUI.data_field.insert_text(
                        f"No save file found at: {save_file}\nLoading default molecule parameters instead.",
                        clear_after=False
                    )
            self._initialize_molecules_for_spectrum()
            return
        
        try:
            print(f"Loading saved parameters from: {save_file}")
            mole_save_data = self.get_mole_save_data()
            if not mole_save_data:
                raise ValueError("the save file holds no molecules")

            start_time = time.time()
            self.open_parameter_set(ParameterSet(mole_save_data, name=os.path.basename(save_file)), path=save_file)
            elapsed_time = time.time() - start_time

            print(f"Successfully loaded {len(mole_save_data)} molecules from: {save_file}")
            print(f"Parameter loading completed in {elapsed_time:.3f}s")
            
            # Notify GUI if available
            if hasattr(self, 'GUI') and self.GUI is not None:
                if hasattr(self.GUI, 'data_field') and self.GUI.data_field is not None:
                    self.GUI.data_field.insert_text(
                        f'Loaded parameters from: {os.path.basename(save_file)}',
                        clear_after=False
                    )
            
        except Exception as e:
            print(f"Error loading parameters: {e}")
            print("Falling back to default molecule initialization.")
            self._initialize_molecules_for_spectrum()

    def _load_parameters_from_explicit_file(self, param_file: str) -> bool:
        """Load molecule parameters from an explicitly specified CSV file.

        Parameters
        ----------
        param_file : str
            Absolute path to the parameter save CSV file.

        Returns
        -------
        bool
            ``True`` on success, ``False`` on failure.
        """
        if not os.path.exists(param_file):
            print(f"[SampleManager] Parameter file not found: {param_file}")
            return False
        try:
            folder = os.path.dirname(param_file)
            fname  = os.path.basename(param_file)
            mole_save_data = read_from_user_csv(
                folder, fname,
                update_save_file_names=self.user_settings.get(
                    "update_save_file_names_in_save_csv", False
                ),
            )
            if not mole_save_data:
                print(f"[SampleManager] No molecule data in {param_file}")
                return False

            self.open_parameter_set(ParameterSet(mole_save_data, name=os.path.basename(param_file)), path=param_file)

            msg = f"Loaded parameters from: {os.path.basename(param_file)}"
            print(f"[SampleManager] {msg}")
            if hasattr(self, 'GUI') and self.GUI and hasattr(self.GUI, 'data_field'):
                self.GUI.data_field.insert_text(msg)
            return True
        except Exception as exc:
            print(f"[SampleManager] Error loading {param_file}: {exc}")
            return False

    # === SPECTRUM METHODS ===
    def _get_global_fields_config(self) -> dict:
        """Return (and cache) the ``global_fields`` section of ControlPanelFields.json."""
        if self._global_fields_config is None:
            config = load_control_panel_fields_config()
            self._global_fields_config = config.get("global_fields", {})
        return self._global_fields_config

    def _apply_sample_overrides(self, file_path: str) -> None:
        """Apply per-spectrum global-parameter overrides for *file_path*.

        Overrides are stored in :attr:`sample_spectra_overrides` keyed by the
        spectrum path.  Each override key is a field key from the
        ``global_fields`` section of ControlPanelFields.json (e.g. ``distance``,
        ``stellar_rv``); the value is set on ``molecules_dict`` via the field's
        ``property`` name.  Overrides are applied *after* any parameter file,
        so they win over parameter-file values.
        """
        overrides = self.sample_spectra_overrides.get(file_path)
        if not overrides:
            return
        fields = self._get_global_fields_config()
        for key, value in overrides.items():
            field_cfg = fields.get(key) or {}
            prop = field_cfg.get("property")
            if not prop:
                print(f"[SampleManager] Unknown global override '{key}' ignored")
                continue
            try:
                setattr(self.molecules_dict, prop, float(value))
            except Exception as exc:
                print(f"[SampleManager] Failed to apply override {key}={value}: {exc}")

    def save_sample_state(self) -> None:
        """Persist the current sample (files, param files, overrides) to SampleConfig.json.

        Every change to the sample goes through here, so the plot is told
        about it too (the Full Spectrum view can stack the sample's spectra).
        """
        if self._suppress_sample_save:
            return
        config = {
            "active_index": int(self.sample_spectra_index),
            "spectra": [
                {
                    "file": fp,
                    "param_file": self.sample_spectra_params.get(fp),
                    "overrides": self.sample_spectra_overrides.get(fp, {}),
                }
                for fp in self.sample_spectra
            ],
        }
        try:
            save_sample_config(config)
        except Exception as exc:
            print(f"[SampleManager] Could not save sample config: {exc}")
        self._notify_sample_changed()

    def _notify_sample_changed(self) -> None:
        """Tell the GUI plot (if any) that the sample changed."""
        plot = getattr(getattr(self, "GUI", None), "plot", None)
        handler = getattr(plot, "on_sample_changed", None)
        if callable(handler):
            try:
                handler()
            except Exception as exc:
                print(f"[SampleManager] Plot refresh after sample change failed: {exc}")

    def restore_sample_state(self) -> None:
        """Restore the sample list, parameter files and overrides from SampleConfig.json.

        Missing spectrum files are skipped (with a warning) by the loader.
        If a spectrum is currently loaded it is kept as the active entry:
        it is inserted at the front of the sample if not already present.
        """
        try:
            config = load_sample_config()
        except Exception as exc:
            print(f"[SampleManager] Could not load sample config: {exc}")
            return

        entries = config.get("spectra", [])
        if not entries:
            return

        self._suppress_sample_save = True
        try:
            self.sample_spectra = [e["file"] for e in entries]
            self.sample_spectra_params = {
                e["file"]: e["param_file"] for e in entries if e.get("param_file")
            }
            self.sample_spectra_overrides = {
                e["file"]: dict(e["overrides"]) for e in entries if e.get("overrides")
            }
            self.sample_spectra_index = int(config.get("active_index", 0))

            # Keep the currently displayed spectrum consistent with the sample
            loaded = getattr(self, "loaded_spectrum_file", None)
            if loaded:
                if loaded in self.sample_spectra:
                    self.sample_spectra_index = self.sample_spectra.index(loaded)
                else:
                    self.sample_spectra.insert(0, loaded)
                    self.sample_spectra_index = 0
        finally:
            self._suppress_sample_save = False

        print(f"Restored sample with {len(self.sample_spectra)} spectra from saved config.")
        self.save_sample_state()

    def add_sample_spectra(self, file_paths: list[str] | None = None):
        """
        Add spectra to the sample list.
        The currently loaded spectrum is automatically included as the first
        entry if it is not already in the list.  Duplicates are skipped.
        If file_paths is None, opens a file dialog for the user to select files.
        """
        if file_paths is None:
            from .Modules.GUI import GUI
            file_paths = GUI.file_selector(
                title='Select Additional Spectra for Sample',
                initialdir=example_data_folder_path,
                allow_multiple=True
            )
        
        if not file_paths:
            return
        
        # Normalise: file_selector may return a single string or a tuple
        if isinstance(file_paths, str):
            file_paths = [file_paths]
        else:
            file_paths = list(file_paths)
        
        # Ensure the currently loaded spectrum is the first entry
        if not self.sample_spectra:
            if hasattr(self, 'loaded_spectrum_file') and self.loaded_spectrum_file:
                self.sample_spectra.append(self.loaded_spectrum_file)
                self.sample_spectra_index = 0
        
        added = 0
        for fp in file_paths:
            if fp and os.path.exists(fp) and fp not in self.sample_spectra:
                self.sample_spectra.append(fp)
                added += 1
        
        if added:
            print(f"Added {added} spectra to sample list (total: {len(self.sample_spectra)})")
            self.save_sample_state()
            # Update the file interaction pane if GUI exists
            if hasattr(self, 'GUI') and self.GUI and hasattr(self.GUI, 'file_interaction_pane'):
                self.GUI.file_interaction_pane.update_file_label()
                self.GUI.data_field.insert_text(
                    f"Added {added} sample spectra ({len(self.sample_spectra)} total)"
                )

    def remove_sample_spectrum(self, index: int):
        """Remove the spectrum at *index* from the sample.

        Also purges any parameter-file assignment and global-parameter
        overrides associated with that spectrum, adjusts the active index,
        and persists the new sample state.
        """
        if not self.sample_spectra or index < 0 or index >= len(self.sample_spectra):
            return

        removed = self.sample_spectra.pop(index)
        self.sample_spectra_params.pop(removed, None)
        self.sample_spectra_overrides.pop(removed, None)

        cur = int(self.sample_spectra_index)
        if len(self.sample_spectra) == 0:
            self.sample_spectra_index = 0
        elif cur >= len(self.sample_spectra):
            self.sample_spectra_index = len(self.sample_spectra) - 1
        elif index < cur:
            self.sample_spectra_index = cur - 1

        self.save_sample_state()

    def clear_sample_spectra(self):
        """Remove all sample spectra."""
        self.sample_spectra.clear()
        self.sample_spectra_params.clear()
        self.sample_spectra_overrides.clear()
        self.sample_spectra_index = 0
        self.save_sample_state()
        print("Cleared all sample spectra.")
        if hasattr(self, 'GUI') and self.GUI and hasattr(self.GUI, 'file_interaction_pane'):
            self.GUI.file_interaction_pane.update_file_label()
            self.GUI.data_field.insert_text("Cleared all sample spectra")

    def switch_to_spectrum(self, index: int):
        """
        Switch the displayed spectrum.
        
        Parameters
        ----------
        index : int
            Index into sample_spectra (0..len-1).
        """
        if not self.sample_spectra:
            return
        
        # Wrap around
        index = index % len(self.sample_spectra)
        
        file_path = self.sample_spectra[index]
        if index == self.sample_spectra_index and getattr(self, 'loaded_spectrum_file', None) == file_path:
            return  # already showing this one
        
        if not os.path.exists(file_path):
            print(f"Sample spectrum file not found: {file_path}")
            return
        
        self.sample_spectra_index = index
        param_file = getattr(self, 'sample_spectra_params', {}).get(file_path)
        param_loaded = False
        if param_file and os.path.exists(param_file):
            self.load_spectrum(file_path=file_path)
            param_loaded = self._load_parameters_from_explicit_file(param_file)
        else:
            self.load_spectrum(file_path=file_path)
        
        # Per-spectrum global overrides win over parameter-file values
        overrides_applied = bool(self.sample_spectra_overrides.get(file_path))
        self._apply_sample_overrides(file_path)

        # load_spectrum() already refreshed the GUI, but the parameter file
        # and overrides are applied *after* that refresh, so the control
        # panel (and plot) would otherwise show stale values.
        if param_loaded or overrides_applied:
            self._refresh_gui_after_parameter_change(update_plot=param_loaded)

        self.save_sample_state()

    def _refresh_gui_after_parameter_change(self, update_plot: bool = True) -> None:
        """Re-sync the control panel (and optionally the plot) with molecules_dict.

        Used after molecule parameters change outside the control panel's own
        callbacks (e.g. loading a parameter file or applying per-spectrum
        overrides when switching sample spectra).
        """
        gui = getattr(self, "GUI", None)
        if gui is None:
            return
        try:
            control_panel = getattr(gui, "control_panel", None)
            if control_panel is not None and hasattr(control_panel, "refresh_from_molecules_dict"):
                control_panel.refresh_from_molecules_dict()
        except Exception as exc:
            print(f"[SampleManager] Control panel refresh error: {exc}")
        if not update_plot:
            return
        try:
            plot = getattr(gui, "plot", None)
            if plot is not None:
                if hasattr(plot, "update_all_plots"):
                    plot.update_all_plots()
                if hasattr(plot, "canvas"):
                    plot.canvas.draw()
        except Exception as exc:
            print(f"[SampleManager] Plot refresh error: {exc}")

    def cycle_spectrum(self, direction: int):
        """
        Cycle through the sample spectra list.
        
        Parameters
        ----------
        direction : int
            +1 for next (right arrow), -1 for previous (left arrow).
        """
        if len(self.sample_spectra) < 2:
            return  # nothing to cycle through
        
        new_index = (self.sample_spectra_index + direction) % len(self.sample_spectra)
        self.switch_to_spectrum(new_index)

    def load_spectrum(self, file_path=None, load_parameters=False, force_dialog=False, selected_file=None):
        """
        Load a spectrum from file or show file dialog.
        
        Parameters
        ----------
        file_path : str, optional
            Path to spectrum file. If None, shows file dialog.
        force_dialog : bool, optional
            If True, always show the file dialog regardless of default settings.
            Used when the user explicitly clicks the Load Spectrum button.
        selected_file : str, optional
            A file the user already picked in a file dialog (the startup
            dialog): loaded instead of the default spectrum or the dialog,
            and treated as chosen by the user, like a file picked here.

        Returns
        -------
        bool
            True if spectrum loaded successfully, False otherwise.
            
        Raises
        ------
        FileNotFoundError
            If file_path doesn't exist.
        ValueError  
            If file format is not supported.
        """
        section = PerformanceSection("iSLAT.load_spectrum")
        section.start()
        
        # Track whether the user is explicitly choosing a new file
        user_initiated = (file_path is None)

        if file_path is None and selected_file:
            file_path = selected_file
        elif file_path is None and not force_dialog:
            if self.user_settings.get("default_spectra_file_to_load", None) is not None:
                file_path = self.user_settings.get("default_spectra_file_to_load", None)

        #filetypes = [('CSV Files', '*.csv'), ('TXT Files', '*.txt'), ('DAT Files', '*.dat')]
        #spectra_directory = example_data_folder_path
        if file_path is None:
            section.mark("file_selector")
            from .Modules.GUI import GUI
            file_path = GUI.file_selector(
                title='Choose Spectrum Data File',
                initialdir=example_data_folder_path
            )

        if file_path:
            try:
                section.mark("check_file_exists")
                # Check if file exists
                if not os.path.exists(file_path):
                    raise FileNotFoundError(f"Spectrum file not found: {file_path}")
                
                section.mark("read_spectral_data")
                # Use the new read_spectral_data function
                df = read_spectral_data(file_path)
                
                if df.empty:
                    print(f"Failed to load spectrum from {file_path}")
                    return False
                
            except FileNotFoundError as e:
                print(f"Error: {e}")
                return False
            except Exception as e:
                print(f"Error loading spectrum from {file_path}: {e}")
                return False
            
            # Check if required columns exist
            required_columns = ['wave', 'flux']
            optional_columns = ['err', 'cont']
            
            if not all(col in df.columns for col in required_columns):
                print(f"Error: Required columns {required_columns} not found in {file_path}")
                print(f"Available columns: {list(df.columns)}")
                return False
            
            # Load required data
            self.wave_data: np.ndarray = np.array(df['wave'].values) * self.user_settings.get("wave_data_scalar", 1.0)
            self.wave_data_original = self.wave_data.copy()
            self.flux_data: np.ndarray = np.array(df['flux'].values) * self.user_settings.get("flux_data_scalar", 1.0)
            
            # Load optional data with defaults if not present
            if 'err' in df.columns:
                self.err_data = np.array(df['err'].values)
            else:
                # Create default error array (e.g., 10% of flux)
                self.err_data = np.abs(self.flux_data) * 0.1
                print("Warning: No 'err' column found. Using 10% of flux as default error.")
            
            if 'cont' in df.columns:
                self.continuum_data = np.array(df['cont'].values)
            else:
                # Create default continuum array (zeros or ones)
                self.continuum_data = np.zeros_like(self.flux_data)
                print("Warning: No 'cont' column found. Using zeros as default continuum.")
            
            print(f"Successfully loaded spectrum from {file_path}")
            print(f"  Wavelength range: {self.wave_data.min():.3f} - {self.wave_data.max():.3f}")
            print(f"  Data points: {len(self.wave_data)}")

            # Store the loaded file path and name
            self.loaded_spectrum_file = file_path
            self.loaded_spectrum_name = os.path.basename(file_path)

            # If user explicitly loaded a new primary spectrum, clear the sample
            if user_initiated and self.sample_spectra:
                self.sample_spectra.clear()
                self.sample_spectra_params.clear()
                self.sample_spectra_overrides.clear()
                self.sample_spectra_index = 0
                self.save_sample_state()
                print("Cleared sample spectra (new primary spectrum loaded).")

            # Initialize molecules after spectrum is loaded (most efficient approach)
            if not self._molecules_loaded:
                # Check if we should load saved parameters for this spectrum
                if load_parameters:
                    self._load_spectrum_parameters()
                else:
                    self._initialize_molecules_for_spectrum()
                spectrum_range = (self.wave_data.min(), self.wave_data.max())
                self.molecules_dict._suppress_global_callbacks = True
                try:
                    self.molecules_dict.global_wavelength_range = spectrum_range
                    self.molecules_dict.global_model_pixel_res = np.median(self.wave_data[1:-1] - self.wave_data[0:-2])
                finally:
                    self.molecules_dict._suppress_global_callbacks = False
            else:
                # Update existing molecules with new wavelength range if needed
                if load_parameters:
                    self._load_spectrum_parameters()
                spectrum_range = (self.wave_data.min(), self.wave_data.max())
                # Suppress global-parameter-change callbacks while we set
                # both wavelength_range and model_pixel_res in quick succession.
                # This avoids redundant plot refreshes (one for each setter);
                # we do a single explicit refresh afterwards.
                self.molecules_dict._suppress_global_callbacks = True
                try:
                    self.molecules_dict.global_wavelength_range = spectrum_range
                    self.molecules_dict.global_model_pixel_res = np.median(self.wave_data[1:-1] - self.wave_data[0:-2])
                finally:
                    self.molecules_dict._suppress_global_callbacks = False
                # Recalculate model spectra with updated parameters BEFORE rendering plots
                self.update_model_spectrum()
                print(f"Updated existing molecules for new wavelength range: {spectrum_range[0]:.3f} - {spectrum_range[1]:.3f}")

            if not hasattr(self, "display_range") or self.display_range[0] < self.wave_data.min() or self.display_range[1] > self.wave_data.max():
                # Set display limits based on loaded spectrum
                fig_max_limit = np.nanmax(self.wave_data)
                fig_min_limit = np.nanmin(self.wave_data)

                display_first_entry = (fig_min_limit + (fig_max_limit - fig_min_limit) / 2)
                display_second_entry = (display_first_entry + (fig_max_limit - fig_min_limit) / 10)

                self.display_range = (display_first_entry, display_second_entry)

            else:
                # trigger display range setter
                self.display_range = self.display_range

            # Initialize GUI after molecules are loaded
            if not hasattr(self, "GUI") or self.GUI is None:
                pass

            else:
                # GUI already exists, just update the spectrum display
                print("Updating existing GUI with new spectrum...")
                if hasattr(self.GUI, "plot") and self.GUI.plot is not None:
                    self.GUI.plot.update_all_plots()
                    self.GUI.plot.match_display_range(match_y=True)
                    if hasattr(self.GUI.plot, 'canvas'):
                        self.GUI.plot.canvas.draw()
                
                # Update control panel
                if hasattr(self.GUI, "control_panel") and self.GUI.control_panel is not None:
                    self.GUI.control_panel.refresh_from_molecules_dict()

                # Update file label
                if (hasattr(self.GUI, "file_interaction_pane") and 
                    hasattr(self, 'loaded_spectrum_name')):
                    self.GUI.file_interaction_pane.update_file_label(self.loaded_spectrum_name)
                    self.GUI.file_interaction_pane.update_sample_spectra_label()
            
            section.end()
            section.get_breakdown(print_output=True)
            
            print("Spectrum loaded successfully")
            return True
        else:
            print("No spectrum was loaded")
            return False

    def update_model_spectrum(self, force_recalculate=False):
        """
        Update model spectrum using sequential calculations by default.
        
        Parameters
        ----------
        force_recalculate : bool, default False
            If True, forces recalculation of all molecule intensities and spectra.
        use_parallel : bool, default False
            If True, uses parallel recalculation. Default is False for sequential processing.
            
        Returns
        -------
        None
            Updates self.sum_spectrum_flux with the calculated model spectrum.
        """
        if not hasattr(self, 'molecules_dict') or not hasattr(self, 'wave_data'):
            self.sum_spectrum_flux = np.array([])
            return
        
        if force_recalculate:
            self.molecules_dict.bulk_recalculate()
        
        try:
            # get_summed_flux expects observer-frame wavelengths.
            wave_obs = self.wave_data_original if hasattr(self, 'wave_data_original') else self.wave_data
            self.sum_spectrum_wavelengths, self.sum_spectrum_flux = self.molecules_dict.get_summed_flux(wave_obs, visible_only=True)
            
        except Exception as e:
            print(f"Error updating model spectrum: {e}")
            self.sum_spectrum_flux = np.zeros_like(self.wave_data) if hasattr(self, 'wave_data') else np.array([])

    # === COMPARISON MOLECULES ===
    @property
    def comparison_molecules(self) -> list:
        """Secondary molecules rendered in the line inspection plot."""
        return self.molecules_dict.comparison_molecules

    def duplicate_molecule(self, mol_name: str) -> str | None:
        """Duplicate *mol_name* and make the copy the active molecule.

        The data work (name generation, loading, parameter transfer) is
        delegated to :meth:`MoleculeDict.duplicate`.
        """
        new_name = self.molecules_dict.duplicate(mol_name)
        if new_name is None:
            return None

        self.active_molecule = new_name

        if hasattr(self, 'GUI') and self.GUI is not None:
            try:
                self.GUI.plot.update_model_plot()
                self.GUI.control_panel.refresh_from_molecules_dict()
            except Exception as e:
                print(f"duplicate_molecule: GUI refresh warning — {e}")

        return new_name

    # === UTILITY METHODS ===
    def _safe_load_data(self, loader_func, cache_attr, error_message):
        """Helper method to safely load and cache data."""
        try:
            if not hasattr(self, cache_attr) or getattr(self, cache_attr) is None:
                data = loader_func()
                setattr(self, cache_attr, data)
            return getattr(self, cache_attr)
        except Exception as e:
            print(f"{error_message}: {e}")
            return None

    # === GUI METHODS ===
    def init_gui(self, tk_root=None):
        """
        Initialize the GUI components of iSLAT.
        This function sets up the main window, menus, and other GUI elements.

        The spectrum display is now handled asynchronously by the GUI class,
        allowing the GUI to appear immediately while calculations run in the background.

        *tk_root*, a withdrawn Tk root (the startup dialog's), becomes the main window.
        """
        section = PerformanceSection("iSLAT.init_gui")
        section.start()
        
        try:
            if not hasattr(self, "GUI") or self.GUI is None:
                section.mark("import_gui_module")
                from .Modules.GUI import GUI as GUIClass

                # Compute the model spectra while the window is being built,
                # so they are usually ready for the plot's first draw.
                section.mark("start_model_calculation")
                model_calculation = None
                if getattr(self, 'wave_data_original', None) is not None:
                    model_calculation = GUIClass.start_model_calculation(self)

                section.mark("create_gui_object")
                self.GUI = GUIClass(
                    master=None,
                    molecule_data=getattr(self, 'molecules_dict', None),
                    wave_data=getattr(self, 'wave_data', None),
                    flux_data=getattr(self, 'flux_data', None),
                    config=self.user_settings,
                    islat_class_ref=self,
                    model_calculation=model_calculation,
                    root=tk_root,
                )
                
                if self.GUI is None:
                    raise RuntimeError("Failed to create GUI object")
            
            section.mark("start_gui")
            if hasattr(self.GUI, 'start') and callable(self.GUI.start):
                # Start GUI with async spectrum display (GUI shows immediately,
                # spectrum calculations run in background thread)
                section.mark("display_spectrum_async")
                #print("Starting GUI with async spectrum display...")
                
                section.end()
                section.get_breakdown(print_output=True)
                
                # Print overall performance summary before mainloop blocks
                get_performance_summary()
                
                # This enters mainloop - async display scheduled via after()
                self.GUI.start(display_spectrum_async=True)
                        
            else:
                raise AttributeError("GUI object does not have a callable 'start' method")
                
        except Exception as e:
            section.end()
            print(f"Error initializing GUI: {e}")
            import traceback
            traceback.print_exc()
            print("GUI initialization failed. Running in headless mode.")
            self.GUI = None
            raise

    def run(self, spectrum_file: str | None = None, show_banner: bool = True, tk_root=None):
        """
        Run the iSLAT application.

        Parameters
        ----------
        spectrum_file : str, optional
            A spectrum the user already chose (the startup dialog of
            :func:`iSLAT.startup.main`); loaded as if picked in the dialog
            here.  Without it the configured default spectrum is loaded, or
            the dialog is shown.
        show_banner : bool, default True
            Print the version banner (the startup already printed it).
        tk_root : tkinter.Tk, optional
            The startup dialog's withdrawn root, used as the main window instead of a new one.
        """
        if show_banner:
            from .startup import print_banner
            print_banner()

        try:
            self.check_HITRAN()
            continue_init = self.load_spectrum(selected_file=spectrum_file)
            if not continue_init:
                print("No spectrum selected. Exiting...")
                sys.exit(0)
            if self.user_settings.get("restore_sample_on_startup", True):
                self.restore_sample_state()
            self.init_gui(tk_root=tk_root)

        except Exception as e:
            print(f"Error during iSLAT initialization: {e}")
            import traceback
            traceback.print_exc()
            raise
    
    # === LAZY LOADING PROPERTIES ===
    @property
    def user_settings(self):
        """Lazy load user settings only when needed."""
        if self._user_settings is None:
            self._user_settings = load_user_settings()
            from .Modules.Plotting.SavedLineLabels import settings_from_user_settings
            settings_from_user_settings(self._user_settings)
            from .Modules.DataTypes.Intensity import apply_quadrature_settings
            apply_quadrature_settings(self._user_settings)
        return self._user_settings

    @property
    def initial_molecule_parameters(self):
        """Lazy load initial molecule parameters only when needed."""
        if self._initial_molecule_parameters is None:
            self._initial_molecule_parameters = read_initial_molecule_parameters()
        return self._initial_molecule_parameters

    @property
    def molecules_parameters_default(self):
        """Lazy load default molecule parameters only when needed."""
        if self._molecules_parameters_default is None:
            self._molecules_parameters_default = read_default_molecule_parameters()
        return self._molecules_parameters_default

    @property
    def default_molecule_csv_data(self):
        """Lazy load default molecule CSV data with safe error handling."""
        return self._safe_load_data(read_default_csv,'_default_molecule_csv_data', "Failed to load default molecules")
    
    @default_molecule_csv_data.setter
    def default_molecule_csv_data(self, value):
        self._default_molecule_csv_data = value

    @property
    def molecules_data_default(self):
        """Lazy load default molecules data only when needed."""
        if self._molecules_data_default is None:
            self._molecules_data_default = c.MOLECULES_DATA.copy()
        return self._molecules_data_default
    
    @property
    def user_saved_molecules(self):
        """Lazy load user saved molecules data with safe error handling."""
        # use a lambda to , update_save_file_names=self.user_settings.get("update_save_file_names_in_save_csv", False)
        return self._safe_load_data(lambda: read_from_user_csv(update_save_file_names=self.user_settings.get("update_save_file_names_in_save_csv", False)), '_user_saved_molecules', "Failed to load user molecules")
        
    @user_saved_molecules.setter 
    def user_saved_molecules(self, value):
        """Set user saved molecules data."""
        self._user_saved_molecules = value

    # === REMAINING PROPERTIES ===
    @property
    def use_parallel_processing(self):
        """Check if parallel processing is enabled"""
        return getattr(self, '_use_parallel_processing', False)
    
    @property
    def active_molecule(self):
        """Forward to MoleculeDict — the authoritative owner of the active molecule."""
        if hasattr(self, 'molecules_dict'):
            return self.molecules_dict.active_molecule
        return None

    @active_molecule.setter
    def active_molecule(self, molecule) -> None:
        """Forward to MoleculeDict.active_molecule (also fires unified callbacks)."""
        if not hasattr(self, 'molecules_dict'):
            return
        self.molecules_dict.active_molecule = molecule
    
    def subtract_models_from_data(self, visible_only: bool = True) -> str | None:
        """
        Subtract active/visible model spectra from the data spectrum.
        
        Uses flux-conserving spectral resampling (spectres algorithm) to interpolate
        the model flux to match the data's wavelength sampling before subtraction.
        
        The result is saved as a new spectrum file with '_iSLATsub' suffix in the
        same folder as the original spectrum, and is automatically loaded into iSLAT.
        
        Parameters
        ----------
        visible_only : bool, default True
            If True, only subtract visible molecules. If False, subtract all molecules.
            
        Returns
        -------
        Optional[str]
            Path to the saved subtracted spectrum file, or None if operation failed.
        """
        from pathlib import Path

        import pandas as pd

        # Import spectres via the lazy loader used throughout Molecule.py
        from .Modules.DataTypes.Molecule import _get_spectral_utils
        _, _spectres = _get_spectral_utils()
        
        # Validate we have the required data
        if not hasattr(self, 'wave_data') or self.wave_data is None:
            print("Error: No spectrum data loaded.")
            return None
        
        if not hasattr(self, 'flux_data') or self.flux_data is None:
            print("Error: No flux data available.")
            return None
            
        if not hasattr(self, 'molecules_dict') or not self.molecules_dict:
            print("Error: No molecules loaded.")
            return None
        
        # Get visible molecules
        molecules = list(self.molecules_dict.get_visible_molecules() if visible_only else self.molecules_dict.keys())
        if not molecules:
            print("Error: No visible molecules to subtract.")
            return None
        
        print(f"Subtracting {len(molecules)} molecule(s) from spectrum...")
        
        # Get the summed model flux on the model's native wavelength grid
        # We need to get the raw model flux first, then resample it
        model_wave = None
        model_flux_sum = None
        
        for mol_name in molecules:
            if mol_name not in self.molecules_dict:
                continue
            molecule: Molecule = self.molecules_dict[mol_name]
            
            try:
                # Get molecule flux on its native grid (not interpolated)
                mol_wave, mol_flux = molecule.get_flux(return_wavelengths=True, interpolate_to_input=False)
                
                if mol_wave is None or mol_flux is None or len(mol_wave) == 0:
                    continue
                
                if model_wave is None:
                    model_wave = mol_wave
                    model_flux_sum = mol_flux.copy()
                else:
                    # All molecules should have same wavelength grid when not interpolating
                    model_flux_sum += mol_flux
                    
            except Exception as e:
                print(f"Warning: Could not get flux for {mol_name}: {e}")
                continue
        
        if model_wave is None or model_flux_sum is None:
            print("Error: Could not compute model flux.")
            return None
        
        # Use spectres to resample model flux to data wavelength grid
        # This is flux-conserving, handling the different pixel sampling properly
        print("Resampling model to data wavelength grid using flux-conserving algorithm...")
        
        try:
            model_flux_resampled = _spectres(
                self.wave_data,      # Target wavelength grid (data)
                model_wave,          # Source wavelength grid (model)
                model_flux_sum,      # Source flux (model)
                fill=0.0,            # Use 0 for wavelengths outside model range
                verbose=True
            )
        except Exception as e:
            print(f"Error during spectral resampling: {e}")
            return None
        
        # Subtract model from data
        subtracted_flux = self.flux_data - model_flux_resampled
        
        # Create output dataframe
        output_df = pd.DataFrame({
            'wave': self.wave_data,
            'flux': subtracted_flux,
        })
        
        # Include error and continuum if available
        if hasattr(self, 'err_data') and self.err_data is not None:
            output_df['err'] = self.err_data
        
        if hasattr(self, 'continuum_data') and self.continuum_data is not None:
            output_df['cont'] = self.continuum_data
        
        # Generate output filename
        if hasattr(self, 'loaded_spectrum_file') and self.loaded_spectrum_file:
            original_path = Path(self.loaded_spectrum_file)
            output_name = original_path.stem + "_iSLATsub" + original_path.suffix
            output_path = original_path.parent / output_name
        else:
            output_path = Path("spectrum_iSLATsub.csv")
        
        # Save the subtracted spectrum
        try:
            output_df.to_csv(output_path, index=False)
            print(f"Saved model-subtracted spectrum to: {output_path}")
        except Exception as e:
            print(f"Error saving subtracted spectrum: {e}")
            return None
        
        # Load the subtracted spectrum into iSLAT
        print("Loading subtracted spectrum into iSLAT...")
        self.load_spectrum(str(output_path), load_parameters=False)
        
        # Update the GUI if available
        if hasattr(self, 'GUI') and self.GUI is not None:
            if hasattr(self.GUI, 'plot'):
                self.GUI.plot.update_all_plots()
            if hasattr(self.GUI, 'data_field'):
                self.GUI.data_field.insert_text(f"Subtracted {len(molecules)} model(s) from spectrum.\nSaved to: {output_path.name}")
        
        return str(output_path)
        
    @property
    def display_range(self):
        """tuple: Display range for the spectrum plot."""
        return self._display_range
    
    @display_range.setter
    def display_range(self, value):
        """
        Sets the display range for the spectrum plot.
        The value should be a tuple of two floats representing the start and end wavelengths.
        """
        if isinstance(value, tuple) and len(value) == 2:
            self._display_range = value
            if hasattr(self, "GUI") and hasattr(self.GUI, "plot"):
                self.GUI.plot.match_display_range(match_y=False)
            if hasattr(self, "GUI") and hasattr(self.GUI, "control_panel"):
                self.GUI.control_panel._update_display_range(self._display_range)
        else:
            raise ValueError("Display range must be a tuple of two floats (start, end).")
    
    '''def _print_performance_summary(self, molecule_load_time):
        """Print a summary of performance optimizations and timings"""
        print(f"\n--- Performance Summary ---")
        print(f"Molecule loading time: {molecule_load_time:.3f}s")
        if hasattr(self, '_use_parallel_processing') and self._use_parallel_processing:
            print("Parallel processing enabled")
        if hasattr(self, '_hitran_file_cache') and len(self._hitran_file_cache) > 0:
            print(f"HITRAN file caching active ({len(self._hitran_file_cache)} files cached)")
        if hasattr(self, 'molecules_dict') and hasattr(self.molecules_dict, 'global_wavelength_range'):
            print(f"Optimized for spectrum range: {self.molecules_dict.global_wavelength_range[0]:.1f} - {self.molecules_dict.global_wavelength_range[1]:.1f} µm")
        print("--- Ready for Analysis ---\n")'''

def _cli_entry():
    """Former console-script entry point for the ``islat`` command; see :func:`iSLAT.startup.main`.

    The script now starts at :func:`iSLAT.startup.main` (installs made before
    that still call this, after this module is already imported).
    """
    from .startup import main
    main()