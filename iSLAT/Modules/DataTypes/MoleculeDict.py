import os
import time
from typing import (
    Any,
    Callable,
    Dict,
    ItemsView,
    Iterator,
    List,
    Optional,
    Sequence,
    Tuple,
    Union,
    ValuesView,
    overload,
)

import numpy as np

import iSLAT.Constants as default_parms

# Performance logging
from iSLAT.Modules.Debug.PerformanceLogger import PerformanceSection, log_timing, perf_log

from ._mixins import ObservableMixin
from .Molecule import Molecule

_spectral_utils_cache = None

def _get_spectral_utils():
    """Lazy accessor for spectres — avoids circular import at module load."""
    global _spectral_utils_cache
    if _spectral_utils_cache is None:
        from iSLAT.Modules.DataProcessing.spectral_utils import make_bins, spectres
        _spectral_utils_cache = (make_bins, spectres)
    return _spectral_utils_cache

def _release_convolution_kernels() -> None:
    """Free the shared convolution kernels after molecules were removed.

    The kernels are keyed by content, so this only releases memory; the
    remaining molecules rebuild theirs on later parameter changes.
    """
    from .Spectrum import Spectrum
    Spectrum.clear_convolution_cache()

def _ci_get(data: dict, key: str):
    """Look up *key* in *data* with a case-insensitive fallback.

    Tries an exact-case ``dict.get`` first (O(1)).  Only when that
    returns ``None`` does it fall back to a linear scan over keys.
    """
    val = data.get(key)
    if val is not None:
        return val
    key_lower = key.lower()
    for dk, dv in data.items():
        if dk.lower() == key_lower:
            return dv
    return None

def _safe_float(data: dict, key: Union[str, List[str]], default=None,
                case_insensitive: bool = True):
    """Safely convert a dictionary value to float.

    Parameters
    ----------
    data : dict
        Source dictionary to look up.
    key : str or list of str
        A single key **or** an ordered list of keys to try.  The first
        key that exists in *data* (with a non-``None`` value) is used.
    default : optional
        Value returned when no key matches or conversion fails.
    case_insensitive : bool, default True
        When ``True``, key matching ignores case.  An exact-case match is
        always tried first; if that misses, a case-insensitive scan of
        *data* keys is performed as a fallback.
    """
    _lookup = _ci_get if case_insensitive else dict.get

    if isinstance(key, list):
        value = None
        for k in key:
            value = _lookup(data, k)
            if value is not None:
                break
        if value is None:
            value = default
    else:
        value = _lookup(data, key)
        if value is None:
            value = default
    try:
        return float(value) if value is not None else default
    except (ValueError, TypeError):
        return default

class MoleculeDict(ObservableMixin, dict):
    """
    A dictionary to store Molecule objects with their names as keys.
    Provides efficient operations on collections of molecules with unified processing.
    """
    
    def __init__(self, *args, **kwargs):
        # Core caches
        self._summed_flux_cache: Dict[int, Tuple[np.ndarray, np.ndarray, int]] = {}  # Added param hash
        self._visible_molecules: set = set()
        
        # Global parameters
        self._global_parms = {
            'dist': kwargs.pop('global_distance', default_parms.DEFAULT_DISTANCE),
            'stellar_rv': kwargs.pop('global_stellar_rv', default_parms.DEFAULT_STELLAR_RV),
            'wavelength_range': kwargs.pop('global_wavelength_range', default_parms.WAVELENGTH_RANGE),
            'model_line_width': kwargs.pop('global_model_line_width', default_parms.MODEL_LINE_WIDTH),
            'model_pixel_res': kwargs.pop('global_model_pixel_res', default_parms.MODEL_PIXEL_RESOLUTION),
            #'model_pixel_res': f"{kwargs.pop('global_model_pixel_res', default_parms.MODEL_PIXEL_RESOLUTION):.2e}",
            'intensity_calculation_method': kwargs.pop('global_intensity_calculation_method', "curve_growth")
        }
        
        super().__init__(*args, **kwargs)

        # Create individual properties for backward compatibility
        for param, value in self._global_parms.items():
            setattr(self, f'_global_{param}', value)
        
        # Flag to enable matched spectral sampling (interpolate model to data wavelengths)
        self._match_spectral_sampling = False
        
        self._init_callbacks()  # ObservableMixin: initialises self._callbacks
        self._suppress_global_callbacks: bool = False

        # --- Active molecule set -------------------------------------------
        # Ownership of the active molecule and comparison molecules lives here
        # so that any component that holds a MoleculeDict reference can manage
        # and observe the active set without depending on iSLAT directly.
        self._active_molecule: Optional["Molecule"] = None
        self._comparison_molecules: List["Molecule"] = []
        self._active_molecule_change_callbacks: List[Callable] = []
        self._comparison_molecules_change_callbacks: List[Callable] = []
        
        from .Molecule import Molecule
        Molecule.add_molecule_parameter_change_callback(self._on_molecule_parameter_changed)
    
    def clear(self):
        """Clear the dictionary of all molecules.

        The active and comparison molecules are reset as well (see
        :meth:`_release_removed_molecules`).
        """
        super().clear()
        self._clear_all_caches()
        self._visible_molecules = set()  # Clear visibility cache
        self._release_removed_molecules()
        _release_convolution_kernels()
        print("MoleculeDict cleared.")

    def __delitem__(self, key: str) -> None:
        """Remove a molecule; it also stops being the active or a comparison molecule."""
        super().__delitem__(key)
        self._release_removed_molecules()
        _release_convolution_kernels()

    def _release_removed_molecules(self) -> None:
        """Drop references to molecules that are no longer in the dict.

        Removed molecules leave the comparison list, and when the active
        molecule was removed the active molecule becomes ``None`` (with the
        usual change notification).  To make another molecule active instead,
        set it before removing the old one.
        """
        present = {id(mol) for mol in super().values()}
        comparison = getattr(self, "_comparison_molecules", None)
        if comparison:
            kept = [mol for mol in comparison if id(mol) in present]
            if len(kept) != len(comparison):
                comparison[:] = kept
                self._notify_comparison_molecules_change()
        active = getattr(self, "_active_molecule", None)
        if active is not None and id(active) not in present:
            self.active_molecule = None

    def reorder(self, new_order: list) -> None:
        """Reorder molecules in-place according to *new_order* (list of names).

        The list must contain exactly the same names currently in the dict.
        Raises ``ValueError`` if the sets don't match.
        """
        if set(new_order) != set(self.keys()):
            raise ValueError(
                "new_order must contain exactly the same molecule names as the current dict."
            )
        # Snapshot the current objects, then rebuild insertion order
        snapshot = {k: self[k] for k in new_order}
        # Use super().clear() to avoid triggering cache-clearing side-effects
        super().clear()
        for k in new_order:
            super().__setitem__(k, snapshot[k])

    # ------------------------------------------------------------------
    # Typed dict accessors — tell static analysis that values are Molecule
    # ------------------------------------------------------------------
    def __getitem__(self, key: str) -> Molecule:
        return super().__getitem__(key)

    def __setitem__(self, key: str, value: Molecule) -> None:
        super().__setitem__(key, value)

    @overload
    def get(self, key: str) -> Optional[Molecule]: ...
    @overload
    def get(self, key: str, default: Molecule) -> Molecule: ...
    @overload
    def get(self, key: str, default: Any) -> Any: ...
    def get(self, key: str, default: Any = None) -> Any:
        return super().get(key, default)

    def values(self) -> ValuesView[Molecule]:
        return super().values()

    def items(self) -> ItemsView[str, Molecule]:
        return super().items()

    def __iter__(self) -> Iterator[str]:
        return super().__iter__()

    def __contains__(self, key: object) -> bool:
        return super().__contains__(key)
    
    def get_visible_molecules(self, return_objects: bool = False) -> Union[set, List['Molecule']]:
        """Get visible molecule names or objects."""
        # Build visible set - use property accessor for proper string-to-bool conversion
        current_visible = {name for name, mol in self.items() if mol.is_visible}
        
        # Only update cache if changed
        if current_visible != self._visible_molecules:
            self._visible_molecules = current_visible
        
        if return_objects:
            return [self[name] for name in current_visible]
        return current_visible
    
    def bulk_set_visibility(self, is_visible: bool, molecule_names: Optional[List[str]] = None) -> None:
        """Update visibility for multiple molecules efficiently."""
        if molecule_names is None:
            molecule_names = list(self.keys())
        
        molecule_set = set(molecule_names) & set(self.keys())
        
        changed_molecules = []
        for mol_name in molecule_set:
            old_visibility = self[mol_name].is_visible
            self[mol_name].is_visible = is_visible
            if old_visibility != is_visible:
                changed_molecules.append(mol_name)
        
        # Only clear caches if visibility actually changed
        if changed_molecules:
            self._selective_cache_invalidation(changed_molecules)
            
        # debug print
        #print(f"Updated visibility for {len(molecule_set)} molecules ({len(changed_molecules)} changed)")
    
    def apply_stellar_rv(self, wave_data: np.ndarray) -> np.ndarray:
        """Apply the global stellar RV correction to a wavelength array.

        Converts *observed-frame* wavelengths to the stellar rest frame.
        All plotting / view code should call this instead of computing
        the correction inline, so that the formula lives in one place.

        Parameters
        ----------
        wave_data : np.ndarray
            Observed-frame wavelength array.

        Returns
        -------
        np.ndarray
            Rest-frame wavelength array.  Returned unchanged when the
            stellar RV is zero.
        """
        if self._global_stellar_rv == 0:
            return wave_data
        #return wave_data / (1.0 + self._global_stellar_rv / default_parms.SPEED_OF_LIGHT_KMS)
        wave_data = wave_data - (wave_data / default_parms.SPEED_OF_LIGHT_KMS * self._global_stellar_rv)
        return wave_data

    def get_matched_sampling_wavelengths(self, wave_data: np.ndarray) -> Tuple[bool, np.ndarray]:
        """Return the interpolation flag and rest-frame target wavelengths.

        When ``match_spectral_sampling`` is enabled the observed *wave_data*
        (in the observer frame) is converted to the rest frame using the
        global stellar RV so that each molecule's model can be resampled
        onto the correct wavelength positions.

        Parameters
        ----------
        wave_data : np.ndarray
            Observed-frame wavelength array.

        Returns
        -------
        use_interpolation : bool
            True when matched spectral sampling is active.
        rest_frame_wave : np.ndarray
            Rest-frame wavelength grid to pass to ``molecule.get_flux()``.
            Equal to *wave_data* when interpolation is off or no stellar RV
            correction is needed.
        """
        if not self._match_spectral_sampling:
            return False, wave_data
        rest_frame_wave = self.apply_stellar_rv(wave_data)
        return True, rest_frame_wave

    def extend_grid_to_global_range(self, grid: np.ndarray) -> np.ndarray:
        """Pad *grid* at its own median spacing so it spans ``global_wavelength_range``.

        Used by the plot layer under *match spectral sampling*: the observed
        grid only covers the data, but the user may have extended the model
        range beyond it (e.g. a lower *Min. Wave*).  Exports keep the exact
        observed grid and do not use this.
        """
        from iSLAT.Modules.DataProcessing.spectral_utils import extend_grid_to_range
        rng = self._global_wavelength_range
        if rng is None or grid is None:
            return grid
        return extend_grid_to_range(np.asarray(grid, dtype=float), float(rng[0]), float(rng[1]))

    def get_summed_flux(
        self,
        wave_data: np.ndarray,
        visible_only: bool = True,
        extend_to_global_range: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Get summed flux from visible molecules.

        Each molecule's flux is obtained via :meth:`Molecule.get_flux`.
        When ``match_spectral_sampling`` is enabled the observed
        *wave_data* (observer frame) is RV-corrected to the rest frame
        and each molecule's model is resampled onto that grid via
        ``interpolate_to_input=True``.  Otherwise each molecule returns
        its native model grid.

        The returned wavelengths are always in the **rest frame** (the
        molecules' frame).  Callers that need observer-frame positions
        for display should use :meth:`apply_stellar_rv` separately.

        Parameters
        ----------
        wave_data : np.ndarray
            **Observer-frame** wavelength array.  When
            ``match_spectral_sampling`` is True each molecule's model
            flux is resampled to the corresponding rest-frame pixel
            positions.
        visible_only : bool, default True
            Whether to include only visible molecules.
        extend_to_global_range : bool, default False
            Under matched sampling, pad the observed grid so the sum also
            covers ``global_wavelength_range`` where it reaches beyond the
            data (plotting only; exports keep the exact observed grid).

        Returns
        -------
        Tuple[np.ndarray, np.ndarray]
            ``(wavelengths, summed_flux)`` — rest-frame wavelength grid
            and the summed flux array.
        """
        if wave_data is None:
            return np.array([]), np.array([])

        molecules = list(self.get_visible_molecules() if visible_only else self.keys())
        if not molecules:
            return np.array([]), np.array([])

        # ---- cache check ------------------------------------------------
        cache_key = self._get_flux_cache_key(wave_data, molecules)
        if self._match_spectral_sampling:
            cache_key = hash((cache_key, 'matched_sampling',
                              wave_data.tobytes() if hasattr(wave_data, 'tobytes') else str(wave_data),
                              self._global_stellar_rv,
                              bool(extend_to_global_range), self._global_wavelength_range))
        current_param_hash = self._compute_molecules_parameter_hash(molecules)

        if cache_key in self._summed_flux_cache:
            cached_wavelengths, cached_flux, cached_param_hash = self._summed_flux_cache[cache_key]
            if (cached_param_hash == current_param_hash and
                self._validate_summed_cache_entry(cached_wavelengths, cached_flux)):
                return cached_wavelengths.copy(), cached_flux.copy()

        # ---- determine interpolation settings ---------------------------
        use_interpolation, target_wave = self.get_matched_sampling_wavelengths(wave_data)
        if use_interpolation and extend_to_global_range:
            # Let the plotted sum reach the model range beyond the data.
            target_wave = self.extend_grid_to_global_range(target_wave)

        # ---- canonical output grid (Step 1) -----------------------------
        # When matched-sampling is off, each molecule's get_flux returns its
        # own Nyquist-sampled internal grid whose size depends on that
        # molecule's FWHM. This produces different grid lengths per molecule
        # and causes the ValueError below.  Fix: always force a single shared
        # grid defined by the global wavelength range and pixel resolution so
        # that every molecule is resampled to identical pixel positions via
        # spectres before being accumulated.
        if not use_interpolation and self._global_wavelength_range and self._global_model_pixel_res:
            lam_min, lam_max = self._global_wavelength_range
            canonical_grid = np.arange(lam_min, lam_max, self._global_model_pixel_res)
            if len(canonical_grid) >= 2:
                use_interpolation = True
                target_wave = canonical_grid

        # ---- accumulate flux from each molecule -------------------------
        combined_wavelengths: Optional[np.ndarray] = None
        combined_flux: Optional[np.ndarray] = None

        for mol_name in molecules:
            if mol_name not in self:
                continue

            molecule = self[mol_name]
            # Safety: ensure molecule uses the global range.
            # Use the property setter so dirty flags and sub-object
            # propagation are handled by the mixin hook.
            if molecule._wavelength_range != self._global_wavelength_range:
                molecule.wavelength_range = self._global_wavelength_range

            try:
                # Call get_flux the same way individual plotting does:
                # when matching is on, resample to the rest-frame target;
                # otherwise use the molecule's native grid.
                mol_wavelengths, mol_flux = molecule.get_flux(
                    wavelength_array=target_wave if use_interpolation else None,
                    return_wavelengths=True,
                    interpolate_to_input=use_interpolation,
                )

                if mol_wavelengths is None or mol_flux is None or len(mol_wavelengths) == 0:
                    continue

                if not np.all(np.isfinite(mol_flux)):
                    mol_flux = np.nan_to_num(mol_flux, nan=0.0, posinf=0.0, neginf=0.0)

                if combined_wavelengths is None:
                    combined_wavelengths = mol_wavelengths.copy()
                    combined_flux = mol_flux.copy()
                else:
                    if len(mol_wavelengths) != len(combined_wavelengths):
                        # Step 2: defensive spectres resample instead of dropping
                        # the molecule.  This catches any edge case (e.g. a stale
                        # cache entry) that slips past the canonical grid above.
                        _, _spectres = _get_spectral_utils()
                        mol_flux = _spectres(
                            combined_wavelengths, mol_wavelengths, mol_flux, fill=0.0
                        )
                    combined_flux += mol_flux

            except Exception as e:
                print(f"Warning: Failed to get flux for molecule {mol_name}: {e}")

        if combined_wavelengths is None:
            return np.array([]), np.array([])

        # ---- cache & return ---------------------------------------------
        self._cache_summed_flux_result(cache_key, combined_wavelengths, combined_flux, current_param_hash)
        return combined_wavelengths, combined_flux

    def get_summed_flux_resampled(
        self,
        wave_rest: np.ndarray,
        visible_only: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Return summed model flux resampled onto *wave_rest* via spectres.

        Unlike :meth:`get_summed_flux`, this method **always** uses
        flux-conserving resampling (spectres) regardless of the
        ``match_spectral_sampling`` setting.  This makes it the correct
        code path for supplying model flux to
        :class:`~iSLAT.Modules.Plotting.ResidualSpectrumPlot`.

        *wave_rest* must already be in the **rest frame** — the caller is
        responsible for any RV correction before calling this method.
        Passing observer-frame wavelengths here will produce a
        double-correction bug.

        Parameters
        ----------
        wave_rest : np.ndarray
            Rest-frame wavelength grid onto which each molecule's flux is
            resampled.
        visible_only : bool, default False
            When ``False`` (default), include all molecules so that the
            residual reflects the complete model.

        Returns
        -------
        Tuple[np.ndarray, np.ndarray]
            ``(wave_rest, summed_flux)`` — the input grid and the
            flux-conserving summed flux on that grid.
        """
        if wave_rest is None or len(wave_rest) == 0:
            return np.array([]), np.array([])

        molecules = list(self.get_visible_molecules() if visible_only else self.keys())
        if not molecules:
            return wave_rest, np.zeros_like(wave_rest, dtype=float)

        combined_flux = np.zeros_like(wave_rest, dtype=float)
        for mol_name in molecules:
            if mol_name not in self:
                continue
            molecule = self[mol_name]
            if molecule._wavelength_range != self._global_wavelength_range:
                molecule.wavelength_range = self._global_wavelength_range
            try:
                _, mol_flux = molecule.get_flux(
                    wavelength_array=wave_rest,
                    return_wavelengths=True,
                    interpolate_to_input=True,
                )
                if mol_flux is not None and len(mol_flux) == len(wave_rest):
                    combined_flux += np.nan_to_num(
                        mol_flux, nan=0.0, posinf=0.0, neginf=0.0
                    )
            except Exception as exc:
                print(f"Warning: Failed to get flux for molecule {mol_name}: {exc}")

        return wave_rest, combined_flux

    def _get_flux_cache_key(self, wave_data: np.ndarray, molecules: List[str]) -> int:
        """Generate cache key for flux calculations."""
        try:
            # Include input wavelength array
            wave_hash = hash(wave_data.tobytes()) if hasattr(wave_data, 'tobytes') else str(wave_data)
            
            # Include molecule set and their visibility
            molecule_set = frozenset(molecules)
            
            # Include RV shifts for each molecule
            rv_shifts = frozenset((name, self[name].rv_shift) for name in molecules if name in self)
            
            # Include global parameters that affect flux calculation
            global_params = (
                tuple(self._global_wavelength_range),
                self._global_model_pixel_res,
                self._global_dist
            )
            
            return hash((wave_hash, molecule_set, rv_shifts, global_params))
        except (TypeError, ValueError):
            # Fallback for unhashable types
            return hash((str(wave_data), str(sorted(molecules))))
    
    def _compute_molecules_parameter_hash(self, molecules: List[str]) -> int:
        """Compute combined parameter hash for a set of molecules."""
        param_hashes = []
        for mol_name in molecules:
            if mol_name in self:
                molecule = self[mol_name]
                if hasattr(molecule, 'get_parameter_hash'):
                    param_hashes.append(molecule.get_parameter_hash('full'))
        return hash(tuple(param_hashes))
    
    def _validate_summed_cache_entry(self, wavelengths: np.ndarray, flux: np.ndarray) -> bool:
        """Validate that a summed flux cache entry is still valid."""
        if wavelengths is None or flux is None:
            return False
        
        if len(wavelengths) == 0 or len(flux) == 0:
            return False
        
        if len(wavelengths) != len(flux):
            return False
        
        # Check for finite values
        if not np.all(np.isfinite(wavelengths)) or not np.all(np.isfinite(flux)):
            return False
        
        return True
    
    def _cache_summed_flux_result(self, cache_key: int, wavelengths: np.ndarray, 
                                 flux: np.ndarray, param_hash: int) -> None:
        """Cache the summed flux result with proper memory management."""
        # Store copies to prevent modification
        self._summed_flux_cache[cache_key] = (
            wavelengths.copy(),
            flux.copy(),
            param_hash
        )
        
        # Limit cache size - use more intelligent eviction
        cache_limit = 50
        if len(self._summed_flux_cache) > cache_limit:
            # Remove oldest 25% of entries
            oldest_keys = list(self._summed_flux_cache.keys())[:-int(cache_limit * 0.75)]
            for key in oldest_keys:
                del self._summed_flux_cache[key]

    # ================================
    # Parallel Intensity Calculations
    # ================================
    def calculate_intensities_parallel(self, molecule_names: Optional[List[str]] = None,
                                       max_workers: Optional[int] = None,
                                       show_progress: bool = False) -> Dict[str, Any]:
        """
        Calculate intensities for multiple molecules in parallel using threads.
        
        This method triggers lazy loading and intensity calculations for all 
        specified molecules concurrently, significantly speeding up startup 
        and recalculation operations.
        
        Note: Uses ThreadPoolExecutor because NumPy releases the GIL during
        heavy computations, allowing true parallelism for numeric operations.
        
        Parameters
        ----------
        molecule_names : List[str], optional
            List of molecule names to calculate. If None, calculates all visible molecules.
        max_workers : int, optional
            Maximum number of parallel workers. Defaults to min(CPU cores, 6).
        show_progress : bool, default False
            Whether to print progress information.
            
        Returns
        -------
        dict
            Dictionary with 'success' count, 'failed' count, 'times' dict, and 'errors' list.
        """
        section = PerformanceSection("MoleculeDict.calculate_intensities_parallel")
        section.start()
        
        if molecule_names is None:
            molecule_names = list(self.get_visible_molecules())
        
        if not molecule_names:
            section.end()
            return {'success': 0, 'failed': 0, 'times': {}, 'errors': []}
        
        # Filter to existing molecules
        valid_molecules = [name for name in molecule_names if name in self]
        
        if not valid_molecules:
            section.end()
            return {'success': 0, 'failed': 0, 'times': {}, 'errors': []}
        
        if show_progress:
            print(f"[PARALLEL] Starting intensity calculations for {len(valid_molecules)} molecules...")
        
        # Determine worker count
        if max_workers is None:
            max_workers = min(os.cpu_count() or 4, 6, len(valid_molecules))
        
        results = {
            'success': 0,
            'failed': 0,
            'times': {},
            'errors': []
        }
        
        section.mark("submit_jobs")
        
        def calculate_single_molecule(mol_name: str) -> Tuple[str, bool, float, Optional[str]]:
            """Calculate intensity for a single molecule (runs in thread)."""
            start = time.perf_counter()
            try:
                molecule = self[mol_name]
                # Set wavelength range (propagates to line list)
                molecule.wavelength_range = self._global_wavelength_range
                # Trigger lazy calculation
                molecule._ensure_intensity_calculated()
                elapsed = time.perf_counter() - start
                return (mol_name, True, elapsed, None)
            except Exception as e:
                elapsed = time.perf_counter() - start
                return (mol_name, False, elapsed, str(e))
        
        # Execute in parallel
        from concurrent.futures import ThreadPoolExecutor, as_completed
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {executor.submit(calculate_single_molecule, name): name 
                      for name in valid_molecules}
            
            for future in as_completed(futures):
                mol_name, success, elapsed, error = future.result()
                results['times'][mol_name] = elapsed
                
                if success:
                    results['success'] += 1
                    if show_progress:
                        print(f"  [DONE] {mol_name}: {elapsed:.3f}s")
                else:
                    results['failed'] += 1
                    results['errors'].append(f"{mol_name}: {error}")
                    if show_progress:
                        print(f"  [FAIL] {mol_name}: {error}")
        
        section.mark("all_complete")
        #elapsed = section.end()
        
        total_time = sum(results['times'].values())
        if show_progress:
            print(f"[PARALLEL] Complete: {results['success']} succeeded, {results['failed']} failed")
            print(f"[PARALLEL] Total calculation time: {total_time:.2f}s (wall time: {elapsed:.2f}s)")
            print(f"[PARALLEL] Speedup: {total_time / max(elapsed, 0.001):.1f}x")
        
        return results

    def get_summed_flux_parallel(self, wave_data: np.ndarray, visible_only: bool = True,
                                 max_workers: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        Get summed flux with parallel pre-calculation of intensities.

        Optimised version of :meth:`get_summed_flux` that pre-calculates
        all molecule intensities in parallel before summing.

        Parameters
        ----------
        wave_data : np.ndarray
            **Observer-frame** wavelength array.  When
            ``match_spectral_sampling`` is True each molecule's model
            flux is resampled to the corresponding rest-frame pixel
            positions.
        visible_only : bool, default True
            Whether to include only visible molecules.
        max_workers : int, optional
            Maximum number of parallel workers.

        Returns
        -------
        Tuple[np.ndarray, np.ndarray]
            ``(wavelengths, summed_flux)`` — rest-frame wavelength grid
            and the summed flux array.
        """
        section = PerformanceSection("MoleculeDict.get_summed_flux_parallel")
        section.start()

        if wave_data is None:
            section.end()
            return np.array([]), np.array([])

        molecules = list(self.get_visible_molecules() if visible_only else self.keys())
        if not molecules:
            section.end()
            return np.array([]), np.array([])

        # ---- cache check ------------------------------------------------
        cache_key = self._get_flux_cache_key(wave_data, molecules)
        if self._match_spectral_sampling:
            cache_key = hash((cache_key, 'matched_sampling',
                              wave_data.tobytes() if hasattr(wave_data, 'tobytes') else str(wave_data),
                              self._global_stellar_rv))
        current_param_hash = self._compute_molecules_parameter_hash(molecules)

        if cache_key in self._summed_flux_cache:
            cached_wavelengths, cached_flux, cached_param_hash = self._summed_flux_cache[cache_key]
            if (cached_param_hash == current_param_hash and
                self._validate_summed_cache_entry(cached_wavelengths, cached_flux)):
                section.mark("cache_hit")
                section.end()
                return cached_wavelengths.copy(), cached_flux.copy()

        section.mark("parallel_intensity_calc")

        # Pre-calculate all intensities in parallel
        self.calculate_intensities_parallel(molecules, max_workers=max_workers)

        section.mark("sum_fluxes")

        # ---- determine interpolation settings ---------------------------
        use_interpolation, target_wave = self.get_matched_sampling_wavelengths(wave_data)

        # ---- canonical output grid (mirrors get_summed_flux fix) --------
        if not use_interpolation and self._global_wavelength_range and self._global_model_pixel_res:
            lam_min, lam_max = self._global_wavelength_range
            canonical_grid = np.arange(lam_min, lam_max, self._global_model_pixel_res)
            if len(canonical_grid) >= 2:
                use_interpolation = True
                target_wave = canonical_grid

        # ---- parallel get_flux calls ------------------------------------
        def get_molecule_flux(mol_name: str) -> Tuple[str, Optional[np.ndarray], Optional[np.ndarray], float]:
            """Get flux for a single molecule (runs in thread)."""
            import time as _time
            _start = _time.perf_counter()

            if mol_name not in self:
                return (mol_name, None, None, 0.0)

            molecule = self[mol_name]
            # Safety: ensure molecule uses the global range.
            if molecule._wavelength_range != self._global_wavelength_range:
                molecule.wavelength_range = self._global_wavelength_range

            try:
                mol_wavelengths, mol_flux = molecule.get_flux(
                    wavelength_array=target_wave if use_interpolation else None,
                    return_wavelengths=True,
                    interpolate_to_input=use_interpolation,
                )
                _elapsed = _time.perf_counter() - _start
                return (mol_name, mol_wavelengths, mol_flux, _elapsed)
            except Exception as e:
                print(f"Warning: Failed to get flux for molecule {mol_name}: {e}")
                return (mol_name, None, None, _time.perf_counter() - _start)

        flux_results = {}
        flux_times = {}

        if max_workers is None:
            flux_workers = min(os.cpu_count() or 4, 6, len(molecules))
        else:
            flux_workers = max_workers
        
        from concurrent.futures import ThreadPoolExecutor, as_completed
        with ThreadPoolExecutor(max_workers=flux_workers) as executor:
            futures = {executor.submit(get_molecule_flux, name): name for name in molecules}

            for future in as_completed(futures):
                mol_name, mol_wavelengths, mol_flux, elapsed = future.result()
                flux_times[mol_name] = elapsed
                if mol_wavelengths is not None and mol_flux is not None:
                    flux_results[mol_name] = (mol_wavelengths, mol_flux)

        # ---- accumulate -------------------------------------------------
        combined_wavelengths: Optional[np.ndarray] = None
        combined_flux: Optional[np.ndarray] = None

        for mol_name in molecules:
            if mol_name not in flux_results:
                continue

            mol_wavelengths, mol_flux = flux_results[mol_name]

            if len(mol_wavelengths) == 0:
                continue

            if not np.all(np.isfinite(mol_flux)):
                mol_flux = np.nan_to_num(mol_flux, nan=0.0, posinf=0.0, neginf=0.0)

            if combined_wavelengths is None:
                combined_wavelengths = mol_wavelengths.copy()
                combined_flux = mol_flux.copy()
            else:
                if len(mol_wavelengths) != len(combined_wavelengths):
                    # Defensive spectres resample — same safety net as get_summed_flux
                    _, _spectres = _get_spectral_utils()
                    mol_flux = _spectres(
                        combined_wavelengths, mol_wavelengths, mol_flux, fill=0.0
                    )
                combined_flux += mol_flux

        if combined_wavelengths is None:
            section.end()
            return np.array([]), np.array([])

        # Cache result
        self._cache_summed_flux_result(cache_key, combined_wavelengths, combined_flux, current_param_hash)

        section.end()
        section.get_breakdown(print_output=True)

        return combined_wavelengths, combined_flux

    def process_molecules(self, operation: str, molecule_names: Optional[List[str]] = None, 
                         use_parallel: bool = None, max_workers: Optional[int] = None, 
                         **kwargs) -> Dict[str, Any]:
        """Unified method for processing molecules with different operations.
        
        Parameters
        ----------
        operation : str
            Type of operation: 'recalculate', 'intensity', 'batch_intensity'
        molecule_names : Optional[List[str]]
            Molecules to process (None for all)
        use_parallel : bool, optional
            Whether to use parallel processing (auto-detect if None)
        max_workers : Optional[int]
            Maximum number of workers for parallel processing
        **kwargs
            Additional parameters specific to the operation
            
        Returns
        -------
        Dict[str, Any]
            Results dictionary with success/failure statistics
        """
        if molecule_names is None:
            molecule_names = list(self.keys())
        
        valid_molecules = [name for name in molecule_names if name in self]
        if not valid_molecules:
            return {'success': 0, 'failed': 0, 'molecules': [], 'errors': []}
        
        # Auto-detect parallel processing
        # ThreadPoolExecutor is counterproductive for CPU-bound numpy work
        # due to GIL contention. Default to sequential unless explicitly enabled.
        if use_parallel is None:
            use_parallel = False
        
        # Apply parameter overrides if provided - use bulk update for efficiency
        if 'parameter_overrides' in kwargs and kwargs['parameter_overrides'] is not None:
            print("Applying parameter overrides to multiple molecules...")
            self._apply_bulk_parameter_overrides(valid_molecules, kwargs['parameter_overrides'])
        
        # Execute operation
        if use_parallel and len(valid_molecules) >= 2:
            return self._process_molecules_parallel(operation, valid_molecules, max_workers, **kwargs)
        else:
            return self._process_molecules_sequential(operation, valid_molecules, **kwargs)
    
    def _apply_bulk_parameter_overrides(self, molecule_names: List[str], overrides: Dict[str, Any]) -> None:
        """Apply parameter overrides to multiple molecules efficiently using bulk updates."""
        if not overrides:
            return
            
        # Apply overrides to all molecules in one pass using their bulk_update_parameters method
        for mol_name in molecule_names:
            if mol_name in self:
                molecule = self[mol_name]
                if hasattr(molecule, 'bulk_update_parameters'):
                    # Use the molecule's efficient bulk update method
                    molecule.bulk_update_parameters(overrides.copy(), skip_notification=True)
                else:
                    # Fallback to individual parameter setting (should not be needed)
                    self._apply_parameter_overrides_fallback(molecule, overrides)
    
    def _apply_parameter_overrides_fallback(self, molecule: 'Molecule', overrides: Dict[str, Any]) -> None:
        """Fallback method for applying parameter overrides (for compatibility)."""
        for param_name, value in overrides.items():
            if hasattr(molecule, param_name):
                setattr(molecule, param_name, value)
            elif hasattr(molecule, f'_{param_name}'):
                setattr(molecule, f'_{param_name}', value)
    
    def _process_molecules_sequential(self, operation: str, molecule_names: List[str], **kwargs) -> Dict[str, Any]:
        """Process molecules sequentially."""
        results = {'success': 0, 'failed': 0, 'molecules': molecule_names, 'errors': []}
        
        for mol_name in molecule_names:
            try:
                if self._execute_molecule_operation(mol_name, operation, **kwargs):
                    results['success'] += 1
                else:
                    results['failed'] += 1
                    results['errors'].append(f"Operation failed for {mol_name}")
            except Exception as e:
                results['failed'] += 1
                results['errors'].append(f"Error processing {mol_name}: {str(e)}")
        
        self._clear_all_caches()
        return results
    
    def _process_molecules_parallel(self, operation: str, molecule_names: List[str], 
                                   max_workers: Optional[int] = None, **kwargs) -> Dict[str, Any]:
        """Process molecules in parallel."""
        import multiprocessing as mp
        from concurrent.futures import ThreadPoolExecutor, as_completed
        if max_workers is None:
            max_workers = min(len(molecule_names), mp.cpu_count())
        
        results = {'success': 0, 'failed': 0, 'molecules': molecule_names, 'errors': []}
        
        def worker(mol_name):
            try:
                return self._execute_molecule_operation(mol_name, operation, **kwargs), mol_name, None
            except Exception as e:
                return False, mol_name, str(e)
        
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {executor.submit(worker, mol_name): mol_name for mol_name in molecule_names}
            
            for future in as_completed(futures):
                try:
                    success, mol_name, error = future.result()
                    if success:
                        results['success'] += 1
                    else:
                        results['failed'] += 1
                        results['errors'].append(f"{mol_name}: {error or 'Operation failed'}")
                except Exception as e:
                    mol_name = futures[future]
                    results['failed'] += 1
                    results['errors'].append(f"{mol_name}: {str(e)}")
        
        self._clear_all_caches()
        return results
    
    def _execute_molecule_operation(self, mol_name: str, operation: str, **kwargs) -> bool:
        """Execute a specific operation on a molecule."""
        if mol_name not in self:
            return False
            
        molecule = self[mol_name]
        
        if operation == 'recalculate':
            if hasattr(molecule, 'force_recalculate'):
                molecule.force_recalculate()
            else:
                molecule.clear_all_caches()
                if hasattr(molecule, 'calculate_intensity'):
                    molecule.calculate_intensity()
            return True
            
        elif operation == 'intensity':
            if hasattr(molecule, '_ensure_intensity_calculated'):
                molecule._ensure_intensity_calculated()
            elif hasattr(molecule, 'calculate_intensity'):
                molecule.calculate_intensity()
            return True
            
        elif operation == 'batch_intensity':
            parameter_combinations = kwargs.get('parameter_combinations', [])
            method = kwargs.get('method', self.global_intensity_calculation_method if hasattr(self, 'global_intensity_calculation_method') else "curve_growth")
            
            if not parameter_combinations:
                return False
                
            if hasattr(molecule, 'intensity') and hasattr(molecule.intensity, 'bulk_parameter_update_vectorized'):
                try:
                    molecule.intensity.bulk_parameter_update_vectorized(parameter_combinations, method=method)
                    return True
                except Exception:
                    pass
            
            # Fallback to individual calculations
            for params in parameter_combinations:
                if hasattr(molecule, 'intensity') and molecule.intensity:
                    molecule.intensity.calc_intensity(
                        t_kin=params.get('t_kin', 300),
                        n_mol=params.get('n_mol', 1e17),
                        dv=params.get('dv', 1.0),
                        method=method
                    )
            return True
            
        return False

    # Convenience methods that use the unified process_molecules method
    def bulk_recalculate(self, molecule_names: Optional[List[str]] = None,
                        parameter_overrides: Optional[dict] = None,
                        use_parallel: bool = None,
                        max_workers: Optional[int] = None) -> dict:
        """Recalculate multiple molecules."""
        return self.process_molecules(
            'recalculate', 
            molecule_names=molecule_names,
            use_parallel=use_parallel,
            max_workers=max_workers,
            parameter_overrides=parameter_overrides
        )
    
    def bulk_calculate_intensities(self, molecule_names: Optional[List[str]] = None,
                                  use_parallel: bool = None,
                                  max_workers: Optional[int] = None) -> dict:
        """Calculate intensities for multiple molecules."""
        return self.process_molecules(
            'intensity',
            molecule_names=molecule_names,
            use_parallel=use_parallel,
            max_workers=max_workers
        )
    
    def batch_intensity_calculation(self, parameter_combinations: List[Dict[str, float]], 
                                   molecule_names: Optional[List[str]] = None,
                                   method: str = "curve_growth") -> Dict[str, Any]:
        """Calculate intensities for multiple parameter combinations."""
        results = self.process_molecules(
            'batch_intensity',
            molecule_names=molecule_names,
            use_parallel=True,
            parameter_combinations=parameter_combinations,
            method=method
        )
        return results
    
    # ================================
    # Unified Molecule Loading
    # ================================
    def load_molecules(self, molecules_data: List[Dict[str, Any]], 
                       initial_molecule_parameters: Dict[str, Dict[str, Any]],
                       update_global_parameters: bool = True, 
                       strategy: str = "auto",
                       max_workers: Optional[int] = None, 
                       force_multiprocessing: bool = False,
                       defer_calculations: bool = True) -> Dict[str, Any]:
        """Unified molecule loading method with automatic strategy selection.
        
        Parameters
        ----------
        molecules_data : List[Dict[str, Any]]
            List of molecule data dictionaries
        initial_molecule_parameters : Dict[str, Dict[str, Any]]
            Initial parameters for each molecule type
        update_global_parameters : bool, default True
            Whether to update global parameters from first molecule
        strategy : str, default "auto"
            Loading strategy: "auto", "sequential", or "parallel".  "auto"
            loads sequentially unless *force_multiprocessing* is set and
            :meth:`_should_use_multiprocessing` expects a gain.
        max_workers : Optional[int]
            Maximum number of workers for parallel loading
        force_multiprocessing : bool, default False
            Let "auto" use multiprocessing when the line files are large
        defer_calculations : bool, default True
            If True, defer intensity calculations until needed (faster startup).
            If False, calculate intensities immediately after loading.
        """
        section = PerformanceSection("MoleculeDict.load_molecules")
        section.start()
        
        if not molecules_data:
            return {"success": 0, "failed": 0, "errors": [], "molecules": []}
        
        # debug print
        #print(f"Loading {len(molecules_data)} molecules...")
        
        # Filter valid molecules
        section.mark("filter_valid")
        valid_molecules_data = [
            mol_data for mol_data in molecules_data 
            if (mol_data.get("Molecule Name") or mol_data.get("name")) 
            and (mol_data.get("Molecule Name") or mol_data.get("name")) not in self
        ]
        
        if not valid_molecules_data:
            return {'success': 0, 'failed': 0, 'molecules': [], 'errors': ['No valid molecules to load']}
        
        # Determine strategy
        if strategy == "auto":
            # Building a Molecule is cheap: line lists and intensities load on
            # first use, in this process.  A process pool only adds its start-up
            # cost (~1 s for 12 molecules against ~2 ms sequentially), so the
            # molecule count alone never selects it.
            if force_multiprocessing and self._should_use_multiprocessing(valid_molecules_data):
                strategy = "parallel"
            else:
                strategy = "sequential"

        if update_global_parameters:
            self._global_dist = float(valid_molecules_data[0].get("Dist", default_parms.DEFAULT_DISTANCE))
            self._global_stellar_rv = float(valid_molecules_data[0].get("StellarRV", default_parms.DEFAULT_STELLAR_RV))

        # Execute loading
        section.mark("execute_loading")
        #start_time = time.time()
        if strategy == "parallel":
            results = self._load_molecules_parallel(valid_molecules_data, initial_molecule_parameters, max_workers)
        else:
            results = self._load_molecules_sequential(valid_molecules_data, initial_molecule_parameters)
        section.mark("loading_complete")

        # Calculate intensities for loaded molecules (unless deferred for faster startup)
        section.mark("calculate_intensities")
        if results['success'] > 0 and not defer_calculations:
            print("Calculating intensities immediately (defer_calculations=False)...")
            intensity_results = self.bulk_calculate_intensities(results['molecules'])
            results['intensity_calculation'] = intensity_results
        elif results['success'] > 0:
            print(f"Deferring intensity calculations for {results['success']} molecules")
            results['intensity_calculation'] = {'deferred': True, 'molecules': results['molecules']}
        section.mark("intensities_complete")
        
        #elapsed_time = time.time() - start_time
        #print(f"Loading completed in {elapsed_time:.2f}s - Success: {results['success']}, Failed: {results['failed']}")
        
        section.end()
        section.get_breakdown(print_output=True)
        
        return results
    
    def _load_molecules_sequential(self, molecules_data: List[Dict[str, Any]], 
                                  initial_molecule_parameters: Dict[str, Any]) -> Dict[str, Any]:
        """Load molecules sequentially."""
        results = {'success': 0, 'failed': 0, 'molecules': [], 'errors': []}
        
        for mol_data in molecules_data:
            mol_name = mol_data.get("Molecule Name") or mol_data.get("name", "Unknown")
            try:
                if self._load_single_molecule(mol_data, initial_molecule_parameters):
                    results['success'] += 1
                    results['molecules'].append(mol_name)
                else:
                    results['failed'] += 1
                    results['errors'].append(f"Failed to load {mol_name}")
            except Exception as e:
                results['failed'] += 1
                results['errors'].append(f"Error loading {mol_name}: {str(e)}")
        
        return results
    
    def _load_molecules_parallel(self, molecules_data: List[Dict[str, Any]], 
                                initial_molecule_parameters: Dict[str, Dict[str, Any]],
                                max_workers: Optional[int] = None) -> Dict[str, Any]:
        """Load molecules in parallel using multiprocessing."""
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor, as_completed
        if max_workers is None:
            max_workers = min(len(molecules_data), mp.cpu_count())
        
        # Prepare worker arguments
        worker_args = [
            (mol_data, self._global_parms, initial_molecule_parameters)
            for mol_data in molecules_data
        ]
        
        results = {"success": 0, "failed": 0, "molecules": [], "errors": []}
        
        try:
            with ProcessPoolExecutor(max_workers=max_workers) as executor:
                future_to_data = {
                    executor.submit(self._create_molecule_worker, args): args[0]
                    for args in worker_args
                }
                
                for future in as_completed(future_to_data):
                    mol_data = future_to_data[future]
                    try:
                        success, result, mol_name = future.result()
                        
                        if success:
                            self[mol_name] = result
                            results["molecules"].append(mol_name)
                            results["success"] += 1
                        else:
                            results["failed"] += 1
                            results["errors"].append(f"{mol_name}: {result}")
                            
                    except Exception as e:
                        mol_name = mol_data.get("Molecule Name", "Unknown")
                        results["failed"] += 1
                        results["errors"].append(f"{mol_name}: {str(e)}")
        
        except Exception as e:
            print(f"Parallel loading failed, falling back to sequential: {e}")
            return self._load_molecules_sequential(molecules_data, initial_molecule_parameters)
        
        return results

    def build_molecule(self, mol_data: Dict[str, Any],
                       initial_molecule_parameters: Dict[str, Any]) -> Molecule:
        """Build (without adding) the molecule for a molsave row or keyword dict; cheap, as line data loads lazily."""
        mol_name = mol_data.get("Molecule Name") or mol_data.get("name")
        if not mol_name:
            raise ValueError("molecule data has no name")

        mol_initial_params = initial_molecule_parameters.get(
            mol_name,
            initial_molecule_parameters.get('default_initial_params', {})
        )
        use_user_save_data = "Molecule Name" in mol_data

        return Molecule(
            user_save_data=mol_data if use_user_save_data else None,
            hitran_data=mol_data.get("hitran_data"),
            line_data_source=mol_data.get("line_data_source"),
            line_format=mol_data.get("line_format"),
            name=mol_name,
            filepath=mol_data.get("file") or mol_data.get("File Path"),
            displaylabel=mol_data.get("displaylabel") or mol_data.get("label") or mol_data.get("Molecule Label", mol_name),
            temp=_safe_float(mol_data, "Temp"),
            radius=_safe_float(mol_data, ["Radius", "Rad"], default=0.5),
            n_mol=_safe_float(mol_data, "N_Mol"),
            color=mol_data.get("Color") or mol_data.get("color"),
            is_visible=mol_data.get("Vis", True),
            wavelength_range=self._global_wavelength_range,
            distance=self._global_dist,
            intensity_calculation_method=self._global_intensity_calculation_method,
            fwhm=_safe_float(mol_data, "FWHM"),
            rv_shift=_safe_float(mol_data, "RV Shift"),
            broad=_safe_float(mol_data, "Broad"),
            model_pixel_res=self._global_model_pixel_res,
            model_line_width=self._global_model_line_width,
            initial_molecule_parameters=mol_initial_params
        )

    def restore_saved_globals(self, distance: float, stellar_rv: float) -> bool:
        """Set the globals as loading a save file does: no per-molecule push, no notifications.

        Returns whether either changed.
        """
        distance, stellar_rv = float(distance), float(stellar_rv)
        changed = (distance != self._global_dist, stellar_rv != self._global_stellar_rv)
        self._global_dist = distance
        self._global_stellar_rv = stellar_rv
        if changed[1]:
            self._clear_all_caches()
        return any(changed)

    def invalidate_summed_flux_cache(self) -> None:
        self._clear_all_caches()

    def _load_single_molecule(self, mol_data: Dict[str, Any],
                             initial_molecule_parameters: Dict[str, Any]) -> bool:
        """Load a single molecule with optimized parameter extraction."""
        try:
            mol_name = mol_data.get("Molecule Name") or mol_data.get("name")
            if not mol_name or mol_name in self:
                return mol_name in self  # Return True if already exists, False if no name

            self[mol_name] = self.build_molecule(mol_data, initial_molecule_parameters)
            return True
            
        except Exception as e:
            mol_name = mol_data.get("Molecule Name") or mol_data.get("name", "Unknown")
            print(f"Error loading molecule '{mol_name}': {e}")
            return False

    def _resolve_molecule_names(
        self,
        identifiers: Optional[Sequence[Union[str, int, 'Molecule']]] = None,
    ) -> List[str]:
        """Resolve a flexible collection of molecule identifiers to key names.

        Parameters
        ----------
        identifiers : sequence of str | int | Molecule, optional
            Each element may be:

            - **str** — looked up directly as a dictionary key.
            - **int** — treated as a positional index into the ordered
              dictionary keys (supports negative indexing).
            - **Molecule** — resolved via its ``molecule_name`` attribute.

            When *None*, all keys in the dictionary are returned.

        Returns
        -------
        List[str]
            Resolved molecule-name strings (only those present in the dict).

        Raises
        ------
        TypeError
            If an element is not ``str``, ``int``, or ``Molecule``.
        IndexError
            If an integer index is out of range.
        """
        if identifiers is None:
            return list(self.keys())

        keys_list: Optional[List[str]] = None  # lazily built for index access
        resolved: List[str] = []

        for ident in identifiers:
            if isinstance(ident, str):
                if ident in self:
                    resolved.append(ident)
            elif isinstance(ident, int):
                if keys_list is None:
                    keys_list = list(self.keys())
                # Allow negative indexing like a regular list
                if -len(keys_list) <= ident < len(keys_list):
                    resolved.append(keys_list[ident])
                else:
                    raise IndexError(
                        f"Molecule index {ident} out of range for "
                        f"MoleculeDict with {len(keys_list)} entries."
                    )
            elif isinstance(ident, Molecule):
                name = getattr(ident, 'molecule_name', None)
                if name and name in self:
                    resolved.append(name)
            else:
                raise TypeError(
                    f"Expected str, int, or Molecule, got {type(ident).__name__}"
                )

        return resolved

    def rename_molecule(self, old_name: str, new_name: str) -> bool:
        """Rename a molecule's dict key and its ``name`` attribute.

        Parameters
        ----------
        old_name : str
            Current key in this dict.
        new_name : str
            Desired new key. Must be non-empty and not already present.

        Returns
        -------
        bool
            ``True`` on success, ``False`` if validation failed.
        """
        new_name = new_name.strip()
        if not new_name:
            print("MoleculeDict.rename_molecule: new name is empty.")
            return False
        if old_name not in self:
            print(f"MoleculeDict.rename_molecule: '{old_name}' not found.")
            return False
        if new_name in self:
            print(f"MoleculeDict.rename_molecule: '{new_name}' already exists.")
            return False

        mol = self.pop(old_name)
        mol.name = new_name
        self[new_name] = mol
        from .QuantumStateSchema import QuantumStateRegistry
        QuantumStateRegistry.rename_species(old_name, new_name)
        print(f"MoleculeDict: renamed '{old_name}' → '{new_name}'")
        return True

    def duplicate(self, mol_name: str) -> Optional[str]:
        """Duplicate an existing molecule entry, preserving its physics parameters.

        Generates a unique name, loads a new :class:`Molecule` from the same
        line-list / HITRAN file as the source, then transfers all
        :attr:`Molecule.COPY_PARAMS` values to the new entry.

        Parameters
        ----------
        mol_name : str
            Key of the molecule to duplicate.

        Returns
        -------
        Optional[str]
            The key of the new duplicate molecule, or ``None`` on failure.
        """
        if mol_name not in self:
            print(f"MoleculeDict.duplicate: '{mol_name}' not found.")
            return None

        src: Molecule = self[mol_name]

        # --- unique name ---
        base = f"{mol_name}_copy"
        new_name = base
        counter = 2
        while new_name in self:
            new_name = f"{base}{counter}"
            counter += 1

        new_label = f"{src.displaylabel} (copy)"

        mol_data = {
            "name": new_name,
            "Molecule Name": new_name,
            "Molecule Label": new_label,
            "label": new_label,
            "file": src.filepath,
            "hitran_data": src.hitran_data,
        }

        try:
            results = self.load_molecules(
                [mol_data],
                {},
                update_global_parameters=False,
            )
        except Exception as e:
            print(f"MoleculeDict.duplicate: load failed — {e}")
            return None

        if results.get("success", 0) == 0:
            print(f"MoleculeDict.duplicate: load returned no successes — {results.get('errors')}")
            return None

        new_mol = self.get(new_name)
        if new_mol is not None:
            new_mol.bulk_update_parameters(src.copy_parameters(), skip_notification=True)

        print(f"MoleculeDict: duplicated '{mol_name}' → '{new_name}'")
        return new_name

    def merge_molecules(
        self,
        mol_names: List[str],
        new_name: Optional[str] = None,
    ) -> Optional[str]:
        """Merge the line lists of multiple molecules into a new molecule.

        The new molecule's line list is the concatenation (sorted by wavelength) of every source molecule's line list.
        Physical parameters (temperature, column density, etc.) are copied from the first source molecule.
        The source molecules are left unchanged.

        Parameters
        ----------
        mol_names : list of str
            Keys of the molecules to merge.  Must contain at least two
            valid entries.
        new_name : str, optional
            Name for the merged molecule.  A unique name is generated
            automatically when *None*.

        Returns
        -------
        Optional[str]
            The key of the newly created merged molecule, or ``None`` on
            failure.
        """
        valid = [n for n in mol_names if n in self]
        if len(valid) < 2:
            print(f"MoleculeDict.merge_molecules: need at least 2 valid molecules, got {valid}.")
            return None

        # --- Build merged MoleculeLineList via LineListMaker API ---------
        from iSLAT.Modules.DataProcessing.LineListMaker import LineListMaker

        sources = []
        for n in valid:
            mol = self[n]
            try:
                sources.append(mol.line_list)   # triggers lazy load
            except Exception as exc:
                print(f"MoleculeDict.merge_molecules: could not get line list for '{n}' — {exc}")

        if len(sources) < 2:
            print("MoleculeDict.merge_molecules: no line data retrieved from any source.")
            return None

        # --- Generate a unique name --------------------------------------
        if new_name is None:
            base = "_".join(valid)
        else:
            base = new_name
        new_name = base
        counter = 2
        while new_name in self:
            new_name = f"{base}_{counter}"
            counter += 1

        # LineListMaker.merge handles concat + species tagging;
        # to_linelist() converts back to a MoleculeLineList.
        merged_maker = LineListMaker.merge(*sources, species_override=new_name)
        merged_ll = merged_maker.to_linelist()
        merged_ll.molecule_id = new_name
        if self._global_wavelength_range:
            merged_ll._wavelength_range = self._global_wavelength_range

        # --- Create a minimal Molecule and inject the merged line list ---
        src: Molecule = self[valid[0]]
        mol_data = {
            "name": new_name,
            "Molecule Name": new_name,
            "Molecule Label": new_name,
            "label": new_name,
            "file": None,
            "hitran_data": None,
        }
        try:
            results = self.load_molecules(
                [mol_data],
                {},
                update_global_parameters=False,
            )
        except Exception as exc:
            print(f"MoleculeDict.merge_molecules: molecule load failed — {exc}")
            return None

        if results.get("success", 0) == 0:
            print(f"MoleculeDict.merge_molecules: load returned no successes — {results.get('errors')}")
            return None

        new_mol = self.get(new_name)
        if new_mol is None:
            return None

        # Copy physics params from the first source molecule
        new_mol.bulk_update_parameters(src.copy_parameters(), skip_notification=True)
        # Inject the pre-built merged line list directly, bypassing file loading
        new_mol.lines = merged_ll
        new_mol.intensity = None
        new_mol.spectrum = None

        print(f"MoleculeDict: merged {valid} -> '{new_name}' ({len(merged_ll)} lines)")
        return new_name

    def bulk_update_parameters(
        self,
        parameter_dict: Dict[str, Any],
        molecules: Optional[Sequence[Union[str, int, Molecule]]] = None,
    ) -> None:
        """
        Update one or more physical parameters on many molecules in a single call.

        Each molecule's :meth:`Molecule.bulk_update_parameters` is invoked with
        ``skip_notification=True`` so that individual parameter-change callbacks
        are suppressed. Cache invalidation is performed once at the end, only
        for molecules whose parameters actually changed.

        Parameters
        ----------
        parameter_dict : Dict[str, Any]
            Mapping of parameter names to their new values.  Accepted keys
            correspond to :class:`Molecule` properties, for example:

            - ``'temp'`` — kinetic temperature (K)
            - ``'n_mol'`` — column density (molecules)
            - ``'radius'`` — emitting area radius (AU)
            - ``'distance'`` — source distance (pc)
            - ``'fwhm'`` — instrumental FWHM (km/s)
            - ``'broad'`` — intrinsic line width / micro-turbulence (km/s)
            - ``'rv_shift'`` — radial-velocity shift (km/s)
            - ``'is_visible'`` — toggle molecule visibility (bool)

            Values are automatically converted to the appropriate type
            (usually ``float``) by the underlying ``Molecule`` setter.

        molecules : sequence of str | int | Molecule, optional
            Subset of molecules to update.  Each element may be:

            - **str** — a molecule dictionary key (e.g. ``'H2O'``).
            - **int** — a positional index into the dictionary keys
              (supports negative indexing, e.g. ``-1`` for the last molecule).
            - **Molecule** — a :class:`Molecule` instance already stored
              in this dictionary (resolved via ``molecule_name``).

            When *None* (default) **all** molecules are updated.

        Examples
        --------
        >>> # Set every molecule to 900 K and 1e18 column density
        >>> mol_dict.bulk_update_parameters({'temp': 900, 'n_mol': 1e18})

        >>> # Update only H2O and CO by name
        >>> mol_dict.bulk_update_parameters(
        ...     {'temp': 700},
        ...     molecules=['H2O', 'CO'],
        ... )

        >>> # Update the first two molecules by index
        >>> mol_dict.bulk_update_parameters({'fwhm': 4.0}, molecules=[0, 1])

        >>> # Pass Molecule objects directly
        >>> h2o = mol_dict['H2O']
        >>> mol_dict.bulk_update_parameters({'temp': 500}, molecules=[h2o])
        """
        molecule_names = self._resolve_molecule_names(molecules)
        
        affected_molecules = []
        for mol_name in molecule_names:
            if mol_name in self:
                molecule = self[mol_name]
                old_params = {param: getattr(molecule, param, None) for param in parameter_dict.keys()}
                molecule.bulk_update_parameters(parameter_dict, skip_notification=True)
                
                # Check if any parameters actually changed
                if any(old_params[param] != parameter_dict[param] for param in parameter_dict.keys() if param in old_params):
                    affected_molecules.append(mol_name)
        
        # Only invalidate cache for molecules that actually changed
        if affected_molecules:
            self._selective_cache_invalidation(affected_molecules)
            
    def _clear_all_caches(self) -> None:
        """Clear all caches."""
        self._summed_flux_cache.clear()
    
    def _selective_cache_invalidation(self, molecule_names: Optional[List[str]] = None) -> None:
        """Selectively invalidate cache entries that involve specific molecules."""
        if not molecule_names:
            self._clear_all_caches()
            return
        
        # Convert to set for faster lookup
        mol_set = set(molecule_names)
        
        # Find cache entries that need to be invalidated
        keys_to_remove = []
        for cache_key in list(self._summed_flux_cache.keys()):
            # For now, we'll use a conservative approach and remove all entries
            # In the future, we could track which molecules contributed to each cache entry
            keys_to_remove.append(cache_key)
        
        # Remove invalidated entries
        for key in keys_to_remove:
            if key in self._summed_flux_cache:
                del self._summed_flux_cache[key]
    
    def _on_molecule_parameter_changed(self, molecule_name: str, parameter_name: str, 
                                      old_value: Any, new_value: Any) -> None:
        """Drop the summed-flux cache when a parameter that affects a molecule's flux changes.

        Uses :attr:`Molecule.FLUX_AFFECTING_PARAMS` (plus a replaced
        partition function), so parameters such as ``keplerian_fwhm`` or
        ``instrumental_profile_key`` are not missed.  The cache entries are
        also checked against each molecule's current parameter hash.
        """
        if old_value != new_value:
            if parameter_name in Molecule.FLUX_AFFECTING_PARAMS or parameter_name == 'partition_function':
                self._selective_cache_invalidation([molecule_name])
    
    def get_cache_stats(self) -> Dict[str, Any]:
        """Get comprehensive cache statistics."""
        stats = {
            'summed_flux_cache_size': len(self._summed_flux_cache),
            'summed_flux_cache_entries': []
        }
        
        # Get details about each cache entry
        for cache_key, (wavelengths, flux, param_hash) in self._summed_flux_cache.items():
            entry_stats = {
                'cache_key': cache_key,
                'wavelength_points': len(wavelengths) if wavelengths is not None else 0,
                'flux_points': len(flux) if flux is not None else 0,
                'param_hash': param_hash,
                'memory_size_mb': (wavelengths.nbytes + flux.nbytes) / 1024 / 1024 if wavelengths is not None and flux is not None else 0
            }
            stats['summed_flux_cache_entries'].append(entry_stats)
        
        return stats
    
    def validate_cache_integrity(self) -> Dict[str, Any]:
        """Validate cache integrity and return diagnostic information."""
        validation_results = {
            'valid_entries': 0,
            'invalid_entries': 0,
            'corrupted_entries': [],
            'total_memory_mb': 0
        }
        
        corrupted_keys = []
        for cache_key, (wavelengths, flux, param_hash) in self._summed_flux_cache.items():
            try:
                if self._validate_summed_cache_entry(wavelengths, flux):
                    validation_results['valid_entries'] += 1
                    if wavelengths is not None and flux is not None:
                        validation_results['total_memory_mb'] += (wavelengths.nbytes + flux.nbytes) / 1024 / 1024
                else:
                    validation_results['invalid_entries'] += 1
                    corrupted_keys.append(cache_key)
                    validation_results['corrupted_entries'].append({
                        'cache_key': cache_key,
                        'reason': 'Failed validation'
                    })
            except Exception as e:
                validation_results['invalid_entries'] += 1
                corrupted_keys.append(cache_key)
                validation_results['corrupted_entries'].append({
                    'cache_key': cache_key,
                    'reason': str(e)
                })
        
        # Clean up corrupted entries
        for key in corrupted_keys:
            if key in self._summed_flux_cache:
                del self._summed_flux_cache[key]
        
        return validation_results
    
    def refresh_summed_flux_cache(self, wave_data: np.ndarray = None, visible_only: bool = True) -> Dict[str, Any]:
        """Manually refresh the summed flux cache and return statistics."""
        # Clear existing cache
        old_cache_size = len(self._summed_flux_cache)
        self._clear_all_caches()
        
        # If wave_data is provided, pre-populate cache
        if wave_data is not None:
            molecules = list(self.get_visible_molecules() if visible_only else self.keys())
            if molecules:
                # This will populate the cache
                result_wavelengths, result_flux = self.get_summed_flux(wave_data, visible_only)
                
                return {
                    'cache_cleared': True,
                    'old_cache_size': old_cache_size,
                    'new_cache_size': len(self._summed_flux_cache),
                    'molecules_processed': len(molecules),
                    'result_points': len(result_wavelengths) if result_wavelengths is not None else 0
                }
        
        return {
            'cache_cleared': True,
            'old_cache_size': old_cache_size,
            'new_cache_size': 0,
            'molecules_processed': 0,
            'result_points': 0
        }
    
    @staticmethod
    def _create_molecule_worker(args):
        """Worker function for parallel molecule creation."""
        try:
            mol_data, global_params, init_params = args
            mol_name = mol_data.get("Molecule Name") or mol_data.get("name")
            
            if not mol_name:
                return False, "Missing molecule name", None
            
            from .Molecule import Molecule
            
            def safe_float(key, default=None):
                value = mol_data.get(key, default)
                try:
                    return float(value) if value is not None else default
                except (ValueError, TypeError):
                    return default
            
            molecule = Molecule(
                user_save_data=mol_data if "Molecule Name" in mol_data else None,
                hitran_data=mol_data.get("hitran_data"),
                line_data_source=mol_data.get("line_data_source"),
                line_format=mol_data.get("line_format"),
                name=mol_name,
                filepath=mol_data.get("file") or mol_data.get("File Path"),
                displaylabel=mol_data.get("label") or mol_data.get("Molecule Label", mol_name),
                temp=safe_float("Temp"),
                radius=safe_float("Rad"),
                n_mol=safe_float("N_Mol"),
                color=mol_data.get("Color"),
                is_visible=mol_data.get("Vis", True),
                fwhm=safe_float("FWHM"),
                rv_shift=safe_float("RV Shift"),
                broad=mol_data.get("Broad"),
                initial_molecule_parameters=init_params.get(mol_name, {}),
                **global_params
            )
            
            return True, molecule, mol_name
            
        except Exception as e:
            mol_name = mol_data.get("Molecule Name") or mol_data.get("name", "Unknown")
            return False, str(e), mol_name
    
    def _should_use_multiprocessing(self, molecules_data: List[Dict[str, Any]]) -> bool:
        """Determine if multiprocessing would be beneficial."""
        num_molecules = len(molecules_data)
        
        if num_molecules < 4:
            return False
            
        # Estimate workload based on file sizes
        total_estimated_lines = 0
        for mol_data in molecules_data:
            file_path = (mol_data.get("line_data_source")
                         or mol_data.get("hitran_data")
                         or mol_data.get("File Path"))
            if file_path and os.path.exists(file_path):
                try:
                    file_size = os.path.getsize(file_path)
                    total_estimated_lines += file_size // 80  # Rough estimate
                except:
                    total_estimated_lines += 25000  # Default estimate
        
        return total_estimated_lines > 100000 and num_molecules > 3
    
    # Global parameter management
    # add_callback / remove_callback provided by ObservableMixin
    # Backward-compatible aliases:
    def add_global_parameter_change_callback(self, callback: Callable) -> None:
        """Add a callback for global parameter changes."""
        self.add_callback(callback)
    
    def remove_global_parameter_change_callback(self, callback: Callable) -> None:
        """Remove a callback for global parameter changes."""
        self.remove_callback(callback)

    def _notify_global_parameter_change(self, parameter_name: str, old_value: Any, new_value: Any) -> None:
        """Notify callbacks of global parameter changes.
        
        Callbacks are skipped when ``_suppress_global_callbacks`` is ``True``.
        This is used during bulk operations like ``load_spectrum`` to avoid
        redundant plot refreshes while multiple global parameters are set.
        """
        if self._suppress_global_callbacks:
            return
        self.notify_callbacks(parameter_name, old_value, new_value)

    # Simplified global parameter properties
    @property
    def global_distance(self) -> float:
        return self._global_dist
    
    @global_distance.setter
    def global_distance(self, value: float) -> None:
        old_value = self._global_dist
        self._global_dist = value
        self.bulk_update_parameters({'distance': value})
        self._notify_global_parameter_change('distance', old_value, value)
    
    @property
    def global_wavelength_range(self) -> Tuple[float, float]:
        return self._global_wavelength_range
    
    @global_wavelength_range.setter
    def global_wavelength_range(self, value: Tuple[float, float]) -> None:
        old_value = self._global_wavelength_range
        if value != old_value:
            self._global_wavelength_range = value
            # Propagate to every molecule *without* firing per-molecule
            # class callbacks (which would trigger intermediate plot
            # refreshes before all molecules are consistent).  The lazy
            # _ensure_*_calculated() methods inside Molecule.get_flux()
            # will pick up the new _wavelength_range and propagate it to
            # the MoleculeLineList / Intensity objects on next access.
            for molecule in self.values():
                if molecule._wavelength_range != value:
                    molecule._wavelength_range = value
                    molecule._dirty_flags['intensity'] = True
                    molecule._dirty_flags['spectrum'] = True
                    molecule._dirty_flags['flux'] = True
                    molecule._flux_cache.clear()
            
            self._summed_flux_cache.clear()
            self._notify_global_parameter_change('wavelength_range', old_value, value)
    
    @property
    def global_stellar_rv(self) -> float:
        return self._global_stellar_rv
    
    @global_stellar_rv.setter
    def global_stellar_rv(self, value: float) -> None:
        old_value = self._global_stellar_rv
        self._global_stellar_rv = value
        # When match_spectral_sampling is active the stellar RV affects the
        # rest-frame wavelength grid used for resampling, so the summed flux
        # cache must be invalidated.
        if self._match_spectral_sampling and old_value != value:
            self._summed_flux_cache.clear()
        self._notify_global_parameter_change('stellar_rv', old_value, value)

    @property
    def global_model_pixel_res(self) -> Optional[float]:
        return self._global_model_pixel_res
    
    @global_model_pixel_res.setter
    def global_model_pixel_res(self, value: Optional[float]) -> None:
        old_value = self._global_model_pixel_res
        #value = f'{value:.2e}'
        value = float(value)
        self._global_model_pixel_res = value
        # The canonical grid in get_summed_flux is keyed on this value, so
        # all cached sums are stale the moment the resolution changes.
        self._summed_flux_cache.clear()
        self.bulk_update_parameters({'model_pixel_res': value})
        self._notify_global_parameter_change('model_pixel_res', old_value, value)

    @property
    def global_intensity_calculation_method(self) -> Optional[str]:
        return self._global_intensity_calculation_method
    
    @global_intensity_calculation_method.setter
    def global_intensity_calculation_method(self, value: Optional[str]) -> None:
        old_value = self._global_intensity_calculation_method
        try:
            value = str(value)
        except Exception as e:
            print(f"Error setting intensity_calculation_method: {e}\ndefaulting to 'curve_growth'")
            value = "curve_growth"
        self._global_intensity_calculation_method = value
        self.bulk_update_parameters({'intensity_calculation_method': value})
        self._notify_global_parameter_change('intensity_calculation_method', old_value, value)

    @property
    def match_spectral_sampling(self) -> bool:
        """Whether to interpolate model flux to match data wavelengths pixel-by-pixel."""
        return self._match_spectral_sampling
    
    @match_spectral_sampling.setter
    def match_spectral_sampling(self, value: bool) -> None:
        old_value = self._match_spectral_sampling
        self._match_spectral_sampling = bool(value)
        if old_value != value:
            # Clear summed flux cache when this changes
            self._summed_flux_cache.clear()
            self._notify_global_parameter_change('match_spectral_sampling', old_value, value)

    # ==================================================================
    # Active molecule set management
    # ==================================================================

    @property
    def active_molecule(self) -> Optional["Molecule"]:
        """The primary active molecule in the line inspection plot."""
        return self._active_molecule

    @active_molecule.setter
    def active_molecule(self, molecule) -> None:
        """Set the active molecule by Molecule object or name string."""
        old_molecule = self._active_molecule
        if isinstance(molecule, Molecule):
            self._active_molecule = molecule
        elif isinstance(molecule, str):
            if molecule in self:
                self._active_molecule = self[molecule]
            else:
                raise ValueError(f"Molecule '{molecule}' not found in MoleculeDict.")
        elif molecule is None:
            self._active_molecule = None
        else:
            raise TypeError(
                f"active_molecule must be a Molecule, str, or None — got {type(molecule)!r}"
            )
        self._notify_active_molecule_change(old_molecule, self._active_molecule)

    @property
    def comparison_molecules(self) -> List["Molecule"]:
        """Secondary molecules rendered alongside the active molecule."""
        return list(self._comparison_molecules)

    def get_active_set(self) -> List["Molecule"]:
        """Return the primary molecule followed by all comparison molecules.

        The primary molecule is always first.  None values and duplicates
        are filtered out.
        """
        result: List["Molecule"] = []
        if self._active_molecule is not None:
            result.append(self._active_molecule)
        for mol in self._comparison_molecules:
            if mol is not None and mol not in result:
                result.append(mol)
        return result

    def toggle_comparison_molecule(self, molecule) -> bool:
        """Add or remove *molecule* from the comparison list.

        Parameters
        ----------
        molecule : str or Molecule
            The molecule to toggle.

        Returns
        -------
        bool
            ``True`` if added, ``False`` if removed.
        """
        mol_obj = self._resolve_active_set_molecule(molecule)
        if mol_obj is None:
            return False

        if mol_obj in self._comparison_molecules:
            self._comparison_molecules.remove(mol_obj)
            self._notify_comparison_molecules_change()
            return False
        else:
            self._comparison_molecules.append(mol_obj)
            self._notify_comparison_molecules_change()
            return True

    def promote_to_active_molecule(self, molecule) -> bool:
        """Make *molecule* the primary active molecule.

        The current primary is moved into the comparison list (preserving
        multi-molecule inspection).  If *molecule* was already a comparison
        molecule it is removed from that list.  All other comparisons are
        unchanged.  Active-molecule callbacks fire after comparisons are
        already in their final state.

        Returns
        -------
        bool
            ``True`` on success, ``False`` if molecule could not be resolved
            or was already the active one.
        """
        mol_obj = self._resolve_active_set_molecule(molecule)
        if mol_obj is None:
            return False

        old_active = self._active_molecule
        if mol_obj is old_active:
            return False

        # Silently update comparisons before firing active-molecule callbacks
        # so subscribers see a fully-consistent state.
        if old_active is not None and old_active not in self._comparison_molecules:
            self._comparison_molecules.append(old_active)

        if mol_obj in self._comparison_molecules:
            self._comparison_molecules.remove(mol_obj)

        # Fire active-molecule callbacks (comparisons already final)
        self.active_molecule = mol_obj

        # Notify comparison listeners once
        self._notify_comparison_molecules_change()
        return True

    def clear_comparison_molecules(self) -> None:
        """Remove all comparison molecules."""
        if self._comparison_molecules:
            self._comparison_molecules.clear()
            self._notify_comparison_molecules_change()

    # --- Callback helpers -----------------------------------------------

    def add_active_molecule_change_callback(self, callback: Callable) -> None:
        """Register *callback* to be called when the active molecule changes.

        Signature: ``callback(old_molecule, new_molecule)``
        """
        if callback not in self._active_molecule_change_callbacks:
            self._active_molecule_change_callbacks.append(callback)

    def remove_active_molecule_change_callback(self, callback: Callable) -> None:
        """Deregister *callback* from active-molecule-change notifications."""
        try:
            self._active_molecule_change_callbacks.remove(callback)
        except ValueError:
            pass

    def _notify_active_molecule_change(
        self, old_molecule: Optional["Molecule"], new_molecule: Optional["Molecule"]
    ) -> None:
        for cb in list(self._active_molecule_change_callbacks):
            try:
                cb(old_molecule, new_molecule)
            except Exception as exc:
                print(f"Error in active-molecule callback {cb!r}: {exc}")

    def add_comparison_molecule_change_callback(self, callback: Callable) -> None:
        """Register *callback* to be called when the comparison list changes.

        Signature: ``callback(comparison_molecules_list)``
        """
        if callback not in self._comparison_molecules_change_callbacks:
            self._comparison_molecules_change_callbacks.append(callback)

    def remove_comparison_molecule_change_callback(self, callback: Callable) -> None:
        """Deregister *callback* from comparison-molecule-change notifications."""
        try:
            self._comparison_molecules_change_callbacks.remove(callback)
        except ValueError:
            pass

    def _notify_comparison_molecules_change(self) -> None:
        for cb in list(self._comparison_molecules_change_callbacks):
            try:
                cb(self._comparison_molecules)
            except Exception as exc:
                print(f"Error in comparison-molecule callback {cb!r}: {exc}")

    def _resolve_active_set_molecule(self, molecule) -> Optional["Molecule"]:
        """Resolve a Molecule object or name string to a Molecule in this dict."""
        if isinstance(molecule, Molecule):
            return molecule
        if isinstance(molecule, str) and molecule in self:
            return self[molecule]
        return None