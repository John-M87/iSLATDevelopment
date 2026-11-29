import hashlib
import os
import time
from bisect import bisect_left, bisect_right
from collections import namedtuple
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, Dict, List, NamedTuple, Optional, Union

import numpy as np

if TYPE_CHECKING:
    import pandas

# Performance logging
from iSLAT.Modules.Debug.DebugConfig import debug_config
from iSLAT.Modules.Debug.PerformanceLogger import PerformanceSection, log_timing, perf_log

#from .MoleculeLine import MoleculeLine
# Lazy imports for performance
from ._pandas_import import get_pandas as _get_pandas

# Cache version - increment when cache format changes
# v2: Switched from compressed npz to separate uncompressed npy files for faster loading
# v3: Added source_format tag and extra_columns support for multi-format readers
# v4: Lines are stored in wavelength order (ascending or descending) and the
#     order is recorded in metadata[2], so wavelength ranges are found by
#     binary search instead of reading every line.  Caches of any other
#     version are deleted and rebuilt from the source file.
# v5: Level labels stored as byte strings (S30) instead of U64: rows shrink
#     from 564 to 112 bytes.
_CACHE_VERSION = 5

#: Values of a line list's wavelength order (``_lam_order``).
_LAM_ASCENDING = 1
_LAM_DESCENDING = -1
_LAM_UNSORTED = 0


def _wavelength_order(lam) -> int:
    """Return whether *lam* is ascending, descending or unsorted.

    Reads every value, so it is only used when a cache is built and for
    in-memory lists.  Arrays with NaNs count as unsorted.
    """
    lam = np.asarray(lam)
    if len(lam) < 2:
        return _LAM_ASCENDING
    steps = np.diff(lam)
    if np.all(steps >= 0):
        return _LAM_ASCENDING
    if np.all(steps <= 0):
        return _LAM_DESCENDING
    return _LAM_UNSORTED


def _rows_in_wavelength_range(data, lam_min: float, lam_max: float, order: int):
    """Return the rows of *data* with ``lam_min <= lam <= lam_max``, in their original order.

    For wavelength-ordered data the bounds are found by binary search over the
    ``lam`` field, which touches about log2(n) rows, and only that slice is
    copied, so a memory-mapped cache is read only where the range lies.
    Unsorted data falls back to a boolean mask over every row.  The result is
    always a copy, as the mask's was.
    """
    lam = data['lam']
    if order == _LAM_ASCENDING:
        lo = bisect_left(lam, lam_min)
        hi = bisect_right(lam, lam_max)
    elif order == _LAM_DESCENDING:
        # Negating the key makes the descending column ascending for bisect.
        lo = bisect_left(lam, -lam_max, key=lambda x: -x)
        hi = bisect_right(lam, -lam_min, key=lambda x: -x)
    else:
        return data[(lam >= lam_min) & (lam <= lam_max)]
    return np.array(data[lo:max(lo, hi)])

class LineTuple(NamedTuple):
    """Named tuple for line data"""
    nr: np.ndarray[int]
    '''Line number'''
    lev_up: np.ndarray[str]
    '''Upper energy level (quantum state label)'''
    lev_low: np.ndarray[str]
    '''Lower energy level (quantum state label)'''
    lam: np.ndarray[float]
    '''Wavelength in microns'''
    freq: np.ndarray[float]
    '''Frequency in Hz'''
    a_stein: np.ndarray[float]
    '''Einstein A coefficient'''
    e_up: np.ndarray[float]
    '''Upper state energy'''
    e_low: np.ndarray[float]
    '''Lower state energy'''
    g_up: np.ndarray[int]
    '''Upper state degeneracy'''
    g_low: np.ndarray[int]
    '''Lower state degeneracy'''

# Structured array dtype for efficient line data storage
# Note: lev_up and lev_low are quantum state labels (strings like '0_0_0|10_2_9').
# They are stored as byte strings: UTF-8 text, 1 byte per ASCII character,
# where NumPy's Unicode strings take 4.  The .par format allows 30 characters;
# a list whose labels are longer (e.g. from a CSV) gets wider label fields
# (see _line_dtype), so nothing is truncated.  Labels are decoded back to str
# wherever they leave MoleculeLineList (see _decode_labels).
_LABEL_FIELDS = ('lev_up', 'lev_low')
_LABEL_WIDTH = 30


def _line_dtype(label_width: int = _LABEL_WIDTH) -> np.dtype:
    """Structured dtype of the line array, with *label_width*-byte level labels."""
    return np.dtype([
        ('nr', np.int32),
        ('lev_up', f'S{label_width}'),
        ('lev_low', f'S{label_width}'),
        ('lam', np.float64),
        ('freq', np.float64),
        ('a_stein', np.float64),
        ('e_up', np.float64),
        ('e_low', np.float64),
        ('g_up', np.int32),
        ('g_low', np.int32)
    ])


_LINE_DTYPE = _line_dtype()

#: Numeric fields of the line array and the default for a missing value.
_NUMERIC_DEFAULTS = (('nr', 0), ('lam', 0.0), ('freq', 0.0), ('a_stein', 0.0),
                     ('e_up', 0.0), ('e_low', 0.0), ('g_up', 0), ('g_low', 0))


def _encode_labels(labels: List[str]) -> np.ndarray:
    """Encode label strings as a byte-string array at least ``_LABEL_WIDTH`` wide.

    ASCII labels (all HITRAN / ExoMol .par labels) are converted in one
    vectorised step; anything else is UTF-8 encoded.  The width grows to the
    longest label, so no label is truncated.
    """
    text = np.array(labels, dtype=str)
    width = max(_LABEL_WIDTH, text.dtype.itemsize // 4)
    try:
        return text.astype(f'S{width}')
    except UnicodeEncodeError:
        encoded = np.char.encode(text, 'utf-8')
        return encoded.astype(f'S{max(_LABEL_WIDTH, encoded.dtype.itemsize)}')


def _decode_labels(labels) -> np.ndarray:
    """Return a label column as a ``str`` array, sized to its longest label.

    Byte-string columns are decoded (ASCII in one vectorised step, UTF-8
    otherwise); ``str`` / object arrays are returned unchanged.
    """
    labels = np.asarray(labels)
    if labels.dtype.kind != 'S':
        return labels
    width = int(np.strings.str_len(labels).max()) if labels.size else 0
    try:
        return labels.astype(f'U{max(width, 1)}')
    except UnicodeDecodeError:
        return np.char.decode(labels, 'utf-8')


def _label_str(value) -> str:
    """One label (bytes from the line array, or str) as ``str``."""
    return value.decode('utf-8') if isinstance(value, bytes) else str(value)


def _with_str_labels(data: np.ndarray) -> np.ndarray:
    """Copy of the structured line array *data* with ``str`` level labels.

    Used where whole rows leave the class (``tolist()``, DataFrames), so
    callers see ``str`` labels as before.
    """
    if not any(data.dtype[name].kind == 'S' for name in _LABEL_FIELDS if name in data.dtype.names):
        return data
    decoded = {name: _decode_labels(data[name]) for name in _LABEL_FIELDS if name in data.dtype.names}
    out = np.empty(len(data), dtype=[(name, decoded[name].dtype if name in decoded else data.dtype[name])
                                     for name in data.dtype.names])
    for name in data.dtype.names:
        out[name] = decoded.get(name, data[name])
    return out


def _build_line_array(lines_data: List[dict]) -> np.ndarray:
    """Structured line array from a list of line dicts (missing keys get defaults)."""
    if not lines_data:
        return np.empty(0, dtype=_LINE_DTYPE)
    lev_up = _encode_labels([str(d.get('lev_up', '')) for d in lines_data])
    lev_low = _encode_labels([str(d.get('lev_low', '')) for d in lines_data])
    width = max(lev_up.dtype.itemsize, lev_low.dtype.itemsize)
    data = np.empty(len(lines_data), dtype=_line_dtype(width))
    data['lev_up'] = lev_up
    data['lev_low'] = lev_low
    for name, default in _NUMERIC_DEFAULTS:
        data[name] = [d.get(name, default) for d in lines_data]
    return data


def _make_line_objects(molecule_id, data: np.ndarray) -> list:
    """``MoleculeLine`` objects for the rows of the structured line array *data*.

    ``tolist()`` turns each record into a tuple of Python int / str / float
    in C (labels decoded first), ~3x faster than converting field by field.
    """
    from iSLAT.Modules.DataTypes.MoleculeLine import MoleculeLine
    names = data.dtype.names
    return [MoleculeLine(molecule_id, dict(zip(names, row)))
            for row in _with_str_labels(data).tolist()]

from ._mixins import WavelengthRangeMixin


class MoleculeLineList(WavelengthRangeMixin):
    """
    Efficient molecular line list with lazy loading and caching.
    """
    __slots__ = ('molecule_id', 'lines', 'partition_function', '_partition_type', 
                 '_lines_type', '_lines_cache', '_lines_cache_valid', '_wavelengths_cache',
                 '_frequencies_cache', '_a_stein_cache', '_e_up_cache', '_e_low_cache',
                 '_g_up_cache', '_g_low_cache', '_data_loaded', '_filename', '_raw_lines_data',
                 '_pandas_df_cache', '_molar_mass', '_wavelength_range', '_filtered_raw_data',
                 '_lev_up_cache', '_lev_low_cache', '_extra_fields', '_source_format',
                 '_quantum_cache', '_lam_order', '_hitran_id', '_hitran_iso',
                 '_header_names', '_header_read', '_species_override')
    
    # Class-level reader registry — populated lazily to avoid circular imports
    _reader_registry: ClassVar[Dict[str, Any]] = {}
    
    def __init__(self, molecule_id: Optional[str] = None, filename: Optional[str | Path] = None, 
                 lines_data: Optional[List[dict]] = None,
                 wavelength_range: Optional[tuple] = None,
                 format: Optional[str] = None,
                 extra_fields: Optional[Dict[str, list]] = None):
        """
        Initialize a MoleculeLineList object.

        Parameters
        ----------
        molecule_id : str
            Identifier for the molecule.
        lines_data : list of dict, optional
            List of dictionaries containing line data with keys like 'frequency', 'wavelength', 'intensity', etc.
        filename : str | Path, optional
            Path to a .par file to read molecular data from.
        wavelength_range : tuple of (float, float), optional
            Wavelength range ``(lam_min, lam_max)`` in microns.  When set,
            all data accessors return only lines within this range.
        format : str, optional
            File format hint (``"hitran"``, ``"csv"``, ``"saved"``, or
            ``"auto"``).  When *None* or ``"auto"`` the format is detected
            from the file extension / header.  Only used when *filename*
            is provided.
        extra_fields : dict[str, list], optional
            Additional per-line columns beyond the 10 core fields.
            Keys are column names, values are lists aligned with
            *lines_data*.  Preserved through round-trips.
        """
        self.molecule_id = molecule_id
        self.lines: List[Any] = []
        self.partition_function = None
        self._data_loaded = False
        self._filename = filename
        self._raw_lines_data = None
        self._pandas_df_cache = None
        self._molar_mass = None
        self._wavelength_range = wavelength_range
        self._filtered_raw_data = None
        self._extra_fields: Dict[str, list] = extra_fields or {}
        self._source_format: Optional[str] = format
        # Wavelength order of _raw_lines_data (_LAM_* value); None = not yet known.
        self._lam_order: Optional[int] = None
        # Species information from the file header (see the species property)
        self._hitran_id: Optional[int] = None
        self._hitran_iso: Optional[int] = None
        self._header_names: List[str] = []
        self._header_read = False
        self._species_override: Optional[str] = None
        
        # Define namedtuple types for data structure
        self._partition_type = namedtuple('partition', ['t', 'q'])
        self._lines_type = LineTuple
        #namedtuple('lines', ['nr', 'lev_up', 'lev_low', 'lam', 'freq', 'a_stein',
                           #                    'e_up', 'e_low', 'g_up', 'g_low'])
        
        # Cache for performance optimization
        self._lines_cache = None
        self._lines_cache_valid = False
        self._wavelengths_cache = None
        self._frequencies_cache = None
        self._a_stein_cache = None
        self._e_up_cache = None
        self._e_low_cache = None
        self._g_up_cache = None
        self._g_low_cache = None
        self._lev_up_cache = None
        self._lev_low_cache = None
        self._quantum_cache: dict = {}
        
        # Lazy loading - only load data when needed
        if filename:
            self._filename = filename
        elif lines_data:
            self._load_from_data(lines_data)

    # ================================
    # Class-level reader registry API
    # ================================

    @classmethod
    def _ensure_registry(cls) -> None:
        """Populate the reader registry on first access (avoids circular imports)."""
        if not cls._reader_registry:
            from iSLAT.Modules.FileHandling.line_list_readers import DEFAULT_READERS
            cls._reader_registry.update(DEFAULT_READERS)

    @classmethod
    def register_reader(cls, format_name: str, reader: Any) -> None:
        """Register a new reader for *format_name*.

        Parameters
        ----------
        format_name : str
            Short tag (e.g. ``"parquet"``, ``"fits"``).
        reader : LineListReader
            Any object with a ``read(filepath) -> ReadResult`` method.
        """
        cls._ensure_registry()
        cls._reader_registry[format_name] = reader

    @classmethod
    def from_file(
        cls,
        filepath: Union[str, Path],
        molecule_id: Optional[str] = None,
        format: Optional[str] = None,
        wavelength_range: Optional[tuple] = None,
    ) -> "MoleculeLineList":
        """Construct a :class:`MoleculeLineList` from any supported file.

        This is the recommended entry point for creating a line list from
        a file.  The *format* is auto-detected when omitted.

        Parameters
        ----------
        filepath : str or Path
            Path to the line-list file.
        molecule_id : str, optional
            Molecule identifier.  If *None*, attempts to derive it from
            the file metadata.
        format : str, optional
            ``"hitran"``, ``"csv"``, ``"saved"``, or *None* for auto.
        wavelength_range : tuple, optional
            ``(lam_min, lam_max)`` filter.

        Returns
        -------
        MoleculeLineList
        """
        cls._ensure_registry()

        from iSLAT.Modules.FileHandling.line_list_readers import ReadResult, detect_format

        filepath = Path(filepath)
        fmt = format or detect_format(filepath)

        reader = cls._reader_registry.get(fmt)
        if reader is None:
            raise ValueError(
                f"No reader registered for format {fmt!r}.  "
                f"Available: {sorted(cls._reader_registry)}"
            )

        result: ReadResult = reader.read(filepath)

        # Derive molecule_id from metadata when not explicitly given
        mid = molecule_id
        if mid is None:
            species = result.metadata.get("species")
            if species and len(species) == 1:
                mid = species[0]

        obj = cls(
            molecule_id=mid,
            lines_data=result.lines_data,
            wavelength_range=wavelength_range,
            format=fmt,
            extra_fields=result.extra_columns,
        )

        # Attach partition function and metadata
        obj.partition_function = result.partition
        obj._molar_mass = result.metadata.get("molar_mass")
        obj._set_header_info(result.metadata)
        from iSLAT.Modules.FileHandling.line_list_species import species_override_for_file
        obj._species_override = species_override_for_file(filepath)
        obj._register_species()

        return obj

    # ================================
    # Extra-fields / source-format properties
    # ================================

    @property
    def extra_fields(self) -> Dict[str, list]:
        """Additional per-line columns beyond the 10-core dtype.

        Returns an empty dict when the line list was loaded from HITRAN
        (which has no extras).  For CSV / saved-lines sources this may
        contain ``xmin``, ``xmax``, ``Flux_data``, etc.
        """
        return self._extra_fields

    @property
    def source_format(self) -> Optional[str]:
        """Format tag of the original file (``"hitran"``, ``"csv"``, ``"saved"``, or *None*)."""
        return self._source_format

    def _ensure_data_loaded(self):
        """Ensure molecular data is loaded (lazy loading)."""
        if not self._data_loaded and self._filename is not None:
            self._load_from_file(self._filename)
            self._data_loaded = True

    # ================================
    # Wavelength Range Filtering
    # ================================
    # wavelength_range property provided by WavelengthRangeMixin

    def _on_wavelength_range_changed(self, old, new):
        """Hook called by WavelengthRangeMixin when wavelength_range changes."""
        self._filtered_raw_data = None
        self.lines = None  # Force recreation of line objects
        self._invalidate_caches()

    def _get_active_raw_data(self):
        """Return raw line data filtered by *wavelength_range* (if set).

        When ``wavelength_range`` is ``None`` the full array is returned.
        The filtered view is cached and rebuilt only when the range
        changes (via the setter which invalidates all caches).
        """
        self._ensure_data_loaded()
        if self._raw_lines_data is None or len(self._raw_lines_data) == 0:
            return self._raw_lines_data

        if self._wavelength_range is None:
            return self._raw_lines_data

        if self._filtered_raw_data is not None:
            return self._filtered_raw_data

        lam_min, lam_max = self._wavelength_range
        self._filtered_raw_data = _rows_in_wavelength_range(
            self._raw_lines_data, lam_min, lam_max, self._get_lam_order()
        )
        return self._filtered_raw_data

    def _get_lam_order(self) -> int:
        """Wavelength order of ``_raw_lines_data``, worked out on first use.

        Line lists loaded from a cache get it from the cache metadata; for
        lists built in memory it is computed once here.
        """
        if self._lam_order is None:
            raw = self._raw_lines_data
            self._lam_order = _LAM_UNSORTED if raw is None else _wavelength_order(raw['lam'])
        return self._lam_order

    def _sort_by_wavelength(self) -> None:
        """Put the lines in wavelength order, keeping the order when it already is one.

        Line lists that are already ascending or descending (most HITRAN
        files are sorted by wavenumber, i.e. descending wavelength) keep
        their order; unsorted ones are stably sorted ascending, with
        :attr:`extra_fields` reordered to match.  Called before a cache is
        written so cached lists can be range-searched.
        """
        raw = self._raw_lines_data
        if raw is None:
            return
        order = _wavelength_order(raw['lam'])
        if order == _LAM_UNSORTED and not np.isnan(raw['lam']).any():
            perm = np.argsort(raw['lam'], kind='stable')
            self._raw_lines_data = raw[perm]
            for col, values in list(self._extra_fields.items()):
                if len(values) == len(perm):
                    self._extra_fields[col] = [values[i] for i in perm]
            order = _LAM_ASCENDING
            self.lines = None
            self._invalidate_caches()
        self._lam_order = order

    def without_wavelength_range(self) -> "MoleculeLineList":
        """Return this line list with no *wavelength_range* applied.

        The copy shares the already-loaded line data rather than re-reading
        the source file, so it also covers lists built in memory (e.g. a
        filtered result) that have no file behind them.  Returns ``self``
        when no range is set.
        """
        self._ensure_data_loaded()
        if self._wavelength_range is None or self._raw_lines_data is None:
            return self
        full = MoleculeLineList(molecule_id=self.molecule_id,
                                format=self._source_format,
                                extra_fields=dict(self._extra_fields))
        full._filename = self._filename
        full._raw_lines_data = self._raw_lines_data
        full._lam_order = self._lam_order
        full.partition_function = self.partition_function
        full._molar_mass = self._molar_mass
        full._copy_species_info(self)
        full.lines = None  # Created on demand
        full._data_loaded = True
        return full

    def _load_from_data(self, lines_data: List[dict]):
        """Load from provided line data with optimized batch processing."""
        # Convert list of dicts to structured numpy array for fast column access
        self._raw_lines_data = _build_line_array(lines_data)
        
        self._lam_order = None  # Worked out on first range query
        self.lines = None  # Will be created on demand
        self._data_loaded = True
        self._invalidate_caches()

    # ================================
    # Binary Cache System for HITRAN Files
    # ================================
    def _get_cache_path(self, source_filepath: str) -> str:
        """
        Get the cache file path for a given source file.
        
        Parameters
        ----------
        source_filepath : str
            Path to the original source file (.par, .csv, etc.)
            
        Returns
        -------
        str
            Path to the cache directory for this molecule/file
        """
        from iSLAT.Modules.FileHandling import line_cache_folder_path
        
        # Create cache folder if it doesn't exist
        os.makedirs(line_cache_folder_path, exist_ok=True)
        
        # Generate cache directory name based on source file name and molecule_id
        source_basename = os.path.basename(source_filepath)
        # Use a directory for v3 cache (multiple .npy files)
        cache_dir = os.path.join(line_cache_folder_path, f"{self.molecule_id}_{source_basename}")
        return cache_dir
    
    def _is_cache_valid(self, source_filepath: str, cache_filepath: str) -> bool:
        """
        Check if the cache file is valid (exists and is newer than source).
        
        Parameters
        ----------
        source_filepath : str
            Path to the original .par file
        cache_filepath : str
            Path to the cache directory
            
        Returns
        -------
        bool
            True if cache is valid and can be used
        """
        # For v2 cache, check if the directory and metadata file exist
        metadata_file = os.path.join(cache_filepath, "metadata.npy")
        lines_file = os.path.join(cache_filepath, "lines.npy")
        
        if not os.path.exists(metadata_file) or not os.path.exists(lines_file):
            return False
        
        if not os.path.exists(source_filepath):
            return False
        
        # Check if cache is newer than source file
        cache_mtime = os.path.getmtime(metadata_file)
        source_mtime = os.path.getmtime(source_filepath)
        
        return cache_mtime > source_mtime
    
    def _load_from_cache(self, cache_filepath: str) -> bool:
        """
        Load molecular data from fast binary cache files.
        
        Uses separate .npy files without compression.
        Restores source_format and extra_columns when available (v3+).
        
        Parameters
        ----------
        cache_filepath : str
            Path to the cache directory
            
        Returns
        -------
        bool
            True if cache was loaded successfully, False otherwise
        """
        try:
            metadata_file = os.path.join(cache_filepath, "metadata.npy")
            lines_file = os.path.join(cache_filepath, "lines.npy")
            partition_t_file = os.path.join(cache_filepath, "partition_t.npy")
            partition_q_file = os.path.join(cache_filepath, "partition_q.npy")
            
            # Load metadata (small, fast)
            metadata = np.load(metadata_file, allow_pickle=False)
            cache_version = int(metadata[0])
            
            if cache_version != _CACHE_VERSION:
                print(f"Cache version mismatch (got {cache_version}, expected {_CACHE_VERSION}), rebuilding...")
                return False
            
            self._molar_mass = float(metadata[1])
            
            # Load partition function (small arrays, fast)
            partition_t = np.load(partition_t_file, allow_pickle=False)
            partition_q = np.load(partition_q_file, allow_pickle=False)
            self.partition_function = self._partition_type(t=partition_t, q=partition_q)
            
            # Use memory mapping for very large files, direct load for smaller ones
            file_size = os.path.getsize(lines_file)
            if file_size > 25_000_000:  # > 25MB: use memory mapping
                self._raw_lines_data = np.load(lines_file, mmap_mode='r', allow_pickle=False)
            else:
                self._raw_lines_data = np.load(lines_file, allow_pickle=False)
            
            # v3+: restore source_format
            fmt_file = os.path.join(cache_filepath, "source_format.npy")
            if os.path.exists(fmt_file):
                fmt_arr = np.load(fmt_file, allow_pickle=True)
                self._source_format = str(fmt_arr.item()) if fmt_arr.size else None

            # v3+: restore extra_columns (pickled dict)
            extras_file = os.path.join(cache_filepath, "extra_columns.npy")
            if os.path.exists(extras_file):
                extras = np.load(extras_file, allow_pickle=True)
                self._extra_fields = extras.item() if extras.size else {}

            self.lines = None  # Will be created on demand
            self._data_loaded = True
            self._invalidate_caches()
            self._lam_order = int(metadata[2])
            if metadata.size >= 5:  # written since the header species was cached
                self._hitran_id = None if np.isnan(metadata[3]) else int(metadata[3])
                self._hitran_iso = None if np.isnan(metadata[4]) else int(metadata[4])

            return True

        except Exception as e:
            print(f"Failed to load cache: {e}")
            return False

    @staticmethod
    def _delete_cache(cache_filepath: str) -> None:
        """Delete an invalid cache directory (old version, stale or unreadable).

        Leftover files such as an old ``extra_columns.npy`` could otherwise
        survive the rebuild.  Failures (e.g. a file still open on Windows)
        are reported and ignored; the rebuild then overwrites what it can.
        """
        import shutil
        if not os.path.isdir(cache_filepath):
            return
        try:
            shutil.rmtree(cache_filepath)
            print(f"[CACHE] Deleted invalid cache: {os.path.basename(cache_filepath)}")
        except OSError as e:
            print(f"Failed to delete invalid cache {cache_filepath}: {e}")

    def _save_to_cache(self, cache_filepath: str) -> bool:
        """
        Save molecular data to fast binary cache files.
        
        Uses separate uncompressed .npy files for maximum load speed.
        v3: also persists source_format and extra_columns.
        
        Parameters
        ----------
        cache_filepath : str
            Path to the cache directory
            
        Returns
        -------
        bool
            True if cache was saved successfully, False otherwise
        """
        try:
            # Create cache directory
            os.makedirs(cache_filepath, exist_ok=True)
            
            # Prepare partition function arrays
            partition_t = np.array(self.partition_function.t, dtype=np.float64) if self.partition_function else np.array([], dtype=np.float64)
            partition_q = np.array(self.partition_function.q, dtype=np.float64) if self.partition_function else np.array([], dtype=np.float64)
            
            # Save partition function arrays
            np.save(os.path.join(cache_filepath, "partition_t.npy"), partition_t)
            np.save(os.path.join(cache_filepath, "partition_q.npy"), partition_q)
            
            # Save lines data - the main payload.  Written to a temporary file
            # and swapped in, because an existing lines.npy may be memory-mapped
            # (truncating a mapped file in place can crash the process).
            lines_file = os.path.join(cache_filepath, "lines.npy")
            tmp_file = lines_file + ".tmp.npy"
            np.save(tmp_file, self._raw_lines_data)
            os.replace(tmp_file, lines_file)
            
            # v3: Save source format tag
            np.save(
                os.path.join(cache_filepath, "source_format.npy"),
                np.array(self._source_format or "", dtype=object),
            )

            # v3: Save extra columns (pickled dict of lists)
            if self._extra_fields:
                np.save(
                    os.path.join(cache_filepath, "extra_columns.npy"),
                    np.array(self._extra_fields, dtype=object),
                )

            # Metadata last (version, molar mass, wavelength order, HITRAN
            # molecule and isotopologue numbers): its mtime is what
            # _is_cache_valid compares, and a cache missing it is never used,
            # so a half-written cache is rebuilt.
            metadata = np.array(
                [_CACHE_VERSION, self._molar_mass if self._molar_mass else 0.0, self._get_lam_order(),
                 np.nan if self._hitran_id is None else self._hitran_id,
                 np.nan if self._hitran_iso is None else self._hitran_iso],
                dtype=np.float64,
            )
            np.save(os.path.join(cache_filepath, "metadata.npy"), metadata)

            return True
            
        except Exception as e:
            print(f"Failed to save cache: {e}")
            return False

    def _load_from_file(self, filename: str | Path):
        """
        Load molecular data from a file, using binary cache if available.

        When ``_source_format`` is set (or auto-detected as non-HITRAN),
        the reader registry is consulted.  Otherwise the legacy HITRAN
        path is used for full backward compatibility.
        
        Parameters
        ----------
        filename : str | Path
            Path to the data file.
        """
        section = PerformanceSection(f"MoleculeLineList._load_from_file({self.molecule_id})")
        section.start()
        
        # Resolve full path for cache lookup
        from iSLAT.Modules.FileHandling import absolute_data_files_path, hitran_data_folder_path
        
        if os.path.isabs(filename):
            source_filepath = str(filename)
        else:
            # Try relative to data files path
            source_filepath = os.path.join(absolute_data_files_path, str(filename))
            if not os.path.exists(source_filepath):
                source_filepath = str(filename)

        # --- Determine format --------------------------------------------------
        fmt = self._source_format
        if fmt is None or fmt == "auto":
            try:
                from iSLAT.Modules.FileHandling.line_list_readers import detect_format
                fmt = detect_format(source_filepath)
                self._source_format = fmt
            except (ValueError, ImportError):
                # Fallback: assume HITRAN for backward compat
                fmt = "hitran"
                self._source_format = fmt

        # --- Cache check (applies to all formats) ----------------------------
        cache_filepath = self._get_cache_path(source_filepath)
        
        section.mark("check_cache")
        if self._is_cache_valid(source_filepath, cache_filepath):
            section.mark("load_from_cache")
            if self._load_from_cache(cache_filepath):
                debug_config.info('molecule_dict', f"[CACHE HIT] Loaded {self.molecule_id} from binary cache")
                if fmt == "hitran" and self._hitran_id is None:
                    self._read_header_info(source_filepath)  # cache written before ids were stored
                self._register_species()
                section.mark("cache_load_complete")
                section.end()
                section.get_breakdown(print_output=True)
                return

        # An existing cache that was not used is invalid (older than the
        # source, another cache version, or unreadable): delete it so it is
        # rebuilt from scratch below.  A cache whose source file is missing
        # is kept, since it cannot be rebuilt now.
        if os.path.exists(source_filepath):
            self._delete_cache(cache_filepath)

        # --- Cache miss — read via the appropriate reader ---------------------
        section.mark("read_data")
        print(f"[CACHE MISS] Parsing {self.molecule_id} from source file...")

        if fmt == "hitran":
            # Legacy HITRAN path — keeps full backward compatibility
            from iSLAT.Modules.FileHandling.molecular_data_reader import read_molecular_data
            
            partition_function, lines_data, other_fields = read_molecular_data(self.molecule_id, filename)
            section.mark("parse_complete")
            
            self.partition_function = partition_function
            self._molar_mass = dict(other_fields or []).get("Molar_Mass")
            print(f'Molar_mass: {self._molar_mass}')
            self._read_header_info(source_filepath)
        else:
            # Use reader registry for CSV / saved / custom formats
            self.__class__._ensure_registry()
            reader = self.__class__._reader_registry.get(fmt)
            if reader is None:
                raise ValueError(
                    f"No reader registered for format {fmt!r}.  "
                    f"Available: {sorted(self.__class__._reader_registry)}"
                )

            from iSLAT.Modules.FileHandling.line_list_readers import ReadResult
            result: ReadResult = reader.read(source_filepath)
            section.mark("parse_complete")

            self.partition_function = result.partition
            self._molar_mass = result.metadata.get("molar_mass")
            self._extra_fields = result.extra_columns
            self._set_header_info(result.metadata)
            lines_data = result.lines_data

        # Convert list of dicts to structured numpy array for fast column access
        section.mark("convert_to_structured_array")
        self._raw_lines_data = _build_line_array(lines_data)
        
        self.lines = None  # Will be created on demand
        self._data_loaded = True
        self._invalidate_caches()
        # Wavelength order lets range queries binary-search the cache.
        self._sort_by_wavelength()
        
        # Save to cache for next time
        section.mark("save_to_cache")
        if self._save_to_cache(cache_filepath):
            print(f"[CACHE SAVED] {self.molecule_id} cached for faster loading")
        self._register_species()
        
        section.end()
        section.get_breakdown(print_output=True)
        
    def _ensure_lines_created(self):
        """Ensure MoleculeLine objects are created from (filtered) raw data."""
        active_data = self._get_active_raw_data()
        if self.lines is None and active_data is not None and len(active_data) > 0:
            self.lines = _make_line_objects(self.molecule_id, active_data)

    def _invalidate_caches(self):
        """Invalidate all cached data."""
        self._lines_cache_valid = False
        self._lines_cache = None
        self._wavelengths_cache = None
        self._frequencies_cache = None
        self._a_stein_cache = None
        self._e_up_cache = None
        self._e_low_cache = None
        self._g_up_cache = None
        self._g_low_cache = None
        self._lev_up_cache = None
        self._lev_low_cache = None
        self._pandas_df_cache = None  # Invalidate DataFrame cache too
        self._filtered_raw_data = None  # Force re-filter on next access
        self._quantum_cache.clear()

    # Quantum-state access
    @property
    def quantum_schema(self):
        """Return the :class:`~.QuantumStateSchema.QuantumStateSchema` for this molecule.

        The schema of :attr:`species`, looked up in
        :class:`~.QuantumStateSchema.QuantumStateRegistry`.  Importing
        :mod:`~.HITRANQuantumSchemas` here (on first access) registers all
        HITRAN schemas as a side-effect while keeping startup cost zero when
        the feature is not used.
        """
        import iSLAT.Modules.DataTypes.HITRANQuantumSchemas  # noqa: F401 — register side-effect

        from .QuantumStateSchema import QuantumStateRegistry
        return QuantumStateRegistry.get_schema(self.species or self.molecule_id)

    @property
    def species(self) -> Optional[str]:
        """The registered species whose quantum-number schema these lines use, or ``None``.

        In order: a manual override (:attr:`species` set on this list, then the
        file's entry in ``LineListSpecies.json``), the HITRAN molecule number in
        the file header, a molecule name in the header, then :attr:`molecule_id`
        or its ``_`` prefix (``"H2O_hot_v0"`` -> ``"H2O"``), then the same for
        the file name.
        """
        from iSLAT.Modules.FileHandling.line_list_species import species_override_for_file

        from .HITRANQuantumSchemas import species_for_hitran_number
        from .QuantumStateSchema import QuantumStateRegistry

        self._ensure_header_info()
        file_stem = Path(str(self._filename)).stem if self._filename else None
        candidates = [self._species_override, species_override_for_file(self._filename),
                      species_for_hitran_number(self._hitran_id), *self._header_names,
                      self.molecule_id, file_stem]
        for candidate in candidates:
            species = QuantumStateRegistry.species_from_name(candidate)
            if species:
                return species
        return None

    @species.setter
    def species(self, value: Optional[str]) -> None:
        """Override the species for this line list (``None`` clears the override)."""
        self._species_override = value or None
        self._quantum_cache.clear()
        self._register_species()

    @property
    def hitran_id(self) -> Optional[int]:
        """The HITRAN molecule number from the file header (``None`` if not given)."""
        self._ensure_header_info()
        return self._hitran_id

    @property
    def hitran_iso(self) -> Optional[int]:
        """The HITRAN isotopologue number from the file header (``None`` if not given)."""
        self._ensure_header_info()
        return self._hitran_iso

    def _read_header_info(self, source_filepath) -> None:
        from iSLAT.Modules.FileHandling.molecular_data_reader import read_par_header
        try:
            info = read_par_header(source_filepath)
        except OSError:
            return
        self._hitran_id = info["hitran_id"] if info["hitran_id"] is not None else self._hitran_id
        self._hitran_iso = info["hitran_iso"] if info["hitran_iso"] is not None else self._hitran_iso
        self._header_names = info["names"]
        self._header_read = True

    def _ensure_header_info(self) -> None:
        """Read the header of a not-yet-loaded .par file (a few lines) for its species."""
        if self._header_read or self._data_loaded or self._hitran_id is not None or not self._filename:
            return
        if str(self._filename).lower().endswith(".par"):
            from iSLAT.Modules.FileHandling import absolute_data_files_path
            path = str(self._filename)
            if not os.path.isabs(path) and not os.path.exists(path):
                path = os.path.join(absolute_data_files_path, path)
            self._read_header_info(path)
        self._header_read = True

    def _set_header_info(self, metadata: Dict[str, Any]) -> None:
        """Species information from a reader's metadata (.par header or CSV ``species`` column)."""
        self._hitran_id = metadata.get("hitran_id", self._hitran_id)
        self._hitran_iso = metadata.get("hitran_iso", self._hitran_iso)
        names = list(metadata.get("header_names") or [])
        species = metadata.get("species")
        if species and len(species) == 1:
            names.append(str(species[0]))
        self._header_names = names
        self._header_read = True

    def _copy_species_info(self, other: "MoleculeLineList") -> None:
        self._hitran_id, self._hitran_iso = other._hitran_id, other._hitran_iso
        self._header_names = list(other._header_names)
        self._header_read = other._header_read
        self._species_override = other._species_override

    def _register_species(self) -> None:
        """Let schema lookups by :attr:`molecule_id` (e.g. a renamed molecule) find :attr:`species`."""
        if not self.molecule_id:
            return
        import iSLAT.Modules.DataTypes.HITRANQuantumSchemas  # noqa: F401 — register side-effect

        from .QuantumStateSchema import QuantumStateRegistry
        QuantumStateRegistry.set_species(self.molecule_id, self.species)

    def get_quantum_numbers(self, state: str = 'upper') -> dict:
        """Return a dict of named quantum-number arrays for all lines.

        Parsing results are cached per *state* and invalidated together
        with all other caches when line data changes.

        Parameters
        ----------
        state : ``'upper'`` or ``'lower'``
            Which level labels to parse.

        Returns
        -------
        dict[str, numpy.ndarray]
            Mapping of field name → 1-D array aligned with the line data.

        Raises
        ------
        ValueError
            If *state* is not ``'upper'`` or ``'lower'``.
        """
        if state not in ('upper', 'lower'):
            raise ValueError(f"state must be 'upper' or 'lower', got {state!r}")

        if state in self._quantum_cache:
            return self._quantum_cache[state]

        self._ensure_data_loaded()
        col = 'lev_up' if state == 'upper' else 'lev_low'
        if self._raw_lines_data is not None:
            labels = _decode_labels(self._raw_lines_data[col])
        else:
            labels = np.array([getattr(l, col) for l in self.lines], dtype='U64')

        result = self.quantum_schema.parse_bulk(labels)
        self._quantum_cache[state] = result
        return result

    def _get_column(self, column_name: str, cache_attr: str) -> np.ndarray:
        """Generic cached column accessor.

        All nine per-column getter methods (``get_wavelengths``,
        ``get_frequencies``, …) delegate here.  The logic is:

        1. Ensure lazy data is loaded.
        2. Return the cached array if present.
        3. Otherwise extract the column from the structured array
           (fast path) or fall back to iterating over ``MoleculeLine``
           objects, cache the result, and return it.

        Parameters
        ----------
        column_name : str
            Name of the field in the structured ``_LINE_DTYPE`` array
            (e.g. ``'lam'``, ``'freq'``, ``'a_stein'``).
        cache_attr : str
            Name of the instance attribute used to cache the result
            (e.g. ``'_wavelengths_cache'``).
        """
        self._ensure_data_loaded()

        cached = getattr(self, cache_attr)
        if cached is not None:
            return cached

        active_data = self._get_active_raw_data()
        if active_data is not None and len(active_data) > 0:
            column = active_data[column_name]
            result = _decode_labels(column) if column.dtype.kind == 'S' else column.copy()
        else:
            self._ensure_lines_created()
            if not self.lines:
                result = np.array([])
            else:
                result = np.array([getattr(line, column_name) for line in self.lines])

        setattr(self, cache_attr, result)
        return result

    def get_ndarray(self) -> np.ndarray:
        """
        Convert the line data to a numpy ndarray.

        Returns
        -------
        np.ndarray
            Numpy array containing the line data.
        """
        self._ensure_data_loaded()
        self._ensure_lines_created()
        if not self.lines:
            return np.array([])
        return np.array([line.get_ndarray() for line in self.lines])
    
    def get_pandas_table(self, include_extras: bool = False) -> "pandas.DataFrame":
        """
        Get all lines as a pandas DataFrame.
        
        Parameters
        ----------
        include_extras : bool, optional
            When *True* and extra_fields are available, they are appended
            as additional columns.  Default is *False* for backward
            compatibility.

        Returns
        -------
        pd.DataFrame
            DataFrame containing all line data
        """
        pd = _get_pandas()
        if pd is None:
            raise ImportError("Pandas required to create table")
            
        self._ensure_data_loaded()
        
        # Create DataFrame directly from structured numpy array if available
        active_data = self._get_active_raw_data()
        if active_data is not None and len(active_data) > 0:
            df = pd.DataFrame(_with_str_labels(active_data))

            if include_extras and self._extra_fields:
                n_active = len(active_data)
                for col, values in self._extra_fields.items():
                    if len(values) == n_active:
                        df[col] = values
                    elif self._wavelength_range is None and len(values) == len(self._raw_lines_data):
                        df[col] = values

            return df
        
        self._ensure_lines_created()
        if not self.lines:
            return pd.DataFrame()
        
        # Combine all individual line DataFrames efficiently
        line_dfs = [line.get_pandas_table() for line in self.lines]
        return pd.concat(line_dfs, ignore_index=True)
    
    def get_partition_table(self):
        """
        Get partition function as a pandas DataFrame.
        
        Returns
        -------
        pd.DataFrame
            DataFrame containing partition function data
        """
        pd = _get_pandas()
        if pd is None:
            raise ImportError("Pandas required to create table")
            
        self._ensure_data_loaded()
        if self.partition_function is None:
            return pd.DataFrame()
        
        return pd.DataFrame({
            'temp': self.partition_function.t,
            'q': self.partition_function.q
        })
    
    @property
    def partition(self):
        """Access to partition function"""
        self._ensure_data_loaded()
        return self.partition_function

    def set_partition_function(self, t, q) -> None:
        """Replace the partition function with the table ``(t, q)``.

        The table is sorted by temperature.  The line data is loaded first so
        a later lazy load cannot overwrite the new partition function.

        Raises
        ------
        ValueError
            If *t* and *q* are empty, differ in length or are not finite.
        """
        t = np.asarray(t, dtype=np.float64).ravel()
        q = np.asarray(q, dtype=np.float64).ravel()
        if t.size == 0 or t.shape != q.shape:
            raise ValueError("Partition function needs matching, non-empty T and Q arrays.")
        if not (np.all(np.isfinite(t)) and np.all(np.isfinite(q))):
            raise ValueError("Partition function contains non-finite values.")
        order = np.argsort(t, kind="stable")
        self._ensure_data_loaded()
        self.partition_function = self._partition_type(t[order], q[order])

    def copy(self) -> "MoleculeLineList":
        """Return a new line list sharing this one's (read-only) line data.

        The copy keeps the wavelength range, partition function, molar mass,
        format and extra fields, so replacing the copy's partition function
        leaves this list untouched.
        """
        self._ensure_data_loaded()
        new = MoleculeLineList(molecule_id=self.molecule_id,
                               wavelength_range=self._wavelength_range,
                               format=self._source_format,
                               extra_fields=dict(self._extra_fields))
        new._filename = self._filename
        new._raw_lines_data = self._raw_lines_data
        new._lam_order = self._lam_order
        new.partition_function = self.partition_function
        new._molar_mass = self._molar_mass
        new._copy_species_info(self)
        new.lines = None  # Created on demand
        new._data_loaded = True
        return new
    
    def __len__(self) -> int:
        """Return the number of lines in the list."""
        return self.num_lines
    
    @property
    def num_lines(self):
        """Number of lines in the list (respects wavelength_range filter)."""
        self._ensure_data_loaded()
        # Use structured array if available for faster count
        active_data = self._get_active_raw_data()
        if active_data is not None:
            return len(active_data)
        elif self.lines is not None:
            return len(self.lines)
        return 0
    
    # Compatibility properties for legacy code expecting MolData format
    @property 
    def lines_as_namedtuple(self):
        """Get all line data as a single namedtuple structure for compatibility"""
        self._ensure_data_loaded()
        
        # Use cache if valid
        if self._lines_cache_valid and self._lines_cache is not None:
            return self._lines_cache
        
        # Use structured array for fast column access (O(1) slicing)
        active_data = self._get_active_raw_data()
        if active_data is not None and len(active_data) > 0:
            # Direct column access from structured array - no list comprehension needed
            self._lines_cache = self._lines_type(
                active_data['nr'],
                _decode_labels(active_data['lev_up']),
                _decode_labels(active_data['lev_low']),
                active_data['lam'],
                active_data['freq'],
                active_data['a_stein'],
                active_data['e_up'],
                active_data['e_low'],
                active_data['g_up'],
                active_data['g_low']
            )
        else:
            # Fallback to using MoleculeLine objects
            self._ensure_lines_created()
            if not self.lines:
                self._lines_cache = self._lines_type(
                    np.array([], dtype=np.int32),
                    np.array([], dtype='U64'),
                    np.array([], dtype='U64'),
                    np.array([], dtype=np.float64),
                    np.array([], dtype=np.float64),
                    np.array([], dtype=np.float64),
                    np.array([], dtype=np.float64),
                    np.array([], dtype=np.float64),
                    np.array([], dtype=np.int32),
                    np.array([], dtype=np.int32),
                )
            else:
                line_data = list(zip(*[(line.nr, line.lev_up, line.lev_low, line.lam, line.freq,
                                       line.a_stein, line.e_up, line.e_low, line.g_up, line.g_low) 
                                      for line in self.lines]))
                
                self._lines_cache = self._lines_type(*[np.array(data) for data in line_data])
        
        self._lines_cache_valid = True
        return self._lines_cache
    
    @property
    def name(self):
        """Molecule name for compatibility"""
        return self.molecule_id
    
    def get_wavelengths(self):
        """
        Get wavelengths of all lines as a numpy array.
        
        Returns
        -------
        np.ndarray
            Array of wavelengths in microns
        """
        return self._get_column('lam', '_wavelengths_cache')
    
    def get_frequencies(self):
        """
        Get frequencies of all lines as a numpy array.
        
        Returns
        -------
        np.ndarray
            Array of frequencies in Hz
        """
        return self._get_column('freq', '_frequencies_cache')
    
    def get_einstein_coefficients(self):
        """
        Get all Einstein A coefficients from the lines.
        
        Returns
        -------
        np.ndarray
            Array of Einstein A coefficients
        """
        return self._get_column('a_stein', '_a_stein_cache')
    
    def get_upper_energies(self):
        """
        Get all upper level energies from the lines.
        
        Returns
        -------
        np.ndarray
            Array of upper level energies in K
        """
        return self._get_column('e_up', '_e_up_cache')
    
    def get_lower_energies(self):
        """
        Get all lower level energies from the lines.
        
        Returns
        -------
        np.ndarray
            Array of lower level energies in K
        """
        return self._get_column('e_low', '_e_low_cache')
    
    def get_upper_weights(self):
        """
        Get all upper level statistical weights from the lines.
        
        Returns
        -------
        np.ndarray
            Array of upper level statistical weights
        """
        return self._get_column('g_up', '_g_up_cache')
    
    def get_lower_weights(self):
        """
        Get all lower level statistical weights from the lines.
        
        Returns
        -------
        np.ndarray
            Array of lower level statistical weights
        """
        return self._get_column('g_low', '_g_low_cache')
    
    def get_lines_in_range(self, lam_min: float, lam_max: float):
        """
        Get lines within a wavelength range as MoleculeLine objects.
        
        Parameters
        ----------
        lam_min : float
            Minimum wavelength in microns
        lam_max : float
            Maximum wavelength in microns
            
        Returns
        -------
        list
            List of MoleculeLine objects within the range
        """
        self._ensure_data_loaded()
        
        active_data = self._get_active_raw_data()
        if active_data is not None and len(active_data) > 0:
            # The active rows are a contiguous slice of (or all of) the raw
            # data, so they keep its wavelength order.
            filtered_raw = _rows_in_wavelength_range(
                active_data, lam_min, lam_max, self._get_lam_order()
            )
            
            # Create MoleculeLine objects from filtered structured array
            if filtered_raw.dtype.names == _LINE_DTYPE.names:
                return _make_line_objects(self.molecule_id, filtered_raw)
            from iSLAT.Modules.DataTypes.MoleculeLine import MoleculeLine
            return [
                MoleculeLine(self.molecule_id, {
                    'nr': int(row['nr']),
                    'lev_up': _label_str(row['lev_up']),
                    'lev_low': _label_str(row['lev_low']),
                    'lam': float(row['lam']),
                    'freq': float(row['freq']),
                    'a_stein': float(row['a_stein']),
                    'e_up': float(row['e_up']),
                    'e_low': float(row['e_low']),
                    'g_up': int(row['g_up']),
                    'g_low': int(row['g_low'])
                })
                for row in filtered_raw
            ]
        else:
            # Fallback to using existing lines
            self._ensure_lines_created()
            lines_in_range = []
            for line in self.lines:
                if lam_min <= line.lam <= lam_max:
                    lines_in_range.append(line)
            return lines_in_range
    
    def get_ndarray_of_attribute(self, attribute_name):
        """
        Get a numpy array of a specific attribute for all lines.
        
        Parameters
        ----------
        attribute_name : str
            Name of the attribute to extract from each line
            
        Returns
        -------
        np.ndarray
            Array of attribute values
        """
        self._ensure_data_loaded()
        
        # Use structured array column access if the attribute is a field
        active_data = self._get_active_raw_data()
        if active_data is not None and len(active_data) > 0:
            if attribute_name in active_data.dtype.names:
                column = active_data[attribute_name]
                return _decode_labels(column) if column.dtype.kind == 'S' else column.copy()
        
        # Fallback to line objects
        self._ensure_lines_created()
        return np.array([getattr(line, attribute_name) for line in self.lines])

    @property
    def fname(self):
        """File name for compatibility with old MolData interface"""
        return getattr(self, '_filename', None)
    
    @fname.setter
    def fname(self, value):
        """Set file name"""
        self._filename = value

    def enable_parallel_line_loading(self, use_parallel=True):
        """
        Enable or disable parallel line loading for very large molecules.
        This can significantly speed up loading of molecules with >100k lines.
        """
        self._use_parallel_loading = use_parallel
        
    def _load_from_file_parallel(self, filename: str, chunk_size: int = 50000):
        """
        Load molecular data from a .par file using parallel processing for large files.
        
        Parameters
        ----------
        filename : str
            Path to the .par file
        chunk_size : int
            Number of lines to process per chunk
        """
        import multiprocessing as mp

        import numpy as np

        from iSLAT.Modules.FileHandling.molecular_data_reader import read_molecular_data
        
        # First, read the file to determine size
        with open(filename, "r") as f:
            data_raw = f.readlines()
        
        # Count clean lines to estimate size
        data_clean = [line for line in data_raw if line.strip() and not line.strip().startswith("#")]
        
        if len(data_clean) < 3:
            return self._load_from_file(filename)  # Fallback to regular loading
            
        n_partition = int(data_clean[0])
        num_lines = len(data_clean) - n_partition - 2  # Subtract partition function and headers
        
        # Use parallel loading only for large files
        if num_lines < 100000 or not hasattr(self, '_use_parallel_loading') or not self._use_parallel_loading:
            return self._load_from_file(filename)  # Use regular loading
            
        print(f"Using parallel loading for {num_lines} lines...")
        
        # Use regular loading for now - parallel loading can be complex with file I/O
        # This is a placeholder for future implementation
        return self._load_from_file(filename)
    
    def _get_pandas_dataframe(self):
        """Get or create cached pandas DataFrame from structured array."""
        # Fast path: return cached DataFrame if available
        if self._pandas_df_cache is not None:
            return self._pandas_df_cache
        
        # Check if we have raw data to convert
        active_data = self._get_active_raw_data()
        if active_data is None or len(active_data) == 0:
            return None
        
        pd = _get_pandas()
        if pd is None:
            return None
        
        # Create DataFrame directly from structured numpy array - very efficient
        self._pandas_df_cache = pd.DataFrame(_with_str_labels(active_data))
        
        return self._pandas_df_cache
    
    @property
    def molar_mass(self):
        """Get the molar mass of the molecule."""
        self._ensure_data_loaded()
        return self._molar_mass
    
    def get_upper_levels(self) -> np.ndarray:
        """
        Get all upper level quantum state labels from the lines.
        
        Returns
        -------
        np.ndarray
            Array of upper level quantum state labels
        """
        return self._get_column('lev_up', '_lev_up_cache')
    
    def get_lower_levels(self) -> np.ndarray:
        """
        Get all lower level quantum state labels from the lines.
        
        Returns
        -------
        np.ndarray
            Array of lower level quantum state labels
        """
        return self._get_column('lev_low', '_lev_low_cache')

    # ================================
    # .par File Writing
    # ================================

    def _write_line_data(self, fh, lines_df: Optional["pandas.DataFrame"] = None):
        """Write line data to an open file handle in .par format.

        Writes directly from the internal structured array or from an
        externally supplied DataFrame (e.g. a filtered subset).

        Parameters
        ----------
        fh : file handle
            Writable file handle.
        lines_df : pandas.DataFrame, optional
            A DataFrame with the same columns as ``get_pandas_table()``.
            When provided, these rows are written instead of the full
            internal line list.

        Returns
        -------
        fh : file handle
            The same handle, for chaining.
        """
        if lines_df is not None:
            raw = lines_df.to_records(index=False)
        else:
            self._ensure_data_loaded()
            raw = self._raw_lines_data

        numlines = len(raw) if raw is not None else 0

        fh.write("Number of lines\n")
        fh.write(str(numlines) + '\n')

        fh.write("#    Nr                        Lev_up                       Lev_low   Lambda    Frequency")
        fh.write("       Einstein-A     E_up           E_low        g_up   g_low\n")
        fh.write("#                                                                    [micron]  [GHz]    ")
        fh.write("       [s**-1]        [K]            [K]        \n")

        if raw is not None:
            for row in raw:
                # freq is stored in Hz internally; .par format expects GHz
                freq_ghz = float(row['freq']) / 1e9
                fh.write(
                    "{:6d}{:>30s}{:>30s}{:11.5f}{:15.8f}{:13.4e}{:15.5f}{:15.5f}{:7.1f}{:7.1f}\n".format(
                        int(row['nr']),
                        _label_str(row['lev_up']),
                        _label_str(row['lev_low']),
                        float(row['lam']),
                        freq_ghz,
                        float(row['a_stein']),
                        float(row['e_up']),
                        float(row['e_low']),
                        float(row['g_up']),
                        float(row['g_low']),
                    )
                )

        return fh

    def write_par_file(
        self,
        file_path: str | Path,
        header: Optional["pandas.DataFrame"] = None,
        lines_df: Optional["pandas.DataFrame"] = None,
        partition_df: Optional["pandas.DataFrame"] = None
    ) -> None:
        """Write the line list to a .par file.

        Reuses the existing ``write_partition_function`` writer for the
        partition-function block and writes line data directly from the
        internal structured array (or from *lines_df* when supplied).

        Parameters
        ----------
        file_path : str or Path
            Output path for the .par file.
        header : pandas.DataFrame, optional
            Single-row DataFrame that can override default header fields.
            Recognised columns (all optional): ``'mol'``, ``'M'``,
            ``'isotopologue'``, ``'G'``, ``'molar_mass'``, ``'source'``,
            ``'date'``.  Missing or ``None`` values fall back to defaults
            derived from the line list's own metadata.
        lines_df : pandas.DataFrame, optional
            A filtered DataFrame (same columns as ``get_pandas_table()``).
            When provided, only these rows are written.
        partition_df : pandas.DataFrame, optional
            A DataFrame with columns ``'temp'`` and ``'q'`` for the partition function.
             When provided, this is written instead of the line list's own partition function data.
        """
        import datetime
        from pathlib import Path as _Path

        from iSLAT.Modules.FileHandling.partition_function_writer import write_partition_function

        self._ensure_data_loaded()
        file_path = _Path(file_path)
        os.makedirs(file_path.parent, exist_ok=True)

        # Build header overrides dict
        overrides: dict = {}
        if header is not None and not header.empty:
            overrides = {
                col: header[col].iloc[0]
                for col in header.columns
                if header[col].iloc[0] is not None
            }

        from .HITRANQuantumSchemas import HITRAN_MOLECULE_NUMBERS
        species = self.species
        species_number = {name: n for n, name in HITRAN_MOLECULE_NUMBERS.items()}.get(species)
        h_mol = overrides.get('mol', species or self.molecule_id or '')
        h_M = overrides.get('M', self._hitran_id if self._hitran_id is not None else (species_number or ''))
        h_iso = overrides.get('isotopologue', self._hitran_iso if self._hitran_iso is not None else '')
        h_G = overrides.get('G', '')
        h_mass = overrides.get('molar_mass', self._molar_mass or '')
        h_source = overrides.get('source', 'Written from MoleculeLineList')
        h_date = overrides.get('date', str(datetime.date.today()))

        with open(file_path, 'w') as fh:
            fh.write(f"# HITRAN {h_mol}; id:{h_M}; iso:{h_iso};gid:{h_G}\n")
            fh.write(f"# Molar Mass: {h_mass}\n")
            fh.write(f"# {h_source}\n")
            fh.write(f"# {h_date}\n")

            partition_function = partition_df if partition_df is not None else self.partition_function

            # Partition function — normalise column names to temp/q
            if partition_function is not None:
                pd = _get_pandas()
                if pd is not None:
                    if type(partition_function) is not pd.DataFrame:
                        qdata = pd.DataFrame({
                            'temp': partition_function.t,
                            'q': partition_function.q,
                        })
                    else:
                        qdata = partition_function
                    fh = write_partition_function(fh, qdata)

            fh = self._write_line_data(fh, lines_df=lines_df)