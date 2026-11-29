
"""
Molecular Data Reader Module

This module provides functionality to read molecular data from .par files,
replacing the functionality previously in the MolData class.

The .par file format:
- First line: number of partition function values
- Next N lines: partition function (temperature vs Q(temperature))
- Next line: number of lines
- Following lines: molecular line data in fixed format

- 01/06/2020: SB, initial version (as MolData)
- 07/12/2025: Johnny McCaskill, Refactored into separate module for better organization
"""

import os
import time  # Add timing for performance debugging
from collections import namedtuple

import numpy as np

from iSLAT.Modules.Debug.DebugConfig import debug_config

#from iSLAT.Modules.FileHandling.iSLATFileHandling import data_files_path, hitran_data_folder_name
from iSLAT.Modules.FileHandling import data_files_path

try:
    import pandas as pd
except ImportError:
    pd = None

__all__ = ["read_molecular_data", "read_par_lines_in_range", "read_par_header",
           "parse_par_header", "MolecularDataReader"]

_HEADER_SOURCE_WORDS = {"HITRAN", "HITEMP"}


def parse_par_header(comment_lines):
    """Species information in a .par file's ``#`` header lines.

    The first line reads like ``# HITRAN 2024 H2O; id:1; iso:1;gid:1``.  Returns
    ``{"hitran_id", "hitran_iso", "names"}``: the HITRAN molecule and
    isotopologue numbers (``None`` when blank or not numeric) and the words
    naming the molecule (source words and years left out), in order.
    """
    import re

    info = {"hitran_id": None, "hitran_iso": None, "names": []}
    first = next((line for line in comment_lines if line.strip().lstrip("#").strip()), "")
    text = first.strip().lstrip("#").strip()
    if not re.search(r"\b(?:id|iso|gid):", text):
        return info
    for key, field in (("hitran_id", "id"), ("hitran_iso", "iso")):
        match = re.search(rf"\b{field}:\s*(\d+)", text)
        if match:
            info[key] = int(match.group(1))
    words = text.split(";", 1)[0].split()
    info["names"] = [w for w in words if w.upper() not in _HEADER_SOURCE_WORDS and not w.isdigit() and w != "+"]
    return info


def read_par_header(filename):
    """:func:`parse_par_header` of the ``#`` lines at the top of the .par file *filename*."""
    comments = []
    with open(filename, errors="ignore") as fh:
        for line in fh:
            if not line.strip():
                continue
            if not line.lstrip().startswith("#"):
                break
            comments.append(line)
    return parse_par_header(comments)

def read_par_lines_in_range(filename, lam_min, lam_max):
    """Read the lines of a .par file whose wavelength is in ``[lam_min, lam_max]``.

    See :meth:`MolecularDataReader.read_lines_in_range`; returns
    ``(comment_lines, lines_data)``.
    """
    return MolecularDataReader().read_lines_in_range(filename, lam_min, lam_max)

def read_molecular_data(molecule_name, filename, as_array=False):
    """
    Read molecular data from a .par file and return partition function and lines data.
    
    Parameters
    ----------
    molecule_name : str
        Name of the molecule (e.g., "CO")
    filename : str
        Path to the .par file
    as_array : bool, optional
        Return the lines as a structured array (the ``MoleculeLineList``
        line dtype) instead of a list of dicts, which is much faster and
        lighter for large files.
        
    Returns
    -------
    tuple
        (partition_function, lines_data, other_fields) where:
        - partition_function: namedtuple with temperature and Q values
        - lines_data: list of dictionaries containing line data (or an array, see *as_array*)
    """
    reader = MolecularDataReader()
    return reader.read_par_file(filename, as_array=as_array)

class MolecularDataReader:
    """
    A utility class for reading molecular data files.
    
    This class provides methods for reading various molecular data formats.
    Currently supports .par files in the format used by the original Fortran 90 code.
    """
    
    __slots__ = ('_partition_type', '_lines_type', '_other_fields', 'debug')
    
    def __init__(self, debug=False):
        # Define namedtuple types for data structure
        self._other_fields = namedtuple('other_fields', ['Molar_Mass'])
        from iSLAT.Modules.DataTypes.MoleculeLineList import Partition
        self._partition_type = Partition
        self._lines_type = namedtuple('lines', ['nr', 'lev_up', 'lev_low', 'lam', 'freq', 'a_stein',
                                               'e_up', 'e_low', 'g_up', 'g_low'])
        self.debug = debug

    def read_par_file(self, filename, file_path=data_files_path, as_array=False):
        """
        Read molecular data from a .par file using the fastest possible method.

        With *as_array* the lines may come back as a structured array (see
        :func:`read_molecular_data`); the slow fallback still returns dicts.
        """
        #full_file_path = Path(file_path) / filename
        full_file_path = os.path.join(file_path, filename)
        full_file_path = os.path.abspath(full_file_path)
        #full_file_path = filename
        debug_config.info('molecule_dict', f"Loading lines from filepath: {full_file_path}")

        # Try fast method first
        try:
            return self._read_par_file(full_file_path, as_array=as_array)
        except Exception as e:
            if self.debug:
                print(f"Debug: Fast method failed: {e}, falling back to standard method")
            return self._read_par_file_standard(full_file_path)

    @staticmethod
    def _split_par_text(filename):
        """Return ``(comment_lines, clean_lines)`` of the .par file *filename*.

        *comment_lines* are the lines starting with ``#``; *clean_lines* are
        the other non-empty lines (partition function and line records).
        """
        # Read entire file at once using binary mode for speed
        with open(filename, 'rb') as f:
            file_bytes = f.read()

        # Decode and normalize line endings
        file_str = file_bytes.decode('utf-8', errors='ignore')
        all_lines = file_str.replace('\r\n', '\n').replace('\r', '\n').split('\n')

        comment_lines = []
        clean_lines = []
        for line in all_lines:
            stripped = line.strip()
            if stripped.startswith('#'):
                comment_lines.append(line)
            elif stripped:
                clean_lines.append(line)
        return comment_lines, clean_lines

    @staticmethod
    def _locate_line_records(clean_lines, n_partition):
        """Return the line records that follow the partition function block.

        The record count is the first integer line within a few lines after
        the *n_partition* partition entries (a ``Number of lines`` label may
        come before it).  Returns ``None`` when no count is found.
        """
        lines_start_search = n_partition + 1
        for i in range(lines_start_search, min(lines_start_search + 5, len(clean_lines))):
            try:
                num_lines = int(clean_lines[i].strip())
            except ValueError:
                continue
            return clean_lines[i + 1:i + 1 + num_lines]
        return None

    @staticmethod
    def _record_wavelengths(records):
        """Wavelength (characters 66-77, in microns) of each line record.

        Records whose wavelength cannot be read give NaN, so they never fall
        inside a wavelength range.
        """
        try:
            return np.array([float(record[66:77]) for record in records], dtype=np.float64)
        except ValueError:
            wavelengths = np.full(len(records), np.nan)
            for i, record in enumerate(records):
                try:
                    wavelengths[i] = float(record[66:77])
                except ValueError:
                    pass
            return wavelengths

    def read_lines_in_range(self, filename, lam_min, lam_max, file_path=data_files_path):
        """Read only the lines of a .par file with ``lam_min <= lam <= lam_max``.

        Only the wavelength column of every record is parsed; the full fields
        are parsed for the matching lines alone, so this is much faster than
        :meth:`read_par_file` when the range holds a small part of the file.
        The partition function is not read.

        Parameters
        ----------
        filename : str
            Path to the .par file (relative to *file_path* unless absolute).
        lam_min, lam_max : float
            Wavelength range in microns (inclusive).
        file_path : str or Path, optional
            Folder a relative *filename* is taken from.

        Returns
        -------
        tuple
            ``(comment_lines, lines_data)``: the file's ``#`` header lines and
            a list of line dictionaries (same keys as :meth:`read_par_file`),
            in file order.
        """
        full_file_path = os.path.abspath(os.path.join(file_path, filename))
        comment_lines, clean_lines = self._split_par_text(full_file_path)
        if len(clean_lines) < 3:
            return comment_lines, []

        records = self._locate_line_records(clean_lines, int(clean_lines[0].strip()))
        if not records:
            return comment_lines, []

        wavelengths = self._record_wavelengths(records)
        keep = np.flatnonzero((wavelengths >= lam_min) & (wavelengths <= lam_max))
        return comment_lines, self._parse_lines_fast_direct([records[i] for i in keep])

    def _read_par_file(self, filename, as_array=False):
        """Fast .par file reader using direct numpy operations."""
        comment_lines, clean_lines = self._split_par_text(filename)

        other_fields_list = []

        # get any fields in the comments that were specfied in self._other_fields
        for field in self._other_fields._fields:
            search_field = field.replace('_', ' ')
            #print(f"Looking for field: {field}")
            for comment in comment_lines:
                #print("Comment line:", comment)
                if search_field in comment:
                    #print("Found field in comment:", comment)
                    try:
                        value = float(comment.split(':')[1].strip())
                        other_fields_list.append((field, value))
                    except (IndexError, ValueError):
                        continue

        if len(clean_lines) < 3:
            return None, None
        
        # Parse partition function
        n_partition = int(clean_lines[0].strip())
        partition_lines = clean_lines[1:n_partition + 1]
        
        # Create partition function using vectorized operations
        partition_data = []
        for line in partition_lines:
            parts = line.split()
            if len(parts) >= 2:
                partition_data.append([float(parts[0]), float(parts[1])])
        
        partition_array = np.array(partition_data)
        partition_function = self._partition_type(partition_array[:, 0], partition_array[:, 1])
        
        # Find molecular lines section
        molecular_lines = self._locate_line_records(clean_lines, n_partition)
        if molecular_lines is None:
            return partition_function, []

        if as_array:
            lines_data = self._parse_line_records(molecular_lines)
        else:
            lines_data = self._parse_lines_fast_direct(molecular_lines)
        
        return partition_function, lines_data, other_fields_list

    #: (field, start, end) character columns of a .par line record.
    _RECORD_COLUMNS = (("nr", 0, 6), ("lev_up", 6, 36), ("lev_low", 36, 66), ("lam", 66, 77),
                       ("freq", 77, 92), ("a_stein", 92, 105), ("e_up", 105, 120),
                       ("e_low", 120, 135), ("g_up", 135, 142), ("g_low", 142, 149))
    _RECORD_WIDTH = 149

    def _parse_line_records(self, molecular_lines):
        """Line records as a ``MoleculeLineList`` structured array, parsed column by column.

        Gives the same result as :meth:`_parse_lines_fast_direct`, without a
        dict per line.  A record that is not plain ASCII, or a value that does
        not parse, sends the whole list through that per-line parser instead,
        which skips the bad records.
        """
        from iSLAT.Modules.DataTypes.MoleculeLineList import _LINE_DTYPE, _build_line_array

        width = self._RECORD_WIDTH
        records = [r[:width] for r in molecular_lines if len(r) >= width]
        try:
            block = np.array(records, dtype=f"S{width}")
            chars = block.view(np.uint8).reshape(len(records), width)
            out = np.empty(len(records), dtype=_LINE_DTYPE)
            for name, start, end in self._RECORD_COLUMNS:
                column = np.ascontiguousarray(chars[:, start:end]).view(f"S{end - start}").ravel()
                if name in ("lev_up", "lev_low"):
                    out[name] = np.char.strip(column)
                elif name == "nr":
                    out[name] = column.astype(np.int64)
                else:
                    values = column.astype(np.float64)
                    out[name] = values * 1e9 if name == "freq" else values  # GHz to Hz
            return out
        except (ValueError, UnicodeEncodeError):
            return _build_line_array(self._parse_lines_fast_direct(molecular_lines))

    def _parse_lines_fast_direct(self, molecular_lines):
        """Parse lines using direct numpy array operations - fastest possible."""
        num_lines = len(molecular_lines)
        
        # Pre-allocate arrays for maximum speed
        lines_data = []
        
        # Parse in optimized chunks to maintain cache efficiency
        chunk_size = 5000
        for start_idx in range(0, num_lines, chunk_size):
            end_idx = min(start_idx + chunk_size, num_lines)
            chunk_data = []
            
            for i in range(start_idx, end_idx):
                line = molecular_lines[i]
                if len(line) >= 149:
                    try:
                        line_dict = {
                            'nr': int(line[0:6]),
                            'lev_up': line[6:36].strip(),
                            'lev_low': line[36:66].strip(),
                            'lam': float(line[66:77]),
                            'freq': float(line[77:92]) * 1e9,  # GHz to Hz
                            'a_stein': float(line[92:105]),
                            'e_up': float(line[105:120]),
                            'e_low': float(line[120:135]),
                            'g_up': float(line[135:142]),
                            'g_low': float(line[142:149])
                        }
                        chunk_data.append(line_dict)
                    except (ValueError, IndexError):
                        continue
            
            lines_data.extend(chunk_data)
        
        return lines_data
    
    def _read_par_file_standard(self, filename):
        """Standard .par file reader (fallback method)."""
        start_time = time.time()
        
        with open(filename) as f:
            data_raw = f.readlines()
        
        file_read_time = time.time()
        if self.debug:
            print(f"Debug: File read took {file_read_time - start_time:.3f}s")

        # Remove comments and empty lines - optimized filtering
        data_clean = [line for line in data_raw if line.strip() and not line.strip().startswith("#")]
        
        clean_time = time.time()
        if self.debug:
            print(f"Debug: Cleaning took {clean_time - file_read_time:.3f}s")
            print(f"Debug: Total raw lines: {len(data_raw)}")
            print(f"Debug: Clean data lines: {len(data_clean)}")

        # Split file into partition function and line section
        n_partition = int(data_clean[0])
        
        if self.debug:
            print(f"Debug: Number of partition function entries: {n_partition}")
            
        data_q = data_clean[1:n_partition + 1]
        data_lines = data_clean[n_partition + 1:]

        # Read partition function and lines
        partition_time_start = time.time()
        partition_function = self._read_partition_function(data_q)
        partition_time_end = time.time()
        
        if self.debug:
            print(f"Debug: Partition function read took {partition_time_end - partition_time_start:.3f}s")
        
        lines_time_start = time.time()
        lines_data = self._read_lines_data(data_lines)
        lines_time_end = time.time()
        
        total_time = time.time() - start_time
        
        if self.debug:
            print(f"Debug: Lines data read took {lines_time_end - lines_time_start:.3f}s")
            print(f"Debug: Total file processing took {total_time:.3f}s")
        
        return partition_function, lines_data

    def _read_partition_function(self, data_q):
        """
        Read partition function data from raw file lines.
        
        Parameters
        ----------
        data_q : list
            List of strings containing partition function data
            
        Returns
        -------
        namedtuple
            Partition function with temperature and Q values
        """
        N = np.genfromtxt(data_q, dtype="f8,f8")
        q_temperature, q = [N[field] for field in N.dtype.names]
        return self._partition_type(q_temperature, q)

    def _read_lines_data(self, data_lines):
        """
        Read molecular lines data from raw file lines using the fastest method available.
        
        Parameters
        ----------
        data_lines : list
            List of strings containing molecular lines data
            
        Returns
        -------
        list
            List of dictionaries containing line data
        """
        if len(data_lines) < 3:
            return []
            
        # Get number of lines from the second line (skip_header=2 accounts for this)
        try:
            num_lines = int(data_lines[1])
        except (ValueError, IndexError):
            num_lines = len(data_lines) - 2  # Fallback
            
        if self.debug:
            print(f"Debug: Processing {num_lines} line data entries")

        try:
            # Use fast numpy vectorized parsing
            molecular_lines = data_lines[2:2+num_lines]  # Skip header lines
            lines_data = self._parse_lines_fast(molecular_lines)
            if lines_data:
                if self.debug:
                    print(f"Debug: Ultra-fast parsing processed {len(lines_data)} lines")
                return lines_data
        except Exception as e:
            if self.debug:
                print(f"Debug: Ultra-fast parsing failed: {e}")
    
    def _read_lines_data_original(self, data_lines):
        """Original method for small files."""
        # Parse the structured data using numpy - skip_header=2 to skip the number of lines
        M = np.genfromtxt(data_lines, dtype="i4,S30,S30,f8,f8,f8,f8,f8,f8", skip_header=2,
                          delimiter=(6, 30, 30, 11, 15, 13, 15, 15, 7, 7))

        if self.debug:
            print(f"Debug: genfromtxt returned array with shape: {M.shape if hasattr(M, 'shape') else 'scalar'}")

        # Handle single line case
        if M.ndim == 0:
            M = np.array([M])

        # Extract all fields at once
        nr, lev_up, lev_low, lam, freq, a_stein, e_up, e_low, g_up, g_low = [M[field] for field in M.dtype.names]

        # Decode string fields efficiently using vectorized operations
        lev_up = np.char.decode(lev_up).astype('U30')
        lev_low = np.char.decode(lev_low).astype('U30')
        lev_up = np.char.strip(lev_up)
        lev_low = np.char.strip(lev_low)

        # Convert frequency from GHz to Hz using vectorized operation
        freq = freq * 1e9

        # Create list of dictionaries using zip for efficiency
        field_names = ['nr', 'lev_up', 'lev_low', 'lam', 'freq', 'a_stein', 'e_up', 'e_low', 'g_up', 'g_low']
        field_arrays = [nr, lev_up, lev_low, lam, freq, a_stein, e_up, e_low, g_up, g_low]
        
        lines_data = [dict(zip(field_names, values)) for values in zip(*field_arrays)]
        
        if self.debug:
            print(f"Debug: Created {len(lines_data)} line data dictionaries")
            
        return lines_data
            
    def _read_lines_with_numpy_optimized(self, data_string):
        """Optimized numpy parsing for when pandas is not available."""        
        try:
            # Use numpy's fromstring for faster parsing
            lines = data_string.strip().split('\n')
            num_lines = len(lines)
            
            # Pre-allocate arrays for better performance
            nr = np.zeros(num_lines, dtype=np.int32)
            lev_up = np.empty(num_lines, dtype='U30')
            lev_low = np.empty(num_lines, dtype='U30') 
            lam = np.zeros(num_lines, dtype=np.float64)
            freq = np.zeros(num_lines, dtype=np.float64)
            a_stein = np.zeros(num_lines, dtype=np.float64)
            e_up = np.zeros(num_lines, dtype=np.float64)
            e_low = np.zeros(num_lines, dtype=np.float64)
            g_up = np.zeros(num_lines, dtype=np.float64)
            g_low = np.zeros(num_lines, dtype=np.float64)
            
            # Parse lines in batches for better cache performance
            batch_size = min(1000, num_lines)
            for i in range(0, num_lines, batch_size):
                end_idx = min(i + batch_size, num_lines)
                batch_lines = lines[i:end_idx]
                
                for j, line in enumerate(batch_lines):
                    idx = i + j
                    if len(line) >= 149:  # Ensure line is long enough
                        nr[idx] = int(line[0:6].strip())
                        lev_up[idx] = line[6:36].strip()
                        lev_low[idx] = line[36:66].strip()
                        lam[idx] = float(line[66:77].strip())
                        freq[idx] = float(line[77:92].strip()) * 1e9  # Convert GHz to Hz
                        a_stein[idx] = float(line[92:105].strip())
                        e_up[idx] = float(line[105:120].strip())
                        e_low[idx] = float(line[120:135].strip())
                        g_up[idx] = float(line[135:142].strip())
                        g_low[idx] = float(line[142:149].strip())
            
            # Create list of dictionaries efficiently
            field_names = ['nr', 'lev_up', 'lev_low', 'lam', 'freq', 'a_stein', 'e_up', 'e_low', 'g_up', 'g_low']
            field_arrays = [nr, lev_up, lev_low, lam, freq, a_stein, e_up, e_low, g_up, g_low]
            
            lines_data = [dict(zip(field_names, values)) for values in zip(*field_arrays)]
            
            if self.debug:
                print(f"Debug: Numpy optimized processed {len(lines_data)} lines")
                
            return lines_data
            
        except Exception as e:
            if self.debug:
                print(f"Debug: Optimized numpy parsing failed: {e}, using original method")
            # Fallback to original method
            return self._read_lines_data_original([str(num_lines)] + data_string.split('\n'))
        
        return lines_data

    def _read_lines_ultra_fast(self, filename):
        """
        Ultra-fast line reading using optimized C-level operations and memory mapping.
        """
        try:
            import mmap
            
            print(f"Using ultra-fast loading for {filename}")
            
            # Memory map the file for fastest I/O
            with open(filename, 'rb') as f:
                with mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
                    # Read entire file as bytes
                    file_data = mm.read().decode('utf-8', errors='ignore')
            
            # Split into lines in one operation
            lines = file_data.strip().split('\n')
            
            # Filter out comments and empty lines using list comprehension
            clean_lines = [line for line in lines if line.strip() and not line.strip().startswith('#')]
            
            if len(clean_lines) < 3:
                return None, []
            
            # Parse partition function section
            n_partition = int(clean_lines[0])
            partition_lines = clean_lines[1:n_partition + 1]
            
            # Parse partition function using numpy
            partition_data = np.array([line.split() for line in partition_lines], dtype=float)
            partition_function = self._partition_type(partition_data[:, 0], partition_data[:, 1])
            
            # Parse molecular lines section
            lines_start = n_partition + 2  # Skip partition count and lines count
            num_lines = int(clean_lines[n_partition + 1])
            molecular_lines = clean_lines[lines_start:lines_start + num_lines]
            
            # Ultra-fast parsing using numpy structured arrays
            lines_data = self._parse_lines_fast(molecular_lines)
            
            return partition_function, lines_data
            
        except Exception as e:
            if self.debug:
                print(f"Debug: Ultra-fast parsing failed: {e}, falling back")
            return None, []
    
    def _parse_lines_fast(self, molecular_lines):
        """Parse molecular lines using the fastest possible method."""
        try:
            # Try pure numpy vectorized approach first (fastest)
            lines_data = self._parse_lines_vectorized(molecular_lines)
            if lines_data:
                return lines_data
            
            # Fallback to structured array approach
            # Pre-allocate numpy arrays for maximum speed
            num_lines = len(molecular_lines)
            
            # Create structured numpy array for batch processing
            dt = np.dtype([
                ('line', 'U150')  # Store entire line as string
            ])
            
            line_array = np.array([(line,) for line in molecular_lines], dtype=dt)
            
            # Use numpy's vectorized string operations for parsing
            lines_str = line_array['line']
            
            # Extract fields using vectorized operations (much faster than loops)
            nr = np.array([int(line[0:6].strip()) for line in lines_str], dtype=np.int32)
            lev_up = np.array([line[6:36].strip() for line in lines_str], dtype='U30')
            lev_low = np.array([line[36:66].strip() for line in lines_str], dtype='U30')
            lam = np.array([float(line[66:77].strip()) for line in lines_str], dtype=np.float32)
            freq = np.array([float(line[77:92].strip()) * 1e9 for line in lines_str], dtype=np.float64)  # Convert GHz to Hz
            a_stein = np.array([float(line[92:105].strip()) for line in lines_str], dtype=np.float32)
            e_up = np.array([float(line[105:120].strip()) for line in lines_str], dtype=np.float32)
            e_low = np.array([float(line[120:135].strip()) for line in lines_str], dtype=np.float32)
            g_up = np.array([float(line[135:142].strip()) for line in lines_str], dtype=np.float32)
            g_low = np.array([float(line[142:149].strip()) for line in lines_str], dtype=np.float32)
            
            # Create structured record array - fastest way to create list of dicts
            record_array = np.rec.fromarrays([nr, lev_up, lev_low, lam, freq, a_stein, e_up, e_low, g_up, g_low],
                                           names=['nr', 'lev_up', 'lev_low', 'lam', 'freq', 'a_stein', 'e_up', 'e_low', 'g_up', 'g_low'])
            
            # Convert to list of dictionaries efficiently
            lines_data = [dict(zip(record_array.dtype.names, row)) for row in record_array]
            
            return lines_data
            
        except Exception as e:
            if self.debug:
                print(f"Debug: Ultra-fast line parsing failed: {e}")
            # Fallback to simpler method
            return self._parse_lines_simple(molecular_lines)
            
    def _parse_lines_simple(self, molecular_lines):
        """Simple fallback parsing method."""
        lines_data = []
        for line in molecular_lines:
            try:
                if len(line) >= 149:
                    line_dict = {
                        'nr': int(line[0:6].strip()),
                        'lev_up': line[6:36].strip(),
                        'lev_low': line[36:66].strip(),
                        'lam': float(line[66:77].strip()),
                        'freq': float(line[77:92].strip()) * 1e9,
                        'a_stein': float(line[92:105].strip()),
                        'e_up': float(line[105:120].strip()),
                        'e_low': float(line[120:135].strip()),
                        'g_up': float(line[135:142].strip()),
                        'g_low': float(line[142:149].strip())
                    }
                    lines_data.append(line_dict)
            except (ValueError, IndexError):
                continue
        return lines_data

    def _parse_lines_vectorized(self, molecular_lines):
        """Ultra-optimized parsing using pure numpy vectorization."""
        try:            
            # Convert all lines to a single numpy array
            lines_array = np.array(molecular_lines, dtype='U150')
            
            # Use numpy's vectorized string slicing for all fields at once
            nr_str = np.char.strip(np.char.slice(lines_array, 0, 6))
            lev_up = np.char.strip(np.char.slice(lines_array, 6, 36))
            lev_low = np.char.strip(np.char.slice(lines_array, 36, 66))
            lam_str = np.char.strip(np.char.slice(lines_array, 66, 77))
            freq_str = np.char.strip(np.char.slice(lines_array, 77, 92))
            a_stein_str = np.char.strip(np.char.slice(lines_array, 92, 105))
            e_up_str = np.char.strip(np.char.slice(lines_array, 105, 120))
            e_low_str = np.char.strip(np.char.slice(lines_array, 120, 135))
            g_up_str = np.char.strip(np.char.slice(lines_array, 135, 142))
            g_low_str = np.char.strip(np.char.slice(lines_array, 142, 149))
            
            # Convert to numeric types using vectorized operations
            nr = nr_str.astype(np.int32)
            lam = lam_str.astype(np.float32)
            freq = freq_str.astype(np.float64) * 1e9  # Convert GHz to Hz
            a_stein = a_stein_str.astype(np.float32)
            e_up = e_up_str.astype(np.float32)
            e_low = e_low_str.astype(np.float32)
            g_up = g_up_str.astype(np.float32)
            g_low = g_low_str.astype(np.float32)
            
            # Create dictionary list efficiently using zip
            lines_data = [
                {
                    'nr': int(nr[i]),
                    'lev_up': str(lev_up[i]),
                    'lev_low': str(lev_low[i]),
                    'lam': float(lam[i]),
                    'freq': float(freq[i]),
                    'a_stein': float(a_stein[i]),
                    'e_up': float(e_up[i]),
                    'e_low': float(e_low[i]),
                    'g_up': float(g_up[i]),
                    'g_low': float(g_low[i])
                }
                for i in range(len(lines_array))
            ]
            
            return lines_data
            
        except Exception as e:
            if self.debug:
                print(f"Debug: Vectorized parsing failed: {e}")
            return None