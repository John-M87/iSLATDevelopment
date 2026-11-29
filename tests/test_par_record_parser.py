"""The column-by-column .par record parser matches the per-line parser."""

from pathlib import Path

import numpy as np
import pytest

from iSLAT.Modules.DataTypes.MoleculeLineList import _LINE_DTYPE, _build_line_array
from iSLAT.Modules.FileHandling.molecular_data_reader import MolecularDataReader, read_molecular_data

CO_PAR = Path(__file__).resolve().parents[1] / "iSLAT/DATAFILES/HITRANdata/data_HITEMP_2019_CO.par"


def _record(nr=1, up="v=1 J=2", low="v=0 J=1", lam=4.65, freq=64470.0, a=12.5,
            e_up=3100.0, e_low=3000.0, g_up=5.0, g_low=3.0):
    return f"{nr:6d}{up:>30s}{low:>30s}{lam:11.5f}{freq:15.8f}{a:13.4e}{e_up:15.5f}{e_low:15.5f}{g_up:7.1f}{g_low:7.1f}"


def _both(records):
    reader = MolecularDataReader()
    fast = reader._parse_line_records(records)
    slow = _build_line_array(reader._parse_lines_fast_direct(records))
    return fast, slow


def _assert_same(fast, slow):
    assert fast.dtype == _LINE_DTYPE == slow.dtype
    for name in _LINE_DTYPE.names:
        np.testing.assert_array_equal(fast[name], slow[name])


def test_plain_records():
    records = [_record(nr=i, lam=4.6 + i * 0.01, g_up=2.0 * i + 1) for i in range(1, 50)]
    _assert_same(*_both(records))


@pytest.mark.parametrize("bad", [
    _record()[:120],                                 # too short: skipped
    _record().replace("4.65000", "4.6x000"),          # unreadable number: skipped
    _record(up="v=1 J=2 é"),                         # non-ASCII label: kept
], ids=["short", "bad-number", "non-ascii"])
def test_unusual_records_parse_like_the_per_line_parser(bad):
    records = [_record(nr=1), bad, _record(nr=3, lam=4.7)]
    _assert_same(*_both(records))


def test_empty():
    fast, slow = _both([])
    assert len(fast) == len(slow) == 0


@pytest.mark.skipif(not CO_PAR.exists(), reason="CO .par file not available")
def test_real_file_matches_dict_reader():
    _, as_array, _ = read_molecular_data("CO", str(CO_PAR), as_array=True)
    _, as_dicts, _ = read_molecular_data("CO", str(CO_PAR))
    assert isinstance(as_array, np.ndarray) and isinstance(as_dicts, list)
    _assert_same(as_array, _build_line_array(as_dicts))


def test_build_line_array_passes_arrays_through():
    arr = np.zeros(3, dtype=_LINE_DTYPE)
    assert _build_line_array(arr) is arr
