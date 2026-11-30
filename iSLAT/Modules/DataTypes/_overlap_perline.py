"""Per-line overlap windows for the curve-of-growth integral.

Every line is integrated on its own quadrature window (centred on its own
rest frequency) with the opacity of all neighbours within
``NEIGHBOR_RADIUS_X`` Doppler parameters summed in at each node:

    fint_i    = tau_i * sum_q w_q exp(-x_q^2) * esc(tau_tot,q)
    tau_tot,q = sum_j tau_j exp(-(x_q - d_ij)^2),   esc(t) = (1 - exp(-t)) / t
    d_ij      = c (nu_j - nu_i) / nu_i / b,          b = dv / (2 sqrt(ln 2))

Neighbours are contiguous in frequency order, so the tables hold only a
[lo, hi) range per line (O(n_lines) memory); each job builds its own
padded neighbour block.

``perline_fint`` runs the steps below on every job.  The first two do not
depend on T or N, so they are kept in a shared byte-bounded cache
(``overlap_cache_info`` / ``set_overlap_cache_limit``) and reused while the
line list, dv and quadrature rule stay the same:

    plan_jobs -> neighbour_geometry -> gaussian_weights      (line list, dv)
              -> total_opacity -> escape_factor -> line_integrals   (T, N)
"""
from __future__ import annotations

import itertools
import os
import threading
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from typing import NamedTuple, Optional

import numpy as np

import iSLAT.Constants as c

from ._byte_lru import ByteLRU
from ._curve_of_growth import cog_isolated

__all__ = [
    "Geometry", "NodeRule", "OverlapPlan",
    "build_tables", "core_nodes", "node_rule", "plan_jobs", "neighbour_geometry",
    "gaussian_weights", "total_opacity", "escape_factor", "line_integrals",
    "isolated_integrals", "perline_fint",
    "overlap_cache_info", "clear_overlap_cache", "set_overlap_cache_limit",
]

NEIGHBOR_RADIUS_X = 7.0          # neighbour radius, in Doppler parameters b
CORE_TAU_MAX = 1.0e4             # max tau of a call up to which only the core nodes are used
CORE_EXP_MIN = 1.0e-11           # core nodes: exp(-x^2) above this (the 12 central nodes of the default 20-node rule)
CHUNK_ELEMS = 1_000_000          # rows * nodes * width per job (bounds the float32 temporaries)
PARALLEL_MIN_WORK = 1_000_000    # pair-node evaluations below which a call runs inline
WIDTH_STEPS = 4                  # padded neighbour widths per octave
OVERLAP_CACHE_DEFAULT_BYTES = 192 * 2 ** 20   # geometry + Gaussian weights kept between calls (fits a large list and its population-diagram helper)
_PENDING_MAX = 256               # request keys remembered for the build-on-second-request rule
_TWO_SQRT_LN2 = 2.0 * np.sqrt(np.log(2.0))

_POOL: Optional[ThreadPoolExecutor] = None
_POOL_LOCK = threading.Lock()

# Per-job geometry and Gaussian weights, keyed by the tables' token.  An entry
# is built on the second request for it, so one-off dv values (a slider drag,
# fits with a free dv) do not evict the entries in use.
_CACHE = ByteLRU(OVERLAP_CACHE_DEFAULT_BYTES)
_PENDING: OrderedDict = OrderedDict()
_PENDING_LOCK = threading.Lock()
_TOKENS = itertools.count()


def _n_threads() -> int:
    value = os.environ.get("ISLAT_INTENSITY_THREADS")
    if value:
        return max(1, int(value))
    return min(8, os.cpu_count() or 1)


def _pool() -> ThreadPoolExecutor:
    global _POOL
    with _POOL_LOCK:
        if _POOL is None:
            _POOL = ThreadPoolExecutor(_n_threads(), thread_name_prefix="islat-overlap")
        return _POOL


def _reset_pool_after_fork() -> None:
    """A forked child has none of its parent's threads: start over with no pool."""
    global _POOL, _POOL_LOCK, _PENDING_LOCK
    _POOL = None
    _POOL_LOCK = threading.Lock()
    _PENDING_LOCK = threading.Lock()
    _CACHE._lock = threading.Lock()


if hasattr(os, "register_at_fork"):     # POSIX only
    # Without this, a child forked after the parent used the pool (the
    # default start method of process pools on Linux before Python 3.14)
    # would queue its jobs on threads that do not exist, and never return.
    os.register_at_fork(after_in_child=_reset_pool_after_fork)


# ----------------------------------------------------------------------
# Cache control
# ----------------------------------------------------------------------
def overlap_cache_info() -> dict[str, int]:
    """Entries and bytes held by the overlap cache."""
    return {"entries": len(_CACHE), "bytes": _CACHE.nbytes,
            "max_bytes": _CACHE.max_bytes, "pending": len(_PENDING)}


def clear_overlap_cache() -> None:
    """Release the cached geometry and Gaussian weights (only frees memory)."""
    _CACHE.clear()
    with _PENDING_LOCK:
        _PENDING.clear()


def set_overlap_cache_limit(max_bytes: int) -> None:
    """Set the byte budget of the overlap cache (0 disables caching)."""
    _CACHE.resize(max_bytes)


def _second_request(key) -> bool:
    """True when *key* was requested before (and is not yet cached); records it otherwise."""
    with _PENDING_LOCK:
        if key in _PENDING:
            del _PENDING[key]
            return True
        _PENDING[key] = None
        while len(_PENDING) > _PENDING_MAX:
            _PENDING.popitem(last=False)
        return False


def _read_only(*arrays):
    for a in arrays:
        a.flags.writeable = False


# ----------------------------------------------------------------------
# Tables and quadrature nodes
# ----------------------------------------------------------------------
def _slot_widths(counts: np.ndarray, steps: int = WIDTH_STEPS) -> np.ndarray:
    """Round neighbour counts (>= 2) up to a ladder with ``steps`` widths per octave."""
    k = np.maximum(np.asarray(counts, dtype=np.int64), 2)
    _, exponent = np.frexp((k - 1).astype(np.float64))
    pow2 = np.left_shift(np.int64(1), exponent.astype(np.int64))
    stride = np.maximum(pow2 // (2 * steps), 1)
    return -(-k // stride) * stride


def build_tables(freq: np.ndarray, dv_max: float,
                 radius_x: float = NEIGHBOR_RADIUS_X) -> Optional[dict]:
    """Neighbour ranges of every line for intrinsic FWHM ``dv_max`` (km/s).

    Valid (merely over-complete) for any dv <= dv_max.  Returns ``None``
    when no line has a neighbour, so callers can keep their isolated-line
    fast path.
    """
    freq = np.asarray(freq, dtype=np.float64)
    if freq.size < 2:
        return None
    order = np.argsort(freq, kind="stable")
    fs = freq[order]
    vel = c.SPEED_OF_LIGHT_KMS * np.log(fs)       # window search only
    radius_kms = float(radius_x) * float(dv_max) / _TWO_SQRT_LN2
    lo = np.searchsorted(vel, vel - radius_kms, side="left")
    hi = np.searchsorted(vel, vel + radius_kms, side="right")
    counts = hi - lo                                # the line itself included
    blended = np.flatnonzero(counts > 1)
    if blended.size == 0:
        return None
    widths = _slot_widths(counts[blended])
    return {
        "dv_max": float(dv_max),
        "n_lines": int(freq.size),
        "order": order, "fs": fs, "lo": lo, "hi": hi,
        "isolated": order[counts == 1],
        "buckets": [(int(w), blended[widths == w]) for w in np.unique(widths)],
        "token": next(_TOKENS),                     # identifies these tables in the cache
    }


def core_nodes(x_quad: np.ndarray) -> slice:
    """The nodes of *x_quad* (sorted) where ``exp(-x^2) > CORE_EXP_MIN``, as a slice.

    Up to ``CORE_TAU_MAX`` the other nodes add at most
    ``CORE_TAU_MAX * CORE_EXP_MIN`` (1e-7) to an integral, so they are
    skipped.  For the default 20-node rule on [-6, 6] this is ``slice(4, 16)``.
    """
    xq = np.asarray(x_quad, dtype=np.float64)
    inside = np.flatnonzero(np.exp(-xq * xq) > CORE_EXP_MIN)
    if inside.size == 0:
        return slice(None)
    return slice(int(inside[0]), int(inside[-1]) + 1)


class NodeRule(NamedTuple):
    """Quadrature nodes used by one call."""
    nodes: slice            # into the full rule
    x: np.ndarray           # node positions (float64), in Doppler parameters b
    w: np.ndarray           # weights
    exp_x2: np.ndarray      # exp(-x^2)
    w_self: np.ndarray      # w * exp(-x^2)
    x32: np.ndarray         # x as float32 (the Gaussian weights are float32)


def node_rule(center_tau: np.ndarray, x_quad: np.ndarray, w_quad: np.ndarray) -> NodeRule:
    """The core nodes when every tau is <= ``CORE_TAU_MAX``, else all nodes (NaN takes all)."""
    nodes = core_nodes(x_quad) if np.max(center_tau) <= CORE_TAU_MAX else slice(None)
    xq = np.asarray(x_quad, dtype=np.float64)[nodes]
    wq = np.asarray(w_quad, dtype=np.float64)[nodes]
    exq = np.exp(-xq * xq)
    return NodeRule(nodes, xq, wq, exq, wq * exq, xq.astype(np.float32))


# ----------------------------------------------------------------------
# Steps of the overlap integral (one job: lines of one padded width)
# ----------------------------------------------------------------------
class Geometry(NamedTuple):
    """Neighbour block of one job; depends on the line list only."""
    sel: np.ndarray         # (R,) positions of the job's lines in frequency order
    pos: np.ndarray         # (R, W) positions of their neighbours (padding: the line itself)
    valid: np.ndarray       # (R, W) False on padding slots
    dvel: np.ndarray        # (R, W) float32 velocity offsets (km/s), relative to each line
    lines: np.ndarray       # (R,) the job's lines in input order


def plan_jobs(tables: dict, n_nodes: int) -> list[tuple[int, np.ndarray]]:
    """``(width, sel)`` jobs of at most ``CHUNK_ELEMS`` rows * nodes * width each."""
    jobs = []
    for width, sel in tables["buckets"]:
        rows = max(1, CHUNK_ELEMS // (width * n_nodes))
        jobs.extend((width, sel[s:s + rows]) for s in range(0, sel.size, rows))
    return jobs


def neighbour_geometry(tables: dict, width: int, sel: np.ndarray) -> Geometry:
    """Neighbour positions, padding mask and velocity offsets of the lines at *sel*."""
    lo, hi, fs = tables["lo"], tables["hi"], tables["fs"]
    pos = lo[sel, None] + np.arange(width)[None, :]
    valid = pos < hi[sel, None]
    pos = np.where(valid, pos, sel[:, None])                # padding -> self, zero opacity below
    f_self = fs[sel, None]
    # offsets differenced in float64, relative to each line, then float32
    dvel = (c.SPEED_OF_LIGHT_KMS * (fs[pos] - f_self) / f_self).astype(np.float32)
    return Geometry(sel, pos, valid, dvel, tables["order"][sel])


def gaussian_weights(dvel: np.ndarray, x32: np.ndarray, dv) -> np.ndarray:
    """``exp(-(x_q - d_ij)^2)`` as float32, shape (R, Q, W), for intrinsic FWHM *dv* (km/s)."""
    u = x32[None, :, None] - (dvel * np.float32(_TWO_SQRT_LN2 / dv))[:, None, :]
    np.multiply(u, u, out=u)
    np.negative(u, out=u)
    np.exp(u, out=u)
    return u


def total_opacity(u: np.ndarray, tau_sorted32: np.ndarray, geom: Geometry) -> np.ndarray:
    """Summed opacity of every line's neighbours at its nodes, (R, Q) float64.

    *tau_sorted32* is one condition's line-centre opacities in frequency order, as float32.
    """
    t_nb = np.where(geom.valid, tau_sorted32[geom.pos], np.float32(0.0))  # (R, W)
    return np.matmul(u, t_nb[:, :, None])[:, :, 0].astype(np.float64)


def escape_factor(tau_tot: np.ndarray) -> np.ndarray:
    """``(1 - exp(-t)) / t``, and 1 where t is not positive (or NaN)."""
    t = np.fmax(tau_tot, 5e-324)        # those become the smallest subnormal, which gives exactly 1
    esc = np.expm1(-t)
    np.negative(esc, out=esc)
    esc /= t
    return esc


def line_integrals(tau_self: np.ndarray, esc: np.ndarray, w_self: np.ndarray) -> np.ndarray:
    """Curve-of-growth factor of each line from its own opacity and escape factors."""
    return tau_self * (esc @ w_self)


def isolated_integrals(center_tau: np.ndarray, rule: NodeRule) -> np.ndarray:
    """Plain integral of lines without neighbours, on the same nodes (no thin shortcut)."""
    return cog_isolated(center_tau, rule.exp_x2, rule.w)


# ----------------------------------------------------------------------
# The full integral
# ----------------------------------------------------------------------
def perline_fint(center_tau: np.ndarray, dv: np.ndarray, tables: dict,
                 x_quad: np.ndarray, w_quad: np.ndarray) -> np.ndarray:
    """Overlap-aware curve-of-growth factor, ``(n_cond, n_lines)`` float64.

    ``center_tau`` (n_cond, n_lines) line-centre opacities in line order,
    ``dv`` (n_cond,) intrinsic FWHM in km/s (each <= ``tables['dv_max']``),
    ``x_quad`` / ``w_quad`` the Gauss-Legendre rule, nodes sorted
    (``Intensity.set_quadrature``; 20 nodes on [-6, 6] by default).
    """
    tau = np.atleast_2d(np.asarray(center_tau, dtype=np.float64))
    n_cond, n_lines = tau.shape
    dv = np.broadcast_to(np.asarray(dv, dtype=np.float64), (n_cond,))
    rule = node_rule(tau, x_quad, w_quad)
    n_nodes = rule.x.size

    out = np.empty((n_cond, n_lines), dtype=np.float64)

    # Lines without a neighbour: plain isolated integral on the SAME nodes and
    # without the thin shortcut, so a line gets the same value on either side
    # of the classification.
    iso = tables["isolated"]
    if iso.size:
        out[:, iso] = isolated_integrals(tau[:, iso], rule)

    order = tables["order"]
    tau_sorted = tau[:, order]                      # neighbours are contiguous here
    tau_sorted32 = tau_sorted.astype(np.float32)
    jobs = plan_jobs(tables, n_nodes)
    slots = sum(w * s.size for w, s in jobs)

    # Cache keys: the geometry depends on the tables and the job split, the
    # Gaussian weights also on the node positions and dv.
    token = tables.get("token") if _CACHE.max_bytes > 0 else None
    store_geom = False
    store_u = {}
    if token is not None:
        geom_key = ("geom", token, n_nodes, CHUNK_ELEMS)
        x_key = rule.x32.tobytes()
        dv_bytes = [dv[ic].tobytes() for ic in range(n_cond)]
        # 13 B per slot (pos, valid, dvel) + 16 B per line (sel, lines); 4 B per slot and node for u
        geom_bytes = 13 * slots + 16 * (n_lines - iso.size)
        u_bytes = 4 * slots * n_nodes
        if geom_bytes <= _CACHE.max_bytes:
            store_geom = _second_request(geom_key)
        for b in dict.fromkeys(dv_bytes):
            if geom_bytes + u_bytes <= _CACHE.max_bytes:
                store_u[b] = _second_request(("u",) + geom_key[1:] + (x_key, b))

    def run(ji):
        width, sel = jobs[ji]
        geom = None
        if token is not None:
            geom = _CACHE.get(geom_key + (ji,))
        if geom is None:
            geom = neighbour_geometry(tables, width, sel)
            if store_geom:
                _read_only(geom.pos, geom.valid, geom.dvel, geom.lines)
                _CACHE.put(geom_key + (ji,), geom,
                           geom.pos.nbytes + geom.valid.nbytes + geom.dvel.nbytes
                           + geom.sel.nbytes + geom.lines.nbytes)
        local_u = {}                                # conditions sharing a dv share u
        for ic in range(n_cond):
            u = None
            if token is not None:
                b = dv_bytes[ic]
                u = local_u.get(b)
                if u is None:
                    u_key = ("u",) + geom_key[1:] + (x_key, b, ji)
                    u = _CACHE.get(u_key)
                    if u is None:
                        u = gaussian_weights(geom.dvel, rule.x32, dv[ic])
                        if store_u.get(b):
                            _read_only(u)
                            _CACHE.put(u_key, u, u.nbytes)
                    local_u[b] = u
            else:
                u = gaussian_weights(geom.dvel, rule.x32, dv[ic])
            tau_tot = total_opacity(u, tau_sorted32[ic], geom)
            esc = escape_factor(tau_tot)
            out[ic, geom.lines] = line_integrals(tau_sorted[ic, sel], esc, rule.w_self)

    work = slots * n_nodes * n_cond
    if work >= PARALLEL_MIN_WORK and _n_threads() > 1:
        list(_pool().map(run, range(len(jobs))))    # jobs write disjoint columns of out
    else:
        for ji in range(len(jobs)):
            run(ji)
    return out


class OverlapPlan:
    """Neighbour tables of a line list with a quadrature rule, for using the overlap integral on its own."""

    def __init__(self, freq: np.ndarray, dv_max: float, x_quad: np.ndarray | None = None,
                 w_quad: np.ndarray | None = None, radius_x: float = NEIGHBOR_RADIUS_X):
        if x_quad is None or w_quad is None:
            from .Intensity import Intensity          # the current rule (Intensity.set_quadrature)
            Intensity._initialize_gauss_quad()
            x_quad, w_quad = Intensity._GAUSS_QUAD_X, Intensity._GAUSS_QUAD_W
        self.freq = np.asarray(freq, dtype=np.float64)
        self.x_quad = np.asarray(x_quad, dtype=np.float64)
        self.w_quad = np.asarray(w_quad, dtype=np.float64)
        self.tables = build_tables(self.freq, dv_max, radius_x)

    def fint(self, center_tau: np.ndarray, dv) -> np.ndarray:
        """``perline_fint`` with these tables; all lines isolated when there are none."""
        tau = np.atleast_2d(np.asarray(center_tau, dtype=np.float64))
        dv = np.broadcast_to(np.asarray(dv, dtype=np.float64), (tau.shape[0],))
        if self.tables is None:
            return isolated_integrals(tau, node_rule(tau, self.x_quad, self.w_quad))
        return perline_fint(tau, dv, self.tables, self.x_quad, self.w_quad)

    def line_opacity(self, line: int, center_tau: np.ndarray, dv: float) -> dict:
        """Opacity at the nodes of one *line* (index in input order) and each neighbour's share of it.

        Returns ``x`` (Q,) node positions in Doppler parameters, ``neighbours``
        (K,) line indices (the line itself included), ``contributions`` (Q, K)
        and ``tau_tot`` (Q,) their sum.  For inspection; the sum may differ
        from ``fint``'s in the last bits.
        """
        tau = np.asarray(center_tau, dtype=np.float64).ravel()
        rule = node_rule(tau, self.x_quad, self.w_quad)
        if self.tables is None:
            contrib = (tau[line] * np.exp(-rule.x * rule.x))[:, None]
            return {"x": rule.x, "neighbours": np.array([line]),
                    "contributions": contrib, "tau_tot": contrib[:, 0]}
        t = self.tables
        sel = np.flatnonzero(t["order"] == line)
        width = int(t["hi"][sel[0]] - t["lo"][sel[0]])
        geom = neighbour_geometry(t, width, sel)
        u = gaussian_weights(geom.dvel, rule.x32, float(dv))[0]               # (Q, K)
        tau32 = tau[t["order"]].astype(np.float32)[geom.pos[0]]
        contrib = (u * tau32[None, :]).astype(np.float64)
        return {"x": rule.x, "neighbours": t["order"][geom.pos[0]],
                "contributions": contrib, "tau_tot": contrib.sum(axis=1)}
