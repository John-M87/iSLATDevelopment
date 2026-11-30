"""
YLimits - y-limit rules shared by the plots and views: auto-scale to the data or the
drawn model, and syncing the Y axis to the observed data's min / max.
"""
from __future__ import annotations

from typing import Any

from .ArtistTags import SUMMED_TAG, iter_molecule_lines, iter_tagged


def fit_y_limits_to_data(ax: Any, wave: Any, flux: Any) -> tuple[float, float] | None:
    """Return ``(ymin, ymax)`` fitting *flux* inside *ax*'s current x-range.

    This is the historical main-plot auto-scale rule: the minimum and
    maximum observed flux in view, with one-eighth of the peak as headroom.
    When nothing falls in range the whole array's peak is used with a zero
    floor.  Returns ``None`` when there is no usable flux.
    """
    import numpy as np
    if wave is None or flux is None or len(flux) == 0:
        return None
    wave = np.asarray(wave)
    flux = np.asarray(flux)
    wmin, wmax = ax.get_xlim()
    in_range = flux[(wave >= wmin) & (wave <= wmax)]
    if in_range.size == 0:
        top = np.nanmax(flux)
        bottom = 0.0
    else:
        top = np.nanmax(in_range)
        bottom = np.nanmin(in_range)
    if not np.isfinite(top) or not np.isfinite(bottom):
        return None
    return (float(bottom), float(top + top / 8))

def fit_y_limits_to_model(ax: Any) -> tuple[float, float] | None:
    """Return ``(ymin, ymax)`` fitting the *drawn model* inside *ax*'s x-range.

    Looks at the visible molecule lines (tagged ``_molecule_name``) and the
    summed-model fill (tagged ``_islat_summed``) already on the axes, so it
    reflects exactly what is plotted.  Headroom is one-eighth of the peak,
    as for the data rule.  Returns ``None`` when no model is drawn in range.
    """
    import numpy as np
    wmin, wmax = ax.get_xlim()
    top = -np.inf
    bottom = np.inf
    for line in iter_molecule_lines(ax):
        if not line.get_visible():
            continue
        x, y = line.get_data()
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        sel = (x >= wmin) & (x <= wmax) & np.isfinite(y)
        if np.any(sel):
            top = max(top, float(y[sel].max()))
            bottom = min(bottom, float(y[sel].min()))
    for coll in iter_tagged(ax, SUMMED_TAG, lines=False):
        if not coll.get_visible():
            continue
        for path in coll.get_paths():
            v = np.asarray(path.vertices, dtype=float)
            if v.size == 0:
                continue
            sel = (v[:, 0] >= wmin) & (v[:, 0] <= wmax) & np.isfinite(v[:, 1])
            if np.any(sel):
                top = max(top, float(v[sel, 1].max()))
                bottom = min(bottom, float(v[sel, 1].min()))
    if not np.isfinite(top) or not np.isfinite(bottom) or top <= bottom:
        return None
    return (bottom, top + top / 8)


# ----------------------------------------------------------------------
# Y axis synced to the observed data's min / max
# ----------------------------------------------------------------------
#: Scopes for ``toggle_state["y_data_sync"]``: the whole spectrum, the
#: active view's visible wavelength range (one range shared by all of its
#: panels), or each panel's own wavelength range.
Y_DATA_SYNC_SCOPES: tuple[str, ...] = ("global", "view", "panel")


def normalize_y_data_sync(value: Any) -> str | None:
    """Return *value* as a Y data-sync scope, or ``None`` when syncing is off.

    Accepts the scopes in :data:`Y_DATA_SYNC_SCOPES` in any case; anything
    else (``None``, ``"off"``, ...) means off.
    """
    if value is None:
        return None
    scope = str(value).strip().lower()
    return scope if scope in Y_DATA_SYNC_SCOPES else None


def data_y_range(
    wave: Any,
    flux: Any,
    x_ranges: Any | None = None,
) -> tuple[float, float] | None:
    """Return the exact ``(min, max)`` of the finite *flux* values.

    With *x_ranges* (a sequence of ``(start, end)`` wavelength pairs) only
    the points whose wavelength lies in at least one range count.  Unlike
    the auto-scale rules no headroom is added; a flat selection is widened
    slightly, since an axis cannot show a zero-height range.  Returns
    ``None`` when no finite flux is selected.
    """
    import numpy as np
    from matplotlib.transforms import nonsingular
    if flux is None:
        return None
    flux = np.asarray(flux, dtype=float).ravel()
    keep = np.isfinite(flux)
    if x_ranges is not None:
        if wave is None:
            return None
        wave = np.asarray(wave, dtype=float).ravel()
        if wave.shape != flux.shape:
            return None
        in_range = np.zeros(flux.shape, dtype=bool)
        for start, end in x_ranges:
            lo, hi = sorted((float(start), float(end)))
            in_range |= (wave >= lo) & (wave <= hi)
        keep &= in_range
    if not np.any(keep):
        return None
    lo, hi = nonsingular(float(flux[keep].min()), float(flux[keep].max()), expander=0.05)
    return (float(lo), float(hi))


def data_synced_y_limits(
    axes: Any,
    wave: Any,
    flux: Any,
    scope: Any,
) -> list[tuple[float, float] | None]:
    """Return Y limits that sync each of *axes* to the observed data's min / max.

    * ``"global"``: every axes gets the min / max of all the data.
    * ``"view"``: every axes gets the min / max of the data inside any of
      the axes' x-ranges (one shared range for the whole view).
    * ``"panel"``: each axes gets the min / max inside its own x-range.

    One entry per axes, ``None`` where there is no data (or the scope is off).
    """
    axes = list(axes)
    scope = normalize_y_data_sync(scope)
    if not axes or scope is None:
        return [None] * len(axes)
    if scope == "panel":
        return [data_y_range(wave, flux, [ax.get_xlim()]) for ax in axes]
    x_ranges = None if scope == "global" else [ax.get_xlim() for ax in axes]
    return [data_y_range(wave, flux, x_ranges)] * len(axes)
