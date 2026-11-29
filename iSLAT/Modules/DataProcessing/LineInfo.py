"""Per-line information: the standard line record, line info text, and population-diagram data."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

import iSLAT.Constants as c

__all__ = [
    "FIT_LINE_FIELDS",
    "LINE_DEFAULTS",
    "LINE_FIELDS",
    "PER_LINE_KEYS",
    "SAVED_LINE_FIELDS",
    "format_line_info",
    "line_info",
    "line_info_dataframe",
    "line_record",
    "saved_line_fit_inputs",
    "beam_solid_angle",
    "population_data_for_molecule",
    "population_data_length",
    "population_diagram_data",
    "rotation_diagram_y",
    "subset_population_data",
    "valid_lines",
]

# ---------------------------------------------------------------------------
# Standard line record
# ---------------------------------------------------------------------------
#: Line properties in table order (``Intensity.build_table``).
LINE_FIELDS: tuple = ("lev_up", "lev_low", "lam", "tau", "intens",
                      "a_stein", "e_up", "e_low", "g_up", "g_low")
#: Column order of saved-line CSV files.  Rows are appended without a
#: header, so this order must not change.
SAVED_LINE_FIELDS: tuple = ("lev_up", "lev_low", "lam", "tau", "intens",
                            "a_stein", "e_up", "g_up", "e_low", "g_low")
#: Line properties carried into line fits.
FIT_LINE_FIELDS: tuple = ("lev_up", "lev_low", "lam",
                          "a_stein", "e_up", "e_low", "g_up", "g_low")

LINE_DEFAULTS: dict = {"lev_up": "", "lev_low": "", "lam": None, "tau": 0.0, "intens": 0.0,
                       "a_stein": 0.0, "e_up": 0.0, "e_low": 0.0, "g_up": 1.0, "g_low": 1.0}

#: Older key names still produced by line info dicts and GUI code.
_ALIASES: dict = {"lev_up": ("up_lev",), "lev_low": ("low_lev",), "intens": ("inten", "intensity")}
_LEVEL_FIELDS = frozenset({"lev_up", "lev_low"})


def _is_mapping(source: Any) -> bool:
    return isinstance(source, Mapping) or hasattr(source, "keys")


def _field(source: Any, name: str) -> Any:
    """*name* from a mapping or an object, trying its older key names too."""
    for key in (name, *_ALIASES.get(name, ())):
        value = source.get(key) if _is_mapping(source) else getattr(source, key, None)
        if value is not None:
            return value
    return None


def _clean(name: str, value: Any, default: Any, as_float: bool) -> Any:
    if value is None:
        return default
    if name in _LEVEL_FIELDS:
        return value
    if isinstance(value, str) and value.strip().upper() == "N/A":
        return default
    if as_float:
        try:
            value = float(value)
        except (TypeError, ValueError):
            return default
        return default if np.isnan(value) else value
    return value


def line_record(source: Any = None, fields: Sequence[str] = LINE_FIELDS, *,
                defaults: Mapping | None = None, as_float: bool = False, **values) -> dict:
    """*fields* of a line, in that order, from a MoleculeLine, a table row or a dict.

    Keyword *values* override what *source* holds.  The older names
    ``up_lev``, ``low_lev``, ``inten`` and ``intensity`` are read too.  A
    missing value, ``None`` or ``"N/A"`` takes :data:`LINE_DEFAULTS` (or
    *defaults*).  With *as_float*, numeric fields are converted to float and
    NaN takes the default.
    """
    defs = LINE_DEFAULTS if defaults is None else {**LINE_DEFAULTS, **defaults}
    out = {}
    for name in fields:
        if name in values:
            value = values[name]
        else:
            value = None if source is None else _field(source, name)
        out[name] = _clean(name, value, defs.get(name), as_float)
    return out


def _isna(value: Any) -> bool:
    if value is None:
        return True
    try:
        return bool(np.isnan(value))
    except (TypeError, ValueError):
        return False


def saved_line_fit_inputs(row: Mapping) -> tuple[float, float, float, dict]:
    """``(lam, xmin, xmax, line_info)`` for fitting one row of a saved line list.

    A missing xmin / xmax is ``lam ∓ 0.01`` µm.  *line_info* also keeps the
    row's other columns.
    """
    row = dict(row)
    lam = float(row["lam"]) if "lam" in row else 0.0
    xmin = row.get("xmin")
    xmax = row.get("xmax")
    xmin = lam - 0.01 if _isna(xmin) else float(xmin)
    xmax = lam + 0.01 if _isna(xmax) else float(xmax)

    info = {"species": row.get("species", "Unknown"),
            **line_record(row, FIT_LINE_FIELDS, as_float=True, lam=lam)}
    info.update({key: value for key, value in row.items() if key not in info})
    return lam, xmin, xmax, info


# ---------------------------------------------------------------------------
# Line information (data field display)
# ---------------------------------------------------------------------------
def line_info(line: Any, intensity: float, tau: float | None = None,
              data_flux_in_range: float | None = None,
              model_flux_in_range: float | None = None,
              opacity_in_range: float | None = None,
              molecule: Any | None = None) -> dict:
    """Information dict of one line (a MoleculeLine, table row or dict), with its display text.

    Missing values show as ``"N/A"``.  With *molecule*, the instrumental,
    Keplerian and convolved FWHM at the line are included.  The levels and
    intensity appear under both ``lev_up``/``lev_low``/``intens`` and the
    older ``up_lev``/``low_lev``/``intensity``.
    """
    lam = _field(line, "lam")
    e_low = _field(line, "e_low")
    g_low = _field(line, "g_low")
    up_lev = _field(line, "lev_up") or "N/A"
    low_lev = _field(line, "lev_low") or "N/A"

    fwhm_inst = fwhm_kep = fwhm_conv = None
    profile = None
    if molecule is not None and lam is not None:
        try:
            from iSLAT.Modules.DataProcessing.InstrumentalProfiles.broadening import line_fwhm_kms
            fwhm_inst, fwhm_kep, fwhm_conv = line_fwhm_kms(molecule, float(lam))
            profile = getattr(molecule, "instrumental_profile_key", "constant") or "constant"
        except Exception:
            pass

    info = {
        "lam":                   lam,
        "e_up":                  _field(line, "e_up"),
        "e_low":                 e_low if e_low else "N/A",
        "a_stein":               _field(line, "a_stein"),
        "g_up":                  _field(line, "g_up"),
        "g_low":                 g_low if g_low else "N/A",
        "lev_up":                up_lev,
        "lev_low":               low_lev,
        "up_lev":                up_lev,
        "low_lev":               low_lev,
        "intens":                intensity,
        "intensity":             intensity,
        "tau":                   tau if tau is not None else "N/A",
        "data_flux_in_range":    data_flux_in_range,
        "model_flux_in_range":   model_flux_in_range,
        "opacity_in_range":      opacity_in_range,
        "instrumental_profile":  profile,
        "fwhm_instrumental_kms": fwhm_inst,
        "fwhm_keplerian_kms":    fwhm_kep,
        "fwhm_convolved_kms":    fwhm_conv,
    }
    info["formatted_text"] = format_line_info(info)
    return info


def _fmt(value: Any, spec: str) -> str:
    return "N/A" if value is None else format(value, spec)


def format_line_info(info: Mapping) -> str:
    """The data field text of a :func:`line_info` dict."""
    tau = info.get("tau")
    tau_s = f"{tau:.3f}" if isinstance(tau, (int, float)) else str(tau)

    fwhm_block = ""
    if info.get("fwhm_instrumental_kms") is not None:
        fwhm_block = (
            f"--- FWHM breakdown ({info.get('instrumental_profile') or 'constant'}) ---\n"
            f"Instrumental FWHM (km/s) = {info['fwhm_instrumental_kms']:.2f}\n"
            f"Keplerian FWHM (km/s) = {info['fwhm_keplerian_kms']:.2f}\n"
            f"Convolved FWHM (km/s) = {info['fwhm_convolved_kms']:.2f}\n"
        )

    return (
        "\n--- Line Information ---\n"
        "Selected line:\n"
        f"Upper level = {info.get('up_lev', info.get('lev_up'))}\n"
        f"Lower level = {info.get('low_lev', info.get('lev_low'))}\n"
        f"Wavelength (μm) = {_fmt(info.get('lam'), '.6f')}\n"
        f"Einstein-A coeff. (1/s) = {_fmt(info.get('a_stein'), '.3e')}\n"
        f"Upper level energy (K) = {_fmt(info.get('e_up'), '.0f')}\n"
        f"Line center flux (erg/s/cm2) = {info.get('intensity', info.get('intens')):.3g}\n"
        f"Line center opacity = {tau_s}\n"
        f"Sum of model line-center opacities in range = {_fmt(info.get('opacity_in_range'), '.4g')}\n"
        f"Data flux in range (erg/s/cm2) = {_fmt(info.get('data_flux_in_range'), '.3e')}\n"
        f"Model flux in range (erg/s/cm2) = {_fmt(info.get('model_flux_in_range'), '.3e')}\n"
        + fwhm_block
    )


def line_info_dataframe(line_data: Sequence) -> "pandas.DataFrame":
    """One row per ``(MoleculeLine, intensity, tau)`` tuple, sorted by wavelength."""
    import pandas as pd

    rows = []
    for line, intensity, tau in line_data:
        info = line_info(line, intensity, tau)
        rows.append({
            "wavelength_um": info["lam"],
            "e_up_K":        info["e_up"],
            "e_low_K":       info["e_low"],
            "a_stein":       info["a_stein"],
            "g_up":          info["g_up"],
            "g_low":         info["g_low"],
            "upper_level":   info["up_lev"],
            "lower_level":   info["low_lev"],
            "intensity":     info["intensity"],
            "tau":           info["tau"],
        })
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values("wavelength_um", ignore_index=True)
    return df


# ---------------------------------------------------------------------------
# Population diagram
# ---------------------------------------------------------------------------

#: Keys of a population-diagram data dict that hold one entry per line.
PER_LINE_KEYS: tuple = (
    "eu", "rd_yax", "wavelength", "intens", "a_stein", "g_up", "g_low",
    "lev_up", "lev_low", "e_low", "tau", "valid_mask",
    "fwhm_instrumental_kms", "fwhm_convolved_kms", "freq", "velocity_sep_kms",
)


def beam_solid_angle(radius_au: float, distance_pc: float) -> float:
    """Solid angle (sr) of an emitting disk of *radius_au* seen from *distance_pc*."""
    area = np.pi * (radius_au * c.ASTRONOMICAL_UNIT_M * 1e2) ** 2
    return area / (distance_pc * c.PARSEC_CM) ** 2


def rotation_diagram_y(flux, wavelength_um, a_stein, g_up):
    """``ln(4πF / (hν A_u g_u))`` for line flux *flux* (erg s⁻¹ cm⁻²)."""
    frequency = c.SPEED_OF_LIGHT_MICRONS / np.asarray(wavelength_um, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.log(4 * np.pi * flux / (a_stein * c.PLANCK_CONSTANT * frequency * g_up))


def valid_lines(flux) -> np.ndarray:
    """Lines brighter than 1% of the brightest; these set the diagram's axis limits."""
    values = np.asarray(flux, dtype=float)
    positive = np.isfinite(values) & (values > 0)
    if not positive.any():
        return np.zeros(values.shape, dtype=bool)
    return values > np.max(values[positive]) / 100.0


def population_diagram_data(intensity, radius: float, distance: float, *,
                            molecule: Any | None = None,
                            full_range: bool = True) -> dict | None:
    """Per-line population-diagram arrays from *intensity*'s current result.

    *radius* is in AU and *distance* in pc.  With *molecule*, the instrumental
    and convolved FWHM arrays are filled in.  *full_range* includes every line
    in the line list file, not just the active wavelength range.

    Returns ``None`` when there are no lines, otherwise a dict keyed by
    :data:`PER_LINE_KEYS` plus the scalar ``beam_s``.
    """
    df = intensity.build_table(full_range=full_range)
    if df is None or df.empty:
        return None

    def column(name, dtype=None):
        return np.asarray(df[name], dtype=dtype) if name in df.columns else None

    wavelength = np.asarray(df["lam"])
    intens = np.asarray(df["intens"])
    a_stein = np.asarray(df["a_stein"])
    g_up = np.asarray(df["g_up"])

    beam_s = beam_solid_angle(radius, distance)
    flux = intens * beam_s
    freq = column("freq", float)
    if freq is None:
        freq = c.SPEED_OF_LIGHT_MICRONS / wavelength

    from iSLAT.Modules.DataProcessing.LineFilterExpression import nearest_neighbour_separation_kms

    fwhm_inst = fwhm_conv = None
    if molecule is not None and len(wavelength) > 0:
        try:
            from iSLAT.Modules.DataProcessing.InstrumentalProfiles.broadening import line_fwhm_kms
            fwhm_inst, _, fwhm_conv = line_fwhm_kms(molecule, wavelength)
        except Exception:
            pass

    return {
        "eu":                    np.asarray(df["e_up"]),
        "rd_yax":                rotation_diagram_y(flux, wavelength, a_stein, g_up),
        "wavelength":            wavelength,
        "intens":                intens,
        "a_stein":               a_stein,
        "g_up":                  g_up,
        "g_low":                 column("g_low"),
        "lev_up":                column("lev_up"),
        "lev_low":               column("lev_low"),
        "e_low":                 column("e_low"),
        "tau":                   column("tau", float),
        "valid_mask":            valid_lines(flux),
        "beam_s":                beam_s,
        "fwhm_instrumental_kms": fwhm_inst,
        "fwhm_convolved_kms":    fwhm_conv,
        "freq":                  freq,
        "velocity_sep_kms":      nearest_neighbour_separation_kms(wavelength),
    }


def _has_flux(data: dict | None) -> bool:
    intens = None if data is None else data.get("intens")
    return intens is not None and bool((np.isfinite(intens) & (intens > 0)).any())


def population_data_for_molecule(mol, radius: float, distance: float) -> dict | None:
    """Full-range population-diagram data of *mol*, calculating its intensity if needed.

    Falls back to the active range when the full range has no positive
    intensities (e.g. a line list with no source file to rebuild from).
    """
    if getattr(mol, "intensity", None) is None and hasattr(mol, "calculate_intensity"):
        mol.calculate_intensity()
    intensity = getattr(mol, "intensity", None)
    if intensity is None:
        return None

    data = population_diagram_data(intensity, radius, distance, molecule=mol, full_range=True)
    if data is not None and data.get("intens") is not None and not _has_flux(data):
        active = population_diagram_data(intensity, radius, distance, molecule=mol, full_range=False)
        if _has_flux(active):
            data = active
    return data


def population_data_length(data: dict) -> int | None:
    """Number of lines in a population-diagram data dict."""
    for key in PER_LINE_KEYS:
        value = data.get(key)
        if value is not None and np.ndim(value) >= 1:
            return int(np.shape(value)[0])
    return None


def _is_per_line(value: Any, length: int | None) -> bool:
    if value is None or np.ndim(value) < 1:
        return False
    return length is None or int(np.shape(value)[0]) == length


def subset_population_data(data: dict | None, mask: Sequence[bool] | None) -> dict | None:
    """*data* restricted to the lines selected by *mask*; ``None`` *mask* keeps all.

    ``valid_mask`` is recomputed over the kept lines, so a subset of faint
    lines is not measured against the unfiltered list's brightest line.

    Raises ``ValueError`` if *mask* does not match the number of lines.
    """
    if data is None:
        return None
    if mask is None:
        return data

    mask_arr = np.asarray(mask, dtype=bool)
    length = population_data_length(data)
    if length is not None and mask_arr.shape[0] != length:
        raise ValueError(
            f"Mask length {mask_arr.shape[0]} does not match the "
            f"population-diagram arrays ({length})."
        )

    out = {key: (np.asarray(value)[mask_arr]
                 if key in PER_LINE_KEYS and _is_per_line(value, length) else value)
           for key, value in data.items()}
    intens = out.get("intens")
    if intens is not None and np.ndim(intens) >= 1:
        out["valid_mask"] = valid_lines(intens)
    return out
