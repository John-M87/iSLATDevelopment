"""Chi-squared of the observed spectrum against the slab models over a wavelength range.

:func:`model_chi2_in_range` compares the data with the active molecule and with
the total of the visible molecules, each resampled onto the observed pixels the
way the residuals are (flux-conserving).  :func:`format_model_chi2` gives the
text the line inspection plot's right-click *Print χ² for Selection* writes to
the data field.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .spectral_utils import chi_squared

__all__ = ["ModelChi2", "format_model_chi2", "model_chi2_in_range"]

#: The name of the total model in the results.
TOTAL_MODEL = "Total model"


@dataclass(frozen=True)
class ModelChi2:
    """The chi-squared of the data against one model: *n* pixels with uncertainties were used."""

    name: str
    chi2: float
    n: int

    @property
    def reduced(self) -> float:
        """chi2 / n (nothing is fitted to the range, so every pixel is a degree of freedom)."""
        return self.chi2 / self.n if self.n else float("nan")


def model_chi2_in_range(
    wave: Any,
    flux: Any,
    err: Any,
    xmin: float,
    xmax: float,
    molecule: Any = None,
    molecules: Any = None,
) -> list[ModelChi2]:
    """Chi-squared of *flux* (uncertainties *err*, at the rest-frame *wave*) over ``[xmin, xmax]``.

    The models are *molecule* (left out when it is the only visible molecule of
    *molecules*, as it then equals the total) and the sum of the visible molecules
    of *molecules* (named :data:`TOTAL_MODEL`).  Pixels without a finite, positive
    uncertainty are left out.  Empty without uncertainties, pixels in range or models.
    """
    if err is None or wave is None or flux is None:
        return []
    wave = np.asarray(wave, dtype=float)
    err = np.asarray(err, dtype=float)
    if len(err) != len(wave):
        return []
    in_range = (wave >= xmin) & (wave <= xmax)
    indices = np.flatnonzero(in_range)
    if indices.size == 0:
        return []
    # One pixel either side, so the resampling bins of the edge pixels are complete.
    lo, hi = max(int(indices[0]) - 1, 0), min(int(indices[-1]) + 2, len(wave))
    grid, inner = wave[lo:hi], in_range[lo:hi]
    data = np.asarray(flux, dtype=float)[lo:hi][inner]
    sigma = err[lo:hi][inner]

    models: list[tuple[str, np.ndarray]] = []
    visible = set(molecules.get_visible_molecules()) if molecules is not None else set()
    name = getattr(molecule, "name", None)
    if molecule is not None and visible != {name}:
        _, model = molecule.get_flux(wavelength_array=grid, return_wavelengths=True, interpolate_to_input=True)
        if model is not None and len(model) == len(grid):
            models.append((str(name), np.asarray(model, dtype=float)))
    if visible:
        _, total = molecules.get_summed_flux_resampled(grid, visible_only=True)
        if len(total) == len(grid):
            models.append((TOTAL_MODEL, np.asarray(total, dtype=float)))
    return [ModelChi2(label, *chi_squared(data, model[inner], sigma)) for label, model in models]


def format_model_chi2(results: list[ModelChi2], xmin: float, xmax: float, has_errors: bool = True) -> str:
    """The data-field text for *results* over ``[xmin, xmax]``."""
    span = f"{xmin:.4f} - {xmax:.4f} µm"
    if not has_errors:
        return f"χ² over {span}: the spectrum has no flux uncertainties."
    if not results:
        return f"χ² over {span}: no models or no data in the range."
    lines = [f"χ² over {span} (χ²_ν = χ²/N, N: pixels with flux uncertainties):"]
    for result in results:
        if result.n == 0:
            lines.append(f"  {result.name}: no pixels with flux uncertainties")
        else:
            lines.append(f"  {result.name}: χ² = {result.chi2:.4g}, "
                         f"χ²_ν = {result.reduced:.3g}, N = {result.n}")
    return "\n".join(lines)
