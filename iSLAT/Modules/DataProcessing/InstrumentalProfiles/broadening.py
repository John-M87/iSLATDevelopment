"""Line widths from an instrumental profile combined in quadrature with Keplerian broadening."""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

import iSLAT.Constants as c

from .profiles import PROFILE_REGISTRY, ConstantProfile, InstrumentalProfile

__all__ = [
    "combine_fwhm_kms",
    "effective_R_func",
    "line_fwhm_kms",
    "make_profile",
    "profile_for",
]


def make_profile(key: str | None, fwhm_kms: float) -> InstrumentalProfile:
    """The profile registered under *key*; unknown keys give a constant profile of *fwhm_kms*."""
    profile_cls = PROFILE_REGISTRY.get(key or "constant", ConstantProfile)
    if profile_cls is ConstantProfile:
        return ConstantProfile(fwhm_kms)
    return profile_cls()


def profile_for(molecule: Any) -> InstrumentalProfile:
    """The instrumental profile of *molecule*."""
    return make_profile(getattr(molecule, "instrumental_profile_key", None),
                        getattr(molecule, "fwhm", c.DEFAULT_FWHM))


def combine_fwhm_kms(fwhm_inst_kms, fwhm_kep_kms):
    """Instrumental and Keplerian FWHMs added in quadrature."""
    return np.sqrt(np.square(fwhm_inst_kms) + np.square(fwhm_kep_kms))


def line_fwhm_kms(molecule: Any, wavelength_um) -> tuple:
    """``(instrumental, keplerian, convolved)`` FWHM in km/s of *molecule*'s lines at *wavelength_um*.

    Where the profile has no valid R, the molecule's constant FWHM is used.
    """
    fwhm_const = getattr(molecule, "fwhm", c.DEFAULT_FWHM)
    profile = profile_for(molecule)

    scalar = np.ndim(wavelength_um) == 0
    lam = np.atleast_1d(np.asarray(wavelength_um, dtype=float))
    R = np.broadcast_to(np.asarray(profile.get_R(lam), dtype=float), lam.shape)
    R = np.where(np.isfinite(R) & (R > 0), R, c.SPEED_OF_LIGHT_KMS / fwhm_const)

    fwhm_inst = c.SPEED_OF_LIGHT_KMS / R
    kep = getattr(molecule, "keplerian_fwhm", None)
    fwhm_kep = float(kep) if kep is not None and kep > 0 else 0.0
    fwhm_conv = combine_fwhm_kms(fwhm_inst, fwhm_kep)
    if scalar:
        return float(fwhm_inst[0]), fwhm_kep, float(fwhm_conv[0])
    return fwhm_inst, fwhm_kep, fwhm_conv


def effective_R_func(profile: InstrumentalProfile | Callable,
                     kep_fwhm_kms: float,
                     fallback_fwhm_kms: float | None = None) -> Callable:
    """``R_func(lam)`` for *profile* (or an R function) broadened by *kep_fwhm_kms*.

    Where R is NaN or <= 0, *fallback_fwhm_kms* is used if given.
    """
    get_R = getattr(profile, "get_R", profile)
    R_fallback = (c.SPEED_OF_LIGHT_KMS / fallback_fwhm_kms
                  if fallback_fwhm_kms is not None else None)

    def R_func(lam):
        lam = np.atleast_1d(np.asarray(lam, dtype=float))
        R_inst = np.asarray(get_R(lam), dtype=float)
        if R_fallback is not None:
            R_inst = np.where(~np.isfinite(R_inst) | (R_inst <= 0), R_fallback, R_inst)

        fwhm_inst_um = lam / R_inst
        fwhm_kep_um = lam * (kep_fwhm_kms / c.SPEED_OF_LIGHT_KMS)
        fwhm_total_um = np.sqrt(fwhm_inst_um ** 2 + fwhm_kep_um ** 2)
        fwhm_total_um = np.where(fwhm_total_um > 0, fwhm_total_um, fwhm_inst_um)
        return lam / fwhm_total_um

    return R_func
