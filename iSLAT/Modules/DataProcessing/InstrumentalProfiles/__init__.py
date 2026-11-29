"""
Instrumental LSF profile plugin system for iSLAT.

Quick usage::

    from iSLAT.Modules.DataProcessing.InstrumentalProfiles import (
        PROFILE_REGISTRY,
        PROFILE_DISPLAY_NAMES,
        InstrumentalProfile,
        ConstantProfile,
        MiriMrsProfile,
    )
"""

from .broadening import (
    combine_fwhm_kms,
    effective_R_func,
    line_fwhm_kms,
    make_profile,
    profile_for,
)
from .profiles import (
    PROFILE_DISPLAY_NAMES,
    PROFILE_REGISTRY,
    ConstantProfile,
    InstrumentalProfile,
    MiriMrsProfile,
)

__all__ = [
    "InstrumentalProfile",
    "ConstantProfile",
    "MiriMrsProfile",
    "PROFILE_REGISTRY",
    "PROFILE_DISPLAY_NAMES",
    "combine_fwhm_kms",
    "effective_R_func",
    "line_fwhm_kms",
    "make_profile",
    "profile_for",
]
