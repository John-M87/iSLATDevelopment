"""Tests for InstrumentalProfiles.broadening."""

from types import SimpleNamespace

import numpy as np
import pytest

import iSLAT.Constants as c
from iSLAT.Modules.DataProcessing.InstrumentalProfiles import (
    ConstantProfile,
    MiriMrsProfile,
    effective_R_func,
    line_fwhm_kms,
    make_profile,
)
from iSLAT.Modules.DataTypes.Spectrum import Spectrum


def _mol(key="constant", fwhm=130.0, kep=0.0):
    return SimpleNamespace(instrumental_profile_key=key, fwhm=fwhm, keplerian_fwhm=kep)


class TestMakeProfile:
    def test_constant_uses_fwhm(self):
        profile = make_profile("constant", 50.0)
        assert isinstance(profile, ConstantProfile)
        assert profile.get_fwhm_kms(5.0) == 50.0

    def test_registered_key(self):
        assert isinstance(make_profile("miri_mrs", 50.0), MiriMrsProfile)

    @pytest.mark.parametrize("key", [None, "", "no_such_profile"])
    def test_unknown_key_is_constant_with_fwhm(self, key):
        assert make_profile(key, 50.0).get_fwhm_kms(5.0) == 50.0


class TestLineFwhm:
    def test_scalar_quadrature(self):
        inst, kep, conv = line_fwhm_kms(_mol(fwhm=30.0, kep=40.0), 5.0)
        assert inst == pytest.approx(30.0)
        assert kep == 40.0
        assert conv == pytest.approx(50.0)

    def test_array_shape(self):
        inst, kep, conv = line_fwhm_kms(_mol(fwhm=30.0), np.array([5.0, 10.0, 15.0]))
        assert inst.shape == conv.shape == (3,)
        assert kep == 0.0
        np.testing.assert_allclose(conv, inst)

    def test_out_of_coverage_uses_constant_fwhm(self):
        inst, _, _ = line_fwhm_kms(_mol("miri_mrs", fwhm=77.0), np.array([2.0, 10.0]))
        assert inst[0] == pytest.approx(77.0)
        assert inst[1] == pytest.approx(c.SPEED_OF_LIGHT_KMS / MiriMrsProfile().get_R(10.0))

    @pytest.mark.parametrize("kep", [None, 0.0, -5.0])
    def test_no_keplerian(self, kep):
        assert line_fwhm_kms(_mol(kep=kep), 5.0)[1] == 0.0


class TestEffectiveRFunc:
    def test_quadrature(self):
        R = effective_R_func(ConstantProfile(30.0), 40.0)(np.array([5.0, 20.0]))
        np.testing.assert_allclose(R, c.SPEED_OF_LIGHT_KMS / 50.0)

    def test_accepts_plain_function(self):
        R = effective_R_func(lambda lam: np.full_like(lam, c.SPEED_OF_LIGHT_KMS / 30.0), 40.0)(5.0)
        np.testing.assert_allclose(R, c.SPEED_OF_LIGHT_KMS / 50.0)

    def test_fallback(self):
        R = effective_R_func(MiriMrsProfile(), 0.0, 60.0)(np.array([2.0]))
        np.testing.assert_allclose(R, c.SPEED_OF_LIGHT_KMS / 60.0)

    def test_build_R_func_matches(self):
        lam = np.linspace(5.0, 27.0, 50)
        np.testing.assert_array_equal(Spectrum.build_R_func(MiriMrsProfile(), 25.0, 130.0)(lam),
                                      effective_R_func(MiriMrsProfile(), 25.0, 130.0)(lam))
