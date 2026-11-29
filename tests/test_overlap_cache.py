"""The overlap integral's step functions and its geometry / Gaussian-weight cache.

``perline_fint`` keeps each job's neighbour geometry and Gaussian weights
(independent of T and N) in a byte-bounded cache, built on the second
request for them.  Every path must equal the uncached integral bit for bit.
"""

import numpy as np
import pytest

import iSLAT.Constants as c
import iSLAT.Modules.DataTypes._overlap_perline as op
from iSLAT.Modules.DataTypes.Intensity import Intensity
from tests.overlap_reference import C_KMS, gauss_legendre_nodes

NU0 = c.SPEED_OF_LIGHT_MICRONS / 14.0
X20, W20 = gauss_legendre_nodes(20, 6.0)


@pytest.fixture(autouse=True)
def fresh_cache():
    """Every test starts and ends with an empty cache at the default budget."""
    op.clear_overlap_cache()
    op.set_overlap_cache_limit(op.OVERLAP_CACHE_DEFAULT_BYTES)
    yield
    op.clear_overlap_cache()
    op.set_overlap_cache_limit(op.OVERLAP_CACHE_DEFAULT_BYTES)


@pytest.fixture
def many_jobs(monkeypatch):
    """Small jobs, and the pool even for small calls."""
    monkeypatch.setattr(op, "CHUNK_ELEMS", 3000)
    monkeypatch.setattr(op, "PARALLEL_MIN_WORK", 0)
    monkeypatch.setenv("ISLAT_INTENSITY_THREADS", "4")


@pytest.fixture
def gaussian_builds(monkeypatch):
    """Records the row count of every ``gaussian_weights`` evaluation."""
    calls = []
    real = op.gaussian_weights

    def counting(dvel, x32, dv):
        calls.append(dvel.shape[0])
        return real(dvel, x32, dv)

    monkeypatch.setattr(op, "gaussian_weights", counting)
    return calls


def _lines(n=600, seed=5):
    """A dense band, compact blends and isolated lines, in random order."""
    rng = np.random.default_rng(seed)
    kms = np.concatenate([rng.uniform(0.0, 800.0, n - 60),
                          3000.0 + 700.0 * np.arange(40) + rng.uniform(0.0, 10.0, 40),
                          60000.0 + 2000.0 * np.arange(20)])
    freq = NU0 * (1.0 + rng.permutation(kms) / C_KMS)
    return freq, rng.lognormal(-1.0, 2.0, freq.size)


def _uncached(tau, dv, tables, x=X20, w=W20):
    """The integral with the cache disabled (the reference for every cached call)."""
    limit = op.overlap_cache_info()["max_bytes"]
    op.set_overlap_cache_limit(0)
    try:
        return op.perline_fint(tau, dv, tables, x, w)
    finally:
        op.set_overlap_cache_limit(limit)


def _same(a, b):
    return a.shape == b.shape and np.array_equal(a.view(np.int64), b.view(np.int64))


class TestSteps:
    def test_steps_compose_to_perline_fint(self, many_jobs):
        freq, tau = _lines()
        tables = op.build_tables(freq, 4.0)
        tau2 = tau[None, :]
        rule = op.node_rule(tau2, X20, W20)
        out = np.empty_like(tau2)
        out[:, tables["isolated"]] = op.isolated_integrals(tau2[:, tables["isolated"]], rule)
        ts = tau2[:, tables["order"]]
        for width, sel in op.plan_jobs(tables, rule.x.size):
            geom = op.neighbour_geometry(tables, width, sel)
            u = op.gaussian_weights(geom.dvel, rule.x32, np.float64(4.0))
            esc = op.escape_factor(op.total_opacity(u, ts[0].astype(np.float32), geom))
            out[0, geom.lines] = op.line_integrals(ts[0, sel], esc, rule.w_self)
        assert _same(out, _uncached(tau2, np.array([4.0]), tables))

    def test_escape_factor_is_one_without_opacity(self):
        esc = op.escape_factor(np.array([0.0, -1.0, np.nan, 1e-300, 2.0, np.inf]))
        np.testing.assert_array_equal(esc[:4], 1.0)
        assert esc[4] == -np.expm1(-2.0) / 2.0 and esc[5] == 0.0


class TestCache:
    def test_built_on_the_second_request(self, gaussian_builds):
        freq, tau = _lines()
        tables = op.build_tables(freq, 4.0)
        dv = np.array([4.0])
        ref = [_uncached(tau * s, dv, tables) for s in (1.0, 2.0, 3.0)]
        gaussian_builds.clear()

        first = op.perline_fint(tau, dv, tables, X20, W20)
        assert op.overlap_cache_info()["entries"] == 0
        second = op.perline_fint(tau * 2.0, dv, tables, X20, W20)
        assert op.overlap_cache_info()["entries"] > 0
        n_built = len(gaussian_builds)
        third = op.perline_fint(tau * 3.0, dv, tables, X20, W20)
        assert len(gaussian_builds) == n_built             # every job hit
        for got, want in zip((first, second, third), ref):
            assert _same(got, want)

    def test_threaded_jobs_hit_and_match(self, many_jobs, gaussian_builds):
        freq, tau = _lines()
        tables = op.build_tables(freq, 4.0)
        dv = np.array([4.0])
        for s in (1.0, 1.5):
            op.perline_fint(tau * s, dv, tables, X20, W20)
        n_jobs = len(op.plan_jobs(tables, op.node_rule(tau, X20, W20).x.size))
        assert n_jobs > 4
        gaussian_builds.clear()
        got = op.perline_fint(tau * 0.5, dv, tables, X20, W20)
        assert not gaussian_builds
        assert _same(got, _uncached(tau * 0.5, dv, tables))

    @pytest.mark.parametrize("change", ["dv", "all_nodes", "quadrature", "chunk"])
    def test_a_new_key_is_not_served_old_entries(self, monkeypatch, change):
        freq, tau = _lines()
        tables = op.build_tables(freq, 6.0)
        for s in (1.0, 2.0):                                # cached for dv 4, core nodes, X20
            op.perline_fint(tau * s, np.array([4.0]), tables, X20, W20)
        dv, x, w, t = np.array([4.0]), X20, W20, tau
        if change == "dv":
            dv = np.array([5.0])
        elif change == "all_nodes":
            t = tau * 1e6                                   # above CORE_TAU_MAX
        elif change == "quadrature":
            x, w = gauss_legendre_nodes(20, 5.0)
        else:
            monkeypatch.setattr(op, "CHUNK_ELEMS", 5000)
        assert _same(op.perline_fint(t, dv, tables, x, w), _uncached(t, dv, tables, x, w))

    def test_conditions_sharing_a_dv_share_the_weights(self, gaussian_builds):
        freq, tau = _lines()
        tables = op.build_tables(freq, 5.0)
        dv = np.array([4.0, 5.0, 4.0, 5.0, 4.0])
        taus = tau[None, :] * np.array([[0.5], [1.0], [2.0], [4.0], [8.0]])
        ref = np.vstack([_uncached(taus[i:i + 1], dv[i:i + 1], tables) for i in range(5)])
        gaussian_builds.clear()
        got = op.perline_fint(taus, dv, tables, X20, W20)
        n_jobs = len(op.plan_jobs(tables, op.node_rule(taus, X20, W20).x.size))
        assert len(gaussian_builds) == 2 * n_jobs           # once per job and distinct dv
        assert _same(got, ref)

    def test_limit_zero_disables(self):
        freq, tau = _lines()
        tables = op.build_tables(freq, 4.0)
        op.set_overlap_cache_limit(0)
        for s in (1.0, 2.0, 3.0):
            op.perline_fint(tau * s, np.array([4.0]), tables, X20, W20)
        assert op.overlap_cache_info()["entries"] == 0

    def test_calls_larger_than_the_budget_are_not_stored(self):
        freq, tau = _lines()
        tables = op.build_tables(freq, 4.0)
        op.set_overlap_cache_limit(1000)
        for s in (1.0, 2.0, 3.0):
            op.perline_fint(tau * s, np.array([4.0]), tables, X20, W20)
        assert op.overlap_cache_info()["bytes"] == 0

    def test_tables_without_token_are_not_cached(self):
        freq, tau = _lines()
        tables = op.build_tables(freq, 4.0)
        del tables["token"]
        for s in (1.0, 2.0):
            got = op.perline_fint(tau * s, np.array([4.0]), tables, X20, W20)
        assert op.overlap_cache_info()["entries"] == 0
        assert _same(got, _uncached(tau * 2.0, np.array([4.0]), tables))

    def test_clear(self):
        freq, tau = _lines()
        tables = op.build_tables(freq, 4.0)
        for s in (1.0, 2.0):
            op.perline_fint(tau * s, np.array([4.0]), tables, X20, W20)
        assert Intensity.overlap_cache_info()["entries"] > 0
        Intensity.clear_overlap_cache()
        assert Intensity.overlap_cache_info() == {
            "entries": 0, "bytes": 0, "max_bytes": op.OVERLAP_CACHE_DEFAULT_BYTES, "pending": 0}


class TestIntensity:
    def test_temperature_steps_match_the_uncached_integral(self):
        from tests.test_intensity_overlap import _make_line_list
        mll = _make_line_list("synthetic")
        temps = (500.0, 650.0, 800.0, 950.0)
        op.set_overlap_cache_limit(0)
        ref = []
        for t_kin in temps:
            fresh = Intensity(mll)
            fresh.calc_intensity(t_kin=t_kin, n_mol=1e18, dv=4.0)
            ref.append(fresh.intensity.copy())
        op.set_overlap_cache_limit(op.OVERLAP_CACHE_DEFAULT_BYTES)
        inten = Intensity(mll)
        for t_kin, want in zip(temps, ref):
            inten.calc_intensity(t_kin=t_kin, n_mol=1e18, dv=4.0)
            assert _same(inten.intensity, want)
        assert op.overlap_cache_info()["entries"] > 0

    def test_removing_molecules_frees_the_cache(self):
        from iSLAT.Modules.DataTypes.Molecule import Molecule
        from iSLAT.Modules.DataTypes.MoleculeDict import MoleculeDict
        freq, tau = _lines()
        tables = op.build_tables(freq, 4.0)
        for s in (1.0, 2.0):
            op.perline_fint(tau * s, np.array([4.0]), tables, X20, W20)
        md = MoleculeDict()
        try:
            md["A"] = object()
            del md["A"]
        finally:
            Molecule.remove_molecule_parameter_change_callback(md._on_molecule_parameter_changed)
        assert op.overlap_cache_info()["entries"] == 0


class TestOverlapPlan:
    def test_fint_is_perline_fint(self):
        freq, tau = _lines()
        plan = op.OverlapPlan(freq, 4.0, X20, W20)
        assert _same(plan.fint(tau, 4.0), _uncached(tau[None, :], np.array([4.0]), plan.tables))

    def test_default_rule_is_the_intensity_rule(self):
        plan = op.OverlapPlan(*_lines()[:1], 4.0)
        np.testing.assert_array_equal(plan.x_quad, Intensity._GAUSS_QUAD_X)

    def test_isolated_lines(self):
        freq = NU0 * (1.0 + 2000.0 * np.arange(5) / C_KMS)
        plan = op.OverlapPlan(freq, 4.0, X20, W20)
        assert plan.tables is None
        tau = np.array([0.01, 0.1, 1.0, 10.0, 100.0])
        np.testing.assert_allclose(plan.fint(tau, 4.0)[0], [plan.fint(t, 4.0)[0, 0] for t in tau])

    def test_line_opacity_adds_up_to_the_integral(self):
        freq, tau = _lines()
        plan = op.OverlapPlan(freq, 4.0, X20, W20)
        line = int(plan.tables["order"][plan.tables["buckets"][-1][1][0]])   # one of the most blended
        info = plan.line_opacity(line, tau, 4.0)
        assert line in info["neighbours"] and info["contributions"].shape[1] == info["neighbours"].size
        rule = op.node_rule(tau, X20, W20)
        fint = tau[line] * (op.escape_factor(info["tau_tot"]) @ rule.w_self)
        np.testing.assert_allclose(fint, plan.fint(tau, 4.0)[0, line], rtol=1e-6)
