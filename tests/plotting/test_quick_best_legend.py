"""Tests for the faster ``loc="best"`` legend placement in :mod:`iSLAT.Modules.Plotting.LegendStrategy`.

matplotlib's "best" search scores up to ten candidate positions against
every vertex of every line in the axes, including the parts outside the
view, and runs again for every layout pass and every draw.
:class:`QuickBestLegend` scores only the parts of the lines that can reach
the candidates (:func:`_part_near`) and reuses its answer while the
candidates and that data are unchanged.  These tests check that it picks
the same position as matplotlib, and that the search is skipped or repeated
when it should be.
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.legend import Legend
from matplotlib.path import Path
from matplotlib.transforms import Bbox

from iSLAT.Modules.Plotting.LegendStrategy import (
    QuickBestLegend,
    StandardLegend,
    _part_near,
    use_quick_best_placement,
)


# ======================================================================
# Helpers
# ======================================================================
def _spectrum_figure(seed=0):
    """A zoomable figure like the main plot's top panel: long lines with gaps, a fill, error bars, a scatter."""
    rng = np.random.default_rng(seed)
    fig, ax = plt.subplots(figsize=(12, 4), dpi=100)
    wave = np.linspace(5.0, 28.0, 12000)
    flux = 1.0 + 0.3 * np.sin(wave * 3.0) + rng.normal(0, 0.05, wave.size)
    flux[3000:3100] = np.nan  # a gap, as in the observed spectra
    ax.plot(wave, flux, label="Data")
    for k in range(4):
        model = 0.5 + 0.2 * k + 0.25 * np.cos(wave * (1.0 + k))
        ax.plot(wave, model, label=f"Model {k}")
    ax.fill_between(wave, 0, 0.4 + 0.1 * np.sin(wave), label="Sum")
    ax.errorbar(wave[::400], flux[::400], yerr=0.05, fmt="none", label="Errors")
    ax.scatter(wave[::700], flux[::700] + 0.2, s=4, label="Points")
    ax.step(wave[::50], flux[::50] - 0.5, label="Steps")
    leg = ax.legend()
    return fig, ax, leg


def _search_both_ways(fig, leg):
    """(matplotlib's position, QuickBestLegend's position) for *leg* in its current state."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    width, height = leg.get_window_extent(renderer).size
    expected = Legend._find_best_position(leg, width, height, renderer)
    leg._best_position_cache = None
    actual = QuickBestLegend._find_best_position(leg, width, height, renderer)
    return expected, actual


@pytest.fixture()
def count_searches(monkeypatch):
    """Count how often a candidate is scored (one ``Path.intersects_bbox`` round per candidate and line)."""
    calls = []
    original = Path.intersects_bbox

    def counting(self, bbox, filled=True):
        calls.append(1)
        return original(self, bbox, filled)

    monkeypatch.setattr(Path, "intersects_bbox", counting)
    return calls


# ======================================================================
# _part_near keeps what the scoring sees
# ======================================================================
class TestPartNear:
    """Inside the strip, the clipped path counts and intersects exactly like the original."""

    @staticmethod
    def _random_paths(rng):
        x = np.sort(rng.uniform(0, 100, 400))
        y = rng.uniform(0, 10, 400)
        line = np.column_stack([x, y])
        with_gaps = line.copy()
        with_gaps[rng.choice(400, 40, replace=False)] = np.nan
        with_gaps[5, 0] = np.inf
        with_gaps[200, 1] = -np.inf
        inf_beside_strip = np.array([[45.0, 5.0], [np.inf, 5.0], [70.0, 5.0], [80.0, 5.0], [np.nan, 1.0], [20.0, 2.0]])
        zigzag = np.column_stack([rng.uniform(0, 100, 60), rng.uniform(0, 10, 60)])  # long jumps across the strip
        polygon = np.vstack([line[:200], line[:200][::-1] - [0, 3], line[:1]])
        codes = np.full(len(polygon), Path.LINETO)
        codes[0], codes[-1] = Path.MOVETO, Path.CLOSEPOLY
        return [Path(line), Path(with_gaps), Path(inf_beside_strip), Path(zigzag), Path(polygon, codes)]

    @pytest.mark.parametrize("seed", range(5))
    def test_same_scores_for_boxes_inside_the_strip(self, seed):
        rng = np.random.default_rng(seed)
        x_min, x_max = 40.0, 55.0
        for path in self._random_paths(rng):
            part = _part_near(path, x_min, x_max)
            for _ in range(60):
                x0 = rng.uniform(x_min, x_max - 1)
                y0 = rng.uniform(-2, 10)
                box = Bbox.from_bounds(x0, y0, rng.uniform(0.1, x_max - x0), rng.uniform(0.1, 4))
                kept_count = 0 if part is None else box.count_contains(part.vertices)
                kept_hit = False if part is None else part.intersects_bbox(box, filled=False)
                assert kept_count == box.count_contains(path.vertices)
                assert kept_hit == path.intersects_bbox(box, filled=False)

    def test_drops_the_parts_outside(self):
        x = np.linspace(0, 100, 1001)
        part = _part_near(Path(np.column_stack([x, x])), 40.0, 50.0)
        assert part.vertices[:, 0].min() >= 39.9 - 1e-9
        assert part.vertices[:, 0].max() <= 50.1 + 1e-9

    def test_nothing_near_gives_none(self):
        x = np.linspace(0, 10, 50)
        assert _part_near(Path(np.column_stack([x, x])), 40.0, 50.0) is None

    def test_curves_are_left_alone(self):
        path = Path([[0, 0], [5, 5], [10, 0]], [Path.MOVETO, Path.CURVE3, Path.CURVE3])
        assert _part_near(path, 40.0, 50.0) is path


# ======================================================================
# Same choice as matplotlib
# ======================================================================
class TestSamePositionAsMatplotlib:
    @pytest.mark.parametrize("seed", range(3))
    def test_zoomed_windows(self, seed):
        fig, ax, leg = _spectrum_figure(seed)
        try:
            for start in np.linspace(5.0, 26.0, 15):
                for width in (0.05, 0.5, 2.0):
                    ax.set_xlim(start, start + width)
                    ax.set_ylim(0.0, 1.8)
                    expected, actual = _search_both_ways(fig, leg)
                    assert actual == expected, (start, width)
        finally:
            plt.close(fig)

    def test_full_range_and_autoscaled(self):
        fig, ax, leg = _spectrum_figure()
        try:
            ax.autoscale()
            expected, actual = _search_both_ways(fig, leg)
            assert actual == expected
        finally:
            plt.close(fig)


# ======================================================================
# Reusing the answer
# ======================================================================
class TestReuse:
    def test_drawing_again_does_not_search_again(self, count_searches):
        fig, ax, leg = _spectrum_figure()
        use_quick_best_placement(leg)
        try:
            ax.set_xlim(10.0, 11.0)
            fig.canvas.draw()
            assert count_searches
            count_searches.clear()
            fig.canvas.draw()
            fig.canvas.draw()
            assert count_searches == []
        finally:
            plt.close(fig)

    def test_new_view_searches_again(self, count_searches):
        fig, ax, leg = _spectrum_figure()
        use_quick_best_placement(leg)
        try:
            ax.set_xlim(10.0, 11.0)
            fig.canvas.draw()
            count_searches.clear()
            ax.set_xlim(12.0, 13.0)
            fig.canvas.draw()
            assert count_searches
        finally:
            plt.close(fig)

    def test_changed_data_in_view_searches_again(self, count_searches):
        fig, ax, leg = _spectrum_figure()
        use_quick_best_placement(leg)
        try:
            ax.set_xlim(10.0, 11.0)
            fig.canvas.draw()
            count_searches.clear()
            line = ax.lines[1]
            line.set_ydata(np.asarray(line.get_ydata()) + 0.3)
            fig.canvas.draw()
            assert count_searches
        finally:
            plt.close(fig)

    def test_reused_answer_is_the_one_matplotlib_gives(self):
        fig, ax, leg = _spectrum_figure()
        use_quick_best_placement(leg)
        try:
            ax.set_xlim(10.0, 11.0)
            fig.canvas.draw()
            fig.canvas.draw()  # from the cache
            renderer = fig.canvas.get_renderer()
            width, height = leg.get_window_extent(renderer).size
            assert leg._find_best_position(width, height, renderer) == \
                Legend._find_best_position(leg, width, height, renderer)
        finally:
            plt.close(fig)


# ======================================================================
# Where it is used
# ======================================================================
class TestUseQuickBestPlacement:
    def test_switches_a_plain_legend(self):
        fig, ax = plt.subplots()
        try:
            ax.plot([0, 1], [0, 1], label="a")
            leg = use_quick_best_placement(ax.legend())
            assert type(leg) is QuickBestLegend
            assert ax.get_legend() is leg
        finally:
            plt.close(fig)

    def test_none_is_passed_through(self):
        assert use_quick_best_placement(None) is None

    def test_leaves_other_legend_classes_alone(self):
        class OwnLegend(Legend):
            pass

        fig, ax = plt.subplots()
        try:
            (line,) = ax.plot([0, 1], [0, 1], label="a")
            leg = OwnLegend(ax, [line], ["a"])
            assert type(use_quick_best_placement(leg)) is OwnLegend
        finally:
            plt.close(fig)

    def test_standard_legend_uses_it(self):
        fig, ax = plt.subplots()
        try:
            ax.plot([0, 1], [0, 1], label="a")
            StandardLegend().build_legend(ax, fig, [], [])
            assert type(ax.get_legend()) is QuickBestLegend
        finally:
            plt.close(fig)
