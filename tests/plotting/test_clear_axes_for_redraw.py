"""clear_axes_for_redraw empties an axes like Axes.clear() but keeps its ticks; the lower Three Panel panels use it."""
import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from iSLAT.Modules.Plotting.ArtistTags import clear_axes_for_redraw
from iSLAT.Modules.Plotting.LineInspectionPlot import LineInspectionPlot
from iSLAT.Modules.Plotting.PopulationDiagramPlot import PopulationDiagramPlot
from tests.plotting.test_shared_property_list import _h2o_molecule


def _figure(**kw):
    fig = Figure(**kw)
    FigureCanvasAgg(fig)
    return fig


@pytest.fixture
def ax():
    fig = _figure()
    ax = fig.add_subplot()
    fig.canvas.draw()  # builds the ticks
    return ax


def _fill(ax):
    ax.plot([0, 5], [0, 10], label="line")
    ax.scatter([1, 2], [3, 4])
    ax.errorbar([1, 2], [1, 2], yerr=[0.1, 0.1])
    ax.text(1, 1, "label")
    ax.legend()
    ax.set_title("title")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_xlim(-3, 7)
    ax.set_ylim(-1, 20)


class TestClearAxesForRedraw:
    def test_empties_like_clear(self, ax):
        _fill(ax)
        clear_axes_for_redraw(ax)
        assert ax.get_children() and not ax._children
        assert ax.get_legend() is None and not ax.containers
        assert (ax.get_title(), ax.get_xlabel(), ax.get_ylabel()) == ("", "", "")
        assert ax.get_xlim() == (0, 1) and ax.get_ylim() == (0, 1)
        assert ax.get_autoscalex_on() and ax.get_autoscaley_on()

    def test_keeps_the_ticks_and_tick_machinery(self, ax):
        _fill(ax)
        ax.figure.canvas.draw()
        tick, locator, formatter = ax.xaxis.majorTicks[0], ax.xaxis.get_major_locator(), ax.yaxis.get_major_formatter()
        clear_axes_for_redraw(ax)
        assert ax.xaxis.majorTicks[0] is tick
        assert ax.xaxis.get_major_locator() is locator
        assert ax.yaxis.get_major_formatter() is formatter

    def test_new_data_autoscales_from_scratch_and_colors_restart(self, ax):
        _fill(ax)
        clear_axes_for_redraw(ax)
        line, = ax.plot([10, 11], [100, 101])
        ax.figure.canvas.draw()
        assert 10 >= ax.get_xlim()[0] >= 9.9 and 11 <= ax.get_xlim()[1] <= 11.1
        assert line.get_color() == matplotlib.rcParams["axes.prop_cycle"].by_key()["color"][0]

    def test_removed_artists_are_detached(self, ax):
        line, = ax.plot([0, 1], [0, 1])
        clear_axes_for_redraw(ax)
        assert line.axes is None  # BasePlot.clear_active_lines skips them

    def test_log_scale_falls_back_to_clear(self, ax):
        ax.plot([1, 10], [1, 100])
        ax.set_yscale("log")
        clear_axes_for_redraw(ax)
        assert ax.get_yscale() == "linear" and not ax.lines


def _same_render(a, b):
    a.figure.canvas.draw()
    b.figure.canvas.draw()
    return np.array_equal(np.asarray(a.figure.canvas.buffer_rgba()), np.asarray(b.figure.canvas.buffer_rgba()))


class TestLineInspectionRedraw:
    @staticmethod
    def _plot(ax, flux_scale=1.0):
        wave = np.linspace(10, 11, 200)
        flux = flux_scale * np.exp(-((wave - 10.5) / 0.05) ** 2)
        return LineInspectionPlot(wave, flux, 10.2, 10.8, ax=ax)

    def test_redraw_keeps_the_ticks_and_matches_a_fresh_axes(self):
        fig = _figure(figsize=(4, 3))
        ax = fig.add_subplot()
        self._plot(ax, flux_scale=3.0).generate_plot()
        fig.canvas.draw()
        tick = ax.yaxis.majorTicks[0]
        self._plot(ax).generate_plot()
        assert ax.yaxis.majorTicks[0] is tick

        fresh = _figure(figsize=(4, 3)).add_subplot()
        self._plot(fresh).generate_plot()
        assert _same_render(ax, fresh)


class TestPopulationDiagramRedraw:
    @staticmethod
    def _pdp(ax):
        return PopulationDiagramPlot(_h2o_molecule(), ax=ax)

    def test_redraw_keeps_the_ticks(self):
        ax = _figure().add_subplot()
        pdp = self._pdp(ax)
        pdp.generate_plot()  # first draw clears: the axes' state is unknown
        ax.figure.canvas.draw()
        tick = ax.xaxis.majorTicks[0]
        pdp.generate_plot()
        assert ax.xaxis.majorTicks[0] is tick
        assert ax.get_title() == "H2O Population diagram" and ax.collections

    def test_after_a_category_axis_the_axes_is_cleared(self):
        ax = _figure().add_subplot()
        pdp = self._pdp(ax)
        pdp.set_axes(x_prop="lev_up", y_prop="rd_yax")  # rotated category tick labels
        ax.figure.canvas.draw()
        tick = ax.xaxis.majorTicks[0]
        pdp.set_axes(x_prop="eu", y_prop="rd_yax")
        assert ax.xaxis.majorTicks[0] is not tick
        ax.figure.canvas.draw()
        assert all(label.get_rotation() == 0 for label in ax.get_xticklabels())

    def test_redraw_matches_a_fresh_axes(self):
        ax = _figure().add_subplot()
        pdp = self._pdp(ax)
        pdp.generate_plot()
        pdp.generate_plot()
        fresh = _figure().add_subplot()
        self._pdp(fresh).generate_plot()
        assert _same_render(ax, fresh)
