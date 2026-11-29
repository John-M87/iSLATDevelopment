# -*- coding: utf-8 -*-
"""Main-plot Y-axis auto-scale / manual limits and observed-data visibility."""

import matplotlib

matplotlib.use("Agg")

from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
from matplotlib.figure import Figure  # not pyplot-managed: no open-figure warnings


def _make_controller(ax=None):
    """Build an iSLATPlot without running its Tk-heavy constructor.

    Imported lazily (like the view tests do) so collecting this module does
    not pull in the Tk-backed GUI stack before other plotting tests run.
    """
    from iSLAT.Modules.Plotting.MainPlot import iSLATPlot
    pm = iSLATPlot.__new__(iSLATPlot)
    wave = np.linspace(5.0, 10.0, 101)
    flux = np.where(wave < 7.5, 1.0, 4.0)  # left half 1 Jy, right half 4 Jy
    pm.islat = SimpleNamespace(wave_data=wave, flux_data=flux, display_range=(5.0, 10.0))
    pm.ax1 = ax if ax is not None else Figure().add_subplot(111)
    pm.ax1.set_xlim(5.0, 10.0)
    pm.canvas = MagicMock()
    pm.control_bus = None
    # The controller delegates the Y policy to the active view, so use the
    # real three-panel view (it only stores the controller and reads ax1).
    from iSLAT.Modules.Plotting.ThreePanelView import ThreePanelView
    pm.active_view = ThreePanelView(pm)
    pm.toggle_state = {
        "atomic_lines": False, "saved_lines": False, "summed": True, "legend": True,
        "show_residuals": False, "data_density": False, "current_selection": None,
        "y_autoscale": True, "y_limits": None, "observed": True,
    }
    return pm


class TestYAutoscale:
    def test_autoscale_fits_data_in_xrange(self):
        pm = _make_controller()
        pm.ax1.set_xlim(5.0, 7.0)  # only the 1 Jy half is in view
        assert pm.apply_y_limits(autoscale_now=True) is True
        lo, hi = pm.ax1.get_ylim()
        assert lo == pytest.approx(1.0)
        assert hi == pytest.approx(1.0 + 1.0 / 8)

    def test_autoscale_not_now_leaves_axis_alone(self):
        pm = _make_controller()
        pm.ax1.set_ylim(-3.0, 3.0)
        assert pm.apply_y_limits(autoscale_now=False) is False
        assert pm.ax1.get_ylim() == (-3.0, 3.0)

    def test_match_display_range_uses_policy(self):
        pm = _make_controller()
        pm.match_display_range(match_y=True)
        assert pm.ax1.get_ylim()[1] == pytest.approx(4.5)
        pm.set_y_limits(0.0, 2.0)
        pm.match_display_range(match_y=True)
        assert pm.ax1.get_ylim() == (0.0, 2.0)


class TestManualYLimits:
    def test_set_y_limits_pins_axis_and_disables_autoscale(self):
        pm = _make_controller()
        pm.set_y_limits(ymin=-1.0, ymax=10.0)
        assert pm.y_autoscale_toggle is False
        assert pm.toggle_state["y_limits"] == (-1.0, 10.0)
        assert pm.ax1.get_ylim() == (-1.0, 10.0)
        pm.canvas.draw_idle.assert_called()

    def test_single_bound_keeps_other(self):
        pm = _make_controller()
        pm.ax1.set_ylim(0.0, 5.0)
        pm.set_y_limits(ymax=7.0)
        assert pm.ax1.get_ylim() == (0.0, 7.0)
        pm.set_y_limits(ymin=1.0)
        assert pm.ax1.get_ylim() == (1.0, 7.0)

    def test_reversed_or_nonfinite_bounds_ignored(self):
        pm = _make_controller()
        pm.ax1.set_ylim(0.0, 5.0)
        pm.set_y_limits(ymin=9.0, ymax=1.0)
        assert pm.ax1.get_ylim() == (0.0, 5.0)
        assert pm.y_autoscale_toggle is True
        pm.set_y_limits(ymax=float("nan"))
        assert pm.ax1.get_ylim() == (0.0, 5.0)

    def test_manual_limits_survive_autoscale_requests(self):
        pm = _make_controller()
        pm.set_y_limits(0.0, 2.0)
        assert pm.apply_y_limits(autoscale_now=True) is True
        assert pm.ax1.get_ylim() == (0.0, 2.0)

    def test_disabling_autoscale_freezes_current_limits(self):
        pm = _make_controller()
        pm.ax1.set_ylim(0.25, 0.75)
        pm.set_y_autoscale(False)
        assert pm.toggle_state["y_limits"] == (0.25, 0.75)
        assert pm.ax1.get_ylim() == (0.25, 0.75)

    def test_reenabling_autoscale_refits(self):
        pm = _make_controller()
        pm.set_y_limits(0.0, 2.0)
        pm.set_y_autoscale(True)
        assert pm.y_autoscale_toggle is True
        assert pm.ax1.get_ylim()[1] == pytest.approx(4.5)

    def test_toggle_flips(self):
        pm = _make_controller()
        pm.toggle_y_autoscale()
        assert pm.y_autoscale_toggle is False
        pm.toggle_y_autoscale()
        assert pm.y_autoscale_toggle is True


class TestObservedToggle:
    def test_controller_flips_and_delegates(self):
        pm = _make_controller()
        pm.active_view = MagicMock()
        pm.toggle_observed_data()
        assert pm.observed_toggle is False
        pm.active_view.toggle_observed_data.assert_called_with(False)
        pm.toggle_observed_data(True)
        assert pm.observed_toggle is True
        pm.active_view.toggle_observed_data.assert_called_with(True)

    @staticmethod
    def _view_with_observed_line():
        from iSLAT.Modules.Plotting.ThreePanelView import ThreePanelView
        fig = Figure()
        ax1, ax2, ax3 = (fig.add_subplot(3, 1, i) for i in (1, 2, 3))
        (obs,) = ax1.plot([1, 2], [1, 2])
        obs._islat_observed = True
        (model,) = ax1.plot([1, 2], [2, 3])
        model._molecule_name = "m"
        pm = MagicMock()
        pm.ax1, pm.ax2, pm.ax3 = ax1, ax2, ax3
        pm.toggle_state = {"observed": True, "y_autoscale": True, "summed": True, "legend": True}
        pm.control_bus = None
        view = ThreePanelView(pm)
        return view, obs, model, pm

    def test_view_hides_only_observed_artists(self):
        view, obs, model, _pm = self._view_with_observed_line()
        view.toggle_observed_data(False)
        assert obs.get_visible() is False
        assert model.get_visible() is True
        view.toggle_observed_data(True)
        assert obs.get_visible() is True

    def test_sync_toggle_state_applies_observed_flag(self):
        view, obs, _model, pm = self._view_with_observed_line()
        pm.toggle_state.update({"atomic_lines": False, "saved_lines": False, "observed": False})
        view.sync_toggle_state(pm.toggle_state)
        assert obs.get_visible() is False

    def test_reapply_after_rerender_restores_observed_and_manual_y(self):
        view, obs, _model, pm = self._view_with_observed_line()
        pm.toggle_state.update({"observed": False, "y_autoscale": False, "y_limits": (0.0, 2.0)})
        view.ax1.set_ylim(-3.0, 3.0)
        view._reapply_display_state(pm.toggle_state)
        assert obs.get_visible() is False
        assert view.ax1.get_ylim() == (0.0, 2.0)

    def test_reapply_skips_y_when_autoscaling(self):
        view, _obs, _model, pm = self._view_with_observed_line()
        view.ax1.set_ylim(-3.0, 3.0)
        view._reapply_display_state(pm.toggle_state)
        assert view.ax1.get_ylim() == (-3.0, 3.0)


class TestControllerFallbackWithoutView:
    def test_policy_applies_to_ax1_when_no_view(self):
        pm = _make_controller()
        pm.active_view = None
        pm.ax1.set_xlim(5.0, 7.0)
        assert pm.apply_y_limits(autoscale_now=True) is True
        assert pm.ax1.get_ylim()[0] == pytest.approx(1.0)
        pm.set_y_limits(0.0, 3.0)
        assert pm.ax1.get_ylim() == (0.0, 3.0)
        assert pm.get_y_limits() == (0.0, 3.0)


class TestFullSpectrumViewInheritsPolicy:
    """The same toggle_state drives the full-spectrum view through the shared base."""

    @staticmethod
    def _make_view():
        from iSLAT.Modules.Plotting.FullSpectrumPlot import FullSpectrumPlot
        from iSLAT.Modules.Plotting.FullSpectrumView import FullSpectrumView
        wave = np.linspace(5.0, 11.0, 300)
        flux = np.where(wave < 8.0, 1.0, 4.0)
        pm = MagicMock()
        pm.islat.wave_data_original = wave
        pm.islat.flux_data = flux
        pm.islat.wave_data = wave
        pm.toggle_state = {"atomic_lines": False, "saved_lines": False, "summed": True,
                           "legend": True, "observed": True, "y_autoscale": True, "y_limits": None}
        pm.control_bus = None
        view = FullSpectrumView(pm)
        plot = FullSpectrumPlot(wave_data=wave, flux_data=flux, n_panels=3)
        plot.generate_plot()
        view._plot = plot
        view._initialised = True
        view._canvas = MagicMock()
        return view, plot, pm

    def test_y_axes_are_the_spectrum_panels(self):
        view, plot, _pm = self._make_view()
        assert list(view._iter_y_axes()) == list(plot.subplots.values())
        assert len(list(view._iter_observed_axes())) == 3

    def test_manual_limits_pin_every_panel(self):
        view, plot, _pm = self._make_view()
        assert view.apply_y_limits({"y_autoscale": False, "y_limits": (0.0, 9.0)}) is True
        assert all(ax.get_ylim() == (0.0, 9.0) for ax in plot.subplots.values())
        assert view.get_y_limits() == (0.0, 9.0)

    def test_autoscale_restores_layout_limits(self):
        view, plot, _pm = self._make_view()
        expected = plot._compute_panel_ylims(ylim_fn=plot._spectrum_ylim_fn)
        view.apply_y_limits({"y_autoscale": False, "y_limits": (0.0, 9.0)})
        assert view.apply_y_limits({"y_autoscale": True, "y_limits": (0.0, 9.0)}, autoscale_now=True) is True
        for idx, ax in plot.subplots.items():
            assert ax.get_ylim() == pytest.approx(expected[idx])

    def test_autoscale_not_now_leaves_panels_alone(self):
        view, plot, _pm = self._make_view()
        view.apply_y_limits({"y_autoscale": False, "y_limits": (0.0, 9.0)})
        assert view.apply_y_limits({"y_autoscale": True, "y_limits": None}, autoscale_now=False) is False
        assert all(ax.get_ylim() == (0.0, 9.0) for ax in plot.subplots.values())

    def test_observed_toggle_hides_every_panel(self):
        view, plot, _pm = self._make_view()
        observed = [l for ax in plot.subplots.values() for l in ax.lines if hasattr(l, "_islat_observed")]
        assert len(observed) == 3
        view.toggle_observed_data(False)
        assert all(not l.get_visible() for l in observed)
        view._canvas.draw_idle.assert_called()
        view.toggle_observed_data(True)
        assert all(l.get_visible() for l in observed)

    def test_sync_toggle_state_reapplies_both(self):
        view, plot, pm = self._make_view()
        pm.toggle_state.update({"observed": False, "y_autoscale": False, "y_limits": (0.0, 9.0)})
        view.sync_toggle_state(pm.toggle_state)
        observed = [l for ax in plot.subplots.values() for l in ax.lines if hasattr(l, "_islat_observed")]
        assert all(not l.get_visible() for l in observed)
        assert all(ax.get_ylim() == (0.0, 9.0) for ax in plot.subplots.values())

    def test_controller_delegates_to_full_spectrum_view(self):
        view, plot, pm = self._make_view()
        ctrl = _make_controller()
        ctrl.active_view = view
        ctrl.set_y_limits(0.0, 9.0)
        assert all(ax.get_ylim() == (0.0, 9.0) for ax in plot.subplots.values())
        assert ctrl.get_y_limits() == (0.0, 9.0)
        view._canvas.draw_idle.assert_called()
        ctrl.set_y_autoscale(True)
        expected = plot._compute_panel_ylims(ylim_fn=plot._spectrum_ylim_fn)
        for idx, ax in plot.subplots.items():
            assert ax.get_ylim() == pytest.approx(expected[idx])


class TestViewsWithoutSpectrumAreNoOps:
    def test_population_diagram_view_ignores_policy(self):
        from iSLAT.Modules.Plotting.PopulationDiagramView import PopulationDiagramView
        pm = MagicMock()
        pm.toggle_state = {}
        view = PopulationDiagramView(pm)
        assert view.apply_y_limits({"y_autoscale": False, "y_limits": (0.0, 1.0)}) is False
        assert view.get_y_limits() is None
        view.toggle_observed_data(False)  # must not raise or draw


class TestLineInspectionViewInheritsPolicy:
    """The dedicated line-inspection view participates through the same hooks."""

    @staticmethod
    def _make_view(selection=(6.0, 8.0)):
        from iSLAT.Modules.Plotting.LineInspectionView import LineInspectionView
        wave = np.linspace(5.0, 11.0, 300)
        flux = np.where(wave < 7.0, 1.0, 4.0)
        pm = MagicMock()
        pm.islat = SimpleNamespace(wave_data=wave, flux_data=flux, error_data=None,
                                   active_molecule=None, molecules_dict=None)
        pm.theme = {}
        pm.summed_toggle = False
        pm.toggle_state = {"summed": False, "observed": True, "y_autoscale": True,
                           "y_limits": None, "current_selection": selection}
        pm.control_bus = None
        view = LineInspectionView(pm)
        view._current_selection = selection
        view._build_plot()
        view._initialised = True
        view._canvas = MagicMock()
        return view, pm

    @staticmethod
    def _observed(view):
        return [l for l in view._plot.ax.lines if hasattr(l, "_islat_observed")]

    def test_observed_artists_are_tagged_and_hooks_yield_axes(self):
        view, _pm = self._make_view()
        assert list(view._iter_y_axes()) == [view._plot.ax]
        assert list(view._iter_observed_axes()) == [view._plot.ax]
        assert self._observed(view)

    def test_observed_toggle(self):
        view, _pm = self._make_view()
        view.toggle_observed_data(False)
        assert all(not l.get_visible() for l in self._observed(view))
        view._canvas.draw_idle.assert_called()

    def test_manual_limits_pin_axis(self):
        view, _pm = self._make_view()
        assert view.apply_y_limits({"y_autoscale": False, "y_limits": (0.0, 9.0)}) is True
        assert view._plot.ax.get_ylim() == (0.0, 9.0)
        assert view.get_y_limits() == (0.0, 9.0)

    def test_rebuild_keeps_hidden_observed_and_manual_limits(self):
        view, pm = self._make_view()
        pm.toggle_state.update({"observed": False, "y_autoscale": False, "y_limits": (0.0, 9.0)})
        view.on_selection(6.5, 7.5)  # rebuilds the figure from scratch
        assert all(not l.get_visible() for l in self._observed(view))
        assert view._plot.ax.get_ylim() == (0.0, 9.0)

    def test_autoscale_restores_plot_layout(self):
        view, pm = self._make_view()
        natural = view._plot.ax.get_ylim()
        view.apply_y_limits({"y_autoscale": False, "y_limits": (0.0, 9.0)})
        assert view.apply_y_limits(pm.toggle_state, autoscale_now=True) is True
        assert view._plot.ax.get_ylim() == pytest.approx(natural)

    def test_placeholder_without_selection_is_noop(self):
        view, _pm = self._make_view(selection=None)
        assert view.get_y_limits() is None
        view.toggle_observed_data(False)  # nothing to hide, must not raise


class TestCenterViewUsesActiveViewRange:
    @staticmethod
    def _handler(view):
        from iSLAT.Modules.GUI.InteractionHandler import InteractionHandler
        h = InteractionHandler.__new__(InteractionHandler)
        h.plot_manager = SimpleNamespace(active_view=view)
        h.islat = SimpleNamespace(display_range=None)
        h.ax1 = Figure().add_subplot(111)
        h.ax1.set_xlim(5.0, 10.0)
        return h

    def test_view_with_display_range_binding_wins(self):
        h = self._handler(SimpleNamespace(_get_display_range=lambda: (6.0, 8.0)))
        assert h._get_active_plot_range() == (6.0, 8.0)

    def test_empty_binding_falls_back_to_main_axes(self):
        h = self._handler(SimpleNamespace(_get_display_range=lambda: (0.0, 0.0)))
        assert h._get_active_plot_range() == (5.0, 10.0)

    def test_view_without_binding_uses_main_axes(self):
        h = self._handler(SimpleNamespace())
        assert h._get_active_plot_range() == (5.0, 10.0)


class TestLineInspectionViewPickSurvivesRebuild:
    """Clicking line markers must keep working after the figure is rebuilt."""

    class _FakeCanvas:
        def __init__(self, fig, master=None):
            self.figure = fig
            self.connections = []

        def mpl_connect(self, name, cb):
            self.connections.append((name, cb))
            return len(self.connections)

        def mpl_disconnect(self, cid):
            pass

        def get_tk_widget(self):
            return MagicMock()

        def draw_idle(self):
            pass

    def _make_view(self, monkeypatch):
        import importlib
        # The package re-exports classes under their module names, so go via importlib.
        canvas_mixin = importlib.import_module("iSLAT.Modules.Plotting.OwnedCanvasMixin")
        monkeypatch.setattr(canvas_mixin, "_FigureCanvasTkAgg", self._FakeCanvas)
        view, pm = TestLineInspectionViewInheritsPolicy._make_view()
        view._canvas = None
        view._parent_frame = object()
        return view

    @staticmethod
    def _pick_handlers(canvas):
        return [cb for name, cb in canvas.connections if name == "pick_event"]

    def test_pick_stays_connected_when_redrawn_on_the_same_canvas(self, monkeypatch):
        view = self._make_view(monkeypatch)
        view._ensure_canvas()
        view._connect_pick_event()
        canvas = view._canvas
        assert self._pick_handlers(canvas) == [view._on_pick_line]

        view.on_selection(6.5, 7.5)       # redraws into the same figure and canvas
        view.update_model_plot()          # and again
        assert view._canvas is canvas
        assert self._pick_handlers(canvas) == [view._on_pick_line]

    def test_pick_reconnected_on_a_new_canvas(self, monkeypatch):
        view = self._make_view(monkeypatch)
        view._ensure_canvas()
        view._connect_pick_event()
        first = view._canvas

        view._fig = Figure()              # a replaced figure gets a new canvas
        view._ensure_canvas()
        second = view._canvas
        assert second is not first
        assert self._pick_handlers(second) == [view._on_pick_line]

    def test_pick_not_duplicated_when_canvas_unchanged(self, monkeypatch):
        view = self._make_view(monkeypatch)
        view._ensure_canvas()
        view._connect_pick_event()
        view._connect_pick_event()
        view._ensure_canvas()             # same figure -> same canvas
        assert len(self._pick_handlers(view._canvas)) == 1


class TestModelFluxAutoscale:
    """Auto-scale can fit the drawn model instead of the observed data."""

    @staticmethod
    def _axes_with_model():
        ax = Figure().add_subplot(111)
        ax.set_xlim(5.0, 10.0)
        (data,) = ax.plot([5, 7, 9], [50.0, 60.0, 70.0])          # untagged: observed data
        data._islat_observed = True
        (mol,) = ax.plot([5, 6, 7, 8, 9], [0.0, 2.0, 1.0, 0.5, 0.0])
        mol._molecule_name = "CO"
        (hidden,) = ax.plot([5, 9], [100.0, 100.0]); hidden._molecule_name = "H2O"; hidden.set_visible(False)
        fill = ax.fill_between([5, 6, 7, 8, 9], 0, [0.0, 3.0, 1.0, 0.5, 0.0]); fill._islat_summed = True
        return ax, mol, fill

    def test_fits_visible_model_lines_and_summed_fill(self):
        from iSLAT.Modules.Plotting.PlotView import fit_y_limits_to_model
        ax, _mol, _fill = self._axes_with_model()
        lo, hi = fit_y_limits_to_model(ax)
        assert lo == pytest.approx(0.0)
        assert hi == pytest.approx(3.0 + 3.0 / 8)      # summed peak wins; data and hidden line ignored

    def test_respects_xrange(self):
        from iSLAT.Modules.Plotting.PlotView import fit_y_limits_to_model
        ax, _mol, fill = self._axes_with_model()
        fill.set_visible(False)
        ax.set_xlim(7.5, 10.0)                            # only the 0.5 and 0.0 samples remain
        lo, hi = fit_y_limits_to_model(ax)
        assert hi == pytest.approx(0.5 + 0.5 / 8)

    def test_none_without_drawn_model(self):
        from iSLAT.Modules.Plotting.PlotView import fit_y_limits_to_model
        ax = Figure().add_subplot(111)
        ax.plot([1, 2], [1, 2])
        assert fit_y_limits_to_model(ax) is None

    def test_view_picks_source_from_toggle_state(self):
        from iSLAT.Modules.Plotting.ThreePanelView import ThreePanelView
        ax, _mol, _fill = self._axes_with_model()
        pm = MagicMock()
        pm.ax1 = ax
        pm.islat = SimpleNamespace(wave_data=np.array([5.0, 7.0, 9.0]), flux_data=np.array([50.0, 60.0, 70.0]))
        pm.toggle_state = {"y_autoscale": True, "y_autoscale_source": "model", "y_limits": None}
        view = ThreePanelView(pm)
        assert view._autoscaled_y_limits_for(ax)[1] == pytest.approx(3.0 + 3.0 / 8)
        pm.toggle_state["y_autoscale_source"] = "data"
        assert view._autoscaled_y_limits_for(ax)[1] == pytest.approx(70.0 + 70.0 / 8)

    def test_model_source_falls_back_to_data_without_model(self):
        from iSLAT.Modules.Plotting.ThreePanelView import ThreePanelView
        ax = Figure().add_subplot(111); ax.set_xlim(5.0, 10.0)
        pm = MagicMock(); pm.ax1 = ax
        pm.islat = SimpleNamespace(wave_data=np.array([5.0, 9.0]), flux_data=np.array([1.0, 4.0]))
        pm.toggle_state = {"y_autoscale_source": "model"}
        assert ThreePanelView(pm)._autoscaled_y_limits_for(ax)[1] == pytest.approx(4.5)

    def test_controller_source_setter_refits_when_autoscaling(self):
        pm = _make_controller()
        (mol,) = pm.ax1.plot([5, 7, 9], [0.0, 10.0, 0.0]); mol._molecule_name = "CO"
        pm.set_y_autoscale_source("model")
        assert pm.y_autoscale_source == "model"
        assert pm.ax1.get_ylim()[1] == pytest.approx(10.0 + 10.0 / 8)
        pm.set_y_autoscale_source("data")
        assert pm.ax1.get_ylim()[1] == pytest.approx(4.5)
        pm.set_y_autoscale_source("garbage")
        assert pm.y_autoscale_source == "data"

    def test_source_change_does_not_touch_manual_limits(self):
        pm = _make_controller()
        pm.set_y_limits(0.0, 2.0)
        pm.set_y_autoscale_source("model")
        assert pm.ax1.get_ylim() == (0.0, 2.0)
        assert pm.y_autoscale_toggle is False


class TestFullSpectrumLayoutChangesKeepToggleState:
    def test_panel_count_change_keeps_observed_hidden_and_manual_limits(self):
        view, plot, pm = TestFullSpectrumViewInheritsPolicy._make_view()
        pm.toggle_state.update({"observed": False, "y_autoscale": False, "y_limits": (0.0, 9.0)})
        pm.legend_toggle = True
        view.sync_toggle_state(pm.toggle_state)
        view._set_n_panels(2)
        assert len(plot.subplots) == 2
        observed = [l for ax in plot.subplots.values() for l in ax.lines if hasattr(l, "_islat_observed")]
        assert observed and all(not l.get_visible() for l in observed)
        assert all(ax.get_ylim() == (0.0, 9.0) for ax in plot.subplots.values())

    def test_display_range_change_keeps_observed_hidden(self):
        view, plot, pm = TestFullSpectrumViewInheritsPolicy._make_view()
        pm.toggle_state.update({"observed": False})
        pm.legend_toggle = True
        view._set_display_range(6.0, 10.0)
        observed = [l for ax in plot.subplots.values() for l in ax.lines if hasattr(l, "_islat_observed")]
        assert observed and all(not l.get_visible() for l in observed)

    def test_model_source_fits_each_panel_to_its_model(self):
        view, plot, pm = TestFullSpectrumViewInheritsPolicy._make_view()
        pm.toggle_state.update({"y_autoscale": True, "y_autoscale_source": "model"})
        for idx, ax in plot.subplots.items():
            x0, x1 = ax.get_xlim()
            (mol,) = ax.plot([x0, (x0 + x1) / 2, x1], [0.0, float(idx + 1), 0.0]); mol._molecule_name = "CO"
        assert view.apply_y_limits(pm.toggle_state, autoscale_now=True) is True
        for idx, ax in plot.subplots.items():
            assert ax.get_ylim()[1] == pytest.approx((idx + 1) * (1 + 1 / 8))


class TestFullSpectrumModelAutoscaleSurvivesRerender:
    """Every full-spectrum re-render resets the panels to the data rule; model mode must refit on top."""

    MODEL_PEAK = 0.2   # well below the 1-4 Jy observed flux, so the two rules differ

    @classmethod
    def _make_view(cls, source="model"):
        view, plot, pm = TestFullSpectrumViewInheritsPolicy._make_view()
        wave = plot.wave_data
        model = cls.MODEL_PEAK * np.exp(-0.5 * ((wave - 8.0) / 2.0) ** 2)
        plot._build_mol_cache = lambda: ([(wave, model, "#f00", "CO", "CO")], ["CO"], ["#f00"])
        pm.legend_toggle = True
        pm.toggle_state.update({"y_autoscale": True, "y_autoscale_source": source})
        return view, plot, pm, wave, model

    @staticmethod
    def _model_tops(plot, wave, model):
        tops = {}
        for idx, ax in plot.subplots.items():
            x0, x1 = ax.get_xlim()
            sel = (wave >= x0) & (wave <= x1)
            tops[idx] = float(model[sel].max()) * (1 + 1 / 8)
        return tops

    def _assert_fit_to_model(self, plot, wave, model):
        for idx, top in self._model_tops(plot, wave, model).items():
            assert plot.subplots[idx].get_ylim()[1] == pytest.approx(top, rel=1e-6)

    def test_layout_regeneration_refits_to_model(self):
        view, plot, _pm, wave, model = self._make_view()
        view._regenerate_layout()
        self._assert_fit_to_model(plot, wave, model)

    def test_inplace_model_update_refits_to_model(self):
        view, plot, pm, wave, model = self._make_view()
        plot.update_panels_inplace()
        view._reapply_display_state(pm.toggle_state)
        self._assert_fit_to_model(plot, wave, model)

    def test_panel_count_change_refits_to_model(self):
        view, plot, _pm, wave, model = self._make_view()
        view._set_n_panels(2)
        assert len(plot.subplots) == 2
        self._assert_fit_to_model(plot, wave, model)

    def test_data_source_keeps_layout_limits(self):
        view, plot, _pm, _wave, _model = self._make_view(source="data")
        view._regenerate_layout()
        expected = plot._compute_panel_ylims(ylim_fn=plot._spectrum_ylim_fn)
        for idx, ax in plot.subplots.items():
            assert ax.get_ylim() == pytest.approx(expected[idx])

    def test_manual_limits_win_over_model_source(self):
        view, plot, pm, _wave, _model = self._make_view()
        pm.toggle_state.update({"y_autoscale": False, "y_limits": (0.0, 9.0)})
        view._regenerate_layout()
        assert all(ax.get_ylim() == (0.0, 9.0) for ax in plot.subplots.values())


# ======================================================================
# Y axis synced to the observed data's min / max
# ======================================================================
FLAT_ONE = (0.95, 1.05)    # a flat 1 Jy selection, widened by 5 %
FLAT_FOUR = (3.8, 4.2)     # a flat 4 Jy selection, widened by 5 %


class TestDataYRangeHelpers:
    WAVE = 5.0 + 0.5 * np.arange(11)    # 5.0 .. 10.0, exactly representable
    FLUX = WAVE.copy()                  # flux equals wavelength

    def test_normalize_scope(self):
        from iSLAT.Modules.Plotting.PlotView import normalize_y_data_sync
        assert normalize_y_data_sync("Global") == "global"
        assert normalize_y_data_sync(" panel ") == "panel"
        assert normalize_y_data_sync("view") == "view"
        assert normalize_y_data_sync("off") is None
        assert normalize_y_data_sync(None) is None
        assert normalize_y_data_sync("garbage") is None

    def test_global_is_exact_min_max_ignoring_nan(self):
        from iSLAT.Modules.Plotting.PlotView import data_y_range
        flux = self.FLUX.copy()
        flux[0] = np.nan
        assert data_y_range(self.WAVE, flux) == (5.5, 10.0)   # no headroom added

    def test_ranges_select_points_in_any_range(self):
        from iSLAT.Modules.Plotting.PlotView import data_y_range
        assert data_y_range(self.WAVE, self.FLUX, [(6.0, 7.0)]) == (6.0, 7.0)
        assert data_y_range(self.WAVE, self.FLUX, [(9.0, 8.0)]) == (8.0, 9.0)   # reversed pair
        assert data_y_range(self.WAVE, self.FLUX, [(5.0, 5.5), (9.5, 10.0)]) == (5.0, 10.0)

    def test_flat_selection_is_widened(self):
        from iSLAT.Modules.Plotting.PlotView import data_y_range
        assert data_y_range(self.WAVE, self.FLUX, [(6.9, 7.1)]) == pytest.approx((6.65, 7.35))
        assert data_y_range([1.0, 2.0], [0.0, 0.0]) == pytest.approx((-0.05, 0.05))

    def test_none_without_usable_data(self):
        from iSLAT.Modules.Plotting.PlotView import data_y_range
        assert data_y_range(self.WAVE, None) is None
        assert data_y_range(self.WAVE, np.full(11, np.nan)) is None
        assert data_y_range(self.WAVE, self.FLUX, [(20.0, 30.0)]) is None
        assert data_y_range(None, self.FLUX, [(5.0, 6.0)]) is None
        assert data_y_range(self.WAVE[:5], self.FLUX, [(5.0, 6.0)]) is None   # mismatched lengths

    def test_synced_limits_per_scope(self):
        from iSLAT.Modules.Plotting.PlotView import data_synced_y_limits
        fig = Figure()
        ax_a, ax_b = fig.add_subplot(211), fig.add_subplot(212)
        ax_a.set_xlim(5.0, 6.0)
        ax_b.set_xlim(8.0, 9.0)
        axes = [ax_a, ax_b]
        assert data_synced_y_limits(axes, self.WAVE, self.FLUX, "panel") == [(5.0, 6.0), (8.0, 9.0)]
        assert data_synced_y_limits(axes, self.WAVE, self.FLUX, "view") == [(5.0, 9.0)] * 2
        assert data_synced_y_limits(axes, self.WAVE, self.FLUX, "global") == [(5.0, 10.0)] * 2
        assert data_synced_y_limits(axes, self.WAVE, self.FLUX, None) == [None, None]
        assert data_synced_y_limits([], self.WAVE, self.FLUX, "global") == []


class TestControllerYDataSync:
    """Three Panel view (ax1 only): flux is 1 Jy below 7.5 um and 4 Jy above."""

    def test_global_ignores_xrange(self):
        pm = _make_controller()
        pm.ax1.set_xlim(5.0, 7.0)
        pm.set_y_data_sync("global")
        assert pm.y_data_sync == "global"
        assert pm.ax1.get_ylim() == (1.0, 4.0)
        pm.canvas.draw_idle.assert_called()

    def test_view_fits_visible_range_exactly(self):
        pm = _make_controller()
        pm.ax1.set_xlim(5.0, 7.0)
        pm.set_y_data_sync("view")
        assert pm.ax1.get_ylim() == pytest.approx(FLAT_ONE)
        pm.ax1.set_xlim(7.0, 9.0)
        pm.match_display_range(match_y=True)       # panning re-fits like auto-scale does
        assert pm.ax1.get_ylim() == (1.0, 4.0)

    def test_panel_equals_view_for_single_axis(self):
        pm = _make_controller()
        pm.ax1.set_xlim(8.0, 10.0)
        pm.set_y_data_sync("panel")
        assert pm.ax1.get_ylim() == pytest.approx(FLAT_FOUR)
        assert pm.y_axis_count() == 1
        assert pm.get_data_y_range("panel") == pytest.approx(FLAT_FOUR)

    def test_sync_turns_autoscale_on_and_model_source_off(self):
        pm = _make_controller()
        pm.set_y_limits(0.0, 2.0)
        pm.toggle_state["y_autoscale_source"] = "model"
        pm.set_y_data_sync("global")
        assert pm.y_autoscale_toggle is True
        assert pm.y_autoscale_source == "data"
        assert pm.ax1.get_ylim() == (1.0, 4.0)

    def test_model_source_turns_sync_off(self):
        pm = _make_controller()
        pm.set_y_data_sync("global")
        pm.set_y_autoscale_source("model")
        assert pm.y_data_sync is None
        pm.set_y_data_sync("view")
        pm.set_y_autoscale_source("data")          # leaving the model source keeps sync
        assert pm.y_data_sync == "view"

    def test_off_restores_normal_autoscale(self):
        pm = _make_controller()
        pm.set_y_data_sync("global")
        pm.set_y_data_sync(None)
        assert pm.y_data_sync is None
        assert pm.ax1.get_ylim()[1] == pytest.approx(4.5)   # data rule: max + max / 8
        pm.set_y_data_sync("global")
        pm.set_y_data_sync("off")
        assert pm.toggle_state["y_data_sync"] is None

    def test_manual_limits_win_and_autoscale_resumes_sync(self):
        pm = _make_controller()
        pm.set_y_data_sync("global")
        pm.set_y_limits(0.0, 9.0)
        assert pm.ax1.get_ylim() == (0.0, 9.0)
        assert pm.apply_y_limits(autoscale_now=True) is True
        assert pm.ax1.get_ylim() == (0.0, 9.0)
        pm.set_y_autoscale(True)
        assert pm.ax1.get_ylim() == (1.0, 4.0)

    def test_off_while_manual_keeps_manual_limits(self):
        pm = _make_controller()
        pm.set_y_limits(0.0, 9.0)
        pm.set_y_data_sync(None)
        assert pm.ax1.get_ylim() == (0.0, 9.0)
        assert pm.y_autoscale_toggle is False

    def test_reapplied_after_rerender(self):
        pm = _make_controller()
        pm.ax2 = Figure().add_subplot(111)          # wavelength markers also go on ax2
        pm.set_y_data_sync("global")
        pm.ax1.set_ylim(-3.0, 3.0)                 # a re-render picked its own limits
        pm.active_view._reapply_display_state(pm.toggle_state)
        assert pm.ax1.get_ylim() == (1.0, 4.0)

    def test_get_data_y_range(self):
        pm = _make_controller()
        pm.ax1.set_xlim(5.0, 7.0)
        assert pm.get_data_y_range("global") == (1.0, 4.0)
        assert pm.get_data_y_range("view") == pytest.approx(FLAT_ONE)
        assert pm.get_data_y_range("nonsense") is None

    def test_fallback_without_view(self):
        pm = _make_controller()
        pm.active_view = None
        pm.ax1.set_xlim(5.0, 7.0)
        pm.set_y_data_sync("view")
        assert pm.ax1.get_ylim() == pytest.approx(FLAT_ONE)
        pm.set_y_data_sync("global")
        assert pm.ax1.get_ylim() == (1.0, 4.0)
        assert pm.get_data_y_range("view") == pytest.approx(FLAT_ONE)
        assert pm.y_axis_count() == 1

    def test_population_diagram_view_has_no_data_range(self):
        from iSLAT.Modules.Plotting.PopulationDiagramView import PopulationDiagramView
        pm = MagicMock()
        pm.toggle_state = {}
        view = PopulationDiagramView(pm)
        assert view.get_data_y_range("global") is None
        assert view.y_axis_count() == 0
        assert view.apply_y_limits({"y_autoscale": True, "y_data_sync": "global"}) is False


class TestThreePanelInspectionYDataSync:
    """The Three Panel line inspection panel (ax2) follows the data min / max sync."""

    @staticmethod
    def _controller(selection=(8.0, 9.0)):
        pm = _make_controller()                      # 1 Jy below 7.5 um, 4 Jy above
        pm.ax2 = Figure().add_subplot(111)
        pm.ax2.set_ylim(0.0, 99.0)
        if selection is not None:
            pm.ax2.set_xlim(*selection)
            pm.active_view._current_selection = selection
        return pm

    def test_each_panel_fits_the_selection(self):
        pm = self._controller()
        pm.set_y_data_sync("panel")
        assert pm.ax1.get_ylim() == (1.0, 4.0)
        assert pm.ax2.get_ylim() == pytest.approx(FLAT_FOUR)

    def test_view_and_global_share_the_main_panel_range(self):
        pm = self._controller()
        pm.ax1.set_xlim(5.0, 7.0)
        pm.set_y_data_sync("view")
        assert pm.ax1.get_ylim() == pytest.approx(FLAT_ONE)
        assert pm.ax2.get_ylim() == pytest.approx(FLAT_ONE)   # not widened by the 4 Jy selection
        pm.set_y_data_sync("global")
        assert pm.ax2.get_ylim() == (1.0, 4.0)

    def test_untouched_without_selection(self):
        pm = self._controller(selection=None)
        pm.set_y_data_sync("panel")
        assert pm.ax2.get_ylim() == (0.0, 99.0)
        assert pm.y_axis_count() == 1

    def test_manual_limits_and_normal_autoscale_leave_it_alone(self):
        pm = self._controller()
        pm.set_y_limits(0.0, 9.0)
        assert pm.ax2.get_ylim() == (0.0, 99.0)
        pm.set_y_autoscale(True)
        assert pm.ax2.get_ylim() == (0.0, 99.0)

    def test_counts_as_a_panel(self):
        pm = self._controller()
        assert pm.y_axis_count() == 2
        assert pm.get_data_y_range("panel") is None          # one range per panel
        assert pm.get_data_y_range("view") == (1.0, 4.0)     # the main panel's range

    @staticmethod
    def _stub_selection_rendering(pm):
        """Replace the heavy rendering in on_selection with a plain plot that picks its own Y range."""
        view = pm.active_view
        pm.islat.active_molecule = SimpleNamespace(name="CO")
        view._get_all_active_molecules = lambda: [pm.islat.active_molecule]
        view._get_molecule_line_data = lambda mol, lo, hi: [("line", 1.0, None)]
        view.clear_active_lines = lambda: None
        view._render_population_diagram_with_lines = lambda *a, **k: None
        view._highlight_strongest_line = lambda: None
        view._apply_wavelength_markers = lambda _ts: None
        view._pick_event_connected = True

        def _render(xmin, xmax, _data):
            pm.ax2.clear()
            pm.ax2.set_xlim(xmin, xmax)
            pm.ax2.set_ylim(0.0, 55.0)
        view._render_line_inspection_multi = _render
        return view

    def test_new_selection_is_synced(self):
        pm = self._controller(selection=None)
        view = self._stub_selection_rendering(pm)
        pm.toggle_state["y_data_sync"] = "panel"
        view.on_selection(8.0, 9.0)
        assert pm.ax2.get_ylim() == pytest.approx(FLAT_FOUR)
        view.on_selection(6.0, 7.0)
        assert pm.ax2.get_ylim() == pytest.approx(FLAT_ONE)

    def test_new_selection_keeps_own_limits_when_not_syncing(self):
        pm = self._controller(selection=None)
        view = self._stub_selection_rendering(pm)
        view.on_selection(8.0, 9.0)
        assert pm.ax2.get_ylim() == (0.0, 55.0)
        pm.toggle_state.update({"y_data_sync": "panel", "y_autoscale": False, "y_limits": (0.0, 9.0)})
        view.on_selection(8.0, 9.0)
        assert pm.ax2.get_ylim() == (0.0, 55.0)


class TestFullSpectrumViewYDataSync:
    """3 panels over 5-11 um: 1 Jy below 8 um, 4 Jy above, so (5, 7) is flat 1, (9, 11) flat 4."""

    @staticmethod
    def _make_view(scope):
        view, plot, pm = TestFullSpectrumViewInheritsPolicy._make_view()
        pm.legend_toggle = True
        pm.toggle_state.update({"y_autoscale": True, "y_data_sync": scope})
        return view, plot, pm

    @staticmethod
    def _assert_per_panel(plot):
        lims = [plot.subplots[i].get_ylim() for i in sorted(plot.subplots)]
        assert lims[0] == pytest.approx(FLAT_ONE)
        assert lims[1] == pytest.approx((1.0, 4.0))
        assert lims[2] == pytest.approx(FLAT_FOUR)

    def test_each_panel_fits_its_own_range(self):
        view, plot, pm = self._make_view("panel")
        assert view.apply_y_limits(pm.toggle_state, autoscale_now=True) is True
        self._assert_per_panel(plot)

    def test_view_shares_one_range(self):
        view, plot, pm = self._make_view("view")
        view.apply_y_limits(pm.toggle_state, autoscale_now=True)
        assert all(ax.get_ylim() == (1.0, 4.0) for ax in plot.subplots.values())

    def test_view_differs_from_global_when_range_is_narrowed(self):
        view, plot, pm = self._make_view("view")
        view._set_display_range(5.0, 7.0)
        assert all(ax.get_ylim() == pytest.approx(FLAT_ONE) for ax in plot.subplots.values())
        pm.toggle_state["y_data_sync"] = "global"
        view.apply_y_limits(pm.toggle_state, autoscale_now=True)
        assert all(ax.get_ylim() == (1.0, 4.0) for ax in plot.subplots.values())

    def test_survives_layout_regeneration(self):
        view, plot, _pm = self._make_view("panel")
        view._regenerate_layout()
        self._assert_per_panel(plot)
        view._set_n_panels(2)
        lims = [plot.subplots[i].get_ylim() for i in sorted(plot.subplots)]
        assert lims == [pytest.approx(FLAT_ONE), pytest.approx(FLAT_FOUR)]

    def test_sync_wins_over_model_source_after_rerender(self):
        view, plot, pm = self._make_view("panel")
        pm.toggle_state["y_autoscale_source"] = "model"
        view._regenerate_layout()
        self._assert_per_panel(plot)

    def test_data_range_queries(self):
        view, _plot, _pm = self._make_view("panel")
        assert view.y_axis_count() == 3
        assert view.get_data_y_range("global") == (1.0, 4.0)
        assert view.get_data_y_range("view") == (1.0, 4.0)
        assert view.get_data_y_range("panel") is None   # one range per panel

    def test_autoscale_off_ignores_sync(self):
        view, plot, pm = self._make_view("panel")
        pm.toggle_state.update({"y_autoscale": False, "y_limits": (0.0, 9.0)})
        view._regenerate_layout()
        assert all(ax.get_ylim() == (0.0, 9.0) for ax in plot.subplots.values())


class TestLineInspectionViewYDataSync:
    def test_sync_sets_limits_without_rebuilding(self):
        view, pm = TestLineInspectionViewInheritsPolicy._make_view()
        view.update_model_plot = MagicMock()
        pm.toggle_state["y_data_sync"] = "view"
        assert view.apply_y_limits(pm.toggle_state, autoscale_now=True) is True
        view.update_model_plot.assert_not_called()
        x0, x1 = view._plot.ax.get_xlim()
        assert x0 < 7.0 < x1                       # the view spans the 1 -> 4 Jy step
        assert view._plot.ax.get_ylim() == (1.0, 4.0)

    def test_sync_kept_after_selection_rebuild(self):
        view, pm = TestLineInspectionViewInheritsPolicy._make_view()
        pm.toggle_state["y_data_sync"] = "global"
        view.on_selection(6.5, 7.5)
        assert view._plot.ax.get_ylim() == (1.0, 4.0)
