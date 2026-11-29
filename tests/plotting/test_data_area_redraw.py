"""An axes whose decorations are unchanged has only its data area redrawn, identical to a full render."""
import numpy as np
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

import iSLAT.Modules.Plotting.HoldableCanvas as holdable
from iSLAT.Modules.Plotting.CachedLayout import CachedConstrainedLayoutEngine
from iSLAT.Modules.Plotting.HoldableCanvas import HoldableFigureCanvasTkAgg
from iSLAT.Modules.Plotting.StackedLayout import StackedPanelLayoutEngine


@pytest.fixture(scope="module")
def tk_root():
    import tkinter as tk
    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip("Tk display not available (headless environment)")
    root.withdraw()
    yield root
    root.destroy()


@pytest.fixture
def area_redraws(monkeypatch):
    """The axes redrawn through redraw_data_area."""
    redrawn = []
    original = holdable.redraw_data_area

    def counting(canvas, ax, cell, renderer):
        redrawn.append(ax)
        return original(canvas, ax, cell, renderer)

    monkeypatch.setattr(holdable, "redraw_data_area", counting)
    return redrawn


def _three_panel(tk_root):
    """Like the main plot: observed data, models, a summed fill and a legend inside the top panel."""
    fig = Figure(figsize=(8, 6), dpi=100, layout=CachedConstrainedLayoutEngine())
    gs = fig.add_gridspec(2, 2)
    top = fig.add_subplot(gs[0, :])
    left = fig.add_subplot(gs[1, 0])
    right = fig.add_subplot(gs[1, 1])
    x = np.linspace(10, 20, 4000)
    top.plot(x, np.sin(x * 7) + 0.2 * np.cos(x * 50), color="k", zorder=2, label="data")
    model, = top.plot(x, np.cos(x * 3), zorder=3, label="model")
    top.fill_between(x, 0, 0.5 + 0.3 * np.sin(x), color="lightgray", zorder=1, label="sum")
    top.set_title("Full Spectrum")
    top.set_ylabel("Flux density (Jy)")
    top.set_ylim(-1.5, 1.5)
    top.legend(loc="best")
    left.plot(x[:200], np.sin(x[:200] * 9))
    left.set_title("Line inspection")
    right.scatter(np.arange(50), np.exp(np.linspace(0, 5, 50)), s=8)
    canvas = HoldableFigureCanvasTkAgg(fig, master=tk_root)
    canvas.get_tk_widget().pack()
    canvas.draw()
    return canvas, top, model


def _stacked(tk_root, panels=4):
    """Like the full spectrum view: stacked panels, a legend above the first, a supylabel."""
    fig = Figure(figsize=(8, 8), dpi=100, layout=StackedPanelLayoutEngine())
    axes = fig.subplots(panels, 1)
    x = np.linspace(5, 25, 6000)
    models = []
    for i, ax in enumerate(axes):
        part = slice(i * 1500, (i + 1) * 1500)
        ax.plot(x[part], np.sin(x[part] * 5), color="k")
        models.append(ax.plot(x[part], np.cos(x[part] * 2), label="model")[0])
        ax.set_xlim(x[part][0], x[part][-1])
        ax.set_ylim(-1.5, 1.5)
    axes[0].legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncols=2)
    fig.supylabel("Flux Density (Jy)")
    canvas = HoldableFigureCanvasTkAgg(fig, master=tk_root)
    canvas.get_tk_widget().pack()
    canvas.draw()
    return canvas, axes, models


def _assert_matches_full_render(canvas):
    shown = np.array(canvas.buffer_rgba())
    FigureCanvasAgg.draw(canvas)
    full = np.array(canvas.buffer_rgba())
    diff = np.argwhere(np.any(shown != full, axis=-1))
    assert diff.size == 0, f"{len(diff)} pixels differ, e.g. at {diff[:5].tolist()}"


def _touch_everything(fig):
    """What re-applying a theme does: every artist stale, nothing changed."""
    for ax in fig.axes:
        for artist in ax.get_children():
            artist.stale = True


def test_model_change_redraws_the_data_area_only(tk_root, area_redraws):
    canvas, top, model = _three_panel(tk_root)
    for scale in (0.5, 0.8, 1.2):
        model.set_ydata(np.cos(np.linspace(10, 20, 4000) * 3) * scale)
        _touch_everything(canvas.figure)
        canvas.draw()
        assert top in area_redraws
        _assert_matches_full_render(canvas)


def test_new_limits_redraw_the_whole_axes(tk_root, area_redraws):
    canvas, top, model = _three_panel(tk_root)
    top.set_ylim(-2, 2)
    canvas.draw()
    assert top not in area_redraws
    _assert_matches_full_render(canvas)


def test_new_title_redraws_the_whole_axes(tk_root, area_redraws):
    canvas, top, model = _three_panel(tk_root)
    top.set_title("Another title")
    canvas.draw()
    assert top not in area_redraws
    _assert_matches_full_render(canvas)


def test_unclipped_text_outside_is_kept_when_unchanged(tk_root, area_redraws):
    canvas, top, model = _three_panel(tk_root)
    label = top.text(15, 1.4, "line label reaching above the panel", clip_on=False, va="bottom")
    canvas.draw()
    model.set_ydata(model.get_ydata() * 0.7)
    canvas.draw()
    assert top in area_redraws
    _assert_matches_full_render(canvas)
    area_redraws.clear()
    label.set_text("renamed")
    canvas.draw()
    assert top not in area_redraws
    _assert_matches_full_render(canvas)


def test_unchanged_frame_is_not_stale_after_a_draw(tk_root):
    canvas, top, model = _three_panel(tk_root)
    assert not canvas.figure.stale


def test_stacked_panels_with_figure_label(tk_root, area_redraws):
    canvas, axes, models = _stacked(tk_root)
    for model in models:
        model.set_ydata(model.get_ydata() * 0.6)
    _touch_everything(canvas.figure)
    canvas.draw()
    assert area_redraws == list(axes)
    _assert_matches_full_render(canvas)


def test_changed_figure_label_is_a_full_draw(tk_root, area_redraws):
    canvas, axes, models = _stacked(tk_root)
    models[0].set_ydata(models[0].get_ydata() * 0.6)
    canvas.figure.supylabel("Another label")
    canvas.draw()
    assert area_redraws == []
    _assert_matches_full_render(canvas)


def test_changed_legend_above_the_panels_is_not_kept(tk_root, area_redraws):
    canvas, axes, models = _stacked(tk_root)
    models[0].set_ydata(models[0].get_ydata() * 0.6)
    axes[0].get_legend().get_texts()[0].set_text("renamed")
    canvas.draw()
    assert axes[0] not in area_redraws
    _assert_matches_full_render(canvas)
