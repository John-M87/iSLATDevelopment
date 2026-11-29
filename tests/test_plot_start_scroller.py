"""Tests for holding Cmd/Ctrl+< / > to scroll the plot start (PlotStartScroller)."""

import functools
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from iSLAT.Modules.GUI.KeyBindings import chord_from_event
from iSLAT.Modules.GUI.PlotStartScroller import PlotStartScroller

SHIFT, CTRL, CMD = 0x1, 0x4, 0x8


class FakeTk:
    """``after`` / ``after_cancel`` driven by a manual clock."""

    def __init__(self):
        self.now = 0.0
        self._jobs = {}
        self._next = 0

    def clock(self):
        return self.now

    def after(self, ms, fn):
        self._next += 1
        job = f"after#{self._next}"
        self._jobs[job] = (self.now + ms / 1000, fn)
        return job

    def after_cancel(self, job):
        self._jobs.pop(job, None)

    def update_idletasks(self):
        self.flushes = getattr(self, "flushes", 0) + 1

    def advance(self, seconds, step=0.004):
        end = self.now + seconds
        while True:
            due = [(t, j) for j, (t, _) in self._jobs.items() if t <= end]
            if not due:
                break
            t, job = min(due)
            self.now = max(self.now, t)
            _, fn = self._jobs.pop(job)
            fn()
        self.now = end


@pytest.fixture
def tk():
    return FakeTk()


@pytest.fixture
def plot():
    return {"start": 10.0, "range": 1.0}


@pytest.fixture
def scroller(tk, plot):
    return PlotStartScroller(
        tk,
        get_start=lambda: plot["start"],
        get_range=lambda: plot["range"],
        set_start=lambda v: plot.__setitem__("start", v),
        clock=tk.clock,
    )


def _hold(tk, scroller, seconds, direction=1, key=".", repeat_s=0.05, first_repeat_s=0.4):
    """Hold *key*: a press, then auto-repeat presses, for *seconds*."""
    scroller.press(direction, key)
    t = first_repeat_s
    elapsed = 0.0
    while t <= seconds:
        tk.advance(t - elapsed)
        elapsed = t
        scroller.press(direction, key)
        t += repeat_s
    tk.advance(seconds - elapsed)


class TestScrolling:
    def test_moves_smoothly_at_speed(self, tk, scroller, plot):
        _hold(tk, scroller, 1.0)
        assert scroller.scrolling
        assert plot["start"] == pytest.approx(10.0 + PlotStartScroller.SPEED, abs=0.02)

    def test_every_step_is_put_on_screen(self, tk, scroller, plot):
        seen = []
        scroller._set_start = lambda v: seen.append(v)
        _hold(tk, scroller, 0.5)
        assert tk.flushes == len(seen) > 10

    def test_scrolls_back(self, tk, scroller, plot):
        _hold(tk, scroller, 1.0, direction=-1, key=",")
        assert plot["start"] == pytest.approx(10.0 - PlotStartScroller.SPEED, abs=0.02)

    def test_steps_are_small(self, tk, scroller, plot):
        seen = []
        scroller._set_start = lambda v: (seen.append(v), plot.__setitem__("start", v))
        _hold(tk, scroller, 0.5)
        steps = [b - a for a, b in zip([10.0] + seen, seen)]
        assert len(steps) > 10
        assert max(steps) < 0.1 * plot["range"]

    def test_speed_scales_with_plot_range(self, tk, scroller, plot):
        plot["range"] = 4.0
        _hold(tk, scroller, 1.0)
        assert plot["start"] == pytest.approx(10.0 + 4 * PlotStartScroller.SPEED, abs=0.08)

    def test_slow_redraw_does_not_jump(self, tk, scroller, plot):
        scroller.press(1, ".")
        tk.now += 5.0  # the event loop stalled
        tk.advance(0.02)
        assert plot["start"] - 10.0 <= PlotStartScroller.SPEED * PlotStartScroller.MAX_STEP_S + 1e-9

    def test_opposite_direction_reverses(self, tk, scroller, plot):
        _hold(tk, scroller, 0.5)
        mid = plot["start"]
        _hold(tk, scroller, 0.5, direction=-1, key=",")
        assert plot["start"] < mid

    def test_bad_field_value_does_nothing(self, tk, plot):
        s = PlotStartScroller(tk, get_start=lambda: "", get_range=lambda: 1.0,
                              set_start=MagicMock(), clock=tk.clock)
        s.press(1, ".")
        tk.advance(0.5)
        assert not s.scrolling
        s._set_start.assert_not_called()


class TestStopping:
    def test_release_stops(self, tk, scroller, plot):
        _hold(tk, scroller, 0.5)
        scroller.release(".")
        tk.advance(0.1)
        stopped_at = plot["start"]
        tk.advance(1.0)
        assert not scroller.scrolling
        assert plot["start"] == stopped_at

    def test_x11_autorepeat_release_press_pairs_keep_scrolling(self, tk, scroller, plot):
        scroller.press(1, ".")
        for _ in range(20):
            tk.advance(0.05)
            scroller.release(".")
            scroller.press(1, ".")
        assert scroller.scrolling
        assert plot["start"] == pytest.approx(10.0 + PlotStartScroller.SPEED, abs=0.02)

    def test_no_key_up_stops_when_repeats_stop(self, tk, scroller, plot):
        # No key-up delivered: stop when the repeats stop.
        _hold(tk, scroller, 1.0)
        tk.advance(PlotStartScroller.REPEAT_GRACE_MS / 1000 + 0.05)
        assert not scroller.scrolling
        stopped_at = plot["start"]
        tk.advance(1.0)
        assert plot["start"] == stopped_at

    def test_no_key_up_tap_stops_after_first_repeat_grace(self, tk, scroller):
        scroller.press(1, ".")
        tk.advance(PlotStartScroller.FIRST_REPEAT_GRACE_MS / 1000 + 0.05)
        assert not scroller.scrolling

    def test_with_key_ups_seen_no_repeat_needed(self, tk, scroller):
        scroller.press(1, ".")
        scroller.release(".")
        tk.advance(0.1)
        scroller.press(1, ".")  # key repeat turned off: no more presses
        tk.advance(2.0)
        assert scroller.scrolling
        scroller.release(".")
        tk.advance(0.1)
        assert not scroller.scrolling

    def test_modifier_release_stops_and_swallows_repeats(self, tk, scroller, plot):
        _hold(tk, scroller, 0.5)
        scroller.modifier_released()
        assert not scroller.scrolling
        stopped_at = plot["start"]
        for _ in range(5):  # "." keeps repeating without Cmd
            tk.advance(0.05)
            assert scroller.swallow(".")
        assert plot["start"] == stopped_at
        assert not scroller.swallow(",")

    def test_swallow_ends_after_release(self, tk, scroller):
        _hold(tk, scroller, 0.5)
        scroller.modifier_released()
        scroller.release(".")
        tk.advance(0.1)
        assert not scroller.swallow(".")

    def test_swallow_ends_after_a_pause(self, tk, scroller):
        _hold(tk, scroller, 0.5)
        scroller.modifier_released()
        tk.advance(PlotStartScroller.FIRST_REPEAT_GRACE_MS / 1000 + 0.05)
        assert not scroller.swallow(".")

    def test_nothing_held_swallows_nothing(self, scroller):
        assert not scroller.swallow(".")


# ---------------------------------------------------------------------------
# InteractionHandler wiring
# ---------------------------------------------------------------------------

def _event(keysym, state=0, widget_class="Canvas"):
    widget = MagicMock()
    widget.winfo_class.return_value = widget_class
    return SimpleNamespace(keysym=keysym, state=state, widget=widget)


@pytest.fixture
def handler(tk, monkeypatch):
    from iSLAT.Modules.GUI.InteractionHandler import InteractionHandler
    monkeypatch.setattr("platform.system", lambda: "Darwin")
    monkeypatch.setattr("iSLAT.Modules.GUI.InteractionHandler.PlotStartScroller",
                        functools.partial(PlotStartScroller, clock=tk.clock))
    h = InteractionHandler.__new__(InteractionHandler)
    h._tk_root = tk
    cp = SimpleNamespace(plot_start_var=MagicMock(), plot_range_var=MagicMock())
    cp.plot_start_var.get.return_value = "10.0"
    cp.plot_range_var.get.return_value = "1.0"

    def move(extra_amount=None):
        cp.plot_start_var.get.return_value = f"{float(cp.plot_start_var.get()) + extra_amount:.6g}"
    cp.advance_plot_start = MagicMock(side_effect=move)
    cp.retreat_plot_start = MagicMock()
    h.islat = SimpleNamespace(GUI=SimpleNamespace(control_panel=cp))
    return h


def _start(h):
    return float(h.islat.GUI.control_panel.plot_start_var.get())


class TestHandler:
    @pytest.mark.parametrize("keysym,state,sign", [
        ("greater", CMD | SHIFT, 1), ("period", CMD, 1),
        ("less", CMD | SHIFT, -1), ("comma", CMD, -1),
    ])
    def test_cmd_angle_bracket_scrolls(self, tk, handler, keysym, state, sign):
        assert handler._on_tk_keypress(_event(keysym, state)) == "break"
        tk.advance(0.3)
        assert 0 < sign * (_start(handler) - 10.0) <= 0.3 * PlotStartScroller.SPEED + 1e-6
        assert handler._plot_scroller.scrolling

    def test_ctrl_on_windows(self, tk, handler, monkeypatch):
        monkeypatch.setattr("platform.system", lambda: "Windows")
        assert handler._on_tk_keypress(_event("greater", CTRL | SHIFT)) == "break"
        tk.advance(0.3)
        assert _start(handler) > 10.0

    def test_key_release_stops(self, tk, handler):
        handler._on_tk_keypress(_event("greater", CMD | SHIFT))
        tk.advance(0.3)
        handler._on_tk_keyrelease(_event("greater", CMD | SHIFT))
        tk.advance(0.1)
        stopped_at = _start(handler)
        tk.advance(1.0)
        assert _start(handler) == stopped_at

    @pytest.mark.parametrize("modifier", ["Meta_L", "Super_L", "Control_L"])
    def test_letting_go_of_cmd_stops_without_a_full_range_jump(self, tk, handler, modifier):
        handler._on_tk_keypress(_event("greater", CMD | SHIFT))
        tk.advance(0.3)
        handler._on_tk_keyrelease(_event(modifier, CMD | SHIFT))
        stopped_at = _start(handler)
        # ">" keeps auto-repeating, now as plain Shift+>.
        for _ in range(3):
            tk.advance(0.05)
            assert handler._on_tk_keypress(_event("greater", SHIFT)) == "break"
        assert _start(handler) == stopped_at
        handler.islat.GUI.control_panel.advance_plot_start.assert_called()
        assert all(c.kwargs["extra_amount"] < 0.1
                   for c in handler.islat.GUI.control_panel.advance_plot_start.call_args_list)

    def test_plain_keys_still_step_a_range(self, handler):
        handler._advance_plot_start = MagicMock()
        assert handler._on_tk_keypress(_event("period")) == "break"
        handler._advance_plot_start.assert_called_once_with()

    def test_text_fields_are_left_alone(self, handler):
        assert handler._on_tk_keypress(_event("greater", CMD | SHIFT, widget_class="TEntry")) is None
        assert getattr(handler, "_plot_scroller", None) is None

    def test_release_before_any_scroll_is_ignored(self, handler):
        assert handler._on_tk_keyrelease(_event("greater")) is None

    def test_palette_runs_one_small_step(self, handler):
        handler._get_action_registry().get("scroll_plot_start_forward").callback()
        (call,) = handler.islat.GUI.control_panel.advance_plot_start.call_args_list
        assert call.kwargs["extra_amount"] == pytest.approx(0.1)

    def test_shift_jumps_half_a_range(self, tk, handler):
        handler._advance_plot_start = MagicMock()
        assert handler._on_tk_keypress(_event("greater", SHIFT)) == "break"
        handler._advance_plot_start.assert_called_once_with(extra_amount=pytest.approx(0.5))
        assert getattr(handler, "_plot_scroller", None) is None

    def test_chords(self):
        assert chord_from_event(_event("less", CMD | SHIFT), system="Darwin") == "Ctrl+Shift+,"
        assert chord_from_event(_event("period", CMD), system="Darwin") == "Ctrl+."

    def test_scrolling_is_a_trackpad_gesture_on_the_active_canvas(self, tk, handler, monkeypatch):
        nav = MagicMock()
        canvas = object()
        handler.plot_manager = SimpleNamespace(
            active_view=SimpleNamespace(get_figure=lambda: SimpleNamespace(canvas=canvas)))
        monkeypatch.setattr("iSLAT.Modules.GUI.InteractionHandler.trackpad_navigator",
                            lambda c: nav if c is canvas else None)
        handler._on_tk_keypress(_event("greater", CMD | SHIFT))
        tk.advance(0.1)
        assert nav.begin_gesture.call_count >= 3


def test_trackpad_navigator_lookup():
    from iSLAT.Modules.GUI.TrackpadNavigation import _NAV_ATTR, trackpad_navigator
    widget = SimpleNamespace()
    canvas = SimpleNamespace(get_tk_widget=lambda: widget)
    assert trackpad_navigator(canvas) is None
    setattr(widget, _NAV_ATTR, "nav")
    assert trackpad_navigator(canvas) == "nav"
    assert trackpad_navigator(object()) is None
