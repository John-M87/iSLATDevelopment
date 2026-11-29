"""
Scroll the plot start smoothly while Cmd/Ctrl+< or > is held.

Stops on key release (debounced for auto-repeat release/press pairs), on
Cmd/Ctrl release, or, if no key-up has been seen yet, when auto-repeat
presses stop arriving.
"""

from __future__ import annotations

import contextlib
import time
from collections.abc import Callable
from typing import Any

__all__ = ["PlotStartScroller"]


class PlotStartScroller:
    """Scroll the plot start in one direction while a key is held."""

    SPEED = 0.5  # plot ranges per second
    FRAME_MS = 16
    MAX_STEP_S = 0.1
    FIRST_REPEAT_GRACE_MS = 700
    REPEAT_GRACE_MS = 250
    RELEASE_DEBOUNCE_MS = 40

    def __init__(
        self,
        widget: Any,
        get_start: Callable[[], float],
        get_range: Callable[[], float],
        set_start: Callable[[float], Any],
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._widget = widget
        self._get_start = get_start
        self._get_range = get_range
        self._set_start = set_start
        self._clock = clock

        self._key: str | None = None
        self._direction = 0
        self._position = 0.0  # unrounded plot start
        self._last_tick = 0.0
        self._last_press = 0.0
        self._repeated = False
        self._releases_seen = False
        self._tick_id: str | None = None
        self._finish_id: str | None = None

    @property
    def scrolling(self) -> bool:
        return self._direction != 0

    def press(self, direction: int, key: str) -> None:
        """Start, or keep alive, a scroll in *direction* (+1 / -1)."""
        now = self._clock()
        self._cancel_finish()
        if self._direction == direction and self._key == key:
            self._repeated = True
            self._last_press = now
            return
        self._halt()
        try:
            self._position = float(self._get_start())
            float(self._get_range())
        except (TypeError, ValueError, AttributeError):
            self._key = None
            return
        self._key = key
        self._direction = 1 if direction > 0 else -1
        self._last_tick = self._last_press = now
        self._repeated = False
        self._schedule_tick()

    def swallow(self, key: str) -> bool:
        """True for repeats of the scroll key after Cmd/Ctrl was let go."""
        if self._key is None or key != self._key:
            return False
        now = self._clock()
        if (now - self._last_press) * 1000 > self.FIRST_REPEAT_GRACE_MS:
            self._forget()
            return False
        self._cancel_finish()
        self._halt()
        self._last_press = now
        return True

    def release(self, key: str) -> None:
        if self._key is None or key != self._key:
            return
        self._releases_seen = True
        self._cancel_finish()
        self._finish_id = self._widget.after(self.RELEASE_DEBOUNCE_MS, self._finish)

    def modifier_released(self) -> None:
        self._halt()

    def stop(self) -> None:
        self._cancel_finish()
        self._forget()

    def _tick(self) -> None:
        self._tick_id = None
        if not self._direction:
            return
        now = self._clock()
        if not self._releases_seen:
            grace = self.REPEAT_GRACE_MS if self._repeated else self.FIRST_REPEAT_GRACE_MS
            if (now - self._last_press) * 1000 > grace:
                self._forget()
                return
        step = min(max(now - self._last_tick, 0.0), self.MAX_STEP_S)
        self._last_tick = now
        try:
            plot_range = float(self._get_range())
        except (TypeError, ValueError, AttributeError):
            self._forget()
            return
        if step > 0 and plot_range > 0:
            self._position += self._direction * self.SPEED * plot_range * step
            self._set_start(self._position)
            # Draw now: while a key is held macOS Tk doesn't put redraws on screen.
            with contextlib.suppress(Exception):
                self._widget.update_idletasks()
        self._schedule_tick()

    def _schedule_tick(self) -> None:
        if self._tick_id is None:
            self._tick_id = self._widget.after(self.FRAME_MS, self._tick)

    def _halt(self) -> None:
        self._direction = 0
        if self._tick_id is not None:
            with contextlib.suppress(Exception):
                self._widget.after_cancel(self._tick_id)
            self._tick_id = None

    def _forget(self) -> None:
        self._halt()
        self._key = None

    def _finish(self) -> None:
        self._finish_id = None
        self._forget()

    def _cancel_finish(self) -> None:
        if self._finish_id is not None:
            with contextlib.suppress(Exception):
                self._widget.after_cancel(self._finish_id)
            self._finish_id = None
