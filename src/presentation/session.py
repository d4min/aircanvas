"""Teacher presentation session state."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import time

from gestures.state_machine import GestureEvent, GestureState


@dataclass
class PresentationSession:
    """State container for virtual classroom controls."""

    slide_index: int = 1
    slide_count: int = 12
    teaching_mode: bool = True
    virtual_whiteboard: bool = False
    focus_mode: bool = False
    _swipe_points: deque[tuple[float, int, int]] = field(default_factory=lambda: deque(maxlen=12))
    _last_slide_at: float = 0.0

    def update_from_gesture(self, event: GestureEvent) -> str | None:
        """Handle two-finger horizontal swipes for slide navigation."""
        if event.state != GestureState.SCROLL or event.cursor is None:
            self._swipe_points.clear()
            return None

        now = time.time()
        self._swipe_points.append((now, event.cursor[0], event.cursor[1]))
        if len(self._swipe_points) < 6 or now - self._last_slide_at < 0.75:
            return None

        _, x0, y0 = self._swipe_points[0]
        _, x1, y1 = self._swipe_points[-1]
        dx = x1 - x0
        dy = y1 - y0
        if abs(dx) < 130 or abs(dx) < abs(dy) * 1.35:
            return None

        self._last_slide_at = now
        self._swipe_points.clear()
        if dx < 0:
            self.next_slide()
            return "next_slide"
        self.previous_slide()
        return "previous_slide"

    def next_slide(self) -> None:
        self.slide_index = min(self.slide_count, self.slide_index + 1)

    def previous_slide(self) -> None:
        self.slide_index = max(1, self.slide_index - 1)

    def toggle_whiteboard(self) -> None:
        self.virtual_whiteboard = not self.virtual_whiteboard

    def toggle_focus(self) -> None:
        self.focus_mode = not self.focus_mode
