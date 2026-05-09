"""Teaching tools and lightweight gesture helpers.

This module keeps lesson-focused annotation state separate from camera tracking
and UI rendering. It intentionally avoids heavyweight dependencies so the live
camera loop stays responsive while recording.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from enum import Enum
import math
import time


class TeachingTool(Enum):
    PEN = "pen"
    HIGHLIGHTER = "highlighter"
    LASER = "laser"
    ERASER = "eraser"
    SPOTLIGHT = "spotlight"


@dataclass
class TeachingToolState:
    active_tool: TeachingTool = TeachingTool.PEN
    focus_mode: bool = False
    spotlight_enabled: bool = False
    zoom_focus: bool = False
    annotation_layer: int = 1

    def select(self, tool_name: str) -> None:
        self.active_tool = TeachingTool(tool_name)


class CircleClearDetector:
    """Detect an intentional circular drawing gesture for clearing annotations.

    The recognizer looks for a loop-like path with enough travel, angular sweep,
    and endpoint closure. It is conservative to avoid accidental clears while a
    teacher writes normally.
    """

    def __init__(self, max_points: int = 42, cooldown_s: float = 1.6) -> None:
        self._points: deque[tuple[int, int]] = deque(maxlen=max_points)
        self._last_clear_at = 0.0
        self.cooldown_s = cooldown_s

    def reset(self) -> None:
        self._points.clear()

    def update(self, point: tuple[int, int] | None, drawing_active: bool) -> bool:
        if not drawing_active or point is None:
            self.reset()
            return False

        self._points.append((int(point[0]), int(point[1])))
        if len(self._points) < self._points.maxlen:
            return False

        now = time.time()
        if now - self._last_clear_at < self.cooldown_s:
            return False

        pts = list(self._points)
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        width = max(xs) - min(xs)
        height = max(ys) - min(ys)
        if width < 90 or height < 90:
            return False

        start = pts[0]
        end = pts[-1]
        closure = math.hypot(start[0] - end[0], start[1] - end[1])
        if closure > max(width, height) * 0.38:
            return False

        cx = sum(xs) / len(xs)
        cy = sum(ys) / len(ys)
        angles = [math.atan2(y - cy, x - cx) for x, y in pts]
        sweep = 0.0
        for a, b in zip(angles, angles[1:]):
            delta = b - a
            while delta > math.pi:
                delta -= 2 * math.pi
            while delta < -math.pi:
                delta += 2 * math.pi
            sweep += delta

        if abs(sweep) > math.tau * 0.82:
            self._last_clear_at = now
            self.reset()
            return True
        return False
