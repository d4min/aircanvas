"""Optional OS-level pointer bridge for touchless control.

The controller is disabled by default for safety. Enable it in settings once
calibration is complete.
"""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Optional, Tuple


@dataclass
class ControlSettings:
    enabled: bool = False
    screen_width: int = 1920
    screen_height: int = 1080
    camera_width: int = 1920
    camera_height: int = 1080
    move_deadzone_px: int = 2


class PointerController:
    def __init__(self, settings: ControlSettings) -> None:
        self.settings = settings
        self._dragging = False
        self._last_move: Optional[Tuple[int, int]] = None
        self._last_action_at = 0.0

    def update(self, event) -> None:
        if not self.settings.enabled or event.cursor is None:
            return
        import pyautogui

        x, y = self._map_to_screen(event.cursor)
        if self._last_move is None or abs(x - self._last_move[0]) > self.settings.move_deadzone_px or abs(y - self._last_move[1]) > self.settings.move_deadzone_px:
            pyautogui.moveTo(x, y, duration=0)
            self._last_move = (x, y)

        if event.click:
            pyautogui.click(button="left")
            self._last_action_at = time.perf_counter()
        elif event.right_click:
            pyautogui.click(button="right")
            self._last_action_at = time.perf_counter()
        elif event.drag_active and not self._dragging:
            pyautogui.mouseDown(button="left")
            self._dragging = True
        elif not event.drag_active and self._dragging:
            pyautogui.mouseUp(button="left")
            self._dragging = False

        if event.scroll_delta:
            pyautogui.scroll(event.scroll_delta)

    def release(self) -> None:
        if not self.settings.enabled or not self._dragging:
            return
        import pyautogui
        pyautogui.mouseUp(button="left")
        self._dragging = False

    def _map_to_screen(self, point: Tuple[int, int]) -> Tuple[int, int]:
        x = int(point[0] / max(1, self.settings.camera_width) * self.settings.screen_width)
        y = int(point[1] / max(1, self.settings.camera_height) * self.settings.screen_height)
        return max(0, min(self.settings.screen_width - 1, x)), max(0, min(self.settings.screen_height - 1, y))
