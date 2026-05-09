"""Futuristic OpenCV dashboard overlay for tuning and calibration."""

from __future__ import annotations

from collections import deque
import time
from typing import Optional

import cv2
import numpy as np


class FPSMeter:
    def __init__(self, samples: int = 40) -> None:
        self._times = deque(maxlen=samples)
        self._last = time.perf_counter()

    def tick(self) -> float:
        now = time.perf_counter()
        dt = now - self._last
        self._last = now
        if dt > 0:
            self._times.append(1.0 / dt)
        return self.value

    @property
    def value(self) -> float:
        return sum(self._times) / len(self._times) if self._times else 0.0


class DashboardOverlay:
    def __init__(self, width: int, height: int) -> None:
        self.width = width
        self.height = height
        self.visible = True
        self.calibration_mode = False

    def toggle(self) -> None:
        self.visible = not self.visible

    def toggle_calibration(self) -> None:
        self.calibration_mode = not self.calibration_mode

    def draw(self, frame, event, fps: float, settings) -> None:
        if not self.visible:
            return
        panel_w, panel_h = 360, 150 if not self.calibration_mode else 260
        x0, y0 = 22, 22
        overlay = frame.copy()
        cv2.rectangle(overlay, (x0, y0), (x0 + panel_w, y0 + panel_h), (12, 20, 30), -1)
        cv2.addWeighted(overlay, 0.62, frame, 0.38, 0, frame)
        cv2.rectangle(frame, (x0, y0), (x0 + panel_w, y0 + panel_h), (255, 220, 120), 1)
        cv2.putText(frame, "AIRCANVAS SPATIAL OS", (x0 + 16, y0 + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 245, 220), 1, cv2.LINE_AA)
        self._metric(frame, "FPS", f"{fps:04.1f}", x0 + 18, y0 + 60, (90, 240, 255))
        self._metric(frame, "Gesture", event.label if event else "Idle", x0 + 118, y0 + 60, (255, 220, 120))
        conf = event.confidence if event else 0.0
        self._bar(frame, "Confidence", conf, x0 + 18, y0 + 92, panel_w - 36)
        cv2.putText(frame, "D dashboard  C calibrate  R record  P pause  O OS-control  Q quit", (x0 + 18, y0 + 130), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (180, 190, 200), 1, cv2.LINE_AA)
        if self.calibration_mode:
            self._draw_calibration(frame, settings, x0 + 18, y0 + 165)

    def _metric(self, frame, label: str, value: str, x: int, y: int, color) -> None:
        cv2.putText(frame, label.upper(), (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (145, 155, 165), 1, cv2.LINE_AA)
        cv2.putText(frame, value, (x, y + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.62, color, 1, cv2.LINE_AA)

    def _bar(self, frame, label: str, value: float, x: int, y: int, width: int) -> None:
        cv2.putText(frame, label, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (160, 170, 180), 1, cv2.LINE_AA)
        y += 12
        cv2.rectangle(frame, (x, y), (x + width, y + 8), (40, 50, 60), -1)
        cv2.rectangle(frame, (x, y), (x + int(width * max(0.0, min(1.0, value))), y + 8), (80, 240, 255), -1)

    def _draw_calibration(self, frame, settings, x: int, y: int) -> None:
        profile = settings.profile
        rows = [
            f"Hand scale: {profile.hand_scale:.2f}",
            f"Sensitivity: {profile.sensitivity:.2f}",
            f"Click threshold: {profile.click_threshold:.2f}",
            f"Smoothing: cutoff {profile.smoothing_min_cutoff:.1f} / beta {profile.smoothing_beta:.2f}",
            f"Lighting: {'OK' if profile.lighting_ok else 'CHECK ROOM LIGHT'}",
            "TODO(ai): record sequences for custom gestures",
        ]
        for i, row in enumerate(rows):
            color = (180, 230, 255) if i < len(rows) - 1 else (130, 130, 170)
            cv2.putText(frame, row, (x, y + i * 18), cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1, cv2.LINE_AA)
