"""Low-latency cursor smoothing filters for spatial interaction.

The filters in this module are intentionally independent from OpenCV and
MediaPipe so they can be reused by future learned gesture models.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Optional, Tuple

Point = Tuple[float, float]


@dataclass
class MotionSample:
    """A smoothed point plus motion metadata used by the UI and gestures."""

    raw: Optional[Point]
    smoothed: Optional[Point]
    predicted: Optional[Point]
    velocity: Point
    speed: float
    timestamp: float


class ExponentialSmoother:
    """Simple exponential moving average for fallback smoothing."""

    def __init__(self, alpha: float = 0.35) -> None:
        self.alpha = max(0.01, min(0.99, alpha))
        self._value: Optional[Point] = None

    def reset(self) -> None:
        self._value = None

    def update(self, point: Optional[Point]) -> Optional[Point]:
        if point is None:
            self.reset()
            return None
        if self._value is None:
            self._value = (float(point[0]), float(point[1]))
            return self._value
        x = self.alpha * point[0] + (1.0 - self.alpha) * self._value[0]
        y = self.alpha * point[1] + (1.0 - self.alpha) * self._value[1]
        self._value = (x, y)
        return self._value


class OneEuroScalar:
    """One Euro filter for adaptive smoothing with low perceived latency."""

    def __init__(self, min_cutoff: float = 1.2, beta: float = 0.08, d_cutoff: float = 1.0) -> None:
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self._x_prev: Optional[float] = None
        self._dx_prev = 0.0
        self._t_prev: Optional[float] = None

    def reset(self) -> None:
        self._x_prev = None
        self._dx_prev = 0.0
        self._t_prev = None

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        tau = 1.0 / (2.0 * math.pi * max(cutoff, 1e-6))
        return 1.0 / (1.0 + tau / max(dt, 1e-6))

    def update(self, value: float, timestamp: Optional[float] = None) -> float:
        now = time.perf_counter() if timestamp is None else timestamp
        if self._x_prev is None or self._t_prev is None:
            self._x_prev = float(value)
            self._t_prev = now
            return float(value)

        dt = max(now - self._t_prev, 1e-4)
        dx = (value - self._x_prev) / dt
        dx_hat = self._dx_prev + self._alpha(self.d_cutoff, dt) * (dx - self._dx_prev)
        cutoff = self.min_cutoff + self.beta * abs(dx_hat)
        x_hat = self._x_prev + self._alpha(cutoff, dt) * (value - self._x_prev)

        self._x_prev = x_hat
        self._dx_prev = dx_hat
        self._t_prev = now
        return x_hat


class SpatialCursorFilter:
    """One Euro point filter with velocity and short-horizon prediction."""

    def __init__(self, min_cutoff: float = 1.2, beta: float = 0.08, prediction_ms: float = 18.0) -> None:
        self.x_filter = OneEuroScalar(min_cutoff=min_cutoff, beta=beta)
        self.y_filter = OneEuroScalar(min_cutoff=min_cutoff, beta=beta)
        self.prediction_s = max(0.0, prediction_ms / 1000.0)
        self._last_point: Optional[Point] = None
        self._last_time: Optional[float] = None
        self._last_velocity: Point = (0.0, 0.0)

    def reset(self) -> None:
        self.x_filter.reset()
        self.y_filter.reset()
        self._last_point = None
        self._last_time = None
        self._last_velocity = (0.0, 0.0)

    def update(self, point: Optional[Point], timestamp: Optional[float] = None) -> MotionSample:
        now = time.perf_counter() if timestamp is None else timestamp
        if point is None:
            self.reset()
            return MotionSample(None, None, None, (0.0, 0.0), 0.0, now)

        smoothed = (
            self.x_filter.update(float(point[0]), now),
            self.y_filter.update(float(point[1]), now),
        )

        if self._last_point is None or self._last_time is None:
            velocity = self._last_velocity
        else:
            dt = max(now - self._last_time, 1e-4)
            vx = (smoothed[0] - self._last_point[0]) / dt
            vy = (smoothed[1] - self._last_point[1]) / dt
            # Low-pass the velocity to avoid over-predicting micro jitter.
            velocity = (0.35 * vx + 0.65 * self._last_velocity[0], 0.35 * vy + 0.65 * self._last_velocity[1])

        predicted = (smoothed[0] + velocity[0] * self.prediction_s, smoothed[1] + velocity[1] * self.prediction_s)
        speed = math.hypot(velocity[0], velocity[1])

        self._last_point = smoothed
        self._last_time = now
        self._last_velocity = velocity
        return MotionSample(point, smoothed, predicted, velocity, speed, now)
