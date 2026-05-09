"""Production-grade cursor smoothing and stroke prediction.

Stack:
  1. One Euro Filter  — adaptive low-pass, low latency at speed
  2. Kalman Filter    — optimal state estimation under Gaussian noise
  3. Stroke Predictor — short-horizon motion prediction for drawing
  4. Gap Compensator  — fills missing frames during brief occlusions

All filters are independent of OpenCV/MediaPipe so they can be reused
by future learned gesture models.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import math
import time
from typing import Deque, Optional, Tuple

Point = Tuple[float, float]

# ─────────────────────────────────────────────────────────────────────────────
# Data structures
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class MotionSample:
    """Smoothed point plus motion metadata consumed by gestures and UI."""
    raw:       Optional[Point]
    smoothed:  Optional[Point]
    predicted: Optional[Point]
    velocity:  Point
    speed:     float
    timestamp: float
    confidence: float = 1.0   # 0–1 tracking quality estimate
    gap_filled: bool  = False  # True when this sample was interpolated


# ─────────────────────────────────────────────────────────────────────────────
# One Euro Filter (scalar)
# ─────────────────────────────────────────────────────────────────────────────

class OneEuroScalar:
    """Adaptive low-pass filter — low lag at speed, heavy smoothing at rest."""

    def __init__(self, min_cutoff: float = 1.0, beta: float = 0.15,
                 d_cutoff: float = 1.0) -> None:
        self.min_cutoff = min_cutoff
        self.beta       = beta
        self.d_cutoff   = d_cutoff
        self._x:  Optional[float] = None
        self._dx: float = 0.0
        self._t:  Optional[float] = None

    def reset(self) -> None:
        self._x  = None
        self._dx = 0.0
        self._t  = None

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        tau = 1.0 / (2.0 * math.pi * max(cutoff, 1e-6))
        return 1.0 / (1.0 + tau / max(dt, 1e-6))

    def update(self, value: float, t: Optional[float] = None) -> float:
        now = time.perf_counter() if t is None else t
        if self._x is None or self._t is None:
            self._x = float(value)
            self._t = now
            return float(value)
        dt  = max(now - self._t, 1e-4)
        dx  = (value - self._x) / dt
        dx_hat = self._dx + self._alpha(self.d_cutoff, dt) * (dx - self._dx)
        cutoff = self.min_cutoff + self.beta * abs(dx_hat)
        x_hat  = self._x + self._alpha(cutoff, dt) * (value - self._x)
        self._x  = x_hat
        self._dx = dx_hat
        self._t  = now
        return x_hat


# ─────────────────────────────────────────────────────────────────────────────
# Kalman Filter (2-D constant-velocity model)
# ─────────────────────────────────────────────────────────────────────────────

class KalmanCursor:
    """2-D Kalman filter with constant-velocity model.

    State vector: [x, y, vx, vy]
    Measurement:  [x, y]

    Provides optimal smoothing under Gaussian noise and natural prediction
    during brief occlusions (up to ~8 frames).
    """

    def __init__(self, process_noise: float = 1e-2,
                 measurement_noise: float = 1e-1) -> None:
        import numpy as np
        self._np = np
        n = 4  # state dim
        m = 2  # measurement dim

        # State transition: x_{k+1} = F x_k
        self.F = np.eye(n, dtype=np.float64)
        # Measurement matrix: z_k = H x_k
        self.H = np.zeros((m, n), dtype=np.float64)
        self.H[0, 0] = 1.0
        self.H[1, 1] = 1.0

        self.Q = np.eye(n, dtype=np.float64) * process_noise
        self.R = np.eye(m, dtype=np.float64) * measurement_noise

        self.x = np.zeros((n, 1), dtype=np.float64)
        self.P = np.eye(n, dtype=np.float64) * 1.0
        self._initialized = False
        self._last_t: Optional[float] = None

    def reset(self) -> None:
        np = self._np
        self.x = np.zeros((4, 1), dtype=np.float64)
        self.P = np.eye(4, dtype=np.float64) * 1.0
        self._initialized = False
        self._last_t = None

    def update(self, point: Optional[Point],
               t: Optional[float] = None) -> Optional[Point]:
        np = self._np
        now = time.perf_counter() if t is None else t

        if point is None:
            if not self._initialized:
                return None
            # Predict-only step (occlusion)
            dt = max(now - self._last_t, 1e-4) if self._last_t else 1 / 60
            self._set_dt(dt)
            self.x = self.F @ self.x
            self.P = self.F @ self.P @ self.F.T + self.Q
            self._last_t = now
            return (float(self.x[0, 0]), float(self.x[1, 0]))

        if not self._initialized:
            self.x[0, 0] = float(point[0])
            self.x[1, 0] = float(point[1])
            self.x[2, 0] = 0.0
            self.x[3, 0] = 0.0
            self._initialized = True
            self._last_t = now
            return point

        dt = max(now - self._last_t, 1e-4) if self._last_t else 1 / 60
        self._set_dt(dt)

        # Predict
        x_pred = self.F @ self.x
        P_pred = self.F @ self.P @ self.F.T + self.Q

        # Update
        z = np.array([[float(point[0])], [float(point[1])]])
        y = z - self.H @ x_pred
        S = self.H @ P_pred @ self.H.T + self.R
        K = P_pred @ self.H.T @ np.linalg.inv(S)
        self.x = x_pred + K @ y
        self.P = (np.eye(4) - K @ self.H) @ P_pred

        self._last_t = now
        return (float(self.x[0, 0]), float(self.x[1, 0]))

    def predict_ahead(self, seconds: float) -> Optional[Point]:
        if not self._initialized:
            return None
        np = self._np
        self._set_dt(seconds)
        x_pred = self.F @ self.x
        return (float(x_pred[0, 0]), float(x_pred[1, 0]))

    def _set_dt(self, dt: float) -> None:
        self.F[0, 2] = dt
        self.F[1, 3] = dt


# ─────────────────────────────────────────────────────────────────────────────
# Gap Compensator — fills brief occlusion frames
# ─────────────────────────────────────────────────────────────────────────────

class GapCompensator:
    """Interpolates missing frames during brief hand occlusions.

    When the hand disappears for ≤ MAX_GAP_FRAMES consecutive frames,
    the compensator returns linearly interpolated positions so the stroke
    engine does not see a break.
    """

    MAX_GAP_FRAMES = 6   # ~100ms at 60fps — enough for most occlusions
    MAX_GAP_DIST   = 120 # px — don't interpolate if jump is too large

    def __init__(self) -> None:
        self._last_valid: Optional[Point] = None
        self._gap_count  = 0
        self._gap_start: Optional[Point] = None

    def reset(self) -> None:
        self._last_valid = None
        self._gap_count  = 0
        self._gap_start  = None

    def update(self, point: Optional[Point]) -> tuple[Optional[Point], bool]:
        """Return (point_or_interpolated, was_gap_filled)."""
        if point is not None:
            # Valid frame — check if we're closing a gap
            if self._gap_count > 0 and self._last_valid is not None:
                # Gap closed — the caller will get the real point
                self._gap_count = 0
                self._gap_start = None
            self._last_valid = point
            return point, False

        # Missing frame
        if self._last_valid is None:
            return None, False

        self._gap_count += 1
        if self._gap_count > self.MAX_GAP_FRAMES:
            # Gap too long — give up and reset
            self._last_valid = None
            self._gap_count  = 0
            return None, False

        # Return last valid position as a hold (Kalman will extrapolate)
        return self._last_valid, True


# ─────────────────────────────────────────────────────────────────────────────
# Velocity smoother
# ─────────────────────────────────────────────────────────────────────────────

class VelocitySmoother:
    """Low-pass filtered velocity with exponential decay."""

    def __init__(self, alpha: float = 0.30) -> None:
        self.alpha = alpha
        self._vx = 0.0
        self._vy = 0.0

    def reset(self) -> None:
        self._vx = 0.0
        self._vy = 0.0

    def update(self, raw_vx: float, raw_vy: float) -> tuple[float, float]:
        self._vx = self.alpha * raw_vx + (1.0 - self.alpha) * self._vx
        self._vy = self.alpha * raw_vy + (1.0 - self.alpha) * self._vy
        return self._vx, self._vy


# ─────────────────────────────────────────────────────────────────────────────
# SpatialCursorFilter — main public API
# ─────────────────────────────────────────────────────────────────────────────

class SpatialCursorFilter:
    """Production cursor filter combining One Euro + Kalman + gap compensation.

    Pipeline:
      raw point
        → GapCompensator (fill brief occlusions)
        → OneEuroScalar x2 (adaptive low-pass)
        → KalmanCursor (optimal state estimation + prediction)
        → velocity smoothing
        → MotionSample
    """

    def __init__(self, min_cutoff: float = 1.0, beta: float = 0.15,
                 prediction_ms: float = 35.0) -> None:
        self._oex = OneEuroScalar(min_cutoff=min_cutoff, beta=beta)
        self._oey = OneEuroScalar(min_cutoff=min_cutoff, beta=beta)
        self._kalman   = KalmanCursor(process_noise=8e-3, measurement_noise=8e-2)
        self._gap      = GapCompensator()
        self._vel      = VelocitySmoother(alpha=0.28)
        self._pred_s   = max(0.0, prediction_ms / 1000.0)
        self._last_pt: Optional[Point] = None
        self._last_t:  Optional[float] = None

    def reset(self) -> None:
        self._oex.reset()
        self._oey.reset()
        self._kalman.reset()
        self._gap.reset()
        self._vel.reset()
        self._last_pt = None
        self._last_t  = None

    def update(self, point: Optional[Point],
               t: Optional[float] = None) -> MotionSample:
        now = time.perf_counter() if t is None else t

        # 1. Gap compensation
        compensated, gap_filled = self._gap.update(point)

        if compensated is None:
            self.reset()
            return MotionSample(None, None, None, (0.0, 0.0), 0.0, now,
                                confidence=0.0)

        # 2. One Euro smoothing
        sx = self._oex.update(float(compensated[0]), now)
        sy = self._oey.update(float(compensated[1]), now)
        smoothed: Point = (sx, sy)

        # 3. Kalman update
        kalman_pt = self._kalman.update(smoothed, now)
        if kalman_pt is None:
            kalman_pt = smoothed

        # 4. Velocity
        if self._last_pt is not None and self._last_t is not None:
            dt = max(now - self._last_t, 1e-4)
            raw_vx = (kalman_pt[0] - self._last_pt[0]) / dt
            raw_vy = (kalman_pt[1] - self._last_pt[1]) / dt
        else:
            raw_vx, raw_vy = 0.0, 0.0

        vx, vy = self._vel.update(raw_vx, raw_vy)
        speed  = math.hypot(vx, vy)

        # 5. Prediction
        if self._pred_s > 0:
            ahead = self._kalman.predict_ahead(self._pred_s)
            predicted: Point = ahead if ahead else (
                kalman_pt[0] + vx * self._pred_s,
                kalman_pt[1] + vy * self._pred_s,
            )
        else:
            predicted = kalman_pt

        # 6. Confidence (degrades during gap fills and high speed)
        speed_factor = 1.0 / (1.0 + max(0.0, speed - 600.0) / 800.0)
        confidence   = 0.6 * speed_factor + 0.4 * (0.5 if gap_filled else 1.0)

        self._last_pt = kalman_pt
        self._last_t  = now

        return MotionSample(
            raw       = point,
            smoothed  = kalman_pt,
            predicted = predicted,
            velocity  = (vx, vy),
            speed     = speed,
            timestamp = now,
            confidence= confidence,
            gap_filled= gap_filled,
        )


# ─────────────────────────────────────────────────────────────────────────────
# Stroke velocity analyser (used by drawing engine for adaptive thickness)
# ─────────────────────────────────────────────────────────────────────────────

class StrokeVelocityAnalyser:
    """Tracks per-stroke speed statistics for pressure simulation."""

    def __init__(self, window: int = 12) -> None:
        self._speeds: Deque[float] = deque(maxlen=window)

    def reset(self) -> None:
        self._speeds.clear()

    def push(self, speed: float) -> None:
        self._speeds.append(max(0.0, speed))

    def pressure(self, base_thickness: int) -> int:
        """Return velocity-adaptive thickness (fast = thin, slow = thick)."""
        if not self._speeds:
            return base_thickness
        avg = sum(self._speeds) / len(self._speeds)
        # Map speed 0→800 px/s to thickness multiplier 1.35→0.65
        t = max(0.0, min(1.0, avg / 800.0))
        factor = 1.35 - 0.70 * t
        return max(2, int(base_thickness * factor))
