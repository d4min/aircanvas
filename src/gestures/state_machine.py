"""Temporal gesture state machine for AirCanvas.

Raw landmark measurements are converted into stable interaction states before
any UI, drawing, or OS-control action is allowed to run. This keeps false
positives from directly triggering clicks or strokes.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math
import time
from typing import Optional

from tracking.hand import HandFrame
from smoothing.filters import MotionSample


class GestureState(Enum):
    IDLE = "idle"
    HOVER = "hover"
    POINT = "point"
    CLICK_READY = "click_ready"
    CLICK = "click"
    DRAG = "drag"
    SCROLL = "scroll"
    DRAW = "draw"
    PAUSED = "paused"


@dataclass
class GestureEvent:
    state: GestureState
    previous_state: GestureState
    cursor: Optional[tuple[int, int]]
    confidence: float
    pinch_ratio: float
    click: bool = False
    right_click: bool = False
    drag_active: bool = False
    scroll_delta: int = 0
    label: str = "Idle"


class GestureStateMachine:
    """Debounced state recognizer with pinch velocity and hold timing."""

    def __init__(self) -> None:
        self.state = GestureState.IDLE
        self._last_pinch_ratio: Optional[float] = None
        self._last_time: Optional[float] = None
        self._pinch_started_at: Optional[float] = None
        self._last_click_at = 0.0
        self._drag_started_at: Optional[float] = None
        self._last_scroll_y: Optional[int] = None

        self.click_enter_ratio = 0.30
        self.click_exit_ratio = 0.42
        self.click_min_duration = 0.045
        self.click_max_duration = 0.45
        self.click_velocity_threshold = -0.85
        self.click_debounce_s = 0.32
        self.drag_hold_s = 0.08  # reduced from 0.34 → near-instant pen start
        self.scroll_gain = 0.12

    def reset(self) -> GestureEvent:
        previous = self.state
        self.state = GestureState.IDLE
        self._last_pinch_ratio = None
        self._last_time = None
        self._pinch_started_at = None
        self._drag_started_at = None
        self._last_scroll_y = None
        return GestureEvent(self.state, previous, None, 0.0, 1.0, label="Idle")

    def update(self, hand: Optional[HandFrame], motion: MotionSample) -> GestureEvent:
        now = motion.timestamp if motion else time.perf_counter()
        if hand is None or not hand.present or motion.predicted is None:
            return self.reset()

        fingers = hand.fingers_extended()
        index_only = fingers[1] and not any(fingers[2:])
        open_palm = all(fingers)
        two_finger = fingers[1] and fingers[2] and not fingers[3] and not fingers[4]
        fist = not any(fingers[1:])
        pinch_ratio = hand.pinch_ratio(4, 8)
        middle_pinch_ratio = hand.pinch_ratio(4, 12)

        dt = max(now - self._last_time, 1e-4) if self._last_time else 1 / 30
        pinch_velocity = 0.0 if self._last_pinch_ratio is None else (pinch_ratio - self._last_pinch_ratio) / dt

        previous = self.state
        click = False
        right_click = False
        scroll_delta = 0

        # Pen-draw posture: index+middle extended, other fingers curled, pinch active.
        # We detect this BEFORE the generic pinch path so it gets priority.
        other_curled = not fingers[3] and not fingers[4]
        pen_posture = fingers[1] and other_curled  # index up, ring+pinky down

        if open_palm:
            # Teacher UX: an open palm is the universal safe/paused gesture.
            self.state = GestureState.PAUSED
            self._pinch_started_at = None
        elif fist:
            self.state = GestureState.HOVER
            self._pinch_started_at = None
        elif two_finger:
            self.state = GestureState.SCROLL
            y = hand.middle_tip[1] if hand.middle_tip else None
            if y is not None and self._last_scroll_y is not None:
                scroll_delta = int((self._last_scroll_y - y) * self.scroll_gain)
            self._last_scroll_y = y
            self._pinch_started_at = None
        elif middle_pinch_ratio < self.click_enter_ratio and not pen_posture:
            self.state = GestureState.CLICK_READY
            right_click = (now - self._last_click_at) > self.click_debounce_s
            if right_click:
                self._last_click_at = now
        elif pinch_ratio < self.click_enter_ratio:
            if self._pinch_started_at is None:
                self._pinch_started_at = now
                self._drag_started_at = now
                # If pen posture is already active, go straight to DRAW
                self.state = GestureState.DRAW if pen_posture else GestureState.CLICK_READY
            else:
                held = now - self._pinch_started_at
                if pen_posture:
                    # Pen posture + pinch = draw immediately, no hold wait
                    self.state = GestureState.DRAW
                elif held >= self.drag_hold_s:
                    self.state = GestureState.DRAG
                else:
                    self.state = GestureState.CLICK_READY
        elif self._pinch_started_at is not None:
            held = now - self._pinch_started_at
            eligible_duration = self.click_min_duration <= held <= self.click_max_duration
            eligible_velocity = pinch_velocity > abs(self.click_velocity_threshold) or previous == GestureState.CLICK_READY
            if pinch_ratio > self.click_exit_ratio and eligible_duration and eligible_velocity and now - self._last_click_at > self.click_debounce_s:
                click = True
                self._last_click_at = now
                self.state = GestureState.CLICK
            else:
                self.state = GestureState.POINT if index_only else GestureState.HOVER
            self._pinch_started_at = None
            self._drag_started_at = None
        elif index_only:
            self.state = GestureState.POINT
        else:
            self.state = GestureState.HOVER
            self._pinch_started_at = None

        if self.state != GestureState.SCROLL:
            self._last_scroll_y = None

        # Legacy fallback: DRAG + pen posture → DRAW
        if self.state == GestureState.DRAG and pen_posture:
            self.state = GestureState.DRAW

        confidence = self._confidence(hand, motion, pinch_ratio, open_palm, index_only)
        cursor = (int(motion.predicted[0]), int(motion.predicted[1]))
        label = self._label(self.state, click, right_click)

        self._last_pinch_ratio = pinch_ratio
        self._last_time = now
        return GestureEvent(
            state=self.state,
            previous_state=previous,
            cursor=cursor,
            confidence=confidence,
            pinch_ratio=pinch_ratio,
            click=click,
            right_click=right_click,
            drag_active=self.state in (GestureState.DRAG, GestureState.DRAW),
            scroll_delta=scroll_delta,
            label=label,
        )

    def _confidence(self, hand: HandFrame, motion: MotionSample, pinch_ratio: float, open_palm: bool, index_only: bool) -> float:
        tracking = max(0.0, min(1.0, hand.confidence or 0.85))
        stability = 1.0 / (1.0 + max(0.0, motion.speed - 850.0) / 900.0)
        posture = 0.85 if (open_palm or index_only or pinch_ratio < self.click_exit_ratio) else 0.65
        return max(0.0, min(1.0, 0.45 * tracking + 0.35 * stability + 0.20 * posture))

    @staticmethod
    def _label(state: GestureState, click: bool, right_click: bool) -> str:
        if click:
            return "Click"
        if right_click:
            return "Right Click"
        return {
            GestureState.IDLE: "Idle",
            GestureState.HOVER: "Ready",
            GestureState.POINT: "Point",
            GestureState.CLICK_READY: "Pinch Ready",
            GestureState.CLICK: "Click",
            GestureState.DRAG: "Drag",
            GestureState.SCROLL: "Scroll",
            GestureState.DRAW: "Air Draw",
            GestureState.PAUSED: "Open Palm Pause",
        }[state]

# TODO(ai): Feed GestureEvent sequences into a temporal transformer/LSTM for
# personalized gesture learning and custom gesture training.
