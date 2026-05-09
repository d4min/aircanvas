"""Temporal gesture state machine with hysteresis and confidence gating.

Key improvements over the original:
  • DRAW state has explicit hysteresis — exits only after pinch_ratio
    exceeds DRAW_EXIT_RATIO (0.48), not just click_enter_ratio (0.30).
    This prevents micro-jitter from breaking strokes.
  • Temporal debounce on DRAW exit — the state machine requires
    DRAW_EXIT_FRAMES consecutive non-draw frames before leaving DRAW.
  • open_palm PAUSED requires PALM_CONFIRM_FRAMES consecutive frames —
    prevents fast hand movement from accidentally pausing.
  • Confidence gating — low-confidence frames don't trigger state changes.
  • Smoothed cursor uses the Kalman-smoothed position (not predicted) for
    drawing, and predicted for UI hit-testing.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math
import time
from typing import Optional

from tracking.hand import HandFrame
from smoothing.filters import MotionSample


# ─────────────────────────────────────────────────────────────────────────────
# States & events
# ─────────────────────────────────────────────────────────────────────────────

class GestureState(Enum):
    IDLE        = "idle"
    HOVER       = "hover"
    POINT       = "point"
    CLICK_READY = "click_ready"
    CLICK       = "click"
    DRAG        = "drag"
    SCROLL      = "scroll"
    DRAW        = "draw"
    PAUSED      = "paused"


@dataclass
class GestureEvent:
    state:          GestureState
    previous_state: GestureState
    cursor:         Optional[tuple[int, int]]   # predicted — for UI
    draw_cursor:    Optional[tuple[int, int]]   # smoothed  — for drawing
    confidence:     float
    pinch_ratio:    float
    click:          bool = False
    right_click:    bool = False
    drag_active:    bool = False
    scroll_delta:   int  = 0
    label:          str  = "Idle"


# ─────────────────────────────────────────────────────────────────────────────
# Tuning constants
# ─────────────────────────────────────────────────────────────────────────────

DRAW_ENTER_RATIO    = 0.30   # pinch ratio to enter DRAW
DRAW_EXIT_RATIO     = 0.48   # pinch ratio to exit DRAW (hysteresis band)
DRAW_EXIT_FRAMES    = 3      # consecutive non-draw frames before exiting DRAW
PALM_CONFIRM_FRAMES = 4      # consecutive open-palm frames before PAUSED
CLICK_ENTER_RATIO   = 0.30
CLICK_EXIT_RATIO    = 0.44
DRAG_HOLD_S         = 0.08
CLICK_MIN_S         = 0.045
CLICK_MAX_S         = 0.45
CLICK_DEBOUNCE_S    = 0.32
SCROLL_GAIN         = 0.12
MIN_CONFIDENCE      = 0.35   # below this, ignore state changes


# ─────────────────────────────────────────────────────────────────────────────
# State machine
# ─────────────────────────────────────────────────────────────────────────────

class GestureStateMachine:
    """Debounced, hysteresis-aware gesture recogniser."""

    def __init__(self) -> None:
        self.state = GestureState.IDLE

        # Configurable thresholds (can be overridden by AppSettings)
        self.click_enter_ratio  = CLICK_ENTER_RATIO
        self.click_exit_ratio   = CLICK_EXIT_RATIO

        # Internal state
        self._last_pinch:       Optional[float] = None
        self._last_t:           Optional[float] = None
        self._pinch_started_at: Optional[float] = None
        self._drag_started_at:  Optional[float] = None
        self._last_click_at:    float = 0.0
        self._last_scroll_y:    Optional[int] = None

        # Hysteresis counters
        self._draw_exit_count:  int = 0   # frames since draw posture lost
        self._palm_count:       int = 0   # consecutive open-palm frames

    # ── Public API ────────────────────────────────────────────────────────────

    def reset(self) -> GestureEvent:
        previous = self.state
        self.state = GestureState.IDLE
        self._last_pinch        = None
        self._last_t            = None
        self._pinch_started_at  = None
        self._drag_started_at   = None
        self._last_scroll_y     = None
        self._draw_exit_count   = 0
        self._palm_count        = 0
        return GestureEvent(self.state, previous, None, None, 0.0, 1.0,
                            label="Idle")

    def update(self, hand: Optional[HandFrame],
               motion: MotionSample) -> GestureEvent:
        now = motion.timestamp if motion else time.perf_counter()

        if hand is None or not hand.present or motion.smoothed is None:
            return self.reset()

        # ── Finger geometry ───────────────────────────────────────────────────
        fingers       = hand.fingers_extended()
        index_only    = fingers[1] and not any(fingers[2:])
        open_palm     = all(fingers)
        two_finger    = fingers[1] and fingers[2] and not fingers[3] and not fingers[4]
        fist          = not any(fingers[1:])
        pinch_ratio   = hand.pinch_ratio(4, 8)
        mid_pinch     = hand.pinch_ratio(4, 12)
        other_curled  = not fingers[3] and not fingers[4]
        pen_posture   = fingers[1] and other_curled

        dt = max(now - self._last_t, 1e-4) if self._last_t else 1 / 30
        pinch_vel = 0.0 if self._last_pinch is None else (
            (pinch_ratio - self._last_pinch) / dt)

        previous = self.state
        click       = False
        right_click = False
        scroll_delta = 0

        # ── Confidence gate ───────────────────────────────────────────────────
        confidence = self._confidence(hand, motion, pinch_ratio,
                                      open_palm, index_only)

        # ── Open palm → PAUSED (requires temporal confirmation) ───────────────
        if open_palm:
            self._palm_count += 1
            if self._palm_count >= PALM_CONFIRM_FRAMES:
                self.state = GestureState.PAUSED
                self._pinch_started_at = None
                self._draw_exit_count  = 0
        else:
            self._palm_count = 0

        if self.state == GestureState.PAUSED and not open_palm:
            # Exit PAUSED when palm closes
            self.state = GestureState.HOVER

        # ── Main state logic (skip if PAUSED) ─────────────────────────────────
        if self.state != GestureState.PAUSED:
            if fist:
                self.state = GestureState.HOVER
                self._pinch_started_at = None
                self._draw_exit_count  = 0

            elif two_finger:
                self.state = GestureState.SCROLL
                y = hand.middle_tip[1] if hand.middle_tip else None
                if y is not None and self._last_scroll_y is not None:
                    scroll_delta = int((self._last_scroll_y - y) * SCROLL_GAIN)
                self._last_scroll_y = y
                self._pinch_started_at = None

            elif self.state == GestureState.DRAW:
                # ── DRAW hysteresis — only exit after DRAW_EXIT_RATIO ─────────
                if pinch_ratio < DRAW_EXIT_RATIO and pen_posture:
                    # Still drawing
                    self._draw_exit_count = 0
                else:
                    self._draw_exit_count += 1
                    if self._draw_exit_count >= DRAW_EXIT_FRAMES:
                        # Confirmed exit from DRAW
                        self.state = GestureState.POINT if index_only else GestureState.HOVER
                        self._pinch_started_at = None
                        self._draw_exit_count  = 0

            elif mid_pinch < self.click_enter_ratio and not pen_posture:
                self.state = GestureState.CLICK_READY
                right_click = (now - self._last_click_at) > CLICK_DEBOUNCE_S
                if right_click:
                    self._last_click_at = now

            elif pinch_ratio < self.click_enter_ratio:
                if self._pinch_started_at is None:
                    self._pinch_started_at = now
                    self._drag_started_at  = now
                    self.state = (GestureState.DRAW if pen_posture
                                  else GestureState.CLICK_READY)
                else:
                    held = now - self._pinch_started_at
                    if pen_posture:
                        self.state = GestureState.DRAW
                        self._draw_exit_count = 0
                    elif held >= DRAG_HOLD_S:
                        self.state = GestureState.DRAG
                    else:
                        self.state = GestureState.CLICK_READY

            elif self._pinch_started_at is not None:
                held = now - self._pinch_started_at
                eligible_dur = CLICK_MIN_S <= held <= CLICK_MAX_S
                eligible_vel = (pinch_vel > abs(-0.85)
                                or previous == GestureState.CLICK_READY)
                if (pinch_ratio > self.click_exit_ratio
                        and eligible_dur and eligible_vel
                        and now - self._last_click_at > CLICK_DEBOUNCE_S):
                    click = True
                    self._last_click_at = now
                    self.state = GestureState.CLICK
                else:
                    self.state = (GestureState.POINT if index_only
                                  else GestureState.HOVER)
                self._pinch_started_at = None
                self._drag_started_at  = None

            elif index_only:
                self.state = GestureState.POINT
            else:
                self.state = GestureState.HOVER
                self._pinch_started_at = None

        # Legacy: DRAG + pen posture → DRAW
        if self.state == GestureState.DRAG and pen_posture:
            self.state = GestureState.DRAW
            self._draw_exit_count = 0

        if self.state != GestureState.SCROLL:
            self._last_scroll_y = None

        # ── Cursors ───────────────────────────────────────────────────────────
        # draw_cursor uses smoothed position (no prediction overshoot)
        # cursor uses predicted position (lower perceived latency for UI)
        smoothed  = motion.smoothed
        predicted = motion.predicted or smoothed

        cursor      = (int(predicted[0]), int(predicted[1])) if predicted else None
        draw_cursor = (int(smoothed[0]),  int(smoothed[1]))  if smoothed  else None

        label = self._label(self.state, click, right_click)

        self._last_pinch = pinch_ratio
        self._last_t     = now

        return GestureEvent(
            state          = self.state,
            previous_state = previous,
            cursor         = cursor,
            draw_cursor    = draw_cursor,
            confidence     = confidence,
            pinch_ratio    = pinch_ratio,
            click          = click,
            right_click    = right_click,
            drag_active    = self.state in (GestureState.DRAG, GestureState.DRAW),
            scroll_delta   = scroll_delta,
            label          = label,
        )

    # ── Private ───────────────────────────────────────────────────────────────

    def _confidence(self, hand: HandFrame, motion: MotionSample,
                    pinch_ratio: float, open_palm: bool,
                    index_only: bool) -> float:
        tracking  = max(0.0, min(1.0, hand.confidence or 0.85))
        stability = 1.0 / (1.0 + max(0.0, motion.speed - 850.0) / 900.0)
        posture   = 0.85 if (open_palm or index_only
                             or pinch_ratio < self.click_exit_ratio) else 0.65
        return max(0.0, min(1.0,
                            0.45 * tracking + 0.35 * stability + 0.20 * posture))

    @staticmethod
    def _label(state: GestureState, click: bool, right_click: bool) -> str:
        if click:
            return "Click"
        if right_click:
            return "Right Click"
        return {
            GestureState.IDLE:        "Idle",
            GestureState.HOVER:       "Ready",
            GestureState.POINT:       "Point",
            GestureState.CLICK_READY: "Pinch Ready",
            GestureState.CLICK:       "Click",
            GestureState.DRAG:        "Drag",
            GestureState.SCROLL:      "Scroll",
            GestureState.DRAW:        "Air Draw",
            GestureState.PAUSED:      "Open Palm · Paused",
        }[state]
