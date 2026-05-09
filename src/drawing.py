"""Production stroke engine for AirCanvas.

Key improvements over the original:
  • Temporal stroke buffer — strokes survive brief gesture dropouts (up to
    STROKE_RESUME_FRAMES consecutive non-DRAW frames) without breaking.
  • Bézier curve smoothing — raw point sequences are rendered as smooth
    cubic Bézier chains, eliminating the jagged connect-the-dots look.
  • Gap interpolation — when a stroke resumes after a short break, the
    engine interpolates the missing segment so the line stays continuous.
  • Velocity-adaptive thickness — fast strokes are thinner, slow strokes
    are thicker, simulating natural pen pressure.
  • Anti-jitter dead zone — sub-pixel movements at rest are suppressed.
  • Clean undo — only one undo entry per logical stroke (not per segment).
"""

from __future__ import annotations

import copy
from collections import deque
from dataclasses import dataclass
from enum import Enum
from typing import Deque, List, Optional, Tuple

import cv2
import numpy as np

from colours import Colours
from smoothing.filters import StrokeVelocityAnalyser

# ─────────────────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────────────────

MAX_UNDO_STEPS      = 24
STROKE_RESUME_FRAMES = 5    # frames of non-DRAW state before stroke breaks
MIN_SEGMENT_PX      = 2.0   # ignore sub-pixel jitter
BEZIER_SMOOTH_ALPHA = 0.5   # control-point tension (0=sharp, 1=very smooth)


# ─────────────────────────────────────────────────────────────────────────────
# Data types
# ─────────────────────────────────────────────────────────────────────────────

class Tools(Enum):
    PEN    = 1
    ERASER = 2


@dataclass
class TextItem:
    text:       str
    pos:        Tuple[int, int]
    scale:      float
    colour_bgr: Tuple[int, int, int]
    thickness:  int = 2


# ─────────────────────────────────────────────────────────────────────────────
# Bézier helpers
# ─────────────────────────────────────────────────────────────────────────────

def _bezier_chain(pts: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
    """Convert a polyline into a smooth cubic Bézier chain.

    Uses Catmull-Rom → Bézier conversion so the curve passes through every
    input point while remaining C1 continuous.
    """
    if len(pts) < 3:
        return pts

    out: List[Tuple[int, int]] = [pts[0]]
    n = len(pts)

    for i in range(1, n - 1):
        p0 = pts[max(0, i - 1)]
        p1 = pts[i]
        p2 = pts[min(n - 1, i + 1)]

        # Catmull-Rom control points
        cp1x = p1[0] + (p2[0] - p0[0]) * BEZIER_SMOOTH_ALPHA / 6
        cp1y = p1[1] + (p2[1] - p0[1]) * BEZIER_SMOOTH_ALPHA / 6
        cp2x = p2[0] - (pts[min(n - 1, i + 2)][0] - p1[0]) * BEZIER_SMOOTH_ALPHA / 6
        cp2y = p2[1] - (pts[min(n - 1, i + 2)][1] - p1[1]) * BEZIER_SMOOTH_ALPHA / 6

        # Sample the cubic Bézier at ~4 intermediate points
        steps = max(4, int(np.hypot(p2[0] - p1[0], p2[1] - p1[1]) / 4))
        for t_idx in range(1, steps + 1):
            t  = t_idx / steps
            mt = 1.0 - t
            x  = (mt**3 * p1[0]
                  + 3 * mt**2 * t * cp1x
                  + 3 * mt * t**2 * cp2x
                  + t**3 * p2[0])
            y  = (mt**3 * p1[1]
                  + 3 * mt**2 * t * cp1y
                  + 3 * mt * t**2 * cp2y
                  + t**3 * p2[1])
            out.append((int(x), int(y)))

    out.append(pts[-1])
    return out


def _interpolate_gap(a: Tuple[int, int], b: Tuple[int, int],
                     steps: int = 8) -> List[Tuple[int, int]]:
    """Linear interpolation between two points to fill a gap."""
    if steps <= 1:
        return [a, b]
    pts = []
    for i in range(steps + 1):
        t = i / steps
        pts.append((int(a[0] + (b[0] - a[0]) * t),
                    int(a[1] + (b[1] - a[1]) * t)))
    return pts


# ─────────────────────────────────────────────────────────────────────────────
# Stroke buffer
# ─────────────────────────────────────────────────────────────────────────────

class StrokeBuffer:
    """Accumulates raw points for one logical stroke.

    The buffer survives up to STROKE_RESUME_FRAMES consecutive frames where
    drawing is not active — this prevents micro-breaks from splitting strokes.
    """

    def __init__(self) -> None:
        self._pts:         List[Tuple[int, int]] = []
        self._gap_frames:  int = 0
        self._last_pt:     Optional[Tuple[int, int]] = None
        self._vel_analyser = StrokeVelocityAnalyser(window=10)

    @property
    def active(self) -> bool:
        return bool(self._pts) and self._gap_frames <= STROKE_RESUME_FRAMES

    @property
    def points(self) -> List[Tuple[int, int]]:
        return self._pts

    def push(self, pt: Tuple[int, int], speed: float = 0.0) -> bool:
        """Add a point. Returns True if this is a gap-fill (interpolated)."""
        gap_filled = False

        if self._gap_frames > 0 and self._last_pt is not None:
            # Fill the gap with interpolated points
            gap_pts = _interpolate_gap(self._last_pt, pt,
                                       steps=min(self._gap_frames * 2, 12))
            self._pts.extend(gap_pts[1:])  # skip duplicate of last_pt
            gap_filled = True

        self._gap_frames = 0

        # Anti-jitter: skip sub-pixel movements
        if self._last_pt is not None:
            dist = np.hypot(pt[0] - self._last_pt[0], pt[1] - self._last_pt[1])
            if dist < MIN_SEGMENT_PX:
                return gap_filled

        self._pts.append(pt)
        self._last_pt = pt
        self._vel_analyser.push(speed)
        return gap_filled

    def mark_gap(self) -> bool:
        """Called when drawing is not active this frame.
        Returns True if the stroke should be considered broken (gap too long).
        """
        self._gap_frames += 1
        return self._gap_frames > STROKE_RESUME_FRAMES

    def pressure(self, base: int) -> int:
        return self._vel_analyser.pressure(base)

    def reset(self) -> None:
        self._pts         = []
        self._gap_frames  = 0
        self._last_pt     = None
        self._vel_analyser.reset()


# ─────────────────────────────────────────────────────────────────────────────
# Drawing canvas
# ─────────────────────────────────────────────────────────────────────────────

class DrawingCanvas:
    """High-fidelity drawing surface with stroke buffering and Bézier smoothing."""

    def __init__(self, width: int, height: int) -> None:
        self.width  = width
        self.height = height
        self.canvas = np.zeros((height, width, 3), dtype=np.uint8)

        # Undo stack — one entry per logical stroke
        self._undo_stack: List[Tuple[np.ndarray, List[TextItem]]] = []

        # Drawing state
        self.current_colour_name = Colours.RED.name
        self.current_colour      = Colours.RED
        self.thickness           = 15
        self.eraser_thickness    = 125
        self.current_tool        = Tools.PEN

        # Stroke engine
        self._stroke = StrokeBuffer()
        self._stroke_snapshot: Optional[np.ndarray] = None  # canvas before stroke

        # Text annotations
        self.text_items:          List[TextItem]  = []
        self.selected_text_idx:   Optional[int]   = None
        self._dragging_text_idx:  Optional[int]   = None
        self._drag_offset:        Tuple[int, int] = (0, 0)

    # ── Public drawing API ────────────────────────────────────────────────────

    @property
    def drawing(self) -> bool:
        return self._stroke.active

    def start_drawing(self, point: Tuple[int, int],
                      speed: float = 0.0) -> None:
        """Begin a new stroke or resume an existing one."""
        if not self._stroke.active:
            # Brand-new stroke — save undo snapshot
            self._stroke_snapshot = self.canvas.copy()
            self._stroke.reset()
        self._stroke.push(point, speed)

    def draw(self, point: Tuple[int, int], speed: float = 0.0) -> None:
        """Extend the current stroke to point."""
        if not self._stroke.active:
            self.start_drawing(point, speed)
            return
        self._stroke.push(point, speed)
        self._render_stroke_tail()

    def pause_drawing(self) -> None:
        """Called when drawing is not active this frame.

        The stroke survives for STROKE_RESUME_FRAMES frames before breaking.
        """
        if not self._stroke.active:
            return
        broken = self._stroke.mark_gap()
        if broken:
            self.stop_drawing()

    def stop_drawing(self) -> None:
        """Finalise the current stroke and push to undo stack."""
        if not self._stroke.active and self._stroke_snapshot is None:
            return
        # Render the complete smoothed stroke
        self._render_full_stroke()
        if self._stroke_snapshot is not None:
            if not np.array_equal(self.canvas, self._stroke_snapshot):
                self._push_undo(self._stroke_snapshot, self._clone_text())
            self._stroke_snapshot = None
        self._stroke.reset()

    def stop_drawing_immediate(self) -> None:
        """Hard stop — used when tool changes or canvas is cleared."""
        self._stroke.reset()
        self._stroke_snapshot = None

    # ── Undo / clear ─────────────────────────────────────────────────────────

    def undo(self) -> bool:
        if not self._undo_stack:
            return False
        canvas_snap, text_snap = self._undo_stack.pop()
        self.canvas     = canvas_snap
        self.text_items = text_snap
        self.selected_text_idx  = None
        self._dragging_text_idx = None
        self.stop_drawing_immediate()
        return True

    def clear(self) -> None:
        self._push_undo(self.canvas.copy(), self._clone_text())
        self.canvas     = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        self.text_items = []
        self.selected_text_idx  = None
        self._dragging_text_idx = None
        self.stop_drawing_immediate()

    # ── Setters ───────────────────────────────────────────────────────────────

    def set_colour(self, colour: str) -> None:
        self.current_colour_name = colour
        self.current_colour      = Colours[colour]

    def set_tool(self, tool: Tools) -> None:
        if tool != self.current_tool:
            self.stop_drawing()
        self.current_tool = tool

    # ── Text annotations ──────────────────────────────────────────────────────

    def add_text(self, text: str, pos: Tuple[int, int],
                 scale: Optional[float] = None) -> bool:
        t = (text or "").strip()
        if not t:
            return False
        if scale is None:
            scale = float(np.clip(0.6 + (self.thickness / 60.0) * 1.2, 0.5, 2.2))
        self._push_undo(self.canvas.copy(), self._clone_text())
        self.text_items.append(TextItem(
            text=t, pos=(int(pos[0]), int(pos[1])),
            scale=float(scale),
            colour_bgr=tuple(int(c) for c in self.current_colour.value),
            thickness=2,
        ))
        self.selected_text_idx = len(self.text_items) - 1
        return True

    def hit_test_text(self, point: Tuple[int, int], pad: int = 14) -> Optional[int]:
        if not self.text_items:
            return None
        px, py = int(point[0]), int(point[1])
        for i in range(len(self.text_items) - 1, -1, -1):
            x, y, w, h = self._text_bbox(self.text_items[i])
            if (x - pad) <= px <= (x + w + pad) and (y - pad) <= py <= (y + h + pad):
                return i
        return None

    def start_drag_text(self, idx: int, point: Tuple[int, int]) -> None:
        if 0 <= idx < len(self.text_items):
            self._dragging_text_idx = idx
            self.selected_text_idx  = idx
            tx, ty = self.text_items[idx].pos
            self._drag_offset = (tx - int(point[0]), ty - int(point[1]))

    def drag_text(self, point: Tuple[int, int]) -> None:
        if self._dragging_text_idx is None:
            return
        ox, oy = self._drag_offset
        self.text_items[self._dragging_text_idx].pos = (
            int(point[0]) + ox, int(point[1]) + oy)

    def stop_drag_text(self) -> None:
        self._dragging_text_idx = None

    def adjust_selected_text_size(self, delta: float) -> bool:
        if self.selected_text_idx is None:
            return False
        idx = self.selected_text_idx
        if not (0 <= idx < len(self.text_items)):
            self.selected_text_idx = None
            return False
        self.text_items[idx].scale = float(
            np.clip(self.text_items[idx].scale + delta, 0.4, 4.0))
        return True

    # ── Output ────────────────────────────────────────────────────────────────

    def get_display(self) -> np.ndarray:
        out = self.canvas.copy()
        self._render_text_layer(out)
        return out

    # ── Private rendering ─────────────────────────────────────────────────────

    def _render_stroke_tail(self) -> None:
        """Incrementally render the last 2 points of the stroke buffer."""
        pts = self._stroke.points
        if len(pts) < 2:
            return
        a, b = pts[-2], pts[-1]
        thick = self._current_thickness()
        if self.current_tool == Tools.PEN:
            cv2.line(self.canvas, a, b, self.current_colour.value, thick,
                     cv2.LINE_AA)
        else:
            cv2.line(self.canvas, a, b, (0, 0, 0), self.eraser_thickness,
                     cv2.LINE_AA)

    def _render_full_stroke(self) -> None:
        """Re-render the entire stroke using Bézier smoothing.

        Called at stroke end to replace the incremental segments with a
        smooth curve. We restore the pre-stroke snapshot first so the
        incremental segments don't double-draw.
        """
        pts = self._stroke.points
        if not pts:
            return

        if self._stroke_snapshot is not None:
            self.canvas = self._stroke_snapshot.copy()

        if self.current_tool == Tools.ERASER:
            # Eraser doesn't need Bézier — just draw thick black line
            for i in range(1, len(pts)):
                cv2.line(self.canvas, pts[i - 1], pts[i],
                         (0, 0, 0), self.eraser_thickness, cv2.LINE_AA)
            return

        if len(pts) < 3:
            # Too short for Bézier — draw direct
            for i in range(1, len(pts)):
                cv2.line(self.canvas, pts[i - 1], pts[i],
                         self.current_colour.value, self._current_thickness(),
                         cv2.LINE_AA)
            return

        # Smooth the full stroke
        smooth_pts = _bezier_chain(pts)
        thick = self._current_thickness()
        colour = self.current_colour.value

        for i in range(1, len(smooth_pts)):
            cv2.line(self.canvas, smooth_pts[i - 1], smooth_pts[i],
                     colour, thick, cv2.LINE_AA)

    def _current_thickness(self) -> int:
        return self._stroke.pressure(self.thickness)

    def _push_undo(self, canvas_snap: np.ndarray,
                   text_snap: List[TextItem]) -> None:
        if len(self._undo_stack) >= MAX_UNDO_STEPS:
            self._undo_stack.pop(0)
        self._undo_stack.append((canvas_snap, text_snap))

    def _clone_text(self) -> List[TextItem]:
        return copy.deepcopy(self.text_items)

    def _text_bbox(self, item: TextItem) -> Tuple[int, int, int, int]:
        (tw, th), base = cv2.getTextSize(
            item.text, cv2.FONT_HERSHEY_SIMPLEX, item.scale, item.thickness)
        x, y = item.pos
        return x, (y - th), tw, (th + base)

    def _render_text_layer(self, frame: np.ndarray) -> None:
        for i, item in enumerate(self.text_items):
            cv2.putText(frame, item.text, item.pos,
                        cv2.FONT_HERSHEY_SIMPLEX, item.scale,
                        item.colour_bgr, item.thickness, cv2.LINE_AA)
            if self.selected_text_idx == i:
                x, y, w, h = self._text_bbox(item)
                cv2.rectangle(frame, (x - 8, y - 8),
                              (x + w + 8, y + h + 8), (255, 255, 255), 2)
