import cv2
import numpy as np
from enum import Enum
from colours import Colours
from dataclasses import dataclass
import copy

MAX_UNDO_STEPS = 20


class Tools(Enum):
    PEN    = 1
    ERASER = 2


@dataclass
class TextItem:
    text: str
    pos: tuple[int, int]          # baseline-left anchor used by cv2.putText
    scale: float
    colour_bgr: tuple[int, int, int]
    thickness: int = 2


class DrawingCanvas:
    def __init__(self, width, height):
        self.height = height
        self.width  = width
        self.canvas = np.zeros((self.height, self.width, 3), dtype=np.uint8)

        # undo stack – each entry is (canvas snapshot, text items snapshot)
        self._undo_stack: list[tuple[np.ndarray, list[TextItem]]] = []

        # Current drawing settings
        self.current_colour_name = Colours.RED.name
        self.current_colour      = Colours.RED
        self.thickness           = 15
        self.eraser_thickness    = 125
        self.current_tool        = Tools.PEN
        self.drawing             = False
        self.start_point         = None

        # snapshot taken at stroke start (pushed to undo on stop)
        self._stroke_snapshot: np.ndarray | None = None

        # Text layer (movable annotations)
        self.text_items: list[TextItem] = []
        self.selected_text_idx: int | None = None
        self._dragging_text_idx: int | None = None
        self._drag_offset: tuple[int, int] = (0, 0)

    # ── drawing ───────────────────────────────────────────────────────────────

    def draw(self, point):
        if not self.drawing or self.start_point is None:
            return
        if self.current_tool == Tools.PEN:
            cv2.line(self.canvas, self.start_point, point,
                     self.current_colour.value, self.thickness)
        elif self.current_tool == Tools.ERASER:
            cv2.line(self.canvas, self.start_point, point,
                     (0, 0, 0), self.eraser_thickness)
        self.start_point = point

    def start_drawing(self, point):
        # Save snapshot before the stroke begins
        self._stroke_snapshot = self.canvas.copy()
        self.drawing     = True
        self.start_point = point

    def stop_drawing(self):
        if self.drawing and self._stroke_snapshot is not None:
            # Only push to undo if the canvas actually changed
            if not np.array_equal(self.canvas, self._stroke_snapshot):
                self._push_undo(self._stroke_snapshot, self._clone_text_items())
            self._stroke_snapshot = None
        self.drawing     = False
        self.start_point = None

    # ── undo / clear ─────────────────────────────────────────────────────────

    def undo(self) -> bool:
        """Pop the last snapshot. Returns True if undo was available."""
        if not self._undo_stack:
            return False
        canvas_snapshot, text_snapshot = self._undo_stack.pop()
        self.canvas = canvas_snapshot
        self.text_items = text_snapshot
        self.selected_text_idx = None
        self._dragging_text_idx = None
        return True

    def clear(self):
        self._push_undo(self.canvas.copy(), self._clone_text_items())
        self.canvas = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        self.text_items = []
        self.selected_text_idx = None
        self._dragging_text_idx = None

    # ── setters ───────────────────────────────────────────────────────────────

    def set_colour(self, colour: str):
        self.current_colour_name = colour
        self.current_colour      = Colours[colour]

    def set_tool(self, tool: Tools):
        self.current_tool = tool

    # ── text annotations ──────────────────────────────────────────────────────

    def add_text(self, text: str, pos: tuple[int, int], scale: float | None = None):
        t = (text or "").strip()
        if not t:
            return False

        if scale is None:
            # map current brush thickness to a comfortable font scale
            scale = float(np.clip(0.6 + (self.thickness / 60.0) * 1.2, 0.5, 2.2))

        self._push_undo(self.canvas.copy(), self._clone_text_items())
        self.text_items.append(TextItem(
            text=t,
            pos=(int(pos[0]), int(pos[1])),
            scale=float(scale),
            colour_bgr=tuple(int(c) for c in self.current_colour.value),
            thickness=2
        ))
        self.selected_text_idx = len(self.text_items) - 1
        return True

    def hit_test_text(self, point: tuple[int, int], pad: int = 14) -> int | None:
        """Return top-most text index if the point is inside its padded bbox."""
        if not self.text_items:
            return None

        px, py = int(point[0]), int(point[1])
        # iterate reversed so last-added is on top
        for i in range(len(self.text_items) - 1, -1, -1):
            x, y, w, h = self._text_bbox(self.text_items[i])
            if (x - pad) <= px <= (x + w + pad) and (y - pad) <= py <= (y + h + pad):
                return i
        return None

    def start_drag_text(self, idx: int, point: tuple[int, int]):
        if idx < 0 or idx >= len(self.text_items):
            return
        self._dragging_text_idx = idx
        self.selected_text_idx = idx
        tx, ty = self.text_items[idx].pos
        self._drag_offset = (tx - int(point[0]), ty - int(point[1]))

    def drag_text(self, point: tuple[int, int]):
        if self._dragging_text_idx is None:
            return
        idx = self._dragging_text_idx
        ox, oy = self._drag_offset
        nx = int(point[0]) + ox
        ny = int(point[1]) + oy
        self.text_items[idx].pos = (nx, ny)

    def stop_drag_text(self):
        self._dragging_text_idx = None

    def adjust_selected_text_size(self, delta: float) -> bool:
        if self.selected_text_idx is None:
            return False
        idx = self.selected_text_idx
        if idx < 0 or idx >= len(self.text_items):
            self.selected_text_idx = None
            return False
        self.text_items[idx].scale = float(np.clip(self.text_items[idx].scale + delta, 0.4, 4.0))
        return True

    # ── output ────────────────────────────────────────────────────────────────

    def get_display(self):
        out = self.canvas.copy()
        self._render_text_layer(out)
        return out

    # ── private ───────────────────────────────────────────────────────────────

    def _push_undo(self, canvas_snapshot: np.ndarray, text_snapshot: list[TextItem]):
        if len(self._undo_stack) >= MAX_UNDO_STEPS:
            self._undo_stack.pop(0)
        self._undo_stack.append((canvas_snapshot, text_snapshot))

    def _clone_text_items(self) -> list[TextItem]:
        return copy.deepcopy(self.text_items)

    def _text_bbox(self, item: TextItem) -> tuple[int, int, int, int]:
        (tw, th), base = cv2.getTextSize(
            item.text, cv2.FONT_HERSHEY_SIMPLEX, item.scale, item.thickness
        )
        x, y = item.pos
        # y is baseline. bbox top-left is (x, y - th)
        return x, (y - th), tw, (th + base)

    def _render_text_layer(self, frame: np.ndarray):
        for i, item in enumerate(self.text_items):
            cv2.putText(frame, item.text, item.pos,
                        cv2.FONT_HERSHEY_SIMPLEX, item.scale,
                        item.colour_bgr, item.thickness, cv2.LINE_AA)

            if self.selected_text_idx == i:
                x, y, w, h = self._text_bbox(item)
                cv2.rectangle(frame, (x - 8, y - 8), (x + w + 8, y + h + 8),
                              (255, 255, 255), 2)
