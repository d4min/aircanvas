import cv2
import numpy as np
from enum import Enum
from colours import Colours

MAX_UNDO_STEPS = 20


class Tools(Enum):
    PEN    = 1
    ERASER = 2


class DrawingCanvas:
    def __init__(self, width, height):
        self.height = height
        self.width  = width
        self.canvas = np.zeros((self.height, self.width, 3), dtype=np.uint8)

        # undo stack – each entry is a full canvas snapshot
        self._undo_stack: list[np.ndarray] = []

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
                self._push_undo(self._stroke_snapshot)
            self._stroke_snapshot = None
        self.drawing     = False
        self.start_point = None

    # ── undo / clear ─────────────────────────────────────────────────────────

    def undo(self) -> bool:
        """Pop the last snapshot. Returns True if undo was available."""
        if not self._undo_stack:
            return False
        self.canvas = self._undo_stack.pop()
        return True

    def clear(self):
        self._push_undo(self.canvas.copy())
        self.canvas = np.zeros((self.height, self.width, 3), dtype=np.uint8)

    # ── setters ───────────────────────────────────────────────────────────────

    def set_colour(self, colour: str):
        self.current_colour_name = colour
        self.current_colour      = Colours[colour]

    def set_tool(self, tool: Tools):
        self.current_tool = tool

    # ── output ────────────────────────────────────────────────────────────────

    def get_display(self):
        return self.canvas.copy()

    # ── private ───────────────────────────────────────────────────────────────

    def _push_undo(self, snapshot: np.ndarray):
        if len(self._undo_stack) >= MAX_UNDO_STEPS:
            self._undo_stack.pop(0)
        self._undo_stack.append(snapshot)
