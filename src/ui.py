import cv2
import numpy as np
import time
import math
from colours import Colours


# ── layout constants ──────────────────────────────────────────────────────────
PANEL_W        = 90          # right-side colour panel width
SWATCH_H       = 52          # height of each colour swatch
SWATCH_GAP     = 6           # gap between swatches
PANEL_MARGIN   = 8           # panel left/right inner margin
SWATCH_W       = PANEL_W - 2 * PANEL_MARGIN

TOOL_PANEL_W   = 90          # left-side tool panel width
TOOL_BTN_H     = 52
TOOL_BTN_GAP   = 6
TOOL_MARGIN    = 8
TOOL_BTN_W     = TOOL_PANEL_W - 2 * TOOL_MARGIN

SLIDER_TRACK_X = 14          # x-centre of brush-size slider (inside tool panel)
SLIDER_TOP_PAD = 20          # padding from top of slider area
SLIDER_BOT_PAD = 20

DWELL_TIME     = 0.55        # seconds finger must hover to confirm selection
HOVER_RADIUS   = 44          # slightly larger = easier selection

PANEL_ALPHA    = 0.55        # translucency of panel backgrounds


class UIManager:
    def __init__(self, width, height):
        self.width  = width
        self.height = height

        self.selected_colour = Colours.RED.name
        self._hover_target   = None   # (kind, key)  kind ∈ {"colour","tool"}
        self._hover_start    = 0.0
        self._confirmed      = False  # did we fire the action this dwell?

        # ── colour swatches (right panel) ─────────────────────────────────────
        self.colour_boxes: dict[str, tuple] = {}   # name → (x,y,w,h)
        panel_x = self.width - PANEL_W
        y = SWATCH_GAP
        for colour in Colours:
            self.colour_boxes[colour.name] = (
                panel_x + PANEL_MARGIN, y, SWATCH_W, SWATCH_H
            )
            y += SWATCH_H + SWATCH_GAP

        # ── tool buttons (left panel) ─────────────────────────────────────────
        # keys: "pen", "eraser", "clear"
        self.tool_boxes: dict[str, tuple] = {}
        y = SWATCH_GAP
        for key in ("pen", "eraser", "clear"):
            self.tool_boxes[key] = (TOOL_MARGIN, y, TOOL_BTN_W, TOOL_BTN_H)
            y += TOOL_BTN_H + TOOL_BTN_GAP

        # brush-size slider (below tool buttons, inside left panel)
        slider_top = y + 10
        slider_bot = self.height - 20
        self.slider_rect = (TOOL_MARGIN, slider_top, TOOL_BTN_W, slider_bot - slider_top)
        self._slider_dragging = False

        # default brush size (0-1 normalised, 1 = bottom = big)
        self._brush_norm = 0.3   # ~medium

        self.selected_tool = "pen"   # "pen" | "eraser"

    # ── public helpers ────────────────────────────────────────────────────────

    def set_colour(self, colour_name: str):
        self.selected_colour = colour_name

    def get_brush_size(self) -> int:
        """Return pixel thickness mapped from slider (4 – 60)."""
        return max(4, int(4 + self._brush_norm * 56))

    def get_eraser_size(self) -> int:
        return max(30, int(30 + self._brush_norm * 170))

    # ── main update (call every frame with current index-finger tip) ──────────

    def update(self, finger_tip, is_selecting: bool):
        """
        finger_tip  : (x, y) or None
        is_selecting: True when SELECT gesture is active

        Returns dict with triggered actions:
          {"colour": name}  |  {"tool": key}  |  {}
        """
        result = {}
        if finger_tip is None:
            self._reset_hover()
            return result

        # ── check colour swatches ─────────────────────────────────────────────
        for name, (x, y, w, h) in self.colour_boxes.items():
            cx, cy = x + w // 2, y + h // 2
            if math.hypot(finger_tip[0] - cx, finger_tip[1] - cy) < HOVER_RADIUS:
                action = self._dwell("colour", name, is_selecting)
                if action:
                    self.selected_colour = name
                    result["colour"] = name
                return result

        # ── check tool buttons ────────────────────────────────────────────────
        for key, (x, y, w, h) in self.tool_boxes.items():
            cx, cy = x + w // 2, y + h // 2
            if math.hypot(finger_tip[0] - cx, finger_tip[1] - cy) < HOVER_RADIUS:
                action = self._dwell("tool", key, is_selecting)
                if action:
                    if key in ("pen", "eraser"):
                        self.selected_tool = key
                    result["tool"] = key
                return result

        # ── check slider ──────────────────────────────────────────────────────
        sx, sy, sw, sh = self.slider_rect
        if sx <= finger_tip[0] <= sx + sw:
            if sy <= finger_tip[1] <= sy + sh and is_selecting:
                norm = (finger_tip[1] - sy) / sh
                self._brush_norm = max(0.0, min(1.0, norm))
                result["brush_size"] = self.get_brush_size()

        self._reset_hover()
        return result

    # ── legacy compatibility (used by main.py colour selection path) ──────────

    def handle_selection(self, point):
        """Kept for backward compat – instant selection, no dwell."""
        for colour_name, (x, y, w, h) in self.colour_boxes.items():
            if (x <= point[0] <= x + w) and (y <= point[1] <= y + h):
                self.selected_colour = colour_name
                return True, colour_name
        return False, None

    # ── drawing ───────────────────────────────────────────────────────────────

    def draw(self, frame, last_audio_command: str, finger_tip=None, is_selecting=False):
        overlay = frame.copy()

        self._draw_right_panel(overlay, finger_tip)
        self._draw_left_panel(overlay, finger_tip, is_selecting)
        self._draw_hud(overlay, last_audio_command)

        cv2.addWeighted(overlay, PANEL_ALPHA + 0.45, frame, 1 - (PANEL_ALPHA + 0.45), 0, frame)

        # Draw dwell ring on top (full opacity)
        if self._hover_target and finger_tip:
            self._draw_dwell_ring(frame, finger_tip)

        # Finger cursor (helps users understand what the system is tracking)
        if finger_tip:
            cur_col = (0, 220, 255) if is_selecting else (200, 200, 200)
            cv2.circle(frame, (int(finger_tip[0]), int(finger_tip[1])), 7, cur_col, 2)
            cv2.circle(frame, (int(finger_tip[0]), int(finger_tip[1])), 2, cur_col, -1)

    def draw_text(self, frame, text, x, y, font_scale=0.6,
                  color=(255, 255, 255), thickness=2):
        cv2.putText(frame, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX,
                    font_scale, color, thickness, cv2.LINE_AA)

    # ── private helpers ───────────────────────────────────────────────────────

    def _dwell(self, kind: str, key: str, is_selecting: bool) -> bool:
        """Return True once when dwell threshold is crossed."""
        target = (kind, key)
        if self._hover_target != target:
            self._hover_target  = target
            self._hover_start   = time.time()
            self._confirmed     = False
            return False

        if self._confirmed:
            return False

        elapsed = time.time() - self._hover_start
        if elapsed >= DWELL_TIME:
            self._confirmed = True
            return True
        return False

    def _reset_hover(self):
        self._hover_target = None
        self._hover_start  = 0.0
        self._confirmed    = False

    def _draw_right_panel(self, frame, finger_tip):
        panel_x = self.width - PANEL_W
        # semi-transparent background
        cv2.rectangle(frame, (panel_x, 0), (self.width, self.height),
                      (30, 30, 30), -1)

        for name, (x, y, w, h) in self.colour_boxes.items():
            bgr = Colours[name].value
            is_selected = (name == self.selected_colour)

            # hover highlight
            is_hovered = (self._hover_target == ("colour", name))

            # swatch fill
            cv2.rectangle(frame, (x, y), (x + w, y + h), bgr, -1)

            # border
            if is_selected:
                cv2.rectangle(frame, (x - 3, y - 3), (x + w + 3, y + h + 3),
                              (255, 255, 255), 3)
                # tick mark
                cx, cy = x + w - 14, y + 14
                cv2.circle(frame, (cx, cy), 8, (0, 0, 0), -1)
                cv2.putText(frame, "✓", (cx - 6, cy + 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
            elif is_hovered:
                cv2.rectangle(frame, (x - 2, y - 2), (x + w + 2, y + h + 2),
                              (200, 200, 200), 2)

            # colour label (small, dark or light depending on brightness)
            lum = 0.114 * bgr[0] + 0.587 * bgr[1] + 0.299 * bgr[2]
            txt_col = (0, 0, 0) if lum > 128 else (230, 230, 230)
            cv2.putText(frame, name.capitalize(), (x + 4, y + h - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.32, txt_col, 1, cv2.LINE_AA)

    def _draw_left_panel(self, frame, finger_tip, is_selecting):
        # semi-transparent background
        cv2.rectangle(frame, (0, 0), (TOOL_PANEL_W, self.height),
                      (30, 30, 30), -1)

        labels = {"pen": "Pen", "eraser": "Eraser", "clear": "Clear"}
        icons  = {"pen": "✏", "eraser": "⌫", "clear": "✕"}

        for key, (x, y, w, h) in self.tool_boxes.items():
            is_active  = (key == self.selected_tool)
            is_hovered = (self._hover_target == ("tool", key))

            # button background
            if is_active:
                bg = (70, 70, 70)
            elif is_hovered:
                bg = (55, 55, 55)
            else:
                bg = (40, 40, 40)
            cv2.rectangle(frame, (x, y), (x + w, y + h), bg, -1)

            # border
            border_col = (255, 255, 255) if is_active else (120, 120, 120)
            cv2.rectangle(frame, (x, y), (x + w, y + h), border_col, 1)

            # label
            cv2.putText(frame, labels[key], (x + 6, y + h // 2 + 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (220, 220, 220), 1, cv2.LINE_AA)

        # ── brush size slider ─────────────────────────────────────────────────
        sx, sy, sw, sh = self.slider_rect
        # track
        track_x = sx + sw // 2
        cv2.line(frame, (track_x, sy + SLIDER_TOP_PAD),
                 (track_x, sy + sh - SLIDER_BOT_PAD), (90, 90, 90), 3)

        # thumb
        thumb_y = int(sy + SLIDER_TOP_PAD +
                      self._brush_norm * (sh - SLIDER_TOP_PAD - SLIDER_BOT_PAD))
        thumb_r = self.get_brush_size() // 2 + 2
        thumb_r = max(6, min(thumb_r, 22))
        cv2.circle(frame, (track_x, thumb_y), thumb_r,
                   Colours[self.selected_colour].value, -1)
        cv2.circle(frame, (track_x, thumb_y), thumb_r, (200, 200, 200), 1)

        # label
        cv2.putText(frame, "Size", (sx + 4, sy - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, (160, 160, 160), 1, cv2.LINE_AA)
        cv2.putText(frame, str(self.get_brush_size()),
                    (sx + 4, sy + sh + 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, (160, 160, 160), 1, cv2.LINE_AA)

        # finger proximity highlight on slider
        if finger_tip and is_selecting:
            fx, fy = finger_tip
            if sx <= fx <= sx + sw and sy <= fy <= sy + sh:
                cv2.circle(frame, (track_x, thumb_y), thumb_r + 4,
                           (255, 255, 255), 1)

    def _draw_hud(self, frame, last_audio_command):
        # current colour swatch (top-centre)
        cx = self.width // 2
        sw, sh = 44, 44
        x, y = cx - sw // 2, 10
        cv2.rectangle(frame, (x, y), (x + sw, y + sh),
                      Colours[self.selected_colour].value, -1)
        cv2.rectangle(frame, (x, y), (x + sw, y + sh), (255, 255, 255), 2)
        cv2.putText(frame, self.selected_colour.capitalize(),
                    (x - 10, y + sh + 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (220, 220, 220), 1, cv2.LINE_AA)

        # brush preview dot
        bx, by = cx + sw // 2 + 30, y + sh // 2
        br = self.get_brush_size() // 2
        cv2.circle(frame, (bx, by), max(2, br),
                   Colours[self.selected_colour].value, -1)

        # Help text (top-left, unobtrusive)
        cv2.putText(frame,
                    "Point to select • Pinch to draw • Open palm to erase",
                    (TOOL_PANEL_W + 10, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, (200, 200, 200), 1, cv2.LINE_AA)

        # audio command
        if last_audio_command:
            cv2.putText(frame, f"Voice: {last_audio_command}",
                        (TOOL_PANEL_W + 10, self.height - 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1, cv2.LINE_AA)

    def _draw_dwell_ring(self, frame, finger_tip):
        elapsed = time.time() - self._hover_start
        progress = min(elapsed / DWELL_TIME, 1.0)
        angle = int(360 * progress)
        cx, cy = int(finger_tip[0]), int(finger_tip[1])
        r = HOVER_RADIUS - 4

        # background ring
        cv2.circle(frame, (cx, cy), r, (80, 80, 80), 2)

        # progress arc (drawn as polyline approximation)
        if angle > 0:
            pts = []
            for deg in range(-90, -90 + angle, 4):
                rad = math.radians(deg)
                pts.append((int(cx + r * math.cos(rad)),
                             int(cy + r * math.sin(rad))))
            if len(pts) >= 2:
                cv2.polylines(frame, [np.array(pts)], False, (0, 220, 255), 3)

        # centre dot
        cv2.circle(frame, (cx, cy), 5, (0, 220, 255), -1)
