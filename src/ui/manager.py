"""
ui.py  –  AirCanvas UI layer
============================
Layout
------
  Left panel  (PANEL_W px)  : tool buttons + brush-size slider
  Right panel (PANEL_W px)  : colour swatches
  Top-centre HUD            : current colour swatch + brush preview dot
  Bottom bar                : gesture hint  /  voice command echo

Panels auto-hide when the finger is far away and slide in on approach,
so they never permanently eat canvas space.

Selection uses a dwell ring (hover ~0.5 s to confirm) to prevent
accidental triggers.
"""

import cv2
import numpy as np
import time
import math
from colours import Colours

# ── layout ────────────────────────────────────────────────────────────────────
PANEL_W       = 100          # width of each side panel (fully open)
SWATCH_H      = 54
SWATCH_GAP    = 5
SWATCH_MARGIN = 8

TOOL_BTN_H    = 54
TOOL_BTN_GAP  = 5
TOOL_MARGIN   = 8

SLIDER_TOP_PAD = 18
SLIDER_BOT_PAD = 18

# Panel slide-in/out
PANEL_SHOW_DIST  = 160       # px from panel edge → start showing
PANEL_ANIM_SPEED = 0.18      # lerp factor per frame (higher = snappier)

# Dwell
DWELL_TIME    = 0.50         # seconds to confirm a selection
HOVER_RADIUS  = 42           # px radius counted as "hovering"

# Colours
C_PANEL_BG    = (22, 22, 22)
C_BTN_IDLE    = (42, 42, 42)
C_BTN_HOVER   = (60, 60, 60)
C_BTN_ACTIVE  = (80, 80, 80)
C_BORDER_IDLE = (90, 90, 90)
C_BORDER_SEL  = (255, 255, 255)
C_DWELL       = (0, 210, 255)
C_TEXT        = (210, 210, 210)
C_TEXT_DIM    = (130, 130, 130)

# Toast
TOAST_DURATION = 1.8         # seconds a toast stays visible


class Toast:
    """Temporary on-screen message."""
    def __init__(self):
        self._msg   = ""
        self._until = 0.0
        self._col   = C_DWELL

    def show(self, msg: str, colour=C_DWELL, duration: float = TOAST_DURATION):
        self._msg   = msg
        self._col   = colour
        self._until = time.time() + duration

    def draw(self, frame, cx: int, cy: int):
        if not self._msg or time.time() > self._until:
            return
        alpha = min(1.0, (self._until - time.time()) / 0.4)   # fade out last 0.4 s
        txt   = self._msg
        fs    = 0.9
        thick = 2
        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, fs, thick)
        x = cx - tw // 2
        y = cy

        # shadow
        cv2.putText(frame, txt, (x + 2, y + 2),
                    cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 0), thick + 1, cv2.LINE_AA)
        # text
        col = tuple(int(c * alpha) for c in self._col)
        cv2.putText(frame, txt, (x, y),
                    cv2.FONT_HERSHEY_SIMPLEX, fs, col, thick, cv2.LINE_AA)


class UIManager:
    def __init__(self, width: int, height: int):
        self.width  = width
        self.height = height

        self.selected_colour = Colours.RED.name
        self.selected_tool   = "pen"

        # dwell state
        self._hover_target = None   # (kind, key)
        self._hover_start  = 0.0
        self._confirmed    = False

        # panel visibility (0.0 = hidden, 1.0 = fully open)
        self._left_vis  = 0.0
        self._right_vis = 0.0

        # brush size  (0–1 normalised)
        self._brush_norm = 0.25

        # toast
        self._toast = Toast()

        # ── colour swatches (right panel) ─────────────────────────────────────
        self.colour_boxes: dict[str, tuple] = {}
        y = SWATCH_GAP
        for colour in Colours:
            # x will be adjusted each frame based on panel visibility
            self.colour_boxes[colour.name] = (0, y, PANEL_W - 2 * SWATCH_MARGIN, SWATCH_H)
            y += SWATCH_H + SWATCH_GAP

        # ── tool buttons (left panel) ─────────────────────────────────────────
        self.tool_boxes: dict[str, tuple] = {}
        y = TOOL_BTN_GAP
        for key in ("pen", "eraser", "clear", "undo"):
            self.tool_boxes[key] = (TOOL_MARGIN, y, PANEL_W - 2 * TOOL_MARGIN, TOOL_BTN_H)
            y += TOOL_BTN_H + TOOL_BTN_GAP

        # slider area (below tool buttons)
        slider_top = y + 12
        slider_bot = self.height - 24
        self.slider_rect = (TOOL_MARGIN, slider_top,
                            PANEL_W - 2 * TOOL_MARGIN, slider_bot - slider_top)

    # ── public API ────────────────────────────────────────────────────────────

    def set_colour(self, colour_name: str):
        self.selected_colour = colour_name

    def get_brush_size(self) -> int:
        return max(4, int(4 + self._brush_norm * 56))

    def get_eraser_size(self) -> int:
        return max(30, int(30 + self._brush_norm * 170))

    def toast(self, msg: str, colour=C_DWELL):
        self._toast.show(msg, colour)

    # ── per-frame update ──────────────────────────────────────────────────────

    def update(self, finger_tip, is_selecting: bool) -> dict:
        """
        Call once per frame.  Returns a dict of triggered actions:
          {"colour": name} | {"tool": key} | {"brush_size": px} | {}
        """
        result = {}

        # ── panel visibility animation ────────────────────────────────────────
        left_want  = 0.0
        right_want = 0.0

        if finger_tip is not None:
            fx, fy = finger_tip
            # left panel: show when finger is within PANEL_SHOW_DIST of left edge
            if fx < PANEL_SHOW_DIST:
                left_want = 1.0 - fx / PANEL_SHOW_DIST
            # right panel: show when finger is within PANEL_SHOW_DIST of right edge
            if fx > self.width - PANEL_SHOW_DIST:
                right_want = (fx - (self.width - PANEL_SHOW_DIST)) / PANEL_SHOW_DIST

        self._left_vis  += (left_want  - self._left_vis)  * PANEL_ANIM_SPEED
        self._right_vis += (right_want - self._right_vis) * PANEL_ANIM_SPEED
        self._left_vis  = max(0.0, min(1.0, self._left_vis))
        self._right_vis = max(0.0, min(1.0, self._right_vis))

        if finger_tip is None:
            self._reset_hover()
            return result

        fx, fy = finger_tip

        # ── colour swatches ───────────────────────────────────────────────────
        right_offset = int(self.width - PANEL_W * self._right_vis)
        for name, (_, y, w, h) in self.colour_boxes.items():
            x = right_offset + SWATCH_MARGIN
            cx, cy = x + w // 2, y + h // 2
            if math.hypot(fx - cx, fy - cy) < HOVER_RADIUS:
                if self._dwell("colour", name):
                    self.selected_colour = name
                    result["colour"] = name
                    self._toast.show(f"● {name.capitalize()}", Colours[name].value)
                return result

        # ── tool buttons ──────────────────────────────────────────────────────
        left_offset = int(-PANEL_W + PANEL_W * self._left_vis)
        for key, (_, y, w, h) in self.tool_boxes.items():
            x = left_offset + TOOL_MARGIN
            cx, cy = x + w // 2, y + h // 2
            if math.hypot(fx - cx, fy - cy) < HOVER_RADIUS:
                if self._dwell("tool", key):
                    if key in ("pen", "eraser"):
                        self.selected_tool = key
                    result["tool"] = key
                    labels = {"pen": "Pen", "eraser": "Eraser",
                              "clear": "Canvas cleared", "undo": "Undo"}
                    self._toast.show(labels.get(key, key))
                return result

        # ── brush slider ──────────────────────────────────────────────────────
        sx, sy, sw, sh = self.slider_rect
        real_sx = left_offset + sx
        if real_sx <= fx <= real_sx + sw and sy <= fy <= sy + sh and is_selecting:
            norm = (fy - sy) / sh
            self._brush_norm = max(0.0, min(1.0, norm))
            result["brush_size"] = self.get_brush_size()

        self._reset_hover()
        return result

    # ── draw ──────────────────────────────────────────────────────────────────

    def draw(self, frame, last_audio_command: str,
             finger_tip=None, is_selecting: bool = False,
             gesture_label: str = ""):

        # panels on a separate overlay so we can alpha-blend them
        overlay = frame.copy()
        self._draw_left_panel(overlay)
        self._draw_right_panel(overlay)
        cv2.addWeighted(overlay, 0.82, frame, 0.18, 0, frame)

        # HUD elements drawn at full opacity
        self._draw_hud(frame, last_audio_command, gesture_label)

        # dwell ring + finger cursor
        if finger_tip:
            self._draw_cursor(frame, finger_tip, is_selecting)
            if self._hover_target:
                self._draw_dwell_ring(frame, finger_tip)

        # toast (centre-screen)
        self._toast.draw(frame, self.width // 2, self.height // 2 - 40)

    def draw_text(self, frame, text, x, y,
                  font_scale=0.6, color=(255, 255, 255), thickness=2):
        cv2.putText(frame, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX,
                    font_scale, color, thickness, cv2.LINE_AA)

    # ── private: panels ───────────────────────────────────────────────────────

    def _draw_left_panel(self, frame):
        vis = self._left_vis
        if vis < 0.02:
            return
        offset = int(-PANEL_W + PANEL_W * vis)   # negative when hidden

        # background
        x0 = max(0, offset)
        cv2.rectangle(frame, (x0, 0), (offset + PANEL_W, self.height), C_PANEL_BG, -1)

        tool_labels = {"pen": "Pen", "eraser": "Eraser", "clear": "Clear", "undo": "Undo"}
        tool_icons  = {"pen": "P", "eraser": "E", "clear": "X", "undo": "Z"}

        for key, (_, y, w, h) in self.tool_boxes.items():
            x = offset + TOOL_MARGIN
            is_active  = (key == self.selected_tool)
            is_hovered = (self._hover_target == ("tool", key))

            bg = C_BTN_ACTIVE if is_active else (C_BTN_HOVER if is_hovered else C_BTN_IDLE)
            cv2.rectangle(frame, (x, y), (x + w, y + h), bg, -1)

            border = C_BORDER_SEL if is_active else C_BORDER_IDLE
            cv2.rectangle(frame, (x, y), (x + w, y + h), border, 1)

            # icon circle
            ic = (x + 18, y + h // 2)
            ic_col = Colours[self.selected_colour].value if is_active else (150, 150, 150)
            cv2.circle(frame, ic, 10, ic_col, -1 if is_active else 1)
            cv2.putText(frame, tool_icons[key], (ic[0] - 5, ic[1] + 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38,
                        (0, 0, 0) if is_active else (150, 150, 150), 1, cv2.LINE_AA)

            # label
            cv2.putText(frame, tool_labels[key], (x + 34, y + h // 2 + 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, C_TEXT, 1, cv2.LINE_AA)

        # ── slider ────────────────────────────────────────────────────────────
        sx, sy, sw, sh = self.slider_rect
        real_sx = offset + sx
        track_x = real_sx + sw // 2

        # section label
        cv2.putText(frame, "SIZE", (real_sx + 4, sy - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.34, C_TEXT_DIM, 1, cv2.LINE_AA)

        # track line
        cv2.line(frame, (track_x, sy + SLIDER_TOP_PAD),
                 (track_x, sy + sh - SLIDER_BOT_PAD), (70, 70, 70), 2)

        # tick marks
        for t in [0.0, 0.25, 0.5, 0.75, 1.0]:
            ty = int(sy + SLIDER_TOP_PAD + t * (sh - SLIDER_TOP_PAD - SLIDER_BOT_PAD))
            cv2.line(frame, (track_x - 5, ty), (track_x + 5, ty), (70, 70, 70), 1)

        # thumb
        thumb_y = int(sy + SLIDER_TOP_PAD +
                      self._brush_norm * (sh - SLIDER_TOP_PAD - SLIDER_BOT_PAD))
        thumb_r = max(6, min(22, self.get_brush_size() // 2 + 2))
        cv2.circle(frame, (track_x, thumb_y), thumb_r,
                   Colours[self.selected_colour].value, -1)
        cv2.circle(frame, (track_x, thumb_y), thumb_r, C_BORDER_SEL, 1)

        # size label below slider
        cv2.putText(frame, f"{self.get_brush_size()}px",
                    (real_sx + 2, sy + sh + 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.36, C_TEXT_DIM, 1, cv2.LINE_AA)

    def _draw_right_panel(self, frame):
        vis = self._right_vis
        if vis < 0.02:
            return
        offset = int(self.width - PANEL_W * vis)

        # background
        cv2.rectangle(frame, (offset, 0), (self.width, self.height), C_PANEL_BG, -1)

        # section label
        cv2.putText(frame, "COLOUR", (offset + 6, 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.34, C_TEXT_DIM, 1, cv2.LINE_AA)

        for name, (_, y, w, h) in self.colour_boxes.items():
            x = offset + SWATCH_MARGIN
            bgr = Colours[name].value
            is_sel     = (name == self.selected_colour)
            is_hovered = (self._hover_target == ("colour", name))

            # swatch
            cv2.rectangle(frame, (x, y), (x + w, y + h), bgr, -1)

            # border
            if is_sel:
                cv2.rectangle(frame, (x - 3, y - 3), (x + w + 3, y + h + 3),
                              C_BORDER_SEL, 2)
                # selected dot
                cv2.circle(frame, (x + w - 12, y + 12), 7, (0, 0, 0), -1)
                cv2.circle(frame, (x + w - 12, y + 12), 5, (255, 255, 255), -1)
            elif is_hovered:
                cv2.rectangle(frame, (x - 2, y - 2), (x + w + 2, y + h + 2),
                              (180, 180, 180), 1)

            # label with auto-contrast
            lum = 0.114 * bgr[0] + 0.587 * bgr[1] + 0.299 * bgr[2]
            tc  = (0, 0, 0) if lum > 110 else (230, 230, 230)
            cv2.putText(frame, name.capitalize(), (x + 4, y + h - 7),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.33, tc, 1, cv2.LINE_AA)

    # ── private: HUD ─────────────────────────────────────────────────────────

    def _draw_hud(self, frame, last_audio_command: str, gesture_label: str):
        cx = self.width // 2

        # ── top-centre: colour + brush preview ───────────────────────────────
        sw, sh = 40, 40
        x, y = cx - sw // 2, 10
        bgr = Colours[self.selected_colour].value
        cv2.rectangle(frame, (x, y), (x + sw, y + sh), bgr, -1)
        cv2.rectangle(frame, (x, y), (x + sw, y + sh), C_BORDER_SEL, 2)

        # colour name below swatch
        label = self.selected_colour.capitalize()
        (lw, _), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)
        cv2.putText(frame, label, (cx - lw // 2, y + sh + 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, C_TEXT, 1, cv2.LINE_AA)

        # brush preview circle to the right of swatch
        br = max(2, self.get_brush_size() // 2)
        bx = x + sw + 20 + br
        by = y + sh // 2
        cv2.circle(frame, (bx, by), br, bgr, -1)
        cv2.circle(frame, (bx, by), br, (100, 100, 100), 1)

        # ── bottom bar ────────────────────────────────────────────────────────
        bar_y = self.height - 28
        bar_h = 28
        bar_overlay = frame[bar_y:, :].copy()
        cv2.rectangle(bar_overlay, (0, 0), (self.width, bar_h), (15, 15, 15), -1)
        cv2.addWeighted(bar_overlay, 0.7, frame[bar_y:, :], 0.3, 0, frame[bar_y:, :])

        # gesture hint (left side of bar)
        if gesture_label:
            cv2.putText(frame, gesture_label,
                        (PANEL_W + 10, self.height - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, C_TEXT_DIM, 1, cv2.LINE_AA)

        # voice command (right side of bar)
        if last_audio_command:
            msg = f"Voice: {last_audio_command}"
            (mw, _), _ = cv2.getTextSize(msg, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
            cv2.putText(frame, msg,
                        (self.width - mw - PANEL_W - 10, self.height - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, C_TEXT_DIM, 1, cv2.LINE_AA)

    # ── private: cursor + dwell ring ─────────────────────────────────────────

    def _draw_cursor(self, frame, finger_tip, is_selecting: bool):
        fx, fy = int(finger_tip[0]), int(finger_tip[1])
        bgr = Colours[self.selected_colour].value

        # Futuristic fingertip glow: layered translucent aura + crisp reticle.
        glow = frame.copy()
        for radius, alpha in ((34, 0.10), (22, 0.14), (12, 0.22)):
            cv2.circle(glow, (fx, fy), radius, bgr, -1)
            cv2.addWeighted(glow, alpha, frame, 1 - alpha, 0, frame)

        if is_selecting:
            cv2.circle(frame, (fx, fy), 14, (255, 255, 255), 1)
            cv2.circle(frame, (fx, fy), 9, bgr, 2)
            cv2.circle(frame, (fx, fy), 3, (255, 255, 255), -1)
        else:
            r = max(8, self.get_brush_size() // 2)
            cv2.circle(frame, (fx, fy), r, bgr, 1)
            cv2.circle(frame, (fx, fy), r + 6, (255, 255, 255), 1)
            cv2.line(frame, (fx - r - 8, fy), (fx - r + 2, fy), bgr, 1)
            cv2.line(frame, (fx + r - 2, fy), (fx + r + 8, fy), bgr, 1)
            cv2.line(frame, (fx, fy - r - 8), (fx, fy - r + 2), bgr, 1)
            cv2.line(frame, (fx, fy + r - 2), (fx, fy + r + 8), bgr, 1)

    def _draw_dwell_ring(self, frame, finger_tip):
        elapsed  = time.time() - self._hover_start
        progress = min(elapsed / DWELL_TIME, 1.0)
        angle    = int(360 * progress)
        fx, fy   = int(finger_tip[0]), int(finger_tip[1])
        r        = HOVER_RADIUS - 2

        # background ring
        cv2.circle(frame, (fx, fy), r, (60, 60, 60), 2)

        # progress arc
        if angle > 0:
            pts = []
            for deg in range(-90, -90 + angle, 3):
                rad = math.radians(deg)
                pts.append((int(fx + r * math.cos(rad)),
                             int(fy + r * math.sin(rad))))
            if len(pts) >= 2:
                cv2.polylines(frame, [np.array(pts)], False, C_DWELL, 3)

        # flash white when complete
        if progress >= 1.0:
            cv2.circle(frame, (fx, fy), r + 4, (255, 255, 255), 2)

    # ── private: dwell logic ─────────────────────────────────────────────────

    def _dwell(self, kind: str, key: str) -> bool:
        target = (kind, key)
        if self._hover_target != target:
            self._hover_target = target
            self._hover_start  = time.time()
            self._confirmed    = False
            return False
        if self._confirmed:
            return False
        if time.time() - self._hover_start >= DWELL_TIME:
            self._confirmed = True
            return True
        return False

    def _reset_hover(self):
        self._hover_target = None
        self._hover_start  = 0.0
        self._confirmed    = False
