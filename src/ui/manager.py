"""Teacher-first glassmorphism UI for AirCanvas Classroom.

The UI is intentionally minimal: a calm top teaching HUD, an auto-hiding bottom
mini dock, a radial quick-action palette, and a glowing cursor. It replaces the
old developer side panels with product-style controls suitable for lectures,
YouTube lessons, online tutoring, and smart classrooms.
"""

from __future__ import annotations

import math
import time

import cv2
import numpy as np

from colours import Colours

C_GLASS = (20, 24, 32)
C_GLASS_2 = (32, 38, 52)
C_BORDER = (120, 225, 255)
C_TEXT = (235, 244, 255)
C_TEXT_DIM = (150, 166, 185)
C_ACCENT = (80, 240, 255)
C_WARN = (80, 120, 255)
C_RECORD = (70, 70, 245)
DWELL_TIME = 0.42
HOVER_RADIUS = 38
TOAST_DURATION = 1.8


class Toast:
    """Temporary product feedback message."""

    def __init__(self) -> None:
        self._msg = ""
        self._until = 0.0
        self._col = C_ACCENT

    def show(self, msg: str, colour=C_ACCENT, duration: float = TOAST_DURATION) -> None:
        self._msg = msg
        self._col = colour
        self._until = time.time() + duration

    def draw(self, frame: np.ndarray, cx: int, cy: int) -> None:
        if not self._msg or time.time() > self._until:
            return
        alpha = min(1.0, max(0.0, (self._until - time.time()) / 0.35))
        text = self._msg
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.72, 2)
        box = (cx - tw // 2 - 24, cy - th - 20, tw + 48, th + 34)
        _glass_rect(frame, box, alpha=0.55 * alpha, radius=20)
        cv2.putText(frame, text, (cx - tw // 2, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.72,
                    tuple(int(c * alpha) for c in self._col), 2, cv2.LINE_AA)


class UIManager:
    """Minimal floating controls optimized for touchless teaching."""

    def __init__(self, width: int, height: int) -> None:
        self.width = width
        self.height = height
        self.selected_colour = Colours.RED.name
        self.selected_tool = "pen"
        self._brush_norm = 0.25
        self._hover_target: tuple[str, str] | None = None
        self._hover_start = 0.0
        self._confirmed = False
        self._dock_vis = 0.0
        self._radial_vis = 0.0
        self._toast = Toast()
        self._last_activity = time.time()

        self.dock_items = [
            ("pen", "Pen", "P"),
            ("highlighter", "Mark", "H"),
            ("laser", "Laser", "L"),
            ("eraser", "Erase", "E"),
            ("clear", "Clear", "×"),
            ("undo", "Undo", "↶"),
            ("record", "Rec", "●"),
            ("focus", "Focus", "◎"),
        ]
        self.quick_items = [
            ("white", "White"), ("yellow", "Yellow"), ("cyan", "Cyan"),
            ("green", "Green"), ("blue", "Blue"), ("red", "Red"),
        ]
        self._dock_boxes: dict[str, tuple[int, int, int, int]] = {}
        self._radial_centres: dict[str, tuple[int, int]] = {}

    def set_colour(self, colour_name: str) -> None:
        if colour_name in Colours.__members__:
            self.selected_colour = colour_name

    def get_brush_size(self) -> int:
        return max(4, int(5 + self._brush_norm * 42))

    def get_eraser_size(self) -> int:
        return max(28, int(36 + self._brush_norm * 132))

    def toast(self, msg: str, colour=C_ACCENT) -> None:
        self._toast.show(msg, colour)

    def update(self, finger_tip, is_selecting: bool) -> dict:
        """Return triggered UI actions for the current frame."""
        result: dict = {}
        now = time.time()
        if finger_tip is not None:
            self._last_activity = now
            fx, fy = finger_tip
            dock_w = min(self.width - 120, len(self.dock_items) * 74 + 30)
            dock_y = self.height - 92
            near_dock = fy > dock_y - 80
            near_radial = math.hypot(fx - (self.width - 86), fy - (self.height // 2)) < 210
        else:
            near_dock = False
            near_radial = False

        auto_hint = now - self._last_activity < 2.8
        dock_want = 1.0 if (near_dock or auto_hint) else 0.18
        radial_want = 1.0 if near_radial else 0.0
        self._dock_vis += (dock_want - self._dock_vis) * 0.16
        self._radial_vis += (radial_want - self._radial_vis) * 0.18

        if finger_tip is None:
            self._reset_hover()
            return result

        fx, fy = finger_tip
        self._layout_dock()
        self._layout_radial()

        for key, (x, y, w, h) in self._dock_boxes.items():
            cx, cy = x + w // 2, y + h // 2
            if math.hypot(fx - cx, fy - cy) <= HOVER_RADIUS:
                if self._dwell("tool", key):
                    result["tool"] = key
                    if key in ("pen", "highlighter", "laser", "eraser"):
                        self.selected_tool = key
                    self._toast.show(self._tool_toast(key), C_RECORD if key == "record" else C_ACCENT)
                return result

        for colour_name, centre in self._radial_centres.items():
            if math.hypot(fx - centre[0], fy - centre[1]) <= HOVER_RADIUS:
                enum_name = colour_name.upper()
                if self._dwell("colour", enum_name):
                    self.selected_colour = enum_name
                    result["colour"] = enum_name
                    self._toast.show(f"{colour_name.title()} ink", Colours[enum_name].value)
                return result

        # Touchless brush sizing: pinch/hold on the left vertical rail.
        rail_x = 54
        rail_top = 156
        rail_h = self.height - 292
        if is_selecting and abs(fx - rail_x) < 42 and rail_top <= fy <= rail_top + rail_h:
            self._brush_norm = max(0.0, min(1.0, (fy - rail_top) / rail_h))
            result["brush_size"] = self.get_brush_size()
            return result

        self._reset_hover()
        return result

    def draw(self, frame, last_audio_command: str, finger_tip=None, is_selecting: bool = False,
             gesture_label: str = "", recording=None, presentation=None) -> None:
        self._draw_atmosphere(frame)
        self._draw_top_hud(frame, gesture_label, recording, presentation)
        self._draw_bottom_dock(frame)
        self._draw_radial_palette(frame)
        self._draw_size_rail(frame)
        if finger_tip:
            self._draw_cursor(frame, finger_tip, is_selecting)
            if self._hover_target:
                self._draw_dwell_ring(frame, finger_tip)
        if last_audio_command:
            self._draw_voice_chip(frame, last_audio_command)
        self._toast.draw(frame, self.width // 2, self.height // 2 - 42)

    def draw_text(self, frame, text, x, y, font_scale=0.6, color=(255, 255, 255), thickness=2):
        cv2.putText(frame, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, thickness, cv2.LINE_AA)

    def _layout_dock(self) -> None:
        item_w = 66
        gap = 8
        dock_w = len(self.dock_items) * item_w + (len(self.dock_items) - 1) * gap + 26
        x0 = self.width // 2 - dock_w // 2 + 13
        y = int(self.height - 82 + (1.0 - self._dock_vis) * 54)
        self._dock_boxes = {key: (x0 + i * (item_w + gap), y, item_w, 54)
                            for i, (key, _, _) in enumerate(self.dock_items)}

    def _layout_radial(self) -> None:
        cx = self.width - 86
        cy = self.height // 2
        radius = 116
        start = -120
        self._radial_centres = {}
        for i, (key, _) in enumerate(self.quick_items):
            angle = math.radians(start + i * 48)
            x = int(cx + math.cos(angle) * radius * self._radial_vis)
            y = int(cy + math.sin(angle) * radius * self._radial_vis)
            self._radial_centres[key] = (x, y)

    def _draw_atmosphere(self, frame: np.ndarray) -> None:
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (self.width, self.height), (6, 8, 14), -1)
        cv2.addWeighted(overlay, 0.10, frame, 0.90, 0, frame)
        cv2.line(frame, (40, self.height - 118), (self.width - 40, self.height - 118), (40, 70, 80), 1)

    def _draw_top_hud(self, frame, gesture_label: str, recording, presentation) -> None:
        box_w = 520
        x = self.width // 2 - box_w // 2
        _glass_rect(frame, (x, 18, box_w, 66), alpha=0.46, radius=24)
        cv2.putText(frame, "AIRCLASSROOM", (x + 26, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.54, C_TEXT, 1, cv2.LINE_AA)
        subtitle = "Teaching Mode · Touchless lesson controls"
        cv2.putText(frame, subtitle, (x + 26, 68), cv2.FONT_HERSHEY_SIMPLEX, 0.38, C_TEXT_DIM, 1, cv2.LINE_AA)

        if presentation:
            slide = f"Slide {presentation.slide_index:02d}/{presentation.slide_count:02d}"
            cv2.putText(frame, slide, (x + 334, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.52, C_ACCENT, 1, cv2.LINE_AA)
            mode = "Focus" if presentation.focus_mode else "Whiteboard" if presentation.virtual_whiteboard else "Live Camera"
            cv2.putText(frame, mode, (x + 334, 68), cv2.FONT_HERSHEY_SIMPLEX, 0.38, C_TEXT_DIM, 1, cv2.LINE_AA)

        if recording and recording.is_recording:
            rx = x + box_w + 18
            _glass_rect(frame, (rx, 24, 154, 52), alpha=0.52, radius=18)
            cv2.circle(frame, (rx + 24, 50), 7, C_RECORD, -1)
            state = "PAUSED" if recording.is_paused else _format_time(recording.elapsed())
            cv2.putText(frame, state, (rx + 42, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.52, C_TEXT, 1, cv2.LINE_AA)

        if gesture_label:
            conf = gesture_label[:54]
            cv2.putText(frame, conf, (28, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.42, C_TEXT_DIM, 1, cv2.LINE_AA)

    def _draw_bottom_dock(self, frame) -> None:
        self._layout_dock()
        if self._dock_vis < 0.04:
            return
        xs = [b[0] for b in self._dock_boxes.values()]
        xe = [b[0] + b[2] for b in self._dock_boxes.values()]
        y = min(b[1] for b in self._dock_boxes.values()) - 11
        h = 76
        _glass_rect(frame, (min(xs) - 16, y, max(xe) - min(xs) + 32, h), alpha=0.52 * self._dock_vis, radius=28)
        for key, label, icon in self.dock_items:
            x, y, w, h = self._dock_boxes[key]
            active = key == self.selected_tool
            hover = self._hover_target == ("tool", key)
            color = C_RECORD if key == "record" else (Colours[self.selected_colour].value if active else C_ACCENT)
            fill = (42, 52, 68) if (active or hover) else (26, 32, 44)
            _soft_button(frame, (x, y, w, h), fill, color, active or hover)
            cv2.putText(frame, icon, (x + 23, y + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.58, color, 2, cv2.LINE_AA)
            (tw, _), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.31, 1)
            cv2.putText(frame, label, (x + w // 2 - tw // 2, y + 43), cv2.FONT_HERSHEY_SIMPLEX, 0.31, C_TEXT_DIM, 1, cv2.LINE_AA)

    def _draw_radial_palette(self, frame) -> None:
        if self._radial_vis < 0.05:
            return
        self._layout_radial()
        cx = self.width - 86
        cy = self.height // 2
        _glass_rect(frame, (cx - 34, cy - 34, 68, 68), alpha=0.40 * self._radial_vis, radius=34)
        cv2.putText(frame, "INK", (cx - 18, cy + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.38, C_TEXT_DIM, 1, cv2.LINE_AA)
        for key, label in self.quick_items:
            x, y = self._radial_centres[key]
            enum_name = key.upper()
            bgr = Colours[enum_name].value
            cv2.circle(frame, (x, y), 23, bgr, -1)
            cv2.circle(frame, (x, y), 25, C_TEXT if enum_name == self.selected_colour else C_BORDER, 1)
            if self._hover_target == ("colour", enum_name):
                cv2.circle(frame, (x, y), 31, C_ACCENT, 1)

    def _draw_size_rail(self, frame) -> None:
        rail_x = 54
        top = 156
        h = self.height - 292
        _glass_rect(frame, (28, top - 28, 52, h + 56), alpha=0.26, radius=24)
        cv2.line(frame, (rail_x, top), (rail_x, top + h), (70, 92, 110), 2)
        thumb_y = int(top + h * self._brush_norm)
        cv2.circle(frame, (rail_x, thumb_y), max(7, self.get_brush_size() // 3), Colours[self.selected_colour].value, -1)
        cv2.circle(frame, (rail_x, thumb_y), max(8, self.get_brush_size() // 3 + 1), C_TEXT, 1)
        cv2.putText(frame, f"{self.get_brush_size()}", (37, top + h + 35), cv2.FONT_HERSHEY_SIMPLEX, 0.38, C_TEXT_DIM, 1, cv2.LINE_AA)

    def _draw_cursor(self, frame, point, is_selecting: bool) -> None:
        x, y = int(point[0]), int(point[1])
        color = C_RECORD if is_selecting else C_ACCENT
        for r, a in [(30, 0.12), (20, 0.20), (10, 0.45)]:
            overlay = frame.copy()
            cv2.circle(overlay, (x, y), r, color, -1)
            cv2.addWeighted(overlay, a, frame, 1 - a, 0, frame)
        cv2.circle(frame, (x, y), 4, (255, 255, 255), -1)
        cv2.circle(frame, (x, y), 16 if is_selecting else 12, color, 1)

    def _draw_dwell_ring(self, frame, point) -> None:
        progress = min(1.0, (time.time() - self._hover_start) / DWELL_TIME)
        cv2.ellipse(frame, point, (29, 29), -90, 0, int(progress * 360), C_ACCENT, 3, cv2.LINE_AA)

    def _draw_voice_chip(self, frame, command: str) -> None:
        msg = f"Voice · {command}"
        (tw, _), _ = cv2.getTextSize(msg, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
        x = self.width - tw - 34
        _glass_rect(frame, (x - 14, 94, tw + 28, 34), alpha=0.36, radius=16)
        cv2.putText(frame, msg, (x, 116), cv2.FONT_HERSHEY_SIMPLEX, 0.42, C_TEXT_DIM, 1, cv2.LINE_AA)

    def _dwell(self, kind: str, key: str) -> bool:
        target = (kind, key)
        now = time.time()
        if self._hover_target != target:
            self._hover_target = target
            self._hover_start = now
            self._confirmed = False
            return False
        if not self._confirmed and (now - self._hover_start) >= DWELL_TIME:
            self._confirmed = True
            return True
        return False

    def _reset_hover(self) -> None:
        self._hover_target = None
        self._hover_start = 0.0
        self._confirmed = False

    @staticmethod
    def _tool_toast(key: str) -> str:
        return {
            "pen": "Pen ready",
            "highlighter": "Highlighter ready",
            "laser": "Laser pointer",
            "eraser": "Erase annotations",
            "clear": "Annotations cleared",
            "undo": "Undo",
            "record": "Recording toggle",
            "focus": "Focus mode",
        }.get(key, key)


def _format_time(seconds: float) -> str:
    total = int(seconds)
    return f"{total // 60:02d}:{total % 60:02d}"


def _glass_rect(frame: np.ndarray, rect: tuple[int, int, int, int], alpha: float = 0.48, radius: int = 18) -> None:
    x, y, w, h = rect
    overlay = frame.copy()
    _rounded_rect(overlay, (x, y), (x + w, y + h), radius, C_GLASS, -1)
    cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)
    _rounded_rect(frame, (x, y), (x + w, y + h), radius, C_BORDER, 1)


def _soft_button(frame: np.ndarray, rect: tuple[int, int, int, int], fill, accent, active: bool) -> None:
    x, y, w, h = rect
    _rounded_rect(frame, (x, y), (x + w, y + h), 18, fill, -1)
    cv2.circle(frame, (x + w // 2, y + 21), 18, tuple(int(c * 0.34) for c in accent), -1)
    _rounded_rect(frame, (x, y), (x + w, y + h), 18, accent if active else (74, 92, 112), 1)


def _rounded_rect(img: np.ndarray, pt1: tuple[int, int], pt2: tuple[int, int], radius: int, color, thickness: int) -> None:
    x1, y1 = pt1
    x2, y2 = pt2
    radius = max(1, min(radius, abs(x2 - x1) // 2, abs(y2 - y1) // 2))
    if thickness < 0:
        cv2.rectangle(img, (x1 + radius, y1), (x2 - radius, y2), color, -1)
        cv2.rectangle(img, (x1, y1 + radius), (x2, y2 - radius), color, -1)
        cv2.circle(img, (x1 + radius, y1 + radius), radius, color, -1)
        cv2.circle(img, (x2 - radius, y1 + radius), radius, color, -1)
        cv2.circle(img, (x1 + radius, y2 - radius), radius, color, -1)
        cv2.circle(img, (x2 - radius, y2 - radius), radius, color, -1)
    else:
        cv2.line(img, (x1 + radius, y1), (x2 - radius, y1), color, thickness)
        cv2.line(img, (x1 + radius, y2), (x2 - radius, y2), color, thickness)
        cv2.line(img, (x1, y1 + radius), (x1, y2 - radius), color, thickness)
        cv2.line(img, (x2, y1 + radius), (x2, y2 - radius), color, thickness)
        cv2.ellipse(img, (x1 + radius, y1 + radius), (radius, radius), 180, 0, 90, color, thickness)
        cv2.ellipse(img, (x2 - radius, y1 + radius), (radius, radius), 270, 0, 90, color, thickness)
        cv2.ellipse(img, (x2 - radius, y2 - radius), (radius, radius), 0, 0, 90, color, thickness)
        cv2.ellipse(img, (x1 + radius, y2 - radius), (radius, radius), 90, 0, 90, color, thickness)
