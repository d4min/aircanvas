import cv2
import numpy as np
from config import *
from hand_tracker import HandTracker
from gesture import GestureRecogniser, GestureType
from drawing import DrawingCanvas, Tools
from ui import UIManager, TOOL_PANEL_W
import time
from colours import Colours
import threading
import speech_recognition as sr


last_recognized_word = None
working_recognizer   = False


# ── gesture → human-readable hint ────────────────────────────────────────────
GESTURE_HINTS = {
    GestureType.DRAW:   "✏  Drawing",
    GestureType.ERASE:  "⌫  Erasing",
    GestureType.SELECT: "☝  Selecting  —  hover a colour or tool to choose",
    GestureType.NONE:   "",
    GestureType.CLEAR:  "✕  Clear",
}


class PointSmoother:
    """Exponential moving-average smoother for (x, y) points."""
    def __init__(self, alpha: float = 0.40):
        self.alpha = max(0.01, min(0.99, alpha))
        self._p = None

    def reset(self):
        self._p = None

    def update(self, p):
        if p is None:
            self.reset()
            return None
        if self._p is None:
            self._p = (float(p[0]), float(p[1]))
            return (int(p[0]), int(p[1]))
        x = self.alpha * p[0] + (1 - self.alpha) * self._p[0]
        y = self.alpha * p[1] + (1 - self.alpha) * self._p[1]
        self._p = (x, y)
        return (int(x), int(y))


def initialise_camera():
    """
    Try to open a webcam with a few common indices/backends.
    On macOS, AVFoundation tends to be the most reliable backend.
    """
    candidates = []
    # Prefer AVFoundation on macOS if available
    if hasattr(cv2, "CAP_AVFOUNDATION"):
        candidates.extend([(0, cv2.CAP_AVFOUNDATION), (1, cv2.CAP_AVFOUNDATION), (2, cv2.CAP_AVFOUNDATION)])
    # Fallback: default backend
    candidates.extend([(0, None), (1, None), (2, None), (3, None)])

    last_err = None
    for idx, backend in candidates:
        cap = cv2.VideoCapture(idx) if backend is None else cv2.VideoCapture(idx, backend)
        if not cap or not cap.isOpened():
            last_err = f"index={idx} backend={backend}"
            try:
                cap.release()
            except Exception:
                pass
            continue

        cap.set(cv2.CAP_PROP_FRAME_WIDTH,  CAMERA_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
        cap.set(cv2.CAP_PROP_FPS,          CAMERA_FPS)
        actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        print(f"Camera opened (index={idx}, backend={backend}). Running at: {actual_w}x{actual_h}")
        return cap, actual_w, actual_h

    raise RuntimeError(
        "Could not open a camera. "
        "Make sure the OS granted camera permission to your Terminal/IDE, "
        "and close other apps using the camera (Zoom/Meet/OBS). "
        f"Last attempt: {last_err}"
    )


def audio_recognition():
    global last_recognized_word, working_recognizer
    recognizer = sr.Recognizer()
    microphone = sr.Microphone()
    with microphone as source:
        recognizer.adjust_for_ambient_noise(source)
        while True:
            try:
                audio = recognizer.listen(source, timeout=5, phrase_time_limit=5)
                working_recognizer = True
                time.sleep(0.3)
                text = recognizer.recognize_google(audio, language="en-US")
                print(f"Voice: {text}")
                last_recognized_word = text.lower()
            except sr.UnknownValueError:
                pass
            except sr.RequestError as e:
                print(f"Speech API error: {e}")
            except sr.WaitTimeoutError:
                pass
            finally:
                working_recognizer = False


def flash_white(frame, alpha: float = 0.45):
    """Briefly overlay a white flash on the frame (in-place)."""
    white = np.full_like(frame, 255)
    cv2.addWeighted(white, alpha, frame, 1 - alpha, 0, frame)


def main():
    global last_recognized_word, working_recognizer
    last_audio_command = None

    try:
        cap, cam_w, cam_h = initialise_camera()
    except RuntimeError as e:
        print(str(e))
        print()
        print("macOS tips:")
        print("- System Settings → Privacy & Security → Camera → enable access for Terminal/Cursor/Python")
        print("- If you're on macOS Sonoma+, also check: Privacy & Security → Microphone (if using voice)")
        print("- Re-run after granting permission.")
        return
    tracker            = HandTracker()
    gesture_rec        = GestureRecogniser()
    canvas             = DrawingCanvas(cam_w, cam_h)
    ui                 = UIManager(cam_w, cam_h)
    smoother           = PointSmoother(alpha=0.40)
    center             = (cam_w // 2, cam_h // 2)

    canvas.set_colour(ui.selected_colour)
    canvas.thickness        = ui.get_brush_size()
    canvas.eraser_thickness = ui.get_eraser_size()

    # flash state
    _flash_until = 0.0

    audio_thread = threading.Thread(target=audio_recognition, daemon=True)
    audio_thread.start()

    # ── text entry state ──────────────────────────────────────────────────────
    text_mode   = False
    text_buffer = ""
    text_anchor = None  # baseline-left point for placement

    while True:
        success, frame = cap.read()
        if not success:
            print("Failed to read frame")
            break

        if FLIP_CAMERA:
            frame = cv2.flip(frame, 1)

        # ── hand tracking ─────────────────────────────────────────────────────
        frame         = tracker.find_hands(frame, draw=True)
        landmarks     = tracker.get_hand_position(frame)
        gesture       = gesture_rec.recognise_gesture(landmarks)
        raw_tip       = tracker.get_finger_position(frame, 8) if landmarks else None
        finger_tip    = smoother.update(raw_tip)
        is_selecting  = (gesture == GestureType.SELECT)

        # ── UI update ─────────────────────────────────────────────────────────
        ui_result = ui.update(finger_tip, is_selecting)

        if "colour" in ui_result:
            canvas.set_colour(ui_result["colour"])

        if "tool" in ui_result:
            key = ui_result["tool"]
            if key == "pen":
                canvas.set_tool(Tools.PEN)
            elif key == "eraser":
                canvas.set_tool(Tools.ERASER)
            elif key == "clear":
                canvas.clear()
                _flash_until = time.time() + 0.12
            elif key == "undo":
                did_undo = canvas.undo()
                if not did_undo:
                    ui.toast("Nothing to undo", (100, 100, 100))

        if "brush_size" in ui_result:
            canvas.thickness        = ui.get_brush_size()
            canvas.eraser_thickness = ui.get_eraser_size()

        # ── drawing ───────────────────────────────────────────────────────────
        if finger_tip:
            if is_selecting:
                canvas.stop_drawing()
                # Drag text objects while selecting (pointing)
                if not text_mode:
                    hit = canvas.hit_test_text(finger_tip)
                    if hit is not None:
                        if hit != canvas.selected_text_idx:
                            canvas.start_drag_text(hit, finger_tip)
                        else:
                            # start drag if not already dragging
                            if getattr(canvas, "_dragging_text_idx", None) is None:
                                canvas.start_drag_text(hit, finger_tip)
                        canvas.drag_text(finger_tip)

            elif gesture == GestureType.DRAW:
                canvas.set_tool(Tools.PEN)
                canvas.thickness = ui.get_brush_size()
                if not canvas.drawing:
                    canvas.start_drawing(finger_tip)
                else:
                    canvas.draw(finger_tip)

            elif gesture == GestureType.ERASE:
                canvas.set_tool(Tools.ERASER)
                canvas.eraser_thickness = ui.get_eraser_size()
                er = canvas.eraser_thickness // 2
                # eraser preview ring
                cv2.circle(frame, finger_tip, er, (80, 80, 255), 2)
                cv2.circle(frame, finger_tip, 3,  (80, 80, 255), -1)
                if not canvas.drawing:
                    canvas.start_drawing(finger_tip)
                else:
                    canvas.draw(finger_tip)

            else:
                canvas.stop_drawing()
        else:
            canvas.stop_drawing()
            smoother.reset()
            canvas.stop_drag_text()

        if not is_selecting:
            canvas.stop_drag_text()

        # ── voice commands ────────────────────────────────────────────────────
        if last_recognized_word:
            word = last_recognized_word
            if "clear" in word:
                canvas.clear()
                _flash_until = time.time() + 0.12
                ui.toast("Canvas cleared", (200, 200, 200))
                last_audio_command = word
            elif "undo" in word:
                canvas.undo()
                ui.toast("Undo", (200, 200, 200))
                last_audio_command = word
            elif "exit" in word:
                break
            else:
                for colour in Colours:
                    if colour.name.lower() in word:
                        canvas.set_colour(colour.name)
                        ui.set_colour(colour.name)
                        ui.toast(f"● {colour.name.capitalize()}", colour.value)
                        last_audio_command = word
                        break
            last_recognized_word = None

        # ── composite drawing + camera ────────────────────────────────────────
        drawing = canvas.get_display()
        mask    = cv2.threshold(
                    cv2.cvtColor(drawing, cv2.COLOR_BGR2GRAY),
                    1, 255, cv2.THRESH_BINARY)[1].astype(np.uint8)
        if mask.shape != frame.shape[:2]:
            mask = cv2.resize(mask, (frame.shape[1], frame.shape[0]))

        frame = cv2.add(
            cv2.bitwise_and(frame,   frame,   mask=cv2.bitwise_not(mask)),
            cv2.bitwise_and(drawing, drawing, mask=mask)
        )

        # ── flash effect ──────────────────────────────────────────────────────
        if time.time() < _flash_until:
            flash_white(frame, alpha=0.55)

        # ── voice listening indicator ─────────────────────────────────────────
        if working_recognizer:
            cv2.circle(frame, (cam_w // 2, 70), 10, (0, 0, 220), -1)
            ui.draw_text(frame, "Listening...",
                         x=cam_w // 2 - 50, y=95,
                         font_scale=0.5, color=(200, 200, 200), thickness=1)

        # ── UI overlay ────────────────────────────────────────────────────────
        hint = GESTURE_HINTS.get(gesture, "") if landmarks else ""
        ui.draw(frame, last_audio_command,
                finger_tip=finger_tip,
                is_selecting=is_selecting,
                gesture_label=hint)

        # text entry preview
        if text_mode:
            anchor = text_anchor or (center[0] - 120, center[1])
            preview = text_buffer if text_buffer else "_"
            cv2.putText(frame, preview, anchor,
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                        canvas.current_colour.value, 2, cv2.LINE_AA)
            ui.draw_text(frame, "Typing… Enter=place  Esc=cancel",
                         x=TOOL_PANEL_W + 10, y=60,
                         font_scale=0.52, color=(220, 220, 220), thickness=1)

        cv2.imshow("AirCanvas", frame)
        key = cv2.waitKey(1) & 0xFF

        # quit
        if key == ord("q"):
            break

        # enter text mode
        if not text_mode and key == ord("t"):
            text_mode   = True
            text_buffer = ""
            text_anchor = finger_tip if finger_tip else (center[0] - 120, center[1])
            ui.toast("Type text, Enter=place, Esc=cancel", (200, 200, 200))
            continue

        # text mode input
        if text_mode:
            if key == 27:  # Esc
                text_mode = False
                text_buffer = ""
                text_anchor = None
                ui.toast("Text cancelled", (120, 120, 120))
                continue

            if key in (10, 13):  # Enter
                placed = canvas.add_text(text_buffer, text_anchor or (center[0] - 120, center[1]))
                ui.toast("Text placed (point to drag, +/- to resize)", (200, 200, 200) if placed else (120, 120, 120))
                text_mode = False
                text_buffer = ""
                text_anchor = None
                continue

            if key in (8, 127):  # Backspace
                text_buffer = text_buffer[:-1]
            elif 32 <= key <= 126:
                text_buffer += chr(key)
            continue

        # resize selected text
        if key in (ord("-"), ord("_")):
            if canvas.adjust_selected_text_size(-0.10):
                ui.toast("Text size -", (200, 200, 200))
        elif key in (ord("+"), ord("=")):
            if canvas.adjust_selected_text_size(+0.10):
                ui.toast("Text size +", (200, 200, 200))

        # quick undo
        if key == ord("z"):
            did = canvas.undo()
            ui.toast("Undo" if did else "Nothing to undo", (200, 200, 200))

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
