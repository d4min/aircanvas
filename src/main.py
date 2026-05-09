import cv2
import numpy as np
from config import *
from hand_tracker import HandTracker
from gesture import GestureRecogniser, GestureType
from drawing import DrawingCanvas, Tools
from ui import UIManager
import time
from colours import Colours
import threading
import speech_recognition as sr


last_recognized_word = None
working_recognizer   = False


class PointSmoother:
    """
    Simple exponential moving average smoother for (x,y) points.
    Keeps drawing/hover stable without adding much latency.
    """
    def __init__(self, alpha: float = 0.35):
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
        x = self.alpha * float(p[0]) + (1 - self.alpha) * self._p[0]
        y = self.alpha * float(p[1]) + (1 - self.alpha) * self._p[1]
        self._p = (x, y)
        return (int(x), int(y))


def initialise_camera():
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  CAMERA_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
    cap.set(cv2.CAP_PROP_FPS,          CAMERA_FPS)

    actual_width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"Camera running at: {actual_width}x{actual_height}")
    return cap, actual_width, actual_height


def audio_recognition():
    global last_recognized_word, working_recognizer

    recognizer = sr.Recognizer()
    microphone = sr.Microphone()

    if not isinstance(recognizer, sr.Recognizer):
        raise TypeError("`recognizer` must be `Recognizer` instance")
    if not isinstance(microphone, sr.Microphone):
        raise TypeError("`microphone` must be `Microphone` instance")

    with microphone as source:
        print(f"Energy threshold: {recognizer.energy_threshold}")
        recognizer.adjust_for_ambient_noise(source)

        while True:
            try:
                print("Waiting audio command ...")
                audio = recognizer.listen(source, timeout=5, phrase_time_limit=5)

                working_recognizer = True
                time.sleep(0.5)
                text = recognizer.recognize_google(audio, language="en-US")

                print(f"You said: {text}")
                last_recognized_word = text.lower()
            except sr.UnknownValueError:
                print("It was not possible to understand what you said.")
            except sr.RequestError as e:
                print(f"Error recognizing what was said: {e}")
            except sr.WaitTimeoutError:
                pass
            finally:
                working_recognizer = False


def main():
    last_audio_command = None
    global last_recognized_word, working_recognizer

    cap, cam_width, cam_height = initialise_camera()
    tracker           = HandTracker()
    gesture_recogniser = GestureRecogniser()
    canvas            = DrawingCanvas(cam_width, cam_height)
    ui_manager        = UIManager(cam_width, cam_height)
    center            = (cam_width // 2, cam_height // 2)
    finger_smoother   = PointSmoother(alpha=0.35)

    # Set initial colour and brush size
    canvas.set_colour(ui_manager.selected_colour)
    canvas.thickness        = ui_manager.get_brush_size()
    canvas.eraser_thickness = ui_manager.get_eraser_size()

    # Start audio thread
    audio_thread = threading.Thread(target=audio_recognition, daemon=True)
    audio_thread.start()

    while True:
        success, frame = cap.read()
        if not success:
            print("Failed to get frame from camera")
            break

        if FLIP_CAMERA:
            frame = cv2.flip(frame, 1)

        # Hand tracking
        frame         = tracker.find_hands(frame, draw=True)
        landmark_list = tracker.get_hand_position(frame)

        # Gesture recognition
        gesture      = gesture_recogniser.recognise_gesture(landmark_list)
        raw_index_finger = tracker.get_finger_position(frame, 8) if landmark_list else None
        index_finger = finger_smoother.update(raw_index_finger)

        is_selecting = (gesture == GestureType.SELECT)

        # ── UI update (dwell-based selection) ─────────────────────────────────
        ui_result = ui_manager.update(index_finger, is_selecting)

        if "colour" in ui_result:
            canvas.set_colour(ui_result["colour"])
            print(f"Selected colour: {ui_result['colour']}")

        if "tool" in ui_result:
            tool_key = ui_result["tool"]
            if tool_key == "pen":
                canvas.set_tool(Tools.PEN)
                ui_manager.selected_tool = "pen"
            elif tool_key == "eraser":
                canvas.set_tool(Tools.ERASER)
                ui_manager.selected_tool = "eraser"
            elif tool_key == "clear":
                canvas.clear()
                print("Canvas cleared via tool button")

        if "brush_size" in ui_result:
            canvas.thickness        = ui_manager.get_brush_size()
            canvas.eraser_thickness = ui_manager.get_eraser_size()

        # ── Drawing actions ───────────────────────────────────────────────────
        if index_finger:
            if is_selecting:
                # Don't draw while selecting
                canvas.stop_drawing()

            elif gesture == GestureType.DRAW:
                canvas.set_tool(Tools.PEN)
                canvas.thickness = ui_manager.get_brush_size()
                if not canvas.drawing:
                    canvas.start_drawing(index_finger)
                else:
                    canvas.draw(index_finger)

            elif gesture == GestureType.ERASE:
                canvas.set_tool(Tools.ERASER)
                canvas.eraser_thickness = ui_manager.get_eraser_size()
                # Eraser circle preview
                cv2.circle(frame, index_finger,
                           canvas.eraser_thickness // 2, (255, 80, 80), 2)
                if not canvas.drawing:
                    canvas.start_drawing(index_finger)
                else:
                    canvas.draw(index_finger)

            else:
                canvas.stop_drawing()
        else:
            canvas.stop_drawing()
            finger_smoother.reset()

        # ── Voice commands ────────────────────────────────────────────────────
        if last_recognized_word:
            word = last_recognized_word
            if "clear" in word:
                canvas.clear()
                last_audio_command = word
            elif "exit" in word:
                break
            else:
                for colour in Colours:
                    if colour.name.lower() in word:
                        canvas.set_colour(colour.name)
                        ui_manager.set_colour(colour.name)
                        last_audio_command = word
                        break
            last_recognized_word = None

        # ── Composite canvas + camera feed ────────────────────────────────────
        drawing_display = canvas.get_display()
        mask = cv2.cvtColor(drawing_display, cv2.COLOR_BGR2GRAY)
        mask = cv2.threshold(mask, 1, 255, cv2.THRESH_BINARY)[1]

        if mask.dtype != np.uint8:
            mask = mask.astype(np.uint8)
        if mask.shape != frame.shape[:2]:
            mask = cv2.resize(mask, (frame.shape[1], frame.shape[0]))

        frame_bg    = cv2.bitwise_and(frame, frame, mask=cv2.bitwise_not(mask))
        drawing_fg  = cv2.bitwise_and(drawing_display, drawing_display, mask=mask)
        frame       = cv2.add(frame_bg, drawing_fg)

        # ── UI overlay ────────────────────────────────────────────────────────
        if working_recognizer:
            ui_manager.draw_text(frame, "Recognizing...",
                                 x=center[0] - 60, y=center[1],
                                 color=(0, 220, 255))

        ui_manager.draw(frame, last_audio_command,
                        finger_tip=index_finger,
                        is_selecting=is_selecting)

        # Gesture / tool status (bottom-left, outside panels)
        if landmark_list:
            cv2.putText(frame, f"Gesture: {gesture.value}",
                        (100, CAMERA_HEIGHT - 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.putText(frame, f"Brush: {ui_manager.get_brush_size()}px",
                        (100, CAMERA_HEIGHT - 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        cv2.imshow('AirCanvas', frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
