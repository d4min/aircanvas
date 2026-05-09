"""AirCanvas Spatial Interaction runtime."""

from __future__ import annotations

import threading
import time

import cv2
import numpy as np
import speech_recognition as sr

from camera.capture import CameraSettings, ThreadedCamera
from colours import Colours
from config import (
    CAMERA_FPS,
    CAMERA_HEIGHT,
    CAMERA_INDEX,
    CAMERA_WIDTH,
    CURSOR_BETA,
    CURSOR_MIN_CUTOFF,
    CURSOR_PREDICTION_MS,
    ENABLE_OS_CONTROL,
    ENABLE_VOICE,
    FLIP_CAMERA,
)
from config.settings import AppSettings
from controls.input_controller import ControlSettings, PointerController
from drawing import DrawingCanvas, Tools
from presentation import PresentationSession
from recording import RecordingSession
from teaching_tools import CircleClearDetector, TeachingTool, TeachingToolState
from gestures.state_machine import GestureEvent, GestureState, GestureStateMachine
from hand_tracker import HandTracker
from smoothing.filters import SpatialCursorFilter
from ui import UIManager
from ui.dashboard import DashboardOverlay, FPSMeter

last_recognized_word: str | None = None
working_recognizer = False


STATE_HINTS = {
    GestureState.IDLE: "Awaiting hand",
    GestureState.HOVER: "Ready",
    GestureState.POINT: "Point to aim / dwell-select",
    GestureState.CLICK_READY: "Pinch detected",
    GestureState.CLICK: "Click",
    GestureState.DRAG: "Drag",
    GestureState.SCROLL: "Two-finger slide swipe",
    GestureState.DRAW: "Air draw",
    GestureState.PAUSED: "Paused - open palm",
}


def audio_recognition() -> None:
    global last_recognized_word, working_recognizer
    recognizer = sr.Recognizer()
    microphone = sr.Microphone()
    with microphone as source:
        recognizer.adjust_for_ambient_noise(source)
        while True:
            try:
                audio = recognizer.listen(source, timeout=5, phrase_time_limit=5)
                working_recognizer = True
                text = recognizer.recognize_google(audio, language="en-US")
                last_recognized_word = text.lower()
            except sr.UnknownValueError:
                pass
            except sr.RequestError as error:
                print(f"Speech API error: {error}")
            except sr.WaitTimeoutError:
                pass
            finally:
                working_recognizer = False


def flash_white(frame, alpha: float = 0.45) -> None:
    white = np.full_like(frame, 255)
    cv2.addWeighted(white, alpha, frame, 1 - alpha, 0, frame)


def composite_canvas(frame, canvas: DrawingCanvas):
    drawing = canvas.get_display()
    mask = cv2.threshold(cv2.cvtColor(drawing, cv2.COLOR_BGR2GRAY), 1, 255, cv2.THRESH_BINARY)[1].astype(np.uint8)
    if mask.shape != frame.shape[:2]:
        mask = cv2.resize(mask, (frame.shape[1], frame.shape[0]))
    return cv2.add(
        cv2.bitwise_and(frame, frame, mask=cv2.bitwise_not(mask)),
        cv2.bitwise_and(drawing, drawing, mask=mask),
    )


def apply_canvas_interaction(canvas: DrawingCanvas, ui: UIManager, tools: TeachingToolState, event: GestureEvent | None) -> None:
    if event is None or event.cursor is None or event.state == GestureState.PAUSED:
        canvas.stop_drawing()
        return

    point = event.cursor
    if event.state == GestureState.DRAW and tools.active_tool in (TeachingTool.PEN, TeachingTool.HIGHLIGHTER):
        canvas.set_tool(Tools.PEN)
        canvas.thickness = max(ui.get_brush_size(), 24) if tools.active_tool == TeachingTool.HIGHLIGHTER else ui.get_brush_size()
        if not canvas.drawing:
            canvas.start_drawing(point)
        else:
            canvas.draw(point)
    elif event.state == GestureState.DRAW and tools.active_tool == TeachingTool.ERASER:
        canvas.set_tool(Tools.ERASER)
        canvas.eraser_thickness = ui.get_eraser_size()
        if not canvas.drawing:
            canvas.start_drawing(point)
        else:
            canvas.draw(point)
    else:
        canvas.stop_drawing()


def handle_ui_actions(ui_result: dict, canvas: DrawingCanvas, ui: UIManager, tools: TeachingToolState, recorder: RecordingSession, presentation: PresentationSession) -> float | None:
    flash_until = None
    if "colour" in ui_result:
        canvas.set_colour(ui_result["colour"])
    if "tool" in ui_result:
        key = ui_result["tool"]
        if key in ("pen", "highlighter", "laser", "eraser"):
            tools.select(key)
            if key == "eraser":
                canvas.set_tool(Tools.ERASER)
            else:
                canvas.set_tool(Tools.PEN)
        elif key == "clear":
            canvas.clear()
            flash_until = time.time() + 0.12
        elif key == "undo" and not canvas.undo():
            ui.toast("Nothing to undo", (100, 100, 100))
        elif key == "record":
            if recorder.is_recording:
                saved = recorder.stop()
                ui.toast(f"Saved {saved.name if saved else 'recording'}")
            else:
                path = recorder.start()
                ui.toast(f"Recording {path.name}", (70, 70, 245))
        elif key == "focus":
            presentation.toggle_focus()
            ui.toast(f"Focus mode {'on' if presentation.focus_mode else 'off'}")
    if "brush_size" in ui_result:
        canvas.thickness = ui.get_brush_size()
        canvas.eraser_thickness = ui.get_eraser_size()
    return flash_until


def handle_voice(canvas: DrawingCanvas, ui: UIManager) -> tuple[bool, str | None, float | None]:
    global last_recognized_word
    if not last_recognized_word:
        return False, None, None
    word = last_recognized_word
    last_recognized_word = None
    if "clear" in word:
        canvas.clear()
        ui.toast("Canvas cleared", (200, 200, 200))
        return False, word, time.time() + 0.12
    if "undo" in word:
        canvas.undo()
        ui.toast("Undo", (200, 200, 200))
        return False, word, None
    if "exit" in word or "quit" in word:
        return True, word, None
    for colour in Colours:
        if colour.name.lower() in word:
            canvas.set_colour(colour.name)
            ui.set_colour(colour.name)
            ui.toast(f"● {colour.name.capitalize()}", colour.value)
            return False, word, None
    return False, word, None


def main() -> None:
    app_settings = AppSettings.load()
    try:
        camera = ThreadedCamera(CameraSettings(CAMERA_INDEX, CAMERA_WIDTH, CAMERA_HEIGHT, CAMERA_FPS, FLIP_CAMERA)).start()
    except RuntimeError as e:
        print(str(e))
        print()
        print("macOS tips:")
        print("- System Settings → Privacy & Security → Camera → enable for Terminal/Cursor/Python")
        print("- If another app is using the webcam, quit it and retry.")
        return

    print(f"Camera running at: {camera.width}x{camera.height}@{CAMERA_FPS}")

    tracker = HandTracker()
    cursor_filter = SpatialCursorFilter(CURSOR_MIN_CUTOFF, CURSOR_BETA, CURSOR_PREDICTION_MS)
    gestures = GestureStateMachine()
    gestures.click_enter_ratio = app_settings.profile.click_threshold
    gestures.click_exit_ratio = app_settings.profile.click_threshold + 0.12

    canvas = DrawingCanvas(camera.width, camera.height)
    ui = UIManager(camera.width, camera.height)
    dashboard = DashboardOverlay(camera.width, camera.height)
    teaching_tools = TeachingToolState()
    presentation = PresentationSession()
    recorder = RecordingSession(camera.width, camera.height, fps=min(CAMERA_FPS, 30))
    circle_clear = CircleClearDetector()
    fps_meter = FPSMeter()
    pointer = PointerController(ControlSettings(enabled=ENABLE_OS_CONTROL or app_settings.enable_os_control, camera_width=camera.width, camera_height=camera.height))

    canvas.set_colour(ui.selected_colour)
    canvas.thickness = ui.get_brush_size()
    canvas.eraser_thickness = ui.get_eraser_size()

    if ENABLE_VOICE and app_settings.enable_voice:
        threading.Thread(target=audio_recognition, name="aircanvas-voice", daemon=True).start()

    flash_until = 0.0
    last_audio_command = None

    try:
        while True:
            ok, frame = camera.read()
            if not ok or frame is None:
                time.sleep(0.005)
                continue

            tracker.find_hands(frame, draw=False)
            hand = tracker.get_hand_frame(frame)
            raw_tip = hand.index_tip if hand else None
            motion = cursor_filter.update(raw_tip)
            event = gestures.update(hand, motion)

            is_selecting = event.state in (GestureState.POINT, GestureState.CLICK_READY, GestureState.CLICK)
            ui_result = ui.update(event.cursor, is_selecting)
            new_flash = handle_ui_actions(ui_result, canvas, ui, teaching_tools, recorder, presentation)
            if new_flash:
                flash_until = new_flash

            slide_action = presentation.update_from_gesture(event)
            if slide_action == "next_slide":
                ui.toast("Next slide")
            elif slide_action == "previous_slide":
                ui.toast("Previous slide")

            apply_canvas_interaction(canvas, ui, teaching_tools, event)
            if circle_clear.update(event.cursor, event.state == GestureState.DRAW):
                canvas.clear()
                ui.toast("Circle gesture · cleared")
                flash_until = time.time() + 0.12
            pointer.update(event)

            should_exit, audio_command, voice_flash = handle_voice(canvas, ui)
            if audio_command:
                last_audio_command = audio_command
            if voice_flash:
                flash_until = voice_flash
            if should_exit:
                break

            frame = composite_canvas(frame, canvas)
            if teaching_tools.active_tool == TeachingTool.LASER and event.cursor:
                cv2.circle(frame, event.cursor, 18, (60, 60, 255), 2)
                cv2.circle(frame, event.cursor, 4, (255, 255, 255), -1)
            if presentation.focus_mode and event.cursor:
                focus_overlay = np.zeros_like(frame)
                cv2.rectangle(focus_overlay, (0, 0), (camera.width, camera.height), (0, 0, 0), -1)
                cv2.circle(focus_overlay, event.cursor, 150, (255, 255, 255), -1)
                mask = cv2.cvtColor(focus_overlay, cv2.COLOR_BGR2GRAY)
                dim = cv2.addWeighted(frame, 0.35, np.zeros_like(frame), 0.65, 0)
                frame = np.where(mask[..., None] > 0, frame, dim)
            if time.time() < flash_until:
                flash_white(frame, alpha=0.55)
            if working_recognizer:
                cv2.circle(frame, (camera.width // 2, 70), 10, (0, 0, 220), -1)

            fps = fps_meter.tick()
            ui.draw(frame, last_audio_command, finger_tip=event.cursor, is_selecting=is_selecting, gesture_label=f"{event.label} · {STATE_HINTS[event.state]}", recording=recorder, presentation=presentation)
            dashboard.draw(frame, event, fps, app_settings)
            recorder.write(frame)

            cv2.imshow("AirCanvas Classroom", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("d"):
                dashboard.toggle()
            if key == ord("c"):
                dashboard.toggle_calibration()
            if key == ord("o"):
                pointer.settings.enabled = not pointer.settings.enabled
                ui.toast(f"OS control {'enabled' if pointer.settings.enabled else 'disabled'}")
            if key == ord("r"):
                if recorder.is_recording:
                    saved = recorder.stop()
                    ui.toast(f"Saved {saved.name if saved else 'recording'}")
                else:
                    path = recorder.start()
                    ui.toast(f"Recording {path.name}", (70, 70, 245))
            if key == ord("p"):
                recorder.toggle_pause()
    finally:
        if recorder.is_recording:
            recorder.stop()
        pointer.release()
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
