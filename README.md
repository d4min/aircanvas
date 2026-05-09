# AirCanvas Spatial OS

AirCanvas has evolved from a webcam drawing demo into a polished **touchless spatial interaction system** powered by Python, OpenCV, and MediaPipe. It combines filtered fingertip tracking, a temporal gesture state machine, futuristic OpenCV overlays, calibration controls, and an optional OS-pointer bridge for natural cursor control.

> Design target: Apple Vision Pro-style calm interactions, Ultraleap-like stability, and a portfolio-ready architecture that can grow into learned temporal gestures.

## Highlights

- **Smooth cursor tracking** with One Euro filtering, velocity estimation, and short-horizon motion prediction.
- **Gesture state machine** that gates all actions through stable states: `IDLE`, `HOVER`, `POINT`, `CLICK_READY`, `CLICK`, `DRAG`, `SCROLL`, `DRAW`, and `PAUSED`.
- **Advanced click logic** using normalized pinch distance, pinch velocity, hold duration, and debounce timing.
- **Modern spatial UX** with fingertip glow, animated dwell rings, confidence bars, FPS telemetry, toast feedback, and raw landmark visuals removed.
- **Air draw + erase canvas** with undo, clear, brush sizing, color palette, and voice commands.
- **Calibration dashboard** for hand scale, sensitivity, click threshold, camera alignment, lighting status, smoothing controls, and future custom gesture capture.
- **Optional OS controls** for cursor movement, left click, right click, drag, and scroll through `pyautogui`.
- **AI-ready structure** with isolated tracking, smoothing, gesture, controls, camera, UI, and config modules.

## Screenshots

Add portfolio screenshots or GIFs here after running the app locally:

| Spatial dashboard | Air drawing | Calibration |
| --- | --- | --- |
| `images/dashboard.png` | `images/air-draw.png` | `images/calibration.png` |

The existing gesture reference images remain available:

- `images/pinch.png`
- `images/select.png`
- `images/erase.png`

## Architecture

```text
src/
├── camera/              # Threaded latest-frame camera capture
├── controls/            # Optional OS pointer/click/drag/scroll bridge
├── config/              # Runtime settings and calibration profiles
├── gestures/            # Temporal gesture state machine and events
├── smoothing/           # EMA + One Euro cursor filters and prediction
├── tracking/            # HandFrame geometry and landmark helpers
├── ui/                  # Premium OpenCV HUD, panels, dashboard overlay
├── drawing.py           # Canvas, tools, undo stack
├── hand_tracker.py      # MediaPipe wrapper without raw landmark rendering
└── main.py              # Runtime orchestration pipeline
```

```mermaid
flowchart LR
  Camera[ThreadedCamera] --> Tracker[MediaPipe HandTracker]
  Tracker --> HandFrame[HandFrame geometry]
  HandFrame --> Filter[SpatialCursorFilter]
  HandFrame --> State[GestureStateMachine]
  Filter --> State
  State --> UI[Holographic UI + Dashboard]
  State --> Canvas[DrawingCanvas]
  State --> Controls[Optional OS PointerController]
  Config[Calibration Settings] --> Filter
  Config --> State
  Config --> UI
```

## Installation

### Prerequisites

- Python 3.10+
- Webcam or external camera
- Good front lighting for best MediaPipe confidence
- Optional: OS packages for microphone support if using voice commands

### Setup

```bash
git clone https://github.com/d4min/aircanvas.git
cd aircanvas
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Run

```bash
python src/main.py
```

## Interaction Guide

| Gesture | State | Action |
| --- | --- | --- |
| No hand | `IDLE` | App waits without triggering actions. |
| Open palm | `HOVER` | Hover/erase preview and safe navigation. |
| Index finger pointing | `POINT` | Smooth cursor aiming and dwell UI selection. |
| Thumb-index pinch begins | `CLICK_READY` | Arms click without immediately firing. |
| Quick pinch release | `CLICK` | Debounced click event. |
| Sustained pinch | `DRAW` / `DRAG` | Air draw in canvas or drag when OS control is enabled. |
| Two fingers extended | `SCROLL` | Scroll delta from vertical motion. |
| Fist | `PAUSED` | Pause mode to avoid unintended input. |

## Keyboard Controls

- `Q` — quit
- `D` — toggle dashboard overlay
- `C` — toggle calibration panel
- `O` — toggle optional OS pointer control

## Calibration

Open calibration with `C` and tune the profile in `aircanvas.settings.json` as needed:

```json
{
  "profile": {
    "hand_scale": 1.0,
    "sensitivity": 1.0,
    "click_threshold": 0.30,
    "smoothing_min_cutoff": 1.2,
    "smoothing_beta": 0.08,
    "camera_alignment": "centered",
    "lighting_ok": true
  },
  "theme": "holographic",
  "enable_os_control": false,
  "enable_voice": true,
  "enable_right_click": true,
  "enable_scroll": true,
  "enable_air_draw": true
}
```

Recommended calibration flow:

1. Center the camera at eye or chest height.
2. Open your hand at normal distance and check confidence is stable.
3. Pinch naturally; adjust `click_threshold` if clicks feel too sensitive or too hard.
4. Increase `smoothing_beta` for snappier motion or lower it for calmer motion.
5. Keep OS control disabled until gesture confidence feels reliable.

## Voice Commands

Voice recognition runs on a background thread when enabled:

- “Clear” clears the canvas.
- “Undo” restores the previous stroke.
- “Exit” or “Quit” closes the app.
- Color names such as “Red”, “Blue”, “Green”, “Yellow”, “White” update the brush.

### `pyaudio` troubleshooting

- **macOS**

  ```bash
  brew install portaudio
  pip install pyaudio
  ```

- **Ubuntu / Debian**

  ```bash
  sudo apt-get update
  sudo apt-get install -y portaudio19-dev python3-dev
  pip install pyaudio
  ```

## Roadmap

- [ ] Persist dashboard edits directly from the UI.
- [ ] Add per-user calibration profiles.
- [ ] Add screenshot/video capture mode for demos.
- [ ] Add learned temporal gesture prediction.
- [ ] Add custom gesture recording and training.
- [ ] Add React/PyQt companion dashboard for richer controls.
- [ ] Add multi-hand interaction and two-hand transforms.
- [ ] Add test fixtures for synthetic landmark sequences.

## Contributing

1. Fork the repository.
2. Create a feature branch.
3. Keep modules typed, focused, and independently testable.
4. Run `python -m compileall src` before opening a PR.
5. Include screenshots/GIFs for visible UX changes.

## Contributor Acknowledgment

Special thanks to [@AlexCaranha](https://github.com/AlexCaranha) for implementing the speech recognition functionality.
