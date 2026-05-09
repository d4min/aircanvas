# AirClassroom — AI Virtual Teaching Assistant

AirClassroom transforms the original AirCanvas hand-gesture drawing demo into a polished **AI-powered virtual classroom** for teachers, online educators, YouTubers, trainers, and coaching classes. It uses **MediaPipe + OpenCV** to let an educator stand in front of a camera, control a lesson naturally, annotate in the air, move through slides, focus attention, and record a finished teaching video without touching a keyboard or mouse.

> Product direction: Apple Vision Pro calmness, smart-classroom clarity, online-teaching practicality, and futuristic presentation controls.

## What changed

- **Minimal floating glass UI** — no developer side panels, no raw landmark clutter, and no technical overlays in the default teaching experience.
- **Teacher Presentation Mode** — full-camera lesson canvas with slide status, focus mode, virtual annotation tools, laser pointer, and whiteboard-ready state.
- **Natural gesture controls** — point, pinch, hold-pinch draw, two-finger slide swipe, open-palm pause, and circle-to-clear.
- **Zero-delay pen writing** — pen strokes begin the instant a pinch + pen posture is detected, with no hold timer. The One Euro cursor filter is tuned for low latency so strokes track your finger in real time.
- **Recording-first workflow** — export the composed camera + annotation + UI frame to lightweight MP4 recordings.
- **Education-first toolset** — pen, highlighter, eraser, laser pointer, spotlight/focus, undo, clear, gesture hints, confidence dashboard, and voice-command hooks.
- **Cleaner modular architecture** — dedicated packages for tracking, gestures, teaching tools, recording, UI, overlays, presentation, and settings.

## Core teaching workflow

1. Start AirClassroom and stand naturally in front of the webcam.
2. Use your **index finger** as a calm holographic cursor.
3. Hover over the bottom dock to choose a teaching tool.
4. **Pinch** (bring thumb and index tip together) to draw instantly — strokes begin with no delay.
5. Use a **two-finger horizontal swipe** to move between lesson slides.
6. Use an **open palm** to pause tracking when you need to speak freely.
7. Toggle **recording** from the dock or press `R`; AirClassroom saves an MP4 lesson in `recordings/`.

## Pen writing tips

For the best drawing experience:

- **Pen posture**: keep your index finger extended and ring + pinky fingers curled. This is the pen-hold posture that triggers instant drawing.
- **Pinch to draw**: bring your thumb tip to your index tip. The stroke starts the moment the pinch is detected — no hold required.
- **Release to stop**: open the pinch to lift the pen.
- **Lighting matters**: good front lighting dramatically improves tracking accuracy and reduces jitter.
- If strokes feel jittery, increase `smoothing_beta` in `aircanvas.settings.json` (default `0.08`). If they feel laggy, decrease it.

## Gesture guide

| Gesture | Teaching action |
| --- | --- |
| Point finger | Move the teaching cursor and aim at controls. |
| Pinch (index + thumb) | Draw, highlight, or erase instantly — no hold required. |
| Pinch + dwell on dock | Select a dock item or quick color. |
| Two-finger horizontal swipe | Previous / next slide. |
| Open palm | Pause tracking and avoid accidental input. |
| Circle while drawing | Clear annotations intentionally. |
| Voice: “clear”, “undo”, “exit” | Optional hands-free commands when voice is enabled. |

## Product UI

AirClassroom uses a dark, futuristic design system:

- Transparent glassmorphism panels
- Auto-hiding bottom mini dock
- Radial ink palette on the right edge
- Soft glowing cursor and dwell ring
- Recording timer chip
- Slide progress chip
- Focus/spotlight dimming
- Minimal gesture hint text

The default view is designed to feel like a real educational product, not a computer-vision demo.

## Screenshots

Add fresh screenshots or GIFs after running locally:

| Teaching mode | Recording | Focus / spotlight |
| --- | --- | --- |
| `images/teaching-mode.png` | `images/recording.png` | `images/focus-mode.png` |

Existing gesture reference images remain available:

- `images/pinch.png`
- `images/select.png`
- `images/erase.png`

## Architecture

```text
src/
├── camera/              # Threaded latest-frame camera capture
├── controls/            # Optional OS pointer/click/drag/scroll bridge
├── config/              # Runtime constants and calibration profile loading
├── gestures/            # Temporal gesture state machine and GestureEvent model
├── smoothing/           # One Euro filtering, cursor smoothing, prediction
├── tracking/            # HandFrame geometry and landmark helpers
├── teaching_tools/      # Teacher tools, active tool state, circle-clear gesture
├── recording/           # MP4 recording session, pause/resume, elapsed timer
├── presentation/        # Slide navigation, teaching/whiteboard/focus state
├── overlays/            # Future composable classroom overlays
├── settings/            # Future teacher/classroom preset package
├── ui/                  # Glassmorphism teaching HUD, dock, radial palette
├── drawing.py           # Annotation canvas, undo stack, text layer support
├── hand_tracker.py      # MediaPipe wrapper without raw landmark rendering
└── main.py              # Runtime orchestration pipeline
```

```mermaid
flowchart LR
  Camera[Threaded Camera] --> Tracker[MediaPipe HandTracker]
  Tracker --> HandFrame[HandFrame Geometry]
  HandFrame --> Filter[Spatial Cursor Filter]
  Filter --> Gestures[Gesture State Machine]
  Gestures --> UI[Glass Teaching UI]
  Gestures --> Tools[Teaching Tools]
  Gestures --> Presentation[Slide / Focus Controller]
  Tools --> Canvas[Annotation Canvas]
  Canvas --> Composite[Camera + Annotations]
  Presentation --> Composite
  UI --> Composite
  Composite --> Recorder[MP4 Recorder]
```

## Installation

### Prerequisites

- Python 3.10+
- Webcam or external camera
- Good front lighting for stable hand tracking
- Optional microphone support for voice commands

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

## Keyboard controls

| Key | Action |
| --- | --- |
| `Q` | Quit. |
| `R` | Start/stop MP4 lesson recording. |
| `P` | Pause/resume active recording. |
| `D` | Toggle advanced dashboard. |
| `C` | Toggle calibration details. |
| `O` | Toggle optional OS pointer control. |

## Recording

Recordings are saved as MP4 files in:

```text
recordings/lesson_YYYYMMDD_HHMMSS.mp4
```

The recorder captures the composed teaching frame: webcam, annotations, laser/focus effects, slide HUD, recording timer, and classroom UI. This makes it suitable for online courses, lecture replays, YouTube lessons, and coaching-class content.

## Calibration

AirClassroom still supports the existing calibration profile in `aircanvas.settings.json`:

```json
{
  "profile": {
    "hand_scale": 1.0,
    "sensitivity": 1.0,
    "click_threshold": 0.30,
    "smoothing_min_cutoff": 1.0,
    "smoothing_beta": 0.15,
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

Recommended setup:

1. Place the camera at eye or chest height.
2. Keep the teacher well lit and the background uncluttered.
3. Tune `click_threshold` if pinch selection feels too sensitive or too hard.
4. Keep OS control disabled until the teaching gestures are reliable.
5. Use the open-palm pause gesture whenever you are not interacting.

## Roadmap

- Real slide import and automatic slide detection
- Voice commands for slide navigation and tool selection
- Auto captions and lecture bookmarks
- AI gesture prediction from teacher-specific motion history
- Classroom analytics and attention heatmaps
- Multiple annotation layers and exportable lesson assets

## Troubleshooting

### Pen writing feels delayed or doesn't start

- Make sure you are using the **pen posture**: index finger extended, ring and pinky fingers curled down.
- The stroke starts the instant the pinch is detected — there is no hold timer.
- If strokes still lag, lower `smoothing_beta` in `aircanvas.settings.json` (try `0.05`).
- Poor lighting is the most common cause of tracking lag. Ensure your hand is well lit from the front.
- If accidental strokes appear, raise `click_threshold` slightly (e.g. `0.25`).

### MediaPipe install on Python 3.13+

The pinned MediaPipe dependency targets Python versions below 3.13. Use Python 3.10–3.12 for the smoothest setup.

### `pyaudio` install issues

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
