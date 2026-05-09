# AirCanvas (Computer Vision Mini Project)

AirCanvas is a student-friendly computer vision project that turns your webcam into a **gesture-controlled drawing app**. Instead of a mouse, you “draw in the air” and the system converts hand landmarks into strokes on a digital canvas.

Built with:

- **MediaPipe Hands**: real-time hand landmark detection (21 keypoints)
- **OpenCV**: camera capture, rendering UI, and drawing on the canvas
- **SpeechRecognition** (optional): simple voice commands (clear/exit/colour)

## Demo

- **Video**: see `demo.mp4`

## Quick start (one command)

```bash
chmod +x start.sh
./start.sh
```

## Installation (manual)

### Prerequisites

- Python 3.8+
- A webcam/camera

### Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python src/main.py
```

### `pyaudio` troubleshooting (voice commands)

Voice commands require `pyaudio`, which may need OS-level dependencies.

- **macOS**:

```bash
brew install portaudio
python -m pip install pyaudio
```

- **Ubuntu / Debian**:

```bash
sudo apt-get update
sudo apt-get install -y portaudio19-dev python3-dev
python -m pip install pyaudio
```

## How it works (computer vision pipeline)

At a high level, AirCanvas is a real-time loop:

1. Read a frame from the webcam
2. Detect the hand and extract **landmarks**
3. Classify a **gesture state** (SELECT / DRAW / ERASE)
4. Convert the fingertip position into **drawing actions**
5. Render the UI overlays + composited output frame

### Architecture diagram

```mermaid
flowchart LR
  A[Webcam frame\n(OpenCV VideoCapture)] --> B[Hand tracking\nMediaPipe Hands]
  B --> C[Landmarks (21 points)\n(x,y) in image coordinates]
  C --> D[Gesture recogniser\nSELECT / DRAW / ERASE]
  C --> E[Index fingertip\npoint (smoothed)]
  D --> F[Action router\nselect / paint / erase]
  E --> F
  F --> G[DrawingCanvas\nstrokes on separate canvas]
  G --> H[Composite\ncamera + canvas mask]
  H --> I[UI overlay\npalette + tools + status]
  I --> J[Display window\ncv2.imshow]
```

### What “gesture recognition” means here

MediaPipe gives you landmarks; gesture recognition is the “logic layer” that turns those landmarks into discrete states:

- **SELECT**: point with index finger to interact with UI (colour/tool/size)
- **DRAW**: a deliberate “pen hold” posture (pinch + index extended) to paint
- **ERASE**: open palm to erase

To make it usable in real life, the recogniser applies:

- **Normalization**: thresholds relative to hand size (robust to distance)
- **Hysteresis**: separate “enter/exit” thresholds (reduces flicker)
- **Temporal smoothing**: stable decisions over multiple frames

## Usage (gestures)

### Draw (pen hold)

Pinch your index finger and thumb and keep your index finger extended to draw.

![Pinch gesture](images/pinch.png)

### Select (UI interaction)

Point with your index finger to select colours/tools/brush size.

![Select gesture](images/select.png)

### Erase

Show an open palm to erase. A circle indicates eraser size.

![Erase gesture](images/erase.png)

### Controls

- Press **`q`** to quit

## Project structure (where to look first)

- `src/main.py`: main loop, orchestration, UI + canvas composition
- `src/hand_tracker.py`: MediaPipe wrapper that returns landmarks
- `src/gesture.py`: gesture classification + smoothing/hysteresis
- `src/drawing.py`: canvas strokes, tools (pen/eraser), clear
- `src/ui.py`: palette/tools/slider UI + dwell selection
- `src/config.py`: camera + tracking constants
- `src/colours.py`: colour definitions

## Ideas for students (easy extensions)

- Add **save/load** (export canvas as PNG)
- Add **shape tools** (rectangle/circle/line)
- Add **undo/redo** (store stroke segments)
- Add **handedness** (support left-hand mode)
- Add a **calibration screen** (tune thresholds interactively)

## Documentation site (GitHub Pages)

This repo includes a MkDocs site under `docs/` and a workflow that deploys it to **GitHub Pages** on pushes to `main`.

### Enable GitHub Pages

1. In GitHub, go to **Settings → Pages**
2. Under **Build and deployment**, set **Source** to **GitHub Actions**
3. Push to `main` (or run the workflow manually via **Actions**)

### Local docs preview

```bash
python -m pip install -r requirements-docs.txt
python -m mkdocs serve
```

## Credits

- Voice recognition feature: thanks to [@AlexCaranha](https://github.com/AlexCaranha)
