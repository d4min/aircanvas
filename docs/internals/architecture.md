# Architecture

This project is organized as a small, script-first codebase:

- `src/main.py`: entry point; owns the main loop, camera frames, and UI composition
- `src/hand_tracker.py`: MediaPipe hand tracking wrapper
- `src/gesture.py`: gesture classification / state transitions
- `src/drawing.py`: canvas strokes / erase logic
- `src/ui.py`: palette and on-screen UI overlays
- `src/config.py`: configuration constants
- `src/colours.py`: colour definitions

## Data flow (high level)

1. Capture a frame from the webcam.
2. Detect hands + landmarks.
3. Classify the current gesture.
4. Convert gesture + landmark positions into drawing actions.
5. Render UI overlays and show the final frame.
