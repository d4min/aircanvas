# Voice commands

AirCanvas can optionally listen for simple voice commands (via `speech_recognition` + `pyaudio`).

## Supported commands

- `clear`: clears the canvas
- `exit`: closes the application
- `blue`, `red`, `green`, `yellow`, `white`: change the drawing colour

## Notes

- Voice recognition runs in a separate thread while you draw.
- You may need to grant microphone permissions to your terminal / IDE.
