"""Camera capture primitives with optional threaded buffering."""

from __future__ import annotations

from dataclasses import dataclass
import threading
import time
from typing import Optional

import cv2


@dataclass
class CameraSettings:
    index: int
    width: int
    height: int
    fps: int
    flip: bool = True


class ThreadedCamera:
    """A tiny latest-frame camera reader that lowers UI latency."""

    def __init__(self, settings: CameraSettings) -> None:
        self.settings = settings
        self.capture = cv2.VideoCapture(settings.index)
        self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, settings.width)
        self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, settings.height)
        self.capture.set(cv2.CAP_PROP_FPS, settings.fps)
        self.width = int(self.capture.get(cv2.CAP_PROP_FRAME_WIDTH)) or settings.width
        self.height = int(self.capture.get(cv2.CAP_PROP_FRAME_HEIGHT)) or settings.height
        self._lock = threading.Lock()
        self._frame = None
        self._ok = False
        self._running = False
        self._thread: Optional[threading.Thread] = None

    def start(self) -> "ThreadedCamera":
        self._running = True
        self._thread = threading.Thread(target=self._reader, name="aircanvas-camera", daemon=True)
        self._thread.start()
        return self

    def read(self):
        with self._lock:
            if self._frame is None:
                return False, None
            return self._ok, self._frame.copy()

    def release(self) -> None:
        self._running = False
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=0.5)
        self.capture.release()

    def _reader(self) -> None:
        while self._running:
            ok, frame = self.capture.read()
            if ok and self.settings.flip:
                frame = cv2.flip(frame, 1)
            with self._lock:
                self._ok = ok
                self._frame = frame
            if not ok:
                time.sleep(0.01)
