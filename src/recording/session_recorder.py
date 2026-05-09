"""Lightweight MP4 recorder for the composed classroom frame."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import time

import cv2
import numpy as np


@dataclass
class RecordingSession:
    width: int
    height: int
    fps: int = 30
    output_dir: Path = Path("recordings")

    def __post_init__(self) -> None:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.writer: cv2.VideoWriter | None = None
        self.path: Path | None = None
        self.started_at = 0.0
        self.paused_at = 0.0
        self.paused_total = 0.0
        self.is_paused = False

    @property
    def is_recording(self) -> bool:
        return self.writer is not None

    def start(self) -> Path:
        if self.writer is not None:
            return self.path or self._new_path()
        self.path = self._new_path()
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        self.writer = cv2.VideoWriter(str(self.path), fourcc, float(self.fps), (self.width, self.height))
        if not self.writer.isOpened():
            self.writer = None
            raise RuntimeError("Could not open MP4 writer")
        self.started_at = time.time()
        self.paused_total = 0.0
        self.paused_at = 0.0
        self.is_paused = False
        return self.path

    def pause(self) -> None:
        if self.writer is None or self.is_paused:
            return
        self.is_paused = True
        self.paused_at = time.time()

    def resume(self) -> None:
        if self.writer is None or not self.is_paused:
            return
        self.paused_total += time.time() - self.paused_at
        self.paused_at = 0.0
        self.is_paused = False

    def toggle_pause(self) -> None:
        if self.is_paused:
            self.resume()
        else:
            self.pause()

    def stop(self) -> Path | None:
        path = self.path
        if self.writer is not None:
            self.writer.release()
        self.writer = None
        self.path = None
        self.is_paused = False
        self.paused_at = 0.0
        return path

    def write(self, frame: np.ndarray) -> None:
        if self.writer is None or self.is_paused:
            return
        if frame.shape[1] != self.width or frame.shape[0] != self.height:
            frame = cv2.resize(frame, (self.width, self.height))
        self.writer.write(frame)

    def elapsed(self) -> float:
        if self.writer is None:
            return 0.0
        paused = self.paused_total
        if self.is_paused and self.paused_at:
            paused += time.time() - self.paused_at
        return max(0.0, time.time() - self.started_at - paused)

    def _new_path(self) -> Path:
        stamp = time.strftime("lesson_%Y%m%d_%H%M%S")
        return self.output_dir / f"{stamp}.mp4"
