"""Hand tracking data structures and geometry helpers."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, Iterable, Optional, Tuple

Point = Tuple[int, int]


@dataclass
class HandFrame:
    """A single camera-frame snapshot of detected hand landmarks."""

    landmarks: Dict[int, Point]
    handedness: str = "unknown"
    confidence: float = 0.0

    @classmethod
    def from_landmark_list(cls, landmark_list: Iterable[tuple[int, int, int]], confidence: float = 1.0) -> "HandFrame":
        return cls({idx: (x, y) for idx, x, y in landmark_list}, confidence=confidence)

    @property
    def present(self) -> bool:
        return bool(self.landmarks)

    def point(self, landmark_id: int) -> Optional[Point]:
        return self.landmarks.get(landmark_id)

    @property
    def index_tip(self) -> Optional[Point]:
        return self.point(8)

    @property
    def thumb_tip(self) -> Optional[Point]:
        return self.point(4)

    @property
    def middle_tip(self) -> Optional[Point]:
        return self.point(12)

    def distance(self, a: int, b: int) -> float:
        pa = self.landmarks.get(a)
        pb = self.landmarks.get(b)
        if pa is None or pb is None:
            return 0.0
        return math.hypot(pa[0] - pb[0], pa[1] - pb[1])

    def hand_scale(self) -> float:
        """Stable normalization scale: wrist to middle MCP."""
        return max(1.0, self.distance(0, 9))

    def pinch_ratio(self, a: int = 4, b: int = 8) -> float:
        return self.distance(a, b) / self.hand_scale()

    def fingers_extended(self) -> list[bool]:
        if not self.present:
            return [False] * 5

        palm_x = sum(self.landmarks[i][0] for i in [0, 5, 9, 13, 17] if i in self.landmarks) / 5
        thumb_extended = self.landmarks[4][0] < palm_x if 4 in self.landmarks else False
        fingers = []
        for tip, mid, base in [(8, 6, 5), (12, 10, 9), (16, 14, 13), (20, 18, 17)]:
            if tip not in self.landmarks or mid not in self.landmarks or base not in self.landmarks:
                fingers.append(False)
                continue
            fingers.append(self.landmarks[tip][1] < self.landmarks[mid][1] < self.landmarks[base][1])
        return [thumb_extended] + fingers
