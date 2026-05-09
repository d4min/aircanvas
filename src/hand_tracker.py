"""MediaPipe hand tracker wrapper.

The tracker now returns clean landmark data only; premium UI rendering happens in
ui.py/dashboard.py instead of drawing raw landmark skeletons on top of the UX.
"""

from __future__ import annotations

import cv2
import mediapipe as mp

from config import MAX_HANDS, MIN_DETECTION_CONFIDENCE, MIN_TRACKING_CONFIDENCE
from tracking.hand import HandFrame


class HandTracker:
    def __init__(self) -> None:
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            max_num_hands=MAX_HANDS,
            min_detection_confidence=MIN_DETECTION_CONFIDENCE,
            min_tracking_confidence=MIN_TRACKING_CONFIDENCE,
            model_complexity=0,
        )
        self.results = None

    def find_hands(self, frame, draw: bool = False):
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb_frame.flags.writeable = False
        self.results = self.hands.process(rgb_frame)
        return frame

    def get_hand_position(self, frame, hand_number: int = 0):
        landmark_list: list[tuple[int, int, int]] = []
        if not self.results or not self.results.multi_hand_landmarks:
            return landmark_list
        if len(self.results.multi_hand_landmarks) <= hand_number:
            return landmark_list
        hand = self.results.multi_hand_landmarks[hand_number]
        height, width, _ = frame.shape
        for idx, landmark in enumerate(hand.landmark):
            landmark_list.append((idx, int(landmark.x * width), int(landmark.y * height)))
        return landmark_list

    def get_hand_frame(self, frame, hand_number: int = 0) -> HandFrame | None:
        landmarks = self.get_hand_position(frame, hand_number)
        if not landmarks:
            return None
        handedness = "unknown"
        confidence = 0.85
        if self.results and self.results.multi_handedness and len(self.results.multi_handedness) > hand_number:
            cls = self.results.multi_handedness[hand_number].classification[0]
            handedness = cls.label
            confidence = float(cls.score)
        return HandFrame(
            landmarks={idx: (x, y) for idx, x, y in landmarks},
            handedness=handedness,
            confidence=confidence,
        )

    def get_finger_position(self, frame, finger_id: int, hand_number: int = 0):
        hand = self.get_hand_frame(frame, hand_number)
        return hand.point(finger_id) if hand else None

    def get_finger_up_status(self, frame, hand_number: int = 0):
        hand = self.get_hand_frame(frame, hand_number)
        return hand.fingers_extended() if hand else [False] * 5
