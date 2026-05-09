from enum import Enum
import math
import time
from collections import deque

class GestureType(Enum):
    NONE = "none"
    DRAW = "draw"       # index + thumb pinch
    ERASE = "erase"     # open palm 
    SELECT = "select"   # index pointing
    CLEAR = "clear"     # fist with thumb out 

class GestureRecogniser:
    def __init__(self):
        # Pinch thresholds are computed relative to hand size to be robust across
        # camera distance. We still keep absolute fallbacks for safety.
        # Slightly stricter pinch to avoid accidental drawing.
        self._pinch_enter_ratio = 0.30
        self._pinch_exit_ratio  = 0.40

        self._abs_pinch_enter_px = 65
        self._abs_pinch_exit_px  = 85

        # Temporal smoothing: keep a short history and take the mode.
        self._history = deque(maxlen=7)
        self._stable_min_count = 4

        self._pinch_active = False
        self.current_gesture = GestureType.NONE

        # clear gesture timing (disabled by default in main loop)
        self.clear_gesture_start = 0
        self.clear_hold_time = 3.0
        self.is_clear_gesture = False

    def recognise_gesture(self, landmark_list):
        if not landmark_list:
            # reset clear gesture state when no hand detected
            self.is_clear_gesture = False
            self.clear_gesture_start = 0
            self._history.clear()
            self._pinch_active = False
            return GestureType.NONE
        
        landmarks = dict([(id, (x, y)) for id, x, y in landmark_list])

        fingers_extended = self._check_fingers_extended(landmarks)

        raw = self._recognise_raw(landmarks, fingers_extended)
        self._history.append(raw)

        # If we don't have enough samples yet, return raw.
        if len(self._history) < self._stable_min_count:
            self.current_gesture = raw
            return raw

        # Mode of recent gestures (stable if appears enough times).
        counts = {}
        for g in self._history:
            counts[g] = counts.get(g, 0) + 1

        best_gesture = max(counts, key=counts.get)
        if counts[best_gesture] >= self._stable_min_count:
            self.current_gesture = best_gesture
            return best_gesture

        # If no stable winner, keep last stable gesture to reduce flicker.
        return self.current_gesture

    def _recognise_raw(self, landmarks, fingers_extended):
        # 1) DRAW: "pen hold" = pinch + index extended + other fingers mostly curled.
        # This prevents accidental drawing when the hand is open or transitioning.
        pinch_distance = self._calculate_distance(landmarks[4], landmarks[8])
        hand_scale = self._hand_scale_px(landmarks)

        # ratio-based thresholds (fallback to absolute when scale is tiny/invalid)
        enter_px = self._abs_pinch_enter_px
        exit_px  = self._abs_pinch_exit_px
        if hand_scale and hand_scale > 1:
            enter_px = min(enter_px, self._pinch_enter_ratio * hand_scale)
            exit_px  = max(exit_px,  self._pinch_exit_ratio  * hand_scale)

        if self._pinch_active:
            if pinch_distance > exit_px:
                self._pinch_active = False
        else:
            if pinch_distance < enter_px:
                self._pinch_active = True

        index_extended = bool(fingers_extended[1])
        other_extended_count = sum(1 for f in fingers_extended[2:] if f)
        pen_hold_posture = index_extended and other_extended_count <= 1

        if self._pinch_active and pen_hold_posture:
            return GestureType.DRAW
        if self._pinch_active and not pen_hold_posture:
            # Pinched but not in a pen posture: treat as NONE so the pen is "down".
            # (You can still enter SELECT/ERASE once posture matches those gestures.)
            return GestureType.NONE
        
        # check for erase gesture
        if all(fingers_extended):
            return GestureType.ERASE
        
        # check for select gesture 
        if self._is_select_gesture(landmarks, fingers_extended):
            return GestureType.SELECT
        
        # # check for clear gesture
        # if fingers_extended[0] and not any(fingers_extended[1:]):
        #     # Start timing if we just entered clear gesture
        #     if not self.is_clear_gesture:
        #         self.clear_gesture_start = time.time()
        #         self.is_clear_gesture = True
            
        #     # Check if we've held the gesture long enough
        #     if time.time() - self.clear_gesture_start >= self.clear_hold_time:
        #         return GestureType.CLEAR
        # else:
        #     # Reset clear gesture state if hand position changes
        #     self.is_clear_gesture = False
        #     self.clear_gesture_start = 0
        
        return GestureType.NONE
    
    def _is_select_gesture(self, landmarks, fingers_extended):
        index_extended = fingers_extended[1]

        other_fingers_curled = not any([fingers_extended[2], fingers_extended[3], fingers_extended[4]])

        # Check index finger angle (should be pointing upward)
        index_tip = landmarks[8]    # Index tip
        index_pip = landmarks[6]    # Index PIP (middle joint)
        
        # Calculate angle between index finger and vertical
        dx = index_tip[0] - index_pip[0]
        dy = index_tip[1] - index_pip[1]
        angle = abs(math.degrees(math.atan2(dx, -dy)))  # Negative dy because y increases downward

        # Check if index is relatively straight and vertical
        is_vertical = angle < 40  # slightly more forgiving for real use

        # Check if index is above other fingers
        index_tip_y = landmarks[8][1]
        other_tips_y = [landmarks[i][1] for i in [12, 16, 20]]  # Middle, Ring, Pinky tips
        is_highest = all(index_tip_y < y for y in other_tips_y)
                         
        # Combined conditions for SELECT gesture
        return (index_extended and 
                other_fingers_curled and 
                is_vertical and 
                is_highest)

    def _calculate_distance(self, point1, point2):
        return math.sqrt((point1[0] - point2[0]) ** 2 + (point1[1] - point2[1]) ** 2)

    def _hand_scale_px(self, landmarks) -> float:
        """
        Estimate hand size in pixels for normalization.
        We use wrist (0) to middle MCP (9) distance which is stable.
        """
        try:
            return self._calculate_distance(landmarks[0], landmarks[9])
        except Exception:
            return 0.0
    
    def _check_fingers_extended(self, landmarks):
        # get palm center 
        palm_x = sum(landmarks[i][0] for i in [0, 5, 9, 13, 17]) / 5

        thumb_extended = landmarks[4][0] < palm_x

        # Other fingers - compare y positions
        fingers = []
        for tip, mid, base in [(8,6,5), (12,10,9), (16,14,13), (20,18,17)]:  # Index to Pinky
            finger_tip_y = landmarks[tip][1]
            finger_base_y = landmarks[base][1]
            finger_mid_y = landmarks[mid][1]

            # A finger is extended if its tip is higher (smaller y) than both its mid and base points
            finger_extended = finger_tip_y < finger_mid_y < finger_base_y
            fingers.append(finger_extended)

        return [thumb_extended] + fingers
    


        
        