"""Lightweight Cricket Ball Trail & Pitch-Corridor Cue Detector.

Detects high-velocity small bright/red spherical motion blobs outside player bounding boxes
and maintains a Kalman/momentum-smoothed ball trajectory tail for broadcast visual overlays.
"""

from __future__ import annotations

from collections import deque
from typing import Deque, List, Optional, Tuple

import cv2
import numpy as np

from src.tracking.spatial_role_refiner import TrackedPlayer


class BallTrailTracker:
    """Tracks fast-moving cricket ball candidates via frame-differencing + color/size filtering."""

    def __init__(self, max_trail: int = 12) -> None:
        self.max_trail = max_trail
        self._prev_gray: Optional[np.ndarray] = None
        self._trail: Deque[Optional[Tuple[int, int]]] = deque(maxlen=max_trail)
        self._missed = 0

    def reset(self) -> None:
        self._prev_gray = None
        self._trail.clear()
        self._missed = 0

    def update(self, frame_bgr: np.ndarray, players: List[TrackedPlayer]) -> List[Tuple[int, int]]:
        h, w = frame_bgr.shape[:2]
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        gray_blur = cv2.GaussianBlur(gray, (5, 5), 0)

        if self._prev_gray is None or self._prev_gray.shape != gray_blur.shape:
            self._prev_gray = gray_blur
            return []

        diff = cv2.absdiff(self._prev_gray, gray_blur)
        self._prev_gray = gray_blur

        # Skip sudden camera cuts (global mean frame diff too high)
        if float(np.mean(diff)) > 14.0:
            self._trail.clear()
            return []

        _, mask = cv2.threshold(diff, 28, 255, cv2.THRESH_BINARY)
        # Exclude HUD margins and player interiors so player limbs aren't mistaken for the ball
        mask[: int(0.14 * h), :] = 0
        mask[int(0.86 * h) :, :] = 0
        for p in players:
            x1, y1, x2, y2 = [int(v) for v in p.bbox_xyxy]
            cv2.rectangle(mask, (max(0, x1 - 4), max(0, y1 - 4)), (min(w - 1, x2 + 4), min(h - 1, y2 + 4)), 0, -1)

        hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
        # Cricket balls are either white (high V, low S) or red/pink (hue near 0/180, moderate-high S)
        white_ball = cv2.inRange(hsv, (0, 0, 185), (180, 65, 255))
        red_ball = cv2.bitwise_or(
            cv2.inRange(hsv, (0, 95, 70), (12, 255, 255)),
            cv2.inRange(hsv, (168, 95, 70), (180, 255, 255)),
        )
        ball_color = cv2.bitwise_or(white_ball, red_ball)
        cand_mask = cv2.bitwise_and(mask, ball_color)

        contours, _ = cv2.findContours(cand_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        last_pt = next((pt for pt in reversed(self._trail) if pt is not None), None)

        best_pt: Optional[Tuple[int, int]] = None
        best_score = -1.0
        min_area = max(6.0, (w * h) * 1.2e-5)
        max_area = max(140.0, (w * h) * 3.5e-4)

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if not (min_area <= area <= max_area):
                continue
            perim = cv2.arcLength(cnt, True) + 1e-6
            circularity = float(4.0 * np.pi * area / (perim * perim))
            if circularity < 0.42:
                continue
            M = cv2.moments(cnt)
            if M["m00"] < 1e-5:
                continue
            cx, cy = int(M["m10"] / M["m00"]), int(M["m01"] / M["m00"])

            score = circularity
            if last_pt is not None:
                dist = float(np.hypot(cx - last_pt[0], cy - last_pt[1]))
                if dist > max(w, h) * 0.20:
                    continue
                score += max(0.0, 1.0 - dist / (max(w, h) * 0.18))
            if score > best_score:
                best_score = score
                best_pt = (cx, cy)

        if best_pt is not None:
            self._trail.append(best_pt)
            self._missed = 0
        else:
            self._missed += 1
            if self._missed > 4:
                self._trail.clear()

        return [pt for pt in self._trail if pt is not None]
