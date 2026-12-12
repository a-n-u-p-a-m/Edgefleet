"""Cricket Ball Trajectory Tracker & Pitch-Strip / Wide-Guideline Corridor Estimator.

Combines:
  1. Pitch-Corridor Geometry Estimator: segments the central brownish pitch strip via HSV
     thresholding + morphological cleanup + convex hull / trapezoid fitting, projecting
     approximate left/right wide-guideline corridors in perspective.
  2. Fast Cricket Ball Motion Tracker: frame-differencing + white/red ball HSV + circularity
     filtering outside player bounding boxes, maintaining a momentum-filtered trajectory tail
     and checking whether the ball exits the pitch wide corridor.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Deque, List, Optional, Tuple

import cv2
import numpy as np

from src.tracking.spatial_role_refiner import TrackedPlayer


@dataclass
class BallPitchState:
    ball_trail: List[Tuple[int, int]] = field(default_factory=list)
    pitch_polygon: Optional[List[Tuple[int, int]]] = None  # 4-pt trapezoid [(tl),(tr),(br),(bl)]
    ball_outside_wide_corridor: bool = False


class BallTrailTracker:
    """Tracks fast-moving cricket ball candidates and estimates broadcast pitch corridor geometry."""

    def __init__(self, max_trail: int = 14) -> None:
        self.max_trail = max_trail
        self._prev_gray: Optional[np.ndarray] = None
        self._trail: Deque[Optional[Tuple[int, int]]] = deque(maxlen=max_trail)
        self._missed = 0
        self._pitch_ema: Optional[np.ndarray] = None  # Smoothed (4, 2) pitch trapezoid
        self._frame_idx = 0

    def reset(self) -> None:
        self._prev_gray = None
        self._trail.clear()
        self._missed = 0
        self._pitch_ema = None
        self._frame_idx = 0

    def _estimate_pitch_polygon(self, frame_bgr: np.ndarray, hsv: np.ndarray) -> Optional[List[Tuple[int, int]]]:
        """Detect the central broadcast cricket pitch trapezoid via HSV turf/pitch contrast."""
        h, w = frame_bgr.shape[:2]
        # Sandy/tan cricket pitch strip in HSV (H: 10-32, moderate S: 18-135, bright V: 95-240)
        pitch_mask = cv2.inRange(hsv, (10, 18, 95), (32, 135, 240))
        # Restrict to central field band (avoid top scoreboard / sky / bottom broadcast ticker)
        pitch_mask[: int(0.18 * h), :] = 0
        pitch_mask[int(0.84 * h) :, :] = 0
        pitch_mask[:, : int(0.18 * w)] = 0
        pitch_mask[:, int(0.82 * w) :] = 0

        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
        pitch_mask = cv2.morphologyEx(pitch_mask, cv2.MORPH_CLOSE, kernel)
        pitch_mask = cv2.morphologyEx(pitch_mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)))

        contours, _ = cv2.findContours(pitch_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None

        best_cnt = max(contours, key=cv2.contourArea)
        area_frac = cv2.contourArea(best_cnt) / float(w * h)
        if not (0.025 <= area_frac <= 0.38):
            return None

        pts = best_cnt.reshape(-1, 2)
        y_min, y_max = int(pts[:, 1].min()), int(pts[:, 1].max())
        if (y_max - y_min) < 0.16 * h:
            return None

        # Fit top-width and bottom-width of perspective pitch trapezoid
        top_band = pts[pts[:, 1] <= y_min + 0.15 * (y_max - y_min)]
        bot_band = pts[pts[:, 1] >= y_max - 0.15 * (y_max - y_min)]
        if len(top_band) < 3 or len(bot_band) < 3:
            return None

        tl_x, tr_x = float(np.percentile(top_band[:, 0], 10)), float(np.percentile(top_band[:, 0], 90))
        bl_x, br_x = float(np.percentile(bot_band[:, 0], 10)), float(np.percentile(bot_band[:, 0], 90))
        # Broadcast pitch narrows with distance (bottom width >= 0.85 * top width)
        if (tr_x - tl_x) < 16 or (br_x - bl_x) < 24:
            return None

        quad = np.array([[tl_x, y_min], [tr_x, y_min], [br_x, y_max], [bl_x, y_max]], dtype=np.float32)
        if self._pitch_ema is None:
            self._pitch_ema = quad
        else:
            self._pitch_ema = 0.20 * quad + 0.80 * self._pitch_ema
        return [(int(p[0]), int(p[1])) for p in self._pitch_ema]

    def _is_ball_wide_of_pitch(self, pt: Tuple[int, int], poly: Optional[List[Tuple[int, int]]]) -> bool:
        if poly is None or len(poly) != 4:
            return False
        bx, by = pt
        tl, tr, br, bl = poly
        y_top, y_bot = tl[1], bl[1]
        if not (y_top <= by <= y_bot):
            return False
        alpha = (by - y_top) / max(float(y_bot - y_top), 1.0)
        left_x = tl[0] + alpha * (bl[0] - tl[0])
        right_x = tr[0] + alpha * (br[0] - tr[0])
        corridor_w = max(right_x - left_x, 10.0)
        # Wide guideline sits ~12% outside the central stumps-to-stumps pitch strip edge
        margin = 0.12 * corridor_w
        return bx < (left_x - margin) or bx > (right_x + margin)

    def update(self, frame_bgr: np.ndarray, players: List[TrackedPlayer]) -> BallPitchState:
        self._frame_idx += 1
        h, w = frame_bgr.shape[:2]
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        gray_blur = cv2.GaussianBlur(gray, (5, 5), 0)
        hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)

        # Refresh pitch corridor every 3 frames for low latency
        if self._frame_idx % 3 == 1 or self._pitch_ema is None:
            pitch_poly = self._estimate_pitch_polygon(frame_bgr, hsv)
        else:
            pitch_poly = [(int(p[0]), int(p[1])) for p in self._pitch_ema] if self._pitch_ema is not None else None

        if self._prev_gray is None or self._prev_gray.shape != gray_blur.shape:
            self._prev_gray = gray_blur
            return BallPitchState(ball_trail=[], pitch_polygon=pitch_poly, ball_outside_wide_corridor=False)

        diff = cv2.absdiff(self._prev_gray, gray_blur)
        self._prev_gray = gray_blur

        if float(np.mean(diff)) > 14.0:
            self._trail.clear()
            self._pitch_ema = None
            return BallPitchState(ball_trail=[], pitch_polygon=None, ball_outside_wide_corridor=False)

        _, mask = cv2.threshold(diff, 28, 255, cv2.THRESH_BINARY)
        mask[: int(0.14 * h), :] = 0
        mask[int(0.86 * h) :, :] = 0
        for p in players:
            x1, y1, x2, y2 = [int(v) for v in p.bbox_xyxy]
            cv2.rectangle(mask, (max(0, x1 - 4), max(0, y1 - 4)), (min(w - 1, x2 + 4), min(h - 1, y2 + 4)), 0, -1)

        white_ball = cv2.inRange(hsv, (0, 0, 185), (180, 65, 255))
        red_ball = cv2.bitwise_or(
            cv2.inRange(hsv, (0, 95, 70), (12, 255, 255)),
            cv2.inRange(hsv, (168, 95, 70), (180, 255, 255)),
        )
        cand_mask = cv2.bitwise_and(mask, cv2.bitwise_or(white_ball, red_ball))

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

        trail = [pt for pt in self._trail if pt is not None]
        wide_flag = self._is_ball_wide_of_pitch(trail[-1], pitch_poly) if trail else False
        return BallPitchState(ball_trail=trail, pitch_polygon=pitch_poly, ball_outside_wide_corridor=wide_flag)
