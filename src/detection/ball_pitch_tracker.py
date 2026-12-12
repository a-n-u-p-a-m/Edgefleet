"""Cricket Ball & Stumps Detector + ICC 2D Pitch Homography Wide-Line Verifier.

Combines:
  1. Optional Learned YOLO11n Stumps & Ball Detector (`weights/stumps_ball_yolo11n.pt`):
     Detects batting-end / bowling-end stumps and cricket balls directly.
  2. True 4-Point ICC 2D Pitch Homography (`cv2.getPerspectiveTransform`):
     Maps the perspective broadcast pitch trapezoid (refined by detected stump anchors) onto
     canonical ICC metric coordinates: x in [-1.525, +1.525] m (width 3.05 m), y in [0.0, 20.12] m
     (22 yards). Projects players and ball into meters and verifies exact ICC wide guidelines
     (|x_m| > 0.89 m = 35 inches from center stump).
  3. Classical Motion + White/Red Ball Circularity Fallback:
     Tracks fast-moving spherical ball candidates outside player bounding boxes even when a
     tiny blurred ball falls below YOLO confidence.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Deque, Dict, List, Optional, Tuple

import cv2
import numpy as np

from src.tracking.spatial_role_refiner import TrackedPlayer

# Canonical ICC Cricket Pitch dimensions (in meters): width 3.05 m, length 20.12 m (22 yds)
ICC_PITCH_HALF_W = 1.525
ICC_PITCH_LEN_M = 20.12
ICC_WIDE_LINE_X_M = 0.89  # 35 inches from middle stump
ICC_DST_QUAD = np.array(
    [
        [-ICC_PITCH_HALF_W, 0.0],
        [ICC_PITCH_HALF_W, 0.0],
        [ICC_PITCH_HALF_W, ICC_PITCH_LEN_M],
        [-ICC_PITCH_HALF_W, ICC_PITCH_LEN_M],
    ],
    dtype=np.float32,
)


@dataclass
class BallPitchState:
    ball_trail: List[Tuple[int, int]] = field(default_factory=list)
    pitch_polygon: Optional[List[Tuple[int, int]]] = None  # 4-pt trapezoid [(tl),(tr),(br),(bl)]
    stump_boxes: List[Tuple[float, float, float, float]] = field(default_factory=list)
    ball_outside_wide_corridor: bool = False
    ball_pitch_meters: Optional[Tuple[float, float]] = None  # (x_m, y_m) via ICC 2D homography
    player_pitch_meters: Dict[int, Tuple[float, float]] = field(default_factory=dict)
    homography_valid: bool = False


class PitchHomographyEstimator:
    """Computes and applies 4-point perspective homography from image pixels to ICC pitch meters."""

    def __init__(self) -> None:
        self.H: Optional[np.ndarray] = None

    def reset(self) -> None:
        self.H = None

    def update(self, pitch_quad_px: Optional[np.ndarray]) -> bool:
        if pitch_quad_px is None or pitch_quad_px.shape != (4, 2):
            self.H = None
            return False
        src = pitch_quad_px.astype(np.float32)
        # Validate non-degenerate convex trapezoid
        top_w = float(src[1, 0] - src[0, 0])
        bot_w = float(src[2, 0] - src[3, 0])
        h_px = float(min(src[2, 1], src[3, 1]) - max(src[0, 1], src[1, 1]))
        if top_w < 12.0 or bot_w < 16.0 or h_px < 20.0:
            self.H = None
            return False
        self.H = cv2.getPerspectiveTransform(src, ICC_DST_QUAD)
        return self.H is not None

    def image_to_pitch_meters(self, x_px: float, y_px: float) -> Optional[Tuple[float, float]]:
        if self.H is None:
            return None
        pt = np.array([[[float(x_px), float(y_px)]]], dtype=np.float32)
        mapped = cv2.perspectiveTransform(pt, self.H)[0, 0]
        xm, ym = float(mapped[0]), float(mapped[1])
        if not np.isfinite(xm) or not np.isfinite(ym):
            return None
        # Clamp extreme far-field perspective projections
        if abs(xm) > 45.0 or ym < -25.0 or ym > 65.0:
            return None
        return (round(xm, 2), round(ym, 2))


class BallTrailTracker:
    """Tracks cricket balls, optional YOLO11n stumps/ball detections, and ICC 2D pitch homography."""

    def __init__(self, max_trail: int = 14, stumps_weights: Optional[str | Path] = None) -> None:
        self.max_trail = max_trail
        self._prev_gray: Optional[np.ndarray] = None
        self._trail: Deque[Optional[Tuple[int, int]]] = deque(maxlen=max_trail)
        self._missed = 0
        self._pitch_ema: Optional[np.ndarray] = None  # Smoothed (4, 2) pitch trapezoid
        self._homography = PitchHomographyEstimator()
        self._frame_idx = 0
        self._stumps_boxes_cache: List[Tuple[float, float, float, float]] = []

        self._stumps_detector = None
        w_path = Path(stumps_weights) if stumps_weights else Path("weights/stumps_ball_yolo11n.pt")
        if w_path.exists():
            try:
                from ultralytics import YOLO
                self._stumps_detector = YOLO(str(w_path))
            except Exception:
                self._stumps_detector = None

    def reset(self) -> None:
        self._prev_gray = None
        self._trail.clear()
        self._missed = 0
        self._pitch_ema = None
        self._homography.reset()
        self._stumps_boxes_cache = []
        self._frame_idx = 0

    def _run_stumps_ball_detector(
        self, frame_bgr: np.ndarray
    ) -> Tuple[List[Tuple[float, float, float, float]], Optional[Tuple[int, int]]]:
        """Run optional fine-tuned YOLO11n stumps (cls 0) & ball (cls 1) detector."""
        if self._stumps_detector is None:
            return [], None
        res = self._stumps_detector.predict(frame_bgr, imgsz=512, conf=0.38, verbose=False)
        stumps: List[Tuple[float, float, float, float]] = []
        best_ball: Optional[Tuple[int, int]] = None
        best_ball_conf = 0.0
        if res and res[0].boxes is not None and len(res[0].boxes) > 0:
            xyxy = res[0].boxes.xyxy.cpu().numpy()
            cls = res[0].boxes.cls.cpu().numpy().astype(int)
            conf = res[0].boxes.conf.cpu().numpy()
            for b, c, cf in zip(xyxy, cls, conf):
                if c == 0:
                    stumps.append(tuple(float(v) for v in b))
                elif c == 1 and float(cf) > best_ball_conf:
                    best_ball_conf = float(cf)
                    best_ball = (int(0.5 * (b[0] + b[2])), int(0.5 * (b[1] + b[3])))
        return stumps, best_ball

    def _estimate_pitch_polygon(
        self,
        frame_bgr: np.ndarray,
        hsv: np.ndarray,
        stump_boxes: List[Tuple[float, float, float, float]],
    ) -> Optional[List[Tuple[int, int]]]:
        """Detect the central broadcast cricket pitch trapezoid via HSV contrast + optional stump anchors."""
        h, w = frame_bgr.shape[:2]
        pitch_mask = cv2.inRange(hsv, (10, 18, 95), (32, 135, 240))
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

        top_band = pts[pts[:, 1] <= y_min + 0.15 * (y_max - y_min)]
        bot_band = pts[pts[:, 1] >= y_max - 0.15 * (y_max - y_min)]
        if len(top_band) < 3 or len(bot_band) < 3:
            return None

        tl_x, tr_x = float(np.percentile(top_band[:, 0], 10)), float(np.percentile(top_band[:, 0], 90))
        bl_x, br_x = float(np.percentile(bot_band[:, 0], 10)), float(np.percentile(bot_band[:, 0], 90))
        if (tr_x - tl_x) < 16 or (br_x - bl_x) < 24:
            return None

        # Refine pitch centerline with learned stump detections if present
        if stump_boxes:
            stump_centers = [(0.5 * (b[0] + b[2]), b[3]) for b in stump_boxes]
            top_stumps = [c for c in stump_centers if c[1] < 0.5 * (y_min + y_max)]
            bot_stumps = [c for c in stump_centers if c[1] >= 0.5 * (y_min + y_max)]
            if top_stumps:
                cx_t = float(np.mean([c[0] for c in top_stumps]))
                half_t = 0.5 * (tr_x - tl_x)
                tl_x, tr_x = 0.65 * tl_x + 0.35 * (cx_t - half_t), 0.65 * tr_x + 0.35 * (cx_t + half_t)
            if bot_stumps:
                cx_b = float(np.mean([c[0] for c in bot_stumps]))
                half_b = 0.5 * (br_x - bl_x)
                bl_x, br_x = 0.65 * bl_x + 0.35 * (cx_b - half_b), 0.65 * br_x + 0.35 * (cx_b + half_b)

        quad = np.array([[tl_x, y_min], [tr_x, y_min], [br_x, y_max], [bl_x, y_max]], dtype=np.float32)
        if self._pitch_ema is None:
            self._pitch_ema = quad
        else:
            self._pitch_ema = 0.20 * quad + 0.80 * self._pitch_ema
        self._homography.update(self._pitch_ema)
        return [(int(p[0]), int(p[1])) for p in self._pitch_ema]

    def _is_ball_wide_of_pitch(
        self,
        pt: Tuple[int, int],
        poly: Optional[List[Tuple[int, int]]],
        ball_m: Optional[Tuple[float, float]],
    ) -> bool:
        # Prefer exact ICC 2D homography wide-line rule (|x_m| > 0.89 m within pitch length)
        if ball_m is not None:
            xm, ym = ball_m
            if -1.0 <= ym <= ICC_PITCH_LEN_M + 1.0:
                return abs(xm) > ICC_WIDE_LINE_X_M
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
        margin = 0.12 * corridor_w
        return bx < (left_x - margin) or bx > (right_x + margin)

    def update(self, frame_bgr: np.ndarray, players: List[TrackedPlayer]) -> BallPitchState:
        self._frame_idx += 1
        h, w = frame_bgr.shape[:2]
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        gray_blur = cv2.GaussianBlur(gray, (5, 5), 0)
        hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)

        # Refresh learned stumps/ball detector + pitch homography every 3 frames
        yolo_ball_pt: Optional[Tuple[int, int]] = None
        if self._frame_idx % 3 == 1 or self._pitch_ema is None:
            if self._stumps_detector is not None:
                self._stumps_boxes_cache, yolo_ball_pt = self._run_stumps_ball_detector(frame_bgr)
            pitch_poly = self._estimate_pitch_polygon(frame_bgr, hsv, self._stumps_boxes_cache)
        else:
            pitch_poly = [(int(p[0]), int(p[1])) for p in self._pitch_ema] if self._pitch_ema is not None else None

        # Map tracked player feet to ICC pitch meters when homography is valid
        player_meters: Dict[int, Tuple[float, float]] = {}
        if self._homography.H is not None:
            for p in players:
                if p.track_id >= 0:
                    fx = 0.5 * (p.bbox_xyxy[0] + p.bbox_xyxy[2])
                    fy = p.bbox_xyxy[3]
                    pm = self._homography.image_to_pitch_meters(fx, fy)
                    if pm is not None:
                        player_meters[p.track_id] = pm

        if self._prev_gray is None or self._prev_gray.shape != gray_blur.shape:
            self._prev_gray = gray_blur
            return BallPitchState(
                ball_trail=[],
                pitch_polygon=pitch_poly,
                stump_boxes=list(self._stumps_boxes_cache),
                ball_outside_wide_corridor=False,
                player_pitch_meters=player_meters,
                homography_valid=(self._homography.H is not None),
            )

        diff = cv2.absdiff(self._prev_gray, gray_blur)
        self._prev_gray = gray_blur

        if float(np.mean(diff)) > 14.0:
            self._trail.clear()
            self._pitch_ema = None
            self._homography.reset()
            return BallPitchState(
                ball_trail=[],
                pitch_polygon=None,
                stump_boxes=[],
                ball_outside_wide_corridor=False,
                homography_valid=False,
            )

        best_pt: Optional[Tuple[int, int]] = yolo_ball_pt
        if best_pt is None:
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
        ball_m = self._homography.image_to_pitch_meters(trail[-1][0], trail[-1][1]) if trail else None
        wide_flag = self._is_ball_wide_of_pitch(trail[-1], pitch_poly, ball_m) if trail else False
        return BallPitchState(
            ball_trail=trail,
            pitch_polygon=pitch_poly,
            stump_boxes=list(self._stumps_boxes_cache),
            ball_outside_wide_corridor=wide_flag,
            ball_pitch_meters=ball_m,
            player_pitch_meters=player_meters,
            homography_valid=(self._homography.H is not None),
        )
