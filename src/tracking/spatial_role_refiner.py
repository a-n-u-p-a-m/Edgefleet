"""Spatial-temporal player role refinement and track-level smoothing.

Pure appearance-based object detectors frequently confuse Striker and Non-Striker
because both batters wear nearly identical protective gear (helmet, pads, gloves, bat).
This module combines:
  1. Geometric pitch context: proximity of batters to detected Wicketkeeper (striker end)
     and bowlling-end Umpire (non-striker end).
  2. Track-level Exponential Moving Average (EMA) smoothing of role probabilities to
     eliminate single-frame role flickers while preserving persistent track IDs.
"""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

ROLE_NAMES: Dict[int, str] = {
    0: "Striker",
    1: "Non-Striker",
    2: "Umpire",
    3: "Wicketkeeper",
    4: "Other Person",
}
NAME_TO_ID: Dict[str, int] = {v: k for k, v in ROLE_NAMES.items()}

STRIKER_ID = 0
NON_STRIKER_ID = 1
UMPIRE_ID = 2
WICKETKEEPER_ID = 3
OTHER_ID = 4


@dataclass
class TrackedPlayer:
    track_id: int
    role_id: int
    role_name: str
    confidence: float
    bbox_xyxy: Tuple[float, float, float, float]
    raw_role_id: int
    spatial_adjusted: bool = False


def _bbox_center(bbox: Tuple[float, float, float, float]) -> Tuple[float, float]:
    x1, y1, x2, y2 = bbox
    return (0.5 * (x1 + x2), 0.5 * (y1 + y2))


def _bbox_foot(bbox: Tuple[float, float, float, float]) -> Tuple[float, float]:
    """Bottom-center point approximates player ground contact on the pitch."""
    x1, y1, x2, y2 = bbox
    return (0.5 * (x1 + x2), y2)


class SpatialTemporalRoleRefiner:
    """Refines raw per-frame detector role predictions using geometry + track history."""

    def __init__(
        self,
        num_classes: int = 5,
        ema_alpha: float = 0.30,
        history_len: int = 20,
        enable_spatial: bool = True,
        wk_striker_boost: float = 0.35,
        umpire_nonstriker_boost: float = 0.25,
    ) -> None:
        self.num_classes = num_classes
        self.ema_alpha = ema_alpha
        self.history_len = history_len
        self.enable_spatial = enable_spatial
        self.wk_striker_boost = wk_striker_boost
        self.umpire_nonstriker_boost = umpire_nonstriker_boost

        # Per-track EMA probability vector and raw detection count
        self._ema_probs: Dict[int, np.ndarray] = {}
        self._role_history: Dict[int, deque] = defaultdict(lambda: deque(maxlen=history_len))

    def reset(self) -> None:
        self._ema_probs.clear()
        self._role_history.clear()

    def _init_prob_vector(self, cls_id: int, conf: float) -> np.ndarray:
        """Convert a top-1 YOLO detection (cls_id, conf) into a soft probability vector."""
        probs = np.full(self.num_classes, (1.0 - conf) / max(self.num_classes - 1, 1), dtype=np.float32)
        probs[cls_id] = conf
        # Allow minor cross-mass between Striker and Non-Striker so spatial context can disambiguate
        if cls_id in (STRIKER_ID, NON_STRIKER_ID):
            other_batter = NON_STRIKER_ID if cls_id == STRIKER_ID else STRIKER_ID
            transfer = min(0.15, (1.0 - conf) * 0.5)
            probs[other_batter] += transfer
            probs /= probs.sum()
        return probs

    def update(
        self,
        detections: List[Dict],
        frame_shape: Tuple[int, int],
    ) -> List[TrackedPlayer]:
        """Update tracker state for one frame and return refined TrackedPlayer records.

        Args:
            detections: list of dicts with keys:
                - track_id (int)
                - class_id (int)
                - confidence (float)
                - bbox_xyxy (tuple of 4 floats)
            frame_shape: (height, width) of the current video frame.
        """
        if not detections:
            return []

        h, w = frame_shape
        diag = float(np.hypot(w, h)) + 1e-6

        # Build soft probability vectors for current frame
        frame_probs: List[np.ndarray] = []
        for det in detections:
            frame_probs.append(self._init_prob_vector(det["class_id"], det["confidence"]))

        adjusted_flags = [False] * len(detections)

        # Stage 1: Spatial disambiguation for batters when pitch anchors (WK / Umpire) exist
        if self.enable_spatial:
            wk_indices = [
                i for i, d in enumerate(detections)
                if d["class_id"] == WICKETKEEPER_ID and d["confidence"] >= 0.35
            ]
            ump_indices = [
                i for i, d in enumerate(detections)
                if d["class_id"] == UMPIRE_ID and d["confidence"] >= 0.35
            ]
            batter_indices = [
                i for i, d in enumerate(detections)
                if d["class_id"] in (STRIKER_ID, NON_STRIKER_ID)
            ]

            wk_pt: Optional[Tuple[float, float]] = None
            if wk_indices:
                best_wk = max(wk_indices, key=lambda idx: detections[idx]["confidence"])
                wk_pt = _bbox_foot(detections[best_wk]["bbox_xyxy"])

            ump_pt: Optional[Tuple[float, float]] = None
            if ump_indices:
                best_ump = max(ump_indices, key=lambda idx: detections[idx]["confidence"])
                ump_pt = _bbox_foot(detections[best_ump]["bbox_xyxy"])

            if len(batter_indices) >= 2 and wk_pt is not None:
                # Among detected batters, the one closest to the Wicketkeeper is the Striker;
                # the batter further away (especially near the Umpire) is the Non-Striker.
                dists_to_wk = [
                    (idx, float(np.hypot(_bbox_foot(detections[idx]["bbox_xyxy"])[0] - wk_pt[0],
                                         _bbox_foot(detections[idx]["bbox_xyxy"])[1] - wk_pt[1])) / diag)
                    for idx in batter_indices
                ]
                dists_to_wk.sort(key=lambda x: x[1])
                closest_idx = dists_to_wk[0][0]
                farthest_idx = dists_to_wk[-1][0]

                if dists_to_wk[-1][1] - dists_to_wk[0][1] > 0.04:
                    frame_probs[closest_idx][STRIKER_ID] += self.wk_striker_boost
                    frame_probs[closest_idx] /= frame_probs[closest_idx].sum()
                    adjusted_flags[closest_idx] = True

                    frame_probs[farthest_idx][NON_STRIKER_ID] += self.wk_striker_boost
                    frame_probs[farthest_idx] /= frame_probs[farthest_idx].sum()
                    adjusted_flags[farthest_idx] = True

            elif len(batter_indices) == 1 and wk_pt is not None:
                # Single visible batter: very close to wicketkeeper => Striker
                idx = batter_indices[0]
                bx, by = _bbox_foot(detections[idx]["bbox_xyxy"])
                d_wk = float(np.hypot(bx - wk_pt[0], by - wk_pt[1])) / diag
                if d_wk < 0.18:
                    frame_probs[idx][STRIKER_ID] += self.wk_striker_boost * 0.8
                    frame_probs[idx] /= frame_probs[idx].sum()
                    adjusted_flags[idx] = True
                elif ump_pt is not None:
                    d_ump = float(np.hypot(bx - ump_pt[0], by - ump_pt[1])) / diag
                    if d_ump < d_wk * 0.75:
                        frame_probs[idx][NON_STRIKER_ID] += self.umpire_nonstriker_boost
                        frame_probs[idx] /= frame_probs[idx].sum()
                        adjusted_flags[idx] = True

            # Additional check: batter directly beside bowling-end umpire is likely Non-Striker
            if ump_pt is not None and wk_pt is not None and len(batter_indices) >= 2:
                for idx in batter_indices:
                    bx, by = _bbox_foot(detections[idx]["bbox_xyxy"])
                    d_ump = float(np.hypot(bx - ump_pt[0], by - ump_pt[1])) / diag
                    d_wk = float(np.hypot(bx - wk_pt[0], by - wk_pt[1])) / diag
                    if d_ump < 0.14 and d_ump < d_wk:
                        frame_probs[idx][NON_STRIKER_ID] += self.umpire_nonstriker_boost
                        frame_probs[idx] /= frame_probs[idx].sum()
                        adjusted_flags[idx] = True

        # Stage 2: Track-level EMA temporal smoothing
        refined_players: List[TrackedPlayer] = []
        for i, det in enumerate(detections):
            tid = int(det["track_id"])
            probs = frame_probs[i]

            if tid < 0:
                smoothed = probs
            else:
                if tid not in self._ema_probs:
                    self._ema_probs[tid] = probs.copy()
                else:
                    self._ema_probs[tid] = (
                        self.ema_alpha * probs + (1.0 - self.ema_alpha) * self._ema_probs[tid]
                    )
                smoothed = self._ema_probs[tid]

            best_role_id = int(np.argmax(smoothed))
            best_conf = float(smoothed[best_role_id])
            if tid >= 0:
                self._role_history[tid].append(best_role_id)

            refined_players.append(
                TrackedPlayer(
                    track_id=tid,
                    role_id=best_role_id,
                    role_name=ROLE_NAMES[best_role_id],
                    confidence=round(best_conf, 4),
                    bbox_xyxy=tuple(float(v) for v in det["bbox_xyxy"]),
                    raw_role_id=int(det["class_id"]),
                    spatial_adjusted=adjusted_flags[i],
                )
            )

        return refined_players
