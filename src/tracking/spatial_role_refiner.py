"""Spatial-temporal player role refinement, track-level smoothing, and Appearance ReID linking.

Combines three complementary mechanisms on top of raw YOLO + BoT-SORT tracking:
  1. Lightweight Appearance ReID Linker: extracts HSV torso color histograms for each active
     track. When BoT-SORT spawns a new track ID after brief occlusion or rapid camera pan
     (<= 25 frames), it matches appearance similarity + spatial proximity to relink the
     original canonical track ID, reducing ID fragmentation.
  2. Geometric Pitch Context: disambiguates visually identical Striker vs. Non-Striker batters
     using foot-point proximity to detected Wicketkeeper (striker end) and bowler-end Umpire.
  3. Track-Level Exponential Moving Average (EMA) smoothing of role probabilities to eliminate
     single-frame role flickers while preserving persistent track identities.
"""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cv2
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
    reid_relinked: bool = False


def _bbox_foot(bbox: Tuple[float, float, float, float]) -> Tuple[float, float]:
    x1, y1, x2, y2 = bbox
    return (0.5 * (x1 + x2), y2)


def _extract_torso_hist(frame_bgr: np.ndarray, bbox: Tuple[float, float, float, float]) -> Optional[np.ndarray]:
    """Extract normalized HSV histogram of a player's central torso (jersey appearance)."""
    h, w = frame_bgr.shape[:2]
    x1, y1, x2, y2 = bbox
    bw, bh = x2 - x1, y2 - y1
    if bw < 10 or bh < 14:
        return None
    tx1 = max(0, int(x1 + 0.20 * bw))
    tx2 = min(w, int(x2 - 0.20 * bw))
    ty1 = max(0, int(y1 + 0.18 * bh))
    ty2 = min(h, int(y1 + 0.62 * bh))
    if tx2 - tx1 < 4 or ty2 - ty1 < 4:
        return None
    crop_hsv = cv2.cvtColor(frame_bgr[ty1:ty2, tx1:tx2], cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([crop_hsv], [0, 1], None, [16, 8], [0, 180, 0, 256]).flatten()
    norm = float(np.linalg.norm(hist)) + 1e-6
    return (hist / norm).astype(np.float32)


class SpatialTemporalRoleRefiner:
    """Refines raw per-frame detector role predictions using Appearance ReID + geometry + track EMA."""

    def __init__(
        self,
        num_classes: int = 5,
        ema_alpha: float = 0.30,
        history_len: int = 20,
        enable_spatial: bool = True,
        enable_reid: bool = True,
        wk_striker_boost: float = 0.35,
        umpire_nonstriker_boost: float = 0.25,
        reid_max_age: int = 25,
        reid_sim_threshold: float = 0.80,
    ) -> None:
        self.num_classes = num_classes
        self.ema_alpha = ema_alpha
        self.history_len = history_len
        self.enable_spatial = enable_spatial
        self.enable_reid = enable_reid
        self.wk_striker_boost = wk_striker_boost
        self.umpire_nonstriker_boost = umpire_nonstriker_boost
        self.reid_max_age = reid_max_age
        self.reid_sim_threshold = reid_sim_threshold

        self._frame_counter = 0
        self._ema_probs: Dict[int, np.ndarray] = {}
        self._role_history: Dict[int, deque] = defaultdict(lambda: deque(maxlen=history_len))

        # Appearance ReID gallery: canonical_id -> {"hist": np.ndarray, "foot": (x,y), "last_seen": int, "role": int}
        self._raw_to_canonical: Dict[int, int] = {}
        self._gallery: Dict[int, Dict] = {}
        self.reid_relink_count = 0

    def reset(self) -> None:
        self._frame_counter = 0
        self._ema_probs.clear()
        self._role_history.clear()
        self._raw_to_canonical.clear()
        self._gallery.clear()
        self.reid_relink_count = 0

    def _init_prob_vector(self, cls_id: int, conf: float) -> np.ndarray:
        probs = np.full(self.num_classes, (1.0 - conf) / max(self.num_classes - 1, 1), dtype=np.float32)
        probs[cls_id] = conf
        if cls_id in (STRIKER_ID, NON_STRIKER_ID):
            other_batter = NON_STRIKER_ID if cls_id == STRIKER_ID else STRIKER_ID
            transfer = min(0.15, (1.0 - conf) * 0.5)
            probs[other_batter] += transfer
            probs /= probs.sum()
        return probs

    def _resolve_canonical_id(
        self,
        raw_tid: int,
        bbox: Tuple[float, float, float, float],
        role_hint: int,
        frame_bgr: Optional[np.ndarray],
        diag: float,
        active_canonical_ids: set,
    ) -> Tuple[int, bool]:
        """Map raw tracker ID to canonical ID, relinking recently lost tracks via torso appearance + proximity."""
        if raw_tid < 0 or not self.enable_reid or frame_bgr is None:
            return raw_tid, False

        if raw_tid in self._raw_to_canonical:
            cid = self._raw_to_canonical[raw_tid]
            hist = _extract_torso_hist(frame_bgr, bbox)
            if cid in self._gallery:
                if hist is not None:
                    self._gallery[cid]["hist"] = 0.25 * hist + 0.75 * self._gallery[cid]["hist"]
                self._gallery[cid]["foot"] = _bbox_foot(bbox)
                self._gallery[cid]["last_seen"] = self._frame_counter
            return cid, False

        # Newly spawned raw_tid: attempt to relink to a recently lost canonical track
        hist = _extract_torso_hist(frame_bgr, bbox)
        foot = _bbox_foot(bbox)
        best_cid = None
        best_score = self.reid_sim_threshold

        if hist is not None:
            for cid, entry in list(self._gallery.items()):
                age = self._frame_counter - entry["last_seen"]
                if age <= 0 or age > self.reid_max_age or cid in active_canonical_ids:
                    continue
                # Must share compatible role group (batters with batters, WK/Umpire/Other with same)
                if entry["role"] != role_hint and not ({entry["role"], role_hint} <= {STRIKER_ID, NON_STRIKER_ID}):
                    continue
                dist_norm = float(np.hypot(foot[0] - entry["foot"][0], foot[1] - entry["foot"][1])) / diag
                if dist_norm > 0.22:
                    continue
                sim = float(np.dot(hist, entry["hist"]))
                score = sim - 0.5 * dist_norm
                if score > best_score:
                    best_score = score
                    best_cid = cid

        if best_cid is not None:
            self._raw_to_canonical[raw_tid] = best_cid
            self._gallery[best_cid]["hist"] = 0.30 * hist + 0.70 * self._gallery[best_cid]["hist"]
            self._gallery[best_cid]["foot"] = foot
            self._gallery[best_cid]["last_seen"] = self._frame_counter
            self.reid_relink_count += 1
            return best_cid, True

        # Register brand-new canonical track
        self._raw_to_canonical[raw_tid] = raw_tid
        if hist is not None:
            self._gallery[raw_tid] = {
                "hist": hist,
                "foot": foot,
                "last_seen": self._frame_counter,
                "role": role_hint,
            }
        return raw_tid, False

    def update(
        self,
        detections: List[Dict],
        frame_shape: Tuple[int, int],
        frame_bgr: Optional[np.ndarray] = None,
    ) -> List[TrackedPlayer]:
        self._frame_counter += 1
        if not detections:
            return []

        h, w = frame_shape
        diag = float(np.hypot(w, h)) + 1e-6

        frame_probs = [self._init_prob_vector(det["class_id"], det["confidence"]) for det in detections]
        adjusted_flags = [False] * len(detections)

        # Stage 1: Spatial pitch-geometry disambiguation for Striker vs. Non-Striker
        if self.enable_spatial:
            wk_indices = [i for i, d in enumerate(detections) if d["class_id"] == WICKETKEEPER_ID and d["confidence"] >= 0.35]
            ump_indices = [i for i, d in enumerate(detections) if d["class_id"] == UMPIRE_ID and d["confidence"] >= 0.35]
            batter_indices = [i for i, d in enumerate(detections) if d["class_id"] in (STRIKER_ID, NON_STRIKER_ID)]

            wk_pt = _bbox_foot(detections[max(wk_indices, key=lambda idx: detections[idx]["confidence"])]["bbox_xyxy"]) if wk_indices else None
            ump_pt = _bbox_foot(detections[max(ump_indices, key=lambda idx: detections[idx]["confidence"])]["bbox_xyxy"]) if ump_indices else None

            if len(batter_indices) >= 2 and wk_pt is not None:
                dists_to_wk = [
                    (idx, float(np.hypot(_bbox_foot(detections[idx]["bbox_xyxy"])[0] - wk_pt[0],
                                         _bbox_foot(detections[idx]["bbox_xyxy"])[1] - wk_pt[1])) / diag)
                    for idx in batter_indices
                ]
                dists_to_wk.sort(key=lambda x: x[1])
                closest_idx, farthest_idx = dists_to_wk[0][0], dists_to_wk[-1][0]
                if dists_to_wk[-1][1] - dists_to_wk[0][1] > 0.04:
                    frame_probs[closest_idx][STRIKER_ID] += self.wk_striker_boost
                    frame_probs[closest_idx] /= frame_probs[closest_idx].sum()
                    adjusted_flags[closest_idx] = True

                    frame_probs[farthest_idx][NON_STRIKER_ID] += self.wk_striker_boost
                    frame_probs[farthest_idx] /= frame_probs[farthest_idx].sum()
                    adjusted_flags[farthest_idx] = True
            elif len(batter_indices) == 1 and wk_pt is not None:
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

            if ump_pt is not None and wk_pt is not None and len(batter_indices) >= 2:
                for idx in batter_indices:
                    bx, by = _bbox_foot(detections[idx]["bbox_xyxy"])
                    d_ump = float(np.hypot(bx - ump_pt[0], by - ump_pt[1])) / diag
                    d_wk = float(np.hypot(bx - wk_pt[0], by - wk_pt[1])) / diag
                    if d_ump < 0.14 and d_ump < d_wk:
                        frame_probs[idx][NON_STRIKER_ID] += self.umpire_nonstriker_boost
                        frame_probs[idx] /= frame_probs[idx].sum()
                        adjusted_flags[idx] = True

        # Stage 2: Appearance ReID linking + Track-level EMA temporal smoothing
        active_cids = {self._raw_to_canonical[int(d["track_id"])] for d in detections if int(d["track_id"]) in self._raw_to_canonical}
        refined_players: List[TrackedPlayer] = []

        for i, det in enumerate(detections):
            raw_tid = int(det["track_id"])
            probs = frame_probs[i]
            prelim_role = int(np.argmax(probs))
            tid, relinked = self._resolve_canonical_id(
                raw_tid=raw_tid,
                bbox=det["bbox_xyxy"],
                role_hint=prelim_role,
                frame_bgr=frame_bgr,
                diag=diag,
                active_canonical_ids=active_cids,
            )
            active_cids.add(tid)

            if tid < 0:
                smoothed = probs
            else:
                if tid not in self._ema_probs:
                    self._ema_probs[tid] = probs.copy()
                else:
                    self._ema_probs[tid] = self.ema_alpha * probs + (1.0 - self.ema_alpha) * self._ema_probs[tid]
                smoothed = self._ema_probs[tid]

            best_role_id = int(np.argmax(smoothed))
            best_conf = float(smoothed[best_role_id])
            if tid >= 0:
                self._role_history[tid].append(best_role_id)
                if tid in self._gallery:
                    self._gallery[tid]["role"] = best_role_id

            refined_players.append(
                TrackedPlayer(
                    track_id=tid,
                    role_id=best_role_id,
                    role_name=ROLE_NAMES[best_role_id],
                    confidence=round(best_conf, 4),
                    bbox_xyxy=tuple(float(v) for v in det["bbox_xyxy"]),
                    raw_role_id=int(det["class_id"]),
                    spatial_adjusted=adjusted_flags[i],
                    reid_relinked=relinked,
                )
            )

        return refined_players
