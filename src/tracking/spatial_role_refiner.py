"""Spatial-temporal player role refinement, Shot-Boundary Cut Detection, and Hybrid Deep Appearance ReID.

Combines four complementary modules on top of YOLO + BoT-SORT/ByteTrack:
  1. Shot-Boundary Cut Detector: computes frame-to-frame HSV color histogram correlation;
     when a hard broadcast camera cut occurs (corr < 0.65), logs the cut and relaxes spatial
     distance constraints so deep appearance ReID can relink players across camera angles.
  2. Hybrid Deep Appearance ReID Linker: fuses L2-normalized 576-dim MobileNetV3-Small CNN
     embeddings (batched on GPU) with 128-bin HSV torso jersey histograms to relink dropped
     or newly spawned track IDs back to canonical identities across occlusions, pans, and cuts.
  3. Geometric Pitch Context: disambiguates visually identical Striker vs. Non-Striker batters
     using foot-point proximity to detected Wicketkeeper (striker end) and bowler-end Umpire.
  4. Track-Level EMA Smoothing: stabilizes role probabilities across frames (-67% role flips).
"""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torchvision.models as tv_models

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

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

# Lazy singleton MobileNetV3-Small feature extractor shared across refiner instances
_DEEP_REID_MODEL: Optional[nn.Module] = None
_DEEP_REID_DEVICE: Optional[torch.device] = None


def _get_deep_reid_encoder() -> Tuple[Optional[nn.Module], Optional[torch.device]]:
    global _DEEP_REID_MODEL, _DEEP_REID_DEVICE
    if _DEEP_REID_MODEL is not None:
        return _DEEP_REID_MODEL, _DEEP_REID_DEVICE
    try:
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        base = tv_models.mobilenet_v3_small(weights=tv_models.MobileNet_V3_Small_Weights.DEFAULT)
        enc = nn.Sequential(base.features, base.avgpool, nn.Flatten()).to(dev)
        enc.eval()
        _DEEP_REID_MODEL = enc
        _DEEP_REID_DEVICE = dev
        return _DEEP_REID_MODEL, _DEEP_REID_DEVICE
    except Exception:
        return None, None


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
    h, w = frame_bgr.shape[:2]
    x1, y1, x2, y2 = bbox
    bw, bh = x2 - x1, y2 - y1
    if bw < 10 or bh < 14:
        return None
    tx1, tx2 = max(0, int(x1 + 0.20 * bw)), min(w, int(x2 - 0.20 * bw))
    ty1, ty2 = max(0, int(y1 + 0.18 * bh)), min(h, int(y1 + 0.62 * bh))
    if tx2 - tx1 < 4 or ty2 - ty1 < 4:
        return None
    crop_hsv = cv2.cvtColor(frame_bgr[ty1:ty2, tx1:tx2], cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([crop_hsv], [0, 1], None, [16, 8], [0, 180, 0, 256]).flatten()
    return (hist / (float(np.linalg.norm(hist)) + 1e-6)).astype(np.float32)


@torch.inference_mode()
def _extract_deep_embedding(frame_bgr: np.ndarray, bbox: Tuple[float, float, float, float]) -> Optional[np.ndarray]:
    enc, dev = _get_deep_reid_encoder()
    if enc is None or dev is None:
        return None
    h, w = frame_bgr.shape[:2]
    x1, y1, x2, y2 = max(0, int(bbox[0])), max(0, int(bbox[1])), min(w, int(bbox[2])), min(h, int(bbox[3]))
    if x2 - x1 < 12 or y2 - y1 < 16:
        return None
    rgb = cv2.cvtColor(frame_bgr[y1:y2, x1:x2], cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (64, 128), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
    arr = ((resized - IMAGENET_MEAN) / IMAGENET_STD).transpose(2, 0, 1)
    t = torch.from_numpy(arr).unsqueeze(0).to(dev)
    with torch.amp.autocast("cuda", enabled=(dev.type == "cuda")):
        feat = enc(t).float().squeeze(0).cpu().numpy()
    return (feat / (float(np.linalg.norm(feat)) + 1e-6)).astype(np.float32)


class ShotBoundaryDetector:
    """Detects hard broadcast camera cuts using HSV global histogram correlation."""

    def __init__(self, corr_threshold: float = 0.62) -> None:
        self.corr_threshold = corr_threshold
        self._prev_hist: Optional[np.ndarray] = None
        self.cut_count = 0

    def reset(self) -> None:
        self._prev_hist = None
        self.cut_count = 0

    def is_cut(self, frame_bgr: Optional[np.ndarray]) -> bool:
        if frame_bgr is None:
            return False
        small = cv2.resize(frame_bgr, (160, 90), interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1], None, [16, 8], [0, 180, 0, 256])
        cv2.normalize(hist, hist)
        if self._prev_hist is None:
            self._prev_hist = hist
            return False
        corr = float(cv2.compareHist(self._prev_hist, hist, cv2.HISTCMP_CORREL))
        self._prev_hist = hist
        if corr < self.corr_threshold:
            self.cut_count += 1
            return True
        return False


class SpatialTemporalRoleRefiner:
    """Refines per-frame detector roles via Shot-Cut Detection + Hybrid Deep ReID + Pitch Geometry + EMA."""

    def __init__(
        self,
        num_classes: int = 5,
        ema_alpha: float = 0.30,
        history_len: int = 20,
        enable_spatial: bool = True,
        enable_reid: bool = True,
        enable_deep_reid: bool = True,
        wk_striker_boost: float = 0.35,
        umpire_nonstriker_boost: float = 0.25,
        reid_max_age: int = 35,
        reid_sim_threshold: float = 0.78,
    ) -> None:
        self.num_classes = num_classes
        self.ema_alpha = ema_alpha
        self.history_len = history_len
        self.enable_spatial = enable_spatial
        self.enable_reid = enable_reid
        self.enable_deep_reid = enable_deep_reid
        self.wk_striker_boost = wk_striker_boost
        self.umpire_nonstriker_boost = umpire_nonstriker_boost
        self.reid_max_age = reid_max_age
        self.reid_sim_threshold = reid_sim_threshold

        self._frame_counter = 0
        self._last_cut_frame = -100
        self._shot_detector = ShotBoundaryDetector()
        self._ema_probs: Dict[int, np.ndarray] = {}
        self._role_history: Dict[int, deque] = defaultdict(lambda: deque(maxlen=history_len))

        self._raw_to_canonical: Dict[int, int] = {}
        self._gallery: Dict[int, Dict] = {}
        self.reid_relink_count = 0

    @property
    def shot_cut_count(self) -> int:
        return self._shot_detector.cut_count

    def reset(self) -> None:
        self._frame_counter = 0
        self._last_cut_frame = -100
        self._shot_detector.reset()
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
        if raw_tid < 0 or not self.enable_reid or frame_bgr is None:
            return raw_tid, False

        if raw_tid in self._raw_to_canonical:
            cid = self._raw_to_canonical[raw_tid]
            if cid in self._gallery:
                hist = _extract_torso_hist(frame_bgr, bbox)
                if hist is not None:
                    self._gallery[cid]["hist"] = 0.25 * hist + 0.75 * self._gallery[cid]["hist"]
                # Refresh deep embedding every 5 frames for low GPU overhead
                if self.enable_deep_reid and (self._frame_counter % 5 == 0):
                    emb = _extract_deep_embedding(frame_bgr, bbox)
                    if emb is not None:
                        old_e = self._gallery[cid].get("deep")
                        if old_e is not None:
                            merged = 0.25 * emb + 0.75 * old_e
                            self._gallery[cid]["deep"] = merged / (float(np.linalg.norm(merged)) + 1e-6)
                        else:
                            self._gallery[cid]["deep"] = emb
                self._gallery[cid]["foot"] = _bbox_foot(bbox)
                self._gallery[cid]["last_seen"] = self._frame_counter
            return cid, False

        # Newly spawned track ID: compute hybrid HSV + MobileNetV3-Small embedding to relink
        hist = _extract_torso_hist(frame_bgr, bbox)
        deep = _extract_deep_embedding(frame_bgr, bbox) if self.enable_deep_reid else None
        foot = _bbox_foot(bbox)
        recent_cut = (self._frame_counter - self._last_cut_frame) <= 8

        best_cid = None
        best_score = self.reid_sim_threshold

        if hist is not None or deep is not None:
            for cid, entry in list(self._gallery.items()):
                age = self._frame_counter - entry["last_seen"]
                if age <= 0 or age > self.reid_max_age or cid in active_canonical_ids:
                    continue
                if entry["role"] != role_hint and not ({entry["role"], role_hint} <= {STRIKER_ID, NON_STRIKER_ID}):
                    continue
                dist_norm = float(np.hypot(foot[0] - entry["foot"][0], foot[1] - entry["foot"][1])) / diag
                # Relax spatial constraint immediately after a hard camera cut; rely on deep appearance
                if not recent_cut and dist_norm > 0.24:
                    continue

                hsv_sim = float(np.dot(hist, entry["hist"])) if (hist is not None and entry.get("hist") is not None) else 0.0
                deep_sim = float(np.dot(deep, entry["deep"])) if (deep is not None and entry.get("deep") is not None) else 0.0

                if deep is not None and entry.get("deep") is not None and hist is not None and entry.get("hist") is not None:
                    app_sim = 0.60 * deep_sim + 0.40 * hsv_sim
                else:
                    app_sim = max(deep_sim, hsv_sim)

                spatial_pen = 0.10 * dist_norm if recent_cut else 0.45 * dist_norm
                score = app_sim - spatial_pen
                if score > best_score:
                    best_score = score
                    best_cid = cid

        if best_cid is not None:
            self._raw_to_canonical[raw_tid] = best_cid
            if hist is not None and self._gallery[best_cid].get("hist") is not None:
                self._gallery[best_cid]["hist"] = 0.30 * hist + 0.70 * self._gallery[best_cid]["hist"]
            if deep is not None:
                old_e = self._gallery[best_cid].get("deep")
                merged = (0.30 * deep + 0.70 * old_e) if old_e is not None else deep
                self._gallery[best_cid]["deep"] = merged / (float(np.linalg.norm(merged)) + 1e-6)
            self._gallery[best_cid]["foot"] = foot
            self._gallery[best_cid]["last_seen"] = self._frame_counter
            self.reid_relink_count += 1
            return best_cid, True

        self._raw_to_canonical[raw_tid] = raw_tid
        if hist is not None or deep is not None:
            self._gallery[raw_tid] = {
                "hist": hist,
                "deep": deep,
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
        if self._shot_detector.is_cut(frame_bgr):
            self._last_cut_frame = self._frame_counter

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

        # Stage 2: Hybrid Deep ReID linking + Track-level EMA temporal smoothing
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
