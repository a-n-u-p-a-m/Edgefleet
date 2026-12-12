"""Umpire Pose Feature Extractor and Gesture Signal Classifier (Activity Branch 2).

Uses YOLO11n-pose (17 COCO keypoints) on detected Umpire bounding boxes to extract
scale- and translation-invariant skeletal features + explicit cricket umpire
biomechanical cues:
  - Wide: both arms extended horizontally (shoulder abduction ~90 deg, wrists wide apart)
  - Leg Bye: one knee raised + hand touching/near raised knee
  - Boundary (Four / Six): both arms raised overhead (Six) or arm waved horizontally across chest (Four)
  - Normal / Neutral: relaxed standing posture
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

# Standard COCO-17 keypoint indices
NOSE = 0
L_SHOULDER, R_SHOULDER = 5, 6
L_ELBOW, R_ELBOW = 7, 8
L_WRIST, R_WRIST = 9, 10
L_HIP, R_HIP = 11, 12
L_KNEE, R_KNEE = 13, 14
L_ANKLE, R_ANKLE = 15, 16

POSE_FEATURE_DIM = 61  # 17*3 normalized keypoints + 10 geometric angles/ratios


def _angle_deg(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Compute interior angle ABC in degrees, scaled to [0, 1] via /180."""
    ba = a - b
    bc = c - b
    na = np.linalg.norm(ba)
    nc = np.linalg.norm(bc)
    if na < 1e-6 or nc < 1e-6:
        return 0.0
    cos_val = float(np.clip(np.dot(ba, bc) / (na * nc), -1.0, 1.0))
    return math.degrees(math.acos(cos_val)) / 180.0


def extract_umpire_pose_features(keypoints_xyc: np.ndarray) -> np.ndarray:
    """Convert (17, 3) COCO keypoints [x, y, conf] into a 61-dim invariant feature vector."""
    if keypoints_xyc is None or keypoints_xyc.shape != (17, 3):
        return np.zeros(POSE_FEATURE_DIM, dtype=np.float32)

    xy = keypoints_xyc[:, :2].astype(np.float32).copy()
    conf = keypoints_xyc[:, 2].astype(np.float32).copy()

    # Anchor at mid-torso (average of shoulders and hips where confident)
    torso_idxs = [L_SHOULDER, R_SHOULDER, L_HIP, R_HIP]
    valid_torso = [xy[i] for i in torso_idxs if conf[i] > 0.2]
    if valid_torso:
        center = np.mean(valid_torso, axis=0)
    else:
        valid_all = xy[conf > 0.2]
        center = np.mean(valid_all, axis=0) if len(valid_all) > 0 else np.zeros(2, dtype=np.float32)

    # Scale by torso height or shoulder width for zoom/distance invariance
    shoulder_w = np.linalg.norm(xy[L_SHOULDER] - xy[R_SHOULDER]) if (conf[L_SHOULDER] > 0.2 and conf[R_SHOULDER] > 0.2) else 0.0
    hip_mid = 0.5 * (xy[L_HIP] + xy[R_HIP])
    sh_mid = 0.5 * (xy[L_SHOULDER] + xy[R_SHOULDER])
    torso_h = np.linalg.norm(sh_mid - hip_mid) if (conf[L_SHOULDER] > 0.2 and conf[L_HIP] > 0.2) else 0.0
    scale = max(float(torso_h), float(shoulder_w), 1.0)

    norm_xy = np.clip((xy - center) / scale, -5.0, 5.0)
    # Zero out unconfident keypoints
    norm_xy[conf < 0.15] = 0.0

    # 10 Domain-specific cricket umpire geometric features
    # 1-2: Left & Right elbow flexion angles (straight arms in Wide & Six)
    l_elbow_ang = _angle_deg(norm_xy[L_SHOULDER], norm_xy[L_ELBOW], norm_xy[L_WRIST])
    r_elbow_ang = _angle_deg(norm_xy[R_SHOULDER], norm_xy[R_ELBOW], norm_xy[R_WRIST])
    # 3-4: Left & Right shoulder abduction (hip-shoulder-wrist angle: ~0.5=90deg Wide, ~1.0=180deg Six)
    l_sh_abd = _angle_deg(norm_xy[L_HIP], norm_xy[L_SHOULDER], norm_xy[L_WRIST])
    r_sh_abd = _angle_deg(norm_xy[R_HIP], norm_xy[R_SHOULDER], norm_xy[R_WRIST])
    # 5-6: Wrist height relative to shoulders (negative y is UP in image coords -> invert so positive = raised)
    l_wrist_elev = float(norm_xy[L_SHOULDER, 1] - norm_xy[L_WRIST, 1])
    r_wrist_elev = float(norm_xy[R_SHOULDER, 1] - norm_xy[R_WRIST, 1])
    # 7: Horizontal wrist span (large in Wide signal!)
    wrist_span_x = float(abs(norm_xy[L_WRIST, 0] - norm_xy[R_WRIST, 0]))
    # 8: Knee lift asymmetry (one knee raised significantly higher than the other in Leg Bye!)
    knee_lift_diff = float(abs(norm_xy[L_KNEE, 1] - norm_xy[R_KNEE, 1]))
    # 9: Minimum wrist-to-knee distance (umpire tapping raised knee in Leg Bye!)
    d_wk_pairs = [
        np.linalg.norm(norm_xy[w] - norm_xy[k])
        for w in (L_WRIST, R_WRIST)
        for k in (L_KNEE, R_KNEE)
        if conf[w] > 0.2 and conf[k] > 0.2
    ]
    min_wrist_knee_dist = float(min(d_wk_pairs)) if d_wk_pairs else 3.0
    # 10: Mean upper-body keypoint confidence
    upper_conf = float(np.mean(conf[[L_SHOULDER, R_SHOULDER, L_ELBOW, R_ELBOW, L_WRIST, R_WRIST]]))

    geom = np.array(
        [
            l_elbow_ang,
            r_elbow_ang,
            l_sh_abd,
            r_sh_abd,
            np.clip(l_wrist_elev, -3.0, 3.0),
            np.clip(r_wrist_elev, -3.0, 3.0),
            np.clip(wrist_span_x, 0.0, 5.0),
            np.clip(knee_lift_diff, 0.0, 3.0),
            np.clip(min_wrist_knee_dist, 0.0, 4.0),
            upper_conf,
        ],
        dtype=np.float32,
    )

    flat_kp = np.concatenate([norm_xy, conf[:, None]], axis=1).reshape(-1)
    return np.concatenate([flat_kp, geom], axis=0).astype(np.float32)


class UmpirePoseMLP(nn.Module):
    """Lightweight residual MLP classifying umpire pose vectors into cricket signals."""

    def __init__(
        self,
        input_dim: int = POSE_FEATURE_DIM,
        hidden_dim: int = 128,
        num_classes: int = 4,
        dropout: float = 0.30,
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def heuristic_umpire_signal_prior(keypoints_xyc: np.ndarray) -> Tuple[Optional[str], float]:
    """Interpretable geometric sanity-check prior for extreme clear signals (for diagnostics/fallback)."""
    if keypoints_xyc is None or keypoints_xyc.shape != (17, 3):
        return None, 0.0
    feats = extract_umpire_pose_features(keypoints_xyc)
    geom = feats[51:]
    l_sh_abd, r_sh_abd = geom[2] * 180.0, geom[3] * 180.0
    l_w_elev, r_w_elev = geom[4], geom[5]
    wrist_span_x = geom[6]
    knee_lift_diff = geom[7]
    min_wk_dist = geom[8]
    upper_conf = geom[9]

    if upper_conf < 0.35:
        return None, 0.0

    # Both arms raised high above shoulders -> Boundary (Six)
    if l_w_elev > 0.75 and r_w_elev > 0.75 and l_sh_abd > 130 and r_sh_abd > 130:
        return "Boundary", 0.80
    # Both arms stretched horizontally wide -> Wide
    if wrist_span_x > 2.1 and abs(l_w_elev) < 0.45 and abs(r_w_elev) < 0.45 and 65 <= l_sh_abd <= 120 and 65 <= r_sh_abd <= 120:
        return "Wide", 0.80
    # One knee raised + hand near knee -> Leg Bye
    if knee_lift_diff > 0.35 and min_wk_dist < 0.65:
        return "Leg Bye", 0.75

    return None, 0.0
