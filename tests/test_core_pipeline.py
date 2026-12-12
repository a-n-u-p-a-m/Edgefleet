"""Fast CPU-safe unit & API schema test suite for CI and local regression verification."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.activity.umpire_pose import POSE_FEATURE_DIM, UmpirePoseMLP, extract_umpire_pose_features
from src.activity.video_model import DualBranchActivityFusion
from src.detection.ball_pitch_tracker import (
    ICC_PITCH_LEN_M,
    ICC_WIDE_LINE_X_M,
    BallTrailTracker,
    PitchHomographyEstimator,
)
from src.tracking.spatial_role_refiner import (
    NON_STRIKER_ID,
    STRIKER_ID,
    UMPIRE_ID,
    WICKETKEEPER_ID,
    ShotBoundaryDetector,
    SpatialTemporalRoleRefiner,
)
from src.visualization.highlights import extract_event_intervals


def test_shot_boundary_detector_detects_hard_cut() -> None:
    det = ShotBoundaryDetector(corr_threshold=0.62)
    green_field = np.zeros((180, 320, 3), dtype=np.uint8)
    green_field[:, :] = (40, 140, 40)
    crowd_red = np.zeros((180, 320, 3), dtype=np.uint8)
    crowd_red[:, :] = (30, 30, 210)

    assert det.is_cut(green_field) is False
    assert det.is_cut(green_field.copy()) is False
    assert det.is_cut(crowd_red) is True
    assert det.cut_count == 1


def test_spatial_role_refiner_disambiguates_striker_and_smooths_flips() -> None:
    refiner = SpatialTemporalRoleRefiner(enable_spatial=True, enable_reid=False, enable_deep_reid=False)
    # Wicketkeeper at top (y=200), Umpire at bottom (y=600)
    # Batter #1 is near WK (y=230), Batter #2 is near Umpire (y=580), both initially labeled Striker
    dets = [
        {"track_id": 10, "class_id": WICKETKEEPER_ID, "confidence": 0.90, "bbox_xyxy": (600, 140, 650, 200)},
        {"track_id": 20, "class_id": UMPIRE_ID, "confidence": 0.90, "bbox_xyxy": (610, 500, 660, 600)},
        {"track_id": 1, "class_id": STRIKER_ID, "confidence": 0.55, "bbox_xyxy": (580, 160, 630, 230)},
        {"track_id": 2, "class_id": STRIKER_ID, "confidence": 0.52, "bbox_xyxy": (590, 500, 640, 580)},
    ]
    out = []
    for _ in range(5):
        out = refiner.update(dets, frame_shape=(720, 1280))
    by_id = {p.track_id: p for p in out}
    assert by_id[1].role_id == STRIKER_ID
    assert by_id[2].role_id == NON_STRIKER_ID
    assert by_id[2].spatial_adjusted is True


def test_umpire_pose_features_shape_and_scale_invariance() -> None:
    rng = np.random.default_rng(42)
    kps = np.zeros((17, 3), dtype=np.float32)
    kps[:, :2] = rng.uniform(100, 200, size=(17, 2))
    kps[:, 2] = 0.9
    f1 = extract_umpire_pose_features(kps)
    assert f1.shape == (POSE_FEATURE_DIM,)
    assert np.all(np.isfinite(f1))

    # Translation + uniform scaling should produce identical normalized pose features
    kps_scaled = kps.copy()
    kps_scaled[:, :2] = kps[:, :2] * 2.5 + np.array([350.0, -120.0])
    f2 = extract_umpire_pose_features(kps_scaled)
    assert np.allclose(f1, f2, atol=1e-4)

    mlp = UmpirePoseMLP(input_dim=POSE_FEATURE_DIM, num_classes=4).eval()
    logits = mlp(torch.from_numpy(f1).unsqueeze(0))
    assert logits.shape == (1, 4)


def test_dual_branch_fusion_pose_gating_and_hysteresis() -> None:
    fusion = DualBranchActivityFusion(
        pose_fusion_weight=0.50,
        pose_signal_conf_threshold=0.65,
        ema_alpha=0.80,
        event_conf_threshold=0.50,
        min_persistence=2,
    )
    vid_normal = np.array([0.85, 0.05, 0.05, 0.05], dtype=np.float32)
    pose_leg_bye = np.array([0.02, 0.02, 0.94, 0.02], dtype=np.float32)

    r1 = fusion.update(vid_normal, pose_leg_bye)
    assert "umpire_pose" in r1["cue_source"]
    # Second consecutive window triggers hysteresis persistence
    r2 = fusion.update(np.array([0.30, 0.05, 0.60, 0.05], dtype=np.float32), pose_leg_bye)
    assert r2["label"] == "Leg Bye"
    assert r2["event_triggered"] is True


def test_pitch_homography_maps_center_and_wide_line() -> None:
    hom = PitchHomographyEstimator()
    quad = np.array([[560, 220], [720, 220], [820, 620], [460, 620]], dtype=np.float32)
    assert hom.update(quad) is True

    # Pitch center maps near x=0.0m, y in (0, 20.12)
    mid = hom.image_to_pitch_meters(640.0, 420.0)
    assert mid is not None
    assert abs(mid[0]) < 0.05
    assert 0.0 < mid[1] < ICC_PITCH_LEN_M

    # Point outside right pitch edge maps beyond ICC 0.89m wide guideline
    wide_pt = hom.image_to_pitch_meters(850.0, 620.0)
    assert wide_pt is not None
    assert abs(wide_pt[0]) > ICC_WIDE_LINE_X_M


def test_ball_tracker_handles_static_frames_cleanly() -> None:
    trk = BallTrailTracker(stumps_weights=Path("__nonexistent__.pt"))
    blank = np.full((360, 640, 3), 80, dtype=np.uint8)
    s1 = trk.update(blank, [])
    s2 = trk.update(blank, [])
    assert s1.ball_trail == []
    assert s2.ball_trail == []
    assert s2.ball_outside_wide_corridor is False


def test_highlights_interval_extractor() -> None:
    frames = []
    for i in range(50):
        lbl = "Wide" if 5 <= i <= 12 else ("Boundary" if 30 <= i <= 38 else "Normal")
        frames.append({
            "frame_idx": i,
            "timestamp_sec": i * 0.1,
            "activity": {"label": lbl, "confidence": 0.9, "event_triggered": lbl != "Normal"},
        })
    intervals = extract_event_intervals(frames, pad_sec=0.2, merge_gap_sec=0.3, min_clip_sec=0.4)
    assert len(intervals) == 2
    assert intervals[0][2] == "Wide"
    assert intervals[1][2] == "Boundary"


def test_fastapi_readonly_endpoints() -> None:
    from fastapi.testclient import TestClient
    from app.main import app

    client = TestClient(app)
    r_home = client.get("/")
    assert r_home.status_code == 200
    assert "EdgeFleet.AI" in r_home.text

    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"

    r_models = client.get("/api/models")
    assert r_models.status_code == 200
    data = r_models.json()
    assert "player_detectors" in data
    assert "inference_backends" in data
