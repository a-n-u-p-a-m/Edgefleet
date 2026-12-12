"""Unified End-to-End Cricket Analytics Pipeline.

Combines:
  1. Fine-tuned YOLO11s player detection + BoT-SORT/ByteTrack tracking
  2. Spatial-Temporal Role Refiner (Striker vs Non-Striker geometric disambiguation + EMA)
  3. Dual-Branch Activity Classifier:
       - Branch 1: Spatio-Temporal Video Model (R(2+1)D-18 / Swin3D-T / ConvNeXt-BiGRU)
       - Branch 2: Umpire Pose Gesture Classifier (YOLO11n-pose keypoints + MLP)
     with Late Fusion + Temporal Hysteresis
  4. Broadcast-style HUD Video Overlay Renderer (H.264 MP4)
  5. Per-frame structured JSON and CSV annotation exporter
"""

from __future__ import annotations

import csv
import json
import time
from collections import deque
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import yaml
from ultralytics import YOLO

from src.activity.umpire_pose import UmpirePoseMLP, extract_umpire_pose_features
from src.activity.video_model import (
    ACTIVITY_CLASSES,
    CricketVideoClassifier,
    DualBranchActivityFusion,
)
from src.tracking.spatial_role_refiner import (
    UMPIRE_ID,
    SpatialTemporalRoleRefiner,
    TrackedPlayer,
)
from src.visualization.renderer import CricketOverlayRenderer, transcode_to_h264

# Kinetics-400 normalization constants for torchvision video models
VIDEO_MEAN = np.array([0.43216, 0.394666, 0.37645], dtype=np.float32)
VIDEO_STD = np.array([0.22803, 0.22145, 0.216989], dtype=np.float32)


def preprocess_video_clip(frames_bgr: List[np.ndarray], frame_size: int = 160) -> torch.Tensor:
    """Convert list of T BGR frames into normalized (1, 3, T, H, W) float32 tensor."""
    processed = []
    for f in frames_bgr:
        rgb = cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (frame_size, frame_size), interpolation=cv2.INTER_LINEAR)
        arr = resized.astype(np.float32) / 255.0
        arr = (arr - VIDEO_MEAN) / VIDEO_STD
        processed.append(arr)
    clip = np.stack(processed, axis=0)  # (T, H, W, 3)
    clip = np.transpose(clip, (3, 0, 1, 2))  # (3, T, H, W)
    return torch.from_numpy(clip).unsqueeze(0)  # (1, 3, T, H, W)


class CricketAnalyticsPipeline:
    """End-to-end cricket video understanding, tracking, overlay & annotation pipeline."""

    def __init__(
        self,
        pipeline_cfg_path: str | Path = "configs/pipeline.yaml",
        activity_cfg_path: str | Path = "configs/activity_classifier.yaml",
        device: Optional[str] = None,
    ) -> None:
        with open(pipeline_cfg_path, "r", encoding="utf-8") as f:
            self.cfg = yaml.safe_load(f)
        with open(activity_cfg_path, "r", encoding="utf-8") as f:
            self.act_cfg = yaml.safe_load(f)

        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

        # 1. Player Role Detector (fine-tuned YOLO11s)
        det_weights = Path(self.cfg["models"]["player_detector"])
        if not det_weights.exists():
            raise FileNotFoundError(f"Player detector weights not found: {det_weights}")
        self.player_detector = YOLO(str(det_weights))

        # 2. Umpire Pose Estimator + Gesture Classifier (Branch 2)
        pose_weights = Path(self.cfg["models"]["umpire_pose_detector"])
        self.pose_detector = YOLO(str(pose_weights) if pose_weights.exists() else "yolo11n-pose.pt")

        self.pose_classifier: Optional[UmpirePoseMLP] = None
        pose_mlp_path = Path(self.cfg["models"]["umpire_signal_classifier"])
        if pose_mlp_path.exists():
            ckpt = torch.load(pose_mlp_path, map_location=self.device, weights_only=False)
            self.pose_classifier = UmpirePoseMLP(
                input_dim=ckpt.get("input_dim", 61),
                hidden_dim=ckpt.get("hidden_dim", 128),
                num_classes=ckpt.get("num_classes", 4),
                dropout=0.0,
            ).to(self.device)
            self.pose_classifier.load_state_dict(ckpt["model_state_dict"])
            self.pose_classifier.eval()

        # 3. Spatio-Temporal Video Activity Classifier (Branch 1)
        self.video_classifier: Optional[CricketVideoClassifier] = None
        self.video_frame_size = int(self.act_cfg["video_branch"]["frame_size"])
        self.video_num_frames = int(self.act_cfg["video_branch"]["num_frames"])
        vid_ckpt_path = Path(self.cfg["models"]["video_activity_classifier"])
        if vid_ckpt_path.exists():
            v_ckpt = torch.load(vid_ckpt_path, map_location=self.device, weights_only=False)
            arch = v_ckpt.get("architecture", self.act_cfg["video_branch"]["architecture"])
            self.video_frame_size = int(v_ckpt.get("frame_size", self.video_frame_size))
            self.video_num_frames = int(v_ckpt.get("num_frames", self.video_num_frames))
            self.video_classifier = CricketVideoClassifier(
                architecture=arch,
                num_classes=v_ckpt.get("num_classes", 4),
                pretrained=False,
                dropout=0.0,
            ).to(self.device)
            self.video_classifier.load_state_dict(
                {k: v.float() for k, v in v_ckpt["model_state_dict"].items()}
            )
            self.video_classifier.eval()

        # 4. Renderer
        vis_cfg = self.cfg.get("visualization", {})
        self.renderer = CricketOverlayRenderer(
            role_colors=vis_cfg.get("role_colors"),
            event_colors=vis_cfg.get("event_colors"),
        )

    @torch.inference_mode()
    def _infer_umpire_pose(
        self, frame_bgr: np.ndarray, players: List[TrackedPlayer]
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """Extract umpire keypoints and run Branch 2 pose signal MLP if Umpire is visible."""
        if self.pose_classifier is None:
            return None, None
        conf_thresh = float(self.act_cfg["fusion"]["umpire_det_conf_threshold"])
        umpires = [p for p in players if p.role_id == UMPIRE_ID and p.confidence >= conf_thresh]
        if not umpires:
            return None, None

        best_ump = max(umpires, key=lambda p: p.confidence)
        h, w = frame_bgr.shape[:2]
        x1, y1, x2, y2 = best_ump.bbox_xyxy
        pad_x = 0.25 * (x2 - x1)
        pad_y = 0.20 * (y2 - y1)
        cx1 = max(0, int(x1 - pad_x))
        cy1 = max(0, int(y1 - pad_y))
        cx2 = min(w, int(x2 + pad_x))
        cy2 = min(h, int(y2 + pad_y))
        if cx2 - cx1 < 16 or cy2 - cy1 < 16:
            return None, None

        crop = frame_bgr[cy1:cy2, cx1:cx2]
        pose_res = self.pose_detector.predict(crop, verbose=False, conf=0.25, imgsz=256)
        if not pose_res or pose_res[0].keypoints is None or len(pose_res[0].keypoints.data) == 0:
            return None, None

        # Pick person closest to center of umpire crop
        kps_all = pose_res[0].keypoints.data.cpu().numpy()  # (N, 17, 3)
        kps_local = kps_all[0]
        feats = extract_umpire_pose_features(kps_local)
        logits = self.pose_classifier(torch.from_numpy(feats).unsqueeze(0).to(self.device))
        probs = torch.softmax(logits, dim=-1).squeeze(0).cpu().numpy()

        # Map keypoints back to full frame coordinates for visualization
        kps_global = kps_local.copy()
        kps_global[:, 0] += cx1
        kps_global[:, 1] += cy1
        return probs, kps_global

    @torch.inference_mode()
    def _infer_video_window(self, frame_buffer: List[np.ndarray]) -> Optional[np.ndarray]:
        """Run Branch 1 spatio-temporal video model on T sampled frames."""
        if self.video_classifier is None or len(frame_buffer) == 0:
            return None
        # Uniformly sample exactly video_num_frames from the temporal buffer
        n = len(frame_buffer)
        idxs = np.linspace(0, n - 1, self.video_num_frames).round().astype(int)
        sampled = [frame_buffer[i] for i in idxs]
        tensor = preprocess_video_clip(sampled, frame_size=self.video_frame_size).to(self.device)
        with torch.amp.autocast("cuda", enabled=(self.device.type == "cuda")):
            logits = self.video_classifier(tensor)
            probs = torch.softmax(logits.float(), dim=-1).squeeze(0).cpu().numpy()
        return probs

    def process_video(
        self,
        input_video: str | Path,
        output_video: str | Path,
        output_json: Optional[str | Path] = None,
        output_csv: Optional[str | Path] = None,
        max_frames: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Run full detection, tracking, activity classification, visualization & export."""
        input_video = Path(input_video)
        output_video = Path(output_video)
        output_video.parent.mkdir(parents=True, exist_ok=True)

        cap = cv2.VideoCapture(str(input_video))
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video: {input_video}")

        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        raw_temp_mp4 = output_video.with_name(f"{output_video.stem}_raw_tmp.mp4")
        writer = cv2.VideoWriter(
            str(raw_temp_mp4),
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (width, height),
        )

        # Fresh per-video tracker refiner & activity fusion state
        trk_cfg = self.cfg["tracking"]
        refiner = SpatialTemporalRoleRefiner(
            ema_alpha=float(trk_cfg["ema_role_alpha"]),
            history_len=int(trk_cfg["track_history_len"]),
            enable_spatial=bool(trk_cfg["enable_spatial_role_refiner"]),
            wk_striker_boost=float(trk_cfg["wk_striker_boost"]),
            umpire_nonstriker_boost=float(trk_cfg["umpire_nonstriker_boost"]),
        )
        fus_cfg = self.act_cfg["fusion"]
        fusion = DualBranchActivityFusion(
            pose_fusion_weight=float(fus_cfg["pose_fusion_weight"]),
            pose_signal_conf_threshold=float(fus_cfg["pose_signal_conf_threshold"]),
            ema_alpha=float(fus_cfg["ema_alpha"]),
            event_conf_threshold=float(fus_cfg["event_conf_threshold"]),
            min_persistence=int(fus_cfg["min_event_persistence_windows"]),
        )

        # Buffer ~2.5-3.5 seconds of frames for sliding-window video classification
        buf_len = max(self.video_num_frames, int(round(fps * 3.0)))
        frame_buffer: deque = deque(maxlen=buf_len)
        stride = max(1, int(fus_cfg["window_stride"]))

        det_cfg = self.cfg["detection"]
        tracker_yaml = f"{trk_cfg['tracker_type']}.yaml"

        # Reset Ultralytics internal tracker between videos
        if hasattr(self.player_detector, "predictor") and self.player_detector.predictor is not None:
            self.player_detector.predictor.trackers = []

        last_video_probs: Optional[np.ndarray] = None
        last_activity: Dict[str, Any] = {
            "label_id": 0,
            "label": "Normal",
            "confidence": 1.0,
            "probabilities": {ACTIVITY_CLASSES[i]: (1.0 if i == 0 else 0.0) for i in range(4)},
            "cue_source": "init",
            "event_triggered": False,
        }

        frame_records: List[Dict[str, Any]] = []
        csv_rows: List[Dict[str, Any]] = []
        t_start = time.perf_counter()
        timings = {"detect_track": 0.0, "pose": 0.0, "video_act": 0.0, "render": 0.0}

        frame_idx = 0
        while True:
            ret, frame_bgr = cap.read()
            if not ret:
                break
            if max_frames is not None and frame_idx >= max_frames:
                break

            timestamp_sec = frame_idx / fps
            frame_buffer.append(frame_bgr)

            # 1. Detect + Track Players
            t0 = time.perf_counter()
            results = self.player_detector.track(
                frame_bgr,
                persist=True,
                tracker=tracker_yaml,
                conf=float(det_cfg["conf_threshold"]),
                iou=float(det_cfg["iou_threshold"]),
                imgsz=int(det_cfg["imgsz"]),
                verbose=False,
            )
            raw_dets = []
            if results and results[0].boxes is not None and len(results[0].boxes) > 0:
                boxes = results[0].boxes
                xyxy_arr = boxes.xyxy.cpu().numpy()
                cls_arr = boxes.cls.cpu().numpy().astype(int)
                conf_arr = boxes.conf.cpu().numpy()
                id_arr = (
                    boxes.id.cpu().numpy().astype(int)
                    if boxes.id is not None
                    else np.full(len(cls_arr), -1, dtype=int)
                )
                for box, cid, cf, tid in zip(xyxy_arr, cls_arr, conf_arr, id_arr):
                    raw_dets.append(
                        {
                            "track_id": int(tid),
                            "class_id": int(cid),
                            "confidence": float(cf),
                            "bbox_xyxy": tuple(float(v) for v in box),
                        }
                    )
            players = refiner.update(raw_dets, frame_shape=(height, width))
            timings["detect_track"] += time.perf_counter() - t0

            # 2. Umpire Pose Branch (every 2 frames or when umpire detected)
            t1 = time.perf_counter()
            pose_probs, umpire_kps = self._infer_umpire_pose(frame_bgr, players)
            timings["pose"] += time.perf_counter() - t1

            # 3. Video Sequence Activity Branch (every `stride` frames once buffer warms up)
            t2 = time.perf_counter()
            if frame_idx % stride == 0 and len(frame_buffer) >= min(8, self.video_num_frames):
                last_video_probs = self._infer_video_window(list(frame_buffer))
                last_activity = fusion.update(last_video_probs, pose_probs)
            elif last_video_probs is not None and pose_probs is not None:
                # Only allow umpire pose updates after video context has warmed up
                last_activity = fusion.update(last_video_probs, pose_probs)
            timings["video_act"] += time.perf_counter() - t2

            # 4. Render overlay frame
            t3 = time.perf_counter()
            elapsed = max(time.perf_counter() - t_start, 1e-6)
            proc_fps = (frame_idx + 1) / elapsed
            vis_frame = self.renderer.render_frame(
                frame_bgr=frame_bgr,
                players=players,
                activity=last_activity,
                frame_idx=frame_idx,
                timestamp_sec=timestamp_sec,
                fps_proc=proc_fps,
                umpire_keypoints=umpire_kps,
            )
            writer.write(vis_frame)
            timings["render"] += time.perf_counter() - t3

            # 5. Record per-frame structured annotations
            players_json = [
                {
                    "track_id": p.track_id,
                    "role": p.role_name,
                    "confidence": round(p.confidence, 4),
                    "bbox_xyxy": [round(v, 1) for v in p.bbox_xyxy],
                    "spatial_adjusted": p.spatial_adjusted,
                }
                for p in players
            ]
            frame_records.append(
                {
                    "frame_idx": frame_idx,
                    "timestamp_sec": round(timestamp_sec, 3),
                    "activity": last_activity,
                    "players": players_json,
                }
            )

            if players:
                for p in players:
                    csv_rows.append(
                        {
                            "frame_idx": frame_idx,
                            "timestamp_sec": round(timestamp_sec, 3),
                            "activity_label": last_activity["label"],
                            "activity_conf": last_activity["confidence"],
                            "event_triggered": last_activity["event_triggered"],
                            "cue_source": last_activity["cue_source"],
                            "track_id": p.track_id,
                            "player_role": p.role_name,
                            "role_conf": round(p.confidence, 4),
                            "x1": round(p.bbox_xyxy[0], 1),
                            "y1": round(p.bbox_xyxy[1], 1),
                            "x2": round(p.bbox_xyxy[2], 1),
                            "y2": round(p.bbox_xyxy[3], 1),
                        }
                    )
            else:
                csv_rows.append(
                    {
                        "frame_idx": frame_idx,
                        "timestamp_sec": round(timestamp_sec, 3),
                        "activity_label": last_activity["label"],
                        "activity_conf": last_activity["confidence"],
                        "event_triggered": last_activity["event_triggered"],
                        "cue_source": last_activity["cue_source"],
                        "track_id": -1,
                        "player_role": "",
                        "role_conf": "",
                        "x1": "",
                        "y1": "",
                        "x2": "",
                        "y2": "",
                    }
                )

            frame_idx += 1

        cap.release()
        writer.release()

        # Transcode to H.264 for universal playback
        crf = int(self.cfg.get("visualization", {}).get("output_crf", 23))
        transcode_to_h264(raw_temp_mp4, output_video, crf=crf)
        if raw_temp_mp4.exists():
            raw_temp_mp4.unlink()

        # Summarize dominant video-level event
        non_normal = [fr for fr in frame_records if fr["activity"]["label"] != "Normal"]
        if non_normal:
            best_fr = max(non_normal, key=lambda fr: fr["activity"]["confidence"])
            dom_label = best_fr["activity"]["label"]
            dom_conf = best_fr["activity"]["confidence"]
            ev_times = [fr["timestamp_sec"] for fr in non_normal if fr["activity"]["label"] == dom_label]
            ev_interval = [min(ev_times), max(ev_times)]
        else:
            dom_label = "Normal"
            dom_conf = float(np.mean([fr["activity"]["confidence"] for fr in frame_records])) if frame_records else 0.0
            ev_interval = [0.0, 0.0]

        total_elapsed = max(time.perf_counter() - t_start, 1e-6)
        summary_payload = {
            "video_name": input_video.name,
            "fps": round(fps, 3),
            "resolution": [width, height],
            "total_frames_processed": frame_idx,
            "processing_fps": round(frame_idx / total_elapsed, 2),
            "stage_ms_per_frame": {
                k: round((v / max(frame_idx, 1)) * 1000.0, 2) for k, v in timings.items()
            },
            "video_summary": {
                "predicted_outcome": dom_label,
                "peak_confidence": round(dom_conf, 4),
                "event_interval_sec": ev_interval,
            },
            "frames": frame_records,
        }

        if output_json is not None:
            out_j = Path(output_json)
            out_j.parent.mkdir(parents=True, exist_ok=True)
            with open(out_j, "w", encoding="utf-8") as f:
                json.dump(summary_payload, f, indent=2)

        if output_csv is not None and csv_rows:
            out_c = Path(output_csv)
            out_c.parent.mkdir(parents=True, exist_ok=True)
            with open(out_c, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
                w.writeheader()
                w.writerows(csv_rows)

        return summary_payload
