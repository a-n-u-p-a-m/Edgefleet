"""Unified End-to-End Cricket Analytics Pipeline (v2 — Multi-Model Ensemble + ReID + Audio + Ball Trail).

Combines:
  1. Fine-tuned YOLO11 player role detector + BoT-SORT tracker
  2. Spatial-Temporal Role Refiner with HSV Torso Appearance ReID linking & EMA smoothing
  3. Multi-Cue Activity Classifier:
       - Branch 1a: Fine-tuned R(2+1)D-18 (3D CNN video sequence classifier)
       - Branch 1b: Fine-tuned ConvNeXt-Tiny + BiGRU + Temporal Attention (ensemble partner)
       - Branch 2: Umpire Pose Gesture Classifier (YOLO11n-pose 61-dim keypoints + MLP)
       - Branch 3: Audio-Visual Spectral CNN (Log-Mel spectrogram when clip has audio)
     fused via confidence-gated late fusion + EMA + hysteresis
  4. Lightweight Ball Trajectory Trail Tracker
  5. Responsive Broadcast-Style HUD Renderer (H.264 MP4) & Per-Frame JSON/CSV Exporter
"""

from __future__ import annotations

import csv
import json
import os
import time
from collections import deque
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

# Prevent Ultralytics settings permission errors inside read-only user profiles
os.environ.setdefault("YOLO_CONFIG_DIR", str((Path(__file__).resolve().parents[1] / ".ultralytics")))

import cv2
import numpy as np
import torch
import yaml
from ultralytics import YOLO

from src.activity.audio_branch import CricketAudioCNN, extract_log_mel_from_video
from src.activity.umpire_pose import UmpirePoseMLP, extract_umpire_pose_features
from src.activity.video_model import (
    ACTIVITY_CLASSES,
    CricketVideoClassifier,
    DualBranchActivityFusion,
)
from src.detection.ball_pitch_tracker import BallTrailTracker
from src.tracking.spatial_role_refiner import (
    UMPIRE_ID,
    SpatialTemporalRoleRefiner,
    TrackedPlayer,
)
from src.visualization.renderer import CricketOverlayRenderer, transcode_to_h264

VIDEO_MEAN = np.array([0.43216, 0.394666, 0.37645], dtype=np.float32)
VIDEO_STD = np.array([0.22803, 0.22145, 0.216989], dtype=np.float32)


def preprocess_video_clip(frames_bgr: List[np.ndarray], frame_size: int = 160) -> torch.Tensor:
    processed = []
    for f in frames_bgr:
        rgb = cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (frame_size, frame_size), interpolation=cv2.INTER_LINEAR)
        arr = resized.astype(np.float32) / 255.0
        arr = (arr - VIDEO_MEAN) / VIDEO_STD
        processed.append(arr)
    clip = np.stack(processed, axis=0)
    clip = np.transpose(clip, (3, 0, 1, 2))
    return torch.from_numpy(clip).unsqueeze(0)


class CricketAnalyticsPipeline:
    """End-to-end cricket video analytics, tracking, ensemble activity classification & export."""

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

        # 1. Player Role Detector cache (supports dynamic hot-switching between YOLO11s, YOLO11m, or custom .pt)
        det_weights = Path(self.cfg["models"]["player_detector"])
        if not det_weights.exists():
            raise FileNotFoundError(f"Player detector weights not found: {det_weights}")
        self.player_detector_name = det_weights.name
        self.player_detector = YOLO(str(det_weights))
        self._detector_cache: Dict[str, YOLO] = {det_weights.name: self.player_detector}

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

        # 3a. Primary Video Activity Classifier (Branch 1a: R(2+1)D-18)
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
            self.video_classifier.load_state_dict({k: v.float() for k, v in v_ckpt["model_state_dict"].items()})
            self.video_classifier.eval()

        # 3b. Optional Ensemble Partner Video Classifier (Branch 1b: ConvNeXt-BiGRU)
        self.ensemble_classifier: Optional[CricketVideoClassifier] = None
        self.ensemble_frame_size = 160
        ens_path_str = self.cfg["models"].get("video_activity_ensemble")
        if ens_path_str and Path(ens_path_str).exists():
            e_ckpt = torch.load(ens_path_str, map_location=self.device, weights_only=False)
            self.ensemble_frame_size = int(e_ckpt.get("frame_size", 160))
            self.ensemble_classifier = CricketVideoClassifier(
                architecture=e_ckpt.get("architecture", "convnext_bigru"),
                num_classes=e_ckpt.get("num_classes", 4),
                pretrained=False,
                dropout=0.0,
            ).to(self.device)
            self.ensemble_classifier.load_state_dict({k: v.float() for k, v in e_ckpt["model_state_dict"].items()})
            self.ensemble_classifier.eval()

        # 3c. Optional Audio-Visual Classifier (Branch 3: Log-Mel CNN)
        self.audio_classifier: Optional[CricketAudioCNN] = None
        self.audio_t_len = 282
        aud_path_str = self.cfg["models"].get("audio_activity_classifier")
        if aud_path_str and Path(aud_path_str).exists():
            a_ckpt = torch.load(aud_path_str, map_location=self.device, weights_only=False)
            self.audio_t_len = int(a_ckpt.get("t_len", 282))
            self.audio_classifier = CricketAudioCNN(num_classes=a_ckpt.get("num_classes", 4), dropout=0.0).to(self.device)
            self.audio_classifier.load_state_dict(a_ckpt["model_state_dict"])
            self.audio_classifier.eval()

        # 4. Lazy ONNX Runtime Edge backend cache
        self._onnx_backend = None

        # 5. Renderer
        vis_cfg = self.cfg.get("visualization", {})
        self.renderer = CricketOverlayRenderer(
            role_colors=vis_cfg.get("role_colors"),
            event_colors=vis_cfg.get("event_colors"),
        )

    def get_onnx_backend(self):
        if self._onnx_backend is None:
            from src.inference.onnx_backend import OnnxEdgeBackend
            self._onnx_backend = OnnxEdgeBackend(auto_export=True)
        return self._onnx_backend

    def get_detector(self, detector_spec: Optional[str] = None, backend: str = "pytorch") -> Tuple[YOLO, str]:
        """Resolve and cache a YOLO player detector by filename inside weights/ or explicit path."""
        if backend == "onnx":
            ob = self.get_onnx_backend()
            if ob.yolo_onnx_path.exists():
                key = ob.yolo_onnx_path.name
                if key not in self._detector_cache:
                    self._detector_cache[key] = YOLO(str(ob.yolo_onnx_path), task="detect")
                return self._detector_cache[key], key
        if not detector_spec:
            return self.player_detector, self.player_detector_name
        spec_path = Path(detector_spec)
        if not spec_path.exists():
            candidate = Path("weights") / spec_path.name
            if candidate.exists():
                spec_path = candidate
            else:
                raise FileNotFoundError(f"Requested player detector not found: {detector_spec}")
        key = spec_path.name
        if key not in self._detector_cache:
            self._detector_cache[key] = YOLO(str(spec_path))
        return self._detector_cache[key], key

    def get_loaded_models_info(self) -> Dict[str, Any]:
        return {
            "device": str(self.device),
            "gpu_name": torch.cuda.get_device_name(0) if self.device.type == "cuda" else "CPU",
            "player_detector": self.player_detector_name,
            "cached_detectors": list(self._detector_cache.keys()),
            "video_primary": self.video_classifier.architecture if self.video_classifier else None,
            "video_ensemble": self.ensemble_classifier.architecture if self.ensemble_classifier else None,
            "umpire_pose_mlp": self.pose_classifier is not None,
            "audio_cnn": self.audio_classifier is not None,
        }

    @torch.inference_mode()
    def _infer_audio_clip(self, video_path: Path, backend: str = "pytorch") -> Optional[np.ndarray]:
        if self.audio_classifier is None and backend != "onnx":
            return None
        mel = extract_log_mel_from_video(video_path)
        if mel is None:
            return None
        if backend == "onnx":
            return self.get_onnx_backend().infer_audio(mel)
        if mel.shape[2] >= self.audio_t_len:
            mel = mel[:, :, : self.audio_t_len]
        else:
            mel = np.pad(mel, ((0, 0), (0, 0), (0, self.audio_t_len - mel.shape[2])), mode="constant")
        x = torch.from_numpy(mel).unsqueeze(0).to(self.device)
        probs = torch.softmax(self.audio_classifier(x), dim=-1).squeeze(0).cpu().numpy()
        return probs

    @torch.inference_mode()
    def _infer_umpire_pose(
        self, frame_bgr: np.ndarray, players: List[TrackedPlayer], backend: str = "pytorch"
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        if self.pose_classifier is None and backend != "onnx":
            return None, None
        conf_thresh = float(self.act_cfg["fusion"]["umpire_det_conf_threshold"])
        umpires = [p for p in players if p.role_id == UMPIRE_ID and p.confidence >= conf_thresh]
        if not umpires:
            return None, None

        best_ump = max(umpires, key=lambda p: p.confidence)
        h, w = frame_bgr.shape[:2]
        x1, y1, x2, y2 = best_ump.bbox_xyxy
        pad_x, pad_y = 0.25 * (x2 - x1), 0.20 * (y2 - y1)
        cx1, cy1 = max(0, int(x1 - pad_x)), max(0, int(y1 - pad_y))
        cx2, cy2 = min(w, int(x2 + pad_x)), min(h, int(y2 + pad_y))
        if cx2 - cx1 < 16 or cy2 - cy1 < 16:
            return None, None

        crop = frame_bgr[cy1:cy2, cx1:cx2]
        pose_res = self.pose_detector.predict(crop, verbose=False, conf=0.25, imgsz=256)
        if not pose_res or pose_res[0].keypoints is None or len(pose_res[0].keypoints.data) == 0:
            return None, None

        kps_local = pose_res[0].keypoints.data.cpu().numpy()[0]
        feats = extract_umpire_pose_features(kps_local)
        if backend == "onnx":
            probs = self.get_onnx_backend().infer_pose(feats)
        else:
            logits = self.pose_classifier(torch.from_numpy(feats).unsqueeze(0).to(self.device))
            probs = torch.softmax(logits, dim=-1).squeeze(0).cpu().numpy()

        kps_global = kps_local.copy()
        kps_global[:, 0] += cx1
        kps_global[:, 1] += cy1
        return probs, kps_global

    @torch.inference_mode()
    def _infer_video_window(
        self, frame_buffer: List[np.ndarray], activity_mode: str = "ensemble", backend: str = "pytorch"
    ) -> Tuple[Optional[np.ndarray], str]:
        if len(frame_buffer) == 0:
            return None, "none"
        n = len(frame_buffer)
        idxs = np.linspace(0, n - 1, self.video_num_frames).round().astype(int)
        sampled = [frame_buffer[i] for i in idxs]

        if backend == "onnx":
            tensor = preprocess_video_clip(sampled, frame_size=self.video_frame_size)
            p1 = self.get_onnx_backend().infer_video(tensor.numpy())
            return p1, "r2plus1d_onnx"

        if activity_mode == "convnext_bigru" and self.ensemble_classifier is not None:
            t2 = preprocess_video_clip(sampled, frame_size=self.ensemble_frame_size).to(self.device)
            with torch.amp.autocast("cuda", enabled=(self.device.type == "cuda")):
                p2 = torch.softmax(self.ensemble_classifier(t2).float(), dim=-1).squeeze(0).cpu().numpy()
            return p2, "convnext_bigru"

        if self.video_classifier is None:
            return None, "none"

        tensor = preprocess_video_clip(sampled, frame_size=self.video_frame_size).to(self.device)
        with torch.amp.autocast("cuda", enabled=(self.device.type == "cuda")):
            p1 = torch.softmax(self.video_classifier(tensor).float(), dim=-1).squeeze(0).cpu().numpy()

        if activity_mode == "ensemble" and self.ensemble_classifier is not None:
            t2 = tensor if self.ensemble_frame_size == self.video_frame_size else preprocess_video_clip(sampled, frame_size=self.ensemble_frame_size).to(self.device)
            with torch.amp.autocast("cuda", enabled=(self.device.type == "cuda")):
                p2 = torch.softmax(self.ensemble_classifier(t2).float(), dim=-1).squeeze(0).cpu().numpy()
            return 0.80 * p1 + 0.20 * p2, "ensemble"
        return p1, "r2plus1d_18"

    def process_video(
        self,
        input_video: str | Path,
        output_video: str | Path,
        output_json: Optional[str | Path] = None,
        output_csv: Optional[str | Path] = None,
        max_frames: Optional[int] = None,
        overrides: Optional[Dict[str, Any]] = None,
        progress_cb: Optional[Callable[[int, int], None]] = None,
        frame_cb: Optional[Callable[[np.ndarray], None]] = None,
    ) -> Dict[str, Any]:
        """Run full detection, tracking, multi-cue activity classification, visualization & export."""
        overrides = overrides or {}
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
        if max_frames is not None and total_frames > 0:
            total_frames = min(total_frames, max_frames)

        raw_temp_mp4 = output_video.with_name(f"{output_video.stem}_raw_tmp.mp4")
        writer = cv2.VideoWriter(str(raw_temp_mp4), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))

        trk_cfg = self.cfg["tracking"]
        enable_spatial = bool(overrides.get("enable_spatial_refiner", trk_cfg["enable_spatial_role_refiner"]))
        enable_reid = bool(overrides.get("enable_reid", trk_cfg.get("enable_reid", True)))
        enable_pose = bool(overrides.get("enable_pose", True))
        enable_audio = bool(overrides.get("enable_audio", True))
        enable_ball_trail = bool(overrides.get("enable_ball_trail", True))

        # Support explicit activity_model ("ensemble" | "r2plus1d_18" | "convnext_bigru") or legacy enable_ensemble flag
        if "activity_model" in overrides and overrides["activity_model"]:
            activity_mode = str(overrides["activity_model"])
        else:
            activity_mode = "ensemble" if bool(overrides.get("enable_ensemble", True)) else "r2plus1d_18"

        inference_backend = str(overrides.get("inference_backend", "pytorch")).lower()
        if inference_backend not in ("pytorch", "onnx"):
            inference_backend = "pytorch"
        active_detector, active_detector_name = self.get_detector(overrides.get("player_detector"), backend=inference_backend)

        refiner = SpatialTemporalRoleRefiner(
            ema_alpha=float(trk_cfg["ema_role_alpha"]),
            history_len=int(trk_cfg["track_history_len"]),
            enable_spatial=enable_spatial,
            enable_reid=enable_reid,
            wk_striker_boost=float(trk_cfg["wk_striker_boost"]),
            umpire_nonstriker_boost=float(trk_cfg["umpire_nonstriker_boost"]),
        )
        ball_tracker = BallTrailTracker(max_trail=12)

        fus_cfg = self.act_cfg["fusion"]
        pose_weight = float(overrides.get("pose_fusion_weight", fus_cfg["pose_fusion_weight"]))
        fusion = DualBranchActivityFusion(
            pose_fusion_weight=pose_weight,
            pose_signal_conf_threshold=float(fus_cfg["pose_signal_conf_threshold"]),
            ema_alpha=float(fus_cfg["ema_alpha"]),
            event_conf_threshold=float(fus_cfg["event_conf_threshold"]),
            min_persistence=int(fus_cfg["min_event_persistence_windows"]),
        )

        # Optional clip-level audio spectral cue (Branch 3)
        audio_probs = self._infer_audio_clip(input_video, backend=inference_backend) if enable_audio else None

        buf_len = max(self.video_num_frames, int(round(fps * 3.0)))
        frame_buffer: deque = deque(maxlen=buf_len)
        stride = max(1, int(fus_cfg["window_stride"]))

        det_cfg = self.cfg["detection"]
        det_conf = float(overrides.get("conf_threshold", det_cfg["conf_threshold"]))
        det_imgsz = int(overrides.get("det_imgsz", det_cfg["imgsz"]))
        tracker_name = str(overrides.get("tracker_type", trk_cfg["tracker_type"]))
        tracker_yaml = f"{tracker_name}.yaml"

        if hasattr(active_detector, "predictor") and active_detector.predictor is not None:
            active_detector.predictor.trackers = []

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

            # 1. Detect + Track Players + Appearance ReID + Spatial Role Refiner
            t0 = time.perf_counter()
            results = active_detector.track(
                frame_bgr,
                persist=True,
                tracker=tracker_yaml,
                conf=det_conf,
                iou=float(det_cfg["iou_threshold"]),
                imgsz=det_imgsz,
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
                    raw_dets.append({
                        "track_id": int(tid),
                        "class_id": int(cid),
                        "confidence": float(cf),
                        "bbox_xyxy": tuple(float(v) for v in box),
                    })
            players = refiner.update(raw_dets, frame_shape=(height, width), frame_bgr=frame_bgr)
            bp_state = ball_tracker.update(frame_bgr, players) if enable_ball_trail else None
            ball_trail = bp_state.ball_trail if bp_state is not None else []
            pitch_poly = bp_state.pitch_polygon if bp_state is not None else None
            stump_boxes = bp_state.stump_boxes if bp_state is not None else []
            ball_wide_flag = bp_state.ball_outside_wide_corridor if bp_state is not None else False
            ball_pitch_m = bp_state.ball_pitch_meters if bp_state is not None else None
            homography_ok = bp_state.homography_valid if bp_state is not None else False
            timings["detect_track"] += time.perf_counter() - t0

            # 2. Umpire Pose Branch
            t1 = time.perf_counter()
            pose_probs, umpire_kps = self._infer_umpire_pose(frame_bgr, players, backend=inference_backend) if enable_pose else (None, None)
            timings["pose"] += time.perf_counter() - t1

            # 3. Video Sequence Model / Ensemble (+ optional Audio cue) + Late Pose Fusion
            t2 = time.perf_counter()
            if frame_idx % stride == 0 and len(frame_buffer) >= min(8, self.video_num_frames):
                v_probs, used_tag = self._infer_video_window(list(frame_buffer), activity_mode=activity_mode, backend=inference_backend)
                if v_probs is not None and audio_probs is not None:
                    v_probs = 0.85 * v_probs + 0.15 * audio_probs
                last_video_probs = v_probs
                last_activity = fusion.update(last_video_probs, pose_probs)
                last_activity["cue_source"] = last_activity["cue_source"].replace("video", used_tag)
                if audio_probs is not None:
                    last_activity["cue_source"] += "+audio"
            elif last_video_probs is not None and pose_probs is not None:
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
                ball_trail=ball_trail,
                pitch_polygon=pitch_poly,
                ball_outside_wide=ball_wide_flag,
                stump_boxes=stump_boxes,
                ball_pitch_meters=ball_pitch_m,
            )
            writer.write(vis_frame)
            if frame_cb is not None and (frame_idx % 5 == 0 or frame_idx == total_frames - 1):
                frame_cb(vis_frame)
            timings["render"] += time.perf_counter() - t3

            # 5. Structured per-frame records
            players_json = [
                {
                    "track_id": p.track_id,
                    "role": p.role_name,
                    "confidence": round(p.confidence, 4),
                    "bbox_xyxy": [round(v, 1) for v in p.bbox_xyxy],
                    "spatial_adjusted": p.spatial_adjusted,
                    "reid_relinked": p.reid_relinked,
                }
                for p in players
            ]
            frame_records.append({
                "frame_idx": frame_idx,
                "timestamp_sec": round(timestamp_sec, 3),
                "activity": dict(last_activity),
                "players": players_json,
                "ball_pos": list(ball_trail[-1]) if ball_trail else None,
                "ball_pitch_meters": list(ball_pitch_m) if ball_pitch_m is not None else None,
                "ball_outside_wide": ball_wide_flag,
                "homography_valid": homography_ok,
            })

            if players:
                for p in players:
                    csv_rows.append({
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
                    })
            else:
                csv_rows.append({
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
                })

            frame_idx += 1
            if progress_cb is not None and (frame_idx % 5 == 0 or frame_idx == total_frames):
                progress_cb(frame_idx, max(total_frames, frame_idx))

        cap.release()
        writer.release()

        crf = int(self.cfg.get("visualization", {}).get("output_crf", 23))
        transcode_to_h264(raw_temp_mp4, output_video, crf=crf)
        if raw_temp_mp4.exists():
            raw_temp_mp4.unlink()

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
            "reid_relinks": refiner.reid_relink_count,
            "shot_cuts_detected": refiner.shot_cut_count,
            "models_used": {
                "player_detector": active_detector_name,
                "det_imgsz": det_imgsz,
                "tracker": tracker_name,
                "activity_model": activity_mode,
                "inference_backend": inference_backend,
                "pose_enabled": enable_pose and (self.pose_classifier is not None or inference_backend == "onnx"),
                "audio_enabled": audio_probs is not None,
                "spatial_refiner": enable_spatial,
                "reid_enabled": enable_reid,
                "ball_trail": enable_ball_trail,
            },
            "models_active": self.get_loaded_models_info(),
            "stage_ms_per_frame": {k: round((v / max(frame_idx, 1)) * 1000.0, 2) for k, v in timings.items()},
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
