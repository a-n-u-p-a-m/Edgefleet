"""Live ONNX Runtime Edge Inference Backend for CricketAnalyticsPipeline.

Wraps exported ONNX graphs (`weights/edge/*.onnx`) via `onnxruntime.InferenceSession`
so users can switch between PyTorch (GPU/CPU) and ONNX Runtime (Edge CPU) live from
the FastAPI Web Studio, Compare Mode, or CLI (`--backend onnx`).
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[2]
EDGE_DIR = ROOT / "weights" / "edge"


def _softmax(logits: np.ndarray) -> np.ndarray:
    x = logits.astype(np.float32)
    x = x - np.max(x, axis=-1, keepdims=True)
    e = np.exp(x)
    return e / np.sum(e, axis=-1, keepdims=True)


class OnnxEdgeBackend:
    """Lazy-loading ONNX Runtime session manager for all 4 exported cricket models."""

    def __init__(self, auto_export: bool = True) -> None:
        self.edge_dir = EDGE_DIR
        self._pose_sess: Optional[ort.InferenceSession] = None
        self._audio_sess: Optional[ort.InferenceSession] = None
        self._video_sess: Optional[ort.InferenceSession] = None
        self._ready = False
        if auto_export:
            self.ensure_exported()
        self._load_sessions()

    @property
    def yolo_onnx_path(self) -> Path:
        return self.edge_dir / "player_role_yolo11s.onnx"

    def ensure_exported(self) -> None:
        required = [
            self.edge_dir / "umpire_pose_mlp.onnx",
            self.edge_dir / "activity_audio_cnn.onnx",
            self.edge_dir / "activity_video_r2plus1d.onnx",
            self.edge_dir / "player_role_yolo11s.onnx",
        ]
        if all(p.exists() for p in required):
            return
        script = ROOT / "scripts" / "export_edge.py"
        if script.exists():
            subprocess.run([sys.executable, str(script)], check=True)

    def _load_sessions(self) -> None:
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        providers = ["CPUExecutionProvider"]

        pose_p = self.edge_dir / "umpire_pose_mlp.onnx"
        if pose_p.exists():
            self._pose_sess = ort.InferenceSession(str(pose_p), sess_options=opts, providers=providers)

        aud_p = self.edge_dir / "activity_audio_cnn.onnx"
        if aud_p.exists():
            self._audio_sess = ort.InferenceSession(str(aud_p), sess_options=opts, providers=providers)

        vid_p = self.edge_dir / "activity_video_r2plus1d.onnx"
        if vid_p.exists():
            self._video_sess = ort.InferenceSession(str(vid_p), sess_options=opts, providers=providers)

        self._ready = self._video_sess is not None or self._pose_sess is not None

    @property
    def is_ready(self) -> bool:
        return self._ready

    def infer_pose(self, feats_61: np.ndarray) -> Optional[np.ndarray]:
        if self._pose_sess is None:
            return None
        inp_name = self._pose_sess.get_inputs()[0].name
        x = np.asarray(feats_61, dtype=np.float32).reshape(1, -1)
        logits = self._pose_sess.run(None, {inp_name: x})[0]
        return _softmax(logits)[0]

    def infer_audio(self, mel_1x64xt: np.ndarray) -> Optional[np.ndarray]:
        if self._audio_sess is None:
            return None
        inp = self._audio_sess.get_inputs()[0]
        target_t = int(inp.shape[3]) if isinstance(inp.shape[3], int) else 288
        mel = np.asarray(mel_1x64xt, dtype=np.float32)
        if mel.ndim == 3:
            mel = mel[None, ...]
        cur_t = mel.shape[3]
        if cur_t >= target_t:
            mel = mel[:, :, :, :target_t]
        else:
            mel = np.pad(mel, ((0, 0), (0, 0), (0, 0), (0, target_t - cur_t)), mode="constant")
        logits = self._audio_sess.run(None, {inp.name: mel})[0]
        return _softmax(logits)[0]

    def infer_video(self, clip_1x3xtxhxh: np.ndarray) -> Optional[np.ndarray]:
        if self._video_sess is None:
            return None
        inp_name = self._video_sess.get_inputs()[0].name
        x = np.asarray(clip_1x3xtxhxh, dtype=np.float32)
        logits = self._video_sess.run(None, {inp_name: x})[0]
        return _softmax(logits)[0]
