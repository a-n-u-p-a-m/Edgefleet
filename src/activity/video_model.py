"""Spatio-Temporal Cricket Activity / Delivery Outcome Classifier (Branch 1) + Fusion.

Supports three GPU-efficient video architectures tailored for 6GB VRAM:
  1. `r2plus1d_18`: Torchvision Kinetics-400 pretrained R(2+1)D-18 (factorized 3D CNN).
  2. `swin3d_t`: Torchvision Kinetics-400 pretrained Video Swin Transformer Tiny.
  3. `convnext_bigru`: ConvNeXt-Tiny frame encoder + 2-layer BiGRU + Temporal Attention Pooling.

Also implements `DualBranchActivityFusion` to fuse Branch 1 (video sequence probabilities)
with Branch 2 (umpire pose signal probabilities) plus EMA & hysteresis smoothing.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import timm
import torch
import torch.nn as nn
import torchvision.models.video as video_models

ACTIVITY_CLASSES: Dict[int, str] = {
    0: "Normal",
    1: "Wide",
    2: "Leg Bye",
    3: "Boundary",
}
ACTIVITY_NAME_TO_ID: Dict[str, int] = {v: k for k, v in ACTIVITY_CLASSES.items()}


class TemporalAttentionPool(nn.Module):
    """Learns per-timestep importance weights over a sequence of frame embeddings."""

    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.attn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # x: (B, T, D)
        scores = self.attn(x).squeeze(-1)  # (B, T)
        weights = torch.softmax(scores, dim=1)  # (B, T)
        pooled = torch.sum(x * weights.unsqueeze(-1), dim=1)  # (B, D)
        return pooled, weights


class ConvNeXtBiGRU(nn.Module):
    """Frame encoder (ConvNeXt-Tiny) + BiGRU + Temporal Attention Pooling."""

    def __init__(self, num_classes: int = 4, pretrained: bool = True, dropout: float = 0.35) -> None:
        super().__init__()
        self.backbone = timm.create_model(
            "convnext_tiny.fb_in22k_ft_in1k",
            pretrained=pretrained,
            num_classes=0,
        )
        feat_dim = self.backbone.num_features
        self.temporal = nn.GRU(
            input_size=feat_dim,
            hidden_size=256,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=0.25,
        )
        self.pool = TemporalAttentionPool(512)
        self.head = nn.Sequential(
            nn.LayerNorm(512),
            nn.Dropout(dropout),
            nn.Linear(512, num_classes),
        )

    def freeze_backbone(self, freeze: bool = True) -> None:
        for p in self.backbone.parameters():
            p.requires_grad = not freeze
        if not freeze:
            # Unfreeze only the last stage + norm for 6GB VRAM stability
            for p in self.backbone.parameters():
                p.requires_grad = False
            for name, p in self.backbone.named_parameters():
                if any(k in name for k in ("stages.3", "head", "norm_pre")):
                    p.requires_grad = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, T, H, W)
        b, c, t, h, w = x.shape
        frames = x.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)
        feats = self.backbone(frames).reshape(b, t, -1)
        seq_out, _ = self.temporal(feats)
        pooled, _ = self.pool(seq_out)
        return self.head(pooled)


class CricketVideoClassifier(nn.Module):
    """Unified wrapper supporting r2plus1d_18, swin3d_t, and convnext_bigru."""

    def __init__(
        self,
        architecture: str = "r2plus1d_18",
        num_classes: int = 4,
        pretrained: bool = True,
        dropout: float = 0.35,
    ) -> None:
        super().__init__()
        self.architecture = architecture
        self.num_classes = num_classes

        if architecture == "r2plus1d_18":
            weights = video_models.R2Plus1D_18_Weights.DEFAULT if pretrained else None
            self.model = video_models.r2plus1d_18(weights=weights)
            in_features = self.model.fc.in_features
            self.model.fc = nn.Sequential(
                nn.Dropout(dropout),
                nn.Linear(in_features, num_classes),
            )
        elif architecture == "swin3d_t":
            weights = video_models.Swin3D_T_Weights.DEFAULT if pretrained else None
            self.model = video_models.swin3d_t(weights=weights)
            in_features = self.model.head.in_features
            self.model.head = nn.Sequential(
                nn.Dropout(dropout),
                nn.Linear(in_features, num_classes),
            )
        elif architecture == "convnext_bigru":
            self.model = ConvNeXtBiGRU(num_classes=num_classes, pretrained=pretrained, dropout=dropout)
        else:
            raise ValueError(f"Unsupported architecture: {architecture}")

    def set_backbone_trainable(self, stage: str = "head_only") -> None:
        """Control fine-tuning depth ('head_only', 'partial', 'full')."""
        if self.architecture == "convnext_bigru":
            self.model.freeze_backbone(freeze=(stage == "head_only"))
            return

        if stage == "full":
            for p in self.model.parameters():
                p.requires_grad = True
            return

        for p in self.model.parameters():
            p.requires_grad = False

        if self.architecture == "r2plus1d_18":
            for p in self.model.fc.parameters():
                p.requires_grad = True
            if stage == "partial":
                for p in self.model.layer3.parameters():
                    p.requires_grad = True
                for p in self.model.layer4.parameters():
                    p.requires_grad = True
        elif self.architecture == "swin3d_t":
            for p in self.model.head.parameters():
                p.requires_grad = True
            if stage == "partial":
                for name, p in self.model.named_parameters():
                    if any(k in name for k in ("features.6", "features.7", "norm")):
                        p.requires_grad = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


class DualBranchActivityFusion:
    """Fuses sliding-window video probabilities with umpire pose signal probabilities + EMA."""

    def __init__(
        self,
        num_classes: int = 4,
        pose_fusion_weight: float = 0.45,
        pose_signal_conf_threshold: float = 0.65,
        ema_alpha: float = 0.35,
        event_conf_threshold: float = 0.50,
        min_persistence: int = 2,
    ) -> None:
        self.num_classes = num_classes
        self.pose_fusion_weight = pose_fusion_weight
        self.pose_signal_conf_threshold = pose_signal_conf_threshold
        self.ema_alpha = ema_alpha
        self.event_conf_threshold = event_conf_threshold
        self.min_persistence = min_persistence

        self._ema_probs: Optional[np.ndarray] = None
        self._streak_label: int = 0
        self._streak_count: int = 0
        self._active_event: int = 0

    def reset(self) -> None:
        self._ema_probs = None
        self._streak_label = 0
        self._streak_count = 0
        self._active_event = 0

    def update(
        self,
        video_probs: Optional[np.ndarray],
        pose_probs: Optional[np.ndarray] = None,
    ) -> Dict:
        """Fuse current window probabilities and return smoothed event prediction dict."""
        if video_probs is None and pose_probs is None:
            fused = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
            cue_source = "none"
        elif video_probs is None:
            fused = np.asarray(pose_probs, dtype=np.float32)
            cue_source = "umpire_pose"
        else:
            v_probs = np.asarray(video_probs, dtype=np.float32)
            cue_source = "video"
            if pose_probs is not None:
                p_probs = np.asarray(pose_probs, dtype=np.float32)
                # Only fuse pose strongly when umpire shows a clear non-Normal gesture
                non_normal_conf = float(np.max(p_probs[1:]))
                if non_normal_conf >= self.pose_signal_conf_threshold:
                    alpha = self.pose_fusion_weight
                    fused = (1.0 - alpha) * v_probs + alpha * p_probs
                    cue_source = "video+umpire_pose"
                else:
                    # Mild regularization from pose when umpire is neutral
                    fused = 0.90 * v_probs + 0.10 * p_probs
            else:
                fused = v_probs

        fused = fused / (float(np.sum(fused)) + 1e-8)

        if self._ema_probs is None:
            self._ema_probs = fused.copy()
        else:
            self._ema_probs = self.ema_alpha * fused + (1.0 - self.ema_alpha) * self._ema_probs

        smoothed = self._ema_probs / (float(np.sum(self._ema_probs)) + 1e-8)
        top_id = int(np.argmax(smoothed))
        top_conf = float(smoothed[top_id])

        # Hysteresis / persistence filter to avoid single-window event jitter
        if top_id != 0 and top_conf >= self.event_conf_threshold:
            if top_id == self._streak_label:
                self._streak_count += 1
            else:
                self._streak_label = top_id
                self._streak_count = 1
            if self._streak_count >= self.min_persistence:
                self._active_event = top_id
        else:
            self._streak_label = 0
            self._streak_count = 0
            if top_id == 0 or top_conf < self.event_conf_threshold * 0.8:
                self._active_event = 0

        display_id = self._active_event if self._active_event != 0 else top_id
        if display_id != 0 and float(smoothed[display_id]) < self.event_conf_threshold * 0.75:
            display_id = 0

        return {
            "label_id": display_id,
            "label": ACTIVITY_CLASSES[display_id],
            "confidence": round(float(smoothed[display_id]), 4),
            "probabilities": {
                ACTIVITY_CLASSES[i]: round(float(smoothed[i]), 4) for i in range(self.num_classes)
            },
            "cue_source": cue_source,
            "event_triggered": display_id != 0 and float(smoothed[display_id]) >= self.event_conf_threshold,
        }
