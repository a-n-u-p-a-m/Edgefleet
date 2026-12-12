"""Train Dual-Branch Cricket Activity / Delivery Outcome Classifier.

Trains:
  1. Branch 1 (Video Sequence Classifier): R(2+1)D-18 / Swin3D-T / ConvNeXt-BiGRU on
     video clips split strictly by source clip ID (data/splits/activity_splits.csv).
  2. Branch 2 (Umpire Pose Gesture MLP): Trained on extracted YOLO11n-pose 61-dim features
     from umpire signal images/frames (data/splits/umpire_pose_splits.csv).

Scoped for NVIDIA RTX 4050 (6GB VRAM) using FP16 AMP + gradient accumulation.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
import torch.nn.functional as F
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.activity.umpire_pose import POSE_FEATURE_DIM, UmpirePoseMLP
from src.activity.video_model import (
    ACTIVITY_CLASSES,
    ACTIVITY_NAME_TO_ID,
    CricketVideoClassifier,
)

VIDEO_MEAN = np.array([0.43216, 0.394666, 0.37645], dtype=np.float32)
VIDEO_STD = np.array([0.22803, 0.22145, 0.216989], dtype=np.float32)


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_video_clip_frames(
    video_path: str,
    num_frames: int = 16,
    frame_size: int = 160,
    is_train: bool = False,
    crop_span: Tuple[float, float] = (0.0, 1.0),
) -> np.ndarray:
    """Decode uniformly sampled T frames from a video clip with optional video-safe augmentation."""
    cap = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frames = []

    if total <= 0:
        while True:
            ret, f = cap.read()
            if not ret:
                break
            frames.append(f)
        cap.release()
        if not frames:
            return np.zeros((3, num_frames, frame_size, frame_size), dtype=np.float32)
        s0 = int(len(frames) * crop_span[0])
        s1 = max(s0 + 1, int(len(frames) * crop_span[1]))
        sub_frames = frames[s0:s1]
        idxs = np.linspace(0, len(sub_frames) - 1, num_frames).round().astype(int)
        sampled = [sub_frames[i] for i in idxs]
    else:
        if is_train and total > num_frames:
            span = int(total * random.uniform(0.75, 1.0))
            start = random.randint(0, max(0, total - span))
            end = min(total - 1, start + span - 1)
        else:
            start = int(total * crop_span[0])
            end = min(total - 1, max(start + 1, int(total * crop_span[1]) - 1))

        target_idxs = np.linspace(start, end, num_frames).round().astype(int)
        target_set = set(int(i) for i in target_idxs)
        max_idx = int(target_idxs[-1])
        decoded: Dict[int, np.ndarray] = {}
        fidx = 0
        while fidx <= max_idx:
            if not cap.grab():
                break
            if fidx in target_set:
                ret, f = cap.retrieve()
                if ret and f is not None:
                    decoded[fidx] = f
            fidx += 1
        cap.release()

        sampled = []
        last_good = None
        for idx in target_idxs:
            f = decoded.get(int(idx))
            if f is not None:
                last_good = f
                sampled.append(f)
            elif last_good is not None:
                sampled.append(last_good)
            else:
                sampled.append(np.zeros((frame_size, frame_size, 3), dtype=np.uint8))

    # Clip-consistent spatial augmentations
    do_hflip = is_train and random.random() < 0.5
    crop_scale = random.uniform(0.85, 1.0) if is_train else 1.0
    brightness = random.uniform(0.85, 1.15) if is_train else 1.0
    contrast = random.uniform(0.85, 1.15) if is_train else 1.0

    h0, w0 = sampled[0].shape[:2]
    ch, cw = max(16, int(h0 * crop_scale)), max(16, int(w0 * crop_scale))
    y0 = random.randint(0, max(0, h0 - ch)) if is_train else (h0 - ch) // 2
    x0 = random.randint(0, max(0, w0 - cw)) if is_train else (w0 - cw) // 2

    arrs = []
    for f in sampled:
        if f.shape[0] != h0 or f.shape[1] != w0:
            f = cv2.resize(f, (w0, h0))
        f = f[y0 : y0 + ch, x0 : x0 + cw]
        if do_hflip:
            f = cv2.flip(f, 1)
        rgb = cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
        rgb = cv2.resize(rgb, (frame_size, frame_size), interpolation=cv2.INTER_LINEAR)
        arr = rgb.astype(np.float32) / 255.0
        if is_train:
            arr = np.clip((arr - 0.5) * contrast + 0.5, 0.0, 1.0)
            arr = np.clip(arr * brightness, 0.0, 1.0)
        arr = (arr - VIDEO_MEAN) / VIDEO_STD
        arrs.append(arr)

    clip = np.stack(arrs, axis=0)  # (T, H, W, 3)
    return np.transpose(clip, (3, 0, 1, 2)).astype(np.float32)  # (3, T, H, W)


class CricketVideoDataset(Dataset):
    def __init__(self, df: pd.DataFrame, num_frames: int = 16, frame_size: int = 160, is_train: bool = False) -> None:
        self.df = df.reset_index(drop=True)
        self.num_frames = num_frames
        self.frame_size = frame_size
        self.is_train = is_train

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        row = self.df.iloc[idx]
        clip = load_video_clip_frames(
            str(row["video_path"]),
            num_frames=self.num_frames,
            frame_size=self.frame_size,
            is_train=self.is_train,
        )
        label = ACTIVITY_NAME_TO_ID[str(row["label"])]
        return torch.from_numpy(clip), label


class PoseFeatureDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray, is_train: bool = False) -> None:
        self.X = X.astype(np.float32)
        self.y = y.astype(np.int64)
        self.is_train = is_train

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        x = self.X[idx].copy()
        if self.is_train:
            # Small Gaussian keypoint jitter augmentation
            x[:51] += np.random.normal(0.0, 0.025, size=51).astype(np.float32)
        return torch.from_numpy(x), int(self.y[idx])


class FocalCrossEntropyLoss(nn.Module):
    """Class-weighted Focal Loss with label smoothing to boost minority Leg Bye recall."""

    def __init__(self, weight: torch.Tensor, gamma: float = 1.5, label_smoothing: float = 0.08) -> None:
        super().__init__()
        self.weight = weight
        self.gamma = gamma
        self.label_smoothing = label_smoothing

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce = F.cross_entropy(logits, targets, weight=self.weight, reduction="none", label_smoothing=self.label_smoothing)
        pt = torch.exp(-F.cross_entropy(logits, targets, reduction="none"))
        return (((1.0 - pt) ** self.gamma) * ce).mean()


@torch.inference_mode()
def evaluate_video_tta(model: nn.Module, df: pd.DataFrame, num_frames: int, frame_size: int, device: torch.device) -> Tuple[float, np.ndarray, np.ndarray]:
    """3-Crop Temporal Test-Time Augmentation (early [0..85%], full [0..100%], late [15..100%])."""
    model.eval()
    spans = [(0.0, 0.85), (0.0, 1.0), (0.15, 1.0)]
    y_true, y_pred = [], []
    for _, row in df.iterrows():
        y_true.append(ACTIVITY_NAME_TO_ID[str(row["label"])])
        probs_acc = np.zeros(4, dtype=np.float32)
        for sp in spans:
            clip = load_video_clip_frames(str(row["video_path"]), num_frames, frame_size, is_train=False, crop_span=sp)
            x = torch.from_numpy(clip).unsqueeze(0).to(device)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                probs_acc += torch.softmax(model(x).float(), dim=-1).squeeze(0).cpu().numpy()
        y_pred.append(int(np.argmax(probs_acc)))
    y_t, p_t = np.array(y_true), np.array(y_pred)
    return float(f1_score(y_t, p_t, average="macro", zero_division=0)), y_t, p_t


@torch.inference_mode()
def evaluate_model(model: nn.Module, loader: DataLoader, device: torch.device) -> Tuple[float, np.ndarray, np.ndarray]:
    model.eval()
    preds_all, labels_all = [], []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            logits = model(x)
        preds = torch.argmax(logits.float(), dim=1).cpu().numpy()
        preds_all.append(preds)
        labels_all.append(y.numpy())
    y_true = np.concatenate(labels_all)
    y_pred = np.concatenate(preds_all)
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    return macro_f1, y_true, y_pred


def train_video_branch(cfg: Dict, splits_csv: Path, arch_override: str | None = None, epochs_override: int | None = None) -> None:
    vcfg = cfg["video_branch"]
    arch = arch_override or vcfg["architecture"]
    num_frames = int(vcfg["num_frames"])
    frame_size = int(vcfg["frame_size"])
    batch_size = int(vcfg["batch_size"])
    grad_accum = int(vcfg["grad_accum_steps"])
    warmup_epochs = int(vcfg["warmup_epochs"])
    finetune_epochs = epochs_override or int(vcfg["finetune_epochs"])

    seed_everything(int(vcfg.get("seed", 42)))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    df = pd.read_csv(splits_csv)
    train_df = df[df["split"] == "train"]
    val_df = df[df["split"] == "val"]
    test_df = df[df["split"] == "test"]
    print(f"[VIDEO DATA] train={len(train_df)}, val={len(val_df)}, test={len(test_df)}")
    print(train_df["label"].value_counts().to_dict())

    train_ds = CricketVideoDataset(train_df, num_frames=num_frames, frame_size=frame_size, is_train=True)
    val_ds = CricketVideoDataset(val_df, num_frames=num_frames, frame_size=frame_size, is_train=False)
    test_ds = CricketVideoDataset(test_df, num_frames=num_frames, frame_size=frame_size, is_train=False)

    # Balanced WeightedRandomSampler + Focal Loss to lift minority Leg Bye recall
    counts = np.array([max(1, (train_df["label"] == ACTIVITY_CLASSES[i]).sum()) for i in range(4)], dtype=np.float32)
    sample_weights = [1.0 / counts[ACTIVITY_NAME_TO_ID[str(lbl)]] for lbl in train_df["label"]]
    sampler = WeightedRandomSampler(weights=sample_weights, num_samples=len(train_df), replacement=True)

    train_loader = DataLoader(train_ds, batch_size=batch_size, sampler=sampler, num_workers=2, pin_memory=True, persistent_workers=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True, persistent_workers=True)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True, persistent_workers=True)

    is_cnx = arch == "convnext_bigru"
    cls_weights = np.clip(counts.sum() / (4.0 * counts), 0.7, 2.2)
    criterion = FocalCrossEntropyLoss(
        weight=torch.tensor(cls_weights, device=device),
        gamma=1.5,
        label_smoothing=0.12 if is_cnx else float(vcfg.get("label_smoothing", 0.08)),
    )

    model = CricketVideoClassifier(architecture=arch, num_classes=4, pretrained=True, dropout=0.50 if is_cnx else 0.35).to(device)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    history: List[Dict] = []
    best_val_f1 = -1.0
    if arch == "r2plus1d_18":
        out_ckpt = Path("weights/activity_video_r2plus1d.pt")
        metrics_path = Path("reports/activity_video_metrics.json")
    else:
        out_ckpt = Path(f"weights/activity_video_{arch}.pt")
        metrics_path = Path(f"reports/activity_{arch}_metrics.json")
    out_ckpt.parent.mkdir(parents=True, exist_ok=True)

    total_epochs = warmup_epochs + finetune_epochs
    optimizer = None
    scheduler = None

    lr_head = 3e-4 if is_cnx else float(vcfg["lr_head"])
    lr_bb = 2e-5 if is_cnx else float(vcfg["lr_backbone"])
    wd = 5e-2 if is_cnx else float(vcfg["weight_decay"])

    for epoch in range(1, total_epochs + 1):
        if epoch == 1:
            model.set_backbone_trainable("head_only")
            optimizer = torch.optim.AdamW(
                [p for p in model.parameters() if p.requires_grad],
                lr=lr_head,
                weight_decay=wd,
            )
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, warmup_epochs))
            print(f"[STAGE 1] Head-only warmup for {warmup_epochs} epochs (lr={lr_head:.1e}, wd={wd:.1e})")
        elif epoch == warmup_epochs + 1:
            model.set_backbone_trainable("partial")
            optimizer = torch.optim.AdamW(
                [p for p in model.parameters() if p.requires_grad],
                lr=lr_bb,
                weight_decay=wd,
            )
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, finetune_epochs))
            print(f"[STAGE 2] Partial backbone fine-tuning for {finetune_epochs} epochs (lr={lr_bb:.1e}, wd={wd:.1e})")

        model.train()
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        for step, (x, y) in enumerate(train_loader, start=1):
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            use_mixup = is_cnx and len(y) > 1 and np.random.rand() < 0.45
            if use_mixup:
                lam = float(np.random.beta(0.4, 0.4))
                perm = torch.randperm(len(y), device=device)
                x = lam * x + (1.0 - lam) * x[perm]
                y_b = y[perm]
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                logits = model(x)
                if use_mixup:
                    loss = (lam * criterion(logits, y) + (1.0 - lam) * criterion(logits, y_b)) / grad_accum
                else:
                    loss = criterion(logits, y) / grad_accum
            scaler.scale(loss).backward()
            running_loss += loss.item() * grad_accum

            if step % grad_accum == 0 or step == len(train_loader):
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

        scheduler.step()
        avg_loss = running_loss / max(len(train_loader), 1)
        val_f1, y_v, p_v = evaluate_model(model, val_loader, device)
        val_acc = float((y_v == p_v).mean())
        history.append({"epoch": epoch, "train_loss": round(avg_loss, 4), "val_acc": round(val_acc, 4), "val_macro_f1": round(val_f1, 4)})
        print(f"Epoch {epoch:02d}/{total_epochs} | loss={avg_loss:.4f} | val_acc={val_acc:.3f} | val_macro_f1={val_f1:.3f}")

        if val_f1 >= best_val_f1:
            best_val_f1 = val_f1
            torch.save(
                {
                    "architecture": arch,
                    "num_classes": 4,
                    "num_frames": num_frames,
                    "frame_size": frame_size,
                    "classes": ACTIVITY_CLASSES,
                    "val_macro_f1": best_val_f1,
                    "model_state_dict": {k: v.half().cpu() for k, v in model.state_dict().items()},
                },
                out_ckpt,
            )

    # Reload best weights & evaluate with 3-Crop Temporal TTA on held-out test set
    ckpt = torch.load(out_ckpt, map_location=device, weights_only=False)
    model.load_state_dict({k: v.float() for k, v in ckpt["model_state_dict"].items()})
    test_f1, y_t, p_t = evaluate_video_tta(model, test_df, num_frames, frame_size, device)
    test_acc = float((y_t == p_t).mean())
    target_names = [ACTIVITY_CLASSES[i] for i in range(4)]
    report = classification_report(y_t, p_t, labels=[0, 1, 2, 3], target_names=target_names, output_dict=True, zero_division=0)
    cm = confusion_matrix(y_t, p_t, labels=[0, 1, 2, 3]).tolist()

    metrics_out = {
        "architecture": arch,
        "best_val_macro_f1": round(best_val_f1, 4),
        "test_accuracy": round(test_acc, 4),
        "test_macro_f1": round(test_f1, 4),
        "classification_report": report,
        "confusion_matrix": cm,
        "history": history,
    }
    Path("reports").mkdir(exist_ok=True)
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics_out, f, indent=2)
    print(f"[VIDEO TEST ({arch})] acc={test_acc:.3f}, macro_f1={test_f1:.3f} | weights -> {out_ckpt}")


def train_pose_branch(cfg: Dict, pose_npz: Path) -> None:
    pcfg = cfg["pose_branch"]
    seed_everything(int(pcfg.get("seed", 42)))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data = np.load(pose_npz)
    X_tr, y_tr = data["X_train"], data["y_train"]
    X_va, y_va = data["X_val"], data["y_val"]
    X_te, y_te = data["X_test"], data["y_test"]
    print(f"[POSE DATA] train={len(y_tr)}, val={len(y_va)}, test={len(y_te)}")

    train_loader = DataLoader(PoseFeatureDataset(X_tr, y_tr, is_train=True), batch_size=int(pcfg["batch_size"]), shuffle=True)
    val_loader = DataLoader(PoseFeatureDataset(X_va, y_va, is_train=False), batch_size=64, shuffle=False)
    test_loader = DataLoader(PoseFeatureDataset(X_te, y_te, is_train=False), batch_size=64, shuffle=False)

    counts = np.bincount(y_tr, minlength=4).astype(np.float32)
    counts = np.maximum(counts, 1.0)
    cls_w = np.clip(counts.sum() / (4.0 * counts), 0.5, 4.0)
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(cls_w, device=device), label_smoothing=0.05)

    model = UmpirePoseMLP(
        input_dim=POSE_FEATURE_DIM,
        hidden_dim=int(pcfg["hidden_dim"]),
        num_classes=4,
        dropout=float(pcfg["dropout"]),
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(pcfg["lr"]), weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=int(pcfg["epochs"]))

    best_f1 = -1.0
    out_ckpt = Path("weights/umpire_pose_mlp.pt")
    out_ckpt.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, int(pcfg["epochs"]) + 1):
        model.train()
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
        scheduler.step()

        val_f1, y_v, p_v = evaluate_model(model, val_loader, device)
        if val_f1 >= best_f1:
            best_f1 = val_f1
            torch.save(
                {
                    "input_dim": POSE_FEATURE_DIM,
                    "hidden_dim": int(pcfg["hidden_dim"]),
                    "num_classes": 4,
                    "classes": ACTIVITY_CLASSES,
                    "val_macro_f1": best_f1,
                    "model_state_dict": model.state_dict(),
                },
                out_ckpt,
            )

    ckpt = torch.load(out_ckpt, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    test_f1, y_t, p_t = evaluate_model(model, test_loader, device)
    test_acc = float((y_t == p_t).mean())
    target_names = [ACTIVITY_CLASSES[i] for i in range(4)]
    metrics_out = {
        "best_val_macro_f1": round(best_f1, 4),
        "test_accuracy": round(test_acc, 4),
        "test_macro_f1": round(test_f1, 4),
        "classification_report": classification_report(y_t, p_t, labels=[0, 1, 2, 3], target_names=target_names, output_dict=True, zero_division=0),
        "confusion_matrix": confusion_matrix(y_t, p_t, labels=[0, 1, 2, 3]).tolist(),
    }
    Path("reports").mkdir(exist_ok=True)
    with open("reports/activity_pose_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics_out, f, indent=2)
    print(f"[POSE TEST] acc={test_acc:.3f}, macro_f1={test_f1:.3f} | weights -> {out_ckpt}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Dual-Branch Cricket Activity Classifier.")
    parser.add_argument("--config", default="configs/activity_classifier.yaml")
    parser.add_argument("--branch", choices=["video", "pose", "both"], default="both")
    parser.add_argument("--video-splits", default="data/splits/activity_splits.csv")
    parser.add_argument("--pose-features", default="data/processed/umpire_pose_features.npz")
    parser.add_argument("--arch", default=None, help="Override video arch: r2plus1d_18, swin3d_t, convnext_bigru")
    parser.add_argument("--epochs", type=int, default=None, help="Override finetune epochs")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    if args.branch in ("pose", "both") and Path(args.pose_features).exists():
        train_pose_branch(cfg, Path(args.pose_features))
    if args.branch in ("video", "both") and Path(args.video_splits).exists():
        train_video_branch(cfg, Path(args.video_splits), arch_override=args.arch, epochs_override=args.epochs)


if __name__ == "__main__":
    main()
