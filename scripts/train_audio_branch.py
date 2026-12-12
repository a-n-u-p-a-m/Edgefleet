"""Train Branch 3 (Audio-Visual Spectral CNN) on real audio tracks from our activity clips.

Preserves the exact canonical video-group Train/Val/Test split from data/splits/activity_splits.csv
so zero leakage occurs across splits. Automatically extracts audio directly from each clip
(or its parent source video segment when a pre-sliced clip was saved without audio).
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.activity.audio_branch import CricketAudioCNN, extract_log_mel_from_video
from src.activity.video_model import ACTIVITY_CLASSES, ACTIVITY_NAME_TO_ID


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class AudioSpecDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray, is_train: bool = False) -> None:
        self.X = X.astype(np.float32)
        self.y = y.astype(np.int64)
        self.is_train = is_train

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        mel = self.X[idx].copy()  # (1, 64, T)
        if self.is_train:
            # SpecAugment: random time shift + frequency/time masking
            shift = random.randint(-15, 15)
            mel = np.roll(mel, shift, axis=2)
            if random.random() < 0.5:
                f0 = random.randint(0, 52)
                mel[:, f0 : f0 + random.randint(2, 10), :] = 0.0
            if random.random() < 0.5:
                t0 = random.randint(0, max(1, mel.shape[2] - 25))
                mel[:, :, t0 : t0 + random.randint(4, 20)] = 0.0
        return torch.from_numpy(mel), int(self.y[idx])


def main() -> None:
    seed_everything(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    df = pd.read_csv("data/splits/activity_splits.csv")

    splits_data = {"train": ([], []), "val": ([], []), "test": ([], [])}
    skipped = 0

    print("[AUDIO] Extracting Log-Mel spectrograms from activity clips...")
    for _, row in df.iterrows():
        mel = extract_log_mel_from_video(row["video_path"])
        if mel is None:
            skipped += 1
            continue
        sp = str(row["split"])
        lbl = ACTIVITY_NAME_TO_ID[str(row["label"])]
        splits_data[sp][0].append(mel)
        splits_data[sp][1].append(lbl)

    print(f"[AUDIO] Extracted train={len(splits_data['train'][1])}, val={len(splits_data['val'][1])}, "
          f"test={len(splits_data['test'][1])} (skipped silent={skipped})")

    if len(splits_data["train"][1]) < 20 or len(splits_data["test"][1]) < 5:
        print("[AUDIO] Insufficient clips with audio tracks; skipping audio training.")
        return

    # Pad/trim time axis to common length T
    t_len = min(282, min(m.shape[2] for sp in splits_data for m in splits_data[sp][0]))

    def pack(sp: str) -> Tuple[np.ndarray, np.ndarray]:
        xs = np.stack([m[:, :, :t_len] for m in splits_data[sp][0]], axis=0)
        ys = np.array(splits_data[sp][1], dtype=np.int64)
        return xs, ys

    X_tr, y_tr = pack("train")
    X_va, y_va = pack("val")
    X_te, y_te = pack("test")

    tr_loader = DataLoader(AudioSpecDataset(X_tr, y_tr, is_train=True), batch_size=16, shuffle=True)
    va_loader = DataLoader(AudioSpecDataset(X_va, y_va, is_train=False), batch_size=32, shuffle=False)
    te_loader = DataLoader(AudioSpecDataset(X_te, y_te, is_train=False), batch_size=32, shuffle=False)

    counts = np.maximum(np.bincount(y_tr, minlength=4).astype(np.float32), 1.0)
    cls_w = np.clip(counts.sum() / (4.0 * counts), 0.5, 3.0)
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(cls_w, device=device), label_smoothing=0.08)

    model = CricketAudioCNN(num_classes=4, dropout=0.35).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=45)

    best_f1 = -1.0
    out_ckpt = Path("weights/activity_audio_cnn.pt")
    out_ckpt.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, 46):
        model.train()
        for x, y in tr_loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            loss = criterion(model(x), y)
            loss.backward()
            opt.step()
        sched.step()

        model.eval()
        vp, vt = [], []
        with torch.inference_mode():
            for x, y in va_loader:
                vp.append(model(x.to(device)).argmax(dim=1).cpu().numpy())
                vt.append(y.numpy())
        vf1 = float(f1_score(np.concatenate(vt), np.concatenate(vp), average="macro", zero_division=0))
        if vf1 >= best_f1:
            best_f1 = vf1
            torch.save(
                {"num_classes": 4, "t_len": t_len, "val_macro_f1": best_f1, "model_state_dict": model.state_dict()},
                out_ckpt,
            )

    ckpt = torch.load(out_ckpt, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    tp, tt = [], []
    with torch.inference_mode():
        for x, y in te_loader:
            tp.append(model(x.to(device)).argmax(dim=1).cpu().numpy())
            tt.append(y.numpy())
    y_t, p_t = np.concatenate(tt), np.concatenate(tp)
    test_acc = float((y_t == p_t).mean())
    test_f1 = float(f1_score(y_t, p_t, average="macro", zero_division=0))
    target_names = [ACTIVITY_CLASSES[i] for i in range(4)]

    metrics = {
        "best_val_macro_f1": round(best_f1, 4),
        "test_accuracy": round(test_acc, 4),
        "test_macro_f1": round(test_f1, 4),
        "test_support": int(len(y_t)),
        "classification_report": classification_report(y_t, p_t, labels=[0, 1, 2, 3], target_names=target_names, output_dict=True, zero_division=0),
        "confusion_matrix": confusion_matrix(y_t, p_t, labels=[0, 1, 2, 3]).tolist(),
    }
    Path("reports/activity_audio_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"[AUDIO TEST] acc={test_acc:.3f}, macro_f1={test_f1:.3f} (n={len(y_t)}) -> {out_ckpt}")


if __name__ == "__main__":
    main()
