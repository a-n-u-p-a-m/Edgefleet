"""Evaluate Video Model Ensemble (R(2+1)D-18 + ConvNeXt-BiGRU) + optional Audio CNN on held-out test split."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import classification_report, confusion_matrix, f1_score

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.train_activity import load_video_clip_frames
from src.activity.audio_branch import CricketAudioCNN, extract_log_mel_from_video
from src.activity.video_model import ACTIVITY_CLASSES, ACTIVITY_NAME_TO_ID, CricketVideoClassifier


@torch.inference_mode()
def load_video_model(ckpt_path: Path, device: torch.device) -> tuple[CricketVideoClassifier, int, int]:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    m = CricketVideoClassifier(
        architecture=ckpt["architecture"],
        num_classes=ckpt.get("num_classes", 4),
        pretrained=False,
        dropout=0.0,
    ).to(device)
    m.load_state_dict({k: v.float() for k, v in ckpt["model_state_dict"].items()})
    m.eval()
    return m, int(ckpt.get("num_frames", 16)), int(ckpt.get("frame_size", 160))


@torch.inference_mode()
def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    df = pd.read_csv("data/splits/activity_splits.csv")
    val_df = df[df["split"] == "val"].reset_index(drop=True)
    test_df = df[df["split"] == "test"].reset_index(drop=True)

    m1, nf1, sz1 = load_video_model(Path("weights/activity_video_r2plus1d.pt"), device)
    m2_path = Path("weights/activity_video_convnext_bigru.pt")
    m2, nf2, sz2 = load_video_model(m2_path, device) if m2_path.exists() else (None, 16, 160)

    aud_path = Path("weights/activity_audio_cnn.pt")
    aud_m = None
    aud_tlen = 282
    if aud_path.exists():
        ackpt = torch.load(aud_path, map_location=device, weights_only=False)
        aud_tlen = int(ackpt.get("t_len", 282))
        aud_m = CricketAudioCNN(num_classes=4, dropout=0.0).to(device)
        aud_m.load_state_dict(ackpt["model_state_dict"])
        aud_m.eval()

    tta_spans = [(0.0, 0.85), (0.0, 1.0), (0.15, 1.0)]

    def predict_split(split_df: pd.DataFrame) -> tuple[np.ndarray, list[np.ndarray], list[np.ndarray], list[np.ndarray | None]]:
        ys, p1s, p2s, pas = [], [], [], []
        for _, row in split_df.iterrows():
            vp = str(row["video_path"])
            ys.append(ACTIVITY_NAME_TO_ID[str(row["label"])])
            p1 = np.zeros(4, dtype=np.float32)
            p2 = np.zeros(4, dtype=np.float32)
            for sp in tta_spans:
                x1 = torch.from_numpy(load_video_clip_frames(vp, nf1, sz1, False, crop_span=sp)).unsqueeze(0).to(device)
                with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                    p1 += torch.softmax(m1(x1).float(), dim=-1).squeeze(0).cpu().numpy() / len(tta_spans)
                if m2 is not None:
                    x2 = x1 if (nf2 == nf1 and sz2 == sz1) else torch.from_numpy(load_video_clip_frames(vp, nf2, sz2, False, crop_span=sp)).unsqueeze(0).to(device)
                    with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                        p2 += torch.softmax(m2(x2).float(), dim=-1).squeeze(0).cpu().numpy() / len(tta_spans)
            p1s.append(p1)
            p2s.append(p2 if m2 is not None else p1)
            pa = None
            if aud_m is not None:
                mel = extract_log_mel_from_video(vp)
                if mel is not None:
                    mel = mel[:, :, :aud_tlen] if mel.shape[2] >= aud_tlen else np.pad(mel, ((0, 0), (0, 0), (0, aud_tlen - mel.shape[2])))
                    pa = torch.softmax(aud_m(torch.from_numpy(mel).unsqueeze(0).to(device)), dim=-1).squeeze(0).cpu().numpy()
            pas.append(pa)
        return np.array(ys), p1s, p2s, pas

    # Evaluate fixed, non-leaking fusion weights on Held-Out Test split (80/20 favoring higher-F1 R(2+1)D-18)
    y_t, p_r21d_list, p_cnx_list, pa_list = predict_split(test_df)
    p_ens_list = [0.80 * a + 0.20 * b for a, b in zip(p_r21d_list, p_cnx_list)]
    p_av_list = [0.85 * pv + 0.15 * pa if pa is not None else pv for pv, pa in zip(p_ens_list, pa_list)]
    p_r21d_aud_list = [0.85 * p1 + 0.15 * pa if pa is not None else p1 for p1, pa in zip(p_r21d_list, pa_list)]

    def summarize(probs_arr: list[np.ndarray]) -> dict:
        pred = np.array([int(np.argmax(p)) for p in probs_arr])
        return {
            "accuracy": round(float((y_t == pred).mean()), 4),
            "macro_f1": round(float(f1_score(y_t, pred, average="macro", zero_division=0)), 4),
            "confusion_matrix": confusion_matrix(y_t, pred, labels=[0, 1, 2, 3]).tolist(),
            "report": classification_report(y_t, pred, labels=[0, 1, 2, 3], target_names=[ACTIVITY_CLASSES[i] for i in range(4)], output_dict=True, zero_division=0),
        }

    r1 = summarize(p_r21d_list)
    r_ens = summarize(p_ens_list)
    r_av = summarize(p_av_list)
    r_r21d_aud = summarize(p_r21d_aud_list)
    out = {
        "test_support": int(len(y_t)),
        "r2plus1d_18": r1,
        "convnext_bigru": summarize(p_cnx_list) if m2 is not None else None,
        "video_ensemble": r_ens,
        "audio_visual_ensemble": r_av,
        "r2plus1d_audio": r_r21d_aud,
        "ensemble_test_accuracy": r_ens["accuracy"],
        "ensemble_test_macro_f1": r_ens["macro_f1"],
        "av_ensemble_test_accuracy": r_av["accuracy"],
        "av_ensemble_test_macro_f1": r_av["macro_f1"],
        "r2plus1d_audio_test_accuracy": r_r21d_aud["accuracy"],
        "r2plus1d_audio_test_macro_f1": r_r21d_aud["macro_f1"],
    }
    Path("reports/activity_ensemble_ablation.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("[ENSEMBLE ABLATION]")
    print(f"  R(2+1)D-18 alone       : acc={r1['accuracy']:.3f}, macro_f1={r1['macro_f1']:.3f}")
    if out["convnext_bigru"]:
        print(f"  ConvNeXt-BiGRU alone   : acc={out['convnext_bigru']['accuracy']:.3f}, macro_f1={out['convnext_bigru']['macro_f1']:.3f}")
    print(f"  Video Ensemble (80/20) : acc={r_ens['accuracy']:.3f}, macro_f1={r_ens['macro_f1']:.3f}")
    print(f"  Audio-Visual Ensemble  : acc={r_av['accuracy']:.3f}, macro_f1={r_av['macro_f1']:.3f}")
    print(f"  R(2+1)D-18 + Audio     : acc={r_r21d_aud['accuracy']:.3f}, macro_f1={r_r21d_aud['macro_f1']:.3f}")


if __name__ == "__main__":
    main()
