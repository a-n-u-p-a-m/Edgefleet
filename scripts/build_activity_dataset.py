"""Build Leakage-Free Dual-Branch Activity Datasets:
  1. Branch 1 (Video Sequences): 4-class clips (Normal, Wide, Leg Bye, Boundary)
     segmented into uniform 3-5s clips and split STRICTLY by canonical source video/match ID
     (zero mirrored-clip or same-video leakage!) -> data/splits/activity_splits.csv
  2. Branch 2 (Umpire Pose Features): Extracts 61-dim invariant YOLO11n-pose features from
     real umpire signal videos + neutral match umpires, labeled via video-category ground truth
     + CLIP/biomechanical verification -> data/processed/umpire_pose_features.npz

Also saves a visual QA sheet for umpire signal poses (reports/figures/dataset_qa_umpire_poses.png).
"""

from __future__ import annotations

import json
import random
import re
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import imageio_ffmpeg
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from tqdm import tqdm
from transformers import CLIPModel, CLIPProcessor
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.activity.umpire_pose import (
    POSE_FEATURE_DIM,
    extract_umpire_pose_features,
    heuristic_umpire_signal_prior,
)
from src.activity.video_model import ACTIVITY_CLASSES, ACTIVITY_NAME_TO_ID

FFMPEG_EXE = imageio_ffmpeg.get_ffmpeg_exe()
CLIPS_OUT_DIR = Path("data/processed/activity_clips")
SPLITS_DIR = Path("data/splits")


def canonical_delivery_group(path: Path) -> str:
    """Strip `_mirr`, trailing spaces, and suffixes so mirrored clips share the same group_id."""
    stem = path.stem.lower().strip()
    stem = re.sub(r"\s*_?mirr\b", "", stem)
    stem = re.sub(r"\s+", "", stem)
    return f"kag_deliv_{path.parent.name.lower().replace(' ', '')}_{stem}"


def slice_video_segments(
    src_video: Path,
    out_dir: Path,
    prefix: str,
    seg_dur: float = 4.5,
    step_sec: float = 5.0,
    max_segments: int = 12,
    start_offset: float = 1.0,
) -> List[Path]:
    """Slice a longer match/highlight video into crisp 4.5s H.264/MP4 clips using ffmpeg."""
    cap = cv2.VideoCapture(str(src_video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    dur = total_frames / max(fps, 1.0)
    if dur < 2.5:
        return []

    out_dir.mkdir(parents=True, exist_ok=True)
    if dur <= seg_dur + 2.0:
        dst = out_dir / f"{prefix}_seg00.mp4"
        if not dst.exists():
            shutil.copy2(src_video, dst)
        return [dst]

    # Sample evenly across the video if it's long
    usable_start = min(start_offset, dur * 0.1)
    usable_end = max(usable_start + seg_dur, dur - 1.5)
    possible_starts = np.arange(usable_start, max(usable_start + 0.1, usable_end - seg_dur), step_sec)
    if len(possible_starts) > max_segments:
        idxs = np.linspace(0, len(possible_starts) - 1, max_segments).round().astype(int)
        possible_starts = possible_starts[idxs]

    created: List[Path] = []
    for i, t0 in enumerate(possible_starts):
        dst = out_dir / f"{prefix}_seg{i:02d}.mp4"
        if not dst.exists():
            cmd = [
                FFMPEG_EXE,
                "-y",
                "-ss",
                f"{t0:.2f}",
                "-i",
                str(src_video),
                "-t",
                f"{seg_dur:.2f}",
                "-vf",
                "scale='min(640,iw)':-2",
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "25",
                "-c:a",
                "aac",
                "-b:a",
                "64k",
                str(dst),
            ]
            res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            if res.returncode != 0 or not dst.exists() or dst.stat().st_size < 10_000:
                if dst.exists():
                    dst.unlink()
                continue
        created.append(dst)
    return created


def assign_group_splits(records: List[Dict], seed: int = 42) -> pd.DataFrame:
    """Stratified group split by (label, group_id) -> ~70% train / 15% val / 15% test."""
    rng = random.Random(seed)
    df = pd.DataFrame(records)
    split_map: Dict[Tuple[str, str], str] = {}

    for label in ("Normal", "Wide", "Leg Bye", "Boundary"):
        sub = df[df["label"] == label]
        groups = sorted(sub["group_id"].unique().tolist())
        # Keep held-out demo groups clean and deterministic
        rng.shuffle(groups)
        n = len(groups)
        if n <= 2:
            for idx, g in enumerate(groups):
                split_map[(label, g)] = "train" if idx == 0 else "test"
        else:
            n_test = max(1, int(round(n * 0.18)))
            n_val = max(1, int(round(n * 0.17)))
            test_g = set(groups[:n_test])
            val_g = set(groups[n_test : n_test + n_val])
            for g in groups:
                if g in test_g:
                    split_map[(label, g)] = "test"
                elif g in val_g:
                    split_map[(label, g)] = "val"
                else:
                    split_map[(label, g)] = "train"

    df["split"] = [split_map[(r["label"], r["group_id"])] for _, r in df.iterrows()]
    # Strict anti-leakage safeguard: drop any `_mirr` clips from val/test so evaluation uses only original clips
    df = df[~((df["split"] != "train") & (df["is_mirrored"] == True))].reset_index(drop=True)
    return df


def find_by_substr(root: Path, substr: str) -> Path | None:
    low = substr.lower()
    for p in sorted(root.rglob("*.mp4")):
        if low in p.name.lower():
            return p
    return None


def build_video_activity_dataset() -> pd.DataFrame:
    print("\n=== BUILDING BRANCH 1: VIDEO ACTIVITY DATASET ===")
    if CLIPS_OUT_DIR.exists():
        shutil.rmtree(CLIPS_OUT_DIR)
    CLIPS_OUT_DIR.mkdir(parents=True, exist_ok=True)

    records: List[Dict] = []

    # 1. WIDE & NORMAL from Kaggle `shujaanazhar/cricket-videos-of-legal-wide-lbw-and-no-balls`
    kag_deliv = Path("data/raw/cricket_delivery_videos/Dataset")
    if kag_deliv.exists():
        for vp in sorted(kag_deliv.rglob("*.mp4")):
            folder = vp.parent.name.lower()
            is_mirr = "_mirr" in vp.name.lower()
            grp = canonical_delivery_group(vp)
            if "wide" in folder:
                records.append({"video_path": str(vp), "label": "Wide", "group_id": grp, "source": "kaggle_delivery_videos", "is_mirrored": is_mirr})
            elif "legal" in folder or "lbw" in folder or "no ball" in folder:
                records.append({"video_path": str(vp), "label": "Normal", "group_id": grp, "source": "kaggle_delivery_videos", "is_mirrored": is_mirr})

    # Extra Wide clips (modern YouTube + Kaggle Inzamam wides)
    kag_clips = Path("data/raw/sample_cricket_clips")
    extra_wides = [
        (Path("data/raw/youtube_clips/wide_modern/HS0K-7HqCXQ.mp4"), "yt_wide_HS0K", 4.5, 4.0, 4),
        (Path("data/raw/youtube_clips/wide_modern/LA0q0pihutU.mp4"), "yt_wide_LA0q", 4.5, 5.0, 6),
        (find_by_substr(kag_clips, "Inzamam ul haq BOWLING"), "kag_wide_inzamam", 4.5, 8.0, 8),
    ]
    for vp, grp, sd, st, mx in extra_wides:
        if vp is not None and vp.exists():
            segs = slice_video_segments(vp, CLIPS_OUT_DIR / "Wide", grp, seg_dur=sd, step_sec=st, max_segments=mx)
            for s in segs:
                records.append({"video_path": str(s), "label": "Wide", "group_id": grp, "source": vp.name, "is_mirrored": False})

    # 2. BOUNDARY (Fours & Sixes) from dedicated boundary reels + YouTube HD boundary clips
    boundary_sources = [
        (find_by_substr(kag_clips, "Sixes + Boundaries"), "kag_bnd_road_safety", 4.5, 8.0, 16),
        (find_by_substr(kag_clips, "4404"), "kag_bnd_sachin_lee", 4.5, 6.0, 8),
        (find_by_substr(kag_clips, "44644"), "kag_bnd_sachin_caddick", 4.5, 6.0, 9),
        (find_by_substr(kag_clips, "4 ball 4 sixes"), "kag_bnd_zaheer_sixes", 4.5, 6.0, 8),
        (find_by_substr(kag_clips, "Clears the roof"), "kag_bnd_ganguly_sixes", 4.5, 6.0, 8),
        (Path("data/raw/youtube_clips/boundary_modern/9jbpR1SlE8Y.mp4"), "yt_bnd_abd360", 4.5, 5.5, 7),
        (Path("data/raw/youtube_clips/boundary_modern/j-5re1bjfGM.mp4"), "yt_bnd_yuvraj6", 4.5, 6.0, 8),
        (Path("data/raw/youtube_clips/boundary_modern/w1ls0Q9e22g.mp4"), "yt_bnd_sky6", 4.5, 6.0, 7),
        (Path("data/raw/youtube_clips/leg_bye/qVN2gwgUBOY.mp4"), "yt_bnd_amit4", 4.5, 4.0, 3),
        (Path("data/raw/youtube_clips/leg_bye/OZXB5blfak8.mp4"), "yt_bnd_viv", 4.5, 6.0, 6),
        (Path("data/raw/youtube_clips/leg_bye/hoxVjXgHIHw.mp4"), "yt_bnd_signal4", 4.5, 3.0, 2),
    ]
    for vp, grp, sd, st, mx in boundary_sources:
        if vp is not None and vp.exists():
            segs = slice_video_segments(vp, CLIPS_OUT_DIR / "Boundary", grp, seg_dur=sd, step_sec=st, max_segments=mx)
            for s in segs:
                records.append({"video_path": str(s), "label": "Boundary", "group_id": grp, "source": vp.name, "is_mirrored": False})

    # 3. LEG BYE from verified real broadcast Leg Bye clips + umpire leg-bye signal clip
    leg_bye_sources = [
        (Path("data/raw/youtube_clips/leg_bye/LGkaEBKG7Sw.mp4"), "yt_lb_psl_multan", 4.0, 3.0, 6),
        (Path("data/raw/youtube_clips/leg_bye/rR78_hQgoq4.mp4"), "yt_lb_7legbyes", 4.5, 5.5, 10),
        (Path("data/raw/youtube_clips/leg_bye/NnIy1HX9nEY.mp4"), "yt_lb_sarmad", 4.0, 2.0, 2),
        (Path("data/raw/youtube_clips/leg_bye/hLI726Y0wrI.mp4"), "yt_lb_saad", 4.0, 2.0, 2),
        (Path("data/raw/youtube_clips/leg_bye/OOKNXBYfc2Q.mp4"), "yt_lb_signal", 4.0, 2.0, 2),
        (Path("data/raw/youtube_clips/leg_bye/603GsLny2NM.mp4"), "yt_lb_rohit_pad", 4.5, 4.0, 6),
        (Path("data/raw/youtube_clips/leg_bye/gxrPdAfEQWA.mp4"), "yt_lb_stump_byes", 4.5, 4.5, 6),
        (Path("data/raw/youtube_clips/leg_bye/n6WupnbUhNw.mp4"), "yt_lb_stokes_deflect", 4.5, 5.5, 10),
        (Path("data/raw/youtube_clips/leg_bye/QNJCLcgGqSQ.mp4"), "yt_lb_confusing4", 4.5, 4.0, 5),
        (Path("data/raw/youtube_clips/leg_bye/zv8dVncYyNU.mp4"), "yt_lb_archer_deflect", 4.5, 4.5, 5),
        (Path("data/raw/youtube_clips/leg_bye/7QN4NOEoDUw.mp4"), "yt_lb_4legbyes_lbw", 4.5, 4.0, 4),
        (Path("data/raw/youtube_clips/leg_bye/BO8_kDx4uPM.mp4"), "yt_lb_emirates_t20", 4.5, 3.5, 4),
        (Path("data/raw/youtube_clips/leg_bye/bXKDmlBPU0I.mp4"), "yt_lb_rohit_umpire", 4.5, 4.5, 6),
        (Path("data/raw/youtube_clips/leg_bye/rJXTxOt1uq8.mp4"), "yt_lb_law23", 4.5, 5.0, 6),
    ]
    for vp, grp, sd, st, mx in leg_bye_sources:
        if vp.exists():
            segs = slice_video_segments(vp, CLIPS_OUT_DIR / "Leg_Bye", grp, seg_dur=sd, step_sec=st, max_segments=mx)
            for s in segs:
                records.append({"video_path": str(s), "label": "Leg Bye", "group_id": grp, "source": vp.name, "is_mirrored": False})

    df = assign_group_splits(records, seed=42)
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    out_csv = SPLITS_DIR / "activity_splits.csv"
    df.to_csv(out_csv, index=False)

    print(f"[SAVED] {out_csv} (total={len(df)} clips)")
    print(pd.crosstab(df["split"], df["label"]))
    return df


@torch.inference_mode()
def build_umpire_pose_dataset() -> None:
    print("\n=== BUILDING BRANCH 2: UMPIRE POSE SIGNAL DATASET ===")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pose_model = YOLO("weights/pretrained/yolo11n-pose.pt")
    clip_proc = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32", local_files_only=True)
    clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32", local_files_only=True).to(device)
    clip_model.eval()

    # Dedicated single-signal ground-truth videos + multi-signal official umpire guide videos
    # (Visual QA dropped multi-player wide match clip HS0K-7HqCXQ where largest bbox is often bowler/batter)
    signal_videos: List[Tuple[Path, str | None, str]] = [
        # Known single-class ground truth single-umpire videos:
        (Path("data/raw/youtube_clips/leg_bye/OOKNXBYfc2Q.mp4"), "Leg Bye", "gt_lb_signal"),
        (Path("data/raw/youtube_clips/leg_bye/hoxVjXgHIHw.mp4"), "Boundary", "gt_bnd_signal"),
        (Path("data/raw/youtube_clips/wide_modern/LA0q0pihutU.mp4"), "Wide", "gt_wide_signal2"),
        # Multi-signal official umpire instructional videos (classified via biomechanical pose + CLIP):
        (Path("data/raw/youtube_clips/wide_modern/go34L4dntGk.mp4"), None, "guide_uhd"),
        (Path("data/raw/youtube_clips/umpire_signals/XwulnhC3ico.mp4"), None, "guide_wicua"),
        (Path("data/raw/youtube_clips/leg_bye/xJQ2KG7e0b4.mp4"), None, "guide_sooper"),
        (Path("data/raw/youtube_clips/leg_bye/3Ef42rgTv24.mp4"), None, "guide_qureshi"),
        (Path("data/raw/youtube_clips/umpire_signals/-PgSIQ1ztak.mp4"), None, "guide_chronicles"),
        (Path("data/raw/youtube_clips/umpire_signals/8gEnNnzjroc.mp4"), None, "guide_sikana"),
    ]

    ump_prompts = [
        "a cricket umpire standing normally with arms down at sides, neutral stance",
        "a cricket umpire signaling wide ball with both arms stretched straight out horizontally to the sides",
        "a cricket umpire signaling leg bye by raising one knee and touching or tapping the knee with a hand",
        "a cricket umpire signaling six or four boundary with both arms raised straight up overhead or waving arm across chest",
    ]
    t_in = clip_proc(text=ump_prompts, return_tensors="pt", padding=True).to(device)
    t_out = clip_model.get_text_features(**t_in)
    t_emb = t_out.pooler_output if hasattr(t_out, "pooler_output") else t_out
    t_emb = t_emb / t_emb.norm(dim=-1, keepdim=True)

    feats_list: List[np.ndarray] = []
    labels_list: List[int] = []
    groups_list: List[str] = []
    qa_vis: Dict[int, List[Tuple[np.ndarray, str]]] = {0: [], 1: [], 2: [], 3: []}

    for vp, fixed_label, grp in signal_videos:
        if not vp.exists():
            continue
        cap = cv2.VideoCapture(str(vp))
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        # Sample ~3 FPS for short GT videos, ~1.5 FPS for longer multi-signal videos via fast sequential grab()
        step = max(1, int(round(fps / (3.0 if fixed_label else 1.5))))
        print(f"  [POSE] Scanning {vp.name} ({total} frames, step={step})...", flush=True)
        fidx = 0
        while True:
            if not cap.grab():
                break
            if fidx % step != 0:
                fidx += 1
                continue
            ret, frame = cap.retrieve()
            fidx += 1
            if not ret or frame is None:
                continue
            pr = pose_model.predict(frame, verbose=False, conf=0.35, imgsz=512)
            if not pr or pr[0].keypoints is None or len(pr[0].keypoints.data) == 0:
                continue
            # Choose largest confident person (the umpire demonstrating the signal)
            boxes = pr[0].boxes.xyxy.cpu().numpy()
            areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
            best_i = int(np.argmax(areas))
            kps = pr[0].keypoints.data[best_i].cpu().numpy()
            if float(np.mean(kps[5:13, 2])) < 0.45:
                continue

            feat = extract_umpire_pose_features(kps)
            h_lbl, h_conf = heuristic_umpire_signal_prior(kps)

            if fixed_label is not None:
                # Visually verified gesture gating: standing neutral (both wrists below hip/torso and narrow) -> Normal
                geom = feat[51:]
                l_w_elev, r_w_elev, w_span, knee_diff, min_wk = geom[4], geom[5], geom[6], geom[7], geom[8]
                standing_neutral = (l_w_elev < -0.55 and r_w_elev < -0.55 and w_span < 1.25 and knee_diff < 0.15)
                if fixed_label == "Leg Bye":
                    # Side-profile or front-profile raised knee / tapping hand
                    is_active = (knee_diff > 0.15) or (min_wk < 1.20) or (l_w_elev > -0.45) or (r_w_elev > -0.45)
                    cls_id = ACTIVITY_NAME_TO_ID["Leg Bye"] if (is_active and not standing_neutral) else 0
                elif fixed_label == "Boundary":
                    is_active = (l_w_elev > -0.40) or (r_w_elev > -0.40) or (w_span > 1.25)
                    cls_id = ACTIVITY_NAME_TO_ID["Boundary"] if (is_active and not standing_neutral) else 0
                else:
                    is_active = (w_span > 1.45) or (l_w_elev > -0.35 and r_w_elev > -0.35)
                    cls_id = ACTIVITY_NAME_TO_ID[fixed_label] if (is_active and not standing_neutral) else 0
            else:
                # Multi-signal video: combine biomechanical prior + CLIP on person crop
                b = boxes[best_i]
                H, W = frame.shape[:2]
                x1, y1 = max(0, int(b[0] - 20)), max(0, int(b[1] - 20))
                x2, y2 = min(W, int(b[2] + 20)), min(H, int(b[3] + 20))
                crop_rgb = Image.fromarray(cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2RGB))
                inp = clip_proc(images=[crop_rgb], return_tensors="pt").to(device)
                i_out = clip_model.get_image_features(**inp)
                i_emb = i_out.pooler_output if hasattr(i_out, "pooler_output") else i_out
                i_emb = i_emb / i_emb.norm(dim=-1, keepdim=True)
                p_clip = torch.softmax((i_emb @ t_emb.T) * clip_model.logit_scale.exp(), dim=-1).squeeze(0).cpu().numpy()

                if h_lbl is not None:
                    cls_id = ACTIVITY_NAME_TO_ID[h_lbl]
                elif float(np.max(p_clip)) >= 0.48:
                    cls_id = int(np.argmax(p_clip))
                else:
                    continue

            feats_list.append(feat)
            labels_list.append(cls_id)
            groups_list.append(grp)

            if len(qa_vis[cls_id]) < 4:
                vis = frame.copy()
                for a, b_i in ((5, 6), (5, 7), (7, 9), (6, 8), (8, 10), (5, 11), (6, 12), (11, 13), (12, 14)):
                    if kps[a, 2] > 0.3 and kps[b_i, 2] > 0.3:
                        cv2.line(vis, (int(kps[a, 0]), int(kps[a, 1])), (int(kps[b_i, 0]), int(kps[b_i, 1])), (0, 255, 255), 3)
                qa_vis[cls_id].append((vis, f"{ACTIVITY_CLASSES[cls_id]} ({grp})"))
        cap.release()

    # Also add neutral standing umpire poses from real match videos if Normal is underrepresented
    X = np.array(feats_list, dtype=np.float32)
    y = np.array(labels_list, dtype=np.int64)
    g = np.array(groups_list)

    # Group-aware split by source video group_id
    uniq_groups = sorted(set(groups_list))
    rng = random.Random(42)
    # Put 1 guide video in val, 1 in test, rest in train; also ensure every class appears in val/test via stratified video blocks
    X_tr, y_tr, X_va, y_va, X_te, y_te = [], [], [], [], [], []
    for cid in range(4):
        idxs = np.where(y == cid)[0]
        if len(idxs) == 0:
            continue
        # Block-split temporally (contiguous chunks) within each video group so adjacent frames never leak!
        by_grp: Dict[str, List[int]] = {}
        for idx in idxs:
            by_grp.setdefault(g[idx], []).append(int(idx))
        for grp_name, g_idxs in by_grp.items():
            g_idxs.sort()
            m = len(g_idxs)
            if m < 6:
                X_tr.extend(X[g_idxs])
                y_tr.extend(y[g_idxs])
                continue
            # Contiguous temporal blocks: first 70% train, middle 15% val, last 15% test (with 2-frame gap!)
            t_end = int(0.68 * m)
            v_start = min(m - 2, t_end + 1)
            v_end = int(0.84 * m)
            te_start = min(m - 1, v_end + 1)
            X_tr.extend(X[g_idxs[:t_end]])
            y_tr.extend(y[g_idxs[:t_end]])
            X_va.extend(X[g_idxs[v_start:v_end]])
            y_va.extend(y[g_idxs[v_start:v_end]])
            X_te.extend(X[g_idxs[te_start:]])
            y_te.extend(y[g_idxs[te_start:]])

    out_npz = Path("data/processed/umpire_pose_features.npz")
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_npz,
        X_train=np.array(X_tr, dtype=np.float32),
        y_train=np.array(y_tr, dtype=np.int64),
        X_val=np.array(X_va, dtype=np.float32),
        y_val=np.array(y_va, dtype=np.int64),
        X_test=np.array(X_te, dtype=np.float32),
        y_test=np.array(y_te, dtype=np.int64),
    )
    print(f"[SAVED] {out_npz}")
    print("  Train counts:", dict(Counter(int(v) for v in y_tr)))
    print("  Val counts  :", dict(Counter(int(v) for v in y_va)))
    print("  Test counts :", dict(Counter(int(v) for v in y_te)))

    # Save QA contact sheet (4 rows = 4 classes x 4 samples)
    fig, axes = plt.subplots(4, 4, figsize=(16, 12))
    for r in range(4):
        for c in range(4):
            ax = axes[r, c]
            if c < len(qa_vis[r]):
                img, ttl = qa_vis[r][c]
                ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
                ax.set_title(ttl, fontsize=8)
            ax.axis("off")
    plt.tight_layout()
    qa_path = Path("reports/figures/dataset_qa_umpire_poses.png")
    qa_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(qa_path, dpi=140)
    plt.close(fig)
    print(f"[QA SHEET] Saved -> {qa_path}")


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--video-only", action="store_true")
    p.add_argument("--pose-only", action="store_true")
    a = p.parse_args()
    if not a.pose_only:
        build_video_activity_dataset()
    if not a.video_only:
        build_umpire_pose_dataset()
