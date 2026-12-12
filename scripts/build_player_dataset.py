"""Build a 5-class Cricket Player Detection & Role Classification YOLO dataset.

Methodology (Foundation-Model Assisted Pseudo-Labeling + Cricket Pitch Geometry + QA):
  1. Match-level split FIRST: strictly partitions source match videos into train / val / test
     so frames from the same match never cross split boundaries.
  2. Field-view frame filtering: samples frames from broadcast matches and filters out
     scorecards, graphics, and close-ups using HSV green-grass coverage + person count >= 2.
  3. High-recall proposal generation: pretrained YOLO11l (COCO person + baseball bat).
  4. Multi-cue role assignment:
       - Batched CLIP ViT-B/32 zero-shot classification on padded person crops
       - COCO bat proximity boost for Batter candidates
       - YOLO11n-pose crouching-knee geometry boost for Wicketkeeper candidates
       - Broadcast pitch-geometry disambiguation for Striker (nearest Wicketkeeper) vs
         Non-Striker (opposite pitch end / nearest bowler-end Umpire)
  5. Saves YOLO labels, split manifest (data/splits/player_detection_splits.json),
     and a 4x4 visual QA contact sheet (reports/figures/dataset_qa_player_roles.png).
"""

from __future__ import annotations

import json
import random
import shutil
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from tqdm import tqdm
from transformers import CLIPModel, CLIPProcessor
from ultralytics import YOLO

ROLE_NAMES = {0: "Striker", 1: "Non-Striker", 2: "Umpire", 3: "Wicketkeeper", 4: "Other Person"}
ROLE_BGR = {
    0: (94, 197, 34),    # Striker: Green
    1: (212, 182, 6),    # Non-Striker: Cyan
    2: (68, 68, 239),    # Umpire: Red
    3: (11, 158, 245),   # Wicketkeeper: Amber
    4: (139, 116, 100),  # Other Person: Slate
}

# Strict match-level partition (zero cross-match frame leakage)
MATCH_SPLITS: Dict[str, List[str]] = {
    "train": [
        "Dream11 IPL  CSK VS MI  Highlights 2020.mp4",
        "DC vs KXIP IPL 2nd match highlights HD 2020 ipl2020.mp4",
        "IPL MATCH  RCB vs SRH IPL Match Highlights 2020.mp4",
        "Mi vs Kxip Highlights  Ipl 2020 full match highlights.mp4",
        "Road Safety World Series  India Legends Vs Bangladesh Legends  Sixes + Boundaries of the match.mp4",
        "Rohit Sharma Hits 140 India v Pakistan - Match Highlights  ICC Cricket World Cup 2019.mp4",
        "India claim stunning series win end Australias Gabba streak  Vodafone Test Series 2020-21.mp4",
    ],
    "val": [
        "KKR vs RCB Virat AB guide RCB to easy win.mp4",
        "Simmons and Russell Upset Hosts. India vs West Indies  ICC Mens WT20 Semi-Final 2016 - Highlights.mp4",
    ],
    "test": [
        "Incredible Final Over of Englands Innings!  Stokes Forces Super Over  ICC Cricket World Cup 2019.mp4",
        "Sachins Classic Straight Drive  Bret Lee  4404  Tony Greig Commentary  MCG 2008.mp4",
        "Zaheer Khans 4 ball 4 sixes and Tony Greigs Commentary.mp4",
    ],
}

# Target frames per split from match videos + extra frames from cricket_delivery_videos
TARGET_FRAMES_PER_SPLIT = {"train": 1050, "val": 240, "test": 240}

CLIP_PROMPTS = [
    # 0: Batter (Striker / Non-Striker)
    "a cricket batsman wearing helmet and white leg pads holding a cricket bat",
    "a cricket batter standing at the crease with batting pads and gloves",
    # 1: Wicketkeeper
    "a cricket wicketkeeper crouching low behind the stumps wearing keeping gloves and pads",
    "a wicket keeper squatting behind cricket wickets ready to catch the ball",
    # 2: Umpire
    "a cricket umpire officiating a match wearing a wide sun hat and umpire uniform",
    "a cricket umpire standing upright behind the stumps signaling on the field",
    # 3: Other Person (Fielder / Bowler / Staff)
    "a cricket fielder or bowler running or standing on green outfield grass",
    "a cricket match spectator, coach, cameraman, or support staff member",
]
PROMPT_TO_COARSE = [0, 0, 1, 1, 2, 2, 3, 3]  # 0=batter, 1=wk, 2=umpire, 3=other


def grass_ratio(frame_bgr: np.ndarray) -> float:
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    # Green turf + brownish pitch strip
    green = cv2.inRange(hsv, (25, 35, 35), (90, 255, 255))
    pitch = cv2.inRange(hsv, (10, 20, 80), (30, 140, 230))
    return float(np.count_nonzero(cv2.bitwise_or(green, pitch))) / float(frame_bgr.shape[0] * frame_bgr.shape[1])


def box_iou_or_near(b1: np.ndarray, b2: np.ndarray, expand: float = 0.25) -> bool:
    w1, h1 = b1[2] - b1[0], b1[3] - b1[1]
    ex1, ey1 = b1[0] - expand * w1, b1[1] - expand * h1
    ex2, ey2 = b1[2] + expand * w1, b1[3] + expand * h1
    ix1, iy1 = max(ex1, b2[0]), max(ey1, b2[1])
    ix2, iy2 = min(ex2, b2[2]), min(ey2, b2[3])
    return ix2 > ix1 and iy2 > iy1


def find_video_path(filename: str) -> Path | None:
    for root in (Path("data/raw/sample_cricket_clips"), Path("data/raw/youtube_clips")):
        for p in root.rglob(filename):
            if p.is_file():
                return p
    return None


def sample_candidate_frames(video_path: Path, n_samples: int, seed: int = 42) -> List[Tuple[int, np.ndarray]]:
    cap = cv2.VideoCapture(str(video_path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total < 20:
        cap.release()
        return []
    # Sample evenly with small random jitter (skip first/last 3% intros/outros)
    start = int(total * 0.03)
    end = int(total * 0.97)
    rng = random.Random(seed)
    # Over-sample 2.2x so we can filter out replays/scorecards cleanly
    raw_idxs = np.linspace(start, end, min(int(n_samples * 2.2), max(1, (end - start) // 8))).astype(int)
    out = []
    for idx in raw_idxs:
        jitter_idx = min(end, max(start, int(idx) + rng.randint(-5, 5)))
        cap.set(cv2.CAP_PROP_POS_FRAMES, jitter_idx)
        ret, frame = cap.read()
        if not ret or frame is None:
            continue
        # Resize very large 1080p frames to 1280px wide max for speed & clean YOLO scaling
        h, w = frame.shape[:2]
        if w > 1280:
            scale = 1280.0 / w
            frame = cv2.resize(frame, (1280, int(h * scale)), interpolation=cv2.INTER_AREA)
        if grass_ratio(frame) < 0.25:
            continue
        out.append((jitter_idx, frame))
        if len(out) >= n_samples:
            break
    cap.release()
    return out


def sample_delivery_clip_frames(split: str, max_frames: int) -> List[Tuple[str, np.ndarray]]:
    """Also sample pitch-view frames from Kaggle cricket_delivery_videos (preserving base clip split)."""
    root = Path("data/raw/cricket_delivery_videos/Dataset")
    if not root.exists():
        return []
    vids = sorted([p for p in root.rglob("*.mp4") if "_mirr" not in p.name.lower()])
    rng = random.Random(42)
    rng.shuffle(vids)
    n = len(vids)
    if split == "train":
        chosen = vids[: int(0.70 * n)]
    elif split == "val":
        chosen = vids[int(0.70 * n) : int(0.85 * n)]
    else:
        chosen = vids[int(0.85 * n) :]

    frames = []
    for v in chosen:
        cap = cv2.VideoCapture(str(v))
        tot = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if tot < 10:
            cap.release()
            continue
        for frac in (0.35, 0.70):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(tot * frac))
            ret, f = cap.read()
            if ret and f is not None and grass_ratio(f) >= 0.20:
                frames.append((f"deliv_{v.stem}_{int(tot*frac)}", f))
        cap.release()
        if len(frames) >= max_frames:
            break
    return frames


@torch.inference_mode()
def classify_crops_clip(
    crops_rgb: List[Image.Image],
    clip_model: CLIPModel,
    clip_proc: CLIPProcessor,
    text_embeds: torch.Tensor,
    device: torch.device,
) -> np.ndarray:
    """Return (N, 4) coarse class probabilities: [batter, wk, umpire, other]."""
    if not crops_rgb:
        return np.zeros((0, 4), dtype=np.float32)

    all_probs = []
    bs = 32
    for i in range(0, len(crops_rgb), bs):
        batch_imgs = crops_rgb[i : i + bs]
        inputs = clip_proc(images=batch_imgs, return_tensors="pt").to(device)
        img_out = clip_model.get_image_features(**inputs)
        img_emb = img_out.pooler_output if hasattr(img_out, "pooler_output") else img_out
        img_emb = img_emb / img_emb.norm(dim=-1, keepdim=True)
        logits = (img_emb @ text_embeds.T) * clip_model.logit_scale.exp()
        p_prompts = torch.softmax(logits, dim=-1).cpu().numpy()  # (B, 8)
        # Aggregate paired prompts into 4 coarse classes
        coarse = np.zeros((len(batch_imgs), 4), dtype=np.float32)
        for pi, ci in enumerate(PROMPT_TO_COARSE):
            coarse[:, ci] += p_prompts[:, pi]
        all_probs.append(coarse)
    return np.vstack(all_probs)


def assign_five_roles(
    person_boxes: np.ndarray,
    bat_boxes: np.ndarray,
    coarse_probs: np.ndarray,
    frame_shape: Tuple[int, int],
    pose_detector: YOLO,
    frame_bgr: np.ndarray,
) -> List[Tuple[int, np.ndarray]]:
    """Combine CLIP probabilities + bat overlap + pose crouch + pitch geometry -> 5 target roles."""
    h, w = frame_shape
    diag = float(np.hypot(w, h)) + 1e-6
    n = len(person_boxes)
    if n == 0:
        return []

    scores = coarse_probs.copy()  # [0:batter, 1:wk, 2:umpire, 3:other]

    for i, box in enumerate(person_boxes):
        bw = max(box[2] - box[0], 1.0)
        bh = max(box[3] - box[1], 1.0)
        aspect = bh / bw
        area_frac = (bw * bh) / float(w * h)
        cx_norm = 0.5 * (box[0] + box[2]) / w
        cy_norm = 0.5 * (box[1] + box[3]) / h

        # Tiny distant people in the crowd/boundary -> Other Person
        if area_frac < 0.0012:
            scores[i, 3] += 0.45

        # Bat overlap -> strong Batter cue
        if len(bat_boxes) > 0 and any(box_iou_or_near(box, bb, expand=0.30) for bb in bat_boxes):
            scores[i, 0] += 0.35

        # Crouching aspect ratio in central pitch region -> Wicketkeeper boost
        if 0.20 < cx_norm < 0.80 and 0.15 < cy_norm < 0.85 and 0.85 <= aspect <= 1.85 and scores[i, 1] > 0.18:
            scores[i, 1] += 0.18

        # Check pose crouch for top Wicketkeeper candidates to confirm squat behind stumps
        if scores[i, 1] > 0.25 and bw >= 22 and bh >= 28:
            x1, y1 = max(0, int(box[0] - 0.1 * bw)), max(0, int(box[1] - 0.1 * bh))
            x2, y2 = min(w, int(box[2] + 0.1 * bw)), min(h, int(box[3] + 0.1 * bh))
            pr = pose_detector.predict(frame_bgr[y1:y2, x1:x2], verbose=False, conf=0.25, imgsz=192)
            if pr and pr[0].keypoints is not None and len(pr[0].keypoints.data) > 0:
                kp = pr[0].keypoints.data[0].cpu().numpy()
                # Hip-to-ankle vs shoulder-to-hip compression indicates crouch
                if kp[5, 2] > 0.3 and kp[11, 2] > 0.3 and kp[13, 2] > 0.3:
                    torso_dy = abs(kp[11, 1] - kp[5, 1]) + 1e-3
                    thigh_dy = abs(kp[13, 1] - kp[11, 1])
                    if thigh_dy / torso_dy < 0.65:
                        scores[i, 1] += 0.22

    # Assign initial coarse role with cardinality constraints (at most 1 WK, at most 2 Umpires, at most 2 Batters)
    final_roles = np.full(n, 4, dtype=int)  # default Other Person (4)

    # 1. Pick best Wicketkeeper (max 1)
    wk_idx = int(np.argmax(scores[:, 1]))
    wk_assigned = -1
    if scores[wk_idx, 1] >= 0.42 and scores[wk_idx, 1] >= scores[wk_idx, 3] * 0.85:
        final_roles[wk_idx] = 3  # Wicketkeeper
        wk_assigned = wk_idx

    # 2. Pick best Umpire(s) (max 2, usually 1 main + optional square leg)
    ump_candidates = [i for i in range(n) if final_roles[i] == 4 and scores[i, 2] >= 0.45]
    ump_candidates.sort(key=lambda i: scores[i, 2], reverse=True)
    ump_assigned = []
    for idx in ump_candidates[:2]:
        if scores[idx, 2] >= scores[idx, 0] * 0.90 and scores[idx, 2] >= scores[idx, 3] * 0.85:
            final_roles[idx] = 2  # Umpire
            ump_assigned.append(idx)

    # 3. Pick Batters (up to 2) and disambiguate Striker (0) vs Non-Striker (1)
    bat_candidates = [i for i in range(n) if final_roles[i] == 4 and scores[i, 0] >= 0.38]
    bat_candidates.sort(key=lambda i: scores[i, 0], reverse=True)
    bat_chosen = bat_candidates[:2]

    def foot_pt(b: np.ndarray) -> Tuple[float, float]:
        return (0.5 * (b[0] + b[2]), float(b[3]))

    if len(bat_chosen) == 2:
        i1, i2 = bat_chosen[0], bat_chosen[1]
        if wk_assigned >= 0:
            wpt = foot_pt(person_boxes[wk_assigned])
            d1 = np.hypot(foot_pt(person_boxes[i1])[0] - wpt[0], foot_pt(person_boxes[i1])[1] - wpt[1])
            d2 = np.hypot(foot_pt(person_boxes[i2])[0] - wpt[0], foot_pt(person_boxes[i2])[1] - wpt[1])
            if d1 <= d2:
                final_roles[i1], final_roles[i2] = 0, 1
            else:
                final_roles[i2], final_roles[i1] = 0, 1
        elif ump_assigned:
            upt = foot_pt(person_boxes[ump_assigned[0]])
            d1 = np.hypot(foot_pt(person_boxes[i1])[0] - upt[0], foot_pt(person_boxes[i1])[1] - upt[1])
            d2 = np.hypot(foot_pt(person_boxes[i2])[0] - upt[0], foot_pt(person_boxes[i2])[1] - upt[1])
            # Batter closer to bowler-end umpire is Non-Striker
            if d1 <= d2:
                final_roles[i1], final_roles[i2] = 1, 0
            else:
                final_roles[i2], final_roles[i1] = 1, 0
        else:
            # Fallback: higher batter score / larger near-pitch crop -> Striker, second -> Non-Striker
            final_roles[i1], final_roles[i2] = 0, 1
    elif len(bat_chosen) == 1:
        b0 = bat_chosen[0]
        if wk_assigned >= 0:
            wpt = foot_pt(person_boxes[wk_assigned])
            d_wk = np.hypot(foot_pt(person_boxes[b0])[0] - wpt[0], foot_pt(person_boxes[b0])[1] - wpt[1]) / diag
            if d_wk < 0.25:
                final_roles[b0] = 0  # Striker near WK
            elif ump_assigned:
                upt = foot_pt(person_boxes[ump_assigned[0]])
                d_u = np.hypot(foot_pt(person_boxes[b0])[0] - upt[0], foot_pt(person_boxes[b0])[1] - upt[1]) / diag
                final_roles[b0] = 1 if d_u < d_wk else 0
            else:
                final_roles[b0] = 0
        elif ump_assigned:
            upt = foot_pt(person_boxes[ump_assigned[0]])
            d_u = np.hypot(foot_pt(person_boxes[b0])[0] - upt[0], foot_pt(person_boxes[b0])[1] - upt[1]) / diag
            final_roles[b0] = 1 if d_u < 0.18 else 0
        else:
            final_roles[b0] = 0

    return [(int(final_roles[i]), person_boxes[i]) for i in range(n)]


def save_qa_contact_sheet(samples: List[Tuple[np.ndarray, List[Tuple[int, np.ndarray]], str]], out_path: Path) -> None:
    if not samples:
        return
    chosen = samples[:16]
    fig, axes = plt.subplots(4, 4, figsize=(20, 13))
    for ax, item in zip(axes.flat, chosen):
        img_bgr, anns, title = item
        vis = img_bgr.copy()
        for cls_id, box in anns:
            x1, y1, x2, y2 = [int(v) for v in box]
            col = ROLE_BGR[cls_id]
            cv2.rectangle(vis, (x1, y1), (x2, y2), col, 2)
            cv2.putText(vis, ROLE_NAMES[cls_id], (x1, max(14, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.48, col, 2)
        ax.imshow(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))
        ax.set_title(title[:32], fontsize=8)
        ax.axis("off")
    for ax in axes.flat[len(chosen) :]:
        ax.axis("off")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"[QA SHEET] Saved -> {out_path}")


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_root = Path("data/processed/player_detection")
    if out_root.exists():
        shutil.rmtree(out_root)
    for sp in ("train", "val", "test"):
        (out_root / "images" / sp).mkdir(parents=True, exist_ok=True)
        (out_root / "labels" / sp).mkdir(parents=True, exist_ok=True)

    print("[INIT] Loading teacher models (YOLO11l, YOLO11n-pose, CLIP ViT-B/32)...")
    det_model = YOLO("weights/pretrained/yolo11l.pt")
    pose_model = YOLO("weights/pretrained/yolo11n-pose.pt")
    clip_proc = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32", local_files_only=True)
    clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32", local_files_only=True).to(device)
    clip_model.eval()

    with torch.inference_mode():
        t_in = clip_proc(text=CLIP_PROMPTS, return_tensors="pt", padding=True).to(device)
        t_out = clip_model.get_text_features(**t_in)
        text_embeds = t_out.pooler_output if hasattr(t_out, "pooler_output") else t_out
        text_embeds = text_embeds / text_embeds.norm(dim=-1, keepdim=True)

    manifest = {"splits": {}, "class_counts": {}, "total_images": {}}
    qa_samples = []

    for split in ("train", "val", "test"):
        match_files = MATCH_SPLITS[split]
        target_total = TARGET_FRAMES_PER_SPLIT[split]
        # Reserve ~25% of target from cricket_delivery_videos (classic pitch angle)
        deliv_target = int(target_total * 0.25)
        match_target_each = max(25, (target_total - deliv_target) // max(len(match_files), 1))

        split_frames: List[Tuple[str, np.ndarray]] = []
        used_sources = []

        for mname in match_files:
            vp = find_video_path(mname)
            if vp is None:
                print(f"  [WARN] Missing match video: {mname}")
                continue
            used_sources.append(mname)
            sampled = sample_candidate_frames(vp, match_target_each, seed=42)
            short_tag = "".join(c for c in vp.stem[:18] if c.isalnum())
            for fidx, frame in sampled:
                split_frames.append((f"{short_tag}_f{fidx}", frame))

        deliv_frames = sample_delivery_clip_frames(split, deliv_target)
        split_frames.extend(deliv_frames)
        if deliv_frames:
            used_sources.append(f"cricket_delivery_videos ({split} partition, {len(deliv_frames)} frames)")

        cls_counter = Counter()
        saved_count = 0

        for stem, frame_bgr in tqdm(split_frames, desc=f"Labeling [{split}]"):
            h, w = frame_bgr.shape[:2]
            res = det_model.predict(frame_bgr, classes=[0, 34], conf=0.30, imgsz=640, verbose=False)
            if not res or res[0].boxes is None or len(res[0].boxes) == 0:
                continue
            boxes = res[0].boxes.xyxy.cpu().numpy()
            clss = res[0].boxes.cls.cpu().numpy().astype(int)
            p_boxes = boxes[clss == 0]
            b_boxes = boxes[clss == 34]

            # Filter tiny/border noise boxes and require >=2 visible people
            keep = []
            for b in p_boxes:
                bw, bh = b[2] - b[0], b[3] - b[1]
                if bw >= 14 and bh >= 22 and (bw * bh) / float(w * h) < 0.45:
                    keep.append(b)
            if len(keep) < 2:
                continue
            p_boxes = np.array(keep, dtype=np.float32)

            # Build padded PIL crops for CLIP
            crops = []
            for b in p_boxes:
                bw, bh = b[2] - b[0], b[3] - b[1]
                x1 = max(0, int(b[0] - 0.15 * bw))
                y1 = max(0, int(b[1] - 0.10 * bh))
                x2 = min(w, int(b[2] + 0.15 * bw))
                y2 = min(h, int(b[3] + 0.10 * bh))
                crop_rgb = cv2.cvtColor(frame_bgr[y1:y2, x1:x2], cv2.COLOR_BGR2RGB)
                crops.append(Image.fromarray(crop_rgb))

            coarse_probs = classify_crops_clip(crops, clip_model, clip_proc, text_embeds, device)
            anns = assign_five_roles(p_boxes, b_boxes, coarse_probs, (h, w), pose_model, frame_bgr)

            # Prioritize frames that contain at least one key role (Striker/Non-Striker/Umpire/WK)
            roles_present = {cid for cid, _ in anns}
            if roles_present == {4} and random.random() > 0.15:
                continue

            img_path = out_root / "images" / split / f"{stem}.jpg"
            lbl_path = out_root / "labels" / split / f"{stem}.txt"
            cv2.imwrite(str(img_path), frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 92])

            lines = []
            for cid, b in anns:
                cx = ((b[0] + b[2]) * 0.5) / w
                cy = ((b[1] + b[3]) * 0.5) / h
                bw_n = (b[2] - b[0]) / w
                bh_n = (b[3] - b[1]) / h
                lines.append(f"{cid} {cx:.6f} {cy:.6f} {bw_n:.6f} {bh_n:.6f}")
                cls_counter[ROLE_NAMES[cid]] += 1
            lbl_path.write_text("\n".join(lines), encoding="utf-8")
            saved_count += 1

            # Collect rich multi-role frames for visual QA sheet
            if split == "val" and len(qa_samples) < 16 and len(roles_present) >= 3:
                qa_samples.append((frame_bgr, anns, stem))

        manifest["splits"][split] = used_sources
        manifest["total_images"][split] = saved_count
        manifest["class_counts"][split] = dict(cls_counter)
        print(f"[{split.upper()}] Saved {saved_count} images | roles={dict(cls_counter)}")

    Path("data/splits").mkdir(parents=True, exist_ok=True)
    with open("data/splits/player_detection_splits.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    save_qa_contact_sheet(qa_samples, Path("reports/figures/dataset_qa_player_roles.png"))
    print("[DONE] Player detection dataset ready!")


if __name__ == "__main__":
    main()
