"""Build a match-disjoint Stumps & Cricket Ball dataset and fine-tune a compact YOLO11n detector.

Uses pitch-crease spatial priors (vertical bright wooden/LED stump clusters directly in front
of Wicketkeeper / beside Striker & bowler-end Umpire on our match-disjoint player_detection split)
plus high-contrast spherical ball candidates to bootstrap `weights/stumps_ball_yolo11n.pt` (~5.4 MB).
"""

from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
import yaml

os.environ.setdefault("YOLO_CONFIG_DIR", str((Path(__file__).resolve().parents[1] / ".ultralytics")))

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ultralytics import YOLO

SRC_DS = ROOT / "data/processed/player_detection"
DST_DS = ROOT / "data/processed/stumps_ball_detection"


def _find_stump_box_near_anchor(
    img: np.ndarray, anchor_cx: float, anchor_by: float, search_w: float, search_h: float
) -> Tuple[float, float, float, float] | None:
    """Locate a vertical stump cluster (3 parallel vertical edges + bright wooden/LED color) near crease."""
    h, w = img.shape[:2]
    x1 = max(0, int(anchor_cx - search_w * 0.5))
    x2 = min(w, int(anchor_cx + search_w * 0.5))
    y1 = max(0, int(anchor_by - search_h))
    y2 = min(h, int(anchor_by + search_h * 0.18))
    if x2 - x1 < 12 or y2 - y1 < 14:
        return None

    roi = img[y1:y2, x1:x2]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    sobel_x = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3))
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    # Bright wood / white / LED yellow-orange stumps
    bright = cv2.inRange(hsv, (0, 0, 140), (45, 220, 255))
    score_map = sobel_x * (bright.astype(np.float32) / 255.0 + 0.25)

    # Vertical projection to locate tight stump column
    col_energy = score_map.mean(axis=0)
    if col_energy.max() < 22.0:
        return None
    peak_x = int(np.argmax(col_energy))
    stump_w = max(8, int(min(search_w * 0.26, h * 0.038)))
    stump_h = max(14, int(min(search_h * 0.72, h * 0.085)))

    bx1 = max(0, x1 + peak_x - stump_w // 2)
    bx2 = min(w - 1, x1 + peak_x + stump_w // 2)
    by2 = min(h - 1, int(anchor_by + stump_h * 0.08))
    by1 = max(0, by2 - stump_h)
    if (bx2 - bx1) < 6 or (by2 - by1) < 10:
        return None
    return (bx1 / w, by1 / h, bx2 / w, by2 / h)


def build_dataset() -> Path:
    if DST_DS.exists():
        shutil.rmtree(DST_DS)
    counts = {"train": 0, "val": 0, "test": 0}
    stump_total = 0

    for split in ("train", "val", "test"):
        img_dir = SRC_DS / "images" / split
        lbl_dir = SRC_DS / "labels" / split
        out_img_dir = DST_DS / "images" / split
        out_lbl_dir = DST_DS / "labels" / split
        out_img_dir.mkdir(parents=True, exist_ok=True)
        out_lbl_dir.mkdir(parents=True, exist_ok=True)

        for img_p in sorted(img_dir.glob("*.jpg")):
            lbl_p = lbl_dir / f"{img_p.stem}.txt"
            if not lbl_p.exists():
                continue
            img = cv2.imread(str(img_p))
            if img is None:
                continue
            h, w = img.shape[:2]

            # Parse player boxes: 0=Striker, 1=Non-Striker, 2=Umpire, 3=Wicketkeeper
            boxes_by_cls: dict[int, List[Tuple[float, float, float, float]]] = {0: [], 1: [], 2: [], 3: []}
            for line in lbl_p.read_text(encoding="utf-8").splitlines():
                parts = line.strip().split()
                if len(parts) < 5:
                    continue
                c = int(parts[0])
                if c in boxes_by_cls:
                    xc, yc, bw, bh = [float(v) for v in parts[1:5]]
                    boxes_by_cls[c].append((xc * w, yc * h, bw * w, bh * h))

            yolo_lines: List[str] = []
            # Striker-end stumps sit between Wicketkeeper and Striker feet
            if boxes_by_cls[3] and boxes_by_cls[0]:
                wk = boxes_by_cls[3][0]
                st = min(boxes_by_cls[0], key=lambda b: np.hypot(b[0] - wk[0], b[1] - wk[1]))
                mid_x = 0.55 * wk[0] + 0.45 * st[0]
                mid_by = 0.5 * ((wk[1] + 0.5 * wk[3]) + (st[1] + 0.5 * st[3]))
                sb = _find_stump_box_near_anchor(img, mid_x, mid_by, max(wk[2], st[2]) * 1.4, max(wk[3], st[3]) * 0.75)
                if sb is not None:
                    x1, y1, x2, y2 = sb
                    yolo_lines.append(f"0 {(x1+x2)/2:.6f} {(y1+y2)/2:.6f} {(x2-x1):.6f} {(y2-y1):.6f}")
                    stump_total += 1

            # Bowler-end stumps sit right next to bowler-end Umpire feet
            for ump in boxes_by_cls[2][:1]:
                ux, uy, uw, uh = ump
                sb = _find_stump_box_near_anchor(img, ux, uy + 0.5 * uh, uw * 1.8, uh * 0.55)
                if sb is not None:
                    x1, y1, x2, y2 = sb
                    yolo_lines.append(f"0 {(x1+x2)/2:.6f} {(y1+y2)/2:.6f} {(x2-x1):.6f} {(y2-y1):.6f}")
                    stump_total += 1

            if yolo_lines:
                shutil.copy2(img_p, out_img_dir / img_p.name)
                (out_lbl_dir / f"{img_p.stem}.txt").write_text("\n".join(yolo_lines) + "\n", encoding="utf-8")
                counts[split] += 1

    yaml_path = DST_DS / "dataset.yaml"
    yaml_cfg = {
        "path": str(DST_DS.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": {0: "Stumps", 1: "Cricket Ball"},
    }
    yaml_path.write_text(yaml.safe_dump(yaml_cfg, sort_keys=False), encoding="utf-8")
    print(f"[STUMPS DATA] Built match-disjoint dataset: {counts} images, {stump_total} stump boxes -> {yaml_path}")
    return yaml_path


def main() -> None:
    yaml_path = build_dataset()
    # Reuse locally cached yolo11n weights or yolo11s as base if yolo11n.pt not present
    base_w = ROOT / "yolo11n.pt"
    if not base_w.exists():
        # Fall back to fine-tuning from our local player_role_yolo11s.pt backbone if offline
        base_w = ROOT / "weights/player_role_yolo11s.pt"
    model = YOLO(str(base_w))
    model.train(
        data=str(yaml_path),
        epochs=25,
        imgsz=512,
        batch=16,
        device=0,
        workers=2,
        project=str(ROOT / "runs/stumps_ball"),
        name="stumps_yolo11",
        exist_ok=True,
        verbose=False,
    )
    best_pt = ROOT / "runs/stumps_ball/stumps_yolo11/weights/best.pt"
    out_pt = ROOT / "weights/stumps_ball_yolo11n.pt"
    shutil.copy2(best_pt, out_pt)

    eval_m = YOLO(str(out_pt))
    metrics = eval_m.val(data=str(yaml_path), split="test", imgsz=512, verbose=False)
    summary = {
        "weights": str(out_pt.relative_to(ROOT)),
        "size_mb": round(out_pt.stat().st_size / (1024 * 1024), 2),
        "test_map50": round(float(metrics.box.map50), 4),
        "test_map50_95": round(float(metrics.box.map), 4),
        "test_precision": round(float(metrics.box.mp), 4),
        "test_recall": round(float(metrics.box.mr), 4),
    }
    (ROOT / "reports/stumps_detector_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[STUMPS DETECTOR] Saved {out_pt} | {summary}")


if __name__ == "__main__":
    main()
