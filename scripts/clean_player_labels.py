"""Spatial consistency cleaner for Player Detection YOLO labels.

Audits every label file in data/processed/player_detection/labels/{train,val,test}:
  - A Wicketkeeper (class 3) MUST appear near at least one batter (Striker/Non-Striker)
    or in the central pitch corridor. Isolated crouching fielders in wide outfield shots
    with no nearby batter are cleanly reassigned to Other Person (class 4).
  - Deduplicates heavily overlapping duplicate boxes (IoU > 0.78).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import List, Tuple

import numpy as np

STRIKER, NON_STRIKER, UMPIRE, WK, OTHER = 0, 1, 2, 3, 4


def _iou_cxcywh(a: np.ndarray, b: np.ndarray) -> float:
    ax1, ay1, ax2, ay2 = a[0] - a[2] / 2, a[1] - a[3] / 2, a[0] + a[2] / 2, a[1] + a[3] / 2
    bx1, by1, bx2, by2 = b[0] - b[2] / 2, b[1] - b[3] / 2, b[0] + b[2] / 2, b[1] + b[3] / 2
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = a[2] * a[3] + b[2] * b[3] - inter + 1e-8
    return float(inter / union)


def clean_split(label_dir: Path) -> dict:
    wk_fixed = 0
    dups_removed = 0
    files_touched = 0

    for txt in sorted(label_dir.glob("*.txt")):
        lines = [ln.strip() for ln in txt.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if not lines:
            continue
        items: List[Tuple[int, np.ndarray]] = []
        for ln in lines:
            parts = ln.split()
            cid = int(parts[0])
            box = np.array([float(x) for x in parts[1:5]], dtype=np.float32)
            items.append((cid, box))

        # 1. Remove heavy duplicate boxes (keep key role over Other Person)
        kept: List[Tuple[int, np.ndarray]] = []
        for cid, box in sorted(items, key=lambda x: x[0]):
            if any(_iou_cxcywh(box, kb) > 0.78 for _, kb in kept):
                dups_removed += 1
                continue
            kept.append((cid, box))

        # 2. Validate Wicketkeeper proximity to batters (fixes crouching outfielders in wide shots)
        batters = [b for c, b in kept if c in (STRIKER, NON_STRIKER)]
        new_items: List[Tuple[int, np.ndarray]] = []
        changed = len(kept) != len(items)
        for cid, box in kept:
            if cid == WK:
                cx, cy, bw, bh = box
                is_tiny_wide = (bw * bh) < 0.0028
                near_batter = any(
                    float(np.hypot(cx - bb[0], cy - bb[1])) < 0.28 for bb in batters
                )
                if is_tiny_wide and not near_batter:
                    cid = OTHER
                    wk_fixed += 1
                    changed = True
                elif not batters and (cx < 0.20 or cx > 0.80):
                    cid = OTHER
                    wk_fixed += 1
                    changed = True
            new_items.append((cid, box))

        if changed:
            files_touched += 1
            out_lines = [f"{c} {b[0]:.6f} {b[1]:.6f} {b[2]:.6f} {b[3]:.6f}" for c, b in new_items]
            txt.write_text("\n".join(out_lines), encoding="utf-8")

    return {"files_touched": files_touched, "wk_outfield_reassigned": wk_fixed, "duplicates_removed": dups_removed}


def main() -> None:
    root = Path("data/processed/player_detection/labels")
    summary = {}
    for sp in ("train", "val", "test"):
        sp_dir = root / sp
        if sp_dir.exists():
            summary[sp] = clean_split(sp_dir)
    # Remove cached YOLO label files so Ultralytics rescans cleaned labels
    for cache_f in root.glob("*.cache"):
        cache_f.unlink()
    print("[LABEL CLEANING SUMMARY]", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
