"""Fine-tune YOLO11s for 5-class Cricket Player Role Detection.

Classes:
  0: Striker
  1: Non-Striker
  2: Umpire
  3: Wicketkeeper
  4: Other Person
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import yaml
from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train YOLO11 player role detector.")
    parser.add_argument("--config", default="configs/player_detection.yaml")
    parser.add_argument("--model", default=None, help="Override pretrained model path (e.g. weights/pretrained/yolo11m.pt)")
    parser.add_argument("--name", default="player_role_yolo11s", help="Run & weight name")
    parser.add_argument("--metrics-out", default="reports/detector_test_metrics.json")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch", type=int, default=None)
    parser.add_argument("--imgsz", type=int, default=None)
    parser.add_argument("--device", default="0")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    tcfg = cfg["training"]
    epochs = args.epochs or int(tcfg["epochs"])
    batch = args.batch or int(tcfg["batch"])
    imgsz = args.imgsz or int(tcfg["imgsz"])

    # Resolve absolute dataset path so Ultralytics never misresolves relative to its global datasets_dir
    resolved_yaml = Path("data/processed/player_detection/dataset_resolved.yaml")
    resolved_cfg = {
        "path": str(Path("data/processed/player_detection").resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": cfg["names"],
    }
    resolved_yaml.write_text(yaml.safe_dump(resolved_cfg, sort_keys=False), encoding="utf-8")

    model_path = args.model or tcfg["model"]
    model = YOLO(model_path)
    results = model.train(
        data=str(resolved_yaml),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        workers=min(2, int(tcfg.get("workers", 2))),
        device=args.device,
        optimizer=tcfg.get("optimizer", "AdamW"),
        lr0=float(tcfg.get("lr0", 1e-3)),
        lrf=float(tcfg.get("lrf", 0.01)),
        cos_lr=bool(tcfg.get("cos_lr", True)),
        amp=bool(tcfg.get("amp", True)),
        mosaic=float(tcfg.get("mosaic", 1.0)),
        close_mosaic=int(tcfg.get("close_mosaic", 10)),
        patience=int(tcfg.get("patience", 15)),
        seed=int(tcfg.get("seed", 42)),
        project="runs/detect",
        name=args.name,
        exist_ok=True,
        plots=True,
    )

    best_pt = Path(results.save_dir) / "weights" / "best.pt"
    out_pt = Path("weights") / f"{args.name}.pt"
    out_pt.parent.mkdir(parents=True, exist_ok=True)
    if best_pt.exists():
        shutil.copy2(best_pt, out_pt)
        print(f"[SAVED] Best detector weights -> {out_pt}")

    # Run evaluation on held-out test split
    best_model = YOLO(str(out_pt))
    test_metrics = best_model.val(data=str(resolved_yaml), split="test", imgsz=imgsz, device=args.device, plots=True)
    summary = {
        "model": Path(model_path).stem,
        "imgsz": imgsz,
        "map50": round(float(test_metrics.box.map50), 4),
        "map50_95": round(float(test_metrics.box.map), 4),
        "precision": round(float(test_metrics.box.mp), 4),
        "recall": round(float(test_metrics.box.mr), 4),
        "per_class_ap50": {
            cfg["names"][i]: round(float(ap), 4)
            for i, ap in enumerate(test_metrics.box.ap50)
        },
    }
    Path(args.metrics_out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.metrics_out, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print("[TEST METRICS]", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
