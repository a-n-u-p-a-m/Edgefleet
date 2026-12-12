"""Pre-download and cache pretrained base weights locally so training/inference runs offline."""

from pathlib import Path
import shutil
import torch
import torchvision.models.video as video_models
from transformers import CLIPModel, CLIPProcessor
from ultralytics import YOLO


def main() -> None:
    weights_dir = Path("weights/pretrained")
    weights_dir.mkdir(parents=True, exist_ok=True)

    for name in ("yolo11s.pt", "yolo11l.pt", "yolo11n-pose.pt"):
        print(f"[CACHE] Loading {name} ...")
        m = YOLO(name)
        src = Path(name)
        dst = weights_dir / name
        if src.exists() and not dst.exists():
            shutil.move(str(src), str(dst))
        if name == "yolo11n-pose.pt":
            shutil.copy2(dst if dst.exists() else src, Path("weights/yolo11n-pose.pt"))
        print(f"  [OK] {name}")

    print("[CACHE] Loading torchvision R(2+1)D-18 Kinetics-400 weights ...")
    _ = video_models.r2plus1d_18(weights=video_models.R2Plus1D_18_Weights.DEFAULT)
    print("  [OK] r2plus1d_18")

    print("[CACHE] Loading CLIP ViT-B/32 (openai/clip-vit-base-patch32) ...")
    _ = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    _ = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
    print("  [OK] clip-vit-base-patch32")


if __name__ == "__main__":
    main()
