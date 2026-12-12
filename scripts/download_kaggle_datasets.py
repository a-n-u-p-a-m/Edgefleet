"""Download verified public Kaggle cricket datasets using kagglehub (no API key needed for public datasets)."""

import os
import shutil
from pathlib import Path
import kagglehub

DATASETS = {
    "cricket_semantic_seg": "sadhliroomy/cricket-semantic-segmentation",
    "cricket_delivery_videos": "shujaanazhar/cricket-videos-of-legal-wide-lbw-and-no-balls",
    "sample_cricket_clips": "souravkumarnag/sample-cricket-video-clips",
}

RAW_DIR = Path("data/raw")
RAW_DIR.mkdir(parents=True, exist_ok=True)


def main() -> None:
    for local_name, slug in DATASETS.items():
        target = RAW_DIR / local_name
        if target.exists() and any(target.iterdir()):
            print(f"[SKIP] {local_name} already present at {target}")
            continue
        print(f"[DOWNLOADING] {slug} ...")
        try:
            cached_path = Path(kagglehub.dataset_download(slug))
            print(f"  Cached at: {cached_path}")
            if target.exists():
                shutil.rmtree(target)
            shutil.copytree(cached_path, target)
            n_files = sum(1 for _ in target.rglob("*") if _.is_file())
            print(f"  [OK] Copied {n_files} files -> {target}")
        except Exception as e:
            print(f"  [ERROR] Failed {slug}: {e}")


if __name__ == "__main__":
    main()
