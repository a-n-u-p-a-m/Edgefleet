"""Run the unified CricketAnalyticsPipeline on held-out test videos for every required scenario
(Wide, Leg Bye, Boundary Four, Boundary Six) ensuring each demo showcases BOTH multi-role
player detection/tracking (pitch view) AND activity/outcome classification.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Dict

import cv2
import imageio_ffmpeg
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.pipeline import CricketAnalyticsPipeline

FFMPEG_EXE = imageio_ffmpeg.get_ffmpeg_exe()
DEMO_CLIP_DIR = Path("data/processed/demo_inputs")


def extract_clean_clip(src: Path, dst: Path, start_sec: float, duration_sec: float) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        FFMPEG_EXE,
        "-y",
        "-ss",
        f"{start_sec:.2f}",
        "-i",
        str(src),
        "-t",
        f"{duration_sec:.2f}",
        "-vf",
        "scale='min(960,iw)':-2",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "22",
        "-c:a",
        "aac",
        "-b:a",
        "96k",
        str(dst),
    ]
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if res.returncode != 0:
        raise RuntimeError(f"Failed slicing {src}: {res.stderr.decode('utf-8', errors='ignore')[-300:]}")
    return dst


def make_qualitative_collage(video_outputs: Dict[str, Path], out_png: Path) -> None:
    items = [(name, p) for name, p in video_outputs.items() if p.exists()]
    if not items:
        return
    n = len(items)
    fig, axes = plt.subplots(n, 3, figsize=(16, 4.1 * n))
    if n == 1:
        axes = [axes]
    for r, (scenario, vp) in enumerate(items):
        cap = cv2.VideoCapture(str(vp))
        tot = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        for c, frac in enumerate((0.20, 0.55, 0.85)):
            ax = axes[r][c]
            cap.set(cv2.CAP_PROP_POS_FRAMES, min(max(0, int(tot * frac)), max(0, tot - 1)))
            ret, frame = cap.read()
            if ret and frame is not None:
                ax.imshow(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                ax.set_title(f"{scenario} — {int(frac * 100)}% progress", fontsize=10, fontweight="bold")
            ax.axis("off")
        cap.release()
    plt.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png, dpi=150)
    plt.close(fig)
    print(f"[SHOWCASE] Saved qualitative collage -> {out_png}")


def main() -> None:
    # All 4 source videos belong strictly to the held-out TEST split in data/splits/activity_splits.csv
    sachin_matches = list(Path("data/raw/sample_cricket_clips").rglob("*4404*.mp4"))
    sachin_path = sachin_matches[0]

    demo_sources: Dict[str, Path] = {
        "wide_demo": Path("data/raw/cricket_delivery_videos/Dataset/test/Wide Balls/w7.mp4"),
        "leg_bye_demo": extract_clean_clip(
            Path("data/raw/youtube_clips/leg_bye/LGkaEBKG7Sw.mp4"),
            DEMO_CLIP_DIR / "leg_bye_psl_full.mp4",
            start_sec=10.5,
            duration_sec=8.5,
        ),
        "boundary_four_demo": extract_clean_clip(
            sachin_path,
            DEMO_CLIP_DIR / "boundary_four_mcg.mp4",
            start_sec=6.5,
            duration_sec=8.5,
        ),
        "boundary_six_demo": extract_clean_clip(
            Path("data/raw/youtube_clips/boundary_modern/w1ls0Q9e22g.mp4"),
            DEMO_CLIP_DIR / "boundary_six_ind_eng.mp4",
            start_sec=2.0,
            duration_sec=8.5,
        ),
    }

    Path("reports").mkdir(exist_ok=True)
    Path("reports/demo_video_sources.json").write_text(
        json.dumps({k: str(v) for k, v in demo_sources.items()}, indent=2),
        encoding="utf-8",
    )

    pipe = CricketAnalyticsPipeline()
    summaries = {}
    out_videos = {}

    for name, src_path in demo_sources.items():
        print(f"\n[DEMO] Running pipeline on {name} <- {src_path}")
        out_mp4 = Path("outputs/videos") / f"{name}.mp4"
        out_json = Path("outputs/annotations") / f"{name}.json"
        out_csv = Path("outputs/annotations") / f"{name}.csv"

        summary = pipe.process_video(
            input_video=src_path,
            output_video=out_mp4,
            output_json=out_json,
            output_csv=out_csv,
        )
        summaries[name] = {
            "source_video": str(src_path),
            "output_video": str(out_mp4),
            "output_json": str(out_json),
            "output_csv": str(out_csv),
            "video_summary": summary["video_summary"],
            "processing_fps": summary["processing_fps"],
            "stage_ms_per_frame": summary["stage_ms_per_frame"],
            "total_frames_processed": summary["total_frames_processed"],
        }
        out_videos[name] = out_mp4
        print(f"  => Predicted: {summary['video_summary']} | {summary['processing_fps']} FPS")

    Path("reports/demo_summaries.json").write_text(json.dumps(summaries, indent=2), encoding="utf-8")
    make_qualitative_collage(out_videos, Path("reports/figures/qualitative_demo_frames.png"))
    print("\n[ALL DEMOS COMPLETE]")


if __name__ == "__main__":
    main()
