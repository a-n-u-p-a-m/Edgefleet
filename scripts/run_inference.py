"""Single-command CLI for running the unified EdgeFleet.AI Cricket Analytics Pipeline."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.pipeline import CricketAnalyticsPipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run end-to-end cricket video analytics pipeline.")
    parser.add_argument("--video", required=True, help="Path to input cricket video (.mp4/.avi/.mkv)")
    parser.add_argument("--output-video", default=None, help="Output annotated MP4 path")
    parser.add_argument("--output-json", default=None, help="Output per-frame JSON annotation path")
    parser.add_argument("--output-csv", default=None, help="Output per-frame CSV annotation path")
    parser.add_argument("--pipeline-config", default="configs/pipeline.yaml", help="Pipeline YAML config")
    parser.add_argument("--activity-config", default="configs/activity_classifier.yaml", help="Activity YAML config")
    parser.add_argument("--max-frames", type=int, default=None, help="Optional cap on processed frames")
    parser.add_argument("--device", default=None, help="cuda or cpu (auto-detected if omitted)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    in_path = Path(args.video)
    stem = in_path.stem

    out_video = Path(args.output_video) if args.output_video else Path("outputs/videos") / f"{stem}_annotated.mp4"
    out_json = Path(args.output_json) if args.output_json else Path("outputs/annotations") / f"{stem}.json"
    out_csv = Path(args.output_csv) if args.output_csv else Path("outputs/annotations") / f"{stem}.csv"

    pipe = CricketAnalyticsPipeline(
        pipeline_cfg_path=args.pipeline_config,
        activity_cfg_path=args.activity_config,
        device=args.device,
    )
    summary = pipe.process_video(
        input_video=in_path,
        output_video=out_video,
        output_json=out_json,
        output_csv=out_csv,
        max_frames=args.max_frames,
    )
    print(f"[DONE] {in_path.name} -> {out_video}")
    print(f"  Predicted Outcome : {summary['video_summary']['predicted_outcome']} "
          f"(peak conf={summary['video_summary']['peak_confidence']:.3f})")
    print(f"  Processing Speed  : {summary['processing_fps']} FPS | Stage ms/f: {summary['stage_ms_per_frame']}")
    print(f"  Annotations Saved : {out_json} & {out_csv}")


if __name__ == "__main__":
    main()
