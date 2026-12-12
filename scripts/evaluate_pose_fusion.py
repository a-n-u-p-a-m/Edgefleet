"""End-to-End 3-Modality Fusion Benchmark (Video vs. Video+Audio vs. Video+Audio+UmpirePose).

Evaluates full streaming inference across real cricket clips featuring visible umpire signals
and match deliveries covering Wide, Leg Bye, and Boundary scenarios, quantifying the exact
contribution of Branch 2 (UmpirePoseMLP) when integrated into the full pipeline.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("YOLO_CONFIG_DIR", str((Path(__file__).resolve().parents[1] / ".ultralytics")))

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.pipeline import CricketAnalyticsPipeline

BENCH_CLIPS = [
    ("Wide", Path("data/raw/cricket_delivery_videos/Dataset/test/Wide Balls/w7.mp4")),
    ("Wide", Path("data/raw/youtube_clips/wide_modern/HS0K-7HqCXQ.mp4")),
    ("Wide", Path("data/raw/youtube_clips/wide_modern/LA0q0pihutU.mp4")),
    ("Leg Bye", Path("data/processed/demo_inputs/leg_bye_psl_full.mp4")),
    ("Leg Bye", Path("data/raw/youtube_clips/leg_bye/OOKNXBYfc2Q.mp4")),
    ("Leg Bye", Path("data/raw/youtube_clips/leg_bye/bXKDmlBPU0I.mp4")),
    ("Boundary", Path("data/processed/demo_inputs/boundary_four_mcg.mp4")),
    ("Boundary", Path("data/processed/demo_inputs/boundary_six_ind_eng.mp4")),
    ("Leg Bye", Path("data/raw/youtube_clips/leg_bye/hoxVjXgHIHw.mp4")),
]


def main() -> None:
    pipe = CricketAnalyticsPipeline()
    tmp_dir = Path("outputs/webapp_jobs/_pose_bench_tmp")
    tmp_dir.mkdir(parents=True, exist_ok=True)

    modes = [
        ("video_only", {"activity_model": "ensemble", "enable_audio": False, "enable_pose": False, "enable_ball_trail": False}),
        ("video_audio", {"activity_model": "ensemble", "enable_audio": True, "enable_pose": False, "enable_ball_trail": False}),
        ("video_audio_pose", {"activity_model": "ensemble", "enable_audio": True, "enable_pose": True, "enable_ball_trail": False}),
    ]

    valid_clips = [(lbl, p) for lbl, p in BENCH_CLIPS if p.exists()]
    report = {"num_clips": len(valid_clips), "modes": {}, "per_clip": []}

    for mode_name, ov in modes:
        correct = 0
        details = []
        for lbl, vp in valid_clips:
            res = pipe.process_video(
                input_video=vp,
                output_video=tmp_dir / f"{mode_name}_{vp.stem}.mp4",
                max_frames=260,
                overrides=ov,
            )
            pred = res["video_summary"]["predicted_outcome"]
            conf = res["video_summary"]["peak_confidence"]
            ok = pred == lbl
            if ok:
                correct += 1
            details.append({"clip": vp.name, "ground_truth": lbl, "predicted": pred, "confidence": conf, "correct": ok})
        acc = round(correct / max(len(valid_clips), 1), 4)
        report["modes"][mode_name] = {"correct": correct, "total": len(valid_clips), "accuracy": acc}
        if mode_name == "video_audio_pose":
            report["per_clip"] = details
        print(f"[3-MODALITY BENCH] {mode_name:18s}: {correct}/{len(valid_clips)} ({acc*100:.1f}%)")

    # Cleanup temp videos
    for f in tmp_dir.glob("*.mp4"):
        f.unlink(missing_ok=True)

    out_path = Path("reports/pose_fusion_benchmark.json")
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[SAVED] {out_path}")


if __name__ == "__main__":
    main()
