"""Comprehensive Evaluation, Ablation Study & Report Figure Generator.

Generates publication-ready figures in reports/figures/:
  1. detector_per_class_ap.png         - Per-class AP@0.5 across all 5 player roles
  2. activity_confusion_matrices.png   - Side-by-side normalized confusion matrices (Video Branch & Pose Branch)
  3. activity_training_curves.png      - Training loss & validation Macro-F1 / Accuracy curves
  4. tracking_role_refiner_ablation.png - Role-flip stability ablation (Raw Detector vs Spatial-Temporal Refiner)
  5. pipeline_latency_breakdown.png    - Per-stage inference latency (ms/frame) on RTX 4050
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import yaml
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.activity.video_model import ACTIVITY_CLASSES
from src.tracking.spatial_role_refiner import ROLE_NAMES, SpatialTemporalRoleRefiner

FIG_DIR = Path("reports/figures")
FIG_DIR.mkdir(parents=True, exist_ok=True)
sns.set_theme(style="whitegrid", context="notebook")


def plot_detector_ap(det_metrics_path: Path) -> None:
    if not det_metrics_path.exists():
        return
    m = json.loads(det_metrics_path.read_text(encoding="utf-8"))
    per_cls = m.get("per_class_ap50", {})
    names = list(per_cls.keys())
    vals = [per_cls[k] * 100.0 for k in names]
    colors = ["#22C55E", "#06B6D4", "#EF4444", "#F59E0B", "#64748B"]

    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    bars = ax.bar(names, vals, color=colors[: len(names)], edgecolor="#0F172A", linewidth=0.8)
    ax.axhline(m["map50"] * 100.0, color="#0F172A", linestyle="--", linewidth=1.4, label=f"Overall mAP@0.5 = {m['map50']*100:.1f}%")
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 1.5, f"{v:.1f}%", ha="center", va="bottom", fontweight="bold", fontsize=10)
    ax.set_ylim(0, 105)
    ax.set_ylabel("AP@0.5 (%)")
    ax.set_title("YOLO11s Player Role Detection — Held-Out Test AP@0.5 by Role")
    ax.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "detector_per_class_ap.png", dpi=160)
    plt.close(fig)


def plot_activity_cms(video_m_path: Path, pose_m_path: Path) -> None:
    labels = [ACTIVITY_CLASSES[i] for i in range(4)]
    panels = []
    if video_m_path.exists():
        vm = json.loads(video_m_path.read_text(encoding="utf-8"))
        panels.append((f"Branch 1: Video ({vm['architecture']})\nTest Acc={vm['test_accuracy']*100:.1f}% | Macro-F1={vm['test_macro_f1']:.3f}", np.array(vm["confusion_matrix"], dtype=float)))
    if pose_m_path.exists():
        pm = json.loads(pose_m_path.read_text(encoding="utf-8"))
        panels.append((f"Branch 2: Umpire Pose MLP\nTest Acc={pm['test_accuracy']*100:.1f}% | Macro-F1={pm['test_macro_f1']:.3f}", np.array(pm["confusion_matrix"], dtype=float)))

    if not panels:
        return

    fig, axes = plt.subplots(1, len(panels), figsize=(6.2 * len(panels), 5.2))
    if len(panels) == 1:
        axes = [axes]
    for ax, (title, cm) in zip(axes, panels):
        row_sums = cm.sum(axis=1, keepdims=True)
        cm_norm = np.divide(cm, np.maximum(row_sums, 1.0))
        annot = np.array([[f"{int(cm[r,c])}\n({cm_norm[r,c]*100:.0f}%)" for c in range(4)] for r in range(4)])
        sns.heatmap(cm_norm, annot=annot, fmt="", cmap="Blues", vmin=0, vmax=1, xticklabels=labels, yticklabels=labels, ax=ax, cbar=False)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Ground Truth")
        ax.set_title(title, fontsize=11)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "activity_confusion_matrices.png", dpi=160)
    plt.close(fig)


def plot_training_curves(video_m_path: Path) -> None:
    if not video_m_path.exists():
        return
    vm = json.loads(video_m_path.read_text(encoding="utf-8"))
    hist = vm.get("history", [])
    if not hist:
        return
    epochs = [h["epoch"] for h in hist]
    losses = [h["train_loss"] for h in hist]
    val_f1 = [h["val_macro_f1"] for h in hist]
    val_acc = [h["val_acc"] for h in hist]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.3))
    ax1.plot(epochs, losses, marker="o", linewidth=2, color="#EF4444")
    ax1.set_title("Video Activity Classifier — Training Loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Cross-Entropy Loss")

    ax2.plot(epochs, val_acc, marker="o", linewidth=2, color="#3B82F6", label="Val Accuracy")
    ax2.plot(epochs, val_f1, marker="s", linewidth=2, color="#10B981", label="Val Macro-F1")
    ax2.set_ylim(0, 1.05)
    ax2.set_title("Video Activity Classifier — Validation Metrics")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Score")
    ax2.legend()
    plt.tight_layout()
    plt.savefig(FIG_DIR / "activity_training_curves.png", dpi=160)
    plt.close(fig)


def run_tracking_stability_ablation(demo_videos: List[Path], weights_path: Path) -> Dict:
    """Measure role-flip instability before vs after SpatialTemporalRoleRefiner on test clips."""
    if not weights_path.exists() or not demo_videos:
        return {}
    det = YOLO(str(weights_path))
    raw_flips_total, refined_flips_total = 0, 0
    total_transitions = 0
    spatial_adjustments = 0
    total_reid_relinks = 0
    total_shot_cuts = 0
    unique_tracks_total = 0
    track_lengths: List[int] = []

    for vp in demo_videos:
        if not vp.exists():
            continue
        cap = cv2.VideoCapture(str(vp))
        refiner = SpatialTemporalRoleRefiner()
        if hasattr(det, "predictor") and det.predictor is not None:
            det.predictor.trackers = []
        last_raw: Dict[int, int] = {}
        last_ref: Dict[int, int] = {}
        t_counts: Dict[int, int] = {}

        fidx = 0
        while fidx < 180:
            ret, frame = cap.read()
            if not ret:
                break
            res = det.track(frame, persist=True, tracker="botsort.yaml", conf=0.30, imgsz=640, verbose=False)
            raw_dets = []
            if res and res[0].boxes is not None and len(res[0].boxes) > 0:
                boxes = res[0].boxes
                xyxy = boxes.xyxy.cpu().numpy()
                cls = boxes.cls.cpu().numpy().astype(int)
                conf = boxes.conf.cpu().numpy()
                ids = boxes.id.cpu().numpy().astype(int) if boxes.id is not None else np.full(len(cls), -1)
                for b, c, cf, tid in zip(xyxy, cls, conf, ids):
                    raw_dets.append({"track_id": int(tid), "class_id": int(c), "confidence": float(cf), "bbox_xyxy": tuple(float(v) for v in b)})

            refined = refiner.update(raw_dets, frame.shape[:2], frame_bgr=frame)
            for p in refined:
                tid = p.track_id
                if tid < 0:
                    continue
                t_counts[tid] = t_counts.get(tid, 0) + 1
                if p.spatial_adjusted:
                    spatial_adjustments += 1
                if tid in last_raw:
                    total_transitions += 1
                    if p.raw_role_id != last_raw[tid]:
                        raw_flips_total += 1
                    if p.role_id != last_ref[tid]:
                        refined_flips_total += 1
                last_raw[tid] = p.raw_role_id
                last_ref[tid] = p.role_id
            fidx += 1
        cap.release()
        total_reid_relinks += refiner.reid_relink_count
        total_shot_cuts += refiner.shot_cut_count
        unique_tracks_total += len(t_counts)
        track_lengths.extend(list(t_counts.values()))

    raw_rate = (raw_flips_total / max(total_transitions, 1)) * 100.0
    ref_rate = (refined_flips_total / max(total_transitions, 1)) * 100.0
    reduction = ((raw_flips_total - refined_flips_total) / max(raw_flips_total, 1)) * 100.0

    ablation = {
        "total_track_frame_transitions": total_transitions,
        "unique_tracks": unique_tracks_total,
        "mean_track_length_frames": round(float(np.mean(track_lengths)) if track_lengths else 0.0, 2),
        "raw_role_flips": raw_flips_total,
        "refined_role_flips": refined_flips_total,
        "raw_flip_rate_pct": round(raw_rate, 2),
        "refined_flip_rate_pct": round(ref_rate, 2),
        "flip_reduction_pct": round(reduction, 1),
        "spatial_context_adjustments": spatial_adjustments,
        "reid_relinks": total_reid_relinks,
        "shot_cuts_detected": total_shot_cuts,
    }
    Path("reports/tracking_ablation.json").write_text(json.dumps(ablation, indent=2), encoding="utf-8")

    fig, ax = plt.subplots(figsize=(6.5, 4.4))
    cats = ["Raw Per-Frame\nDetector + Tracker", "With Spatial-Temporal\nRole Refiner"]
    vals = [raw_rate, ref_rate]
    bars = ax.bar(cats, vals, color=["#F97316", "#10B981"], width=0.5, edgecolor="#0F172A")
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.25, f"{v:.2f}%", ha="center", va="bottom", fontweight="bold")
    ax.set_ylabel("Frame-to-Frame Role Flip Rate (%)")
    ax.set_title(f"Tracking Role Stability Ablation ({reduction:.1f}% Fewer Role Flips)")
    ax.set_ylim(0, max(vals + [2.0]) * 1.25)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "tracking_role_refiner_ablation.png", dpi=160)
    plt.close(fig)
    return ablation


def plot_latency_breakdown(annotation_jsons: List[Path]) -> None:
    stage_totals: Dict[str, List[float]] = {"detect_track": [], "pose": [], "video_act": [], "render": []}
    fps_vals = []
    for jp in annotation_jsons:
        if not jp.exists():
            continue
        data = json.loads(jp.read_text(encoding="utf-8"))
        fps_vals.append(float(data.get("processing_fps", 0.0)))
        sm = data.get("stage_ms_per_frame", {})
        for k in stage_totals:
            if k in sm:
                stage_totals[k].append(float(sm[k]))
    if not fps_vals:
        return

    labels = ["Detect + BoT-SORT\n+ Role Refiner", "Umpire Pose\n(Branch 2)", "Video Clip Model\n(Branch 1)", "HUD Overlay\nRenderer"]
    keys = ["detect_track", "pose", "video_act", "render"]
    means = [float(np.mean(stage_totals[k])) if stage_totals[k] else 0.0 for k in keys]

    fig, ax = plt.subplots(figsize=(7.5, 4.3))
    bars = ax.bar(labels, means, color=["#3B82F6", "#8B5CF6", "#F59E0B", "#10B981"], edgecolor="#0F172A")
    for b, v in zip(bars, means):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.4, f"{v:.1f} ms", ha="center", va="bottom", fontweight="bold")
    ax.set_ylabel("Mean Latency (ms / frame)")
    ax.set_title(f"End-to-End Pipeline Latency Breakdown (Mean {np.mean(fps_vals):.1f} FPS on RTX 4050)")
    ax.set_ylim(0, max(means + [5.0]) * 1.25)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "pipeline_latency_breakdown.png", dpi=160)
    plt.close(fig)


def plot_upgrade_ablations() -> None:
    """Side-by-side figure comparing Detector v1 vs v2 and Activity Single vs Ensemble."""
    panels = []
    d1_p, d2_p = Path("reports/detector_yolo11s_metrics.json"), Path("reports/detector_yolo11m_metrics.json")
    if d1_p.exists() and d2_p.exists():
        d1 = json.loads(d1_p.read_text(encoding="utf-8"))
        d2 = json.loads(d2_p.read_text(encoding="utf-8"))
        panels.append(("detector", d1, d2))

    ens_p = Path("reports/activity_ensemble_ablation.json")
    if ens_p.exists():
        ens = json.loads(ens_p.read_text(encoding="utf-8"))
        panels.append(("ensemble", ens, None))

    if not panels:
        return

    fig, axes = plt.subplots(1, len(panels), figsize=(6.8 * len(panels), 4.6))
    if len(panels) == 1:
        axes = [axes]

    for ax, item in zip(axes, panels):
        kind = item[0]
        if kind == "detector":
            d1, d2 = item[1], item[2]
            metrics = ["mAP@0.5", "mAP@0.5:0.95", "Precision", "Recall"]
            v1 = [d1["map50"] * 100, d1["map50_95"] * 100, d1["precision"] * 100, d1["recall"] * 100]
            v2 = [d2["map50"] * 100, d2["map50_95"] * 100, d2["precision"] * 100, d2["recall"] * 100]
            x = np.arange(len(metrics))
            w = 0.36
            b1 = ax.bar(x - w / 2, v1, w, label="YOLO11s @ 640 (Baseline)", color="#64748B", edgecolor="#0F172A")
            b2 = ax.bar(x + w / 2, v2, w, label="YOLO11m @ 768 (Cleaned + Hi-Res)", color="#10B981", edgecolor="#0F172A")
            for b in list(b1) + list(b2):
                ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.0, f"{b.get_height():.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
            ax.set_xticks(x)
            ax.set_xticklabels(metrics)
            ax.set_ylim(0, 88)
            ax.set_ylabel("Score (%)")
            ax.set_title("Player Detector Upgrade (3 Unseen Test Matches)")
            ax.legend(loc="upper right", fontsize=8.5)
        else:
            ens = item[1]
            names = ["R(2+1)D-18\nAlone"]
            accs = [ens["r2plus1d_18"]["accuracy"] * 100]
            f1s = [ens["r2plus1d_18"]["macro_f1"] * 100]
            if ens.get("convnext_bigru"):
                names.append("ConvNeXt-BiGRU\nAlone")
                accs.append(ens["convnext_bigru"]["accuracy"] * 100)
                f1s.append(ens["convnext_bigru"]["macro_f1"] * 100)
            names.append("Video Ensemble\n(80/20)")
            accs.append(ens["video_ensemble"]["accuracy"] * 100)
            f1s.append(ens["video_ensemble"]["macro_f1"] * 100)
            names.append("Audio-Visual\nEnsemble")
            accs.append(ens["audio_visual_ensemble"]["accuracy"] * 100)
            f1s.append(ens["audio_visual_ensemble"]["macro_f1"] * 100)

            x = np.arange(len(names))
            w = 0.36
            b1 = ax.bar(x - w / 2, accs, w, label="Test Accuracy (%)", color="#3B82F6", edgecolor="#0F172A")
            b2 = ax.bar(x + w / 2, f1s, w, label="Test Macro-F1 (%)", color="#8B5CF6", edgecolor="#0F172A")
            for b in list(b1) + list(b2):
                ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.0, f"{b.get_height():.1f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
            ax.set_xticks(x)
            ax.set_xticklabels(names, fontsize=8.5)
            ax.set_ylim(0, 106)
            ax.set_ylabel("Score (%)")
            ax.set_title(f"Activity Classifier Ablation (n={ens['test_support']} Held-Out Clips)")
            ax.legend(loc="lower right", fontsize=8.5)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "model_upgrade_ablations.png", dpi=160)
    plt.close(fig)


def main() -> None:
    plot_detector_ap(Path("reports/detector_test_metrics.json"))
    plot_activity_cms(Path("reports/activity_video_metrics.json"), Path("reports/activity_pose_metrics.json"))
    plot_training_curves(Path("reports/activity_video_metrics.json"))
    plot_upgrade_ablations()

    demo_jsons = sorted(Path("outputs/annotations").glob("*.json"))
    plot_latency_breakdown(demo_jsons)

    demo_sources_file = Path("reports/demo_video_sources.json")
    if demo_sources_file.exists():
        srcs = [Path(p) for p in json.loads(demo_sources_file.read_text(encoding="utf-8")).values()]
        with open("configs/pipeline.yaml", "r", encoding="utf-8") as f:
            det_w = Path(yaml.safe_load(f)["models"]["player_detector"])
        ab = run_tracking_stability_ablation(srcs, det_w)
        print("[TRACKING ABLATION]", json.dumps(ab, indent=2))
    print("[DONE] All evaluation figures saved in reports/figures/")


if __name__ == "__main__":
    main()
