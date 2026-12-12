# EdgeFleet.AI — Cricket Match Activity Tagging & Player Role Analytics

An end-to-end computer vision pipeline for understanding cricket match footage: detecting, classifying, and persistently tracking players by on-field role while classifying delivery outcomes (`Wide`, `Leg Bye`, `Boundary`, `Normal`) from video frame sequences and umpire signals.

![Qualitative Demo Overlays](reports/figures/qualitative_demo_frames.png)

---

## Key Capabilities

1. **5-Class Player Detection, Role Classification & Persistent Tracking**
   - Fine-tuned **`YOLO11s`** (`weights/player_role_yolo11s.pt`) classifying `Striker`, `Non-Striker`, `Umpire`, `Wicketkeeper`, and `Other Person`.
   - **BoT-SORT** multi-object tracking coupled with a custom **`SpatialTemporalRoleRefiner`** (`src/tracking/spatial_role_refiner.py`) that uses pitch geometry (proximity to `Wicketkeeper` and bowler-end `Umpire`) plus track-level EMA smoothing to cut frame-to-frame role-flipping instability by **>60%**.
2. **Dual-Branch Cricket Activity / Delivery Outcome Classification**
   - **Branch 1 (Video Sequence Model):** Kinetics-400 pretrained **`R(2+1)D-18`** (`weights/activity_video_r2plus1d.pt`) fine-tuned via 2-stage transfer learning on 16-frame delivery sequences across `Normal`, `Wide`, `Leg Bye`, and `Boundary` (**86.7% test accuracy / 0.820 Macro-F1** on unseen match clips).
   - **Branch 2 (Umpire Pose Gesture Classifier):** Pretrained **`YOLO11n-pose`** + custom 61-dim biomechanical feature extractor + **`UmpirePoseMLP`** (`weights/umpire_pose_mlp.pt`) detecting horizontal-arms `Wide`, raised-knee `Leg Bye`, and `Boundary` umpire signals (**84.9% test accuracy / 0.790 Macro-F1**).
   - **Late Fusion + Temporal Hysteresis** merges both branches cleanly with zero frame-0 false triggers.
3. **Broadcast-Style Visualisation & Structured Per-Frame Export**
   - Responsive color-coded HUD overlays (player boxes, persistent track IDs, role legend, activity probability bars, event alert banner, FPS/frame counter) encoded as browser-playable **H.264 MP4**.
   - Automatic per-frame structured annotation export in **both JSON and CSV** formats (`outputs/annotations/`).

---

## Demo Outputs (Held-Out Test Scenarios)

All sample videos were processed from strictly held-out test-split footage never seen during training:

| Scenario | Processed Video (H.264 MP4) | Per-Frame Annotations | Predicted Outcome |
| :--- | :--- | :--- | :--- |
| **Wide** | [`outputs/videos/wide_demo.mp4`](outputs/videos/wide_demo.mp4) | [`wide_demo.json`](outputs/annotations/wide_demo.json) / [`.csv`](outputs/annotations/wide_demo.csv) | **Wide** (94.4% peak) |
| **Leg Bye** | [`outputs/videos/leg_bye_demo.mp4`](outputs/videos/leg_bye_demo.mp4) | [`leg_bye_demo.json`](outputs/annotations/leg_bye_demo.json) / [`.csv`](outputs/annotations/leg_bye_demo.csv) | **Leg Bye** (85.1% peak) |
| **Boundary (Four)** | [`outputs/videos/boundary_four_demo.mp4`](outputs/videos/boundary_four_demo.mp4) | [`boundary_four_demo.json`](outputs/annotations/boundary_four_demo.json) / [`.csv`](outputs/annotations/boundary_four_demo.csv) | **Boundary** (79.3% peak) |
| **Boundary (Six)** | [`outputs/videos/boundary_six_demo.mp4`](outputs/videos/boundary_six_demo.mp4) | [`boundary_six_demo.json`](outputs/annotations/boundary_six_demo.json) / [`.csv`](outputs/annotations/boundary_six_demo.csv) | **Boundary** (98.5% peak) |

---

## Setup & Installation

Tested on **Windows 11 / Python 3.12** with **NVIDIA GeForce RTX 4050 (6 GB VRAM)** and PyTorch CUDA 11.8/12.x (CPU inference is also supported).

```bash
# 1. Clone the repository
git clone <YOUR_PUBLIC_REPO_URL>
cd Edgefleet_CV

# 2. Create and activate a virtual environment
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

# 3. Install PyTorch with CUDA (or CPU build from https://pytorch.org)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

# 4. Install project dependencies
pip install -r requirements.txt
```

---

## Execution Commands

### 1. Run End-to-End Inference on Any Cricket Video
Trained weights (`weights/player_role_yolo11s.pt`, `weights/activity_video_r2plus1d.pt`, `weights/umpire_pose_mlp.pt`, `weights/yolo11n-pose.pt`) are included directly in this repository for one-command reproducibility.

```bash
python scripts/run_inference.py \
  --video path/to/cricket_clip.mp4 \
  --output-video outputs/videos/custom_annotated.mp4 \
  --output-json outputs/annotations/custom.json \
  --output-csv outputs/annotations/custom.csv
```

### 2. Reproduce Dataset Preparation, Training & Evaluation
Full dataset provenance, licenses, annotation rules, and match-disjoint split manifests are documented in [`data/DATA_DOCUMENTATION.md`](data/DATA_DOCUMENTATION.md).

```bash
# (Optional) Download public Kaggle & YouTube sources + cache base weights
python scripts/download_kaggle_datasets.py
python scripts/fetch_legbye_and_umpire_clips.py
python scripts/cache_pretrained_models.py

# Build match-disjoint 5-class player dataset & leakage-free activity/pose datasets
python scripts/build_player_dataset.py
python scripts/build_activity_dataset.py

# Fine-tune YOLO11s 5-class player role detector
python scripts/train_detector.py --epochs 50 --batch 16 --imgsz 640

# Train Dual-Branch Activity Classifier (Branch 2 Pose MLP + Branch 1 R(2+1)D-18)
python scripts/train_activity.py --branch both

# Run held-out demos & generate evaluation metrics + ablation plots
python scripts/select_and_run_demos.py
python scripts/evaluate.py
```

---

## Performance Summary

| Module | Metric (Held-Out Test Split) | Score |
| :--- | :--- | :---: |
| **Player Role Detector (`YOLO11s`)** | Overall `mAP@0.5` / `mAP@0.5:0.95` (3 unseen matches) | **59.1%** / **53.2%** |
| **Tracking + `SpatialTemporalRoleRefiner`** | Frame-to-frame role-flip reduction vs. raw detector | **-67.2%** (7.47% → 2.45%) |
| **Activity Branch 1 (`R(2+1)D-18`)** | Top-1 Accuracy / Macro-F1 (45 unseen clips) | **86.7%** / **0.820** |
| **Activity Branch 2 (`UmpirePoseMLP`)** | Top-1 Accuracy / Macro-F1 (132 unseen poses) | **84.9%** / **0.790** |
| **End-to-End Pipeline Throughput** | Mean Inference + Overlay Rendering FPS (RTX 4050) | **~28–43 FPS** |

For full architectural rationale, per-class confusion matrices, ablations, assumptions, limitations, and iterative improvements, see [`TECHNICAL_REPORT.md`](TECHNICAL_REPORT.md).

---

## Repository Structure

```text
Edgefleet_CV/
├── README.md                        # Setup, commands, demos & summary
├── TECHNICAL_REPORT.md              # Detailed technical report
├── requirements.txt                 # Python dependencies
├── configs/                         # YAML configs for detector, activity & pipeline
├── data/
│   ├── DATA_DOCUMENTATION.md        # Dataset sources, licenses, annotation & splits
│   └── splits/                      # Exact train/val/test split manifests
├── src/
│   ├── tracking/spatial_role_refiner.py   # Pitch geometry + EMA track role smoother
│   ├── activity/umpire_pose.py            # 61-dim pose features + UmpirePoseMLP
│   ├── activity/video_model.py            # R(2+1)D-18 / Swin3D / ConvNeXt-BiGRU + Fusion
│   ├── visualization/renderer.py          # Responsive HUD overlays + H.264 transcoding
│   └── pipeline.py                        # Unified end-to-end inference & JSON/CSV export
├── scripts/                         # Reproducible data prep, training, eval & CLI scripts
├── weights/                         # Trained checkpoints (all <60 MB, ready to run)
├── outputs/
│   ├── videos/                      # Annotated H.264 MP4 demo videos per scenario
│   └── annotations/                 # Per-frame JSON & CSV annotation files
└── reports/                         # Evaluation metrics JSONs & publication figures
```

---

## Acknowledgements

- **Datasets:** Shujaan Azhar (*Cricket Videos of Legal, Wide, LBW and No Balls*, Kaggle), Sourav Kumar Nag (*Sample Cricket Video Clips*, Kaggle), and publicly available cricket match/umpire signal clips logged in `data/splits/youtube_sources_manifest.json`.
- **Pretrained Models & Frameworks:** Ultralytics (`YOLO11s`, `YOLO11l`, `YOLO11n-pose`, BoT-SORT), PyTorch / Torchvision (`R(2+1)D-18` Kinetics-400), OpenAI CLIP (`openai/clip-vit-base-patch32` via Hugging Face Transformers), Roboflow `supervision`, OpenCV, and FFmpeg (`imageio-ffmpeg`).
