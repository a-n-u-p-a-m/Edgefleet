# EdgeFleet.AI — Cricket Match Activity Tagging & Player Role Analytics

An end-to-end computer vision system and interactive **FastAPI Web Application** for understanding cricket match footage: detecting, classifying, and persistently tracking players by on-field role while classifying delivery outcomes (`Wide`, `Leg Bye`, `Boundary`, `Normal`) via a multi-cue **Audio-Visual + Pose Ensemble**.

![Qualitative Demo Overlays](reports/figures/qualitative_demo_frames.png)

---

## Key Capabilities

1. **5-Class Player Detection, Role Classification & Persistent ReID Tracking**
   - Fine-tuned **`YOLO11s`** (`weights/player_role_yolo11s.pt`) classifying `Striker`, `Non-Striker`, `Umpire`, `Wicketkeeper`, and `Other Person` (**59.1% mAP@0.5 / 53.2% mAP@0.5:0.95** on 3 unseen test matches; validated against a `YOLO11m @ 768px` ablation).
   - **BoT-SORT** tracker + **`SpatialTemporalRoleRefiner`** (`src/tracking/spatial_role_refiner.py`) combining **HSV Torso Appearance ReID track relinking**, pitch-geometry disambiguation (proximity to `Wicketkeeper` and bowler-end `Umpire`), and track-level EMA smoothing (**-67.2% role-flip reduction**, `91 → 85` fragmented tracks).
   - Lightweight **Ball Trajectory Trail** tracker (`src/detection/ball_pitch_tracker.py`).
2. **Multi-Cue Cricket Activity / Delivery Outcome Classification**
   - **Branch 1a (`R(2+1)D-18`):** Kinetics-400 fine-tuned 3D CNN (`weights/activity_video_r2plus1d.pt`).
   - **Branch 1b (`ConvNeXt-Tiny + BiGRU + Temporal Attention`):** Diverse 2D+RNN ensemble partner (`weights/activity_video_convnext_bigru.pt`).
   - **Branch 2 (`YOLO11n-pose` + `UmpirePoseMLP`):** 61-dim biomechanical umpire gesture classifier (**84.9% test accuracy**, 100% `Leg Bye` signal precision).
   - **Branch 3 (`CricketAudioCNN`):** Compact Log-Mel spectrogram CNN (`weights/activity_audio_cnn.pt`, **0.897 audio-only Boundary F1**).
   - **Audio-Visual Ensemble** boosts held-out test accuracy from `73.3% / 75.6%` (single backbones) → **`80.0%`** (+4.4%) and `Boundary` F1 from `0.769` → **`0.857`**.
3. **Interactive FastAPI Web App + Broadcast HUD Overlays**
   - Full-stack **FastAPI backend** (`app/main.py`) + dark-mode **HTML5/Canvas Studio UI** (`app/static/index.html`) supporting drag-and-drop MP4 uploads, async GPU processing with live progress polling, interactive seekable probability timeline, live per-frame player inspector, Swagger docs (`/docs`), and one-click MP4/JSON/CSV downloads.

---

## Demo Outputs (Held-Out Test Scenarios)

| Scenario | Processed Video (H.264 MP4) | Per-Frame Annotations | Predicted Outcome |
| :--- | :--- | :--- | :--- |
| **Wide** | [`outputs/videos/wide_demo.mp4`](outputs/videos/wide_demo.mp4) | [`wide_demo.json`](outputs/annotations/wide_demo.json) / [`.csv`](outputs/annotations/wide_demo.csv) | **Wide** (96.7% peak) |
| **Leg Bye** | [`outputs/videos/leg_bye_demo.mp4`](outputs/videos/leg_bye_demo.mp4) | [`leg_bye_demo.json`](outputs/annotations/leg_bye_demo.json) / [`.csv`](outputs/annotations/leg_bye_demo.csv) | **Leg Bye** (98.6% peak) |
| **Boundary (Four)** | [`outputs/videos/boundary_four_demo.mp4`](outputs/videos/boundary_four_demo.mp4) | [`boundary_four_demo.json`](outputs/annotations/boundary_four_demo.json) / [`.csv`](outputs/annotations/boundary_four_demo.csv) | **Boundary** (76.4% peak) |
| **Boundary (Six)** | [`outputs/videos/boundary_six_demo.mp4`](outputs/videos/boundary_six_demo.mp4) | [`boundary_six_demo.json`](outputs/annotations/boundary_six_demo.json) / [`.csv`](outputs/annotations/boundary_six_demo.csv) | **Boundary** (62.6% peak) |

---

## Setup & Installation

Tested on **Windows 11 / Python 3.12** with **NVIDIA GeForce RTX 4050 (6 GB VRAM)** and PyTorch CUDA 11.8/12.x (CPU supported).

```bash
git clone <YOUR_PUBLIC_REPO_URL>
cd Edgefleet_CV

python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt
```

---

## Execution Commands

### 1. Launch Interactive FastAPI Demo Web App
See [`DEMO_GUIDE.md`](DEMO_GUIDE.md) for a full walkthrough of all UI features, runtime controls, REST endpoints, and troubleshooting.
```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
```
- **Web UI Studio:** `http://localhost:8000`
- **Swagger / OpenAPI Docs:** `http://localhost:8000/docs`
- **Run Automated API Tests:** `python scripts/test_fastapi_app.py`

### 2. Run Single-Command CLI Inference
All trained checkpoints are included in `weights/` (every file < 60 MB):
```bash
python scripts/run_inference.py \
  --video path/to/cricket_clip.mp4 \
  --output-video outputs/videos/custom_annotated.mp4 \
  --output-json outputs/annotations/custom.json \
  --output-csv outputs/annotations/custom.csv
```

### 3. Reproduce Dataset Prep, Training & Ablations
Full dataset provenance, licenses, annotation rules, and match-disjoint splits are documented in [`data/DATA_DOCUMENTATION.md`](data/DATA_DOCUMENTATION.md).
```bash
python scripts/build_player_dataset.py
python scripts/clean_player_labels.py
python scripts/build_activity_dataset.py

python scripts/train_detector.py --epochs 50 --batch 16 --imgsz 640
python scripts/train_activity.py --branch both --arch r2plus1d_18 --epochs 20
python scripts/train_activity.py --branch video --arch convnext_bigru --epochs 20
python scripts/train_audio_branch.py

python scripts/evaluate_ensemble.py
python scripts/select_and_run_demos.py
python scripts/evaluate.py
python scripts/export_report_pdf.py
```

---

## Benchmarks & Ablation Summary

![Model Upgrade Ablations](reports/figures/model_upgrade_ablations.png)

| Module / Experiment | Held-Out Test Performance | Notes |
| :--- | :---: | :--- |
| **Player Detector (`YOLO11s @ 640`)** | **59.1% mAP@0.5** / **53.2% mAP@0.5:0.95** | Selected primary (8.3 ms/f, 18.3 MB) |
| **Player Detector Ablation (`YOLO11m @ 768`)** | 56.3% mAP@0.5 (Val: 67.8%, Test Recall +4.4%) | Mild train-match overfit; 2.4× slower |
| **Tracking (`SpatialTemporalRoleRefiner` + ReID)** | **-67.2% role flips** (`7.45% → 2.44%`) | 130 spatial adjustments, 6 ReID relinks |
| **Activity — `R(2+1)D-18` Alone** | 75.6% Acc / 0.610 Macro-F1 (45 clips) | 100% Wide Recall, 0.971 Normal F1 |
| **Activity — `ConvNeXt-BiGRU` Alone** | 73.3% Acc / 0.611 Macro-F1 (45 clips) | 100% Normal F1, 0.704 Val Macro-F1 |
| **Activity — Video Ensemble (60/40)** | 75.6% Acc / 0.617 Macro-F1 (45 clips) | Beats both individual backbones |
| **Activity — Audio-Visual Ensemble** | **80.0% Acc / 0.648 Macro-F1** (45 clips) | **+4.4% Acc**, Boundary F1 `0.769 → 0.857` |
| **Activity — Umpire Pose MLP (Branch 2)** | **84.9% Acc / 0.790 Macro-F1** (132 poses) | 100% precision on `Leg Bye` signal |

See [`TECHNICAL_REPORT.md`](TECHNICAL_REPORT.md) and [`TECHNICAL_REPORT.pdf`](TECHNICAL_REPORT.pdf) for the complete technical write-up.

---

## Acknowledgements
- **Datasets:** Shujaan Azhar (*Cricket Videos of Legal, Wide, LBW and No Balls*, Kaggle), Sourav Kumar Nag (*Sample Cricket Video Clips*, Kaggle), and public cricket match/umpire clips logged in [`data/splits/youtube_sources_manifest.json`](data/splits/youtube_sources_manifest.json).
- **Models & Libraries:** Ultralytics (`YOLO11`, `YOLO11-pose`, BoT-SORT), PyTorch / Torchvision / Torchaudio (`R(2+1)D-18`, Log-Mel Spectrograms), `timm` (`ConvNeXt-Tiny`), OpenAI CLIP (`openai/clip-vit-base-patch32`), Roboflow `supervision`, FastAPI, Uvicorn, OpenCV, PyAV, and FFmpeg (`imageio-ffmpeg`).
