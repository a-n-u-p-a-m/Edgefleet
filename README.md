# EdgeFleet.AI — Cricket Match Activity Tagging & Player Role Analytics

An end-to-end computer vision system and interactive **FastAPI Web Application** (with Docker packaging and ONNX edge export) for understanding cricket match footage: detecting, classifying, and persistently tracking players by on-field role while classifying delivery outcomes (`Wide`, `Leg Bye`, `Boundary`, `Normal`) via a 4-branch **Audio-Visual + Umpire Pose Ensemble**.

![EdgeFleet.AI FastAPI Cricket CV Studio](reports/figures/web_studio_preview.png)

*Interactive FastAPI Web Studio v5 showing Live Analyzer, Model/Engine Picker, ICC 2D Pitch Homography, Ball Trail, Clickable Event Log, 2D Field Heatmap, Compare Mode, and Multi-Delivery Over Scorecard.*

![Qualitative Demo Overlays](reports/figures/qualitative_demo_frames.png)

> **Documentation Index:**
> - [`CODEBASE_EXPLANATION.md`](CODEBASE_EXPLANATION.md) — File-by-file architecture, dataflow, math, and design walkthrough of the entire codebase.
> - [`DEMO_GUIDE.md`](DEMO_GUIDE.md) — Step-by-step instructions to launch the Web Studio, Compare Mode, YouTube Trimmer, Highlights Cutter, Docker, and REST API.
> - [`TECHNICAL_REPORT.md`](TECHNICAL_REPORT.md) & [`TECHNICAL_REPORT.pdf`](TECHNICAL_REPORT.pdf) — Full engineering methodology, ablations, ONNX edge benchmarks, and figures.
> - [`data/DATA_DOCUMENTATION.md`](data/DATA_DOCUMENTATION.md) — Dataset sources, licenses, labeling rules, and anti-leakage splits.

---

## Key Capabilities

1. **5-Class Player Detection, Role Classification & Hybrid Deep ReID Tracking**
   - Fine-tuned **`YOLO11s @ 640`** (`weights/player_role_yolo11s.pt`, **59.1% mAP@0.5 / 53.2% mAP@0.5:0.95** on 3 unseen test matches, `8.3 ms/f`) and optional **`YOLO11m @ 768`** (`weights/player_role_yolo11m.pt`, **67.8% val mAP / +4.4% test recall**), hot-selectable in both CLI and Web UI.
   - **BoT-SORT / ByteTrack** + **`SpatialTemporalRoleRefiner`** (`src/tracking/spatial_role_refiner.py`): combines **`ShotBoundaryDetector`** (HSV correlation camera-cut gating — 3 cuts cleanly isolated), **Hybrid Deep `MobileNetV3-Small` (576-dim) + HSV (128-dim) Appearance ReID**, pitch-geometry disambiguation (`Wicketkeeper` / `Umpire` anchors), and track-level EMA smoothing (**-67.2% role-flip reduction**, `7.45% → 2.44%`).
   - **Stumps Detector + ICC 2D Pitch Homography & Ball Trail** (`src/detection/ball_pitch_tracker.py`, `weights/stumps_ball_yolo11n.pt`): computes a true 4-point `cv2.getPerspectiveTransform` mapping pixels to canonical ICC pitch meters (`3.05 m × 20.12 m`), verifies ICC `|x| > 0.89 m` wide guidelines, and renders stump anchors + glowing ball trajectory trails.
2. **4-Branch Multi-Cue Activity Classification (Focal Loss + Mixup + Balanced Oversampling + 3-Crop TTA)**
   - **Branch 1a (`R(2+1)D-18`):** Kinetics-400 fine-tuned 3D CNN trained with **Focal Cross-Entropy Loss**, **Balanced `WeightedRandomSampler`**, and **3-Crop Temporal TTA** — reaches **78.8% test accuracy / 0.761 Macro-F1** on 52 unseen clips, raising unseen `Leg Bye` recall from **`0% → 50.0%`** (`0.571` F1).
   - **Branch 1b (`ConvNeXt-Tiny + BiGRU + Temporal Attention`):** Regularized with Clip Mixup, `dropout=0.50`, and `weight_decay=5e-2` — reaches **69.2% test accuracy / 0.667 Macro-F1** (`+0.089` Macro-F1 jump), lifting the `80/20` Audio-Visual Ensemble to **78.8% Acc / 0.742 Macro-F1**.
   - **Branch 2 (`YOLO11n-pose` + `UmpirePoseMLP`):** 61-dim biomechanical umpire gesture classifier (**84.9% test acc / 0.790 Macro-F1**, 100% `Leg Bye` signal precision).
   - **Branch 3 (`CricketAudioCNN`):** Compact 0.87 MB Log-Mel spectrogram CNN (**68.8% test acc / 0.472 Macro-F1**, 100% `Leg Bye` precision, 100% `Boundary` recall).
   - **End-to-End 3-Modality Streaming Benchmark (9 real match clips):** Lifts streaming clip accuracy from **`88.9%` (`8/9`, Video-Only)** → **`100.0%` (`9/9`, Video + Audio + Pose)**.
3. **Interactive FastAPI Web Studio v4, Live ONNX Runtime Engine, CI & Docker**
   - Full-stack **FastAPI backend** (`app/main.py`) + **HTML5/Canvas Studio UI** (`app/static/index.html`) offering:
     - **Dynamic Model & Engine Selector** (hot-swap YOLO detector, resolution, tracker, activity backbone, and **`PyTorch` vs. Live `ONNX Runtime Edge`** backend).
     - **Local Upload & YouTube URL Trimmer** (`POST /api/analyze-url`) with **Real-Time Live MJPEG Frame Preview** (`GET /api/jobs/{id}/stream`) during processing.
     - **Clickable Delivery Event Log** + **2D Field Spatial Heatmap & Ball Path Canvas** synced to the video playhead.
     - **Side-by-Side Model Comparison Mode** (`POST /api/compare` — including live PyTorch vs. ONNX Runtime comparisons).
     - **Multi-Delivery "Over Scorecard" Batch Mode** (`POST /api/over-scorecard` — upload 1–12 deliveries to generate a ball-by-ball over scorecard + combined Full-Over H.264 Highlight Reel).
     - **Match Highlights Auto-Cutter** (`GET /api/{jobs|demos}/{id}/highlights`) & **One-Click Per-Video Match Analytics PDF Reports** (`GET /api/{jobs|demos}/{id}/report.pdf`).
   - **ONNX FP32 + INT8 Quantization (`scripts/export_edge.py`):** 2.2×–11.6× CPU latency speedups with FP32 ONNX (`YOLO11s` at `47.1 ms/f`) and **3.8×–4.0× weight compression** via INT8 quantization (`R(2+1)D-18: 119.4 → 30.0 MB`, `YOLO11s: 36.1 → 9.4 MB`).
   - **Automated QA, CI & Licensing:** `pytest` unit test suite (`tests/test_core_pipeline.py`, 8/8 passing), end-to-end FastAPI integration suite (`scripts/test_fastapi_app.py`), GitHub Actions CI (`.github/workflows/ci.yml`), one-command Docker (`Dockerfile` & `docker-compose.yml`), and [MIT `LICENSE`](LICENSE).

---

## Demo Outputs (Held-Out Test Scenarios)

| Scenario | Processed Video (H.264 MP4) | Per-Frame Annotations | Predicted Outcome |
| :--- | :--- | :--- | :--- |
| **Wide** | [`outputs/videos/wide_demo.mp4`](outputs/videos/wide_demo.mp4) | [`wide_demo.json`](outputs/annotations/wide_demo.json) / [`.csv`](outputs/annotations/wide_demo.csv) | **Wide** (97.6% peak) |
| **Leg Bye** | [`outputs/videos/leg_bye_demo.mp4`](outputs/videos/leg_bye_demo.mp4) | [`leg_bye_demo.json`](outputs/annotations/leg_bye_demo.json) / [`.csv`](outputs/annotations/leg_bye_demo.csv) | **Leg Bye** (64.0% peak) |
| **Boundary (Four)** | [`outputs/videos/boundary_four_demo.mp4`](outputs/videos/boundary_four_demo.mp4) | [`boundary_four_demo.json`](outputs/annotations/boundary_four_demo.json) / [`.csv`](outputs/annotations/boundary_four_demo.csv) | **Boundary** (71.3% peak) |
| **Boundary (Six)** | [`outputs/videos/boundary_six_demo.mp4`](outputs/videos/boundary_six_demo.mp4) | [`boundary_six_demo.json`](outputs/annotations/boundary_six_demo.json) / [`.csv`](outputs/annotations/boundary_six_demo.csv) | **Boundary** (92.1% peak) |

---

## Setup & Installation

Tested on **Windows 11 / Python 3.12** with **NVIDIA GeForce RTX 4050 (6 GB VRAM)** and PyTorch CUDA 11.8/12.x (CPU and Docker supported).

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

### 1. Launch Interactive FastAPI Demo Web App (Local or Docker)
See [`DEMO_GUIDE.md`](DEMO_GUIDE.md) for a full walkthrough of all UI features, Compare Mode, YouTube Trimmer, Highlights Auto-Cutter, and REST endpoints.
```bash
# Local Uvicorn
uvicorn app.main:app --host 0.0.0.0 --port 8000

# Or One-Command Docker Compose
docker compose up --build
```
- **Web UI Studio:** `http://localhost:8000`
- **Swagger / OpenAPI Docs:** `http://localhost:8000/docs`
- **Run Unit Tests (CI):** `pytest -v tests/`
- **Run Automated API Integration Tests:** `python scripts/test_fastapi_app.py`

### 2. Run Single-Command CLI Inference (With Custom Model Selection)
All trained checkpoints are included in `weights/` (every file < 60 MB):
```bash
python scripts/run_inference.py \
  --video path/to/cricket_clip.mp4 \
  --player-detector player_role_yolo11s.pt \
  --imgsz 640 \
  --tracker botsort \
  --activity-model ensemble \
  --output-video outputs/videos/custom_annotated.mp4 \
  --output-json outputs/annotations/custom.json \
  --output-csv outputs/annotations/custom.csv
```

### 3. Export to ONNX & Run Edge Latency Benchmarks
```bash
python scripts/export_edge.py
```

### 4. Reproduce Dataset Prep, Training & All Ablations
```bash
python scripts/build_player_dataset.py
python scripts/clean_player_labels.py
python scripts/build_activity_dataset.py

python scripts/train_detector.py --epochs 50 --batch 16 --imgsz 640
python scripts/train_activity.py --branch both --arch r2plus1d_18 --epochs 20
python scripts/train_activity.py --branch video --arch convnext_bigru --epochs 18
python scripts/train_audio_branch.py

python scripts/evaluate_ensemble.py
python scripts/evaluate_pose_fusion.py
python scripts/select_and_run_demos.py
python scripts/evaluate.py
python scripts/export_report_pdf.py
```

---

## Benchmarks & Ablation Summary

![Model Upgrade Ablations](reports/figures/model_upgrade_ablations.png)
![Edge ONNX Benchmark](reports/figures/edge_onnx_benchmark.png)

| Module / Experiment | Held-Out Test Performance | Notes |
| :--- | :---: | :--- |
| **Player Detector (`YOLO11s @ 640`)** | **59.1% mAP@0.5** / **53.2% mAP@0.5:0.95** | Primary detector (`8.3 ms/f`, 18.3 MB) |
| **Player Detector (`YOLO11m @ 768`)** | 56.3% mAP@0.5 (Val: 67.8%, Recall **+4.4%**) | Selectable high-recall option (38.6 MB) |
| **Tracking (Deep ReID + Shot-Cut + Spatial)** | **-67.2% role flips** (`7.45% → 2.44%`) | `130` spatial adj., `5` ReID relinks, `3` cuts |
| **Activity — `R(2+1)D-18` (Focal + TTA)** | **78.8% Acc / 0.761 Macro-F1** (52 clips) | **50.0% unseen `Leg Bye` recall** (`0% → 50%`) |
| **Activity — `ConvNeXt-BiGRU` (Focal+Mixup+TTA)** | **69.2% Acc / 0.667 Macro-F1** (52 clips) | `+0.089` Macro-F1 vs unregularized baseline |
| **Activity — Video Ensemble (80/20)** | **75.0% Acc / 0.712 Macro-F1** (52 clips) | `+0.064` Macro-F1 vs 60/40 blend |
| **Activity — Audio-Visual Ensemble** | **78.8% Acc / 0.742 Macro-F1** (52 clips) | Live selectable alongside `R(2+1)D-18` |
| **Activity — `UmpirePoseMLP` (Branch 2)** | **84.9% Acc / 0.790 Macro-F1** (132 poses) | **100% precision** on `Leg Bye` umpire signal |
| **Activity — `CricketAudioCNN` (Branch 3)** | **68.8% Acc / 0.472 Macro-F1** (32 audio clips) | 100% `Boundary` recall, 100% `Leg Bye` precision |
| **3-Modality Streaming Benchmark (9 clips)** | **`88.9%` (Video) → `100.0%` (V+A+Pose)** | 9/9 real match deliveries classified correctly |
| **ONNX Edge Export (FP32 + INT8)** | **2.2×–11.6× FP32 CPU speedup · 4× INT8 size cut** | `YOLO11s`: `47.1 ms` FP32 / `9.4 MB` INT8; `R(2+1)D`: `30.0 MB` INT8 |

---

## Acknowledgements
- **Datasets:** Shujaan Azhar (*Cricket Videos of Legal, Wide, LBW and No Balls*, Kaggle), Sourav Kumar Nag (*Sample Cricket Video Clips*, Kaggle), and public cricket match/umpire clips logged in [`data/splits/youtube_sources_manifest.json`](data/splits/youtube_sources_manifest.json).
- **Models & Libraries:** Ultralytics (`YOLO11`, `YOLO11-pose`, BoT-SORT, ByteTrack), PyTorch / Torchvision / Torchaudio (`R(2+1)D-18`, `MobileNetV3-Small`, Log-Mel Spectrograms), `timm` (`ConvNeXt-Tiny`), OpenAI CLIP (`openai/clip-vit-base-patch32`), Roboflow `supervision`, ONNX / ONNX Runtime, FastAPI, Uvicorn, OpenCV, PyAV, `yt-dlp`, and FFmpeg (`imageio-ffmpeg`).
