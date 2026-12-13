# EdgeFleet.AI — Cricket Match Activity Tagging & Player Role Analytics

An end-to-end computer vision system, ONNX edge toolchain, and interactive **FastAPI Web Studio** (with Docker packaging & GitHub Actions CI) for automated cricket match analysis: detecting, classifying, and persistently tracking players across 5 on-field roles while classifying delivery outcomes (`Wide`, `Leg Bye`, `Boundary`, `Normal`) via a 4-branch **Audio-Visual + Umpire Pose Ensemble**.

> **Full Formatted Report:** [`TECHNICAL_REPORT.pdf`](TECHNICAL_REPORT.pdf) · **License:** [MIT `LICENSE`](LICENSE)

![EdgeFleet.AI FastAPI Cricket CV Studio](reports/figures/web_studio_preview.png)
*Interactive FastAPI Web Studio showing Live Analyzer, Model & ONNX Engine Selector, ICC 2D Pitch Homography, Ball Trail, Clickable Delivery Event Log, 2D Field Presence Heatmap, Side-by-Side Compare Mode, and Multi-Delivery Over Scorecard.*

---

## 1. System Architecture & Key Capabilities

1. **5-Class Player Detection, Role Classification & Shot-Cut Gated Deep ReID Tracking**
   - **Detectors (`weights/player_role_yolo11s.pt`, `weights/player_role_yolo11m.pt`):** Fine-tuned `YOLO11s @ 640` (**59.1% mAP@0.5 / 53.2% mAP@0.5:0.95** on 3 unseen test matches, `8.3 ms/f`, 18.3 MB) selected as default primary, plus `YOLO11m @ 768` (**67.8% Val mAP**, `+4.4%` Test Recall, 38.6 MB) selectable live in the UI and CLI.
   - **Tracking & Refinement (`src/tracking/spatial_role_refiner.py`):** Couples **BoT-SORT / ByteTrack** with:
     - **`ShotBoundaryDetector`** — frame-to-frame HSV histogram correlation camera-cut detector (`3` broadcast cuts cleanly isolated).
     - **Hybrid Deep Appearance ReID** — 576-dim L2-normalized `MobileNetV3-Small` torso embeddings + 128-bin HSV jersey histograms relinking fragmented IDs across occlusions and pans.
     - **Pitch-Geometry Disambiguation & EMA** — resolves visually identical `Striker` vs. `Non-Striker` batters using foot-point proximity to `Wicketkeeper` and bowler-end `Umpire`, smoothed via track-level EMA ($\alpha = 0.30$), cutting role-flip instability by **`-67.2%`** (`7.45% → 2.44%`).
   - **Stumps Detector + ICC 2D Pitch Homography & Ball Trail (`src/detection/ball_pitch_tracker.py`):** Uses fine-tuned `weights/stumps_ball_yolo11n.pt` + HSV pitch segmentation to fit a 4-point perspective homography (`cv2.getPerspectiveTransform`) into canonical ICC pitch meters (`3.05 m × 20.12 m`), geometrically checking ICC wide guidelines (`|x| > 0.89 m`) and tracking fast white/red ball trajectories.

2. **4-Branch Multi-Cue Cricket Activity / Delivery Outcome Ensemble (`src/activity/`)**
   - **Branch 1a (`R(2+1)D-18`):** Kinetics-400 fine-tuned 3D CNN trained with **Focal Cross-Entropy Loss** ($\gamma=1.5$), **Balanced `WeightedRandomSampler`**, and **3-Crop Temporal TTA** — reaches **78.8% test accuracy / 0.761 Macro-F1** on 52 unseen clips, raising unseen `Leg Bye` recall from **`0.0% → 50.0%`** (`0.571` F1).
   - **Branch 1b (`ConvNeXt-Tiny + BiGRU + Temporal Attention`):** Regularized with Clip Mixup (`p=0.45`), `dropout=0.50`, and `weight_decay=5e-2` — reaches **69.2% test accuracy / 0.667 Macro-F1** (`+0.089` Macro-F1 gain), lifting the `80/20` Audio-Visual Ensemble to **78.8% Acc / 0.742 Macro-F1**.
   - **Branch 2 (`YOLO11n-pose` + `UmpirePoseMLP`):** 61-dim scale-invariant biomechanical gesture classifier (**84.9% test accuracy / 0.790 Macro-F1**, 100% `Leg Bye` signal precision).
   - **Branch 3 (`CricketAudioCNN`):** Compact 0.87 MB 64-bin Log-Mel spectrogram CNN via PyAV + `torchaudio` (**68.8% test acc / 0.472 Macro-F1**, 100% `Boundary` recall, 100% `Leg Bye` precision; auto-bypassed on silent clips).
   - **End-to-End 3-Modality Streaming Benchmark (9 real match clips):** Lifts streaming clip accuracy from **`88.9%` (`8/9`, Video-Only)** → **`100.0%` (`9/9`, Video + Audio + Umpire Pose)**.

3. **Interactive FastAPI Web Studio, Live ONNX Edge Runtime, Docker & CI**
   - **Live Analyzer:** Drag-and-drop MP4 upload or **YouTube URL Direct Trimmer** (`POST /api/analyze-url`), live **MJPEG frame preview** (`GET /api/jobs/{id}/stream`), dynamic model & **PyTorch vs. Live ONNX Runtime Edge** engine selector (`GET /api/models`), seekable probability timeline, **Clickable Delivery Event Log**, **2D Field Spatial Heatmap & Ball Path**, **Highlights Auto-Cutter** (`GET /api/{jobs|demos}/{id}/highlights`), and **One-Click Per-Video Match Analytics PDF Reports** (`GET /api/{jobs|demos}/{id}/report.pdf`).
   - **Compare Models (`POST /api/compare`):** Side-by-side dual video player benchmarking Config A vs. Config B (detector, backbone, or PyTorch vs. ONNX Runtime).
   - **Over Scorecard (`POST /api/over-scorecard`):** Batch-analyzes 1–12 deliveries into a ball-by-ball over scorecard (`WD`, `LB`, `4/6`, `•`) plus a stitched Full-Over H.264 Reel.
   - **ONNX FP32 + INT8 Edge Export (`scripts/export_edge.py`):** **2.24×–11.6×** CPU latency speedup with FP32 ONNX (`YOLO11s` at `47.1 ms/f`, >20 FPS CPU-only) and **3.8×–4.0× weight compression** with INT8 (`R(2+1)D-18: 119.4 → 30.0 MB`, `YOLO11s: 36.1 → 9.4 MB`).

---

## 2. Processed Demo Outputs (Held-Out Test Scenarios)

![Qualitative Demo Overlays](reports/figures/qualitative_demo_frames.png)

| Scenario | Processed Video (H.264 MP4) | Per-Frame Structured Annotations | Predicted Outcome |
| :--- | :--- | :--- | :--- |
| **Wide** | [`outputs/videos/wide_demo.mp4`](outputs/videos/wide_demo.mp4) | [`wide_demo.json`](outputs/annotations/wide_demo.json) / [`.csv`](outputs/annotations/wide_demo.csv) | **Wide** (97.6% peak) |
| **Leg Bye** | [`outputs/videos/leg_bye_demo.mp4`](outputs/videos/leg_bye_demo.mp4) | [`leg_bye_demo.json`](outputs/annotations/leg_bye_demo.json) / [`.csv`](outputs/annotations/leg_bye_demo.csv) | **Leg Bye** (64.0% peak) |
| **Boundary (Four)** | [`outputs/videos/boundary_four_demo.mp4`](outputs/videos/boundary_four_demo.mp4) | [`boundary_four_demo.json`](outputs/annotations/boundary_four_demo.json) / [`.csv`](outputs/annotations/boundary_four_demo.csv) | **Boundary** (71.3% peak) |
| **Boundary (Six)** | [`outputs/videos/boundary_six_demo.mp4`](outputs/videos/boundary_six_demo.mp4) | [`boundary_six_demo.json`](outputs/annotations/boundary_six_demo.json) / [`.csv`](outputs/annotations/boundary_six_demo.csv) | **Boundary** (92.1% peak) |

- **JSON schema:** Top-level metadata (`fps`, `resolution`, `processing_fps`, `models_used`, `reid_relinks`, `shot_cuts_detected`, `stage_ms_per_frame`, `video_summary`) + `frames[]` (`frame_idx`, `timestamp_sec`, `activity`, `ball_pos`, `ball_pitch_meters`, `ball_outside_wide`, `homography_valid`, `players[]`).
- **CSV schema:** Flattened tabular rows (`frame_idx, timestamp_sec, activity_label, activity_conf, event_triggered, cue_source, track_id, player_role, role_conf, x1, y1, x2, y2`).

---

## 3. Dataset Sources, Annotation Methodology & Anti-Leakage Splits

### External Data Sources & Attribution
1. **Cricket Videos of Legal, Wide, LBW and No Balls (Kaggle)** — Shujaan Azhar (`https://www.kaggle.com/datasets/shujaanazhar/cricket-videos-of-legal-wide-lbw-and-no-balls`): 239 short delivery MP4s (852×480 @ 25 FPS). Canonicalized by stripping upstream `*_mirr.mp4` suffixes so mirrored pairs never leak across Train/Val/Test, and stripped all mirrors from Val/Test.
2. **Sample Cricket Video Clips (Kaggle)** — Sourav Kumar Nag (`https://www.kaggle.com/datasets/souravkumarnag/sample-cricket-video-clips`): 35 broadcast match highlight & over clips spanning IPL, ICC WC 2019, WT20, and international Test/ODI matches — partitioned strictly by **match ID** for player detection and sliced into 4.5 s clips for `Boundary` / `Wide` activity classification.
3. **Public Cricket Match & Umpire Signal Clips (YouTube)** — Complete video IDs, titles, uploaders, durations, and URLs are logged programmatically in [`data/splits/youtube_sources_manifest.json`](data/splits/youtube_sources_manifest.json). Covers broadcast `Leg Bye` sequences, official umpire hand signals (Wide, Leg Bye, Four, Six), and HD boundaries. Video-game and off-topic footage were audited and purged prior to dataset creation.

### Annotation & Data Hygiene Pipeline
- **5-Class Player Detection (`scripts/build_player_dataset.py` + `scripts/clean_player_labels.py`):** Match-disjoint frames filtered by field-turf ratio (`>= 25%`), proposed via pretrained `YOLO11l` (`person` + `bat`), scored via batched **CLIP ViT-B/32** (`openai/clip-vit-base-patch32`), verified with `YOLO11n-pose` crouching hip-knee ratios for `Wicketkeeper`, and disambiguated via pitch geometry (`Striker` near WK, `Non-Striker` near bowler-end `Umpire`). Post-QA cleaning (`clean_player_labels.py`) removed 25 false crouching-outfielder `Wicketkeeper` boxes and IoU > 0.78 duplicates (QA sheet: [`reports/figures/dataset_qa_player_roles.png`](reports/figures/dataset_qa_player_roles.png)).
- **4-Class Activity & Umpire Pose (`scripts/build_activity_dataset.py`):** 4.5 s clips preserving AAC audio tracks (`data/splits/activity_splits.csv`), plus 61-dim normalized umpire pose vectors (`YOLO11n-pose`) with visual-QA gesture gating ([`reports/figures/dataset_qa_umpire_poses.png`](reports/figures/dataset_qa_umpire_poses.png)).

### Leakage-Free Train / Validation / Held-Out Test Splits

| Dataset Component | Train | Validation | Held-Out Test | Anti-Leakage Split Unit |
| :--- | :---: | :---: | :---: | :--- |
| **Player Detection (5 Roles)** (`player_detection_splits.json`) | 642 imgs (3,149 boxes) | 158 imgs (801 boxes) | 103 imgs (527 boxes) | Match ID / Delivery Group (3 unseen test matches) |
| **Activity Video Clips (4 Classes)** (`activity_splits.csv`) | 276 clips (`51` LB) | 46 clips (`6` LB) | 52 clips (`12` LB) | Canonical Match / Clip Group (No Mirrors in Val/Test) |
| **Umpire Pose Signals (61-dim)** | 596 frames | 121 frames | 132 frames | Contiguous Temporal Blocks w/ Boundary Gap |
| **Audio Log-Mel Clips (Non-Silent)** | 138 clips | 27 clips | 32 clips | Inherited from Canonical Video Split |

---

## 4. Setup & Installation

Tested on **Windows 11 & Linux (Docker)** with **Python 3.12**, **NVIDIA GeForce RTX 4050 (6 GB VRAM)**, PyTorch 2.7 (CUDA 11.8 / CPU), and ONNX Runtime 1.32. All 8 trained checkpoints (`< 60 MB` each) are bundled in [`weights/`](weights/) — no separate download required.

```bash
git clone https://github.com/a-n-u-p-a-m/Edgefleet.git
cd Edgefleet

python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

# Install PyTorch (CUDA 11.8; or omit --index-url / use /whl/cpu for CPU-only)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt
```

---

## 5. Execution Commands

### A. Launch Interactive FastAPI Web Studio (Local or Docker)
```bash
# Option 1: Local Uvicorn
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000

# Option 2: One-Command Docker Compose (CPU default; add --build-arg TORCH_INDEX=.../cu118 for GPU)
docker compose up --build
```
- **Web Studio UI:** `http://127.0.0.1:8000` (Tabs: *Live Analyzer*, *Compare Models*, *Over Scorecard*, *Benchmarks & Ablations*)
- **OpenAPI / Swagger Docs:** `http://127.0.0.1:8000/docs`
- **Key REST Endpoints:** `GET /api/health`, `GET /api/models`, `GET /api/demos`, `POST /api/analyze`, `POST /api/analyze-url`, `GET /api/jobs/{id}/stream` (MJPEG live preview), `GET /api/{jobs|demos}/{id}/highlights`, `GET /api/{jobs|demos}/{id}/report.pdf`, `POST /api/compare`, `POST /api/over-scorecard`, `GET /api/metrics`.

### B. Single-Command CLI Inference (Custom Model & ONNX Edge Selection)
```bash
python scripts/run_inference.py \
  --video path/to/cricket_clip.mp4 \
  --player-detector player_role_yolo11s.pt \
  --imgsz 640 \
  --tracker botsort \
  --activity-model ensemble \
  --backend pytorch \
  --output-video outputs/videos/custom_annotated.mp4 \
  --output-json outputs/annotations/custom.json \
  --output-csv outputs/annotations/custom.csv
```
*(Pass `--backend onnx` for live ONNX Runtime CPU Edge execution, or `--player-detector player_role_yolo11m.pt --imgsz 768` for high-recall mode.)*

### C. Run Automated Tests & ONNX Edge Benchmarks
```bash
# Fast CPU-safe unit & FastAPI schema test suite (GitHub Actions CI)
pytest -v tests/

# Full end-to-end GPU + Live ONNX Runtime FastAPI integration suite
python scripts/test_fastapi_app.py

# Export all 4 models to ONNX FP32 + INT8 & benchmark latencies
python scripts/export_edge.py
```

### D. Reproduce Full Data Prep, Training, Ablations & PDF Report
```bash
python scripts/build_player_dataset.py
python scripts/clean_player_labels.py
python scripts/build_activity_dataset.py

python scripts/train_detector.py --epochs 50 --batch 16 --imgsz 640
python scripts/train_ball_stumps.py
python scripts/train_activity.py --branch both --arch r2plus1d_18 --epochs 20
python scripts/train_activity.py --branch video --arch convnext_bigru --epochs 15
python scripts/train_audio_branch.py

python scripts/evaluate_ensemble.py
python scripts/evaluate_pose_fusion.py
python scripts/select_and_run_demos.py
python scripts/evaluate.py
python scripts/export_report_pdf.py
```

---

## 6. Evaluation Results & Controlled Ablations

![Model Upgrade Ablations](reports/figures/model_upgrade_ablations.png)
![Edge ONNX Benchmark](reports/figures/edge_onnx_benchmark.png)

| Module / Experiment | Held-Out Test Performance | Key Notes |
| :--- | :---: | :--- |
| **Player Detector (`YOLO11s @ 640`)** | **59.1% mAP@0.5** / **53.2% mAP@0.5:0.95** | Primary detector (`8.3 ms/f`, 18.3 MB) |
| **Player Detector (`YOLO11m @ 768`)** | 56.3% mAP@0.5 (Val: 67.8%, Recall **+4.4%**) | Selectable high-recall option (38.6 MB) |
| **Tracking (Deep ReID + Shot-Cut + Spatial)** | **-67.2% role flips** (`7.45% → 2.44%`) | `130` spatial adj., `5` ReID relinks, `3` cuts |
| **Activity — `R(2+1)D-18` (Focal + TTA)** | **78.8% Acc / 0.761 Macro-F1** (52 clips) | **Unseen `Leg Bye` recall `0% → 50.0%`** (6/12) |
| **Activity — `ConvNeXt-BiGRU` (Focal+Mixup)** | **69.2% Acc / 0.667 Macro-F1** (52 clips) | `+0.089` Macro-F1 via Mixup + WD |
| **Activity — Video Ensemble (80/20)** | **75.0% Acc / 0.712 Macro-F1** (52 clips) | `+0.064` Macro-F1 vs 60/40 blend |
| **Activity — Audio-Visual Ensemble (+15% Aud)** | **78.8% Acc / 0.742 Macro-F1** (52 clips) | 100% Normal recall, 93.8% Boundary recall |
| **Activity — `UmpirePoseMLP` (Branch 2)** | **84.9% Acc / 0.790 Macro-F1** (132 poses) | **100% precision** on `Leg Bye` umpire signal |
| **Activity — `CricketAudioCNN` (Branch 3)** | **68.8% Acc / 0.472 Macro-F1** (32 audio) | 100% `Boundary` recall, 100% `Leg Bye` prec |
| **3-Modality Streaming Bench (9 real clips)** | **`88.9%` (Video) → `100.0%` (V+A+Pose)** | 9/9 real match deliveries classified correctly |
| **ONNX Edge Export (FP32 + INT8)** | **2.24×–11.6× FP32 CPU · 4× INT8 size cut** | `YOLO11s`: `47.1 ms` FP32 / `9.4 MB` INT8; `R(2+1)D`: `30.0 MB` INT8 |

See [`TECHNICAL_REPORT.pdf`](TECHNICAL_REPORT.pdf) for complete confusion matrices, latency breakdowns, iterative refinements, assumptions, and production roadmap.

---

## 7. Repository Structure

```text
Edgefleet/
├── app/                     # FastAPI REST backend (main.py) & zero-build Studio UI (static/index.html)
├── src/                     # Core library: pipeline, detection (stumps/ball/homography), tracking (Deep ReID),
│                            # activity (video/pose/audio/fusion), inference (ONNX backend), visualization (HUD/highlights/PDF)
├── scripts/                 # Data prep, training, ablations, ONNX export, PDF generator, CLI & API tests
├── configs/                 # YAML configs for detector, activity classifier, and runtime pipeline
├── weights/                 # 8 bundled trained PyTorch/YOLO checkpoints (all < 60 MB)
├── outputs/                 # Rendered held-out H.264 demo MP4s & per-frame JSON/CSV annotations
├── reports/                 # Evaluation metrics JSONs & publication figures
├── data/splits/             # Exact train/val/test split manifests & YouTube source attribution JSON
├── tests/                   # CPU-safe pytest unit & FastAPI schema regression suite
├── .github/workflows/ci.yml # Automated GitHub Actions CI workflow
├── Dockerfile / docker-compose.yml
├── TECHNICAL_REPORT.pdf     # 4-page formal technical report
└── README.md                # Unified project, dataset, usage & benchmark documentation
```

---

## 8. Acknowledgements
- **Datasets:** Shujaan Azhar (*Cricket Videos of Legal, Wide, LBW and No Balls*, Kaggle), Sourav Kumar Nag (*Sample Cricket Video Clips*, Kaggle), and public cricket match/umpire clips logged in [`data/splits/youtube_sources_manifest.json`](data/splits/youtube_sources_manifest.json).
- **Models & Libraries:** Ultralytics (`YOLO11`, `YOLO11-pose`, BoT-SORT, ByteTrack), PyTorch / Torchvision / Torchaudio (`R(2+1)D-18`, `MobileNetV3-Small`, Log-Mel Spectrograms), `timm` (`ConvNeXt-Tiny`), OpenAI CLIP (`openai/clip-vit-base-patch32`), Roboflow `supervision`, ONNX / ONNX Runtime, FastAPI, Uvicorn, OpenCV, PyAV, `yt-dlp`, and FFmpeg (`imageio-ffmpeg`).
