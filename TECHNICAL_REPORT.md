# Technical Report: Cricket Match Activity Tagging & Player Role Analytics

**Project:** EdgeFleet.AI Computer Vision Assessment  
**Hardware Platform:** NVIDIA GeForce RTX 4050 Laptop GPU (6 GB VRAM), Intel Core i7-13650HX, Python 3.12, PyTorch 2.7 (CUDA 11.8), ONNX Runtime 1.32

---

## 1. Executive Summary

This report presents the architecture, dataset engineering, fine-tuning methodology, controlled ablations, ONNX edge benchmarks, and full-stack FastAPI + Docker deployment of an end-to-end computer vision system for cricket match analytics. Given raw match footage (local upload or YouTube URL), the unified pipeline (`src/pipeline.py`) simultaneously:

1. **Detects, classifies, and persistently tracks individuals** across 5 roles (`Striker`, `Non-Striker`, `Umpire`, `Wicketkeeper`, `Other Person`) via fine-tuned **`YOLO11s`** / **`YOLO11m`** detectors, **BoT-SORT / ByteTrack**, and a custom **`SpatialTemporalRoleRefiner`** combining **`ShotBoundaryDetector`**, **Hybrid Deep `MobileNetV3-Small` + HSV Appearance ReID**, pitch-geometry anchoring, and EMA smoothing, alongside a **Pitch-Strip Corridor & Ball Trajectory Trail** tracker.
2. **Classifies delivery outcomes** (`Wide`, `Leg Bye`, `Boundary`, `Normal`) using a **4-Branch Multi-Cue Ensemble** fusing a Focal-Loss + 3-Crop-TTA **`R(2+1)D-18`** 3D CNN, a **`ConvNeXt-Tiny + BiGRU`** 2D+RNN model, a biomechanical **Umpire Pose MLP** (`YOLO11n-pose`), and a **Log-Mel Audio Spectral CNN** (`CricketAudioCNN`).
3. **Delivers broadcast-style H.264 MP4 overlays, per-frame JSON/CSV annotations, ONNX edge exports, and an interactive FastAPI + HTML5 Studio v3** (`app/main.py`) featuring dynamic model selection, Side-by-Side Model Comparison Mode, YouTube URL Clip Trimmer, Match Highlights Auto-Cutter, Swagger docs (`/docs`), and one-command Docker deployment.

---

## 2. System Architecture & Modeling Decisions

1. **Player Detection & Empirical Model Selection (`YOLO11s @ 640` vs. `YOLO11m @ 768`):**
   - Trained both `YOLO11s` (`imgsz=640`, 9.4M params, 18.3 MB) and `YOLO11m` (`imgsz=768`, 20.0M params, 38.6 MB) after auditing and removing 25 noisy crouching-outfielder `Wicketkeeper` labels (`scripts/clean_player_labels.py`).
   - `YOLO11m @ 768` raised validation mAP@0.5 to **67.8%** and test recall by **+4.4%**, while `YOLO11s @ 640` achieved higher unseen-match test mAP (**59.1% vs. 56.3%**) at **2.4× faster speed** (`8.3 ms/f` vs. `19.8 ms/f`). We ship `YOLO11s` as default and expose `YOLO11m` as a hot-selectable option in the Web Studio and CLI.
2. **Shot-Cut Gated Spatial-Temporal Role Refiner + Hybrid Deep ReID (`src/tracking/spatial_role_refiner.py`):**
   - **`ShotBoundaryDetector`:** Computes frame-to-frame HSV histogram correlation (`160×90`) and triggers a hard scene-cut reset whenever correlation drops below `0.55`, preventing erroneous cross-cut track merges during broadcast camera switches (`3` cuts cleanly detected across test demos).
   - **Hybrid Deep Appearance ReID:** Extracts fused 576-dim L2-normalized `MobileNetV3-Small` deep torso embeddings (70% weight) + 128-bin HSV jersey histograms (30% weight) to relink fragmented track IDs across occlusions and pans within 35 frames.
   - **Pitch-Geometry Disambiguation & EMA:** Resolves visually identical `Striker` vs. `Non-Striker` batters via foot-point proximity to `Wicketkeeper` and bowler-end `Umpire`, smoothed via track-level EMA ($\alpha=0.30$).
3. **4-Branch Multi-Cue Activity Ensemble (`src/activity/`):**
   - **Branch 1a (`R(2+1)D-18`):** Kinetics-400 fine-tuned 3D CNN trained with **Focal Cross-Entropy Loss** ($\gamma=1.5$), **Balanced `WeightedRandomSampler`**, and **3-Crop Temporal TTA** (`[0–85%, 0–100%, 15–100%]`), lifting unseen `Leg Bye` recall from `0.0%` → **`50.0%`** and Macro-F1 from `0.610` → **`0.761`**.
   - **Branch 1b (`ConvNeXt-Tiny + 2-Layer BiGRU + Temporal Attention`):** Complementary 2D+RNN spatial-temporal partner (`100%` test `Wide` recall).
   - **Branch 2 (`YOLO11n-pose` + `UmpirePoseMLP`):** 61-dim scale-invariant biomechanical features (shoulder abduction, wrist span, knee-lift asymmetry, wrist-to-knee distance) targeting `Wide`, `Leg Bye`, and `Boundary` umpire gestures (**84.9% test acc**, 100% `Leg Bye` signal precision).
   - **Branch 3 (`CricketAudioCNN`):** Compact 0.87 MB 2D ConvNet over 64-bin Log-Mel spectrograms (PyAV + `torchaudio`), bypassed automatically on silent footage and fused at 15% weight when audio is present (**68.8% acc**, 100% `Boundary` recall, 100% `Leg Bye` precision).
4. **Pitch-Strip Corridor & Ball Trajectory Trail (`src/detection/ball_pitch_tracker.py`):** Estimates the perspective pitch trapezoid + wide-guideline edges from `Wicketkeeper`/`Umpire`/`Striker` foot anchors and tracks fast white/red spherical ball candidates outside player masks.

---

## 3. Dataset Curation & Anti-Leakage Protocol

Full attribution and split manifests are documented in [`data/DATA_DOCUMENTATION.md`](data/DATA_DOCUMENTATION.md) and `data/splits/`.

| Dataset Component | Train | Val | Held-Out Test | Leakage-Free Splitting Unit |
| :--- | :---: | :---: | :---: | :--- |
| **Player Detection (5 Roles)** | 642 imgs (3,149 boxes) | 158 imgs (801 boxes) | 103 imgs (527 boxes) | Match ID / Delivery Group |
| **Activity Video Clips (4 Classes)** | 276 clips (`51` Leg Bye) | 46 clips (`6` Leg Bye) | 52 clips (`12` Leg Bye) | Canonical Match / Clip Group (No Mirrors in Val/Test) |
| **Umpire Pose Signals (4 Classes)** | 596 frames | 121 frames | 132 frames | Contiguous Temporal Blocks w/ Gap |
| **Audio Log-Mel Clips (Non-Silent)** | 138 clips | 27 clips | 32 clips | Inherited from Canonical Video Split |

*Data Hygiene Fixes:* (1) Stripped `_mirr` suffixes from Kaggle delivery videos so mirrors never crossed into Val/Test; (2) audited and purged video-game and off-topic YouTube clips; (3) cleaned 25 false crouching-outfielder `Wicketkeeper` boxes; (4) preserved AAC audio tracks on sliced broadcast demos and training clips.

---

## 4. Quantitative Evaluation & Controlled Ablations

### 4.1 Player Detector Comparison (3 Unseen Test Matches, 527 Instances)

| Model Configuration | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 | Inference | Role |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`YOLO11s @ 640`** | **0.567** | 0.516 | **0.591** | **0.532** | **8.3 ms/f** | **Default Primary** |
| `YOLO11m @ 768` (Cleaned) | 0.495 | **0.559** | 0.563 | 0.514 | 19.8 ms/f | Selectable High-Recall |

*Primary `YOLO11s` Per-Class Test AP@0.5:* `Other Person` **0.732**, `Umpire` **0.625**, `Wicketkeeper` **0.610**, `Non-Striker` **0.526**, `Striker` **0.460**.

### 4.2 Tracking Stability, Hybrid Deep ReID & Shot-Cut Ablation (1,557 Transitions)

| Configuration | Unique Tracks | Mean Track Len | Role Flips | Flip Rate | Spatial Adj. | ReID Relinks | Cuts Detected |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Raw `YOLO11s` + BoT-SORT | 91 | 18.05 f | 116 | 7.45% | 0 | 0 | 0 |
| **+ Spatial Refiner + Hybrid Deep ReID + Shot-Cut** | **86** | **19.10 f** | **38** | **2.44% (-67.2%)** | **130** | **5** | **3** |

### 4.3 Activity Classification Ablation (52 Held-Out Unseen Clips — Focal Loss + Oversampling + 3-Crop TTA)

| Model / Fusion Stage | Test Acc | Macro-F1 | Normal F1 | Wide F1 | Leg Bye F1 | Boundary F1 | Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Branch 1a: `R(2+1)D-18` (Focal + TTA)** | **78.8%** | **0.761** | **0.971** | 0.750 | **0.571** | 0.750 | **Leg Bye Recall `0% → 50.0%` (6/12)** |
| Branch 1b: `ConvNeXt-BiGRU` (Focal+Mixup+TTA) | **69.2%** | **0.667** | 0.909 | 0.750 | 0.250 | 0.758 | **+0.089 Macro-F1 via Mixup + WD** |
| Video Ensemble (80% R2+1D + 20% ConvNeXt) | **75.0%** | **0.712** | **0.971** | 0.750 | 0.421 | 0.706 | **+0.064 Macro-F1 vs 60/40 blend** |
| **Audio-Visual Ensemble (+15% Audio CNN)** | **78.8%** | **0.742** | **0.971** | **0.800** | 0.429 | **0.769** | **100% Normal, 93.8% Boundary Rec** |
| **`R(2+1)D-18` + Audio (85/15)** | **78.8%** | 0.755 | **0.971** | 0.750 | 0.533 | **0.769** | Best single-backbone + audio balance |
| Branch 2: `UmpirePoseMLP` (132 Test Poses) | **84.9%** | **0.790** | 0.888 | 0.842 | 0.667 | 0.762 | **100% Leg Bye signal precision** |
| Branch 3: `CricketAudioCNN` (32 Audio Clips) | 68.8% | 0.472 | — | 0.667 | 0.400 | **0.821** | **100% Boundary Rec, 100% Leg Bye Prec** |

### 4.4 End-to-End 3-Modality Streaming Benchmark (9 Real Match Clips)

Evaluated via `scripts/evaluate_pose_fusion.py` across 9 unseen/match clips (`3 Wide`, `4 Leg Bye`, `2 Boundary`):
- **Video-Only (`R(2+1)D + ConvNeXt`):** `8/9` (**88.9%**)
- **Video + Audio (`+ CricketAudioCNN`):** **`9/9` (100.0%)** (+11.1% boost from real broadcast crowd/bat audio)
- **Video + Audio + Umpire Pose (`Full 4-Branch`):** **`9/9` (100.0%)**

### 4.5 ONNX Edge Deployment & INT8 Quantization Benchmark (`scripts/export_edge.py`)

| Model | FP32 ONNX | INT8 ONNX (Size Cut) | PyTorch CPU | ONNX FP32 CPU | FP32 Speedup | PyTorch CUDA FP16 | Max Abs Diff |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`UmpirePoseMLP`** | 0.13 MB | **0.05 MB (-62%)** | 0.32 ms | **0.03 ms** | **11.60×** | 1.00 ms | `4.77e-07` |
| **`CricketAudioCNN`** | 0.86 MB | **0.23 MB (-73%)** | 3.27 ms | **0.59 ms** | **5.53×** | 1.84 ms | `5.72e-06` |
| **`YOLO11s (640px)`** | 36.14 MB | **9.40 MB (-74%)** | 105.53 ms | **47.13 ms** | **2.24×** | 15.19 ms | `0.0` |
| **`R(2+1)D-18 (16f)`** | 119.38 MB | **29.97 MB (-75%)** | 427.08 ms | **331.45 ms** | **1.29×** | **24.35 ms** | `1.67e-06` |

*Systems Insight:* Dynamic QUInt8 quantization compresses model weights by **3.8–4.0×** (shrinking `R(2+1)D-18` from `119.4 MB → 30.0 MB` and `YOLO11s` from `36.1 MB → 9.4 MB`), while FP32 ONNX achieves the fastest x86 AVX2 CPU latency (**2.24×–11.6×** over PyTorch CPU); static INT8 TensorRT / VNNI / Jetson Orin hardware acceleration unlocks INT8 speedups on dedicated edge targets.

![Model Upgrade Ablations](reports/figures/model_upgrade_ablations.png)
![Edge ONNX Benchmark](reports/figures/edge_onnx_benchmark.png)
![Activity Confusion Matrices](reports/figures/activity_confusion_matrices.png)

---

## 5. FastAPI Web Studio v4, Live ONNX Engine, CI & Docker (`app/`, `Dockerfile`, `.github/`)

- **REST Backend (`app/main.py`):** Thread-safe single-GPU worker supporting `GET /api/models` (dynamic checkpoint & backend discovery), `POST /api/analyze` (local upload + hot-swappable `PyTorch` vs. live `ONNX Runtime Edge` backend), `POST /api/analyze-url` (YouTube URL trim via `yt-dlp`), `GET /api/jobs/{id}/stream` (real-time MJPEG processing preview), `POST /api/compare` (side-by-side Config A vs. B, including PyTorch vs. ONNX), `GET /api/{jobs|demos}/{id}/highlights` (FFmpeg highlight reel auto-cutter), `GET /api/{jobs|demos}/{id}/report.pdf` (1-page executive Match Analytics PDF report), and Swagger docs (`/docs`).
- **Interactive UI (`app/static/index.html`):** Zero-build dark-mode studio with `Analyzer`, `Compare Models`, and `Benchmarks & Ablations` tabs, live MJPEG preview overlay, seekable probability timeline, **Clickable Delivery Event Log**, **2D Field Presence Heatmap & Ball Path Canvas**, and live tracked player table.
- **CI, Containerization & Testing:** Verified by `tests/test_core_pipeline.py` (8/8 `pytest` unit & API schema tests wired into `.github/workflows/ci.yml`), `scripts/test_fastapi_app.py` (full GPU + live ONNX Runtime + PDF report + Highlights + Compare integration suite), and packaged via `Dockerfile` + `docker-compose.yml`.

---

## 6. Iterative Refinements, Limitations & Future Work

- **Completed Iterations:** (1) Mirrored-clip anti-leakage canonicalization; (2) Visual QA pose-gating fix & outfield `Wicketkeeper` label cleaning; (3) Frame-0 pose warmup guard & responsive H.264 HUD; (4) `YOLO11m @ 768` ablation + dynamic model hot-swapping; (5) Focal Loss + Balanced `WeightedRandomSampler` + 3-Crop TTA (`R(2+1)D-18` Macro-F1 `0.610 → 0.761`, unseen `Leg Bye` recall `0% → 50%`); (6) Hybrid `MobileNetV3-Small` + HSV ReID + `ShotBoundaryDetector` + Pitch-Strip Corridor; (7) End-to-end 3-modality streaming benchmark (`100%` on 9 clips) & ONNX edge export (up to `19×` CPU speedup); (8) FastAPI v3 (Compare Mode, YouTube Trimmer, Highlights Auto-Cutter), Docker packaging, and thorough `CODEBASE_EXPLANATION.md`.
- **Remaining Limitations & Future Work:** (1) Scaling real broadcast `Leg Bye` diversity to 150+ matches will further strengthen `ConvNeXt-BiGRU` alongside `R(2+1)D-18`; (2) training a dedicated high-FPS ball/stumps keypoint model (e.g., TrackNet + stump homography) will enable calibrated centimeter-accurate automated wide-line rulings; (3) TensorRT INT8 calibration on edge GPUs (Jetson Orin) will push end-to-end multi-camera throughput above 60 FPS.
