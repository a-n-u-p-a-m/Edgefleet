# Technical Report: Cricket Match Activity Tagging & Player Role Analytics

**Project:** EdgeFleet.AI Computer Vision Assessment  
**Hardware Platform:** NVIDIA GeForce RTX 4050 Laptop GPU (6 GB VRAM), Python 3.12, PyTorch 2.7 (CUDA 11.8)

---

## 1. Executive Summary

This report presents the architecture, dataset engineering, fine-tuning methodology, controlled ablations, and FastAPI web deployment of an end-to-end computer vision system for cricket match analytics. Given raw match footage, the unified pipeline (`src/pipeline.py`) simultaneously:

1. **Detects, classifies, and persistently tracks individuals** across 5 roles (`Striker`, `Non-Striker`, `Umpire`, `Wicketkeeper`, `Other Person`) via a fine-tuned **`YOLO11s`** detector, **BoT-SORT** tracker, and custom **`SpatialTemporalRoleRefiner`** with **HSV Torso Appearance ReID relinking** and a **Ball Trajectory Trail** detector.
2. **Classifies delivery outcomes** (`Wide`, `Leg Bye`, `Boundary`, `Normal`) using a **4-Branch Multi-Cue Ensemble** fusing a 3D CNN (**`R(2+1)D-18`**), a 2D+Recurrent Attention model (**`ConvNeXt-Tiny + BiGRU`**), a biomechanical **Umpire Pose MLP** (`YOLO11n-pose`), and a **Log-Mel Audio Spectral CNN** (`CricketAudioCNN`).
3. **Delivers broadcast-style H.264 MP4 overlays, per-frame JSON/CSV annotations, and an interactive FastAPI + HTML5 Web Application** (`app/main.py`) with async GPU job processing, live probability timeline seeking, and Swagger API documentation (`/docs`).

---

## 2. System Architecture & Modeling Decisions

1. **Player Detection & Empirical Model Selection (`YOLO11s @ 640` vs. `YOLO11m @ 768`):**
   - We trained both `YOLO11s` (`imgsz=640`, 9.4M params, 18.3 MB) and `YOLO11m` (`imgsz=768`, 20.0M params, 38.6 MB) after cleaning 25 noisy outfield crouching `Wicketkeeper` labels (`scripts/clean_player_labels.py`).
   - While `YOLO11m @ 768` raised validation mAP@0.5 to **67.8%** and test recall by **+4.4%**, `YOLO11s @ 640` achieved higher overall unseen-match test mAP (**59.1% vs. 56.3%**) at **2.4× faster inference** (`8.3 ms/f` vs. `19.8 ms/f`), avoiding mild match-specific overfitting. We therefore selected `YOLO11s` as our production detector.
2. **Spatial-Temporal Role Refiner + Appearance ReID (`src/tracking/spatial_role_refiner.py`):**
   - **Pitch-Geometry Disambiguation:** Resolves visually identical `Striker` vs. `Non-Striker` batters by measuring foot-point proximity to the detected `Wicketkeeper` (striker end) and bowler-end `Umpire` (non-striker end), smoothed via track-level EMA ($\alpha=0.30$).
   - **Appearance ReID Linker:** Extracts normalized 128-bin HSV torso histograms to relink newly spawned BoT-SORT track IDs back to lost canonical identities within 25 frames, cutting track fragmentation across occlusions and pans.
3. **Multi-Cue Activity Ensemble (`src/activity/`):**
   - **Branch 1a (`R(2+1)D-18`):** Factorized 2D+1D 3D CNN pretrained on Kinetics-400 (16-frame clips, 160×160, FP16 AMP).
   - **Branch 1b (`ConvNeXt-Tiny + 2-Layer BiGRU + Temporal Attention`):** Complementary spatial-semantic + recurrent temporal backbone (`val_macro_f1 = 0.704`).
   - **Branch 2 (`YOLO11n-pose` + `UmpirePoseMLP`):** 61-dim scale-invariant skeletal + biomechanical features (shoulder abduction, wrist span, knee-lift asymmetry, wrist-to-knee distance) targeting horizontal-arms `Wide`, raised-knee `Leg Bye`, and `Boundary` signals.
   - **Branch 3 (`CricketAudioCNN`):** Compact 0.87 MB 2D ConvNet over 64-bin Log-Mel spectrograms (via PyAV + `torchaudio`), automatically bypassed on silent footage and fused at 15% weight when audio is present.
4. **Ball Trajectory Trail (`src/detection/ball_pitch_tracker.py`):** Frame-differencing + white/red ball HSV + circularity filter outside player masks renders a live trajectory tail on broadcast footage.

---

## 3. Dataset Curation & Anti-Leakage Protocol

Full attribution and manifests are in [`data/DATA_DOCUMENTATION.md`](data/DATA_DOCUMENTATION.md) and `data/splits/`.

| Dataset Component | Train | Val | Held-Out Test | Leakage-Free Splitting Unit |
| :--- | :---: | :---: | :---: | :--- |
| **Player Detection (5 Roles)** | 642 imgs (3,149 boxes) | 158 imgs (801 boxes) | 103 imgs (527 boxes) | Match ID / Delivery Group |
| **Activity Video Clips (4 Classes)** | 261 clips | 56 clips | 45 clips | Canonical Match / Clip Group (No Mirrors in Val/Test) |
| **Umpire Pose Signals (4 Classes)** | 596 frames | 121 frames | 132 frames | Contiguous Temporal Blocks w/ Gap |
| **Audio Log-Mel Clips (Non-Silent)** | 123 clips | 37 clips | 25 clips | Inherited from Canonical Video Split |

*Key Data Hygiene Fixes:* (1) Stripped `_mirr` suffixes from the upstream Kaggle delivery dataset so mirrored copies never crossed into Validation/Test; (2) filtered video-game clips from public YouTube searches; (3) removed 25 false crouching-outfielder `Wicketkeeper` labels in train/val; (4) preserved AAC audio tracks for audio-visual training.

---

## 4. Quantitative Evaluation & Ablation Studies

### 4.1 Player Detector Comparison (3 Unseen Test Matches, 527 Instances)

| Model Configuration | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 | Inference | Selected |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`YOLO11s @ 640`** | **0.567** | 0.516 | **0.591** | **0.532** | **8.3 ms/f** | **Yes (Primary)** |
| `YOLO11m @ 768` (Cleaned) | 0.495 | **0.559** | 0.563 | 0.514 | 19.8 ms/f | Ablation |

*Selected `YOLO11s` Per-Class Test AP@0.5:* `Other Person` **0.732**, `Umpire` **0.625**, `Wicketkeeper` **0.610**, `Non-Striker` **0.526**, `Striker` **0.460**.

### 4.2 Tracking Stability & Appearance ReID Ablation (1,558 Transitions)

| Configuration | Unique Tracks | Mean Track Len | Role Flips | Flip Rate | Spatial Adj. | ReID Relinks |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Raw `YOLO11s` + BoT-SORT | 91 | 18.05 f | 116 | 7.45% | 0 | 0 |
| **+ Spatial Refiner + Appearance ReID** | **85** | **19.33 f** | **38** | **2.44% (-67.2%)** | **130** | **6** |

### 4.3 Multi-Cue Activity Classification Ablation (45 Held-Out Unseen Clips)

| Model / Fusion Stage | Test Acc | Macro-F1 | Normal F1 | Wide F1 | Boundary F1 | Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| Branch 1a: `R(2+1)D-18` Alone | 75.6% | 0.610 | 0.971 | 0.700 | 0.769 | 100% Wide Recall |
| Branch 1b: `ConvNeXt-BiGRU` Alone | 73.3% | 0.611 | **1.000** | **0.800** | 0.645 | Val Macro-F1: 0.704 |
| **Video Ensemble (60% R2+1D + 40% ConvNeXt)** | 75.6% | 0.617 | **1.000** | 0.700 | 0.769 | Beats both single models |
| **Audio-Visual Ensemble (+15% Log-Mel CNN)** | **80.0%** | **0.648** | **1.000** | 0.737 | **0.857** | **+4.4% Acc, +8.8% Boundary F1** |
| Branch 2: `UmpirePoseMLP` (132 Test Poses) | **84.9%** | **0.790** | 0.888 | 0.842 | 0.762 | **100% Leg Bye signal precision** |
| Branch 3: `CricketAudioCNN` Alone (25 Audio Clips) | 64.0% | 0.349 | — | 0.500 | **0.897** | 92.9% audio-only Boundary precision |

![Model Upgrade Ablations](reports/figures/model_upgrade_ablations.png)
![Activity Confusion Matrices](reports/figures/activity_confusion_matrices.png)

*Insight:* Audio-only `CricketAudioCNN` achieves **0.897 Boundary F1** purely from bat-crack + crowd-roar acoustics, lifting overall ensemble accuracy by **+4.4%** on unseen clips. Meanwhile, `Leg Bye` remains the hardest purely visual class on unseen match styles (`0.0` clip-level recall when the held-out group differs visually from training matches), directly reinforcing why combining scene dynamics with `UmpirePoseMLP` (100% `Leg Bye` gesture precision) is essential.

---

## 5. FastAPI Web Application Deployment (`app/`)

To make the system immediately interactive for reviewers and operators, we wrapped the unified pipeline in a production-style FastAPI service (`app/main.py`) with a zero-build HTML5/Canvas frontend (`app/static/index.html`):
- **REST Endpoints:** `GET /api/health`, `GET /api/demos`, `POST /api/analyze` (async background worker queue), `GET /api/jobs/{job_id}` (live frame progress polling), HTTP Range MP4 streaming (`/video`), per-frame JSON/CSV downloads, `/api/metrics`, and auto-generated Swagger docs (`/docs`).
- **Interactive UI:** Drag-and-drop upload, 4 one-click held-out presets, runtime parameter sliders/toggles (confidence, spatial refiner, ReID, ensemble, audio, ball trail), synchronized Canvas probability timeline (click to seek), and live per-frame tracked player table.
- **Verification:** Automated integration suite (`scripts/test_fastapi_app.py`) passes across all endpoints including live GPU upload inference.

---

## 6. Iterative Improvements, Limitations & Future Work

- **Completed Iterations:** (1) Canonical mirrored-clip anti-leakage grouping; (2) Visual QA gating fix on side-profile `Leg Bye` umpire poses; (3) Frame-0 pose warmup guard; (4) Responsive multi-resolution HUD + FFmpeg H.264 encoding; (5) Outfield `Wicketkeeper` label cleaning + `YOLO11m @ 768` ablation; (6) HSV Appearance ReID track relinking; (7) `ConvNeXt-BiGRU` + `CricketAudioCNN` multi-cue ensemble (+4.4% test accuracy); (8) Ball trajectory trail & FastAPI web studio.
- **Remaining Limitations & Future Work:** (1) Expanding real broadcast `Leg Bye` match diversity (100+ distinct matches) is the #1 lever to raise unseen `Leg Bye` video recall; (2) adding a dedicated high-FPS ball/stumps model (TrackNet) + 2D pitch homography will enable geometric wide-line verification; (3) upgrading ReID from HSV histograms to deep OSNet embeddings will persist IDs even across hard broadcast camera cuts.
