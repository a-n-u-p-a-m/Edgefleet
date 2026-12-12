# Codebase Architecture & Deep-Dive Explanation

This document provides a complete, module-by-module engineering walkthrough of the **EdgeFleet.AI Cricket Computer Vision System** — covering repository organization, core source modules, tensor shapes, fusion math, data/training scripts, FastAPI backend, frontend UI, Docker packaging, and ONNX edge export.

---

## 1. Repository Map

```text
Edgefleet_CV/
├── app/                                 # Full-stack FastAPI Web Studio
│   ├── main.py                          # REST API, async GPU job queue, streaming, compare & highlights
│   └── static/index.html                # Dark-mode HTML5/Canvas UI (Analyzer, Compare, Benchmarks)
├── configs/                             # Centralized YAML hyperparameters & runtime configs
│   ├── player_detection.yaml            # 5-class YOLO taxonomy & detector training defaults
│   ├── activity_classifier.yaml         # Video, Pose & Late-Fusion thresholds
│   └── pipeline.yaml                    # Inference model paths, tracker settings, HUD colors
├── src/                                 # Reusable core Python library
│   ├── pipeline.py                      # Unified CricketAnalyticsPipeline orchestrator
│   ├── inference/
│   │   └── onnx_backend.py              # Live ONNX Runtime Edge inference backend (all 4 exported graphs)
│   ├── detection/
│   │   └── ball_pitch_tracker.py        # YOLO11n stumps/ball + ICC 2D pitch homography & wide-line verifier
│   ├── tracking/
│   │   └── spatial_role_refiner.py      # Shot-cut detector, Deep+HSV ReID, pitch-geometry & EMA smoother
│   ├── activity/
│   │   ├── video_model.py               # R(2+1)D-18, Swin3D-T, ConvNeXt-BiGRU + DualBranchActivityFusion
│   │   ├── umpire_pose.py               # 61-dim biomechanical pose extractor + UmpirePoseMLP
│   │   └── audio_branch.py              # PyAV + Torchaudio Log-Mel Spectrogram extractor + CricketAudioCNN
│   └── visualization/
│       ├── renderer.py                  # Responsive Supervision/OpenCV HUD, stump/metric overlays & H.264
│       ├── highlights.py                # Event interval extractor & FFmpeg highlight reel stitcher
│       └── match_report.py              # One-click 1-page Match Analytics PDF report generator
├── tests/
│   └── test_core_pipeline.py            # Fast CPU-safe pytest unit & FastAPI schema regression suite
├── .github/workflows/ci.yml             # GitHub Actions CI (compileall + pytest)
├── scripts/                             # Reproducible data, training, evaluation, export & test CLIs
│   ├── download_kaggle_datasets.py      # Anonymous public Kaggle dataset downloader (kagglehub)
│   ├── fetch_legbye_and_umpire_clips.py # Public YouTube clip discovery & attribution manifest logger
│   ├── build_player_dataset.py          # Match-disjoint 5-role foundation-assisted labeler + QA sheet
│   ├── clean_player_labels.py           # Post-QA spatial consistency cleaner for outfield WK boxes
│   ├── build_activity_dataset.py        # Anti-leakage clip slicer (with audio) + Umpire Pose builder
│   ├── train_detector.py                # Fine-tunes YOLO11s / YOLO11m & evaluates unseen test mAP
│   ├── train_activity.py                # Trains UmpirePoseMLP & video backbones (Focal + Oversampling + TTA)
│   ├── train_audio_branch.py            # Trains CricketAudioCNN on extracted Log-Mel spectrograms
│   ├── evaluate_ensemble.py             # 3-Crop TTA 4-way activity ablation evaluator
│   ├── evaluate_pose_fusion.py          # End-to-end 3-modality (Video + Audio + Pose) benchmark
│   ├── select_and_run_demos.py          # Generates held-out MP4 demos, JSON/CSV & qualitative collage
│   ├── evaluate.py                      # Generates all evaluation plots & tracking stability ablation
│   ├── export_edge.py                   # Exports 4 models to ONNX & benchmarks PyTorch vs ORT vs CUDA
│   ├── export_report_pdf.py             # Renders 4-page publication TECHNICAL_REPORT.pdf
│   ├── run_inference.py                 # Single-command CLI inference with custom model overrides
│   └── test_fastapi_app.py              # Automated end-to-end FastAPI integration test suite
├── data/                                # Data documentation & exact train/val/test split manifests
├── weights/                             # Bundled trained PyTorch checkpoints (all < 60 MB)
├── outputs/                             # Rendered held-out H.264 demo MP4s & per-frame JSON/CSV files
├── reports/                             # Evaluation JSON metrics & publication figures
├── Dockerfile / docker-compose.yml      # Reproducible container deployment
├── README.md / DEMO_GUIDE.md            # Project overview & interactive demo user manual
└── TECHNICAL_REPORT.md / .pdf           # Formal technical report
```

---

## 2. Core Library Walkthrough (`src/`)

### 2.1 `src/pipeline.py` — Unified End-to-End Orchestrator
`CricketAnalyticsPipeline` is the single entry point invoked by the CLI (`scripts/run_inference.py`), the demo generator (`scripts/select_and_run_demos.py`), and the FastAPI server (`app/main.py`).

- **Initialization (`__init__`)**:
  - Reads `configs/pipeline.yaml` and `configs/activity_classifier.yaml`.
  - Loads and caches the default YOLO player detector into `self._detector_cache` (allowing zero-overhead hot-switching between `player_role_yolo11s.pt`, `player_role_yolo11m.pt`, or any custom `.pt` via `get_detector()`).
  - Loads `YOLO11n-pose` + `UmpirePoseMLP` (Branch 2), primary `R(2+1)D-18` (Branch 1a), optional `ConvNeXt-BiGRU` ensemble partner (Branch 1b), and optional `CricketAudioCNN` (Branch 3). Note that FP16 video checkpoints are automatically cast back to FP32 on load (`{k: v.float() ...}`) for universal GPU/CPU compatibility.
- **Per-Video Execution (`process_video`)**:
  1. **Audio Pre-Pass:** If `enable_audio=True`, `_infer_audio_clip()` extracts a mono 16 kHz Log-Mel spectrogram `(1, 1, 64, 282)` via PyAV and runs `CricketAudioCNN` once per clip (returns `None` on silent videos).
  2. **Frame Loop (`for frame_idx in video`)**:
     - Appends `frame_bgr` to a rolling `deque` buffer (~3 seconds of frames).
     - **Detect + Track:** Runs `active_detector.track(..., persist=True, tracker=f"{tracker_name}.yaml")` with BoT-SORT or ByteTrack.
     - **Refinement & ReID:** Passes raw detections + `frame_bgr` into `SpatialTemporalRoleRefiner.update()`.
     - **Ball & Pitch Corridor:** Calls `BallTrailTracker.update(frame_bgr, players)` to obtain `BallPitchState(ball_trail, pitch_polygon, ball_outside_wide_corridor)`.
     - **Umpire Pose Branch:** Whenever an `Umpire` track has `confidence >= 0.55`, crops a padded region around the umpire, runs `YOLO11n-pose`, computes the 61-dim feature vector, and classifies it with `UmpirePoseMLP`.
     - **Sliding-Window Activity Fusion:** Every `stride=4` frames (once buffer warms up to `>= 8` frames, preventing frame-0 false triggers), uniformly samples `T=16` frames from the buffer, resizes & normalizes to `(1, 3, 16, 160, 160)`, runs the selected video mode (`ensemble`, `r2plus1d_18`, or `convnext_bigru`), blends 15% audio probabilities when present, and passes `(video_probs, pose_probs)` into `DualBranchActivityFusion.update()`.
     - **Rendering & Logging:** Renders HUD overlays onto `vis_frame`, writes to a temporary MP4, and appends structured per-frame dicts for JSON and flattened rows for CSV.
  3. **Post-Pass:** Transcodes raw OpenCV `mp4v` output into universally browser-playable H.264 (`libx264`, `yuv420p`, `+faststart`), computes dominant event summary & stage latency breakdown, and writes JSON & CSV files.

---

### 2.2 `src/tracking/spatial_role_refiner.py` — Shot Cuts, Deep ReID & Pitch Geometry
Addresses the three hardest real-world cricket tracking failures:

1. **`ShotBoundaryDetector`**:
   - Resizes each frame to `160×90`, computes a normalized 16×8 Hue-Saturation histogram, and measures correlation against the previous frame (`cv2.HISTCMP_CORREL`).
   - Correlation `< 0.62` triggers a hard camera cut (`shot_cut_count += 1`), alerting the ReID linker to relax spatial distance gating and rely primarily on deep appearance embeddings.
2. **Hybrid Deep + HSV Appearance ReID (`_resolve_canonical_id`)**:
   - **Deep Encoder (`_get_deep_reid_encoder`)**: Lazy singleton `MobileNetV3-Small` truncated before the classification head, producing L2-normalized **576-dim** person embeddings from `64×128` RGB crops (refreshed every 5 frames per active track for negligible latency).
   - **HSV Jersey Histogram (`_extract_torso_hist`)**: L2-normalized **128-dim** H-S histogram of the central torso (`20%–80%` width, `18%–62%` height) capturing jersey & pad color.
   - When BoT-SORT spawns a new `raw_tid`, it matches against inactive gallery tracks seen within `reid_max_age = 35` frames sharing a compatible role group using:
     $$\text{score} = (0.60 \cdot \text{sim}_{\text{deep}} + 0.40 \cdot \text{sim}_{\text{hsv}}) - w_{\text{dist}} \cdot d_{\text{norm}}$$
     where $w_{\text{dist}} = 0.10$ right after a shot cut and $0.45$ during continuous shots. Matches exceeding `0.78` relink to the canonical `track_id`.
3. **Geometric Pitch Context Disambiguation (`update` Stage 1)**:
   - Uses bottom-center foot coordinates (`_bbox_foot`) to approximate ground contact.
   - When ≥2 batters and a `Wicketkeeper` are visible, the batter closest to the `Wicketkeeper` receives a `+0.35` probability boost to `Striker`; the batter farthest from the `Wicketkeeper` (and/or within `0.14` frame diagonals of the bowler-end `Umpire`) receives a boost to `Non-Striker`.
4. **Track-Level EMA Smoother (`update` Stage 2)**:
   - Maintains a per-track probability vector $\mathbf{p}_t = 0.30\,\mathbf{p}_{\text{curr}} + 0.70\,\mathbf{p}_{t-1}$, cutting frame-to-frame role flips by **67.2%**.

---

### 2.3 `src/detection/ball_pitch_tracker.py` & `src/inference/onnx_backend.py`
- **`PitchHomographyEstimator`**: Solves a 4-point perspective transform (`cv2.getPerspectiveTransform`) from the detected broadcast pitch quad (refined by learned `weights/stumps_ball_yolo11n.pt` stump anchors) into canonical ICC metric pitch coordinates (`width = 3.05 m`, `length = 20.12 m`), mapping both player foot-points and ball coordinates into meters and enforcing exact ICC `|x_m| > 0.89 m` wide-line rules.
- **`BallTrailTracker`**: Combines optional `YOLO11n` stump/ball detections with inter-frame grayscale differencing masked outside player boxes, white/red ball HSV masks, circularity filtering (`>= 0.42`), and proximity tracking.
- **`OnnxEdgeBackend` (`src/inference/onnx_backend.py`)**: Wraps `onnxruntime.InferenceSession` across all 4 exported ONNX models (`player_role_yolo11s.onnx`, `activity_video_r2plus1d.onnx`, `umpire_pose_mlp.onnx`, `activity_audio_cnn.onnx`), auto-exporting if missing and selectable live via `inference_backend="onnx"` in the UI, Compare Mode, and CLI (`--backend onnx`).

---

### 2.4 `src/activity/video_model.py` — Multi-Architecture Video Models & Fusion
- **`CricketVideoClassifier`**: Unified PyTorch wrapper supporting:
  - `r2plus1d_18`: Kinetics-400 factorized 3D CNN `(B, 3, 16, 160, 160) -> (B, 4)`.
  - `swin3d_t`: Kinetics-400 Video Swin Transformer Tiny.
  - `convnext_bigru` (`ConvNeXtBiGRU`): Extracts per-frame 768-dim features via `convnext_tiny.fb_in22k_ft_in1k`, passes the `(B, 16, 768)` sequence through a 2-layer bidirectional GRU (`hidden=256` per direction → 512-dim), aggregates timesteps with learned `TemporalAttentionPool`, and classifies via LayerNorm + Dropout + Linear.
  - `set_backbone_trainable(stage)`: Implements clean 2-stage fine-tuning (`head_only` warmup → `partial` unfreezing of top blocks/stages to fit 6 GB VRAM without overfitting).
- **`DualBranchActivityFusion`**:
  - Fuses video probabilities $P_{\text{video}}$ with umpire pose probabilities $P_{\text{pose}}$ via confidence-gated late fusion: when a non-Normal umpire gesture exceeds `0.65`, applies $P_{\text{fused}} = (1 - \alpha_t) P_{\text{video}} + \alpha_t P_{\text{pose}}$ ($\alpha_t = 0.45$); otherwise applies mild `0.90 / 0.10` regularization.
  - Smooths via temporal EMA ($\alpha = 0.35$) and applies 2-window hysteresis persistence before setting `event_triggered=True`.

---

### 2.5 `src/activity/umpire_pose.py` — 61-Dim Biomechanical Feature Extractor
- **`extract_umpire_pose_features(keypoints_xyc)`**:
  - Input: `(17, 3)` COCO keypoints `[x, y, conf]` from `YOLO11n-pose`.
  - Centers all coordinates at mid-torso (mean of shoulders & hips) and divides by `max(torso_height, shoulder_width)` for complete translation & camera-zoom invariance (`51` normalized values).
  - Appends **10 explicit domain-engineered biomechanical descriptors**: left/right elbow angles, left/right shoulder abduction angles, left/right wrist elevation relative to shoulders, horizontal wrist span (`Wide`), knee-lift vertical difference (`Leg Bye`), minimum wrist-to-knee distance (`Leg Bye`), and mean upper-body confidence → **61-dim vector**.
- **`UmpirePoseMLP`**: Compact `61 → 128 → 128 → 64 → 4` MLP with BatchNorm1d, GELU, and Dropout (`0.30`), weighing only **0.14 MB**.

---

### 2.6 `src/activity/audio_branch.py` — Audio-Visual Spectral CNN
- **`extract_log_mel_from_video()`**: Uses `PyAV` (`av`) to decode mono 16 kHz audio directly from MP4 containers (zero external OS codec dependencies), pads/center-crops to 4.5s (`72,000` samples), computes 64-bin Log-Mel spectrograms (`n_fft=512, hop=256`) via `torchaudio`, and z-normalizes. Returns `None` cleanly on silent clips.
- **`CricketAudioCNN`**: Lightweight 3-block 2D ConvNet (`1 → 32 → 64 → 128` channels + `AdaptiveAvgPool2d((2, 4))` + 2-layer head, **0.87 MB**) capturing high-frequency bat-on-ball transients and rising crowd-roar energy.

---

### 2.7 `src/visualization/renderer.py` & `highlights.py`
- **`CricketOverlayRenderer`**: Combines `supervision.RoundBoxAnnotator` & `LabelAnnotator` with custom responsive OpenCV overlays scaled by `ui_scale = clip(min(w/1280, h/720), 0.58, 1.05)`: perspective pitch corridor + wide guidelines, glowing ball trail, umpire skeleton, semi-transparent Activity HUD with live probability bars, Role Legend, and non-overlapping Event Alert Banner.
- **`transcode_to_h264()`**: Invokes bundled `imageio-ffmpeg` static binary with `-c:v libx264 -pix_fmt yuv420p -movflags +faststart` so every MP4 plays natively in Chrome, Edge, Safari, and GitHub.
- **`build_highlight_reel()` (`highlights.py`)**: Scans per-frame JSON for contiguous non-Normal event spans, pads ±0.6s, merges gaps ≤1.2s, slices each segment, and concatenates them via FFmpeg into a single H.264 highlight reel.
- **`build_match_report_pdf()` (`match_report.py`)**: Extracts 3 keyframe snapshots (Opening, Peak Event, Closing), plots an inline probability timeline + 2D role occupancy & ball-path map, and renders a 1-page executive Match Analytics PDF report served via `/api/{jobs|demos}/{id}/report.pdf`.

---

## 3. Data & Training Pipeline (`scripts/`)

| Script | Responsibility & Key Engineering Details |
| :--- | :--- |
| `build_player_dataset.py` | Enforces **strict match-level Train/Val/Test partitioning first**, filters field views (`grass_ratio >= 0.25`), runs `YOLO11l` + batched `CLIP ViT-B/32` + `YOLO11n-pose` crouch checks + pitch geometry, and generates a 4×4 QA contact sheet. |
| `clean_player_labels.py` | Post-QA spatial consistency filter reassigning isolated small crouching outfielders (`Wicketkeeper` with no nearby batter) to `Other Person` and removing duplicate IoU > 0.78 boxes. |
| `build_activity_dataset.py` | Canonicalizes Kaggle filenames (`_mirr` stripped) so mirrored pairs never leak into Val/Test; slices 4.5s clips with preserved AAC audio (`64k`); extracts 61-dim umpire pose features via fast sequential `cap.grab()` with visual-QA gesture gating. |
| `train_detector.py` | Fine-tunes `YOLO11s` or `YOLO11m` with AdamW + cosine LR + FP16 AMP + `close_mosaic=10`, resolving absolute dataset paths automatically and saving held-out test metrics JSON. |
| `train_activity.py` | Trains `UmpirePoseMLP` (with keypoint Gaussian jitter) and 2-stage video backbones (`r2plus1d_18` / `convnext_bigru`) using **Balanced `WeightedRandomSampler` + class-weighted `FocalCrossEntropyLoss` ($\gamma=1.5$)** and **3-Crop Temporal TTA** at evaluation (`[0..85%], [0..100%], [15..100%]`). |
| `train_audio_branch.py` | Trains `CricketAudioCNN` with SpecAugment (random time shifts + frequency/time masking) on the exact canonical video splits. |
| `evaluate_ensemble.py` | Runs 3-Crop TTA 4-way held-out ablation (`R(2+1)D-18` vs `ConvNeXt-BiGRU` vs `Video Ensemble` vs `Audio-Visual Ensemble`). |
| `evaluate_pose_fusion.py` | Runs end-to-end streaming 3-modality benchmark (`Video-Only` vs `Video+Audio` vs `Video+Audio+UmpirePose`) across real umpire-signal & match clips. |
| `export_edge.py` | Exports `YOLO11s`, `R(2+1)D-18`, `UmpirePoseMLP`, and `CricketAudioCNN` to ONNX opset 17, verifies numerical parity (`max_abs_diff`), and charts PyTorch CPU vs ONNX Runtime CPU vs CUDA FP16 latencies. |
| `evaluate.py` & `export_report_pdf.py` | Computes tracking/ReID role-flip ablations, renders all publication matplotlib/seaborn figures, and prints `TECHNICAL_REPORT.pdf` via headless Chromium/Edge. |

---

## 4. Full-Stack FastAPI Web Application (`app/`)

- **Concurrency & GPU Safety (`app/main.py`)**:
  - Uses a thread-safe lazy singleton `get_pipeline()` guarded by `threading.Lock()` and a `ThreadPoolExecutor(max_workers=1)` job queue so concurrent uploads serialize safely on a single 6 GB GPU without CUDA OOM.
  - All long-running operations (`/api/analyze`, `/api/analyze-url`, `/api/compare`) return a `job_id` / `cmp_id` immediately, stream live annotated frames via MJPEG (`GET /api/jobs/{id}/stream` & `/preview.jpg`), and report live frame progress via polling endpoints.
  - Static directory mounts expose `/figures/*` and `/static/*`; `FileResponse` automatically serves HTTP `206 Partial Content` byte ranges for instant video seeking.
  - Security hygiene: `player_detector` inputs are sanitized via `Path(name).name` and validated strictly inside `weights/` to prevent path traversal.
- **Zero-Build Frontend (`app/static/index.html`)**:
  - Single-file responsive dark-mode studio (zero Node/webpack build step!) with 3 tabs:
    1. **Live Analyzer:** File upload & YouTube URL trimmer toggle, dynamic `/api/models` dropdowns (including live `PyTorch` vs. `ONNX Runtime` engine selection), live MJPEG preview while processing, 4 instant presets, HTML5 `<video>` synced to a clickable `<canvas>` probability timeline, **Clickable Delivery Event Log**, **2D Field Presence Heatmap & Ball Path Canvas**, live per-frame tracked player table, Active Model pills, and `📄 PDF Report / ✂ Highlights / MP4 / JSON / CSV` downloads.
    2. **Compare Models:** Side-by-side Config A vs Config B dual video player (supporting detector, activity backbone, and PyTorch vs. ONNX Runtime engine comparisons).
    3. **Over Scorecard:** Multi-delivery batch analyzer (`POST /api/over-scorecard`) for 1–12 deliveries producing ball-by-ball pills (`WD`, `LB`, `4/6`, `•`), aggregated counts, per-ball playback, and a combined FFmpeg full-over highlight reel.
    4. **Benchmarks & Ablations:** Dynamically fetches `/api/metrics` and renders all test tables + high-DPI evaluation figures.

---

## 5. Configuration & Deployment Files

- **`configs/player_detection.yaml` / `activity_classifier.yaml` / `pipeline.yaml`**: Single source of truth for class IDs, training schedules, model weight paths, fusion weights, tracker selection, and HUD hex color palettes.
- **`Dockerfile` & `docker-compose.yml`**: Reproducible Python 3.12 container with FFmpeg, OpenCV system libs, CUDA PyTorch, bundled weights, healthcheck (`GET /api/health`), and optional NVIDIA GPU passthrough block.
