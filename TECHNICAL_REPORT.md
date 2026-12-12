# Technical Report: Cricket Match Activity Tagging & Player Role Analytics

**Project:** EdgeFleet.AI Computer Vision Assessment  
**Hardware Platform:** NVIDIA GeForce RTX 4050 Laptop GPU (6 GB VRAM), Python 3.12, PyTorch 2.7 (CUDA 11.8)

---

## 1. Executive Summary

This report details the architecture, dataset engineering, modeling decisions, quantitative evaluation, and iterative refinements of an integrated computer vision system for automated cricket match understanding. Given raw broadcast cricket video, the pipeline simultaneously:

1. **Detects, classifies, and persistently tracks on-field individuals** into 5 roles (`Striker`, `Non-Striker`, `Umpire`, `Wicketkeeper`, `Other Person`) using a fine-tuned **`YOLO11s`** detector, **BoT-SORT** tracker, and a custom **`SpatialTemporalRoleRefiner`**.
2. **Classifies delivery outcomes / match activities** (`Wide`, `Leg Bye`, `Boundary`, and `Normal`) from temporal video frame sequences using a **Dual-Branch Activity Classifier** fusing a Kinetics-400 fine-tuned **`R(2+1)D-18`** 3D CNN with a **`YOLO11n-pose` + `UmpirePoseMLP`** gesture classifier.
3. **Renders broadcast-style H.264 MP4 overlays** and exports **per-frame structured JSON and CSV annotation files** at near real-time speeds (~28–43 FPS on a 6 GB laptop GPU).

---

## 2. System Architecture

```mermaid
flowchart TD
    A["Input Cricket Video (MP4)"] --> B["Frame Decoder (OpenCV)"]
    
    subgraph P1["Pipeline A: Player Detection, Roles & Tracking"]
        B --> C["Fine-Tuned YOLO11s (5 Roles)"]
        C --> D["BoT-SORT Tracker (Persistent Track IDs + GMC)"]
        D --> E["SpatialTemporalRoleRefiner (WK/Umpire Geometry + Track EMA)"]
    end

    subgraph P2["Pipeline B: Dual-Branch Activity Classifier"]
        B --> F["Sliding Window Buffer (T=16 Frames, Stride=4)"]
        F --> G["Branch 1: Fine-Tuned R(2+1)D-18 (Spatio-Temporal Clip Probabilities)"]
        E --> H["Tracked Umpire Crop Extractor"]
        H --> I["Branch 2: YOLO11n-pose -> 61-dim Features -> UmpirePoseMLP"]
        G --> J["DualBranchActivityFusion (Confidence-Gated Late Fusion + EMA + Hysteresis)"]
        I --> J
    end

    E --> K["Unified Per-Frame State Merger"]
    J --> K
    K --> L["Responsive Supervision + OpenCV HUD -> H.264 MP4"]
    K --> M["Structured Annotation Exporter -> Per-Frame JSON & CSV"]
```

### Key Architectural Decisions

1. **Why Fine-Tune `YOLO11s` + BoT-SORT + `SpatialTemporalRoleRefiner`?**
   - **Compact Accuracy-Speed Trade-Off:** `YOLO11s` (~9.4M parameters, 18.3 MB weights) runs at **8.3 ms/frame** on the RTX 4050 while delivering tight box localization (`mAP@0.5:0.95 = 0.532`).
   - **Camera-Pan Robustness:** Cricket broadcasts pan rapidly from pitch view to outfield chases. **BoT-SORT** incorporates Global Motion Compensation (GMC) to reduce track fragmentation during pans.
   - **Solving Visual Ambiguity Between `Striker` and `Non-Striker`:** Both batters wear identical team jerseys, helmets, white pads, and carry bats, making single-crop appearance classification inherently ambiguous. Our `SpatialTemporalRoleRefiner` (`src/tracking/spatial_role_refiner.py`) exploits pitch structure: when a `Wicketkeeper` and/or `Umpire` are visible in the frame, the batter whose ground-contact foot point is nearest the `Wicketkeeper` receives a probability boost toward `Striker`, while the batter at the opposite pitch end / adjacent to the bowler-end `Umpire` receives a boost toward `Non-Striker`. Track-level Exponential Moving Average (EMA, $\alpha = 0.30$) then locks role identities across frames.

2. **Why a Dual-Branch Activity Classifier (`R(2+1)D-18` + `UmpirePoseMLP`)?**
   - **Complementary Cues:** Cricket outcomes manifest both in **scene dynamics** (wide delivery trajectory, ball crossing the boundary rope, batters running after pad impact) and in **explicit umpire signals** (horizontal arms = `Wide`, raised knee + hand tap = `Leg Bye`, arm sweep / both arms raised = `Boundary`).
   - **Adding a 4th `Normal` Class:** Training strictly on `{Wide, Leg Bye, Boundary}` forces false event triggers during idle frames or standard dot deliveries. Including `Normal` enables clean event gating and interval localization.
   - **Factorized 3D Convolutions for 6 GB VRAM:** `R(2+1)D-18` decomposes 3D convolutions into spatial 2D + temporal 1D blocks, fitting `T=16, 160x160` clips comfortably in 6 GB VRAM under FP16 AMP + gradient accumulation (`batch_size=4 x 4 = 16`), with FP16 checkpoint serialization keeping weights compact at **59.8 MB**.
   - **Scale-Invariant Biomechanical Pose Vector (61 dims):** Rather than feeding raw pixel crops to a CNN for umpire gestures, `src/activity/umpire_pose.py` extracts 17 COCO keypoints via `YOLO11n-pose`, normalizes coordinates by torso center and height/shoulder scale (51 features), and appends **10 explicit domain-specific geometric descriptors**: left/right elbow flexion, left/right shoulder abduction angles, wrist elevation relative to shoulders, horizontal wrist span (`Wide`), knee-lift vertical asymmetry (`Leg Bye`), minimum wrist-to-knee distance (`Leg Bye`), and upper-body keypoint confidence.
   - **Confidence-Gated Late Fusion + Hysteresis:** Branch 2 only shifts Branch 1's prediction ($\alpha_t = 0.45$) when an `Umpire` is tracked (`conf >= 0.55`), the video buffer has warmed up (`>= 8` frames), and a non-neutral signal exceeds `0.65` confidence. EMA smoothing ($\alpha = 0.35$) plus 2-window minimum persistence suppresses transient spikes.

---

## 3. Dataset Strategy, Annotation Methodology & Anti-Leakage Splits

Full source attribution and exact split manifests are stored in [`data/DATA_DOCUMENTATION.md`](data/DATA_DOCUMENTATION.md) and `data/splits/`.

### 3.1 Sources & Data Hygiene
- **Kaggle — *Cricket Videos of Legal, Wide, LBW and No Balls*** (Shujaan Azhar): 239 delivery clips (852×480 @ 25 FPS). **Critical hygiene fix:** upstream splits contained horizontally mirrored pairs (`*_mirr.mp4`) leaking across train and test. We canonicalized filenames by stripping `_mirr`, grouped pairs under shared canonical IDs, and excluded all mirrored clips from Validation and Test splits.
- **Kaggle — *Sample Cricket Video Clips*** (Sourav Kumar Nag): 35 international & franchise broadcast match highlight reels (IPL 2020, ICC WC 2019, ICC WT20 2016, Border-Gavaskar 2020–21, Road Safety World Series, MCG 2008). Used for multi-match player detection frames and dedicated `Boundary` / `Wide` delivery slicing.
- **Public Cricket Match & Umpire Signal Clips (YouTube):** 22 verified real-cricket clips (logged in `data/splits/youtube_sources_manifest.json`) covering `Leg Bye` deliveries (e.g., PSL Karachi Kings vs Multan Sultans, international leg-bye runs), official umpire signal demonstrations, and modern HD boundaries. Automated + manual filtering removed video-game footage (*Real Cricket 22*, *Cricket 26*) and off-class clips before training.

### 3.2 Multi-Cue Foundation-Assisted Labeling for Player Roles (`scripts/build_player_dataset.py`)
To build a domain-matched 5-class dataset without noisy community relabeling gaps:
1. **Strict Match-Disjoint Partitioning First:** Source matches were assigned to Train (7 matches), Validation (2 unseen matches: *KKR vs RCB*, *IND vs WI WT20 2016*), and Test (3 unseen matches: *ENG vs NZ WC 2019 Final Over*, *MCG 2008*, *Zaheer 4 Sixes*) **before** frame sampling—guaranteeing zero cross-match leakage.
2. **Field-View Filtering:** HSV grass/pitch coverage (`>= 25%`) removes scorecards and studio replays.
3. **Teacher Ensemble:** Pretrained `YOLO11l` proposes high-recall person and bat boxes; batched **CLIP ViT-B/32** classifies padded crops into coarse roles; COCO bat overlap boosts Batter scores; `YOLO11n-pose` verifies crouching thigh/torso compression for `Wicketkeeper`; broadcast pitch geometry resolves `Striker` vs `Non-Striker` under cricket cardinality constraints (≤1 WK, ≤2 Umpires, ≤2 Batters).
4. **Visual QA Contact Sheet:** Audited visually (`reports/figures/dataset_qa_player_roles.png`) prior to student fine-tuning.

| Dataset | Train | Val | Held-Out Test | Splitting Unit |
| :--- | :---: | :---: | :---: | :--- |
| **Player Detection (5 Roles)** | 642 imgs (3,149 boxes) | 158 imgs (801 boxes) | 103 imgs (527 boxes) | Match / Delivery Group |
| **Activity Video Clips (Branch 1)** | 248 clips | 61 clips | 45 clips | Canonical Match / Clip Group |
| **Umpire Pose Signals (Branch 2)** | 596 frames | 121 frames | 132 frames | Contiguous Temporal Blocks w/ Gap |

---

## 4. Training Methodology

### 4.1 Player Role Detector (`scripts/train_detector.py`)
- **Base Weights:** `yolo11s.pt` (COCO pretrained), output head replaced (`nc=5`).
- **Schedule:** 50 epochs, `imgsz=640`, `batch=16`, `AdamW` (`lr0=1e-3`, cosine decay to `lrf=0.01`), FP16 AMP, mosaic augmentation disabled in final 10 epochs (`close_mosaic=10`), Albumentations blur/CLAHE/color jitter. Total runtime: **9m 05s** on RTX 4050.

### 4.2 Dual-Branch Activity Classifier (`scripts/train_activity.py`)
- **Branch 2 (`UmpirePoseMLP`):** 3-layer MLP (`61 -> 128 -> 128 -> 64 -> 4`) with BatchNorm, GELU, Dropout (`0.30`), inverse-frequency class weights, label smoothing (`0.05`), and Gaussian keypoint jitter augmentation (`sigma=0.025`). Trained 60 epochs with AdamW + cosine schedule (<10 seconds).
- **Branch 1 (`R(2+1)D-18`):** 2-stage transfer learning on Kinetics-400 weights:
  - *Stage 1 (Epochs 1–5):* Freeze backbone, warm up classification head (`lr=1e-3`). Validation Macro-F1 rose from `0.056` → `0.387`.
  - *Stage 2 (Epochs 6–30):* Unfreeze `layer3`, `layer4`, and `fc` (`lr=1e-4`, cosine schedule, class-weighted Cross-Entropy with label smoothing `0.1`, clip-consistent random temporal sub-crop, spatial crop, horizontal flip, brightness/contrast jitter). Validation Macro-F1 jumped immediately to **`0.672`** (best checkpoint at Epoch 18). Total runtime: **8m 27s** on RTX 4050.

![Activity Training Curves](reports/figures/activity_training_curves.png)

---

## 5. Evaluation Results & Ablation Studies

### 5.1 Player Detection & Role Classification (Held-Out Unseen Matches)

| Player Role | Precision | Recall | AP@0.5 | AP@0.5:0.95 | Test Instances |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Striker** | 0.454 | 0.372 | **0.460** | 0.414 | 78 |
| **Non-Striker** | 0.454 | 0.483 | **0.526** | 0.475 | 60 |
| **Umpire** | 0.587 | 0.566 | **0.625** | 0.569 | 53 |
| **Wicketkeeper** | 0.684 | 0.525 | **0.610** | 0.563 | 66 |
| **Other Person** | 0.658 | 0.633 | **0.732** | 0.639 | 270 |
| **All Classes (Mean)** | **0.567** | **0.516** | **0.591** | **0.532** | **527** |

![Per-Class Detection AP](reports/figures/detector_per_class_ap.png)

*Analysis:* Notice the exceptionally tight localization ratio (`mAP@0.5:0.95 / mAP@0.5 = 0.532 / 0.591 = 90.0%`), confirming high bounding-box quality. As hypothesized, single-frame `Striker` vs `Non-Striker` separation is the lowest-AP boundary in isolation—directly motivating our spatial-temporal post-processor below.

### 5.2 Tracking Role Stability Ablation (`SpatialTemporalRoleRefiner`)
Evaluated across held-out demo clips spanning **1,552 consecutive track-frame transitions** (**91 unique BoT-SORT tracks**, mean length 18.1 frames):

| Tracking Configuration | Role Flips | Frame-to-Frame Flip Rate | Spatial Context Adjustments |
| :--- | :---: | :---: | :---: |
| Raw Per-Frame `YOLO11s` + BoT-SORT | 116 | 7.47% | 0 |
| **+ `SpatialTemporalRoleRefiner` (Ours)** | **38** | **2.45%** (**-67.2% reduction**) | **130** |

![Tracking Stability Ablation](reports/figures/tracking_role_refiner_ablation.png)

### 5.3 Dual-Branch Activity Classification (Held-Out Test Splits)

| Class | Branch 1 (`R(2+1)D-18` Video) P / R / F1 (Support) | Branch 2 (`UmpirePoseMLP`) P / R / F1 (Support) |
| :--- | :---: | :---: |
| **Normal** | 0.944 / 1.000 / **0.971** (17) | 0.888 / 0.888 / **0.888** (80) |
| **Wide** | 1.000 / 0.857 / **0.923** (7) | 0.889 / 0.800 / **0.842** (20) |
| **Leg Bye** | 0.600 / 0.500 / **0.545** (6) | 1.000 / 0.500 / **0.667** (2) |
| **Boundary** | 0.813 / 0.867 / **0.839** (15) | 0.727 / 0.800 / **0.762** (30) |
| **Overall** | **Acc: 86.7% \| Macro-F1: 0.820** (45) | **Acc: 84.9% \| Macro-F1: 0.790** (132) |

![Activity Confusion Matrices](reports/figures/activity_confusion_matrices.png)

*Key Insight (Error & Complementarity Analysis):* In Branch 1's confusion matrix, 2 of 3 `Leg Bye` errors were predicted as `Boundary`—a natural visual ambiguity because *four leg byes* physically race across the boundary rope just like a batted four! Conversely, in Branch 2 (Umpire Pose), `Leg Bye` achieves **100% precision** with zero confusion against `Boundary`, demonstrating why fusing scene dynamics with umpire pose semantics is architecturally valuable.

### 5.4 Runtime & Latency Profile (RTX 4050 Laptop GPU)
Mean end-to-end throughput across the 4 held-out demo videos is **28.4 FPS** (peaking at **43.3 FPS** on 480p–720p streams):
- **Detect + BoT-SORT + Role Refiner:** ~17.6 ms/frame
- **Video Sequence Model (`R(2+1)D-18`, stride=4):** ~10.2 ms/frame amortized
- **HUD Overlay Rendering:** ~7.9 ms/frame
- **Umpire Pose Branch (`YOLO11n-pose` + MLP):** ~1.8 ms/frame amortized

![Pipeline Latency Breakdown](reports/figures/pipeline_latency_breakdown.png)

---

## 6. Iterative Improvements Made During Development

1. **Mirrored-Clip Leakage Elimination:** Auditing the Kaggle delivery video dataset revealed `*_mirr.mp4` mirrored pairs spanning original train/test folders. Grouping by canonical delivery stem and purging mirrors from val/test prevented inflated evaluation metrics.
2. **Visual QA Audit of Umpire Pose Gating:** Inspecting `reports/figures/dataset_qa_umpire_poses.png` exposed two failure modes: (a) side-profile `Leg Bye` gestures had lower horizontal wrist span than front-facing signals and were initially gated into `Normal`, and (b) a multi-player wide match clip caused `argmax(area)` to extract a bowler instead of the umpire. Refining angle/knee-elevation gating and restricting pose training to clean single-umpire clips resolved all four rows cleanly, lifting pose test accuracy to **84.9%**.
3. **Eliminating Frame-0 Spurious Pose Triggers:** Early end-to-end pipeline runs allowed Branch 2 to fire on Frame 0 before the temporal video buffer (`>= 8` frames) warmed up, causing a single-frame false `Wide` spike at `t=0.0s`. Gating pose fusion behind video buffer warm-up eliminated premature triggers across all demos.
4. **Responsive Multi-Resolution HUD & H.264 Re-Encoding:** Fixed-size HUD banners overlapped on compact 360p/480p clips, and OpenCV's default `mp4v` codec failed native browser playback. Scaling HUD geometry dynamically by `min(w/1280, h/720)`, dynamically anchoring event alerts, and transcoding via FFmpeg `libx264 (yuv420p +faststart)` produced crisp, universally playable demo MP4s.

---

## 7. Assumptions, Limitations & Future Work

### Assumptions
- Input videos follow standard broadcast or fixed behind-the-bowler camera framing where field turf, pitch orientation, and players are reasonably unobstructed.
- Delivery clips span at least 1–5 seconds so the sliding-window temporal buffer (`T=16`) captures pre-delivery setup and post-contact outcome.

### Current Limitations
1. **Teacher-Assisted Detection Labels:** While match-disjoint splits and visual QA ensured clean training signals, occasional edge cases (e.g., crouching close-in slip fielders resembling a `Wicketkeeper`, or heavy broadcast motion blur during fast outfield pans) introduce label noise that caps raw `Striker`/`Non-Striker` test AP around 46–53%.
2. **Small `Leg Bye` Video & Pose Support:** Real broadcast `Leg Bye` clips are far rarer in public datasets than boundaries or wides (`49` video clips, `28` umpire pose samples), limiting recall (`0.50`) on unseen leg-bye variations—especially distinguishing bat-edge fours vs. pad-deflection fours without audio or fine-grained ball-bat impact tracking.
3. **Hard Camera Cuts Reset Tracking IDs:** When a broadcast hard-cuts from the pitch camera to a zoomed outfield or umpire close-up, BoT-SORT naturally initiates new track IDs (a fundamental limitation of single-camera appearance/motion trackers without cross-camera ReID).

### Future Improvements
- **Ball & Stumps Micro-Tracker + Pitch Homography:** Integrating a dedicated high-resolution ball/stumps detector (e.g., TrackNet / sliced SAHI YOLO) and pitch-line homography would enable geometric wide-line checking and pad-vs-bat contact verification without relying solely on holistic clip features or umpire signals.
- **Audio-Visual Multimodal Fusion:** Incorporating commentary/crowd-roar & bat-vs-pad acoustic signatures (e.g., YAMNet/PANNs fused with `R(2+1)D-18`) would sharply separate `Leg Bye` (muffled pad thud) from `Boundary` (sharp willow crack + crowd roar).
- **Human-in-the-Loop Active Refinement & Jersey ReID:** Manually curating ~500 hard-negative pitch frames and adding OSNet/CLIP appearance ReID embeddings would further improve `Striker`/`Non-Striker` AP and maintain identities across replays and camera cuts.
