# Dataset Sources, Preparation & Annotation Methodology

This document details all external datasets, publicly available cricket video sources, annotation procedures, and anti-leakage train/validation/test splitting protocols used in this project.

---

## 1. External Datasets & Public Sources (Attribution)

All external datasets and public footage are used strictly for research and evaluation purposes, with full attribution:

1. **Cricket Videos of Legal, Wide, LBW and No Balls (Kaggle)**
   - **Author / Source:** Shujaan Azhar — `https://www.kaggle.com/datasets/shujaanazhar/cricket-videos-of-legal-wide-lbw-and-no-balls`
   - **Content:** 239 short cricket delivery MP4 clips (852×480 @ 25 FPS) covering `Wide Balls`, `Legal Balls`, `LBW`, and `No Balls`.
   - **Data Hygiene Audit:** Inspection revealed that the upstream dataset contains horizontally mirrored pairs (`*_mirr.mp4`) distributed across its original train/test directories. To prevent data leakage, we canonicalized all filenames by stripping `_mirr` suffixes, assigned splits strictly at the **canonical delivery group level**, and excluded all mirrored duplicates from Validation and Test splits.

2. **Sample Cricket Video Clips (Kaggle)**
   - **Author / Source:** Sourav Kumar Nag — `https://www.kaggle.com/datasets/souravkumarnag/sample-cricket-video-clips`
   - **Content:** 35 broadcast cricket match highlight and iconic over videos spanning modern HD leagues (IPL 2020, ICC Cricket World Cup 2019, ICC WT20 2016, India vs Australia Test Series 2020–21, Road Safety World Series) and classic matches (MCG 2008, Sharjah, 1996–2001 internationals).
   - **Usage:**
     - **Player Detection & Role Classification:** Source of multi-match broadcast frames across 12 distinct matches (strictly partitioned by match ID across Train/Val/Test).
     - **Boundary & Wide Video Sequences:** Dedicated boundary reels (*Sixes + Boundaries of the match*, *4404*, *44644*, *4 ball 4 sixes*, *Clears the roof*) and wide-over reels sliced into 4.5-second delivery clips.

3. **Publicly Available Cricket Match & Umpire Signal Clips (YouTube)**
   - Exact video IDs, titles, uploaders, durations, and URLs are logged programmatically in `data/splits/youtube_sources_manifest.json`.
   - **Usage:**
     - Real match **Leg Bye** delivery sequences (e.g., PSL Karachi Kings vs Multan Sultans leg byes, international leg-bye clips, pad-deflection runs).
     - Official & instructional **Cricket Umpire Signal** videos (Wide, Leg Bye, Four, Six) used to train the Branch 2 **Umpire Pose Gesture Classifier** (`UmpirePoseMLP`).
     - Modern HD **Boundary** & **Wide** match clips to enrich visual diversity across camera angles and stadiums.
   - **Quality Filtering:** Automated & manual title/visual audit explicitly removed video-game clips (e.g., *Real Cricket 22*, *Cricket 26*) and off-class clips (e.g., dismissal-only clips) prior to dataset generation.

---

## 2. Dataset A: Player Detection & Role Classification (5 Classes)

### Target Taxonomy
| Class ID | Class Name | Definition |
| :---: | :--- | :--- |
| `0` | `Striker` | Active batter currently facing the bowler at the batting crease. |
| `1` | `Non-Striker` | Partner batter positioned at the bowling end of the pitch. |
| `2` | `Umpire` | On-field officiating umpire (bowler's end or square leg). |
| `3` | `Wicketkeeper` | Fielding keeper positioned behind the striker's stumps. |
| `4` | `Other Person` | Bowler, outfielders, close-in fielders, support staff, or background personnel. |

### Annotation Methodology (Foundation-Model Assisted Labeling + Geometry + Visual QA)
Implemented reproducibly in `scripts/build_player_dataset.py`:
1. **Field-View Filtering:** Frames with <25% green-turf/pitch HSV pixel coverage (e.g., scorecards, studio graphics, crowd close-ups) are filtered out.
2. **High-Recall Proposals:** Pretrained **YOLO11l** detects all `person` and `bat` bounding boxes (`conf >= 0.30`). Frames with fewer than 2 visible people are skipped.
3. **Multi-Cue Role Classification:**
   - **Visual Semantics:** Batched **CLIP ViT-B/32** (`openai/clip-vit-base-patch32`) scores padded person crops against domain-engineered prompts for Batter, Wicketkeeper, Umpire, and Other Person.
   - **Equipment Cue:** Overlapping COCO `bat` detections boost Batter probability.
   - **Pose Cue:** Pretrained **YOLO11n-pose** verifies crouching hip-knee vertical compression (`thigh_dy / torso_dy < 0.65`) for Wicketkeeper candidates.
   - **Pitch-Geometry Disambiguation:** Enforces cricket cardinality constraints (≤1 Wicketkeeper, ≤2 Umpires, ≤2 Batters) and resolves `Striker` vs `Non-Striker` using foot-point proximity to the detected `Wicketkeeper` (striker end) and bowler-end `Umpire` (non-striker end).
4. **Visual QA Audit:** A 4×4 validation contact sheet (`reports/figures/dataset_qa_player_roles.png`) is generated and visually verified before student training (`YOLO11s`).

### Match-Disjoint Split Summary (`data/splits/player_detection_splits.json`)
| Split | Images | Striker | Non-Striker | Umpire | Wicketkeeper | Other Person | Source Matches |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Train** | 642 | 501 | 353 | 271 | 472 | 1,552 | 7 distinct matches + delivery videos (train) |
| **Validation** | 158 | 128 | 104 | 70 | 115 | 384 | 2 unseen matches (KKR vs RCB, IND vs WI WT20) + delivery videos (val) |
| **Test** | 103 | 78 | 60 | 53 | 66 | 270 | 3 unseen matches (ENG vs NZ WC19 Final Over, MCG 2008, Zaheer 4 sixes) + delivery videos (test) |
| **Total** | **903** | **707** | **517** | **394** | **653** | **2,206** | **Zero cross-match overlap** |

---

## 3. Dataset B: Cricket Activity / Delivery Outcome Classification (4 Classes)

### Target Taxonomy
| Class ID | Class Name | Description |
| :---: | :--- | :--- |
| `0` | `Normal` | Standard legal delivery, dot ball, normal play, or neutral umpire stance (prevents false positive event triggers). |
| `1` | `Wide` | Wide delivery trajectory and/or umpire's horizontal outstretched-arms wide signal. |
| `2` | `Leg Bye` | Ball contacting batter's pad/body with runs completed and/or umpire's raised-knee leg-bye signal. |
| `3` | `Boundary` | Four or Six boundary event (ball crossing rope / lofted strike) and/or umpire's four/six signal. |

### Splitting & Anti-Leakage Protocol
Implemented reproducibly in `scripts/build_activity_dataset.py`:
- **Branch 1 (Video Sequence Clips — `data/splits/activity_splits.csv`):** All segments from the same match/video or mirrored delivery pair share a single `group_id`. Stratified group splitting assigns entire groups exclusively to `train`, `val`, or `test`, with mirrored duplicates stripped from `val` and `test`.

| Split | Normal | Wide | Leg Bye | Boundary | Total Clips |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Train** | 112 | 57 | 36 | 43 | **248** |
| **Validation** | 16 | 14 | 7 | 24 | **61** |
| **Test (Held-Out)** | 17 | 7 | 6 | 15 | **45** |
| **Total** | **145** | **78** | **49** | **82** | **354** |

- **Branch 2 (Umpire Pose Features — `data/processed/umpire_pose_features.npz`):** Extracted via `YOLO11n-pose` (61-dim normalized keypoints + biomechanical angles) from dedicated umpire signal clips and official signal guides (after visual QA removed multi-player background noise and verified active gesture gating). Contiguous temporal block splits with boundary gaps prevent adjacent-frame leakage across splits.

| Split | Normal | Wide | Leg Bye | Boundary | Total Pose Samples |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Train** | 350 | 88 | 25 | 133 | **596** |
| **Validation** | 75 | 18 | 1 | 27 | **121** |
| **Test (Held-Out)** | 80 | 20 | 2 | 30 | **132** |
| **Total** | **505** | **126** | **28** | **190** | **849** |
