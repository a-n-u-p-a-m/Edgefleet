# EdgeFleet.AI Cricket CV Studio — Demo & Feature Guide

This guide explains how to launch and use the **EdgeFleet.AI Cricket CV Analytics Studio** (FastAPI backend + interactive dark-mode web UI), run single-command CLI inference, and explore every feature, API endpoint, and output artifact the system provides.

---

## 1. Prerequisites & Quick Setup

- **OS:** Windows 10/11 (PowerShell) or Linux/macOS
- **Python:** 3.10–3.12 (tested on Python 3.12)
- **Hardware:** NVIDIA CUDA GPU recommended (tested on RTX 4050 6 GB VRAM, ~24–38 FPS); CPU inference works automatically if no GPU is available.
- **Pre-included Weights:** All 6 trained/inference checkpoints are bundled in `weights/` — no separate model download is required to run the demo.

If you have not already created the virtual environment:

```powershell
# 1. Create & activate virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install PyTorch (CUDA 11.8 build; or see https://pytorch.org for CPU/CUDA 12.x)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# 3. Install project & FastAPI dependencies
pip install -r requirements.txt
```

---

## 2. How to Launch the Interactive Web Demo

Run the FastAPI server from the repository root (`Edgefleet_CV/`):

```powershell
.\.venv\Scripts\uvicorn.exe app.main:app --host 127.0.0.1 --port 8000
```

*(Optional: add `--reload` during development to auto-restart on code edits.)*

Once running, open your browser to:
- **Interactive Web Studio UI:** `http://127.0.0.1:8000`
- **Auto-Generated OpenAPI / Swagger Docs:** `http://127.0.0.1:8000/docs`
- **ReDoc API Reference:** `http://127.0.0.1:8000/redoc`

To stop the server, press `Ctrl + C` in the terminal.

---

## 3. What the Web Demo Offers

### A. Live Video Analyzer Tab (Default View)

1. **Instant Held-Out Test Presets (Zero Wait Time)**
   Click any of the **4 pre-processed held-out cricket scenarios** in the left panel to immediately inspect the annotated H.264 video, probability curves, and per-frame tracked players:
   - **`Wide Demo`** — Pitch-view wide delivery with `Striker`, `Non-Striker`, `Wicketkeeper`, and `Other Person` tracked (`Wide`, 96.7% peak confidence).
   - **`Leg Bye Demo`** — Broadcast PSL leg-bye sequence (`Leg Bye`, 98.6% peak confidence).
   - **`Boundary Four Demo`** — Straight-drive four crossing the boundary rope (`Boundary`, 76.4% peak confidence).
   - **`Boundary Six Demo`** — Lofted six into the stands (`Boundary`, 62.6% peak confidence).

2. **Upload & Analyze Any Custom Cricket Video**
   - Drag and drop (or browse for) any `.mp4`, `.mov`, `.avi`, `.mkv`, or `.webm` clip.
   - Click **Run Full Analytics Pipeline**.
   - Processing runs asynchronously on a dedicated single-GPU background worker so the browser stays responsive while displaying a live **frame-by-frame progress bar** (`Processing frame X / Y`).

3. **Dynamic Model Selection & Pipeline Controls (For Custom Videos)**
   Before uploading a custom video, select which exact models to load from the left sidebar (populated dynamically from `GET /api/models` — dropping any additional YOLO `.pt` checkpoint into `weights/` makes it appear automatically):
   - **Player Role Detector:** Switch live between **`YOLO11s @ 640`** (default — fastest, 59.1% test mAP) and **`YOLO11m @ 768`** (higher recall & 67.8% val mAP), or any custom `.pt` placed in `weights/`. Switching detectors auto-selects the recommended input resolution.
   - **Detection Resolution:** Choose **`640 px`** (real-time) or **`768 px`** (sharper distant players).
   - **Activity Classification Backbone:** Switch between **`Ensemble (R(2+1)D-18 + ConvNeXt-BiGRU)`** (default — highest accuracy), **`R(2+1)D-18 Only`** (3D CNN), or **`ConvNeXt-Tiny + BiGRU Only`** (2D + Recurrent Attention).
   - **Multi-Object Tracker:** Switch between **`BoT-SORT`** (GMC camera-pan compensation) and **`ByteTrack`** (lightweight ultra-fast).
   - **Detection Confidence Slider (`0.15 – 0.75`, default `0.30`):** Controls player bounding-box recall vs. precision.
   - **Umpire Pose Branch Toggle + Pose Fusion Weight (`0.00 – 0.75`, default `0.45`):** Toggles `YOLO11n-pose + UmpirePoseMLP` and adjusts its fusion weight when an on-field umpire signals.
   - **Audio-Visual Spectral CNN Toggle:** Enables/disables `CricketAudioCNN` Log-Mel spectrogram fusion (automatically bypassed on silent videos).
   - **Spatial Role Refiner Toggle:** Enables/disables pitch-geometry disambiguation for `Striker` vs. `Non-Striker` + track-level EMA smoothing.
   - **Appearance ReID Track Linker Toggle:** Enables/disables 128-bin HSV torso histogram relinking across short occlusions and camera pans.
   - **Ball Trajectory Trail Toggle:** Toggles the glowing motion-filtered cricket ball trajectory overlay.
   - An **Active Model Config** pill bar beneath the video summary confirms the exact detector, resolution, tracker, and activity branches used for the current run.

4. **Annotated Video Player & Broadcast HUD**
   Every processed MP4 is transcoded to browser-friendly **H.264 (`yuv420p +faststart`)** with:
   - Color-coded rounded bounding boxes (`Striker`: Green, `Non-Striker`: Cyan, `Wicketkeeper`: Amber, `Umpire`: Red, `Other Person`: Slate) with persistent `#TrackID`, role label, and confidence score.
   - Subtle umpire skeleton keypoints overlay when the pose branch activates.
   - Responsive top-left **Activity HUD** with real-time probability bars for `Wide`, `Leg Bye`, `Boundary`, and `Normal`, plus active cue badge (`ensemble`, `+audio`, `+umpire_pose`).
   - Top-right **Player Roles Legend** with live per-role counts.
   - Color-coded **Event Alert Banner & Border Highlight** when a non-Normal event triggers.

5. **Interactive Seekable Probability Timeline (HTML5 Canvas)**
   - Displays synchronized probability curves across the entire video duration for `Wide` (orange), `Leg Bye` (purple), `Boundary` (emerald), and `Normal` (slate).
   - Features a live playhead synced to video playback.
   - **Click anywhere on the timeline** to jump the video directly to that timestamp.

6. **Live Per-Frame Tracked Player Inspector**
   - Updates live as the video plays, listing every detected person in the current frame: `Track ID`, `Assigned Role`, `Confidence`, exact `Bounding Box [x1, y1, x2, y2]`, and refinement tags (`Pitch-Geom`, `ReID-Linked`).

7. **Summary Metrics Strip & One-Click Downloads**
   - Displays **Predicted Outcome**, **Peak Confidence**, **Event Time Window**, **Processing FPS**, and **Total Frames / ReID Relinks**.
   - Direct download buttons for:
     - **Annotated H.264 Video (`.mp4`)**
     - **Per-Frame Structured Annotations (`.json`)**
     - **Flattened Tabular Annotations (`.csv`)**

---

### B. Benchmarks & Ablations Tab
Click **Benchmarks & Ablations** in the top navigation bar to view live metrics loaded from `reports/*.json` alongside all high-resolution evaluation figures:
- Player Detector comparison (`YOLO11s @ 640` vs. `YOLO11m @ 768`)
- 4-Way Activity Ablation (`R(2+1)D-18` vs. `ConvNeXt-BiGRU` vs. Video Ensemble vs. Audio-Visual Ensemble)
- Tracking Role-Stability & ReID Ablation (`-67.2%` role-flip reduction)
- Per-class AP charts, confusion matrices, training curves, latency breakdown, and qualitative contact sheets

---

### C. REST API & Swagger Documentation (`/docs`)

You can also integrate the pipeline programmatically via REST calls:

| Method & Endpoint | Description |
| :--- | :--- |
| `GET /api/health` | Returns GPU availability, active device name, loaded models, and active job count. |
| `GET /api/models` | Dynamically lists all selectable player detectors in `weights/`, detection resolutions, activity backbones, trackers, and auxiliary branches. |
| `GET /api/demos` | Lists all pre-computed held-out demo scenarios with summary metadata and URLs. |
| `GET /api/demos/{demo_id}` | Returns full per-frame JSON annotations for a preset demo (`wide_demo`, `leg_bye_demo`, `boundary_four_demo`, `boundary_six_demo`). |
| `GET /api/demos/{demo_id}/video` | Streams the annotated H.264 MP4 (supports HTTP Range scrubbing). |
| `GET /api/demos/{demo_id}/annotations/{fmt}` | Downloads `json` or `csv` annotations for a preset demo. |
| `POST /api/analyze` | Multipart form upload (`file` + optional config parameters); returns `{"job_id": "...", "status": "queued"}`. |
| `GET /api/jobs/{job_id}` | Polls job status (`queued`, `processing`, `completed`, `failed`), live `progress_pct`, and completed summary payload. |
| `GET /api/jobs/{job_id}/video` | Streams the processed H.264 MP4 for a completed upload job. |
| `GET /api/jobs/{job_id}/annotations/{fmt}` | Downloads `json` or `csv` annotations for a completed upload job. |
| `GET /api/metrics` | Returns aggregated detector, activity, audio, pose, and tracking evaluation metrics + figure URLs. |

#### Example API Usage (PowerShell)
```powershell
# Check server & GPU health
Invoke-RestMethod http://127.0.0.1:8000/api/health

# Submit a video clip for analysis with custom model selection
$res = curl.exe -s -X POST http://127.0.0.1:8000/api/analyze `
  -F "file=@outputs/videos/wide_demo.mp4" `
  -F "player_detector=player_role_yolo11m.pt" `
  -F "det_imgsz=768" `
  -F "tracker_type=botsort" `
  -F "activity_model=ensemble" `
  -F "conf_threshold=0.30" | ConvertFrom-Json

# Poll job status until completed
Invoke-RestMethod "http://127.0.0.1:8000/api/jobs/$($res.job_id)"
```

---

## 4. Other Ways to Run the System

### Single-Command CLI Inference (Headless / Batch Processing)
Process any local video directly without starting the web server:

```powershell
.\.venv\Scripts\python.exe scripts\run_inference.py `
  --video path\to\match_clip.mp4 `
  --player-detector player_role_yolo11m.pt `
  --imgsz 768 `
  --tracker botsort `
  --activity-model ensemble `
  --output-video outputs\videos\my_result.mp4 `
  --output-json outputs\annotations\my_result.json `
  --output-csv outputs\annotations\my_result.csv
```

### Automated End-to-End API Integration Tests
Verify all FastAPI endpoints, streaming MP4s, downloads, and live GPU upload processing in ~15 seconds:

```powershell
.\.venv\Scripts\python.exe scripts\test_fastapi_app.py
```

### Regenerate All Demo Outputs, Figures & PDF Technical Report
```powershell
.\.venv\Scripts\python.exe scripts\select_and_run_demos.py
.\.venv\Scripts\python.exe scripts\evaluate.py
.\.venv\Scripts\python.exe scripts\export_report_pdf.py
```

---

## 5. Structured Output Formats (JSON & CSV)

- **Per-Frame JSON (`outputs/annotations/<name>.json`):** Contains top-level video metadata (`fps`, `resolution`, `processing_fps`, `reid_relinks`, `stage_ms_per_frame`, `video_summary`) plus a `frames` array with per-frame `activity` (`label`, `confidence`, `probabilities`, `cue_source`, `event_triggered`), `ball_pos`, and `players` (`track_id`, `role`, `confidence`, `bbox_xyxy`, `spatial_adjusted`, `reid_relinked`).
- **Per-Frame CSV (`outputs/annotations/<name>.csv`):** Flattened tabular format (`frame_idx, timestamp_sec, activity_label, activity_conf, event_triggered, cue_source, track_id, player_role, role_conf, x1, y1, x2, y2`) ready for Excel, pandas, or BI dashboards.

---

## 6. Troubleshooting

- **Port `8000` already in use:** Launch on another port, e.g., `--port 8080`.
- **First upload takes a few extra seconds:** The pipeline lazy-loads all 5 PyTorch/YOLO models onto the GPU on the first `/api/analyze` call; subsequent uploads reuse the warm GPU models immediately.
- **Running on CPU-only machines:** The system auto-detects `cuda` vs. `cpu`; to keep CPU latency fast, uncheck **Video Ensemble** in the left sidebar to run only the primary video branch.
- **Offline environments:** All model weights are bundled in `weights/`. If running completely offline, set `$env:HF_HUB_OFFLINE="1"` before starting Uvicorn.
