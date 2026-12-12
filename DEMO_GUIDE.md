# EdgeFleet.AI Cricket CV Studio — Demo & Feature Guide

This guide explains how to launch and use the **EdgeFleet.AI Cricket CV Analytics Studio** (FastAPI backend + interactive dark-mode web UI + Docker container), run single-command CLI inference, export models to ONNX for edge deployment, and explore every feature and API endpoint.

> Want to understand how every module works under the hood? Read [`CODEBASE_EXPLANATION.md`](CODEBASE_EXPLANATION.md).

---

## 1. Prerequisites & Quick Setup

- **OS:** Windows 10/11 (PowerShell), Linux, or macOS (or Docker Desktop)
- **Python:** 3.10–3.12 (tested on Python 3.12)
- **Hardware:** NVIDIA CUDA GPU recommended (tested on RTX 4050 6 GB VRAM, ~22–35 FPS); CPU inference works automatically if no GPU is available.
- **Pre-included Weights:** All 7 trained/inference checkpoints are bundled in `weights/` (every file < 60 MB) — no manual model download is required to run the demo.

### Option A: Local Python Virtual Environment
```powershell
# 1. Create & activate virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install PyTorch (CUDA 11.8 build; or see https://pytorch.org for CPU/CUDA 12.x)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# 3. Install project, FastAPI, yt-dlp, and ONNX dependencies
pip install -r requirements.txt
```

### Option B: One-Command Docker Launch
```bash
docker compose up --build
```
The containerized studio mounts `weights/` and `outputs/` and listens on `http://localhost:8000`.

---

## 2. How to Launch the Interactive Web Demo (Local)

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
   - **`Wide Demo`** — Pitch-view wide delivery with ICC 2D pitch homography, wide guidelines, and persistent role tracking (`Wide`, **97.6%** peak confidence).
   - **`Leg Bye Demo`** — Broadcast PSL leg-bye sequence with live audio-visual fusion (`Leg Bye`, **64.0%** peak confidence).
   - **`Boundary Four Demo`** — Straight-drive four with glowing ball trajectory trail and crowd audio fusion (`Boundary`, **71.3%** peak confidence).
   - **`Boundary Six Demo`** — Lofted six into the stands with glowing ball trajectory trail (`Boundary`, **92.1%** peak confidence).

2. **Analyze Custom Footage — Local Upload OR YouTube URL Trimmer**
   Toggle between **Upload File** and **YouTube URL** right inside the left sidebar:
   - **Upload File:** Drag and drop (or browse for) any `.mp4`, `.mov`, `.avi`, `.mkv`, or `.webm` clip.
   - **YouTube URL Trimmer:** Paste any public YouTube cricket clip URL, set **Start (sec)** and **Duration (sec, 3–30s)**, and click **Fetch & Analyze Clip** — the backend downloads and slices the exact segment via `yt-dlp` + FFmpeg and feeds it straight into the GPU pipeline.
   - Processing runs asynchronously on a dedicated single-GPU worker while displaying a live **frame-by-frame progress bar** AND a **Real-Time Live MJPEG Frame Preview** (`GET /api/jobs/{id}/stream`) showing annotated frames as they render.

3. **Dynamic Model & Inference Engine Selection (For Custom Videos)**
   Populated dynamically from `GET /api/models` (dropping any extra YOLO `.pt` file into `weights/` exposes it automatically in the dropdown):
   - **Player Role Detector:** Hot-switch between **`YOLO11s @ 640`** (default — fastest, 59.1% test mAP) and **`YOLO11m @ 768`** (higher recall & 67.8% val mAP). Switching detectors auto-updates the recommended resolution.
   - **Detection Resolution:** Choose **`640 px`** (real-time) or **`768 px`** (sharper distant fielders/umpire).
   - **Activity Classification Backbone:** Switch between **`Ensemble (R(2+1)D-18 + ConvNeXt-BiGRU)`**, **`R(2+1)D-18 Only`** (Focal Loss + 3-Crop TTA 3D CNN, highest Macro-F1 `0.761`), or **`ConvNeXt-Tiny + BiGRU Only`** (Mixup-regularized `0.667` Macro-F1).
   - **Multi-Object Tracker:** Switch between **`BoT-SORT`** (GMC camera-pan compensation) and **`ByteTrack`** (lightweight ultra-fast).
   - **Inference Engine:** Switch live between **`PyTorch (GPU CUDA FP16 / CPU)`** and **`ONNX Runtime (CPU Edge)`** using exported `.onnx` graphs (`weights/edge/*.onnx`).
   - **Detection Confidence Slider (`0.15 – 0.75`, default `0.30`)** and **Pose Fusion Weight (`0.00 – 0.75`, default `0.45`)**.
   - **Feature Toggles:** `Umpire Pose Branch`, `Audio-Visual Spectral CNN`, `Spatial Role Refiner`, `Hybrid Deep + HSV ReID Track Linker`, and `Ball Trail & Pitch Corridor`.

4. **Annotated Video Player, Pitch Corridor & Broadcast HUD**
   Every processed MP4 is transcoded to browser-friendly **H.264 (`yuv420p +faststart`)** with:
   - Color-coded rounded bounding boxes (`Striker`: Green, `Non-Striker`: Cyan, `Wicketkeeper`: Amber, `Umpire`: Red, `Other Person`: Slate) with persistent `#TrackID`, role, and confidence.
   - Perspective **Pitch-Strip Corridor & Wide-Guideline** overlay when pitch anchors are visible, plus glowing **Ball Trajectory Trail** and optional umpire skeleton overlay.
   - Responsive top-left **Activity HUD** with real-time probability bars + active cue badge (`ensemble+audio`, `+umpire_pose`), top-right **Player Roles Legend**, and color-coded **Event Alert Banner**.

5. **Interactive Probability Timeline, Clickable Delivery Event Log & 2D Field Spatial Heatmap**
   - Synchronized HTML5 Canvas plotting `Wide`, `Leg Bye`, `Boundary`, and `Normal` probability curves with a live playhead — **click anywhere on the chart to seek the video**.
   - **Clickable Delivery Event Log:** Summarizes every contiguous non-Normal event window with peak confidence and a one-click **`Jump ↗`** seek button.
   - **2D Field Presence Heatmap & Ball Path Canvas:** Visualizes role-colored player occupancy clouds, central pitch strip, full ball path, and live active-frame player markers synced to playback.
   - Live per-frame tracked player table displaying `Track ID`, `Role`, `Confidence`, `BBox`, and refinement tags (`Pitch-Geom`, `ReID-Linked`).

6. **One-Click Downloads: Match Analytics PDF Report, Highlights Reel, MP4, JSON & CSV**
   - Click **`📄 PDF Report`** to download a clean 1-page executive Match Analytics PDF (3 annotated keyframes, probability timeline, 2D field heatmap, event windows, and role presence stats) for any custom video or preset demo.
   - Click **`✂ Highlights`** to auto-cut and merge detected event windows into a standalone H.264 highlight reel via FFmpeg, or download full **MP4**, **JSON**, and **CSV** files.

---

### B. Compare Models Tab (Side-by-Side A/B Evaluation)
Click **Compare Models** in the top navigation bar to benchmark two pipeline configurations side-by-side on the exact same video clip:
- Upload any clip and choose **Config A** (e.g., `YOLO11s @ 640 + BoT-SORT + R(2+1)D-18`) vs. **Config B** (e.g., `YOLO11m @ 768 + ByteTrack + ConvNeXt-BiGRU`).
- Runs both configurations sequentially on the GPU and renders **dual side-by-side video players** with live **FPS delta**, **Predicted Outcome**, **Peak Confidence**, and **ReID Relink** comparisons.

---

### C. Multi-Delivery "Over Scorecard" Tab
Click **Over Scorecard** in the top navigation bar to analyze an entire cricket over (1–12 delivery clips in one batch):
- Select multiple delivery clips, pick your detector, activity backbone, and inference engine (`PyTorch` or `ONNX Runtime`), and click **Analyze Full Over & Build Scorecard**.
- Displays broadcast ball-by-ball pills (`WD`, `LB`, `4/6`, `•`), aggregated counts (`Legal Deliveries`, `Boundaries`, `Wides`, `Leg Byes`), an interactive per-ball playback table, and a one-click **`🎬 Download Combined Over Reel`** MP4 stitched via FFmpeg.

---

### D. Benchmarks & Ablations Tab
Click **Benchmarks & Ablations** in the top navigation bar to view live JSON metrics and 12 high-resolution evaluation figures:
- Player Detector comparison (`YOLO11s @ 640` vs. `YOLO11m @ 768`)
- Multi-Cue Activity Ablation (52 held-out clips with Focal Loss + Balanced Oversampling + 3-Crop TTA)
- End-to-End 3-Modality Streaming Benchmark (`Video-Only` `88.9%` → `Video+Audio+Pose` `100.0%`)
- Hybrid Deep ReID + Shot-Cut Detector Role Stability Ablation (`-67.2%` role flips)
- **ONNX Edge Deployment Benchmark** (PyTorch CPU vs. ONNX Runtime CPU vs. CUDA FP16 across all 4 models)

---

### D. REST API & Swagger Documentation (`/docs`)

| Method & Endpoint | Description |
| :--- | :--- |
| `GET /api/health` | Returns GPU availability, device name, loaded models, and active job count. |
| `GET /api/models` | Dynamically lists all selectable player detectors in `weights/`, resolutions, activity backbones, trackers, and auxiliary branches. |
| `GET /api/demos` | Lists all 4 pre-computed held-out demo scenarios with summary metadata and download/highlights URLs. |
| `GET /api/demos/{demo_id}` | Returns full per-frame JSON annotations for a preset demo. |
| `GET /api/demos/{demo_id}/video` | Streams the annotated H.264 MP4 (supports HTTP Range scrubbing). |
| `GET /api/demos/{demo_id}/annotations/{fmt}` | Downloads `json` or `csv` annotations for a preset demo. |
| `GET /api/demos/{demo_id}/highlights` | Generates and downloads an auto-cut event highlight reel MP4 for a preset demo. |
| `GET /api/demos/{demo_id}/report.pdf` | Generates and downloads a 1-page Match Analytics PDF report for a preset demo. |
| `POST /api/analyze` | Multipart upload (`file` + model/engine parameters); returns `{"job_id": "...", "status": "queued"}`. |
| `POST /api/analyze-url` | Downloads & trims a YouTube cricket clip (`url`, `start_sec`, `duration_sec` + model/engine config) and queues async analysis. |
| `GET /api/jobs/{job_id}` | Polls job status (`queued`, `processing`, `completed`, `failed`), live `progress_pct`, and summary payload. |
| `GET /api/jobs/{job_id}/stream` | Real-time MJPEG (`multipart/x-mixed-replace`) live preview stream of annotated frames while processing. |
| `GET /api/jobs/{job_id}/preview.jpg` | Fetches the latest annotated preview JPEG frame for an active or completed job. |
| `GET /api/jobs/{job_id}/video` | Streams the processed H.264 MP4 for a completed job. |
| `GET /api/jobs/{job_id}/annotations/{fmt}` | Downloads `json` or `csv` annotations for a completed job. |
| `GET /api/jobs/{job_id}/highlights` | Auto-cuts and downloads a highlight reel MP4 containing only detected non-Normal event windows. |
| `GET /api/jobs/{job_id}/report.pdf` | Generates and downloads a 1-page executive Match Analytics PDF report for a completed job. |
| `POST /api/compare` | Runs two configurations (`A` vs. `B`, including PyTorch vs. ONNX Runtime) on one uploaded clip. |
| `POST /api/over-scorecard` | Batch-analyzes 1–12 delivery clips into a ball-by-ball Over Scorecard + combined Over Reel MP4. |
| `GET /api/over/{over_id}` | Polls Over Scorecard progress and returns ball-by-ball outcomes, counts, and reel URL. |
| `GET /api/over/{over_id}/reel` | Downloads the stitched combined H.264 full-over highlight reel MP4. |
| `GET /api/compare/{compare_id}` | Polls side-by-side comparison status and returns dual summaries + video URLs. |
| `GET /api/compare/{compare_id}/video/{side}` | Streams side `a` or `b` annotated H.264 MP4. |
| `GET /api/metrics` | Returns aggregated detector, activity, audio, pose, tracking, 3-modality fusion, and ONNX edge metrics + figure URLs. |

#### Example API Usage (PowerShell)
```powershell
# Check server & GPU health
Invoke-RestMethod http://127.0.0.1:8000/api/health

# Submit a local video with custom model selection
$res = curl.exe -s -X POST http://127.0.0.1:8000/api/analyze `
  -F "file=@outputs/videos/wide_demo.mp4" `
  -F "player_detector=player_role_yolo11m.pt" `
  -F "det_imgsz=768" `
  -F "tracker_type=botsort" `
  -F "activity_model=r2plus1d_18" `
  -F "conf_threshold=0.30" | ConvertFrom-Json

# Poll job status until completed
Invoke-RestMethod "http://127.0.0.1:8000/api/jobs/$($res.job_id)"
```

---

## 4. Other Ways to Run the System

### Single-Command CLI Inference (Headless / Batch Processing)
```powershell
.\.venv\Scripts\python.exe scripts\run_inference.py `
  --video path\to\match_clip.mp4 `
  --player-detector player_role_yolo11s.pt `
  --imgsz 640 `
  --tracker botsort `
  --activity-model ensemble `
  --output-video outputs\videos\my_result.mp4 `
  --output-json outputs\annotations\my_result.json `
  --output-csv outputs\annotations\my_result.csv
```

### ONNX Edge Export & Latency Benchmark
Exports `YOLO11s`, `R(2+1)D-18`, `UmpirePoseMLP`, and `CricketAudioCNN` to `weights/edge/*.onnx`, verifies numerical parity, and writes `reports/edge_benchmark.json` + `reports/figures/edge_onnx_benchmark.png`:
```powershell
.\.venv\Scripts\python.exe scripts\export_edge.py
```

### Automated Unit Tests (CI) & End-to-End FastAPI Integration Tests
```powershell
# Fast CPU-safe unit & API schema tests (also executed automatically in GitHub Actions CI)
.\.venv\Scripts\python.exe -m pytest -v tests/

# Full end-to-end GPU + ONNX FastAPI integration suite
.\.venv\Scripts\python.exe scripts\test_fastapi_app.py
```

---

## 5. Structured Output Formats (JSON & CSV)

- **Per-Frame JSON (`outputs/annotations/<name>.json`):** Contains top-level metadata (`fps`, `resolution`, `processing_fps`, `models_used`, `reid_relinks`, `shot_cuts_detected`, `stage_ms_per_frame`, `video_summary`) plus a `frames` array with per-frame `activity` (`label`, `confidence`, `probabilities`, `cue_source`, `event_triggered`), `ball_pos`, `ball_outside_wide`, and `players` (`track_id`, `role`, `confidence`, `bbox_xyxy`, `spatial_adjusted`, `reid_relinked`).
- **Per-Frame CSV (`outputs/annotations/<name>.csv`):** Flattened tabular format (`frame_idx, timestamp_sec, activity_label, activity_conf, event_triggered, cue_source, track_id, player_role, role_conf, x1, y1, x2, y2`) ready for Excel, pandas, or BI dashboards.

---

## 6. Troubleshooting

- **Port `8000` already in use:** Launch on another port, e.g., `--port 8080`.
- **First upload takes a few extra seconds:** The pipeline lazy-loads its PyTorch/YOLO models onto the GPU on the first inference request; subsequent uploads reuse the warm cached models immediately.
- **Running on CPU-only machines:** The system auto-detects `cuda` vs. `cpu`; select `R(2+1)D-18 Only` + `ByteTrack` for faster CPU throughput, or export to ONNX (`scripts/export_edge.py`) for 2.4×–19× faster CPU inference.
- **Offline environments:** All checkpoints are bundled in `weights/`. Set `$env:HF_HUB_OFFLINE="1"` before starting Uvicorn if running without internet access.
