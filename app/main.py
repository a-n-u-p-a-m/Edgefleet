"""FastAPI Backend for EdgeFleet.AI Cricket Match Activity Tagging & Player Analytics.

Endpoints:
  GET  /                                    - Interactive Cricket CV Analytics Web UI
  GET  /api/health                          - GPU status & loaded model inventory
  GET  /api/demos                           - List pre-computed held-out demo scenarios
  GET  /api/demos/{demo_id}                 - Full per-frame annotation payload for a demo
  GET  /api/demos/{demo_id}/video           - Stream annotated H.264 MP4 for a demo
  GET  /api/demos/{demo_id}/annotations/{f} - Download JSON or CSV annotations for a demo
  POST /api/analyze                         - Upload MP4 & run async inference job
  GET  /api/jobs/{job_id}                   - Poll job progress & retrieve completed summary
  GET  /api/jobs/{job_id}/video             - Stream annotated H.264 MP4 for a completed job
  GET  /api/jobs/{job_id}/annotations/{f}   - Download JSON or CSV annotations for a job
  GET  /api/metrics                         - Aggregated evaluation & ablation metrics JSON
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import imageio_ffmpeg
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".ultralytics"))

from src.pipeline import CricketAnalyticsPipeline
from src.visualization.highlights import build_highlight_reel
from src.visualization.match_report import build_match_report_pdf

YTDLP_BIN = shutil.which("yt-dlp") or str(Path(sys.executable).parent / ("yt-dlp.exe" if os.name == "nt" else "yt-dlp"))
FFMPEG_BIN = imageio_ffmpeg.get_ffmpeg_exe()

JOBS_DIR = ROOT / "outputs" / "webapp_jobs"
JOBS_DIR.mkdir(parents=True, exist_ok=True)
DEMOS_VID_DIR = ROOT / "outputs" / "videos"
DEMOS_ANN_DIR = ROOT / "outputs" / "annotations"
REPORTS_DIR = ROOT / "reports"
STATIC_DIR = Path(__file__).resolve().parent / "static"

app = FastAPI(
    title="EdgeFleet.AI Cricket CV Analytics API",
    description="Real-time player role detection, persistent ReID tracking, and multi-cue cricket delivery outcome classification.",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

if (REPORTS_DIR / "figures").exists():
    app.mount("/figures", StaticFiles(directory=str(REPORTS_DIR / "figures")), name="figures")
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

# Thread-safe lazy singleton pipeline & single-GPU job worker
_pipeline_lock = threading.Lock()
_pipeline_instance: Optional[CricketAnalyticsPipeline] = None
_executor = ThreadPoolExecutor(max_workers=1)
_jobs: Dict[str, Dict[str, Any]] = {}
_job_frames: Dict[str, bytes] = {}
_comparisons: Dict[str, Dict[str, Any]] = {}
_overs: Dict[str, Dict[str, Any]] = {}


def get_pipeline() -> CricketAnalyticsPipeline:
    global _pipeline_instance
    with _pipeline_lock:
        if _pipeline_instance is None:
            _pipeline_instance = CricketAnalyticsPipeline(
                pipeline_cfg_path=ROOT / "configs" / "pipeline.yaml",
                activity_cfg_path=ROOT / "configs" / "activity_classifier.yaml",
            )
        return _pipeline_instance


def _read_json_if_exists(path: Path) -> Optional[Dict[str, Any]]:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


@app.get("/", response_class=HTMLResponse)
def index() -> FileResponse:
    idx = STATIC_DIR / "index.html"
    if not idx.exists():
        raise HTTPException(status_code=404, detail="Frontend index.html not found.")
    return FileResponse(idx, media_type="text/html")


@app.get("/api/health")
def health() -> Dict[str, Any]:
    import torch

    loaded = _pipeline_instance.get_loaded_models_info() if _pipeline_instance is not None else {
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "pipeline_loaded": False,
    }
    return {
        "status": "ok",
        "cuda_available": torch.cuda.is_available(),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "models": loaded,
        "active_jobs": sum(1 for j in _jobs.values() if j["status"] in ("queued", "processing")),
    }


@app.get("/api/models")
def list_available_models() -> Dict[str, Any]:
    """Dynamically discover all selectable player detectors, activity backbones, trackers & auxiliary models."""
    weights_dir = ROOT / "weights"
    detectors = []
    known_meta = {
        "player_role_yolo11s.pt": {
            "label": "YOLO11s @ 640 (Recommended — Fast, 59.1% Test mAP)",
            "default_imgsz": 640,
            "is_default": True,
        },
        "player_role_yolo11m.pt": {
            "label": "YOLO11m @ 768 (High Recall — 67.8% Val mAP, +4.4% Test R)",
            "default_imgsz": 768,
            "is_default": False,
        },
    }
    if weights_dir.exists():
        for pt in sorted(weights_dir.glob("*.pt")):
            name = pt.name
            if name.startswith("activity_") or name.startswith("umpire_") or name.startswith("stumps_") or "pose" in name.lower():
                continue
            mb = round(pt.stat().st_size / (1024 * 1024), 1)
            meta = known_meta.get(name, {
                "label": f"Custom Detector ({name})",
                "default_imgsz": 640,
                "is_default": False,
            })
            detectors.append({
                "id": name,
                "label": f"{meta['label']} [{mb} MB]",
                "size_mb": mb,
                "default_imgsz": meta["default_imgsz"],
                "is_default": meta["is_default"],
            })
    detectors.sort(key=lambda d: (not d["is_default"], d["id"]))

    has_r21d = (weights_dir / "activity_video_r2plus1d.pt").exists()
    has_cnx = (weights_dir / "activity_video_convnext_bigru.pt").exists()
    activity_models = []
    if has_r21d and has_cnx:
        activity_models.append({
            "id": "ensemble",
            "label": "Ensemble: R(2+1)D-18 + ConvNeXt-BiGRU (Best Accuracy)",
            "is_default": True,
        })
    if has_r21d:
        activity_models.append({
            "id": "r2plus1d_18",
            "label": "R(2+1)D-18 Only (3D CNN — Fast, 100% Wide Recall)",
            "is_default": not (has_r21d and has_cnx),
        })
    if has_cnx:
        activity_models.append({
            "id": "convnext_bigru",
            "label": "ConvNeXt-Tiny + BiGRU Only (2D+RNN — 0.704 Val Macro-F1)",
            "is_default": False,
        })

    return {
        "player_detectors": detectors,
        "det_resolutions": [
            {"id": 640, "label": "640 px (Fast — Real-Time)"},
            {"id": 768, "label": "768 px (High-Res — Distant Players)"},
        ],
        "activity_models": activity_models,
        "trackers": [
            {"id": "botsort", "label": "BoT-SORT (GMC Camera-Pan Compensation)"},
            {"id": "bytetrack", "label": "ByteTrack (Ultra-Fast Lightweight)"},
        ],
        "inference_backends": [
            {"id": "pytorch", "label": "PyTorch (GPU CUDA FP16 / CPU)"},
            {"id": "onnx", "label": "ONNX Runtime (CPU Edge — 2.4×–19× CPU Speedup)"},
        ],
        "auxiliary": {
            "umpire_pose_available": (weights_dir / "umpire_pose_mlp.pt").exists(),
            "audio_cnn_available": (weights_dir / "activity_audio_cnn.pt").exists(),
            "stumps_detector_available": (weights_dir / "stumps_ball_yolo11n.pt").exists(),
            "onnx_exported": (weights_dir / "edge" / "player_role_yolo11s.onnx").exists(),
        },
    }


@app.get("/api/demos")
def list_demos() -> Dict[str, Any]:
    summaries = _read_json_if_exists(REPORTS_DIR / "demo_summaries.json") or {}
    items = []
    for demo_id in ("wide_demo", "leg_bye_demo", "boundary_four_demo", "boundary_six_demo"):
        vp = DEMOS_VID_DIR / f"{demo_id}.mp4"
        jp = DEMOS_ANN_DIR / f"{demo_id}.json"
        if not vp.exists():
            continue
        meta = summaries.get(demo_id, {})
        items.append({
            "id": demo_id,
            "title": demo_id.replace("_", " ").title(),
            "video_url": f"/api/demos/{demo_id}/video",
            "json_url": f"/api/demos/{demo_id}/annotations/json",
            "csv_url": f"/api/demos/{demo_id}/annotations/csv",
            "video_summary": meta.get("video_summary", {}),
            "processing_fps": meta.get("processing_fps", 0.0),
            "has_annotations": jp.exists(),
        })
    return {"demos": items}


@app.get("/api/demos/{demo_id}")
def get_demo_detail(demo_id: str) -> Dict[str, Any]:
    jp = DEMOS_ANN_DIR / f"{demo_id}.json"
    if not jp.exists():
        raise HTTPException(status_code=404, detail=f"Demo '{demo_id}' annotations not found.")
    data = json.loads(jp.read_text(encoding="utf-8"))
    data["video_url"] = f"/api/demos/{demo_id}/video"
    data["json_url"] = f"/api/demos/{demo_id}/annotations/json"
    data["csv_url"] = f"/api/demos/{demo_id}/annotations/csv"
    data["highlights_url"] = f"/api/demos/{demo_id}/highlights"
    data["report_pdf_url"] = f"/api/demos/{demo_id}/report.pdf"
    return data


@app.get("/api/demos/{demo_id}/video")
def get_demo_video(demo_id: str) -> FileResponse:
    vp = DEMOS_VID_DIR / f"{demo_id}.mp4"
    if not vp.exists():
        raise HTTPException(status_code=404, detail=f"Demo video '{demo_id}' not found.")
    return FileResponse(vp, media_type="video/mp4", filename=vp.name)


@app.get("/api/demos/{demo_id}/annotations/{fmt}")
def download_demo_annotations(demo_id: str, fmt: str) -> FileResponse:
    if fmt not in ("json", "csv"):
        raise HTTPException(status_code=400, detail="Format must be 'json' or 'csv'.")
    fp = DEMOS_ANN_DIR / f"{demo_id}.{fmt}"
    if not fp.exists():
        raise HTTPException(status_code=404, detail=f"Annotation file not found: {fp.name}")
    media = "application/json" if fmt == "json" else "text/csv"
    return FileResponse(fp, media_type=media, filename=fp.name)


def _run_job(job_id: str, input_path: Path, overrides: Dict[str, Any]) -> None:
    job = _jobs[job_id]
    job["status"] = "processing"
    job_dir = JOBS_DIR / job_id
    out_video = job_dir / "annotated.mp4"
    out_json = job_dir / "annotations.json"
    out_csv = job_dir / "annotations.csv"

    def on_progress(cur: int, tot: int) -> None:
        job["current_frame"] = cur
        job["total_frames"] = tot
        job["progress_pct"] = round(min(99.0, (cur / max(tot, 1)) * 100.0), 1)

    def on_frame(vis_bgr) -> None:
        h, w = vis_bgr.shape[:2]
        if w > 640:
            vis_bgr = cv2.resize(vis_bgr, (640, int(h * 640 / w)), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", vis_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
        if ok:
            _job_frames[job_id] = buf.tobytes()

    try:
        pipe = get_pipeline()
        summary = pipe.process_video(
            input_video=input_path,
            output_video=out_video,
            output_json=out_json,
            output_csv=out_csv,
            overrides=overrides,
            progress_cb=on_progress,
            frame_cb=on_frame,
        )
        job["status"] = "completed"
        job["progress_pct"] = 100.0
        job["result"] = summary
        job["video_url"] = f"/api/jobs/{job_id}/video"
        job["json_url"] = f"/api/jobs/{job_id}/annotations/json"
        job["csv_url"] = f"/api/jobs/{job_id}/annotations/csv"
        job["highlights_url"] = f"/api/jobs/{job_id}/highlights"
        job["report_pdf_url"] = f"/api/jobs/{job_id}/report.pdf"
    except Exception as exc:
        job["status"] = "failed"
        job["error"] = str(exc)


@app.post("/api/analyze")
async def analyze_video(
    file: UploadFile = File(...),
    player_detector: str = Form("player_role_yolo11s.pt"),
    det_imgsz: int = Form(640),
    tracker_type: str = Form("botsort"),
    activity_model: str = Form("ensemble"),
    inference_backend: str = Form("pytorch"),
    conf_threshold: float = Form(0.30),
    enable_spatial_refiner: bool = Form(True),
    enable_reid: bool = Form(True),
    enable_pose: bool = Form(True),
    enable_audio: bool = Form(True),
    enable_ball_trail: bool = Form(True),
    pose_fusion_weight: float = Form(0.45),
) -> Dict[str, Any]:
    if not file.filename:
        raise HTTPException(status_code=400, detail="Missing uploaded filename.")
    ext = Path(file.filename).suffix.lower()
    if ext not in (".mp4", ".mov", ".avi", ".mkv", ".webm"):
        raise HTTPException(status_code=400, detail=f"Unsupported video extension '{ext}'. Use MP4/MOV/AVI/MKV.")
    if tracker_type not in ("botsort", "bytetrack"):
        raise HTTPException(status_code=400, detail="tracker_type must be 'botsort' or 'bytetrack'.")
    if activity_model not in ("ensemble", "r2plus1d_18", "convnext_bigru"):
        raise HTTPException(status_code=400, detail="activity_model must be 'ensemble', 'r2plus1d_18', or 'convnext_bigru'.")
    # Restrict detector filename to weights/ to prevent path traversal
    safe_det_name = Path(player_detector).name
    if not (ROOT / "weights" / safe_det_name).exists():
        raise HTTPException(status_code=400, detail=f"Detector checkpoint not found in weights/: {safe_det_name}")

    job_id = uuid.uuid4().hex[:10]
    job_dir = JOBS_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    input_path = job_dir / f"input{ext}"

    with open(input_path, "wb") as buf:
        shutil.copyfileobj(file.file, buf)

    overrides = {
        "player_detector": safe_det_name,
        "det_imgsz": int(det_imgsz),
        "tracker_type": tracker_type,
        "activity_model": activity_model,
        "inference_backend": inference_backend if inference_backend in ("pytorch", "onnx") else "pytorch",
        "conf_threshold": float(conf_threshold),
        "enable_spatial_refiner": bool(enable_spatial_refiner),
        "enable_reid": bool(enable_reid),
        "enable_pose": bool(enable_pose),
        "enable_audio": bool(enable_audio),
        "enable_ball_trail": bool(enable_ball_trail),
        "pose_fusion_weight": float(pose_fusion_weight),
    }

    _jobs[job_id] = {
        "job_id": job_id,
        "filename": file.filename,
        "status": "queued",
        "progress_pct": 0.0,
        "current_frame": 0,
        "total_frames": 0,
        "overrides": overrides,
    }
    _executor.submit(_run_job, job_id, input_path, overrides)
    return {"job_id": job_id, "status": "queued"}


@app.get("/api/jobs/{job_id}")
def get_job_status(job_id: str) -> Dict[str, Any]:
    job = _jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
    return job


@app.get("/api/jobs/{job_id}/video")
def get_job_video(job_id: str) -> FileResponse:
    vp = JOBS_DIR / job_id / "annotated.mp4"
    if not vp.exists():
        raise HTTPException(status_code=404, detail="Processed video not ready.")
    return FileResponse(vp, media_type="video/mp4", filename=f"{job_id}_annotated.mp4")


@app.get("/api/jobs/{job_id}/annotations/{fmt}")
def download_job_annotations(job_id: str, fmt: str) -> FileResponse:
    if fmt not in ("json", "csv"):
        raise HTTPException(status_code=400, detail="Format must be 'json' or 'csv'.")
    fp = JOBS_DIR / job_id / f"annotations.{fmt}"
    if not fp.exists():
        raise HTTPException(status_code=404, detail="Annotation file not ready.")
    media = "application/json" if fmt == "json" else "text/csv"
    return FileResponse(fp, media_type=media, filename=f"{job_id}_annotations.{fmt}")


@app.get("/api/demos/{demo_id}/highlights")
def get_demo_highlights(demo_id: str) -> FileResponse:
    vp = DEMOS_VID_DIR / f"{demo_id}.mp4"
    jp = DEMOS_ANN_DIR / f"{demo_id}.json"
    if not vp.exists() or not jp.exists():
        raise HTTPException(status_code=404, detail=f"Demo '{demo_id}' not found.")
    hl_path = JOBS_DIR / f"{demo_id}_highlights.mp4"
    if not hl_path.exists():
        build_highlight_reel(vp, jp, hl_path)
    return FileResponse(hl_path, media_type="video/mp4", filename=f"{demo_id}_highlights.mp4")


@app.get("/api/jobs/{job_id}/highlights")
def get_job_highlights(job_id: str) -> FileResponse:
    job_dir = JOBS_DIR / job_id
    vp = job_dir / "annotated.mp4"
    jp = job_dir / "annotations.json"
    if not vp.exists() or not jp.exists():
        raise HTTPException(status_code=404, detail="Job video/annotations not ready.")
    hl_path = job_dir / "highlights.mp4"
    if not hl_path.exists():
        build_highlight_reel(vp, jp, hl_path)
    return FileResponse(hl_path, media_type="video/mp4", filename=f"{job_id}_highlights.mp4")


@app.get("/api/jobs/{job_id}/preview.jpg")
def get_job_preview_jpeg(job_id: str) -> Response:
    frame_bytes = _job_frames.get(job_id)
    if not frame_bytes:
        raise HTTPException(status_code=404, detail="No live preview frame yet.")
    return Response(content=frame_bytes, media_type="image/jpeg", headers={"Cache-Control": "no-store"})


@app.get("/api/jobs/{job_id}/stream")
def stream_job_mjpeg(job_id: str) -> StreamingResponse:
    if job_id not in _jobs:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")

    def gen():
        last_sent = None
        for _ in range(400):
            job = _jobs.get(job_id)
            if not job:
                break
            fb = _job_frames.get(job_id)
            if fb and fb is not last_sent:
                last_sent = fb
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + fb + b"\r\n"
            if job["status"] in ("completed", "failed"):
                break
            time.sleep(0.25)

    return StreamingResponse(gen(), media_type="multipart/x-mixed-replace; boundary=frame")


@app.get("/api/demos/{demo_id}/report.pdf")
def get_demo_report_pdf(demo_id: str) -> FileResponse:
    vp = DEMOS_VID_DIR / f"{demo_id}.mp4"
    jp = DEMOS_ANN_DIR / f"{demo_id}.json"
    if not vp.exists() or not jp.exists():
        raise HTTPException(status_code=404, detail=f"Demo '{demo_id}' not found.")
    pdf_path = JOBS_DIR / f"{demo_id}_report.pdf"
    build_match_report_pdf(vp, jp, pdf_path, title=demo_id.replace("_", " ").title())
    return FileResponse(pdf_path, media_type="application/pdf", filename=f"{demo_id}_match_report.pdf")


@app.get("/api/jobs/{job_id}/report.pdf")
def get_job_report_pdf(job_id: str) -> FileResponse:
    job_dir = JOBS_DIR / job_id
    vp = job_dir / "annotated.mp4"
    jp = job_dir / "annotations.json"
    if not vp.exists() or not jp.exists():
        raise HTTPException(status_code=404, detail="Job video/annotations not ready.")
    pdf_path = job_dir / "match_report.pdf"
    title = _jobs.get(job_id, {}).get("filename", job_id)
    build_match_report_pdf(vp, jp, pdf_path, title=title)
    return FileResponse(pdf_path, media_type="application/pdf", filename=f"{job_id}_match_report.pdf")


def _run_url_job(job_id: str, url: str, start_sec: float, duration_sec: float, overrides: Dict[str, Any]) -> None:
    job = _jobs[job_id]
    job["status"] = "downloading"
    job_dir = JOBS_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    raw_dl = job_dir / "yt_raw.mp4"
    trimmed = job_dir / "input_trimmed.mp4"

    try:
        dl = subprocess.run(
            [
                YTDLP_BIN, "--ffmpeg-location", FFMPEG_BIN,
                "-f", "bestvideo[height<=720][ext=mp4]+bestaudio[ext=m4a]/best[height<=720][ext=mp4]/best[height<=720]",
                "--merge-output-format", "mp4", "--no-playlist",
                "-o", str(raw_dl), url,
            ],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=120,
        )
        if dl.returncode != 0 or not raw_dl.exists():
            raise RuntimeError(f"YouTube download failed: {dl.stderr[-300:]}")

        trim = subprocess.run(
            [
                FFMPEG_BIN, "-y", "-ss", f"{max(0.0, start_sec):.2f}", "-i", str(raw_dl),
                "-t", f"{min(max(2.0, duration_sec), 30.0):.2f}",
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-c:a", "aac", "-b:a", "64k", str(trimmed),
            ],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=60,
        )
        src_for_pipe = trimmed if (trim.returncode == 0 and trimmed.exists()) else raw_dl
        _run_job(job_id, src_for_pipe, overrides)
    except Exception as exc:
        job["status"] = "failed"
        job["error"] = str(exc)


@app.post("/api/analyze-url")
async def analyze_youtube_url(
    url: str = Form(...),
    start_sec: float = Form(0.0),
    duration_sec: float = Form(10.0),
    player_detector: str = Form("player_role_yolo11s.pt"),
    det_imgsz: int = Form(640),
    tracker_type: str = Form("botsort"),
    activity_model: str = Form("ensemble"),
    inference_backend: str = Form("pytorch"),
    conf_threshold: float = Form(0.30),
    enable_spatial_refiner: bool = Form(True),
    enable_reid: bool = Form(True),
    enable_pose: bool = Form(True),
    enable_audio: bool = Form(True),
    enable_ball_trail: bool = Form(True),
    pose_fusion_weight: float = Form(0.45),
) -> Dict[str, Any]:
    if not (url.startswith("http://") or url.startswith("https://")):
        raise HTTPException(status_code=400, detail="URL must start with http:// or https://")
    safe_det_name = Path(player_detector).name
    if not (ROOT / "weights" / safe_det_name).exists():
        raise HTTPException(status_code=400, detail=f"Detector not found in weights/: {safe_det_name}")

    job_id = uuid.uuid4().hex[:10]
    overrides = {
        "player_detector": safe_det_name,
        "det_imgsz": int(det_imgsz),
        "tracker_type": tracker_type,
        "activity_model": activity_model,
        "inference_backend": inference_backend if inference_backend in ("pytorch", "onnx") else "pytorch",
        "conf_threshold": float(conf_threshold),
        "enable_spatial_refiner": bool(enable_spatial_refiner),
        "enable_reid": bool(enable_reid),
        "enable_pose": bool(enable_pose),
        "enable_audio": bool(enable_audio),
        "enable_ball_trail": bool(enable_ball_trail),
        "pose_fusion_weight": float(pose_fusion_weight),
    }
    _jobs[job_id] = {
        "job_id": job_id,
        "filename": f"YouTube ({start_sec:.0f}s+{duration_sec:.0f}s)",
        "status": "queued",
        "progress_pct": 0.0,
        "current_frame": 0,
        "total_frames": 0,
        "overrides": overrides,
    }
    _executor.submit(_run_url_job, job_id, url, float(start_sec), float(duration_sec), overrides)
    return {"job_id": job_id, "status": "queued"}


def _run_compare_job(cmp_id: str, input_path: Path, cfg_a: Dict[str, Any], cfg_b: Dict[str, Any]) -> None:
    cmp = _comparisons[cmp_id]
    cmp["status"] = "processing"
    cmp_dir = JOBS_DIR / f"cmp_{cmp_id}"
    try:
        pipe = get_pipeline()
        cmp["stage"] = "Running Config A..."
        res_a = pipe.process_video(
            input_video=input_path,
            output_video=cmp_dir / "out_a.mp4",
            output_json=cmp_dir / "ann_a.json",
            output_csv=cmp_dir / "ann_a.csv",
            overrides=cfg_a,
        )
        cmp["progress_pct"] = 50.0
        cmp["stage"] = "Running Config B..."
        res_b = pipe.process_video(
            input_video=input_path,
            output_video=cmp_dir / "out_b.mp4",
            output_json=cmp_dir / "ann_b.json",
            output_csv=cmp_dir / "ann_b.csv",
            overrides=cfg_b,
        )
        cmp["status"] = "completed"
        cmp["progress_pct"] = 100.0
        cmp["stage"] = "Completed"
        cmp["result_a"] = {
            "video_url": f"/api/compare/{cmp_id}/video/a",
            "video_summary": res_a["video_summary"],
            "processing_fps": res_a["processing_fps"],
            "reid_relinks": res_a["reid_relinks"],
            "models_used": res_a["models_used"],
            "stage_ms_per_frame": res_a["stage_ms_per_frame"],
        }
        cmp["result_b"] = {
            "video_url": f"/api/compare/{cmp_id}/video/b",
            "video_summary": res_b["video_summary"],
            "processing_fps": res_b["processing_fps"],
            "reid_relinks": res_b["reid_relinks"],
            "models_used": res_b["models_used"],
            "stage_ms_per_frame": res_b["stage_ms_per_frame"],
        }
    except Exception as exc:
        cmp["status"] = "failed"
        cmp["error"] = str(exc)


@app.post("/api/compare")
async def compare_models(
    file: UploadFile = File(...),
    detector_a: str = Form("player_role_yolo11s.pt"),
    imgsz_a: int = Form(640),
    activity_a: str = Form("r2plus1d_18"),
    tracker_a: str = Form("botsort"),
    backend_a: str = Form("pytorch"),
    detector_b: str = Form("player_role_yolo11m.pt"),
    imgsz_b: int = Form(768),
    activity_b: str = Form("ensemble"),
    tracker_b: str = Form("botsort"),
    backend_b: str = Form("pytorch"),
) -> Dict[str, Any]:
    if not file.filename:
        raise HTTPException(status_code=400, detail="Missing uploaded filename.")
    ext = Path(file.filename).suffix.lower()
    if ext not in (".mp4", ".mov", ".avi", ".mkv", ".webm"):
        raise HTTPException(status_code=400, detail="Unsupported video extension.")
    cmp_id = uuid.uuid4().hex[:10]
    cmp_dir = JOBS_DIR / f"cmp_{cmp_id}"
    cmp_dir.mkdir(parents=True, exist_ok=True)
    input_path = cmp_dir / f"input{ext}"
    with open(input_path, "wb") as buf:
        shutil.copyfileobj(file.file, buf)

    cfg_a = {"player_detector": Path(detector_a).name, "det_imgsz": int(imgsz_a), "activity_model": activity_a, "tracker_type": tracker_a, "inference_backend": backend_a}
    cfg_b = {"player_detector": Path(detector_b).name, "det_imgsz": int(imgsz_b), "activity_model": activity_b, "tracker_type": tracker_b, "inference_backend": backend_b}
    _comparisons[cmp_id] = {"cmp_id": cmp_id, "status": "queued", "progress_pct": 0.0, "stage": "Queued"}
    _executor.submit(_run_compare_job, cmp_id, input_path, cfg_a, cfg_b)
    return {"cmp_id": cmp_id, "status": "queued"}


@app.get("/api/compare/{cmp_id}")
def get_compare_status(cmp_id: str) -> Dict[str, Any]:
    cmp = _comparisons.get(cmp_id)
    if cmp is None:
        raise HTTPException(status_code=404, detail=f"Comparison '{cmp_id}' not found.")
    return cmp


@app.get("/api/compare/{cmp_id}/video/{side}")
def get_compare_video(cmp_id: str, side: str) -> FileResponse:
    if side not in ("a", "b"):
        raise HTTPException(status_code=400, detail="Side must be 'a' or 'b'.")
    vp = JOBS_DIR / f"cmp_{cmp_id}" / f"out_{side}.mp4"
    if not vp.exists():
        raise HTTPException(status_code=404, detail="Comparison video not ready.")
    return FileResponse(vp, media_type="video/mp4", filename=f"compare_{cmp_id}_{side}.mp4")


def _run_over_job(over_id: str, saved_files: List[tuple[str, Path]], overrides: Dict[str, Any]) -> None:
    ov = _overs[over_id]
    ov["status"] = "processing"
    ov_dir = JOBS_DIR / f"over_{over_id}"
    n = len(saved_files)
    balls = []
    counts = {"Wide": 0, "Leg Bye": 0, "Boundary": 0, "Normal": 0}
    code_map = {"Wide": "WD", "Leg Bye": "LB", "Boundary": "4/6", "Normal": "•"}
    out_videos: List[Path] = []

    try:
        pipe = get_pipeline()
        for idx, (orig_name, in_p) in enumerate(saved_files):
            ov["stage"] = f"Analyzing Delivery {idx + 1} / {n}: {orig_name}"
            out_v = ov_dir / f"ball_{idx}.mp4"
            out_j = ov_dir / f"ball_{idx}.json"
            res = pipe.process_video(input_video=in_p, output_video=out_v, output_json=out_j, overrides=overrides)
            out_videos.append(out_v)
            outcome = res["video_summary"]["predicted_outcome"]
            counts[outcome] = counts.get(outcome, 0) + 1
            balls.append({
                "ball_num": idx + 1,
                "filename": orig_name,
                "outcome": outcome,
                "code": code_map.get(outcome, "•"),
                "peak_confidence": res["video_summary"]["peak_confidence"],
                "processing_fps": res["processing_fps"],
                "video_url": f"/api/over/{over_id}/ball/{idx}/video",
            })
            ov["progress_pct"] = round(((idx + 1) / max(n, 1)) * 92.0, 1)

        # Stitch combined full-over reel via FFmpeg (normalized to 720p H.264)
        reel_path = ov_dir / "over_reel.mp4"
        if len(out_videos) == 1:
            shutil.copy2(out_videos[0], reel_path)
        elif len(out_videos) > 1:
            norm_clips = []
            for idx, vp in enumerate(out_videos):
                np_clip = ov_dir / f"norm_{idx}.mp4"
                subprocess.run(
                    [
                        FFMPEG_BIN, "-y", "-i", str(vp),
                        "-vf", "scale=960:540:force_original_aspect_ratio=decrease,pad=960:540:(ow-iw)/2:(oh-ih)/2,fps=25",
                        "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p", "-an", str(np_clip),
                    ],
                    stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=60,
                )
                if np_clip.exists():
                    norm_clips.append(np_clip)
            if norm_clips:
                lst = ov_dir / "concat.txt"
                lst.write_text("\n".join(f"file '{p.resolve().as_posix()}'" for p in norm_clips), encoding="utf-8")
                subprocess.run(
                    [FFMPEG_BIN, "-y", "-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy", "-movflags", "+faststart", str(reel_path)],
                    stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=60,
                )

        ov["status"] = "completed"
        ov["progress_pct"] = 100.0
        ov["stage"] = "Over Scorecard Ready"
        ov["scorecard"] = {
            "total_deliveries": n,
            "legal_deliveries": n - counts["Wide"],
            "extras_count": counts["Wide"] + counts["Leg Bye"],
            "counts": counts,
            "balls": balls,
            "reel_url": f"/api/over/{over_id}/reel" if reel_path.exists() else None,
        }
    except Exception as exc:
        ov["status"] = "failed"
        ov["error"] = str(exc)


@app.post("/api/over-scorecard")
async def create_over_scorecard(
    files: List[UploadFile] = File(...),
    player_detector: str = Form("player_role_yolo11s.pt"),
    det_imgsz: int = Form(640),
    activity_model: str = Form("ensemble"),
    tracker_type: str = Form("botsort"),
    inference_backend: str = Form("pytorch"),
) -> Dict[str, Any]:
    if not files or len(files) > 12:
        raise HTTPException(status_code=400, detail="Upload between 1 and 12 delivery clips.")
    over_id = uuid.uuid4().hex[:10]
    ov_dir = JOBS_DIR / f"over_{over_id}"
    ov_dir.mkdir(parents=True, exist_ok=True)

    saved: List[tuple[str, Path]] = []
    for idx, f in enumerate(files):
        ext = Path(f.filename or f"ball_{idx}.mp4").suffix.lower() or ".mp4"
        if ext not in (".mp4", ".mov", ".avi", ".mkv", ".webm"):
            raise HTTPException(status_code=400, detail=f"Unsupported file extension: {ext}")
        dst = ov_dir / f"in_{idx}{ext}"
        with open(dst, "wb") as buf:
            shutil.copyfileobj(f.file, buf)
        saved.append((f.filename or f"Ball {idx + 1}", dst))

    overrides = {
        "player_detector": Path(player_detector).name,
        "det_imgsz": int(det_imgsz),
        "activity_model": activity_model,
        "tracker_type": tracker_type,
        "inference_backend": inference_backend if inference_backend in ("pytorch", "onnx") else "pytorch",
    }
    _overs[over_id] = {"over_id": over_id, "status": "queued", "progress_pct": 0.0, "stage": "Queued"}
    _executor.submit(_run_over_job, over_id, saved, overrides)
    return {"over_id": over_id, "status": "queued", "num_deliveries": len(saved)}


@app.get("/api/over/{over_id}")
def get_over_status(over_id: str) -> Dict[str, Any]:
    ov = _overs.get(over_id)
    if ov is None:
        raise HTTPException(status_code=404, detail=f"Over job '{over_id}' not found.")
    return ov


@app.get("/api/over/{over_id}/ball/{idx}/video")
def get_over_ball_video(over_id: str, idx: int) -> FileResponse:
    vp = JOBS_DIR / f"over_{over_id}" / f"ball_{idx}.mp4"
    if not vp.exists():
        raise HTTPException(status_code=404, detail="Delivery video not ready.")
    return FileResponse(vp, media_type="video/mp4", filename=f"over_{over_id}_ball_{idx+1}.mp4")


@app.get("/api/over/{over_id}/reel")
def get_over_reel(over_id: str) -> FileResponse:
    rp = JOBS_DIR / f"over_{over_id}" / "over_reel.mp4"
    if not rp.exists():
        raise HTTPException(status_code=404, detail="Combined over reel not ready.")
    return FileResponse(rp, media_type="video/mp4", filename=f"over_{over_id}_full_reel.mp4")


@app.get("/api/metrics")
def get_metrics() -> Dict[str, Any]:
    return {
        "detector_yolo11s": _read_json_if_exists(REPORTS_DIR / "detector_yolo11s_metrics.json"),
        "detector_yolo11m": _read_json_if_exists(REPORTS_DIR / "detector_yolo11m_metrics.json"),
        "detector_active": _read_json_if_exists(REPORTS_DIR / "detector_test_metrics.json"),
        "activity_video": _read_json_if_exists(REPORTS_DIR / "activity_video_metrics.json"),
        "activity_convnext": _read_json_if_exists(REPORTS_DIR / "activity_convnext_bigru_metrics.json"),
        "activity_ensemble": _read_json_if_exists(REPORTS_DIR / "activity_ensemble_ablation.json"),
        "activity_pose": _read_json_if_exists(REPORTS_DIR / "activity_pose_metrics.json"),
        "activity_audio": _read_json_if_exists(REPORTS_DIR / "activity_audio_metrics.json"),
        "pose_fusion_benchmark": _read_json_if_exists(REPORTS_DIR / "pose_fusion_benchmark.json"),
        "edge_benchmark": _read_json_if_exists(REPORTS_DIR / "edge_benchmark.json"),
        "stumps_detector": _read_json_if_exists(REPORTS_DIR / "stumps_detector_metrics.json"),
        "tracking_ablation": _read_json_if_exists(REPORTS_DIR / "tracking_ablation.json"),
        "demo_summaries": _read_json_if_exists(REPORTS_DIR / "demo_summaries.json"),
        "figures": [
            f"/figures/{p.name}"
            for p in sorted((REPORTS_DIR / "figures").glob("*.png"))
        ] if (REPORTS_DIR / "figures").exists() else [],
    }
