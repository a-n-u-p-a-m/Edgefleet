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
import sys
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".ultralytics"))

from src.pipeline import CricketAnalyticsPipeline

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
            if name.startswith("activity_") or name.startswith("umpire_") or "pose" in name.lower():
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
        "auxiliary": {
            "umpire_pose_available": (weights_dir / "umpire_pose_mlp.pt").exists(),
            "audio_cnn_available": (weights_dir / "activity_audio_cnn.pt").exists(),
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

    try:
        pipe = get_pipeline()
        summary = pipe.process_video(
            input_video=input_path,
            output_video=out_video,
            output_json=out_json,
            output_csv=out_csv,
            overrides=overrides,
            progress_cb=on_progress,
        )
        job["status"] = "completed"
        job["progress_pct"] = 100.0
        job["result"] = summary
        job["video_url"] = f"/api/jobs/{job_id}/video"
        job["json_url"] = f"/api/jobs/{job_id}/annotations/json"
        job["csv_url"] = f"/api/jobs/{job_id}/annotations/csv"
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


@app.get("/api/metrics")
def get_metrics() -> Dict[str, Any]:
    return {
        "detector_yolo11s": _read_json_if_exists(REPORTS_DIR / "detector_yolo11s_metrics.json"),
        "detector_yolo11m": _read_json_if_exists(REPORTS_DIR / "detector_yolo11m_metrics.json"),
        "detector_active": _read_json_if_exists(REPORTS_DIR / "detector_test_metrics.json"),
        "activity_video": _read_json_if_exists(REPORTS_DIR / "activity_video_metrics.json"),
        "activity_convnext": _read_json_if_exists(REPORTS_DIR / "activity_convnext_metrics.json"),
        "activity_ensemble": _read_json_if_exists(REPORTS_DIR / "activity_ensemble_ablation.json"),
        "activity_pose": _read_json_if_exists(REPORTS_DIR / "activity_pose_metrics.json"),
        "activity_audio": _read_json_if_exists(REPORTS_DIR / "activity_audio_metrics.json"),
        "tracking_ablation": _read_json_if_exists(REPORTS_DIR / "tracking_ablation.json"),
        "demo_summaries": _read_json_if_exists(REPORTS_DIR / "demo_summaries.json"),
        "figures": [
            f"/figures/{p.name}"
            for p in sorted((REPORTS_DIR / "figures").glob("*.png"))
        ] if (REPORTS_DIR / "figures").exists() else [],
    }
