"""One-Click Per-Video Match Analytics PDF Report Generator.

Generates a clean 1-page executive PDF report for any processed video (custom upload,
YouTube clip, or preset demo) containing:
  - Predicted outcome, peak confidence, FPS, active models, ReID relinks & shot cuts
  - 3 annotated keyframe snapshots (Start, Peak Event, End)
  - Embedded matplotlib Activity Probability Timeline chart + 2D Field Spatial Heatmap
  - Detected delivery event interval log and role occupancy summary
"""

from __future__ import annotations

import base64
import io
import json
import shutil
import subprocess
from pathlib import Path
from typing import Dict, List

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.visualization.highlights import extract_event_intervals

ROLE_COLORS = {
    "Striker": "#22c55e",
    "Non-Striker": "#06b6d4",
    "Umpire": "#ef4444",
    "Wicketkeeper": "#f59e0b",
    "Other Person": "#94a3b8",
}


def _png_b64_from_fig(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=140, bbox_inches="tight")
    plt.close(fig)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _extract_keyframes(video_path: Path, peak_frame: int, total_frames: int) -> List[tuple[str, str]]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return []
    picks = [
        ("Opening Frame", max(0, int(total_frames * 0.15))),
        ("Peak Event Frame", max(0, min(peak_frame, max(0, total_frames - 1)))),
        ("Closing Frame", max(0, int(total_frames * 0.85))),
    ]
    out: List[tuple[str, str]] = []
    for title, fidx in picks:
        cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
        ret, frame = cap.read()
        if ret and frame is not None:
            h, w = frame.shape[:2]
            if w > 480:
                frame = cv2.resize(frame, (480, int(h * 480 / w)), interpolation=cv2.INTER_AREA)
            ok, enc = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
            if ok:
                out.append((title, "data:image/jpeg;base64," + base64.b64encode(enc.tobytes()).decode("ascii")))
    cap.release()
    return out


def _plot_timeline_and_heatmap(payload: Dict) -> tuple[str, str]:
    frames = payload.get("frames", [])
    if not frames:
        return "", ""

    ts = [f["timestamp_sec"] for f in frames]
    w_p = [f["activity"]["probabilities"].get("Wide", 0.0) for f in frames]
    lb_p = [f["activity"]["probabilities"].get("Leg Bye", 0.0) for f in frames]
    b_p = [f["activity"]["probabilities"].get("Boundary", 0.0) for f in frames]
    n_p = [f["activity"]["probabilities"].get("Normal", 0.0) for f in frames]

    fig1, ax1 = plt.subplots(figsize=(6.4, 2.35))
    ax1.plot(ts, w_p, label="Wide", color="#f97316", lw=1.8)
    ax1.plot(ts, lb_p, label="Leg Bye", color="#a855f7", lw=1.8)
    ax1.plot(ts, b_p, label="Boundary", color="#10b981", lw=1.8)
    ax1.plot(ts, n_p, label="Normal", color="#64748b", lw=1.3, ls="--")
    ax1.set_ylim(0, 1.05)
    ax1.set_xlabel("Time (s)", fontsize=8)
    ax1.set_ylabel("Probability", fontsize=8)
    ax1.set_title("Multi-Cue Activity Probability Timeline", fontsize=9.5, fontweight="bold")
    ax1.grid(alpha=0.25)
    ax1.legend(loc="upper right", fontsize=7.5, ncol=4)
    tl_uri = _png_b64_from_fig(fig1)

    res = payload.get("resolution", [1280, 720])
    fw, fh = max(1, int(res[0])), max(1, int(res[1]))
    fig2, ax2 = plt.subplots(figsize=(4.2, 2.35))
    ax2.set_facecolor("#14532d")
    # Draw pitch strip reference
    ax2.add_patch(plt.Rectangle((0.40, 0.22), 0.20, 0.56, facecolor="#d6c59f", alpha=0.45, edgecolor="#facc15", lw=1))
    role_pts: Dict[str, List[tuple[float, float]]] = {}
    ball_pts: List[tuple[float, float]] = []
    for f in frames:
        for p in f.get("players", []):
            x1, y1, x2, y2 = p["bbox_xyxy"]
            role_pts.setdefault(p["role"], []).append((0.5 * (x1 + x2) / fw, y2 / fh))
        if f.get("ball_pos"):
            bx, by = f["ball_pos"]
            ball_pts.append((bx / fw, by / fh))

    for role, pts in role_pts.items():
        xs, ys = zip(*pts)
        ax2.scatter(xs, ys, s=10, alpha=0.55, color=ROLE_COLORS.get(role, "#cbd5e1"), label=role)
    if len(ball_pts) >= 2:
        bxs, bys = zip(*ball_pts)
        ax2.plot(bxs, bys, color="#fde047", lw=1.8, alpha=0.9, label="Ball Path")
    ax2.set_xlim(0, 1)
    ax2.set_ylim(1, 0)
    ax2.set_xticks([])
    ax2.set_yticks([])
    ax2.set_title("2D Field Role Occupancy & Ball Path", fontsize=9.5, fontweight="bold")
    if role_pts or ball_pts:
        ax2.legend(loc="lower right", fontsize=6.5, framealpha=0.8)
    hm_uri = _png_b64_from_fig(fig2)
    return tl_uri, hm_uri


def build_match_report_pdf(video_path: Path, json_path: Path, out_pdf: Path, title: str = "Cricket Match Analytics") -> Path:
    """Render a 1-page executive Match Analytics PDF report for a processed clip."""
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    frames = payload.get("frames", [])
    vs = payload.get("video_summary", {})
    models = payload.get("models_used", {})

    # Locate peak event frame
    peak_idx = len(frames) // 2
    best_p = -1.0
    outcome = vs.get("predicted_outcome", "Normal")
    for f in frames:
        p = float(f["activity"]["probabilities"].get(outcome, 0.0))
        if p > best_p:
            best_p = p
            peak_idx = int(f["frame_idx"])

    keyframes = _extract_keyframes(video_path, peak_idx, len(frames))
    tl_uri, hm_uri = _plot_timeline_and_heatmap(payload)
    intervals = extract_event_intervals(frames)

    # Role presence summary
    role_frames: Dict[str, int] = {}
    unique_tracks: set[int] = set()
    for f in frames:
        seen_in_f = set()
        for p in f.get("players", []):
            seen_in_f.add(p["role"])
            if p["track_id"] >= 0:
                unique_tracks.add(int(p["track_id"]))
        for r in seen_in_f:
            role_frames[r] = role_frames.get(r, 0) + 1

    kf_html = "".join(
        f"<div class='kf'><img src='{uri}'/><div class='cap'>{cap}</div></div>"
        for cap, uri in keyframes
    )
    ev_rows = "".join(
        f"<tr><td><strong>{lbl}</strong></td><td>{st_s:.2f}s &ndash; {en_s:.2f}s</td>"
        f"<td>{en_s - st_s:.2f}s</td></tr>"
        for st_s, en_s, lbl in intervals
    ) or "<tr><td colspan='3'>No non-Normal event triggered</td></tr>"

    role_rows = "".join(
        f"<tr><td>{r}</td><td>{cnt} frames ({cnt/max(len(frames),1)*100:.0f}%)</td></tr>"
        for r, cnt in sorted(role_frames.items(), key=lambda kv: -kv[1])
    ) or "<tr><td colspan='2'>No players tracked</td></tr>"

    html = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="UTF-8"><title>{title} — Match Analytics Report</title>
<style>
  @page {{ size: A4; margin: 11mm; }}
  body {{ font-family: 'Segoe UI', Arial, sans-serif; color: #0f172a; font-size: 9pt; margin: 0; }}
  .hero {{ background: linear-gradient(135deg,#0f172a,#0f766e); color:#fff; padding: 13px 16px; border-radius: 8px; margin-bottom: 10px; }}
  .hero h1 {{ margin:0 0 3px 0; font-size: 14.5pt; }}
  .hero .sub {{ font-size: 8.2pt; color:#cbd5e1; }}
  .kpis {{ display:grid; grid-template-columns: repeat(4,1fr); gap:8px; margin-bottom:10px; }}
  .kpi {{ background:#f8fafc; border:1px solid #e2e8f0; border-top:3px solid #0f766e; border-radius:6px; padding:7px 9px; }}
  .kpi .v {{ font-size:13pt; font-weight:800; }}
  .kpi .l {{ font-size:7.4pt; color:#475569; }}
  .kf-row {{ display:grid; grid-template-columns: repeat(3,1fr); gap:8px; margin:8px 0 10px 0; }}
  .kf img {{ width:100%; border-radius:5px; border:1px solid #cbd5e1; }}
  .kf .cap {{ font-size:7.5pt; text-align:center; color:#475569; margin-top:2px; }}
  .charts {{ display:grid; grid-template-columns: 1.45fr 1fr; gap:8px; margin-bottom:10px; }}
  .charts img {{ width:100%; border:1px solid #e2e8f0; border-radius:5px; }}
  .tables {{ display:grid; grid-template-columns: 1fr 1fr; gap:10px; }}
  table {{ width:100%; border-collapse:collapse; font-size:8.2pt; }}
  th {{ background:#1e293b; color:#fff; padding:5px 7px; text-align:left; }}
  td {{ border-bottom:1px solid #e2e8f0; padding:4.5px 7px; }}
  h3 {{ margin:4px 0 5px 0; font-size:9.5pt; color:#0f172a; border-bottom:1.5px solid #0f766e; padding-bottom:2px; }}
</style></head><body>
<div class="hero">
  <h1>EdgeFleet.AI Match Analytics Report — {title}</h1>
  <div class="sub">
    Detector: {models.get('player_detector','YOLO11s')} @ {models.get('det_imgsz',640)}px ·
    Tracker: {models.get('tracker','botsort')} ·
    Activity: {models.get('activity_model','ensemble')} ·
    Engine: {models.get('inference_backend','pytorch')}
  </div>
</div>
<div class="kpis">
  <div class="kpi"><div class="v">{outcome}</div><div class="l">Predicted Outcome</div></div>
  <div class="kpi"><div class="v">{vs.get('peak_confidence',0)*100:.1f}%</div><div class="l">Peak Confidence</div></div>
  <div class="kpi"><div class="v">{payload.get('processing_fps',0):.1f} FPS</div><div class="l">{len(frames)} frames processed</div></div>
  <div class="kpi"><div class="v">{len(unique_tracks)} tracks</div><div class="l">{payload.get('reid_relinks',0)} ReID relinks · {payload.get('shot_cuts_detected',0)} cuts</div></div>
</div>
<h3>Key Annotated Frames</h3>
<div class="kf-row">{kf_html}</div>
<div class="charts">
  <img src="{tl_uri}" alt="Timeline"/>
  <img src="{hm_uri}" alt="Field Heatmap"/>
</div>
<div class="tables">
  <div><h3>Detected Event Windows</h3><table><thead><tr><th>Event</th><th>Window</th><th>Duration</th></tr></thead><tbody>{ev_rows}</tbody></table></div>
  <div><h3>Tracked Player Role Presence</h3><table><thead><tr><th>Player Role</th><th>Visibility</th></tr></thead><tbody>{role_rows}</tbody></table></div>
</div>
</body></html>"""

    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    tmp_html = out_pdf.with_suffix(".html")
    tmp_html.write_text(html, encoding="utf-8")

    edge_exe = Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")
    if not edge_exe.exists():
        edge_exe = Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe")
    if not edge_exe.exists():
        chrome = shutil.which("chromium") or shutil.which("google-chrome") or shutil.which("msedge")
        edge_exe = Path(chrome) if chrome else Path("")

    if edge_exe and edge_exe.exists():
        prof = out_pdf.parent / f"_pdf_prof_{out_pdf.stem}"
        prof.mkdir(parents=True, exist_ok=True)
        cmd = [
            str(edge_exe),
            "--headless=new",
            "--disable-gpu",
            "--no-sandbox",
            "--no-first-run",
            f"--user-data-dir={prof}",
            "--no-pdf-header-footer",
            f"--print-to-pdf={out_pdf}",
            tmp_html.resolve().as_uri(),
        ]
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=30)
        shutil.rmtree(prof, ignore_errors=True)
        tmp_html.unlink(missing_ok=True)
        if res.returncode == 0 and out_pdf.exists():
            return out_pdf

    # Fallback: save matplotlib single-page PDF if no browser binary (e.g., minimal Linux Docker)
    fig, ax = plt.subplots(figsize=(8.27, 11.69))
    ax.axis("off")
    ax.text(0.05, 0.94, f"EdgeFleet.AI Match Analytics Report — {title}", fontsize=14, fontweight="bold")
    ax.text(0.05, 0.89, f"Outcome: {outcome} ({vs.get('peak_confidence',0)*100:.1f}% peak) | {payload.get('processing_fps',0):.1f} FPS | {len(unique_tracks)} tracks", fontsize=10)
    fig.savefig(out_pdf, format="pdf")
    plt.close(fig)
    tmp_html.unlink(missing_ok=True)
    return out_pdf
