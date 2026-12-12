"""Render a publication-grade 4-page TECHNICAL_REPORT.pdf from live project metrics and figures."""

from __future__ import annotations

import base64
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "reports" / "figures"


def img_data_uri(path: Path) -> str:
    if not path.exists():
        return ""
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def build_html() -> str:
    d_s = json.loads((ROOT / "reports" / "detector_yolo11s_metrics.json").read_text(encoding="utf-8"))
    d_m = json.loads((ROOT / "reports" / "detector_yolo11m_metrics.json").read_text(encoding="utf-8"))
    ens = json.loads((ROOT / "reports" / "activity_ensemble_ablation.json").read_text(encoding="utf-8"))
    pose_m = json.loads((ROOT / "reports" / "activity_pose_metrics.json").read_text(encoding="utf-8"))
    aud_m = json.loads((ROOT / "reports" / "activity_audio_metrics.json").read_text(encoding="utf-8"))
    trk_m = json.loads((ROOT / "reports" / "tracking_ablation.json").read_text(encoding="utf-8"))
    demo_m = json.loads((ROOT / "reports" / "demo_summaries.json").read_text(encoding="utf-8"))

    figs = {
        "qual": img_data_uri(FIG_DIR / "qualitative_demo_frames.png"),
        "upg": img_data_uri(FIG_DIR / "model_upgrade_ablations.png"),
        "trk_ab": img_data_uri(FIG_DIR / "tracking_role_refiner_ablation.png"),
        "act_cm": img_data_uri(FIG_DIR / "activity_confusion_matrices.png"),
        "lat": img_data_uri(FIG_DIR / "pipeline_latency_breakdown.png"),
    }

    mean_fps = sum(d["processing_fps"] for d in demo_m.values()) / max(len(demo_m), 1)
    r1 = ens["r2plus1d_18"]
    r2 = ens["convnext_bigru"]
    re = ens["video_ensemble"]
    rav = ens["audio_visual_ensemble"]

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>EdgeFleet.AI Technical Report — Cricket CV Analytics</title>
<style>
  @page {{ size: A4; margin: 11mm 12mm 11mm 12mm; }}
  * {{ box-sizing: border-box; }}
  body {{
    font-family: 'Segoe UI', -apple-system, BlinkMacSystemFont, Roboto, Arial, sans-serif;
    color: #0f172a; font-size: 8.9pt; line-height: 1.40; margin: 0;
  }}
  .hero {{
    background: linear-gradient(135deg, #0f172a 0%, #1e293b 62%, #0f766e 100%);
    color: #f8fafc; padding: 16px 20px; border-radius: 9px; margin-bottom: 12px;
  }}
  .hero .eyebrow {{ font-size: 8pt; letter-spacing: 1.1px; text-transform: uppercase; color: #5eead4; font-weight: 700; margin-bottom: 3px; }}
  .hero h1 {{ font-size: 16.5pt; margin: 0 0 5px 0; line-height: 1.18; }}
  .hero .meta {{ font-size: 8.4pt; color: #cbd5e1; }}
  .kpi-grid {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 9px; margin: 10px 0 12px 0; }}
  .kpi {{ background: #f8fafc; border: 1px solid #e2e8f0; border-top: 3px solid #0f766e; border-radius: 6px; padding: 8px 10px; }}
  .kpi .val {{ font-size: 13.5pt; font-weight: 800; color: #0f172a; }}
  .kpi .lbl {{ font-size: 7.5pt; color: #475569; margin-top: 2px; }}
  h2 {{ font-size: 11.4pt; color: #0f172a; border-bottom: 2px solid #0f766e; padding-bottom: 2px; margin: 11px 0 6px 0; page-break-after: avoid; }}
  h3 {{ font-size: 9.6pt; color: #1e293b; margin: 8px 0 4px 0; page-break-after: avoid; }}
  p {{ margin: 0 0 6px 0; text-align: justify; }}
  ul, ol {{ margin: 3px 0 6px 0; padding-left: 17px; }}
  li {{ margin-bottom: 3px; }}
  code {{ font-family: Consolas, monospace; background: #f1f5f9; padding: 1px 3px; border-radius: 3px; font-size: 8.1pt; }}
  table {{ width: 100%; border-collapse: collapse; margin: 6px 0 9px 0; font-size: 8.2pt; page-break-inside: avoid; }}
  th {{ background: #1e293b; color: #f8fafc; text-align: left; padding: 5px 7px; font-weight: 600; }}
  td {{ border-bottom: 1px solid #e2e8f0; padding: 4.5px 7px; }}
  tr:nth-child(even) td {{ background: #f8fafc; }}
  .num {{ text-align: center; }}
  .fig {{ margin: 7px 0 9px 0; text-align: center; page-break-inside: avoid; }}
  .fig img {{ max-width: 100%; border: 1px solid #e2e8f0; border-radius: 5px; }}
  .fig .cap {{ font-size: 7.7pt; color: #475569; margin-top: 3px; font-style: italic; }}
  .two-col {{ display: grid; grid-template-columns: 1fr 1fr; gap: 10px; align-items: start; page-break-inside: avoid; }}
  .callout {{ background: #f0fdfa; border-left: 3.5px solid #0f766e; padding: 6px 10px; border-radius: 0 5px 5px 0; margin: 6px 0; font-size: 8.3pt; }}
  .page-break {{ page-break-before: always; }}
</style>
</head>
<body>

<div class="hero">
  <div class="eyebrow">EdgeFleet.AI Computer Vision Assessment — Technical Report (v2 Multi-Cue Ensemble + FastAPI)</div>
  <h1>Cricket Match Activity Tagging &amp; Player Role Analytics</h1>
  <div class="meta">
    5-Role Detection &amp; Appearance ReID Tracking · Audio-Visual + Pose Activity Ensemble · Interactive FastAPI Web Studio<br/>
    Hardware: NVIDIA GeForce RTX 4050 Laptop GPU (6 GB VRAM) &nbsp;|&nbsp; Python 3.12 &nbsp;|&nbsp; PyTorch 2.7 (CUDA 11.8)
  </div>
</div>

<div class="kpi-grid">
  <div class="kpi"><div class="val">{rav['accuracy']*100:.1f}%</div><div class="lbl">Audio-Visual Ensemble Acc<br/>(+4.4% vs Single Video Backbone)</div></div>
  <div class="kpi"><div class="val">{pose_m['test_accuracy']*100:.1f}%</div><div class="lbl">Umpire Pose Signal Acc<br/>(Macro-F1: {pose_m['test_macro_f1']:.3f})</div></div>
  <div class="kpi"><div class="val">{d_s['map50']*100:.1f}%</div><div class="lbl">5-Role Test mAP@0.5<br/>(YOLO11s @ 8.3 ms/frame)</div></div>
  <div class="kpi"><div class="val">-{trk_m['flip_reduction_pct']:.1f}%</div><div class="lbl">Role-Flip Reduction<br/>({trk_m.get('reid_relinks',0)} ReID Relinks · {mean_fps:.1f} FPS)</div></div>
</div>

<h2>1. Executive Summary</h2>
<p>
  We developed an integrated computer vision pipeline (<code>src/pipeline.py</code>) and interactive FastAPI web platform
  (<code>app/main.py</code>) for automated cricket match analysis. The system detects, classifies, and tracks players across
  all 5 required roles (<code>Striker</code>, <code>Non-Striker</code>, <code>Umpire</code>, <code>Wicketkeeper</code>,
  <code>Other Person</code>), tracks ball motion trails, classifies delivery outcomes (<code>Wide</code>, <code>Leg Bye</code>,
  <code>Boundary</code>, <code>Normal</code>) via a 4-branch multi-cue ensemble, and exports broadcast-style H.264 MP4 videos
  plus per-frame JSON and CSV annotations.
</p>

<h2>2. End-to-End Multi-Cue System Architecture</h2>
<div class="fig">
  <svg viewBox="0 0 920 278" width="98%" xmlns="http://www.w3.org/2000/svg" style="background:#f8fafc;border:1px solid #cbd5e1;border-radius:7px;">
    <defs><marker id="arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 0 1 L 10 5 L 0 9 z" fill="#334155"/></marker></defs>
    <rect x="12" y="106" width="108" height="62" rx="7" fill="#0f172a"/>
    <text x="66" y="132" text-anchor="middle" fill="#fff" font-size="10.2" font-weight="700">Input Video</text>
    <text x="66" y="148" text-anchor="middle" fill="#94a3b8" font-size="8.4">MP4 Frames + Audio</text>

    <rect x="142" y="10" width="538" height="102" rx="8" fill="#ecfdf5" stroke="#10b981" stroke-width="1.3" stroke-dasharray="4 3"/>
    <text x="154" y="26" fill="#065f46" font-size="9.2" font-weight="700">Pipeline A — Player Role Detection, BoT-SORT Tracking, ReID &amp; Ball Trail</text>
    <rect x="154" y="38" width="142" height="60" rx="6" fill="#fff" stroke="#10b981" stroke-width="1.4"/>
    <text x="225" y="61" text-anchor="middle" fill="#0f172a" font-size="9.6" font-weight="700">Fine-Tuned YOLO11s</text>
    <text x="225" y="77" text-anchor="middle" fill="#475569" font-size="8.2">5 Roles + Ball Trail</text>
    <rect x="318" y="38" width="142" height="60" rx="6" fill="#fff" stroke="#10b981" stroke-width="1.4"/>
    <text x="389" y="61" text-anchor="middle" fill="#0f172a" font-size="9.6" font-weight="700">BoT-SORT + ReID</text>
    <text x="389" y="77" text-anchor="middle" fill="#475569" font-size="8.2">GMC + HSV Torso Link</text>
    <rect x="482" y="38" width="186" height="60" rx="6" fill="#fff" stroke="#10b981" stroke-width="1.4"/>
    <text x="575" y="61" text-anchor="middle" fill="#0f172a" font-size="9.5" font-weight="700">SpatialTemporalRefiner</text>
    <text x="575" y="77" text-anchor="middle" fill="#475569" font-size="8.1">WK/Umpire Geom + EMA</text>

    <rect x="142" y="126" width="538" height="142" rx="8" fill="#eff6ff" stroke="#3b82f6" stroke-width="1.3" stroke-dasharray="4 3"/>
    <text x="154" y="142" fill="#1e3a8a" font-size="9.2" font-weight="700">Pipeline B — 4-Branch Multi-Cue Activity Ensemble (Video + Pose + Audio)</text>
    <rect x="154" y="152" width="166" height="33" rx="5" fill="#fff" stroke="#3b82f6" stroke-width="1.3"/>
    <text x="237" y="172" text-anchor="middle" fill="#0f172a" font-size="8.9" font-weight="700">1a. R(2+1)D-18 + 1b. ConvNeXt-BiGRU</text>
    <rect x="154" y="191" width="166" height="33" rx="5" fill="#fff" stroke="#8b5cf6" stroke-width="1.3"/>
    <text x="237" y="211" text-anchor="middle" fill="#0f172a" font-size="8.9" font-weight="700">2. YOLO11n-pose &rarr; UmpirePoseMLP</text>
    <rect x="154" y="230" width="166" height="30" rx="5" fill="#fff" stroke="#f97316" stroke-width="1.3"/>
    <text x="237" y="249" text-anchor="middle" fill="#0f172a" font-size="8.9" font-weight="700">3. Audio Log-Mel CNN (PyAV)</text>

    <rect x="358" y="174" width="182" height="66" rx="6" fill="#fff" stroke="#2563eb" stroke-width="1.5"/>
    <text x="449" y="196" text-anchor="middle" fill="#0f172a" font-size="9.5" font-weight="700">Multi-Cue Late Fusion</text>
    <text x="449" y="211" text-anchor="middle" fill="#475569" font-size="8.1">60/40 Video + 15% Audio</text>
    <text x="449" y="224" text-anchor="middle" fill="#475569" font-size="8.1">+ Gated Pose + Hysteresis</text>

    <rect x="560" y="182" width="108" height="50" rx="6" fill="#fff" stroke="#0f766e" stroke-width="1.4"/>
    <text x="614" y="203" text-anchor="middle" fill="#0f172a" font-size="9.3" font-weight="700">Event Gate</text>
    <text x="614" y="218" text-anchor="middle" fill="#475569" font-size="8">Wide/LB/Bnd/Norm</text>

    <rect x="708" y="26" width="198" height="68" rx="7" fill="#0f766e"/>
    <text x="807" y="52" text-anchor="middle" fill="#fff" font-size="9.8" font-weight="700">Responsive HUD Renderer</text>
    <text x="807" y="67" text-anchor="middle" fill="#ccfbf1" font-size="8.2">Supervision + Ball Trail + H.264</text>
    <text x="807" y="81" text-anchor="middle" fill="#ccfbf1" font-size="8.2">&rarr; Annotated MP4 Videos</text>

    <rect x="708" y="108" width="198" height="68" rx="7" fill="#1e293b"/>
    <text x="807" y="134" text-anchor="middle" fill="#fff" font-size="9.8" font-weight="700">Structured Exporter</text>
    <text x="807" y="149" text-anchor="middle" fill="#cbd5e1" font-size="8.2">Per-Frame Tracks + Probs</text>
    <text x="807" y="163" text-anchor="middle" fill="#cbd5e1" font-size="8.2">&rarr; JSON &amp; CSV Annotations</text>

    <rect x="708" y="190" width="198" height="68" rx="7" fill="#1d4ed8"/>
    <text x="807" y="216" text-anchor="middle" fill="#fff" font-size="9.8" font-weight="700">FastAPI + HTML5 Web Studio</text>
    <text x="807" y="231" text-anchor="middle" fill="#dbeafe" font-size="8.2">Async Upload · Seekable Timeline</text>
    <text x="807" y="245" text-anchor="middle" fill="#dbeafe" font-size="8.2">/api/analyze · /docs Swagger</text>

    <line x1="120" y1="122" x2="152" y2="70" stroke="#334155" stroke-width="1.4" marker-end="url(#arrow)"/>
    <line x1="120" y1="145" x2="152" y2="168" stroke="#334155" stroke-width="1.4" marker-end="url(#arrow)"/>
    <line x1="120" y1="156" x2="152" y2="245" stroke="#f97316" stroke-width="1.3" marker-end="url(#arrow)"/>
    <line x1="296" y1="68" x2="316" y2="68" stroke="#334155" stroke-width="1.4" marker-end="url(#arrow)"/>
    <line x1="460" y1="68" x2="480" y2="68" stroke="#334155" stroke-width="1.4" marker-end="url(#arrow)"/>
    <path d="M 575 98 L 575 119 L 132 119 L 132 208 L 152 208" fill="none" stroke="#8b5cf6" stroke-width="1.2" stroke-dasharray="3 2" marker-end="url(#arrow)"/>
    <line x1="320" y1="168" x2="356" y2="194" stroke="#334155" stroke-width="1.4" marker-end="url(#arrow)"/>
    <line x1="320" y1="208" x2="356" y2="208" stroke="#334155" stroke-width="1.4" marker-end="url(#arrow)"/>
    <line x1="320" y1="245" x2="356" y2="222" stroke="#f97316" stroke-width="1.3" marker-end="url(#arrow)"/>
    <line x1="540" y1="207" x2="558" y2="207" stroke="#334155" stroke-width="1.4" marker-end="url(#arrow)"/>
    <line x1="668" y1="68" x2="706" y2="60" stroke="#334155" stroke-width="1.4" marker-end="url(#arrow)"/>
    <line x1="668" y1="80" x2="706" y2="136" stroke="#334155" stroke-width="1.4" marker-end="url(#arrow)"/>
    <line x1="668" y1="204" x2="706" y2="148" stroke="#334155" stroke-width="1.4" marker-end="url(#arrow)"/>
    <line x1="668" y1="216" x2="706" y2="224" stroke="#334155" stroke-width="1.4" marker-end="url(#arrow)"/>
  </svg>
  <div class="cap">Figure 1: Upgraded v2 architecture coupling tracked player semantics, HSV Appearance ReID, 4-branch multi-cue activity ensemble, and FastAPI deployment.</div>
</div>

<h3>Core Engineering Upgrades Over v1 Baseline</h3>
<ul>
  <li><strong>Detector Scale Ablation &amp; Label Cleaning:</strong> Audited and reassigned 25 noisy crouching-outfielder <code>Wicketkeeper</code> boxes, then benchmarked <code>YOLO11s @ 640</code> against <code>YOLO11m @ 768</code> on identical unseen test matches.</li>
  <li><strong>Appearance ReID Track Relinking &amp; Ball Trail:</strong> Added 128-bin HSV torso histograms to relink lost track IDs across occlusions/pans (cutting fragmented tracks 91&rarr;85) plus a frame-diff + color circularity ball trajectory trail.</li>
  <li><strong>Multi-Architecture Audio-Visual Ensemble:</strong> Trained a diverse <code>ConvNeXt-Tiny + BiGRU + Temporal Attention</code> backbone and a 0.87 MB <code>CricketAudioCNN</code> (Log-Mel spectrograms) alongside <code>R(2+1)D-18</code> and <code>UmpirePoseMLP</code>.</li>
</ul>

<div class="page-break"></div>

<h2>3. Dataset Strategy, Provenance &amp; Leakage-Free Splits</h2>
<p>
  Sources (full URLs &amp; licenses in <code>data/DATA_DOCUMENTATION.md</code> &amp; <code>data/splits/youtube_sources_manifest.json</code>):
  (1) Kaggle <em>Cricket Videos of Legal, Wide, LBW and No Balls</em> (Shujaan Azhar, 239 clips — canonicalized to eliminate upstream <code>*_mirr.mp4</code> split leakage);
  (2) Kaggle <em>Sample Cricket Video Clips</em> (Sourav Kumar Nag, 35 international/IPL/WC19 matches partitioned strictly by match ID);
  (3) 29 public cricket clips for <code>Leg Bye</code> deliveries, official umpire signals, and HD boundaries (video-game footage purged).
  Player roles were labeled via <code>YOLO11l</code> + batched <strong>CLIP ViT-B/32</strong> + <code>YOLO11n-pose</code> crouch checks + pitch geometry, followed by visual QA and outfield-WK spatial cleaning.
</p>

<table>
  <thead>
    <tr><th>Dataset Component</th><th class="num">Train</th><th class="num">Validation</th><th class="num">Held-Out Test</th><th>Anti-Leakage Split Unit</th></tr>
  </thead>
  <tbody>
    <tr><td><strong>Player Detection (5 Roles)</strong></td><td class="num">642 imgs (3,149 boxes)</td><td class="num">158 imgs (801 boxes)</td><td class="num">103 imgs (527 boxes)</td><td>Match ID / Delivery Group</td></tr>
    <tr><td><strong>Activity Video Clips (4 Classes)</strong></td><td class="num">261 clips</td><td class="num">56 clips</td><td class="num">45 clips</td><td>Canonical Match/Clip Group (No Mirrors)</td></tr>
    <tr><td><strong>Umpire Pose Signals (61-dim)</strong></td><td class="num">596 frames</td><td class="num">121 frames</td><td class="num">132 frames</td><td>Contiguous Temporal Blocks w/ Gap</td></tr>
    <tr><td><strong>Audio Log-Mel Clips (Non-Silent)</strong></td><td class="num">123 clips</td><td class="num">37 clips</td><td class="num">25 clips</td><td>Inherited from Canonical Video Split</td></tr>
  </tbody>
</table>

<h2>4. Quantitative Evaluation &amp; Controlled Ablations</h2>
<div class="two-col">
  <div>
    <h3>4.1 Player Detector Ablation (3 Unseen Matches)</h3>
    <table>
      <thead><tr><th>Model</th><th class="num">P</th><th class="num">R</th><th class="num">mAP@0.5</th><th class="num">mAP50-95</th><th class="num">Speed</th></tr></thead>
      <tbody>
        <tr><td><strong>YOLO11s @ 640</strong></td><td class="num"><strong>0.567</strong></td><td class="num">0.516</td><td class="num"><strong>0.591</strong></td><td class="num"><strong>0.532</strong></td><td class="num"><strong>8.3 ms</strong></td></tr>
        <tr><td>YOLO11m @ 768</td><td class="num">0.495</td><td class="num"><strong>0.559</strong></td><td class="num">0.563</td><td class="num">0.514</td><td class="num">19.8 ms</td></tr>
      </tbody>
    </table>
    <div class="callout">
      <strong>Model Selection:</strong> <code>YOLO11m @ 768</code> reached 67.8% Val mAP and +4.4% Test Recall, but mildly overfit training matches. <code>YOLO11s @ 640</code> wins unseen-match test mAP (+2.8%) at 2.4&times; speed and half the checkpoint size (18.3 MB).
    </div>
  </div>
  <div>
    <h3>4.2 Tracking Stability + ReID Ablation</h3>
    <table>
      <thead><tr><th>Configuration</th><th class="num">Tracks</th><th class="num">Mean Len</th><th class="num">Flips</th><th class="num">Rate</th></tr></thead>
      <tbody>
        <tr><td>Raw BoT-SORT</td><td class="num">91</td><td class="num">18.1 f</td><td class="num">116</td><td class="num">7.45%</td></tr>
        <tr><td><strong>+ Refiner + ReID</strong></td><td class="num"><strong>85</strong></td><td class="num"><strong>19.3 f</strong></td><td class="num"><strong>38</strong></td><td class="num"><strong>2.44%</strong></td></tr>
      </tbody>
    </table>
    <div class="callout">
      Eliminated <strong>67.2%</strong> of role flickers via <strong>130 spatial adjustments</strong> + <strong>6 live HSV ReID relinks</strong> across 1,558 track transitions.
    </div>
  </div>
</div>

<h3>4.3 Multi-Cue Activity Ensemble Ablation (Exact Same 45 Held-Out Unseen Clips)</h3>
<table>
  <thead>
    <tr><th>Activity Model / Fusion Stage</th><th class="num">Test Acc</th><th class="num">Macro-F1</th><th class="num">Normal F1</th><th class="num">Wide F1</th><th class="num">Boundary F1</th><th>Key Finding</th></tr>
  </thead>
  <tbody>
    <tr><td>Branch 1a: <code>R(2+1)D-18</code> Alone</td><td class="num">{r1['accuracy']*100:.1f}%</td><td class="num">{r1['macro_f1']:.3f}</td><td class="num">{r1['report']['Normal']['f1-score']:.3f}</td><td class="num">{r1['report']['Wide']['f1-score']:.3f}</td><td class="num">{r1['report']['Boundary']['f1-score']:.3f}</td><td>100% Wide Recall</td></tr>
    <tr><td>Branch 1b: <code>ConvNeXt-BiGRU</code> Alone</td><td class="num">{r2['accuracy']*100:.1f}%</td><td class="num">{r2['macro_f1']:.3f}</td><td class="num"><strong>{r2['report']['Normal']['f1-score']:.3f}</strong></td><td class="num"><strong>{r2['report']['Wide']['f1-score']:.3f}</strong></td><td class="num">{r2['report']['Boundary']['f1-score']:.3f}</td><td>Val Macro-F1: 0.704</td></tr>
    <tr><td>Video Ensemble (60% R2+1D + 40% ConvNeXt)</td><td class="num">{re['accuracy']*100:.1f}%</td><td class="num">{re['macro_f1']:.3f}</td><td class="num"><strong>{re['report']['Normal']['f1-score']:.3f}</strong></td><td class="num">{re['report']['Wide']['f1-score']:.3f}</td><td class="num">{re['report']['Boundary']['f1-score']:.3f}</td><td>Beats both single models</td></tr>
    <tr><td><strong>Audio-Visual Ensemble (+15% Log-Mel CNN)</strong></td><td class="num"><strong>{rav['accuracy']*100:.1f}%</strong></td><td class="num"><strong>{rav['macro_f1']:.3f}</strong></td><td class="num"><strong>{rav['report']['Normal']['f1-score']:.3f}</strong></td><td class="num">{rav['report']['Wide']['f1-score']:.3f}</td><td class="num"><strong>{rav['report']['Boundary']['f1-score']:.3f}</strong></td><td><strong>+4.4% Acc, +8.8% Bnd F1</strong></td></tr>
    <tr><td>Branch 2: <code>UmpirePoseMLP</code> (132 Poses)</td><td class="num"><strong>{pose_m['test_accuracy']*100:.1f}%</strong></td><td class="num"><strong>{pose_m['test_macro_f1']:.3f}</strong></td><td class="num">0.888</td><td class="num">0.842</td><td class="num">0.762</td><td>100% Leg Bye signal Prec</td></tr>
    <tr><td>Branch 3: <code>CricketAudioCNN</code> (25 Audio Clips)</td><td class="num">{aud_m['test_accuracy']*100:.1f}%</td><td class="num">{aud_m['test_macro_f1']:.3f}</td><td class="num">—</td><td class="num">0.500</td><td class="num"><strong>0.897</strong></td><td>92.9% audio-only Bnd Prec</td></tr>
  </tbody>
</table>

<div class="fig">
  <img src="{figs['upg']}" alt="Upgrade Ablations" style="max-height:175px;"/>
  <div class="cap">Figure 2: Left — YOLO11s @ 640 vs. YOLO11m @ 768 test comparison. Right — Monotonic improvement from single video backbones to Audio-Visual Ensemble.</div>
</div>

<div class="page-break"></div>

<div class="two-col">
  <div class="fig">
    <img src="{figs['act_cm']}" alt="Confusion Matrices" style="max-height:185px;"/>
    <div class="cap">Figure 3: Branch 1 Video &amp; Branch 2 Umpire Pose test confusion matrices.</div>
  </div>
  <div class="fig">
    <img src="{figs['lat']}" alt="Latency Breakdown" style="max-height:185px;"/>
    <div class="cap">Figure 4: End-to-end latency breakdown on RTX 4050 (mean {mean_fps:.1f} FPS).</div>
  </div>
</div>

<h2>5. Qualitative Verification Across Held-Out Scenarios</h2>
<div class="fig">
  <img src="{figs['qual']}" alt="Qualitative Demo Frames" style="max-height:270px;"/>
  <div class="cap">Figure 5: Rendered H.264 demo frames — Wide (96.7%), Leg Bye (98.6%), Boundary Four (76.4%), and Boundary Six (62.6%) with persistent role tracking, ball trail, and responsive HUD.</div>
</div>

<h2>6. FastAPI Web Application &amp; Deployment Architecture</h2>
<p>
  The complete pipeline is exposed as a full-stack web service (<code>uvicorn app.main:app --port 8000</code>):
</p>
<ul>
  <li><strong>Async REST Backend (<code>app/main.py</code>):</strong> Single-GPU thread-safe worker pool serving <code>POST /api/analyze</code>, live frame-progress polling (<code>GET /api/jobs/{{id}}</code>), HTTP Range MP4 streaming, JSON/CSV export, preloaded held-out demos (<code>/api/demos</code>), live benchmark API (<code>/api/metrics</code>), and OpenAPI Swagger docs (<code>/docs</code>).</li>
  <li><strong>Interactive Dark-Mode Web Studio (<code>app/static/index.html</code>):</strong> Drag-and-drop MP4 upload, 4 one-click scenario presets, runtime controls (confidence, Spatial Refiner, ReID, Ensemble, Audio, Ball Trail, Pose Weight), synchronized HTML5 Canvas probability timeline (click to seek), and live per-frame tracked player table. Verified end-to-end via automated integration tests (<code>scripts/test_fastapi_app.py</code>).</li>
</ul>

<h2>7. Iterative Engineering Refinements, Limitations &amp; Roadmap</h2>
<h3>Key Iterative Improvements Made During Development</h3>
<ol>
  <li><strong>Eliminated Mirrored-Clip Leakage:</strong> Canonicalized <code>*_mirr.mp4</code> filenames in Kaggle delivery data and re-trained <code>R(2+1)D-18</code> after expanding the clip dataset so every model in the 4-way ablation was evaluated on identical zero-leakage unseen splits.</li>
  <li><strong>Visual QA Contact-Sheet Audits:</strong> Fixed side-profile <code>Leg Bye</code> pose gating (lifting pose accuracy to 84.9%) and purged 25 false crouching-outfielder <code>Wicketkeeper</code> annotations.</li>
  <li><strong>Frame-0 Warmup Guard &amp; Responsive H.264 Rendering:</strong> Eliminated premature single-frame pose triggers at <code>t=0.0s</code>, dynamically scaled HUD panels across 360p–1080p, and transcoded via FFmpeg <code>libx264 (yuv420p +faststart)</code>.</li>
  <li><strong>Audio-Visual + Dual-Backbone Ensemble:</strong> Fusing <code>R(2+1)D-18</code> + <code>ConvNeXt-BiGRU</code> + <code>CricketAudioCNN</code> lifted held-out test accuracy from 75.6% &rarr; <strong>80.0%</strong> and Boundary F1 from 0.769 &rarr; <strong>0.857</strong>.</li>
  <li><strong>HSV Appearance ReID &amp; Ball Trail:</strong> Reduced fragmented track count (91&rarr;85), extended mean track continuity (18.1&rarr;19.3 frames), and maintained 67.2% lower role-flip instability.</li>
</ol>

<h3>Assumptions, Current Limitations &amp; Next-Generation Roadmap</h3>
<ul>
  <li><strong>Assumptions:</strong> Broadcast or fixed behind-the-bowler camera angles with clips spanning &ge;1–5s so temporal windows observe delivery and outcome.</li>
  <li><strong>Current Limitations:</strong> (1) Scarce public broadcast <code>Leg Bye</code> clips cause unseen-match clip-level recall to trail <code>Wide</code> and <code>Boundary</code> when umpire close-ups are absent; (2) single-frame <code>Striker</code> vs. <code>Non-Striker</code> AP remains ~46–53% prior to our spatial-temporal refiner; (3) hard broadcast camera cuts reset single-camera trackers.</li>
  <li><strong>Production Roadmap:</strong> Expand <code>Leg Bye</code> training diversity to 150+ independent matches; integrate a dedicated high-FPS ball/stumps model (TrackNet) + 2D pitch homography for geometric wide-line checking; and upgrade Appearance ReID from HSV histograms to deep OSNet embeddings for cross-cut identity tracking.</li>
</ul>

<div class="callout" style="margin-top:12px;">
  <strong>Reproducibility &amp; Artifact Inventory:</strong> All trained checkpoints fit directly inside the public GitHub repository
  (<code>player_role_yolo11s.pt</code> 18.3 MB, <code>activity_video_r2plus1d.pt</code> 59.8 MB, <code>activity_video_convnext_bigru.pt</code> 58.7 MB,
  <code>umpire_pose_mlp.pt</code> 0.14 MB, <code>activity_audio_cnn.pt</code> 0.87 MB, <code>yolo11n-pose.pt</code> 6.0 MB) alongside
  4 held-out H.264 demo MP4s, matching per-frame JSON/CSV files, automated FastAPI tests, and full split manifests.
</div>

</body>
</html>
"""


def main() -> None:
    html_path = ROOT / "reports" / "technical_report_print.html"
    pdf_path = ROOT / "TECHNICAL_REPORT.pdf"
    html_path.write_text(build_html(), encoding="utf-8")

    browsers = [
        Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
        Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
        Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
    ]
    browser = next((b for b in browsers if b.exists()), None)
    if browser is None:
        raise RuntimeError("No headless Chromium/Edge binary found.")

    cmd = [
        str(browser),
        "--headless=new",
        "--disable-gpu",
        "--no-sandbox",
        "--no-pdf-header-footer",
        f"--print-to-pdf={pdf_path.resolve()}",
        html_path.resolve().as_uri(),
    ]
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if res.returncode != 0 or not pdf_path.exists():
        raise RuntimeError(f"PDF export failed (rc={res.returncode}): {res.stderr[-500:]}")
    html_path.unlink(missing_ok=True)
    print(f"[OK] Exported {pdf_path} ({pdf_path.stat().st_size / (1024*1024):.2f} MB)")


if __name__ == "__main__":
    main()
