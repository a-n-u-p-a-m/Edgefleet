"""Render a publication-grade TECHNICAL_REPORT.pdf from project metrics and figures.

Uses a self-contained styled HTML document with an inline vector SVG architecture diagram
and high-DPI evaluation figures, rendered via headless Microsoft Edge / Chrome (or PyMuPDF).
"""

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
    det_m = json.loads((ROOT / "reports" / "detector_test_metrics.json").read_text(encoding="utf-8"))
    vid_m = json.loads((ROOT / "reports" / "activity_video_metrics.json").read_text(encoding="utf-8"))
    pose_m = json.loads((ROOT / "reports" / "activity_pose_metrics.json").read_text(encoding="utf-8"))
    trk_m = json.loads((ROOT / "reports" / "tracking_ablation.json").read_text(encoding="utf-8"))
    demo_m = json.loads((ROOT / "reports" / "demo_summaries.json").read_text(encoding="utf-8"))

    figs = {
        "qual": img_data_uri(FIG_DIR / "qualitative_demo_frames.png"),
        "det_ap": img_data_uri(FIG_DIR / "detector_per_class_ap.png"),
        "trk_ab": img_data_uri(FIG_DIR / "tracking_role_refiner_ablation.png"),
        "act_cm": img_data_uri(FIG_DIR / "activity_confusion_matrices.png"),
        "act_tr": img_data_uri(FIG_DIR / "activity_training_curves.png"),
        "lat": img_data_uri(FIG_DIR / "pipeline_latency_breakdown.png"),
    }

    mean_fps = sum(d["processing_fps"] for d in demo_m.values()) / max(len(demo_m), 1)
    vr = vid_m["classification_report"]
    pr = pose_m["classification_report"]

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>EdgeFleet.AI Technical Report — Cricket CV Analytics</title>
<style>
  @page {{
    size: A4;
    margin: 12mm 13mm 12mm 13mm;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    font-family: 'Segoe UI', -apple-system, BlinkMacSystemFont, Roboto, Helvetica, Arial, sans-serif;
    color: #0f172a;
    font-size: 9.2pt;
    line-height: 1.42;
    margin: 0;
  }}
  .hero {{
    background: linear-gradient(135deg, #0f172a 0%, #1e293b 65%, #0f766e 100%);
    color: #f8fafc;
    padding: 20px 24px;
    border-radius: 10px;
    margin-bottom: 16px;
  }}
  .hero .eyebrow {{
    font-size: 8.5pt;
    letter-spacing: 1.2px;
    text-transform: uppercase;
    color: #5eead4;
    font-weight: 700;
    margin-bottom: 4px;
  }}
  .hero h1 {{
    font-size: 18pt;
    margin: 0 0 6px 0;
    line-height: 1.2;
  }}
  .hero .meta {{
    font-size: 8.8pt;
    color: #cbd5e1;
  }}
  .kpi-grid {{
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 10px;
    margin: 12px 0 16px 0;
  }}
  .kpi {{
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-top: 3px solid #0f766e;
    border-radius: 7px;
    padding: 9px 11px;
  }}
  .kpi .val {{
    font-size: 14pt;
    font-weight: 800;
    color: #0f172a;
  }}
  .kpi .lbl {{
    font-size: 7.8pt;
    color: #475569;
    margin-top: 2px;
  }}
  h2 {{
    font-size: 12pt;
    color: #0f172a;
    border-bottom: 2px solid #0f766e;
    padding-bottom: 2px;
    margin: 11px 0 6px 0;
    page-break-after: avoid;
  }}
  h3 {{
    font-size: 10.2pt;
    color: #1e293b;
    margin: 11px 0 5px 0;
    page-break-after: avoid;
  }}
  p {{ margin: 0 0 7px 0; text-align: justify; }}
  ul, ol {{ margin: 4px 0 8px 0; padding-left: 18px; }}
  li {{ margin-bottom: 4px; }}
  code {{
    font-family: Consolas, 'Courier New', monospace;
    background: #f1f5f9;
    padding: 1px 4px;
    border-radius: 3px;
    font-size: 8.5pt;
    color: #0f172a;
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    margin: 8px 0 12px 0;
    font-size: 8.6pt;
    page-break-inside: avoid;
  }}
  th {{
    background: #1e293b;
    color: #f8fafc;
    text-align: left;
    padding: 6px 8px;
    font-weight: 600;
  }}
  td {{
    border-bottom: 1px solid #e2e8f0;
    padding: 5.5px 8px;
  }}
  tr:nth-child(even) td {{ background: #f8fafc; }}
  .num {{ text-align: center; }}
  .fig {{
    margin: 10px 0 12px 0;
    text-align: center;
    page-break-inside: avoid;
  }}
  .fig img {{
    max-width: 100%;
    border: 1px solid #e2e8f0;
    border-radius: 6px;
  }}
  .fig .cap {{
    font-size: 8pt;
    color: #475569;
    margin-top: 4px;
    font-style: italic;
  }}
  .two-col {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 12px;
    align-items: start;
    page-break-inside: avoid;
  }}
  .callout {{
    background: #f0fdfa;
    border-left: 4px solid #0f766e;
    padding: 8px 12px;
    border-radius: 0 6px 6px 0;
    margin: 8px 0 10px 0;
    font-size: 8.9pt;
    page-break-inside: avoid;
  }}
  .page-break {{ page-break-before: always; }}
</style>
</head>
<body>

<div class="hero">
  <div class="eyebrow">EdgeFleet.AI Computer Vision Assessment — Technical Report</div>
  <h1>Cricket Match Activity Tagging &amp; Player Role Analytics</h1>
  <div class="meta">
    End-to-End Detection, Persistent Role Tracking, Dual-Branch Temporal Outcome Classification &amp; Visualisation<br/>
    Platform: NVIDIA GeForce RTX 4050 Laptop GPU (6 GB VRAM) &nbsp;|&nbsp; Python 3.12 &nbsp;|&nbsp; PyTorch 2.7 (CUDA 11.8)
  </div>
</div>

<div class="kpi-grid">
  <div class="kpi">
    <div class="val">{vid_m['test_accuracy']*100:.1f}%</div>
    <div class="lbl">Video Activity Test Acc<br/>(Macro-F1: {vid_m['test_macro_f1']:.3f})</div>
  </div>
  <div class="kpi">
    <div class="val">{pose_m['test_accuracy']*100:.1f}%</div>
    <div class="lbl">Umpire Pose Test Acc<br/>(Macro-F1: {pose_m['test_macro_f1']:.3f})</div>
  </div>
  <div class="kpi">
    <div class="val">{det_m['map50']*100:.1f}%</div>
    <div class="lbl">5-Role Test mAP@0.5<br/>(mAP@0.5:0.95: {det_m['map50_95']*100:.1f}%)</div>
  </div>
  <div class="kpi">
    <div class="val">-{trk_m['flip_reduction_pct']:.1f}%</div>
    <div class="lbl">Role-Flip Reduction<br/>(Mean {mean_fps:.1f} FPS E2E)</div>
  </div>
</div>

<h2>1. Executive Summary</h2>
<p>
  This report describes the architecture, dataset curation, fine-tuning methodology, quantitative evaluation,
  and iterative engineering refinements of an integrated computer vision system for automated cricket match understanding.
  Given raw cricket match footage, the unified pipeline (<code>src/pipeline.py</code>) simultaneously:
</p>
<ul>
  <li><strong>Detects, classifies, and persistently tracks on-field individuals</strong> across 5 roles
      (<code>Striker</code>, <code>Non-Striker</code>, <code>Umpire</code>, <code>Wicketkeeper</code>, <code>Other Person</code>)
      using a fine-tuned <code>YOLO11s</code> detector, <strong>BoT-SORT</strong> tracker, and a custom
      <code>SpatialTemporalRoleRefiner</code>.</li>
  <li><strong>Classifies delivery outcomes</strong> (<code>Wide</code>, <code>Leg Bye</code>, <code>Boundary</code>, and
      <code>Normal</code>) from video frame sequences using a <strong>Dual-Branch Activity Classifier</strong> fusing
      a Kinetics-400 fine-tuned <code>R(2+1)D-18</code> 3D CNN with a <code>YOLO11n-pose</code> + <code>UmpirePoseMLP</code>
      biomechanical gesture classifier.</li>
  <li><strong>Renders broadcast-style H.264 MP4 overlays</strong> and exports <strong>per-frame structured JSON and CSV
      annotation files</strong> at near real-time speeds (~{mean_fps:.1f} FPS mean, peaking at 43.8 FPS on an RTX 4050).</li>
</ul>

<h2>2. End-to-End System Architecture</h2>
<div class="fig">
  <svg viewBox="0 0 920 275" width="96%" xmlns="http://www.w3.org/2000/svg" style="background:#f8fafc;border:1px solid #cbd5e1;border-radius:8px;">
    <defs>
      <marker id="arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 0 1 L 10 5 L 0 9 z" fill="#334155"/>
      </marker>
    </defs>
    <!-- Input -->
    <rect x="14" y="108" width="110" height="58" rx="7" fill="#0f172a"/>
    <text x="69" y="133" text-anchor="middle" fill="#ffffff" font-size="10.5" font-weight="700">Input Video</text>
    <text x="69" y="149" text-anchor="middle" fill="#94a3b8" font-size="8.8">MP4 Frame Stream</text>

    <!-- Pipeline A box -->
    <rect x="148" y="12" width="530" height="104" rx="8" fill="#ecfdf5" stroke="#10b981" stroke-width="1.3" stroke-dasharray="4 3"/>
    <text x="160" y="29" fill="#065f46" font-size="9.5" font-weight="700">Pipeline A — Player Detection, Role Classification &amp; Tracking</text>

    <rect x="160" y="42" width="145" height="58" rx="6" fill="#ffffff" stroke="#10b981" stroke-width="1.4"/>
    <text x="232" y="65" text-anchor="middle" fill="#0f172a" font-size="10" font-weight="700">Fine-Tuned YOLO11s</text>
    <text x="232" y="81" text-anchor="middle" fill="#475569" font-size="8.5">5 Player Roles (8.3 ms/f)</text>

    <rect x="330" y="42" width="145" height="58" rx="6" fill="#ffffff" stroke="#10b981" stroke-width="1.4"/>
    <text x="402" y="65" text-anchor="middle" fill="#0f172a" font-size="10" font-weight="700">BoT-SORT Tracker</text>
    <text x="402" y="81" text-anchor="middle" fill="#475569" font-size="8.5">Persistent IDs + GMC</text>

    <rect x="500" y="42" width="166" height="58" rx="6" fill="#ffffff" stroke="#10b981" stroke-width="1.4"/>
    <text x="583" y="64" text-anchor="middle" fill="#0f172a" font-size="9.8" font-weight="700">SpatialTemporalRefiner</text>
    <text x="583" y="80" text-anchor="middle" fill="#475569" font-size="8.2">WK/Umpire Geom + EMA</text>

    <!-- Pipeline B box -->
    <rect x="148" y="130" width="530" height="133" rx="8" fill="#eff6ff" stroke="#3b82f6" stroke-width="1.3" stroke-dasharray="4 3"/>
    <text x="160" y="147" fill="#1e3a8a" font-size="9.5" font-weight="700">Pipeline B — Dual-Branch Activity / Delivery Outcome Classifier</text>

    <rect x="160" y="158" width="150" height="44" rx="6" fill="#ffffff" stroke="#3b82f6" stroke-width="1.4"/>
    <text x="235" y="177" text-anchor="middle" fill="#0f172a" font-size="9.6" font-weight="700">Branch 1: R(2+1)D-18</text>
    <text x="235" y="191" text-anchor="middle" fill="#475569" font-size="8.2">T=16 Sliding Window (4 cls)</text>

    <rect x="160" y="210" width="150" height="44" rx="6" fill="#ffffff" stroke="#8b5cf6" stroke-width="1.4"/>
    <text x="235" y="229" text-anchor="middle" fill="#0f172a" font-size="9.6" font-weight="700">Branch 2: Pose MLP</text>
    <text x="235" y="243" text-anchor="middle" fill="#475569" font-size="8.2">YOLO11n-pose (61-dim)</text>

    <rect x="355" y="176" width="175" height="62" rx="6" fill="#ffffff" stroke="#2563eb" stroke-width="1.5"/>
    <text x="442" y="198" text-anchor="middle" fill="#0f172a" font-size="9.8" font-weight="700">DualBranchActivityFusion</text>
    <text x="442" y="213" text-anchor="middle" fill="#475569" font-size="8.2">Conf-Gated Late Fusion</text>
    <text x="442" y="226" text-anchor="middle" fill="#475569" font-size="8.2">+ EMA &amp; Hysteresis</text>

    <rect x="550" y="182" width="116" height="50" rx="6" fill="#ffffff" stroke="#0f766e" stroke-width="1.4"/>
    <text x="608" y="203" text-anchor="middle" fill="#0f172a" font-size="9.5" font-weight="700">Event Gate</text>
    <text x="608" y="218" text-anchor="middle" fill="#475569" font-size="8.2">Wide/LB/Bnd/Norm</text>

    <!-- Outputs -->
    <rect x="712" y="48" width="194" height="72" rx="7" fill="#0f766e"/>
    <text x="809" y="75" text-anchor="middle" fill="#ffffff" font-size="10.2" font-weight="700">Overlay Renderer</text>
    <text x="809" y="91" text-anchor="middle" fill="#ccfbf1" font-size="8.5">Supervision + Responsive HUD</text>
    <text x="809" y="105" text-anchor="middle" fill="#ccfbf1" font-size="8.5">&rarr; H.264 MP4 Output Videos</text>

    <rect x="712" y="152" width="194" height="72" rx="7" fill="#1e293b"/>
    <text x="809" y="179" text-anchor="middle" fill="#ffffff" font-size="10.2" font-weight="700">Structured Exporter</text>
    <text x="809" y="195" text-anchor="middle" fill="#cbd5e1" font-size="8.5">Per-Frame Tracks + Activity</text>
    <text x="809" y="209" text-anchor="middle" fill="#cbd5e1" font-size="8.5">&rarr; JSON &amp; CSV Annotations</text>

    <!-- Arrows -->
    <line x1="124" y1="126" x2="158" y2="75" stroke="#334155" stroke-width="1.5" marker-end="url(#arrow)"/>
    <line x1="124" y1="148" x2="158" y2="180" stroke="#334155" stroke-width="1.5" marker-end="url(#arrow)"/>
    <line x1="305" y1="71" x2="328" y2="71" stroke="#334155" stroke-width="1.5" marker-end="url(#arrow)"/>
    <line x1="475" y1="71" x2="498" y2="71" stroke="#334155" stroke-width="1.5" marker-end="url(#arrow)"/>
    <!-- Umpire crop feedback arrow -->
    <path d="M 583 100 L 583 122 L 138 122 L 138 232 L 158 232" fill="none" stroke="#8b5cf6" stroke-width="1.3" stroke-dasharray="3 2" marker-end="url(#arrow)"/>
    <text x="360" y="119" text-anchor="middle" fill="#6d28d9" font-size="7.8" font-weight="600">Tracked Umpire Crop Feedback</text>
    <line x1="310" y1="180" x2="353" y2="196" stroke="#334155" stroke-width="1.5" marker-end="url(#arrow)"/>
    <line x1="310" y1="232" x2="353" y2="216" stroke="#334155" stroke-width="1.5" marker-end="url(#arrow)"/>
    <line x1="530" y1="207" x2="548" y2="207" stroke="#334155" stroke-width="1.5" marker-end="url(#arrow)"/>
    <!-- To outputs -->
    <line x1="666" y1="71" x2="710" y2="78" stroke="#334155" stroke-width="1.5" marker-end="url(#arrow)"/>
    <line x1="666" y1="84" x2="710" y2="174" stroke="#334155" stroke-width="1.5" marker-end="url(#arrow)"/>
    <line x1="666" y1="198" x2="710" y2="100" stroke="#334155" stroke-width="1.5" marker-end="url(#arrow)"/>
    <line x1="666" y1="212" x2="710" y2="192" stroke="#334155" stroke-width="1.5" marker-end="url(#arrow)"/>
  </svg>
  <div class="cap">Figure 1: Integrated end-to-end architecture coupling tracked player semantics with dual-branch temporal activity recognition.</div>
</div>

<h3>Key Modeling Decisions</h3>
<ul>
  <li><strong>Resolving <code>Striker</code> vs. <code>Non-Striker</code> Ambiguity:</strong> Both batters wear identical pads, helmets, and jerseys. Our <code>SpatialTemporalRoleRefiner</code> boosts <code>Striker</code> probability for the batter whose foot point is nearest the detected <code>Wicketkeeper</code> and boosts <code>Non-Striker</code> for the batter at the opposite end near the bowler-end <code>Umpire</code>, followed by track-level EMA smoothing (&alpha; = 0.30).</li>
  <li><strong>Dual-Branch Complementary Activity Recognition:</strong> Branch 1 (<code>R(2+1)D-18</code>, factorized 2D+1D convolutions) learns holistic delivery dynamics across 16-frame sliding windows while fitting 6 GB VRAM via FP16 AMP + gradient accumulation (effective batch 16). Branch 2 (<code>YOLO11n-pose</code> &rarr; 61-dim torso-normalized keypoints + 10 biomechanical angles/ratios &rarr; <code>UmpirePoseMLP</code>) captures explicit umpire hand/leg signals.</li>
  <li><strong>4-Class Taxonomy Including <code>Normal</code>:</strong> Modeling <code>Normal</code> alongside <code>Wide</code>, <code>Leg Bye</code>, and <code>Boundary</code> prevents false triggers during idle play and enables clean event interval localization via 2-window hysteresis gating.</li>
</ul>

<div class="page-break"></div>

<h2>3. Dataset Curation, Annotation Methodology &amp; Anti-Leakage Splits</h2>
<p>
  Full source attribution, licenses, and exact split manifests are preserved in <code>data/DATA_DOCUMENTATION.md</code>
  and <code>data/splits/</code>. All data splits strictly prevent frame-level or mirrored-clip leakage:
</p>
<ul>
  <li><strong>Kaggle Delivery Videos</strong> (<em>Shujaan Azhar</em> — 239 clips): Upstream train/test folders contained mirrored pairs (<code>*_mirr.mp4</code>) crossing split boundaries. We canonicalized filenames by stripping <code>_mirr</code>, grouped splits by canonical delivery ID, and excluded all mirrored clips from Validation and Test splits.</li>
  <li><strong>Kaggle Match Highlights</strong> (<em>Sourav Kumar Nag</em> — 35 international/IPL/WC19 matches): Partitioned strictly at the <strong>match level</strong> (7 Train matches, 2 unseen Val matches, 3 unseen Test matches) for player detection and dedicated <code>Boundary</code>/<code>Wide</code> sequence slicing.</li>
  <li><strong>Public Broadcast Clips</strong> (logged in <code>data/splits/youtube_sources_manifest.json</code>): 22 verified real-cricket clips covering <code>Leg Bye</code> deliveries, official umpire signal guides, and modern HD boundaries. Automated + manual filtering removed video-game footage (<em>Real Cricket 22</em>, <em>Cricket 26</em>) prior to dataset build.</li>
  <li><strong>Foundation-Assisted 5-Role Labeling:</strong> Pretrained <code>YOLO11l</code> generates high-recall person/bat proposals; batched <strong>CLIP ViT-B/32</strong> classifies padded crops; <code>YOLO11n-pose</code> verifies crouching <code>Wicketkeeper</code> geometry; pitch-end geometry disambiguates <code>Striker</code> vs. <code>Non-Striker</code> under cricket cardinality constraints (&le;1 WK, &le;2 Umpires, &le;2 Batters), followed by visual QA auditing.</li>
</ul>

<table>
  <thead>
    <tr>
      <th>Dataset Component</th>
      <th class="num">Train</th>
      <th class="num">Validation</th>
      <th class="num">Held-Out Test</th>
      <th>Leakage-Free Splitting Unit</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><strong>Player Detection (5 Roles)</strong></td>
      <td class="num">642 imgs (3,149 boxes)</td>
      <td class="num">158 imgs (801 boxes)</td>
      <td class="num">103 imgs (527 boxes)</td>
      <td>Match ID / Delivery Group</td>
    </tr>
    <tr>
      <td><strong>Activity Video Clips (Branch 1)</strong></td>
      <td class="num">248 clips</td>
      <td class="num">61 clips</td>
      <td class="num">45 clips</td>
      <td>Canonical Match / Clip Group (No Mirrors in Val/Test)</td>
    </tr>
    <tr>
      <td><strong>Umpire Pose Signals (Branch 2)</strong></td>
      <td class="num">596 frames</td>
      <td class="num">121 frames</td>
      <td class="num">132 frames</td>
      <td>Contiguous Temporal Blocks with Gap</td>
    </tr>
  </tbody>
</table>

<h2>4. Training Methodology &amp; Quantitative Evaluation</h2>
<p>
  <strong>Player Detector:</strong> <code>YOLO11s</code> fine-tuned 50 epochs (<code>imgsz=640</code>, <code>batch=16</code>, AdamW cosine LR 1e-3&rarr;1e-5, FP16 AMP, <code>close_mosaic=10</code>) in <strong>9m 05s</strong>.<br/>
  <strong>Activity Classifier:</strong> Two-stage transfer learning for <code>R(2+1)D-18</code> (5 warmup epochs head-only at <code>lr=1e-3</code> + 25 partial fine-tuning epochs unfreezing <code>layer3/layer4/fc</code> at <code>lr=1e-4</code>, class-weighted Cross-Entropy with label smoothing 0.1) in <strong>8m 27s</strong>, plus 60-epoch <code>UmpirePoseMLP</code> training (&lt;10s).
</p>

<div class="two-col">
  <div>
    <h3>4.1 Player Role Detection (3 Unseen Test Matches)</h3>
    <table>
      <thead>
        <tr><th>Role</th><th class="num">P</th><th class="num">R</th><th class="num">AP@0.5</th><th class="num">AP50-95</th></tr>
      </thead>
      <tbody>
        <tr><td>Striker</td><td class="num">0.454</td><td class="num">0.372</td><td class="num"><strong>0.460</strong></td><td class="num">0.414</td></tr>
        <tr><td>Non-Striker</td><td class="num">0.454</td><td class="num">0.483</td><td class="num"><strong>0.526</strong></td><td class="num">0.475</td></tr>
        <tr><td>Umpire</td><td class="num">0.587</td><td class="num">0.566</td><td class="num"><strong>0.625</strong></td><td class="num">0.569</td></tr>
        <tr><td>Wicketkeeper</td><td class="num">0.684</td><td class="num">0.525</td><td class="num"><strong>0.610</strong></td><td class="num">0.563</td></tr>
        <tr><td>Other Person</td><td class="num">0.658</td><td class="num">0.633</td><td class="num"><strong>0.732</strong></td><td class="num">0.639</td></tr>
        <tr><td><strong>Overall Mean</strong></td><td class="num"><strong>0.567</strong></td><td class="num"><strong>0.516</strong></td><td class="num"><strong>0.591</strong></td><td class="num"><strong>0.532</strong></td></tr>
      </tbody>
    </table>
  </div>
  <div>
    <h3>4.2 Tracking Role Stability Ablation</h3>
    <table>
      <thead>
        <tr><th>Configuration</th><th class="num">Flips</th><th class="num">Flip Rate</th></tr>
      </thead>
      <tbody>
        <tr><td>Raw YOLO11s + BoT-SORT</td><td class="num">116</td><td class="num">7.47%</td></tr>
        <tr><td><strong>+ SpatialTemporalRoleRefiner</strong></td><td class="num"><strong>38</strong></td><td class="num"><strong>2.45%</strong></td></tr>
      </tbody>
    </table>
    <div class="callout">
      Across <strong>1,552 track-frame transitions</strong> (91 unique tracks), our pitch-geometry + EMA refiner eliminated
      <strong>67.2%</strong> of role flickers via <strong>130 spatial adjustments</strong>.
    </div>
  </div>
</div>

<div class="two-col">
  <div class="fig">
    <img src="{figs['det_ap']}" alt="Per-Class Detection AP"/>
    <div class="cap">Figure 2: Held-out test AP@0.5 across all 5 player roles.</div>
  </div>
  <div class="fig">
    <img src="{figs['trk_ab']}" alt="Tracking Stability Ablation"/>
    <div class="cap">Figure 3: Role-flip instability before vs. after refinement.</div>
  </div>
</div>

<h3>4.3 Dual-Branch Activity Classification (Held-Out Test Splits)</h3>
<table>
  <thead>
    <tr>
      <th>Activity Class</th>
      <th class="num">Branch 1: R(2+1)D-18 Video (P / R / F1, Support)</th>
      <th class="num">Branch 2: UmpirePoseMLP (P / R / F1, Support)</th>
    </tr>
  </thead>
  <tbody>
    <tr><td><strong>Normal</strong></td><td class="num">{vr['Normal']['precision']:.3f} / {vr['Normal']['recall']:.3f} / <strong>{vr['Normal']['f1-score']:.3f}</strong> ({int(vr['Normal']['support'])})</td><td class="num">{pr['Normal']['precision']:.3f} / {pr['Normal']['recall']:.3f} / <strong>{pr['Normal']['f1-score']:.3f}</strong> ({int(pr['Normal']['support'])})</td></tr>
    <tr><td><strong>Wide</strong></td><td class="num">{vr['Wide']['precision']:.3f} / {vr['Wide']['recall']:.3f} / <strong>{vr['Wide']['f1-score']:.3f}</strong> ({int(vr['Wide']['support'])})</td><td class="num">{pr['Wide']['precision']:.3f} / {pr['Wide']['recall']:.3f} / <strong>{pr['Wide']['f1-score']:.3f}</strong> ({int(pr['Wide']['support'])})</td></tr>
    <tr><td><strong>Leg Bye</strong></td><td class="num">{vr['Leg Bye']['precision']:.3f} / {vr['Leg Bye']['recall']:.3f} / <strong>{vr['Leg Bye']['f1-score']:.3f}</strong> ({int(vr['Leg Bye']['support'])})</td><td class="num">{pr['Leg Bye']['precision']:.3f} / {pr['Leg Bye']['recall']:.3f} / <strong>{pr['Leg Bye']['f1-score']:.3f}</strong> ({int(pr['Leg Bye']['support'])})</td></tr>
    <tr><td><strong>Boundary</strong></td><td class="num">{vr['Boundary']['precision']:.3f} / {vr['Boundary']['recall']:.3f} / <strong>{vr['Boundary']['f1-score']:.3f}</strong> ({int(vr['Boundary']['support'])})</td><td class="num">{pr['Boundary']['precision']:.3f} / {pr['Boundary']['recall']:.3f} / <strong>{pr['Boundary']['f1-score']:.3f}</strong> ({int(pr['Boundary']['support'])})</td></tr>
    <tr><td><strong>Overall</strong></td><td class="num"><strong>Acc: {vid_m['test_accuracy']*100:.1f}% | Macro-F1: {vid_m['test_macro_f1']:.3f}</strong> (45 clips)</td><td class="num"><strong>Acc: {pose_m['test_accuracy']*100:.1f}% | Macro-F1: {pose_m['test_macro_f1']:.3f}</strong> (132 poses)</td></tr>
  </tbody>
</table>

<div class="fig">
  <img src="{figs['act_cm']}" alt="Activity Confusion Matrices" style="max-height:230px;"/>
  <div class="cap">Figure 4: Held-out test confusion matrices illustrating complementary strengths (Leg Bye vs. Boundary resolved cleanly by Umpire Pose).</div>
</div>

<div class="page-break"></div>

<div class="two-col">
  <div class="fig">
    <img src="{figs['act_tr']}" alt="Activity Training Curves"/>
    <div class="cap">Figure 5: Two-stage R(2+1)D-18 fine-tuning progression (Stage 2 jump at Epoch 6).</div>
  </div>
  <div class="fig">
    <img src="{figs['lat']}" alt="Latency Breakdown"/>
    <div class="cap">Figure 6: End-to-end per-frame latency breakdown on RTX 4050 (mean {mean_fps:.1f} FPS).</div>
  </div>
</div>

<h2>5. Qualitative Demo Verification (Held-Out Scenarios)</h2>
<div class="fig">
  <img src="{figs['qual']}" alt="Qualitative Demo Frames" style="max-height:245px;"/>
  <div class="cap">Figure 7: Rendered H.264 demo frames across Wide (94.4%), Leg Bye (85.1%), Boundary Four (79.3%), and Boundary Six (98.5%) held-out test clips.</div>
</div>

<h2>6. Iterative Improvements, Limitations &amp; Future Work</h2>

<h3>Iterative Improvements Made During Development</h3>
<ol>
  <li><strong>Mirrored-Clip Leakage Removal:</strong> Detected and isolated <code>*_mirr.mp4</code> pairs in the upstream Kaggle delivery dataset so no mirrored duplicate appeared in Validation or Test splits.</li>
  <li><strong>Visual QA Fix for Umpire Pose Gating:</strong> Contact-sheet auditing revealed side-profile <code>Leg Bye</code> poses mis-gated into <code>Normal</code> and noisy multi-player crops grabbing bowlers. Refining angle/knee-elevation gating and restricting training to single-umpire clips lifted pose accuracy to <strong>84.9%</strong>.</li>
  <li><strong>Frame-0 Warmup Guard:</strong> Gated pose fusion behind temporal video buffer warm-up (&ge;8 frames), eliminating single-frame spurious triggers at <code>t = 0.0s</code>.</li>
  <li><strong>Responsive HUD &amp; Universal H.264 Playback:</strong> Scaled HUD overlays dynamically by resolution and transcoded outputs via FFmpeg <code>libx264 (yuv420p +faststart)</code> for seamless GitHub/browser playback.</li>
</ol>

<h3>Assumptions, Current Limitations &amp; Future Roadmap</h3>
<ul>
  <li><strong>Assumptions:</strong> Standard broadcast or behind-the-bowler camera perspectives with clips spanning &ge;1–5 seconds so temporal windows observe both setup and outcome.</li>
  <li><strong>Limitations:</strong> (1) Teacher-assisted player labels can confuse crouching slip fielders with the <code>Wicketkeeper</code>, capping raw single-frame <code>Striker</code>/<code>Non-Striker</code> AP at 46–53%; (2) <code>Leg Bye</code> footage is scarce in public archives (49 clips / 28 poses), making pad-deflection boundaries visually ambiguous without audio; (3) hard broadcast camera cuts reset BoT-SORT track IDs.</li>
  <li><strong>Next-Generation Improvements:</strong> Add a dedicated high-resolution ball &amp; stumps tracker (TrackNet / SAHI) with pitch homography for geometric wide-line verification; fuse audio cues (YAMNet/PANNs bat-crack vs. pad-thud &amp; crowd roar) with <code>R(2+1)D-18</code>; and integrate jersey-level ReID embeddings (OSNet/CLIP) for cross-cut identity persistence.</li>
</ul>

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
