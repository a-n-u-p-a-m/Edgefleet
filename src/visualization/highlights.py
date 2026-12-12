"""Match Highlights Auto-Cutter: stitches detected non-Normal cricket events into a highlight reel MP4."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import List, Tuple

import imageio_ffmpeg

FFMPEG_EXE = imageio_ffmpeg.get_ffmpeg_exe()


def extract_event_intervals(
    frames: List[dict],
    pad_sec: float = 0.6,
    merge_gap_sec: float = 1.2,
    min_clip_sec: float = 1.0,
) -> List[Tuple[float, float, str]]:
    """Find contiguous non-Normal event intervals [(start_s, end_s, label), ...]."""
    if not frames:
        return []
    max_t = float(frames[-1].get("timestamp_sec", 0.0)) + 0.1
    raw: List[Tuple[float, float, str]] = []
    cur_start = None
    cur_label = None
    last_t = 0.0

    for fr in frames:
        t = float(fr.get("timestamp_sec", 0.0))
        act = fr.get("activity", {})
        lbl = str(act.get("label", "Normal"))
        is_ev = lbl != "Normal" and float(act.get("confidence", 0.0)) >= 0.45
        if is_ev:
            if cur_start is None:
                cur_start = t
                cur_label = lbl
            last_t = t
        else:
            if cur_start is not None:
                raw.append((max(0.0, cur_start - pad_sec), min(max_t, last_t + pad_sec), cur_label or "Event"))
                cur_start = None
                cur_label = None
    if cur_start is not None:
        raw.append((max(0.0, cur_start - pad_sec), min(max_t, last_t + pad_sec), cur_label or "Event"))

    if not raw:
        return []

    merged: List[Tuple[float, float, str]] = [raw[0]]
    for s, e, lbl in raw[1:]:
        ps, pe, pl = merged[-1]
        if s <= pe + merge_gap_sec:
            merged[-1] = (ps, max(pe, e), pl)
        else:
            merged.append((s, e, lbl))

    return [(s, max(e, s + min_clip_sec), lbl) for s, e, lbl in merged]


def build_highlight_reel(annotated_video: Path, annotations_json: Path, out_reel: Path) -> dict:
    """Cut and stitch detected cricket event intervals into a single H.264 highlight reel."""
    data = json.loads(annotations_json.read_text(encoding="utf-8"))
    intervals = extract_event_intervals(data.get("frames", []))
    out_reel.parent.mkdir(parents=True, exist_ok=True)

    if not intervals:
        # Fallback: copy full clip if no sub-interval was segmented
        subprocess.run([FFMPEG_EXE, "-y", "-i", str(annotated_video), "-c", "copy", str(out_reel)],
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        return {"intervals": [], "highlight_count": 0, "output_video": str(out_reel)}

    tmp_dir = out_reel.parent / f"_hl_{out_reel.stem}"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    seg_files: List[Path] = []

    for idx, (s, e, _lbl) in enumerate(intervals):
        seg = tmp_dir / f"seg_{idx:02d}.mp4"
        dur = max(0.8, e - s)
        res = subprocess.run(
            [
                FFMPEG_EXE, "-y", "-ss", f"{s:.2f}", "-i", str(annotated_video),
                "-t", f"{dur:.2f}", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                "-preset", "veryfast", "-crf", "23", "-an", str(seg),
            ],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )
        if res.returncode == 0 and seg.exists():
            seg_files.append(seg)

    if len(seg_files) == 1:
        seg_files[0].replace(out_reel)
    elif len(seg_files) > 1:
        concat_txt = tmp_dir / "list.txt"
        concat_txt.write_text("\n".join(f"file '{p.resolve().as_posix()}'" for p in seg_files), encoding="utf-8")
        subprocess.run(
            [
                FFMPEG_EXE, "-y", "-f", "concat", "-safe", "0", "-i", str(concat_txt),
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out_reel),
            ],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )

    # Cleanup temp segments
    for p in tmp_dir.glob("*"):
        p.unlink(missing_ok=True)
    tmp_dir.rmdir()

    return {
        "highlight_count": len(intervals),
        "intervals": [{"start_sec": round(s, 2), "end_sec": round(e, 2), "event": lbl} for s, e, lbl in intervals],
        "output_video": str(out_reel),
    }
