"""Download YOLO11m + ConvNeXt-Tiny base weights and fetch additional real Leg Bye cricket clips."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import imageio_ffmpeg
import timm
from ultralytics import YOLO

YTDLP = str(Path(sys.executable).parent / "yt-dlp.exe")
FFMPEG_EXE = imageio_ffmpeg.get_ffmpeg_exe()
OUT_DIR = Path("data/raw/youtube_clips/leg_bye")
MANIFEST_PATH = Path("data/raw/youtube_sources_manifest.json")

BAD_WORDS = (
    "cricket 22", "cricket 24", "cricket 26", "real cricket", "rc24", "rc22",
    "glitch", "gameplay", "game", "dream cricket", "wcc3", "gaming", "ps5", "xbox",
)

LEG_BYE_QUERIES = [
    ("ytsearch10:four leg byes cricket", 75),
    ("ytsearch10:cricket leg bye boundary match", 75),
    ("ytsearch10:leg byes off the pads cricket", 75),
    ("ytsearch8:cricket umpire leg bye signal explained", 90),
]


def main() -> None:
    wdir = Path("weights/pretrained")
    wdir.mkdir(parents=True, exist_ok=True)

    print("[CACHE] Loading yolo11m.pt ...")
    _ = YOLO("yolo11m.pt")
    if Path("yolo11m.pt").exists() and not (wdir / "yolo11m.pt").exists():
        shutil.move("yolo11m.pt", str(wdir / "yolo11m.pt"))
    print("  [OK] yolo11m.pt")

    print("[CACHE] Loading convnext_tiny.fb_in22k_ft_in1k ...")
    _ = timm.create_model("convnext_tiny.fb_in22k_ft_in1k", pretrained=True, num_classes=0)
    print("  [OK] convnext_tiny")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8")) if MANIFEST_PATH.exists() else []
    seen = {it["id"] for it in manifest}

    added_total = 0
    for query, max_dur in LEG_BYE_QUERIES:
        print(f"\n[SEARCH] {query}")
        cmd = [
            YTDLP, "--dump-json", "--no-playlist",
            "--match-filter", f"duration <= {max_dur} & duration >= 4",
            query,
        ]
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        added_q = 0
        for line in res.stdout.splitlines():
            if not line.strip():
                continue
            try:
                info = json.loads(line)
            except json.JSONDecodeError:
                continue
            vid = info.get("id")
            title = info.get("title", "")
            # Normalize Unicode bold/italic fancy chars for filter check
            ascii_low = title.encode("ascii", "ignore").decode("ascii").lower()
            if not vid or vid in seen:
                continue
            if any(bw in title.lower() or bw in ascii_low for bw in BAD_WORDS):
                continue
            seen.add(vid)
            url = info.get("webpage_url") or f"https://www.youtube.com/watch?v={vid}"
            out_file = OUT_DIR / f"{vid}.mp4"
            dl = subprocess.run(
                [
                    YTDLP, "--ffmpeg-location", FFMPEG_EXE,
                    "-f", "bestvideo[height<=720][ext=mp4]+bestaudio[ext=m4a]/best[height<=720][ext=mp4]/best[height<=720]",
                    "--merge-output-format", "mp4", "--no-playlist",
                    "-o", str(OUT_DIR / "%(id)s.%(ext)s"), url,
                ],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            )
            if dl.returncode == 0 and out_file.exists():
                manifest.append({
                    "category": "leg_bye",
                    "id": vid,
                    "title": title,
                    "uploader": info.get("uploader", ""),
                    "duration": info.get("duration", 0),
                    "license": info.get("license", "Standard YouTube / Public"),
                    "url": url,
                    "local_path": str(out_file),
                })
                print(f"  [OK] {vid} ({info.get('duration', '?')}s): {title[:65]}")
                added_q += 1
                added_total += 1
                if added_q >= 4:
                    break

    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    shutil.copy2(MANIFEST_PATH, Path("data/splits/youtube_sources_manifest.json"))
    print(f"\n[DONE] Added {added_total} new Leg Bye clips (manifest total={len(manifest)})")


if __name__ == "__main__":
    main()
