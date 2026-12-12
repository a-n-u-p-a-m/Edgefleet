"""Cache MobileNetV3-Small weights for Deep ReID and fetch additional real Leg Bye cricket clips."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import imageio_ffmpeg
import torchvision.models as tv_models

YTDLP = str(Path(sys.executable).parent / "yt-dlp.exe")
FFMPEG_EXE = imageio_ffmpeg.get_ffmpeg_exe()
OUT_DIR = Path("data/raw/youtube_clips/leg_bye")
MANIFEST_PATH = Path("data/raw/youtube_sources_manifest.json")

BAD_WORDS = (
    "cricket 22", "cricket 24", "cricket 26", "real cricket", "rc24", "rc22",
    "glitch", "gameplay", "game", "dream cricket", "wcc3", "gaming", "ps5", "xbox",
    "cricket 19", "cricket 07", "ea sports", "stick cricket",
)

QUERIES = [
    ("ytsearch12:cricket leg bye runs umpire signal", 75),
    ("ytsearch12:leg bye four runs cricket highlights", 75),
    ("ytsearch10:ball hits pad runs leg bye cricket", 75),
    ("ytsearch10:cricket match leg byes extra runs", 90),
    ("ytsearch10:umpire gives leg bye cricket", 75),
]


def main() -> None:
    print("[CACHE] Caching torchvision MobileNetV3-Small (ImageNet) for Deep Appearance ReID...")
    _ = tv_models.mobilenet_v3_small(weights=tv_models.MobileNet_V3_Small_Weights.DEFAULT)
    print("  [OK] mobilenet_v3_small cached")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8")) if MANIFEST_PATH.exists() else []
    seen = {it["id"] for it in manifest}

    added = 0
    for query, max_dur in QUERIES:
        print(f"\n[SEARCH] {query}")
        res = subprocess.run(
            [
                YTDLP, "--dump-json", "--no-playlist",
                "--match-filter", f"duration <= {max_dur} & duration >= 4",
                query,
            ],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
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
                added += 1
                added_q += 1
                if added_q >= 4:
                    break

    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    shutil.copy2(MANIFEST_PATH, Path("data/splits/youtube_sources_manifest.json"))
    print(f"\n[DONE] Added {added} more Leg Bye clips (manifest total={len(manifest)})")


if __name__ == "__main__":
    main()
