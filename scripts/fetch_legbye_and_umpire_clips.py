"""Search and download short publicly available cricket clips for Leg Bye & Umpire Signals using yt-dlp.

Logs exact video URLs, titles, uploaders, durations, and licenses to
data/raw/youtube_sources_manifest.json for full dataset attribution.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
import imageio_ffmpeg

YTDLP = str(Path(sys.executable).parent / "yt-dlp.exe")
FFMPEG_EXE = imageio_ffmpeg.get_ffmpeg_exe()
OUT_ROOT = Path("data/raw/youtube_clips")
OUT_ROOT.mkdir(parents=True, exist_ok=True)

SEARCHES = {
    "leg_bye": [
        ("ytsearch12:cricket leg bye delivery runs", 90),
        ("ytsearch10:cricket leg bye four boundary", 90),
        ("ytsearch10:cricket umpire leg bye signal", 120),
    ],
    "umpire_signals": [
        ("ytsearch8:cricket umpire signals wide leg bye four six", 240),
        ("ytsearch6:all cricket umpire hand signals explained", 240),
    ],
    "wide_modern": [
        ("ytsearch8:cricket wide ball umpire signal match", 90),
    ],
    "boundary_modern": [
        ("ytsearch8:cricket four runs boundary shot highlight short", 60),
        ("ytsearch8:cricket six runs shot highlight short", 60),
    ],
}


def search_and_download() -> None:
    manifest = []
    seen_ids = set()

    for category, queries in SEARCHES.items():
        cat_dir = OUT_ROOT / category
        cat_dir.mkdir(parents=True, exist_ok=True)
        for query, max_dur in queries:
            print(f"\n[SEARCH] {category}: {query} (max {max_dur}s)")
            cmd = [
                YTDLP,
                "--dump-json",
                "--no-playlist",
                "--match-filter",
                f"duration <= {max_dur} & duration >= 3",
                query,
            ]
            res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            entries = []
            for line in res.stdout.splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    info = json.loads(line)
                    entries.append(info)
                except json.JSONDecodeError:
                    continue

            print(f"  Found {len(entries)} candidate clips")
            downloaded_for_query = 0
            for info in entries:
                vid = info.get("id")
                if not vid or vid in seen_ids:
                    continue
                seen_ids.add(vid)
                title = info.get("title", "")
                url = info.get("webpage_url") or f"https://www.youtube.com/watch?v={vid}"
                out_file = cat_dir / f"{vid}.mp4"
                if not out_file.exists():
                    dl_cmd = [
                        YTDLP,
                        "--ffmpeg-location",
                        FFMPEG_EXE,
                        "-f",
                        "bestvideo[height<=720][ext=mp4]+bestaudio[ext=m4a]/best[height<=720][ext=mp4]/best[height<=720]",
                        "--merge-output-format",
                        "mp4",
                        "--no-playlist",
                        "-o",
                        str(cat_dir / "%(id)s.%(ext)s"),
                        url,
                    ]
                    dl_res = subprocess.run(dl_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                    if dl_res.returncode != 0 or not out_file.exists():
                        continue
                manifest.append(
                    {
                        "category": category,
                        "id": vid,
                        "title": title,
                        "uploader": info.get("uploader", ""),
                        "duration": info.get("duration", 0),
                        "license": info.get("license", "Standard YouTube / Public"),
                        "url": url,
                        "local_path": str(out_file),
                    }
                )
                downloaded_for_query += 1
                print(f"    [OK] {vid} ({info.get('duration', '?')}s): {title[:65]}")
                if downloaded_for_query >= 6:
                    break

    manifest_path = Path("data/raw/youtube_sources_manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"\n[DONE] Saved {len(manifest)} clips -> {manifest_path}")


if __name__ == "__main__":
    search_and_download()
