"""Second targeted download pass for real broadcast Leg Bye & Umpire Signal clips (excluding video games)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
import imageio_ffmpeg

YTDLP = str(Path(sys.executable).parent / "yt-dlp.exe")
FFMPEG_EXE = imageio_ffmpeg.get_ffmpeg_exe()
OUT_ROOT = Path("data/raw/youtube_clips")
MANIFEST_PATH = Path("data/raw/youtube_sources_manifest.json")

BAD_WORDS = ("cricket 22", "cricket 24", "cricket 26", "real cricket", "rc24", "rc22", "glitch", "gameplay", "game", "dream cricket", "wcc3")

QUERIES = {
    "leg_bye": [
        ("ytsearch12:leg bye four cricket match highlights", 60),
        ("ytsearch12:leg byes cricket batting pad runs", 60),
        ("ytsearch10:cricket umpire signals leg bye", 90),
        ("ytsearch10:four leg byes cricket ipl OR psl OR bbl OR icc", 60),
    ],
    "umpire_signals": [
        ("ytsearch8:cricket umpire signal wide ball", 45),
        ("ytsearch8:cricket umpire signal six runs", 45),
        ("ytsearch8:cricket umpire signal four boundary", 45),
        ("ytsearch8:cricket umpire signal leg bye", 45),
    ],
}


def main() -> None:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8")) if MANIFEST_PATH.exists() else []
    # Clean out any video-game clips from pass 1
    cleaned = []
    for item in manifest:
        if any(bw in item.get("title", "").lower() for bw in BAD_WORDS):
            p = Path(item["local_path"])
            if p.exists():
                p.unlink()
            print(f"[REMOVED GAME CLIP] {item['title']}")
        else:
            cleaned.append(item)
    manifest = cleaned
    seen_ids = {item["id"] for item in manifest}

    for category, qlist in QUERIES.items():
        cat_dir = OUT_ROOT / category
        cat_dir.mkdir(parents=True, exist_ok=True)
        for query, max_dur in qlist:
            print(f"\n[SEARCH] {category}: {query}")
            cmd = [
                YTDLP,
                "--dump-json",
                "--no-playlist",
                "--match-filter",
                f"duration <= {max_dur} & duration >= 3",
                query,
            ]
            res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            added = 0
            for line in res.stdout.splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    info = json.loads(line)
                except json.JSONDecodeError:
                    continue
                vid = info.get("id")
                title = info.get("title", "")
                if not vid or vid in seen_ids:
                    continue
                if any(bw in title.lower() for bw in BAD_WORDS):
                    continue
                seen_ids.add(vid)
                url = info.get("webpage_url") or f"https://www.youtube.com/watch?v={vid}"
                out_file = cat_dir / f"{vid}.mp4"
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
                print(f"  [OK] {vid} ({info.get('duration', '?')}s): {title[:65]}")
                added += 1
                if added >= 6:
                    break

    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\n[DONE] Total manifest entries: {len(manifest)}")


if __name__ == "__main__":
    main()
