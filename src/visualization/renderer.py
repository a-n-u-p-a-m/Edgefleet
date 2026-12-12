"""Video overlay renderer (Supervision + OpenCV HUD) and browser-playable H.264 MP4 writer.

Renders:
  - Color-coded bounding boxes around detected individuals
  - Role labels, consistent tracking IDs, and confidence scores
  - Top-left semi-transparent Activity HUD with predicted delivery outcome, confidence,
    class probability bars, and active cue indicator (Video / Video + Umpire Pose)
  - Event alert badge + subtle colored frame border when Wide / Leg Bye / Boundary triggers
  - Bottom metadata bar (frame index, timestamp, active tracks, processing FPS)
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import imageio_ffmpeg
import numpy as np
import supervision as sv

from src.tracking.spatial_role_refiner import ROLE_NAMES, TrackedPlayer

DEFAULT_ROLE_HEX: Dict[str, str] = {
    "Striker": "#22C55E",
    "Non-Striker": "#06B6D4",
    "Wicketkeeper": "#F59E0B",
    "Umpire": "#EF4444",
    "Other Person": "#64748B",
}

DEFAULT_EVENT_BGR: Dict[str, Tuple[int, int, int]] = {
    "Normal": (85, 65, 51),       # Slate
    "Wide": (22, 115, 249),       # Orange (#F97316 in BGR)
    "Leg Bye": (246, 92, 139),    # Purple (#8B5CF6 in BGR)
    "Boundary": (129, 185, 16),   # Emerald (#10B981 in BGR)
}


def hex_to_bgr(hex_str: str) -> Tuple[int, int, int]:
    h = hex_str.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return (b, g, r)


class CricketOverlayRenderer:
    """Renders clean broadcast-style player tracking & activity classification overlays."""

    def __init__(
        self,
        role_colors: Optional[Dict[str, str]] = None,
        event_colors: Optional[Dict[str, str]] = None,
    ) -> None:
        self.role_hex = role_colors or DEFAULT_ROLE_HEX
        self.event_bgr = (
            {k: hex_to_bgr(v) for k, v in event_colors.items()}
            if event_colors
            else DEFAULT_EVENT_BGR
        )

        palette = sv.ColorPalette(
            [sv.Color.from_hex(self.role_hex[ROLE_NAMES[i]]) for i in range(len(ROLE_NAMES))]
        )
        self.box_annotator = sv.RoundBoxAnnotator(
            color=palette,
            thickness=2,
            roundness=0.2,
            color_lookup=sv.ColorLookup.CLASS,
        )
        self.label_annotator = sv.LabelAnnotator(
            color=palette,
            text_color=sv.Color.WHITE,
            text_scale=0.45,
            text_thickness=1,
            text_padding=4,
            border_radius=4,
            color_lookup=sv.ColorLookup.CLASS,
        )

    def render_frame(
        self,
        frame_bgr: np.ndarray,
        players: List[TrackedPlayer],
        activity: Dict,
        frame_idx: int,
        timestamp_sec: float,
        fps_proc: float = 0.0,
        umpire_keypoints: Optional[np.ndarray] = None,
        ball_trail: Optional[List[Tuple[int, int]]] = None,
        pitch_polygon: Optional[List[Tuple[int, int]]] = None,
        ball_outside_wide: bool = False,
        stump_boxes: Optional[List[Tuple[float, float, float, float]]] = None,
        ball_pitch_meters: Optional[Tuple[float, float]] = None,
    ) -> np.ndarray:
        canvas = frame_bgr.copy()
        h, w = canvas.shape[:2]

        # 0a. Draw subtle perspective pitch corridor & wide guidelines when pitch is visible
        if pitch_polygon and len(pitch_polygon) == 4:
            pts = np.array(pitch_polygon, dtype=np.int32)
            overlay_p = canvas.copy()
            cv2.polylines(overlay_p, [pts], isClosed=True, color=(56, 189, 248), thickness=1, lineType=cv2.LINE_AA)
            # Project subtle dashed wide-line offset 12% outside left/right pitch edges
            tl, tr, br, bl = pts
            top_w = max(tr[0] - tl[0], 10)
            bot_w = max(br[0] - bl[0], 10)
            wl_t = (max(0, int(tl[0] - 0.12 * top_w)), int(tl[1]))
            wl_b = (max(0, int(bl[0] - 0.12 * bot_w)), int(bl[1]))
            wr_t = (min(w - 1, int(tr[0] + 0.12 * top_w)), int(tr[1]))
            wr_b = (min(w - 1, int(br[0] + 0.12 * bot_w)), int(br[1]))
            wide_col = (22, 115, 249) if ball_outside_wide else (148, 163, 184)
            cv2.line(overlay_p, wl_t, wl_b, wide_col, 1, cv2.LINE_AA)
            cv2.line(overlay_p, wr_t, wr_b, wide_col, 1, cv2.LINE_AA)
            cv2.addWeighted(overlay_p, 0.55, canvas, 0.45, 0, canvas)

        # 0b. Draw subtle glowing ball trajectory tail when tracked
        if ball_trail and len(ball_trail) >= 2:
            for i in range(1, len(ball_trail)):
                alpha_i = i / float(len(ball_trail))
                thickness = max(1, int(round(1 + 3 * alpha_i)))
                color = (22, 115, 249) if ball_outside_wide else (0, int(180 + 75 * alpha_i), 255)
                cv2.line(canvas, ball_trail[i - 1], ball_trail[i], color, thickness, cv2.LINE_AA)
            cv2.circle(canvas, ball_trail[-1], 5, (0, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(canvas, ball_trail[-1], 7, (0, 140, 255), 1, cv2.LINE_AA)
            if ball_pitch_meters is not None:
                xm, ym = ball_pitch_meters
                tag = f"{xm:+.2f}m,{ym:.1f}m" + (" [WIDE]" if ball_outside_wide else "")
                tx, ty = min(w - 135, ball_trail[-1][0] + 9), max(20, ball_trail[-1][1] - 8)
                cv2.putText(canvas, tag, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 255, 255), 1, cv2.LINE_AA)

        # 0c. Draw detected Stumps boxes when learned YOLO11n stumps detector is active
        if stump_boxes:
            for sx1, sy1, sx2, sy2 in stump_boxes:
                cv2.rectangle(canvas, (int(sx1), int(sy1)), (int(sx2), int(sy2)), (0, 215, 255), 1, cv2.LINE_AA)
                cv2.putText(canvas, "STUMPS", (int(sx1), max(12, int(sy1) - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.32, (0, 215, 255), 1, cv2.LINE_AA)

        # 1. Draw player bounding boxes & labels via Supervision
        if players:
            xyxy = np.array([p.bbox_xyxy for p in players], dtype=np.float32)
            class_id = np.array([p.role_id for p in players], dtype=int)
            confidence = np.array([p.confidence for p in players], dtype=np.float32)
            tracker_id = np.array([p.track_id for p in players], dtype=int)

            detections = sv.Detections(
                xyxy=xyxy,
                class_id=class_id,
                confidence=confidence,
                tracker_id=tracker_id,
            )
            labels = [
                f"#{p.track_id} {p.role_name} {p.confidence:.2f}" if p.track_id >= 0
                else f"{p.role_name} {p.confidence:.2f}"
                for p in players
            ]
            canvas = self.box_annotator.annotate(scene=canvas, detections=detections)
            canvas = self.label_annotator.annotate(scene=canvas, detections=detections, labels=labels)

        # Optional subtle umpire skeleton overlay when pose branch is active
        if umpire_keypoints is not None and umpire_keypoints.shape == (17, 3):
            self._draw_umpire_skeleton(canvas, umpire_keypoints)

        # 2. Event alert border + non-overlapping alert banner when non-Normal event triggers
        event_label = activity.get("label", "Normal")
        event_conf = float(activity.get("confidence", 0.0))
        triggered = bool(activity.get("event_triggered", False))
        accent_bgr = self.event_bgr.get(event_label, (85, 65, 51))
        ui_scale = float(np.clip(min(w / 1280.0, h / 720.0), 0.58, 1.05))

        if triggered:
            border_t = max(3, int(round(6 * ui_scale)))
            cv2.rectangle(canvas, (border_t // 2, border_t // 2), (w - border_t // 2 - 1, h - border_t // 2 - 1), accent_bgr, thickness=border_t)
            banner_text = f"EVENT: {event_label.upper()} ({event_conf * 100:.1f}%)"
            b_font = 0.68 * ui_scale
            (tw, th), _ = cv2.getTextSize(banner_text, cv2.FONT_HERSHEY_SIMPLEX, b_font, 2)
            pad_x = int(round(16 * ui_scale))
            pad_y = int(round(10 * ui_scale))
            bx1 = max((w - tw) // 2 - pad_x, 10)
            bx2 = min(bx1 + tw + 2 * pad_x, w - 10)
            # Place top-center on wide frames, or bottom-center on compact frames so it never touches the HUD
            if w >= 820:
                by1 = int(round(12 * ui_scale))
            else:
                by1 = h - th - 2 * pad_y - int(round(34 * ui_scale))
            by2 = by1 + th + 2 * pad_y
            overlay = canvas.copy()
            cv2.rectangle(overlay, (bx1, by1), (bx2, by2), accent_bgr, -1)
            cv2.addWeighted(overlay, 0.88, canvas, 0.12, 0, canvas)
            cv2.putText(
                canvas,
                banner_text,
                (bx1 + pad_x, by1 + th + pad_y - 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                b_font,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

        # 3. Top-left Activity HUD panel (with class probability bars)
        self._draw_activity_hud(canvas, activity, accent_bgr, ui_scale)

        # 4. Top-right compact Role Legend
        self._draw_role_legend(canvas, players, ui_scale)

        # 5. Bottom-left metadata status bar
        meta = f"Frame: {frame_idx} | Time: {timestamp_sec:05.2f}s | Tracks: {len(players)}"
        if fps_proc > 0:
            meta += f" | {fps_proc:.1f} FPS"
        m_font = max(0.36, 0.48 * ui_scale)
        (mw, mh), _ = cv2.getTextSize(meta, cv2.FONT_HERSHEY_SIMPLEX, m_font, 1)
        overlay = canvas.copy()
        cv2.rectangle(overlay, (8, h - mh - 14), (20 + mw, h - 6), (15, 23, 42), -1)
        cv2.addWeighted(overlay, 0.74, canvas, 0.26, 0, canvas)
        cv2.putText(
            canvas,
            meta,
            (14, h - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            m_font,
            (226, 232, 240),
            1,
            cv2.LINE_AA,
        )

        return canvas

    def _draw_activity_hud(self, canvas: np.ndarray, activity: Dict, accent_bgr: Tuple[int, int, int], s: float = 1.0) -> None:
        x1, y1 = int(round(10 * s)), int(round(10 * s))
        panel_w, panel_h = int(round(248 * s)), int(round(146 * s))
        overlay = canvas.copy()
        cv2.rectangle(overlay, (x1, y1), (x1 + panel_w, y1 + panel_h), (15, 23, 42), -1)
        cv2.addWeighted(overlay, 0.78, canvas, 0.22, 0, canvas)
        cv2.rectangle(canvas, (x1, y1), (x1 + max(3, int(round(5 * s))), y1 + panel_h), accent_bgr, -1)

        label = activity.get("label", "Normal")
        conf = float(activity.get("confidence", 0.0))
        cue = activity.get("cue_source", "video")

        cv2.putText(canvas, "ACTIVITY / OUTCOME", (x1 + int(12 * s), y1 + int(19 * s)), cv2.FONT_HERSHEY_SIMPLEX, max(0.32, 0.42 * s), (148, 163, 184), 1, cv2.LINE_AA)
        cv2.putText(canvas, f"{label} ({conf * 100:.1f}%)", (x1 + int(12 * s), y1 + int(42 * s)), cv2.FONT_HERSHEY_SIMPLEX, max(0.42, 0.60 * s), (255, 255, 255), max(1, int(round(2 * s))), cv2.LINE_AA)
        cv2.putText(canvas, f"Cue: {cue}", (x1 + int(12 * s), y1 + int(59 * s)), cv2.FONT_HERSHEY_SIMPLEX, max(0.30, 0.38 * s), (203, 213, 225), 1, cv2.LINE_AA)

        probs = activity.get("probabilities", {})
        bar_y = y1 + int(73 * s)
        bar_step = int(round(17 * s))
        bx_start = x1 + int(round(80 * s))
        bx_max = int(round(112 * s))
        bar_h = max(5, int(round(9 * s)))
        for cls_name in ("Wide", "Leg Bye", "Boundary", "Normal"):
            p = float(probs.get(cls_name, 0.0))
            bar_color = self.event_bgr.get(cls_name, (120, 120, 120))
            cv2.putText(canvas, f"{cls_name:<8}", (x1 + int(12 * s), bar_y + bar_h), cv2.FONT_HERSHEY_SIMPLEX, max(0.29, 0.37 * s), (226, 232, 240), 1, cv2.LINE_AA)
            cv2.rectangle(canvas, (bx_start, bar_y + 1), (bx_start + bx_max, bar_y + bar_h + 1), (51, 65, 85), -1)
            fill_w = int(round(bx_max * min(max(p, 0.0), 1.0)))
            if fill_w > 0:
                cv2.rectangle(canvas, (bx_start, bar_y + 1), (bx_start + fill_w, bar_y + bar_h + 1), bar_color, -1)
            cv2.putText(canvas, f"{p * 100:4.0f}%", (bx_start + bx_max + int(5 * s), bar_y + bar_h), cv2.FONT_HERSHEY_SIMPLEX, max(0.28, 0.36 * s), (203, 213, 225), 1, cv2.LINE_AA)
            bar_y += bar_step

    def _draw_role_legend(self, canvas: np.ndarray, players: List[TrackedPlayer], s: float = 1.0) -> None:
        _, w = canvas.shape[:2]
        counts = {name: 0 for name in ROLE_NAMES.values()}
        for p in players:
            counts[p.role_name] = counts.get(p.role_name, 0) + 1

        panel_w, panel_h = int(round(154 * s)), int(round(120 * s))
        x1 = w - panel_w - int(round(10 * s))
        y1 = int(round(10 * s))
        if x1 < int(round(270 * s)):
            return

        overlay = canvas.copy()
        cv2.rectangle(overlay, (x1, y1), (x1 + panel_w, y1 + panel_h), (15, 23, 42), -1)
        cv2.addWeighted(overlay, 0.72, canvas, 0.28, 0, canvas)
        cv2.putText(canvas, "PLAYER ROLES", (x1 + int(10 * s), y1 + int(18 * s)), cv2.FONT_HERSHEY_SIMPLEX, max(0.30, 0.40 * s), (148, 163, 184), 1, cv2.LINE_AA)

        ry = y1 + int(34 * s)
        for role_name in ROLE_NAMES.values():
            bgr = hex_to_bgr(self.role_hex[role_name])
            cv2.circle(canvas, (x1 + int(15 * s), ry - int(3 * s)), max(3, int(round(5 * s))), bgr, -1)
            cv2.putText(
                canvas,
                f"{role_name}: {counts[role_name]}",
                (x1 + int(26 * s), ry),
                cv2.FONT_HERSHEY_SIMPLEX,
                max(0.30, 0.39 * s),
                (241, 245, 249),
                1,
                cv2.LINE_AA,
            )
            ry += int(round(18 * s))

    @staticmethod
    def _draw_umpire_skeleton(canvas: np.ndarray, kps: np.ndarray) -> None:
        edges = [(5, 6), (5, 7), (7, 9), (6, 8), (8, 10), (5, 11), (6, 12), (11, 13), (12, 14), (13, 15), (14, 16)]
        for a, b in edges:
            if kps[a, 2] > 0.35 and kps[b, 2] > 0.35:
                pt1 = (int(kps[a, 0]), int(kps[a, 1]))
                pt2 = (int(kps[b, 0]), int(kps[b, 1]))
                cv2.line(canvas, pt1, pt2, (0, 255, 255), 2, cv2.LINE_AA)
        for i in range(5, 17):
            if kps[i, 2] > 0.35:
                cv2.circle(canvas, (int(kps[i, 0]), int(kps[i, 1])), 3, (0, 215, 255), -1)


def transcode_to_h264(raw_mp4: Path, out_mp4: Path, crf: int = 23) -> Path:
    """Re-encode OpenCV MP4 to browser/GitHub-playable H.264 (yuv420p)."""
    ffmpeg_bin = imageio_ffmpeg.get_ffmpeg_exe()
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg_bin,
        "-y",
        "-i",
        str(raw_mp4),
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        str(crf),
        "-movflags",
        "+faststart",
        str(out_mp4),
    ]
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"FFmpeg transcode failed: {res.stderr[-500:]}")
    return out_mp4
