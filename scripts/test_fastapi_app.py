"""End-to-end automated integration test for the EdgeFleet.AI FastAPI Web App."""

from __future__ import annotations

import sys
import time
from pathlib import Path

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.main import app


def main() -> None:
    client = TestClient(app)

    # 1. Frontend HTML
    r = client.get("/")
    assert r.status_code == 200 and "EdgeFleet.AI" in r.text, f"GET / failed: {r.status_code}"
    print("[PASS] GET / (Web UI HTML loaded)")

    # 2. Health endpoint
    r = client.get("/api/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"
    print(f"[PASS] GET /api/health -> GPU={r.json()['gpu_name']}")

    # 2b. Dynamic Model Catalog endpoint
    r_mod = client.get("/api/models")
    assert r_mod.status_code == 200
    mc = r_mod.json()
    det_ids = [d["id"] for d in mc["player_detectors"]]
    act_ids = [a["id"] for a in mc["activity_models"]]
    assert "player_role_yolo11s.pt" in det_ids and "player_role_yolo11m.pt" in det_ids
    assert {"ensemble", "r2plus1d_18", "convnext_bigru"} <= set(act_ids)
    print(f"[PASS] GET /api/models -> detectors={det_ids}, activity={act_ids}")

    # 3. Preloaded demos & downloads
    r = client.get("/api/demos")
    demos = r.json()["demos"]
    assert r.status_code == 200 and len(demos) >= 3, f"Expected >=3 demos, got {len(demos)}"
    print(f"[PASS] GET /api/demos -> {len(demos)} preloaded scenarios")

    r_det = client.get("/api/demos/wide_demo")
    assert r_det.status_code == 200 and len(r_det.json()["frames"]) > 0
    r_vid = client.get("/api/demos/wide_demo/video")
    assert r_vid.status_code == 200 and len(r_vid.content) > 50_000
    r_csv = client.get("/api/demos/wide_demo/annotations/csv")
    assert r_csv.status_code == 200 and "activity_label" in r_csv.text
    print("[PASS] GET /api/demos/wide_demo (+ video stream & CSV download)")

    # 4. Benchmarks & figures endpoint
    r_m = client.get("/api/metrics")
    assert r_m.status_code == 200 and len(r_m.json()["figures"]) >= 5
    print(f"[PASS] GET /api/metrics -> {len(r_m.json()['figures'])} evaluation figures")

    # 5. Live async upload & analysis job with custom model selection (YOLO11m @ 768 + ConvNeXt-BiGRU + ByteTrack)
    sample_vid = ROOT / "data/raw/cricket_delivery_videos/Dataset/test/Wide Balls/w7.mp4"
    with open(sample_vid, "rb") as f:
        r_up = client.post(
            "/api/analyze",
            files={"file": ("w7.mp4", f, "video/mp4")},
            data={
                "player_detector": "player_role_yolo11m.pt",
                "det_imgsz": "768",
                "tracker_type": "bytetrack",
                "activity_model": "convnext_bigru",
                "conf_threshold": "0.30",
                "enable_spatial_refiner": "true",
                "enable_reid": "true",
                "enable_pose": "true",
                "enable_audio": "true",
                "enable_ball_trail": "true",
            },
        )
    assert r_up.status_code == 200, f"POST /api/analyze failed: {r_up.text}"
    job_id = r_up.json()["job_id"]
    print(f"[INFO] Started custom-model async job {job_id}, polling until completion...")

    status_payload = None
    for _ in range(120):
        st = client.get(f"/api/jobs/{job_id}").json()
        if st["status"] in ("completed", "failed"):
            status_payload = st
            break
        time.sleep(0.5)

    assert status_payload is not None and status_payload["status"] == "completed", f"Job failed: {status_payload}"
    vs = status_payload["result"]["video_summary"]
    mu = status_payload["result"]["models_used"]
    assert mu["player_detector"] == "player_role_yolo11m.pt" and mu["det_imgsz"] == 768
    assert mu["tracker"] == "bytetrack" and mu["activity_model"] == "convnext_bigru"
    print(f"[PASS] POST /api/analyze (custom models) -> outcome={vs['predicted_outcome']} "
          f"(peak={vs['peak_confidence']:.3f}, models={mu})")

    r_jv = client.get(f"/api/jobs/{job_id}/video")
    r_jj = client.get(f"/api/jobs/{job_id}/annotations/json")
    assert r_jv.status_code == 200 and len(r_jv.content) > 50_000
    assert r_jj.status_code == 200 and len(r_jj.json()["frames"]) > 10
    print("[PASS] Job video stream & JSON annotation download verified!")
    print("\nALL FASTAPI INTEGRATION TESTS PASSED!")


if __name__ == "__main__":
    main()
