"""API integration tests using FastAPI TestClient."""

import time
from pathlib import Path

import cv2
from fastapi.testclient import TestClient

from app.main import app
from app.utils.synthetic_video import save_synthetic_video

client = TestClient(app)


def _poll_until_done(job_id: str, timeout_s: float = 30.0) -> dict:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        resp = client.get(f"/api/jobs/{job_id}")
        assert resp.status_code == 200
        data = resp.json()
        if data["status"] in ("completed", "failed"):
            return data
        time.sleep(0.1)
    raise TimeoutError(f"Job {job_id} did not finish within {timeout_s}s")


def test_health_endpoint():
    resp = client.get("/api/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


def test_synthetic_demo_process_and_stream_result(tmp_path: Path):
    demo_resp = client.post("/api/demo/synthetic", json={"signal_type": "motion"})
    assert demo_resp.status_code == 200
    video = demo_resp.json()
    assert video["width"] == 320
    assert video["height"] == 240
    assert video["frame_count"] == 150
    assert video["thumbnail_data_url"].startswith("data:image/jpeg;base64,")

    orig_resp = client.get(video["original_url"])
    assert orig_resp.status_code == 200
    assert len(orig_resp.content) > 10_000

    frame_resp = client.get(f"/api/videos/{video['video_id']}/frame/10")
    assert frame_resp.status_code == 200
    assert frame_resp.headers["content-type"].startswith("image/jpeg")
    assert len(frame_resp.content) > 1000

    oob_resp = client.get(f"/api/videos/{video['video_id']}/frame/9999")
    assert oob_resp.status_code == 400
    missing_resp = client.get("/api/videos/nonexistent_id/frame/0")
    assert missing_resp.status_code == 404

    proc_resp = client.post(
        f"/api/process/{video['video_id']}",
        json={
            "mode": "motion",
            "alpha": 20.0,
            "f_low": 1.4,
            "f_high": 2.6,
            "pyramid_levels": 4,
            "lambda_c": 16.0,
            "chrom_attenuation": 0.1,
            "filter_type": "butterworth",
            "stabilize": True,
            "tracking_mode": "global",
            "output_stabilized": True,
            "roi": [80, 60, 160, 120],
            "full_resolution": False,
        },
    )
    assert proc_resp.status_code == 200
    job_id = proc_resp.json()["job_id"]

    job = _poll_until_done(job_id)
    assert job["status"] == "completed", f"Job failed: {job.get('error')}"
    assert job["progress"] == 100.0
    assert job["metrics"]["stabilization_reduction_pct"] > 90.0
    assert job["metrics"]["signal_analysis"] is not None
    assert len(job["metrics"]["signal_analysis"]["waveform"]) == 150

    res_resp = client.get(job["result_url"])
    assert res_resp.status_code == 200
    assert res_resp.headers["content-type"].startswith("video/mp4")
    assert len(res_resp.content) > 10_000

    out_file = tmp_path / "downloaded_result.mp4"
    out_file.write_bytes(res_resp.content)
    cap = cv2.VideoCapture(str(out_file))
    try:
        assert cap.isOpened()
        assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 150
    finally:
        cap.release()


def test_upload_endpoint_and_nyquist_validation(tmp_path: Path):
    src_mp4 = tmp_path / "upload_test.mp4"
    save_synthetic_video(src_mp4, duration_sec=2.0, fps=30.0, signal_type="color")

    with src_mp4.open("rb") as f:
        up_resp = client.post(
            "/api/upload",
            files={"file": ("upload_test.mp4", f, "video/mp4")},
        )
    assert up_resp.status_code == 200
    video_id = up_resp.json()["video_id"]

    # Frequency >= Nyquist (15 Hz) should return HTTP 422
    bad_resp = client.post(
        f"/api/process/{video_id}",
        json={"f_low": 1.0, "f_high": 16.0},
    )
    assert bad_resp.status_code == 422

    # Slow-mo capture_fps_override=120 allows 30 Hz bandpass (< 60 Hz Nyquist)
    slowmo_resp = client.post(
        f"/api/process/{video_id}",
        json={
            "mode": "motion",
            "motion_algorithm": "acceleration",
            "f_low": 10.0,
            "f_high": 30.0,
            "capture_fps_override": 120.0,
            "stabilize": False,
        },
    )
    assert slowmo_resp.status_code == 200
    slowmo_job = _poll_until_done(slowmo_resp.json()["job_id"])
    assert slowmo_job["status"] == "completed"
    assert slowmo_job["metrics"]["effective_fps"] == 120.0


def test_moving_arm_synthetic_demo_and_object_track_api(tmp_path: Path):
    demo_resp = client.post("/api/demo/synthetic", json={"signal_type": "moving_arm"})
    assert demo_resp.status_code == 200
    video = demo_resp.json()
    assert video["width"] == 320
    assert video["height"] == 240
    assert video["frame_count"] == 150
    assert video["default_roi"] == [106, 95, 108, 50]

    proc_resp = client.post(
        f"/api/process/{video['video_id']}",
        json={
            "mode": "color",
            "alpha": 25.0,
            "f_low": 1.0,
            "f_high": 2.0,
            "pyramid_levels": 4,
            "lambda_c": 16.0,
            "chrom_attenuation": 1.0,
            "filter_type": "ideal",
            "stabilize": True,
            "tracking_mode": "object_track",
            "non_rigid_refinement": True,
            "output_stabilized": True,
            "roi": video["default_roi"],
            "full_resolution": False,
        },
    )
    assert proc_resp.status_code == 200
    job_id = proc_resp.json()["job_id"]

    job = _poll_until_done(job_id)
    assert job["status"] == "completed", f"Job failed: {job.get('error')}"
    metrics = job["metrics"]
    assert metrics["stabilization_scope"] == "roi"
    assert metrics["stabilization_reduction_pct"] > 85.0
    assert metrics["tracked_boxes"] is not None
    assert len(metrics["tracked_boxes"]) == 150
    assert len(metrics["tracked_boxes"][0]) == 5

    res_resp = client.get(job["result_url"])
    assert res_resp.status_code == 200
    out_file = tmp_path / "moving_arm_result.mp4"
    out_file.write_bytes(res_resp.content)
    cap = cv2.VideoCapture(str(out_file))
    try:
        assert cap.isOpened()
        assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 150
    finally:
        cap.release()
