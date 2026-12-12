"""FastAPI entrypoint and async job orchestration for Stabilized EVM."""

from __future__ import annotations

import base64
import mimetypes
import shutil
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from app.config import (
    DEFAULT_MAX_PREVIEW_WIDTH,
    OUTPUT_DIR,
    UPLOAD_DIR,
    ensure_data_dirs,
)
from app.core.evm_pipeline import EVMConfig, run_evm_pipeline
from app.core.video_io import probe_video, read_video_frames, write_video_h264
from app.models import (
    EVMParams,
    JobCreateResponse,
    JobMetrics,
    JobStatusResponse,
    SyntheticDemoRequest,
    UploadResponse,
)
from app.utils.synthetic_video import save_synthetic_video

ensure_data_dirs()

app = FastAPI(
    title="Stabilized & Tracked EVM API",
    version="1.0.0",
    description="Backend API for stabilized and ROI-tracked Eulerian Video Magnification.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

_registry_lock = threading.Lock()
_videos_db: dict[str, dict] = {}
_jobs_db: dict[str, dict] = {}
_executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="evm-worker")


def _encode_thumbnail_data_url(frame_bgr) -> str:
    ok, buf = cv2.imencode(".jpg", frame_bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        raise ValueError("Failed to encode video thumbnail")
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def _register_video(
    video_id: str,
    filename: str,
    path: Path,
    default_roi: list[int] | None = None,
) -> UploadResponse:
    info = probe_video(path)
    thumbnail_data_url = _encode_thumbnail_data_url(info["first_frame_bgr"])
    record = {
        "video_id": video_id,
        "filename": filename,
        "path": path,
        "fps": info["fps"],
        "width": info["width"],
        "height": info["height"],
        "frame_count": info["frame_count"],
        "duration_seconds": info["duration_seconds"],
    }
    with _registry_lock:
        _videos_db[video_id] = record

    return UploadResponse(
        video_id=video_id,
        filename=filename,
        fps=info["fps"],
        width=info["width"],
        height=info["height"],
        frame_count=info["frame_count"],
        duration_seconds=info["duration_seconds"],
        thumbnail_data_url=thumbnail_data_url,
        original_url=f"/api/videos/{video_id}/original",
        default_roi=default_roi,
    )


def _update_job(job_id: str, **updates) -> None:
    with _registry_lock:
        if job_id in _jobs_db:
            _jobs_db[job_id].update(updates)


def _process_job_worker(job_id: str, video_id: str, params: EVMParams) -> None:
    try:
        with _registry_lock:
            video = _videos_db.get(video_id)
        if not video:
            raise ValueError(f"Video {video_id} no longer exists")

        _update_job(
            job_id,
            status="loading",
            progress=5.0,
            message="Decoding video frames",
        )
        max_w = None if params.full_resolution else DEFAULT_MAX_PREVIEW_WIDTH
        frames_bgr, fps, orig_size = read_video_frames(video["path"], max_width=max_w)

        cfg = EVMConfig(
            mode=params.mode,
            alpha=params.alpha,
            f_low=params.f_low,
            f_high=params.f_high,
            pyramid_levels=params.pyramid_levels,
            lambda_c=params.lambda_c,
            chrom_attenuation=params.chrom_attenuation,
            filter_type=params.filter_type,
            stabilize=params.stabilize,
            tracking_mode=params.tracking_mode,
            non_rigid_refinement=params.non_rigid_refinement,
            output_stabilized=params.output_stabilized,
            roi=tuple(params.roi) if params.roi is not None else None,
        )

        def on_progress(stage: str, pct: float, msg: str) -> None:
            _update_job(
                job_id,
                status=stage,
                progress=round(float(pct), 1),
                message=msg,
            )

        out_frames, metrics = run_evm_pipeline(
            frames_bgr,
            fps=fps,
            config=cfg,
            orig_size=orig_size,
            progress_cb=on_progress,
        )

        _update_job(
            job_id,
            status="encoding",
            progress=85.0,
            message="Encoding H.264 MP4 output",
        )
        out_path = OUTPUT_DIR / f"{job_id}.mp4"
        write_video_h264(out_frames, out_path, fps=fps)

        _update_job(
            job_id,
            status="completed",
            progress=100.0,
            message="Processing complete",
            output_path=out_path,
            result_url=f"/api/videos/{job_id}/result",
            metrics=JobMetrics(**metrics),
        )
    except Exception as exc:
        _update_job(
            job_id,
            status="failed",
            progress=100.0,
            message="Processing failed",
            error=str(exc),
        )


@app.get("/api/health")
def health_check() -> dict:
    return {"status": "ok"}


@app.post("/api/upload", response_model=UploadResponse)
async def upload_video(file: UploadFile = File(...)) -> UploadResponse:
    if not file.filename:
        raise HTTPException(status_code=400, detail="Missing uploaded filename")

    video_id = uuid.uuid4().hex
    suffix = Path(file.filename).suffix.lower() or ".mp4"
    dest_path = UPLOAD_DIR / f"{video_id}{suffix}"

    try:
        with dest_path.open("wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
    finally:
        await file.close()

    try:
        return _register_video(video_id=video_id, filename=file.filename, path=dest_path)
    except Exception as exc:
        dest_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=f"Invalid video file: {exc}") from exc


@app.post("/api/demo/synthetic", response_model=UploadResponse)
def create_synthetic_demo(body: SyntheticDemoRequest) -> UploadResponse:
    video_id = uuid.uuid4().hex
    filename = f"synthetic_{body.signal_type}_shaky.mp4"
    dest_path = UPLOAD_DIR / f"{video_id}.mp4"
    meta = save_synthetic_video(
        dest_path,
        duration_sec=5.0,
        fps=30.0,
        width=320,
        height=240,
        signal_type=body.signal_type,
        shake_amp=15.0,
    )
    default_roi = meta.get("arm_roi_frame0") if body.signal_type == "moving_arm" else None
    return _register_video(
        video_id=video_id,
        filename=filename,
        path=dest_path,
        default_roi=default_roi,
    )


@app.get("/api/videos/{video_id}/original")
def get_original_video(video_id: str) -> FileResponse:
    with _registry_lock:
        video = _videos_db.get(video_id)
    if not video or not Path(video["path"]).exists():
        raise HTTPException(status_code=404, detail="Video not found")

    path = Path(video["path"])
    media_type, _ = mimetypes.guess_type(str(path))
    return FileResponse(
        path=path,
        media_type=media_type or "video/mp4",
        filename=video["filename"],
    )


@app.post("/api/process/{video_id}", response_model=JobCreateResponse)
def start_processing(video_id: str, params: EVMParams) -> JobCreateResponse:
    with _registry_lock:
        video = _videos_db.get(video_id)
    if not video:
        raise HTTPException(status_code=404, detail="Video not found")

    nyquist = video["fps"] / 2.0
    if params.f_high >= nyquist:
        raise HTTPException(
            status_code=422,
            detail=(
                f"High cutoff frequency ({params.f_high} Hz) must be below "
                f"Nyquist limit ({nyquist:.2f} Hz for {video['fps']:.2f} FPS)."
            ),
        )

    job_id = uuid.uuid4().hex
    with _registry_lock:
        _jobs_db[job_id] = {
            "job_id": job_id,
            "video_id": video_id,
            "status": "queued",
            "progress": 0.0,
            "message": "Queued for processing",
            "result_url": None,
            "error": None,
            "metrics": None,
            "output_path": None,
        }

    _executor.submit(_process_job_worker, job_id, video_id, params)
    return JobCreateResponse(job_id=job_id, status="queued")


@app.get("/api/jobs/{job_id}", response_model=JobStatusResponse)
def get_job_status(job_id: str) -> JobStatusResponse:
    with _registry_lock:
        job = _jobs_db.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")
        snapshot = dict(job)

    return JobStatusResponse(
        job_id=snapshot["job_id"],
        video_id=snapshot["video_id"],
        status=snapshot["status"],
        progress=snapshot["progress"],
        message=snapshot["message"],
        result_url=snapshot["result_url"],
        error=snapshot["error"],
        metrics=snapshot["metrics"],
    )


@app.get("/api/videos/{job_id}/result")
def get_result_video(job_id: str) -> FileResponse:
    with _registry_lock:
        job = _jobs_db.get(job_id)
        out_path = Path(job["output_path"]) if job and job.get("output_path") else None

    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    if job["status"] != "completed" or out_path is None or not out_path.exists():
        raise HTTPException(status_code=409, detail="Result video is not ready yet")

    return FileResponse(
        path=out_path,
        media_type="video/mp4",
        filename=f"evm_{job_id[:8]}.mp4",
    )
