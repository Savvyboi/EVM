"""FastAPI entrypoint and async job orchestration for Stabilized EVM."""

from __future__ import annotations

import base64
import mimetypes
import shutil
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response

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


def _cleanup_old_artifacts(
    max_age_sec: float = 3600.0,
    max_items: int = 25,
) -> None:
    """Evict stale uploaded videos, job outputs, and registry entries."""
    now = time.time()
    paths_to_unlink: list[Path] = []

    with _registry_lock:
        active_video_ids = {
            j["video_id"]
            for j in _jobs_db.values()
            if j.get("status") not in ("completed", "failed")
        }

        # Evict expired completed/failed jobs first
        expired_jobs = [
            jid
            for jid, j in _jobs_db.items()
            if j.get("status") in ("completed", "failed")
            and (now - float(j.get("created_at", now))) > max_age_sec
        ]
        for jid in expired_jobs:
            job = _jobs_db.pop(jid)
            if job.get("output_path"):
                paths_to_unlink.append(Path(job["output_path"]))

        # Enforce max_items on completed/failed jobs (oldest first)
        finished_jobs = sorted(
            (
                (float(j.get("created_at", now)), jid)
                for jid, j in _jobs_db.items()
                if j.get("status") in ("completed", "failed")
            )
        )
        while len(_jobs_db) > max_items and finished_jobs:
            _, oldest_jid = finished_jobs.pop(0)
            job = _jobs_db.pop(oldest_jid, None)
            if job and job.get("output_path"):
                paths_to_unlink.append(Path(job["output_path"]))

        # Evict expired videos not referenced by active jobs
        expired_videos = [
            vid
            for vid, v in _videos_db.items()
            if vid not in active_video_ids
            and (now - float(v.get("created_at", now))) > max_age_sec
        ]
        for vid in expired_videos:
            video = _videos_db.pop(vid)
            paths_to_unlink.append(Path(video["path"]))

        # Enforce max_items on videos (oldest unreferenced first)
        unreferenced_videos = sorted(
            (
                (float(v.get("created_at", now)), vid)
                for vid, v in _videos_db.items()
                if vid not in active_video_ids
            )
        )
        while len(_videos_db) > max_items and unreferenced_videos:
            _, oldest_vid = unreferenced_videos.pop(0)
            video = _videos_db.pop(oldest_vid, None)
            if video:
                paths_to_unlink.append(Path(video["path"]))

        tracked_paths = {Path(v["path"]).resolve() for v in _videos_db.values()} | {
            Path(j["output_path"]).resolve()
            for j in _jobs_db.values()
            if j.get("output_path")
        }

    for p in paths_to_unlink:
        p.unlink(missing_ok=True)

    # Also sweep orphaned files in UPLOAD_DIR / OUTPUT_DIR older than max_age_sec
    for directory in (UPLOAD_DIR, OUTPUT_DIR):
        if not directory.exists():
            continue
        for file_path in directory.iterdir():
            if not file_path.is_file():
                continue
            try:
                if file_path.resolve() in tracked_paths:
                    continue
                if (now - file_path.stat().st_mtime) > max_age_sec:
                    file_path.unlink(missing_ok=True)
            except OSError:
                pass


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
        "created_at": time.time(),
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

        effective_fps = (
            float(params.capture_fps_override)
            if params.capture_fps_override is not None
            else float(fps)
        )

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
            motion_algorithm=params.motion_algorithm,
            directional_mode=params.directional_mode,
            directional_sharpness=params.directional_sharpness,
            motion_axis_deg=params.motion_axis_deg,
            deblock_denoise=params.deblock_denoise,
            reject_outlier_frames=params.reject_outlier_frames,
            rolling_shutter_correction=params.rolling_shutter_correction,
            rppg_method=params.rppg_method,
            skin_mask_only=params.skin_mask_only,
            apply_skin_mask_video=params.apply_skin_mask_video,
            spectrum_method=params.spectrum_method,
            capture_fps_override=params.capture_fps_override,
            frame_timestamps=params.frame_timestamps,
            audio_envelope=params.audio_envelope,
            pcg_envelope=params.pcg_envelope,
            impact_analysis=params.impact_analysis,
            brush_mask=params.brush_mask.model_dump() if params.brush_mask else None,
            probe_points=[p.model_dump() for p in params.probe_points]
            if params.probe_points
            else None,
            calibration=params.calibration.model_dump() if params.calibration else None,
            band_split_stabilization=params.band_split_stabilization,
            compensate_exposure=params.compensate_exposure,
            reference_frame=params.reference_frame,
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
            fps=effective_fps,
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

    _cleanup_old_artifacts()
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
    _cleanup_old_artifacts()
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


@app.get("/api/videos/{video_id}/frame/{frame_idx}")
def get_video_frame(video_id: str, frame_idx: int) -> Response:
    with _registry_lock:
        video = _videos_db.get(video_id)
    if not video or not Path(video["path"]).exists():
        raise HTTPException(status_code=404, detail="Video not found")

    frame_count = int(video["frame_count"])
    if frame_idx < 0 or frame_idx >= frame_count:
        raise HTTPException(
            status_code=400,
            detail=f"frame_idx ({frame_idx}) out of bounds [0, {frame_count - 1}]",
        )

    cap = cv2.VideoCapture(str(video["path"]))
    if not cap.isOpened():
        raise HTTPException(status_code=500, detail="Could not open video file")
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ok, frame = cap.read()
    finally:
        cap.release()

    if not ok or frame is None:
        raise HTTPException(status_code=400, detail=f"Could not read frame {frame_idx}")

    ok_enc, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok_enc:
        raise HTTPException(status_code=500, detail="Failed to encode frame")
    return Response(content=buf.tobytes(), media_type="image/jpeg")


@app.post("/api/process/{video_id}", response_model=JobCreateResponse)
def start_processing(video_id: str, params: EVMParams) -> JobCreateResponse:
    with _registry_lock:
        video = _videos_db.get(video_id)
    if not video:
        raise HTTPException(status_code=404, detail="Video not found")

    effective_fps = float(params.capture_fps_override or video["fps"])
    nyquist = effective_fps / 2.0
    if params.f_high >= nyquist:
        raise HTTPException(
            status_code=422,
            detail=(
                f"High cutoff frequency ({params.f_high} Hz) must be below "
                f"Nyquist limit ({nyquist:.2f} Hz for {effective_fps:.2f} FPS)."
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
            "created_at": time.time(),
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
