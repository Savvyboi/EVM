"""Video I/O, color space conversion (RGB <-> YIQ), and H.264 MP4 encoding."""

from __future__ import annotations

import subprocess
from pathlib import Path

import cv2
import numpy as np

from app.config import FFMPEG_BIN

# Standard NTSC RGB <-> YIQ transformation matrices
RGB_TO_YIQ = np.array(
    [
        [0.299, 0.587, 0.114],
        [0.596, -0.274, -0.322],
        [0.211, -0.523, 0.312],
    ],
    dtype=np.float32,
)
YIQ_TO_RGB = np.linalg.inv(RGB_TO_YIQ).astype(np.float32)


def rgb_to_yiq(img_rgb: np.ndarray) -> np.ndarray:
    """Convert normalized float32 RGB image/volume [0, 1] to YIQ."""
    arr = np.asarray(img_rgb, dtype=np.float32)
    return arr @ RGB_TO_YIQ.T


def yiq_to_rgb(img_yiq: np.ndarray) -> np.ndarray:
    """Convert float32 YIQ image/volume back to RGB."""
    arr = np.asarray(img_yiq, dtype=np.float32)
    return arr @ YIQ_TO_RGB.T


def bgr_to_yiq(frames_bgr: np.ndarray) -> np.ndarray:
    """Convert uint8 [0, 255] or float32 [0, 1] BGR frame(s) (..., H, W, 3) to float32 YIQ."""
    if frames_bgr.dtype == np.uint8:
        rgb = frames_bgr[..., ::-1].astype(np.float32) / 255.0
    else:
        rgb = np.asarray(frames_bgr[..., ::-1], dtype=np.float32)
    return rgb_to_yiq(rgb)


def yiq_to_bgr(frames_yiq: np.ndarray) -> np.ndarray:
    """Convert float32 YIQ frame(s) (..., H, W, 3) to clipped uint8 BGR."""
    rgb = yiq_to_rgb(frames_yiq)
    rgb = np.clip(rgb, 0.0, 1.0)
    bgr = rgb[..., ::-1]
    return np.rint(bgr * 255.0).astype(np.uint8)


def probe_video(path: Path) -> dict:
    """Inspect video metadata and extract frame 0."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"Could not open video file: {path}")

    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        if not np.isfinite(fps) or fps <= 0.0:
            fps = 30.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        ok, first_frame = cap.read()
        if not ok or first_frame is None:
            raise ValueError(f"Video contains no readable frames: {path}")

        if width <= 0 or height <= 0:
            height, width = first_frame.shape[:2]

        if frame_count <= 0:
            count = 1
            while cap.read()[0]:
                count += 1
            frame_count = count

        return {
            "fps": fps,
            "width": width,
            "height": height,
            "frame_count": frame_count,
            "duration_seconds": round(frame_count / fps, 3),
            "first_frame_bgr": first_frame,
        }
    finally:
        cap.release()


def read_video_frames(
    path: Path, max_width: int | None = None
) -> tuple[np.ndarray, float, tuple[int, int]]:
    """Read all video frames into a (T, H, W, 3) uint8 BGR array."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"Could not open video file: {path}")

    frames: list[np.ndarray] = []
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        if not np.isfinite(fps) or fps <= 0.0:
            fps = 30.0

        orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        target_size: tuple[int, int] | None = None
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            if orig_w <= 0 or orig_h <= 0:
                orig_h, orig_w = frame.shape[:2]
            if target_size is None and max_width is not None and orig_w > max_width:
                scale = max_width / float(orig_w)
                new_w = max(2, int(round(orig_w * scale)) // 2 * 2)
                new_h = max(2, int(round(orig_h * scale)) // 2 * 2)
                target_size = (new_w, new_h)
            if target_size is not None:
                frame = cv2.resize(frame, target_size, interpolation=cv2.INTER_AREA)
            frames.append(frame)
    finally:
        cap.release()

    if not frames:
        raise ValueError(f"No frames decoded from video: {path}")

    return np.stack(frames, axis=0), fps, (orig_w, orig_h)


def write_video_h264(frames_bgr: np.ndarray, output_path: Path, fps: float) -> Path:
    """Encode a (T, H, W, 3) uint8 BGR volume to browser-compatible H.264 MP4 via ffmpeg."""
    if frames_bgr.ndim != 4 or frames_bgr.shape[-1] != 3:
        raise ValueError(f"Expected (T, H, W, 3) frames, got shape {frames_bgr.shape}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    _, h, w, _ = frames_bgr.shape

    cmd = [
        FFMPEG_BIN,
        "-y",
        "-v",
        "error",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{w}x{h}",
        "-r",
        f"{fps:.6f}",
        "-i",
        "pipe:0",
        "-vf",
        "pad=ceil(iw/2)*2:ceil(ih/2)*2",
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(output_path),
    ]

    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    assert proc.stdin is not None
    assert proc.stderr is not None

    try:
        for frame in frames_bgr:
            proc.stdin.write(np.ascontiguousarray(frame, dtype=np.uint8).tobytes())
        proc.stdin.close()
    except BrokenPipeError:
        pass

    stderr_bytes = proc.stderr.read()
    proc.stderr.close()
    return_code = proc.wait()

    if return_code != 0:
        err_msg = stderr_bytes.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"ffmpeg H.264 encoding failed (code {return_code}): {err_msg}")

    return output_path
