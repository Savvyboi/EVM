"""Deterministic synthetic test video generator with micro-signal + camera shake."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import cv2
import numpy as np

from app.core.video_io import write_video_h264


def _build_textured_canvas(
    canvas_h: int, canvas_w: int, rng: np.random.Generator
) -> np.ndarray:
    """Create a rich, high-contrast textured background suitable for LK corner tracking."""
    yy, xx = np.mgrid[0:canvas_h, 0:canvas_w].astype(np.float32)

    # Multi-scale sinusoidal patterns + checkerboard grid + smoothed random texture
    wave1 = 22.0 * np.sin(xx * 0.14) * np.cos(yy * 0.14)
    wave2 = 16.0 * np.sin((xx + yy) * 0.09)
    noise = rng.normal(0.0, 24.0, size=(canvas_h, canvas_w)).astype(np.float32)
    noise = cv2.GaussianBlur(noise, (5, 5), 1.0)

    base = 95.0 + wave1 + wave2 + noise
    canvas = np.stack(
        [
            np.clip(base - 12.0, 20.0, 235.0),
            np.clip(base + 4.0, 20.0, 235.0),
            np.clip(base + 14.0, 20.0, 235.0),
        ],
        axis=-1,
    ).astype(np.float32)

    # Add crisp corner markers on a spaced grid so every region has strong Shi-Tomasi corners
    for gy in range(18, canvas_h - 10, 28):
        for gx in range(18, canvas_w - 10, 28):
            cv2.rectangle(canvas, (gx - 2, gy - 2), (gx + 2, gy + 2), (40.0, 48.0, 58.0), -1)
            cv2.circle(canvas, (gx + 7, gy + 7), 2, (205.0, 210.0, 200.0), -1)

    # Slight optical anti-aliasing PSF so edges behave like real sampled camera pixels
    canvas = cv2.GaussianBlur(canvas, (3, 3), 0.7)
    return canvas


def generate_synthetic_frames(
    duration_sec: float = 5.0,
    fps: float = 30.0,
    width: int = 320,
    height: int = 240,
    signal_type: Literal["color", "motion"] = "color",
    shake_amp: float = 15.0,
    seed: int = 42,
) -> tuple[np.ndarray, dict]:
    """Generate a deterministic shaky video with an embedded micro-signal.

    Args:
        duration_sec: Video duration in seconds.
        fps: Frames per second.
        width: Output frame width in pixels.
        height: Output frame height in pixels.
        signal_type: "color" (1.5 Hz +-2.5 intensity) or "motion" (2.0 Hz +-0.5 px radius).
        shake_amp: Maximum camera shake amplitude in pixels (low-frequency < 0.5 Hz).
        seed: RNG seed for deterministic background texture.

    Returns:
        Tuple of (frames_bgr_uint8, metadata_dict).
    """
    if signal_type not in ("color", "motion"):
        raise ValueError(f"Unsupported signal_type: {signal_type}")

    rng = np.random.default_rng(seed)
    n_frames = max(2, int(round(duration_sec * fps)))
    margin = max(24, int(np.ceil(shake_amp)) + 16)
    canvas_w = width + 2 * margin
    canvas_h = height + 2 * margin

    bg_canvas = _build_textured_canvas(canvas_h, canvas_w, rng)

    cx = margin + width / 2.0
    cy = margin + height / 2.0
    base_radius = min(width, height) * 0.15  # 36 px at 320x240

    yy, xx = np.mgrid[0:canvas_h, 0:canvas_w].astype(np.float32)
    dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)

    times = np.arange(n_frames, dtype=np.float64) / fps

    # Smooth low-frequency handheld camera shake (< 0.5 Hz) starting at (0, 0) on frame 0
    if shake_amp > 0.0:
        dx_raw = 0.65 * np.sin(2.0 * np.pi * 0.23 * times) + 0.35 * np.sin(
            2.0 * np.pi * 0.41 * times
        )
        dy_raw = 0.60 * np.sin(2.0 * np.pi * 0.19 * times) + 0.40 * np.sin(
            2.0 * np.pi * 0.37 * times
        )
        dx_arr = shake_amp * dx_raw / max(1e-6, float(np.max(np.abs(dx_raw))))
        dy_arr = shake_amp * dy_raw / max(1e-6, float(np.max(np.abs(dy_raw))))
    else:
        dx_arr = np.zeros(n_frames, dtype=np.float64)
        dy_arr = np.zeros(n_frames, dtype=np.float64)

    signal_freq_hz = 1.5 if signal_type == "color" else 2.0
    base_circle_bgr = np.array([110.0, 118.0, 150.0], dtype=np.float32)

    # Precompute static circle mask for color mode
    static_alpha = np.clip(base_radius - dist + 0.5, 0.0, 1.0)[..., None]

    frames = np.empty((n_frames, height, width, 3), dtype=np.uint8)
    for t in range(n_frames):
        time_s = float(times[t])
        if signal_type == "color":
            # Subtle +-2.5 intensity oscillation at 1.5 Hz in the red channel
            delta_r = 2.5 * np.sin(2.0 * np.pi * signal_freq_hz * time_s)
            circle_color = base_circle_bgr.copy()
            circle_color[2] += np.float32(delta_r)
            canvas_frame = bg_canvas * (1.0 - static_alpha) + circle_color * static_alpha
        else:
            # Subtle +-0.5 px radial oscillation at 2.0 Hz with analytic anti-aliasing
            radius_t = base_radius + 0.5 * np.sin(2.0 * np.pi * signal_freq_hz * time_s)
            alpha_t = np.clip(radius_t - dist + 0.5, 0.0, 1.0)[..., None]
            canvas_frame = bg_canvas * (1.0 - alpha_t) + base_circle_bgr * alpha_t

        warp_m = np.array(
            [
                [1.0, 0.0, -(margin + dx_arr[t])],
                [0.0, 1.0, -(margin + dy_arr[t])],
            ],
            dtype=np.float32,
        )
        cropped = cv2.warpAffine(
            canvas_frame,
            warp_m,
            (width, height),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        frames[t] = np.clip(np.rint(cropped), 0, 255).astype(np.uint8)

    metadata = {
        "fps": float(fps),
        "width": int(width),
        "height": int(height),
        "frame_count": int(n_frames),
        "duration_seconds": round(n_frames / fps, 3),
        "signal_type": signal_type,
        "signal_freq_hz": signal_freq_hz,
        "shake_amp": float(shake_amp),
        "shake_x": dx_arr.tolist(),
        "shake_y": dy_arr.tolist(),
        "circle_center": (width / 2.0, height / 2.0),
        "circle_radius": float(base_radius),
    }
    return frames, metadata


def save_synthetic_video(output_path: Path | str, **kwargs) -> dict:
    """Generate a synthetic shaky video and write it as an H.264 MP4 file."""
    path = Path(output_path)
    frames, metadata = generate_synthetic_frames(**kwargs)
    write_video_h264(frames, path, fps=metadata["fps"])
    metadata["path"] = str(path)
    return metadata
