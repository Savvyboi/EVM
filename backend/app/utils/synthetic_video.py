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
    signal_type: Literal["color", "motion", "moving_arm"] = "color",
    shake_amp: float = 15.0,
    seed: int = 42,
) -> tuple[np.ndarray, dict]:
    """Generate a deterministic shaky video with an embedded micro-signal.

    Args:
        duration_sec: Video duration in seconds.
        fps: Frames per second.
        width: Output frame width in pixels.
        height: Output frame height in pixels.
        signal_type: "color" (1.5 Hz +-2.5 intensity), "motion" (2.0 Hz +-0.5 px radius),
            or "moving_arm" (independently moving textured forearm with 1.5 Hz pulse
            and 2.0 Hz edge micro-tremor over a jittery textured background).
        shake_amp: Maximum camera shake amplitude in pixels (low-frequency < 0.5 Hz).
        seed: RNG seed for deterministic background texture.

    Returns:
        Tuple of (frames_bgr_uint8, metadata_dict).
    """
    if signal_type not in ("color", "motion", "moving_arm"):
        raise ValueError(f"Unsupported signal_type: {signal_type}")

    rng = np.random.default_rng(seed)
    n_frames = max(2, int(round(duration_sec * fps)))
    times = np.arange(n_frames, dtype=np.float64) / fps

    if signal_type == "moving_arm":
        return _generate_moving_arm_frames(
            n_frames=n_frames,
            times=times,
            fps=fps,
            width=width,
            height=height,
            shake_amp=shake_amp,
            rng=rng,
        )

    margin = max(24, int(np.ceil(shake_amp)) + 16)
    canvas_w = width + 2 * margin
    canvas_h = height + 2 * margin

    bg_canvas = _build_textured_canvas(canvas_h, canvas_w, rng)

    cx = margin + width / 2.0
    cy = margin + height / 2.0
    base_radius = min(width, height) * 0.15  # 36 px at 320x240

    yy, xx = np.mgrid[0:canvas_h, 0:canvas_w].astype(np.float32)
    dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)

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


def _generate_moving_arm_frames(
    n_frames: int,
    times: np.ndarray,
    fps: float,
    width: int,
    height: int,
    shake_amp: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, dict]:
    """Generate a moving forearm/arm capsule over an independently jittering textured background."""
    bg_shake = min(float(shake_amp), 3.0) if shake_amp > 0.0 else 0.0
    margin = max(16, int(np.ceil(bg_shake)) + 12)
    canvas_w = width + 2 * margin
    canvas_h = height + 2 * margin
    bg_canvas = _build_textured_canvas(canvas_h, canvas_w, rng)

    if bg_shake > 0.0:
        bg_dx_raw = 0.65 * np.sin(2.0 * np.pi * 0.29 * times) + 0.35 * np.sin(
            2.0 * np.pi * 0.43 * times
        )
        bg_dy_raw = 0.60 * np.sin(2.0 * np.pi * 0.23 * times) + 0.40 * np.sin(
            2.0 * np.pi * 0.37 * times
        )
        bg_dx = bg_shake * bg_dx_raw / max(1e-6, float(np.max(np.abs(bg_dx_raw))))
        bg_dy = bg_shake * bg_dy_raw / max(1e-6, float(np.max(np.abs(bg_dy_raw))))
    else:
        bg_dx = np.zeros(n_frames, dtype=np.float64)
        bg_dy = np.zeros(n_frames, dtype=np.float64)

    scale_factor = min(width / 320.0, height / 240.0)
    arm_len = 96.0 * scale_factor
    arm_thick = 38.0 * scale_factor
    r0 = arm_thick * 0.5
    half_seg = max(4.0, (arm_len - arm_thick) * 0.5)

    # Low-frequency (< 0.45 Hz) independent arm rigid/similarity motion, zero at t = 0
    tx_raw = 0.70 * np.sin(2.0 * np.pi * 0.21 * times) + 0.30 * np.sin(
        2.0 * np.pi * 0.39 * times
    )
    ty_raw = 0.65 * np.sin(2.0 * np.pi * 0.17 * times) + 0.35 * np.sin(
        2.0 * np.pi * 0.33 * times
    )
    rot_raw = 0.75 * np.sin(2.0 * np.pi * 0.27 * times) + 0.25 * np.sin(
        2.0 * np.pi * 0.41 * times
    )
    scl_raw = np.sin(2.0 * np.pi * 0.31 * times)

    tx_arr = (30.0 * scale_factor) * tx_raw / max(1e-6, float(np.max(np.abs(tx_raw))))
    ty_arr = (16.0 * scale_factor) * ty_raw / max(1e-6, float(np.max(np.abs(ty_raw))))
    rot_arr = 0.26 * rot_raw / max(1e-6, float(np.max(np.abs(rot_raw))))
    scl_arr = 1.0 + 0.05 * scl_raw / max(1e-6, float(np.max(np.abs(scl_raw))))

    # Deterministic smooth skin texture anchors (knuckles, freckles, creases) in local arm coords
    spot_coords = []
    for su in np.linspace(-38.0, 38.0, 9):
        for sv in (-10.0, 0.0, 10.0):
            if -27.0 <= su <= -13.0:
                continue  # reserve for watchband
            jitter_u = float(rng.uniform(-2.5, 2.5))
            jitter_v = float(rng.uniform(-2.5, 2.5))
            amp = float(rng.choice([-28.0, 24.0]))
            spot_coords.append((su + jitter_u, sv + jitter_v, amp))

    cx0 = width * 0.5
    cy0 = height * 0.5
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)

    pulse_freq_hz = 1.5
    tremor_freq_hz = 2.0
    skin_base = np.array([132.0, 162.0, 212.0], dtype=np.float32)
    strap_color = np.array([48.0, 52.0, 62.0], dtype=np.float32)
    buckle_color = np.array([175.0, 182.0, 190.0], dtype=np.float32)

    frames = np.empty((n_frames, height, width, 3), dtype=np.uint8)
    for t in range(n_frames):
        time_s = float(times[t])

        # Sample jittery background canvas
        warp_bg = np.array(
            [
                [1.0, 0.0, -(margin + bg_dx[t])],
                [0.0, 1.0, -(margin + bg_dy[t])],
            ],
            dtype=np.float32,
        )
        bg_frame = cv2.warpAffine(
            bg_canvas,
            warp_bg,
            (width, height),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )

        # Map output frame coordinates into arm-local coordinates (u, v)
        cx_t = float(cx0 + tx_arr[t])
        cy_t = float(cy0 + ty_arr[t])
        theta_t = float(rot_arr[t])
        scale_t = float(scl_arr[t])
        cos_a = np.float32(np.cos(theta_t))
        sin_a = np.float32(np.sin(theta_t))
        inv_s = np.float32(1.0 / (scale_t * max(1e-4, scale_factor)))

        dx = xx - np.float32(cx_t)
        dy = yy - np.float32(cy_t)
        u = (dx * cos_a + dy * sin_a) * inv_s
        v = (-dx * sin_a + dy * cos_a) * inv_s

        # Capsule distance in scaled pixels (convert back to frame pixel scale for AA)
        u_scaled = u * np.float32(scale_factor)
        v_scaled = v * np.float32(scale_factor)
        half_seg_px = np.float32(half_seg)
        r_t = np.float32(r0 + 0.4 * scale_factor * np.sin(2.0 * np.pi * tremor_freq_hz * time_s))

        u_clamped = np.clip(u_scaled, -half_seg_px, half_seg_px)
        dist = np.sqrt((u_scaled - u_clamped) ** 2 + v_scaled ** 2)
        alpha_t = np.clip((r_t - dist) * np.float32(scale_t) + 0.5, 0.0, 1.0)[..., None]

        # Rich smooth skin shading + features inside arm-local coords (u, v)
        cyl_shade = 1.0 - 0.14 * np.clip((v / 19.0) ** 2, 0.0, 1.0)
        tex = (
            9.0 * np.sin(u * 0.42) * np.cos(v * 0.52)
            + 6.0 * np.cos((u - v) * 0.58)
            + 5.0 * np.sin((u + 1.3 * v) * 0.72)
        )
        for su, sv, amp in spot_coords:
            tex = tex + np.float32(amp) * np.exp(
                -(((u - np.float32(su)) ** 2 + (v - np.float32(sv)) ** 2) / 3.2)
            )
        # Subtle wrist crease & knuckle ridges
        tex = tex - 18.0 * np.exp(-((u + 8.0) ** 2) / 2.0) * np.exp(-(v ** 2) / 140.0)
        tex = tex + 16.0 * np.exp(-((u - 28.0) ** 2) / 2.2) * np.cos(v * 0.65)

        pulse = np.float32(np.sin(2.0 * np.pi * pulse_freq_hz * time_s))
        pulse_bgr = np.array([0.6, 1.4, 3.0], dtype=np.float32) * pulse

        arm_bgr = skin_base[None, None, :] * cyl_shade[..., None] + tex[..., None] + pulse_bgr[None, None, :]

        # Smooth watchband strap around u in [-27, -14] with central buckle highlight
        band_w = (
            0.5 * (1.0 + np.tanh((u + 27.0) * 1.4))
            * 0.5 * (1.0 + np.tanh((-14.0 - u) * 1.4))
        )[..., None]
        buckle_w = (
            0.5 * (1.0 + np.tanh((u + 23.0) * 1.4))
            * 0.5 * (1.0 + np.tanh((-18.0 - u) * 1.4))
            * 0.5 * (1.0 + np.tanh((v + 5.5) * 1.4))
            * 0.5 * (1.0 + np.tanh((5.5 - v) * 1.4))
        )[..., None]
        band_bgr = strap_color[None, None, :] * (1.0 - buckle_w) + buckle_color[None, None, :] * buckle_w
        arm_bgr = arm_bgr * (1.0 - band_w) + band_bgr * band_w

        frame_f = bg_frame * (1.0 - alpha_t) + np.clip(arm_bgr, 10.0, 245.0) * alpha_t
        frames[t] = np.clip(np.rint(frame_f), 0, 255).astype(np.uint8)

    pad = max(4, int(round(6.0 * scale_factor)))
    roi_x = int(round(cx0 - arm_len * 0.5 - pad))
    roi_y = int(round(cy0 - arm_thick * 0.5 - pad))
    roi_w = int(round(arm_len + 2 * pad))
    roi_h = int(round(arm_thick + 2 * pad))
    arm_roi_frame0 = [roi_x, roi_y, roi_w, roi_h]

    metadata = {
        "fps": float(fps),
        "width": int(width),
        "height": int(height),
        "frame_count": int(n_frames),
        "duration_seconds": round(n_frames / fps, 3),
        "signal_type": "moving_arm",
        "signal_freq_hz": float(pulse_freq_hz),
        "tremor_freq_hz": float(tremor_freq_hz),
        "shake_amp": float(bg_shake),
        "shake_x": bg_dx.tolist(),
        "shake_y": bg_dy.tolist(),
        "arm_roi_frame0": arm_roi_frame0,
        "arm_tx": tx_arr.tolist(),
        "arm_ty": ty_arr.tolist(),
        "arm_rot_rad": rot_arr.tolist(),
        "arm_scale": scl_arr.tolist(),
    }
    return frames, metadata


def save_synthetic_video(output_path: Path | str, **kwargs) -> dict:
    """Generate a synthetic shaky video and write it as an H.264 MP4 file."""
    path = Path(output_path)
    frames, metadata = generate_synthetic_frames(**kwargs)
    write_video_h264(frames, path, fps=metadata["fps"])
    metadata["path"] = str(path)
    return metadata
