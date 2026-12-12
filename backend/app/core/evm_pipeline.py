"""End-to-end Stabilized & Tracked Eulerian Video Magnification pipeline."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable, Literal

import cv2
import numpy as np

from app.core.pyramids import (
    build_gaussian_pyramid,
    build_laplacian_pyramid,
    clamp_pyramid_levels,
    collapse_laplacian_pyramid,
    upsample_level_to_shape,
)
from app.core.stabilizer import (
    compute_motion_mse,
    compute_object_transforms,
    compute_transforms,
    correct_rolling_shutter_strips,
    refine_non_rigid_roi,
    smooth_transforms_band_split,
    unwarp_frames,
    unwarp_non_rigid_delta,
    warp_frames,
)
from app.core.temporal_filter import (
    acceleration_temporal_filter,
    apply_temporal_filter,
)
from app.core.video_io import bgr_to_yiq, rgb_to_yiq, yiq_to_bgr, yiq_to_rgb


@dataclass
class EVMConfig:
    """Configuration parameters for Stabilized/Tracked EVM."""

    mode: Literal["color", "motion"] = "motion"
    alpha: float = 20.0
    f_low: float = 0.8
    f_high: float = 2.0
    pyramid_levels: int = 4
    lambda_c: float = 16.0
    chrom_attenuation: float = 0.1
    filter_type: Literal["butterworth", "ideal"] = "butterworth"
    stabilize: bool = True
    tracking_mode: Literal["global", "object_track", "roi_crop"] = "global"
    non_rigid_refinement: bool = True
    output_stabilized: bool = True
    roi: tuple[int, int, int, int] | None = None
    motion_algorithm: Literal["riesz", "acceleration", "linear"] = "riesz"
    motion_axis_deg: float | None = None
    deblock_denoise: bool = True
    reject_outlier_frames: bool = True
    rolling_shutter_correction: bool = False
    rppg_method: Literal["pos", "chrom", "yiq"] = "pos"
    skin_mask_only: bool = True
    capture_fps_override: float | None = None
    probe_points: list[dict] | None = None
    calibration: dict | None = None
    band_split_stabilization: bool = True
    compensate_exposure: bool = True
    reference_frame: int = 0


ProgressCallback = Callable[[str, float, str], None]


def scale_and_clamp_roi(
    roi: tuple[int, int, int, int] | list[int] | None,
    orig_size: tuple[int, int],
    proc_size: tuple[int, int],
) -> tuple[int, int, int, int] | None:
    """Scale an ROI from original video coordinates to processed frame coordinates."""
    if roi is None:
        return None
    orig_w, orig_h = orig_size
    proc_w, proc_h = proc_size
    sx = proc_w / float(max(1, orig_w))
    sy = proc_h / float(max(1, orig_h))

    x = int(round(roi[0] * sx))
    y = int(round(roi[1] * sy))
    w = int(round(roi[2] * sx))
    h = int(round(roi[3] * sy))

    x = max(0, min(proc_w - 8, x))
    y = max(0, min(proc_h - 8, y))
    w = max(8, min(proc_w - x, w))
    h = max(8, min(proc_h - y, h))
    return (x, y, w, h)


def _feather_mask(height: int, width: int, feather_px: int = 8) -> np.ndarray:
    """Create a smooth [0, 1] feather mask to eliminate ROI border seams."""
    f = min(feather_px, max(1, min(height, width) // 4))
    wx = np.ones(width, dtype=np.float32)
    wy = np.ones(height, dtype=np.float32)
    ramp = np.linspace(0.0, 1.0, f, endpoint=False, dtype=np.float32)
    wx[:f] = ramp
    wx[-f:] = ramp[::-1]
    wy[:f] = ramp
    wy[-f:] = ramp[::-1]
    return (wy[:, None] * wx[None, :])[..., None]


def _elliptical_foreground_mask(
    roi_frame0_bgr: np.ndarray, feather_px: int = 6
) -> np.ndarray:
    """Build a smooth elliptical + foreground-affinity feather mask for object tracking."""
    rh, rw = roi_frame0_bgr.shape[:2]
    rect_feather = _feather_mask(rh, rw, feather_px=feather_px)[..., 0]

    yy, xx = np.mgrid[0:rh, 0:rw].astype(np.float32)
    cx = (rw - 1) * 0.5
    cy = (rh - 1) * 0.5
    rx_rad = max(1.0, rw * 0.5)
    ry_rad = max(1.0, rh * 0.5)
    r_norm = np.sqrt(((xx - cx) / rx_rad) ** 2 + ((yy - cy) / ry_rad) ** 2)
    ellipse_w = np.clip((1.0 - r_norm) / 0.14, 0.0, 1.0)

    border_ring = r_norm > 0.96
    if np.count_nonzero(border_ring) >= 8 and np.any(r_norm <= 0.60):
        roi_f = (
            roi_frame0_bgr.astype(np.float32)
            if roi_frame0_bgr.dtype == np.uint8
            else roi_frame0_bgr.astype(np.float32) * 255.0
        )
        bg_pts = roi_f[border_ring]
        if len(bg_pts) > 160:
            step = max(1, len(bg_pts) // 160)
            bg_pts = bg_pts[::step][:160]
        flat_roi = roi_f.reshape(-1, 3)
        diff = flat_roi[:, None, :] - bg_pts[None, :, :]
        min_dist = np.sqrt(np.min(np.sum(diff * diff, axis=-1), axis=1)).reshape(rh, rw)

        center_p75 = float(np.percentile(min_dist[r_norm <= 0.60], 75))
        if center_p75 >= 12.0:
            low = min(8.0, center_p75 * 0.15)
            high = max(low + 6.0, center_p75 * 0.35)
            fg_aff = np.clip((min_dist - low) / (high - low), 0.0, 1.0)
            fg_aff = np.maximum(fg_aff, (r_norm <= 0.45).astype(np.float32))
            fg_aff = cv2.GaussianBlur(fg_aff.astype(np.float32), (5, 5), 1.5)
        else:
            fg_aff = np.ones((rh, rw), dtype=np.float32)
    else:
        fg_aff = np.ones((rh, rw), dtype=np.float32)

    mask = np.clip(rect_feather * ellipse_w * fg_aff, 0.0, 1.0)
    return mask[..., None].astype(np.float32)


def _compute_color_delta_yiq(
    frames_yiq: np.ndarray,
    fps: float,
    cfg: EVMConfig,
) -> np.ndarray:
    """Compute amplified YIQ color magnification delta via Gaussian pyramid."""
    n_frames, h, w, _ = frames_yiq.shape
    levels = clamp_pyramid_levels(h, w, cfg.pyramid_levels)

    first_pyr = build_gaussian_pyramid(frames_yiq[0], levels)
    level_shapes = [(lvl.shape[0], lvl.shape[1]) for lvl in first_pyr]
    hc, wc = level_shapes[-1]

    coarsest = np.empty((n_frames, hc, wc, 3), dtype=np.float32)
    coarsest[0] = first_pyr[-1]
    for t in range(1, n_frames):
        coarsest[t] = build_gaussian_pyramid(frames_yiq[t], levels)[-1]

    filtered = apply_temporal_filter(
        coarsest,
        fps=fps,
        f_low=cfg.f_low,
        f_high=cfg.f_high,
        filter_type=cfg.filter_type,
        axis=0,
    )
    filtered[..., 0] *= float(cfg.alpha)
    filtered[..., 1:] *= float(cfg.alpha) * float(cfg.chrom_attenuation)

    delta_yiq = np.empty((n_frames, h, w, 3), dtype=np.float32)
    for t in range(n_frames):
        delta_yiq[t] = upsample_level_to_shape(filtered[t], level_shapes)
    return delta_yiq


def _compute_motion_delta_yiq(
    frames_yiq: np.ndarray,
    fps: float,
    cfg: EVMConfig,
) -> np.ndarray:
    """Compute amplified YIQ motion magnification delta via linear Laplacian pyramid."""
    n_frames, h, w, _ = frames_yiq.shape
    levels = clamp_pyramid_levels(h, w, cfg.pyramid_levels)

    first_pyr = build_laplacian_pyramid(frames_yiq[0], levels)
    eff_levels = len(first_pyr)
    pyr_volumes = [
        np.empty((n_frames, lvl.shape[0], lvl.shape[1], 3), dtype=np.float32)
        for lvl in first_pyr
    ]
    for l_idx, lvl in enumerate(first_pyr):
        pyr_volumes[l_idx][0] = lvl

    for t in range(1, n_frames):
        pyr_t = build_laplacian_pyramid(frames_yiq[t], eff_levels)
        for l_idx in range(eff_levels):
            pyr_volumes[l_idx][t] = pyr_t[l_idx]

    # Wu et al. spatial-wavelength attenuation to avoid high-frequency ringing
    delta_param = float(cfg.lambda_c) / (8.0 * (1.0 + max(0.0, float(cfg.alpha))))
    lambda_max = float(np.hypot(h, w)) / 3.0

    for l_idx in range(eff_levels - 1):
        step_from_coarsest = (eff_levels - 2) - l_idx
        lambda_l = lambda_max / (2.0**step_from_coarsest)
        alpha_eff = float(
            np.clip(lambda_l / (8.0 * max(1e-6, delta_param)) - 1.0, 0.0, cfg.alpha)
        )
        if alpha_eff <= 1e-6:
            pyr_volumes[l_idx].fill(0.0)
        else:
            filtered = apply_temporal_filter(
                pyr_volumes[l_idx],
                fps=fps,
                f_low=cfg.f_low,
                f_high=cfg.f_high,
                filter_type=cfg.filter_type,
                axis=0,
            )
            filtered[..., 0] *= alpha_eff
            filtered[..., 1:] *= alpha_eff * float(cfg.chrom_attenuation)
            pyr_volumes[l_idx] = filtered

    # Zero out coarsest DC residual so global brightness/color is preserved
    pyr_volumes[-1].fill(0.0)

    delta_yiq = np.empty((n_frames, h, w, 3), dtype=np.float32)
    for t in range(n_frames):
        frame_pyr = [pyr_volumes[l_idx][t] for l_idx in range(eff_levels)]
        delta_yiq[t] = collapse_laplacian_pyramid(frame_pyr)
    return delta_yiq


def _compute_riesz_motion_delta_yiq(
    frames_yiq: np.ndarray,
    fps: float,
    cfg: EVMConfig,
) -> np.ndarray:
    """Compute amplified YIQ motion magnification delta via Riesz phase-based pyramid (Wadhwa et al., 2014)."""
    n_frames, h, w, _ = frames_yiq.shape
    levels = clamp_pyramid_levels(h, w, cfg.pyramid_levels)

    y_vol = frames_yiq[..., 0]
    first_pyr = build_laplacian_pyramid(y_vol[0], levels)
    eff_levels = len(first_pyr)
    pyr_y = [
        np.empty((n_frames, lvl.shape[0], lvl.shape[1]), dtype=np.float32)
        for lvl in first_pyr
    ]
    for l_idx, lvl in enumerate(first_pyr):
        pyr_y[l_idx][0] = lvl
    for t in range(1, n_frames):
        pyr_t = build_laplacian_pyramid(y_vol[t], eff_levels)
        for l_idx in range(eff_levels):
            pyr_y[l_idx][t] = pyr_t[l_idx]

    delta_param = float(cfg.lambda_c) / (8.0 * (1.0 + max(0.0, float(cfg.alpha))))
    lambda_max = float(np.hypot(h, w)) / 3.0

    kx = np.array([[-0.5, 0.0, 0.5]], dtype=np.float32)
    ky = np.array([[-0.5], [0.0], [0.5]], dtype=np.float32)
    eps_amp = np.float32(1e-8)
    eps_small = np.float32(1e-6)
    max_phase = np.float32(2.5)

    for l_idx in range(eff_levels - 1):
        step_from_coarsest = (eff_levels - 2) - l_idx
        lambda_l = lambda_max / (2.0**step_from_coarsest)
        alpha_eff = float(
            np.clip(lambda_l / (8.0 * max(1e-6, delta_param)) - 1.0, 0.0, cfg.alpha)
        )
        if alpha_eff <= 1e-6:
            pyr_y[l_idx].fill(0.0)
            continue

        lvl_vol = pyr_y[l_idx]
        _, hl, wl = lvl_vol.shape
        A_vol = np.empty((n_frames, hl, wl), dtype=np.float32)
        psi1_vol = np.zeros((n_frames, hl, wl), dtype=np.float32)
        psi2_vol = np.zeros((n_frames, hl, wl), dtype=np.float32)

        I0 = lvl_vol[0]
        R1_0 = cv2.filter2D(I0, cv2.CV_32F, kx, borderType=cv2.BORDER_REPLICATE)
        R2_0 = cv2.filter2D(I0, cv2.CV_32F, ky, borderType=cv2.BORDER_REPLICATE)
        A0 = np.sqrt(I0 * I0 + R1_0 * R1_0 + R2_0 * R2_0 + eps_amp)
        A_vol[0] = A0
        u0_prev = I0 / A0
        u1_prev = R1_0 / A0
        u2_prev = R2_0 / A0

        for t in range(1, n_frames):
            It = lvl_vol[t]
            R1 = cv2.filter2D(It, cv2.CV_32F, kx, borderType=cv2.BORDER_REPLICATE)
            R2 = cv2.filter2D(It, cv2.CV_32F, ky, borderType=cv2.BORDER_REPLICATE)
            At = np.sqrt(It * It + R1 * R1 + R2 * R2 + eps_amp)
            A_vol[t] = At
            u0 = It / At
            u1 = R1 / At
            u2 = R2 / At

            dot = np.clip(u0_prev * u0 + u1_prev * u1 + u2_prev * u2, -1.0, 1.0)
            phi = np.arccos(dot)
            c1 = u0_prev * u1 - u1_prev * u0
            c2 = u0_prev * u2 - u2_prev * u0
            c_norm = np.hypot(c1, c2)
            valid = c_norm > 1e-7
            safe_norm = np.where(valid, c_norm, 1.0)
            step1 = np.where(valid, (c1 / safe_norm) * phi, 0.0)
            step2 = np.where(valid, (c2 / safe_norm) * phi, 0.0)
            psi1_vol[t] = psi1_vol[t - 1] + step1
            psi2_vol[t] = psi2_vol[t - 1] + step2
            u0_prev, u1_prev, u2_prev = u0, u1, u2

        d_psi1 = apply_temporal_filter(
            psi1_vol,
            fps=fps,
            f_low=cfg.f_low,
            f_high=cfg.f_high,
            filter_type=cfg.filter_type,
            axis=0,
        )
        d_psi2 = apply_temporal_filter(
            psi2_vol,
            fps=fps,
            f_low=cfg.f_low,
            f_high=cfg.f_high,
            filter_type=cfg.filter_type,
            axis=0,
        )
        del psi1_vol, psi2_vol

        alpha_f = np.float32(alpha_eff)
        use_noise_gate = bool(cfg.deblock_denoise)
        noise_floor_sq = np.float32(
            max(0.003, min(0.015, float(np.median(A_vol)) * 0.15)) ** 2
        )
        axis_rad = (
            np.deg2rad(float(cfg.motion_axis_deg))
            if cfg.motion_axis_deg is not None
            else None
        )
        cos_ax = np.float32(np.cos(axis_rad)) if axis_rad is not None else np.float32(1.0)
        sin_ax = np.float32(np.sin(axis_rad)) if axis_rad is not None else np.float32(0.0)

        for t in range(n_frames):
            It = lvl_vol[t]
            R1 = cv2.filter2D(It, cv2.CV_32F, kx, borderType=cv2.BORDER_REPLICATE)
            R2 = cv2.filter2D(It, cv2.CV_32F, ky, borderType=cv2.BORDER_REPLICATE)
            At = A_vol[t]
            den = cv2.GaussianBlur(At, (0, 0), sigmaX=1.5, sigmaY=1.5) + eps_small
            d1 = (cv2.GaussianBlur(d_psi1[t] * At, (0, 0), sigmaX=1.5, sigmaY=1.5) / den) * alpha_f
            d2 = (cv2.GaussianBlur(d_psi2[t] * At, (0, 0), sigmaX=1.5, sigmaY=1.5) / den) * alpha_f

            if use_noise_gate:
                at_sq = At * At
                gate = at_sq / (at_sq + noise_floor_sq + eps_amp)
                d1 = d1 * gate
                d2 = d2 * gate

            if axis_rad is not None:
                proj = d1 * cos_ax + d2 * sin_ax
                d1 = proj * cos_ax
                d2 = proj * sin_ax

            mag = np.hypot(d1, d2)
            over = mag > max_phase
            if np.any(over):
                scale = np.where(over, max_phase / np.maximum(mag, eps_small), 1.0)
                d1 = d1 * scale
                d2 = d2 * scale
                mag = np.minimum(mag, max_phase)
            I_mag = It * np.cos(mag) - ((R1 * d1 + R2 * d2) / (mag + eps_small)) * np.sin(mag)
            lvl_vol[t] = I_mag - It

        del A_vol, d_psi1, d_psi2

    pyr_y[-1].fill(0.0)

    delta_yiq = np.zeros((n_frames, h, w, 3), dtype=np.float32)
    for t in range(n_frames):
        delta_yiq[t, ..., 0] = collapse_laplacian_pyramid(
            [pyr_y[l_idx][t] for l_idx in range(eff_levels)]
        )
    del pyr_y

    if float(cfg.chrom_attenuation) > 1e-4:
        iq_vol = frames_yiq[..., 1:]
        first_iq = build_laplacian_pyramid(iq_vol[0], eff_levels)
        pyr_iq = [
            np.empty((n_frames, lvl.shape[0], lvl.shape[1], 2), dtype=np.float32)
            for lvl in first_iq
        ]
        for l_idx, lvl in enumerate(first_iq):
            pyr_iq[l_idx][0] = lvl
        for t in range(1, n_frames):
            pyr_t = build_laplacian_pyramid(iq_vol[t], eff_levels)
            for l_idx in range(eff_levels):
                pyr_iq[l_idx][t] = pyr_t[l_idx]

        for l_idx in range(eff_levels - 1):
            step_from_coarsest = (eff_levels - 2) - l_idx
            lambda_l = lambda_max / (2.0**step_from_coarsest)
            alpha_eff = float(
                np.clip(lambda_l / (8.0 * max(1e-6, delta_param)) - 1.0, 0.0, cfg.alpha)
            )
            if alpha_eff <= 1e-6:
                pyr_iq[l_idx].fill(0.0)
            else:
                filtered_iq = apply_temporal_filter(
                    pyr_iq[l_idx],
                    fps=fps,
                    f_low=cfg.f_low,
                    f_high=cfg.f_high,
                    filter_type=cfg.filter_type,
                    axis=0,
                )
                filtered_iq *= np.float32(alpha_eff * float(cfg.chrom_attenuation))
                pyr_iq[l_idx] = filtered_iq
        pyr_iq[-1].fill(0.0)
        for t in range(n_frames):
            delta_yiq[t, ..., 1:] = collapse_laplacian_pyramid(
                [pyr_iq[l_idx][t] for l_idx in range(eff_levels)]
            )

    return delta_yiq


def _compute_acceleration_delta_yiq(
    frames_yiq: np.ndarray,
    fps: float,
    cfg: EVMConfig,
) -> np.ndarray:
    """Compute Video Acceleration Magnification (2nd-order temporal derivative) delta in YIQ space."""
    n_frames, h, w, _ = frames_yiq.shape
    levels = clamp_pyramid_levels(h, w, cfg.pyramid_levels)

    first_pyr = build_laplacian_pyramid(frames_yiq[0], levels)
    eff_levels = len(first_pyr)
    pyr_volumes = [
        np.empty((n_frames, lvl.shape[0], lvl.shape[1], 3), dtype=np.float32)
        for lvl in first_pyr
    ]
    for l_idx, lvl in enumerate(first_pyr):
        pyr_volumes[l_idx][0] = lvl
    for t in range(1, n_frames):
        pyr_t = build_laplacian_pyramid(frames_yiq[t], eff_levels)
        for l_idx in range(eff_levels):
            pyr_volumes[l_idx][t] = pyr_t[l_idx]

    delta_param = float(cfg.lambda_c) / (8.0 * (1.0 + max(0.0, float(cfg.alpha))))
    lambda_max = float(np.hypot(h, w)) / 3.0

    for l_idx in range(eff_levels - 1):
        step_from_coarsest = (eff_levels - 2) - l_idx
        lambda_l = lambda_max / (2.0**step_from_coarsest)
        alpha_eff = float(
            np.clip(lambda_l / (8.0 * max(1e-6, delta_param)) - 1.0, 0.0, cfg.alpha)
        )
        if alpha_eff <= 1e-6:
            pyr_volumes[l_idx].fill(0.0)
        else:
            filtered = acceleration_temporal_filter(
                pyr_volumes[l_idx],
                fps=fps,
                f_low=cfg.f_low,
                f_high=cfg.f_high,
                axis=0,
            )
            filtered[..., 0] *= alpha_eff
            filtered[..., 1:] *= alpha_eff * float(cfg.chrom_attenuation)
            np.clip(filtered, -0.45, 0.45, out=filtered)
            pyr_volumes[l_idx] = filtered

    pyr_volumes[-1].fill(0.0)

    delta_yiq = np.empty((n_frames, h, w, 3), dtype=np.float32)
    for t in range(n_frames):
        frame_pyr = [pyr_volumes[l_idx][t] for l_idx in range(eff_levels)]
        delta_yiq[t] = collapse_laplacian_pyramid(frame_pyr)
    return delta_yiq


def _compute_delta_yiq(
    frames_yiq: np.ndarray,
    fps: float,
    cfg: EVMConfig,
) -> np.ndarray:
    """Dispatch to color, Riesz phase-based motion, acceleration, or linear motion magnification."""
    if cfg.mode == "color":
        return _compute_color_delta_yiq(frames_yiq, fps=fps, cfg=cfg)
    if cfg.motion_algorithm == "acceleration":
        return _compute_acceleration_delta_yiq(frames_yiq, fps=fps, cfg=cfg)
    if cfg.motion_algorithm == "linear":
        return _compute_motion_delta_yiq(frames_yiq, fps=fps, cfg=cfg)
    return _compute_riesz_motion_delta_yiq(frames_yiq, fps=fps, cfg=cfg)


def _deblock_frames_f32(frames_f32: np.ndarray) -> np.ndarray:
    """Apply mild edge-preserving bilateral filter to suppress H.264/HEVC block flicker."""
    out = np.empty_like(frames_f32)
    for t in range(len(frames_f32)):
        out[t] = cv2.bilateralFilter(frames_f32[t], d=5, sigmaColor=0.04, sigmaSpace=1.5)
    return out


def _analyze_and_clean_frames(
    eval_f32: np.ndarray,
    full_f32: np.ndarray,
    fps: float,
    ref_idx: int,
    mse_before: float | None,
    mse_after: float | None,
    reduction_pct: float | None,
    cfg: EVMConfig,
) -> tuple[np.ndarray, np.ndarray, int, list[int], list[dict]]:
    """Detect blurry/occluded/flicker frames, interpolate isolated glitches, and compute diagnostics."""
    n_frames = len(eval_f32)
    envelope = np.ones(n_frames, dtype=np.float32)
    warnings: list[dict] = []

    if n_frames < 3:
        return full_f32.copy(), envelope, 100, [], warnings

    luma_means = np.empty(n_frames, dtype=np.float64)
    sharpness = np.empty(n_frames, dtype=np.float64)
    residuals = np.zeros(n_frames, dtype=np.float64)

    prev_gray: np.ndarray | None = None
    for t in range(n_frames):
        fr = eval_f32[t]
        gray = 0.114 * fr[..., 0] + 0.587 * fr[..., 1] + 0.299 * fr[..., 2]
        luma_means[t] = float(np.mean(gray))
        lap = cv2.Laplacian(gray.astype(np.float32), cv2.CV_32F, ksize=3)
        sharpness[t] = float(np.var(lap))
        if prev_gray is not None:
            residuals[t] = float(np.mean(np.abs(gray - prev_gray)))
        prev_gray = gray

    if n_frames > 1:
        residuals[0] = residuals[1]

    med_sharp = float(np.median(sharpness))
    med_res = float(np.median(residuals))
    mad_res = float(np.median(np.abs(residuals - med_res)))
    med_luma = float(np.median(luma_means))
    mad_luma = float(np.median(np.abs(luma_means - med_luma)))

    res_thresh = med_res + max(0.06, 5.0 * mad_res)
    luma_thresh = max(0.10, 5.0 * mad_luma)
    sharp_thresh = med_sharp * 0.40 if med_sharp > 1e-6 else -1.0

    flagged = np.zeros(n_frames, dtype=bool)
    blur_count = 0
    glitch_count = 0
    luma_jump_count = 0

    for t in range(n_frames):
        if t == ref_idx:
            continue
        is_blur = sharp_thresh > 0.0 and sharpness[t] < sharp_thresh
        is_spike = residuals[t] > res_thresh
        is_luma_jump = abs(luma_means[t] - med_luma) > luma_thresh
        if is_blur or is_spike or is_luma_jump:
            flagged[t] = True
            if is_blur:
                blur_count += 1
            if is_spike:
                glitch_count += 1
            if is_luma_jump:
                luma_jump_count += 1

    # Guard: never flag more than 35% of frames (keeps overall signal intact on uniform scenes)
    max_allowed = max(1, int(0.35 * n_frames))
    if int(np.sum(flagged)) > max_allowed:
        scores = np.maximum(
            (residuals - med_res) / max(1e-4, mad_res),
            (med_sharp - sharpness) / max(1e-5, med_sharp),
        )
        scores[ref_idx] = -1e9
        keep_idx = np.argsort(scores)[::-1][:max_allowed]
        new_flagged = np.zeros(n_frames, dtype=bool)
        new_flagged[keep_idx] = True
        flagged = new_flagged

    flagged_indices = [int(i) for i in np.flatnonzero(flagged)]
    cleaned_f32 = full_f32.copy()

    if cfg.reject_outlier_frames and flagged_indices:
        # Interpolate isolated outlier runs of length <= 3 from adjacent clean frames
        t = 0
        while t < n_frames:
            if not flagged[t]:
                t += 1
                continue
            start = t
            while t < n_frames and flagged[t]:
                t += 1
            end = t - 1
            run_len = end - start + 1
            left = start - 1 if start > 0 and not flagged[start - 1] else None
            right = end + 1 if end + 1 < n_frames and not flagged[end + 1] else None
            if run_len <= 3 and left is not None and right is not None:
                for k in range(start, end + 1):
                    w_r = float(k - left) / float(right - left)
                    cleaned_f32[k] = (1.0 - w_r) * full_f32[left] + w_r * full_f32[right]
            elif run_len <= 3 and (left is not None or right is not None):
                src_idx = left if left is not None else right
                for k in range(start, end + 1):
                    cleaned_f32[k] = full_f32[src_idx]

        # Build smooth envelope attenuating flagged frames and 1 neighbor on each side
        for idx in flagged_indices:
            envelope[idx] = 0.0
            if idx - 1 >= 0:
                envelope[idx - 1] = min(envelope[idx - 1], 0.45)
            if idx + 1 < n_frames:
                envelope[idx + 1] = min(envelope[idx + 1], 0.45)

    # Diagnostic warnings + quality score (0..100)
    score = 100
    if med_luma < 0.16:
        score -= 14
        warnings.append(
            {
                "severity": "warning",
                "code": "low_light",
                "message": "Clip is dark — sensor noise may amplify; increase light or enable Torch.",
            }
        )
    if flagged_indices:
        score -= min(28, 6 * len(flagged_indices))
        warnings.append(
            {
                "severity": "warning",
                "code": "outlier_frames",
                "message": f"Detected {len(flagged_indices)} blurred/glitched frame(s) (interpolated & gated).",
            }
        )
    if luma_jump_count >= 2 or mad_luma > 0.035:
        score -= 10
        warnings.append(
            {
                "severity": "info",
                "code": "exposure_flicker",
                "message": "Auto-exposure or lighting flicker detected across clip.",
            }
        )
    if cfg.stabilize and mse_before is not None and mse_after is not None:
        if mse_before > 300.0:
            score -= 8
            warnings.append(
                {
                    "severity": "info",
                    "code": "high_shake",
                    "message": "Strong camera/target shake detected; stabilization worked hard.",
                }
            )
        if reduction_pct is not None and reduction_pct < 45.0 and mse_after > 30.0:
            score -= 16
            warnings.append(
                {
                    "severity": "warning",
                    "code": "tracking_slip",
                    "message": "Stabilization reduction is low (<45%); try another Anchor Frame or Acceleration mode.",
                }
            )
    if cfg.f_high >= 0.42 * fps:
        score -= 6
        warnings.append(
            {
                "severity": "info",
                "code": "nyquist_near",
                "message": f"High Hz ({cfg.f_high:.1f} Hz) is close to camera Nyquist ({0.5 * fps:.1f} Hz).",
            }
        )

    score = int(max(15, min(100, score)))
    return cleaned_f32, envelope, score, flagged_indices, warnings


def _compute_skin_mask_bgr_f32(frame_bgr_f32: np.ndarray) -> tuple[np.ndarray, float]:
    """Compute YCbCr skin probability mask and % of pixels classified as skin."""
    u8 = np.clip(frame_bgr_f32 * 255.0, 0.0, 255.0).astype(np.uint8)
    ycrcb = cv2.cvtColor(u8, cv2.COLOR_BGR2YCrCb)
    y_ch = ycrcb[..., 0]
    cr = ycrcb[..., 1]
    cb = ycrcb[..., 2]
    mask = (y_ch > 30) & (cb >= 77) & (cb <= 127) & (cr >= 133) & (cr <= 173)
    pct = float(np.mean(mask) * 100.0)
    return mask, pct


def _extract_rppg_1d(
    rgb_means: np.ndarray,
    fps: float,
    method: Literal["pos", "chrom", "yiq"],
) -> np.ndarray:
    """Extract 1D pulse signal from temporal mean RGB [T, 3] via POS, CHROM, or YIQ."""
    n = len(rgb_means)
    if n < 4:
        return np.zeros(n, dtype=np.float32)

    r = rgb_means[:, 0].astype(np.float64)
    g = rgb_means[:, 1].astype(np.float64)
    b = rgb_means[:, 2].astype(np.float64)

    if method == "yiq":
        return (0.596 * r - 0.274 * g - 0.322 * b).astype(np.float32)

    win_len = max(8, min(n, int(round(1.6 * fps))))
    h_out = np.zeros(n, dtype=np.float64)

    for start in range(0, max(1, n - win_len + 1)):
        end = min(n, start + win_len)
        rw = r[start:end]
        gw = g[start:end]
        bw = b[start:end]
        rn = rw / max(1e-6, float(np.mean(rw))) - 1.0
        gn = gw / max(1e-6, float(np.mean(gw))) - 1.0
        bn = bw / max(1e-6, float(np.mean(bw))) - 1.0

        if method == "pos":
            s1 = gn - bn
            s2 = gn + bn - 2.0 * rn
        else:
            # CHROM (de Haan & Jeanne, 2013)
            s1 = 3.0 * rn - 2.0 * gn
            s2 = 1.5 * rn + gn - 1.5 * bn

        std1 = float(np.std(s1))
        std2 = float(np.std(s2))
        if method == "pos":
            if std1 <= 0.05 * std2 and std2 > 1e-7:
                p = -s2
            elif std2 > 1e-8:
                p = s1 + (std1 / std2) * s2
            else:
                p = s1
        else:
            alpha_p = std1 / std2 if std2 > 1e-8 else 0.0
            p = s1 - alpha_p * s2
        p -= float(np.mean(p))
        win_w = np.hamming(len(p))
        h_out[start:end] += p * win_w

    # Normalize overlap-add count
    counts = np.zeros(n, dtype=np.float64)
    for start in range(0, max(1, n - win_len + 1)):
        end = min(n, start + win_len)
        counts[start:end] += np.hamming(end - start)
    h_out /= np.maximum(1.0, counts)
    return h_out.astype(np.float32)


def _compute_stft_spectrogram(
    waveform: np.ndarray,
    fps: float,
    f_high: float,
    max_freq_show: float,
) -> dict | None:
    """Compute a compact time-frequency STFT power grid for UI spectrogram rendering."""
    n = len(waveform)
    if n < 12 or fps <= 0:
        return None

    win_len = max(12, min(n, int(round(1.25 * fps))))
    if win_len % 2 == 1 and win_len > 12:
        win_len -= 1
    n_cols = min(32, max(8, n // 2))
    if n <= win_len:
        starts = [0]
    else:
        starts = [
            int(round(i * (n - win_len) / max(1, n_cols - 1)))
            for i in range(n_cols)
        ]

    n_fft = max(128, 1 << int(np.ceil(np.log2(win_len * 2))))
    all_freqs = np.fft.rfftfreq(n_fft, d=1.0 / float(fps))
    f_limit = min(max_freq_show, max(f_high * 1.4, 6.0))
    freq_mask = (all_freqs > 0.0) & (all_freqs <= f_limit)
    if not np.any(freq_mask):
        return None
    freqs = all_freqs[freq_mask]
    hann = np.hanning(win_len)

    power_cols: list[np.ndarray] = []
    times: list[float] = []
    for s in starts:
        seg = waveform[s : s + win_len].astype(np.float64)
        seg = (seg - float(np.mean(seg))) * hann
        spec = np.abs(np.fft.rfft(seg, n=n_fft))[freq_mask]
        power_cols.append(spec)
        center_t = (s + 0.5 * (win_len - 1)) / float(fps)
        times.append(round(float(center_t), 3))

    power_mat = np.stack(power_cols, axis=1)  # [F, T]
    max_p = float(np.max(power_mat))
    if max_p > 1e-12:
        power_mat = power_mat / max_p

    return {
        "times": times,
        "freqs": [round(float(f), 3) for f in freqs],
        "power": [
            [round(float(val), 4) for val in row] for row in power_mat
        ],
    }


def _track_probe_displacement_lk(
    frames_bgr_f32: np.ndarray,
    px: float,
    py: float,
    ref_idx: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Estimate sub-pixel (ux, uy) displacement on an 11x11 stabilized patch via 2-DOF IC-LK."""
    n_frames, h, w = frames_bgr_f32.shape[:3]
    ux = np.zeros(n_frames, dtype=np.float64)
    uy = np.zeros(n_frames, dtype=np.float64)
    if n_frames < 2 or w < 15 or h < 15:
        return ux, uy

    cx = int(round(np.clip(px, 6, w - 7)))
    cy = int(round(np.clip(py, 6, h - 7)))
    half = 5

    grays = [
        (0.114 * fr[..., 0] + 0.587 * fr[..., 1] + 0.299 * fr[..., 2]).astype(np.float32)
        for fr in frames_bgr_f32
    ]
    ref_gray = grays[ref_idx]
    patch_ref = ref_gray[cy - half : cy + half + 1, cx - half : cx + half + 1]
    ix = 0.5 * (
        ref_gray[cy - half : cy + half + 1, cx - half + 1 : cx + half + 2]
        - ref_gray[cy - half : cy + half + 1, cx - half - 1 : cx + half]
    )
    iy = 0.5 * (
        ref_gray[cy - half + 1 : cy + half + 2, cx - half : cx + half + 1]
        - ref_gray[cy - half - 1 : cy + half, cx - half : cx + half + 1]
    )

    h00 = float(np.sum(ix * ix)) + 1e-4
    h01 = float(np.sum(ix * iy))
    h11 = float(np.sum(iy * iy)) + 1e-4
    det = h00 * h11 - h01 * h01
    if abs(det) < 1e-8:
        return ux, uy

    yy, xx = np.mgrid[cy - half : cy + half + 1, cx - half : cx + half + 1].astype(
        np.float32
    )

    for t in range(n_frames):
        if t == ref_idx:
            continue
        dx = 0.0
        dy = 0.0
        gt = grays[t]
        for _ in range(5):
            map_x = (xx + np.float32(dx)).astype(np.float32)
            map_y = (yy + np.float32(dy)).astype(np.float32)
            sampled = cv2.remap(
                gt,
                map_x,
                map_y,
                interpolation=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REPLICATE,
            )
            err = sampled - patch_ref
            err = err - float(np.mean(err))
            b0 = float(np.sum(ix * err))
            b1 = float(np.sum(iy * err))
            ddx = (h11 * b0 - h01 * b1) / det
            ddy = (h00 * b1 - h01 * b0) / det
            dx -= np.clip(ddx, -1.5, 1.5)
            dy -= np.clip(ddy, -1.5, 1.5)
            dx = float(np.clip(dx, -6.0, 6.0))
            dy = float(np.clip(dy, -6.0, 6.0))
            if abs(ddx) < 1e-3 and abs(ddy) < 1e-3:
                break
        ux[t] = dx
        uy[t] = dy

    return ux, uy


PROBE_COLORS = ["#3b82f6", "#f59e0b", "#10b981", "#ec4899", "#8b5cf6", "#06b6d4"]


def _compute_probe_signals(
    stab_bgr_f32: np.ndarray,
    fps: float,
    ref_idx: int,
    orig_size: tuple[int, int],
    cfg: EVMConfig,
) -> list[dict] | None:
    """Compute bandpassed waveforms, amplitude (px & um), phase lag, delay, and coherence for POIs."""
    if not cfg.probe_points:
        return None
    n_frames, h, w = stab_bgr_f32.shape[:3]
    if n_frames < 6:
        return None

    orig_w, orig_h = orig_size
    sx = float(w) / float(max(1, orig_w))
    sy = float(h) / float(max(1, orig_h))

    um_per_px: float | None = None
    if cfg.calibration:
        px_dist = float(cfg.calibration.get("px_distance", 0.0)) * 0.5 * (sx + sy)
        real_mm = float(cfg.calibration.get("real_mm", 0.0))
        if px_dist > 1e-3 and real_mm > 0.0:
            um_per_px = (real_mm * 1000.0) / px_dist

    axis_rad = (
        np.deg2rad(float(cfg.motion_axis_deg))
        if cfg.motion_axis_deg is not None
        else None
    )

    raw_probes: list[tuple[dict, float, float, np.ndarray]] = []
    for idx, p in enumerate(cfg.probe_points[:6]):
        px = float(np.clip(float(p["x"]) * sx, 2.0, w - 3.0))
        py = float(np.clip(float(p["y"]) * sy, 2.0, h - 3.0))
        if cfg.mode == "motion":
            ux, uy = _track_probe_displacement_lk(stab_bgr_f32, px, py, ref_idx=ref_idx)
            ux_bp = apply_temporal_filter(
                ux[:, None].astype(np.float32),
                fps=fps,
                f_low=cfg.f_low,
                f_high=cfg.f_high,
                filter_type=cfg.filter_type,
                axis=0,
            )[:, 0]
            uy_bp = apply_temporal_filter(
                uy[:, None].astype(np.float32),
                fps=fps,
                f_low=cfg.f_low,
                f_high=cfg.f_high,
                filter_type=cfg.filter_type,
                axis=0,
            )[:, 0]
            if axis_rad is not None:
                sig_bp = ux_bp * np.cos(axis_rad) + uy_bp * np.sin(axis_rad)
            else:
                # Principal oscillation axis via covariance eigenvector
                cov_xx = float(np.mean(ux_bp * ux_bp))
                cov_yy = float(np.mean(uy_bp * uy_bp))
                cov_xy = float(np.mean(ux_bp * uy_bp))
                theta_p = 0.5 * np.arctan2(2.0 * cov_xy, cov_xx - cov_yy)
                sig_bp = ux_bp * np.cos(theta_p) + uy_bp * np.sin(theta_p)
        else:
            x0 = max(0, int(round(px)) - 4)
            y0 = max(0, int(round(py)) - 4)
            x1 = min(w, x0 + 9)
            y1 = min(h, y0 + 9)
            patch = stab_bgr_f32[:, y0:y1, x0:x1, ::-1]  # RGB
            rgb_means = np.mean(patch, axis=(1, 2))
            raw_1d = _extract_rppg_1d(rgb_means, fps=fps, method=cfg.rppg_method)
            sig_bp = apply_temporal_filter(
                raw_1d[:, None],
                fps=fps,
                f_low=cfg.f_low,
                f_high=cfg.f_high,
                filter_type=cfg.filter_type,
                axis=0,
            )[:, 0]
        raw_probes.append((p, px, py, sig_bp.astype(np.float64)))

    # Dominant frequency & cross-spectrum reference (Probe 0)
    n_fft = max(256, 1 << int(np.ceil(np.log2(n_frames * 4))))
    hann = np.hanning(n_frames)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / float(fps))
    in_band = (freqs >= cfg.f_low * 0.9) & (freqs <= cfg.f_high * 1.1)

    ref_sig = raw_probes[0][3]
    ref_fft = np.fft.rfft(ref_sig * hann, n=n_fft)
    ref_mags = np.abs(ref_fft)
    if np.any(in_band):
        band_idx = np.flatnonzero(in_band)
        ref_peak_k = int(band_idx[int(np.argmax(ref_mags[band_idx]))])
    else:
        ref_peak_k = 1 + int(np.argmax(ref_mags[1:])) if len(ref_mags) > 1 else 0
    ref_freq = float(freqs[ref_peak_k]) if ref_peak_k < len(freqs) else 0.0

    results: list[dict] = []
    for idx, (p, px, py, sig) in enumerate(raw_probes):
        sig_fft = np.fft.rfft(sig * hann, n=n_fft)
        mags = np.abs(sig_fft)
        if np.any(in_band):
            band_idx = np.flatnonzero(in_band)
            pk = int(band_idx[int(np.argmax(mags[band_idx]))])
        else:
            pk = 1 + int(np.argmax(mags[1:])) if len(mags) > 1 else 0
        peak_hz = round(float(freqs[pk]), 3) if mags[pk] > 1e-8 and freqs[pk] > 0 else None

        # Peak half-amplitude (95th percentile abs / RMS * sqrt(2) robust to single spike)
        peak_amp_px = float(max(np.percentile(np.abs(sig), 95), np.std(sig) * np.sqrt(2.0)))
        peak_amp_um = (
            round(peak_amp_px * um_per_px, 2) if (um_per_px is not None and cfg.mode == "motion") else None
        )

        phase_deg: float | None = 0.0
        delay_ms: float | None = 0.0
        coherence: float | None = 1.0

        if idx > 0 and ref_freq > 0.05:
            k0 = max(1, ref_peak_k - 1)
            k1 = min(len(freqs), ref_peak_k + 2)
            cross = np.sum(sig_fft[k0:k1] * np.conj(ref_fft[k0:k1]))
            p_xx = float(np.sum(np.abs(ref_fft[k0:k1]) ** 2))
            p_yy = float(np.sum(np.abs(sig_fft[k0:k1]) ** 2))
            if p_xx > 1e-12 and p_yy > 1e-12:
                coh = float((np.abs(cross) ** 2) / (p_xx * p_yy))
                coherence = round(min(1.0, max(0.0, coh)), 3)
                ang_rad = float(np.angle(sig_fft[ref_peak_k] * np.conj(ref_fft[ref_peak_k])))
                deg = float(np.rad2deg(ang_rad))
                phase_deg = round(deg, 1)
                delay_ms = round((deg / 360.0) * (1000.0 / ref_freq), 2)
            else:
                phase_deg = None
                delay_ms = None
                coherence = None

        results.append(
            {
                "id": p.get("id", f"p{idx + 1}"),
                "label": p.get("label", f"P{idx + 1}"),
                "color": PROBE_COLORS[idx % len(PROBE_COLORS)],
                "x": round(float(p["x"]), 2),
                "y": round(float(p["y"]), 2),
                "waveform": [round(float(v), 5) for v in sig],
                "peak_freq_hz": peak_hz,
                "peak_amp_px": round(peak_amp_px, 4),
                "peak_amp_um": peak_amp_um,
                "phase_deg": phase_deg,
                "delay_ms": delay_ms,
                "coherence": coherence,
            }
        )

    return results


def _compute_signal_analysis(
    target_bgr_f32: np.ndarray,
    stab_bgr_f32: np.ndarray,
    fps: float,
    ref_idx: int,
    orig_size: tuple[int, int],
    cfg: EVMConfig,
) -> dict | None:
    """Extract bandpassed 1D signal waveform, POS/CHROM rPPG, STFT spectrogram, and virtual sensors."""
    n_frames = len(target_bgr_f32)
    if n_frames < 2:
        return None

    rppg_used: Literal["pos", "chrom", "yiq"] | None = None
    skin_pct: float | None = None

    if cfg.mode == "motion":
        luma = (
            0.114 * target_bgr_f32[..., 0]
            + 0.587 * target_bgr_f32[..., 1]
            + 0.299 * target_bgr_f32[..., 2]
        ).astype(np.float32)
        th, tw = luma.shape[1], luma.shape[2]
        if tw >= 4 and th >= 4:
            f0 = luma[min(ref_idx, n_frames - 1)]
            gx = np.zeros_like(f0)
            gy = np.zeros_like(f0)
            gx[:, 1:-1] = f0[:, 2:] - f0[:, :-2]
            gy[1:-1, :] = f0[2:, :] - f0[:-2, :]
            if cfg.motion_axis_deg is not None:
                rad = float(np.deg2rad(cfg.motion_axis_deg))
                proj = gx * np.cos(rad) + gy * np.sin(rad)
            else:
                proj = gx + 0.7 * gy
            valid = np.hypot(gx, gy) > 0.04
            if int(np.sum(valid)) >= 8:
                signs = np.where(proj >= 0, 1.0, -1.0).astype(np.float32)
                raw_1d = np.mean((luma * signs)[:, valid], axis=1).astype(np.float32)
            else:
                raw_1d = np.mean(luma, axis=(1, 2)).astype(np.float32)
        else:
            raw_1d = np.mean(luma, axis=(1, 2)).astype(np.float32)
    else:
        rppg_used = cfg.rppg_method
        ref_frame = target_bgr_f32[min(ref_idx, n_frames - 1)]
        skin_mask, pct = _compute_skin_mask_bgr_f32(ref_frame)
        skin_pct = round(pct, 1)

        rgb = target_bgr_f32[..., ::-1]  # BGR -> RGB
        if cfg.skin_mask_only and pct >= 8.0:
            rgb_means = np.mean(rgb[:, skin_mask, :], axis=1)
        else:
            rgb_means = np.mean(rgb, axis=(1, 2))
        raw_1d = _extract_rppg_1d(rgb_means, fps=fps, method=cfg.rppg_method)

    bp_1d = apply_temporal_filter(
        raw_1d[:, None],
        fps=fps,
        f_low=cfg.f_low,
        f_high=cfg.f_high,
        filter_type=cfg.filter_type,
        axis=0,
    )[:, 0]

    # Zero-padded Hann-windowed FFT for smooth peak resolution
    n_fft = max(256, 1 << int(np.ceil(np.log2(max(8, n_frames) * 4))))
    hann = np.hanning(n_frames) if n_frames >= 4 else np.ones(n_frames)
    all_freqs = np.fft.rfftfreq(n_fft, d=1.0 / float(fps))
    all_mags = np.abs(np.fft.rfft(bp_1d.astype(np.float64) * hann, n=n_fft))
    max_freq = min(0.5 * float(fps), max(15.0, float(cfg.f_high) * 1.4))
    mask = (all_freqs > 0.0) & (all_freqs <= max_freq)
    freqs = all_freqs[mask]
    mags = all_mags[mask]

    peak_freq_hz: float | None = None
    peak_bpm: float | None = None
    snr: float | None = None

    if len(freqs) > 0:
        in_band = (freqs >= cfg.f_low * 0.9) & (freqs <= cfg.f_high * 1.1)
        if np.any(in_band):
            band_indices = np.flatnonzero(in_band)
            peak_idx = int(band_indices[int(np.argmax(mags[band_indices]))])
        elif len(freqs) > 1:
            peak_idx = int(np.argmax(mags))
        else:
            peak_idx = 0

        peak_mag = float(mags[peak_idx])
        if peak_mag > 1e-8 and freqs[peak_idx] > 0.0:
            peak_freq_hz = round(float(freqs[peak_idx]), 2)
            peak_bpm = (
                round(peak_freq_hz * 60.0, 1)
                if (0.45 <= peak_freq_hz <= 3.5)
                else None
            )
            median_mag = float(np.median(mags))
            snr = round(peak_mag / max(1e-6, median_mag), 1)

    spectrogram = _compute_stft_spectrogram(
        bp_1d, fps=fps, f_high=cfg.f_high, max_freq_show=max_freq
    )
    probe_signals = _compute_probe_signals(
        stab_bgr_f32, fps=fps, ref_idx=ref_idx, orig_size=orig_size, cfg=cfg
    )

    return {
        "times": [round(float(t / fps), 4) for t in range(n_frames)],
        "waveform": [round(float(v), 6) for v in bp_1d],
        "freqs": [round(float(f), 3) for f in freqs],
        "magnitudes": [round(float(m), 4) for m in mags],
        "peak_freq_hz": peak_freq_hz,
        "peak_bpm": peak_bpm,
        "snr": snr,
        "spectrogram": spectrogram,
        "probe_signals": probe_signals,
        "rppg_method_used": rppg_used,
        "skin_pixel_pct": skin_pct,
    }


def run_evm_pipeline(
    frames_bgr: np.ndarray,
    fps: float,
    config: EVMConfig | dict,
    orig_size: tuple[int, int] | None = None,
    progress_cb: ProgressCallback | None = None,
) -> tuple[np.ndarray, dict]:
    """Run Stabilized & Tracked Eulerian Video Magnification on a frame volume."""
    t_start = time.perf_counter()
    cfg = config if isinstance(config, EVMConfig) else EVMConfig(**config)
    effective_fps = float(cfg.capture_fps_override) if cfg.capture_fps_override else float(fps)

    n_frames, h, w, _ = frames_bgr.shape
    ref_idx = max(0, min(n_frames - 1, int(cfg.reference_frame)))
    eff_orig_size = orig_size or (w, h)
    scaled_roi = scale_and_clamp_roi(
        cfg.roi,
        orig_size=eff_orig_size,
        proc_size=(w, h),
    )

    frames_f32 = (
        frames_bgr.astype(np.float32) / 255.0
        if frames_bgr.dtype == np.uint8
        else frames_bgr.astype(np.float32)
    )

    def report(stage: str, pct: float, msg: str) -> None:
        if progress_cb:
            progress_cb(stage, pct, msg)

    mse_before: float | None = None
    mse_after: float | None = None
    reduction_pct: float | None = None
    stabilization_scope: Literal["frame", "roi"] | None = None
    tracked_boxes: list[list[float]] | None = None
    transforms: list[np.ndarray] | None = None
    non_rigid_flows: list[np.ndarray] | None = None
    refined_roi_f32: np.ndarray | None = None

    effective_mode = (
        "global"
        if (cfg.tracking_mode == "object_track" and (scaled_roi is None or not cfg.stabilize))
        else cfg.tracking_mode
    )
    band_split_active = (
        cfg.stabilize
        and cfg.band_split_stabilization
        and cfg.mode == "motion"
        and cfg.f_low >= 0.75
    )

    if cfg.stabilize:
        report("stabilizing", 15.0, "Tracking motion and computing stabilization transforms")
        mse_roi = (
            scaled_roi
            if (effective_mode in ("object_track", "roi_crop") and scaled_roi is not None)
            else None
        )
        stabilization_scope = "roi" if mse_roi is not None else "frame"
        mse_before = compute_motion_mse(frames_f32, roi=mse_roi)

        if effective_mode == "object_track" and scaled_roi is not None:
            transforms, tracked_boxes = compute_object_transforms(
                frames_bgr,
                roi=scaled_roi,
                progress_cb=lambda frac: report(
                    "stabilizing", 15.0 + 18.0 * frac, "Tracking target object across frames"
                ),
                ref_idx=ref_idx,
            )
            if band_split_active:
                rx, ry, rw, rh = scaled_roi
                transforms = smooth_transforms_band_split(
                    transforms,
                    fps=effective_fps,
                    f_low=cfg.f_low,
                    pivot=(rx + rw * 0.5, ry + rh * 0.5),
                )
            stab_f32 = warp_frames(
                frames_f32, transforms, border_mode=cv2.BORDER_REPLICATE, clip_01=True
            )
            if cfg.rolling_shutter_correction:
                report("stabilizing", 33.0, "Correcting rolling-shutter strip wobble")
                stab_f32 = correct_rolling_shutter_strips(stab_f32, ref_idx=ref_idx)
            rx, ry, rw, rh = scaled_roi
            stab_roi_f32 = stab_f32[:, ry : ry + rh, rx : rx + rw, :]
            if cfg.non_rigid_refinement and not band_split_active:
                report("stabilizing", 35.0, "Refining non-rigid alignment inside ROI")
                refined_roi_f32, non_rigid_flows = refine_non_rigid_roi(
                    stab_roi_f32, ref_idx=ref_idx
                )
                mse_after = compute_motion_mse(refined_roi_f32, roi=(0, 0, rw, rh))
            else:
                mse_after = compute_motion_mse(stab_f32, roi=mse_roi)
        else:
            transforms = compute_transforms(
                frames_bgr,
                roi=scaled_roi,
                method="lk_affine",
                progress_cb=lambda frac: report(
                    "stabilizing", 15.0 + 20.0 * frac, "Tracking keypoints across frames"
                ),
                ref_idx=ref_idx,
            )
            if band_split_active:
                if scaled_roi is not None:
                    rx, ry, rw, rh = scaled_roi
                    pivot = (rx + rw * 0.5, ry + rh * 0.5)
                else:
                    pivot = (w * 0.5, h * 0.5)
                transforms = smooth_transforms_band_split(
                    transforms,
                    fps=effective_fps,
                    f_low=cfg.f_low,
                    pivot=pivot,
                )
            stab_f32 = warp_frames(
                frames_f32, transforms, border_mode=cv2.BORDER_REPLICATE, clip_01=True
            )
            if cfg.rolling_shutter_correction:
                report("stabilizing", 35.0, "Correcting rolling-shutter strip wobble")
                stab_f32 = correct_rolling_shutter_strips(stab_f32, ref_idx=ref_idx)
            mse_after = compute_motion_mse(stab_f32, roi=mse_roi)

        if mse_before > 1e-9:
            reduction_pct = round(max(0.0, (1.0 - mse_after / mse_before) * 100.0), 2)
        else:
            reduction_pct = 0.0
    else:
        stab_f32 = frames_f32

    if effective_mode == "object_track" and scaled_roi is not None:
        rx, ry, rw, rh = scaled_roi
        analysis_target = (
            refined_roi_f32
            if refined_roi_f32 is not None
            else stab_f32[:, ry : ry + rh, rx : rx + rw, :]
        )
    elif scaled_roi is not None:
        rx, ry, rw, rh = scaled_roi
        analysis_target = stab_f32[:, ry : ry + rh, rx : rx + rw, :]
    else:
        y0, y1 = h // 4, max(h // 4 + 1, (3 * h) // 4)
        x0, x1 = w // 4, max(w // 4 + 1, (3 * w) // 4)
        analysis_target = stab_f32[:, y0:y1, x0:x1, :]

    clean_stab_f32, frame_envelope, quality_score, flagged_frames, quality_warnings = (
        _analyze_and_clean_frames(
            analysis_target,
            stab_f32,
            fps=effective_fps,
            ref_idx=ref_idx,
            mse_before=mse_before,
            mse_after=mse_after,
            reduction_pct=reduction_pct,
            cfg=cfg,
        )
    )

    if effective_mode == "object_track" and scaled_roi is not None:
        rx, ry, rw, rh = scaled_roi
        clean_analysis_target = (
            refined_roi_f32
            if refined_roi_f32 is not None
            else clean_stab_f32[:, ry : ry + rh, rx : rx + rw, :]
        )
    elif scaled_roi is not None:
        rx, ry, rw, rh = scaled_roi
        clean_analysis_target = clean_stab_f32[:, ry : ry + rh, rx : rx + rw, :]
    else:
        y0, y1 = h // 4, max(h // 4 + 1, (3 * h) // 4)
        x0, x1 = w // 4, max(w // 4 + 1, (3 * w) // 4)
        clean_analysis_target = clean_stab_f32[:, y0:y1, x0:x1, :]

    signal_analysis = _compute_signal_analysis(
        clean_analysis_target,
        clean_stab_f32,
        fps=effective_fps,
        ref_idx=ref_idx,
        orig_size=eff_orig_size,
        cfg=cfg,
    )

    algo_label = (
        f"{cfg.mode}/{cfg.motion_algorithm}" if cfg.mode == "motion" else cfg.mode
    )
    report("filtering", 40.0, f"Running {algo_label} magnification ({cfg.filter_type})")

    if effective_mode == "object_track" and scaled_roi is not None and transforms is not None:
        rx, ry, rw, rh = scaled_roi
        target_roi_f32 = (
            refined_roi_f32
            if refined_roi_f32 is not None
            else clean_stab_f32[:, ry : ry + rh, rx : rx + rw, :]
        )
        filter_roi_f32 = (
            _deblock_frames_f32(target_roi_f32)
            if cfg.deblock_denoise and cfg.mode == "motion"
            else target_roi_f32
        )
        roi_yiq = bgr_to_yiq(target_roi_f32)
        filter_roi_yiq = (
            roi_yiq if filter_roi_f32 is target_roi_f32 else bgr_to_yiq(filter_roi_f32)
        )
        roi_delta = _compute_delta_yiq(filter_roi_yiq, fps=effective_fps, cfg=cfg)

        if cfg.mode == "color" and cfg.compensate_exposure:
            outside_mask = np.ones((h, w), dtype=bool)
            outside_mask[ry : ry + rh, rx : rx + rw] = False
            if np.any(outside_mask):
                bg_bgr_mean = np.mean(clean_stab_f32[:, outside_mask, :], axis=1)
                bg_yiq_mean = rgb_to_yiq(bg_bgr_mean[:, ::-1])
                bg_bp = apply_temporal_filter(
                    bg_yiq_mean,
                    fps=effective_fps,
                    f_low=cfg.f_low,
                    f_high=cfg.f_high,
                    filter_type=cfg.filter_type,
                    axis=0,
                )
                bg_bp[:, 0] *= float(cfg.alpha)
                bg_bp[:, 1:] *= float(cfg.alpha) * float(cfg.chrom_attenuation)
                roi_delta -= bg_bp[:, None, None, :]

        if cfg.reject_outlier_frames and flagged_frames:
            roi_delta *= frame_envelope[:, None, None, None]

        feather = _elliptical_foreground_mask(target_roi_f32[ref_idx], feather_px=6)

        report("filtering", 75.0, "Compositing magnified signal")
        if cfg.output_stabilized:
            roi_mag_f32 = np.clip(yiq_to_rgb(roi_yiq + roi_delta)[..., ::-1], 0.0, 1.0)
            stab_roi_f32 = clean_stab_f32[:, ry : ry + rh, rx : rx + rw, :]
            blended_roi_f32 = stab_roi_f32 * (1.0 - feather) + roi_mag_f32 * feather
            out_f32 = clean_stab_f32.copy()
            out_f32[:, ry : ry + rh, rx : rx + rw, :] = np.clip(blended_roi_f32, 0.0, 1.0)
            out_bgr = np.rint(out_f32 * 255.0).astype(np.uint8)
        else:
            masked_delta_bgr = yiq_to_rgb(roi_delta * feather)[..., ::-1].astype(np.float32)
            if non_rigid_flows is not None:
                masked_delta_bgr = unwarp_non_rigid_delta(masked_delta_bgr, non_rigid_flows)
            delta_bgr_full = np.zeros((n_frames, h, w, 3), dtype=np.float32)
            delta_bgr_full[:, ry : ry + rh, rx : rx + rw, :] = masked_delta_bgr
            unwarped_delta = unwarp_frames(
                delta_bgr_full,
                transforms,
                border_mode=cv2.BORDER_CONSTANT,
                border_value=0.0,
            )
            out_bgr = np.rint(np.clip(frames_f32 + unwarped_delta, 0.0, 1.0) * 255.0).astype(
                np.uint8
            )
    else:
        stab_yiq = bgr_to_yiq(clean_stab_f32)
        filter_base_f32 = (
            _deblock_frames_f32(clean_stab_f32)
            if cfg.deblock_denoise and cfg.mode == "motion"
            else clean_stab_f32
        )
        filter_yiq = (
            stab_yiq if filter_base_f32 is clean_stab_f32 else bgr_to_yiq(filter_base_f32)
        )

        if effective_mode == "roi_crop" and scaled_roi is not None:
            rx, ry, rw, rh = scaled_roi
            roi_yiq = filter_yiq[:, ry : ry + rh, rx : rx + rw, :]
            roi_delta = _compute_delta_yiq(roi_yiq, fps=effective_fps, cfg=cfg)

            if cfg.mode == "color" and cfg.compensate_exposure:
                outside_mask = np.ones((h, w), dtype=bool)
                outside_mask[ry : ry + rh, rx : rx + rw] = False
                if np.any(outside_mask):
                    bg_yiq_mean = np.mean(stab_yiq[:, outside_mask, :], axis=1)
                    bg_bp = apply_temporal_filter(
                        bg_yiq_mean,
                        fps=effective_fps,
                        f_low=cfg.f_low,
                        f_high=cfg.f_high,
                        filter_type=cfg.filter_type,
                        axis=0,
                    )
                    bg_bp[:, 0] *= float(cfg.alpha)
                    bg_bp[:, 1:] *= float(cfg.alpha) * float(cfg.chrom_attenuation)
                    roi_delta -= bg_bp[:, None, None, :]

            feather = _feather_mask(rh, rw, feather_px=8)
            delta_yiq = np.zeros_like(stab_yiq)
            delta_yiq[:, ry : ry + rh, rx : rx + rw, :] = roi_delta * feather
        else:
            delta_yiq = _compute_delta_yiq(filter_yiq, fps=effective_fps, cfg=cfg)
            if cfg.mode == "color" and cfg.compensate_exposure and scaled_roi is not None:
                rx, ry, rw, rh = scaled_roi
                outside_mask = np.ones((h, w), dtype=bool)
                outside_mask[ry : ry + rh, rx : rx + rw] = False
                if np.any(outside_mask):
                    bg_delta_mean = np.mean(delta_yiq[:, outside_mask, :], axis=1)
                    delta_yiq[:, ry : ry + rh, rx : rx + rw, :] -= bg_delta_mean[
                        :, None, None, :
                    ]

        if cfg.reject_outlier_frames and flagged_frames:
            delta_yiq *= frame_envelope[:, None, None, None]

        report("filtering", 75.0, "Compositing magnified signal")
        if not cfg.stabilize or cfg.output_stabilized or transforms is None:
            out_bgr = yiq_to_bgr(stab_yiq + delta_yiq)
        else:
            # Un-stabilize ONLY the magnified delta to preserve sharp original frames
            delta_rgb = yiq_to_rgb(delta_yiq)
            delta_bgr = delta_rgb[..., ::-1].astype(np.float32)
            unwarped_delta = unwarp_frames(
                delta_bgr,
                transforms,
                border_mode=cv2.BORDER_CONSTANT,
                border_value=0.0,
            )
            out_bgr = np.rint(np.clip(frames_f32 + unwarped_delta, 0.0, 1.0) * 255.0).astype(
                np.uint8
            )

    elapsed = round(time.perf_counter() - t_start, 3)
    metrics = {
        "processed_width": int(w),
        "processed_height": int(h),
        "processing_seconds": elapsed,
        "effective_fps": round(effective_fps, 2),
        "stabilization_mse_before": round(mse_before, 4) if mse_before is not None else None,
        "stabilization_mse_after": round(mse_after, 4) if mse_after is not None else None,
        "stabilization_reduction_pct": reduction_pct,
        "stabilization_scope": stabilization_scope,
        "tracked_boxes": tracked_boxes,
        "quality_score": quality_score,
        "flagged_frames": flagged_frames,
        "quality_warnings": quality_warnings,
        "signal_analysis": signal_analysis,
    }
    return out_bgr, metrics
