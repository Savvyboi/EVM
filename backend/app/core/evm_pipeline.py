"""End-to-end Stabilized & Tracked Eulerian Video Magnification pipeline."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable, Literal

import cv2
import numpy as np
from scipy import signal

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
    compute_welch_psd,
    resample_vfr_1d,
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
    filter_type: Literal["butterworth", "ideal", "acceleration"] = "butterworth"
    stabilize: bool = True
    tracking_mode: Literal["global", "object_track", "roi_crop"] = "global"
    non_rigid_refinement: bool = True
    output_stabilized: bool = True
    roi: tuple[int, int, int, int] | None = None
    motion_algorithm: Literal["riesz", "acceleration", "linear"] = "riesz"
    directional_mode: Literal["omni", "horizontal", "vertical", "radial", "custom"] = "omni"
    directional_sharpness: float = 2.0
    motion_axis_deg: float | None = None
    deblock_denoise: bool = True
    reject_outlier_frames: bool = True
    rolling_shutter_correction: bool = False
    rppg_method: Literal["pos", "chrom", "yiq"] = "pos"
    skin_mask_only: bool = True
    apply_skin_mask_video: bool = False
    spectrum_method: Literal["fft", "welch"] = "fft"
    capture_fps_override: float | None = None
    frame_timestamps: list[float] | None = None
    audio_envelope: list[float] | None = None
    pcg_envelope: list[float] | None = None
    impact_analysis: bool = False
    brush_mask: dict | None = None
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
    abs_alpha = abs(float(cfg.alpha))
    sign_alpha = -1.0 if float(cfg.alpha) < 0.0 else 1.0
    delta_param = float(cfg.lambda_c) / (8.0 * (1.0 + max(0.0, abs_alpha)))
    lambda_max = float(np.hypot(h, w)) / 3.0

    for l_idx in range(eff_levels - 1):
        step_from_coarsest = (eff_levels - 2) - l_idx
        lambda_l = lambda_max / (2.0**step_from_coarsest)
        alpha_eff = sign_alpha * float(
            np.clip(lambda_l / (8.0 * max(1e-6, delta_param)) - 1.0, 0.0, abs_alpha)
        )
        if abs(alpha_eff) <= 1e-6:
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
) -> tuple[np.ndarray, list[float]]:
    """Compute amplified/attenuated YIQ motion delta via Riesz phase-based pyramid (Wadhwa et al., 2014)."""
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

    abs_alpha = abs(float(cfg.alpha))
    sign_alpha = -1.0 if float(cfg.alpha) < 0.0 else 1.0
    delta_param = float(cfg.lambda_c) / (8.0 * (1.0 + max(0.0, abs_alpha)))
    lambda_max = float(np.hypot(h, w)) / 3.0

    kx = np.array([[-0.5, 0.0, 0.5]], dtype=np.float32)
    ky = np.array([[-0.5], [0.0], [0.5]], dtype=np.float32)
    eps_amp = np.float32(1e-8)
    eps_small = np.float32(1e-6)
    max_phase = np.float32(2.5)

    dir_mode = cfg.directional_mode
    if dir_mode == "omni" and cfg.motion_axis_deg is not None:
        dir_mode = "custom"
    sharpness = float(max(1.0, min(8.0, cfg.directional_sharpness)))

    audio_accum = np.zeros(n_frames, dtype=np.float64)
    audio_weight = 0.0

    for l_idx in range(eff_levels - 1):
        step_from_coarsest = (eff_levels - 2) - l_idx
        lambda_l = lambda_max / (2.0**step_from_coarsest)
        alpha_eff = sign_alpha * float(
            np.clip(lambda_l / (8.0 * max(1e-6, delta_param)) - 1.0, 0.0, abs_alpha)
        )
        if abs(alpha_eff) <= 1e-6:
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

        # Accumulate energy-weighted phase displacement for Visual Microphone before directional gating
        if l_idx in (0, 1):
            w_lvl = float(np.mean(A_vol[0])) + 1e-6
            a_sum = np.sum(A_vol, axis=(1, 2)) + 1e-6
            lvl_sig = np.sum((d_psi1 + np.float32(0.7) * d_psi2) * A_vol, axis=(1, 2)) / a_sum
            audio_accum += lvl_sig.astype(np.float64) * w_lvl
            audio_weight += w_lvl

        alpha_f = np.float32(alpha_eff)
        use_noise_gate = bool(cfg.deblock_denoise)
        noise_floor_sq = np.float32(
            max(0.003, min(0.015, float(np.median(A_vol)) * 0.15)) ** 2
        )

        # Precompute directional unit vector field for this level
        cos_field: np.ndarray | np.float32 = np.float32(1.0)
        sin_field: np.ndarray | np.float32 = np.float32(0.0)
        if dir_mode == "horizontal":
            cos_field, sin_field = np.float32(1.0), np.float32(0.0)
        elif dir_mode == "vertical":
            cos_field, sin_field = np.float32(0.0), np.float32(1.0)
        elif dir_mode == "radial":
            yy_l, xx_l = np.mgrid[0:hl, 0:wl].astype(np.float32)
            dx_l = xx_l - np.float32((wl - 1) * 0.5)
            dy_l = yy_l - np.float32((hl - 1) * 0.5)
            rad_d = np.hypot(dx_l, dy_l) + np.float32(1e-6)
            cos_field = dx_l / rad_d
            sin_field = dy_l / rad_d
        elif dir_mode == "custom":
            ax_r = np.deg2rad(float(cfg.motion_axis_deg or 0.0))
            cos_field = np.float32(np.cos(ax_r))
            sin_field = np.float32(np.sin(ax_r))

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

            if dir_mode != "omni":
                if dir_mode == "custom" and sharpness <= 2.01:
                    # Pure axial vector projection along locked angle
                    proj = d1 * cos_field + d2 * sin_field
                    d1 = proj * cos_field
                    d2 = proj * sin_field
                else:
                    r_norm = np.hypot(R1, R2) + eps_small
                    cos_diff = np.abs((R1 / r_norm) * cos_field + (R2 / r_norm) * sin_field)
                    w_dir = np.power(cos_diff, sharpness).astype(np.float32)
                    d1 = d1 * w_dir
                    d2 = d2 * w_dir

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
            alpha_eff = sign_alpha * float(
                np.clip(lambda_l / (8.0 * max(1e-6, delta_param)) - 1.0, 0.0, abs_alpha)
            )
            if abs(alpha_eff) <= 1e-6:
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

    audio_list = (
        [round(float(v), 6) for v in (audio_accum / max(1e-6, audio_weight))]
        if audio_weight > 0.0
        else []
    )
    return delta_yiq, audio_list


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

    abs_alpha = abs(float(cfg.alpha))
    sign_alpha = -1.0 if float(cfg.alpha) < 0.0 else 1.0
    delta_param = float(cfg.lambda_c) / (8.0 * (1.0 + max(0.0, abs_alpha)))
    lambda_max = float(np.hypot(h, w)) / 3.0

    for l_idx in range(eff_levels - 1):
        step_from_coarsest = (eff_levels - 2) - l_idx
        lambda_l = lambda_max / (2.0**step_from_coarsest)
        alpha_eff = sign_alpha * float(
            np.clip(lambda_l / (8.0 * max(1e-6, delta_param)) - 1.0, 0.0, abs_alpha)
        )
        if abs(alpha_eff) <= 1e-6:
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
) -> tuple[np.ndarray, list[float] | None]:
    """Dispatch to color, Riesz phase-based motion, acceleration, or linear motion magnification."""
    if cfg.mode == "color":
        return _compute_color_delta_yiq(frames_yiq, fps=fps, cfg=cfg), None
    if cfg.motion_algorithm == "acceleration":
        return _compute_acceleration_delta_yiq(frames_yiq, fps=fps, cfg=cfg), None
    if cfg.motion_algorithm == "linear":
        return _compute_motion_delta_yiq(frames_yiq, fps=fps, cfg=cfg), None
    delta, audio_sig = _compute_riesz_motion_delta_yiq(frames_yiq, fps=fps, cfg=cfg)
    return delta, (audio_sig if audio_sig else None)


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
    """Compute a time-frequency STFT power grid using 75%-overlap Hann windows."""
    n = len(waveform)
    if n < 12 or fps <= 0:
        return None

    win_len = max(12, min(n, int(round(min(64.0, 1.5 * fps)))))
    if win_len % 2 == 1 and win_len > 12:
        win_len -= 1
    noverlap = min(win_len - 1, max(0, int(round(win_len * 0.75))))
    n_fft = max(128, 1 << int(np.ceil(np.log2(win_len * 2))))

    f_raw, t_raw, sxx = signal.spectrogram(
        waveform.astype(np.float64),
        fs=float(fps),
        window="hann",
        nperseg=win_len,
        noverlap=noverlap,
        nfft=n_fft,
        detrend="linear",
        mode="magnitude",
    )
    f_limit = min(max_freq_show, max(f_high * 1.4, 6.0))
    freq_mask = (f_raw > 0.0) & (f_raw <= f_limit)
    if not np.any(freq_mask) or sxx.shape[1] == 0:
        return None

    freqs = f_raw[freq_mask]
    power_mat = sxx[freq_mask, :]
    # Downsample time columns if > 48 so JSON payload stays compact
    if power_mat.shape[1] > 48:
        col_idx = np.linspace(0, power_mat.shape[1] - 1, 48).round().astype(int)
        power_mat = power_mat[:, col_idx]
        t_raw = t_raw[col_idx]

    max_p = float(np.max(power_mat))
    if max_p > 1e-12:
        power_mat = power_mat / max_p

    return {
        "times": [round(float(tv), 3) for tv in t_raw],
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


def _calibration_to_um_per_px(
    calibration: dict | None, sx: float, sy: float
) -> float | None:
    if not calibration:
        return None
    px_dist = float(calibration.get("px_distance", 0.0)) * 0.5 * (sx + sy)
    real_val = float(calibration.get("real_mm", 0.0))
    unit = calibration.get("unit", "mm")
    if px_dist <= 1e-3 or real_val <= 0.0:
        return None
    unit_to_um = {
        "um": 1.0,
        "mm": 1000.0,
        "cm": 10000.0,
        "in": 25400.0,
        "mils": 25.4,
    }.get(str(unit), 1000.0)
    return (real_val * unit_to_um) / px_dist


def _compute_spatial_maps(
    stab_bgr_f32: np.ndarray,
    ref_waveform: np.ndarray,
    fps: float,
    f_low: float,
    f_high: float,
    audio_envelope: list[float] | None = None,
) -> tuple[dict | None, list[float] | None, float | None]:
    """Compute spatial dominant-frequency, phase-offset, and audio-visual coherence maps."""
    n_frames, h, w = stab_bgr_f32.shape[:3]
    if n_frames < 12 or h < 8 or w < 8 or fps <= 0:
        return None, None, None

    grid_w = min(40, max(12, w // 8))
    grid_h = min(30, max(10, h // 8))
    luma = (
        0.114 * stab_bgr_f32[..., 0]
        + 0.587 * stab_bgr_f32[..., 1]
        + 0.299 * stab_bgr_f32[..., 2]
    ).astype(np.float32)

    down = np.empty((n_frames, grid_h, grid_w), dtype=np.float32)
    for t in range(n_frames):
        down[t] = cv2.resize(luma[t], (grid_w, grid_h), interpolation=cv2.INTER_AREA)

    down -= np.mean(down, axis=0, keepdims=True)
    hann = np.hanning(n_frames).astype(np.float64)
    n_fft = max(64, 1 << int(np.ceil(np.log2(n_frames * 2))))
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / float(fps))
    in_band = (freqs >= max(0.05, f_low * 0.85)) & (freqs <= f_high * 1.15)
    if not np.any(in_band):
        return None, None, None
    band_idx = np.flatnonzero(in_band)

    ref_spec = np.fft.rfft(
        (ref_waveform.astype(np.float64) - float(np.mean(ref_waveform))) * hann,
        n=n_fft,
    )
    ref_band_k = int(band_idx[int(np.argmax(np.abs(ref_spec[band_idx])))])
    ref_phasor = ref_spec[ref_band_k]

    flat = down.reshape(n_frames, grid_h * grid_w).astype(np.float64) * hann[:, None]
    specs = np.fft.rfft(flat, n=n_fft, axis=0)  # [F, P]
    band_mags = np.abs(specs[band_idx, :])
    rel_pk = np.argmax(band_mags, axis=0)
    pk_bins = band_idx[rel_pk]
    amp_arr = band_mags[rel_pk, np.arange(grid_h * grid_w)]
    dom_freq = freqs[pk_bins]

    pix_phasors = specs[ref_band_k, :]
    cross = pix_phasors * np.conj(ref_phasor)
    phase_offsets = np.angle(cross)  # [-pi, pi]

    max_amp = float(np.percentile(amp_arr, 98)) if len(amp_arr) > 0 else 1.0
    max_amp = max(1e-8, max_amp)
    amp_norm = np.clip(amp_arr / max_amp, 0.0, 1.0)

    acoustic_grid: list[float] | None = None
    acoustic_pct: float | None = None
    if audio_envelope is not None and len(audio_envelope) == n_frames and n_frames >= 8:
        aud = np.asarray(audio_envelope, dtype=np.float64)
        aud_c = aud - float(np.mean(aud))
        aud_norm = float(np.linalg.norm(aud_c))
        if aud_norm > 1e-8:
            bp_cells = apply_temporal_filter(
                down.reshape(n_frames, grid_h * grid_w).astype(np.float32),
                fps=fps,
                f_low=max(0.05, f_low),
                f_high=min(f_high, 0.45 * fps),
                filter_type="butterworth",
                axis=0,
            )
            # 3-frame sliding RMS envelope per cell
            cell_env = np.abs(bp_cells).astype(np.float64)
            if n_frames >= 3:
                padded = np.pad(cell_env ** 2, ((1, 1), (0, 0)), mode="edge")
                cell_env = np.sqrt((padded[:-2] + padded[1:-1] + padded[2:]) / 3.0)
            cell_c = cell_env - np.mean(cell_env, axis=0, keepdims=True)
            cell_norms = np.linalg.norm(cell_c, axis=0)
            best_corr = np.zeros(grid_h * grid_w, dtype=np.float64)
            for lag in (-2, -1, 0, 1, 2):
                if lag < 0:
                    dot = np.sum(cell_c[-lag:] * aud_c[: n_frames + lag, None], axis=0)
                elif lag > 0:
                    dot = np.sum(cell_c[: n_frames - lag] * aud_c[lag:, None], axis=0)
                else:
                    dot = np.sum(cell_c * aud_c[:, None], axis=0)
                denom = np.maximum(1e-9, cell_norms * aud_norm)
                corr = np.where(cell_norms > 1e-8, dot / denom, 0.0)
                best_corr = np.maximum(best_corr, corr)
            best_corr = np.clip(best_corr, 0.0, 1.0)
            acoustic_grid = [round(float(v), 3) for v in best_corr]
            acoustic_pct = round(float(np.percentile(best_corr, 95)) * 100.0, 1)

    return (
        {
            "grid_w": int(grid_w),
            "grid_h": int(grid_h),
            "dom_freq_hz": [round(float(f), 3) for f in dom_freq],
            "amp_norm": [round(float(a), 3) for a in amp_norm],
            "phase_offset_rad": [round(float(ph), 3) for ph in phase_offsets],
        },
        acoustic_grid,
        acoustic_pct,
    )


def _compute_ringdown_damping(
    waveform: np.ndarray, fps: float, dominant_hz: float | None
) -> tuple[float | None, float | None, list[float] | None]:
    """Estimate viscous damping ratio zeta & decay time tau from post-impact ring-down."""
    n = len(waveform)
    if n < 10 or fps <= 0:
        return None, None, None
    abs_w = np.abs(waveform.astype(np.float64))
    peak_idx = int(np.argmax(abs_w))
    if abs_w[peak_idx] < 1e-8:
        return None, None, None
    half_w = max(1, int(round(0.35 * (fps / max(0.5, dominant_hz or 2.0)))))
    env = np.empty(n, dtype=np.float64)
    for i in range(n):
        i0 = max(0, i - half_w)
        i1 = min(n, i + half_w + 1)
        env[i] = float(np.sqrt(np.mean(abs_w[i0:i1] ** 2)))
    search_end = min(n, peak_idx + half_w * 2 + 1)
    env_pk_idx = peak_idx + int(np.argmax(env[peak_idx:search_end])) if search_end > peak_idx else peak_idx
    env_pk = float(env[env_pk_idx])
    xs: list[float] = []
    ys: list[float] = []
    for i in range(env_pk_idx, n):
        if env[i] < env_pk * 0.08:
            break
        xs.append((i - env_pk_idx) / float(fps))
        ys.append(float(np.log(max(1e-9, env[i]))))
    if len(xs) < 4:
        return None, None, None
    slope, intercept = np.polyfit(np.asarray(xs), np.asarray(ys), 1)
    if slope >= -1e-4:
        return None, None, None
    sigma = float(-slope)
    tau = round(min(60.0, 1.0 / sigma), 3)
    zeta = (
        round(min(0.99, max(0.0005, sigma / (2.0 * np.pi * float(dominant_hz)))), 4)
        if dominant_hz and dominant_hz > 0.2
        else None
    )
    fit = [0.0] * n
    for i in range(env_pk_idx, n):
        dt = (i - env_pk_idx) / float(fps)
        fit[i] = round(float(np.exp(intercept - sigma * dt)), 5)
    return zeta, tau, fit


def _compute_pcg_optical_fusion(
    optical_wave: np.ndarray, pcg_envelope: list[float], fps: float
) -> tuple[float | None, float | None, float | None]:
    """Fuse cardiac PCG S1/S2 acoustic envelope with optical rPPG waveform for PTT & agreement."""
    n = min(len(optical_wave), len(pcg_envelope))
    if n < 16 or fps <= 4.0:
        return None, None, None
    f_lo = 0.65
    f_hi = min(3.2, float(fps) * 0.44)
    opt_bp = apply_temporal_filter(
        optical_wave[:n, None].astype(np.float32),
        fps=fps,
        f_low=f_lo,
        f_high=f_hi,
        filter_type="butterworth",
        axis=0,
    )[:, 0].astype(np.float64)
    pcg_bp = apply_temporal_filter(
        np.asarray(pcg_envelope[:n], dtype=np.float32)[:, None],
        fps=fps,
        f_low=f_lo,
        f_high=f_hi,
        filter_type="butterworth",
        axis=0,
    )[:, 0].astype(np.float64)

    n_fft = max(256, 1 << int(np.ceil(np.log2(n * 4))))
    hann = np.hanning(n)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / float(fps))
    in_cardiac = (freqs >= f_lo) & (freqs <= f_hi)
    pcg_bpm: float | None = None
    if np.any(in_cardiac):
        c_idx = np.flatnonzero(in_cardiac)
        mags = np.abs(np.fft.rfft(pcg_bp * hann, n=n_fft))
        pk = int(c_idx[int(np.argmax(mags[c_idx]))])
        if mags[pk] > 1e-8:
            pcg_bpm = round(float(freqs[pk]) * 60.0, 1)

    denom = float(np.linalg.norm(opt_bp) * np.linalg.norm(pcg_bp))
    if denom < 1e-9:
        return pcg_bpm, None, None
    lag_min = max(1, int(round(0.04 * fps)))
    lag_max = min(n // 3, max(lag_min + 1, int(round(0.42 * fps))))
    best_lag = lag_min
    best_corr = -1.0
    for lag in range(lag_min, lag_max + 1):
        corr = float(np.dot(opt_bp[lag:], pcg_bp[: n - lag])) / denom
        if corr > best_corr:
            best_corr = corr
            best_lag = lag
    ptt_ms = round((best_lag / float(fps)) * 1000.0, 1)
    agreement_pct = round(min(100.0, max(0.0, best_corr * 100.0)), 1)
    return pcg_bpm, ptt_ms, agreement_pct


def _estimate_hrv_rmssd(bp_sig: np.ndarray, fps: float, peak_hz: float | None) -> float | None:
    """Estimate HRV RMSSD (ms) from systolic pulse peaks inside physiological beats."""
    if len(bp_sig) < 12 or fps <= 0 or peak_hz is None or not (0.65 <= peak_hz <= 3.5):
        return None
    min_dist = max(2, int(round(0.32 * fps)))
    peaks, _ = signal.find_peaks(bp_sig.astype(np.float64), distance=min_dist, prominence=np.std(bp_sig) * 0.25)
    if len(peaks) < 3:
        return None
    ibis_ms = np.diff(peaks) * (1000.0 / float(fps))
    ibis_ms = ibis_ms[(ibis_ms >= 300.0) & (ibis_ms <= 1600.0)]
    if len(ibis_ms) < 2:
        return None
    rmssd = float(np.sqrt(np.mean(np.diff(ibis_ms) ** 2)))
    return round(min(250.0, rmssd), 1)


def _compute_probe_signals(
    stab_bgr_f32: np.ndarray,
    fps: float,
    ref_idx: int,
    orig_size: tuple[int, int],
    cfg: EVMConfig,
) -> list[dict] | None:
    """Compute bandpassed waveforms, amplitude (px & um), phase/xcorr lag, delay, and coherence for POIs."""
    if not cfg.probe_points:
        return None
    n_frames, h, w = stab_bgr_f32.shape[:3]
    if n_frames < 6:
        return None

    orig_w, orig_h = orig_size
    sx = float(w) / float(max(1, orig_w))
    sy = float(h) / float(max(1, orig_h))
    um_per_px = _calibration_to_um_per_px(cfg.calibration, sx, sy)

    axis_rad = (
        np.deg2rad(float(cfg.motion_axis_deg))
        if cfg.motion_axis_deg is not None
        else None
    )

    raw_probes: list[tuple[dict, float, float, np.ndarray]] = []
    for p in cfg.probe_points[:6]:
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

    n_fft = max(256, 1 << int(np.ceil(np.log2(n_frames * 4))))
    hann = np.hanning(n_frames)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / float(fps))
    in_band = (freqs >= cfg.f_low * 0.9) & (freqs <= cfg.f_high * 1.1)

    ref_sig = raw_probes[0][3]
    ref_norm = ref_sig - float(np.mean(ref_sig))
    ref_std = float(np.linalg.norm(ref_norm))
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

        peak_amp_px = float(max(np.percentile(np.abs(sig), 95), np.std(sig) * np.sqrt(2.0)))
        peak_amp_um = (
            round(peak_amp_px * um_per_px, 2) if (um_per_px is not None and cfg.mode == "motion") else None
        )

        phase_deg: float | None = 0.0
        delay_ms: float | None = 0.0
        coherence: float | None = 1.0
        xcorr_lag_ms: float | None = 0.0
        xcorr_peak: float | None = 1.0

        if idx > 0:
            if ref_freq > 0.05:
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

            sig_norm = sig - float(np.mean(sig))
            sig_std = float(np.linalg.norm(sig_norm))
            if ref_std > 1e-10 and sig_std > 1e-10:
                cc = signal.correlate(sig_norm, ref_norm, mode="full") / (sig_std * ref_std)
                lags = signal.correlation_lags(len(sig_norm), len(ref_norm), mode="full")
                max_lag_frames = max(2, int(round(fps * 0.5)))
                win_mask = np.abs(lags) <= max_lag_frames
                if np.any(win_mask):
                    sub_cc = cc[win_mask]
                    sub_lags = lags[win_mask]
                    best_i = int(np.argmax(sub_cc))
                    xcorr_peak = round(float(sub_cc[best_i]), 3)
                    xcorr_lag_ms = round(float(sub_lags[best_i]) * (1000.0 / float(fps)), 2)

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
                "xcorr_lag_ms": xcorr_lag_ms,
                "xcorr_peak": xcorr_peak,
            }
        )

    return results


def _compute_signal_analysis(
    target_bgr_f32: np.ndarray,
    stab_bgr_f32: np.ndarray,
    fps: float,
    ref_idx: int,
    orig_size: tuple[int, int],
    roi: tuple[int, int, int, int] | None,
    cfg: EVMConfig,
    audio_waveform: list[float] | None = None,
) -> dict | None:
    """Extract bandpassed 1D signal waveform, Welch PSD, orbits, vitals, spatial maps, and virtual sensors."""
    n_frames = len(target_bgr_f32)
    if n_frames < 2:
        return None

    rppg_used: Literal["pos", "chrom", "yiq"] | None = None
    skin_pct: float | None = None
    breathing_raw: np.ndarray | None = None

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
        breathing_raw = raw_1d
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
        breathing_raw = np.mean(rgb_means, axis=1).astype(np.float32)

    eff_fps = float(fps)
    vfr_resampled = False
    raw_for_bp = raw_1d.astype(np.float64)
    times_list = [round(float(t / eff_fps), 4) for t in range(n_frames)]
    if cfg.frame_timestamps and len(cfg.frame_timestamps) == n_frames:
        raw_res, uni_t, uni_fps, did_res = resample_vfr_1d(
            raw_for_bp, cfg.frame_timestamps, target_fps=eff_fps
        )
        if did_res:
            raw_for_bp = raw_res
            eff_fps = uni_fps
            vfr_resampled = True
            times_list = [round(float(tv), 4) for tv in uni_t]

    bp_1d = apply_temporal_filter(
        raw_for_bp[:, None].astype(np.float32),
        fps=eff_fps,
        f_low=cfg.f_low,
        f_high=cfg.f_high,
        filter_type="butterworth" if cfg.filter_type == "acceleration" else cfg.filter_type,
        axis=0,
    )[:, 0]

    # Zero-padded Hann-windowed FFT + Welch PSD
    n_fft = max(256, 1 << int(np.ceil(np.log2(max(8, n_frames) * 4))))
    hann = np.hanning(n_frames) if n_frames >= 4 else np.ones(n_frames)
    all_freqs = np.fft.rfftfreq(n_fft, d=1.0 / eff_fps)
    all_mags = np.abs(np.fft.rfft(bp_1d.astype(np.float64) * hann, n=n_fft))
    max_freq = min(0.5 * eff_fps, max(15.0, float(cfg.f_high) * 1.4))
    mask = (all_freqs > 0.0) & (all_freqs <= max_freq)
    freqs = all_freqs[mask]
    mags = all_mags[mask]

    w_freqs_raw, w_mags_raw = compute_welch_psd(bp_1d, fps=eff_fps)
    w_mask = (w_freqs_raw > 0.0) & (w_freqs_raw <= max_freq)
    w_freqs = w_freqs_raw[w_mask] if len(w_freqs_raw) > 0 else np.zeros(0)
    w_mags = w_mags_raw[w_mask] if len(w_mags_raw) > 0 else np.zeros(0)

    active_freqs = w_freqs if (cfg.spectrum_method == "welch" and len(w_freqs) > 2) else freqs
    active_mags = w_mags if (cfg.spectrum_method == "welch" and len(w_mags) > 2) else mags

    peak_freq_hz: float | None = None
    peak_bpm: float | None = None
    snr: float | None = None
    snr_db: float | None = None
    harmonics_hz: list[float] = []

    if len(active_freqs) > 0:
        in_band = (active_freqs >= cfg.f_low * 0.9) & (active_freqs <= cfg.f_high * 1.1)
        if np.any(in_band):
            band_indices = np.flatnonzero(in_band)
            peak_idx = int(band_indices[int(np.argmax(active_mags[band_indices]))])
        elif len(active_freqs) > 1:
            peak_idx = int(np.argmax(active_mags))
        else:
            peak_idx = 0

        peak_mag = float(active_mags[peak_idx])
        if peak_mag > 1e-8 and active_freqs[peak_idx] > 0.0:
            peak_freq_hz = round(float(active_freqs[peak_idx]), 2)
            peak_bpm = (
                round(peak_freq_hz * 60.0, 1)
                if (0.45 <= peak_freq_hz <= 3.5)
                else None
            )
            median_mag = float(np.median(active_mags))
            snr = round(peak_mag / max(1e-6, median_mag), 1)

            # True band-power SNR_dB = 10 log10(P_peak+-0.15 / (P_band - P_peak+-0.15))
            if np.any(in_band):
                sig_mask = np.abs(active_freqs - peak_freq_hz) <= 0.15
                p_all = float(np.sum(active_mags[in_band] ** 2))
                p_sig = float(np.sum(active_mags[in_band & sig_mask] ** 2))
                p_noise = max(1e-12, p_all - p_sig)
                snr_db = round(float(10.0 * np.log10(max(1e-12, p_sig) / p_noise)), 2)

            # Top-3 harmonics inside displayed range
            if len(active_mags) >= 5:
                h_idx, _ = signal.find_peaks(active_mags, distance=max(2, len(active_mags) // 25))
                if len(h_idx) > 0:
                    sorted_h = sorted(h_idx, key=lambda idx: float(active_mags[idx]), reverse=True)[:3]
                    harmonics_hz = [round(float(active_freqs[i]), 2) for i in sorted_h]

    # Dual-band breathing rate (0.15..0.45 Hz) + HRV RMSSD (if pulse detected)
    breathing_rpm: float | None = None
    if n_frames >= 16 and eff_fps > 2.0 and breathing_raw is not None:
        try:
            breath_bp = apply_temporal_filter(
                breathing_raw[:, None].astype(np.float32),
                fps=eff_fps,
                f_low=0.15,
                f_high=min(0.48, 0.45 * eff_fps),
                filter_type="butterworth",
                axis=0,
            )[:, 0]
            bfreqs = np.fft.rfftfreq(n_fft, d=1.0 / eff_fps)
            bmags = np.abs(np.fft.rfft(breath_bp.astype(np.float64) * hann, n=n_fft))
            bmask = (bfreqs >= 0.15) & (bfreqs <= 0.48)
            if np.any(bmask):
                b_idx = np.flatnonzero(bmask)
                b_pk = int(b_idx[int(np.argmax(bmags[b_idx]))])
                if bmags[b_pk] > np.median(bmags[b_idx]) * 1.4:
                    breathing_rpm = round(float(bfreqs[b_pk]) * 60.0, 1)
        except Exception:
            breathing_rpm = None

    hrv_rmssd_ms = _estimate_hrv_rmssd(bp_1d, fps=eff_fps, peak_hz=peak_freq_hz)

    # 2D X/Y Motion Orbit from center of ROI / frame
    orbit_dx: list[float] | None = None
    orbit_dy: list[float] | None = None
    if n_frames >= 8:
        _, fh, fw = stab_bgr_f32.shape[:3]
        if roi is not None:
            ocx = roi[0] + roi[2] * 0.5
            ocy = roi[1] + roi[3] * 0.5
        else:
            ocx = fw * 0.5
            ocy = fh * 0.5
        ou_x, ou_y = _track_probe_displacement_lk(stab_bgr_f32, ocx, ocy, ref_idx=ref_idx)
        ou_x_bp = apply_temporal_filter(
            ou_x[:, None].astype(np.float32),
            fps=eff_fps,
            f_low=cfg.f_low,
            f_high=cfg.f_high,
            filter_type="butterworth" if cfg.filter_type == "acceleration" else cfg.filter_type,
            axis=0,
        )[:, 0]
        ou_y_bp = apply_temporal_filter(
            ou_y[:, None].astype(np.float32),
            fps=eff_fps,
            f_low=cfg.f_low,
            f_high=cfg.f_high,
            filter_type="butterworth" if cfg.filter_type == "acceleration" else cfg.filter_type,
            axis=0,
        )[:, 0]
        orbit_dx = [round(float(v), 5) for v in ou_x_bp]
        orbit_dy = [round(float(v), 5) for v in ou_y_bp]

    spatial_maps, acoustic_grid, acoustic_pct = _compute_spatial_maps(
        stab_bgr_f32,
        ref_waveform=bp_1d,
        fps=eff_fps,
        f_low=cfg.f_low,
        f_high=cfg.f_high,
        audio_envelope=cfg.audio_envelope,
    )
    zeta_val: float | None = None
    tau_val: float | None = None
    ringdown_fit: list[float] | None = None
    if cfg.impact_analysis or (
        len(bp_1d) >= 24
        and float(np.max(np.abs(bp_1d))) > float(np.std(bp_1d)) * 3.5
        and float(np.std(bp_1d)) > 1e-7
    ):
        zeta_val, tau_val, ringdown_fit = _compute_ringdown_damping(bp_1d, eff_fps, peak_freq_hz)

    pcg_bpm: float | None = None
    ptt_ms: float | None = None
    pcg_agreement_pct: float | None = None
    if cfg.pcg_envelope is not None and len(cfg.pcg_envelope) == n_frames:
        pcg_bpm, ptt_ms, pcg_agreement_pct = _compute_pcg_optical_fusion(
            raw_1d.astype(np.float64), cfg.pcg_envelope, float(fps)
        )
    spectrogram = _compute_stft_spectrogram(
        bp_1d, fps=eff_fps, f_high=cfg.f_high, max_freq_show=max_freq
    )
    probe_signals = _compute_probe_signals(
        stab_bgr_f32, fps=eff_fps, ref_idx=ref_idx, orig_size=orig_size, cfg=cfg
    )

    anomaly_alerts: list[dict] = []
    if peak_bpm is not None and peak_bpm < 50.0:
        anomaly_alerts.append(
            {
                "level": "warning",
                "code": "low_bpm",
                "message": f"Detected pulse ({peak_bpm:.0f} BPM) is unusually low (<50 BPM); verify lighting and steady framing.",
            }
        )
    elif peak_bpm is not None and peak_bpm > 130.0:
        anomaly_alerts.append(
            {
                "level": "warning",
                "code": "high_bpm",
                "message": f"Detected pulse ({peak_bpm:.0f} BPM) is elevated (>130 BPM); check for motion harmonics.",
            }
        )
    if snr_db is not None and snr_db < 3.0:
        anomaly_alerts.append(
            {
                "level": "info",
                "code": "low_snr_db",
                "message": f"Low band-power SNR ({snr_db:.1f} dB < 3 dB); try tightening ROI or switching to Welch PSD.",
            }
        )

    final_audio = (
        audio_waveform
        if audio_waveform is not None and len(audio_waveform) == n_frames
        else [round(float(v), 6) for v in bp_1d]
    )

    return {
        "times": times_list,
        "waveform": [round(float(v), 6) for v in bp_1d],
        "freqs": [round(float(f), 3) for f in freqs],
        "magnitudes": [round(float(m), 4) for m in mags],
        "peak_freq_hz": peak_freq_hz,
        "peak_bpm": peak_bpm,
        "snr": snr,
        "snr_db": snr_db,
        "spectrum_method_used": cfg.spectrum_method,
        "welch_freqs": [round(float(f), 3) for f in w_freqs],
        "welch_magnitudes": [round(float(m), 4) for m in w_mags],
        "harmonics_hz": harmonics_hz,
        "audio_waveform": final_audio,
        "orbit_dx": orbit_dx,
        "orbit_dy": orbit_dy,
        "spatial_maps": spatial_maps,
        "breathing_rpm": breathing_rpm,
        "hrv_rmssd_ms": hrv_rmssd_ms,
        "anomaly_alerts": anomaly_alerts,
        "vfr_resampled": vfr_resampled,
        "spectrogram": spectrogram,
        "probe_signals": probe_signals,
        "rppg_method_used": rppg_used,
        "skin_pixel_pct": skin_pct,
        "acoustic_coherence_grid": acoustic_grid,
        "acoustic_coherence_pct": acoustic_pct,
        "audio_envelope": [round(float(v), 4) for v in cfg.audio_envelope]
        if cfg.audio_envelope is not None and len(cfg.audio_envelope) == n_frames
        else None,
        "pcg_envelope": [round(float(v), 4) for v in cfg.pcg_envelope]
        if cfg.pcg_envelope is not None and len(cfg.pcg_envelope) == n_frames
        else None,
        "damping_ratio_zeta": zeta_val,
        "decay_time_s": tau_val,
        "ringdown_fit": ringdown_fit,
        "pcg_bpm": pcg_bpm,
        "ptt_ms": ptt_ms,
        "pcg_agreement_pct": pcg_agreement_pct,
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
        roi=scaled_roi,
        cfg=cfg,
    )

    brush_weight_full: np.ndarray | None = None
    if cfg.brush_mask and cfg.brush_mask.get("data"):
        bw = int(cfg.brush_mask["width"])
        bh = int(cfg.brush_mask["height"])
        raw_m = np.asarray(cfg.brush_mask["data"], dtype=np.float32).reshape((bh, bw)) / 255.0
        resized_m = cv2.resize(raw_m, (w, h), interpolation=cv2.INTER_LINEAR)
        brush_weight_full = cv2.GaussianBlur(resized_m, (5, 5), 1.0)[..., None].astype(np.float32)

    skin_weight_full: np.ndarray | None = None
    if cfg.mode == "color" and cfg.apply_skin_mask_video:
        sm, _ = _compute_skin_mask_bgr_f32(clean_stab_f32[ref_idx])
        sm_f = cv2.GaussianBlur(sm.astype(np.float32), (7, 7), 1.5)[..., None]
        skin_weight_full = np.clip(sm_f, 0.0, 1.0)

    algo_label = (
        f"{cfg.mode}/{cfg.motion_algorithm}" if cfg.mode == "motion" else cfg.mode
    )
    report("filtering", 40.0, f"Running {algo_label} magnification ({cfg.filter_type})")

    audio_waveform: list[float] | None = None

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
        roi_delta, audio_waveform = _compute_delta_yiq(filter_roi_yiq, fps=effective_fps, cfg=cfg)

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

        if brush_weight_full is not None:
            roi_delta *= brush_weight_full[ry : ry + rh, rx : rx + rw][None, ...]
        if skin_weight_full is not None:
            roi_delta *= skin_weight_full[ry : ry + rh, rx : rx + rw][None, ...]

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
            roi_delta, audio_waveform = _compute_delta_yiq(roi_yiq, fps=effective_fps, cfg=cfg)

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
            delta_yiq, audio_waveform = _compute_delta_yiq(filter_yiq, fps=effective_fps, cfg=cfg)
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

        if brush_weight_full is not None:
            delta_yiq *= brush_weight_full[None, ...]
        if skin_weight_full is not None:
            delta_yiq *= skin_weight_full[None, ...]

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

    if audio_waveform and signal_analysis is not None:
        signal_analysis["audio_waveform"] = audio_waveform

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
