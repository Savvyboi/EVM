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
    refine_non_rigid_roi,
    smooth_transforms_band_split,
    unwarp_frames,
    unwarp_non_rigid_delta,
    warp_frames,
)
from app.core.temporal_filter import apply_temporal_filter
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
    motion_algorithm: Literal["riesz", "linear"] = "riesz"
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
        for t in range(n_frames):
            It = lvl_vol[t]
            R1 = cv2.filter2D(It, cv2.CV_32F, kx, borderType=cv2.BORDER_REPLICATE)
            R2 = cv2.filter2D(It, cv2.CV_32F, ky, borderType=cv2.BORDER_REPLICATE)
            At = A_vol[t]
            den = cv2.GaussianBlur(At, (0, 0), sigmaX=1.5, sigmaY=1.5) + eps_small
            d1 = (cv2.GaussianBlur(d_psi1[t] * At, (0, 0), sigmaX=1.5, sigmaY=1.5) / den) * alpha_f
            d2 = (cv2.GaussianBlur(d_psi2[t] * At, (0, 0), sigmaX=1.5, sigmaY=1.5) / den) * alpha_f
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


def _compute_delta_yiq(
    frames_yiq: np.ndarray,
    fps: float,
    cfg: EVMConfig,
) -> np.ndarray:
    """Dispatch to color, Riesz phase-based motion, or linear motion magnification."""
    if cfg.mode == "color":
        return _compute_color_delta_yiq(frames_yiq, fps=fps, cfg=cfg)
    if cfg.motion_algorithm == "linear":
        return _compute_motion_delta_yiq(frames_yiq, fps=fps, cfg=cfg)
    return _compute_riesz_motion_delta_yiq(frames_yiq, fps=fps, cfg=cfg)


def _compute_signal_analysis(
    target_bgr_f32: np.ndarray,
    fps: float,
    cfg: EVMConfig,
) -> dict | None:
    """Extract bandpassed 1D signal waveform and FFT magnitude spectrum from target region."""
    n_frames = len(target_bgr_f32)
    if n_frames < 2:
        return None

    if cfg.mode == "motion":
        raw_1d = np.mean(
            0.114 * target_bgr_f32[..., 0]
            + 0.587 * target_bgr_f32[..., 1]
            + 0.299 * target_bgr_f32[..., 2],
            axis=(1, 2),
        ).astype(np.float32)
    else:
        raw_1d = np.mean(
            -0.322 * target_bgr_f32[..., 0]
            - 0.274 * target_bgr_f32[..., 1]
            + 0.596 * target_bgr_f32[..., 2],
            axis=(1, 2),
        ).astype(np.float32)

    bp_1d = apply_temporal_filter(
        raw_1d[:, None],
        fps=fps,
        f_low=cfg.f_low,
        f_high=cfg.f_high,
        filter_type=cfg.filter_type,
        axis=0,
    )[:, 0]

    all_freqs = np.fft.rfftfreq(n_frames, d=1.0 / float(fps))
    all_mags = np.abs(np.fft.rfft(bp_1d))
    max_freq = min(0.5 * float(fps), 15.0)
    mask = all_freqs <= max_freq
    freqs = all_freqs[mask]
    mags = all_mags[mask]

    peak_freq_hz: float | None = None
    peak_bpm: float | None = None
    snr: float | None = None

    if len(freqs) > 0:
        in_band = (freqs >= cfg.f_low) & (freqs <= cfg.f_high)
        if np.any(in_band):
            band_indices = np.flatnonzero(in_band)
            peak_idx = int(band_indices[int(np.argmax(mags[band_indices]))])
        elif len(freqs) > 1:
            peak_idx = 1 + int(np.argmax(mags[1:]))
        else:
            peak_idx = 0

        peak_mag = float(mags[peak_idx])
        if peak_mag > 1e-8 and freqs[peak_idx] > 0.0:
            peak_freq_hz = round(float(freqs[peak_idx]), 4)
            peak_bpm = (
                round(peak_freq_hz * 60.0, 1)
                if (0.45 <= peak_freq_hz <= 3.5)
                else None
            )
            median_mag = float(np.median(mags))
            snr = round(peak_mag / max(1e-6, median_mag), 2)

    return {
        "times": [round(float(t / fps), 4) for t in range(n_frames)],
        "waveform": [round(float(v), 6) for v in bp_1d],
        "freqs": [round(float(f), 4) for f in freqs],
        "magnitudes": [round(float(m), 6) for m in mags],
        "peak_freq_hz": peak_freq_hz,
        "peak_bpm": peak_bpm,
        "snr": snr,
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

    n_frames, h, w, _ = frames_bgr.shape
    ref_idx = max(0, min(n_frames - 1, int(cfg.reference_frame)))
    scaled_roi = scale_and_clamp_roi(
        cfg.roi,
        orig_size=orig_size or (w, h),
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
                    fps=fps,
                    f_low=cfg.f_low,
                    pivot=(rx + rw * 0.5, ry + rh * 0.5),
                )
            stab_f32 = warp_frames(
                frames_f32, transforms, border_mode=cv2.BORDER_REPLICATE, clip_01=True
            )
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
                    fps=fps,
                    f_low=cfg.f_low,
                    pivot=pivot,
                )
            stab_f32 = warp_frames(
                frames_f32, transforms, border_mode=cv2.BORDER_REPLICATE, clip_01=True
            )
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
    signal_analysis = _compute_signal_analysis(analysis_target, fps=fps, cfg=cfg)

    algo_label = (
        f"{cfg.mode}/{cfg.motion_algorithm}" if cfg.mode == "motion" else cfg.mode
    )
    report("filtering", 40.0, f"Running {algo_label} magnification ({cfg.filter_type})")

    if effective_mode == "object_track" and scaled_roi is not None and transforms is not None:
        rx, ry, rw, rh = scaled_roi
        target_roi_f32 = (
            refined_roi_f32
            if refined_roi_f32 is not None
            else stab_f32[:, ry : ry + rh, rx : rx + rw, :]
        )
        roi_yiq = bgr_to_yiq(target_roi_f32)
        roi_delta = _compute_delta_yiq(roi_yiq, fps=fps, cfg=cfg)

        if cfg.mode == "color" and cfg.compensate_exposure:
            outside_mask = np.ones((h, w), dtype=bool)
            outside_mask[ry : ry + rh, rx : rx + rw] = False
            if np.any(outside_mask):
                bg_bgr_mean = np.mean(stab_f32[:, outside_mask, :], axis=1)
                bg_yiq_mean = rgb_to_yiq(bg_bgr_mean[:, ::-1])
                bg_bp = apply_temporal_filter(
                    bg_yiq_mean,
                    fps=fps,
                    f_low=cfg.f_low,
                    f_high=cfg.f_high,
                    filter_type=cfg.filter_type,
                    axis=0,
                )
                bg_bp[:, 0] *= float(cfg.alpha)
                bg_bp[:, 1:] *= float(cfg.alpha) * float(cfg.chrom_attenuation)
                roi_delta -= bg_bp[:, None, None, :]

        feather = _elliptical_foreground_mask(target_roi_f32[ref_idx], feather_px=6)

        report("filtering", 75.0, "Compositing magnified signal")
        if cfg.output_stabilized:
            roi_mag_f32 = np.clip(yiq_to_rgb(roi_yiq + roi_delta)[..., ::-1], 0.0, 1.0)
            stab_roi_f32 = stab_f32[:, ry : ry + rh, rx : rx + rw, :]
            blended_roi_f32 = stab_roi_f32 * (1.0 - feather) + roi_mag_f32 * feather
            out_f32 = stab_f32.copy()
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
        stab_yiq = bgr_to_yiq(stab_f32)

        if effective_mode == "roi_crop" and scaled_roi is not None:
            rx, ry, rw, rh = scaled_roi
            roi_yiq = stab_yiq[:, ry : ry + rh, rx : rx + rw, :]
            roi_delta = _compute_delta_yiq(roi_yiq, fps=fps, cfg=cfg)

            if cfg.mode == "color" and cfg.compensate_exposure:
                outside_mask = np.ones((h, w), dtype=bool)
                outside_mask[ry : ry + rh, rx : rx + rw] = False
                if np.any(outside_mask):
                    bg_yiq_mean = np.mean(stab_yiq[:, outside_mask, :], axis=1)
                    bg_bp = apply_temporal_filter(
                        bg_yiq_mean,
                        fps=fps,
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
            delta_yiq = _compute_delta_yiq(stab_yiq, fps=fps, cfg=cfg)
            if cfg.mode == "color" and cfg.compensate_exposure and scaled_roi is not None:
                rx, ry, rw, rh = scaled_roi
                outside_mask = np.ones((h, w), dtype=bool)
                outside_mask[ry : ry + rh, rx : rx + rw] = False
                if np.any(outside_mask):
                    bg_delta_mean = np.mean(delta_yiq[:, outside_mask, :], axis=1)
                    delta_yiq[:, ry : ry + rh, rx : rx + rw, :] -= bg_delta_mean[
                        :, None, None, :
                    ]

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
        "stabilization_mse_before": round(mse_before, 4) if mse_before is not None else None,
        "stabilization_mse_after": round(mse_after, 4) if mse_after is not None else None,
        "stabilization_reduction_pct": reduction_pct,
        "stabilization_scope": stabilization_scope,
        "tracked_boxes": tracked_boxes,
        "signal_analysis": signal_analysis,
    }
    return out_bgr, metrics
