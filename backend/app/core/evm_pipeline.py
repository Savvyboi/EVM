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
    compute_transforms,
    unwarp_frames,
    warp_frames,
)
from app.core.temporal_filter import apply_temporal_filter
from app.core.video_io import bgr_to_yiq, yiq_to_bgr, yiq_to_rgb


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
    tracking_mode: Literal["global", "roi_crop"] = "global"
    output_stabilized: bool = True
    roi: tuple[int, int, int, int] | None = None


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
    """Compute amplified YIQ motion magnification delta via Laplacian pyramid."""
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

    delta_volumes: list[np.ndarray] = []
    for l_idx in range(eff_levels - 1):
        step_from_coarsest = (eff_levels - 2) - l_idx
        lambda_l = lambda_max / (2.0**step_from_coarsest)
        alpha_eff = float(
            np.clip(lambda_l / (8.0 * max(1e-6, delta_param)) - 1.0, 0.0, cfg.alpha)
        )
        if alpha_eff <= 1e-6:
            delta_volumes.append(np.zeros_like(pyr_volumes[l_idx]))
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
            delta_volumes.append(filtered)

    # Zero out coarsest DC residual so global brightness/color is preserved
    delta_volumes.append(np.zeros_like(pyr_volumes[-1]))

    delta_yiq = np.empty((n_frames, h, w, 3), dtype=np.float32)
    for t in range(n_frames):
        frame_pyr = [delta_volumes[l_idx][t] for l_idx in range(eff_levels)]
        delta_yiq[t] = collapse_laplacian_pyramid(frame_pyr)
    return delta_yiq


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
    scaled_roi = scale_and_clamp_roi(
        cfg.roi,
        orig_size=orig_size or (w, h),
        proc_size=(w, h),
    )

    def report(stage: str, pct: float, msg: str) -> None:
        if progress_cb:
            progress_cb(stage, pct, msg)

    mse_before: float | None = None
    mse_after: float | None = None
    reduction_pct: float | None = None
    transforms: list[np.ndarray] | None = None

    if cfg.stabilize:
        report("stabilizing", 15.0, "Tracking motion and computing stabilization transforms")
        mse_before = compute_motion_mse(frames_bgr)
        transforms = compute_transforms(
            frames_bgr,
            roi=scaled_roi,
            method="lk_affine",
            progress_cb=lambda frac: report(
                "stabilizing", 15.0 + 20.0 * frac, "Tracking keypoints across frames"
            ),
        )
        stab_bgr = warp_frames(frames_bgr, transforms, border_mode=cv2.BORDER_REPLICATE)
        mse_after = compute_motion_mse(stab_bgr)
        if mse_before > 1e-9:
            reduction_pct = round(max(0.0, (1.0 - mse_after / mse_before) * 100.0), 2)
        else:
            reduction_pct = 0.0
    else:
        stab_bgr = frames_bgr

    report("filtering", 40.0, f"Running {cfg.mode} magnification ({cfg.filter_type})")
    stab_yiq = bgr_to_yiq(stab_bgr)

    if cfg.tracking_mode == "roi_crop" and scaled_roi is not None:
        rx, ry, rw, rh = scaled_roi
        roi_yiq = stab_yiq[:, ry : ry + rh, rx : rx + rw, :]
        if cfg.mode == "color":
            roi_delta = _compute_color_delta_yiq(roi_yiq, fps=fps, cfg=cfg)
        else:
            roi_delta = _compute_motion_delta_yiq(roi_yiq, fps=fps, cfg=cfg)
        feather = _feather_mask(rh, rw, feather_px=8)
        delta_yiq = np.zeros_like(stab_yiq)
        delta_yiq[:, ry : ry + rh, rx : rx + rw, :] = roi_delta * feather
    else:
        if cfg.mode == "color":
            delta_yiq = _compute_color_delta_yiq(stab_yiq, fps=fps, cfg=cfg)
        else:
            delta_yiq = _compute_motion_delta_yiq(stab_yiq, fps=fps, cfg=cfg)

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
        orig_f32 = frames_bgr.astype(np.float32) / 255.0
        out_bgr = np.rint(np.clip(orig_f32 + unwarped_delta, 0.0, 1.0) * 255.0).astype(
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
    }
    return out_bgr, metrics
