"""Unit tests for stabilization, ROI tracking, and inverse warping."""

import numpy as np

from app.core.stabilizer import (
    compute_motion_mse,
    compute_transforms,
    unwarp_frames,
    warp_frames,
)
from app.utils.synthetic_video import generate_synthetic_frames


def test_global_stabilization_reduces_mse_over_90_percent():
    frames, _ = generate_synthetic_frames(
        duration_sec=3.0,
        fps=30.0,
        width=320,
        height=240,
        signal_type="color",
        shake_amp=15.0,
        seed=42,
    )
    mse_before = compute_motion_mse(frames, crop_margin=24)
    transforms = compute_transforms(frames, roi=None, method="lk_affine")
    stabilized = warp_frames(frames, transforms)
    mse_after = compute_motion_mse(stabilized, crop_margin=24)

    assert len(transforms) == len(frames)
    assert mse_before > 20.0
    reduction = 1.0 - (mse_after / mse_before)
    assert reduction > 0.90, f"Expected >90% MSE reduction, got {reduction:.3%}"


def test_roi_stabilization_and_inverse_unwarp_roundtrip():
    frames, _ = generate_synthetic_frames(
        duration_sec=2.5,
        fps=30.0,
        width=320,
        height=240,
        signal_type="motion",
        shake_amp=12.0,
        seed=7,
    )
    roi = (80, 50, 160, 140)
    mse_before = compute_motion_mse(frames, crop_margin=24)
    transforms = compute_transforms(frames, roi=roi, method="lk_affine")
    stabilized = warp_frames(frames, transforms)
    mse_after = compute_motion_mse(stabilized, crop_margin=24)

    reduction = 1.0 - (mse_after / mse_before)
    assert reduction > 0.90, f"ROI stabilization MSE reduction too low: {reduction:.3%}"

    # Verify inverse warp recovers original interior alignment closely
    unwarped = unwarp_frames(stabilized, transforms)
    m = 28
    orig_int = frames[:, m:-m, m:-m].astype(np.float32)
    unw_int = unwarped[:, m:-m, m:-m].astype(np.float32)
    roundtrip_mse = float(np.mean((orig_int - unw_int) ** 2))
    assert roundtrip_mse < 25.0, f"Inverse warp drift too large: MSE={roundtrip_mse:.2f}"
