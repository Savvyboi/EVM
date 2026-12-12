"""Unit tests for stabilization, ROI tracking, and inverse warping."""

import numpy as np

from app.core.stabilizer import (
    compute_motion_mse,
    compute_object_transforms,
    compute_transforms,
    correct_rolling_shutter_strips,
    refine_non_rigid_roi,
    unwarp_frames,
    unwarp_non_rigid_delta,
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


def test_moving_arm_object_stabilization_reduces_roi_mse_over_85_percent():
    frames, meta = generate_synthetic_frames(
        duration_sec=5.0,
        fps=30.0,
        width=320,
        height=240,
        signal_type="moving_arm",
        shake_amp=15.0,
        seed=42,
    )
    roi = tuple(meta["arm_roi_frame0"])
    mse_before = compute_motion_mse(frames, roi=roi)

    transforms, tracked_boxes = compute_object_transforms(frames, roi=roi)
    stabilized = warp_frames(frames, transforms)
    mse_after_rigid = compute_motion_mse(stabilized, roi=roi)

    rx, ry, rw, rh = roi
    refined_roi, flows = refine_non_rigid_roi(stabilized[:, ry : ry + rh, rx : rx + rw])
    mse_after_refined = compute_motion_mse(refined_roi, roi=(0, 0, rw, rh))

    assert len(transforms) == len(frames)
    assert len(tracked_boxes) == len(frames)
    assert len(flows) == len(frames)

    rigid_reduction = 1.0 - (mse_after_rigid / mse_before)
    refined_reduction = 1.0 - (mse_after_refined / mse_before)
    assert rigid_reduction > 0.85, (
        f"Expected >85% moving-arm ROI MSE reduction, got {rigid_reduction:.3%}"
    )
    assert refined_reduction > 0.85, (
        f"Expected >85% non-rigid refined ROI MSE reduction, got {refined_reduction:.3%}"
    )

    # Verify tracked_boxes accurately follow arm translation & rotation
    boxes = np.asarray(tracked_boxes, dtype=np.float64)
    gt_cx = 160.0 + np.asarray(meta["arm_tx"], dtype=np.float64)
    gt_cy = 120.0 + np.asarray(meta["arm_ty"], dtype=np.float64)
    gt_rot = np.asarray(meta["arm_rot_rad"], dtype=np.float64)
    assert float(np.max(np.abs(boxes[:, 0] - gt_cx))) < 2.5
    assert float(np.max(np.abs(boxes[:, 1] - gt_cy))) < 2.5
    assert float(np.max(np.abs(boxes[:, 4] - gt_rot))) < 0.05

    # Verify unwarp_non_rigid_delta shape and zero-at-frame0 behavior
    dummy_delta = np.ones((len(frames), rh, rw, 3), dtype=np.float32) * 0.1
    unwarped_delta = unwarp_non_rigid_delta(dummy_delta, flows)
    assert unwarped_delta.shape == dummy_delta.shape
    assert np.allclose(unwarped_delta[0], dummy_delta[0])


def test_rolling_shutter_strip_correction_reduces_row_wobble():
    import cv2

    h, w, n_frames = 120, 160, 18
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    base = (
        0.5
        + 0.25 * np.sin(xx * 0.14) * np.cos(yy * 0.12)
        + 0.18 * np.sin((xx + yy) * 0.18)
    ).astype(np.float32)
    base_rgb = np.repeat(base[..., None], 3, axis=-1)

    grid_x, grid_y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    wobbled = np.empty((n_frames, h, w, 3), dtype=np.float32)
    wobbled[0] = base_rgb
    for t in range(1, n_frames):
        # Row-dependent horizontal shear wobble (+-4.5 px top to bottom)
        shear = (4.5 * np.sin(t * 0.8) * ((yy / max(1, h - 1)) - 0.5)).astype(np.float32)
        wobbled[t] = cv2.remap(
            base_rgb,
            grid_x + shear,
            grid_y,
            interpolation=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REPLICATE,
        )

    mse_before = compute_motion_mse(wobbled, crop_margin=16)
    corrected = correct_rolling_shutter_strips(wobbled, ref_idx=0, num_strips=4, max_shift_px=7.0)
    mse_after = compute_motion_mse(corrected, crop_margin=16)
    assert mse_before > 8.0
    assert mse_after < mse_before * 0.25, f"Rolling shutter MSE reduction too low: {mse_before:.2f} -> {mse_after:.2f}"
