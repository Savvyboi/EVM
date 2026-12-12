"""End-to-end tests for Stabilized & Tracked EVM pipeline on shaky synthetic video."""

import numpy as np

from app.core.evm_pipeline import EVMConfig, run_evm_pipeline
from app.utils.synthetic_video import generate_synthetic_frames


def _band_amplitude_at_freq(signal_1d: np.ndarray, fps: float, target_hz: float) -> float:
    """Measure FFT magnitude nearest to target_hz after removing DC."""
    centered = signal_1d - np.mean(signal_1d)
    spec = np.abs(np.fft.rfft(centered))
    freqs = np.fft.rfftfreq(len(centered), d=1.0 / fps)
    idx = int(np.argmin(np.abs(freqs - target_hz)))
    return float(spec[idx])


def test_stabilized_color_magnification_amplifies_pulse_without_ghosting():
    frames, meta = generate_synthetic_frames(
        duration_sec=5.0,
        fps=30.0,
        width=320,
        height=240,
        signal_type="color",
        shake_amp=15.0,
        seed=42,
    )
    fps = meta["fps"]
    cfg = EVMConfig(
        mode="color",
        alpha=30.0,
        f_low=1.0,
        f_high=2.0,
        pyramid_levels=4,
        chrom_attenuation=1.0,
        filter_type="ideal",
        stabilize=True,
        tracking_mode="global",
        output_stabilized=True,
    )

    out_frames, metrics = run_evm_pipeline(frames, fps=fps, config=cfg)
    assert out_frames.shape == frames.shape
    assert metrics["stabilization_reduction_pct"] > 90.0

    # Measure 1.5 Hz red-channel amplitude inside the central circle (radius ~36)
    cx, cy = 160, 120
    in_red = np.mean(frames[:, cy - 15 : cy + 15, cx - 15 : cx + 15, 2], axis=(1, 2))
    out_red = np.mean(out_frames[:, cy - 15 : cy + 15, cx - 15 : cx + 15, 2], axis=(1, 2))

    in_amp = _band_amplitude_at_freq(in_red, fps, 1.5)
    out_amp = _band_amplitude_at_freq(out_red, fps, 1.5)
    assert out_amp > in_amp * 5.0, f"Color signal not amplified enough: {in_amp:.2f} -> {out_amp:.2f}"

    # Verify background outside circle remains stable (no heavy ghosting)
    bg_diff = out_frames[:, 35:55, 35:55].astype(np.float32) - out_frames[
        0:1, 35:55, 35:55
    ].astype(np.float32)
    bg_temporal_std = float(np.std(bg_diff))
    assert bg_temporal_std < 8.0, f"Background ghosting too high: std={bg_temporal_std:.2f}"


def test_stabilized_motion_magnification_amplifies_edge_vibration():
    frames, meta = generate_synthetic_frames(
        duration_sec=5.0,
        fps=30.0,
        width=320,
        height=240,
        signal_type="motion",
        shake_amp=15.0,
        seed=7,
    )
    fps = meta["fps"]
    cfg = EVMConfig(
        mode="motion",
        alpha=20.0,
        f_low=1.4,
        f_high=2.6,
        pyramid_levels=4,
        lambda_c=16.0,
        chrom_attenuation=0.1,
        filter_type="butterworth",
        stabilize=True,
        tracking_mode="roi_crop",
        output_stabilized=True,
        roi=(100, 60, 120, 120),
    )

    out_frames, metrics = run_evm_pipeline(frames, fps=fps, config=cfg)
    assert out_frames.shape == frames.shape
    assert metrics["stabilization_reduction_pct"] > 90.0

    # Sample intensity right on the circle boundary (x = 160 + 36 = 196, y = 120)
    in_edge = np.mean(frames[:, 116:124, 194:198, :], axis=(1, 2, 3))
    out_edge = np.mean(out_frames[:, 116:124, 194:198, :], axis=(1, 2, 3))

    in_amp = _band_amplitude_at_freq(in_edge, fps, 2.0)
    out_amp = _band_amplitude_at_freq(out_edge, fps, 2.0)
    assert out_amp > in_amp * 3.0, f"Motion signal not amplified enough: {in_amp:.2f} -> {out_amp:.2f}"


def test_unstabilized_output_mode_preserves_original_shake():
    frames, meta = generate_synthetic_frames(
        duration_sec=2.0,
        fps=30.0,
        width=320,
        height=240,
        signal_type="color",
        shake_amp=15.0,
        seed=11,
    )
    cfg = EVMConfig(
        mode="color",
        alpha=25.0,
        f_low=1.0,
        f_high=2.0,
        stabilize=True,
        output_stabilized=False,
    )
    out_frames, metrics = run_evm_pipeline(frames, fps=meta["fps"], config=cfg)
    assert out_frames.shape == frames.shape
    assert metrics["stabilization_reduction_pct"] > 90.0

    # Background pixels in unstabilized mode should track original shaky frames closely
    bg_mse = float(
        np.mean(
            (
                out_frames[:, 30:55, 30:55].astype(np.float32)
                - frames[:, 30:55, 30:55].astype(np.float32)
            )
            ** 2
        )
    )
    assert bg_mse < 12.0, f"Unstabilized background diverged from original frames: MSE={bg_mse:.2f}"


def test_moving_arm_object_track_amplifies_pulse_and_tracks_boxes():
    frames, meta = generate_synthetic_frames(
        duration_sec=5.0,
        fps=30.0,
        width=320,
        height=240,
        signal_type="moving_arm",
        shake_amp=15.0,
        seed=42,
    )
    fps = meta["fps"]
    roi = tuple(meta["arm_roi_frame0"])
    cfg = EVMConfig(
        mode="color",
        alpha=30.0,
        f_low=1.0,
        f_high=2.0,
        pyramid_levels=4,
        chrom_attenuation=1.0,
        filter_type="ideal",
        stabilize=True,
        tracking_mode="object_track",
        non_rigid_refinement=True,
        output_stabilized=True,
        roi=roi,
    )

    out_frames, metrics = run_evm_pipeline(frames, fps=fps, config=cfg)
    assert out_frames.shape == frames.shape
    assert metrics["stabilization_scope"] == "roi"
    assert metrics["stabilization_reduction_pct"] > 85.0

    tracked_boxes = metrics["tracked_boxes"]
    assert tracked_boxes is not None
    assert len(tracked_boxes) == len(frames)

    boxes = np.asarray(tracked_boxes, dtype=np.float64)
    gt_cx = 160.0 + np.asarray(meta["arm_tx"], dtype=np.float64)
    gt_cy = 120.0 + np.asarray(meta["arm_ty"], dtype=np.float64)
    assert float(np.max(np.abs(boxes[:, 0] - gt_cx))) < 2.5
    assert float(np.max(np.abs(boxes[:, 1] - gt_cy))) < 2.5

    # Sample red channel on the locked skin region right of the watchband (around x=175, y=120)
    # Compare against the input red-channel pulse sampled along the ground-truth moving arm center
    in_skin_red = np.array(
        [
            float(
                np.mean(
                    frames[
                        t,
                        int(round(gt_cy[t])) - 6 : int(round(gt_cy[t])) + 6,
                        int(round(gt_cx[t])) + 8 : int(round(gt_cx[t])) + 24,
                        2,
                    ]
                )
            )
            for t in range(len(frames))
        ]
    )
    out_skin_red = np.mean(out_frames[:, 114:126, 168:184, 2], axis=(1, 2))

    in_amp = _band_amplitude_at_freq(in_skin_red, fps, 1.5)
    out_amp = _band_amplitude_at_freq(out_skin_red, fps, 1.5)
    assert out_amp > in_amp * 4.0, (
        f"Moving-arm 1.5 Hz pulse not amplified enough: {in_amp:.2f} -> {out_amp:.2f}"
    )

    # Also verify unstabilized output preserves original background and unwarps delta onto moving arm
    cfg_unstab = EVMConfig(
        mode="color",
        alpha=30.0,
        f_low=1.0,
        f_high=2.0,
        pyramid_levels=4,
        chrom_attenuation=1.0,
        filter_type="ideal",
        stabilize=True,
        tracking_mode="object_track",
        non_rigid_refinement=True,
        output_stabilized=False,
        roi=roi,
    )
    out_unstab, _ = run_evm_pipeline(frames, fps=fps, config=cfg_unstab)
    bg_mse = float(
        np.mean(
            (
                out_unstab[:, 20:50, 20:50].astype(np.float32)
                - frames[:, 20:50, 20:50].astype(np.float32)
            )
            ** 2
        )
    )
    assert bg_mse < 2.0, f"Unstabilized background diverged: MSE={bg_mse:.2f}"
