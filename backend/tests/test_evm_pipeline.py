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


def test_riesz_phase_magnification():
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
        motion_algorithm="riesz",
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
    assert out_amp > in_amp * 3.0, (
        f"Riesz motion signal not amplified enough: {in_amp:.2f} -> {out_amp:.2f}"
    )


def test_band_split_preserves_rigid_tremor():
    import cv2

    fps = 30.0
    duration_sec = 4.0
    n_frames = int(round(fps * duration_sec))
    width, height = 320, 240
    times = np.arange(n_frames, dtype=np.float64) / fps

    # 0.25 Hz +-25 px macro swing + 2.5 Hz +-0.6 px rigid tremor
    macro_dx = 25.0 * np.sin(2.0 * np.pi * 0.25 * times)
    tremor_dx = 0.6 * np.sin(2.0 * np.pi * 2.5 * times)
    total_dx = macro_dx + tremor_dx

    rng = np.random.default_rng(101)
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)

    # Textured background
    bg_noise = cv2.GaussianBlur(
        rng.normal(0.0, 12.0, size=(height, width)).astype(np.float32), (5, 5), 1.0
    )
    bg_base = 85.0 + 10.0 * np.sin(xx * 0.12) * np.cos(yy * 0.12) + bg_noise
    bg_frame = np.stack(
        [
            np.clip(bg_base - 6.0, 20.0, 230.0),
            np.clip(bg_base + 2.0, 20.0, 230.0),
            np.clip(bg_base + 8.0, 20.0, 230.0),
        ],
        axis=-1,
    ).astype(np.float32)

    cx0, cy0 = 160.0, 120.0
    arm_w, arm_h = 96.0, 40.0
    half_seg = (arm_w - arm_h) * 0.5
    r0 = arm_h * 0.5

    frames = np.empty((n_frames, height, width, 3), dtype=np.uint8)
    for t in range(n_frames):
        cx_t = np.float32(cx0 + total_dx[t])
        cy_t = np.float32(cy0)
        u = xx - cx_t
        v = yy - cy_t
        u_clamped = np.clip(u, -half_seg, half_seg)
        dist = np.sqrt((u - u_clamped) ** 2 + v * v)
        alpha_t = np.clip(r0 - dist + 0.5, 0.0, 1.0)[..., None]

        # Smooth realistic skin texture + watchband strap for crisp LK tracking
        tex = (
            22.0 * np.sin(u * 0.22) * np.cos(v * 0.22)
            + 14.0 * np.cos((u + v) * 0.20)
        )
        arm_bgr = np.stack(
            [
                np.clip(125.0 + tex, 20.0, 240.0),
                np.clip(155.0 + tex, 20.0, 240.0),
                np.clip(200.0 + tex, 20.0, 240.0),
            ],
            axis=-1,
        )
        band_w = (
            0.5 * (1.0 + np.tanh((u + 27.0) * 1.4))
            * 0.5 * (1.0 + np.tanh((-14.0 - u) * 1.4))
        )[..., None]
        arm_bgr = arm_bgr * (1.0 - band_w) + np.array([48.0, 52.0, 62.0], dtype=np.float32) * band_w
        frame_f = bg_frame * (1.0 - alpha_t) + arm_bgr * alpha_t
        frames[t] = np.clip(np.rint(frame_f), 0, 255).astype(np.uint8)

    pad = 6
    roi = (
        int(cx0 - arm_w * 0.5 - pad),
        int(cy0 - arm_h * 0.5 - pad),
        int(arm_w + 2 * pad),
        int(arm_h + 2 * pad),
    )
    cfg = EVMConfig(
        mode="motion",
        motion_algorithm="riesz",
        alpha=20.0,
        f_low=1.5,
        f_high=3.5,
        pyramid_levels=4,
        lambda_c=16.0,
        chrom_attenuation=0.0,
        filter_type="ideal",
        stabilize=True,
        tracking_mode="object_track",
        band_split_stabilization=True,
        non_rigid_refinement=True,
        output_stabilized=True,
        roi=roi,
    )

    out_frames, metrics = run_evm_pipeline(frames, fps=fps, config=cfg)
    assert out_frames.shape == frames.shape
    assert metrics["stabilization_reduction_pct"] > 85.0, (
        f"Macro swing reduction too low: {metrics['stabilization_reduction_pct']}%"
    )

    # Compare 2.5 Hz rigid tremor on the stabilized arm texture (macro swing removed)
    macro_only_tex = np.empty(n_frames, dtype=np.float64)
    for t in range(n_frames):
        M_macro = np.array([[1.0, 0.0, -macro_dx[t]], [0.0, 1.0, 0.0]], dtype=np.float64)
        stab_t = cv2.warpAffine(frames[t], M_macro, (width, height), flags=cv2.INTER_CUBIC)
        macro_only_tex[t] = float(np.mean(stab_t[116:124, 166:170, :]))

    out_tex = np.mean(out_frames[:, 116:124, 166:170, :], axis=(1, 2, 3))
    in_tremor_amp = _band_amplitude_at_freq(macro_only_tex, fps, 2.5)
    out_tremor_amp = _band_amplitude_at_freq(out_tex, fps, 2.5)
    assert out_tremor_amp > in_tremor_amp * 3.5, (
        f"2.5 Hz rigid tremor not amplified enough: {in_tremor_amp:.2f} -> {out_tremor_amp:.2f}"
    )


def test_signal_analysis_peak_bpm_and_reference_frame():
    frames, meta = generate_synthetic_frames(
        duration_sec=4.0,
        fps=30.0,
        width=320,
        height=240,
        signal_type="color",
        shake_amp=15.0,
        seed=42,
    )
    fps = meta["fps"]
    ref_idx = 15
    cfg = EVMConfig(
        mode="color",
        alpha=25.0,
        f_low=1.0,
        f_high=2.0,
        pyramid_levels=4,
        chrom_attenuation=1.0,
        filter_type="ideal",
        stabilize=True,
        tracking_mode="global",
        output_stabilized=True,
        reference_frame=ref_idx,
    )

    out_frames, metrics = run_evm_pipeline(frames, fps=fps, config=cfg)
    assert out_frames.shape == frames.shape
    assert metrics["stabilization_reduction_pct"] > 90.0

    # Background in frame ref_idx should remain aligned with original frames[ref_idx]
    bg_ref_mse = float(
        np.mean(
            (
                out_frames[ref_idx, 30:55, 30:55].astype(np.float32)
                - frames[ref_idx, 30:55, 30:55].astype(np.float32)
            )
            ** 2
        )
    )
    assert bg_ref_mse < 4.0, f"Reference frame {ref_idx} background shifted: MSE={bg_ref_mse:.2f}"

    sig = metrics["signal_analysis"]
    assert sig is not None
    assert len(sig["times"]) == len(frames)
    assert len(sig["waveform"]) == len(frames)
    assert len(sig["freqs"]) == len(sig["magnitudes"]) > 0
    assert sig["peak_freq_hz"] is not None
    assert abs(sig["peak_freq_hz"] - 1.5) <= 0.15
    assert sig["peak_bpm"] is not None
    assert abs(sig["peak_bpm"] - 90.0) <= 10.0
    assert sig["snr"] is not None and sig["snr"] > 2.0
