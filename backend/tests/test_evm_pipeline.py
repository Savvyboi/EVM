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


def test_acceleration_magnification_ignores_large_linear_motion():
    """Video Acceleration Magnification magnifies micro-oscillation during linear sweep without tracking."""
    import cv2

    fps = 30.0
    n_frames = 90
    w, h = 160, 120
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

    frames = np.empty((n_frames, h, w, 3), dtype=np.uint8)
    for t in range(n_frames):
        time_s = t / fps
        # Smooth optical edge (~6 px) drifting linearly (+0.15 px/frame -> ~13.5 px) + 3.0 Hz +-0.2 px vibration
        cx = 60.0 + 0.15 * t + 0.2 * np.sin(2.0 * np.pi * 3.0 * time_s)
        dist = np.hypot(xx - cx, yy - 60.0)
        alpha = np.clip(18.0 - dist + 0.5, 0.0, 1.0)
        alpha = cv2.GaussianBlur(alpha.astype(np.float32), (0, 0), sigmaX=2.5, sigmaY=2.5)[..., None]
        val = 45.0 * (1.0 - alpha) + 215.0 * alpha
        frames[t] = np.clip(np.rint(np.repeat(val, 3, axis=-1)), 0, 255).astype(np.uint8)

    cfg = EVMConfig(
        mode="motion",
        motion_algorithm="acceleration",
        alpha=25.0,
        f_low=2.0,
        f_high=4.5,
        stabilize=False,
        deblock_denoise=False,
        reject_outlier_frames=False,
    )
    out_frames, metrics = run_evm_pipeline(frames, fps=fps, config=cfg)
    assert out_frames.shape == frames.shape

    def sample_subpixel_edge(vol: np.ndarray) -> np.ndarray:
        vals = np.empty(n_frames, dtype=np.float64)
        for t in range(n_frames):
            ex = 60.0 + 0.15 * t + 18.0
            x0 = int(np.floor(ex))
            fx = ex - x0
            s0 = np.mean(vol[t, 56:64, x0, :])
            s1 = np.mean(vol[t, 56:64, x0 + 1, :])
            vals[t] = (1.0 - fx) * s0 + fx * s1
        return vals

    in_edge = sample_subpixel_edge(frames)
    out_edge = sample_subpixel_edge(out_frames)
    assert _band_amplitude_at_freq(out_edge, fps, 3.0) > _band_amplitude_at_freq(in_edge, fps, 3.0) * 2.5
    assert metrics["signal_analysis"]["spectrogram"] is not None


def test_axial_riesz_projection_and_outlier_gating():
    """Verify directional lock isolates vertical vs horizontal vibration and gates glitched frames."""
    import cv2

    fps = 30.0
    n_frames = 90
    w, h = 160, 120
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

    frames = np.empty((n_frames, h, w, 3), dtype=np.uint8)
    for t in range(n_frames):
        time_s = t / fps
        # Smooth sub-pixel anti-aliased horizontal bar oscillating vertically at 2.5 Hz
        cy = 60.0 + 0.25 * np.sin(2.0 * np.pi * 2.5 * time_s)
        alpha_x = np.clip(30.5 - np.abs(xx - 80.0), 0.0, 1.0)
        alpha_y = np.clip(14.5 - np.abs(yy - cy), 0.0, 1.0)
        box = alpha_x * alpha_y
        blurred = cv2.GaussianBlur(box, (5, 5), 1.0)[..., None]
        val = 40.0 + 180.0 * blurred
        frames[t] = np.clip(np.rint(np.repeat(val, 3, axis=-1)), 0, 255).astype(np.uint8)

    # Inject a dark glitch frame at t=45
    frames_messy = frames.copy()
    frames_messy[45] = 0

    cfg_vert = EVMConfig(
        mode="motion",
        motion_algorithm="riesz",
        motion_axis_deg=90.0,
        alpha=20.0,
        f_low=1.5,
        f_high=3.5,
        stabilize=False,
        reject_outlier_frames=True,
    )
    out_vert, metrics = run_evm_pipeline(frames_messy, fps=fps, config=cfg_vert)
    assert 45 in metrics["flagged_frames"]
    assert metrics["quality_score"] < 100
    assert any(w_item["code"] == "outlier_frames" for w_item in metrics["quality_warnings"])
    assert float(np.mean(out_vert[45])) > 10.0

    # Compare added magnification delta along top horizontal edge for 90 deg (vertical) vs 0 deg (horizontal)
    out_90, _ = run_evm_pipeline(frames, fps=fps, config=EVMConfig(**{**cfg_vert.__dict__, "motion_axis_deg": 90.0}))
    out_0, _ = run_evm_pipeline(frames, fps=fps, config=EVMConfig(**{**cfg_vert.__dict__, "motion_axis_deg": 0.0}))
    delta_90 = np.mean(out_90[:, 44:48, 65:95, :].astype(np.float32) - frames[:, 44:48, 65:95, :].astype(np.float32), axis=(1, 2, 3))
    delta_0 = np.mean(out_0[:, 44:48, 65:95, :].astype(np.float32) - frames[:, 44:48, 65:95, :].astype(np.float32), axis=(1, 2, 3))
    assert _band_amplitude_at_freq(delta_90, fps, 2.5) > _band_amplitude_at_freq(delta_0, fps, 2.5) * 4.0


def test_pos_rppg_virtual_sensors_phase_lag_and_calibration():
    """Verify POS rPPG ignores brightness glare and two probes 180 deg apart report ~180 deg phase lag & um."""
    fps = 30.0
    n_frames = 90
    w, h = 160, 120
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

    frames = np.empty((n_frames, h, w, 3), dtype=np.uint8)
    for t in range(n_frames):
        time_s = t / fps
        # Moving specular brightness wave at 0.8 Hz + green-dominant pulse at 1.5 Hz on skin tone
        glare = 12.0 * np.sin(2.0 * np.pi * 0.8 * time_s)
        pulse_g = 3.5 * np.sin(2.0 * np.pi * 1.5 * time_s)
        # Base frame BGR (skin-toned ~ R=190, G=140, B=120)
        bg = np.stack(
            [
                np.full((h, w), 120.0 + glare, dtype=np.float32),
                np.full((h, w), 140.0 + glare + pulse_g, dtype=np.float32),
                np.full((h, w), 190.0 + glare, dtype=np.float32),
            ],
            axis=-1,
        )
        # Add two contrasting markers oscillating 180 degrees out of phase vertically at 2.0 Hz
        cy1 = 40.0 + 0.35 * np.sin(2.0 * np.pi * 2.0 * time_s)
        cy2 = 85.0 - 0.35 * np.sin(2.0 * np.pi * 2.0 * time_s)
        for cy_m in (cy1, cy2):
            d = np.hypot(xx - 80.0, yy - cy_m)
            a = np.clip(8.0 - d + 0.5, 0.0, 1.0)[..., None]
            bg = bg * (1.0 - a) + np.array([35.0, 40.0, 45.0], dtype=np.float32) * a
        frames[t] = np.clip(np.rint(bg), 0, 255).astype(np.uint8)

    # 1. Color POS rPPG check (1.5 Hz pulse = 90 BPM)
    _, color_metrics = run_evm_pipeline(
        frames,
        fps=fps,
        config=EVMConfig(
            mode="color",
            alpha=20.0,
            f_low=1.1,
            f_high=2.0,
            rppg_method="pos",
            skin_mask_only=True,
            stabilize=False,
        ),
    )
    sig_c = color_metrics["signal_analysis"]
    assert sig_c["rppg_method_used"] == "pos"
    assert sig_c["skin_pixel_pct"] > 50.0
    assert abs(sig_c["peak_freq_hz"] - 1.5) <= 0.15

    # 2. Motion virtual sensors check: P1 (80, 48) bottom edge of top dot vs P2 (80, 93) -> 180 deg out of phase
    _, motion_metrics = run_evm_pipeline(
        frames,
        fps=fps,
        config=EVMConfig(
            mode="motion",
            motion_algorithm="riesz",
            alpha=15.0,
            f_low=1.4,
            f_high=2.8,
            stabilize=False,
            probe_points=[
                {"id": "p1", "label": "P1", "x": 80.0, "y": 47.0},
                {"id": "p2", "label": "P2", "x": 80.0, "y": 92.0},
            ],
            calibration={"px_distance": 50.0, "real_mm": 10.0},
        ),
    )
    probes = motion_metrics["signal_analysis"]["probe_signals"]
    assert probes is not None and len(probes) == 2
    assert probes[0]["peak_amp_um"] is not None and probes[0]["peak_amp_um"] > 10.0
    assert abs(probes[1]["phase_deg"]) > 135.0
    assert probes[1]["coherence"] > 0.75
    assert probes[1]["xcorr_lag_ms"] is not None
    assert probes[1]["xcorr_peak"] is not None


def test_unified_roadmap_backend_features():
    """Verify Welch PSD, VFR resampling, acceleration filter, directional modes, alpha=-1, vitals, orbit & spatial maps."""
    from app.core.temporal_filter import apply_temporal_filter, compute_welch_psd, resample_vfr_1d

    fs = 30.0
    t_arr = np.arange(120, dtype=np.float64) / fs
    sig = np.sin(2.0 * np.pi * 2.1 * t_arr) + 0.1 * np.random.default_rng(7).normal(size=120)
    w_freqs, w_mags = compute_welch_psd(sig, fps=fs)
    assert len(w_freqs) > 10 and len(w_freqs) == len(w_mags)
    peak_w = w_freqs[int(np.argmax(w_mags))]
    assert abs(peak_w - 2.1) <= 0.35

    # Irregular timestamp resampling recovery
    irr_t = np.cumsum([0.0] + [0.024 if i % 2 == 0 else 0.048 for i in range(59)])
    irr_v = np.sin(2.0 * np.pi * 1.5 * irr_t)
    uni_v, uni_t, eff_fs, was_res = resample_vfr_1d(irr_v, irr_t)
    assert was_res is True
    assert len(uni_v) == len(uni_t)
    assert eff_fs > 15.0

    # Temporal acceleration filter runs cleanly
    vol = np.random.default_rng(1).normal(size=(48, 4, 4, 3)).astype(np.float32)
    filtered = apply_temporal_filter(vol, fps=fs, f_low=1.0, f_high=3.0, filter_type="acceleration")
    assert filtered.shape == vol.shape

    # Full pipeline with negative alpha attenuation, radial directional mode, welch, and brush mask
    frames, meta = generate_synthetic_frames(
        duration_sec=3.0,
        fps=30.0,
        width=160,
        height=120,
        signal_type="motion",
        shake_amp=0.0,
        seed=21,
    )
    in_edge = np.mean(frames[:, 56:64, 96:102, :].astype(np.float32), axis=(1, 2, 3))
    in_amp = _band_amplitude_at_freq(in_edge, meta["fps"], 2.0)

    out_att, metrics = run_evm_pipeline(
        frames,
        fps=meta["fps"],
        config=EVMConfig(
            mode="motion",
            motion_algorithm="riesz",
            directional_mode="radial",
            directional_sharpness=2.0,
            spectrum_method="welch",
            alpha=-1.0,
            f_low=1.5,
            f_high=2.5,
            stabilize=False,
            brush_mask={"width": 8, "height": 6, "data": [255] * 48},
        ),
    )
    out_edge = np.mean(out_att[:, 56:64, 96:102, :].astype(np.float32), axis=(1, 2, 3))
    assert _band_amplitude_at_freq(out_edge, meta["fps"], 2.0) < in_amp * 0.85

    sa = metrics["signal_analysis"]
    assert sa["spectrum_method_used"] == "welch"
    assert sa["welch_freqs"] is not None and len(sa["welch_freqs"]) > 4
    assert sa["orbit_dx"] is not None and len(sa["orbit_dx"]) == frames.shape[0]
    assert sa["orbit_dy"] is not None and len(sa["orbit_dy"]) == frames.shape[0]
    assert (
        sa["spatial_maps"] is not None
        and sa["spatial_maps"]["grid_w"] >= 12
        and len(sa["spatial_maps"]["dom_freq_hz"])
        == sa["spatial_maps"]["grid_w"] * sa["spatial_maps"]["grid_h"]
    )
    assert sa["audio_waveform"] is not None and len(sa["audio_waveform"]) == frames.shape[0]
    assert sa["snr_db"] is not None
    assert isinstance(sa["harmonics_hz"], list)


def test_acoustic_coherence_ringdown_and_pcg_fusion_backend():
    """Verify backend computes spatial acoustic coherence grid, ring-down damping, and PCG-optical PTT."""
    fps = 30.0
    n = 120
    frames, _ = generate_synthetic_frames(
        duration_sec=4.0,
        fps=fps,
        width=160,
        height=120,
        signal_type="motion",
        shake_amp=0.0,
        seed=31,
    )
    aud_env = [float(0.5 + 0.5 * np.sin(2.0 * np.pi * 2.0 * (t / fps))) for t in range(n)]
    pcg_env = [float(np.sin(2.0 * np.pi * 1.3 * (t / fps))) for t in range(n)]

    _, metrics = run_evm_pipeline(
        frames,
        fps=fps,
        config=EVMConfig(
            mode="motion",
            alpha=15.0,
            f_low=1.4,
            f_high=2.6,
            stabilize=False,
            audio_envelope=aud_env,
            pcg_envelope=pcg_env,
            impact_analysis=True,
        ),
    )
    sa = metrics["signal_analysis"]
    assert sa["acoustic_coherence_grid"] is not None
    assert len(sa["acoustic_coherence_grid"]) == sa["spatial_maps"]["grid_w"] * sa["spatial_maps"]["grid_h"]
    assert sa["acoustic_coherence_pct"] is not None
    assert sa["pcg_bpm"] is not None and abs(sa["pcg_bpm"] - 78.0) <= 10.0
    assert sa["ptt_ms"] is not None and 35.0 <= sa["ptt_ms"] <= 430.0


