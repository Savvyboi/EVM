"""Tests for synthetic shaky video generator and video I/O."""

from pathlib import Path

import cv2
import numpy as np

from app.core.video_io import probe_video, read_video_frames
from app.utils.synthetic_video import generate_synthetic_frames, save_synthetic_video


def test_synthetic_frames_dimensions_and_signal():
    frames, meta = generate_synthetic_frames(
        duration_sec=5.0,
        fps=30.0,
        width=320,
        height=240,
        signal_type="color",
        shake_amp=15.0,
    )
    assert frames.shape == (150, 240, 320, 3)
    assert frames.dtype == np.uint8
    assert meta["fps"] == 30.0
    assert meta["frame_count"] == 150
    assert meta["signal_freq_hz"] == 1.5
    assert max(abs(x) for x in meta["shake_x"]) >= 14.9
    assert max(abs(y) for y in meta["shake_y"]) >= 14.9


def test_save_synthetic_video_h264_roundtrip(tmp_path: Path):
    out_mp4 = tmp_path / "synthetic_motion.mp4"
    meta = save_synthetic_video(
        out_mp4,
        duration_sec=2.0,
        fps=30.0,
        width=320,
        height=240,
        signal_type="motion",
        shake_amp=12.0,
    )
    assert out_mp4.exists()
    assert out_mp4.stat().st_size > 10_000
    assert meta["signal_freq_hz"] == 2.0

    info = probe_video(out_mp4)
    assert info["width"] == 320
    assert info["height"] == 240
    assert abs(info["fps"] - 30.0) < 0.1
    assert info["frame_count"] == 60

    decoded, fps, orig_size = read_video_frames(out_mp4)
    assert decoded.shape == (60, 240, 320, 3)
    assert orig_size == (320, 240)
    assert abs(fps - 30.0) < 0.1
