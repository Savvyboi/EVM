"""Unit tests for spatial pyramids, temporal filters, and color conversions."""

import numpy as np
import pytest

from app.core.pyramids import (
    build_gaussian_pyramid,
    build_laplacian_pyramid,
    collapse_laplacian_pyramid,
    upsample_level_to_shape,
)
from app.core.temporal_filter import butterworth_bandpass_filter, ideal_bandpass_filter
from app.core.video_io import bgr_to_yiq, rgb_to_yiq, yiq_to_bgr, yiq_to_rgb


@pytest.mark.parametrize("shape", [(240, 320, 3), (237, 319, 3)])
def test_laplacian_pyramid_reconstruction_accuracy(shape):
    rng = np.random.default_rng(123)
    frame = rng.uniform(0.0, 1.0, size=shape).astype(np.float32)

    pyr = build_laplacian_pyramid(frame, levels=4)
    reconstructed = collapse_laplacian_pyramid(pyr)

    max_err = float(np.max(np.abs(frame - reconstructed)))
    assert max_err < 1e-4, f"Laplacian reconstruction error too high: {max_err}"


def test_gaussian_pyramid_and_upsample_shape():
    frame = np.zeros((240, 320, 3), dtype=np.float32)
    gauss = build_gaussian_pyramid(frame, levels=4)
    assert len(gauss) == 4
    assert gauss[0].shape == (240, 320, 3)
    assert gauss[-1].shape == (30, 40, 3)

    shapes = [(g.shape[0], g.shape[1]) for g in gauss]
    up = upsample_level_to_shape(gauss[-1], shapes)
    assert up.shape == (240, 320, 3)


def test_rgb_yiq_roundtrip():
    rng = np.random.default_rng(99)
    rgb = rng.uniform(0.0, 1.0, size=(64, 64, 3)).astype(np.float32)
    recovered = yiq_to_rgb(rgb_to_yiq(rgb))
    assert np.max(np.abs(rgb - recovered)) < 1e-5

    bgr_u8 = rng.integers(0, 256, size=(4, 32, 32, 3), dtype=np.uint8)
    recovered_u8 = yiq_to_bgr(bgr_to_yiq(bgr_u8))
    assert np.array_equal(bgr_u8, recovered_u8)


def test_temporal_filters_pass_target_and_reject_out_of_band():
    fps = 30.0
    t = np.arange(150, dtype=np.float32) / fps
    sig_in_band = np.sin(2.0 * np.pi * 1.5 * t)
    sig_low = np.sin(2.0 * np.pi * 0.2 * t)
    sig_high = np.sin(2.0 * np.pi * 6.0 * t)
    combined = (sig_in_band + sig_low + sig_high)[:, None, None]

    for fn in (ideal_bandpass_filter, butterworth_bandpass_filter):
        out = fn(combined, fps=fps, f_low=1.0, f_high=2.2, axis=0)[:, 0, 0]
        # Measure interior window to avoid edge transients
        interior = slice(20, 130)
        corr = np.corrcoef(out[interior], sig_in_band[interior])[0, 1]
        assert corr > 0.96, f"{fn.__name__} failed band isolation (corr={corr:.3f})"
