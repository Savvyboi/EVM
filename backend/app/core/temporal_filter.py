"""Temporal bandpass filtering (Ideal FFT and zero-phase Butterworth IIR)."""

from __future__ import annotations

from typing import Literal

import numpy as np
from scipy import signal


def ideal_bandpass_filter(
    data: np.ndarray,
    fps: float,
    f_low: float,
    f_high: float,
    axis: int = 0,
) -> np.ndarray:
    """Apply an ideal frequency-domain FFT bandpass filter along the time axis."""
    if fps <= 0:
        raise ValueError(f"fps must be positive, got {fps}")
    if f_low >= f_high:
        raise ValueError(f"f_low ({f_low}) must be < f_high ({f_high})")

    n_samples = data.shape[axis]
    if n_samples < 2:
        return np.zeros_like(data, dtype=np.float32)

    fft = np.fft.rfft(data.astype(np.float32), axis=axis)
    freqs = np.fft.rfftfreq(n_samples, d=1.0 / float(fps))
    mask = (freqs >= f_low) & (freqs <= f_high)

    shape = [1] * fft.ndim
    shape[axis] = len(freqs)
    fft *= mask.reshape(shape)

    filtered = np.fft.irfft(fft, n=n_samples, axis=axis)
    return filtered.astype(np.float32)


def butterworth_bandpass_filter(
    data: np.ndarray,
    fps: float,
    f_low: float,
    f_high: float,
    order: int = 2,
    axis: int = 0,
) -> np.ndarray:
    """Apply a zero-phase SOS Butterworth bandpass filter along the time axis."""
    if fps <= 0:
        raise ValueError(f"fps must be positive, got {fps}")
    if f_low >= f_high:
        raise ValueError(f"f_low ({f_low}) must be < f_high ({f_high})")

    n_samples = data.shape[axis]
    if n_samples < 6:
        return ideal_bandpass_filter(data, fps=fps, f_low=f_low, f_high=f_high, axis=axis)

    nyquist = 0.5 * float(fps)
    low_c = max(1e-4, min(float(f_low), nyquist * 0.96))
    high_c = max(low_c + 1e-4, min(float(f_high), nyquist * 0.99))

    sos = signal.butter(
        order,
        [low_c / nyquist, high_c / nyquist],
        btype="bandpass",
        output="sos",
    )
    default_pad = 3 * (2 * sos.shape[0] + 1)
    padlen = min(n_samples - 1, default_pad)
    filtered = signal.sosfiltfilt(
        sos,
        np.asarray(data, dtype=np.float32),
        axis=axis,
        padlen=padlen,
    )
    return filtered.astype(np.float32)


def apply_temporal_filter(
    data: np.ndarray,
    fps: float,
    f_low: float,
    f_high: float,
    filter_type: Literal["butterworth", "ideal"] = "butterworth",
    axis: int = 0,
) -> np.ndarray:
    """Dispatch to either Butterworth IIR or Ideal FFT temporal bandpass filter."""
    if filter_type == "ideal":
        return ideal_bandpass_filter(data, fps=fps, f_low=f_low, f_high=f_high, axis=axis)
    return butterworth_bandpass_filter(data, fps=fps, f_low=f_low, f_high=f_high, axis=axis)
