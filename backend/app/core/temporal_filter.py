"""Temporal bandpass filtering (Ideal FFT and zero-phase Butterworth IIR)."""

from __future__ import annotations

from typing import Literal

import numpy as np
from scipy import ndimage, signal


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

    detrended = signal.detrend(
        np.asarray(data, dtype=np.float32), axis=axis, type="linear"
    ).astype(np.float32)
    fft = np.fft.rfft(detrended, axis=axis)
    freqs = np.fft.rfftfreq(n_samples, d=1.0 / float(fps))
    in_band = (freqs >= f_low) & (freqs <= f_high)
    mask = in_band.astype(np.float32)
    if np.any(in_band):
        in_idx = np.flatnonzero(in_band)
        first_in = int(in_idx[0])
        last_in = int(in_idx[-1])
        if first_in > 1:
            mask[first_in - 1] = 0.5
        if last_in + 1 < len(freqs):
            mask[last_in + 1] = 0.5

    shape = [1] * fft.ndim
    shape[axis] = len(freqs)
    fft *= mask.reshape(shape)

    filtered = np.fft.irfft(fft, n=n_samples, axis=axis)
    return filtered.astype(np.float32)


def lowpass_trajectory_1d(
    values: np.ndarray,
    fps: float,
    f_cut: float,
    order: int = 2,
) -> np.ndarray:
    """Apply a zero-phase Butterworth low-pass filter to a 1D motion trajectory."""
    arr = np.asarray(values, dtype=np.float64)
    if len(arr) < 6:
        return arr.copy()
    if fps <= 0:
        raise ValueError(f"fps must be positive, got {fps}")

    nyquist = 0.5 * float(fps)
    max_cut = max(0.03, 0.45 * float(fps))
    f_safe = max(0.02, min(float(f_cut), max_cut))
    wn = min(0.98, max(1e-4, f_safe / nyquist))

    sos = signal.butter(order, wn, btype="lowpass", output="sos")
    default_pad = 3 * (2 * sos.shape[0] + 1)
    padlen = min(len(arr) - 1, default_pad)
    filtered = signal.sosfiltfilt(sos, arr, padlen=padlen)
    return filtered.astype(np.float64)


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


def acceleration_temporal_filter(
    data: np.ndarray,
    fps: float,
    f_low: float,
    f_high: float,
    axis: int = 0,
) -> np.ndarray:
    """Apply normalized 2nd-order Gaussian derivative temporal filter (Video Acceleration Magnification)."""
    if fps <= 0:
        raise ValueError(f"fps must be positive, got {fps}")
    if f_low >= f_high:
        raise ValueError(f"f_low ({f_low}) must be < f_high ({f_high})")

    n_samples = data.shape[axis]
    if n_samples < 5:
        return np.zeros_like(data, dtype=np.float32)

    f_mid = float(np.sqrt(max(1e-4, f_low) * max(1e-4, f_high)))
    sigma_t = float(np.clip((np.sqrt(2.0) * fps) / (2.0 * np.pi * f_mid), 0.9, 6.0))
    half_k = int(min(max(2, n_samples // 2 - 1), max(3, np.ceil(3.0 * sigma_t))))
    k = np.arange(-half_k, half_k + 1, dtype=np.float64)

    sigma2 = sigma_t * sigma_t
    kernel = ((k * k) / (sigma2 * sigma2) - 1.0 / sigma2) * np.exp(-0.5 * (k * k) / sigma2)
    kernel -= float(np.mean(kernel))

    omega_mid = (2.0 * np.pi * f_mid) / float(fps)
    resp = float(np.sum(kernel * np.cos(omega_mid * k)))
    if abs(resp) < 1e-8:
        return np.zeros_like(data, dtype=np.float32)
    # Normalize by signed response at f_mid so in-band oscillations remain in-phase with +alpha
    kernel = (kernel / resp).astype(np.float32)

    filtered = ndimage.convolve1d(
        np.asarray(data, dtype=np.float32),
        kernel,
        axis=axis,
        mode="reflect",
    )
    return filtered.astype(np.float32)


def compute_welch_psd(
    values: np.ndarray,
    fps: float,
    segment_len: int | None = None,
    overlap: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute Welch's averaged periodogram PSD estimate for noisy handheld signals."""
    arr = np.asarray(values, dtype=np.float64).ravel()
    n = len(arr)
    if n < 8 or fps <= 0:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)

    nperseg = segment_len if segment_len is not None else min(n, max(16, int(round(n * 0.5))))
    nperseg = max(8, min(n, int(nperseg)))
    noverlap = min(nperseg - 1, max(0, int(round(nperseg * float(overlap)))))
    nfft = max(256, 1 << int(np.ceil(np.log2(nperseg * 4))))

    freqs, pxx = signal.welch(
        arr,
        fs=float(fps),
        window="hann",
        nperseg=nperseg,
        noverlap=noverlap,
        nfft=nfft,
        detrend="linear",
        scaling="spectrum",
    )
    mag = np.sqrt(np.maximum(0.0, pxx))
    return freqs.astype(np.float64), mag.astype(np.float64)


def resample_vfr_1d(
    values: np.ndarray,
    timestamps: np.ndarray | list[float],
    target_fps: float | None = None,
) -> tuple[np.ndarray, np.ndarray, float, bool]:
    """Resample VFR-jittered 1D signal onto a uniform time grid when timestamp jitter exceeds 3%."""
    arr = np.asarray(values, dtype=np.float64).ravel()
    ts = np.asarray(timestamps, dtype=np.float64).ravel()
    n = len(arr)
    if n < 6 or len(ts) != n:
        fallback_fps = float(target_fps or 30.0)
        return arr, np.arange(n, dtype=np.float64) / max(1e-3, fallback_fps), fallback_fps, False

    t0 = float(ts[0])
    rel_t = ts - t0
    span = float(rel_t[-1])
    if span <= 1e-4:
        fallback_fps = float(target_fps or 30.0)
        return arr, np.arange(n, dtype=np.float64) / max(1e-3, fallback_fps), fallback_fps, False

    dts = np.diff(rel_t)
    valid_dt = dts[dts > 1e-5]
    mean_dt = float(np.mean(valid_dt)) if len(valid_dt) > 0 else span / max(1, n - 1)
    jitter = float(np.std(valid_dt) / max(1e-6, mean_dt)) if len(valid_dt) > 1 else 0.0
    eff_fps = float(target_fps) if target_fps else float((n - 1) / span)

    if jitter <= 0.03:
        return arr, np.linspace(0.0, span, n, dtype=np.float64), eff_fps, False

    # Enforce monotonic strictly increasing timestamps before interpolation
    order = np.argsort(rel_t)
    rel_sorted = rel_t[order]
    arr_sorted = arr[order]
    uniq_mask = np.concatenate(([True], np.diff(rel_sorted) > 1e-6))
    rel_clean = rel_sorted[uniq_mask]
    arr_clean = arr_sorted[uniq_mask]
    if len(rel_clean) < 4:
        return arr, np.linspace(0.0, span, n, dtype=np.float64), eff_fps, False

    t_uniform = np.linspace(float(rel_clean[0]), float(rel_clean[-1]), n, dtype=np.float64)
    resampled = np.interp(t_uniform, rel_clean, arr_clean)
    return resampled.astype(np.float64), t_uniform, eff_fps, True


def apply_temporal_filter(
    data: np.ndarray,
    fps: float,
    f_low: float,
    f_high: float,
    filter_type: Literal["butterworth", "ideal", "acceleration"] = "butterworth",
    axis: int = 0,
) -> np.ndarray:
    """Dispatch to Butterworth IIR, Ideal FFT, or 2nd-order Gaussian Acceleration temporal filter."""
    if filter_type == "acceleration":
        return acceleration_temporal_filter(
            data, fps=fps, f_low=f_low, f_high=f_high, axis=axis
        )
    if filter_type == "ideal":
        return ideal_bandpass_filter(data, fps=fps, f_low=f_low, f_high=f_high, axis=axis)
    return butterworth_bandpass_filter(data, fps=fps, f_low=f_low, f_high=f_high, axis=axis)
