"""Pydantic schemas for the Stabilized EVM REST API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator


class UploadResponse(BaseModel):
    video_id: str
    filename: str
    fps: float
    width: int
    height: int
    frame_count: int
    duration_seconds: float
    thumbnail_data_url: str
    original_url: str
    default_roi: list[int] | None = None
    frame_timestamps: list[float] | None = None
    vfr_jitter_pct: float | None = None
    audio_envelope: list[float] | None = None
    pcg_envelope: list[float] | None = None
    dominant_audio_hz: float | None = None
    capture_trigger: Literal["manual", "impact"] | None = None


class ProbePoint(BaseModel):
    id: str
    label: str
    x: float
    y: float


class ScaleCalibration(BaseModel):
    px_distance: float = Field(..., gt=0.0)
    real_mm: float = Field(..., gt=0.0)
    unit: Literal["mm", "um", "cm", "in", "mils"] = "mm"


class BrushMask(BaseModel):
    width: int = Field(..., gt=0)
    height: int = Field(..., gt=0)
    data: list[int]


class QualityWarning(BaseModel):
    severity: Literal["info", "warning"]
    code: str
    message: str


class AnomalyAlert(BaseModel):
    level: Literal["info", "warning"]
    code: str
    message: str


class SpectrogramData(BaseModel):
    times: list[float]
    freqs: list[float]
    power: list[list[float]]


class SpatialMaps(BaseModel):
    grid_w: int
    grid_h: int
    dom_freq_hz: list[float]
    amp_norm: list[float]
    phase_offset_rad: list[float]


class ProbeSignal(BaseModel):
    id: str
    label: str
    color: str
    x: float
    y: float
    waveform: list[float]
    peak_freq_hz: float | None = None
    peak_amp_px: float = 0.0
    peak_amp_um: float | None = None
    phase_deg: float | None = None
    delay_ms: float | None = None
    coherence: float | None = None
    xcorr_lag_ms: float | None = None
    xcorr_peak: float | None = None


class SignalSpectrum(BaseModel):
    times: list[float]
    waveform: list[float]
    freqs: list[float]
    magnitudes: list[float]
    peak_freq_hz: float | None = None
    peak_bpm: float | None = None
    snr: float | None = None
    snr_db: float | None = None
    spectrum_method_used: Literal["fft", "welch"] = "fft"
    welch_freqs: list[float] | None = None
    welch_magnitudes: list[float] | None = None
    harmonics_hz: list[float] | None = None
    audio_waveform: list[float] | None = None
    orbit_dx: list[float] | None = None
    orbit_dy: list[float] | None = None
    spatial_maps: SpatialMaps | None = None
    breathing_rpm: float | None = None
    hrv_rmssd_ms: float | None = None
    anomaly_alerts: list[AnomalyAlert] | None = None
    vfr_resampled: bool = False
    spectrogram: SpectrogramData | None = None
    probe_signals: list[ProbeSignal] | None = None
    rppg_method_used: Literal["pos", "chrom", "yiq"] | None = None
    skin_pixel_pct: float | None = None
    acoustic_coherence_grid: list[float] | None = None
    acoustic_coherence_pct: float | None = None
    audio_envelope: list[float] | None = None
    pcg_envelope: list[float] | None = None
    damping_ratio_zeta: float | None = None
    decay_time_s: float | None = None
    ringdown_fit: list[float] | None = None
    pcg_bpm: float | None = None
    ptt_ms: float | None = None
    pcg_agreement_pct: float | None = None


class EVMParams(BaseModel):
    mode: Literal["color", "motion"] = "motion"
    alpha: float = Field(20.0, ge=-1.0, le=200.0)
    f_low: float = Field(0.8, gt=0.0)
    f_high: float = Field(2.0, gt=0.0)
    pyramid_levels: int = Field(4, ge=2, le=7)
    lambda_c: float = Field(16.0, gt=0.0, le=200.0)
    chrom_attenuation: float = Field(0.1, ge=0.0, le=1.0)
    filter_type: Literal["butterworth", "ideal", "acceleration"] = "butterworth"
    stabilize: bool = True
    tracking_mode: Literal["global", "object_track", "roi_crop"] = "global"
    non_rigid_refinement: bool = True
    output_stabilized: bool = True
    roi: list[int] | None = None
    full_resolution: bool = False
    motion_algorithm: Literal["riesz", "acceleration", "linear"] = "riesz"
    directional_mode: Literal["omni", "horizontal", "vertical", "radial", "custom"] = "omni"
    directional_sharpness: float = Field(2.0, ge=1.0, le=8.0)
    motion_axis_deg: float | None = Field(None, ge=0.0, le=180.0)
    deblock_denoise: bool = True
    reject_outlier_frames: bool = True
    rolling_shutter_correction: bool = False
    rppg_method: Literal["pos", "chrom", "yiq"] = "pos"
    skin_mask_only: bool = True
    apply_skin_mask_video: bool = False
    spectrum_method: Literal["fft", "welch"] = "fft"
    capture_fps_override: float | None = Field(None, gt=1.0, le=1000.0)
    frame_timestamps: list[float] | None = None
    audio_envelope: list[float] | None = None
    pcg_envelope: list[float] | None = None
    impact_analysis: bool = False
    brush_mask: BrushMask | None = None
    probe_points: list[ProbePoint] | None = None
    calibration: ScaleCalibration | None = None
    band_split_stabilization: bool = True
    compensate_exposure: bool = True
    reference_frame: int = Field(0, ge=0)

    @field_validator("roi")
    @classmethod
    def validate_roi(cls, v: list[int] | None) -> list[int] | None:
        if v is None:
            return None
        if len(v) != 4:
            raise ValueError("roi must be [x, y, w, h]")
        if v[2] <= 0 or v[3] <= 0:
            raise ValueError("roi width and height must be positive")
        return v

    @model_validator(mode="after")
    def validate_frequency_band(self) -> "EVMParams":
        if self.f_low >= self.f_high:
            raise ValueError("f_low must be strictly less than f_high")
        return self


class SyntheticDemoRequest(BaseModel):
    signal_type: Literal["color", "motion", "moving_arm"] = "motion"


class JobCreateResponse(BaseModel):
    job_id: str
    status: str


class JobMetrics(BaseModel):
    processed_width: int
    processed_height: int
    processing_seconds: float
    effective_fps: float | None = None
    stabilization_mse_before: float | None = None
    stabilization_mse_after: float | None = None
    stabilization_reduction_pct: float | None = None
    stabilization_scope: Literal["frame", "roi"] | None = None
    tracked_boxes: list[list[float]] | None = None
    quality_score: int | None = None
    flagged_frames: list[int] | None = None
    quality_warnings: list[QualityWarning] | None = None
    signal_analysis: SignalSpectrum | None = None


class JobStatusResponse(BaseModel):
    job_id: str
    video_id: str
    status: Literal[
        "queued",
        "loading",
        "stabilizing",
        "filtering",
        "encoding",
        "completed",
        "failed",
    ]
    progress: float
    message: str
    result_url: str | None = None
    error: str | None = None
    metrics: JobMetrics | None = None
