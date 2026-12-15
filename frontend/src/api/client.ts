import type { WorkerRequest, WorkerResponse } from '../engine/evm.worker';
import { decodeVideoAudioTrack } from '../engine/acousticEngine';
import { decodeVideoFile, frameRgbaToDataUrl, probeLocalVideoFile } from '../engine/videoDecode';

export type EngineMode = 'browser' | 'server';

export interface ProbePoint {
  id: string;
  label: string;
  x: number;
  y: number;
}

export type ScaleUnit = 'mm' | 'um' | 'cm' | 'in' | 'mils';

export interface ScaleCalibration {
  px_distance: number;
  real_mm: number;
  unit?: ScaleUnit;
}

export interface BrushMask {
  width: number;
  height: number;
  data: number[];
}

export interface QualityWarning {
  severity: 'info' | 'warning';
  code: string;
  message: string;
}

export interface AnomalyAlert {
  level: 'info' | 'warning';
  code: string;
  message: string;
}

export interface SpectrogramData {
  times: number[];
  freqs: number[];
  power: number[][];
}

export interface SpatialMaps {
  grid_w: number;
  grid_h: number;
  dom_freq_hz: number[];
  amp_norm: number[];
  phase_offset_rad: number[];
}

export interface ProbeSignal {
  id: string;
  label: string;
  color: string;
  x: number;
  y: number;
  waveform: number[];
  peak_freq_hz: number | null;
  peak_amp_px: number;
  peak_amp_um: number | null;
  phase_deg: number | null;
  delay_ms: number | null;
  coherence: number | null;
  xcorr_lag_ms?: number | null;
  xcorr_peak?: number | null;
}

export interface SignalSpectrum {
  times: number[];
  waveform: number[];
  freqs: number[];
  magnitudes: number[];
  peak_freq_hz: number | null;
  peak_bpm: number | null;
  snr: number | null;
  snr_db?: number | null;
  spectrum_method_used?: 'fft' | 'welch';
  welch_freqs?: number[];
  welch_magnitudes?: number[];
  harmonics_hz?: number[];
  audio_waveform?: number[];
  orbit_dx?: number[];
  orbit_dy?: number[];
  spatial_maps?: SpatialMaps | null;
  breathing_rpm?: number | null;
  hrv_rmssd_ms?: number | null;
  anomaly_alerts?: AnomalyAlert[];
  vfr_resampled?: boolean;
  spectrogram?: SpectrogramData | null;
  probe_signals?: ProbeSignal[] | null;
  rppg_method_used?: 'pos' | 'chrom' | 'yiq' | null;
  skin_pixel_pct?: number | null;
  acoustic_coherence_grid?: number[];
  acoustic_coherence_pct?: number | null;
  audio_envelope?: number[];
  pcg_envelope?: number[];
  damping_ratio_zeta?: number | null;
  decay_time_s?: number | null;
  ringdown_fit?: number[];
  pcg_bpm?: number | null;
  ptt_ms?: number | null;
  pcg_agreement_pct?: number | null;
}

export interface UploadResponse {
  video_id: string;
  filename: string;
  fps: number;
  width: number;
  height: number;
  frame_count: number;
  duration_seconds: number;
  thumbnail_data_url: string;
  original_url: string;
  default_roi?: [number, number, number, number] | null;
  frame_timestamps?: number[];
  vfr_jitter_pct?: number;
  audio_envelope?: number[];
  pcg_envelope?: number[];
  dominant_audio_hz?: number | null;
  capture_trigger?: 'manual' | 'impact';
  // Populated in on-device browser engine mode
  browser_frames?: Uint8ClampedArray[];
  browser_width?: number;
  browser_height?: number;
  clipped_notice?: string;
}

export interface EVMParams {
  mode: 'color' | 'motion';
  alpha: number;
  f_low: number;
  f_high: number;
  pyramid_levels: number;
  lambda_c: number;
  chrom_attenuation: number;
  filter_type: 'butterworth' | 'ideal' | 'acceleration';
  motion_algorithm: 'riesz' | 'acceleration' | 'linear';
  directional_mode?: 'omni' | 'horizontal' | 'vertical' | 'radial' | 'custom';
  directional_sharpness?: number;
  motion_axis_deg?: number | null;
  deblock_denoise?: boolean;
  reject_outlier_frames?: boolean;
  rolling_shutter_correction?: boolean;
  rppg_method?: 'pos' | 'chrom' | 'yiq';
  skin_mask_only?: boolean;
  apply_skin_mask_video?: boolean;
  spectrum_method?: 'fft' | 'welch';
  capture_fps_override?: number | null;
  frame_timestamps?: number[] | null;
  audio_envelope?: number[] | null;
  pcg_envelope?: number[] | null;
  impact_analysis?: boolean;
  brush_mask?: BrushMask | null;
  probe_points?: ProbePoint[];
  calibration?: ScaleCalibration | null;
  stabilize: boolean;
  tracking_mode: 'global' | 'object_track' | 'roi_crop';
  non_rigid_refinement: boolean;
  band_split_stabilization: boolean;
  compensate_exposure: boolean;
  output_stabilized: boolean;
  reference_frame: number;
  roi: [number, number, number, number] | null;
  full_resolution: boolean;
}

export interface JobCreateResponse {
  job_id: string;
  status: string;
}

export interface JobMetrics {
  processed_width: number;
  processed_height: number;
  processing_seconds: number;
  effective_fps?: number | null;
  stabilization_mse_before: number | null;
  stabilization_mse_after: number | null;
  stabilization_reduction_pct: number | null;
  stabilization_scope?: 'frame' | 'roi' | null;
  tracked_boxes?: number[][] | null;
  quality_score?: number | null;
  flagged_frames?: number[] | null;
  quality_warnings?: QualityWarning[] | null;
  signal_analysis?: SignalSpectrum | null;
}

export interface JobStatusResponse {
  job_id: string;
  video_id: string;
  status: 'queued' | 'loading' | 'stabilizing' | 'filtering' | 'encoding' | 'completed' | 'failed';
  progress: number;
  message: string;
  result_url: string | null;
  error: string | null;
  metrics: JobMetrics | null;
  // Populated in on-device browser engine mode
  magnified_frames?: Uint8ClampedArray[];
  frame_width?: number;
  frame_height?: number;
  frame_fps?: number;
}

export async function detectEngineMode(): Promise<{
  mode: EngineMode;
  serverAvailable: boolean;
}> {
  if (
    import.meta.env.VITE_ENGINE_MODE === 'browser' ||
    (typeof window !== 'undefined' && window.location.hostname.endsWith('github.io'))
  ) {
    return { mode: 'browser', serverAvailable: false };
  }

  const controller = new AbortController();
  const timer = window.setTimeout(() => controller.abort(), 1200);
  try {
    const res = await fetch('/api/health', { signal: controller.signal });
    if (res.ok) {
      const data: unknown = await res.json();
      if (data && typeof data === 'object' && (data as { status?: string }).status === 'ok') {
        return { mode: 'server', serverAvailable: true };
      }
    }
  } catch {
    // Local Python server not running; fall back to on-device browser engine
  } finally {
    window.clearTimeout(timer);
  }
  return { mode: 'browser', serverAvailable: false };
}

async function parseErrorResponse(res: Response): Promise<Error> {
  let detailMessage = `Request failed with status ${res.status}`;
  try {
    const body: unknown = await res.json();
    if (body && typeof body === 'object' && 'detail' in body) {
      const detail = (body as { detail: unknown }).detail;
      if (typeof detail === 'string') {
        detailMessage = detail;
      } else if (Array.isArray(detail)) {
        const messages = detail
          .map((item) => {
            if (item && typeof item === 'object' && 'msg' in item) {
              const msg = String((item as { msg: unknown }).msg);
              const loc =
                'loc' in item && Array.isArray((item as { loc: unknown }).loc)
                  ? (item as { loc: unknown[] }).loc.join('.')
                  : '';
              return loc ? `${loc}: ${msg}` : msg;
            }
            return JSON.stringify(item);
          })
          .filter(Boolean);
        if (messages.length > 0) {
          detailMessage = messages.join('; ');
        }
      } else if (detail !== null && detail !== undefined) {
        detailMessage = JSON.stringify(detail);
      }
    }
  } catch {
    if (res.statusText) {
      detailMessage = `${res.status} ${res.statusText}`;
    }
  }
  return new Error(detailMessage);
}

async function requestJson<T>(input: RequestInfo | URL, init?: RequestInit): Promise<T> {
  const res = await fetch(input, init);
  if (!res.ok) {
    throw await parseErrorResponse(res);
  }
  return (await res.json()) as T;
}

export async function uploadVideo(file: File): Promise<UploadResponse> {
  const formData = new FormData();
  formData.append('file', file);
  return requestJson<UploadResponse>('/api/upload', {
    method: 'POST',
    body: formData,
  });
}

export async function createSyntheticDemo(
  signalType: 'color' | 'motion' | 'moving_arm',
): Promise<UploadResponse> {
  return requestJson<UploadResponse>('/api/demo/synthetic', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ signal_type: signalType }),
  });
}

export async function startProcessing(
  videoId: string,
  params: EVMParams,
): Promise<JobCreateResponse> {
  return requestJson<JobCreateResponse>(`/api/process/${encodeURIComponent(videoId)}`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(params),
  });
}

export async function getJobStatus(jobId: string): Promise<JobStatusResponse> {
  return requestJson<JobStatusResponse>(`/api/jobs/${encodeURIComponent(jobId)}`, {
    method: 'GET',
  });
}

export function getServerFrameUrl(videoId: string, frameIdx: number): string {
  return `/api/videos/${encodeURIComponent(videoId)}/frame/${Math.max(0, Math.round(frameIdx))}`;
}

// ---------- Persistent Browser Worker & Stabilization Cache ----------

let sharedWorker: Worker | null = null;
let workerBusy = false;

function getSharedWorker(): Worker {
  if (!sharedWorker) {
    sharedWorker = new Worker(new URL('../engine/evm.worker.ts', import.meta.url), {
      type: 'module',
    });
  }
  return sharedWorker;
}

function resetSharedWorker(): void {
  if (sharedWorker) {
    sharedWorker.terminate();
    sharedWorker = null;
  }
  workerBusy = false;
}

export function clearBrowserWorkerCache(): void {
  if (sharedWorker && !workerBusy) {
    const req: WorkerRequest = { type: 'clear_cache' };
    sharedWorker.postMessage(req);
  }
}

export { probeLocalVideoFile };

export async function loadVideoInBrowser(
  file: File,
  onDecodeProgress?: (pct: number) => void,
  trim?: { startTime: number; endTime: number },
): Promise<UploadResponse> {
  const isMobile = typeof window !== 'undefined' && window.innerWidth < 768;
  const maxWidth = isMobile ? 360 : 480;
  const decoded = await decodeVideoFile(file, {
    maxWidth,
    targetFps: 24,
    maxDurationSec: 6.0,
    startTime: trim?.startTime,
    endTime: trim?.endTime,
    onProgress: onDecodeProgress,
  });

  const t0 = trim?.startTime ?? 0;
  const t1 = trim?.endTime ?? t0 + decoded.durationSeconds;
  const audioBundle = await decodeVideoAudioTrack(file, t0, t1, decoded.frameCount);

  return {
    video_id: `browser_${Date.now().toString(36)}`,
    filename: file.name,
    fps: decoded.fps,
    width: decoded.width,
    height: decoded.height,
    frame_count: decoded.frameCount,
    duration_seconds: decoded.durationSeconds,
    thumbnail_data_url: decoded.thumbnailDataUrl,
    original_url: '',
    frame_timestamps: decoded.frameTimestamps,
    vfr_jitter_pct: decoded.vfrJitterPct,
    audio_envelope: audioBundle?.acousticEnvelope,
    pcg_envelope: audioBundle?.pcgEnvelope,
    dominant_audio_hz: audioBundle?.dominantAudioHz ?? null,
    browser_frames: decoded.framesRgba,
    browser_width: decoded.width,
    browser_height: decoded.height,
    clipped_notice: decoded.clippedNotice,
  };
}

export function createSyntheticDemoInBrowser(
  signalType: 'color' | 'motion' | 'moving_arm',
): Promise<UploadResponse> {
  return new Promise((resolve, reject) => {
    const worker = new Worker(new URL('../engine/evm.worker.ts', import.meta.url), {
      type: 'module',
    });

    worker.onmessage = (event: MessageEvent<WorkerResponse>) => {
      const msg = event.data;
      if (msg.type === 'synthetic_done') {
        worker.terminate();
        const framesRgba = msg.framesBuffers.map((buf) => new Uint8ClampedArray(buf));
        const thumbnailDataUrl = frameRgbaToDataUrl(framesRgba[0], msg.width, msg.height);
        resolve({
          video_id: `synthetic_${signalType}_${Date.now().toString(36)}`,
          filename: `synthetic_${signalType}.mp4`,
          fps: msg.fps,
          width: msg.width,
          height: msg.height,
          frame_count: msg.frameCount,
          duration_seconds: msg.durationSeconds,
          thumbnail_data_url: thumbnailDataUrl,
          original_url: '',
          default_roi: msg.defaultRoi ?? null,
          browser_frames: framesRgba,
          browser_width: msg.width,
          browser_height: msg.height,
        });
      } else if (msg.type === 'error') {
        worker.terminate();
        reject(new Error(msg.error));
      }
    };

    worker.onerror = (err) => {
      worker.terminate();
      reject(new Error(err.message || 'Web Worker error while creating synthetic demo'));
    };

    const req: WorkerRequest = { type: 'synthetic', signalType };
    worker.postMessage(req);
  });
}

export function autoDetectBandInBrowser(
  video: UploadResponse,
  roi: [number, number, number, number] | null,
  effectiveFps?: number,
): Promise<{ f_low: number; f_high: number; peak_freq_hz: number | null; peak_bpm: number | null }> {
  return new Promise((resolve, reject) => {
    if (!video.browser_frames || !video.browser_width || !video.browser_height) {
      reject(new Error('Auto-detect requires decoded frames in browser mode.'));
      return;
    }

    const worker = new Worker(new URL('../engine/evm.worker.ts', import.meta.url), {
      type: 'module',
    });

    worker.onmessage = (event: MessageEvent<WorkerResponse>) => {
      const msg = event.data;
      if (msg.type === 'auto_detect_done') {
        worker.terminate();
        resolve({
          f_low: msg.f_low,
          f_high: msg.f_high,
          peak_freq_hz: msg.peak_freq_hz,
          peak_bpm: msg.peak_bpm,
        });
      } else if (msg.type === 'error') {
        worker.terminate();
        reject(new Error(msg.error));
      }
    };

    worker.onerror = (err) => {
      worker.terminate();
      reject(new Error(err.message || 'Auto-detect worker failed'));
    };

    const framesBuffers = video.browser_frames.map((frame) => {
      const clone = new Uint8ClampedArray(frame);
      return clone.buffer as ArrayBuffer;
    });

    const req: WorkerRequest = {
      type: 'auto_detect',
      framesBuffers,
      width: video.browser_width,
      height: video.browser_height,
      fps: effectiveFps ?? video.fps,
      roi,
    };
    worker.postMessage(req, framesBuffers);
  });
}

export function runEvmInBrowserWorker(
  video: UploadResponse,
  params: EVMParams,
  onProgress: (update: JobStatusResponse) => void,
): { promise: Promise<JobStatusResponse>; cancel: () => void } {
  const jobId = `bjob_${Date.now().toString(36)}`;
  let canceled = false;

  const cancel = () => {
    canceled = true;
    resetSharedWorker();
  };

  const promise = new Promise<JobStatusResponse>((resolve, reject) => {
    if (!video.browser_frames || !video.browser_width || !video.browser_height) {
      reject(new Error('No decoded frames available in browser memory.'));
      return;
    }

    if (workerBusy) {
      resetSharedWorker();
    }
    const worker = getSharedWorker();
    workerBusy = true;

    worker.onmessage = (event: MessageEvent<WorkerResponse>) => {
      if (canceled) return;
      const msg = event.data;
      if (msg.type === 'progress') {
        onProgress({
          job_id: jobId,
          video_id: video.video_id,
          status: msg.status,
          progress: Math.round(msg.progress),
          message: msg.message,
          result_url: null,
          error: null,
          metrics: null,
        });
      } else if (msg.type === 'done') {
        workerBusy = false;
        const magnifiedFrames = msg.magnifiedBuffers.map((buf) => new Uint8ClampedArray(buf));
        resolve({
          job_id: jobId,
          video_id: video.video_id,
          status: 'completed',
          progress: 100,
          message: 'On-device processing complete',
          result_url: null,
          error: null,
          metrics: msg.metrics,
          magnified_frames: magnifiedFrames,
          frame_width: msg.metrics.processed_width,
          frame_height: msg.metrics.processed_height,
          frame_fps: video.fps,
        });
      } else if (msg.type === 'error') {
        workerBusy = false;
        reject(new Error(msg.error));
      }
    };

    worker.onerror = (err) => {
      if (canceled) return;
      resetSharedWorker();
      reject(new Error(err.message || 'Web Worker execution failed'));
    };

    const framesBuffers = video.browser_frames.map((frame) => {
      const clone = new Uint8ClampedArray(frame);
      return clone.buffer as ArrayBuffer;
    });

    const req: WorkerRequest = {
      type: 'run',
      videoId: video.video_id,
      framesBuffers,
      width: video.browser_width,
      height: video.browser_height,
      fps: video.fps,
      params: {
        ...params,
        frame_timestamps: params.frame_timestamps ?? video.frame_timestamps ?? undefined,
        audio_envelope: params.audio_envelope ?? video.audio_envelope ?? undefined,
        pcg_envelope: params.pcg_envelope ?? video.pcg_envelope ?? undefined,
      },
      origSize: [video.width, video.height],
    };
    worker.postMessage(req, framesBuffers);
  });

  return { promise, cancel };
}
