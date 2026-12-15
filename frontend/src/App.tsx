import { useEffect, useRef, useState } from 'react';
import { AlertCircle, Cpu, Eye, HelpCircle, History, Server, X } from 'lucide-react';
import {
  autoDetectBandInBrowser,
  clearBrowserWorkerCache,
  createSyntheticDemo,
  createSyntheticDemoInBrowser,
  detectEngineMode,
  getJobStatus,
  loadVideoInBrowser,
  probeLocalVideoFile,
  runEvmInBrowserWorker,
  startProcessing,
  uploadVideo,
  type EngineMode,
  type EVMParams,
  type JobStatusResponse,
  type UploadResponse,
} from './api/client';
import { ComparisonPlayer } from './components/ComparisonPlayer';
import { ControlPanel } from './components/ControlPanel';
import { HelpModal } from './components/HelpModal';
import { LiveCameraMode, type CapturedLiveClip } from './components/LiveCameraMode';
import { RoiSelector, type RoiBox } from './components/RoiSelector';
import { SessionHistory } from './components/SessionHistory';
import { VideoUploader, type PendingTrimClip } from './components/VideoUploader';
import { buildSignalCsv, buildSignalJson, triggerTextDownload } from './engine/dataExport';
import { scaleCalibration } from './engine/evm';
import { saveSession, type MeasurementSession } from './storage/sessionDb';

const DEFAULT_PARAMS: EVMParams = {
  mode: 'motion',
  alpha: 20,
  f_low: 1.5,
  f_high: 2.5,
  pyramid_levels: 4,
  lambda_c: 16,
  chrom_attenuation: 0.1,
  filter_type: 'butterworth',
  motion_algorithm: 'riesz',
  motion_axis_deg: null,
  directional_mode: 'omni',
  directional_sharpness: 2,
  deblock_denoise: true,
  reject_outlier_frames: true,
  rolling_shutter_correction: false,
  rppg_method: 'pos',
  skin_mask_only: true,
  apply_skin_mask_video: false,
  spectrum_method: 'fft',
  brush_mask: null,
  capture_fps_override: null,
  probe_points: [],
  calibration: null,
  stabilize: true,
  tracking_mode: 'global',
  non_rigid_refinement: true,
  band_split_stabilization: true,
  compensate_exposure: true,
  output_stabilized: true,
  reference_frame: 0,
  roi: null,
  full_resolution: false,
};

function clampBandToFps(fLow: number, fHigh: number, fps: number): { f_low: number; f_high: number } {
  const nyquist = Math.max(0.5, fps / 2);
  const maxSafe = Math.max(0.25, Number((nyquist - 0.05).toFixed(2)));
  const clampedHigh = Math.max(0.15, Math.min(fHigh, maxSafe));
  const clampedLow = Math.max(0.05, Math.min(fLow, Number((clampedHigh - 0.05).toFixed(2))));
  return {
    f_low: Number(clampedLow.toFixed(2)),
    f_high: Number(clampedHigh.toFixed(2)),
  };
}

export default function App() {
  const [engineMode, setEngineMode] = useState<EngineMode>('browser');
  const [serverAvailable, setServerAvailable] = useState(false);

  const [showLiveCamera, setShowLiveCamera] = useState(false);
  const [showHistory, setShowHistory] = useState(false);
  const [showHelp, setShowHelp] = useState(false);
  const [historyRefresh, setHistoryRefresh] = useState(0);
  const [pendingTrim, setPendingTrim] = useState<PendingTrimClip | null>(null);
  const [video, setVideo] = useState<UploadResponse | null>(null);
  const [params, setParams] = useState<EVMParams>(DEFAULT_PARAMS);
  const [isLoadingVideo, setIsLoadingVideo] = useState(false);
  const [loadingLabel, setLoadingLabel] = useState<string | null>(null);
  const [isAutoDetecting, setIsAutoDetecting] = useState(false);
  const [job, setJob] = useState<JobStatusResponse | null>(null);
  const [activeJobId, setActiveJobId] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const cancelWorkerRef = useRef<(() => void) | null>(null);
  const comparisonRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    let cancelled = false;
    let resolvedEngineMode: EngineMode = engineMode;
    detectEngineMode().then((res) => {
      if (!cancelled) {
        resolvedEngineMode = res.mode;
        setEngineMode(res.mode);
        setServerAvailable(res.serverAvailable);
      }

      if (typeof window === 'undefined' || !('caches' in window)) return;
      const url = new URL(window.location.href);
      if (url.searchParams.get('shared-video') !== '1') return;

      url.searchParams.delete('shared-video');
      window.history.replaceState({}, '', url.toString());

      void (async () => {
        try {
          const cache = await caches.open('evm-share-target');
          const cachedRes = await cache.match('./shared-video');
          if (!cachedRes || cancelled) return;
          const blob = await cachedRes.blob();
          const rawName = cachedRes.headers.get('X-File-Name');
          const fname = rawName ? decodeURIComponent(rawName) : 'shared-video.mp4';
          await cache.delete('./shared-video');
          const file = new File([blob], fname, { type: blob.type || 'video/mp4' });
          await handleUploadFile(file, resolvedEngineMode);
        } catch {
          // Ignore shared cache errors
        }
      })();
    });
    return () => {
      cancelled = true;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  useEffect(() => {
    return () => {
      if (pendingTrim) {
        URL.revokeObjectURL(pendingTrim.previewUrl);
      }
    };
  }, [pendingTrim]);

  const isProcessing =
    (activeJobId !== null || cancelWorkerRef.current !== null) &&
    job !== null &&
    job.status !== 'completed' &&
    job.status !== 'failed';

  const hasCompletedResult =
    video !== null &&
    job?.status === 'completed' &&
    Boolean(job.result_url || (job.magnified_frames && job.magnified_frames.length > 0));

  useEffect(() => {
    if (hasCompletedResult) {
      comparisonRef.current?.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
    }
  }, [hasCompletedResult]);

  // Poll job status in server mode until completed or failed
  useEffect(() => {
    if (!activeJobId || engineMode !== 'server') return;

    let cancelled = false;
    let timerId: number | undefined;

    const poll = async () => {
      try {
        const status = await getJobStatus(activeJobId);
        if (cancelled) return;
        setJob(status);

        if (status.status === 'failed') {
          setError(status.error || status.message || 'Processing failed.');
          setActiveJobId(null);
          return;
        }
        if (status.status === 'completed') {
          setActiveJobId(null);
          return;
        }
        timerId = window.setTimeout(poll, 500);
      } catch (err) {
        if (cancelled) return;
        setError(err instanceof Error ? err.message : 'Failed to fetch job status.');
        setActiveJobId(null);
      }
    };

    poll();

    return () => {
      cancelled = true;
      if (timerId !== undefined) {
        window.clearTimeout(timerId);
      }
    };
  }, [activeJobId, engineMode]);

  const handleToggleEngine = () => {
    if (!serverAvailable || isProcessing || isLoadingVideo) return;
    clearBrowserWorkerCache();
    setEngineMode((prev) => (prev === 'server' ? 'browser' : 'server'));
    setVideo(null);
    setPendingTrim(null);
    setJob(null);
    setActiveJobId(null);
    setError(null);
    setParams(DEFAULT_PARAMS);
  };

  const decodeClipNow = async (
    file: File,
    trim?: { startTime: number; endTime: number },
    modeOverride?: EngineMode,
  ) => {
    const activeMode = modeOverride ?? engineMode;
    setError(null);
    setIsLoadingVideo(true);
    setLoadingLabel(
      activeMode === 'browser' ? `Decoding ${file.name} on device...` : `Uploading ${file.name}...`,
    );
    try {
      const uploaded =
        activeMode === 'browser'
          ? await loadVideoInBrowser(
              file,
              (pct) => setLoadingLabel(`Decoding ${file.name} on device (${pct}%)...`),
              trim,
            )
          : await uploadVideo(file);

      clearBrowserWorkerCache();
      setPendingTrim(null);
      const band = clampBandToFps(DEFAULT_PARAMS.f_low, DEFAULT_PARAMS.f_high, uploaded.fps);
      setVideo(uploaded);
      setJob(null);
      setActiveJobId(null);
      setParams({
        ...DEFAULT_PARAMS,
        ...band,
        roi: null,
        reference_frame: 0,
        tracking_mode: 'global',
      });
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Video loading failed.');
    } finally {
      setIsLoadingVideo(false);
      setLoadingLabel(null);
    }
  };

  const handleUploadFile = async (file: File, modeOverride?: EngineMode) => {
    const activeMode = modeOverride ?? engineMode;
    setError(null);
    if (activeMode === 'browser') {
      try {
        const probed = await probeLocalVideoFile(file);
        if (probed.duration > 6.5) {
          setPendingTrim({
            file,
            duration: probed.duration,
            width: probed.width,
            height: probed.height,
            previewUrl: probed.previewUrl,
          });
          return;
        }
        URL.revokeObjectURL(probed.previewUrl);
      } catch {
        // Fallback to direct decode attempt
      }
    }
    await decodeClipNow(file, undefined, activeMode);
  };

  const handleLoadDemo = async (signalType: 'motion' | 'color' | 'moving_arm') => {
    setError(null);
    setIsLoadingVideo(true);
    setLoadingLabel(
      signalType === 'moving_arm'
        ? 'Generating moving arm benchmark...'
        : signalType === 'motion'
          ? 'Generating shaky motion benchmark...'
          : 'Generating shaky pulse benchmark...',
    );
    try {
      const demoVideo =
        engineMode === 'browser'
          ? await createSyntheticDemoInBrowser(signalType)
          : await createSyntheticDemo(signalType);

      clearBrowserWorkerCache();
      setPendingTrim(null);
      setVideo(demoVideo);
      setJob(null);
      setActiveJobId(null);

      if (signalType === 'moving_arm') {
        const band = clampBandToFps(1.0, 2.0, demoVideo.fps);
        setParams({
          ...DEFAULT_PARAMS,
          mode: 'color',
          alpha: 45,
          ...band,
          filter_type: 'ideal',
          chrom_attenuation: 1.0,
          stabilize: true,
          tracking_mode: 'object_track',
          non_rigid_refinement: true,
          output_stabilized: true,
          reference_frame: 0,
          roi: demoVideo.default_roi ?? null,
        });
      } else if (signalType === 'motion') {
        const band = clampBandToFps(1.5, 2.5, demoVideo.fps);
        setParams({
          ...DEFAULT_PARAMS,
          mode: 'motion',
          alpha: 20,
          ...band,
          filter_type: 'butterworth',
          chrom_attenuation: 0.1,
          roi: null,
          reference_frame: 0,
          tracking_mode: 'global',
        });
      } else {
        const band = clampBandToFps(1.0, 2.0, demoVideo.fps);
        setParams({
          ...DEFAULT_PARAMS,
          mode: 'color',
          alpha: 50,
          ...band,
          filter_type: 'ideal',
          chrom_attenuation: 1.0,
          roi: null,
          reference_frame: 0,
          tracking_mode: 'global',
        });
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to create synthetic demo.');
    } finally {
      setIsLoadingVideo(false);
      setLoadingLabel(null);
    }
  };

  const handleResetVideo = () => {
    cancelWorkerRef.current?.();
    cancelWorkerRef.current = null;
    clearBrowserWorkerCache();
    setPendingTrim(null);
    setVideo(null);
    setJob(null);
    setActiveJobId(null);
    setError(null);
    setParams(DEFAULT_PARAMS);
  };

  const handleRoiChange = (roi: RoiBox | null) => {
    setParams((prev) => ({
      ...prev,
      roi,
      stabilize: roi !== null ? true : prev.stabilize,
      tracking_mode: roi !== null ? 'object_track' : 'global',
    }));
  };

  const handleAutoDetectBand = async () => {
    if (!video || engineMode !== 'browser') return;
    setIsAutoDetecting(true);
    setError(null);
    try {
      const effFps = params.capture_fps_override ?? video.fps;
      const det = await autoDetectBandInBrowser(video, params.roi, effFps);
      setParams((prev) => ({
        ...prev,
        f_low: det.f_low,
        f_high: det.f_high,
      }));
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Auto-detect failed.');
    } finally {
      setIsAutoDetecting(false);
    }
  };

  const handleExportCsv = () => {
    if (!video || !job?.metrics?.signal_analysis) return;
    const csv = buildSignalCsv(job.metrics.signal_analysis, job.metrics, params.calibration ?? null);
    triggerTextDownload(csv, `${video.video_id}_evm_signals.csv`, 'text/csv;charset=utf-8');
  };

  const handleExportJson = () => {
    if (!video || !job?.metrics) return;
    const json = buildSignalJson(video.filename, params, job.metrics);
    triggerTextDownload(json, `${video.video_id}_evm_report.json`, 'application/json;charset=utf-8');
  };

  const handleSaveSession = async () => {
    if (!video || !job?.metrics?.signal_analysis) return;
    const sa = job.metrics.signal_analysis;
    const preset: MeasurementSession['preset'] =
      params.mode === 'color'
        ? 'pulse'
        : params.f_high <= 0.8
          ? 'breathing'
          : params.f_low >= 2.5 && params.f_high <= 12.5 && params.tracking_mode === 'object_track'
            ? 'tremor'
            : 'vibration';

    let p2p: MeasurementSession['peakToPeak'];
    if (sa.probe_signals && sa.probe_signals.length > 0) {
      const cal = scaleCalibration(sa.probe_signals[0].peak_amp_px * 2, params.calibration ?? null);
      p2p = { value: Number(cal.value.toFixed(3)), unit: cal.unit };
    } else if (sa.orbit_dx && sa.orbit_dx.length > 0 && sa.orbit_dy) {
      let maxD = 0;
      for (let i = 0; i < sa.orbit_dx.length; i++) {
        maxD = Math.max(maxD, Math.hypot(sa.orbit_dx[i], sa.orbit_dy[i]));
      }
      const cal = scaleCalibration(maxD * 2, params.calibration ?? null);
      p2p = { value: Number(cal.value.toFixed(3)), unit: cal.unit };
    }

    const session: MeasurementSession = {
      id: `${Date.now()}-${Math.random().toString(36).slice(2, 8)}`,
      createdAt: Date.now(),
      preset,
      dominantHz: sa.peak_freq_hz ?? 0,
      bpm: sa.peak_bpm ?? undefined,
      breathingRpm: sa.breathing_rpm ?? undefined,
      hrvRmssdMs: sa.hrv_rmssd_ms ?? undefined,
      peakToPeak: p2p,
      snrDb: sa.snr_db ?? (sa.snr ? Number((10 * Math.log10(Math.max(1, sa.snr))).toFixed(1)) : 0),
      anomalyFlag: (sa.anomaly_alerts?.length ?? 0) > 0,
      tags: [preset, params.mode],
      note: '',
      thumbnailDataUrl: video.thumbnail_data_url,
    };
    await saveSession(session);
    setHistoryRefresh((c) => c + 1);
  };

  const handleCapturedLiveClip = (clip: CapturedLiveClip) => {
    const tc = document.createElement('canvas');
    tc.width = clip.width;
    tc.height = clip.height;
    const tctx = tc.getContext('2d');
    let thumbUrl = '';
    if (tctx && clip.frames[0]) {
      const img = new ImageData(new Uint8ClampedArray(clip.frames[0]), clip.width, clip.height);
      tctx.putImageData(img, 0, 0);
      thumbUrl = tc.toDataURL('image/jpeg', 0.8);
    }

    const vid: UploadResponse = {
      video_id: `live_${Date.now()}`,
      filename: clip.defaultRoi ? 'selfie_pulse_5s.raw' : 'live_capture_5s.raw',
      width: clip.width,
      height: clip.height,
      fps: clip.fps,
      frame_count: clip.frames.length,
      duration_seconds: Number((clip.frames.length / Math.max(1, clip.fps)).toFixed(2)),
      original_url: '',
      thumbnail_data_url: thumbUrl,
      browser_frames: clip.frames,
      browser_width: clip.width,
      browser_height: clip.height,
      frame_timestamps: clip.frameTimestamps,
      audio_envelope: clip.audioEnvelope,
      pcg_envelope: clip.pcgEnvelope,
      dominant_audio_hz: clip.dominantAudioHz ?? null,
      capture_trigger: clip.captureTrigger,
      default_roi: clip.defaultRoi,
    };

    clearBrowserWorkerCache();
    setEngineMode('browser');
    setShowLiveCamera(false);
    setPendingTrim(null);
    setVideo(vid);
    setJob(null);
    setActiveJobId(null);

    if (clip.preset === 'pulse') {
      const band = clip.lockedBand
        ? clampBandToFps(clip.lockedBand.f_low, clip.lockedBand.f_high, clip.fps)
        : clampBandToFps(0.8, 2.0, clip.fps);
      setParams({
        ...DEFAULT_PARAMS,
        mode: 'color',
        alpha: 45,
        ...band,
        filter_type: 'ideal',
        chrom_attenuation: 1.0,
        stabilize: true,
        tracking_mode: clip.defaultRoi ? 'object_track' : 'global',
        impact_analysis: false,
        roi: clip.defaultRoi ?? null,
      });
    } else if (clip.preset === 'breathing') {
      const band = clip.lockedBand
        ? clampBandToFps(clip.lockedBand.f_low, clip.lockedBand.f_high, clip.fps)
        : clampBandToFps(0.2, 0.5, clip.fps);
      setParams({
        ...DEFAULT_PARAMS,
        mode: 'motion',
        alpha: 25,
        ...band,
        filter_type: 'butterworth',
        chrom_attenuation: 0.1,
        impact_analysis: false,
        roi: clip.defaultRoi ?? null,
      });
    } else {
      const band = clip.lockedBand
        ? clampBandToFps(clip.lockedBand.f_low, clip.lockedBand.f_high, clip.fps)
        : clampBandToFps(2.5, 8.0, clip.fps);
      setParams({
        ...DEFAULT_PARAMS,
        mode: 'motion',
        alpha: 20,
        ...band,
        filter_type: 'butterworth',
        chrom_attenuation: 0.1,
        impact_analysis: clip.captureTrigger === 'impact',
        roi: clip.defaultRoi ?? null,
      });
    }
  };

  const handleRunProcessing = async () => {
    if (!video) return;
    setError(null);

    const useBrowserEngine =
      engineMode === 'browser' || Boolean(video.browser_frames && video.browser_frames.length > 0);
    if (useBrowserEngine) {
      cancelWorkerRef.current?.();
      setJob({
        job_id: 'browser_pending',
        video_id: video.video_id,
        status: 'stabilizing',
        progress: 5,
        message: 'Starting on-device Web Worker...',
        result_url: null,
        error: null,
        metrics: null,
      });

      const { promise, cancel } = runEvmInBrowserWorker(video, params, (update) => {
        setJob(update);
      });
      cancelWorkerRef.current = cancel;

      try {
        const finished = await promise;
        cancelWorkerRef.current = null;
        setJob(finished);
      } catch (err) {
        cancelWorkerRef.current = null;
        const msg = err instanceof Error ? err.message : 'On-device processing failed.';
        setError(msg);
        setJob((prev) =>
          prev
            ? { ...prev, status: 'failed', progress: 100, message: 'Processing failed', error: msg }
            : null,
        );
      }
      return;
    }

    try {
      const created = await startProcessing(video.video_id, params);
      setJob({
        job_id: created.job_id,
        video_id: video.video_id,
        status: 'queued',
        progress: 0,
        message: 'Job queued...',
        result_url: null,
        error: null,
        metrics: null,
      });
      setActiveJobId(created.job_id);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to start magnification job.');
    }
  };

  return (
    <div className="min-h-screen bg-[var(--bg-canvas)] text-[var(--text-primary)]">
      {/* Top Header */}
      <header className="border-b border-[var(--border-subtle)] bg-[var(--bg-surface)]">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-3 px-3 py-3.5 sm:px-6 sm:py-4">
          <div className="flex items-center gap-3">
            <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-xl bg-[var(--accent-color)] text-[var(--accent-text)] shadow-xs">
              <Eye className="h-5 w-5" aria-hidden="true" />
            </div>
            <div>
              <h1 className="text-base font-bold tracking-tight text-[var(--text-primary)] sm:text-lg">
                Stabilized EVM
              </h1>
              <p className="text-xs text-[var(--text-muted)]">
                Motion &amp; Pulse Magnification with Object Tracking
              </p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              onClick={() => setShowHistory((v) => !v)}
              aria-pressed={showHistory}
              className={`inline-flex cursor-pointer items-center gap-1.5 rounded-full border px-3 py-1.5 text-xs font-medium ${
                showHistory
                  ? 'border-[var(--accent-color)] bg-[var(--accent-soft)] text-[var(--accent-color)]'
                  : 'border-[var(--border-strong)] bg-[var(--bg-surface-muted)] text-[var(--text-secondary)] hover:border-[var(--accent-color)]'
              }`}
            >
              <History className="h-3.5 w-3.5" aria-hidden="true" />
              <span>History</span>
            </button>

            <button
              type="button"
              onClick={() => setShowHelp(true)}
              aria-label="Open quick start help"
              className="inline-flex cursor-pointer items-center gap-1 rounded-full border border-[var(--border-strong)] bg-[var(--bg-surface-muted)] px-3 py-1.5 text-xs font-medium text-[var(--text-secondary)] hover:border-[var(--accent-color)]"
            >
              <HelpCircle className="h-3.5 w-3.5" aria-hidden="true" />
              <span>Help</span>
            </button>

            <button
              type="button"
              onClick={handleToggleEngine}
              disabled={!serverAvailable || isProcessing || isLoadingVideo}
              title={
                serverAvailable
                  ? 'Click to switch between Local Python API and On-Device Browser Engine'
                  : 'Running 100% locally in your browser via Web Workers'
              }
              className={`inline-flex items-center gap-1.5 rounded-full border border-[var(--border-strong)] bg-[var(--bg-surface-muted)] px-3 py-1.5 text-xs font-medium text-[var(--text-secondary)] ${
                serverAvailable ? 'cursor-pointer hover:border-[var(--accent-color)]' : 'cursor-default'
              }`}
            >
              {engineMode === 'server' ? (
                <>
                  <Server className="h-3.5 w-3.5 text-[var(--success-text)]" aria-hidden="true" />
                  <span>Local Python API</span>
                </>
              ) : (
                <>
                  <Cpu className="h-3.5 w-3.5 text-[var(--accent-color)]" aria-hidden="true" />
                  <span>On-Device Engine</span>
                </>
              )}
            </button>
          </div>
        </div>
      </header>

      {showHelp && <HelpModal onClose={() => setShowHelp(false)} />}

      {/* Main Content */}
      <main className="mx-auto flex max-w-7xl flex-col gap-4 px-3 py-4 sm:gap-6 sm:px-6 sm:py-6">
        {error && (
          <div
            role="alert"
            className="flex items-start justify-between gap-3 rounded-xl border border-[var(--danger-border)] bg-[var(--danger-bg)] px-4 py-3 text-sm text-[var(--danger-text)]"
          >
            <div className="flex items-start gap-2.5">
              <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" aria-hidden="true" />
              <span>{error}</span>
            </div>
            <button
              type="button"
              onClick={() => setError(null)}
              aria-label="Dismiss error"
              className="cursor-pointer rounded p-0.5 opacity-80 transition hover:opacity-100"
            >
              <X className="h-4 w-4" aria-hidden="true" />
            </button>
          </div>
        )}

        {showHistory && (
          <SessionHistory
            refreshTrigger={historyRefresh}
            onClose={() => setShowHistory(false)}
          />
        )}

        {showLiveCamera ? (
          <LiveCameraMode
            onClose={() => setShowLiveCamera(false)}
            onCapturedClip={handleCapturedLiveClip}
          />
        ) : (
          <VideoUploader
            video={video}
            isLoading={isLoadingVideo}
            loadingLabel={loadingLabel}
            pendingTrim={pendingTrim}
            onUploadFile={handleUploadFile}
            onConfirmTrim={(file, startTime, endTime) =>
              void decodeClipNow(file, { startTime, endTime })
            }
            onCancelTrim={() => setPendingTrim(null)}
            onLoadDemo={handleLoadDemo}
            onOpenLiveCamera={() => setShowLiveCamera(true)}
            onResetVideo={handleResetVideo}
          />
        )}

        {!showLiveCamera && video && (
          <div className="grid grid-cols-1 items-start gap-4 sm:gap-6 lg:grid-cols-12">
            <div className="lg:col-span-7">
              <RoiSelector
                video={video}
                engineMode={engineMode}
                roi={params.roi}
                referenceFrame={params.reference_frame}
                probePoints={params.probe_points ?? []}
                calibration={params.calibration ?? null}
                motionAxisDeg={
                  params.mode === 'motion' && params.motion_algorithm === 'riesz'
                    ? (params.motion_axis_deg ?? null)
                    : null
                }
                directionalMode={params.directional_mode ?? 'omni'}
                brushMask={params.brush_mask ?? null}
                onChange={handleRoiChange}
                onReferenceFrameChange={(frameIdx) =>
                  setParams((prev) => ({ ...prev, reference_frame: frameIdx }))
                }
                onProbePointsChange={(probe_points) =>
                  setParams((prev) => ({ ...prev, probe_points }))
                }
                onCalibrationChange={(calibration) =>
                  setParams((prev) => ({ ...prev, calibration }))
                }
                onBrushMaskChange={(brush_mask) =>
                  setParams((prev) => ({ ...prev, brush_mask }))
                }
              />
            </div>
            <div className="lg:col-span-5">
              <ControlPanel
                video={video}
                engineMode={engineMode}
                params={params}
                onChange={setParams}
                onRun={handleRunProcessing}
                onAutoDetectBand={engineMode === 'browser' ? handleAutoDetectBand : undefined}
                isAutoDetecting={isAutoDetecting}
                job={job}
                isProcessing={isProcessing}
              />
            </div>
          </div>
        )}

        {!showLiveCamera && hasCompletedResult && job && (
          <div ref={comparisonRef}>
            <ComparisonPlayer
              video={video}
              resultUrl={job.result_url}
              magnifiedFrames={job.magnified_frames}
              frameWidth={job.frame_width}
              frameHeight={job.frame_height}
              frameFps={job.frame_fps}
              fLow={params.f_low}
              fHigh={params.f_high}
              calibration={params.calibration ?? null}
              metrics={job.metrics}
              onExportCsv={handleExportCsv}
              onExportJson={handleExportJson}
              onSaveSession={() => void handleSaveSession()}
            />
          </div>
        )}
      </main>
    </div>
  );
}
