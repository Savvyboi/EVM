import { useEffect, useRef, useState } from 'react';
import { AlertCircle, Cpu, Eye, Server, X } from 'lucide-react';
import {
  createSyntheticDemo,
  createSyntheticDemoInBrowser,
  detectEngineMode,
  getJobStatus,
  loadVideoInBrowser,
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
import { RoiSelector, type RoiBox } from './components/RoiSelector';
import { VideoUploader } from './components/VideoUploader';

const DEFAULT_PARAMS: EVMParams = {
  mode: 'motion',
  alpha: 20,
  f_low: 1.5,
  f_high: 2.5,
  pyramid_levels: 4,
  lambda_c: 16,
  chrom_attenuation: 0.1,
  filter_type: 'butterworth',
  stabilize: true,
  tracking_mode: 'global',
  non_rigid_refinement: true,
  output_stabilized: true,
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

  const [video, setVideo] = useState<UploadResponse | null>(null);
  const [params, setParams] = useState<EVMParams>(DEFAULT_PARAMS);
  const [isLoadingVideo, setIsLoadingVideo] = useState(false);
  const [loadingLabel, setLoadingLabel] = useState<string | null>(null);
  const [job, setJob] = useState<JobStatusResponse | null>(null);
  const [activeJobId, setActiveJobId] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const cancelWorkerRef = useRef<(() => void) | null>(null);
  const comparisonRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    let active = true;
    detectEngineMode().then((res) => {
      if (!active) return;
      setEngineMode(res.mode);
      setServerAvailable(res.serverAvailable);
    });
    return () => {
      active = false;
    };
  }, []);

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
    setEngineMode((prev) => (prev === 'server' ? 'browser' : 'server'));
    setVideo(null);
    setJob(null);
    setActiveJobId(null);
    setError(null);
    setParams(DEFAULT_PARAMS);
  };

  const handleUploadFile = async (file: File) => {
    setError(null);
    setIsLoadingVideo(true);
    setLoadingLabel(
      engineMode === 'browser' ? `Decoding ${file.name} on device...` : `Uploading ${file.name}...`,
    );
    try {
      const uploaded =
        engineMode === 'browser'
          ? await loadVideoInBrowser(file, (pct) =>
              setLoadingLabel(`Decoding ${file.name} on device (${pct}%)...`),
            )
          : await uploadVideo(file);

      const band = clampBandToFps(DEFAULT_PARAMS.f_low, DEFAULT_PARAMS.f_high, uploaded.fps);
      setVideo(uploaded);
      setJob(null);
      setActiveJobId(null);
      setParams({
        ...DEFAULT_PARAMS,
        ...band,
        roi: null,
        tracking_mode: 'global',
      });
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Video loading failed.');
    } finally {
      setIsLoadingVideo(false);
      setLoadingLabel(null);
    }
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

  const handleRunProcessing = async () => {
    if (!video) return;
    setError(null);

    if (engineMode === 'browser') {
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
      </header>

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

        <VideoUploader
          video={video}
          isLoading={isLoadingVideo}
          loadingLabel={loadingLabel}
          onUploadFile={handleUploadFile}
          onLoadDemo={handleLoadDemo}
          onResetVideo={handleResetVideo}
        />

        {video && (
          <div className="grid grid-cols-1 items-start gap-4 sm:gap-6 lg:grid-cols-12">
            <div className="lg:col-span-7">
              <RoiSelector
                video={video}
                roi={params.roi}
                onChange={handleRoiChange}
              />
            </div>
            <div className="lg:col-span-5">
              <ControlPanel
                video={video}
                engineMode={engineMode}
                params={params}
                onChange={setParams}
                onRun={handleRunProcessing}
                job={job}
                isProcessing={isProcessing}
              />
            </div>
          </div>
        )}

        {hasCompletedResult && job && (
          <div ref={comparisonRef}>
            <ComparisonPlayer
              video={video}
              resultUrl={job.result_url}
              magnifiedFrames={job.magnified_frames}
              frameWidth={job.frame_width}
              frameHeight={job.frame_height}
              frameFps={job.frame_fps}
              metrics={job.metrics}
            />
          </div>
        )}
      </main>
    </div>
  );
}
