import { useCallback, useEffect, useId, useMemo, useRef, useState } from 'react';
import {
  Columns2,
  Crosshair,
  Download,
  Gauge,
  Loader2,
  Pause,
  Play,
  Repeat,
  SplitSquareHorizontal,
} from 'lucide-react';
import type { JobMetrics, UploadResponse } from '../api/client';
import { exportFramesToVideoBlob } from '../engine/videoExport';

interface ComparisonPlayerProps {
  video: UploadResponse;
  resultUrl: string | null;
  magnifiedFrames?: Uint8ClampedArray[];
  frameWidth?: number;
  frameHeight?: number;
  frameFps?: number;
  metrics: JobMetrics | null;
}

type ViewMode = 'side_by_side' | 'wipe';

function formatSeconds(sec: number): string {
  if (!Number.isFinite(sec) || sec < 0) return '0:00.0';
  const mins = Math.floor(sec / 60);
  const rem = sec % 60;
  return `${mins}:${rem.toFixed(1).padStart(4, '0')}`;
}

function drawTrackingReticle(
  ctx: CanvasRenderingContext2D,
  box: number[],
): void {
  const [cx, cy, w, h, angle] = box;
  ctx.save();
  ctx.translate(cx, cy);
  ctx.rotate(angle || 0);
  ctx.strokeStyle = '#22c55e';
  ctx.lineWidth = 2;
  ctx.setLineDash([5, 3]);
  ctx.strokeRect(-w / 2, -h / 2, w, h);
  ctx.setLineDash([]);

  // Center crosshair
  ctx.beginPath();
  ctx.moveTo(-6, 0);
  ctx.lineTo(6, 0);
  ctx.moveTo(0, -6);
  ctx.lineTo(0, 6);
  ctx.stroke();
  ctx.restore();
}

export function ComparisonPlayer({
  video,
  resultUrl,
  magnifiedFrames,
  frameWidth,
  frameHeight,
  frameFps,
  metrics,
}: ComparisonPlayerProps) {
  const isBrowserFramesMode = Boolean(
    magnifiedFrames &&
      magnifiedFrames.length > 0 &&
      video.browser_frames &&
      video.browser_frames.length > 0,
  );

  const baseId = useId();
  const origRef = useRef<HTMLVideoElement>(null);
  const magRef = useRef<HTMLVideoElement>(null);

  const origCanvasRef = useRef<HTMLCanvasElement>(null);
  const magCanvasRef = useRef<HTMLCanvasElement>(null);
  const wipeCanvasRef = useRef<HTMLCanvasElement>(null);

  const [viewMode, setViewMode] = useState<ViewMode>('side_by_side');
  const [wipePercent, setWipePercent] = useState(50);
  const [isPlaying, setIsPlaying] = useState(isBrowserFramesMode);
  const [currentTime, setCurrentTime] = useState(0);
  const [duration, setDuration] = useState(video.duration_seconds || 0);
  const [playbackRate, setPlaybackRate] = useState<number>(1);
  const [loop, setLoop] = useState(true);
  const [showTrackBox, setShowTrackBox] = useState(true);
  const [isExporting, setIsExporting] = useState(false);
  const [exportError, setExportError] = useState<string | null>(null);

  const desiredTimeRef = useRef(0);
  const wasPlayingRef = useRef(false);

  const fWidth = frameWidth ?? video.browser_width ?? video.width;
  const fHeight = frameHeight ?? video.browser_height ?? video.height;
  const effectiveFps = frameFps ?? video.fps ?? 24;
  const totalFrames = isBrowserFramesMode
    ? Math.min(video.browser_frames!.length, magnifiedFrames!.length)
    : 0;
  const canvasDuration = isBrowserFramesMode ? totalFrames / effectiveFps : duration;
  const trackedBoxes = metrics?.tracked_boxes ?? null;
  const hasTrackedBoxes = Boolean(trackedBoxes && trackedBoxes.length > 0);

  // Persistent offscreen canvases + reusable ImageData (zero per-frame GC allocations)
  const offscreenCanvases = useMemo(() => {
    if (!isBrowserFramesMode) return null;
    const origC = document.createElement('canvas');
    origC.width = fWidth;
    origC.height = fHeight;
    const magC = document.createElement('canvas');
    magC.width = fWidth;
    magC.height = fHeight;
    const origCtx = origC.getContext('2d');
    const magCtx = magC.getContext('2d');
    if (!origCtx || !magCtx) return null;

    return {
      origC,
      origCtx,
      origImgData: origCtx.createImageData(fWidth, fHeight),
      magC,
      magCtx,
      magImgData: magCtx.createImageData(fWidth, fHeight),
    };
  }, [isBrowserFramesMode, fWidth, fHeight]);

  const drawBrowserFrameAt = useCallback(
    (frameIdx: number) => {
      if (!isBrowserFramesMode || !offscreenCanvases || totalFrames === 0) return;
      const idx = Math.max(0, Math.min(totalFrames - 1, frameIdx));
      const origRgba = video.browser_frames![idx];
      const magRgba = magnifiedFrames![idx];
      if (!origRgba || !magRgba) return;

      const { origC, origCtx, origImgData, magC, magCtx, magImgData } = offscreenCanvases;
      origImgData.data.set(origRgba);
      origCtx.putImageData(origImgData, 0, 0);
      magImgData.data.set(magRgba);
      magCtx.putImageData(magImgData, 0, 0);

      const box = showTrackBox && trackedBoxes ? trackedBoxes[idx] : undefined;

      if (viewMode === 'side_by_side') {
        const oCtx = origCanvasRef.current?.getContext('2d');
        if (oCtx) {
          oCtx.drawImage(origC, 0, 0);
          if (box) drawTrackingReticle(oCtx, box);
        }
        magCanvasRef.current?.getContext('2d')?.drawImage(magC, 0, 0);
      } else {
        const ctx = wipeCanvasRef.current?.getContext('2d');
        if (ctx) {
          ctx.clearRect(0, 0, fWidth, fHeight);
          ctx.drawImage(origC, 0, 0);
          if (box) drawTrackingReticle(ctx, box);

          const splitX = (wipePercent / 100) * fWidth;
          ctx.save();
          ctx.beginPath();
          ctx.rect(splitX, 0, fWidth - splitX, fHeight);
          ctx.clip();
          ctx.drawImage(magC, 0, 0);
          ctx.restore();
        }
      }
    },
    [
      isBrowserFramesMode,
      offscreenCanvases,
      totalFrames,
      video.browser_frames,
      magnifiedFrames,
      fWidth,
      fHeight,
      viewMode,
      wipePercent,
      showTrackBox,
      trackedBoxes,
    ],
  );

  const currentFrameIdx = Math.min(
    Math.max(0, Math.floor(currentTime * effectiveFps)),
    Math.max(0, (trackedBoxes?.length ?? totalFrames) - 1),
  );

  useEffect(() => {
    if (!isBrowserFramesMode) return;
    drawBrowserFrameAt(currentFrameIdx);
  }, [isBrowserFramesMode, currentFrameIdx, drawBrowserFrameAt]);

  useEffect(() => {
    if (!isBrowserFramesMode || !isPlaying || totalFrames === 0) return;

    let rafId = 0;
    let lastTs = performance.now();
    let cur = desiredTimeRef.current;

    const tick = (now: number) => {
      const dt = Math.min(0.1, (now - lastTs) / 1000);
      lastTs = now;
      cur += dt * playbackRate;

      const maxDur = totalFrames / effectiveFps;
      if (cur >= maxDur) {
        if (loop) {
          cur = cur % maxDur;
        } else {
          cur = maxDur;
          desiredTimeRef.current = cur;
          setCurrentTime(cur);
          setIsPlaying(false);
          return;
        }
      }

      desiredTimeRef.current = cur;
      setCurrentTime(cur);
      rafId = requestAnimationFrame(tick);
    };

    rafId = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(rafId);
  }, [isBrowserFramesMode, isPlaying, playbackRate, loop, totalFrames, effectiveFps]);

  useEffect(() => {
    desiredTimeRef.current = 0;
    setCurrentTime(0);
    setExportError(null);
    if (isBrowserFramesMode) {
      setIsPlaying(true);
    } else {
      wasPlayingRef.current = false;
      setIsPlaying(false);
      for (const el of [origRef.current, magRef.current]) {
        if (el) {
          el.pause();
          el.currentTime = 0;
        }
      }
    }
  }, [resultUrl, magnifiedFrames, isBrowserFramesMode]);

  useEffect(() => {
    if (isBrowserFramesMode) return;
    const v1 = origRef.current;
    const v2 = magRef.current;
    for (const el of [v1, v2]) {
      if (el) {
        el.playbackRate = playbackRate;
        el.loop = loop;
      }
    }
  }, [playbackRate, loop, viewMode, resultUrl, isBrowserFramesMode]);

  useEffect(() => {
    if (isBrowserFramesMode) return;
    const targetTime = desiredTimeRef.current;
    const shouldPlay = wasPlayingRef.current;
    const v1 = origRef.current;
    const v2 = magRef.current;
    if (!v1 || !v2) return;

    if (v1.readyState >= 1 && v2.readyState >= 1) {
      if (targetTime > 0) {
        v1.currentTime = targetTime;
        v2.currentTime = targetTime;
      }
      if (shouldPlay) {
        void Promise.all([v1.play(), v2.play()]).catch(() => setIsPlaying(false));
      }
    }
  }, [viewMode, isBrowserFramesMode]);

  const togglePlayPause = async () => {
    if (isBrowserFramesMode) {
      if (!isPlaying && currentTime >= canvasDuration - 0.02) {
        desiredTimeRef.current = 0;
        setCurrentTime(0);
      }
      setIsPlaying((prev) => !prev);
      return;
    }

    const v1 = origRef.current;
    const v2 = magRef.current;
    if (!v1 || !v2) return;

    if (isPlaying) {
      v1.pause();
      v2.pause();
      wasPlayingRef.current = false;
      setIsPlaying(false);
    } else {
      if (Math.abs(v2.currentTime - v1.currentTime) > 0.05) {
        v2.currentTime = v1.currentTime;
      }
      try {
        await Promise.all([v1.play(), v2.play()]);
        wasPlayingRef.current = true;
        setIsPlaying(true);
      } catch {
        wasPlayingRef.current = false;
        setIsPlaying(false);
      }
    }
  };

  const handleSeek = (nextTime: number) => {
    desiredTimeRef.current = nextTime;
    setCurrentTime(nextTime);
    if (!isBrowserFramesMode) {
      if (origRef.current) origRef.current.currentTime = nextTime;
      if (magRef.current) magRef.current.currentTime = nextTime;
    }
  };

  const handleOrigTimeUpdate = () => {
    const v1 = origRef.current;
    const v2 = magRef.current;
    if (!v1) return;
    desiredTimeRef.current = v1.currentTime;
    setCurrentTime(v1.currentTime);
    if (v2 && Math.abs(v2.currentTime - v1.currentTime) > 0.08) {
      v2.currentTime = v1.currentTime;
    }
  };

  const handleLoadedMetadata = () => {
    const v1 = origRef.current;
    const v2 = magRef.current;
    if (v1 && Number.isFinite(v1.duration) && v1.duration > 0) {
      setDuration(v1.duration);
    }
    if (v1 && v2 && desiredTimeRef.current > 0) {
      v1.currentTime = desiredTimeRef.current;
      v2.currentTime = desiredTimeRef.current;
      if (wasPlayingRef.current) {
        void Promise.all([v1.play(), v2.play()]).catch(() => setIsPlaying(false));
      }
    }
  };

  const handleEnded = () => {
    if (!loop) {
      wasPlayingRef.current = false;
      setIsPlaying(false);
    }
  };

  const handleBrowserDownload = async () => {
    if (!magnifiedFrames || isExporting) return;
    setIsExporting(true);
    setExportError(null);
    try {
      const { blob, extension } = await exportFramesToVideoBlob(
        magnifiedFrames,
        fWidth,
        fHeight,
        effectiveFps,
      );
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = `${video.video_id}_magnified.${extension}`;
      document.body.appendChild(a);
      a.click();
      a.remove();
      window.setTimeout(() => URL.revokeObjectURL(url), 4000);
    } catch (err) {
      setExportError(err instanceof Error ? err.message : 'Failed to export video.');
    } finally {
      setIsExporting(false);
    }
  };

  const effectiveDuration = Math.max(
    0.1,
    isBrowserFramesMode ? canvasDuration : duration || video.duration_seconds || 1,
  );
  const activeServerBox =
    !isBrowserFramesMode && showTrackBox && trackedBoxes
      ? trackedBoxes[Math.min(currentFrameIdx, trackedBoxes.length - 1)]
      : null;

  return (
    <section
      aria-label="Synchronized comparison player"
      className="flex flex-col gap-5 rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-4 shadow-xs sm:p-5"
    >
      {/* Header row */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-base font-semibold text-[var(--text-primary)]">
            Original vs. Magnified
          </h2>
          <p className="text-xs text-[var(--text-muted)]">
            Synchronized playback with side-by-side or split-screen wipe.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {hasTrackedBoxes && (
            <button
              type="button"
              onClick={() => setShowTrackBox((prev) => !prev)}
              aria-pressed={showTrackBox}
              className={`inline-flex min-h-[38px] cursor-pointer items-center gap-1.5 rounded-xl border px-3 py-1.5 text-xs font-semibold transition ${
                showTrackBox
                  ? 'border-[var(--success-border)] bg-[var(--success-bg)] text-[var(--success-text)]'
                  : 'border-[var(--border-strong)] bg-[var(--bg-surface-muted)] text-[var(--text-secondary)]'
              }`}
            >
              <Crosshair className="h-3.5 w-3.5" aria-hidden="true" />
              Track Box
            </button>
          )}

          <div className="inline-flex rounded-xl bg-[var(--bg-surface-muted)] p-1">
            <button
              type="button"
              onClick={() => setViewMode('side_by_side')}
              aria-pressed={viewMode === 'side_by_side'}
              className={`inline-flex min-h-[36px] cursor-pointer items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-semibold transition ${
                viewMode === 'side_by_side'
                  ? 'bg-[var(--accent-color)] text-[var(--accent-text)] shadow-xs'
                  : 'text-[var(--text-secondary)] hover:text-[var(--text-primary)]'
              }`}
            >
              <Columns2 className="h-3.5 w-3.5" aria-hidden="true" />
              Side-by-Side
            </button>
            <button
              type="button"
              onClick={() => setViewMode('wipe')}
              aria-pressed={viewMode === 'wipe'}
              className={`inline-flex min-h-[36px] cursor-pointer items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-semibold transition ${
                viewMode === 'wipe'
                  ? 'bg-[var(--accent-color)] text-[var(--accent-text)] shadow-xs'
                  : 'text-[var(--text-secondary)] hover:text-[var(--text-primary)]'
              }`}
            >
              <SplitSquareHorizontal className="h-3.5 w-3.5" aria-hidden="true" />
              Wipe
            </button>
          </div>

          {isBrowserFramesMode ? (
            <button
              type="button"
              onClick={handleBrowserDownload}
              disabled={isExporting}
              className="inline-flex min-h-[40px] cursor-pointer items-center gap-1.5 rounded-xl bg-[var(--accent-color)] px-3.5 py-2 text-xs font-semibold text-[var(--accent-text)] shadow-xs transition hover:bg-[var(--accent-hover)] disabled:cursor-wait disabled:opacity-70"
            >
              {isExporting ? (
                <>
                  <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden="true" />
                  Exporting...
                </>
              ) : (
                <>
                  <Download className="h-3.5 w-3.5" aria-hidden="true" />
                  Download MP4
                </>
              )}
            </button>
          ) : (
            resultUrl && (
              <a
                href={resultUrl}
                download={`${video.video_id}_magnified.mp4`}
                className="inline-flex min-h-[40px] items-center gap-1.5 rounded-xl bg-[var(--accent-color)] px-3.5 py-2 text-xs font-semibold text-[var(--accent-text)] shadow-xs transition hover:bg-[var(--accent-hover)]"
              >
                <Download className="h-3.5 w-3.5" aria-hidden="true" />
                Download MP4
              </a>
            )
          )}
        </div>
      </div>

      {exportError && (
        <div
          role="alert"
          className="rounded-lg border border-[var(--danger-border)] bg-[var(--danger-bg)] px-3 py-2 text-xs text-[var(--danger-text)]"
        >
          {exportError}
        </div>
      )}

      {/* Video / Canvas Stage */}
      {viewMode === 'side_by_side' ? (
        <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
          <div className="overflow-hidden rounded-xl border border-[var(--border-strong)] bg-black">
            <div className="flex items-center justify-between border-b border-white/10 bg-slate-900/90 px-3 py-1.5 text-xs font-medium text-slate-200">
              <span>Original</span>
              <span className="font-mono text-[11px] text-slate-400">
                {fWidth}&times;{fHeight}
              </span>
            </div>
            {isBrowserFramesMode ? (
              <canvas
                ref={origCanvasRef}
                width={fWidth}
                height={fHeight}
                style={{ aspectRatio: `${fWidth} / ${fHeight}` }}
                className="block w-full bg-black object-contain"
              />
            ) : (
              <div className="relative aspect-video w-full bg-black">
                <video
                  ref={origRef}
                  src={video.original_url}
                  playsInline
                  muted
                  loop={loop}
                  onLoadedMetadata={handleLoadedMetadata}
                  onTimeUpdate={handleOrigTimeUpdate}
                  onEnded={handleEnded}
                  className="block h-full w-full object-contain"
                />
                {activeServerBox && (
                  <svg
                    viewBox={`0 0 ${fWidth} ${fHeight}`}
                    className="pointer-events-none absolute inset-0 h-full w-full"
                  >
                    <g
                      transform={`translate(${activeServerBox[0]}, ${activeServerBox[1]}) rotate(${((activeServerBox[4] || 0) * 180) / Math.PI})`}
                    >
                      <rect
                        x={-activeServerBox[2] / 2}
                        y={-activeServerBox[3] / 2}
                        width={activeServerBox[2]}
                        height={activeServerBox[3]}
                        fill="none"
                        stroke="#22c55e"
                        strokeWidth={2}
                        strokeDasharray="5 3"
                      />
                    </g>
                  </svg>
                )}
              </div>
            )}
          </div>

          <div className="overflow-hidden rounded-xl border border-[var(--accent-color)] bg-black">
            <div className="flex items-center justify-between border-b border-white/10 bg-slate-900/90 px-3 py-1.5 text-xs font-medium text-slate-100">
              <span>Magnified</span>
              <span className="font-mono text-[11px] text-slate-400">
                {metrics
                  ? `${metrics.processed_width}×${metrics.processed_height}`
                  : `${fWidth}×${fHeight}`}
              </span>
            </div>
            {isBrowserFramesMode ? (
              <canvas
                ref={magCanvasRef}
                width={fWidth}
                height={fHeight}
                style={{ aspectRatio: `${fWidth} / ${fHeight}` }}
                className="block w-full bg-black object-contain"
              />
            ) : (
              <video
                ref={magRef}
                src={resultUrl ?? ''}
                playsInline
                muted
                loop={loop}
                className="block aspect-video w-full bg-black object-contain"
              />
            )}
          </div>
        </div>
      ) : (
        <div className="flex flex-col gap-3">
          <div
            style={{ aspectRatio: `${fWidth} / ${fHeight}` }}
            className="relative mx-auto w-full max-w-4xl overflow-hidden rounded-xl border border-[var(--border-strong)] bg-black select-none"
          >
            {isBrowserFramesMode ? (
              <canvas
                ref={wipeCanvasRef}
                width={fWidth}
                height={fHeight}
                className="absolute inset-0 h-full w-full object-contain"
              />
            ) : (
              <>
                <video
                  ref={origRef}
                  src={video.original_url}
                  playsInline
                  muted
                  loop={loop}
                  onLoadedMetadata={handleLoadedMetadata}
                  onTimeUpdate={handleOrigTimeUpdate}
                  onEnded={handleEnded}
                  className="absolute inset-0 h-full w-full object-contain"
                />
                <video
                  ref={magRef}
                  src={resultUrl ?? ''}
                  playsInline
                  muted
                  loop={loop}
                  style={{ clipPath: `inset(0 0 0 ${wipePercent}%)` }}
                  className="absolute inset-0 h-full w-full object-contain"
                />
              </>
            )}

            <span className="pointer-events-none absolute top-3 left-3 rounded-md bg-black/70 px-2 py-1 text-[11px] font-semibold text-white">
              Original
            </span>
            <span className="pointer-events-none absolute top-3 right-3 rounded-md bg-[var(--accent-color)] px-2 py-1 text-[11px] font-semibold text-[var(--accent-text)]">
              Magnified
            </span>

            <div
              aria-hidden="true"
              style={{ left: `${wipePercent}%` }}
              className="pointer-events-none absolute inset-y-0 w-0.5 -translate-x-1/2 bg-white shadow-[0_0_8px_rgba(0,0,0,0.8)]"
            >
              <div className="absolute top-1/2 left-1/2 flex h-7 w-7 -translate-x-1/2 -translate-y-1/2 items-center justify-center rounded-full border-2 border-white bg-[var(--accent-color)] text-[10px] font-bold text-[var(--accent-text)] shadow-md">
                &harr;
              </div>
            </div>

            <input
              type="range"
              aria-label="Split-screen wipe position"
              min={0}
              max={100}
              step={0.5}
              value={wipePercent}
              onChange={(e) => setWipePercent(Number(e.target.value))}
              className="absolute inset-0 z-10 h-full w-full cursor-ew-resize opacity-0"
            />
          </div>

          <div className="mx-auto flex w-full max-w-4xl items-center gap-3 text-xs text-[var(--text-muted)]">
            <label htmlFor={`${baseId}-wipe`} className="shrink-0 font-medium">
              Wipe Divider
            </label>
            <input
              id={`${baseId}-wipe`}
              type="range"
              min={0}
              max={100}
              step={1}
              value={wipePercent}
              onChange={(e) => setWipePercent(Number(e.target.value))}
              className="w-full"
            />
            <span className="w-10 text-right font-mono">{Math.round(wipePercent)}%</span>
          </div>
        </div>
      )}

      {/* Unified Playback Controls */}
      <div className="flex flex-wrap items-center gap-3 rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-surface-muted)]/70 px-3 py-3 sm:px-4">
        <button
          type="button"
          onClick={togglePlayPause}
          aria-label={isPlaying ? 'Pause synchronized playback' : 'Play synchronized playback'}
          className="inline-flex h-10 w-10 shrink-0 cursor-pointer items-center justify-center rounded-lg bg-[var(--accent-color)] text-[var(--accent-text)] transition hover:bg-[var(--accent-hover)]"
        >
          {isPlaying ? (
            <Pause className="h-4 w-4 fill-current" aria-hidden="true" />
          ) : (
            <Play className="h-4 w-4 fill-current" aria-hidden="true" />
          )}
        </button>

        <div className="flex min-w-[160px] flex-1 items-center gap-2.5">
          <span className="w-12 text-right font-mono text-xs text-[var(--text-secondary)]">
            {formatSeconds(currentTime)}
          </span>
          <input
            type="range"
            aria-label="Synchronized video timeline"
            min={0}
            max={effectiveDuration}
            step={0.01}
            value={Math.min(currentTime, effectiveDuration)}
            onChange={(e) => handleSeek(Number(e.target.value))}
            className="w-full"
          />
          <span className="w-12 font-mono text-xs text-[var(--text-muted)]">
            {formatSeconds(effectiveDuration)}
          </span>
        </div>

        <div className="flex items-center gap-2">
          <div className="inline-flex rounded-lg border border-[var(--border-strong)] bg-[var(--bg-surface)] p-0.5">
            {[0.25, 0.5, 1].map((rate) => (
              <button
                key={rate}
                type="button"
                onClick={() => setPlaybackRate(rate)}
                aria-pressed={playbackRate === rate}
                className={`min-h-[32px] cursor-pointer rounded-md px-2 py-1 font-mono text-xs font-medium transition ${
                  playbackRate === rate
                    ? 'bg-[var(--accent-color)] text-[var(--accent-text)]'
                    : 'text-[var(--text-secondary)] hover:text-[var(--text-primary)]'
                }`}
              >
                {rate}x
              </button>
            ))}
          </div>

          <button
            type="button"
            onClick={() => setLoop((prev) => !prev)}
            aria-pressed={loop}
            className={`inline-flex min-h-[34px] cursor-pointer items-center gap-1 rounded-lg border px-2.5 py-1.5 text-xs font-medium transition ${
              loop
                ? 'border-[var(--accent-color)] bg-[var(--accent-soft)] text-[var(--accent-color)]'
                : 'border-[var(--border-strong)] bg-[var(--bg-surface)] text-[var(--text-secondary)]'
            }`}
          >
            <Repeat className="h-3.5 w-3.5" aria-hidden="true" />
            Loop
          </button>
        </div>
      </div>

      {/* Metrics Summary */}
      {metrics && (
        <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
          <div className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-surface-muted)]/50 px-3.5 py-2.5">
            <span className="text-[11px] font-medium text-[var(--text-muted)] uppercase">
              Processed Resolution
            </span>
            <p className="mt-0.5 font-mono text-sm font-semibold text-[var(--text-primary)]">
              {metrics.processed_width} &times; {metrics.processed_height}
            </p>
          </div>

          <div className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-surface-muted)]/50 px-3.5 py-2.5">
            <span className="text-[11px] font-medium text-[var(--text-muted)] uppercase">
              Processing Time
            </span>
            <p className="mt-0.5 font-mono text-sm font-semibold text-[var(--text-primary)]">
              {metrics.processing_seconds.toFixed(2)}s
            </p>
          </div>

          <div className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-surface-muted)]/50 px-3.5 py-2.5">
            <span className="flex items-center gap-1 text-[11px] font-medium text-[var(--text-muted)] uppercase">
              <Gauge className="h-3.5 w-3.5" aria-hidden="true" />
              {metrics.stabilization_scope === 'roi'
                ? 'Target Jitter (ROI MSE)'
                : 'Camera Shake (MSE)'}
            </span>
            {metrics.stabilization_mse_before !== null &&
            metrics.stabilization_mse_after !== null ? (
              <p className="mt-0.5 font-mono text-sm font-semibold text-[var(--text-primary)]">
                {metrics.stabilization_mse_before.toFixed(1)} &rarr;{' '}
                {metrics.stabilization_mse_after.toFixed(1)}
                {metrics.stabilization_reduction_pct !== null && (
                  <span className="ml-1.5 text-xs text-[var(--success-text)]">
                    (-{metrics.stabilization_reduction_pct.toFixed(1)}%)
                  </span>
                )}
              </p>
            ) : (
              <p className="mt-0.5 text-sm font-medium text-[var(--text-secondary)]">
                Stabilization bypassed
              </p>
            )}
          </div>
        </div>
      )}
    </section>
  );
}
