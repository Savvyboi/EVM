import { useCallback, useEffect, useId, useMemo, useRef, useState } from 'react';
import {
  Columns2,
  Crosshair,
  Download,
  Flame,
  Gauge,
  Loader2,
  Pause,
  Play,
  Repeat,
  SplitSquareHorizontal,
} from 'lucide-react';
import type { JobMetrics, UploadResponse } from '../api/client';
import { exportFramesToVideoBlob } from '../engine/videoExport';
import { SignalChart } from './SignalChart';

interface ComparisonPlayerProps {
  video: UploadResponse;
  resultUrl: string | null;
  magnifiedFrames?: Uint8ClampedArray[];
  frameWidth?: number;
  frameHeight?: number;
  frameFps?: number;
  fLow: number;
  fHigh: number;
  metrics: JobMetrics | null;
}

type ViewMode = 'side_by_side' | 'wipe' | 'heatmap';

function formatSeconds(sec: number): string {
  if (!Number.isFinite(sec) || sec < 0) return '0:00.0';
  const mins = Math.floor(sec / 60);
  const rem = sec % 60;
  return `${mins}:${rem.toFixed(1).padStart(4, '0')}`;
}

function drawTrackingReticle(ctx: CanvasRenderingContext2D, box: number[]): void {
  const [cx, cy, w, h, angle] = box;
  ctx.save();
  ctx.translate(cx, cy);
  ctx.rotate(angle || 0);
  ctx.strokeStyle = '#22c55e';
  ctx.lineWidth = 2;
  ctx.setLineDash([5, 3]);
  ctx.strokeRect(-w / 2, -h / 2, w, h);
  ctx.setLineDash([]);

  ctx.beginPath();
  ctx.moveTo(-6, 0);
  ctx.lineTo(6, 0);
  ctx.moveTo(0, -6);
  ctx.lineTo(0, 6);
  ctx.stroke();
  ctx.restore();
}

function infernoColor(v: number): [number, number, number] {
  const t = Math.min(1, Math.max(0, v));
  if (t < 0.33) {
    const u = t / 0.33;
    return [Math.round(u * 140), Math.round(u * 25), Math.round(60 + u * 110)];
  }
  if (t < 0.66) {
    const u = (t - 0.33) / 0.33;
    return [Math.round(140 + u * 105), Math.round(25 + u * 95), Math.round(170 - u * 130)];
  }
  const u = (t - 0.66) / 0.34;
  return [245, Math.round(120 + u * 130), Math.round(40 + u * 140)];
}

export function ComparisonPlayer({
  video,
  resultUrl,
  magnifiedFrames,
  frameWidth,
  frameHeight,
  frameFps,
  fLow,
  fHigh,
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
  const heatmapCanvasRef = useRef<HTMLCanvasElement>(null);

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

  // Use metrics.processed_width/height so Server-mode SVG tracking overlay aligns accurately even on >640px inputs
  const fWidth = metrics?.processed_width ?? frameWidth ?? video.browser_width ?? video.width;
  const fHeight = metrics?.processed_height ?? frameHeight ?? video.browser_height ?? video.height;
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
    const heatC = document.createElement('canvas');
    heatC.width = fWidth;
    heatC.height = fHeight;
    const origCtx = origC.getContext('2d');
    const magCtx = magC.getContext('2d');
    const heatCtx = heatC.getContext('2d');
    if (!origCtx || !magCtx || !heatCtx) return null;

    return {
      origC,
      origCtx,
      origImgData: origCtx.createImageData(fWidth, fHeight),
      magC,
      magCtx,
      magImgData: magCtx.createImageData(fWidth, fHeight),
      heatC,
      heatCtx,
      heatImgData: heatCtx.createImageData(fWidth, fHeight),
    };
  }, [isBrowserFramesMode, fWidth, fHeight]);

  // Offscreen scratch canvases for Server-mode live Heatmap rendering
  const serverHeatScratch = useMemo(() => {
    if (isBrowserFramesMode) return null;
    const c1 = document.createElement('canvas');
    const c2 = document.createElement('canvas');
    c1.width = 240;
    c1.height = Math.max(96, Math.round((fHeight / Math.max(1, fWidth)) * 240));
    c2.width = c1.width;
    c2.height = c1.height;
    const ctx1 = c1.getContext('2d', { willReadFrequently: true });
    const ctx2 = c2.getContext('2d', { willReadFrequently: true });
    if (!ctx1 || !ctx2) return null;
    return {
      w: c1.width,
      h: c1.height,
      ctx1,
      ctx2,
      outImg: ctx1.createImageData(c1.width, c1.height),
    };
  }, [isBrowserFramesMode, fWidth, fHeight]);

  const drawBrowserFrameAt = useCallback(
    (frameIdx: number) => {
      if (!isBrowserFramesMode || !offscreenCanvases || totalFrames === 0) return;
      const idx = Math.max(0, Math.min(totalFrames - 1, frameIdx));
      const origRgba = video.browser_frames![idx];
      const magRgba = magnifiedFrames![idx];
      if (!origRgba || !magRgba) return;

      const {
        origC,
        origCtx,
        origImgData,
        magC,
        magCtx,
        magImgData,
        heatCtx,
        heatImgData,
      } = offscreenCanvases;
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
      } else if (viewMode === 'wipe') {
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
      } else {
        const hData = heatImgData.data;
        const len = origRgba.length;
        for (let i = 0; i < len; i += 4) {
          const r = origRgba[i];
          const g = origRgba[i + 1];
          const b = origRgba[i + 2];
          const gray = 0.299 * r + 0.587 * g + 0.114 * b;
          const diff = Math.hypot(magRgba[i] - r, magRgba[i + 1] - g, magRgba[i + 2] - b);
          const activity = Math.min(1, diff / 42);
          const [hr, hg, hb] = infernoColor(activity);
          const blend = Math.min(0.88, activity * 1.15);
          hData[i] = Math.round(gray * (1 - blend) + hr * blend);
          hData[i + 1] = Math.round(gray * (1 - blend) + hg * blend);
          hData[i + 2] = Math.round(gray * (1 - blend) + hb * blend);
          hData[i + 3] = 255;
        }
        const hCanvas = heatmapCanvasRef.current;
        const hCtx = hCanvas?.getContext('2d');
        if (hCtx) {
          heatCtx.putImageData(heatImgData, 0, 0);
          hCtx.drawImage(offscreenCanvases.heatC, 0, 0);
          if (box) drawTrackingReticle(hCtx, box);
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

  // Smooth rAF loop for Browser mode playback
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

  // Smooth rAF sync for Server-mode tracking reticle + live Heatmap rendering (fixes 4Hz timeupdate stutter)
  useEffect(() => {
    if (isBrowserFramesMode) return;
    let rafId = 0;

    const tickServer = () => {
      const v1 = origRef.current;
      const v2 = magRef.current;
      if (v1) {
        desiredTimeRef.current = v1.currentTime;
        setCurrentTime(v1.currentTime);
      }

      if (viewMode === 'heatmap' && v1 && v2 && serverHeatScratch && v1.readyState >= 2 && v2.readyState >= 2) {
        const { w, h, ctx1, ctx2, outImg } = serverHeatScratch;
        ctx1.drawImage(v1, 0, 0, w, h);
        ctx2.drawImage(v2, 0, 0, w, h);
        const d1 = ctx1.getImageData(0, 0, w, h).data;
        const d2 = ctx2.getImageData(0, 0, w, h).data;
        const o = outImg.data;
        for (let i = 0; i < d1.length; i += 4) {
          const gray = 0.299 * d1[i] + 0.587 * d1[i + 1] + 0.114 * d1[i + 2];
          const diff = Math.hypot(d2[i] - d1[i], d2[i + 1] - d1[i + 1], d2[i + 2] - d1[i + 2]);
          const activity = Math.min(1, diff / 42);
          const [hr, hg, hb] = infernoColor(activity);
          const blend = Math.min(0.88, activity * 1.15);
          o[i] = Math.round(gray * (1 - blend) + hr * blend);
          o[i + 1] = Math.round(gray * (1 - blend) + hg * blend);
          o[i + 2] = Math.round(gray * (1 - blend) + hb * blend);
          o[i + 3] = 255;
        }
        const hCanvas = heatmapCanvasRef.current;
        if (hCanvas) {
          if (hCanvas.width !== w || hCanvas.height !== h) {
            hCanvas.width = w;
            hCanvas.height = h;
          }
          hCanvas.getContext('2d')?.putImageData(outImg, 0, 0);
        }
      }

      if (isPlaying || viewMode === 'heatmap') {
        rafId = requestAnimationFrame(tickServer);
      }
    };

    if (isPlaying || viewMode === 'heatmap') {
      rafId = requestAnimationFrame(tickServer);
    }
    return () => cancelAnimationFrame(rafId);
  }, [isBrowserFramesMode, isPlaying, viewMode, serverHeatScratch]);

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

  const renderServerTrackingSvg = (box: number[]) => (
    <svg
      viewBox={`0 0 ${fWidth} ${fHeight}`}
      className="pointer-events-none absolute inset-0 h-full w-full"
    >
      <g
        transform={`translate(${box[0]}, ${box[1]}) rotate(${((box[4] || 0) * 180) / Math.PI})`}
      >
        <rect
          x={-box[2] / 2}
          y={-box[3] / 2}
          width={box[2]}
          height={box[3]}
          fill="none"
          stroke="#22c55e"
          strokeWidth={2}
          strokeDasharray="5 3"
        />
        <line x1={-6} y1={0} x2={6} y2={0} stroke="#22c55e" strokeWidth={2} />
        <line x1={0} y1={-6} x2={0} y2={6} stroke="#22c55e" strokeWidth={2} />
      </g>
    </svg>
  );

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
            Synchronized playback with side-by-side, split-screen wipe, or activity heatmap.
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
              className={`inline-flex min-h-[36px] cursor-pointer items-center gap-1.5 rounded-lg px-2.5 py-1.5 text-xs font-semibold transition ${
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
              className={`inline-flex min-h-[36px] cursor-pointer items-center gap-1.5 rounded-lg px-2.5 py-1.5 text-xs font-semibold transition ${
                viewMode === 'wipe'
                  ? 'bg-[var(--accent-color)] text-[var(--accent-text)] shadow-xs'
                  : 'text-[var(--text-secondary)] hover:text-[var(--text-primary)]'
              }`}
            >
              <SplitSquareHorizontal className="h-3.5 w-3.5" aria-hidden="true" />
              Wipe
            </button>
            <button
              type="button"
              onClick={() => setViewMode('heatmap')}
              aria-pressed={viewMode === 'heatmap'}
              className={`inline-flex min-h-[36px] cursor-pointer items-center gap-1.5 rounded-lg px-2.5 py-1.5 text-xs font-semibold transition ${
                viewMode === 'heatmap'
                  ? 'bg-[var(--accent-color)] text-[var(--accent-text)] shadow-xs'
                  : 'text-[var(--text-secondary)] hover:text-[var(--text-primary)]'
              }`}
            >
              <Flame className="h-3.5 w-3.5" aria-hidden="true" />
              Heatmap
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
              <div
                style={{ aspectRatio: `${fWidth} / ${fHeight}` }}
                className="relative w-full bg-black"
              >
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
                {activeServerBox && renderServerTrackingSvg(activeServerBox)}
              </div>
            )}
          </div>

          <div className="overflow-hidden rounded-xl border border-[var(--accent-color)] bg-black">
            <div className="flex items-center justify-between border-b border-white/10 bg-slate-900/90 px-3 py-1.5 text-xs font-medium text-slate-100">
              <span>Magnified</span>
              <span className="font-mono text-[11px] text-slate-400">
                {fWidth}&times;{fHeight}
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
                style={{ aspectRatio: `${fWidth} / ${fHeight}` }}
                className="block w-full bg-black object-contain"
              />
            )}
          </div>
        </div>
      ) : viewMode === 'wipe' ? (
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
                {activeServerBox && renderServerTrackingSvg(activeServerBox)}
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
      ) : (
        /* Activity Heatmap View */
        <div className="flex flex-col gap-2">
          <div
            style={{ aspectRatio: `${fWidth} / ${fHeight}` }}
            className="relative mx-auto w-full max-w-4xl overflow-hidden rounded-xl border border-[var(--accent-color)] bg-black select-none"
          >
            {!isBrowserFramesMode && (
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
                  className="hidden"
                />
                <video
                  ref={magRef}
                  src={resultUrl ?? ''}
                  playsInline
                  muted
                  loop={loop}
                  className="hidden"
                />
              </>
            )}
            <canvas
              ref={heatmapCanvasRef}
              width={fWidth}
              height={fHeight}
              className="block h-full w-full object-contain"
            />
            {!isBrowserFramesMode && activeServerBox && renderServerTrackingSvg(activeServerBox)}
            <span className="pointer-events-none absolute top-3 left-3 rounded-md bg-black/75 px-2.5 py-1 text-[11px] font-semibold text-white">
              Activity Heatmap (|Magnified &minus; Original|)
            </span>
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

      {/* Waveform & FFT Spectrum + BPM Readout */}
      {metrics?.signal_analysis && (
        <SignalChart
          analysis={metrics.signal_analysis}
          currentTime={currentTime}
          fLow={fLow}
          fHigh={fHigh}
        />
      )}
    </section>
  );
}
