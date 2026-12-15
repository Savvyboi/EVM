import { useCallback, useEffect, useId, useMemo, useRef, useState } from 'react';
import {
  Activity,
  AlertTriangle,
  BookmarkPlus,
  CheckCircle2,
  Columns2,
  Crosshair,
  Download,
  Flame,
  Gauge,
  HeartPulse,
  Info,
  Loader2,
  Map as MapIcon,
  Pause,
  Play,
  Repeat,
  ShieldCheck,
  Sparkles,
  SplitSquareHorizontal,
  Square,
  Volume2,
  Waves,
} from 'lucide-react';
import type { JobMetrics, ProbeSignal, ScaleCalibration, UploadResponse } from '../api/client';
import {
  exportAnnotatedFramesToVideoBlob,
  exportFramesToVideoBlob,
} from '../engine/videoExport';
import {
  encodeWavBlob,
  playVibrationAudio,
  prepareAudioSamples,
} from '../engine/visualAudio';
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
  calibration?: ScaleCalibration | null;
  metrics: JobMetrics | null;
  onExportCsv?: () => void;
  onExportJson?: () => void;
  onSaveSession?: () => void;
}

type ViewMode =
  | 'side_by_side'
  | 'wipe'
  | 'amplified'
  | 'residual'
  | 'freq_map'
  | 'phase_map'
  | 'acoustic_map'
  | 'kymograph'
  | 'heatmap'
  | 'ods_phase';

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

function drawProbePins(
  ctx: CanvasRenderingContext2D,
  probes: ProbeSignal[],
  scaleX: number,
  scaleY: number,
): void {
  for (const p of probes) {
    const px = p.x * scaleX;
    const py = p.y * scaleY;
    ctx.save();
    ctx.fillStyle = p.color;
    ctx.strokeStyle = '#ffffff';
    ctx.lineWidth = 1.75;
    ctx.beginPath();
    ctx.arc(px, py, 5, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();

    ctx.font = 'bold 10px ui-monospace, monospace';
    ctx.fillStyle = 'rgba(15, 23, 42, 0.85)';
    const tw = ctx.measureText(p.label).width;
    ctx.fillRect(px + 6, py - 7, tw + 6, 14);
    ctx.fillStyle = '#ffffff';
    ctx.textBaseline = 'middle';
    ctx.fillText(p.label, px + 9, py);
    ctx.restore();
  }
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

function fillOdsPhasePixels(
  origData: Uint8ClampedArray,
  magData: Uint8ClampedArray,
  outData: Uint8ClampedArray,
): void {
  for (let i = 0; i < origData.length; i += 4) {
    const r0 = origData[i];
    const g0 = origData[i + 1];
    const b0 = origData[i + 2];
    const y0 = 0.299 * r0 + 0.587 * g0 + 0.114 * b0;
    const y1 = 0.299 * magData[i] + 0.587 * magData[i + 1] + 0.114 * magData[i + 2];
    const signedDiff = y1 - y0;
    const mag = Math.min(1, Math.abs(signedDiff) / 28);
    const blend = Math.min(0.85, mag * 1.15);

    // Cyan (+phase / expanding) vs Magenta (-phase / contracting)
    const tr = signedDiff >= 0 ? 34 : 236;
    const tg = signedDiff >= 0 ? 211 : 72;
    const tb = signedDiff >= 0 ? 238 : 153;

    const base = y0 * 0.7;
    outData[i] = Math.round(base * (1 - blend) + tr * blend);
    outData[i + 1] = Math.round(base * (1 - blend) + tg * blend);
    outData[i + 2] = Math.round(base * (1 - blend) + tb * blend);
    outData[i + 3] = 255;
  }
}

function drawOdsQuiverArrows(
  origData: Uint8ClampedArray,
  magData: Uint8ClampedArray,
  w: number,
  h: number,
  ctxOverlay: CanvasRenderingContext2D,
): void {
  const step = Math.max(16, Math.round(Math.min(w, h) / 12));
  ctxOverlay.save();
  ctxOverlay.strokeStyle = 'rgba(255, 255, 255, 0.85)';
  ctxOverlay.lineWidth = 1.25;
  for (let y = step; y < h - step; y += step) {
    for (let x = step; x < w - step; x += step) {
      const idx = (y * w + x) * 4;
      const dY =
        0.299 * (magData[idx] - origData[idx]) +
        0.587 * (magData[idx + 1] - origData[idx + 1]) +
        0.114 * (magData[idx + 2] - origData[idx + 2]);
      if (Math.abs(dY) < 6) continue;

      const rIdx = (y * w + x + 1) * 4;
      const lIdx = (y * w + x - 1) * 4;
      const bIdx = ((y + 1) * w + x) * 4;
      const tIdx = ((y - 1) * w + x) * 4;
      const gx = origData[rIdx] - origData[lIdx];
      const gy = origData[bIdx] - origData[tIdx];
      const gNorm = Math.hypot(gx, gy);
      if (gNorm < 4) continue;

      const len = Math.max(-10, Math.min(10, (dY / 18) * 9));
      const vx = (gx / gNorm) * len;
      const vy = (gy / gNorm) * len;
      ctxOverlay.beginPath();
      ctxOverlay.moveTo(x, y);
      ctxOverlay.lineTo(x + vx, y + vy);
      ctxOverlay.stroke();
      ctxOverlay.fillStyle = dY >= 0 ? '#22d3ee' : '#ec4899';
      ctxOverlay.fillRect(x + vx - 1.5, y + vy - 1.5, 3, 3);
    }
  }
  ctxOverlay.restore();
}

function hsvToRgb(h: number, s: number, v: number): [number, number, number] {
  const c = v * s;
  const x = c * (1 - Math.abs(((h / 60) % 2) - 1));
  const m = v - c;
  let r = 0;
  let g = 0;
  let b = 0;
  if (h < 60) {
    r = c;
    g = x;
  } else if (h < 120) {
    r = x;
    g = c;
  } else if (h < 180) {
    g = c;
    b = x;
  } else if (h < 240) {
    g = x;
    b = c;
  } else if (h < 300) {
    r = x;
    b = c;
  } else {
    r = c;
    b = x;
  }
  return [
    Math.round((r + m) * 255),
    Math.round((g + m) * 255),
    Math.round((b + m) * 255),
  ];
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
  calibration = null,
  metrics,
  onExportCsv,
  onExportJson,
  onSaveSession,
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
  const kymoStripCanvasRef = useRef<HTMLCanvasElement>(null);
  const audioStopRef = useRef<(() => void) | null>(null);

  const [viewMode, setViewMode] = useState<ViewMode>('side_by_side');
  const [wipePercent, setWipePercent] = useState(50);
  const [residualGain, setResidualGain] = useState(5);
  const [residualColormap, setResidualColormap] = useState<'diverging' | 'gray'>('diverging');
  const [kymoAxis, setKymoAxis] = useState<'horizontal' | 'vertical'>('horizontal');
  const [kymoSliceFrac, setKymoSliceFrac] = useState(0.5);
  const [audioSpeed, setAudioSpeed] = useState<1 | 10 | 50>(10);
  const [isPlayingAudio, setIsPlayingAudio] = useState(false);
  const [includeHud, setIncludeHud] = useState(true);
  const [sessionSavedToast, setSessionSavedToast] = useState(false);
  const [isPlaying, setIsPlaying] = useState(isBrowserFramesMode);
  const [currentTime, setCurrentTime] = useState(0);
  const [duration, setDuration] = useState(video.duration_seconds || 0);
  const [playbackRate, setPlaybackRate] = useState<number>(1);
  const [loop, setLoop] = useState(true);
  const [showTrackBox, setShowTrackBox] = useState(true);
  const [isExporting, setIsExporting] = useState(false);
  const [isExportingAnnotated, setIsExportingAnnotated] = useState(false);
  const [exportError, setExportError] = useState<string | null>(null);

  const desiredTimeRef = useRef(0);
  const wasPlayingRef = useRef(false);

  const fWidth = metrics?.processed_width ?? frameWidth ?? video.browser_width ?? video.width;
  const fHeight = metrics?.processed_height ?? frameHeight ?? video.browser_height ?? video.height;
  const playFps = frameFps ?? video.fps ?? 24;
  const effectiveSignalFps = metrics?.effective_fps ?? playFps;
  const totalFrames = isBrowserFramesMode
    ? Math.min(video.browser_frames!.length, magnifiedFrames!.length)
    : 0;
  const canvasDuration = isBrowserFramesMode ? totalFrames / playFps : duration;
  const trackedBoxes = metrics?.tracked_boxes ?? null;
  const hasTrackedBoxes = Boolean(trackedBoxes && trackedBoxes.length > 0);
  const probes = metrics?.signal_analysis?.probe_signals ?? [];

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

  const spatialMapCanvas = useMemo(() => {
    const sa = metrics?.signal_analysis;
    const sm = sa?.spatial_maps;
    const isSpatial = viewMode === 'freq_map' || viewMode === 'phase_map' || viewMode === 'acoustic_map';
    if (!sm || !isSpatial) return null;
    if (viewMode === 'acoustic_map' && !sa?.acoustic_coherence_grid) return null;
    const mapC = document.createElement('canvas');
    mapC.width = sm.grid_w;
    mapC.height = sm.grid_h;
    const mCtx = mapC.getContext('2d');
    if (!mCtx) return null;
    const img = mCtx.createImageData(sm.grid_w, sm.grid_h);
    const fSpan = Math.max(0.1, fHigh - fLow);
    const acGrid = sa?.acoustic_coherence_grid ?? [];
    for (let c = 0; c < sm.grid_w * sm.grid_h; c++) {
      const amp = sm.amp_norm[c] ?? 0;
      const o = c * 4;
      if (viewMode === 'acoustic_map') {
        const coh = acGrid[c] ?? 0;
        const [r, g, b] = infernoColor(coh);
        img.data[o] = r;
        img.data[o + 1] = g;
        img.data[o + 2] = b;
        img.data[o + 3] = Math.round(35 + coh * 195);
      } else if (viewMode === 'freq_map') {
        const normF = Math.min(1, Math.max(0, ((sm.dom_freq_hz[c] ?? fLow) - fLow) / fSpan));
        const [r, g, b] = infernoColor(normF);
        img.data[o] = r;
        img.data[o + 1] = g;
        img.data[o + 2] = b;
        img.data[o + 3] = Math.round(70 + amp * 150);
      } else {
        const phDeg = ((sm.phase_offset_rad[c] ?? 0) * 180) / Math.PI;
        const ph = ((phDeg + 180) % 360 + 360) % 360;
        const [r, g, b] = hsvToRgb(ph, 0.9, 0.95);
        img.data[o] = r;
        img.data[o + 1] = g;
        img.data[o + 2] = b;
        img.data[o + 3] = Math.round(65 + amp * 145);
      }
    }
    mCtx.putImageData(img, 0, 0);
    return mapC;
  }, [metrics?.signal_analysis, viewMode, fLow, fHigh]);

  useEffect(() => {
    if (!isBrowserFramesMode && viewMode === 'kymograph') {
      setViewMode('side_by_side');
    } else if (
      (viewMode === 'freq_map' || viewMode === 'phase_map') &&
      !metrics?.signal_analysis?.spatial_maps
    ) {
      setViewMode('side_by_side');
    } else if (
      viewMode === 'acoustic_map' &&
      !metrics?.signal_analysis?.acoustic_coherence_grid
    ) {
      setViewMode('side_by_side');
    }
  }, [isBrowserFramesMode, viewMode, metrics?.signal_analysis]);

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
      const pScaleX = fWidth / Math.max(1, video.width);
      const pScaleY = fHeight / Math.max(1, video.height);

      if (viewMode === 'side_by_side') {
        const oCtx = origCanvasRef.current?.getContext('2d');
        if (oCtx) {
          oCtx.drawImage(origC, 0, 0);
          if (box) drawTrackingReticle(oCtx, box);
        }
        const mCtx = magCanvasRef.current?.getContext('2d');
        if (mCtx) {
          mCtx.drawImage(magC, 0, 0);
          if (probes.length > 0) drawProbePins(mCtx, probes, pScaleX, pScaleY);
        }
      } else if (viewMode === 'amplified') {
        const hCtx = heatmapCanvasRef.current?.getContext('2d');
        if (hCtx) {
          hCtx.drawImage(magC, 0, 0);
          if (box) drawTrackingReticle(hCtx, box);
          if (probes.length > 0) drawProbePins(hCtx, probes, pScaleX, pScaleY);
        }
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
          if (probes.length > 0) drawProbePins(ctx, probes, pScaleX, pScaleY);
        }
      } else if (viewMode === 'residual') {
        const hCanvas = heatmapCanvasRef.current;
        const hCtx = hCanvas?.getContext('2d');
        if (hCtx) {
          const rData = heatImgData.data;
          for (let i = 0; i < origRgba.length; i += 4) {
            const dr = (magRgba[i] - origRgba[i]) * residualGain;
            const dg = (magRgba[i + 1] - origRgba[i + 1]) * residualGain;
            const db = (magRgba[i + 2] - origRgba[i + 2]) * residualGain;
            const lum = 0.299 * dr + 0.587 * dg + 0.114 * db;
            if (residualColormap === 'gray') {
              const v = Math.min(255, Math.max(0, Math.round(128 + lum)));
              rData[i] = v;
              rData[i + 1] = v;
              rData[i + 2] = v;
            } else {
              const mag = Math.min(1, Math.abs(lum) / 96);
              if (lum >= 0) {
                rData[i] = 24;
                rData[i + 1] = Math.round(40 + 185 * mag);
                rData[i + 2] = Math.round(80 + 175 * mag);
              } else {
                rData[i] = Math.round(80 + 175 * mag);
                rData[i + 1] = Math.round(32 + 95 * (1 - mag));
                rData[i + 2] = Math.round(60 + 110 * mag);
              }
            }
            rData[i + 3] = 255;
          }
          heatCtx.putImageData(heatImgData, 0, 0);
          hCtx.drawImage(offscreenCanvases.heatC, 0, 0);
          if (box) drawTrackingReticle(hCtx, box);
        }
      } else if (
        (viewMode === 'freq_map' || viewMode === 'phase_map' || viewMode === 'acoustic_map') &&
        spatialMapCanvas
      ) {
        const hCanvas = heatmapCanvasRef.current;
        const hCtx = hCanvas?.getContext('2d');
        if (hCtx) {
          hCtx.drawImage(magC, 0, 0);
          hCtx.save();
          hCtx.imageSmoothingEnabled = true;
          hCtx.drawImage(spatialMapCanvas, 0, 0, fWidth, fHeight);
          hCtx.restore();
          if (box) drawTrackingReticle(hCtx, box);
          if (probes.length > 0) drawProbePins(hCtx, probes, pScaleX, pScaleY);
        }
      } else if (viewMode === 'kymograph') {
        const hCtx = heatmapCanvasRef.current?.getContext('2d');
        if (hCtx) {
          hCtx.drawImage(magC, 0, 0);
          hCtx.save();
          hCtx.strokeStyle = '#22c55e';
          hCtx.lineWidth = 2;
          hCtx.setLineDash([6, 3]);
          hCtx.beginPath();
          if (kymoAxis === 'horizontal') {
            const sy = Math.round(kymoSliceFrac * (fHeight - 1));
            hCtx.moveTo(0, sy);
            hCtx.lineTo(fWidth, sy);
          } else {
            const sx = Math.round(kymoSliceFrac * (fWidth - 1));
            hCtx.moveTo(sx, 0);
            hCtx.lineTo(sx, fHeight);
          }
          hCtx.stroke();
          hCtx.restore();
          if (probes.length > 0) drawProbePins(hCtx, probes, pScaleX, pScaleY);
        }
      } else if (viewMode === 'ods_phase') {
        const hCanvas = heatmapCanvasRef.current;
        const hCtx = hCanvas?.getContext('2d');
        if (hCtx) {
          fillOdsPhasePixels(origRgba, magRgba, heatImgData.data);
          heatCtx.putImageData(heatImgData, 0, 0);
          hCtx.drawImage(offscreenCanvases.heatC, 0, 0);
          drawOdsQuiverArrows(origRgba, magRgba, fWidth, fHeight, hCtx);
          if (box) drawTrackingReticle(hCtx, box);
          if (probes.length > 0) drawProbePins(hCtx, probes, pScaleX, pScaleY);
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
          if (probes.length > 0) drawProbePins(hCtx, probes, pScaleX, pScaleY);
        }
      }
    },
    [
      isBrowserFramesMode,
      offscreenCanvases,
      totalFrames,
      video.browser_frames,
      video.width,
      video.height,
      magnifiedFrames,
      fWidth,
      fHeight,
      fLow,
      fHigh,
      viewMode,
      wipePercent,
      residualGain,
      residualColormap,
      kymoAxis,
      kymoSliceFrac,
      spatialMapCanvas,
      showTrackBox,
      trackedBoxes,
      probes,
    ],
  );

  const currentFrameIdx = Math.min(
    Math.max(0, Math.floor(currentTime * playFps)),
    Math.max(0, (trackedBoxes?.length ?? totalFrames) - 1),
  );

  useEffect(() => {
    if (!isBrowserFramesMode) return;
    drawBrowserFrameAt(currentFrameIdx);
  }, [isBrowserFramesMode, currentFrameIdx, drawBrowserFrameAt]);

  // Render live interactive Kymograph strip (X-T or Y-T) purely from magnifiedFrames
  useEffect(() => {
    if (viewMode !== 'kymograph' || !magnifiedFrames || magnifiedFrames.length < 2) return;
    const kc = kymoStripCanvasRef.current;
    if (!kc) return;
    const nT = magnifiedFrames.length;
    const spatialLen = kymoAxis === 'horizontal' ? fWidth : fHeight;
    kc.width = nT;
    kc.height = spatialLen;
    const kctx = kc.getContext('2d');
    if (!kctx) return;

    const img = kctx.createImageData(nT, spatialLen);
    if (kymoAxis === 'horizontal') {
      const sy = Math.min(fHeight - 1, Math.max(0, Math.round(kymoSliceFrac * (fHeight - 1))));
      for (let t = 0; t < nT; t++) {
        const fr = magnifiedFrames[t];
        for (let x = 0; x < fWidth; x++) {
          const src = (sy * fWidth + x) * 4;
          const dst = (x * nT + t) * 4;
          img.data[dst] = fr[src];
          img.data[dst + 1] = fr[src + 1];
          img.data[dst + 2] = fr[src + 2];
          img.data[dst + 3] = 255;
        }
      }
    } else {
      const sx = Math.min(fWidth - 1, Math.max(0, Math.round(kymoSliceFrac * (fWidth - 1))));
      for (let t = 0; t < nT; t++) {
        const fr = magnifiedFrames[t];
        for (let y = 0; y < fHeight; y++) {
          const src = (y * fWidth + sx) * 4;
          const dst = (y * nT + t) * 4;
          img.data[dst] = fr[src];
          img.data[dst + 1] = fr[src + 1];
          img.data[dst + 2] = fr[src + 2];
          img.data[dst + 3] = 255;
        }
      }
    }
    kctx.putImageData(img, 0, 0);
  }, [viewMode, magnifiedFrames, fWidth, fHeight, kymoAxis, kymoSliceFrac]);

  useEffect(() => {
    return () => {
      audioStopRef.current?.();
      audioStopRef.current = null;
    };
  }, []);

  useEffect(() => {
    if (!isBrowserFramesMode || !isPlaying || totalFrames === 0) return;

    let rafId = 0;
    let lastTs = performance.now();
    let cur = desiredTimeRef.current;

    const tick = (now: number) => {
      const dt = Math.min(0.1, (now - lastTs) / 1000);
      lastTs = now;
      cur += dt * playbackRate;

      const maxDur = totalFrames / playFps;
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
  }, [isBrowserFramesMode, isPlaying, playbackRate, loop, totalFrames, playFps]);

  useEffect(() => {
    if (isBrowserFramesMode) return;
    let rafId = 0;
    const needsOverlayCanvas =
      viewMode === 'amplified' ||
      viewMode === 'residual' ||
      viewMode === 'freq_map' ||
      viewMode === 'phase_map' ||
      viewMode === 'acoustic_map' ||
      viewMode === 'heatmap' ||
      viewMode === 'ods_phase';

    const tickServer = () => {
      const v1 = origRef.current;
      const v2 = magRef.current;
      if (v1) {
        desiredTimeRef.current = v1.currentTime;
        setCurrentTime(v1.currentTime);
      }

      if (needsOverlayCanvas && v1 && v2 && serverHeatScratch && v1.readyState >= 2 && v2.readyState >= 2) {
        const { w, h, ctx1, ctx2, outImg } = serverHeatScratch;
        ctx1.drawImage(v1, 0, 0, w, h);
        ctx2.drawImage(v2, 0, 0, w, h);
        const d1 = ctx1.getImageData(0, 0, w, h).data;
        const d2 = ctx2.getImageData(0, 0, w, h).data;
        const o = outImg.data;
        const hCanvas = heatmapCanvasRef.current;
        const hCtx = hCanvas?.getContext('2d');

        if (hCanvas && hCtx) {
          if (hCanvas.width !== w || hCanvas.height !== h) {
            hCanvas.width = w;
            hCanvas.height = h;
          }
          if (viewMode === 'amplified') {
            hCtx.drawImage(v2, 0, 0, w, h);
          } else if (viewMode === 'residual') {
            for (let i = 0; i < d1.length; i += 4) {
              const dr = (d2[i] - d1[i]) * residualGain;
              const dg = (d2[i + 1] - d1[i + 1]) * residualGain;
              const db = (d2[i + 2] - d1[i + 2]) * residualGain;
              const lum = 0.299 * dr + 0.587 * dg + 0.114 * db;
              if (residualColormap === 'gray') {
                const v = Math.min(255, Math.max(0, Math.round(128 + lum)));
                o[i] = v;
                o[i + 1] = v;
                o[i + 2] = v;
              } else {
                const mag = Math.min(1, Math.abs(lum) / 96);
                if (lum >= 0) {
                  o[i] = 24;
                  o[i + 1] = Math.round(40 + 185 * mag);
                  o[i + 2] = Math.round(80 + 175 * mag);
                } else {
                  o[i] = Math.round(80 + 175 * mag);
                  o[i + 1] = Math.round(32 + 95 * (1 - mag));
                  o[i + 2] = Math.round(60 + 110 * mag);
                }
              }
              o[i + 3] = 255;
            }
            hCtx.putImageData(outImg, 0, 0);
          } else if (
            (viewMode === 'freq_map' || viewMode === 'phase_map' || viewMode === 'acoustic_map') &&
            spatialMapCanvas
          ) {
            hCtx.drawImage(v2, 0, 0, w, h);
            hCtx.save();
            hCtx.imageSmoothingEnabled = true;
            hCtx.drawImage(spatialMapCanvas, 0, 0, w, h);
            hCtx.restore();
          } else if (viewMode === 'ods_phase') {
            fillOdsPhasePixels(d1, d2, o);
            hCtx.putImageData(outImg, 0, 0);
            drawOdsQuiverArrows(d1, d2, w, h, hCtx);
          } else {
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
            hCtx.putImageData(outImg, 0, 0);
          }
        }
      }

      if (isPlaying || needsOverlayCanvas) {
        rafId = requestAnimationFrame(tickServer);
      }
    };

    if (isPlaying || needsOverlayCanvas) {
      rafId = requestAnimationFrame(tickServer);
    }
    return () => cancelAnimationFrame(rafId);
  }, [isBrowserFramesMode, isPlaying, viewMode, serverHeatScratch, residualGain, residualColormap, spatialMapCanvas]);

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

  const triggerDownload = (blob: Blob, filename: string) => {
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    window.setTimeout(() => URL.revokeObjectURL(url), 4000);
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
        playFps,
      );
      triggerDownload(blob, `${video.video_id}_magnified.${extension}`);
    } catch (err) {
      setExportError(err instanceof Error ? err.message : 'Failed to export video.');
    } finally {
      setIsExporting(false);
    }
  };

  const handleBrowserAnnotatedDownload = async () => {
    if (!magnifiedFrames || isExportingAnnotated) return;
    setIsExportingAnnotated(true);
    setExportError(null);
    try {
      const { blob, extension } = await exportAnnotatedFramesToVideoBlob(
        magnifiedFrames,
        fWidth,
        fHeight,
        playFps,
        metrics,
        [video.width, video.height],
        calibration,
        includeHud,
      );
      triggerDownload(blob, `${video.video_id}_annotated.${extension}`);
    } catch (err) {
      setExportError(err instanceof Error ? err.message : 'Failed to export annotated video.');
    } finally {
      setIsExportingAnnotated(false);
    }
  };

  const audioWaveSource =
    metrics?.signal_analysis?.audio_waveform && metrics.signal_analysis.audio_waveform.length > 8
      ? metrics.signal_analysis.audio_waveform
      : metrics?.signal_analysis?.waveform && metrics.signal_analysis.waveform.length > 8
        ? metrics.signal_analysis.waveform
        : null;

  const handleToggleAudio = () => {
    if (isPlayingAudio) {
      audioStopRef.current?.();
      audioStopRef.current = null;
      setIsPlayingAudio(false);
      return;
    }
    if (!audioWaveSource) return;
    setIsPlayingAudio(true);
    const ctrl = playVibrationAudio(audioWaveSource, effectiveSignalFps, audioSpeed, () => {
      setIsPlayingAudio(false);
      audioStopRef.current = null;
    });
    audioStopRef.current = ctrl.stop;
  };

  const handleExportWav = () => {
    if (!audioWaveSource) return;
    const samples = prepareAudioSamples(audioWaveSource, effectiveSignalFps, audioSpeed, 44100);
    const wavBlob = encodeWavBlob(samples, 44100);
    triggerDownload(wavBlob, `${video.video_id}_visual_mic_${audioSpeed}x.wav`);
  };

  const effectiveDuration = Math.max(
    0.1,
    isBrowserFramesMode ? canvasDuration : duration || video.duration_seconds || 1,
  );
  const chartTime =
    effectiveDuration > 0
      ? (currentTime / effectiveDuration) *
        (totalFrames > 0 ? totalFrames / effectiveSignalFps : effectiveDuration)
      : currentTime;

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

  const qualityScore = metrics?.quality_score ?? null;
  const qualityWarnings = metrics?.quality_warnings ?? [];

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
            Synchronized comparison with Wipe, Activity Heatmap, and ODS Phase Quiver views.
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

          <div className="inline-flex flex-wrap rounded-xl bg-[var(--bg-surface-muted)] p-1">
            {(
              [
                { id: 'side_by_side', label: 'Side-by-Side', icon: Columns2 },
                { id: 'wipe', label: 'Wipe', icon: SplitSquareHorizontal },
                { id: 'amplified', label: 'Amplified', icon: Play },
                { id: 'residual', label: 'Residual', icon: Flame },
                { id: 'heatmap', label: 'Heatmap', icon: Flame },
                { id: 'ods_phase', label: 'ODS Phase', icon: Waves },
                ...(metrics?.signal_analysis?.spatial_maps
                  ? [
                      { id: 'freq_map' as const, label: 'Freq Map', icon: MapIcon },
                      { id: 'phase_map' as const, label: 'Phase Map', icon: Activity },
                    ]
                  : []),
                ...(metrics?.signal_analysis?.acoustic_coherence_grid
                  ? [{ id: 'acoustic_map' as const, label: 'Acoustic Map', icon: Volume2 }]
                  : []),
                ...(isBrowserFramesMode
                  ? [{ id: 'kymograph' as const, label: 'Kymograph', icon: Columns2 }]
                  : []),
              ] as const
            ).map((item) => {
              const IconComp = item.icon;
              const active = viewMode === item.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => setViewMode(item.id)}
                  aria-pressed={active}
                  className={`inline-flex min-h-[34px] cursor-pointer items-center gap-1 rounded-lg px-2 py-1 text-xs font-semibold transition ${
                    active
                      ? 'bg-[var(--accent-color)] text-[var(--accent-text)] shadow-xs'
                      : 'text-[var(--text-secondary)] hover:text-[var(--text-primary)]'
                  }`}
                >
                  <IconComp className="h-3.5 w-3.5" aria-hidden="true" />
                  {item.label}
                </button>
              );
            })}
          </div>

          {isBrowserFramesMode ? (
            <div className="flex flex-wrap items-center gap-1.5">
              <button
                type="button"
                onClick={handleBrowserDownload}
                disabled={isExporting}
                className="inline-flex min-h-[40px] cursor-pointer items-center gap-1.5 rounded-xl bg-[var(--accent-color)] px-3 py-2 text-xs font-semibold text-[var(--accent-text)] shadow-xs transition hover:bg-[var(--accent-hover)] disabled:cursor-wait disabled:opacity-70"
              >
                {isExporting ? (
                  <>
                    <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden="true" />
                    Exporting...
                  </>
                ) : (
                  <>
                    <Download className="h-3.5 w-3.5" aria-hidden="true" />
                    MP4
                  </>
                )}
              </button>
              <button
                type="button"
                onClick={handleBrowserAnnotatedDownload}
                disabled={isExportingAnnotated}
                title="Download MP4 with optional telemetry HUD & calibration scale bar"
                className="inline-flex min-h-[40px] cursor-pointer items-center gap-1.5 rounded-xl border border-[var(--border-strong)] bg-[var(--bg-surface-muted)] px-3 py-2 text-xs font-semibold text-[var(--text-primary)] transition hover:border-[var(--accent-color)] disabled:cursor-wait disabled:opacity-70"
              >
                {isExportingAnnotated ? (
                  <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden="true" />
                ) : (
                  <Sparkles className="h-3.5 w-3.5 text-[var(--accent-color)]" aria-hidden="true" />
                )}
                Annotated
              </button>
              <label className="inline-flex cursor-pointer items-center gap-1 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface-muted)] px-2 py-1 text-[11px] text-[var(--text-secondary)]">
                <input
                  type="checkbox"
                  checked={includeHud}
                  onChange={(e) => setIncludeHud(e.target.checked)}
                />
                HUD
              </label>
            </div>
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
        /* Activity Heatmap OR ODS Phase View */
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
              {viewMode === 'ods_phase'
                ? 'ODS Signed Phase (Cyan = +Phase, Magenta = −Phase) & Quiver'
                : viewMode === 'residual'
                  ? `Pure Motion/Color Residual (${residualGain}×)`
                  : viewMode === 'freq_map'
                    ? `Spatial Dominant Frequency (${fLow.toFixed(1)}–${fHigh.toFixed(1)} Hz)`
                    : viewMode === 'phase_map'
                      ? 'Spatial Phase Lag Distribution (-180° to +180°)'
                      : viewMode === 'acoustic_map'
                        ? 'Pocket Acoustic Camera (Audio–Visual Sound Source Coherence)'
                        : viewMode === 'kymograph'
                        ? `Interactive Kymograph Slice (${kymoAxis === 'horizontal' ? 'Row Y' : 'Col X'} = ${Math.round(kymoSliceFrac * 100)}%)`
                        : viewMode === 'amplified'
                          ? 'Magnified Full Frame'
                          : 'Activity Heatmap (|Magnified − Original|)'}
            </span>
          </div>

          {viewMode === 'residual' && (
            <div className="mx-auto flex w-full max-w-4xl flex-wrap items-center justify-between gap-3 rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-surface-muted)]/60 px-3 py-2 text-xs">
              <div className="flex items-center gap-2">
                <span className="font-medium text-[var(--text-secondary)]">Residual Gain:</span>
                <input
                  type="range"
                  min={1}
                  max={15}
                  step={1}
                  value={residualGain}
                  onChange={(e) => setResidualGain(Number(e.target.value))}
                  className="w-28"
                />
                <span className="font-mono font-semibold">{residualGain}&times;</span>
              </div>
              <div className="inline-flex rounded-lg bg-[var(--bg-surface)] p-0.5">
                <button
                  type="button"
                  onClick={() => setResidualColormap('diverging')}
                  className={`cursor-pointer rounded px-2 py-0.5 font-semibold ${
                    residualColormap === 'diverging'
                      ? 'bg-[var(--accent-color)] text-[var(--accent-text)]'
                      : 'text-[var(--text-secondary)]'
                  }`}
                >
                  Diverging Cyan/Pink
                </button>
                <button
                  type="button"
                  onClick={() => setResidualColormap('gray')}
                  className={`cursor-pointer rounded px-2 py-0.5 font-semibold ${
                    residualColormap === 'gray'
                      ? 'bg-[var(--accent-color)] text-[var(--accent-text)]'
                      : 'text-[var(--text-secondary)]'
                  }`}
                >
                  Grayscale
                </button>
              </div>
            </div>
          )}

          {viewMode === 'kymograph' && isBrowserFramesMode && (
            <div className="mx-auto flex w-full max-w-4xl flex-col gap-2 rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-surface-muted)]/60 p-3 text-xs">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="inline-flex rounded-lg bg-[var(--bg-surface)] p-0.5">
                  <button
                    type="button"
                    onClick={() => setKymoAxis('horizontal')}
                    className={`cursor-pointer rounded px-2.5 py-1 font-semibold ${
                      kymoAxis === 'horizontal'
                        ? 'bg-[var(--accent-color)] text-[var(--accent-text)]'
                        : 'text-[var(--text-secondary)]'
                    }`}
                  >
                    Horizontal Row (X-T)
                  </button>
                  <button
                    type="button"
                    onClick={() => setKymoAxis('vertical')}
                    className={`cursor-pointer rounded px-2.5 py-1 font-semibold ${
                      kymoAxis === 'vertical'
                        ? 'bg-[var(--accent-color)] text-[var(--accent-text)]'
                        : 'text-[var(--text-secondary)]'
                    }`}
                  >
                    Vertical Col (Y-T)
                  </button>
                </div>
                <div className="flex items-center gap-2">
                  <span className="text-[var(--text-secondary)]">Slice Position</span>
                  <input
                    type="range"
                    min={0}
                    max={1}
                    step={0.01}
                    value={kymoSliceFrac}
                    onChange={(e) => setKymoSliceFrac(Number(e.target.value))}
                    className="w-32"
                  />
                  <span className="font-mono font-semibold">{Math.round(kymoSliceFrac * 100)}%</span>
                </div>
              </div>
              <canvas
                ref={kymoStripCanvasRef}
                className="h-32 w-full rounded-lg border border-[var(--border-strong)] bg-black"
                aria-label="Kymograph space-time oscillation diagram"
              />
            </div>
          )}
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
        <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
          <div className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-surface-muted)]/50 px-3.5 py-2.5">
            <span className="text-[11px] font-medium text-[var(--text-muted)] uppercase">
              Resolution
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
              {metrics.stabilization_scope === 'roi' ? 'Target Jitter' : 'Camera Shake'}
            </span>
            {metrics.stabilization_mse_before !== null &&
            metrics.stabilization_mse_after !== null ? (
              <p className="mt-0.5 font-mono text-sm font-semibold text-[var(--text-primary)]">
                {metrics.stabilization_mse_before.toFixed(1)} &rarr;{' '}
                {metrics.stabilization_mse_after.toFixed(1)}
                {metrics.stabilization_reduction_pct !== null && (
                  <span className="ml-1 text-xs text-[var(--success-text)]">
                    (-{metrics.stabilization_reduction_pct.toFixed(1)}%)
                  </span>
                )}
              </p>
            ) : (
              <p className="mt-0.5 text-sm font-medium text-[var(--text-secondary)]">
                Bypassed
              </p>
            )}
          </div>

          <div className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-surface-muted)]/50 px-3.5 py-2.5">
            <span className="flex items-center gap-1 text-[11px] font-medium text-[var(--text-muted)] uppercase">
              <ShieldCheck className="h-3.5 w-3.5" aria-hidden="true" />
              Clip Quality
            </span>
            <p className="mt-0.5 flex items-center gap-1.5 font-mono text-sm font-semibold text-[var(--text-primary)]">
              {qualityScore !== null ? (
                <>
                  <span
                    className={
                      qualityScore >= 80
                        ? 'text-[var(--success-text)]'
                        : 'text-[var(--warning-text)]'
                    }
                  >
                    {qualityScore}/100
                  </span>
                  {metrics.flagged_frames && metrics.flagged_frames.length > 0 && (
                    <span className="font-sans text-[11px] font-normal text-[var(--text-muted)]">
                      ({metrics.flagged_frames.length} fixed)
                    </span>
                  )}
                </>
              ) : (
                'Clean'
              )}
            </p>
          </div>
        </div>
      )}

      {/* Clip Quality Diagnostics Banner */}
      {qualityWarnings.length > 0 && (
        <div className="flex flex-wrap gap-2">
          {qualityWarnings.map((w, i) => (
            <div
              key={`${w.code}-${i}`}
              className={`inline-flex items-center gap-1.5 rounded-lg border px-2.5 py-1.5 text-xs ${
                w.severity === 'warning'
                  ? 'border-[var(--warning-border)] bg-[var(--warning-bg)] text-[var(--warning-text)]'
                  : 'border-[var(--border-strong)] bg-[var(--bg-surface-muted)] text-[var(--text-secondary)]'
              }`}
            >
              {w.severity === 'warning' ? (
                <AlertTriangle className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
              ) : (
                <Info className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
              )}
              <span>{w.message}</span>
            </div>
          ))}
        </div>
      )}

      {qualityWarnings.length === 0 && metrics?.quality_score !== undefined && (
        <div className="inline-flex w-fit items-center gap-1.5 rounded-lg border border-[var(--success-border)] bg-[var(--success-bg)] px-2.5 py-1 text-xs font-medium text-[var(--success-text)]">
          <CheckCircle2 className="h-3.5 w-3.5" aria-hidden="true" />
          Clean capture: steady lighting &amp; sharp frames across clip.
        </div>
      )}

      {/* Dual-Band Vitals Badges, Visual Microphone & Save Session Bar */}
      {(metrics?.signal_analysis || onSaveSession) && (
        <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-surface-muted)]/50 px-3.5 py-2.5">
          <div className="flex flex-wrap items-center gap-2 text-xs">
            {metrics?.signal_analysis?.peak_bpm != null && (
              <span className="inline-flex items-center gap-1 rounded-lg bg-rose-500/15 px-2.5 py-1 font-mono font-semibold text-rose-700 dark:text-rose-300">
                <HeartPulse className="h-3.5 w-3.5" aria-hidden="true" />
                {metrics.signal_analysis.peak_bpm.toFixed(1)} BPM
              </span>
            )}
            {metrics?.signal_analysis?.hrv_rmssd_ms != null && (
              <span className="rounded-lg border border-rose-500/30 bg-rose-500/10 px-2.5 py-1 font-mono font-semibold text-rose-700 dark:text-rose-300">
                HRV RMSSD {metrics.signal_analysis.hrv_rmssd_ms.toFixed(1)} ms
              </span>
            )}
            {metrics?.signal_analysis?.breathing_rpm != null && (
              <span className="rounded-lg border border-sky-500/30 bg-sky-500/10 px-2.5 py-1 font-mono font-semibold text-sky-700 dark:text-sky-300">
                Breathing {metrics.signal_analysis.breathing_rpm.toFixed(1)} RPM
              </span>
            )}
            {metrics?.signal_analysis?.snr_db != null && (
              <span className="rounded-lg border border-[var(--border-strong)] bg-[var(--bg-surface)] px-2.5 py-1 font-mono font-semibold text-[var(--text-secondary)]">
                SNR {metrics.signal_analysis.snr_db.toFixed(1)} dB
              </span>
            )}
            {metrics?.signal_analysis?.acoustic_coherence_pct != null && (
              <span className="rounded-lg border border-amber-500/35 bg-amber-500/15 px-2.5 py-1 font-mono font-semibold text-amber-800 dark:text-amber-300">
                Acoustic Sync {metrics.signal_analysis.acoustic_coherence_pct.toFixed(0)}%
              </span>
            )}
            {metrics?.signal_analysis?.decay_time_s != null && (
              <span className="rounded-lg border border-emerald-500/35 bg-emerald-500/15 px-2.5 py-1 font-mono font-semibold text-emerald-800 dark:text-emerald-300">
                {metrics.signal_analysis.damping_ratio_zeta != null
                  ? `Damping ζ=${metrics.signal_analysis.damping_ratio_zeta.toFixed(4)} · `
                  : 'Decay '}
                &tau;={metrics.signal_analysis.decay_time_s.toFixed(2)}s
              </span>
            )}
            {metrics?.signal_analysis?.ptt_ms != null && (
              <span className="rounded-lg border border-fuchsia-500/35 bg-fuchsia-500/15 px-2.5 py-1 font-mono font-semibold text-fuchsia-800 dark:text-fuchsia-300">
                PCG Fusion: PTT {metrics.signal_analysis.ptt_ms.toFixed(0)} ms
                {metrics.signal_analysis.pcg_bpm != null
                  ? ` · ${metrics.signal_analysis.pcg_bpm.toFixed(0)} BPM`
                  : ''}
                {metrics.signal_analysis.pcg_agreement_pct != null
                  ? ` · ${metrics.signal_analysis.pcg_agreement_pct.toFixed(0)}%`
                  : ''}
              </span>
            )}
          </div>

          <div className="flex flex-wrap items-center gap-2">
            {audioWaveSource && (
              <div className="flex flex-wrap items-center gap-1.5">
                <button
                  type="button"
                  onClick={handleToggleAudio}
                  className={`inline-flex cursor-pointer items-center gap-1 rounded-lg px-2.5 py-1.5 text-xs font-semibold transition ${
                    isPlayingAudio
                      ? 'bg-rose-600 text-white'
                      : 'border border-[var(--border-strong)] bg-[var(--bg-surface)] text-[var(--text-primary)] hover:border-[var(--accent-color)]'
                  }`}
                >
                  {isPlayingAudio ? (
                    <>
                      <Square className="h-3 w-3 fill-current" aria-hidden="true" />
                      Stop Audio
                    </>
                  ) : (
                    <>
                      <Volume2 className="h-3.5 w-3.5 text-[var(--accent-color)]" aria-hidden="true" />
                      Play Vibration Audio
                    </>
                  )}
                </button>
                <div className="inline-flex rounded-lg bg-[var(--bg-surface)] p-0.5 text-[11px]">
                  {([1, 10, 50] as const).map((spd) => (
                    <button
                      key={spd}
                      type="button"
                      onClick={() => setAudioSpeed(spd)}
                      className={`cursor-pointer rounded px-1.5 py-0.5 font-mono font-semibold ${
                        audioSpeed === spd
                          ? 'bg-[var(--accent-color)] text-[var(--accent-text)]'
                          : 'text-[var(--text-secondary)]'
                      }`}
                    >
                      {spd}&times;
                    </button>
                  ))}
                </div>
                <button
                  type="button"
                  onClick={handleExportWav}
                  className="inline-flex cursor-pointer items-center gap-1 rounded-lg border border-[var(--border-strong)] bg-[var(--bg-surface)] px-2.5 py-1.5 text-xs font-semibold text-[var(--text-primary)] hover:border-[var(--accent-color)]"
                >
                  <Download className="h-3 w-3" aria-hidden="true" />
                  Export WAV
                </button>
              </div>
            )}

            {onSaveSession && (
              <button
                type="button"
                onClick={() => {
                  onSaveSession();
                  setSessionSavedToast(true);
                  window.setTimeout(() => setSessionSavedToast(false), 2000);
                }}
                className="inline-flex cursor-pointer items-center gap-1 rounded-lg bg-emerald-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-emerald-500"
              >
                <BookmarkPlus className="h-3.5 w-3.5" aria-hidden="true" />
                {sessionSavedToast ? 'Saved!' : 'Save Session'}
              </button>
            )}
          </div>
        </div>
      )}

      {/* Anomaly Alert Banner */}
      {metrics?.signal_analysis?.anomaly_alerts &&
        metrics.signal_analysis.anomaly_alerts.length > 0 && (
          <div className="flex flex-wrap gap-2">
            {metrics.signal_analysis.anomaly_alerts.map((al, i) => (
              <div
                key={`${al.code}-${i}`}
                className={`inline-flex items-center gap-1.5 rounded-lg border px-2.5 py-1.5 text-xs ${
                  al.level === 'warning'
                    ? 'border-[var(--warning-border)] bg-[var(--warning-bg)] text-[var(--warning-text)]'
                    : 'border-[var(--border-strong)] bg-[var(--bg-surface-muted)] text-[var(--text-secondary)]'
                }`}
              >
                <AlertTriangle className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
                <span>{al.message}</span>
              </div>
            ))}
          </div>
        )}

      {/* Waveform, Virtual Sensors, FFT Spectrum, Orbit & STFT */}
      {metrics?.signal_analysis && (
        <SignalChart
          analysis={metrics.signal_analysis}
          currentTime={chartTime}
          fLow={fLow}
          fHigh={fHigh}
          calibration={calibration}
          onExportCsv={onExportCsv}
          onExportJson={onExportJson}
        />
      )}
    </section>
  );
}
