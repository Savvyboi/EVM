import { useCallback, useEffect, useId, useMemo, useRef, useState } from 'react';
import { Crosshair, Eraser, MapPin, Ruler } from 'lucide-react';
import {
  getServerFrameUrl,
  type EngineMode,
  type ProbePoint,
  type ScaleCalibration,
  type UploadResponse,
} from '../api/client';

export type RoiBox = [number, number, number, number];
type ToolMode = 'roi' | 'probes' | 'ruler';

const PROBE_COLORS = ['#3b82f6', '#f59e0b', '#10b981', '#ec4899', '#8b5cf6', '#06b6d4'];

interface RoiSelectorProps {
  video: UploadResponse;
  engineMode: EngineMode;
  roi: RoiBox | null;
  referenceFrame: number;
  probePoints: ProbePoint[];
  calibration: ScaleCalibration | null;
  motionAxisDeg: number | null;
  onChange: (roi: RoiBox | null) => void;
  onReferenceFrameChange: (frameIdx: number) => void;
  onProbePointsChange: (points: ProbePoint[]) => void;
  onCalibrationChange: (cal: ScaleCalibration | null) => void;
}

interface Point {
  x: number;
  y: number;
}

export function RoiSelector({
  video,
  engineMode,
  roi,
  referenceFrame,
  probePoints,
  calibration,
  motionAxisDeg,
  onChange,
  onReferenceFrameChange,
  onProbePointsChange,
  onCalibrationChange,
}: RoiSelectorProps) {
  const refInputId = useId();
  const rulerMmId = useId();
  const containerRef = useRef<HTMLDivElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const imageRef = useRef<HTMLImageElement | null>(null);
  const browserFrameCanvasRef = useRef<HTMLCanvasElement | null>(null);

  const [toolMode, setToolMode] = useState<ToolMode>('roi');
  const [imageReady, setImageReady] = useState(false);
  const [dragStart, setDragStart] = useState<Point | null>(null);
  const [draftRoi, setDraftRoi] = useState<RoiBox | null>(null);
  const [rulerPoints, setRulerPoints] = useState<[Point, Point] | null>(null);
  const [draftRulerEnd, setDraftRulerEnd] = useState<Point | null>(null);
  const [realMm, setRealMm] = useState<number>(calibration?.real_mm ?? 24);
  const [canvasSize, setCanvasSize] = useState<{ width: number; height: number }>({
    width: 0,
    height: 0,
  });

  useEffect(() => {
    if (!calibration) {
      setRulerPoints(null);
    }
  }, [calibration]);

  const hasBrowserFrames = Boolean(
    video.browser_frames && video.browser_frames.length > 0 && video.browser_width && video.browser_height,
  );

  // Reusable ImageData for instant browser reference frame scrubbing
  const refImgData = useMemo(() => {
    if (!hasBrowserFrames) return null;
    const c = document.createElement('canvas');
    c.width = video.browser_width!;
    c.height = video.browser_height!;
    browserFrameCanvasRef.current = c;
    const ctx = c.getContext('2d');
    return ctx ? { ctx, imgData: ctx.createImageData(c.width, c.height) } : null;
  }, [hasBrowserFrames, video.browser_width, video.browser_height]);

  useEffect(() => {
    if (hasBrowserFrames && refImgData) {
      const idx = Math.max(0, Math.min(video.browser_frames!.length - 1, referenceFrame));
      refImgData.imgData.data.set(video.browser_frames![idx]);
      refImgData.ctx.putImageData(refImgData.imgData, 0, 0);
      setImageReady(true);
      return;
    }

    setImageReady(false);
    const img = new Image();
    img.onload = () => {
      imageRef.current = img;
      setImageReady(true);
    };
    img.src =
      referenceFrame === 0 || engineMode === 'browser'
        ? video.thumbnail_data_url
        : getServerFrameUrl(video.video_id, referenceFrame);
  }, [
    hasBrowserFrames,
    refImgData,
    referenceFrame,
    video.browser_frames,
    video.thumbnail_data_url,
    video.video_id,
    engineMode,
  ]);

  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;

    const updateSize = () => {
      const rect = el.getBoundingClientRect();
      if (rect.width > 0 && rect.height > 0) {
        setCanvasSize({ width: rect.width, height: rect.height });
      }
    };

    updateSize();
    const observer = new ResizeObserver(updateSize);
    observer.observe(el);
    return () => observer.disconnect();
  }, []);

  const activeRoi = draftRoi ?? roi;
  const activeRuler: [Point, Point] | null =
    dragStart && draftRulerEnd ? [dragStart, draftRulerEnd] : rulerPoints;

  useEffect(() => {
    const canvas = canvasRef.current;
    const source: CanvasImageSource | null = hasBrowserFrames
      ? browserFrameCanvasRef.current
      : imageRef.current;
    if (!canvas || !source || !imageReady || canvasSize.width === 0 || canvasSize.height === 0) {
      return;
    }

    const dpr = window.devicePixelRatio || 1;
    const targetW = Math.round(canvasSize.width * dpr);
    const targetH = Math.round(canvasSize.height * dpr);
    if (canvas.width !== targetW || canvas.height !== targetH) {
      canvas.width = targetW;
      canvas.height = targetH;
    }

    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    ctx.save();
    ctx.scale(dpr, dpr);

    const w = canvasSize.width;
    const h = canvasSize.height;
    const scaleX = w / video.width;
    const scaleY = h / video.height;
    ctx.clearRect(0, 0, w, h);
    ctx.drawImage(source, 0, 0, w, h);

    if (activeRoi) {
      const [rx, ry, rw, rh] = activeRoi;
      const cx = rx * scaleX;
      const cy = ry * scaleY;
      const cw = rw * scaleX;
      const ch = rh * scaleY;

      ctx.fillStyle = 'rgba(0, 0, 0, 0.45)';
      ctx.beginPath();
      ctx.rect(0, 0, w, h);
      ctx.rect(cx, cy, cw, ch);
      ctx.fill('evenodd');

      const computedAccent =
        getComputedStyle(document.documentElement).getPropertyValue('--accent-color').trim() ||
        '#3b82f6';
      ctx.strokeStyle = computedAccent;
      ctx.lineWidth = 2;
      ctx.strokeRect(cx, cy, cw, ch);

      const handleSize = 8;
      ctx.fillStyle = '#ffffff';
      ctx.strokeStyle = computedAccent;
      ctx.lineWidth = 1.5;
      const corners: [number, number][] = [
        [cx, cy],
        [cx + cw, cy],
        [cx, cy + ch],
        [cx + cw, cy + ch],
      ];
      for (const [hx, hy] of corners) {
        ctx.fillRect(hx - handleSize / 2, hy - handleSize / 2, handleSize, handleSize);
        ctx.strokeRect(hx - handleSize / 2, hy - handleSize / 2, handleSize, handleSize);
      }

      const label = `${rw}×${rh}`;
      ctx.font = '600 11px ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace';
      const metrics = ctx.measureText(label);
      const padX = 6;
      const badgeW = metrics.width + padX * 2;
      const badgeH = 20;
      const badgeX = Math.max(4, Math.min(cx, w - badgeW - 4));
      const badgeY = cy >= badgeH + 6 ? cy - badgeH - 4 : Math.min(cy + 6, h - badgeH - 4);

      ctx.fillStyle = 'rgba(15, 23, 42, 0.88)';
      ctx.beginPath();
      ctx.roundRect(badgeX, badgeY, badgeW, badgeH, 4);
      ctx.fill();

      ctx.fillStyle = '#f8fafc';
      ctx.textBaseline = 'middle';
      ctx.fillText(label, badgeX + padX, badgeY + badgeH / 2);
    }

    // Draw Calibration Ruler line
    if (activeRuler) {
      const [p1, p2] = activeRuler;
      const x1 = p1.x * scaleX;
      const y1 = p1.y * scaleY;
      const x2 = p2.x * scaleX;
      const y2 = p2.y * scaleY;

      ctx.save();
      ctx.strokeStyle = '#fbbf24';
      ctx.lineWidth = 2.5;
      ctx.setLineDash([6, 4]);
      ctx.beginPath();
      ctx.moveTo(x1, y1);
      ctx.lineTo(x2, y2);
      ctx.stroke();
      ctx.setLineDash([]);

      for (const [ex, ey] of [
        [x1, y1],
        [x2, y2],
      ]) {
        ctx.fillStyle = '#fbbf24';
        ctx.strokeStyle = '#0f172a';
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        ctx.arc(ex, ey, 4.5, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();
      }

      const pxDist = Math.hypot(p2.x - p1.x, p2.y - p1.y);
      const midX = 0.5 * (x1 + x2);
      const midY = 0.5 * (y1 + y2) - 12;
      const rLabel = `${pxDist.toFixed(1)}px = ${realMm}mm`;
      ctx.font = '600 10px ui-monospace, monospace';
      const m = ctx.measureText(rLabel);
      ctx.fillStyle = 'rgba(15, 23, 42, 0.9)';
      ctx.beginPath();
      ctx.roundRect(midX - m.width / 2 - 5, Math.max(4, midY - 9), m.width + 10, 18, 4);
      ctx.fill();
      ctx.fillStyle = '#fbbf24';
      ctx.textBaseline = 'middle';
      ctx.fillText(rLabel, midX - m.width / 2, Math.max(13, midY));
      ctx.restore();
    }

    // Draw Virtual Sensor Pins
    probePoints.forEach((p, idx) => {
      const px = p.x * scaleX;
      const py = p.y * scaleY;
      const color = PROBE_COLORS[idx % PROBE_COLORS.length];
      ctx.save();
      ctx.fillStyle = color;
      ctx.strokeStyle = '#ffffff';
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(px, py, 6, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();

      ctx.font = 'bold 10px ui-monospace, monospace';
      const tw = ctx.measureText(p.label).width;
      ctx.fillStyle = 'rgba(15, 23, 42, 0.88)';
      ctx.beginPath();
      ctx.roundRect(px + 8, py - 9, tw + 8, 18, 4);
      ctx.fill();
      ctx.fillStyle = '#f8fafc';
      ctx.textBaseline = 'middle';
      ctx.fillText(p.label, px + 12, py);
      ctx.restore();
    });

    // Draw Locked Motion Axis Indicator Badge
    if (motionAxisDeg !== null) {
      const cx = w - 28;
      const cy = 28;
      const rad = (motionAxisDeg * Math.PI) / 180;
      const dx = Math.cos(rad) * 11;
      const dy = Math.sin(rad) * 11;
      ctx.save();
      ctx.fillStyle = 'rgba(15, 23, 42, 0.82)';
      ctx.beginPath();
      ctx.arc(cx, cy, 18, 0, Math.PI * 2);
      ctx.fill();
      ctx.strokeStyle = '#38bdf8';
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(cx - dx, cy - dy);
      ctx.lineTo(cx + dx, cy + dy);
      ctx.stroke();
      ctx.fillStyle = '#e0f2fe';
      ctx.font = 'bold 9px ui-monospace, monospace';
      ctx.textAlign = 'center';
      ctx.fillText(`${Math.round(motionAxisDeg)}°`, cx, cy + 27);
      ctx.restore();
    }

    ctx.restore();
  }, [
    activeRoi,
    activeRuler,
    probePoints,
    motionAxisDeg,
    realMm,
    canvasSize,
    imageReady,
    video.height,
    video.width,
    hasBrowserFrames,
    referenceFrame,
  ]);

  const clientToVideoCoords = useCallback(
    (clientX: number, clientY: number): Point => {
      const canvas = canvasRef.current;
      if (!canvas) return { x: 0, y: 0 };
      const rect = canvas.getBoundingClientRect();
      if (rect.width === 0 || rect.height === 0) return { x: 0, y: 0 };

      const relX = Math.max(0, Math.min(rect.width, clientX - rect.left));
      const relY = Math.max(0, Math.min(rect.height, clientY - rect.top));

      return {
        x: Math.round((relX / rect.width) * video.width),
        y: Math.round((relY / rect.height) * video.height),
      };
    },
    [video.height, video.width],
  );

  const normalizeRect = useCallback(
    (p1: Point, p2: Point): RoiBox => {
      const x1 = Math.max(0, Math.min(video.width, Math.min(p1.x, p2.x)));
      const y1 = Math.max(0, Math.min(video.height, Math.min(p1.y, p2.y)));
      const x2 = Math.max(0, Math.min(video.width, Math.max(p1.x, p2.x)));
      const y2 = Math.max(0, Math.min(video.height, Math.max(p1.y, p2.y)));
      return [x1, y1, x2 - x1, y2 - y1];
    },
    [video.height, video.width],
  );

  const handlePointerDown = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (e.button !== 0) return;
    const pt = clientToVideoCoords(e.clientX, e.clientY);

    if (toolMode === 'probes') {
      const hitRadius = Math.max(10, Math.round(Math.min(video.width, video.height) * 0.045));
      const existingIdx = probePoints.findIndex(
        (p) => Math.hypot(p.x - pt.x, p.y - pt.y) <= hitRadius,
      );
      if (existingIdx >= 0) {
        const next = probePoints
          .filter((_, i) => i !== existingIdx)
          .map((p, idx) => ({ ...p, id: `p${idx + 1}`, label: `P${idx + 1}` }));
        onProbePointsChange(next);
        return;
      }
      if (probePoints.length >= 6) return;
      const idx = probePoints.length;
      const next: ProbePoint[] = [
        ...probePoints,
        { id: `p${idx + 1}`, label: `P${idx + 1}`, x: pt.x, y: pt.y },
      ];
      onProbePointsChange(next);
      return;
    }

    e.currentTarget.setPointerCapture(e.pointerId);
    setDragStart(pt);
    if (toolMode === 'roi') {
      setDraftRoi([pt.x, pt.y, 0, 0]);
    } else {
      setDraftRulerEnd(pt);
    }
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (!dragStart) return;
    const pt = clientToVideoCoords(e.clientX, e.clientY);
    if (toolMode === 'roi') {
      setDraftRoi(normalizeRect(dragStart, pt));
    } else if (toolMode === 'ruler') {
      setDraftRulerEnd(pt);
    }
  };

  const finishDrag = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (!dragStart) return;
    if (e.currentTarget.hasPointerCapture(e.pointerId)) {
      e.currentTarget.releasePointerCapture(e.pointerId);
    }
    const pt = clientToVideoCoords(e.clientX, e.clientY);

    if (toolMode === 'roi') {
      const box = normalizeRect(dragStart, pt);
      setDragStart(null);
      setDraftRoi(null);
      if (box[2] < 8 || box[3] < 8) return;
      onChange(box);
    } else if (toolMode === 'ruler') {
      const dist = Math.hypot(pt.x - dragStart.x, pt.y - dragStart.y);
      const startPt = dragStart;
      setDragStart(null);
      setDraftRulerEnd(null);
      if (dist < 6) return;
      setRulerPoints([startPt, pt]);
      onCalibrationChange({
        px_distance: Number(dist.toFixed(2)),
        real_mm: Math.max(0.1, realMm),
      });
    }
  };

  const maxFrameIdx = Math.max(0, video.frame_count - 1);

  return (
    <section
      aria-label="Region of Interest and Virtual Sensor selector"
      className="flex flex-col rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-4 shadow-xs sm:p-5"
    >
      <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap items-center gap-2">
          <div className="inline-flex rounded-xl bg-[var(--bg-surface-muted)] p-1">
            <button
              type="button"
              onClick={() => setToolMode('roi')}
              aria-pressed={toolMode === 'roi'}
              className={`inline-flex min-h-[32px] cursor-pointer items-center gap-1 rounded-lg px-2.5 py-1 text-xs font-semibold transition ${
                toolMode === 'roi'
                  ? 'bg-[var(--accent-color)] text-[var(--accent-text)] shadow-xs'
                  : 'text-[var(--text-secondary)] hover:text-[var(--text-primary)]'
              }`}
            >
              <Crosshair className="h-3.5 w-3.5" aria-hidden="true" />
              ROI Box
            </button>
            <button
              type="button"
              onClick={() => setToolMode('probes')}
              aria-pressed={toolMode === 'probes'}
              className={`inline-flex min-h-[32px] cursor-pointer items-center gap-1 rounded-lg px-2.5 py-1 text-xs font-semibold transition ${
                toolMode === 'probes'
                  ? 'bg-[var(--accent-color)] text-[var(--accent-text)] shadow-xs'
                  : 'text-[var(--text-secondary)] hover:text-[var(--text-primary)]'
              }`}
            >
              <MapPin className="h-3.5 w-3.5" aria-hidden="true" />
              Sensors ({probePoints.length}/6)
            </button>
            <button
              type="button"
              onClick={() => setToolMode('ruler')}
              aria-pressed={toolMode === 'ruler'}
              className={`inline-flex min-h-[32px] cursor-pointer items-center gap-1 rounded-lg px-2.5 py-1 text-xs font-semibold transition ${
                toolMode === 'ruler'
                  ? 'bg-[var(--accent-color)] text-[var(--accent-text)] shadow-xs'
                  : 'text-[var(--text-secondary)] hover:text-[var(--text-primary)]'
              }`}
            >
              <Ruler className="h-3.5 w-3.5" aria-hidden="true" />
              Ruler
            </button>
          </div>
        </div>

        <div className="flex items-center gap-1.5">
          {toolMode === 'probes' && probePoints.length > 0 && (
            <button
              type="button"
              onClick={() => onProbePointsChange([])}
              className="inline-flex min-h-[32px] cursor-pointer items-center gap-1 rounded-lg border border-[var(--border-strong)] bg-[var(--bg-surface-muted)] px-2.5 py-1 text-xs font-medium text-[var(--text-primary)] hover:border-[var(--accent-color)]"
            >
              <Eraser className="h-3.5 w-3.5" aria-hidden="true" />
              Clear Pins
            </button>
          )}
          {toolMode === 'ruler' && calibration && (
            <button
              type="button"
              onClick={() => {
                setRulerPoints(null);
                onCalibrationChange(null);
              }}
              className="inline-flex min-h-[32px] cursor-pointer items-center gap-1 rounded-lg border border-[var(--border-strong)] bg-[var(--bg-surface-muted)] px-2.5 py-1 text-xs font-medium text-[var(--text-primary)] hover:border-[var(--accent-color)]"
            >
              <Eraser className="h-3.5 w-3.5" aria-hidden="true" />
              Clear Ruler
            </button>
          )}
          {toolMode === 'roi' && (
            <button
              type="button"
              onClick={() => onChange(null)}
              disabled={!roi}
              className="inline-flex min-h-[32px] cursor-pointer items-center gap-1 rounded-lg border border-[var(--border-strong)] bg-[var(--bg-surface-muted)] px-2.5 py-1 text-xs font-medium text-[var(--text-primary)] transition hover:border-[var(--accent-color)] hover:text-[var(--accent-color)] disabled:cursor-not-allowed disabled:opacity-45"
            >
              <Eraser className="h-3.5 w-3.5" aria-hidden="true" />
              Clear
            </button>
          )}
        </div>
      </div>

      <div
        ref={containerRef}
        style={{ aspectRatio: `${video.width} / ${video.height}` }}
        className="relative w-full overflow-hidden rounded-xl border border-[var(--border-strong)] bg-black/90 select-none"
      >
        <canvas
          ref={canvasRef}
          onPointerDown={handlePointerDown}
          onPointerMove={handlePointerMove}
          onPointerUp={finishDrag}
          onPointerCancel={finishDrag}
          className="block h-full w-full cursor-crosshair touch-none"
          aria-label="Drag to draw ROI or ruler, or tap to drop virtual sensor pins"
        />
      </div>

      {toolMode === 'ruler' && (
        <div className="mt-3 flex flex-wrap items-center justify-between gap-2 rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-surface-muted)]/60 px-3 py-2 text-xs">
          <div className="flex items-center gap-2">
            <label htmlFor={rulerMmId} className="font-medium text-[var(--text-secondary)]">
              Reference length (mm):
            </label>
            <input
              id={rulerMmId}
              type="number"
              min={0.5}
              max={10000}
              step={0.5}
              value={realMm}
              onChange={(e) => {
                const nextMm = Math.max(0.1, Number(e.target.value) || 1);
                setRealMm(nextMm);
                if (calibration) {
                  onCalibrationChange({ ...calibration, real_mm: nextMm });
                }
              }}
              className="w-20 rounded-md border border-[var(--border-strong)] bg-[var(--bg-surface)] px-2 py-1 font-mono text-xs text-[var(--text-primary)]"
            />
          </div>
          <span className="font-mono text-[11px] text-[var(--text-muted)]">
            {calibration
              ? `${(calibration.px_distance / calibration.real_mm).toFixed(2)} px/mm (${((calibration.real_mm * 1000) / calibration.px_distance).toFixed(0)} µm/px)`
              : 'Drag a line across a known object'}
          </span>
        </div>
      )}

      {maxFrameIdx > 0 && (
        <div className="mt-3 flex items-center gap-3 text-xs text-[var(--text-muted)]">
          <label htmlFor={refInputId} className="shrink-0 font-medium text-[var(--text-secondary)]">
            Anchor Frame
          </label>
          <input
            id={refInputId}
            type="range"
            min={0}
            max={maxFrameIdx}
            step={1}
            value={Math.min(referenceFrame, maxFrameIdx)}
            onChange={(e) => onReferenceFrameChange(Number(e.target.value))}
            className="w-full"
          />
          <span className="w-16 text-right font-mono">
            {referenceFrame + 1}/{video.frame_count}
          </span>
        </div>
      )}

      <p className="mt-2 text-xs text-[var(--text-muted)]">
        {toolMode === 'probes'
          ? 'Tap anywhere to drop virtual displacement/pulse sensor pins (tap a pin to remove). Compare amplitude & phase lag.'
          : toolMode === 'ruler'
            ? 'Drag a 2-point ruler over a known feature (e.g., 24 mm coin) to calibrate motion readout in micrometers (µm).'
            : 'Pick a crisp anchor frame and drag a box on a moving object (e.g., arm or wrist), or leave empty for full-frame.'}
      </p>
    </section>
  );
}
