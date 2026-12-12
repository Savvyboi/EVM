import { useCallback, useEffect, useId, useMemo, useRef, useState } from 'react';
import { Crosshair, Eraser } from 'lucide-react';
import { getServerFrameUrl, type EngineMode, type UploadResponse } from '../api/client';

export type RoiBox = [number, number, number, number];

interface RoiSelectorProps {
  video: UploadResponse;
  engineMode: EngineMode;
  roi: RoiBox | null;
  referenceFrame: number;
  onChange: (roi: RoiBox | null) => void;
  onReferenceFrameChange: (frameIdx: number) => void;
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
  onChange,
  onReferenceFrameChange,
}: RoiSelectorProps) {
  const refInputId = useId();
  const containerRef = useRef<HTMLDivElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const imageRef = useRef<HTMLImageElement | null>(null);
  const browserFrameCanvasRef = useRef<HTMLCanvasElement | null>(null);

  const [imageReady, setImageReady] = useState(false);
  const [dragStart, setDragStart] = useState<Point | null>(null);
  const [draftRoi, setDraftRoi] = useState<RoiBox | null>(null);
  const [canvasSize, setCanvasSize] = useState<{ width: number; height: number }>({
    width: 0,
    height: 0,
  });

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
    ctx.clearRect(0, 0, w, h);
    ctx.drawImage(source, 0, 0, w, h);

    if (activeRoi) {
      const [rx, ry, rw, rh] = activeRoi;
      const scaleX = w / video.width;
      const scaleY = h / video.height;
      const cx = rx * scaleX;
      const cy = ry * scaleY;
      const cw = rw * scaleX;
      const ch = rh * scaleY;

      ctx.fillStyle = 'rgba(0, 0, 0, 0.5)';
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

    ctx.restore();
  }, [activeRoi, canvasSize, imageReady, video.height, video.width, hasBrowserFrames, referenceFrame]);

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
    e.currentTarget.setPointerCapture(e.pointerId);
    const pt = clientToVideoCoords(e.clientX, e.clientY);
    setDragStart(pt);
    setDraftRoi([pt.x, pt.y, 0, 0]);
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (!dragStart) return;
    const pt = clientToVideoCoords(e.clientX, e.clientY);
    setDraftRoi(normalizeRect(dragStart, pt));
  };

  const finishDrag = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (!dragStart) return;
    if (e.currentTarget.hasPointerCapture(e.pointerId)) {
      e.currentTarget.releasePointerCapture(e.pointerId);
    }
    const pt = clientToVideoCoords(e.clientX, e.clientY);
    const box = normalizeRect(dragStart, pt);
    setDragStart(null);
    setDraftRoi(null);

    if (box[2] < 8 || box[3] < 8) {
      return;
    }
    onChange(box);
  };

  const maxFrameIdx = Math.max(0, video.frame_count - 1);

  return (
    <section
      aria-label="Region of Interest selector"
      className="flex flex-col rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-4 shadow-xs sm:p-5"
    >
      <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <Crosshair className="h-4 w-4 text-[var(--accent-color)]" aria-hidden="true" />
          <h2 className="text-sm font-semibold text-[var(--text-primary)]">
            Target Region
          </h2>
          <span
            className={`rounded-full px-2 py-0.5 text-[11px] font-semibold ${
              roi
                ? 'bg-[var(--accent-soft)] text-[var(--accent-color)]'
                : 'bg-[var(--bg-surface-muted)] text-[var(--text-muted)]'
            }`}
          >
            {roi ? 'Object Lock Target' : 'Full Frame'}
          </span>
        </div>

        <button
          type="button"
          onClick={() => onChange(null)}
          disabled={!roi}
          className="inline-flex min-h-[34px] cursor-pointer items-center gap-1.5 rounded-lg border border-[var(--border-strong)] bg-[var(--bg-surface-muted)] px-2.5 py-1 text-xs font-medium text-[var(--text-primary)] transition hover:border-[var(--accent-color)] hover:text-[var(--accent-color)] disabled:cursor-not-allowed disabled:opacity-45"
        >
          <Eraser className="h-3.5 w-3.5" aria-hidden="true" />
          Clear
        </button>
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
          aria-label="Drag on the frame to select a moving object or region of interest"
        />
      </div>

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
        Pick a crisp anchor frame and drag a box on a moving object (e.g., arm or wrist) to lock
        onto it, or leave empty for full-frame stabilization.
      </p>
    </section>
  );
}
