import { useCallback, useEffect, useRef, useState } from 'react';
import { Crosshair, Eraser } from 'lucide-react';
import type { UploadResponse } from '../api/client';

export type RoiBox = [number, number, number, number];

interface RoiSelectorProps {
  video: UploadResponse;
  roi: RoiBox | null;
  onChange: (roi: RoiBox | null) => void;
}

interface Point {
  x: number;
  y: number;
}

export function RoiSelector({ video, roi, onChange }: RoiSelectorProps) {
  const containerRef = useRef<HTMLDivElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const imageRef = useRef<HTMLImageElement | null>(null);

  const [imageReady, setImageReady] = useState(false);
  const [dragStart, setDragStart] = useState<Point | null>(null);
  const [draftRoi, setDraftRoi] = useState<RoiBox | null>(null);
  const [canvasSize, setCanvasSize] = useState<{ width: number; height: number }>({
    width: 0,
    height: 0,
  });

  // Load thumbnail image once per video thumbnail_data_url
  useEffect(() => {
    setImageReady(false);
    const img = new Image();
    img.onload = () => {
      imageRef.current = img;
      setImageReady(true);
    };
    img.src = video.thumbnail_data_url;
  }, [video.thumbnail_data_url]);

  // Keep canvas backing store synchronized with rendered CSS box * DPR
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

  // Draw frame + scrim + ROI rectangle
  useEffect(() => {
    const canvas = canvasRef.current;
    const img = imageRef.current;
    if (!canvas || !img || !imageReady || canvasSize.width === 0 || canvasSize.height === 0) {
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
    ctx.drawImage(img, 0, 0, w, h);

    if (activeRoi) {
      const [rx, ry, rw, rh] = activeRoi;
      const scaleX = w / video.width;
      const scaleY = h / video.height;
      const cx = rx * scaleX;
      const cy = ry * scaleY;
      const cw = rw * scaleX;
      const ch = rh * scaleY;

      // Dark scrim outside ROI
      ctx.fillStyle = 'rgba(0, 0, 0, 0.52)';
      ctx.beginPath();
      ctx.rect(0, 0, w, h);
      ctx.rect(cx, cy, cw, ch);
      ctx.fill('evenodd');

      // Accent border
      const computedAccent =
        getComputedStyle(document.documentElement).getPropertyValue('--accent-color').trim() ||
        '#3b82f6';
      ctx.strokeStyle = computedAccent;
      ctx.lineWidth = 2;
      ctx.strokeRect(cx, cy, cw, ch);

      // Corner handles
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

      // Pixel coordinate badge
      const label = `[${rx}, ${ry}, ${rw}, ${rh}]`;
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
  }, [activeRoi, canvasSize, imageReady, video.height, video.width]);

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

  return (
    <section
      aria-label="Region of Interest selector"
      className="flex flex-col rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-5 shadow-xs"
    >
      <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <Crosshair className="h-4 w-4 text-[var(--accent-color)]" aria-hidden="true" />
          <h2 className="text-sm font-semibold text-[var(--text-primary)]">
            Tracking Region of Interest (ROI)
          </h2>
        </div>

        <div className="flex items-center gap-2">
          {roi && (
            <span className="rounded-md bg-[var(--accent-soft)] px-2 py-0.5 font-mono text-xs font-medium text-[var(--accent-color)]">
              [{roi.join(', ')}]
            </span>
          )}
          <button
            type="button"
            onClick={() => onChange(null)}
            disabled={!roi}
            className="inline-flex cursor-pointer items-center gap-1.5 rounded-lg border border-[var(--border-strong)] bg-[var(--bg-surface-muted)] px-2.5 py-1 text-xs font-medium text-[var(--text-primary)] transition hover:border-[var(--accent-color)] hover:text-[var(--accent-color)] disabled:cursor-not-allowed disabled:opacity-45"
          >
            <Eraser className="h-3.5 w-3.5" aria-hidden="true" />
            Clear / Full Frame
          </button>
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
          aria-label="Click and drag on the video frame to select a tracking region of interest"
        />
      </div>

      <p className="mt-3 text-xs leading-relaxed text-[var(--text-muted)]">
        Click and drag over the target subject to define a tracking ROI. When set, stabilization
        anchors feature tracking inside (or locks a tight crop onto) this region so background
        camera jitter does not contaminate the magnified signal. Leave cleared for full-frame
        stabilization.
      </p>
    </section>
  );
}
