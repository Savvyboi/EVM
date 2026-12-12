import { useEffect, useId, useRef, useState } from 'react';
import {
  Flame,
  Flashlight,
  Lock,
  Pause,
  Play,
  RefreshCw,
  Video,
  Waves,
  X,
} from 'lucide-react';

interface LiveCameraModeProps {
  onClose: () => void;
}

type LiveGoal = 'pulse' | 'breathing' | 'vibration';
type LiveOverlay = 'normal' | 'heatmap' | 'ods_phase';

interface ExtendedTrackCapabilities extends MediaTrackCapabilities {
  torch?: boolean;
  focusMode?: string[];
  exposureMode?: string[];
}

interface ExtendedConstraintSet extends MediaTrackConstraintSet {
  torch?: boolean;
  focusMode?: string;
  exposureMode?: string;
}

const GOAL_CONFIG: Record<
  LiveGoal,
  { label: string; fLow: number; fHigh: number; defaultAlpha: number }
> = {
  pulse: { label: 'Pulse', fLow: 0.85, fHigh: 2.4, defaultAlpha: 35 },
  breathing: { label: 'Breathing', fLow: 0.2, fHigh: 0.6, defaultAlpha: 22 },
  vibration: { label: 'Vibration', fLow: 2.5, fHigh: 8.0, defaultAlpha: 18 },
};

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

export function LiveCameraMode({ onClose }: LiveCameraModeProps) {
  const baseId = useId();
  const videoRef = useRef<HTMLVideoElement>(null);
  const displayCanvasRef = useRef<HTMLCanvasElement>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const videoTrackRef = useRef<MediaStreamTrack | null>(null);

  const [facingMode, setFacingMode] = useState<'environment' | 'user'>('environment');
  const [goal, setGoal] = useState<LiveGoal>('pulse');
  const [alpha, setAlpha] = useState(35);
  const [overlay, setOverlay] = useState<LiveOverlay>('normal');
  const [paused, setPaused] = useState(false);
  const [camError, setCamError] = useState<string | null>(null);
  const [fpsDisplay, setFpsDisplay] = useState(0);
  const [torchSupported, setTorchSupported] = useState(false);
  const [torchOn, setTorchOn] = useState(false);
  const [aeAfSupported, setAeAfSupported] = useState(false);
  const [aeAfLocked, setAeAfLocked] = useState(false);
  const [liveStatus, setLiveStatus] = useState<'steady' | 'shake' | 'dark'>('steady');

  const stateRef = useRef({
    goal,
    alpha,
    overlay,
    paused,
  });
  stateRef.current = { goal, alpha, overlay, paused };

  const handleToggleTorch = async () => {
    const track = videoTrackRef.current;
    if (!track || !torchSupported) return;
    const next = !torchOn;
    try {
      const advanced: ExtendedConstraintSet[] = [{ torch: next }];
      await track.applyConstraints({
        advanced: advanced as unknown as MediaTrackConstraintSet[],
      });
      setTorchOn(next);
    } catch {
      // Ignore if device refuses torch toggle
    }
  };

  const handleToggleAeAfLock = async () => {
    const track = videoTrackRef.current;
    if (!track || !aeAfSupported) return;
    const nextLocked = !aeAfLocked;
    try {
      const caps = track.getCapabilities() as ExtendedTrackCapabilities;
      const constraint: ExtendedConstraintSet = {};
      if (caps.exposureMode?.includes(nextLocked ? 'manual' : 'continuous')) {
        constraint.exposureMode = nextLocked ? 'manual' : 'continuous';
      }
      if (caps.focusMode?.includes(nextLocked ? 'manual' : 'continuous')) {
        constraint.focusMode = nextLocked ? 'manual' : 'continuous';
      }
      await track.applyConstraints({
        advanced: [constraint as unknown as MediaTrackConstraintSet],
      });
      setAeAfLocked(nextLocked);
    } catch {
      // Ignore unsupported lock
    }
  };

  useEffect(() => {
    let cancelled = false;
    let rafId = 0;

    const stopStream = () => {
      if (streamRef.current) {
        streamRef.current.getTracks().forEach((tr) => tr.stop());
        streamRef.current = null;
      }
      videoTrackRef.current = null;
      setTorchOn(false);
      setAeAfLocked(false);
    };

    const startCamera = async () => {
      stopStream();
      setCamError(null);
      if (!navigator.mediaDevices?.getUserMedia) {
        setCamError('Live camera access requires HTTPS and a compatible mobile/desktop browser.');
        return;
      }

      try {
        const stream = await navigator.mediaDevices.getUserMedia({
          video: {
            facingMode: { ideal: facingMode },
            width: { ideal: 640 },
            height: { ideal: 480 },
          },
          audio: false,
        });
        if (cancelled) {
          stream.getTracks().forEach((tr) => tr.stop());
          return;
        }
        streamRef.current = stream;
        const track = stream.getVideoTracks()[0] ?? null;
        videoTrackRef.current = track;
        if (track && typeof track.getCapabilities === 'function') {
          try {
            const caps = track.getCapabilities() as ExtendedTrackCapabilities;
            setTorchSupported(Boolean(caps.torch));
            setAeAfSupported(
              Boolean(caps.exposureMode?.includes('manual') || caps.focusMode?.includes('manual')),
            );
          } catch {
            setTorchSupported(false);
            setAeAfSupported(false);
          }
        }

        const vid = videoRef.current;
        if (!vid) return;
        vid.srcObject = stream;
        await vid.play();

        const procW = 192;
        const vw = vid.videoWidth || 320;
        const vh = vid.videoHeight || 240;
        const procH = Math.max(96, Math.round((vh / vw) * procW));

        const workC = document.createElement('canvas');
        workC.width = procW;
        workC.height = procH;
        const workCtx = workC.getContext('2d', { willReadFrequently: true });
        if (!workCtx) return;

        const nPix = procW * procH;
        const lpLow = new Float32Array(nPix * 3);
        const lpHigh = new Float32Array(nPix * 3);
        const prevGray = new Float32Array(nPix);
        const outImg = workCtx.createImageData(procW, procH);
        let initialized = false;
        let lastTime = performance.now();
        let frameCounter = 0;
        let fpsTimer = performance.now();

        const disp = displayCanvasRef.current;
        if (disp) {
          disp.width = procW;
          disp.height = procH;
        }

        const loop = (now: number) => {
          if (cancelled) return;
          rafId = requestAnimationFrame(loop);

          const { paused: isPaused, goal: curGoal, alpha: curAlpha, overlay: curOverlay } =
            stateRef.current;
          if (isPaused || vid.readyState < 2) {
            lastTime = now;
            return;
          }

          const dt = Math.min(0.1, Math.max(0.008, (now - lastTime) / 1000));
          lastTime = now;

          workCtx.drawImage(vid, 0, 0, procW, procH);
          const raw = workCtx.getImageData(0, 0, procW, procH).data;

          if (!initialized) {
            for (let i = 0; i < nPix; i++) {
              const s = i * 4;
              const d = i * 3;
              lpLow[d] = raw[s];
              lpLow[d + 1] = raw[s + 1];
              lpLow[d + 2] = raw[s + 2];
              lpHigh[d] = raw[s];
              lpHigh[d + 1] = raw[s + 1];
              lpHigh[d + 2] = raw[s + 2];
              prevGray[i] = 0.299 * raw[s] + 0.587 * raw[s + 1] + 0.114 * raw[s + 2];
            }
            initialized = true;
          }

          const cfg = GOAL_CONFIG[curGoal];
          const aLow = 1 - Math.exp(-2 * Math.PI * cfg.fLow * dt);
          const aHigh = 1 - Math.exp(-2 * Math.PI * cfg.fHigh * dt);

          const outData = outImg.data;
          let sumLuma = 0;
          let sumMotionDiff = 0;

          for (let i = 0; i < nPix; i++) {
            const s = i * 4;
            const d = i * 3;
            const r = raw[s];
            const g = raw[s + 1];
            const b = raw[s + 2];
            const gray = 0.299 * r + 0.587 * g + 0.114 * b;
            sumLuma += gray;
            sumMotionDiff += Math.abs(gray - prevGray[i]);
            prevGray[i] = gray;

            lpLow[d] += aLow * (r - lpLow[d]);
            lpLow[d + 1] += aLow * (g - lpLow[d + 1]);
            lpLow[d + 2] += aLow * (b - lpLow[d + 2]);

            lpHigh[d] += aHigh * (r - lpHigh[d]);
            lpHigh[d + 1] += aHigh * (g - lpHigh[d + 1]);
            lpHigh[d + 2] += aHigh * (b - lpHigh[d + 2]);

            const dr = lpHigh[d] - lpLow[d];
            const dg = lpHigh[d + 1] - lpLow[d + 1];
            const db = lpHigh[d + 2] - lpLow[d + 2];

            if (curOverlay === 'heatmap') {
              const activity = Math.min(1, (Math.hypot(dr, dg, db) * curAlpha) / 140);
              const [hr, hg, hb] = infernoColor(activity);
              const blend = Math.min(0.85, activity * 1.15);
              outData[s] = Math.round(gray * (1 - blend) + hr * blend);
              outData[s + 1] = Math.round(gray * (1 - blend) + hg * blend);
              outData[s + 2] = Math.round(gray * (1 - blend) + hb * blend);
            } else if (curOverlay === 'ods_phase') {
              const signed = (0.299 * dr + 0.587 * dg + 0.114 * db) * curAlpha;
              const mag = Math.min(1, Math.abs(signed) / 70);
              const blend = Math.min(0.85, mag * 1.15);
              const tr = signed >= 0 ? 34 : 236;
              const tg = signed >= 0 ? 211 : 72;
              const tb = signed >= 0 ? 238 : 153;
              const base = gray * 0.7;
              outData[s] = Math.round(base * (1 - blend) + tr * blend);
              outData[s + 1] = Math.round(base * (1 - blend) + tg * blend);
              outData[s + 2] = Math.round(base * (1 - blend) + tb * blend);
            } else {
              outData[s] = Math.min(255, Math.max(0, Math.round(r + dr * curAlpha)));
              outData[s + 1] = Math.min(255, Math.max(0, Math.round(g + dg * curAlpha)));
              outData[s + 2] = Math.min(255, Math.max(0, Math.round(b + db * curAlpha)));
            }
            outData[s + 3] = 255;
          }

          displayCanvasRef.current?.getContext('2d')?.putImageData(outImg, 0, 0);

          frameCounter++;
          if (now - fpsTimer >= 800) {
            setFpsDisplay(Math.round((frameCounter * 1000) / (now - fpsTimer)));
            const avgLuma = sumLuma / nPix;
            const avgDiff = sumMotionDiff / nPix;
            if (avgLuma < 42) setLiveStatus('dark');
            else if (avgDiff > 8.5) setLiveStatus('shake');
            else setLiveStatus('steady');
            frameCounter = 0;
            fpsTimer = now;
          }
        };

        rafId = requestAnimationFrame(loop);
      } catch (err) {
        if (!cancelled) {
          setCamError(
            err instanceof Error ? err.message : 'Unable to access device camera.',
          );
        }
      }
    };

    void startCamera();

    return () => {
      cancelled = true;
      cancelAnimationFrame(rafId);
      stopStream();
    };
  }, [facingMode]);

  return (
    <section
      aria-label="Real-time live camera magnification"
      className="flex flex-col gap-4 rounded-2xl border border-[var(--accent-color)] bg-[var(--bg-surface)] p-4 shadow-sm sm:p-5"
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap items-center gap-2">
          <Video className="h-4 w-4 text-[var(--accent-color)]" aria-hidden="true" />
          <h2 className="text-sm font-semibold text-[var(--text-primary)]">
            Live Camera Viewfinder
          </h2>
          {fpsDisplay > 0 && (
            <span className="rounded-md bg-[var(--accent-soft)] px-2 py-0.5 font-mono text-[11px] font-semibold text-[var(--accent-color)]">
              {fpsDisplay} FPS
            </span>
          )}
          <span
            className={`rounded-md px-2 py-0.5 text-[11px] font-semibold ${
              liveStatus === 'steady'
                ? 'bg-[var(--success-bg)] text-[var(--success-text)]'
                : 'bg-[var(--warning-bg)] text-[var(--warning-text)]'
            }`}
          >
            {liveStatus === 'dark'
              ? 'Low Light — Try Torch'
              : liveStatus === 'shake'
                ? 'Hold Steadier'
                : 'Steady · Good Light'}
          </span>
        </div>

        <button
          type="button"
          onClick={onClose}
          className="inline-flex min-h-[36px] cursor-pointer items-center gap-1 rounded-lg border border-[var(--border-strong)] bg-[var(--bg-surface-muted)] px-3 py-1 text-xs font-semibold text-[var(--text-primary)] hover:border-[var(--accent-color)]"
        >
          <X className="h-3.5 w-3.5" aria-hidden="true" />
          Exit Live Mode
        </button>
      </div>

      {camError ? (
        <div
          role="alert"
          className="rounded-xl border border-[var(--danger-border)] bg-[var(--danger-bg)] p-4 text-sm text-[var(--danger-text)]"
        >
          {camError}
        </div>
      ) : (
        <>
          <div className="relative mx-auto w-full max-w-2xl overflow-hidden rounded-xl border border-[var(--border-strong)] bg-black">
            <video ref={videoRef} playsInline muted className="hidden" />
            <canvas
              ref={displayCanvasRef}
              className="block aspect-video w-full bg-black object-contain"
            />
            <span className="pointer-events-none absolute top-2.5 left-2.5 rounded-md bg-black/70 px-2 py-0.5 text-[11px] font-medium text-white">
              {overlay === 'ods_phase'
                ? 'ODS Phase (Cyan/Magenta)'
                : overlay === 'heatmap'
                  ? 'Activity Heatmap'
                  : 'Hold steady on wrist, chest, or vibrating part'}
            </span>
          </div>

          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="flex flex-wrap gap-1.5">
              {(Object.keys(GOAL_CONFIG) as LiveGoal[]).map((k) => (
                <button
                  key={k}
                  type="button"
                  onClick={() => {
                    setGoal(k);
                    setAlpha(GOAL_CONFIG[k].defaultAlpha);
                  }}
                  aria-pressed={goal === k}
                  className={`min-h-[38px] cursor-pointer rounded-xl border px-3 py-1.5 text-xs font-semibold transition ${
                    goal === k
                      ? 'border-[var(--accent-color)] bg-[var(--accent-soft)] text-[var(--accent-color)]'
                      : 'border-[var(--border-strong)] bg-[var(--bg-surface-elevated)] text-[var(--text-secondary)]'
                  }`}
                >
                  {GOAL_CONFIG[k].label}
                </button>
              ))}
            </div>

            <div className="flex flex-wrap items-center gap-1.5">
              <button
                type="button"
                onClick={() => setOverlay((v) => (v === 'heatmap' ? 'normal' : 'heatmap'))}
                aria-pressed={overlay === 'heatmap'}
                className={`inline-flex min-h-[38px] cursor-pointer items-center gap-1 rounded-xl border px-2.5 py-1.5 text-xs font-semibold transition ${
                  overlay === 'heatmap'
                    ? 'border-[var(--accent-color)] bg-[var(--accent-soft)] text-[var(--accent-color)]'
                    : 'border-[var(--border-strong)] bg-[var(--bg-surface-muted)] text-[var(--text-secondary)]'
                }`}
              >
                <Flame className="h-3.5 w-3.5" aria-hidden="true" />
                Heat
              </button>

              <button
                type="button"
                onClick={() => setOverlay((v) => (v === 'ods_phase' ? 'normal' : 'ods_phase'))}
                aria-pressed={overlay === 'ods_phase'}
                className={`inline-flex min-h-[38px] cursor-pointer items-center gap-1 rounded-xl border px-2.5 py-1.5 text-xs font-semibold transition ${
                  overlay === 'ods_phase'
                    ? 'border-[var(--accent-color)] bg-[var(--accent-soft)] text-[var(--accent-color)]'
                    : 'border-[var(--border-strong)] bg-[var(--bg-surface-muted)] text-[var(--text-secondary)]'
                }`}
              >
                <Waves className="h-3.5 w-3.5" aria-hidden="true" />
                ODS
              </button>

              {torchSupported && (
                <button
                  type="button"
                  onClick={() => void handleToggleTorch()}
                  aria-pressed={torchOn}
                  className={`inline-flex min-h-[38px] cursor-pointer items-center gap-1 rounded-xl border px-2.5 py-1.5 text-xs font-semibold transition ${
                    torchOn
                      ? 'border-[var(--warning-border)] bg-[var(--warning-bg)] text-[var(--warning-text)]'
                      : 'border-[var(--border-strong)] bg-[var(--bg-surface-muted)] text-[var(--text-secondary)]'
                  }`}
                >
                  <Flashlight className="h-3.5 w-3.5" aria-hidden="true" />
                  Torch
                </button>
              )}

              {aeAfSupported && (
                <button
                  type="button"
                  onClick={() => void handleToggleAeAfLock()}
                  aria-pressed={aeAfLocked}
                  className={`inline-flex min-h-[38px] cursor-pointer items-center gap-1 rounded-xl border px-2.5 py-1.5 text-xs font-semibold transition ${
                    aeAfLocked
                      ? 'border-[var(--accent-color)] bg-[var(--accent-soft)] text-[var(--accent-color)]'
                      : 'border-[var(--border-strong)] bg-[var(--bg-surface-muted)] text-[var(--text-secondary)]'
                  }`}
                >
                  <Lock className="h-3.5 w-3.5" aria-hidden="true" />
                  AE/AF
                </button>
              )}

              <button
                type="button"
                onClick={() => setPaused((v) => !v)}
                className="inline-flex min-h-[38px] cursor-pointer items-center gap-1 rounded-xl border border-[var(--border-strong)] bg-[var(--bg-surface-muted)] px-2.5 py-1.5 text-xs font-semibold text-[var(--text-primary)]"
              >
                {paused ? <Play className="h-3.5 w-3.5" /> : <Pause className="h-3.5 w-3.5" />}
                {paused ? 'Resume' : 'Pause'}
              </button>

              <button
                type="button"
                onClick={() =>
                  setFacingMode((prev) => (prev === 'environment' ? 'user' : 'environment'))
                }
                className="inline-flex min-h-[38px] cursor-pointer items-center gap-1 rounded-xl border border-[var(--border-strong)] bg-[var(--bg-surface-muted)] px-2.5 py-1.5 text-xs font-semibold text-[var(--text-primary)]"
              >
                <RefreshCw className="h-3.5 w-3.5" aria-hidden="true" />
                Flip
              </button>
            </div>
          </div>

          <div className="flex items-center gap-3 text-xs">
            <label htmlFor={`${baseId}-live-alpha`} className="shrink-0 font-medium text-[var(--text-secondary)]">
              Strength (&alpha;)
            </label>
            <input
              id={`${baseId}-live-alpha`}
              type="range"
              min={5}
              max={80}
              step={1}
              value={alpha}
              onChange={(e) => setAlpha(Number(e.target.value))}
              className="w-full"
            />
            <span className="w-8 text-right font-mono font-semibold">{alpha}</span>
          </div>
        </>
      )}
    </section>
  );
}
