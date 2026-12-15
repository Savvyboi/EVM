import { useEffect, useId, useRef, useState } from 'react';
import {
  Camera,
  Cpu,
  Flame,
  Flashlight,
  Lock,
  Pause,
  Play,
  RefreshCw,
  Sliders,
  Sparkles,
  UserCheck,
  Video,
  Waves,
  X,
} from 'lucide-react';
import { isWebGpuAvailable, WebGpuLiveEvmEngine } from '../engine/webgpu/liveWebGpuEvm';

export interface CapturedLiveClip {
  frames: Uint8ClampedArray[];
  width: number;
  height: number;
  fps: number;
  preset: 'pulse' | 'breathing' | 'vibration';
  defaultRoi?: [number, number, number, number];
}

interface LiveCameraModeProps {
  onClose: () => void;
  onCapturedClip?: (clip: CapturedLiveClip) => void;
}

type LiveGoal = 'pulse' | 'breathing' | 'vibration';
type LiveOverlay = 'normal' | 'heatmap' | 'ods_phase';

interface RangeCap {
  min?: number;
  max?: number;
  step?: number;
}

interface ExtendedTrackCapabilities extends MediaTrackCapabilities {
  torch?: boolean;
  focusMode?: string[];
  exposureMode?: string[];
  whiteBalanceMode?: string[];
  exposureTime?: RangeCap;
  iso?: RangeCap;
  frameRate?: RangeCap;
}

interface ExtendedConstraintSet extends MediaTrackConstraintSet {
  torch?: boolean;
  focusMode?: string;
  exposureMode?: string;
  whiteBalanceMode?: string;
  exposureTime?: number;
  iso?: number;
  frameRate?: number;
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

export function LiveCameraMode({ onClose, onCapturedClip }: LiveCameraModeProps) {
  const baseId = useId();
  const videoRef = useRef<HTMLVideoElement>(null);
  const displayCanvasRef = useRef<HTMLCanvasElement>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const videoTrackRef = useRef<MediaStreamTrack | null>(null);
  const gpuEngineRef = useRef<WebGpuLiveEvmEngine | null>(null);
  const gpuBusyRef = useRef(false);

  const [facingMode, setFacingMode] = useState<'environment' | 'user'>('environment');
  const [selfiePulseMode, setSelfiePulseMode] = useState(false);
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
  const [shakePct, setShakePct] = useState(0);
  const [clipPct, setClipPct] = useState(0);

  // WebGPU acceleration state
  const webGpuSupported = isWebGpuAvailable();
  const [useWebGpu, setUseWebGpu] = useState(false);
  const [gpuReady, setGpuReady] = useState(false);

  // Pro manual camera controls
  const [showProControls, setShowProControls] = useState(false);
  const [capsInfo, setCapsInfo] = useState<ExtendedTrackCapabilities | null>(null);
  const [targetFps, setTargetFps] = useState<number>(30);
  const [exposureTime, setExposureTime] = useState<number>(0);
  const [isoVal, setIsoVal] = useState<number>(0);
  const [wbMode, setWbMode] = useState<string>('continuous');

  // 5s Capture & Analyze buffer
  const [isCapturingClip, setIsCapturingClip] = useState(false);
  const [captureProgressPct, setCaptureProgressPct] = useState(0);
  const captureRef = useRef<{
    active: boolean;
    startTs: number;
    frames: Uint8ClampedArray[];
    w: number;
    h: number;
    timestamps: number[];
  } | null>(null);

  const stateRef = useRef({
    goal,
    alpha,
    overlay,
    paused,
    useWebGpu,
    gpuReady,
  });
  stateRef.current = { goal, alpha, overlay, paused, useWebGpu, gpuReady };

  useEffect(() => {
    if (!useWebGpu || !webGpuSupported) {
      gpuEngineRef.current?.dispose();
      gpuEngineRef.current = null;
      setGpuReady(false);
      return;
    }
    let alive = true;
    const eng = new WebGpuLiveEvmEngine();
    void eng.init().then((ok) => {
      if (!alive) {
        eng.dispose();
        return;
      }
      if (ok) {
        gpuEngineRef.current = eng;
        setGpuReady(true);
      } else {
        eng.dispose();
        setGpuReady(false);
        setUseWebGpu(false);
      }
    });
    return () => {
      alive = false;
      eng.dispose();
      gpuEngineRef.current = null;
    };
  }, [useWebGpu, webGpuSupported]);

  const applyAdvancedConstraint = async (patch: ExtendedConstraintSet) => {
    const track = videoTrackRef.current;
    if (!track) return;
    try {
      await track.applyConstraints({
        advanced: [patch as unknown as MediaTrackConstraintSet],
      });
    } catch {
      // Device rejected manual constraint
    }
  };

  const handleToggleTorch = async () => {
    const track = videoTrackRef.current;
    if (!track || !torchSupported) return;
    const next = !torchOn;
    await applyAdvancedConstraint({ torch: next });
    setTorchOn(next);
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
      await applyAdvancedConstraint(constraint);
      setAeAfLocked(nextLocked);
    } catch {
      // Ignore unsupported lock
    }
  };

  const handleEnterSelfiePulse = () => {
    const next = !selfiePulseMode;
    setSelfiePulseMode(next);
    if (next) {
      setFacingMode('user');
      setGoal('pulse');
      setAlpha(GOAL_CONFIG.pulse.defaultAlpha);
      setOverlay('normal');
    } else {
      setFacingMode('environment');
    }
  };

  const handleStart5sCapture = () => {
    if (!onCapturedClip || isCapturingClip) return;
    const vid = videoRef.current;
    if (!vid || vid.readyState < 2) return;
    const capW = Math.min(320, vid.videoWidth || 320);
    const capH = Math.max(120, Math.round(((vid.videoHeight || 240) / Math.max(1, vid.videoWidth || 320)) * capW));
    captureRef.current = {
      active: true,
      startTs: performance.now(),
      frames: [],
      w: capW,
      h: capH,
      timestamps: [],
    };
    setIsCapturingClip(true);
    setCaptureProgressPct(0);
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
            frameRate: { ideal: targetFps },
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
            setCapsInfo(caps);
            setTorchSupported(Boolean(caps.torch));
            setAeAfSupported(
              Boolean(caps.exposureMode?.includes('manual') || caps.focusMode?.includes('manual')),
            );
            if (caps.exposureTime?.min !== undefined) {
              setExposureTime(Math.round(((caps.exposureTime.min + (caps.exposureTime.max ?? caps.exposureTime.min)) / 2)));
            }
            if (caps.iso?.min !== undefined) {
              setIsoVal(Math.round(((caps.iso.min + (caps.iso.max ?? caps.iso.min)) / 2)));
            }
          } catch {
            setCapsInfo(null);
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

        const capC = document.createElement('canvas');
        const capCtx = capC.getContext('2d', { willReadFrequently: true });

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

          const {
            paused: isPaused,
            goal: curGoal,
            alpha: curAlpha,
            overlay: curOverlay,
            useWebGpu: gpuOn,
            gpuReady: gpuOk,
          } = stateRef.current;
          if (isPaused || vid.readyState < 2) {
            lastTime = now;
            return;
          }

          const dt = Math.min(0.1, Math.max(0.008, (now - lastTime) / 1000));
          lastTime = now;

          // Record 5s capture clip if active
          const cap = captureRef.current;
          if (cap && cap.active && capCtx && onCapturedClip) {
            if (capC.width !== cap.w || capC.height !== cap.h) {
              capC.width = cap.w;
              capC.height = cap.h;
            }
            capCtx.drawImage(vid, 0, 0, cap.w, cap.h);
            const snap = new Uint8ClampedArray(capCtx.getImageData(0, 0, cap.w, cap.h).data);
            cap.frames.push(snap);
            cap.timestamps.push(now);
            const elapsedMs = now - cap.startTs;
            setCaptureProgressPct(Math.min(100, Math.round((elapsedMs / 5000) * 100)));
            if (elapsedMs >= 5000 || cap.frames.length >= 160) {
              cap.active = false;
              const totalSec = Math.max(0.5, (cap.timestamps[cap.timestamps.length - 1] - cap.timestamps[0]) / 1000);
              const measuredFps = Math.max(10, Math.min(60, Math.round(cap.frames.length / totalSec)));
              setIsCapturingClip(false);
              setCaptureProgressPct(0);
              onCapturedClip({
                frames: cap.frames,
                width: cap.w,
                height: cap.h,
                fps: measuredFps,
                preset: curGoal,
                defaultRoi: selfiePulseMode
                  ? [
                      Math.round(cap.w * 0.28),
                      Math.round(cap.h * 0.16),
                      Math.round(cap.w * 0.44),
                      Math.round(cap.h * 0.54),
                    ]
                  : undefined,
              });
            }
          }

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

          let sumLuma = 0;
          let sumMotionDiff = 0;
          let clippedCount = 0;
          for (let i = 0; i < nPix; i++) {
            const s = i * 4;
            const r = raw[s];
            const g = raw[s + 1];
            const b = raw[s + 2];
            if (r >= 250 || g >= 250 || b >= 250) clippedCount++;
            const gray = 0.299 * r + 0.587 * g + 0.114 * b;
            sumLuma += gray;
            sumMotionDiff += Math.abs(gray - prevGray[i]);
            prevGray[i] = gray;
          }

          if (gpuOn && gpuOk && curOverlay === 'normal' && gpuEngineRef.current && !gpuBusyRef.current) {
            gpuBusyRef.current = true;
            void gpuEngineRef.current
              .processFrame(raw, curAlpha, aLow, aHigh, 1.0)
              .then((gpuOut) => {
                if (gpuOut && !cancelled && gpuOut.length === outImg.data.length) {
                  outImg.data.set(gpuOut);
                  displayCanvasRef.current?.getContext('2d')?.putImageData(outImg, 0, 0);
                }
              })
              .finally(() => {
                gpuBusyRef.current = false;
              });
          } else {
            const outData = outImg.data;
            for (let i = 0; i < nPix; i++) {
              const s = i * 4;
              const d = i * 3;
              const r = raw[s];
              const g = raw[s + 1];
              const b = raw[s + 2];
              const gray = 0.299 * r + 0.587 * g + 0.114 * b;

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
          }

          frameCounter++;
          if (now - fpsTimer >= 600) {
            setFpsDisplay(Math.round((frameCounter * 1000) / (now - fpsTimer)));
            const avgLuma = sumLuma / nPix;
            const avgDiff = sumMotionDiff / nPix;
            setShakePct(Math.min(100, Math.round(avgDiff * 7.5)));
            setClipPct(Math.round((clippedCount / nPix) * 100));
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
  }, [facingMode, targetFps, selfiePulseMode, onCapturedClip]);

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

        <div className="flex flex-wrap items-center gap-1.5">
          <button
            type="button"
            onClick={handleEnterSelfiePulse}
            aria-pressed={selfiePulseMode}
            className={`inline-flex min-h-[36px] cursor-pointer items-center gap-1 rounded-lg border px-2.5 py-1 text-xs font-semibold ${
              selfiePulseMode
                ? 'border-rose-500 bg-rose-500/20 text-rose-400'
                : 'border-[var(--border-strong)] bg-[var(--bg-surface-muted)] text-[var(--text-primary)] hover:border-[var(--accent-color)]'
            }`}
          >
            <UserCheck className="h-3.5 w-3.5" aria-hidden="true" />
            Selfie Pulse
          </button>

          <button
            type="button"
            onClick={onClose}
            className="inline-flex min-h-[36px] cursor-pointer items-center gap-1 rounded-lg border border-[var(--border-strong)] bg-[var(--bg-surface-muted)] px-3 py-1 text-xs font-semibold text-[var(--text-primary)] hover:border-[var(--accent-color)]"
          >
            <X className="h-3.5 w-3.5" aria-hidden="true" />
            Exit
          </button>
        </div>
      </div>

      {/* Pre-Capture Stability & Lighting Meter */}
      <div className="grid grid-cols-2 gap-3 rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-surface-muted)]/60 px-3 py-2 text-[11px]">
        <div className="flex items-center gap-2">
          <span className="shrink-0 text-[var(--text-secondary)]">Motion Jitter</span>
          <div className="h-2 flex-1 overflow-hidden rounded-full bg-slate-800">
            <div
              className={`h-full transition-all ${
                shakePct < 35 ? 'bg-emerald-500' : shakePct < 65 ? 'bg-amber-400' : 'bg-rose-500'
              }`}
              style={{ width: `${shakePct}%` }}
            />
          </div>
          <span className="w-8 text-right font-mono">{shakePct}%</span>
        </div>
        <div className="flex items-center gap-2">
          <span className="shrink-0 text-[var(--text-secondary)]">Clipped Glare</span>
          <div className="h-2 flex-1 overflow-hidden rounded-full bg-slate-800">
            <div
              className={`h-full transition-all ${
                clipPct < 5 ? 'bg-emerald-500' : clipPct < 15 ? 'bg-amber-400' : 'bg-rose-500'
              }`}
              style={{ width: `${Math.min(100, clipPct * 3)}%` }}
            />
          </div>
          <span className="w-8 text-right font-mono">{clipPct}%</span>
        </div>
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
            {selfiePulseMode && (
              <svg
                viewBox="0 0 100 100"
                preserveAspectRatio="none"
                className="pointer-events-none absolute inset-0 h-full w-full"
              >
                <rect
                  x="28"
                  y="16"
                  width="44"
                  height="54"
                  rx="8"
                  fill="none"
                  stroke="#fb7185"
                  strokeWidth="1.2"
                  strokeDasharray="3 2"
                />
                <text x="50" y="12" textAnchor="middle" fill="#fecdd3" fontSize="4.5" fontWeight="bold">
                  CENTER FOREHEAD INSIDE GUIDE
                </text>
              </svg>
            )}
            <span className="pointer-events-none absolute top-2.5 left-2.5 rounded-md bg-black/70 px-2 py-0.5 text-[11px] font-medium text-white">
              {overlay === 'ods_phase'
                ? 'ODS Phase (Cyan/Magenta)'
                : overlay === 'heatmap'
                  ? 'Activity Heatmap'
                  : selfiePulseMode
                    ? 'Selfie Pulse Guide Active'
                    : 'Hold steady on wrist, chest, or vibrating part'}
            </span>
          </div>

          <div className="flex flex-wrap items-center justify-between gap-2">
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
                  className={`min-h-[36px] cursor-pointer rounded-xl border px-3 py-1 text-xs font-semibold transition ${
                    goal === k
                      ? 'border-[var(--accent-color)] bg-[var(--accent-soft)] text-[var(--accent-color)]'
                      : 'border-[var(--border-strong)] bg-[var(--bg-surface-elevated)] text-[var(--text-secondary)]'
                  }`}
                >
                  {GOAL_CONFIG[k].label}
                </button>
              ))}
            </div>

            {onCapturedClip && (
              <button
                type="button"
                disabled={isCapturingClip}
                onClick={handleStart5sCapture}
                className="inline-flex min-h-[38px] cursor-pointer items-center gap-1.5 rounded-xl bg-emerald-600 px-3 py-1.5 text-xs font-semibold text-white shadow-xs hover:bg-emerald-500 disabled:opacity-70"
              >
                {isCapturingClip ? (
                  <>
                    <Sparkles className="h-3.5 w-3.5 animate-pulse" aria-hidden="true" />
                    Capturing {captureProgressPct}%
                  </>
                ) : (
                  <>
                    <Camera className="h-3.5 w-3.5" aria-hidden="true" />
                    Capture 5s &amp; Analyze
                  </>
                )}
              </button>
            )}
          </div>

          <div className="flex flex-wrap items-center gap-1.5">
            <button
              type="button"
              onClick={() => setOverlay((v) => (v === 'heatmap' ? 'normal' : 'heatmap'))}
              aria-pressed={overlay === 'heatmap'}
              className={`inline-flex min-h-[36px] cursor-pointer items-center gap-1 rounded-xl border px-2.5 py-1 text-xs font-semibold transition ${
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
              className={`inline-flex min-h-[36px] cursor-pointer items-center gap-1 rounded-xl border px-2.5 py-1 text-xs font-semibold transition ${
                overlay === 'ods_phase'
                  ? 'border-[var(--accent-color)] bg-[var(--accent-soft)] text-[var(--accent-color)]'
                  : 'border-[var(--border-strong)] bg-[var(--bg-surface-muted)] text-[var(--text-secondary)]'
              }`}
            >
              <Waves className="h-3.5 w-3.5" aria-hidden="true" />
              ODS
            </button>

            {webGpuSupported && (
              <button
                type="button"
                onClick={() => setUseWebGpu((v) => !v)}
                aria-pressed={useWebGpu}
                className={`inline-flex min-h-[36px] cursor-pointer items-center gap-1 rounded-xl border px-2.5 py-1 text-xs font-semibold ${
                  useWebGpu
                    ? 'border-indigo-500 bg-indigo-500/20 text-indigo-300'
                    : 'border-[var(--border-strong)] bg-[var(--bg-surface-muted)] text-[var(--text-secondary)]'
                }`}
              >
                <Cpu className="h-3.5 w-3.5" aria-hidden="true" />
                {useWebGpu && gpuReady ? 'WebGPU' : 'CPU'}
              </button>
            )}

            {torchSupported && (
              <button
                type="button"
                onClick={() => void handleToggleTorch()}
                aria-pressed={torchOn}
                className={`inline-flex min-h-[36px] cursor-pointer items-center gap-1 rounded-xl border px-2.5 py-1 text-xs font-semibold ${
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
                className={`inline-flex min-h-[36px] cursor-pointer items-center gap-1 rounded-xl border px-2.5 py-1 text-xs font-semibold ${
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
              onClick={() => setShowProControls((v) => !v)}
              aria-pressed={showProControls}
              className="inline-flex min-h-[36px] cursor-pointer items-center gap-1 rounded-xl border border-[var(--border-strong)] bg-[var(--bg-surface-muted)] px-2.5 py-1 text-xs font-semibold text-[var(--text-primary)]"
            >
              <Sliders className="h-3.5 w-3.5" aria-hidden="true" />
              Pro Cam
            </button>

            <button
              type="button"
              onClick={() => setPaused((v) => !v)}
              className="inline-flex min-h-[36px] cursor-pointer items-center gap-1 rounded-xl border border-[var(--border-strong)] bg-[var(--bg-surface-muted)] px-2.5 py-1 text-xs font-semibold text-[var(--text-primary)]"
            >
              {paused ? <Play className="h-3.5 w-3.5" /> : <Pause className="h-3.5 w-3.5" />}
              {paused ? 'Resume' : 'Pause'}
            </button>

            <button
              type="button"
              onClick={() => {
                setSelfiePulseMode(false);
                setFacingMode((prev) => (prev === 'environment' ? 'user' : 'environment'));
              }}
              className="inline-flex min-h-[36px] cursor-pointer items-center gap-1 rounded-xl border border-[var(--border-strong)] bg-[var(--bg-surface-muted)] px-2.5 py-1 text-xs font-semibold text-[var(--text-primary)]"
            >
              <RefreshCw className="h-3.5 w-3.5" aria-hidden="true" />
              Flip
            </button>
          </div>

          {showProControls && (
            <div className="grid grid-cols-1 gap-2 rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-surface-muted)]/60 p-3 text-xs sm:grid-cols-2">
              <label className="flex items-center justify-between gap-2">
                <span className="text-[var(--text-secondary)]">Target FPS</span>
                <select
                  value={targetFps}
                  onChange={(e) => setTargetFps(Number(e.target.value))}
                  className="rounded border border-[var(--border-strong)] bg-[var(--bg-surface)] px-2 py-1 font-mono text-xs"
                >
                  {[30, 60, 120]
                    .filter((f) => !capsInfo?.frameRate?.max || f <= capsInfo.frameRate.max + 1)
                    .map((f) => (
                      <option key={f} value={f}>
                        {f} fps
                      </option>
                    ))}
                </select>
              </label>

              {capsInfo?.whiteBalanceMode && (
                <label className="flex items-center justify-between gap-2">
                  <span className="text-[var(--text-secondary)]">White Balance</span>
                  <select
                    value={wbMode}
                    onChange={(e) => {
                      setWbMode(e.target.value);
                      void applyAdvancedConstraint({ whiteBalanceMode: e.target.value });
                    }}
                    className="rounded border border-[var(--border-strong)] bg-[var(--bg-surface)] px-2 py-1 font-mono text-xs"
                  >
                    {capsInfo.whiteBalanceMode.map((m) => (
                      <option key={m} value={m}>
                        {m}
                      </option>
                    ))}
                  </select>
                </label>
              )}

              {capsInfo?.exposureTime?.min !== undefined && capsInfo.exposureTime.max !== undefined && (
                <label className="flex items-center gap-2">
                  <span className="shrink-0 text-[var(--text-secondary)]">Shutter</span>
                  <input
                    type="range"
                    min={capsInfo.exposureTime.min}
                    max={capsInfo.exposureTime.max}
                    step={capsInfo.exposureTime.step ?? 10}
                    value={exposureTime}
                    onChange={(e) => {
                      const val = Number(e.target.value);
                      setExposureTime(val);
                      void applyAdvancedConstraint({ exposureMode: 'manual', exposureTime: val });
                    }}
                    className="w-full"
                  />
                </label>
              )}

              {capsInfo?.iso?.min !== undefined && capsInfo.iso.max !== undefined && (
                <label className="flex items-center gap-2">
                  <span className="shrink-0 text-[var(--text-secondary)]">ISO</span>
                  <input
                    type="range"
                    min={capsInfo.iso.min}
                    max={capsInfo.iso.max}
                    step={capsInfo.iso.step ?? 50}
                    value={isoVal}
                    onChange={(e) => {
                      const val = Number(e.target.value);
                      setIsoVal(val);
                      void applyAdvancedConstraint({ iso: val });
                    }}
                    className="w-full"
                  />
                </label>
              )}
            </div>
          )}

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
