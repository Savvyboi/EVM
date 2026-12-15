import { useEffect, useId, useRef, useState } from 'react';
import {
  Activity,
  AlertTriangle,
  ChevronDown,
  Compass,
  Hand,
  Loader2,
  Mic,
  Play,
  SlidersHorizontal,
  Sparkles,
  Waves,
} from 'lucide-react';
import type { EngineMode, EVMParams, JobStatusResponse, UploadResponse } from '../api/client';
import { LiveMicAnalyzer } from '../engine/acousticEngine';

interface ControlPanelProps {
  video: UploadResponse;
  engineMode: EngineMode;
  params: EVMParams;
  onChange: (next: EVMParams) => void;
  onRun: () => void;
  onAutoDetectBand?: () => void;
  isAutoDetecting?: boolean;
  job: JobStatusResponse | null;
  isProcessing: boolean;
}

interface GoalChip {
  id: string;
  label: string;
  mode: 'color' | 'motion';
  motion_algorithm?: 'riesz' | 'acceleration' | 'linear';
  f_low: number;
  f_high: number;
  alpha: number;
  filter_type: 'butterworth' | 'ideal' | 'acceleration';
  chrom_attenuation: number;
  pyramid_levels: number;
  lambda_c: number;
  stabilize?: boolean;
  tracking_mode?: 'global' | 'object_track';
}

const GOAL_CHIPS: GoalChip[] = [
  {
    id: 'pulse',
    label: 'Pulse',
    mode: 'color',
    f_low: 0.8,
    f_high: 2.0,
    alpha: 45,
    filter_type: 'ideal',
    chrom_attenuation: 1.0,
    pyramid_levels: 4,
    lambda_c: 16,
    stabilize: true,
  },
  {
    id: 'breathing',
    label: 'Breathing',
    mode: 'motion',
    motion_algorithm: 'riesz',
    f_low: 0.2,
    f_high: 0.5,
    alpha: 25,
    filter_type: 'butterworth',
    chrom_attenuation: 0.1,
    pyramid_levels: 4,
    lambda_c: 16,
    stabilize: true,
  },
  {
    id: 'hand_tremor',
    label: 'Hand Tremor',
    mode: 'motion',
    motion_algorithm: 'riesz',
    f_low: 3.0,
    f_high: 12.0,
    alpha: 22,
    filter_type: 'butterworth',
    chrom_attenuation: 0.1,
    pyramid_levels: 4,
    lambda_c: 16,
    stabilize: true,
    tracking_mode: 'object_track',
  },
  {
    id: 'motor_fan',
    label: 'Motor / Fan',
    mode: 'motion',
    motion_algorithm: 'riesz',
    f_low: 5.0,
    f_high: 14.0,
    alpha: 18,
    filter_type: 'butterworth',
    chrom_attenuation: 0.1,
    pyramid_levels: 4,
    lambda_c: 16,
    stabilize: true,
  },
  {
    id: 'messy_accel',
    label: 'Messy Scene',
    mode: 'motion',
    motion_algorithm: 'acceleration',
    f_low: 1.5,
    f_high: 5.0,
    alpha: 20,
    filter_type: 'acceleration',
    chrom_attenuation: 0.1,
    pyramid_levels: 4,
    lambda_c: 16,
    stabilize: false,
  },
];

function clampPresetFrequencies(
  fLow: number,
  fHigh: number,
  nyquist: number,
): { f_low: number; f_high: number } {
  const maxSafe = Math.max(0.25, Number((nyquist - 0.05).toFixed(2)));
  const clampedHigh = Math.max(0.15, Math.min(fHigh, maxSafe));
  const clampedLow = Math.max(
    0.05,
    Math.min(fLow, Number((clampedHigh - 0.05).toFixed(2))),
  );
  return {
    f_low: Number(clampedLow.toFixed(2)),
    f_high: Number(clampedHigh.toFixed(2)),
  };
}

function getStrengthBadge(alpha: number): string {
  if (alpha < 0) return 'Attenuate';
  if (alpha === 0) return 'Bypass';
  if (alpha < 18) return 'Subtle';
  if (alpha <= 45) return 'Medium';
  return 'Strong';
}

export function ControlPanel({
  video,
  engineMode,
  params,
  onChange,
  onRun,
  onAutoDetectBand,
  isAutoDetecting = false,
  job,
  isProcessing,
}: ControlPanelProps) {
  const baseId = useId();
  const effectiveFps = params.capture_fps_override ?? video.fps;
  const nyquist = Math.max(0.5, effectiveFps / 2);
  const maxFreqSlider = Math.max(0.5, Number((nyquist - 0.05).toFixed(2)));

  const [isMicTuning, setIsMicTuning] = useState(false);
  const [micTuneNote, setMicTuneNote] = useState<string | null>(null);
  const micTuneRef = useRef<LiveMicAnalyzer | null>(null);
  const micTuneTimerRef = useRef<number | null>(null);
  const paramsRef = useRef(params);
  paramsRef.current = params;

  useEffect(() => {
    return () => {
      if (micTuneTimerRef.current !== null) {
        window.clearTimeout(micTuneTimerRef.current);
        micTuneTimerRef.current = null;
      }
      micTuneRef.current?.stop();
      micTuneRef.current = null;
    };
  }, []);

  const handleMicTune = async () => {
    if (isMicTuning) {
      if (micTuneTimerRef.current !== null) {
        window.clearTimeout(micTuneTimerRef.current);
        micTuneTimerRef.current = null;
      }
      micTuneRef.current?.stop();
      micTuneRef.current = null;
      setIsMicTuning(false);
      return;
    }
    setMicTuneNote(null);
    const mic = new LiveMicAnalyzer();
    const ok = await mic.start();
    if (!ok) {
      setMicTuneNote('Microphone permission denied or unavailable.');
      return;
    }
    micTuneRef.current = mic;
    setIsMicTuning(true);
    let bestSnap = mic.sampleStatus(effectiveFps);
    const started = performance.now();
    const poll = () => {
      if (!micTuneRef.current) return;
      const s = mic.sampleStatus(effectiveFps);
      if (s.peakHz !== null && s.snrDb >= bestSnap.snrDb) {
        bestSnap = s;
      }
      if (performance.now() - started >= 1800) {
        mic.stop();
        micTuneRef.current = null;
        micTuneTimerRef.current = null;
        setIsMicTuning(false);
        if (bestSnap.peakHz !== null && bestSnap.suggestedBand) {
          onChange({
            ...paramsRef.current,
            mode: 'motion',
            f_low: bestSnap.suggestedBand.f_low,
            f_high: bestSnap.suggestedBand.f_high,
          });
          setMicTuneNote(
            bestSnap.isAliased
              ? `Mic ${bestSnap.peakHz} Hz → Alias ${bestSnap.aliasHz} Hz @ ${effectiveFps.toFixed(0)}fps`
              : `Mic ${bestSnap.peakHz} Hz (in-band)`,
          );
        } else {
          setMicTuneNote('No steady tonal peak detected — try closer to source.');
        }
        return;
      }
      if (micTuneTimerRef.current !== null) {
        window.clearTimeout(micTuneTimerRef.current);
      }
      micTuneTimerRef.current = window.setTimeout(poll, 160);
    };
    if (micTuneTimerRef.current !== null) {
      window.clearTimeout(micTuneTimerRef.current);
    }
    micTuneTimerRef.current = window.setTimeout(poll, 220);
  };

  const matchedGoal = GOAL_CHIPS.find((goal) => {
    const clamped = clampPresetFrequencies(goal.f_low, goal.f_high, nyquist);
    const algoMatch = goal.motion_algorithm
      ? params.motion_algorithm === goal.motion_algorithm
      : true;
    return (
      params.mode === goal.mode &&
      algoMatch &&
      params.alpha === goal.alpha &&
      Math.abs(params.f_low - clamped.f_low) < 0.011 &&
      Math.abs(params.f_high - clamped.f_high) < 0.011
    );
  });

  const needsRoiForObject =
    params.stabilize &&
    (params.tracking_mode === 'object_track' || params.tracking_mode === 'roi_crop') &&
    params.roi === null;

  const handleGoalClick = (goal: GoalChip) => {
    const { f_low, f_high } = clampPresetFrequencies(goal.f_low, goal.f_high, nyquist);
    const nextTracking =
      params.roi !== null
        ? goal.tracking_mode ?? params.tracking_mode
        : goal.tracking_mode === 'object_track'
          ? 'global'
          : params.tracking_mode === 'object_track' || params.tracking_mode === 'roi_crop'
            ? 'global'
            : goal.tracking_mode ?? params.tracking_mode;

    onChange({
      ...params,
      mode: goal.mode,
      motion_algorithm: goal.motion_algorithm ?? params.motion_algorithm,
      f_low,
      f_high,
      alpha: goal.alpha,
      filter_type: goal.filter_type,
      chrom_attenuation: goal.chrom_attenuation,
      pyramid_levels: goal.pyramid_levels,
      lambda_c: goal.lambda_c,
      stabilize: goal.stabilize ?? true,
      tracking_mode: nextTracking,
    });
  };

  const handleStabilizationSelect = (choice: 'global' | 'object_track' | 'off') => {
    if (choice === 'off') {
      onChange({ ...params, stabilize: false });
    } else if (choice === 'object_track') {
      onChange({ ...params, stabilize: true, tracking_mode: 'object_track' });
    } else {
      onChange({ ...params, stabilize: true, tracking_mode: 'global' });
    }
  };

  const handleLowFreqChange = (nextLow: number) => {
    const minGap = 0.05;
    const clampedLow = Math.min(nextLow, Number((maxFreqSlider - minGap).toFixed(2)));
    const nextHigh =
      params.f_high <= clampedLow
        ? Math.min(maxFreqSlider, Number((clampedLow + minGap).toFixed(2)))
        : params.f_high;
    onChange({
      ...params,
      f_low: Number(clampedLow.toFixed(2)),
      f_high: Number(nextHigh.toFixed(2)),
    });
  };

  const handleHighFreqChange = (nextHigh: number) => {
    const minGap = 0.05;
    const clampedHigh = Math.max(minGap + 0.05, nextHigh);
    const nextLow =
      params.f_low >= clampedHigh
        ? Math.max(0.05, Number((clampedHigh - minGap).toFixed(2)))
        : params.f_low;
    onChange({
      ...params,
      f_low: Number(nextLow.toFixed(2)),
      f_high: Number(clampedHigh.toFixed(2)),
    });
  };

  const handleModeSwitch = (mode: 'motion' | 'color') => {
    if (mode === params.mode) return;
    if (mode === 'motion') {
      onChange({
        ...params,
        mode: 'motion',
        filter_type: 'butterworth',
        chrom_attenuation: 0.1,
        alpha: 20,
      });
    } else {
      onChange({
        ...params,
        mode: 'color',
        filter_type: 'ideal',
        chrom_attenuation: 1.0,
        alpha: 45,
      });
    }
  };

  const handleCaptureFpsChange = (val: string) => {
    const nextOverride = val === 'auto' ? null : Number(val);
    const nextEff = nextOverride ?? video.fps;
    const nextNyq = Math.max(0.5, nextEff / 2);
    const clamped = clampPresetFrequencies(params.f_low, params.f_high, nextNyq);
    onChange({
      ...params,
      capture_fps_override: nextOverride,
      f_low: clamped.f_low,
      f_high: clamped.f_high,
    });
  };

  const stabChoice = !params.stabilize
    ? 'off'
    : params.tracking_mode === 'object_track'
      ? 'object_track'
      : 'global';

  const statusToneClass =
    job?.status === 'failed'
      ? 'border-[var(--danger-border)] bg-[var(--danger-bg)] text-[var(--danger-text)]'
      : job?.status === 'completed'
        ? 'border-[var(--success-border)] bg-[var(--success-bg)] text-[var(--success-text)]'
        : 'border-[var(--border-subtle)] bg-[var(--bg-surface-muted)] text-[var(--text-secondary)]';

  const axisDeg = params.motion_axis_deg ?? null;

  return (
    <section
      aria-label="Magnification controls"
      className="flex flex-col gap-4 rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-4 shadow-xs sm:p-5"
    >
      <div className="flex items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <SlidersHorizontal className="h-4 w-4 text-[var(--accent-color)]" aria-hidden="true" />
          <h2 className="text-sm font-semibold text-[var(--text-primary)]">
            Magnification Setup
          </h2>
        </div>
        <span className="text-[11px] text-[var(--text-muted)]">
          Max {maxFreqSlider.toFixed(1)} Hz
          {params.capture_fps_override ? ` (${params.capture_fps_override} fps)` : ''}
        </span>
      </div>

      {/* Quick Goal Chips */}
      <div className="flex flex-col gap-1.5">
        <span className="text-xs font-medium text-[var(--text-secondary)]">Goal</span>
        <div className="grid grid-cols-2 gap-1.5 sm:grid-cols-5">
          {GOAL_CHIPS.map((goal) => {
            const active = matchedGoal?.id === goal.id;
            return (
              <button
                key={goal.id}
                type="button"
                onClick={() => handleGoalClick(goal)}
                aria-pressed={active}
                className={`min-h-[38px] cursor-pointer rounded-xl border px-2 py-1.5 text-xs font-semibold transition ${
                  active
                    ? 'border-[var(--accent-color)] bg-[var(--accent-soft)] text-[var(--accent-color)]'
                    : 'border-[var(--border-strong)] bg-[var(--bg-surface-elevated)] text-[var(--text-secondary)] hover:border-[var(--accent-color)] hover:text-[var(--text-primary)]'
                }`}
              >
                {goal.label}
              </button>
            );
          })}
        </div>
      </div>

      {/* Essential Control 1: Strength (Alpha) + Motion Attenuation */}
      <div className="flex flex-col gap-1.5">
        <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
          <label
            htmlFor={`${baseId}-alpha`}
            className="font-medium text-[var(--text-secondary)]"
          >
            Strength (&alpha;)
          </label>
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={() =>
                onChange({
                  ...params,
                  alpha: params.alpha < 0 ? 20 : -1,
                })
              }
              aria-pressed={params.alpha < 0}
              className={`cursor-pointer rounded-md border px-2 py-0.5 text-[11px] font-semibold transition ${
                params.alpha < 0
                  ? 'border-amber-500 bg-amber-500/20 text-amber-400'
                  : 'border-[var(--border-strong)] bg-[var(--bg-surface-muted)] text-[var(--text-secondary)] hover:border-[var(--accent-color)]'
              }`}
              title="Set alpha to -1 to cancel/attenuate motion in the selected frequency band"
            >
              Suppress (-1&times;)
            </button>
            <span className="font-mono font-semibold text-[var(--text-primary)]">
              {params.alpha} &middot;{' '}
              <span
                className={`font-sans font-medium ${
                  params.alpha < 0 ? 'text-amber-400' : 'text-[var(--accent-color)]'
                }`}
              >
                {getStrengthBadge(params.alpha)}
              </span>
            </span>
          </div>
        </div>
        <input
          id={`${baseId}-alpha`}
          type="range"
          min={-1}
          max={150}
          step={1}
          value={params.alpha}
          onChange={(e) => onChange({ ...params, alpha: Number(e.target.value) })}
          className="w-full"
        />
      </div>

      {/* Essential Control 2: Auto-clamping Frequency Band + Auto-Detect */}
      <div className="flex flex-col gap-2">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <span className="text-xs font-medium text-[var(--text-secondary)]">
            Frequency Band
          </span>
          <div className="flex flex-wrap items-center gap-1.5">
            <button
              type="button"
              disabled={isProcessing}
              onClick={() => void handleMicTune()}
              title="Sample mic for 2s to detect sound/RPM and lock stroboscopic alias band"
              className={`inline-flex cursor-pointer items-center gap-1 rounded-lg border px-2.5 py-1 text-[11px] font-semibold transition disabled:opacity-50 ${
                isMicTuning
                  ? 'border-rose-500 bg-rose-500/20 text-rose-400'
                  : 'border-[var(--border-strong)] bg-[var(--bg-surface-muted)] text-[var(--accent-color)] hover:border-[var(--accent-color)]'
              }`}
            >
              <Mic className="h-3 w-3" aria-hidden="true" />
              {isMicTuning ? 'Listening...' : 'Mic Tune'}
            </button>
            {onAutoDetectBand && (
              <button
                type="button"
                disabled={isAutoDetecting || isProcessing}
                onClick={onAutoDetectBand}
                className="inline-flex cursor-pointer items-center gap-1 rounded-lg border border-[var(--border-strong)] bg-[var(--bg-surface-muted)] px-2.5 py-1 text-[11px] font-semibold text-[var(--accent-color)] transition hover:border-[var(--accent-color)] disabled:opacity-50"
              >
                {isAutoDetecting ? (
                  <Loader2 className="h-3 w-3 animate-spin" aria-hidden="true" />
                ) : (
                  <Sparkles className="h-3 w-3" aria-hidden="true" />
                )}
                Auto-Detect Hz
              </button>
            )}
          </div>
        </div>
        {micTuneNote && (
          <p className="font-mono text-[11px] text-[var(--text-secondary)]">{micTuneNote}</p>
        )}

        <div className="grid grid-cols-2 gap-3">
          <div className="flex flex-col gap-1.5">
            <div className="flex items-center justify-between text-xs">
              <label
                htmlFor={`${baseId}-flow`}
                className="font-medium text-[var(--text-secondary)]"
              >
                Low Hz
              </label>
              <span className="font-mono font-semibold text-[var(--text-primary)]">
                {params.f_low.toFixed(2)}
              </span>
            </div>
            <input
              id={`${baseId}-flow`}
              type="range"
              min={0.05}
              max={maxFreqSlider}
              step={0.01}
              value={params.f_low}
              onChange={(e) => handleLowFreqChange(Number(e.target.value))}
              className="w-full"
            />
          </div>

          <div className="flex flex-col gap-1.5">
            <div className="flex items-center justify-between text-xs">
              <label
                htmlFor={`${baseId}-fhigh`}
                className="font-medium text-[var(--text-secondary)]"
              >
                High Hz
              </label>
              <span className="font-mono font-semibold text-[var(--text-primary)]">
                {params.f_high.toFixed(2)}
              </span>
            </div>
            <input
              id={`${baseId}-fhigh`}
              type="range"
              min={0.1}
              max={maxFreqSlider}
              step={0.01}
              value={params.f_high}
              onChange={(e) => handleHighFreqChange(Number(e.target.value))}
              className="w-full"
            />
          </div>
        </div>
      </div>

      {/* Essential Control 3: Stabilization Segmented Control */}
      <div className="flex flex-col gap-2">
        <span className="text-xs font-medium text-[var(--text-secondary)]">Stabilization</span>
        <div className="grid grid-cols-3 gap-1.5 rounded-xl bg-[var(--bg-surface-muted)] p-1">
          <button
            type="button"
            onClick={() => handleStabilizationSelect('global')}
            aria-pressed={stabChoice === 'global'}
            className={`min-h-[38px] cursor-pointer rounded-lg px-2 py-1.5 text-xs font-semibold transition ${
              stabChoice === 'global'
                ? 'bg-[var(--accent-color)] text-[var(--accent-text)] shadow-xs'
                : 'text-[var(--text-secondary)] hover:text-[var(--text-primary)]'
            }`}
          >
            Camera Shake
          </button>

          <button
            type="button"
            onClick={() => handleStabilizationSelect('object_track')}
            aria-pressed={stabChoice === 'object_track'}
            className={`inline-flex min-h-[38px] cursor-pointer items-center justify-center gap-1 rounded-lg px-2 py-1.5 text-xs font-semibold transition ${
              stabChoice === 'object_track'
                ? 'bg-[var(--accent-color)] text-[var(--accent-text)] shadow-xs'
                : 'text-[var(--text-secondary)] hover:text-[var(--text-primary)]'
            }`}
          >
            <Hand className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
            Moving Object
          </button>

          <button
            type="button"
            onClick={() => handleStabilizationSelect('off')}
            aria-pressed={stabChoice === 'off'}
            className={`min-h-[38px] cursor-pointer rounded-lg px-2 py-1.5 text-xs font-semibold transition ${
              stabChoice === 'off'
                ? 'bg-[var(--accent-color)] text-[var(--accent-text)] shadow-xs'
                : 'text-[var(--text-secondary)] hover:text-[var(--text-primary)]'
            }`}
          >
            Off
          </button>
        </div>

        {needsRoiForObject && (
          <p className="rounded-lg border border-[var(--warning-border)] bg-[var(--warning-bg)] px-3 py-2 text-xs font-medium text-[var(--warning-text)]">
            Draw a box over the moving object (e.g., arm) on the Target Region frame first.
          </p>
        )}

        {params.stabilize && (
          <label
            htmlFor={`${baseId}-output-stab`}
            className="checkbox-label flex items-center gap-2.5 pt-0.5 text-xs text-[var(--text-secondary)]"
          >
            <input
              id={`${baseId}-output-stab`}
              type="checkbox"
              className="visually-hidden h-4 w-4"
              checked={params.output_stabilized}
              onChange={(e) =>
                onChange({ ...params, output_stabilized: e.target.checked })
              }
            />
            <span>
              Keep Stabilized View{' '}
              <span className="text-[var(--text-muted)]">
                (uncheck to preserve original movement)
              </span>
            </span>
          </label>
        )}
      </div>

      {/* Primary CTA Button */}
      <button
        type="button"
        onClick={onRun}
        disabled={isProcessing || needsRoiForObject}
        className="inline-flex min-h-[46px] w-full cursor-pointer items-center justify-center gap-2 rounded-xl bg-[var(--accent-color)] px-4 py-3 text-sm font-semibold text-[var(--accent-text)] shadow-xs transition hover:bg-[var(--accent-hover)] disabled:cursor-not-allowed disabled:opacity-50"
      >
        {isProcessing ? (
          <>
            <Loader2 className="h-4 w-4 animate-spin" aria-hidden="true" />
            Processing...
          </>
        ) : (
          <>
            <Play className="h-4 w-4 fill-current" aria-hidden="true" />
            Magnify Video
          </>
        )}
      </button>

      {/* Live Job Progress */}
      {job && (
        <div
          aria-live="polite"
          className={`flex flex-col gap-2 rounded-xl border p-3.5 ${statusToneClass}`}
        >
          <div className="flex items-center justify-between gap-2 text-xs font-semibold">
            <span className="rounded bg-black/10 px-1.5 py-0.5 uppercase tracking-wider dark:bg-white/10">
              {job.status}
            </span>
            <span className="font-mono">{Math.round(job.progress)}%</span>
          </div>

          <progress
            max={100}
            value={job.progress}
            className="h-2 w-full"
            aria-label="Processing progress"
          >
            {Math.round(job.progress)}%
          </progress>

          <p className="text-xs">{job.message}</p>
        </div>
      )}

      {/* Collapsible Advanced Settings */}
      <details className="group rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-surface-muted)]/50">
        <summary className="flex min-h-[42px] cursor-pointer list-none items-center justify-between px-3.5 py-2 text-xs font-semibold text-[var(--text-secondary)] select-none hover:text-[var(--text-primary)]">
          <span>Advanced Settings &amp; Messy-Video Tools</span>
          <ChevronDown
            className="h-4 w-4 transition-transform group-open:rotate-180"
            aria-hidden="true"
          />
        </summary>

        <div className="flex flex-col gap-4 border-t border-[var(--border-subtle)] px-3.5 py-3.5">
          {/* Signal Mode & Algorithm */}
          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
            <div className="flex flex-col gap-1.5">
              <span className="text-xs font-medium text-[var(--text-secondary)]">
                Magnification Type
              </span>
              <div className="grid grid-cols-2 gap-1.5 rounded-xl bg-[var(--bg-surface)] p-1">
                <button
                  type="button"
                  onClick={() => handleModeSwitch('motion')}
                  aria-pressed={params.mode === 'motion'}
                  className={`flex cursor-pointer items-center justify-center gap-1.5 rounded-lg px-2.5 py-1.5 text-xs font-semibold transition ${
                    params.mode === 'motion'
                      ? 'bg-[var(--accent-color)] text-[var(--accent-text)]'
                      : 'text-[var(--text-secondary)]'
                  }`}
                >
                  <Waves className="h-3.5 w-3.5" aria-hidden="true" />
                  Motion
                </button>
                <button
                  type="button"
                  onClick={() => handleModeSwitch('color')}
                  aria-pressed={params.mode === 'color'}
                  className={`flex cursor-pointer items-center justify-center gap-1.5 rounded-lg px-2.5 py-1.5 text-xs font-semibold transition ${
                    params.mode === 'color'
                      ? 'bg-[var(--accent-color)] text-[var(--accent-text)]'
                      : 'text-[var(--text-secondary)]'
                  }`}
                >
                  <Activity className="h-3.5 w-3.5" aria-hidden="true" />
                  Color
                </button>
              </div>
            </div>

            {params.mode === 'motion' ? (
              <div className="flex flex-col gap-1.5">
                <label
                  htmlFor={`${baseId}-motion-algo`}
                  className="text-xs font-medium text-[var(--text-secondary)]"
                >
                  Motion Algorithm
                </label>
                <select
                  id={`${baseId}-motion-algo`}
                  value={params.motion_algorithm}
                  onChange={(e) =>
                    onChange({
                      ...params,
                      motion_algorithm: e.target.value as 'riesz' | 'acceleration' | 'linear',
                    })
                  }
                  className="w-full rounded-lg border border-[var(--border-strong)] bg-[var(--bg-surface-elevated)] px-2.5 py-2 text-xs text-[var(--text-primary)] focus:border-[var(--accent-color)] focus:outline-none"
                >
                  <option value="riesz">Phase-Based Riesz (Cleaner)</option>
                  <option value="acceleration">Acceleration (Messy / No Track)</option>
                  <option value="linear">Classic Linear Laplacian</option>
                </select>
              </div>
            ) : (
              <div className="flex flex-col gap-1.5">
                <label
                  htmlFor={`${baseId}-rppg-method`}
                  className="text-xs font-medium text-[var(--text-secondary)]"
                >
                  rPPG Pulse Extractor
                </label>
                <select
                  id={`${baseId}-rppg-method`}
                  value={params.rppg_method ?? 'pos'}
                  onChange={(e) =>
                    onChange({
                      ...params,
                      rppg_method: e.target.value as 'pos' | 'chrom' | 'yiq',
                    })
                  }
                  className="w-full rounded-lg border border-[var(--border-strong)] bg-[var(--bg-surface-elevated)] px-2.5 py-2 text-xs text-[var(--text-primary)] focus:border-[var(--accent-color)] focus:outline-none"
                >
                  <option value="pos">POS (Motion-Robust)</option>
                  <option value="chrom">CHROM (Glare-Robust)</option>
                  <option value="yiq">Classic YIQ</option>
                </select>
              </div>
            )}
          </div>

          {/* Directional Riesz Motion Filter + Sharpness */}
          {params.mode === 'motion' && params.motion_algorithm === 'riesz' && (
            <div className="flex flex-col gap-2 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-2.5">
              <div className="flex items-center justify-between text-xs">
                <span className="flex items-center gap-1.5 font-medium text-[var(--text-secondary)]">
                  <Compass className="h-3.5 w-3.5 text-[var(--accent-color)]" aria-hidden="true" />
                  Directional Filter
                </span>
                <span className="font-mono text-[11px] font-semibold text-[var(--text-primary)]">
                  {(params.directional_mode ?? 'omni').toUpperCase()}
                  {(params.directional_mode === 'custom' || axisDeg !== null)
                    ? ` (${Math.round(axisDeg ?? 45)}°)`
                    : ''}
                </span>
              </div>
              <div className="grid grid-cols-5 gap-1">
                {(
                  [
                    { label: 'Omni', mode: 'omni', deg: null },
                    { label: 'Horiz', mode: 'horizontal', deg: 0 },
                    { label: 'Vert', mode: 'vertical', deg: 90 },
                    { label: 'Radial', mode: 'radial', deg: null },
                    { label: 'Custom', mode: 'custom', deg: axisDeg ?? 45 },
                  ] as const
                ).map((opt) => {
                  const active = (params.directional_mode ?? 'omni') === opt.mode;
                  return (
                    <button
                      key={opt.mode}
                      type="button"
                      onClick={() =>
                        onChange({
                          ...params,
                          directional_mode: opt.mode,
                          motion_axis_deg: opt.deg,
                        })
                      }
                      aria-pressed={active}
                      className={`cursor-pointer rounded-md border px-1 py-1 text-[11px] font-semibold transition ${
                        active
                          ? 'border-[var(--accent-color)] bg-[var(--accent-soft)] text-[var(--accent-color)]'
                          : 'border-[var(--border-strong)] bg-[var(--bg-surface-muted)] text-[var(--text-secondary)]'
                      }`}
                    >
                      {opt.label}
                    </button>
                  );
                })}
              </div>
              {(params.directional_mode ?? 'omni') !== 'omni' && (
                <div className="flex flex-col gap-1.5 pt-1">
                  {(params.directional_mode === 'custom' || axisDeg !== null) && (
                    <div className="flex items-center gap-2 text-[11px]">
                      <span className="w-16 shrink-0 text-[var(--text-secondary)]">Angle</span>
                      <input
                        aria-label="Motion lock angle in degrees"
                        type="range"
                        min={0}
                        max={180}
                        step={5}
                        value={axisDeg ?? 45}
                        onChange={(e) =>
                          onChange({
                            ...params,
                            directional_mode: 'custom',
                            motion_axis_deg: Number(e.target.value),
                          })
                        }
                        className="w-full"
                      />
                    </div>
                  )}
                  <div className="flex items-center gap-2 text-[11px]">
                    <span className="w-16 shrink-0 text-[var(--text-secondary)]">
                      Sharp ({(params.directional_sharpness ?? 2).toFixed(1)})
                    </span>
                    <input
                      aria-label="Directional sharpness exponent"
                      type="range"
                      min={1}
                      max={6}
                      step={0.5}
                      value={params.directional_sharpness ?? 2}
                      onChange={(e) =>
                        onChange({
                          ...params,
                          directional_sharpness: Number(e.target.value),
                        })
                      }
                      className="w-full"
                    />
                  </div>
                </div>
              )}
            </div>
          )}

          {/* Messy Video & Signal Checkboxes */}
          <div className="flex flex-col gap-2">
            <label
              htmlFor={`${baseId}-outlier`}
              className="checkbox-label flex items-center gap-2.5 text-xs text-[var(--text-primary)]"
            >
              <input
                id={`${baseId}-outlier`}
                type="checkbox"
                className="visually-hidden h-4 w-4"
                checked={params.reject_outlier_frames ?? true}
                onChange={(e) =>
                  onChange({ ...params, reject_outlier_frames: e.target.checked })
                }
              />
              <span>Reject &amp; Interpolate Blurry / Glitched Frames</span>
            </label>

            {params.mode === 'motion' && (
              <>
                <label
                  htmlFor={`${baseId}-deblock`}
                  className="checkbox-label flex items-center gap-2.5 text-xs text-[var(--text-primary)]"
                >
                  <input
                    id={`${baseId}-deblock`}
                    type="checkbox"
                    className="visually-hidden h-4 w-4"
                    checked={params.deblock_denoise ?? true}
                    onChange={(e) =>
                      onChange({ ...params, deblock_denoise: e.target.checked })
                    }
                  />
                  <span>Compression Deblock &amp; Noise-Floor Gate</span>
                </label>

                <label
                  htmlFor={`${baseId}-impact`}
                  className="checkbox-label flex items-center gap-2.5 text-xs text-[var(--text-primary)]"
                >
                  <input
                    id={`${baseId}-impact`}
                    type="checkbox"
                    className="visually-hidden h-4 w-4"
                    checked={params.impact_analysis ?? false}
                    onChange={(e) =>
                      onChange({ ...params, impact_analysis: e.target.checked })
                    }
                  />
                  <span>Impact / Ring-Down Damping (&zeta; &amp; &tau;)</span>
                </label>
              </>
            )}

            {params.stabilize && (
              <label
                htmlFor={`${baseId}-rolling`}
                className="checkbox-label flex items-center gap-2.5 text-xs text-[var(--text-primary)]"
              >
                <input
                  id={`${baseId}-rolling`}
                  type="checkbox"
                  className="visually-hidden h-4 w-4"
                  checked={params.rolling_shutter_correction ?? false}
                  onChange={(e) =>
                    onChange({ ...params, rolling_shutter_correction: e.target.checked })
                  }
                />
                <span>Rolling-Shutter Strip De-Wobble</span>
              </label>
            )}

            {params.stabilize && params.mode === 'motion' && (
              <label
                htmlFor={`${baseId}-bandsplit`}
                className="checkbox-label flex items-center gap-2.5 text-xs text-[var(--text-primary)]"
              >
                <input
                  id={`${baseId}-bandsplit`}
                  type="checkbox"
                  className="visually-hidden h-4 w-4"
                  checked={params.band_split_stabilization}
                  onChange={(e) =>
                    onChange({ ...params, band_split_stabilization: e.target.checked })
                  }
                />
                <span>Band-Split Stabilization (keep rigid tremors intact)</span>
              </label>
            )}

            {params.stabilize && params.tracking_mode === 'object_track' && (
              <label
                htmlFor={`${baseId}-nonrigid`}
                className="checkbox-label flex items-center gap-2.5 text-xs text-[var(--text-primary)]"
              >
                <input
                  id={`${baseId}-nonrigid`}
                  type="checkbox"
                  className="visually-hidden h-4 w-4"
                  checked={params.non_rigid_refinement}
                  onChange={(e) =>
                    onChange({ ...params, non_rigid_refinement: e.target.checked })
                  }
                />
                <span>Compensate Limb Flex (Non-Rigid Mesh)</span>
              </label>
            )}

            {params.mode === 'color' && (
              <>
                <label
                  htmlFor={`${baseId}-skinmask`}
                  className="checkbox-label flex items-center gap-2.5 text-xs text-[var(--text-primary)]"
                >
                  <input
                    id={`${baseId}-skinmask`}
                    type="checkbox"
                    className="visually-hidden h-4 w-4"
                    checked={params.skin_mask_only ?? true}
                    onChange={(e) =>
                      onChange({ ...params, skin_mask_only: e.target.checked })
                    }
                  />
                  <span>Auto Skin-Mask Pulse Isolation</span>
                </label>

                <label
                  htmlFor={`${baseId}-skinvideo`}
                  className="checkbox-label flex items-center gap-2.5 text-xs text-[var(--text-primary)]"
                >
                  <input
                    id={`${baseId}-skinvideo`}
                    type="checkbox"
                    className="visually-hidden h-4 w-4"
                    checked={params.apply_skin_mask_video ?? false}
                    onChange={(e) =>
                      onChange({ ...params, apply_skin_mask_video: e.target.checked })
                    }
                  />
                  <span>Auto-Skin Video Mask (Suppress Non-Skin Video)</span>
                </label>

                <label
                  htmlFor={`${baseId}-exposure`}
                  className="checkbox-label flex items-center gap-2.5 text-xs text-[var(--text-primary)]"
                >
                  <input
                    id={`${baseId}-exposure`}
                    type="checkbox"
                    className="visually-hidden h-4 w-4"
                    checked={params.compensate_exposure}
                    onChange={(e) =>
                      onChange({ ...params, compensate_exposure: e.target.checked })
                    }
                  />
                  <span>Compensate Camera Exposure Flicker</span>
                </label>
              </>
            )}

            {params.roi !== null && (
              <label
                htmlFor={`${baseId}-roicrop`}
                className="checkbox-label flex items-center gap-2.5 text-xs text-[var(--text-primary)]"
              >
                <input
                  id={`${baseId}-roicrop`}
                  type="checkbox"
                  className="visually-hidden h-4 w-4"
                  checked={params.tracking_mode === 'roi_crop'}
                  onChange={(e) =>
                    onChange({
                      ...params,
                      stabilize: true,
                      tracking_mode: e.target.checked ? 'roi_crop' : 'object_track',
                    })
                  }
                />
                <span>Static ROI Crop Only (no rotation/scale tracking)</span>
              </label>
            )}
          </div>

          {/* Filter, Slow-Mo FPS & Pyramid Settings */}
          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
            <div className="flex flex-col gap-1.5">
              <label
                htmlFor={`${baseId}-filter`}
                className="text-xs font-medium text-[var(--text-secondary)]"
              >
                Temporal Filter
              </label>
              <select
                id={`${baseId}-filter`}
                value={params.filter_type}
                onChange={(e) =>
                  onChange({
                    ...params,
                    filter_type: e.target.value as 'butterworth' | 'ideal' | 'acceleration',
                  })
                }
                className="w-full rounded-lg border border-[var(--border-strong)] bg-[var(--bg-surface-elevated)] px-2.5 py-2 text-xs text-[var(--text-primary)] focus:border-[var(--accent-color)] focus:outline-none"
              >
                <option value="butterworth">Butterworth IIR</option>
                <option value="ideal">Ideal FFT</option>
                <option value="acceleration">Acceleration (DoG)</option>
              </select>
            </div>

            <div className="flex flex-col gap-1.5">
              <span className="text-xs font-medium text-[var(--text-secondary)]">
                Spectrum Estimator
              </span>
              <div className="grid grid-cols-2 gap-1 rounded-lg bg-[var(--bg-surface-elevated)] p-1">
                <button
                  type="button"
                  onClick={() => onChange({ ...params, spectrum_method: 'fft' })}
                  className={`cursor-pointer rounded-md py-1.5 text-xs font-semibold ${
                    (params.spectrum_method ?? 'fft') === 'fft'
                      ? 'bg-[var(--accent-color)] text-[var(--accent-text)]'
                      : 'text-[var(--text-secondary)]'
                  }`}
                >
                  FFT
                </button>
                <button
                  type="button"
                  onClick={() => onChange({ ...params, spectrum_method: 'welch' })}
                  className={`cursor-pointer rounded-md py-1.5 text-xs font-semibold ${
                    params.spectrum_method === 'welch'
                      ? 'bg-[var(--accent-color)] text-[var(--accent-text)]'
                      : 'text-[var(--text-secondary)]'
                  }`}
                >
                  Welch PSD
                </button>
              </div>
            </div>

            <div className="flex flex-col gap-1.5">
              <label
                htmlFor={`${baseId}-slowmo`}
                className="text-xs font-medium text-[var(--text-secondary)]"
              >
                Capture FPS (Slow-Mo Override)
              </label>
              <select
                id={`${baseId}-slowmo`}
                value={params.capture_fps_override ? String(params.capture_fps_override) : 'auto'}
                onChange={(e) => handleCaptureFpsChange(e.target.value)}
                className="w-full rounded-lg border border-[var(--border-strong)] bg-[var(--bg-surface-elevated)] px-2.5 py-2 text-xs text-[var(--text-primary)] focus:border-[var(--accent-color)] focus:outline-none"
              >
                <option value="auto">Auto ({video.fps.toFixed(0)} fps)</option>
                <option value="60">60 fps</option>
                <option value="120">120 fps Slow-Mo</option>
                <option value="240">240 fps Slow-Mo</option>
              </select>
            </div>

            <div className="flex flex-col gap-1.5">
              <div className="flex items-center justify-between text-xs">
                <label
                  htmlFor={`${baseId}-levels`}
                  className="font-medium text-[var(--text-secondary)]"
                >
                  Pyramid Levels
                </label>
                <span className="font-mono font-semibold text-[var(--text-primary)]">
                  {params.pyramid_levels}
                </span>
              </div>
              <input
                id={`${baseId}-levels`}
                type="range"
                min={2}
                max={6}
                step={1}
                value={params.pyramid_levels}
                onChange={(e) =>
                  onChange({ ...params, pyramid_levels: Number(e.target.value) })
                }
                className="w-full"
              />
            </div>

            <div className="flex flex-col gap-1.5">
              <div className="flex items-center justify-between text-xs">
                <label
                  htmlFor={`${baseId}-chrom`}
                  className="font-medium text-[var(--text-secondary)]"
                >
                  Color Attenuation
                </label>
                <span className="font-mono font-semibold text-[var(--text-primary)]">
                  {params.chrom_attenuation.toFixed(2)}
                </span>
              </div>
              <input
                id={`${baseId}-chrom`}
                type="range"
                min={0}
                max={1}
                step={0.05}
                value={params.chrom_attenuation}
                onChange={(e) =>
                  onChange({ ...params, chrom_attenuation: Number(e.target.value) })
                }
                className="w-full"
              />
            </div>

            {params.mode === 'motion' && (
              <div className="flex flex-col gap-1.5">
                <div className="flex items-center justify-between text-xs">
                  <label
                    htmlFor={`${baseId}-lambdac`}
                    className="font-medium text-[var(--text-secondary)]"
                  >
                    Spatial Cutoff (&lambda;<sub>c</sub>)
                  </label>
                  <span className="font-mono font-semibold text-[var(--text-primary)]">
                    {params.lambda_c}
                  </span>
                </div>
                <input
                  id={`${baseId}-lambdac`}
                  type="range"
                  min={4}
                  max={100}
                  step={1}
                  value={params.lambda_c}
                  onChange={(e) =>
                    onChange({ ...params, lambda_c: Number(e.target.value) })
                  }
                  className="w-full"
                />
              </div>
            )}
          </div>

          {engineMode === 'server' && (
            <div className="flex flex-wrap items-center justify-between gap-2 pt-1">
              <label
                htmlFor={`${baseId}-fullres`}
                className="checkbox-label flex items-center gap-2.5 text-xs text-[var(--text-primary)]"
              >
                <input
                  id={`${baseId}-fullres`}
                  type="checkbox"
                  className="visually-hidden h-4 w-4"
                  checked={params.full_resolution}
                  onChange={(e) =>
                    onChange({ ...params, full_resolution: e.target.checked })
                  }
                />
                <span>Full Resolution (Python Server)</span>
              </label>

              {video.width > 640 && (
                <span className="inline-flex items-center gap-1 rounded-md border border-[var(--warning-border)] bg-[var(--warning-bg)] px-2 py-0.5 text-[11px] font-medium text-[var(--warning-text)]">
                  <AlertTriangle className="h-3 w-3 shrink-0" aria-hidden="true" />
                  High RAM ({video.width}&times;{video.height})
                </span>
              )}
            </div>
          )}
        </div>
      </details>
    </section>
  );
}
