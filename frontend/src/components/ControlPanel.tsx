import { useId } from 'react';
import {
  Activity,
  AlertTriangle,
  Loader2,
  Play,
  SlidersHorizontal,
  Waves,
} from 'lucide-react';
import type { EVMParams, JobStatusResponse, UploadResponse } from '../api/client';

interface ControlPanelProps {
  video: UploadResponse;
  params: EVMParams;
  onChange: (next: EVMParams) => void;
  onRun: () => void;
  job: JobStatusResponse | null;
  isProcessing: boolean;
}

interface PresetOption {
  id: string;
  label: string;
  mode: 'color' | 'motion';
  f_low: number;
  f_high: number;
  alpha: number;
  filter_type: 'butterworth' | 'ideal';
  chrom_attenuation: number;
  pyramid_levels: number;
  lambda_c: number;
}

const PRESETS: PresetOption[] = [
  {
    id: 'human_pulse',
    label: 'Human Pulse (Color, 0.8–2.0 Hz, α=40)',
    mode: 'color',
    f_low: 0.8,
    f_high: 2.0,
    alpha: 40,
    filter_type: 'ideal',
    chrom_attenuation: 1.0,
    pyramid_levels: 4,
    lambda_c: 16,
  },
  {
    id: 'breathing',
    label: 'Breathing (Motion, 0.2–0.5 Hz, α=25)',
    mode: 'motion',
    f_low: 0.2,
    f_high: 0.5,
    alpha: 25,
    filter_type: 'butterworth',
    chrom_attenuation: 0.1,
    pyramid_levels: 4,
    lambda_c: 16,
  },
  {
    id: 'mechanical_vibration',
    label: 'Mechanical Vibration (Motion, 5.0–15.0 Hz, α=15)',
    mode: 'motion',
    f_low: 5.0,
    f_high: 15.0,
    alpha: 15,
    filter_type: 'butterworth',
    chrom_attenuation: 0.1,
    pyramid_levels: 4,
    lambda_c: 16,
  },
  {
    id: 'synthetic_motion',
    label: 'Synthetic Demo: Motion (Motion, 1.5–2.5 Hz, α=20)',
    mode: 'motion',
    f_low: 1.5,
    f_high: 2.5,
    alpha: 20,
    filter_type: 'butterworth',
    chrom_attenuation: 0.1,
    pyramid_levels: 4,
    lambda_c: 16,
  },
  {
    id: 'synthetic_pulse',
    label: 'Synthetic Demo: Pulse (Color, 1.0–2.0 Hz, α=50)',
    mode: 'color',
    f_low: 1.0,
    f_high: 2.0,
    alpha: 50,
    filter_type: 'ideal',
    chrom_attenuation: 1.0,
    pyramid_levels: 4,
    lambda_c: 16,
  },
];

function clampPresetFrequencies(
  fLow: number,
  fHigh: number,
  nyquist: number,
): { f_low: number; f_high: number } {
  const maxSafe = Math.max(0.2, Number((nyquist - 0.05).toFixed(2)));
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

export function ControlPanel({
  video,
  params,
  onChange,
  onRun,
  job,
  isProcessing,
}: ControlPanelProps) {
  const baseId = useId();
  const nyquist = Math.max(0.5, video.fps / 2);
  const maxFreqSlider = Math.max(0.5, Number((nyquist - 0.05).toFixed(2)));
  const invalidBand = params.f_low >= params.f_high;

  const matchedPreset = PRESETS.find((preset) => {
    const clamped = clampPresetFrequencies(preset.f_low, preset.f_high, nyquist);
    return (
      params.mode === preset.mode &&
      params.alpha === preset.alpha &&
      Math.abs(params.f_low - clamped.f_low) < 0.011 &&
      Math.abs(params.f_high - clamped.f_high) < 0.011 &&
      params.filter_type === preset.filter_type
    );
  });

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
        alpha: 40,
      });
    }
  };

  const handlePresetSelect = (presetId: string) => {
    const preset = PRESETS.find((p) => p.id === presetId);
    if (!preset) return;
    const { f_low, f_high } = clampPresetFrequencies(
      preset.f_low,
      preset.f_high,
      nyquist,
    );
    onChange({
      ...params,
      mode: preset.mode,
      f_low,
      f_high,
      alpha: preset.alpha,
      filter_type: preset.filter_type,
      chrom_attenuation: preset.chrom_attenuation,
      pyramid_levels: preset.pyramid_levels,
      lambda_c: preset.lambda_c,
    });
  };

  const statusToneClass =
    job?.status === 'failed'
      ? 'border-[var(--danger-border)] bg-[var(--danger-bg)] text-[var(--danger-text)]'
      : job?.status === 'completed'
        ? 'border-[var(--success-border)] bg-[var(--success-bg)] text-[var(--success-text)]'
        : 'border-[var(--border-subtle)] bg-[var(--bg-surface-muted)] text-[var(--text-secondary)]';

  return (
    <section
      aria-label="Magnification controls"
      className="flex flex-col gap-5 rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-5 shadow-xs"
    >
      <div className="flex items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <SlidersHorizontal className="h-4 w-4 text-[var(--accent-color)]" aria-hidden="true" />
          <h2 className="text-sm font-semibold text-[var(--text-primary)]">
            EVM Parameters &amp; Stabilization
          </h2>
        </div>
        <span className="text-xs text-[var(--text-muted)]">
          Nyquist limit: {nyquist.toFixed(2)} Hz
        </span>
      </div>

      {/* Mode toggle */}
      <div className="grid grid-cols-2 gap-2 rounded-xl bg-[var(--bg-surface-muted)] p-1">
        <button
          type="button"
          onClick={() => handleModeSwitch('motion')}
          aria-pressed={params.mode === 'motion'}
          className={`flex cursor-pointer items-center justify-center gap-2 rounded-lg px-3 py-2 text-xs font-semibold transition ${
            params.mode === 'motion'
              ? 'bg-[var(--accent-color)] text-[var(--accent-text)] shadow-xs'
              : 'text-[var(--text-secondary)] hover:text-[var(--text-primary)]'
          }`}
        >
          <Waves className="h-3.5 w-3.5" aria-hidden="true" />
          Motion Magnification
        </button>

        <button
          type="button"
          onClick={() => handleModeSwitch('color')}
          aria-pressed={params.mode === 'color'}
          className={`flex cursor-pointer items-center justify-center gap-2 rounded-lg px-3 py-2 text-xs font-semibold transition ${
            params.mode === 'color'
              ? 'bg-[var(--accent-color)] text-[var(--accent-text)] shadow-xs'
              : 'text-[var(--text-secondary)] hover:text-[var(--text-primary)]'
          }`}
        >
          <Activity className="h-3.5 w-3.5" aria-hidden="true" />
          Color Magnification
        </button>
      </div>

      {/* Presets */}
      <div className="flex flex-col gap-1.5">
        <label
          htmlFor={`${baseId}-preset`}
          className="text-xs font-medium text-[var(--text-secondary)]"
        >
          Preset Configuration
        </label>
        <select
          id={`${baseId}-preset`}
          value={matchedPreset?.id ?? 'custom'}
          onChange={(e) => handlePresetSelect(e.target.value)}
          className="w-full rounded-lg border border-[var(--border-strong)] bg-[var(--bg-surface-elevated)] px-3 py-2 text-sm text-[var(--text-primary)] focus:border-[var(--accent-color)] focus:outline-none"
        >
          <option value="custom" disabled>
            Custom configuration
          </option>
          {PRESETS.map((preset) => (
            <option key={preset.id} value={preset.id}>
              {preset.label}
            </option>
          ))}
        </select>
      </div>

      {/* Sliders */}
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
        {/* Alpha */}
        <div className="flex flex-col gap-1.5 sm:col-span-2">
          <div className="flex items-center justify-between text-xs">
            <label
              htmlFor={`${baseId}-alpha`}
              className="font-medium text-[var(--text-secondary)]"
            >
              Amplification Factor (&alpha;)
            </label>
            <span className="font-mono font-semibold text-[var(--text-primary)]">
              {params.alpha}
            </span>
          </div>
          <input
            id={`${baseId}-alpha`}
            type="range"
            min={0}
            max={150}
            step={1}
            value={params.alpha}
            onChange={(e) => onChange({ ...params, alpha: Number(e.target.value) })}
            className="w-full"
          />
        </div>

        {/* Low Cutoff */}
        <div className="flex flex-col gap-1.5">
          <div className="flex items-center justify-between text-xs">
            <label
              htmlFor={`${baseId}-flow`}
              className="font-medium text-[var(--text-secondary)]"
            >
              Low Cutoff (f<sub>low</sub>)
            </label>
            <span className="font-mono font-semibold text-[var(--text-primary)]">
              {params.f_low.toFixed(2)} Hz
            </span>
          </div>
          <input
            id={`${baseId}-flow`}
            type="range"
            min={0.05}
            max={maxFreqSlider}
            step={0.05}
            value={params.f_low}
            onChange={(e) => onChange({ ...params, f_low: Number(e.target.value) })}
            className="w-full"
          />
        </div>

        {/* High Cutoff */}
        <div className="flex flex-col gap-1.5">
          <div className="flex items-center justify-between text-xs">
            <label
              htmlFor={`${baseId}-fhigh`}
              className="font-medium text-[var(--text-secondary)]"
            >
              High Cutoff (f<sub>high</sub>)
            </label>
            <span className="font-mono font-semibold text-[var(--text-primary)]">
              {params.f_high.toFixed(2)} Hz
            </span>
          </div>
          <input
            id={`${baseId}-fhigh`}
            type="range"
            min={0.1}
            max={maxFreqSlider}
            step={0.05}
            value={params.f_high}
            onChange={(e) => onChange({ ...params, f_high: Number(e.target.value) })}
            className="w-full"
          />
        </div>

        {/* Pyramid Levels */}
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

        {/* Chrominance Attenuation */}
        <div className="flex flex-col gap-1.5">
          <div className="flex items-center justify-between text-xs">
            <label
              htmlFor={`${baseId}-chrom`}
              className="font-medium text-[var(--text-secondary)]"
            >
              Chrominance Attenuation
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

        {/* Spatial Cutoff (motion mode only) */}
        {params.mode === 'motion' && (
          <div className="flex flex-col gap-1.5 sm:col-span-2">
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

      {invalidBand && (
        <p
          role="alert"
          className="rounded-lg border border-[var(--danger-border)] bg-[var(--danger-bg)] px-3 py-2 text-xs font-medium text-[var(--danger-text)]"
        >
          Low cutoff frequency ({params.f_low.toFixed(2)} Hz) must be strictly less than high
          cutoff frequency ({params.f_high.toFixed(2)} Hz).
        </p>
      )}

      {/* Selectors */}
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
                filter_type: e.target.value as 'butterworth' | 'ideal',
              })
            }
            className="w-full rounded-lg border border-[var(--border-strong)] bg-[var(--bg-surface-elevated)] px-3 py-2 text-sm text-[var(--text-primary)] focus:border-[var(--accent-color)] focus:outline-none"
          >
            <option value="butterworth">Butterworth IIR</option>
            <option value="ideal">Ideal FFT</option>
          </select>
        </div>

        <div className="flex flex-col gap-1.5">
          <label
            htmlFor={`${baseId}-tracking`}
            className="text-xs font-medium text-[var(--text-secondary)]"
          >
            Tracking Mode
          </label>
          <select
            id={`${baseId}-tracking`}
            value={params.tracking_mode}
            onChange={(e) =>
              onChange({
                ...params,
                tracking_mode: e.target.value as 'global' | 'roi_crop',
              })
            }
            className="w-full rounded-lg border border-[var(--border-strong)] bg-[var(--bg-surface-elevated)] px-3 py-2 text-sm text-[var(--text-primary)] focus:border-[var(--accent-color)] focus:outline-none"
          >
            <option value="global">Global Stabilization</option>
            <option value="roi_crop" disabled={params.roi === null}>
              ROI Crop &amp; Lock {params.roi === null ? '(Draw ROI first)' : ''}
            </option>
          </select>
          {params.roi === null && (
            <span className="text-[11px] text-[var(--text-muted)]">
              Draw an ROI on the frame to enable ROI Crop &amp; Lock.
            </span>
          )}
        </div>
      </div>

      {/* Checkboxes */}
      <div className="flex flex-col gap-2.5 rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-surface-muted)]/60 p-3.5">
        <label htmlFor={`${baseId}-stabilize`} className="checkbox-label flex items-center gap-2.5 text-sm text-[var(--text-primary)]">
          <input
            id={`${baseId}-stabilize`}
            type="checkbox"
            className="visually-hidden h-4 w-4"
            checked={params.stabilize}
            onChange={(e) =>
              onChange({ ...params, stabilize: e.target.checked })
            }
          />
          <span>Enable Stabilization</span>
        </label>

        <label
          htmlFor={`${baseId}-output-stab`}
          className={`checkbox-label flex items-center gap-2.5 text-sm ${
            params.stabilize
              ? 'text-[var(--text-primary)]'
              : 'text-[var(--text-muted)] opacity-60'
          }`}
        >
          <input
            id={`${baseId}-output-stab`}
            type="checkbox"
            className="visually-hidden h-4 w-4"
            disabled={!params.stabilize}
            checked={params.output_stabilized}
            onChange={(e) =>
              onChange({ ...params, output_stabilized: e.target.checked })
            }
          />
          <span>
            Keep Output Stabilized{' '}
            <span className="text-xs text-[var(--text-muted)]">
              (uncheck to restore original camera motion)
            </span>
          </span>
        </label>

        <div className="flex flex-wrap items-center justify-between gap-2">
          <label
            htmlFor={`${baseId}-fullres`}
            className="checkbox-label flex items-center gap-2.5 text-sm text-[var(--text-primary)]"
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
            <span>Full Resolution</span>
          </label>

          {video.width > 640 && (
            <span className="inline-flex items-center gap-1 rounded-md border border-[var(--warning-border)] bg-[var(--warning-bg)] px-2 py-0.5 text-[11px] font-medium text-[var(--warning-text)]">
              <AlertTriangle className="h-3 w-3 shrink-0" aria-hidden="true" />
              High RAM usage ({video.width}&times;{video.height})
            </span>
          )}
        </div>
      </div>

      {/* Run button */}
      <button
        type="button"
        onClick={onRun}
        disabled={isProcessing || invalidBand}
        className="inline-flex w-full cursor-pointer items-center justify-center gap-2 rounded-xl bg-[var(--accent-color)] px-4 py-3 text-sm font-semibold text-[var(--accent-text)] shadow-xs transition hover:bg-[var(--accent-hover)] disabled:cursor-not-allowed disabled:opacity-50"
      >
        {isProcessing ? (
          <>
            <Loader2 className="h-4 w-4 animate-spin" aria-hidden="true" />
            Processing Magnification...
          </>
        ) : (
          <>
            <Play className="h-4 w-4 fill-current" aria-hidden="true" />
            Run Eulerian Magnification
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
            <span className="inline-flex items-center gap-1.5 uppercase tracking-wider">
              <span className="rounded bg-black/10 px-1.5 py-0.5 dark:bg-white/10">
                {job.status}
              </span>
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
    </section>
  );
}
