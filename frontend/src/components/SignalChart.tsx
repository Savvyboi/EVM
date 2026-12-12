import { Activity } from 'lucide-react';
import type { SignalSpectrum } from '../api/client';

interface SignalChartProps {
  analysis: SignalSpectrum;
  currentTime: number;
  fLow: number;
  fHigh: number;
}

export function SignalChart({ analysis, currentTime, fLow, fHigh }: SignalChartProps) {
  const { times, waveform, freqs, magnitudes, peak_freq_hz, peak_bpm, snr } = analysis;
  if (waveform.length < 2) return null;

  const wW = 360;
  const wH = 92;
  const padX = 8;
  const padY = 10;

  // Waveform polyline
  const minW = Math.min(...waveform);
  const maxW = Math.max(...waveform);
  const spanW = Math.max(1e-6, maxW - minW);
  const tMax = Math.max(0.1, times[times.length - 1] || 1);

  const wavePoints = waveform
    .map((v, i) => {
      const x = padX + (times[i] / tMax) * (wW - 2 * padX);
      const y = wH - padY - ((v - minW) / spanW) * (wH - 2 * padY);
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(' ');

  const playX = padX + Math.min(1, Math.max(0, currentTime / tMax)) * (wW - 2 * padX);

  // Spectrum polyline
  const maxF = Math.max(1, freqs[freqs.length - 1] || fHigh * 1.5);
  const maxMag = Math.max(1e-6, ...magnitudes);

  const specPoints = freqs
    .map((f, i) => {
      const x = padX + (f / maxF) * (wW - 2 * padX);
      const y = wH - padY - (magnitudes[i] / maxMag) * (wH - 2 * padY);
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(' ');

  const bandX0 = padX + Math.max(0, Math.min(1, fLow / maxF)) * (wW - 2 * padX);
  const bandX1 = padX + Math.max(0, Math.min(1, fHigh / maxF)) * (wW - 2 * padX);
  const peakX =
    peak_freq_hz !== null
      ? padX + Math.max(0, Math.min(1, peak_freq_hz / maxF)) * (wW - 2 * padX)
      : null;

  return (
    <div className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-surface-muted)]/50 p-3.5">
      <div className="mb-2.5 flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-1.5 text-xs font-semibold text-[var(--text-primary)]">
          <Activity className="h-3.5 w-3.5 text-[var(--accent-color)]" aria-hidden="true" />
          <span>Extracted Signal &amp; Frequency Spectrum</span>
        </div>

        <div className="flex flex-wrap items-center gap-2 text-xs">
          {peak_freq_hz !== null && (
            <span className="rounded-md bg-[var(--accent-soft)] px-2 py-0.5 font-mono font-semibold text-[var(--accent-color)]">
              Peak: {peak_freq_hz.toFixed(2)} Hz
              {peak_bpm !== null ? ` · ${Math.round(peak_bpm)} BPM` : ''}
            </span>
          )}
          {snr !== null && (
            <span className="rounded-md border border-[var(--border-strong)] bg-[var(--bg-surface)] px-2 py-0.5 font-mono text-[11px] text-[var(--text-secondary)]">
              SNR {snr.toFixed(1)}&times;
            </span>
          )}
        </div>
      </div>

      <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
        {/* Time-domain Waveform */}
        <div className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-2">
          <div className="mb-1 flex items-center justify-between text-[11px] text-[var(--text-muted)]">
            <span>Bandpass Waveform</span>
            <span className="font-mono">0–{tMax.toFixed(1)}s</span>
          </div>
          <svg viewBox={`0 0 ${wW} ${wH}`} className="h-20 w-full overflow-visible">
            <line
              x1={padX}
              y1={wH / 2}
              x2={wW - padX}
              y2={wH / 2}
              stroke="currentColor"
              strokeOpacity={0.12}
              strokeDasharray="3 3"
            />
            <polyline
              fill="none"
              stroke="var(--accent-color)"
              strokeWidth={1.75}
              strokeLinejoin="round"
              points={wavePoints}
            />
            <line
              x1={playX}
              y1={4}
              x2={playX}
              y2={wH - 4}
              stroke="#22c55e"
              strokeWidth={1.5}
            />
          </svg>
        </div>

        {/* Frequency Spectrum */}
        <div className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-2">
          <div className="mb-1 flex items-center justify-between text-[11px] text-[var(--text-muted)]">
            <span>FFT Spectrum (Band {fLow.toFixed(1)}–{fHigh.toFixed(1)} Hz)</span>
            <span className="font-mono">0–{maxF.toFixed(1)} Hz</span>
          </div>
          <svg viewBox={`0 0 ${wW} ${wH}`} className="h-20 w-full overflow-visible">
            <rect
              x={bandX0}
              y={4}
              width={Math.max(2, bandX1 - bandX0)}
              height={wH - 8}
              fill="var(--accent-color)"
              fillOpacity={0.12}
              rx={3}
            />
            {freqs.length > 1 && (
              <polyline
                fill="none"
                stroke="var(--accent-color)"
                strokeWidth={1.75}
                strokeLinejoin="round"
                points={specPoints}
              />
            )}
            {peakX !== null && (
              <line
                x1={peakX}
                y1={4}
                x2={peakX}
                y2={wH - 4}
                stroke="#f59e0b"
                strokeWidth={1.5}
                strokeDasharray="3 2"
              />
            )}
          </svg>
        </div>
      </div>
    </div>
  );
}
