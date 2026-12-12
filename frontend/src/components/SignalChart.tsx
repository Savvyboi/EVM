import { useEffect, useRef, useState } from 'react';
import { Activity, Download } from 'lucide-react';
import type { SignalSpectrum } from '../api/client';

interface SignalChartProps {
  analysis: SignalSpectrum;
  currentTime: number;
  fLow: number;
  fHigh: number;
  onExportCsv?: () => void;
  onExportJson?: () => void;
}

type ChartView = 'overview' | 'spectrogram';

function infernoRgb(v: number): [number, number, number] {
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

export function SignalChart({
  analysis,
  currentTime,
  fLow,
  fHigh,
  onExportCsv,
  onExportJson,
}: SignalChartProps) {
  const {
    times,
    waveform,
    freqs,
    magnitudes,
    peak_freq_hz,
    peak_bpm,
    snr,
    spectrogram,
    probe_signals,
    rppg_method_used,
    skin_pixel_pct,
  } = analysis;

  const [chartView, setChartView] = useState<ChartView>('overview');
  const specCanvasRef = useRef<HTMLCanvasElement>(null);
  const tMax = Math.max(0.1, times[times.length - 1] || 1);

  useEffect(() => {
    if (chartView !== 'spectrogram' || !spectrogram || !specCanvasRef.current) return;
    const { freqs: sFreqs, power } = spectrogram;
    const nF = sFreqs.length;
    const nT = spectrogram.times.length;
    if (nF === 0 || nT === 0) return;

    const c = specCanvasRef.current;
    c.width = nT;
    c.height = nF;
    const ctx = c.getContext('2d');
    if (!ctx) return;

    const img = ctx.createImageData(nT, nF);
    for (let fIdx = 0; fIdx < nF; fIdx++) {
      // Flip Y so lowest frequency is at bottom
      const rowY = nF - 1 - fIdx;
      const rowPow = power[fIdx];
      for (let tIdx = 0; tIdx < nT; tIdx++) {
        const val = rowPow[tIdx] ?? 0;
        const [r, g, b] = infernoRgb(Math.pow(val, 0.7));
        const o = (rowY * nT + tIdx) * 4;
        img.data[o] = r;
        img.data[o + 1] = g;
        img.data[o + 2] = b;
        img.data[o + 3] = 255;
      }
    }
    ctx.putImageData(img, 0, 0);
  }, [chartView, spectrogram]);

  if (waveform.length < 2) return null;

  const wW = 360;
  const wH = 92;
  const padX = 8;
  const padY = 10;

  const minW = Math.min(...waveform);
  const maxW = Math.max(...waveform);
  const spanW = Math.max(1e-6, maxW - minW);

  const wavePoints = waveform
    .map((v, i) => {
      const x = padX + (times[i] / tMax) * (wW - 2 * padX);
      const y = wH - padY - ((v - minW) / spanW) * (wH - 2 * padY);
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(' ');

  const playFrac = Math.min(1, Math.max(0, currentTime / tMax));
  const playX = padX + playFrac * (wW - 2 * padX);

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

  const probes = probe_signals ?? [];
  const hasSpectrogram = Boolean(spectrogram && spectrogram.freqs.length > 0);
  const specMaxF = spectrogram ? spectrogram.freqs[spectrogram.freqs.length - 1] || maxF : maxF;

  return (
    <div className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-surface-muted)]/50 p-3.5">
      <div className="mb-2.5 flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap items-center gap-2 text-xs font-semibold text-[var(--text-primary)]">
          <span className="inline-flex items-center gap-1.5">
            <Activity className="h-3.5 w-3.5 text-[var(--accent-color)]" aria-hidden="true" />
            <span>Extracted Signal &amp; Spectrum</span>
          </span>

          {hasSpectrogram && (
            <div className="inline-flex rounded-lg bg-[var(--bg-surface)] p-0.5 text-[11px]">
              <button
                type="button"
                onClick={() => setChartView('overview')}
                className={`cursor-pointer rounded-md px-2 py-0.5 font-semibold transition ${
                  chartView === 'overview'
                    ? 'bg-[var(--accent-color)] text-[var(--accent-text)]'
                    : 'text-[var(--text-secondary)]'
                }`}
              >
                Wave + FFT
              </button>
              <button
                type="button"
                onClick={() => setChartView('spectrogram')}
                className={`cursor-pointer rounded-md px-2 py-0.5 font-semibold transition ${
                  chartView === 'spectrogram'
                    ? 'bg-[var(--accent-color)] text-[var(--accent-text)]'
                    : 'text-[var(--text-secondary)]'
                }`}
              >
                STFT
              </button>
            </div>
          )}
        </div>

        <div className="flex flex-wrap items-center gap-1.5 text-xs">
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
          {rppg_method_used && (
            <span className="rounded-md border border-[var(--border-strong)] bg-[var(--bg-surface)] px-2 py-0.5 font-mono text-[11px] text-[var(--text-secondary)]">
              {rppg_method_used.toUpperCase()}
              {skin_pixel_pct !== null && skin_pixel_pct !== undefined
                ? ` · ${Math.round(skin_pixel_pct)}% skin`
                : ''}
            </span>
          )}
          {onExportCsv && (
            <button
              type="button"
              onClick={onExportCsv}
              className="inline-flex cursor-pointer items-center gap-1 rounded-md border border-[var(--border-strong)] bg-[var(--bg-surface)] px-2 py-0.5 text-[11px] font-semibold text-[var(--text-primary)] hover:border-[var(--accent-color)]"
            >
              <Download className="h-3 w-3" aria-hidden="true" />
              CSV
            </button>
          )}
          {onExportJson && (
            <button
              type="button"
              onClick={onExportJson}
              className="inline-flex cursor-pointer items-center gap-1 rounded-md border border-[var(--border-strong)] bg-[var(--bg-surface)] px-2 py-0.5 text-[11px] font-semibold text-[var(--text-primary)] hover:border-[var(--accent-color)]"
            >
              JSON
            </button>
          )}
        </div>
      </div>

      {chartView === 'overview' ? (
        <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
          {/* Time-domain Waveform (+ Virtual Sensor Overlays) */}
          <div className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-2">
            <div className="mb-1 flex items-center justify-between text-[11px] text-[var(--text-muted)]">
              <span>{probes.length > 0 ? `Bandpass & ${probes.length} Sensor(s)` : 'Bandpass Waveform'}</span>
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
                stroke={probes.length > 0 ? 'rgba(148, 163, 184, 0.55)' : 'var(--accent-color)'}
                strokeWidth={probes.length > 0 ? 1.25 : 1.75}
                strokeLinejoin="round"
                points={wavePoints}
              />
              {probes.map((probe) => {
                if (probe.waveform.length < 2) return null;
                const pMin = Math.min(...probe.waveform);
                const pMax = Math.max(...probe.waveform);
                const pSpan = Math.max(1e-6, pMax - pMin);
                const pts = probe.waveform
                  .map((v, i) => {
                    const x = padX + ((times[i] ?? 0) / tMax) * (wW - 2 * padX);
                    const y = wH - padY - ((v - pMin) / pSpan) * (wH - 2 * padY);
                    return `${x.toFixed(1)},${y.toFixed(1)}`;
                  })
                  .join(' ');
                return (
                  <polyline
                    key={probe.id}
                    fill="none"
                    stroke={probe.color}
                    strokeWidth={1.6}
                    strokeLinejoin="round"
                    points={pts}
                  />
                );
              })}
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
      ) : (
        /* Time-Frequency STFT Spectrogram */
        <div className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-2.5">
          <div className="mb-1.5 flex items-center justify-between text-[11px] text-[var(--text-muted)]">
            <span>STFT Time-Frequency Spectrogram (0–{specMaxF.toFixed(1)} Hz)</span>
            <span className="font-mono">0–{tMax.toFixed(1)}s</span>
          </div>
          <div className="relative h-28 w-full overflow-hidden rounded-md bg-slate-950">
            <canvas
              ref={specCanvasRef}
              style={{ imageRendering: 'auto' }}
              className="block h-full w-full"
            />
            {/* Band overlay */}
            <div
              aria-hidden="true"
              style={{
                bottom: `${Math.max(0, Math.min(100, (fLow / specMaxF) * 100))}%`,
                top: `${Math.max(0, Math.min(100, (1 - fHigh / specMaxF) * 100))}%`,
              }}
              className="pointer-events-none absolute inset-x-0 border-y border-dashed border-sky-300/60"
            />
            {/* Live playhead */}
            <div
              aria-hidden="true"
              style={{ left: `${(playFrac * 100).toFixed(2)}%` }}
              className="pointer-events-none absolute inset-y-0 w-0.5 bg-green-400"
            />
          </div>
        </div>
      )}

      {/* Multi-Point Virtual Sensor Readout Table */}
      {probes.length > 0 && (
        <div className="mt-3 overflow-x-auto rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface)]">
          <table className="w-full text-left text-[11px]">
            <thead>
              <tr className="border-b border-[var(--border-subtle)] bg-[var(--bg-surface-muted)]/60 text-[var(--text-muted)]">
                <th className="px-2.5 py-1.5 font-semibold">Sensor</th>
                <th className="px-2.5 py-1.5 font-semibold">Peak Hz</th>
                <th className="px-2.5 py-1.5 font-semibold">Amplitude</th>
                <th className="px-2.5 py-1.5 font-semibold">Phase vs P1</th>
                <th className="px-2.5 py-1.5 font-semibold">Coherence</th>
              </tr>
            </thead>
            <tbody>
              {probes.map((p, idx) => (
                <tr key={p.id} className="border-b border-[var(--border-subtle)] last:border-b-0">
                  <td className="px-2.5 py-1.5 font-mono font-semibold text-[var(--text-primary)]">
                    <span className="inline-flex items-center gap-1.5">
                      <span
                        className="inline-block h-2.5 w-2.5 rounded-full"
                        style={{ backgroundColor: p.color }}
                      />
                      {p.label}
                    </span>
                  </td>
                  <td className="px-2.5 py-1.5 font-mono text-[var(--text-primary)]">
                    {p.peak_freq_hz !== null && p.peak_freq_hz !== undefined
                      ? `${p.peak_freq_hz.toFixed(2)} Hz`
                      : '—'}
                  </td>
                  <td className="px-2.5 py-1.5 font-mono text-[var(--text-primary)]">
                    {p.peak_amp_um !== null && p.peak_amp_um !== undefined
                      ? `${p.peak_amp_um.toFixed(1)} µm (${p.peak_amp_px.toFixed(2)} px)`
                      : `${p.peak_amp_px.toFixed(3)}`}
                  </td>
                  <td className="px-2.5 py-1.5 font-mono text-[var(--text-secondary)]">
                    {idx === 0
                      ? 'Ref (0°)'
                      : p.phase_deg !== null && p.phase_deg !== undefined
                        ? `${p.phase_deg > 0 ? '+' : ''}${p.phase_deg.toFixed(0)}° (${p.delay_ms ?? 0} ms)`
                        : '—'}
                  </td>
                  <td className="px-2.5 py-1.5 font-mono text-[var(--text-secondary)]">
                    {p.coherence !== null && p.coherence !== undefined
                      ? `${Math.round(p.coherence * 100)}%`
                      : '—'}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}
