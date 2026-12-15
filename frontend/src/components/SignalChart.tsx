import { useEffect, useMemo, useRef, useState } from 'react';
import { Activity, Download, RotateCcw, ZoomIn, ZoomOut } from 'lucide-react';
import type { ScaleCalibration, SignalSpectrum } from '../api/client';
import { scaleCalibration } from '../engine/evm';

interface SignalChartProps {
  analysis: SignalSpectrum;
  currentTime: number;
  fLow: number;
  fHigh: number;
  calibration?: ScaleCalibration | null;
  onExportCsv?: () => void;
  onExportJson?: () => void;
}

type ChartView = 'overview' | 'orbit' | 'spectrogram';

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
  calibration = null,
  onExportCsv,
  onExportJson,
}: SignalChartProps) {
  const {
    times,
    waveform,
    freqs,
    magnitudes,
    welch_freqs,
    welch_magnitudes,
    harmonics_hz,
    spectrum_method_used,
    peak_freq_hz,
    peak_bpm,
    snr,
    snr_db,
    orbit_dx,
    orbit_dy,
    spectrogram,
    probe_signals,
    rppg_method_used,
    skin_pixel_pct,
    audio_envelope,
    pcg_envelope,
    ringdown_fit,
  } = analysis;

  const [chartView, setChartView] = useState<ChartView>('overview');
  const [localSpecMode, setLocalSpecMode] = useState<'fft' | 'welch'>(
    spectrum_method_used === 'welch' ? 'welch' : 'fft',
  );
  const [freqZoom, setFreqZoom] = useState<number>(1);
  const [hoverWaveIdx, setHoverWaveIdx] = useState<number | null>(null);
  const [hoverSpecIdx, setHoverSpecIdx] = useState<number | null>(null);

  const specCanvasRef = useRef<HTMLCanvasElement>(null);
  const orbitCanvasRef = useRef<HTMLCanvasElement>(null);

  const hasWelch = Boolean(welch_freqs && welch_freqs.length > 0 && welch_magnitudes && welch_magnitudes.length > 0);
  const activeSpecMode = localSpecMode === 'welch' && hasWelch ? 'welch' : 'fft';
  const activeFreqs = activeSpecMode === 'welch' ? (welch_freqs ?? freqs) : freqs;
  const activeMags = activeSpecMode === 'welch' ? (welch_magnitudes ?? magnitudes) : magnitudes;

  const hasOrbit = Boolean(orbit_dx && orbit_dy && orbit_dx.length >= 4 && orbit_dy.length === orbit_dx.length);
  const hasSpectrogram = Boolean(spectrogram && spectrogram.freqs.length > 0);

  useEffect(() => {
    setLocalSpecMode(spectrum_method_used === 'welch' ? 'welch' : 'fft');
  }, [spectrum_method_used]);

  useEffect(() => {
    if (chartView === 'orbit' && !hasOrbit) setChartView('overview');
    if (chartView === 'spectrogram' && !hasSpectrogram) setChartView('overview');
  }, [chartView, hasOrbit, hasSpectrogram]);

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

  useEffect(() => {
    if (chartView !== 'orbit' || !hasOrbit || !orbitCanvasRef.current || !orbit_dx || !orbit_dy) return;
    const c = orbitCanvasRef.current;
    const w = 220;
    const h = 220;
    c.width = w;
    c.height = h;
    const ctx = c.getContext('2d');
    if (!ctx) return;

    ctx.fillStyle = '#0f172a';
    ctx.fillRect(0, 0, w, h);

    let maxAbs = 1e-4;
    for (let i = 0; i < orbit_dx.length; i++) {
      maxAbs = Math.max(maxAbs, Math.abs(orbit_dx[i]), Math.abs(orbit_dy[i]));
    }
    const pad = 22;
    const scale = (w * 0.5 - pad) / maxAbs;
    const cx = w * 0.5;
    const cy = h * 0.5;

    ctx.strokeStyle = 'rgba(148, 163, 184, 0.2)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(pad, cy);
    ctx.lineTo(w - pad, cy);
    ctx.moveTo(cx, pad);
    ctx.lineTo(cx, h - pad);
    ctx.stroke();

    ctx.beginPath();
    ctx.arc(cx, cy, maxAbs * scale, 0, Math.PI * 2);
    ctx.stroke();

    const n = orbit_dx.length;
    for (let i = 1; i < n; i++) {
      const hue = 195 - (i / Math.max(1, n - 1)) * 155;
      ctx.strokeStyle = `hsl(${hue}, 90%, 60%)`;
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      ctx.moveTo(cx + orbit_dx[i - 1] * scale, cy + orbit_dy[i - 1] * scale);
      ctx.lineTo(cx + orbit_dx[i] * scale, cy + orbit_dy[i] * scale);
      ctx.stroke();
    }

    const playIdx = Math.min(n - 1, Math.max(0, Math.round((currentTime / tMax) * (n - 1))));
    const px = cx + orbit_dx[playIdx] * scale;
    const py = cy + orbit_dy[playIdx] * scale;
    ctx.fillStyle = '#22c55e';
    ctx.strokeStyle = '#ffffff';
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.arc(px, py, 4, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
  }, [chartView, currentTime, hasOrbit, orbit_dx, orbit_dy, tMax]);

  const maxFBase = Math.max(1, activeFreqs[activeFreqs.length - 1] || fHigh * 1.5);
  const viewMaxF = Math.max(0.5, maxFBase / freqZoom);

  const visibleSpec = useMemo(() => {
    const pairs: Array<{ f: number; m: number; origIdx: number }> = [];
    for (let i = 0; i < activeFreqs.length; i++) {
      if (activeFreqs[i] <= viewMaxF * 1.02) {
        pairs.push({ f: activeFreqs[i], m: activeMags[i] ?? 0, origIdx: i });
      }
    }
    return pairs;
  }, [activeFreqs, activeMags, viewMaxF]);

  const orbitExtentPx = useMemo(() => {
    if (!hasOrbit || !orbit_dx || !orbit_dy) return 0;
    let m = 0;
    for (let i = 0; i < orbit_dx.length; i++) m = Math.max(m, Math.hypot(orbit_dx[i], orbit_dy[i]));
    return m;
  }, [hasOrbit, orbit_dx, orbit_dy]);
  const calOrbit = scaleCalibration(orbitExtentPx, calibration);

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

  const maxMag = Math.max(1e-6, ...visibleSpec.map((p) => p.m));
  const specPoints = visibleSpec
    .map((p) => {
      const x = padX + Math.min(1, p.f / viewMaxF) * (wW - 2 * padX);
      const y = wH - padY - (p.m / maxMag) * (wH - 2 * padY);
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(' ');

  const bandX0 = padX + Math.max(0, Math.min(1, fLow / viewMaxF)) * (wW - 2 * padX);
  const bandX1 = padX + Math.max(0, Math.min(1, fHigh / viewMaxF)) * (wW - 2 * padX);
  const peakX =
    peak_freq_hz !== null && peak_freq_hz <= viewMaxF
      ? padX + Math.max(0, Math.min(1, peak_freq_hz / viewMaxF)) * (wW - 2 * padX)
      : null;

  const probes = probe_signals ?? [];
  const maxRingdownFit = ringdown_fit && ringdown_fit.length >= 2 ? Math.max(0, ...ringdown_fit) : 0;
  const specMaxF = spectrogram ? spectrogram.freqs[spectrogram.freqs.length - 1] || maxFBase : maxFBase;

  return (
    <div className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-surface-muted)]/50 p-3.5">
      <div className="mb-2.5 flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap items-center gap-2 text-xs font-semibold text-[var(--text-primary)]">
          <span className="inline-flex items-center gap-1.5">
            <Activity className="h-3.5 w-3.5 text-[var(--accent-color)]" aria-hidden="true" />
            <span>Signal Telemetry</span>
          </span>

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
              Wave + Spectrum
            </button>
            {hasOrbit && (
              <button
                type="button"
                onClick={() => setChartView('orbit')}
                className={`cursor-pointer rounded-md px-2 py-0.5 font-semibold transition ${
                  chartView === 'orbit'
                    ? 'bg-[var(--accent-color)] text-[var(--accent-text)]'
                    : 'text-[var(--text-secondary)]'
                }`}
              >
                X/Y Orbit
              </button>
            )}
            {hasSpectrogram && (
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
            )}
          </div>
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
              SNR {snr.toFixed(1)}&times;{snr_db != null ? ` (${snr_db.toFixed(1)} dB)` : ''}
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

      {chartView === 'overview' && (
        <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
          {/* Time-domain Waveform */}
          <div className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-2">
            <div className="mb-1 flex items-center justify-between text-[11px] text-[var(--text-muted)]">
              <span>{probes.length > 0 ? `Bandpass & ${probes.length} Sensor(s)` : 'Bandpass Waveform'}</span>
              <span className="font-mono">
                {hoverWaveIdx !== null
                  ? `t=${times[hoverWaveIdx]?.toFixed(2)}s · y=${waveform[hoverWaveIdx]?.toFixed(4)}`
                  : `0–${tMax.toFixed(1)}s`}
              </span>
            </div>
            <svg
              viewBox={`0 0 ${wW} ${wH}`}
              className="h-24 w-full overflow-visible"
              onMouseLeave={() => setHoverWaveIdx(null)}
              onMouseMove={(e) => {
                const rect = e.currentTarget.getBoundingClientRect();
                const frac = Math.min(1, Math.max(0, (e.clientX - rect.left) / Math.max(1, rect.width)));
                setHoverWaveIdx(Math.min(waveform.length - 1, Math.round(frac * (waveform.length - 1))));
              }}
            >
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
              {audio_envelope && audio_envelope.length >= 2 && (
                <polyline
                  fill="none"
                  stroke="#fbbf24"
                  strokeOpacity={0.65}
                  strokeWidth={1.25}
                  strokeDasharray="3 2"
                  points={audio_envelope
                    .map((v, i) => {
                      const x = padX + (i / Math.max(1, audio_envelope.length - 1)) * (wW - 2 * padX);
                      const y = wH - padY - Math.min(1, Math.max(0, v)) * (wH - 2 * padY);
                      return `${x.toFixed(1)},${y.toFixed(1)}`;
                    })
                    .join(' ')}
                />
              )}
              {pcg_envelope && pcg_envelope.length >= 2 && (
                <polyline
                  fill="none"
                  stroke="#f472b6"
                  strokeOpacity={0.7}
                  strokeWidth={1.25}
                  strokeDasharray="2 2"
                  points={pcg_envelope
                    .map((v, i) => {
                      const x = padX + (i / Math.max(1, pcg_envelope.length - 1)) * (wW - 2 * padX);
                      const y = wH - padY - Math.min(1, Math.max(0, v)) * (wH - 2 * padY);
                      return `${x.toFixed(1)},${y.toFixed(1)}`;
                    })
                    .join(' ')}
                />
              )}
              {ringdown_fit && ringdown_fit.length >= 2 && maxRingdownFit > 1e-6 && (
                <polyline
                  fill="none"
                  stroke="#34d399"
                  strokeWidth={1.4}
                  strokeDasharray="4 2"
                  points={ringdown_fit
                    .map((v, i) => {
                      const x = padX + ((times[i] ?? 0) / tMax) * (wW - 2 * padX);
                      const y = wH - padY - Math.min(1, v / maxRingdownFit) * (wH - 2 * padY);
                      return `${x.toFixed(1)},${y.toFixed(1)}`;
                    })
                    .join(' ')}
                />
              )}
              <line x1={playX} y1={4} x2={playX} y2={wH - 4} stroke="#22c55e" strokeWidth={1.5} />
              {hoverWaveIdx !== null && (
                <circle
                  cx={padX + ((times[hoverWaveIdx] ?? 0) / tMax) * (wW - 2 * padX)}
                  cy={wH - padY - (((waveform[hoverWaveIdx] ?? 0) - minW) / spanW) * (wH - 2 * padY)}
                  r={3.5}
                  fill="#38bdf8"
                />
              )}
            </svg>
          </div>

          {/* Interactive Frequency Spectrum + Client FFT/Welch Toggle + Zoom + Harmonics */}
          <div className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-2">
            <div className="mb-1 flex flex-wrap items-center justify-between gap-1 text-[11px] text-[var(--text-muted)]">
              <div className="flex items-center gap-1.5">
                {hasWelch ? (
                  <div className="inline-flex rounded bg-[var(--bg-surface-muted)] p-0.5 text-[10px]">
                    <button
                      type="button"
                      onClick={() => setLocalSpecMode('fft')}
                      className={`cursor-pointer rounded px-1.5 py-0.5 font-semibold ${
                        activeSpecMode === 'fft'
                          ? 'bg-[var(--accent-color)] text-[var(--accent-text)]'
                          : 'text-[var(--text-secondary)]'
                      }`}
                    >
                      FFT
                    </button>
                    <button
                      type="button"
                      onClick={() => setLocalSpecMode('welch')}
                      className={`cursor-pointer rounded px-1.5 py-0.5 font-semibold ${
                        activeSpecMode === 'welch'
                          ? 'bg-[var(--accent-color)] text-[var(--accent-text)]'
                          : 'text-[var(--text-secondary)]'
                      }`}
                    >
                      Welch
                    </button>
                  </div>
                ) : (
                  <span>FFT Spectrum</span>
                )}
                <div className="inline-flex items-center gap-0.5">
                  <button
                    type="button"
                    aria-label="Zoom in frequency axis"
                    onClick={() => setFreqZoom((z) => Math.min(8, z * 1.5))}
                    className="cursor-pointer rounded p-0.5 hover:bg-[var(--bg-surface-muted)]"
                  >
                    <ZoomIn className="h-3 w-3" />
                  </button>
                  <button
                    type="button"
                    aria-label="Zoom out frequency axis"
                    onClick={() => setFreqZoom((z) => Math.max(1, z / 1.5))}
                    className="cursor-pointer rounded p-0.5 hover:bg-[var(--bg-surface-muted)]"
                  >
                    <ZoomOut className="h-3 w-3" />
                  </button>
                  {freqZoom > 1.01 && (
                    <button
                      type="button"
                      aria-label="Reset frequency zoom"
                      onClick={() => setFreqZoom(1)}
                      className="cursor-pointer rounded p-0.5 hover:bg-[var(--bg-surface-muted)]"
                    >
                      <RotateCcw className="h-3 w-3" />
                    </button>
                  )}
                </div>
              </div>
              <span className="font-mono">
                {hoverSpecIdx !== null && visibleSpec[hoverSpecIdx]
                  ? `${visibleSpec[hoverSpecIdx].f.toFixed(2)}Hz (${Math.round(visibleSpec[hoverSpecIdx].f * 60)}BPM)`
                  : `0–${viewMaxF.toFixed(1)} Hz`}
              </span>
            </div>
            <svg
              viewBox={`0 0 ${wW} ${wH}`}
              className="h-24 w-full overflow-visible"
              onMouseLeave={() => setHoverSpecIdx(null)}
              onMouseMove={(e) => {
                if (visibleSpec.length === 0) return;
                const rect = e.currentTarget.getBoundingClientRect();
                const frac = Math.min(1, Math.max(0, (e.clientX - rect.left) / Math.max(1, rect.width)));
                const targetF = frac * viewMaxF;
                let bestI = 0;
                let bestDiff = Infinity;
                for (let i = 0; i < visibleSpec.length; i++) {
                  const d = Math.abs(visibleSpec[i].f - targetF);
                  if (d < bestDiff) {
                    bestDiff = d;
                    bestI = i;
                  }
                }
                setHoverSpecIdx(bestI);
              }}
            >
              <rect
                x={bandX0}
                y={4}
                width={Math.max(2, bandX1 - bandX0)}
                height={wH - 8}
                fill="var(--accent-color)"
                fillOpacity={0.12}
                rx={3}
              />
              {visibleSpec.length > 1 && (
                <polyline
                  fill="none"
                  stroke="var(--accent-color)"
                  strokeWidth={1.75}
                  strokeLinejoin="round"
                  points={specPoints}
                />
              )}
              {(harmonics_hz ?? []).map((hf, idx) => {
                if (hf > viewMaxF) return null;
                const hx = padX + (hf / viewMaxF) * (wW - 2 * padX);
                return (
                  <g key={`${hf}-${idx}`}>
                    <line
                      x1={hx}
                      y1={10}
                      x2={hx}
                      y2={wH - 4}
                      stroke={idx === 0 ? '#f59e0b' : '#ec4899'}
                      strokeWidth={1.1}
                      strokeDasharray="2 2"
                    />
                    <text
                      x={hx}
                      y={9}
                      textAnchor="middle"
                      fontSize="8"
                      fill={idx === 0 ? '#f59e0b' : '#ec4899'}
                    >
                      f{idx + 1}
                    </text>
                  </g>
                );
              })}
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
              {hoverSpecIdx !== null && visibleSpec[hoverSpecIdx] && (
                <circle
                  cx={padX + Math.min(1, visibleSpec[hoverSpecIdx].f / viewMaxF) * (wW - 2 * padX)}
                  cy={wH - padY - (visibleSpec[hoverSpecIdx].m / maxMag) * (wH - 2 * padY)}
                  r={3.5}
                  fill="#38bdf8"
                />
              )}
            </svg>
          </div>
        </div>
      )}

      {chartView === 'orbit' && hasOrbit && (
        <div className="flex flex-col items-center gap-3 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-3 sm:flex-row">
          <canvas
            ref={orbitCanvasRef}
            className="h-44 w-44 shrink-0 rounded-lg border border-[var(--border-strong)]"
            aria-label="2D X/Y displacement orbit trajectory"
          />
          <div className="flex flex-col gap-1.5 text-xs text-[var(--text-secondary)]">
            <span className="font-semibold text-[var(--text-primary)]">
              2D Displacement Trajectory (Lissajous Orbit)
            </span>
            <span>
              Peak excursion radius:{' '}
              <strong className="font-mono text-[var(--text-primary)]">
                {calOrbit.value.toFixed(calOrbit.value >= 10 ? 1 : 3)} {calOrbit.unit}
              </strong>{' '}
              ({orbitExtentPx.toFixed(2)} px)
            </span>
            <p className="text-[11px] text-[var(--text-muted)]">
              Color sweeps cyan (start) to amber (end). Circular orbits indicate rotor imbalance or
              whirl; linear segments confirm single-axis vibration.
            </p>
          </div>
        </div>
      )}

      {chartView === 'spectrogram' && (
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
            <div
              aria-hidden="true"
              style={{
                bottom: `${Math.max(0, Math.min(100, (fLow / specMaxF) * 100))}%`,
                top: `${Math.max(0, Math.min(100, (1 - fHigh / specMaxF) * 100))}%`,
              }}
              className="pointer-events-none absolute inset-x-0 border-y border-dashed border-sky-300/60"
            />
            <div
              aria-hidden="true"
              style={{ left: `${(playFrac * 100).toFixed(2)}%` }}
              className="pointer-events-none absolute inset-y-0 w-0.5 bg-green-400"
            />
          </div>
        </div>
      )}

      {probes.length > 0 && (
        <div className="mt-3 overflow-x-auto rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface)]">
          <table className="w-full text-left text-[11px]">
            <thead>
              <tr className="border-b border-[var(--border-subtle)] bg-[var(--bg-surface-muted)]/60 text-[var(--text-muted)]">
                <th className="px-2.5 py-1.5 font-semibold">Sensor</th>
                <th className="px-2.5 py-1.5 font-semibold">Peak Hz</th>
                <th className="px-2.5 py-1.5 font-semibold">Amplitude</th>
                <th className="px-2.5 py-1.5 font-semibold">Phase / X-Corr Lag</th>
                <th className="px-2.5 py-1.5 font-semibold">Coherence</th>
              </tr>
            </thead>
            <tbody>
              {probes.map((p, idx) => {
                const calAmp = scaleCalibration(p.peak_amp_px, calibration);
                return (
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
                      {calibration
                        ? `${calAmp.value.toFixed(calAmp.value >= 10 ? 1 : 2)} ${calAmp.unit} (${p.peak_amp_px.toFixed(2)} px)`
                        : p.peak_amp_um !== null && p.peak_amp_um !== undefined
                          ? `${p.peak_amp_um.toFixed(1)} µm (${p.peak_amp_px.toFixed(2)} px)`
                          : `${p.peak_amp_px.toFixed(3)}`}
                    </td>
                    <td className="px-2.5 py-1.5 font-mono text-[var(--text-secondary)]">
                      {idx === 0
                        ? 'Ref (0°)'
                        : p.phase_deg !== null && p.phase_deg !== undefined
                          ? `${p.phase_deg > 0 ? '+' : ''}${p.phase_deg.toFixed(0)}° · ${p.xcorr_lag_ms ?? p.delay_ms ?? 0} ms`
                          : '—'}
                    </td>
                    <td className="px-2.5 py-1.5 font-mono text-[var(--text-secondary)]">
                      {p.coherence !== null && p.coherence !== undefined
                        ? `${Math.round(p.coherence * 100)}%`
                        : '—'}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}
