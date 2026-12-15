import type { EVMParams, JobMetrics, ScaleCalibration, SignalSpectrum } from '../api/client';
import { scaleCalibration } from './evm';

export function buildSignalCsv(
  analysis: SignalSpectrum,
  metrics: JobMetrics | null,
  calibration: ScaleCalibration | null = null,
): string {
  const lines: string[] = [];
  const probes = analysis.probe_signals ?? [];
  const hasOrbit = Boolean(analysis.orbit_dx && analysis.orbit_dy);
  const unit = calibration?.unit ?? 'mm';
  const probeHeaders = probes.map((p) => `${p.label}_waveform`);
  const orbitHeaders = hasOrbit
    ? ['orbit_dx_px', 'orbit_dy_px', ...(calibration ? [`orbit_dx_${unit}`, `orbit_dy_${unit}`] : [])]
    : [];
  lines.push(['time_s', 'main_waveform', ...orbitHeaders, ...probeHeaders].join(','));

  for (let t = 0; t < analysis.times.length; t++) {
    const orbitVals: string[] = [];
    if (hasOrbit) {
      const dx = analysis.orbit_dx?.[t] ?? 0;
      const dy = analysis.orbit_dy?.[t] ?? 0;
      orbitVals.push(String(dx), String(dy));
      if (calibration) {
        orbitVals.push(
          scaleCalibration(dx, calibration).value.toFixed(4),
          scaleCalibration(dy, calibration).value.toFixed(4),
        );
      }
    }
    const row = [
      String(analysis.times[t]),
      String(analysis.waveform[t] ?? 0),
      ...orbitVals,
      ...probes.map((p) => String(p.waveform[t] ?? 0)),
    ];
    lines.push(row.join(','));
  }

  if (probes.length > 0) {
    lines.push('');
    lines.push('# virtual_sensor_summary');
    lines.push('label,x,y,peak_freq_hz,peak_amp_px,peak_amp_um,phase_deg,delay_ms,coherence,xcorr_lag_ms,xcorr_peak');
    for (const p of probes) {
      lines.push(
        [
          p.label,
          p.x,
          p.y,
          p.peak_freq_hz ?? '',
          p.peak_amp_px,
          p.peak_amp_um ?? '',
          p.phase_deg ?? '',
          p.delay_ms ?? '',
          p.coherence ?? '',
          p.xcorr_lag_ms ?? '',
          p.xcorr_peak ?? '',
        ].join(','),
      );
    }
  }

  if (analysis.freqs.length > 0) {
    lines.push('');
    lines.push('# fft_spectrum');
    lines.push('freq_hz,magnitude');
    for (let k = 0; k < analysis.freqs.length; k++) {
      lines.push(`${analysis.freqs[k]},${analysis.magnitudes[k] ?? 0}`);
    }
  }

  if (analysis.welch_freqs && analysis.welch_freqs.length > 0) {
    lines.push('');
    lines.push('# welch_psd_spectrum');
    lines.push('freq_hz,psd_magnitude');
    for (let k = 0; k < analysis.welch_freqs.length; k++) {
      lines.push(`${analysis.welch_freqs[k]},${analysis.welch_magnitudes?.[k] ?? 0}`);
    }
  }

  if (metrics) {
    lines.push('');
    lines.push('# metadata');
    lines.push(`effective_fps,${metrics.effective_fps ?? ''}`);
    lines.push(`quality_score,${metrics.quality_score ?? ''}`);
    lines.push(`peak_freq_hz,${analysis.peak_freq_hz ?? ''}`);
    lines.push(`peak_bpm,${analysis.peak_bpm ?? ''}`);
    lines.push(`breathing_rpm,${analysis.breathing_rpm ?? ''}`);
    lines.push(`hrv_rmssd_ms,${analysis.hrv_rmssd_ms ?? ''}`);
    lines.push(`snr,${analysis.snr ?? ''}`);
    lines.push(`snr_db,${analysis.snr_db ?? ''}`);
    lines.push(`harmonics_hz,"${(analysis.harmonics_hz ?? []).join(' ')}"`);
  }

  return lines.join('\n');
}

export function buildSignalJson(
  videoName: string,
  params: EVMParams,
  metrics: JobMetrics,
): string {
  return JSON.stringify(
    {
      exported_at: new Date().toISOString(),
      video_name: videoName,
      params,
      metrics,
    },
    null,
    2,
  );
}

export function triggerTextDownload(
  content: string,
  filename: string,
  mimeType: string,
): void {
  const blob = new Blob([content], { type: mimeType });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  window.setTimeout(() => URL.revokeObjectURL(url), 4000);
}
