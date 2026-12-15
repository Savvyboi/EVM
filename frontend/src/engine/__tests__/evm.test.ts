import { describe, expect, it } from 'vitest';
import type { EVMParams } from '../../api/client';
import { buildSignalCsv, buildSignalJson } from '../dataExport';
import {
  autoDetectDominantBand,
  buildLaplacianPyramid,
  buildStabilizationCacheKey,
  butterworthBandpassVolume,
  collapseLaplacianPyramid,
  computeSTFT,
  computeWelchPSD,
  directionalRieszWeight,
  extractPOS,
  idealBandpassVolume,
  resampleVFR,
  rgbaToYiqFloat3,
  runBrowserEvmPipeline,
  scaleCalibration,
  yiqFloat3ToRgba,
} from '../evm';
import {
  computeAliasedFrequency,
  computePcgOpticalFusion,
  computeRingDownDamping,
  detectMicPeakFrequency,
  extractAudioEnvelopesForVideo,
} from '../acousticEngine';
import { encodeWavBlob, prepareAudioSamples } from '../visualAudio';
import {
  clearSessions,
  deleteSession,
  listSessions,
  saveSession,
} from '../../storage/sessionDb';
import {
  computeMotionMseRgba,
  computeObjectTransforms,
  computeRigidTransforms,
  warpRgbaFrames,
} from '../stabilizer';
import { generateSyntheticRgbaFrames } from '../synthetic';

function bandAmplitudeAtFreq(series: number[], fps: number, targetHz: number): number {
  const n = series.length;
  const mean = series.reduce((a, b) => a + b, 0) / n;
  let re = 0;
  let im = 0;
  for (let t = 0; t < n; t++) {
    const angle = (-2 * Math.PI * targetHz * t) / fps;
    const v = series[t] - mean;
    re += v * Math.cos(angle);
    im += v * Math.sin(angle);
  }
  return Math.hypot(re, im);
}

function makeBaseParams(overrides: Partial<EVMParams> = {}): EVMParams {
  return {
    mode: 'motion',
    alpha: 20,
    f_low: 1.4,
    f_high: 2.6,
    pyramid_levels: 4,
    lambda_c: 16,
    chrom_attenuation: 0.1,
    filter_type: 'butterworth',
    motion_algorithm: 'riesz',
    stabilize: true,
    tracking_mode: 'global',
    non_rigid_refinement: true,
    band_split_stabilization: true,
    compensate_exposure: true,
    output_stabilized: true,
    reference_frame: 0,
    roi: null,
    full_resolution: false,
    ...overrides,
  };
}

describe('Browser EVM Engine', () => {
  it.each([
    [320, 240],
    [161, 121],
  ])('reconstructs Laplacian pyramid accurately for %ix%i', (w, h) => {
    const nPix = w * h;
    const frame = new Float32Array(nPix * 3);
    for (let i = 0; i < frame.length; i++) {
      frame[i] = ((i * 37) % 251) / 255;
    }
    const pyr = buildLaplacianPyramid(frame, w, h, 4);
    const rec = collapseLaplacianPyramid(pyr);
    let maxErr = 0;
    for (let i = 0; i < frame.length; i++) {
      const err = Math.abs(frame[i] - rec[i]);
      if (err > maxErr) maxErr = err;
    }
    expect(maxErr).toBeLessThan(1e-4);
  });

  it('roundtrips RGBA <-> YIQ cleanly', () => {
    const rgba = new Uint8ClampedArray(64 * 64 * 4);
    for (let i = 0; i < 64 * 64; i++) {
      rgba[i * 4] = (i * 13) % 256;
      rgba[i * 4 + 1] = (i * 29) % 256;
      rgba[i * 4 + 2] = (i * 53) % 256;
      rgba[i * 4 + 3] = 255;
    }
    const rec = yiqFloat3ToRgba(rgbaToYiqFloat3(rgba));
    let maxDiff = 0;
    for (let i = 0; i < rgba.length; i++) {
      const d = Math.abs(rgba[i] - rec[i]);
      if (d > maxDiff) maxDiff = d;
    }
    expect(maxDiff).toBeLessThanOrEqual(1);
  });

  it('isolates target 1.5 Hz band with Ideal FFT and Butterworth filtfilt', () => {
    const fps = 24;
    const n = 96;
    const target = new Array<number>(n);
    const vol = Array.from({ length: n }, (_, t) => {
      const time = t / fps;
      const s15 = Math.sin(2 * Math.PI * 1.5 * time);
      const s02 = Math.sin(2 * Math.PI * 0.2 * time);
      const s60 = Math.sin(2 * Math.PI * 6.0 * time);
      target[t] = s15;
      return Float32Array.from([s15 + s02 + s60]);
    });

    for (const fn of [idealBandpassVolume, butterworthBandpassVolume]) {
      const out = fn(vol, fps, 1.0, 2.1);
      let dot = 0;
      let nA = 0;
      let nB = 0;
      for (let t = 15; t < 80; t++) {
        const a = out[t][0];
        const b = target[t];
        dot += a * b;
        nA += a * a;
        nB += b * b;
      }
      const corr = dot / Math.sqrt(nA * nB);
      expect(corr).toBeGreaterThan(0.94);
    }
  });

  it('stabilizes synthetic shaky video with > 90% MSE reduction', () => {
    const syn = generateSyntheticRgbaFrames({
      durationSec: 3.0,
      fps: 24,
      width: 320,
      height: 240,
      signalType: 'color',
      shakeAmp: 15.0,
      seed: 42,
    });
    const mseBefore = computeMotionMseRgba(syn.framesRgba, syn.width, syn.height);
    const transforms = computeRigidTransforms(syn.framesRgba, syn.width, syn.height);
    const stab = warpRgbaFrames(syn.framesRgba, syn.width, syn.height, transforms);
    const mseAfter = computeMotionMseRgba(stab, syn.width, syn.height);
    const reduction = 1 - mseAfter / mseBefore;
    expect(reduction).toBeGreaterThan(0.9);
  });

  it('amplifies 1.5 Hz color signal without background ghosting and detects 90 BPM spectrum', () => {
    const syn = generateSyntheticRgbaFrames({
      durationSec: 4.0,
      fps: 24,
      width: 320,
      height: 240,
      signalType: 'color',
      shakeAmp: 15.0,
      seed: 42,
    });
    const params = makeBaseParams({
      mode: 'color',
      alpha: 30,
      f_low: 1.0,
      f_high: 2.0,
      chrom_attenuation: 1.0,
      filter_type: 'ideal',
      reference_frame: 12,
    });

    const { magnifiedFramesRgba, metrics, cache } = runBrowserEvmPipeline(
      syn.framesRgba,
      syn.width,
      syn.height,
      syn.fps,
      params,
    );

    expect(metrics.stabilization_reduction_pct).toBeGreaterThan(90);
    expect(metrics.signal_analysis).toBeDefined();
    expect(metrics.signal_analysis!.peak_freq_hz).toBeCloseTo(1.5, 1);
    expect(metrics.signal_analysis!.peak_bpm).toBeCloseTo(90, 0);

    // Verify stabilization cache reuse works cleanly
    const second = runBrowserEvmPipeline(
      syn.framesRgba,
      syn.width,
      syn.height,
      syn.fps,
      { ...params, alpha: 45 },
      [syn.width, syn.height],
      undefined,
      cache,
    );
    expect(second.magnifiedFramesRgba.length).toBe(syn.frameCount);

    const sampleRedCenter = (frames: Uint8ClampedArray[]) =>
      frames.map((f) => {
        let sum = 0;
        let count = 0;
        for (let y = 105; y < 135; y++) {
          for (let x = 145; x < 175; x++) {
            sum += f[(y * 320 + x) * 4];
            count++;
          }
        }
        return sum / count;
      });

    const inAmp = bandAmplitudeAtFreq(sampleRedCenter(syn.framesRgba), syn.fps, 1.5);
    const outAmp = bandAmplitudeAtFreq(sampleRedCenter(magnifiedFramesRgba), syn.fps, 1.5);
    expect(outAmp).toBeGreaterThan(inAmp * 5.0);
  });

  it('amplifies 2.0 Hz motion signal with both Riesz Phase-Based and Linear Laplacian', () => {
    const syn = generateSyntheticRgbaFrames({
      durationSec: 4.0,
      fps: 24,
      width: 320,
      height: 240,
      signalType: 'motion',
      shakeAmp: 15.0,
      seed: 7,
    });

    const sampleEdge = (frames: Uint8ClampedArray[]) =>
      frames.map((f) => {
        let sum = 0;
        let count = 0;
        for (let y = 116; y < 124; y++) {
          for (let x = 194; x < 198; x++) {
            const o = (y * 320 + x) * 4;
            sum += f[o] + f[o + 1] + f[o + 2];
            count += 3;
          }
        }
        return sum / count;
      });

    const inAmp = bandAmplitudeAtFreq(sampleEdge(syn.framesRgba), syn.fps, 2.0);

    for (const algo of ['riesz', 'linear'] as const) {
      const params = makeBaseParams({
        mode: 'motion',
        motion_algorithm: algo,
        alpha: 20,
        f_low: 1.4,
        f_high: 2.6,
        tracking_mode: 'roi_crop',
        roi: [100, 60, 120, 120],
      });
      const { magnifiedFramesRgba, metrics } = runBrowserEvmPipeline(
        syn.framesRgba,
        syn.width,
        syn.height,
        syn.fps,
        params,
      );
      expect(metrics.stabilization_reduction_pct).toBeGreaterThan(90);
      const outAmp = bandAmplitudeAtFreq(sampleEdge(magnifiedFramesRgba), syn.fps, 2.0);
      expect(outAmp).toBeGreaterThan(inAmp * 3.0);
    }
  });

  it('stabilizes an independently moving arm (>85% ROI MSE reduction) and magnifies its 1.5 Hz pulse', () => {
    const syn = generateSyntheticRgbaFrames({
      durationSec: 4.0,
      fps: 24,
      width: 320,
      height: 240,
      signalType: 'moving_arm',
      seed: 42,
    });
    const roi = syn.defaultRoi!;

    const mseBefore = computeMotionMseRgba(syn.framesRgba, syn.width, syn.height, 24, roi);
    const { transforms, trackedBoxes } = computeObjectTransforms(
      syn.framesRgba,
      syn.width,
      syn.height,
      roi,
    );
    const stab = warpRgbaFrames(syn.framesRgba, syn.width, syn.height, transforms);
    const mseAfter = computeMotionMseRgba(stab, syn.width, syn.height, 24, roi);
    expect(1 - mseAfter / mseBefore).toBeGreaterThan(0.85);
    expect(trackedBoxes.length).toBe(syn.frameCount);

    const det = autoDetectDominantBand(stab, syn.width, syn.height, syn.fps, roi);
    expect(det.peak_freq_hz).toBeGreaterThan(1.0);
    expect(det.peak_freq_hz).toBeLessThan(2.0);

    const params = makeBaseParams({
      mode: 'color',
      alpha: 45,
      f_low: 1.0,
      f_high: 2.0,
      chrom_attenuation: 1.0,
      filter_type: 'ideal',
      tracking_mode: 'object_track',
      roi,
    });

    const { magnifiedFramesRgba, metrics } = runBrowserEvmPipeline(
      syn.framesRgba,
      syn.width,
      syn.height,
      syn.fps,
      params,
    );

    expect(metrics.stabilization_scope).toBe('roi');
    expect(metrics.stabilization_reduction_pct).toBeGreaterThan(85);
    expect(metrics.tracked_boxes?.length).toBe(syn.frameCount);

    const sampleArmCenter = (frames: Uint8ClampedArray[]) =>
      frames.map((f) => {
        let sum = 0;
        let count = 0;
        for (let y = 112; y < 128; y++) {
          for (let x = 145; x < 175; x++) {
            sum += f[(y * 320 + x) * 4];
            count++;
          }
        }
        return sum / count;
      });

    const inAmp = bandAmplitudeAtFreq(sampleArmCenter(stab), syn.fps, 1.5);
    const outAmp = bandAmplitudeAtFreq(sampleArmCenter(magnifiedFramesRgba), syn.fps, 1.5);
    expect(outAmp).toBeGreaterThan(inAmp * 4.0);
  });

  it('band-split stabilization cancels macro arm swing while preserving rigid 2.5 Hz tremor', () => {
    // Build a synthetic rigid object swinging slowly at 0.25 Hz (+-22 px) + vibrating rigidly at 2.5 Hz (+-0.6 px)
    const width = 240;
    const height = 180;
    const fps = 24;
    const nFrames = 96;
    const framesRgba: Uint8ClampedArray[] = [];

    for (let t = 0; t < nFrames; t++) {
      const time = t / fps;
      const macroX = 22 * Math.sin(2 * Math.PI * 0.25 * time);
      const tremorX = 0.2 * Math.sin(2 * Math.PI * 2.5 * time);
      const cx = width * 0.5 + macroX + tremorX;
      const cy = height * 0.5;
      const fr = new Uint8ClampedArray(width * height * 4);
      for (let y = 0; y < height; y++) {
        for (let x = 0; x < width; x++) {
          const dx = x - cx;
          const dy = y - cy;
          const dist = Math.hypot(dx, dy);
          const alpha = Math.min(1, Math.max(0, 26 - dist + 0.5));
          const tex = 140 + 25 * Math.sin(dx * 0.35) * Math.cos(dy * 0.35);
          const val = Math.round(45 * (1 - alpha) + tex * alpha);
          const o = (y * width + x) * 4;
          fr[o] = val;
          fr[o + 1] = val;
          fr[o + 2] = val;
          fr[o + 3] = 255;
        }
      }
      framesRgba.push(fr);
    }

    const roi: [number, number, number, number] = [85, 55, 70, 70];
    const params = makeBaseParams({
      mode: 'motion',
      motion_algorithm: 'riesz',
      alpha: 15,
      f_low: 1.8,
      f_high: 3.2,
      tracking_mode: 'object_track',
      non_rigid_refinement: false,
      band_split_stabilization: true,
      roi,
    });

    const { magnifiedFramesRgba, metrics } = runBrowserEvmPipeline(
      framesRgba,
      width,
      height,
      fps,
      params,
    );

    expect(metrics.stabilization_reduction_pct).toBeGreaterThan(80);
    const sampleEdge = (frames: Uint8ClampedArray[]) =>
      frames.map((f) => {
        let sum = 0;
        let count = 0;
        for (let y = 86; y < 94; y++) {
          for (let x = 143; x < 150; x++) {
            sum += f[(y * width + x) * 4];
            count++;
          }
        }
        return sum / count;
      });

    // Compare against unmagnified stabilized baseline (alpha=0) and non-band-split (band_split=false)
    const baseStab = runBrowserEvmPipeline(framesRgba, width, height, fps, { ...params, alpha: 0 });
    const noSplit = runBrowserEvmPipeline(framesRgba, width, height, fps, {
      ...params,
      band_split_stabilization: false,
    });
    const baseAmp = bandAmplitudeAtFreq(sampleEdge(baseStab.magnifiedFramesRgba), fps, 2.5);
    const noSplitAmp = bandAmplitudeAtFreq(sampleEdge(noSplit.magnifiedFramesRgba), fps, 2.5);
    const outAmp = bandAmplitudeAtFreq(sampleEdge(magnifiedFramesRgba), fps, 2.5);
    expect(outAmp).toBeGreaterThan(baseAmp * 3.0);
    expect(outAmp).toBeGreaterThan(noSplitAmp * 1.5);
  });

  it('supports Video Acceleration Magnification, axial Riesz lock, outlier rejection, POS rPPG, sensors & export', () => {
    const width = 160;
    const height = 120;
    const fps = 30;
    const nFrames = 90;
    const framesRgba: Uint8ClampedArray[] = [];

    for (let t = 0; t < nFrames; t++) {
      const timeS = t / fps;
      const glare = 12 * Math.sin(2 * Math.PI * 0.8 * timeS);
      const pulseG = 3.5 * Math.sin(2 * Math.PI * 1.5 * timeS);
      const cy1 = 40 + 0.35 * Math.sin(2 * Math.PI * 2.0 * timeS);
      const cy2 = 85 - 0.35 * Math.sin(2 * Math.PI * 2.0 * timeS);

      const fr = new Uint8ClampedArray(width * height * 4);
      for (let y = 0; y < height; y++) {
        for (let x = 0; x < width; x++) {
          let r = 190 + glare;
          let g = 140 + glare + pulseG;
          let b = 120 + glare;

          for (const cyM of [cy1, cy2]) {
            const d = Math.hypot(x - 80, y - cyM);
            const a = Math.min(1, Math.max(0, 8 - d + 0.5));
            r = r * (1 - a) + 45 * a;
            g = g * (1 - a) + 40 * a;
            b = b * (1 - a) + 35 * a;
          }

          const o = (y * width + x) * 4;
          fr[o] = Math.min(255, Math.max(0, Math.round(r)));
          fr[o + 1] = Math.min(255, Math.max(0, Math.round(g)));
          fr[o + 2] = Math.min(255, Math.max(0, Math.round(b)));
          fr[o + 3] = 255;
        }
      }
      framesRgba.push(fr);
    }

    // Inject black glitch frame
    const messyFrames = framesRgba.map((f) => new Uint8ClampedArray(f));
    messyFrames[45].fill(0);
    for (let p = 3; p < messyFrames[45].length; p += 4) messyFrames[45][p] = 255;

    // 1. Axial Riesz 90 deg vs 0 deg + outlier rejection
    const vertParams = makeBaseParams({
      mode: 'motion',
      motion_algorithm: 'riesz',
      motion_axis_deg: 90,
      alpha: 15,
      f_low: 1.4,
      f_high: 2.8,
      stabilize: false,
      reject_outlier_frames: true,
      probe_points: [
        { id: 'p1', label: 'P1', x: 80, y: 47 },
        { id: 'p2', label: 'P2', x: 80, y: 92 },
      ],
      calibration: { px_distance: 50, real_mm: 10 },
    });
    const resVert = runBrowserEvmPipeline(messyFrames, width, height, fps, vertParams);
    expect(resVert.metrics.flagged_frames).toContain(45);
    expect(resVert.metrics.quality_score).toBeLessThan(100);
    expect(resVert.metrics.signal_analysis?.spectrogram?.freqs.length).toBeGreaterThan(2);

    const probes = resVert.metrics.signal_analysis?.probe_signals;
    expect(probes).toHaveLength(2);
    expect(probes![0].peak_amp_um).toBeGreaterThan(10);
    expect(Math.abs(probes![1].phase_deg!)).toBeGreaterThan(135);
    expect(probes![1].coherence).toBeGreaterThan(0.75);

    const csv = buildSignalCsv(resVert.metrics.signal_analysis!, resVert.metrics);
    expect(csv).toContain('P1_waveform');
    expect(csv).toContain('# virtual_sensor_summary');
    const json = buildSignalJson('test.mp4', vertParams, resVert.metrics);
    expect(JSON.parse(json).video_name).toBe('test.mp4');

    // Clean axial comparison (90 deg vs 0 deg on vertical-only edge oscillation)
    const clean90 = runBrowserEvmPipeline(framesRgba, width, height, fps, vertParams);
    const clean0 = runBrowserEvmPipeline(framesRgba, width, height, fps, {
      ...vertParams,
      motion_axis_deg: 0,
    });
    const sampleTopEdge = (frames: Uint8ClampedArray[]) =>
      frames.map((f) => {
        let s = 0;
        let c = 0;
        for (let x = 77; x <= 83; x++) {
          s += f[(47 * width + x) * 4];
          c++;
        }
        return s / c;
      });
    expect(bandAmplitudeAtFreq(sampleTopEdge(clean90.magnifiedFramesRgba), fps, 2.0)).toBeGreaterThan(
      bandAmplitudeAtFreq(sampleTopEdge(clean0.magnifiedFramesRgba), fps, 2.0) * 2.0,
    );

    // 2. Acceleration mode on same 2.0 Hz target
    const accelRes = runBrowserEvmPipeline(
      framesRgba,
      width,
      height,
      fps,
      makeBaseParams({
        mode: 'motion',
        motion_algorithm: 'acceleration',
        alpha: 15,
        f_low: 1.4,
        f_high: 2.8,
        stabilize: false,
      }),
    );
    expect(bandAmplitudeAtFreq(sampleTopEdge(accelRes.magnifiedFramesRgba), fps, 2.0)).toBeGreaterThan(
      bandAmplitudeAtFreq(sampleTopEdge(framesRgba), fps, 2.0) * 2.0,
    );

    // 3. POS rPPG ignores brightness glare and locks onto 1.5 Hz skin pulse
    const posRes = runBrowserEvmPipeline(
      framesRgba,
      width,
      height,
      fps,
      makeBaseParams({
        mode: 'color',
        alpha: 20,
        f_low: 1.1,
        f_high: 2.0,
        rppg_method: 'pos',
        skin_mask_only: true,
        stabilize: false,
      }),
    );
    expect(posRes.metrics.signal_analysis?.rppg_method_used).toBe('pos');
    expect(posRes.metrics.signal_analysis?.skin_pixel_pct).toBeGreaterThan(50);
    expect(posRes.metrics.signal_analysis?.peak_freq_hz).toBeCloseTo(1.5, 1);
  });

  it('computes Welch PSD, POS rPPG, 75%-overlap STFT, directional weights, VFR resampling, and multi-unit calibration', () => {
    // 1. Welch PSD peak recovery
    const fs = 30;
    const n = 180;
    const sig = Array.from(
      { length: n },
      (_, t) => Math.sin(2 * Math.PI * 2.2 * (t / fs)) + 0.1 * Math.cos(2 * Math.PI * 7.5 * (t / fs)),
    );
    const psd = computeWelchPSD(sig, fs);
    expect(psd.freqs.length).toBeGreaterThan(10);
    let pkIdx = 0;
    for (let i = 1; i < psd.magnitudes.length; i++) {
      if (psd.magnitudes[i] > psd.magnitudes[pkIdx]) pkIdx = i;
    }
    expect(psd.freqs[pkIdx]).toBeCloseTo(2.2, 0);

    // 2. extractPOS under illumination drift
    const mR = new Float64Array(n);
    const mG = new Float64Array(n);
    const mB = new Float64Array(n);
    for (let t = 0; t < n; t++) {
      const ts = t / fs;
      const glare = 8 * Math.sin(2 * Math.PI * 0.4 * ts);
      mR[t] = 190 + glare;
      mG[t] = 140 + glare + 2.5 * Math.sin(2 * Math.PI * 1.4 * ts);
      mB[t] = 120 + glare;
    }
    const posSig = Array.from(extractPOS(mR, mG, mB, fs));
    expect(bandAmplitudeAtFreq(posSig, fs, 1.4)).toBeGreaterThan(
      bandAmplitudeAtFreq(posSig, fs, 0.4) * 2.5,
    );

    // 3. 75% overlap STFT
    const stft = computeSTFT(sig, fs, 6.0, 10.0, 32);
    expect(stft).not.toBeNull();
    expect(stft!.times.length).toBeGreaterThan(5);
    expect(stft!.power.length).toBe(stft!.freqs.length);

    // 4. directionalRieszWeight orthogonality & sharpness p
    const wAligned = directionalRieszWeight(1, 0, 0, 2);
    const wOrtho = directionalRieszWeight(0, 1, 0, 2);
    const wDiagP2 = directionalRieszWeight(1, 1, 0, 2);
    const wDiagP4 = directionalRieszWeight(1, 1, 0, 4);
    expect(wAligned).toBeCloseTo(1, 4);
    expect(wOrtho).toBeCloseTo(0, 4);
    expect(wDiagP2).toBeGreaterThan(wDiagP4);

    // 5. resampleVFR: irregular vs uniform
    const irrTimes: number[] = [];
    const irrVals: number[] = [];
    let accT = 0;
    for (let i = 0; i < 60; i++) {
      irrTimes.push(accT);
      irrVals.push(Math.sin(2 * Math.PI * 1.5 * accT));
      accT += i % 2 === 0 ? 0.025 : 0.055;
    }
    const resampled = resampleVFR(irrVals, irrTimes);
    expect(resampled.resampled).toBe(true);
    expect(bandAmplitudeAtFreq(resampled.values, resampled.fps, 1.5)).toBeGreaterThan(5);

    const uniTimes = Array.from({ length: 60 }, (_, i) => i / 30);
    const uniVals = uniTimes.map((t) => Math.sin(2 * Math.PI * 1.5 * t));
    expect(resampleVFR(uniVals, uniTimes, 30).resampled).toBe(false);

    // 6. Multi-unit scaleCalibration
    expect(scaleCalibration(10, null)).toEqual({ value: 10, unit: 'px' });
    expect(scaleCalibration(50, { px_distance: 100, real_mm: 25.4, unit: 'mm' }).value).toBeCloseTo(12.7, 3);
    expect(scaleCalibration(50, { px_distance: 100, real_mm: 25.4, unit: 'um' }).value).toBeCloseTo(12700, 1);
    expect(scaleCalibration(50, { px_distance: 100, real_mm: 25.4, unit: 'cm' }).value).toBeCloseTo(1.27, 3);
    expect(scaleCalibration(100, { px_distance: 100, real_mm: 25.4, unit: 'in' }).value).toBeCloseTo(1.0, 3);
    expect(scaleCalibration(100, { px_distance: 100, real_mm: 25.4, unit: 'mils' }).value).toBeCloseTo(1000, 1);
  });

  it('supports negative alpha attenuation, Visual Mic WAV, extended metrics, cache key stability, and sessionDb', async () => {
    const syn = generateSyntheticRgbaFrames({
      durationSec: 4.0,
      fps: 24,
      width: 160,
      height: 120,
      signalType: 'motion',
      shakeAmp: 0,
      seed: 11,
    });
    const sampleEdge = (frames: Uint8ClampedArray[]) =>
      frames.map((f) => {
        let sum = 0;
        let count = 0;
        for (let y = 56; y < 64; y++) {
          for (let x = 96; x < 102; x++) {
            const o = (y * 160 + x) * 4;
            sum += f[o] + f[o + 1] + f[o + 2];
            count += 3;
          }
        }
        return sum / count;
      });
    const inAmp = bandAmplitudeAtFreq(sampleEdge(syn.framesRgba), syn.fps, 2.0);

    // Negative alpha=-1 attenuates the 2.0 Hz motion compared to magnified or raw
    const attRes = runBrowserEvmPipeline(
      syn.framesRgba,
      syn.width,
      syn.height,
      syn.fps,
      makeBaseParams({
        mode: 'motion',
        motion_algorithm: 'riesz',
        alpha: -1,
        f_low: 1.5,
        f_high: 2.5,
        stabilize: false,
        directional_mode: 'radial',
        brush_mask: { width: 8, height: 6, data: new Array(48).fill(255) },
      }),
    );
    const attAmp = bandAmplitudeAtFreq(sampleEdge(attRes.magnifiedFramesRgba), syn.fps, 2.0);
    expect(attAmp).toBeLessThan(inAmp * 0.85);

    const sa = attRes.metrics.signal_analysis!;
    expect(sa.welch_freqs?.length).toBeGreaterThan(4);
    expect(sa.welch_magnitudes?.length).toBe(sa.welch_freqs?.length);
    expect(sa.orbit_dx?.length).toBe(syn.frameCount);
    expect(sa.orbit_dy?.length).toBe(syn.frameCount);
    expect(sa.spatial_maps?.grid_w).toBe(24);
    expect(sa.spatial_maps?.dom_freq_hz.length).toBe(24 * 18);
    expect(sa.audio_waveform?.length).toBe(syn.frameCount);
    expect(sa.snr_db).not.toBeNull();
    expect(Array.isArray(sa.harmonics_hz)).toBe(true);

    // Visual Mic WAV encoding check
    const pcm = prepareAudioSamples(sa.audio_waveform!, syn.fps, 10, 44100);
    const wav = encodeWavBlob(pcm, 44100);
    expect(wav.type).toBe('audio/wav');
    const wavBytes = new Uint8Array(await wav.arrayBuffer());
    expect(String.fromCharCode(...wavBytes.slice(0, 4))).toBe('RIFF');
    expect(String.fromCharCode(...wavBytes.slice(8, 12))).toBe('WAVE');
    expect(wavBytes.byteLength).toBe(44 + pcm.length * 2);

    // Cache key stability across view/alpha/directional/spectrum tweaks
    const baseP = makeBaseParams();
    const k1 = buildStabilizationCacheKey('vid1', baseP, [10, 10, 80, 60]);
    const k2 = buildStabilizationCacheKey(
      'vid1',
      {
        ...baseP,
        alpha: -1,
        directional_mode: 'vertical',
        spectrum_method: 'welch',
        calibration: { px_distance: 50, real_mm: 10, unit: 'um' },
      },
      [10, 10, 80, 60],
    );
    expect(k1).toBe(k2);

    // SessionHistory DB CRUD fallback test
    await clearSessions();
    await saveSession({
      id: 'sess-1',
      createdAt: 1000,
      preset: 'pulse',
      dominantHz: 1.2,
      bpm: 72,
      hrvRmssdMs: 42.5,
      snrDb: 9.4,
      anomalyFlag: false,
      tags: ['resting'],
      note: 'Morning test',
    });
    const list1 = await listSessions();
    expect(list1).toHaveLength(1);
    expect(list1[0].hrvRmssdMs).toBe(42.5);
    await deleteSession('sess-1');
    expect(await listSessions()).toHaveLength(0);
  });

  it('computes mic aliasing lock, acoustic envelopes, ring-down damping, PCG-rPPG fusion, and acoustic coherence map', () => {
    // 1. Stroboscopic aliasing lock: 65 Hz source sampled at 30 fps -> |65 - 2*30| = 5.0 Hz
    const alias = computeAliasedFrequency(65, 30);
    expect(alias.isAliased).toBe(true);
    expect(alias.aliasHz).toBeCloseTo(5.0, 2);
    expect(alias.suggestedBand.f_low).toBeLessThan(5.0);
    expect(alias.suggestedBand.f_high).toBeGreaterThan(5.0);

    // 2. Mic FFT peak detector (bin spacing = 48000 / 4096 = 11.72 Hz; 10th bin = 117.19 Hz)
    const mags = new Float32Array(2048).fill(0.01);
    mags[9] = 0.2;
    mags[10] = 1.0;
    mags[11] = 0.2;
    const micPk = detectMicPeakFrequency(mags, 48000, 4096, 10, 2000);
    expect(micPk.peakHz).not.toBeNull();
    expect(micPk.peakHz!).toBeCloseTo((10 * 48000) / 4096, 1);
    expect(micPk.snrDb).toBeGreaterThan(15);

    // 3. Extract acoustic & PCG envelopes from synthetic 8 kHz pulsed PCM (1.2 Hz beats at 70 Hz tone)
    const sr = 8000;
    const durSec = 4.0;
    const pcm = new Float32Array(sr * durSec);
    for (let i = 0; i < pcm.length; i++) {
      const t = i / sr;
      const beatEnv = Math.max(0, Math.sin(2 * Math.PI * 1.2 * t)) ** 6;
      pcm[i] = beatEnv * Math.sin(2 * Math.PI * 70 * t);
    }
    const bundle = extractAudioEnvelopesForVideo(pcm, sr, durSec, 96);
    expect(bundle.acousticEnvelope).toHaveLength(96);
    expect(bundle.pcgEnvelope).toHaveLength(96);
    expect(bundle.dominantAudioHz).toBeCloseTo(70, -1);

    // 4. Ring-down damping ratio & decay time tau
    const fps = 30;
    const rdWave = Array.from({ length: 120 }, (_, i) => {
      const t = i / fps;
      if (i < 15) return 0;
      const dt = (i - 15) / fps;
      return Math.exp(-dt / 1.25) * Math.sin(2 * Math.PI * 3.0 * t);
    });
    const rd = computeRingDownDamping(rdWave, fps, 3.0);
    expect(rd.decayTimeS).not.toBeNull();
    expect(rd.decayTimeS!).toBeGreaterThan(0.7);
    expect(rd.decayTimeS!).toBeLessThan(2.0);
    expect(rd.dampingRatioZeta).not.toBeNull();
    expect(rd.dampingRatioZeta!).toBeGreaterThan(0.01);

    // 5. PCG + Optical rPPG fusion (~167 ms Pulse Transit Time = 5 frames @ 30 fps)
    const pcgSig = Array.from({ length: 120 }, (_, i) => Math.sin(2 * Math.PI * 1.25 * (i / fps)));
    const optSig = Array.from({ length: 120 }, (_, i) =>
      Math.sin(2 * Math.PI * 1.25 * ((i - 5) / fps)),
    );
    const fusion = computePcgOpticalFusion(optSig, pcgSig, fps);
    expect(fusion.pcgBpm).not.toBeNull();
    expect(Math.abs(fusion.pcgBpm! - 75)).toBeLessThan(2.5);
    expect(fusion.pttMs).toBeCloseTo(166.7, 0);
    expect(fusion.agreementPct).toBeGreaterThan(80);

    // 6. Pipeline integration + cache key invariance with audio_envelope, pcg_envelope & impact_analysis
    const syn = generateSyntheticRgbaFrames({
      durationSec: 4.0,
      fps: 24,
      width: 160,
      height: 120,
      signalType: 'motion',
      shakeAmp: 0,
      seed: 19,
    });
    const baseRun = makeBaseParams({
      alpha: 15,
      f_low: 1.5,
      f_high: 2.5,
      stabilize: false,
    });
    const kBase = buildStabilizationCacheKey('v1', baseRun, null);
    const pipeParams = {
      ...baseRun,
      impact_analysis: true,
      audio_envelope: Array.from({ length: syn.frameCount }, (_, i) =>
        0.5 + 0.5 * Math.sin(2 * Math.PI * 2.0 * (i / syn.fps)),
      ),
      pcg_envelope: Array.from({ length: syn.frameCount }, (_, i) =>
        Math.sin(2 * Math.PI * 1.2 * (i / syn.fps)),
      ),
    };
    expect(buildStabilizationCacheKey('v1', pipeParams, null)).toBe(kBase);

    const out = runBrowserEvmPipeline(syn.framesRgba, syn.width, syn.height, syn.fps, pipeParams);
    const sa = out.metrics.signal_analysis!;
    expect(sa.acoustic_coherence_grid?.length).toBe(24 * 18);
    expect(sa.acoustic_coherence_pct).not.toBeNull();
    expect(sa.ptt_ms).not.toBeNull();
    expect(sa.pcg_bpm).not.toBeNull();

    // 7. Negative dBFS AnalyserNode.getFloatFrequencyData() spectrum + silence handling
    const dbMags = new Float32Array(2048).fill(-85);
    dbMags[9] = -42;
    dbMags[10] = -18;
    dbMags[11] = -42;
    dbMags[50] = -Infinity;
    const dbPk = detectMicPeakFrequency(dbMags, 48000, 4096, 10, 2000);
    expect(dbPk.peakHz).not.toBeNull();
    expect(dbPk.peakHz!).toBeCloseTo((10 * 48000) / 4096, 1);
    expect(dbPk.snrDb).toBeCloseTo(67, 1);

    // Silence must return null peak and zeroed envelopes rather than amplifying noise floor
    expect(detectMicPeakFrequency(new Float32Array(2048).fill(0), 48000, 4096, 10, 2000).peakHz).toBeNull();
    expect(detectMicPeakFrequency(new Float32Array(2048).fill(-115), 48000, 4096, 10, 2000).peakHz).toBeNull();

    const silentPcm = new Float32Array(8000).fill(1e-7);
    const silentBundle = extractAudioEnvelopesForVideo(silentPcm, 8000, 1.0, 24);
    expect(silentBundle.acousticEnvelope.every((v) => v === 0)).toBe(true);
    expect(silentBundle.pcgEnvelope.every((v) => v === 0)).toBe(true);
  });
});
