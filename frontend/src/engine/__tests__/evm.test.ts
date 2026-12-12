import { describe, expect, it } from 'vitest';
import type { EVMParams } from '../../api/client';
import { buildSignalCsv, buildSignalJson } from '../dataExport';
import {
  autoDetectDominantBand,
  buildLaplacianPyramid,
  butterworthBandpassVolume,
  collapseLaplacianPyramid,
  idealBandpassVolume,
  rgbaToYiqFloat3,
  runBrowserEvmPipeline,
  yiqFloat3ToRgba,
} from '../evm';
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
});
