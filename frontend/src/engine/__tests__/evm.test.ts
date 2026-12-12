import { describe, expect, it } from 'vitest';
import type { EVMParams } from '../../api/client';
import {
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

  it('amplifies 1.5 Hz color signal without background ghosting', () => {
    const syn = generateSyntheticRgbaFrames({
      durationSec: 4.0,
      fps: 24,
      width: 320,
      height: 240,
      signalType: 'color',
      shakeAmp: 15.0,
      seed: 42,
    });
    const params: EVMParams = {
      mode: 'color',
      alpha: 30,
      f_low: 1.0,
      f_high: 2.0,
      pyramid_levels: 4,
      lambda_c: 16,
      chrom_attenuation: 1.0,
      filter_type: 'ideal',
      stabilize: true,
      tracking_mode: 'global',
      non_rigid_refinement: true,
      output_stabilized: true,
      roi: null,
      full_resolution: false,
    };

    const { magnifiedFramesRgba, metrics } = runBrowserEvmPipeline(
      syn.framesRgba,
      syn.width,
      syn.height,
      syn.fps,
      params,
    );

    expect(metrics.stabilization_reduction_pct).toBeGreaterThan(90);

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

  it('amplifies 2.0 Hz motion signal inside ROI crop mode', () => {
    const syn = generateSyntheticRgbaFrames({
      durationSec: 4.0,
      fps: 24,
      width: 320,
      height: 240,
      signalType: 'motion',
      shakeAmp: 15.0,
      seed: 7,
    });
    const params: EVMParams = {
      mode: 'motion',
      alpha: 20,
      f_low: 1.4,
      f_high: 2.6,
      pyramid_levels: 4,
      lambda_c: 16,
      chrom_attenuation: 0.1,
      filter_type: 'butterworth',
      stabilize: true,
      tracking_mode: 'roi_crop',
      non_rigid_refinement: true,
      output_stabilized: true,
      roi: [100, 60, 120, 120],
      full_resolution: false,
    };

    const { magnifiedFramesRgba, metrics } = runBrowserEvmPipeline(
      syn.framesRgba,
      syn.width,
      syn.height,
      syn.fps,
      params,
    );

    expect(metrics.stabilization_reduction_pct).toBeGreaterThan(90);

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
    const outAmp = bandAmplitudeAtFreq(sampleEdge(magnifiedFramesRgba), syn.fps, 2.0);
    expect(outAmp).toBeGreaterThan(inAmp * 3.0);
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
    expect(syn.defaultRoi).toBeDefined();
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
    const reduction = 1 - mseAfter / mseBefore;
    expect(reduction).toBeGreaterThan(0.85);
    expect(trackedBoxes.length).toBe(syn.frameCount);

    const params: EVMParams = {
      mode: 'color',
      alpha: 45,
      f_low: 1.0,
      f_high: 2.0,
      pyramid_levels: 4,
      lambda_c: 16,
      chrom_attenuation: 1.0,
      filter_type: 'ideal',
      stabilize: true,
      tracking_mode: 'object_track',
      non_rigid_refinement: true,
      output_stabilized: true,
      roi,
      full_resolution: false,
    };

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

    // Measure 1.5 Hz red-channel pulse right on the stabilized arm center [145..175, 112..128]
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
});
