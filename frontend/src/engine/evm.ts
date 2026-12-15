/**
 * Pure TypeScript Eulerian Video Magnification (EVM) engine:
 * - Float32 NTSC RGB <-> YIQ conversion
 * - In-place Gaussian & Laplacian pyramids
 * - Phase-Based Riesz Pyramid Motion Magnification (Wadhwa et al., 2014)
 * - Cache-friendly detrended Radix-2 FFT & 2nd-order Butterworth SOS filtfilt
 * - Band-split trajectory stabilization, exposure flicker compensation,
 *   ROI crop & moving-object tracking, and Signal Spectrum / BPM analysis
 */

import type {
  AnomalyAlert,
  EVMParams,
  JobMetrics,
  ProbeSignal,
  QualityWarning,
  ScaleCalibration,
  SignalSpectrum,
  SpatialMaps,
  SpectrogramData,
} from '../api/client';
import {
  computePcgOpticalFusion,
  computeRingDownDamping,
} from './acousticEngine';
import {
  buildForegroundWeights,
  computeMotionMseFloat3,
  computeObjectTransforms,
  computeRigidTransforms,
  correctRollingShutterStripsFloat3,
  refineNonRigidRoiFloat3,
  smoothTransformsBandSplit,
  unwarpFloat3Frames,
  unwarpNonRigidFloat3Roi,
  warpRgbaToFloat3Rgb,
  type NonRigidMeshGrid,
  type SimilarityTransform,
} from './stabilizer';

export type ProgressCallback = (
  status: 'stabilizing' | 'filtering',
  progress: number,
  message: string,
) => void;

export interface StabilizationCache {
  key: string;
  stabRgbF3: Float32Array[];
  refinedRoiRgbF3: Float32Array[] | null;
  transforms: SimilarityTransform[] | null;
  trackedBoxes: number[][] | null;
  nonRigidMeshes: NonRigidMeshGrid[] | null;
  mseBefore: number | null;
  mseAfter: number | null;
  reductionPct: number | null;
  stabilizationScope: 'frame' | 'roi' | null;
}

const RGB_TO_YIQ = [
  0.299, 0.587, 0.114,
  0.596, -0.274, -0.322,
  0.211, -0.523, 0.312,
];

function invert3x3(m: number[]): number[] {
  const [a, b, c, d, e, f, g, h, i] = m;
  const A = e * i - f * h;
  const B = -(d * i - f * g);
  const C = d * h - e * g;
  const D = -(b * i - c * h);
  const E = a * i - c * g;
  const F = -(a * h - b * g);
  const G = b * f - c * e;
  const H = -(a * f - c * d);
  const I = a * e - b * d;
  const det = a * A + b * B + c * C;
  return [A / det, D / det, G / det, B / det, E / det, H / det, C / det, F / det, I / det];
}

const YIQ_TO_RGB = invert3x3(RGB_TO_YIQ);

export function rgbaToYiqFloat3(rgba: Uint8ClampedArray): Float32Array {
  const nPix = rgba.length / 4;
  const yiq = new Float32Array(nPix * 3);
  const inv255 = 1 / 255;
  const [m00, m01, m02, m10, m11, m12, m20, m21, m22] = RGB_TO_YIQ;

  for (let p = 0; p < nPix; p++) {
    const src = p * 4;
    const r = rgba[src] * inv255;
    const g = rgba[src + 1] * inv255;
    const b = rgba[src + 2] * inv255;
    const dst = p * 3;
    yiq[dst] = m00 * r + m01 * g + m02 * b;
    yiq[dst + 1] = m10 * r + m11 * g + m12 * b;
    yiq[dst + 2] = m20 * r + m21 * g + m22 * b;
  }
  return yiq;
}

export function float3RgbToYiq(rgb: Float32Array): Float32Array {
  const nPix = rgb.length / 3;
  const yiq = new Float32Array(rgb.length);
  const [m00, m01, m02, m10, m11, m12, m20, m21, m22] = RGB_TO_YIQ;

  for (let p = 0; p < nPix; p++) {
    const o = p * 3;
    const r = rgb[o];
    const g = rgb[o + 1];
    const b = rgb[o + 2];
    yiq[o] = m00 * r + m01 * g + m02 * b;
    yiq[o + 1] = m10 * r + m11 * g + m12 * b;
    yiq[o + 2] = m20 * r + m21 * g + m22 * b;
  }
  return yiq;
}

export function yiqToRgbFloat3(yiq: Float32Array): Float32Array {
  const nPix = yiq.length / 3;
  const rgb = new Float32Array(yiq.length);
  const [m00, m01, m02, m10, m11, m12, m20, m21, m22] = YIQ_TO_RGB;

  for (let p = 0; p < nPix; p++) {
    const o = p * 3;
    const y = yiq[o];
    const i = yiq[o + 1];
    const q = yiq[o + 2];
    rgb[o] = m00 * y + m01 * i + m02 * q;
    rgb[o + 1] = m10 * y + m11 * i + m12 * q;
    rgb[o + 2] = m20 * y + m21 * i + m22 * q;
  }
  return rgb;
}

export function yiqFloat3ToRgba(yiq: Float32Array): Uint8ClampedArray {
  const nPix = yiq.length / 3;
  const rgba = new Uint8ClampedArray(nPix * 4);
  const [m00, m01, m02, m10, m11, m12, m20, m21, m22] = YIQ_TO_RGB;

  for (let p = 0; p < nPix; p++) {
    const o = p * 3;
    const y = yiq[o];
    const i = yiq[o + 1];
    const q = yiq[o + 2];
    const r = Math.min(1, Math.max(0, m00 * y + m01 * i + m02 * q));
    const g = Math.min(1, Math.max(0, m10 * y + m11 * i + m12 * q));
    const b = Math.min(1, Math.max(0, m20 * y + m21 * i + m22 * q));
    const dst = p * 4;
    rgba[dst] = Math.round(r * 255);
    rgba[dst + 1] = Math.round(g * 255);
    rgba[dst + 2] = Math.round(b * 255);
    rgba[dst + 3] = 255;
  }
  return rgba;
}

// ---------- Spatial Pyramids (3-channel & 1-channel) ----------

export interface PyramidLevel {
  data: Float32Array;
  width: number;
  height: number;
}

export function clampPyramidLevels(height: number, width: number, levels: number): number {
  const minDim = Math.max(4, Math.min(height, width));
  const maxLevels = Math.max(1, Math.floor(Math.log2(minDim)) - 1);
  return Math.max(1, Math.min(Math.round(levels), maxLevels));
}

function reflectIdx(i: number, len: number): number {
  if (len <= 1) return 0;
  let idx = i;
  while (idx < 0 || idx >= len) {
    if (idx < 0) idx = -idx;
    if (idx >= len) idx = 2 * len - 2 - idx;
  }
  return idx;
}

export function pyrDown(src: Float32Array, w: number, h: number): PyramidLevel {
  const nw = Math.max(1, Math.floor((w + 1) / 2));
  const nh = Math.max(1, Math.floor((h + 1) / 2));
  const horiz = new Float32Array(h * nw * 3);

  for (let y = 0; y < h; y++) {
    const row = y * w;
    const outRow = y * nw;
    for (let nx = 0; nx < nw; nx++) {
      const sx = nx * 2;
      const x0 = reflectIdx(sx - 2, w);
      const x1 = reflectIdx(sx - 1, w);
      const x2 = sx;
      const x3 = reflectIdx(sx + 1, w);
      const x4 = reflectIdx(sx + 2, w);
      const dst = (outRow + nx) * 3;
      const i0 = (row + x0) * 3;
      const i1 = (row + x1) * 3;
      const i2 = (row + x2) * 3;
      const i3 = (row + x3) * 3;
      const i4 = (row + x4) * 3;
      horiz[dst] = (src[i0] + 4 * src[i1] + 6 * src[i2] + 4 * src[i3] + src[i4]) * 0.0625;
      horiz[dst + 1] = (src[i0 + 1] + 4 * src[i1 + 1] + 6 * src[i2 + 1] + 4 * src[i3 + 1] + src[i4 + 1]) * 0.0625;
      horiz[dst + 2] = (src[i0 + 2] + 4 * src[i1 + 2] + 6 * src[i2 + 2] + 4 * src[i3 + 2] + src[i4 + 2]) * 0.0625;
    }
  }

  const out = new Float32Array(nh * nw * 3);
  for (let ny = 0; ny < nh; ny++) {
    const sy = ny * 2;
    const y0 = reflectIdx(sy - 2, h) * nw;
    const y1 = reflectIdx(sy - 1, h) * nw;
    const y2 = sy * nw;
    const y3 = reflectIdx(sy + 1, h) * nw;
    const y4 = reflectIdx(sy + 2, h) * nw;
    const outRow = ny * nw;
    for (let nx = 0; nx < nw; nx++) {
      const i0 = (y0 + nx) * 3;
      const i1 = (y1 + nx) * 3;
      const i2 = (y2 + nx) * 3;
      const i3 = (y3 + nx) * 3;
      const i4 = (y4 + nx) * 3;
      const dst = (outRow + nx) * 3;
      out[dst] = (horiz[i0] + 4 * horiz[i1] + 6 * horiz[i2] + 4 * horiz[i3] + horiz[i4]) * 0.0625;
      out[dst + 1] = (horiz[i0 + 1] + 4 * horiz[i1 + 1] + 6 * horiz[i2 + 1] + 4 * horiz[i3 + 1] + horiz[i4 + 1]) * 0.0625;
      out[dst + 2] = (horiz[i0 + 2] + 4 * horiz[i1 + 2] + 6 * horiz[i2 + 2] + 4 * horiz[i3 + 2] + horiz[i4 + 2]) * 0.0625;
    }
  }

  return { data: out, width: nw, height: nh };
}

export function pyrUp(
  src: Float32Array,
  w: number,
  h: number,
  dstW: number,
  dstH: number,
): Float32Array {
  const horiz = new Float32Array(h * dstW * 3);
  for (let y = 0; y < h; y++) {
    const srcRow = y * w;
    const outRow = y * dstW;
    for (let dx = 0; dx < dstW; dx++) {
      const dst = (outRow + dx) * 3;
      if ((dx & 1) === 0) {
        const k = dx >> 1;
        const km = reflectIdx(k - 1, w);
        const k0 = Math.min(w - 1, k);
        const kp = reflectIdx(k + 1, w);
        const im = (srcRow + km) * 3;
        const i0 = (srcRow + k0) * 3;
        const ip = (srcRow + kp) * 3;
        horiz[dst] = (src[im] + 6 * src[i0] + src[ip]) * 0.125;
        horiz[dst + 1] = (src[im + 1] + 6 * src[i0 + 1] + src[ip + 1]) * 0.125;
        horiz[dst + 2] = (src[im + 2] + 6 * src[i0 + 2] + src[ip + 2]) * 0.125;
      } else {
        const k = dx >> 1;
        const k0 = Math.min(w - 1, k);
        const kp = reflectIdx(k + 1, w);
        const i0 = (srcRow + k0) * 3;
        const ip = (srcRow + kp) * 3;
        horiz[dst] = 0.5 * (src[i0] + src[ip]);
        horiz[dst + 1] = 0.5 * (src[i0 + 1] + src[ip + 1]);
        horiz[dst + 2] = 0.5 * (src[i0 + 2] + src[ip + 2]);
      }
    }
  }

  const out = new Float32Array(dstH * dstW * 3);
  for (let dy = 0; dy < dstH; dy++) {
    const outRow = dy * dstW;
    if ((dy & 1) === 0) {
      const k = dy >> 1;
      const ym = reflectIdx(k - 1, h) * dstW;
      const y0 = Math.min(h - 1, k) * dstW;
      const yp = reflectIdx(k + 1, h) * dstW;
      for (let dx = 0; dx < dstW; dx++) {
        const im = (ym + dx) * 3;
        const i0 = (y0 + dx) * 3;
        const ip = (yp + dx) * 3;
        const dst = (outRow + dx) * 3;
        out[dst] = (horiz[im] + 6 * horiz[i0] + horiz[ip]) * 0.125;
        out[dst + 1] = (horiz[im + 1] + 6 * horiz[i0 + 1] + horiz[ip + 1]) * 0.125;
        out[dst + 2] = (horiz[im + 2] + 6 * horiz[i0 + 2] + horiz[ip + 2]) * 0.125;
      }
    } else {
      const k = dy >> 1;
      const y0 = Math.min(h - 1, k) * dstW;
      const yp = reflectIdx(k + 1, h) * dstW;
      for (let dx = 0; dx < dstW; dx++) {
        const i0 = (y0 + dx) * 3;
        const ip = (yp + dx) * 3;
        const dst = (outRow + dx) * 3;
        out[dst] = 0.5 * (horiz[i0] + horiz[ip]);
        out[dst + 1] = 0.5 * (horiz[i0 + 1] + horiz[ip + 1]);
        out[dst + 2] = 0.5 * (horiz[i0 + 2] + horiz[ip + 2]);
      }
    }
  }
  return out;
}

function pyrDown1(src: Float32Array, w: number, h: number): PyramidLevel {
  const nw = Math.max(1, Math.floor((w + 1) / 2));
  const nh = Math.max(1, Math.floor((h + 1) / 2));
  const horiz = new Float32Array(h * nw);

  for (let y = 0; y < h; y++) {
    const row = y * w;
    const outRow = y * nw;
    for (let nx = 0; nx < nw; nx++) {
      const sx = nx * 2;
      horiz[outRow + nx] =
        (src[row + reflectIdx(sx - 2, w)] +
          4 * src[row + reflectIdx(sx - 1, w)] +
          6 * src[row + sx] +
          4 * src[row + reflectIdx(sx + 1, w)] +
          src[row + reflectIdx(sx + 2, w)]) *
        0.0625;
    }
  }

  const out = new Float32Array(nh * nw);
  for (let ny = 0; ny < nh; ny++) {
    const sy = ny * 2;
    const y0 = reflectIdx(sy - 2, h) * nw;
    const y1 = reflectIdx(sy - 1, h) * nw;
    const y2 = sy * nw;
    const y3 = reflectIdx(sy + 1, h) * nw;
    const y4 = reflectIdx(sy + 2, h) * nw;
    const outRow = ny * nw;
    for (let nx = 0; nx < nw; nx++) {
      out[outRow + nx] =
        (horiz[y0 + nx] + 4 * horiz[y1 + nx] + 6 * horiz[y2 + nx] + 4 * horiz[y3 + nx] + horiz[y4 + nx]) *
        0.0625;
    }
  }
  return { data: out, width: nw, height: nh };
}

function pyrUp1(src: Float32Array, w: number, h: number, dstW: number, dstH: number): Float32Array {
  const horiz = new Float32Array(h * dstW);
  for (let y = 0; y < h; y++) {
    const srcRow = y * w;
    const outRow = y * dstW;
    for (let dx = 0; dx < dstW; dx++) {
      const k = dx >> 1;
      const k0 = Math.min(w - 1, k);
      const kp = reflectIdx(k + 1, w);
      if ((dx & 1) === 0) {
        const km = reflectIdx(k - 1, w);
        horiz[outRow + dx] = (src[srcRow + km] + 6 * src[srcRow + k0] + src[srcRow + kp]) * 0.125;
      } else {
        horiz[outRow + dx] = 0.5 * (src[srcRow + k0] + src[srcRow + kp]);
      }
    }
  }

  const out = new Float32Array(dstH * dstW);
  for (let dy = 0; dy < dstH; dy++) {
    const k = dy >> 1;
    const y0 = Math.min(h - 1, k) * dstW;
    const yp = reflectIdx(k + 1, h) * dstW;
    const outRow = dy * dstW;
    if ((dy & 1) === 0) {
      const ym = reflectIdx(k - 1, h) * dstW;
      for (let dx = 0; dx < dstW; dx++) {
        out[outRow + dx] = (horiz[ym + dx] + 6 * horiz[y0 + dx] + horiz[yp + dx]) * 0.125;
      }
    } else {
      for (let dx = 0; dx < dstW; dx++) {
        out[outRow + dx] = 0.5 * (horiz[y0 + dx] + horiz[yp + dx]);
      }
    }
  }
  return out;
}

export function buildGaussianPyramid(
  frame: Float32Array,
  width: number,
  height: number,
  levels: number,
): PyramidLevel[] {
  const effLevels = clampPyramidLevels(height, width, levels);
  const pyr: PyramidLevel[] = [{ data: new Float32Array(frame), width, height }];
  for (let l = 1; l < effLevels; l++) {
    const prev = pyr[l - 1];
    pyr.push(pyrDown(prev.data, prev.width, prev.height));
  }
  return pyr;
}

export function buildLaplacianPyramid(
  frame: Float32Array,
  width: number,
  height: number,
  levels: number,
): PyramidLevel[] {
  const gauss = buildGaussianPyramid(frame, width, height, levels);
  const lap: PyramidLevel[] = [];
  for (let l = 0; l < gauss.length - 1; l++) {
    const cur = gauss[l];
    const nxt = gauss[l + 1];
    const up = pyrUp(nxt.data, nxt.width, nxt.height, cur.width, cur.height);
    const diff = new Float32Array(cur.data.length);
    for (let i = 0; i < diff.length; i++) {
      diff[i] = cur.data[i] - up[i];
    }
    lap.push({ data: diff, width: cur.width, height: cur.height });
  }
  const last = gauss[gauss.length - 1];
  lap.push({ data: new Float32Array(last.data), width: last.width, height: last.height });
  return lap;
}

function buildLaplacianPyramid1(
  frame: Float32Array,
  width: number,
  height: number,
  levels: number,
): PyramidLevel[] {
  const effLevels = clampPyramidLevels(height, width, levels);
  const gauss: PyramidLevel[] = [{ data: new Float32Array(frame), width, height }];
  for (let l = 1; l < effLevels; l++) {
    const prev = gauss[l - 1];
    gauss.push(pyrDown1(prev.data, prev.width, prev.height));
  }

  const lap: PyramidLevel[] = [];
  for (let l = 0; l < gauss.length - 1; l++) {
    const cur = gauss[l];
    const nxt = gauss[l + 1];
    const up = pyrUp1(nxt.data, nxt.width, nxt.height, cur.width, cur.height);
    const diff = new Float32Array(cur.data.length);
    for (let i = 0; i < diff.length; i++) {
      diff[i] = cur.data[i] - up[i];
    }
    lap.push({ data: diff, width: cur.width, height: cur.height });
  }
  const last = gauss[gauss.length - 1];
  lap.push({ data: new Float32Array(last.data), width: last.width, height: last.height });
  return lap;
}

export function collapseLaplacianPyramid(pyramid: PyramidLevel[]): Float32Array {
  let img: Float32Array = new Float32Array(pyramid[pyramid.length - 1].data);
  let curW = pyramid[pyramid.length - 1].width;
  let curH = pyramid[pyramid.length - 1].height;

  for (let l = pyramid.length - 2; l >= 0; l--) {
    const lvl = pyramid[l];
    const up = pyrUp(img, curW, curH, lvl.width, lvl.height);
    for (let i = 0; i < up.length; i++) {
      up[i] += lvl.data[i];
    }
    img = up;
    curW = lvl.width;
    curH = lvl.height;
  }
  return img;
}

function collapseLaplacianPyramid1(pyramid: PyramidLevel[]): Float32Array {
  let img: Float32Array = new Float32Array(pyramid[pyramid.length - 1].data);
  let curW = pyramid[pyramid.length - 1].width;
  let curH = pyramid[pyramid.length - 1].height;

  for (let l = pyramid.length - 2; l >= 0; l--) {
    const lvl = pyramid[l];
    const up = pyrUp1(img, curW, curH, lvl.width, lvl.height);
    for (let i = 0; i < up.length; i++) {
      up[i] += lvl.data[i];
    }
    img = up;
    curW = lvl.width;
    curH = lvl.height;
  }
  return img;
}

export function upsampleLevelToShape(
  levelImg: Float32Array,
  shapes: Array<{ width: number; height: number }>,
): Float32Array {
  let img: Float32Array = new Float32Array(levelImg);
  let curW = shapes[shapes.length - 1].width;
  let curH = shapes[shapes.length - 1].height;
  for (let l = shapes.length - 2; l >= 0; l--) {
    const target = shapes[l];
    img = pyrUp(img, curW, curH, target.width, target.height);
    curW = target.width;
    curH = target.height;
  }
  return img;
}

// ---------- Cache-Friendly Detrended Temporal Bandpass Filters ----------

function fftRadix2(re: Float64Array, im: Float64Array, inverse: boolean): void {
  const n = re.length;
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    while (j & bit) {
      j ^= bit;
      bit >>= 1;
    }
    j ^= bit;
    if (i < j) {
      const tr = re[i];
      const ti = im[i];
      re[i] = re[j];
      im[i] = im[j];
      re[j] = tr;
      im[j] = ti;
    }
  }

  const sign = inverse ? 1 : -1;
  for (let len = 2; len <= n; len <<= 1) {
    const half = len >> 1;
    const angle = (sign * 2 * Math.PI) / len;
    const wLenR = Math.cos(angle);
    const wLenI = Math.sin(angle);
    for (let i = 0; i < n; i += len) {
      let wR = 1;
      let wI = 0;
      for (let j = 0; j < half; j++) {
        const uR = re[i + j];
        const uI = im[i + j];
        const vR = re[i + j + half] * wR - im[i + j + half] * wI;
        const vI = re[i + j + half] * wI + im[i + j + half] * wR;
        re[i + j] = uR + vR;
        im[i + j] = uI + vI;
        re[i + j + half] = uR - vR;
        im[i + j + half] = uI - vI;
        const nextR = wR * wLenR - wI * wLenI;
        wI = wR * wLenI + wI * wLenR;
        wR = nextR;
      }
    }
  }

  if (inverse) {
    const invN = 1 / n;
    for (let i = 0; i < n; i++) {
      re[i] *= invN;
      im[i] *= invN;
    }
  }
}

function detrendLinear(src: Float64Array, n: number): void {
  if (n < 2) return;
  let sumT = 0;
  let sumX = 0;
  let sumTT = 0;
  let sumTX = 0;
  for (let t = 0; t < n; t++) {
    const x = src[t];
    sumT += t;
    sumX += x;
    sumTT += t * t;
    sumTX += t * x;
  }
  const denom = n * sumTT - sumT * sumT;
  const slope = denom > 1e-9 ? (n * sumTX - sumT * sumX) / denom : 0;
  const intercept = (sumX - slope * sumT) / n;
  for (let t = 0; t < n; t++) {
    src[t] -= intercept + slope * t;
  }
}

function buildIdealSoftMask(nFft: number, fps: number, fLow: number, fHigh: number): Float64Array {
  const mask = new Float64Array(nFft);
  const binHz = fps / nFft;
  const transition = Math.max(binHz * 1.1, (fHigh - fLow) * 0.08);
  for (let k = 0; k < nFft; k++) {
    const bin = k <= nFft / 2 ? k : nFft - k;
    const freq = bin * binHz;
    if (freq >= fLow && freq <= fHigh) {
      mask[k] = 1.0;
    } else if (freq >= fLow - transition && freq < fLow) {
      const u = (freq - (fLow - transition)) / transition;
      mask[k] = 0.5 * (1 - Math.cos(Math.PI * u));
    } else if (freq > fHigh && freq <= fHigh + transition) {
      const u = (fHigh + transition - freq) / transition;
      mask[k] = 0.5 * (1 - Math.cos(Math.PI * u));
    }
  }
  return mask;
}

export function idealBandpassVolumeInPlace(
  frames: Float32Array[],
  fps: number,
  fLow: number,
  fHigh: number,
): Float32Array[] {
  const nFrames = frames.length;
  const nElems = frames[0].length;
  if (nFrames < 2) {
    for (let t = 0; t < nFrames; t++) frames[t].fill(0);
    return frames;
  }

  let nFft = 1;
  while (nFft < nFrames) nFft <<= 1;
  nFft = Math.max(64, nFft);

  const mask = buildIdealSoftMask(nFft, fps, fLow, fHigh);
  const tileSize = 256;
  const tileBuf = new Float32Array(tileSize * nFrames);
  const re = new Float64Array(nFft);
  const im = new Float64Array(nFft);

  for (let start = 0; start < nElems; start += tileSize) {
    const count = Math.min(tileSize, nElems - start);

    // Transpose tile [t][start + c] -> contiguous [c][t]
    for (let t = 0; t < nFrames; t++) {
      const fr = frames[t];
      for (let c = 0; c < count; c++) {
        tileBuf[c * nFrames + t] = fr[start + c];
      }
    }

    for (let c = 0; c < count; c++) {
      const rowOff = c * nFrames;
      re.fill(0);
      im.fill(0);
      for (let t = 0; t < nFrames; t++) {
        re[t] = tileBuf[rowOff + t];
      }
      detrendLinear(re, nFrames);

      fftRadix2(re, im, false);
      for (let k = 0; k < nFft; k++) {
        const w = mask[k];
        re[k] *= w;
        im[k] *= w;
      }
      fftRadix2(re, im, true);

      for (let t = 0; t < nFrames; t++) {
        tileBuf[rowOff + t] = re[t];
      }
    }

    for (let t = 0; t < nFrames; t++) {
      const fr = frames[t];
      for (let c = 0; c < count; c++) {
        fr[start + c] = tileBuf[c * nFrames + t];
      }
    }
  }
  return frames;
}

export function idealBandpassVolume(
  frames: Float32Array[],
  fps: number,
  fLow: number,
  fHigh: number,
): Float32Array[] {
  const cloned = frames.map((f) => new Float32Array(f));
  return idealBandpassVolumeInPlace(cloned, fps, fLow, fHigh);
}

interface BiquadSos {
  b0: number;
  b1: number;
  b2: number;
  a1: number;
  a2: number;
}

function designButterworthOrder2Bandpass(
  fps: number,
  fLow: number,
  fHigh: number,
): BiquadSos[] {
  const nyquist = 0.5 * fps;
  const lowC = Math.max(1e-4, Math.min(fLow, nyquist * 0.96));
  const highC = Math.max(lowC + 1e-4, Math.min(fHigh, nyquist * 0.99));

  const w1 = Math.tan((Math.PI * lowC) / fps);
  const w2 = Math.tan((Math.PI * highC) / fps);
  const bw = w2 - w1;
  const w0Sq = w1 * w2;

  const pr = -Math.SQRT1_2;
  const pi = Math.SQRT1_2;
  const bpr = bw * pr;
  const bpi = bw * pi;

  const dr = bpr * bpr - bpi * bpi - 4 * w0Sq;
  const di = 2 * bpr * bpi;
  const dMag = Math.hypot(dr, di);
  const sr = Math.sqrt(0.5 * (dMag + dr));
  const si = (di >= 0 ? 1 : -1) * Math.sqrt(0.5 * (dMag - dr));

  const sPoles: Array<[number, number]> = [
    [0.5 * (bpr + sr), 0.5 * (bpi + si)],
    [0.5 * (bpr - sr), 0.5 * (bpi - si)],
  ];

  const sections: BiquadSos[] = sPoles.map(([ar, ai]) => {
    const den = (1 - ar) * (1 - ar) + ai * ai;
    const zr = (1 - ar * ar - ai * ai) / den;
    const zi = (2 * ai) / den;
    return {
      b0: 1,
      b1: 0,
      b2: -1,
      a1: -2 * zr,
      a2: zr * zr + zi * zi,
    };
  });

  const omega0 = 2 * Math.atan(Math.sqrt(w0Sq));
  const c1 = Math.cos(omega0);
  const s1 = -Math.sin(omega0);
  const c2 = Math.cos(2 * omega0);
  const s2 = -Math.sin(2 * omega0);

  let magTotal = 1;
  for (const sec of sections) {
    const nr = sec.b0 + sec.b1 * c1 + sec.b2 * c2;
    const ni = sec.b1 * s1 + sec.b2 * s2;
    const dr0 = 1 + sec.a1 * c1 + sec.a2 * c2;
    const di0 = sec.a1 * s1 + sec.a2 * s2;
    magTotal *= Math.hypot(nr, ni) / Math.hypot(dr0, di0);
  }

  const gain = 1 / Math.max(1e-12, magTotal);
  sections[0].b0 *= gain;
  sections[0].b1 *= gain;
  sections[0].b2 *= gain;
  return sections;
}

function runSosFilter(sig: Float64Array, len: number, sections: BiquadSos[]): void {
  for (const s of sections) {
    const denom = 1 + s.a1 + s.a2;
    let z1 = 0;
    let z2 = 0;
    if (Math.abs(denom) > 1e-12) {
      const x0 = sig[0];
      const y0 = ((s.b0 + s.b1 + s.b2) / denom) * x0;
      z1 = (s.b1 + s.b2) * x0 - (s.a1 + s.a2) * y0;
      z2 = s.b2 * x0 - s.a2 * y0;
    }

    const { b0, b1, b2, a1, a2 } = s;
    for (let i = 0; i < len; i++) {
      const x = sig[i];
      const y = b0 * x + z1;
      z1 = b1 * x - a1 * y + z2;
      z2 = b2 * x - a2 * y;
      sig[i] = y;
    }
  }
}

export function butterworthBandpassVolumeInPlace(
  frames: Float32Array[],
  fps: number,
  fLow: number,
  fHigh: number,
): Float32Array[] {
  const nFrames = frames.length;
  const nElems = frames[0].length;
  if (nFrames < 6) {
    return idealBandpassVolumeInPlace(frames, fps, fLow, fHigh);
  }

  const sections = designButterworthOrder2Bandpass(fps, fLow, fHigh);
  const padLen = Math.min(nFrames - 1, 15);
  const totalLen = nFrames + 2 * padLen;
  const buf = new Float64Array(totalLen);

  const tileSize = 256;
  const tileBuf = new Float32Array(tileSize * nFrames);

  for (let start = 0; start < nElems; start += tileSize) {
    const count = Math.min(tileSize, nElems - start);

    for (let t = 0; t < nFrames; t++) {
      const fr = frames[t];
      for (let c = 0; c < count; c++) {
        tileBuf[c * nFrames + t] = fr[start + c];
      }
    }

    for (let c = 0; c < count; c++) {
      const rowOff = c * nFrames;
      const first = tileBuf[rowOff];
      const last = tileBuf[rowOff + nFrames - 1];

      for (let p = 0; p < padLen; p++) {
        buf[p] = 2 * first - tileBuf[rowOff + padLen - p];
      }
      for (let t = 0; t < nFrames; t++) {
        buf[padLen + t] = tileBuf[rowOff + t];
      }
      for (let p = 0; p < padLen; p++) {
        buf[padLen + nFrames + p] = 2 * last - tileBuf[rowOff + nFrames - 2 - p];
      }

      runSosFilter(buf, totalLen, sections);
      buf.reverse();
      runSosFilter(buf, totalLen, sections);
      buf.reverse();

      for (let t = 0; t < nFrames; t++) {
        tileBuf[rowOff + t] = buf[padLen + t];
      }
    }

    for (let t = 0; t < nFrames; t++) {
      const fr = frames[t];
      for (let c = 0; c < count; c++) {
        fr[start + c] = tileBuf[c * nFrames + t];
      }
    }
  }

  return frames;
}

export function butterworthBandpassVolume(
  frames: Float32Array[],
  fps: number,
  fLow: number,
  fHigh: number,
): Float32Array[] {
  const cloned = frames.map((f) => new Float32Array(f));
  return butterworthBandpassVolumeInPlace(cloned, fps, fLow, fHigh);
}

function applyTemporalFilterInPlace(
  frames: Float32Array[],
  fps: number,
  fLow: number,
  fHigh: number,
  filterType: 'butterworth' | 'ideal' | 'acceleration',
): Float32Array[] {
  if (filterType === 'acceleration') {
    return accelerationTemporalFilterInPlace(frames, fps, fLow, fHigh);
  }
  if (filterType === 'ideal') {
    return idealBandpassVolumeInPlace(frames, fps, fLow, fHigh);
  }
  return butterworthBandpassVolumeInPlace(frames, fps, fLow, fHigh);
}

export function accelerationTemporalFilterInPlace(
  frames: Float32Array[],
  fps: number,
  fLow: number,
  fHigh: number,
): Float32Array[] {
  const nFrames = frames.length;
  const nElems = frames[0]?.length ?? 0;
  if (nFrames < 5 || nElems === 0 || fps <= 0) {
    for (let t = 0; t < nFrames; t++) frames[t].fill(0);
    return frames;
  }

  const fMid = Math.sqrt(Math.max(1e-4, fLow) * Math.max(1e-4, fHigh));
  const sigmaT = Math.min(6.0, Math.max(0.9, (Math.SQRT2 * fps) / (2 * Math.PI * fMid)));
  const halfK = Math.min(Math.max(2, Math.floor(nFrames / 2) - 1), Math.max(3, Math.ceil(3 * sigmaT)));
  const kLen = 2 * halfK + 1;
  const kernel = new Float64Array(kLen);
  const sigma2 = sigmaT * sigmaT;

  let kMean = 0;
  for (let i = 0; i < kLen; i++) {
    const k = i - halfK;
    const g2 = ((k * k) / (sigma2 * sigma2) - 1 / sigma2) * Math.exp((-0.5 * k * k) / sigma2);
    kernel[i] = g2;
    kMean += g2;
  }
  kMean /= kLen;

  const omegaMid = (2 * Math.PI * fMid) / fps;
  let resp = 0;
  for (let i = 0; i < kLen; i++) {
    kernel[i] -= kMean;
    resp += kernel[i] * Math.cos(omegaMid * (i - halfK));
  }
  if (Math.abs(resp) < 1e-8) {
    for (let t = 0; t < nFrames; t++) frames[t].fill(0);
    return frames;
  }
  const kern32 = new Float32Array(kLen);
  for (let i = 0; i < kLen; i++) {
    kern32[i] = kernel[i] / resp;
  }

  const tileSize = 256;
  const tileBuf = new Float32Array(tileSize * nFrames);
  const convTmp = new Float32Array(nFrames);

  for (let start = 0; start < nElems; start += tileSize) {
    const count = Math.min(tileSize, nElems - start);
    for (let t = 0; t < nFrames; t++) {
      const fr = frames[t];
      for (let c = 0; c < count; c++) {
        tileBuf[c * nFrames + t] = fr[start + c];
      }
    }

    for (let c = 0; c < count; c++) {
      const rowOff = c * nFrames;
      for (let t = 0; t < nFrames; t++) {
        let acc = 0;
        for (let i = 0; i < kLen; i++) {
          const idx = reflectIdx(t + i - halfK, nFrames);
          acc += tileBuf[rowOff + idx] * kern32[i];
        }
        convTmp[t] = acc;
      }
      for (let t = 0; t < nFrames; t++) {
        tileBuf[rowOff + t] = convTmp[t];
      }
    }

    for (let t = 0; t < nFrames; t++) {
      const fr = frames[t];
      for (let c = 0; c < count; c++) {
        fr[start + c] = tileBuf[c * nFrames + t];
      }
    }
  }
  return frames;
}

// ---------- Riesz Phase-Based Motion Magnification (Wadhwa et al., 2014) ----------

function computeRieszPair(img: Float32Array, w: number, h: number): { r1: Float32Array; r2: Float32Array } {
  const r1 = new Float32Array(w * h);
  const r2 = new Float32Array(w * h);

  for (let y = 0; y < h; y++) {
    const row = y * w;
    const ym = Math.max(0, y - 1) * w;
    const yp = Math.min(h - 1, y + 1) * w;
    for (let x = 0; x < w; x++) {
      const xm = Math.max(0, x - 1);
      const xp = Math.min(w - 1, x + 1);
      r1[row + x] = 0.5 * (img[row + xp] - img[row + xm]);
      r2[row + x] = 0.5 * (img[yp + x] - img[ym + x]);
    }
  }
  return { r1, r2 };
}

function smoothWeighted3x3(
  val: Float32Array,
  weight: Float32Array,
  w: number,
  h: number,
): Float32Array {
  const tmpN = new Float32Array(w * h);
  const tmpD = new Float32Array(w * h);
  for (let y = 0; y < h; y++) {
    const row = y * w;
    for (let x = 0; x < w; x++) {
      const xm = Math.max(0, x - 1);
      const xp = Math.min(w - 1, x + 1);
      tmpN[row + x] = 0.25 * val[row + xm] * weight[row + xm] + 0.5 * val[row + x] * weight[row + x] + 0.25 * val[row + xp] * weight[row + xp];
      tmpD[row + x] = 0.25 * weight[row + xm] + 0.5 * weight[row + x] + 0.25 * weight[row + xp];
    }
  }

  const out = new Float32Array(w * h);
  for (let y = 0; y < h; y++) {
    const ym = Math.max(0, y - 1) * w;
    const y0 = y * w;
    const yp = Math.min(h - 1, y + 1) * w;
    for (let x = 0; x < w; x++) {
      const num = 0.25 * tmpN[ym + x] + 0.5 * tmpN[y0 + x] + 0.25 * tmpN[yp + x];
      const den = 0.25 * tmpD[ym + x] + 0.5 * tmpD[y0 + x] + 0.25 * tmpD[yp + x];
      out[y0 + x] = num / (den + 1e-6);
    }
  }
  return out;
}

export function directionalRieszWeight(
  r1: number,
  r2: number,
  targetAngleRad: number,
  sharpness = 2.0,
): number {
  const norm = Math.hypot(r1, r2);
  if (norm <= 1e-7) return 0;
  const cosDiff = Math.abs((r1 / norm) * Math.cos(targetAngleRad) + (r2 / norm) * Math.sin(targetAngleRad));
  return Math.pow(cosDiff, Math.max(1.0, Math.min(8.0, sharpness)));
}

function computeRieszMotionDeltaYiq(
  framesYiq: Float32Array[],
  width: number,
  height: number,
  fps: number,
  params: EVMParams,
): { deltaYiq: Float32Array[]; audioWaveform: number[] | null } {
  const nFrames = framesYiq.length;
  const levels = clampPyramidLevels(height, width, params.pyramid_levels);

  const yFrames = framesYiq.map((yiq) => {
    const y = new Float32Array(width * height);
    for (let p = 0; p < y.length; p++) y[p] = yiq[p * 3];
    return y;
  });

  const firstPyr = buildLaplacianPyramid1(yFrames[0], width, height, levels);
  const effLevels = firstPyr.length;
  const levelShapes = firstPyr.map((l) => ({ width: l.width, height: l.height }));

  const yPyrVolumes: Float32Array[][] = Array.from({ length: effLevels }, () => new Array(nFrames));
  for (let l = 0; l < effLevels; l++) {
    yPyrVolumes[l][0] = firstPyr[l].data;
  }
  for (let t = 1; t < nFrames; t++) {
    const pyrT = buildLaplacianPyramid1(yFrames[t], width, height, effLevels);
    for (let l = 0; l < effLevels; l++) {
      yPyrVolumes[l][t] = pyrT[l].data;
    }
  }

  const absAlpha = Math.abs(params.alpha);
  const signAlpha = params.alpha < 0 ? -1 : 1;
  const deltaParam = params.lambda_c / (8.0 * (1.0 + Math.max(0, absAlpha)));
  const lambdaMax = Math.hypot(width, height) / 3.0;

  let dirMode = params.directional_mode ?? 'omni';
  if (dirMode === 'omni' && params.motion_axis_deg !== undefined && params.motion_axis_deg !== null) {
    dirMode = 'custom';
  }
  const sharpness = Math.max(1, Math.min(8, params.directional_sharpness ?? 2.0));
  const customAxRad = ((params.motion_axis_deg ?? 0) * Math.PI) / 180;

  const audioAccum = new Float64Array(nFrames);
  let audioWeight = 0;

  for (let l = 0; l < effLevels - 1; l++) {
    const { width: lw, height: lh } = levelShapes[l];
    const nPix = lw * lh;
    const stepFromCoarsest = effLevels - 2 - l;
    const lambdaL = lambdaMax / Math.pow(2, stepFromCoarsest);
    const alphaEff =
      signAlpha *
      Math.min(
        absAlpha,
        Math.max(0, lambdaL / (8.0 * Math.max(1e-6, deltaParam)) - 1.0),
      );

    const lvlFrames = yPyrVolumes[l];
    if (Math.abs(alphaEff) <= 1e-6) {
      for (let t = 0; t < nFrames; t++) lvlFrames[t].fill(0);
      continue;
    }

    const r1Arr: Float32Array[] = new Array(nFrames);
    const r2Arr: Float32Array[] = new Array(nFrames);
    const ampArr: Float32Array[] = new Array(nFrames);
    const psi1Vol: Float32Array[] = Array.from({ length: nFrames }, () => new Float32Array(nPix));
    const psi2Vol: Float32Array[] = Array.from({ length: nFrames }, () => new Float32Array(nPix));

    let prevU0 = new Float32Array(nPix);
    let prevU1 = new Float32Array(nPix);
    let prevU2 = new Float32Array(nPix);

    for (let t = 0; t < nFrames; t++) {
      const img = lvlFrames[t];
      const { r1, r2 } = computeRieszPair(img, lw, lh);
      r1Arr[t] = r1;
      r2Arr[t] = r2;

      const amp = new Float32Array(nPix);
      const u0 = new Float32Array(nPix);
      const u1 = new Float32Array(nPix);
      const u2 = new Float32Array(nPix);

      for (let p = 0; p < nPix; p++) {
        const a = Math.sqrt(img[p] * img[p] + r1[p] * r1[p] + r2[p] * r2[p] + 1e-8);
        amp[p] = a;
        const invA = 1 / a;
        u0[p] = img[p] * invA;
        u1[p] = r1[p] * invA;
        u2[p] = r2[p] * invA;
      }
      ampArr[t] = amp;

      if (t > 0) {
        const prevPsi1 = psi1Vol[t - 1];
        const prevPsi2 = psi2Vol[t - 1];
        const curPsi1 = psi1Vol[t];
        const curPsi2 = psi2Vol[t];

        for (let p = 0; p < nPix; p++) {
          const dot = Math.min(1, Math.max(-1, u0[p] * prevU0[p] + u1[p] * prevU1[p] + u2[p] * prevU2[p]));
          const phi = Math.acos(dot);
          const qi = -u0[p] * prevU1[p] + u1[p] * prevU0[p];
          const qj = -u0[p] * prevU2[p] + u2[p] * prevU0[p];
          const qNorm = Math.hypot(qi, qj);
          if (qNorm > 1e-7) {
            const scalePhi = phi / qNorm;
            curPsi1[p] = prevPsi1[p] + qi * scalePhi;
            curPsi2[p] = prevPsi2[p] + qj * scalePhi;
          } else {
            curPsi1[p] = prevPsi1[p];
            curPsi2[p] = prevPsi2[p];
          }
        }
      }

      prevU0 = u0;
      prevU1 = u1;
      prevU2 = u2;
    }

    applyTemporalFilterInPlace(psi1Vol, fps, params.f_low, params.f_high, params.filter_type);
    applyTemporalFilterInPlace(psi2Vol, fps, params.f_low, params.f_high, params.filter_type);

    if (l === 0 || l === 1) {
      let a0Sum = 0;
      for (let p = 0; p < nPix; p++) a0Sum += ampArr[0][p];
      const wLvl = a0Sum / Math.max(1, nPix) + 1e-6;
      for (let t = 0; t < nFrames; t++) {
        const p1 = psi1Vol[t];
        const p2 = psi2Vol[t];
        const a = ampArr[t];
        let num = 0;
        let den = 1e-6;
        for (let p = 0; p < nPix; p++) {
          num += (p1[p] + 0.7 * p2[p]) * a[p];
          den += a[p];
        }
        audioAccum[t] += (num / den) * wLvl;
      }
      audioWeight += wLvl;
    }

    let ampSum = 0;
    let ampCnt = 0;
    for (let t = 0; t < nFrames; t++) {
      const a = ampArr[t];
      for (let p = 0; p < nPix; p += 4) {
        ampSum += a[p];
        ampCnt++;
      }
    }
    const avgAmp = ampCnt > 0 ? ampSum / ampCnt : 0.05;
    const noiseFloorSq = Math.pow(Math.min(0.015, Math.max(0.003, avgAmp * 0.15)), 2);
    const useNoiseGate = params.deblock_denoise !== false;
    const cxLvl = (lw - 1) * 0.5;
    const cyLvl = (lh - 1) * 0.5;
    const maxPhaseShift = 2.5;

    for (let t = 0; t < nFrames; t++) {
      const d1Smooth = smoothWeighted3x3(psi1Vol[t], ampArr[t], lw, lh);
      const d2Smooth = smoothWeighted3x3(psi2Vol[t], ampArr[t], lw, lh);
      const img = lvlFrames[t];
      const amp = ampArr[t];
      const r1 = r1Arr[t];
      const r2 = r2Arr[t];

      for (let p = 0; p < nPix; p++) {
        let d1 = d1Smooth[p] * alphaEff;
        let d2 = d2Smooth[p] * alphaEff;
        if (useNoiseGate) {
          const a2 = amp[p] * amp[p];
          const gate = a2 / (a2 + noiseFloorSq + 1e-8);
          d1 *= gate;
          d2 *= gate;
        }
        if (dirMode !== 'omni') {
          let targetAngle = customAxRad;
          if (dirMode === 'horizontal') targetAngle = 0;
          else if (dirMode === 'vertical') targetAngle = Math.PI * 0.5;
          else if (dirMode === 'radial') {
            const py = Math.floor(p / lw);
            const px = p - py * lw;
            targetAngle = Math.atan2(py - cyLvl, px - cxLvl);
          }
          if (dirMode === 'custom' && sharpness <= 2.01) {
            const c = Math.cos(targetAngle);
            const s = Math.sin(targetAngle);
            const proj = d1 * c + d2 * s;
            d1 = proj * c;
            d2 = proj * s;
          } else {
            const wDir = directionalRieszWeight(r1[p], r2[p], targetAngle, sharpness);
            d1 *= wDir;
            d2 *= wDir;
          }
        }
        let mag = Math.hypot(d1, d2);
        if (mag > maxPhaseShift) {
          const clampScale = maxPhaseShift / mag;
          d1 *= clampScale;
          d2 *= clampScale;
          mag = maxPhaseShift;
        }
        if (mag < 1e-6) {
          img[p] = 0;
        } else {
          const dirDot = (r1[p] * d1 + r2[p] * d2) / mag;
          const iMag = img[p] * Math.cos(mag) - dirDot * Math.sin(mag);
          img[p] = iMag - img[p];
        }
      }
    }
  }

  // Zero coarsest DC residual
  yPyrVolumes[effLevels - 1].forEach((arr) => arr.fill(0));

  const deltaYiq: Float32Array[] = new Array(nFrames);
  for (let t = 0; t < nFrames; t++) {
    const framePyr: PyramidLevel[] = yPyrVolumes.map((vol, l) => ({
      data: vol[t],
      width: levelShapes[l].width,
      height: levelShapes[l].height,
    }));
    const deltaY = collapseLaplacianPyramid1(framePyr);
    const yiqDelta = new Float32Array(width * height * 3);
    for (let p = 0; p < width * height; p++) {
      yiqDelta[p * 3] = deltaY[p];
    }
    deltaYiq[t] = yiqDelta;
  }

  const audioWaveform =
    audioWeight > 0
      ? Array.from(audioAccum, (v) => Number((v / audioWeight).toFixed(6)))
      : null;
  return { deltaYiq, audioWaveform };
}

// ---------- Pipeline Helpers, Signal Analysis & Auto-Detect ----------

export function scaleAndClampRoi(
  roi: [number, number, number, number] | null,
  origSize: [number, number],
  procSize: [number, number],
): [number, number, number, number] | null {
  if (!roi) return null;
  const [origW, origH] = origSize;
  const [procW, procH] = procSize;
  const sx = procW / Math.max(1, origW);
  const sy = procH / Math.max(1, origH);

  const x = Math.max(0, Math.min(procW - 8, Math.round(roi[0] * sx)));
  const y = Math.max(0, Math.min(procH - 8, Math.round(roi[1] * sy)));
  const w = Math.max(8, Math.min(procW - x, Math.round(roi[2] * sx)));
  const h = Math.max(8, Math.min(procH - y, Math.round(roi[3] * sy)));
  return [x, y, w, h];
}

function createFeatherMask(w: number, h: number, featherPx = 8): Float32Array {
  const f = Math.min(featherPx, Math.max(1, Math.floor(Math.min(w, h) / 4)));
  const wx = new Float32Array(w).fill(1);
  const wy = new Float32Array(h).fill(1);
  for (let i = 0; i < f; i++) {
    const val = i / f;
    wx[i] = val;
    wx[w - 1 - i] = val;
    wy[i] = val;
    wy[h - 1 - i] = val;
  }
  const mask = new Float32Array(w * h);
  for (let y = 0; y < h; y++) {
    const row = y * w;
    for (let x = 0; x < w; x++) {
      mask[row + x] = wy[y] * wx[x];
    }
  }
  return mask;
}

function createEllipticalForegroundFeatherMask(
  frame0Rgba: Uint8ClampedArray,
  frameW: number,
  frameH: number,
  roi: [number, number, number, number],
  featherPx = 8,
): Float32Array {
  const [, , rw, rh] = roi;
  const edgeMask = createFeatherMask(rw, rh, featherPx);
  const fgWeights = buildForegroundWeights(frame0Rgba, frameW, frameH, roi);
  const combined = new Float32Array(rw * rh);
  for (let i = 0; i < combined.length; i++) {
    combined[i] = edgeMask[i] * Math.min(1, fgWeights[i] * 1.35);
  }
  return combined;
}

function cropFloat3Roi(
  framesF3: Float32Array[],
  width: number,
  roi: [number, number, number, number],
): Float32Array[] {
  const [rx, ry, rw, rh] = roi;
  return framesF3.map((frame) => {
    const patch = new Float32Array(rw * rh * 3);
    for (let y = 0; y < rh; y++) {
      const srcStart = ((ry + y) * width + rx) * 3;
      patch.set(frame.subarray(srcStart, srcStart + rw * 3), y * rw * 3);
    }
    return patch;
  });
}

function computeColorDeltaYiq(
  framesYiq: Float32Array[],
  width: number,
  height: number,
  fps: number,
  params: EVMParams,
): Float32Array[] {
  const nFrames = framesYiq.length;
  const levels = clampPyramidLevels(height, width, params.pyramid_levels);
  const firstPyr = buildGaussianPyramid(framesYiq[0], width, height, levels);
  const shapes = firstPyr.map((lvl) => ({ width: lvl.width, height: lvl.height }));

  const coarsest: Float32Array[] = [firstPyr[firstPyr.length - 1].data];
  for (let t = 1; t < nFrames; t++) {
    const pyr = buildGaussianPyramid(framesYiq[t], width, height, levels);
    coarsest.push(pyr[pyr.length - 1].data);
  }

  applyTemporalFilterInPlace(coarsest, fps, params.f_low, params.f_high, params.filter_type);

  const alpha = params.alpha;
  const chrom = params.chrom_attenuation;
  for (let t = 0; t < nFrames; t++) {
    const arr = coarsest[t];
    for (let i = 0; i < arr.length; i += 3) {
      arr[i] *= alpha;
      arr[i + 1] *= alpha * chrom;
      arr[i + 2] *= alpha * chrom;
    }
  }

  return coarsest.map((lvl) => upsampleLevelToShape(lvl, shapes));
}

function computeLinearMotionDeltaYiq(
  framesYiq: Float32Array[],
  width: number,
  height: number,
  fps: number,
  params: EVMParams,
): Float32Array[] {
  const nFrames = framesYiq.length;
  const levels = clampPyramidLevels(height, width, params.pyramid_levels);

  const firstPyr = buildLaplacianPyramid(framesYiq[0], width, height, levels);
  const effLevels = firstPyr.length;
  const levelShapes = firstPyr.map((l) => ({ width: l.width, height: l.height }));

  const pyrVolumes: Float32Array[][] = Array.from({ length: effLevels }, () => new Array(nFrames));
  for (let l = 0; l < effLevels; l++) {
    pyrVolumes[l][0] = firstPyr[l].data;
  }
  for (let t = 1; t < nFrames; t++) {
    const pyrT = buildLaplacianPyramid(framesYiq[t], width, height, effLevels);
    for (let l = 0; l < effLevels; l++) {
      pyrVolumes[l][t] = pyrT[l].data;
    }
  }

  const absAlpha = Math.abs(params.alpha);
  const signAlpha = params.alpha < 0 ? -1 : 1;
  const deltaParam = params.lambda_c / (8.0 * (1.0 + absAlpha));
  const lambdaMax = Math.hypot(width, height) / 3.0;

  // Filter pyramid levels IN-PLACE (~45% lower peak RAM)
  for (let l = 0; l < effLevels - 1; l++) {
    const stepFromCoarsest = effLevels - 2 - l;
    const lambdaL = lambdaMax / Math.pow(2, stepFromCoarsest);
    const alphaMag = Math.min(
      absAlpha,
      Math.max(0, lambdaL / (8.0 * Math.max(1e-6, deltaParam)) - 1.0),
    );
    const alphaEff = alphaMag * signAlpha;

    if (Math.abs(alphaEff) <= 1e-6) {
      for (let t = 0; t < nFrames; t++) pyrVolumes[l][t].fill(0);
    } else {
      applyTemporalFilterInPlace(
        pyrVolumes[l],
        fps,
        params.f_low,
        params.f_high,
        params.filter_type,
      );
      const chromScale = alphaEff * params.chrom_attenuation;
      for (let t = 0; t < nFrames; t++) {
        const arr = pyrVolumes[l][t];
        for (let i = 0; i < arr.length; i += 3) {
          arr[i] *= alphaEff;
          arr[i + 1] *= chromScale;
          arr[i + 2] *= chromScale;
        }
      }
    }
  }

  for (let t = 0; t < nFrames; t++) pyrVolumes[effLevels - 1][t].fill(0);

  const deltaYiq: Float32Array[] = new Array(nFrames);
  for (let t = 0; t < nFrames; t++) {
    const framePyr: PyramidLevel[] = pyrVolumes.map((vol, l) => ({
      data: vol[t],
      width: levelShapes[l].width,
      height: levelShapes[l].height,
    }));
    deltaYiq[t] = collapseLaplacianPyramid(framePyr);
  }
  return deltaYiq;
}

function computeAccelerationDeltaYiq(
  framesYiq: Float32Array[],
  width: number,
  height: number,
  fps: number,
  params: EVMParams,
): Float32Array[] {
  const nFrames = framesYiq.length;
  const levels = clampPyramidLevels(height, width, params.pyramid_levels);

  const firstPyr = buildLaplacianPyramid(framesYiq[0], width, height, levels);
  const effLevels = firstPyr.length;
  const levelShapes = firstPyr.map((l) => ({ width: l.width, height: l.height }));

  const pyrVolumes: Float32Array[][] = Array.from({ length: effLevels }, () => new Array(nFrames));
  for (let l = 0; l < effLevels; l++) {
    pyrVolumes[l][0] = firstPyr[l].data;
  }
  for (let t = 1; t < nFrames; t++) {
    const pyrT = buildLaplacianPyramid(framesYiq[t], width, height, effLevels);
    for (let l = 0; l < effLevels; l++) {
      pyrVolumes[l][t] = pyrT[l].data;
    }
  }

  const absAlpha = Math.abs(params.alpha);
  const signAlpha = params.alpha < 0 ? -1 : 1;
  const deltaParam = params.lambda_c / (8.0 * (1.0 + absAlpha));
  const lambdaMax = Math.hypot(width, height) / 3.0;

  for (let l = 0; l < effLevels - 1; l++) {
    const stepFromCoarsest = effLevels - 2 - l;
    const lambdaL = lambdaMax / Math.pow(2, stepFromCoarsest);
    const alphaMag = Math.min(
      absAlpha,
      Math.max(0, lambdaL / (8.0 * Math.max(1e-6, deltaParam)) - 1.0),
    );
    const alphaEff = alphaMag * signAlpha;

    if (Math.abs(alphaEff) <= 1e-6) {
      for (let t = 0; t < nFrames; t++) pyrVolumes[l][t].fill(0);
    } else {
      accelerationTemporalFilterInPlace(pyrVolumes[l], fps, params.f_low, params.f_high);
      const chromScale = alphaEff * params.chrom_attenuation;
      for (let t = 0; t < nFrames; t++) {
        const arr = pyrVolumes[l][t];
        for (let i = 0; i < arr.length; i += 3) {
          arr[i] = Math.max(-0.45, Math.min(0.45, arr[i] * alphaEff));
          arr[i + 1] = Math.max(-0.45, Math.min(0.45, arr[i + 1] * chromScale));
          arr[i + 2] = Math.max(-0.45, Math.min(0.45, arr[i + 2] * chromScale));
        }
      }
    }
  }

  for (let t = 0; t < nFrames; t++) pyrVolumes[effLevels - 1][t].fill(0);

  const deltaYiq: Float32Array[] = new Array(nFrames);
  for (let t = 0; t < nFrames; t++) {
    const framePyr: PyramidLevel[] = pyrVolumes.map((vol, l) => ({
      data: vol[t],
      width: levelShapes[l].width,
      height: levelShapes[l].height,
    }));
    deltaYiq[t] = collapseLaplacianPyramid(framePyr);
  }
  return deltaYiq;
}

function deblockFloat3Yiq(
  framesYiq: Float32Array[],
  width: number,
  height: number,
): Float32Array[] {
  const sigmaInv2 = 1 / (2 * 0.045 * 0.045);
  return framesYiq.map((src) => {
    const out = new Float32Array(src);
    for (let y = 1; y < height - 1; y++) {
      for (let x = 1; x < width - 1; x++) {
        const cIdx = (y * width + x) * 3;
        const yc = src[cIdx];
        let sumY = 0;
        let sumW = 0;
        for (let dy = -1; dy <= 1; dy++) {
          const rOff = (y + dy) * width;
          for (let dx = -1; dx <= 1; dx++) {
            const idx = (rOff + x + dx) * 3;
            const yv = src[idx];
            const diff = yv - yc;
            const sw = dx === 0 && dy === 0 ? 1.0 : dx === 0 || dy === 0 ? 0.65 : 0.4;
            const w = sw * Math.exp(-(diff * diff) * sigmaInv2);
            sumY += yv * w;
            sumW += w;
          }
        }
        out[cIdx] = sumY / Math.max(1e-6, sumW);
      }
    }
    return out;
  });
}

function medianSorted(sorted: Float64Array): number {
  const n = sorted.length;
  if (n === 0) return 0;
  const mid = n >> 1;
  return n % 2 === 1 ? sorted[mid] : 0.5 * (sorted[mid - 1] + sorted[mid]);
}

function medianOf(arr: Float64Array): number {
  const copy = new Float64Array(arr);
  copy.sort();
  return medianSorted(copy);
}

function analyzeAndCleanFramesFloat3(
  fullFramesRgbF3: Float32Array[],
  width: number,
  height: number,
  roi: [number, number, number, number] | null,
  fps: number,
  refIdx: number,
  mseBefore: number | null,
  mseAfter: number | null,
  reductionPct: number | null,
  params: EVMParams,
): {
  cleanedFramesRgbF3: Float32Array[];
  frameEnvelope: Float32Array;
  qualityScore: number;
  flaggedFrames: number[];
  warnings: QualityWarning[];
} {
  const nFrames = fullFramesRgbF3.length;
  const frameEnvelope = new Float32Array(nFrames).fill(1);
  const warnings: QualityWarning[] = [];

  if (nFrames < 3) {
    return {
      cleanedFramesRgbF3: fullFramesRgbF3.map((f) => new Float32Array(f)),
      frameEnvelope,
      qualityScore: 100,
      flaggedFrames: [],
      warnings,
    };
  }

  const rx = roi ? roi[0] : Math.floor(width * 0.25);
  const ry = roi ? roi[1] : Math.floor(height * 0.25);
  const rw = roi ? roi[2] : Math.max(4, Math.floor(width * 0.5));
  const rh = roi ? roi[3] : Math.max(4, Math.floor(height * 0.5));

  const lumaMeans = new Float64Array(nFrames);
  const sharpness = new Float64Array(nFrames);
  const residuals = new Float64Array(nFrames);

  let prevGray: Float32Array | null = null;
  const evalW = Math.max(1, rw);
  const evalH = Math.max(1, rh);
  const grayScratch = new Float32Array(evalW * evalH);

  for (let t = 0; t < nFrames; t++) {
    const fr = fullFramesRgbF3[t];
    let lSum = 0;
    for (let ly = 0; ly < evalH; ly++) {
      const fy = Math.min(height - 1, ry + ly);
      const rowOff = fy * width;
      for (let lx = 0; lx < evalW; lx++) {
        const fx = Math.min(width - 1, rx + lx);
        const o = (rowOff + fx) * 3;
        const g = 0.299 * fr[o] + 0.587 * fr[o + 1] + 0.114 * fr[o + 2];
        grayScratch[ly * evalW + lx] = g;
        lSum += g;
      }
    }
    lumaMeans[t] = lSum / (evalW * evalH);

    // Laplacian variance for sharpness
    let lapSum = 0;
    let lapSqSum = 0;
    let lapCnt = 0;
    for (let ly = 1; ly < evalH - 1; ly += 2) {
      for (let lx = 1; lx < evalW - 1; lx += 2) {
        const idx = ly * evalW + lx;
        const lap =
          grayScratch[idx - evalW] +
          grayScratch[idx + evalW] +
          grayScratch[idx - 1] +
          grayScratch[idx + 1] -
          4 * grayScratch[idx];
        lapSum += lap;
        lapSqSum += lap * lap;
        lapCnt++;
      }
    }
    if (lapCnt > 0) {
      const meanLap = lapSum / lapCnt;
      sharpness[t] = Math.max(0, lapSqSum / lapCnt - meanLap * meanLap);
    }

    if (prevGray) {
      let madDiff = 0;
      for (let i = 0; i < grayScratch.length; i++) {
        madDiff += Math.abs(grayScratch[i] - prevGray[i]);
      }
      residuals[t] = madDiff / grayScratch.length;
    } else {
      prevGray = new Float32Array(grayScratch.length);
    }
    prevGray.set(grayScratch);
  }
  if (nFrames > 1) residuals[0] = residuals[1];

  const medSharp = medianOf(sharpness);
  const medRes = medianOf(residuals);
  const madRes = medianOf(residuals.map((v) => Math.abs(v - medRes)));
  const medLuma = medianOf(lumaMeans);
  const madLuma = medianOf(lumaMeans.map((v) => Math.abs(v - medLuma)));

  const resThresh = medRes + Math.max(0.06, 5.0 * madRes);
  const lumaThresh = Math.max(0.10, 5.0 * madLuma);
  const sharpThresh = medSharp > 1e-6 ? medSharp * 0.4 : -1;

  const flagged = new Uint8Array(nFrames);
  let lumaJumpCount = 0;
  for (let t = 0; t < nFrames; t++) {
    if (t === refIdx) continue;
    const isBlur = sharpThresh > 0 && sharpness[t] < sharpThresh;
    const isSpike = residuals[t] > resThresh;
    const isLumaJump = Math.abs(lumaMeans[t] - medLuma) > lumaThresh;
    if (isLumaJump) lumaJumpCount++;
    if (isBlur || isSpike || isLumaJump) {
      flagged[t] = 1;
    }
  }

  let flaggedCount = 0;
  for (let t = 0; t < nFrames; t++) flaggedCount += flagged[t];
  const maxAllowed = Math.max(1, Math.floor(0.35 * nFrames));
  if (flaggedCount > maxAllowed) {
    const scored = Array.from({ length: nFrames }, (_, t) => ({
      t,
      s:
        t === refIdx
          ? -1e9
          : Math.max(
              (residuals[t] - medRes) / Math.max(1e-4, madRes),
              (medSharp - sharpness[t]) / Math.max(1e-5, medSharp),
            ),
    }));
    scored.sort((a, b) => b.s - a.s);
    flagged.fill(0);
    for (let i = 0; i < maxAllowed; i++) {
      if (scored[i].t !== refIdx && scored[i].s > 1) flagged[scored[i].t] = 1;
    }
  }

  const flaggedFrames: number[] = [];
  for (let t = 0; t < nFrames; t++) {
    if (flagged[t]) flaggedFrames.push(t);
  }

  const cleanedFramesRgbF3 = fullFramesRgbF3.map((f) => new Float32Array(f));
  const rejectOutliers = params.reject_outlier_frames !== false;

  if (rejectOutliers && flaggedFrames.length > 0) {
    let t = 0;
    while (t < nFrames) {
      if (!flagged[t]) {
        t++;
        continue;
      }
      const start = t;
      while (t < nFrames && flagged[t]) t++;
      const end = t - 1;
      const runLen = end - start + 1;
      const left = start > 0 && !flagged[start - 1] ? start - 1 : -1;
      const right = end + 1 < nFrames && !flagged[end + 1] ? end + 1 : -1;

      if (runLen <= 3 && left >= 0 && right >= 0) {
        const fL = fullFramesRgbF3[left];
        const fR = fullFramesRgbF3[right];
        for (let k = start; k <= end; k++) {
          const wr = (k - left) / (right - left);
          const wl = 1 - wr;
          const dst = cleanedFramesRgbF3[k];
          for (let i = 0; i < dst.length; i++) {
            dst[i] = wl * fL[i] + wr * fR[i];
          }
        }
      } else if (runLen <= 3 && (left >= 0 || right >= 0)) {
        const src = fullFramesRgbF3[left >= 0 ? left : right];
        for (let k = start; k <= end; k++) {
          cleanedFramesRgbF3[k].set(src);
        }
      }
    }

    for (const idx of flaggedFrames) {
      frameEnvelope[idx] = 0;
      if (idx - 1 >= 0) frameEnvelope[idx - 1] = Math.min(frameEnvelope[idx - 1], 0.45);
      if (idx + 1 < nFrames) frameEnvelope[idx + 1] = Math.min(frameEnvelope[idx + 1], 0.45);
    }
  }

  let score = 100;
  if (medLuma < 0.16) {
    score -= 14;
    warnings.push({
      severity: 'warning',
      code: 'low_light',
      message: 'Clip is dark — sensor noise may amplify; increase light or enable Torch.',
    });
  }
  if (flaggedFrames.length > 0) {
    score -= Math.min(28, 6 * flaggedFrames.length);
    warnings.push({
      severity: 'warning',
      code: 'outlier_frames',
      message: `Detected ${flaggedFrames.length} blurred/glitched frame(s) (interpolated & gated).`,
    });
  }
  if (lumaJumpCount >= 2 || madLuma > 0.035) {
    score -= 10;
    warnings.push({
      severity: 'info',
      code: 'exposure_flicker',
      message: 'Auto-exposure or lighting flicker detected across clip.',
    });
  }
  if (params.stabilize && mseBefore !== null && mseAfter !== null) {
    if (mseBefore > 300) {
      score -= 8;
      warnings.push({
        severity: 'info',
        code: 'high_shake',
        message: 'Strong camera/target shake detected; stabilization worked hard.',
      });
    }
    if (reductionPct !== null && reductionPct < 45 && mseAfter > 30) {
      score -= 16;
      warnings.push({
        severity: 'warning',
        code: 'tracking_slip',
        message:
          'Stabilization reduction is low (<45%); try another Anchor Frame or Acceleration mode.',
      });
    }
  }
  if (params.f_high >= 0.42 * fps) {
    score -= 6;
    warnings.push({
      severity: 'info',
      code: 'nyquist_near',
      message: `High Hz (${params.f_high.toFixed(1)} Hz) is near Nyquist (${(0.5 * fps).toFixed(1)} Hz).`,
    });
  }

  return {
    cleanedFramesRgbF3,
    frameEnvelope,
    qualityScore: Math.max(15, Math.min(100, Math.round(score))),
    flaggedFrames,
    warnings,
  };
}

function computeSkinMaskRgbFloat3(rgbFrame: Float32Array, width: number, height: number): {
  mask: Uint8Array;
  pct: number;
} {
  const nPix = width * height;
  const mask = new Uint8Array(nPix);
  let skinCount = 0;
  for (let p = 0; p < nPix; p++) {
    const o = p * 3;
    const r = Math.min(255, Math.max(0, rgbFrame[o] * 255));
    const g = Math.min(255, Math.max(0, rgbFrame[o + 1] * 255));
    const b = Math.min(255, Math.max(0, rgbFrame[o + 2] * 255));
    const y = 0.299 * r + 0.587 * g + 0.114 * b;
    const cb = 128 - 0.168736 * r - 0.331264 * g + 0.5 * b;
    const cr = 128 + 0.5 * r - 0.418688 * g - 0.081312 * b;
    if (y > 30 && cb >= 77 && cb <= 127 && cr >= 133 && cr <= 173) {
      mask[p] = 1;
      skinCount++;
    }
  }
  return { mask, pct: nPix > 0 ? (skinCount / nPix) * 100 : 0 };
}

export function extractPOS(
  meanR: Float64Array | number[],
  meanG: Float64Array | number[],
  meanB: Float64Array | number[],
  fps: number,
): Float64Array {
  const n = meanR.length;
  const out = new Float64Array(n);
  if (n < 4) return out;

  const winLen = Math.max(8, Math.min(n, Math.round(1.6 * fps)));
  const counts = new Float64Array(n);
  const s1 = new Float64Array(winLen);
  const s2 = new Float64Array(winLen);

  for (let start = 0; start <= Math.max(0, n - winLen); start++) {
    const end = Math.min(n, start + winLen);
    const len = end - start;
    let sumR = 0;
    let sumG = 0;
    let sumB = 0;
    for (let k = 0; k < len; k++) {
      sumR += meanR[start + k];
      sumG += meanG[start + k];
      sumB += meanB[start + k];
    }
    const avgR = Math.max(1e-6, sumR / len);
    const avgG = Math.max(1e-6, sumG / len);
    const avgB = Math.max(1e-6, sumB / len);

    let m1 = 0;
    let m2 = 0;
    for (let k = 0; k < len; k++) {
      const rn = meanR[start + k] / avgR - 1;
      const gn = meanG[start + k] / avgG - 1;
      const bn = meanB[start + k] / avgB - 1;
      s1[k] = gn - bn;
      s2[k] = gn + bn - 2 * rn;
      m1 += s1[k];
      m2 += s2[k];
    }
    m1 /= len;
    m2 /= len;
    let v1 = 0;
    let v2 = 0;
    for (let k = 0; k < len; k++) {
      const d1 = s1[k] - m1;
      const d2 = s2[k] - m2;
      v1 += d1 * d1;
      v2 += d2 * d2;
    }
    const std1 = Math.sqrt(v1 / len);
    const std2 = Math.sqrt(v2 / len);

    let meanP = 0;
    const pArr = new Float64Array(len);
    for (let k = 0; k < len; k++) {
      let val: number;
      if (std1 <= 0.05 * std2 && std2 > 1e-7) {
        val = -s2[k];
      } else if (std2 > 1e-8) {
        val = s1[k] + (std1 / std2) * s2[k];
      } else {
        val = s1[k];
      }
      pArr[k] = val;
      meanP += val;
    }
    meanP /= len;

    for (let k = 0; k < len; k++) {
      const w = 0.54 - 0.46 * Math.cos((2 * Math.PI * k) / Math.max(1, len - 1));
      out[start + k] += (pArr[k] - meanP) * w;
      counts[start + k] += w;
    }
  }

  for (let t = 0; t < n; t++) {
    out[t] /= Math.max(1, counts[t]);
  }
  return out;
}

function extractRppg1D(
  meanR: Float64Array,
  meanG: Float64Array,
  meanB: Float64Array,
  fps: number,
  method: 'pos' | 'chrom' | 'yiq',
): Float64Array {
  const n = meanR.length;
  if (method === 'pos') {
    return extractPOS(meanR, meanG, meanB, fps);
  }
  const out = new Float64Array(n);
  if (n < 4) return out;

  if (method === 'yiq') {
    for (let t = 0; t < n; t++) {
      out[t] = 0.596 * meanR[t] - 0.274 * meanG[t] - 0.322 * meanB[t];
    }
    return out;
  }

  const winLen = Math.max(8, Math.min(n, Math.round(1.6 * fps)));
  const counts = new Float64Array(n);
  const s1 = new Float64Array(winLen);
  const s2 = new Float64Array(winLen);

  for (let start = 0; start <= Math.max(0, n - winLen); start++) {
    const end = Math.min(n, start + winLen);
    const len = end - start;
    let sumR = 0;
    let sumG = 0;
    let sumB = 0;
    for (let k = 0; k < len; k++) {
      sumR += meanR[start + k];
      sumG += meanG[start + k];
      sumB += meanB[start + k];
    }
    const avgR = Math.max(1e-6, sumR / len);
    const avgG = Math.max(1e-6, sumG / len);
    const avgB = Math.max(1e-6, sumB / len);

    let m1 = 0;
    let m2 = 0;
    for (let k = 0; k < len; k++) {
      const rn = meanR[start + k] / avgR - 1;
      const gn = meanG[start + k] / avgG - 1;
      const bn = meanB[start + k] / avgB - 1;
      s1[k] = 3 * rn - 2 * gn;
      s2[k] = 1.5 * rn + gn - 1.5 * bn;
      m1 += s1[k];
      m2 += s2[k];
    }
    m1 /= len;
    m2 /= len;
    let v1 = 0;
    let v2 = 0;
    for (let k = 0; k < len; k++) {
      const d1 = s1[k] - m1;
      const d2 = s2[k] - m2;
      v1 += d1 * d1;
      v2 += d2 * d2;
    }
    const std1 = Math.sqrt(v1 / len);
    const std2 = Math.sqrt(v2 / len);

    let meanP = 0;
    const pArr = new Float64Array(len);
    const alphaP = std2 > 1e-8 ? std1 / std2 : 0;
    for (let k = 0; k < len; k++) {
      const val = s1[k] - alphaP * s2[k];
      pArr[k] = val;
      meanP += val;
    }
    meanP /= len;

    for (let k = 0; k < len; k++) {
      const w = 0.54 - 0.46 * Math.cos((2 * Math.PI * k) / Math.max(1, len - 1));
      out[start + k] += (pArr[k] - meanP) * w;
      counts[start + k] += w;
    }
  }

  for (let t = 0; t < n; t++) {
    out[t] /= Math.max(1, counts[t]);
  }
  return out;
}

export function scaleCalibration(
  pxValue: number,
  calibration: ScaleCalibration | null | undefined,
): { value: number; unit: string } {
  if (!calibration || calibration.px_distance <= 1e-3 || calibration.real_mm <= 0) {
    return { value: pxValue, unit: 'px' };
  }
  const mm = (pxValue / calibration.px_distance) * calibration.real_mm;
  const unit = calibration.unit ?? 'mm';
  switch (unit) {
    case 'um':
      return { value: mm * 1000, unit: 'um' };
    case 'cm':
      return { value: mm * 0.1, unit: 'cm' };
    case 'in':
      return { value: mm / 25.4, unit: 'in' };
    case 'mils':
      return { value: (mm / 25.4) * 1000, unit: 'mils' };
    case 'mm':
    default:
      return { value: mm, unit: 'mm' };
  }
}

export function resampleVFR(
  values: number[],
  timestamps: number[],
  targetFps?: number,
): { values: number[]; times: number[]; fps: number; resampled: boolean } {
  const n = values.length;
  if (n < 4 || timestamps.length !== n) {
    const fpsOut = targetFps && targetFps > 0 ? targetFps : 30;
    return {
      values: [...values],
      times: Array.from({ length: n }, (_, i) => i / fpsOut),
      fps: fpsOut,
      resampled: false,
    };
  }
  const dts: number[] = [];
  for (let i = 1; i < n; i++) {
    const dt = timestamps[i] - timestamps[i - 1];
    if (Number.isFinite(dt) && dt > 1e-5) dts.push(dt);
  }
  if (dts.length < 2) {
    const fpsOut = targetFps && targetFps > 0 ? targetFps : 30;
    return {
      values: [...values],
      times: Array.from({ length: n }, (_, i) => i / fpsOut),
      fps: fpsOut,
      resampled: false,
    };
  }
  const sorted = [...dts].sort((a, b) => a - b);
  const medDt = sorted[Math.floor(sorted.length / 2)];
  const meanDt = dts.reduce((a, b) => a + b, 0) / dts.length;
  const stdDt = Math.sqrt(dts.reduce((acc, d) => acc + (d - meanDt) * (d - meanDt), 0) / dts.length);
  const jitterRatio = meanDt > 0 ? stdDt / meanDt : 0;
  const effFps = targetFps && targetFps > 0 ? targetFps : 1 / Math.max(1e-4, medDt);

  if (jitterRatio <= 0.02) {
    return {
      values: [...values],
      times: timestamps.map((t) => t - timestamps[0]),
      fps: effFps,
      resampled: false,
    };
  }

  const t0 = timestamps[0];
  const duration = timestamps[n - 1] - t0;
  if (duration <= 1e-4) {
    return {
      values: [...values],
      times: Array.from({ length: n }, (_, i) => i / effFps),
      fps: effFps,
      resampled: false,
    };
  }

  const m = Math.max(4, Math.min(2000, Math.round(duration * effFps) + 1));
  const outVals: number[] = new Array(m);
  const outTimes: number[] = new Array(m);
  let cursor = 0;
  for (let j = 0; j < m; j++) {
    const tQuery = t0 + (j / Math.max(1, m - 1)) * duration;
    outTimes[j] = tQuery - t0;
    while (cursor < n - 2 && timestamps[cursor + 1] < tQuery) {
      cursor++;
    }
    const ta = timestamps[cursor];
    const tb = timestamps[cursor + 1];
    const alphaT = tb > ta ? Math.min(1, Math.max(0, (tQuery - ta) / (tb - ta))) : 0;
    outVals[j] = values[cursor] * (1 - alphaT) + values[cursor + 1] * alphaT;
  }
  return { values: outVals, times: outTimes, fps: effFps, resampled: true };
}

export function computeWelchPSD(
  signal: number[],
  fs: number,
  segmentLen?: number,
  overlap = 0.5,
): { freqs: number[]; magnitudes: number[] } {
  const n = signal.length;
  if (n < 6 || fs <= 0) return { freqs: [], magnitudes: [] };

  const segLen = Math.max(
    8,
    Math.min(n, segmentLen ?? Math.min(n, Math.max(16, Math.round(Math.min(n * 0.6, Math.max(16, fs * 2.5)))))),
  );
  const step = Math.max(1, Math.round(segLen * (1 - Math.min(0.85, Math.max(0, overlap)))));

  let nFft = 128;
  while (nFft < segLen * 2) nFft <<= 1;

  const hann = new Float64Array(segLen);
  let winEnergy = 0;
  for (let i = 0; i < segLen; i++) {
    const w = 0.5 * (1 - Math.cos((2 * Math.PI * i) / Math.max(1, segLen - 1)));
    hann[i] = w;
    winEnergy += w * w;
  }
  const scaleNorm = Math.max(1e-12, fs * winEnergy);

  const re = new Float64Array(nFft);
  const im = new Float64Array(nFft);
  const psd = new Float64Array(nFft / 2 + 1);
  let nSegs = 0;

  for (let start = 0; start <= Math.max(0, n - segLen); start += step) {
    let mean = 0;
    for (let i = 0; i < segLen; i++) mean += signal[start + i];
    mean /= segLen;
    re.fill(0);
    im.fill(0);
    for (let i = 0; i < segLen; i++) {
      re[i] = (signal[start + i] - mean) * hann[i];
    }
    fftRadix2(re, im, false);
    for (let k = 1; k <= nFft / 2; k++) {
      const p = (re[k] * re[k] + im[k] * im[k]) / scaleNorm;
      psd[k] += k < nFft / 2 ? p * 2 : p;
    }
    nSegs++;
  }
  if (nSegs === 0) {
    let mean = 0;
    for (let i = 0; i < n; i++) mean += signal[i];
    mean /= n;
    re.fill(0);
    im.fill(0);
    for (let i = 0; i < n; i++) {
      const w = 0.5 * (1 - Math.cos((2 * Math.PI * i) / Math.max(1, n - 1)));
      re[i] = (signal[i] - mean) * w;
    }
    fftRadix2(re, im, false);
    for (let k = 1; k <= nFft / 2; k++) {
      psd[k] = Math.hypot(re[k], im[k]);
    }
    nSegs = 1;
  }

  const freqs: number[] = [];
  const magnitudes: number[] = [];
  for (let k = 1; k <= nFft / 2; k++) {
    const f = (k * fs) / nFft;
    freqs.push(Number(f.toFixed(3)));
    magnitudes.push(Number(Math.sqrt(psd[k] / nSegs).toFixed(5)));
  }
  return { freqs, magnitudes };
}

export function computeSTFT(
  waveform: number[],
  fps: number,
  fHigh: number,
  maxFreqShow: number,
  winLenOverride?: number,
): SpectrogramData | null {
  const n = waveform.length;
  if (n < 12 || fps <= 0) return null;

  let winLen = Math.max(12, Math.min(n, winLenOverride ?? Math.round(1.25 * fps)));
  if (winLen % 2 === 1 && winLen > 12) winLen--;
  const hop = Math.max(1, Math.floor(winLen * 0.25)); // 75% overlap
  const starts: number[] = [];
  if (n <= winLen) {
    starts.push(0);
  } else {
    for (let s = 0; s <= n - winLen; s += hop) {
      starts.push(s);
    }
    if (starts[starts.length - 1] < n - winLen) {
      starts.push(n - winLen);
    }
    if (starts.length > 48) {
      const stride = Math.ceil(starts.length / 48);
      const down: number[] = [];
      for (let i = 0; i < starts.length; i += stride) down.push(starts[i]);
      if (down[down.length - 1] !== starts[starts.length - 1]) {
        down.push(starts[starts.length - 1]);
      }
      starts.length = 0;
      starts.push(...down);
    }
  }

  let nFft = 128;
  while (nFft < winLen * 2) nFft <<= 1;
  const fLimit = Math.min(maxFreqShow, Math.max(fHigh * 1.4, 6.0));
  const freqIndices: number[] = [];
  const freqs: number[] = [];
  for (let k = 1; k <= nFft / 2; k++) {
    const f = (k * fps) / nFft;
    if (f > fLimit) break;
    freqIndices.push(k);
    freqs.push(Number(f.toFixed(3)));
  }
  if (freqs.length === 0) return null;

  const hann = new Float64Array(winLen);
  for (let i = 0; i < winLen; i++) {
    hann[i] = 0.5 * (1 - Math.cos((2 * Math.PI * i) / Math.max(1, winLen - 1)));
  }

  const re = new Float64Array(nFft);
  const im = new Float64Array(nFft);
  const cols: number[][] = [];
  const times: number[] = [];
  let maxPower = 1e-12;

  for (const s of starts) {
    let segMean = 0;
    for (let i = 0; i < winLen; i++) segMean += waveform[s + i];
    segMean /= winLen;
    re.fill(0);
    im.fill(0);
    for (let i = 0; i < winLen; i++) {
      re[i] = (waveform[s + i] - segMean) * hann[i];
    }
    fftRadix2(re, im, false);
    const col = freqIndices.map((k) => {
      const m = Math.hypot(re[k], im[k]);
      if (m > maxPower) maxPower = m;
      return m;
    });
    cols.push(col);
    times.push(Number(((s + 0.5 * (winLen - 1)) / fps).toFixed(3)));
  }

  const power: number[][] = freqIndices.map((_, fIdx) =>
    cols.map((col) => Number((col[fIdx] / maxPower).toFixed(4))),
  );
  return { times, freqs, power };
}

const PROBE_COLORS = ['#3b82f6', '#f59e0b', '#10b981', '#ec4899', '#8b5cf6', '#06b6d4'];

function trackProbeDisplacementLkFloat3(
  stabRgbF3: Float32Array[],
  width: number,
  height: number,
  px: number,
  py: number,
  refIdx: number,
): { ux: Float64Array; uy: Float64Array } {
  const nFrames = stabRgbF3.length;
  const ux = new Float64Array(nFrames);
  const uy = new Float64Array(nFrames);
  if (nFrames < 2 || width < 15 || height < 15) return { ux, uy };

  const cx = Math.min(width - 7, Math.max(6, Math.round(px)));
  const cy = Math.min(height - 7, Math.max(6, Math.round(py)));
  const half = 5;
  const pW = 2 * half + 1;
  const pLen = pW * pW;

  const grays = stabRgbF3.map((fr) => {
    const g = new Float32Array(width * height);
    for (let p = 0; p < width * height; p++) {
      const o = p * 3;
      g[p] = 0.299 * fr[o] + 0.587 * fr[o + 1] + 0.114 * fr[o + 2];
    }
    return g;
  });

  const gRef = grays[refIdx];
  const patchRef = new Float32Array(pLen);
  const ixArr = new Float32Array(pLen);
  const iyArr = new Float32Array(pLen);

  let h00 = 1e-4;
  let h01 = 0;
  let h11 = 1e-4;
  for (let dy = -half; dy <= half; dy++) {
    for (let dx = -half; dx <= half; dx++) {
      const idx = (cy + dy) * width + (cx + dx);
      const k = (dy + half) * pW + (dx + half);
      patchRef[k] = gRef[idx];
      const ix = 0.5 * (gRef[idx + 1] - gRef[idx - 1]);
      const iy = 0.5 * (gRef[idx + width] - gRef[idx - width]);
      ixArr[k] = ix;
      iyArr[k] = iy;
      h00 += ix * ix;
      h01 += ix * iy;
      h11 += iy * iy;
    }
  }
  const det = h00 * h11 - h01 * h01;
  if (Math.abs(det) < 1e-8) return { ux, uy };

  const errs = new Float32Array(pLen);
  for (let t = 0; t < nFrames; t++) {
    if (t === refIdx) continue;
    const gt = grays[t];
    let dxEst = 0;
    let dyEst = 0;
    for (let iter = 0; iter < 5; iter++) {
      let sumErr = 0;
      for (let pyOff = -half; pyOff <= half; pyOff++) {
        for (let pxOff = -half; pxOff <= half; pxOff++) {
          const k = (pyOff + half) * pW + (pxOff + half);
          const wx = Math.min(width - 1.001, Math.max(0, cx + pxOff + dxEst));
          const wy = Math.min(height - 1.001, Math.max(0, cy + pyOff + dyEst));
          const x0 = Math.floor(wx);
          const y0 = Math.floor(wy);
          const fx = wx - x0;
          const fy = wy - y0;
          const o = y0 * width + x0;
          const val =
            (1 - fx) * (1 - fy) * gt[o] +
            fx * (1 - fy) * gt[o + 1] +
            (1 - fx) * fy * gt[o + width] +
            fx * fy * gt[o + width + 1];
          const e = val - patchRef[k];
          errs[k] = e;
          sumErr += e;
        }
      }
      const meanE = sumErr / pLen;
      let b0 = 0;
      let b1 = 0;
      for (let k = 0; k < pLen; k++) {
        const e = errs[k] - meanE;
        b0 += ixArr[k] * e;
        b1 += iyArr[k] * e;
      }
      const ddx = (h11 * b0 - h01 * b1) / det;
      const ddy = (h00 * b1 - h01 * b0) / det;
      if (!Number.isFinite(ddx) || !Number.isFinite(ddy)) break;
      dxEst = Math.min(6, Math.max(-6, dxEst - Math.min(1.5, Math.max(-1.5, ddx))));
      dyEst = Math.min(6, Math.max(-6, dyEst - Math.min(1.5, Math.max(-1.5, ddy))));
      if (Math.abs(ddx) < 1e-3 && Math.abs(ddy) < 1e-3) break;
    }
    ux[t] = dxEst;
    uy[t] = dyEst;
  }
  return { ux, uy };
}

function computeXcorrLag(
  refSig: Float64Array,
  targetSig: Float64Array,
  fps: number,
  fLow: number,
): { lagMs: number | null; peak: number | null } {
  const n = refSig.length;
  if (n < 8 || fps <= 0) return { lagMs: null, peak: null };
  let refEnergy = 0;
  let tgtEnergy = 0;
  for (let i = 0; i < n; i++) {
    refEnergy += refSig[i] * refSig[i];
    tgtEnergy += targetSig[i] * targetSig[i];
  }
  const denom = Math.sqrt(refEnergy * tgtEnergy);
  if (denom < 1e-10) return { lagMs: null, peak: null };

  const maxLagFrames = Math.min(
    Math.floor(n / 3),
    Math.max(2, Math.round(Math.min(0.6, 0.5 / Math.max(0.2, fLow)) * fps)),
  );
  let bestLag = 0;
  let bestVal = -Infinity;
  for (let lag = -maxLagFrames; lag <= maxLagFrames; lag++) {
    let dot = 0;
    for (let t = 0; t < n; t++) {
      const j = t + lag;
      if (j >= 0 && j < n) {
        dot += targetSig[j] * refSig[t];
      }
    }
    const corr = dot / denom;
    if (corr > bestVal) {
      bestVal = corr;
      bestLag = lag;
    }
  }
  return {
    lagMs: Number(((bestLag / fps) * 1000).toFixed(2)),
    peak: Number(Math.max(-1, Math.min(1, bestVal)).toFixed(3)),
  };
}

function estimateHrvRmssd(waveform: number[], fps: number): number | null {
  const n = waveform.length;
  if (n < Math.max(24, Math.round(fps * 3.0)) || fps < 12) return null;

  const series = Array.from({ length: n }, (_, t) => Float32Array.from([waveform[t]]));
  const fHi = Math.min(3.5, Math.max(1.2, 0.44 * fps));
  applyTemporalFilterInPlace(series, fps, 0.7, fHi, 'butterworth');
  const sig = series.map((s) => s[0]);

  let mean = 0;
  for (let i = 0; i < n; i++) mean += sig[i];
  mean /= n;
  let std = 0;
  for (let i = 0; i < n; i++) std += (sig[i] - mean) * (sig[i] - mean);
  std = Math.sqrt(std / n);
  if (std < 1e-8) return null;

  const minDist = Math.max(3, Math.round(0.32 * fps));
  const threshold = mean + 0.35 * std;
  const peaks: number[] = [];

  for (let i = 1; i < n - 1; i++) {
    if (sig[i] > threshold && sig[i] >= sig[i - 1] && sig[i] >= sig[i + 1]) {
      const prev = peaks.length > 0 ? peaks[peaks.length - 1] : -minDist - 1;
      if (i - prev < minDist) {
        if (sig[i] > sig[prev]) peaks[peaks.length - 1] = i;
      } else {
        // Parabolic interpolation around peak
        const denom = 2 * (sig[i - 1] - 2 * sig[i] + sig[i + 1]);
        const delta = Math.abs(denom) > 1e-9 ? (sig[i - 1] - sig[i + 1]) / denom : 0;
        peaks.push(i + Math.max(-0.5, Math.min(0.5, delta)));
      }
    }
  }
  if (peaks.length < 4) return null;

  const rrsMs: number[] = [];
  for (let i = 1; i < peaks.length; i++) {
    const dtMs = ((peaks[i] - peaks[i - 1]) / fps) * 1000;
    if (dtMs >= 280 && dtMs <= 1600) rrsMs.push(dtMs);
  }
  if (rrsMs.length < 3) return null;

  let sqDiff = 0;
  for (let i = 1; i < rrsMs.length; i++) {
    const d = rrsMs[i] - rrsMs[i - 1];
    sqDiff += d * d;
  }
  return Number(Math.sqrt(sqDiff / (rrsMs.length - 1)).toFixed(1));
}

function computeSpatialMapsFloat3(
  stabRgbF3: Float32Array[],
  width: number,
  height: number,
  fps: number,
  fLow: number,
  fHigh: number,
  refIdx: number,
  audioEnvelope?: number[] | null,
  gridW = 24,
  gridH = 18,
): { maps: SpatialMaps | null; acousticGrid?: number[]; acousticPct?: number | null } {
  const nFrames = stabRgbF3.length;
  if (nFrames < 8 || width < gridW || height < gridH || fps <= 0) {
    return { maps: null };
  }

  const cellW = width / gridW;
  const cellH = height / gridH;
  const nCells = gridW * gridH;
  const refFrame = stabRgbF3[Math.min(refIdx, nFrames - 1)];

  // Compute dominant spatial gradient orientation per cell for dot-product projection
  const cellSeries: Float64Array[] = Array.from({ length: nCells }, () => new Float64Array(nFrames));
  for (let gy = 0; gy < gridH; gy++) {
    const y0 = Math.floor(gy * cellH);
    const y1 = Math.min(height, Math.max(y0 + 1, Math.floor((gy + 1) * cellH)));
    for (let gx = 0; gx < gridW; gx++) {
      const x0 = Math.floor(gx * cellW);
      const x1 = Math.min(width, Math.max(x0 + 1, Math.floor((gx + 1) * cellW)));
      const cellIdx = gy * gridW + gx;
      const len = (x1 - x0) * (y1 - y0);
      const sign = new Int8Array(len);
      let idx = 0;
      for (let y = y0; y < y1; y++) {
        for (let x = x0; x < x1; x++) {
          const xp = Math.min(width - 1, x + 1);
          const xm = Math.max(0, x - 1);
          const oP = (y * width + xp) * 3;
          const oM = (y * width + xm) * 3;
          const lumDiff =
            0.299 * (refFrame[oP] - refFrame[oM]) +
            0.587 * (refFrame[oP + 1] - refFrame[oM + 1]) +
            0.114 * (refFrame[oP + 2] - refFrame[oM + 2]);
          sign[idx++] = lumDiff >= 0 ? 1 : -1;
        }
      }
      for (let t = 0; t < nFrames; t++) {
        const fr = stabRgbF3[t];
        let sum = 0;
        let k = 0;
        for (let y = y0; y < y1; y++) {
          for (let x = x0; x < x1; x++) {
            const o = (y * width + x) * 3;
            const lum = 0.299 * fr[o] + 0.587 * fr[o + 1] + 0.114 * fr[o + 2];
            sum += lum * sign[k++];
          }
        }
        cellSeries[cellIdx][t] = sum / Math.max(1, len);
      }
    }
  }

  // Bandpass all cells via shared temporal filter
  const vol = Array.from({ length: nFrames }, (_, t) => {
    const arr = new Float32Array(nCells);
    for (let c = 0; c < nCells; c++) arr[c] = cellSeries[c][t];
    return arr;
  });
  applyTemporalFilterInPlace(vol, fps, fLow, Math.min(fHigh, 0.45 * fps), 'butterworth');

  let nFft = 64;
  while (nFft < nFrames * 2) nFft <<= 1;
  const hann = new Float64Array(nFrames);
  for (let t = 0; t < nFrames; t++) {
    hann[t] = 0.5 * (1 - Math.cos((2 * Math.PI * t) / Math.max(1, nFrames - 1)));
  }

  const re = new Float64Array(nFft);
  const im = new Float64Array(nFft);
  const cellPeakHz = new Array<number>(nCells).fill(0);
  const cellReAtDom = new Float64Array(nCells);
  const cellImAtDom = new Float64Array(nCells);
  const cellPowAtDom = new Float64Array(nCells);
  const cellTotalPow = new Float64Array(nCells);

  let strongestCell = 0;
  let strongestPow = -1;
  let strongestBin = 1;

  const cellReSpec: Float64Array[] = new Array(nCells);
  const cellImSpec: Float64Array[] = new Array(nCells);

  for (let c = 0; c < nCells; c++) {
    re.fill(0);
    im.fill(0);
    for (let t = 0; t < nFrames; t++) {
      re[t] = vol[t][c] * hann[t];
    }
    fftRadix2(re, im, false);
    const sRe = new Float64Array(nFft / 2 + 1);
    const sIm = new Float64Array(nFft / 2 + 1);
    let bestK = 1;
    let bestMag = -1;
    let totalPow = 0;
    for (let k = 1; k <= nFft / 2; k++) {
      const f = (k * fps) / nFft;
      const p = re[k] * re[k] + im[k] * im[k];
      sRe[k] = re[k];
      sIm[k] = im[k];
      if (f >= fLow * 0.85 && f <= fHigh * 1.15) {
        totalPow += p;
        if (p > bestMag) {
          bestMag = p;
          bestK = k;
        }
      }
    }
    cellReSpec[c] = sRe;
    cellImSpec[c] = sIm;
    cellTotalPow[c] = totalPow;
    cellPeakHz[c] = bestMag > 1e-10 ? Number(((bestK * fps) / nFft).toFixed(2)) : 0;
    if (bestMag > strongestPow) {
      strongestPow = bestMag;
      strongestCell = c;
      strongestBin = bestK;
    }
  }

  for (let c = 0; c < nCells; c++) {
    const aRe = cellReSpec[c][strongestBin];
    const aIm = cellImSpec[c][strongestBin];
    cellPowAtDom[c] = aRe * aRe + aIm * aIm;
  }

  let maxCellPow = 1e-12;
  for (let c = 0; c < nCells; c++) {
    if (cellPowAtDom[c] > maxCellPow) maxCellPow = cellPowAtDom[c];
  }

  const refRe = cellReSpec[strongestCell][strongestBin];
  const refIm = cellImSpec[strongestCell][strongestBin];
  const phaseRad = new Array<number>(nCells).fill(0);
  const ampNorm = new Array<number>(nCells).fill(0);

  for (let c = 0; c < nCells; c++) {
    const aRe = cellReSpec[c][strongestBin];
    const aIm = cellImSpec[c][strongestBin];
    cellReAtDom[c] = aRe;
    cellImAtDom[c] = aIm;
    cellPowAtDom[c] = aRe * aRe + aIm * aIm;

    const xRe = aRe * refRe + aIm * refIm;
    const xIm = aIm * refRe - aRe * refIm;
    phaseRad[c] = Number(Math.atan2(xIm, xRe).toFixed(3));
    const norm = Math.sqrt(cellPowAtDom[c] / maxCellPow);
    ampNorm[c] = Number(Math.min(1, Math.max(0, norm)).toFixed(3));
  }

  let acousticGrid: number[] | undefined;
  let acousticPct: number | null = null;
  if (audioEnvelope && audioEnvelope.length === nFrames && nFrames >= 8) {
    let audMean = 0;
    for (let t = 0; t < nFrames; t++) audMean += audioEnvelope[t];
    audMean /= nFrames;
    const audC = new Float64Array(nFrames);
    let audNormSq = 0;
    for (let t = 0; t < nFrames; t++) {
      const v = audioEnvelope[t] - audMean;
      audC[t] = v;
      audNormSq += v * v;
    }
    const audNorm = Math.sqrt(audNormSq);
    if (audNorm > 1e-8) {
      const cellCorr = new Array<number>(nCells).fill(0);
      const cellEnv = new Float64Array(nFrames);
      const cellC = new Float64Array(nFrames);
      const valsSorted: number[] = [];
      for (let c = 0; c < nCells; c++) {
        for (let t = 0; t < nFrames; t++) {
          const t0 = Math.max(0, t - 1);
          const t1 = Math.min(nFrames - 1, t + 1);
          let s2 = 0;
          for (let k = t0; k <= t1; k++) s2 += vol[k][c] * vol[k][c];
          cellEnv[t] = Math.sqrt(s2 / (t1 - t0 + 1));
        }
        let cMean = 0;
        for (let t = 0; t < nFrames; t++) cMean += cellEnv[t];
        cMean /= nFrames;
        let cNormSq = 0;
        for (let t = 0; t < nFrames; t++) {
          const v = cellEnv[t] - cMean;
          cellC[t] = v;
          cNormSq += v * v;
        }
        const cNorm = Math.sqrt(cNormSq);
        let best = 0;
        if (cNorm > 1e-8) {
          const denom = cNorm * audNorm;
          for (let lag = -2; lag <= 2; lag++) {
            let dot = 0;
            for (let t = 0; t < nFrames; t++) {
              const j = t + lag;
              if (j >= 0 && j < nFrames) dot += cellC[t] * audC[j];
            }
            const corr = dot / denom;
            if (corr > best) best = corr;
          }
        }
        const clamped = Number(Math.min(1, Math.max(0, best)).toFixed(3));
        cellCorr[c] = clamped;
        valsSorted.push(clamped);
      }
      valsSorted.sort((a, b) => a - b);
      const p95 = valsSorted[Math.min(valsSorted.length - 1, Math.floor(0.95 * (valsSorted.length - 1)))];
      acousticGrid = cellCorr;
      acousticPct = Number((p95 * 100).toFixed(1));
    }
  }

  return {
    maps: {
      grid_w: gridW,
      grid_h: gridH,
      dom_freq_hz: cellPeakHz,
      amp_norm: ampNorm,
      phase_offset_rad: phaseRad,
    },
    acousticGrid,
    acousticPct,
  };
}

function buildBrushMaskWeights(
  brushMask: EVMParams['brush_mask'],
  tw: number,
  th: number,
  fullW: number,
  fullH: number,
  scaledRoi: [number, number, number, number] | null,
): Float32Array | null {
  if (!brushMask || brushMask.width <= 0 || brushMask.height <= 0 || brushMask.data.length === 0) {
    return null;
  }
  const mw = brushMask.width;
  const mh = brushMask.height;
  const rx = scaledRoi ? scaledRoi[0] : 0;
  const ry = scaledRoi ? scaledRoi[1] : 0;
  const out = new Float32Array(tw * th);
  let active = 0;
  const normAt = (raw: number) => (raw > 1 ? raw / 255 : raw);

  for (let y = 0; y < th; y++) {
    const fy = ((ry + y + 0.5) / Math.max(1, fullH)) * (mh - 1);
    const y0 = Math.max(0, Math.min(mh - 1, Math.floor(fy)));
    const y1 = Math.max(0, Math.min(mh - 1, y0 + 1));
    const wy = fy - y0;
    for (let x = 0; x < tw; x++) {
      const fx = ((rx + x + 0.5) / Math.max(1, fullW)) * (mw - 1);
      const x0 = Math.max(0, Math.min(mw - 1, Math.floor(fx)));
      const x1 = Math.max(0, Math.min(mw - 1, x0 + 1));
      const wx = fx - x0;
      const w00 = normAt(brushMask.data[y0 * mw + x0] ?? 0);
      const w10 = normAt(brushMask.data[y0 * mw + x1] ?? 0);
      const w01 = normAt(brushMask.data[y1 * mw + x0] ?? 0);
      const w11 = normAt(brushMask.data[y1 * mw + x1] ?? 0);
      const val =
        (w00 * (1 - wx) + w10 * wx) * (1 - wy) +
        (w01 * (1 - wx) + w11 * wx) * wy;
      const clamped = Math.min(1, Math.max(0, val));
      out[y * tw + x] = clamped;
      if (clamped > 0.05) active++;
    }
  }
  return active > 0 ? out : null;
}

function computeProbeSignalsFloat3(
  stabRgbF3: Float32Array[],
  width: number,
  height: number,
  fps: number,
  refIdx: number,
  origSize: [number, number],
  params: EVMParams,
): ProbeSignal[] | null {
  const points = params.probe_points;
  if (!points || points.length === 0) return null;
  const nFrames = stabRgbF3.length;
  if (nFrames < 6) return null;

  const [origW, origH] = origSize;
  const sx = width / Math.max(1, origW);
  const sy = height / Math.max(1, origH);

  let umPerPx: number | null = null;
  if (params.calibration && params.calibration.px_distance > 1e-3 && params.calibration.real_mm > 0) {
    const scaledDist = params.calibration.px_distance * 0.5 * (sx + sy);
    umPerPx = (params.calibration.real_mm * 1000) / scaledDist;
  }

  const hasAxis = params.motion_axis_deg !== undefined && params.motion_axis_deg !== null;
  const axisRad = hasAxis ? ((params.motion_axis_deg as number) * Math.PI) / 180 : 0;

  const rawSignals: Array<{
    p: { id: string; label: string; x: number; y: number };
    sig: Float64Array;
  }> = [];

  for (const p of points.slice(0, 6)) {
    const px = Math.min(width - 3, Math.max(2, p.x * sx));
    const py = Math.min(height - 3, Math.max(2, p.y * sy));

    if (params.mode === 'motion') {
      const { ux, uy } = trackProbeDisplacementLkFloat3(stabRgbF3, width, height, px, py, refIdx);
      const uxVol = Array.from({ length: nFrames }, (_, t) => Float32Array.from([ux[t]]));
      const uyVol = Array.from({ length: nFrames }, (_, t) => Float32Array.from([uy[t]]));
      applyTemporalFilterInPlace(uxVol, fps, params.f_low, params.f_high, params.filter_type);
      applyTemporalFilterInPlace(uyVol, fps, params.f_low, params.f_high, params.filter_type);

      let thetaProj = axisRad;
      if (!hasAxis) {
        let cxx = 0;
        let cyy = 0;
        let cxy = 0;
        for (let t = 0; t < nFrames; t++) {
          const x = uxVol[t][0];
          const y = uyVol[t][0];
          cxx += x * x;
          cyy += y * y;
          cxy += x * y;
        }
        thetaProj = 0.5 * Math.atan2(2 * cxy, cxx - cyy);
      }
      const c = Math.cos(thetaProj);
      const s = Math.sin(thetaProj);
      const sig = new Float64Array(nFrames);
      for (let t = 0; t < nFrames; t++) {
        sig[t] = uxVol[t][0] * c + uyVol[t][0] * s;
      }
      rawSignals.push({ p, sig });
    } else {
      const x0 = Math.max(0, Math.round(px) - 4);
      const y0 = Math.max(0, Math.round(py) - 4);
      const x1 = Math.min(width, x0 + 9);
      const y1 = Math.min(height, y0 + 9);
      const mR = new Float64Array(nFrames);
      const mG = new Float64Array(nFrames);
      const mB = new Float64Array(nFrames);
      const cnt = Math.max(1, (x1 - x0) * (y1 - y0));
      for (let t = 0; t < nFrames; t++) {
        const fr = stabRgbF3[t];
        let sr = 0;
        let sg = 0;
        let sb = 0;
        for (let y = y0; y < y1; y++) {
          for (let x = x0; x < x1; x++) {
            const o = (y * width + x) * 3;
            sr += fr[o];
            sg += fr[o + 1];
            sb += fr[o + 2];
          }
        }
        mR[t] = sr / cnt;
        mG[t] = sg / cnt;
        mB[t] = sb / cnt;
      }
      const raw1d = extractRppg1D(mR, mG, mB, fps, params.rppg_method ?? 'pos');
      const vol = Array.from({ length: nFrames }, (_, t) => Float32Array.from([raw1d[t]]));
      applyTemporalFilterInPlace(vol, fps, params.f_low, params.f_high, params.filter_type);
      const sig = new Float64Array(nFrames);
      for (let t = 0; t < nFrames; t++) sig[t] = vol[t][0];
      rawSignals.push({ p, sig });
    }
  }

  let nFft = 1;
  while (nFft < nFrames * 4) nFft <<= 1;
  nFft = Math.max(256, nFft);

  const hann = new Float64Array(nFrames);
  for (let t = 0; t < nFrames; t++) {
    hann[t] = 0.5 * (1 - Math.cos((2 * Math.PI * t) / Math.max(1, nFrames - 1)));
  }

  const ffts = rawSignals.map(({ sig }) => {
    const re = new Float64Array(nFft);
    const im = new Float64Array(nFft);
    for (let t = 0; t < nFrames; t++) re[t] = sig[t] * hann[t];
    fftRadix2(re, im, false);
    return { re, im };
  });

  // Dominant bin of Probe 0
  let refPeakK = 1;
  let refPeakMag = -1;
  for (let k = 1; k <= nFft / 2; k++) {
    const f = (k * fps) / nFft;
    if (f < params.f_low * 0.9 || f > params.f_high * 1.1) continue;
    const mag = Math.hypot(ffts[0].re[k], ffts[0].im[k]);
    if (mag > refPeakMag) {
      refPeakMag = mag;
      refPeakK = k;
    }
  }
  const refFreq = (refPeakK * fps) / nFft;

  return rawSignals.map(({ p, sig }, idx) => {
    const { re, im } = ffts[idx];
    let pk = 1;
    let pkMag = -1;
    for (let k = 1; k <= nFft / 2; k++) {
      const f = (k * fps) / nFft;
      if (f < params.f_low * 0.9 || f > params.f_high * 1.1) continue;
      const mag = Math.hypot(re[k], im[k]);
      if (mag > pkMag) {
        pkMag = mag;
        pk = k;
      }
    }
    const peakHz = pkMag > 1e-8 ? Number(((pk * fps) / nFft).toFixed(3)) : null;

    const absArr = Float64Array.from(sig, (v) => Math.abs(v));
    absArr.sort();
    const p95 = absArr[Math.min(nFrames - 1, Math.floor(0.95 * (nFrames - 1)))];
    let varSum = 0;
    for (let t = 0; t < nFrames; t++) varSum += sig[t] * sig[t];
    const peakAmpPx = Math.max(p95, Math.sqrt(varSum / nFrames) * Math.SQRT2);
    const peakAmpUm =
      umPerPx !== null && params.mode === 'motion'
        ? Number((peakAmpPx * umPerPx).toFixed(2))
        : null;

    let phaseDeg: number | null = 0;
    let delayMs: number | null = 0;
    let coherence: number | null = 1;
    let xcorrLagMs: number | null = 0;
    let xcorrPeak: number | null = 1;

    if (idx > 0 && refFreq > 0.05) {
      const k0 = Math.max(1, refPeakK - 1);
      const k1 = Math.min(Math.floor(nFft / 2), refPeakK + 1);
      let cRe = 0;
      let cIm = 0;
      let pXX = 0;
      let pYY = 0;
      for (let k = k0; k <= k1; k++) {
        const aRe = re[k];
        const aIm = im[k];
        const bRe = ffts[0].re[k];
        const bIm = ffts[0].im[k];
        cRe += aRe * bRe + aIm * bIm;
        cIm += aIm * bRe - aRe * bIm;
        pXX += bRe * bRe + bIm * bIm;
        pYY += aRe * aRe + aIm * aIm;
      }
      if (pXX > 1e-12 && pYY > 1e-12) {
        const coh = (cRe * cRe + cIm * cIm) / (pXX * pYY);
        coherence = Number(Math.min(1, Math.max(0, coh)).toFixed(3));
        const xRe = re[refPeakK] * ffts[0].re[refPeakK] + im[refPeakK] * ffts[0].im[refPeakK];
        const xIm = im[refPeakK] * ffts[0].re[refPeakK] - re[refPeakK] * ffts[0].im[refPeakK];
        const deg = (Math.atan2(xIm, xRe) * 180) / Math.PI;
        phaseDeg = Number(deg.toFixed(1));
        delayMs = Number(((deg / 360) * (1000 / refFreq)).toFixed(2));
      } else {
        phaseDeg = null;
        delayMs = null;
        coherence = null;
      }
      const xcorr = computeXcorrLag(rawSignals[0].sig, sig, fps, params.f_low);
      xcorrLagMs = xcorr.lagMs;
      xcorrPeak = xcorr.peak;
    }

    return {
      id: p.id || `p${idx + 1}`,
      label: p.label || `P${idx + 1}`,
      color: PROBE_COLORS[idx % PROBE_COLORS.length],
      x: Number(p.x.toFixed(2)),
      y: Number(p.y.toFixed(2)),
      waveform: Array.from(sig, (v) => Number(v.toFixed(5))),
      peak_freq_hz: peakHz,
      peak_amp_px: Number(peakAmpPx.toFixed(4)),
      peak_amp_um: peakAmpUm,
      phase_deg: phaseDeg,
      delay_ms: delayMs,
      coherence,
      xcorr_lag_ms: xcorrLagMs,
      xcorr_peak: xcorrPeak,
    };
  });
}

function extractHarmonicsHz(
  freqs: number[],
  mags: number[],
  fLow: number,
  fHigh: number,
): number[] {
  if (freqs.length < 5) return [];
  const peaks: Array<{ f: number; m: number }> = [];
  for (let i = 1; i < freqs.length - 1; i++) {
    const f = freqs[i];
    if (f < Math.max(0.15, fLow * 0.7)) continue;
    if (f > fHigh * 3.1) break;
    if (mags[i] > mags[i - 1] && mags[i] >= mags[i + 1]) {
      peaks.push({ f, m: mags[i] });
    }
  }
  peaks.sort((a, b) => b.m - a.m);
  const chosen: number[] = [];
  const df = freqs.length > 1 ? freqs[1] - freqs[0] : 0.1;
  const minSep = Math.max(0.2, df * 3);
  for (const pk of peaks) {
    if (chosen.every((cf) => Math.abs(cf - pk.f) >= minSep)) {
      chosen.push(Number(pk.f.toFixed(2)));
      if (chosen.length >= 3) break;
    }
  }
  return chosen;
}

function computeSignalSpectrum(
  targetRgbF3: Float32Array[],
  targetYiqFrames: Float32Array[],
  tw: number,
  th: number,
  stabRgbF3: Float32Array[],
  fullW: number,
  fullH: number,
  fps: number,
  refIdx: number,
  origSize: [number, number],
  params: EVMParams,
  audioWaveform: number[] | null = null,
  flaggedCount = 0,
): SignalSpectrum {
  const nFrames = targetYiqFrames.length;
  const times = Array.from({ length: nFrames }, (_, t) => Number((t / fps).toFixed(3)));
  if (nFrames < 6) {
    return {
      times,
      waveform: new Array(nFrames).fill(0),
      freqs: [],
      magnitudes: [],
      peak_freq_hz: null,
      peak_bpm: null,
      snr: null,
      snr_db: null,
      spectrum_method_used: params.spectrum_method ?? 'fft',
      welch_freqs: undefined,
      welch_magnitudes: undefined,
      harmonics_hz: undefined,
      audio_waveform: undefined,
      orbit_dx: undefined,
      orbit_dy: undefined,
      spatial_maps: null,
      breathing_rpm: null,
      hrv_rmssd_ms: null,
      anomaly_alerts: [],
      vfr_resampled: false,
      spectrogram: null,
      probe_signals: null,
      rppg_method_used: null,
      skin_pixel_pct: null,
    };
  }

  let rppgUsed: 'pos' | 'chrom' | 'yiq' | null = null;
  let skinPct: number | null = null;
  let rawSeries: Float32Array[];

  if (params.mode === 'motion') {
    const gradSign = new Float32Array(tw * th);
    const f0 = targetYiqFrames[Math.min(refIdx, nFrames - 1)];
    let gradCount = 0;
    const hasAxis = params.motion_axis_deg !== undefined && params.motion_axis_deg !== null;
    const axRad = hasAxis ? ((params.motion_axis_deg as number) * Math.PI) / 180 : 0;
    const cosAx = Math.cos(axRad);
    const sinAx = Math.sin(axRad);

    if (tw >= 4 && th >= 4) {
      for (let y = 1; y < th - 1; y++) {
        for (let x = 1; x < tw - 1; x++) {
          const idx = y * tw + x;
          const gx = f0[(idx + 1) * 3] - f0[(idx - 1) * 3];
          const gy = f0[(idx + tw) * 3] - f0[(idx - tw) * 3];
          const gMag = Math.hypot(gx, gy);
          if (gMag > 0.04) {
            const proj = hasAxis ? gx * cosAx + gy * sinAx : gx + 0.7 * gy;
            gradSign[idx] = proj >= 0 ? 1 : -1;
            gradCount++;
          }
        }
      }
    }

    rawSeries = Array.from({ length: nFrames }, (_, t) => {
      const fr = targetYiqFrames[t];
      let sum = 0;
      if (gradCount >= 8) {
        for (let p = 0; p < tw * th; p++) {
          if (gradSign[p] !== 0) sum += gradSign[p] * fr[p * 3];
        }
        return Float32Array.from([sum / gradCount]);
      }
      for (let p = 0; p < tw * th; p++) sum += fr[p * 3];
      return Float32Array.from([sum / (tw * th)]);
    });
  } else {
    rppgUsed = params.rppg_method ?? 'pos';
    const { mask, pct } = computeSkinMaskRgbFloat3(
      targetRgbF3[Math.min(refIdx, nFrames - 1)],
      tw,
      th,
    );
    skinPct = Number(pct.toFixed(1));
    const useSkin = params.skin_mask_only !== false && pct >= 8.0;

    const meanR = new Float64Array(nFrames);
    const meanG = new Float64Array(nFrames);
    const meanB = new Float64Array(nFrames);
    for (let t = 0; t < nFrames; t++) {
      const fr = targetRgbF3[t];
      let sr = 0;
      let sg = 0;
      let sb = 0;
      let cnt = 0;
      for (let p = 0; p < tw * th; p++) {
        if (useSkin && !mask[p]) continue;
        const o = p * 3;
        sr += fr[o];
        sg += fr[o + 1];
        sb += fr[o + 2];
        cnt++;
      }
      const denom = Math.max(1, cnt);
      meanR[t] = sr / denom;
      meanG[t] = sg / denom;
      meanB[t] = sb / denom;
    }
    const rppg1d = extractRppg1D(meanR, meanG, meanB, fps, rppgUsed);
    rawSeries = Array.from({ length: nFrames }, (_, t) => Float32Array.from([rppg1d[t]]));
  }

  // Raw un-filtered signal for dual-band vitals (breathing + HRV) before primary filter mutates rawSeries
  const rawUnfiltered = rawSeries.map((s) => s[0]);

  let vfrResampled = false;
  let effFps = fps;
  let finalTimes = times;
  if (params.frame_timestamps && params.frame_timestamps.length === nFrames) {
    const res = resampleVFR(rawUnfiltered, params.frame_timestamps, fps);
    if (res.resampled) {
      vfrResampled = true;
      effFps = res.fps;
      finalTimes = res.times.map((t) => Number(t.toFixed(3)));
      rawSeries = res.values.map((v) => Float32Array.from([v]));
    }
  }

  applyTemporalFilterInPlace(rawSeries, effFps, params.f_low, params.f_high, params.filter_type);
  const waveform = rawSeries.map((s) => Number(s[0].toFixed(5)));
  const nWave = waveform.length;

  let nFft = 1;
  while (nFft < nWave * 4) nFft <<= 1;
  nFft = Math.max(256, nFft);

  const re = new Float64Array(nFft);
  const im = new Float64Array(nFft);
  for (let t = 0; t < nWave; t++) {
    const win = 0.5 * (1 - Math.cos((2 * Math.PI * t) / Math.max(1, nWave - 1)));
    re[t] = waveform[t] * win;
  }
  fftRadix2(re, im, false);

  const maxFreqShow = Math.min(0.5 * effFps, Math.max(15.0, params.f_high * 1.4));
  const freqs: number[] = [];
  const magnitudes: number[] = [];
  let peakFreqFft: number | null = null;
  let peakMagFft = -1;

  for (let k = 1; k <= nFft / 2; k++) {
    const f = (k * effFps) / nFft;
    if (f > maxFreqShow) break;
    const mag = Math.hypot(re[k], im[k]);
    freqs.push(Number(f.toFixed(3)));
    magnitudes.push(Number(mag.toFixed(4)));
    if (f >= params.f_low * 0.9 && f <= params.f_high * 1.1 && mag > peakMagFft) {
      peakMagFft = mag;
      peakFreqFft = Number(f.toFixed(2));
    }
  }

  const welchRaw = computeWelchPSD(waveform, effFps);
  const welchFreqs: number[] = [];
  const welchMagnitudes: number[] = [];
  let peakFreqWelch: number | null = null;
  let peakMagWelch = -1;
  for (let i = 0; i < welchRaw.freqs.length; i++) {
    const f = welchRaw.freqs[i];
    if (f > maxFreqShow) break;
    const m = welchRaw.magnitudes[i];
    welchFreqs.push(f);
    welchMagnitudes.push(m);
    if (f >= params.f_low * 0.9 && f <= params.f_high * 1.1 && m > peakMagWelch) {
      peakMagWelch = m;
      peakFreqWelch = Number(f.toFixed(2));
    }
  }

  const specUsed: 'fft' | 'welch' = params.spectrum_method === 'welch' ? 'welch' : 'fft';
  const activeFreqs = specUsed === 'welch' && welchFreqs.length > 0 ? welchFreqs : freqs;
  const activeMags = specUsed === 'welch' && welchMagnitudes.length > 0 ? welchMagnitudes : magnitudes;
  const peakFreq = specUsed === 'welch' && peakFreqWelch !== null ? peakFreqWelch : peakFreqFft;
  const peakMag = specUsed === 'welch' && peakFreqWelch !== null ? peakMagWelch : peakMagFft;

  let snr: number | null = null;
  let snrDb: number | null = null;
  if (activeMags.length > 3 && peakMag > 0 && peakFreq !== null) {
    const sorted = [...activeMags].sort((a, b) => a - b);
    const median = sorted[Math.floor(sorted.length / 2)];
    snr = Number((peakMag / Math.max(1e-6, median)).toFixed(1));

    let sigPow = 0;
    let noisePow = 0;
    let sigBins = 0;
    let noiseBins = 0;
    for (let i = 0; i < activeFreqs.length; i++) {
      const f = activeFreqs[i];
      const p = activeMags[i] * activeMags[i];
      if (Math.abs(f - peakFreq) <= Math.max(0.15, 0.08 * peakFreq)) {
        sigPow += p;
        sigBins++;
      } else if (f >= params.f_low * 0.7 && f <= params.f_high * 1.5) {
        noisePow += p;
        noiseBins++;
      }
    }
    const avgSig = sigPow / Math.max(1, sigBins);
    const avgNoise = noisePow / Math.max(1, noiseBins);
    snrDb = Number((10 * Math.log10(Math.max(1e-12, avgSig) / Math.max(1e-12, avgNoise))).toFixed(1));
  }

  const harmonicsHz = extractHarmonicsHz(activeFreqs, activeMags, params.f_low, params.f_high);

  const peakBpm =
    peakFreq !== null && peakFreq >= 0.45 && peakFreq <= 3.5
      ? Number((peakFreq * 60).toFixed(1))
      : null;

  // Dual-band vitals: secondary respiratory estimate (0.15–0.5 Hz) & HRV RMSSD
  let breathingRpm: number | null = null;
  if (rawUnfiltered.length >= Math.round(effFps * 4) && effFps >= 8) {
    const brSeries = Array.from({ length: rawUnfiltered.length }, (_, t) =>
      Float32Array.from([rawUnfiltered[t]]),
    );
    applyTemporalFilterInPlace(brSeries, effFps, 0.15, 0.55, 'butterworth');
    const brWave = brSeries.map((s) => s[0]);
    const brWelch = computeWelchPSD(brWave, effFps);
    let brPeakF = 0;
    let brPeakM = -1;
    for (let i = 0; i < brWelch.freqs.length; i++) {
      const f = brWelch.freqs[i];
      if (f >= 0.15 && f <= 0.55 && brWelch.magnitudes[i] > brPeakM) {
        brPeakM = brWelch.magnitudes[i];
        brPeakF = f;
      }
    }
    if (brPeakF > 0 && brPeakM > 1e-7) {
      breathingRpm = Number((brPeakF * 60).toFixed(1));
    }
  }

  const hrvRmssdMs =
    params.mode === 'color' || (params.f_low <= 1.2 && params.f_high >= 2.0)
      ? estimateHrvRmssd(rawUnfiltered, effFps)
      : null;

  // 2D Trajectory Orbit around center of stabilized frames / ROI center
  let orbitDx: number[] | null = null;
  let orbitDy: number[] | null = null;
  if (params.mode === 'motion' && nFrames >= 8 && fullW >= 16 && fullH >= 16) {
    const box = params.roi
      ? scaleAndClampRoi(params.roi, origSize, [fullW, fullH])
      : null;
    const cx = box ? box[0] + box[2] * 0.5 : fullW * 0.5;
    const cy = box ? box[1] + box[3] * 0.5 : fullH * 0.5;
    const { ux, uy } = trackProbeDisplacementLkFloat3(stabRgbF3, fullW, fullH, cx, cy, refIdx);
    const uxVol = Array.from({ length: nFrames }, (_, t) => Float32Array.from([ux[t]]));
    const uyVol = Array.from({ length: nFrames }, (_, t) => Float32Array.from([uy[t]]));
    applyTemporalFilterInPlace(uxVol, fps, params.f_low, params.f_high, params.filter_type);
    applyTemporalFilterInPlace(uyVol, fps, params.f_low, params.f_high, params.filter_type);
    orbitDx = uxVol.map((v) => Number(v[0].toFixed(4)));
    orbitDy = uyVol.map((v) => Number(v[0].toFixed(4)));
  }

  const spatialRes = computeSpatialMapsFloat3(
    stabRgbF3,
    fullW,
    fullH,
    fps,
    params.f_low,
    params.f_high,
    refIdx,
    params.audio_envelope,
  );
  const spatialMaps = spatialRes.maps;

  // Ring-down impact damping analysis (Feature 3)
  let dampingRatioZeta: number | null = null;
  let decayTimeS: number | null = null;
  let ringdownFit: number[] | undefined;
  const maxAbsW = waveform.reduce((m, v) => Math.max(m, Math.abs(v)), 0);
  const rmsW = Math.sqrt(waveform.reduce((a, v) => a + v * v, 0) / Math.max(1, waveform.length));
  if (params.impact_analysis || (waveform.length >= 20 && rmsW > 1e-7 && maxAbsW > rmsW * 3.5)) {
    const rd = computeRingDownDamping(waveform, effFps, peakFreq);
    dampingRatioZeta = rd.dampingRatioZeta;
    decayTimeS = rd.decayTimeS;
    if (rd.decayTimeS !== null) ringdownFit = rd.fitCurve;
  }

  // Acoustic Heart Sound (PCG) + Optical rPPG fusion (Feature 4)
  let pcgBpm: number | null = null;
  let pttMs: number | null = null;
  let pcgAgreementPct: number | null = null;
  if (params.pcg_envelope && params.pcg_envelope.length === rawUnfiltered.length) {
    const pcg = computePcgOpticalFusion(rawUnfiltered, params.pcg_envelope, effFps);
    pcgBpm = pcg.pcgBpm;
    pttMs = pcg.pttMs;
    pcgAgreementPct = pcg.agreementPct;
  }

  // Anomaly Alerts
  const anomalyAlerts: AnomalyAlert[] = [];
  if (snrDb !== null && snrDb < 3.0) {
    anomalyAlerts.push({
      level: 'warning',
      code: 'low_snr',
      message: `Low SNR (${snrDb.toFixed(1)} dB) in band ${params.f_low.toFixed(1)}–${params.f_high.toFixed(1)} Hz.`,
    });
  }
  if (harmonicsHz.length >= 2 && peakFreq !== null) {
    const h2 = harmonicsHz.find((h) => Math.abs(h - peakFreq) > 0.25);
    if (h2 !== undefined && Math.abs(h2 - 2 * peakFreq) < 0.35) {
      anomalyAlerts.push({
        level: 'info',
        code: 'harmonic_distortion',
        message: `2nd harmonic (${h2.toFixed(2)} Hz) detected alongside ${peakFreq.toFixed(2)} Hz fundamental.`,
      });
    }
  }
  if (flaggedCount > 0) {
    anomalyAlerts.push({
      level: 'warning',
      code: 'motion_spike',
      message: `${flaggedCount} outlier frame(s) attenuated due to sudden shake or lighting change.`,
    });
  }
  if (vfrResampled) {
    anomalyAlerts.push({
      level: 'info',
      code: 'vfr_resampled',
      message: `Variable frame rate compensated via uniform temporal resampling (~${effFps.toFixed(1)} fps).`,
    });
  }

  const spectrogram = computeSTFT(waveform, effFps, params.f_high, maxFreqShow);
  const probeSignals = computeProbeSignalsFloat3(
    stabRgbF3,
    fullW,
    fullH,
    fps,
    refIdx,
    origSize,
    params,
  );

  return {
    times: finalTimes,
    waveform,
    freqs,
    magnitudes,
    peak_freq_hz: peakFreq,
    peak_bpm: peakBpm,
    snr,
    snr_db: snrDb,
    spectrum_method_used: specUsed,
    welch_freqs: welchFreqs,
    welch_magnitudes: welchMagnitudes,
    harmonics_hz: harmonicsHz,
    audio_waveform: audioWaveform ?? undefined,
    orbit_dx: orbitDx ?? undefined,
    orbit_dy: orbitDy ?? undefined,
    spatial_maps: spatialMaps,
    breathing_rpm: breathingRpm,
    hrv_rmssd_ms: hrvRmssdMs,
    anomaly_alerts: anomalyAlerts,
    vfr_resampled: vfrResampled,
    spectrogram,
    probe_signals: probeSignals,
    rppg_method_used: rppgUsed,
    skin_pixel_pct: skinPct,
    acoustic_coherence_grid: spatialRes.acousticGrid,
    acoustic_coherence_pct: spatialRes.acousticPct ?? null,
    audio_envelope:
      params.audio_envelope && params.audio_envelope.length === nWave
        ? params.audio_envelope
        : undefined,
    pcg_envelope:
      params.pcg_envelope && params.pcg_envelope.length === nWave
        ? params.pcg_envelope
        : undefined,
    damping_ratio_zeta: dampingRatioZeta,
    decay_time_s: decayTimeS,
    ringdown_fit: ringdownFit,
    pcg_bpm: pcgBpm,
    ptt_ms: pttMs,
    pcg_agreement_pct: pcgAgreementPct,
  };
}

export function autoDetectDominantBand(
  framesRgba: Uint8ClampedArray[],
  width: number,
  height: number,
  fps: number,
  roi: [number, number, number, number] | null = null,
): { f_low: number; f_high: number; peak_freq_hz: number | null; peak_bpm: number | null } {
  const nFrames = framesRgba.length;
  const nyquist = 0.5 * fps;
  const minHz = 0.25;
  const maxHz = Math.max(0.6, Math.min(nyquist - 0.15, Math.max(10.0, nyquist * 0.85)));

  const box: [number, number, number, number] = roi
    ? scaleAndClampRoi(roi, [width, height], [width, height])!
    : [Math.floor(width * 0.25), Math.floor(height * 0.25), Math.floor(width * 0.5), Math.floor(height * 0.5)];
  const [rx, ry, rw, rh] = box;

  const series = new Float64Array(nFrames);
  for (let t = 0; t < nFrames; t++) {
    const fr = framesRgba[t];
    let sum = 0;
    for (let y = ry; y < ry + rh; y++) {
      for (let x = rx; x < rx + rw; x++) {
        const o = (y * width + x) * 4;
        sum += 0.35 * fr[o] + 0.5 * fr[o + 1] + 0.15 * fr[o + 2];
      }
    }
    series[t] = sum / (rw * rh);
  }
  detrendLinear(series, nFrames);

  let nFft = 1;
  while (nFft < nFrames * 4) nFft <<= 1;
  nFft = Math.max(256, nFft);

  const re = new Float64Array(nFft);
  const im = new Float64Array(nFft);
  for (let t = 0; t < nFrames; t++) {
    const win = 0.5 * (1 - Math.cos((2 * Math.PI * t) / Math.max(1, nFrames - 1)));
    re[t] = series[t] * win;
  }
  fftRadix2(re, im, false);

  let bestFreq = 1.2;
  let bestMag = -1;
  for (let k = 1; k <= nFft / 2; k++) {
    const f = (k * fps) / nFft;
    if (f < minHz || f > maxHz) continue;
    const mag = Math.hypot(re[k], im[k]);
    if (mag > bestMag) {
      bestMag = mag;
      bestFreq = f;
    }
  }

  const halfSpan = Math.max(0.35, Math.min(2.0, bestFreq * 0.35));
  const fLow = Number(Math.max(0.1, bestFreq - halfSpan).toFixed(2));
  const fHigh = Number(Math.min(nyquist - 0.05, bestFreq + halfSpan).toFixed(2));
  const peakHz = Number(bestFreq.toFixed(2));
  const peakBpm = peakHz >= 0.45 && peakHz <= 3.5 ? Number((peakHz * 60).toFixed(1)) : null;

  return { f_low: fLow, f_high: fHigh, peak_freq_hz: peakHz, peak_bpm: peakBpm };
}

export function buildStabilizationCacheKey(
  videoId: string,
  params: EVMParams,
  scaledRoi: [number, number, number, number] | null,
): string {
  const effectiveFps = params.capture_fps_override ?? 0;
  const bandKey =
    params.band_split_stabilization && params.mode === 'motion' && params.f_low >= 0.75
      ? `${params.f_low.toFixed(2)}@${effectiveFps}`
      : `full@${effectiveFps}`;
  return [
    videoId,
    params.stabilize ? '1' : '0',
    params.tracking_mode,
    scaledRoi ? scaledRoi.join(',') : 'none',
    params.non_rigid_refinement ? '1' : '0',
    params.rolling_shutter_correction ? '1' : '0',
    params.reference_frame,
    bandKey,
  ].join('|');
}

export function runBrowserEvmPipeline(
  framesRgba: Uint8ClampedArray[],
  width: number,
  height: number,
  fps: number,
  params: EVMParams,
  origSize: [number, number] = [width, height],
  onProgress?: ProgressCallback,
  cacheIn?: StabilizationCache | null,
  videoId = 'mem',
): {
  magnifiedFramesRgba: Uint8ClampedArray[];
  metrics: JobMetrics;
  cache: StabilizationCache;
} {
  const t0 = performance.now();
  const nFrames = framesRgba.length;
  const effectiveFps = params.capture_fps_override ?? fps;
  const refIdx = Math.max(0, Math.min(nFrames - 1, Math.round(params.reference_frame || 0)));
  const scaledRoi = scaleAndClampRoi(params.roi, origSize, [width, height]);
  const isObjectTrack = params.tracking_mode === 'object_track' && scaledRoi !== null;
  const isRoiMode = (params.tracking_mode === 'roi_crop' || isObjectTrack) && scaledRoi !== null;
  const cacheKey = buildStabilizationCacheKey(videoId, params, scaledRoi);

  let mseBefore: number | null = null;
  let mseAfter: number | null = null;
  let reductionPct: number | null = null;
  let stabilizationScope: 'frame' | 'roi' | null = null;
  let transforms: SimilarityTransform[] | null = null;
  let trackedBoxes: number[][] | null = null;
  let nonRigidMeshes: NonRigidMeshGrid[] | null = null;
  let stabRgbF3: Float32Array[];
  let refinedRoiRgbF3: Float32Array[] | null = null;

  if (cacheIn && cacheIn.key === cacheKey) {
    onProgress?.('stabilizing', 42, 'Reusing cached stabilization alignment');
    stabRgbF3 = cacheIn.stabRgbF3;
    refinedRoiRgbF3 = cacheIn.refinedRoiRgbF3;
    transforms = cacheIn.transforms;
    trackedBoxes = cacheIn.trackedBoxes;
    nonRigidMeshes = cacheIn.nonRigidMeshes;
    mseBefore = cacheIn.mseBefore;
    mseAfter = cacheIn.mseAfter;
    reductionPct = cacheIn.reductionPct;
    stabilizationScope = cacheIn.stabilizationScope;
  } else {
    const origRgbF3 = warpRgbaToFloat3Rgb(
      framesRgba,
      width,
      height,
      Array.from({ length: nFrames }, () => ({
        tx: 0,
        ty: 0,
        theta: 0,
        scale: 1,
        cx: width / 2,
        cy: height / 2,
      })),
    );

    if (params.stabilize) {
      stabilizationScope = isRoiMode ? 'roi' : 'frame';
      onProgress?.(
        'stabilizing',
        15,
        isObjectTrack ? 'Locking onto moving target object' : 'Tracking camera shake on-device',
      );
      mseBefore = computeMotionMseFloat3(
        origRgbF3,
        width,
        height,
        24,
        isRoiMode ? scaledRoi : null,
      );

      if (isObjectTrack && scaledRoi) {
        const objRes = computeObjectTransforms(
          framesRgba,
          width,
          height,
          scaledRoi,
          (frac) => {
            onProgress?.('stabilizing', 15 + 22 * frac, 'Tracking target translation, rotation & scale');
          },
          refIdx,
        );
        transforms = objRes.transforms;
        trackedBoxes = objRes.trackedBoxes;
      } else {
        transforms = computeRigidTransforms(
          framesRgba,
          width,
          height,
          scaledRoi,
          (frac) => {
            onProgress?.('stabilizing', 15 + 22 * frac, 'Tracking motion across frames');
          },
          refIdx,
        );
      }

      if (params.band_split_stabilization && params.mode === 'motion' && params.f_low >= 0.75) {
        transforms = smoothTransformsBandSplit(transforms, effectiveFps, params.f_low);
      }

      stabRgbF3 = warpRgbaToFloat3Rgb(framesRgba, width, height, transforms);
      if (params.rolling_shutter_correction) {
        onProgress?.('stabilizing', 38, 'Correcting rolling-shutter strip wobble');
        stabRgbF3 = correctRollingShutterStripsFloat3(stabRgbF3, width, height, refIdx);
      }

      if (isObjectTrack && scaledRoi && params.non_rigid_refinement) {
        onProgress?.('stabilizing', 40, 'Refining coarse limb flex inside target ROI');
        const [, , rw, rh] = scaledRoi;
        const croppedStab = cropFloat3Roi(stabRgbF3, width, scaledRoi);
        const nrRes = refineNonRigidRoiFloat3(croppedStab, rw, rh, refIdx);
        refinedRoiRgbF3 = nrRes.refinedFrames;
        nonRigidMeshes = nrRes.meshes;
        mseAfter = computeMotionMseFloat3(refinedRoiRgbF3, rw, rh, 4, null);
      } else {
        mseAfter = computeMotionMseFloat3(
          stabRgbF3,
          width,
          height,
          24,
          isRoiMode ? scaledRoi : null,
        );
      }

      reductionPct =
        mseBefore > 1e-9
          ? Number(Math.max(0, (1 - mseAfter / mseBefore) * 100).toFixed(2))
          : 0;
    } else {
      stabRgbF3 = origRgbF3;
    }
  }

  const nextCache: StabilizationCache = {
    key: cacheKey,
    stabRgbF3,
    refinedRoiRgbF3,
    transforms,
    trackedBoxes,
    nonRigidMeshes,
    mseBefore,
    mseAfter,
    reductionPct,
    stabilizationScope,
  };

  const {
    cleanedFramesRgbF3,
    frameEnvelope,
    qualityScore,
    flaggedFrames,
    warnings: qualityWarnings,
  } = analyzeAndCleanFramesFloat3(
    stabRgbF3,
    width,
    height,
    isRoiMode ? scaledRoi : null,
    effectiveFps,
    refIdx,
    mseBefore,
    mseAfter,
    reductionPct,
    params,
  );

  onProgress?.(
    'filtering',
    48,
    params.mode === 'motion'
      ? params.motion_algorithm === 'acceleration'
        ? 'Running Video Acceleration Magnification'
        : params.motion_algorithm === 'riesz'
          ? 'Running phase-based Riesz magnification'
          : 'Running linear Laplacian motion magnification'
      : `Running color magnification (${(params.rppg_method ?? 'pos').toUpperCase()})`,
  );

  const stabYiq = cleanedFramesRgbF3.map(float3RgbToYiq);
  const useDeblock = params.deblock_denoise !== false && params.mode === 'motion';

  const runMotionDelta = (
    vol: Float32Array[],
    vw: number,
    vh: number,
  ): { deltaYiq: Float32Array[]; audioWaveform: number[] | null } => {
    const cleanVol = useDeblock ? deblockFloat3Yiq(vol, vw, vh) : vol;
    if (params.motion_algorithm === 'acceleration') {
      return {
        deltaYiq: computeAccelerationDeltaYiq(cleanVol, vw, vh, effectiveFps, params),
        audioWaveform: null,
      };
    }
    if (params.motion_algorithm === 'linear') {
      return {
        deltaYiq: computeLinearMotionDeltaYiq(cleanVol, vw, vh, effectiveFps, params),
        audioWaveform: null,
      };
    }
    return computeRieszMotionDeltaYiq(cleanVol, vw, vh, effectiveFps, params);
  };

  let deltaYiq: Float32Array[];
  let roiDeltaForUnwarp: Float32Array[] | null = null;
  let signalAnalysis: SignalSpectrum;

  if (isRoiMode && scaledRoi) {
    const [rx, ry, rw, rh] = scaledRoi;
    const roiRgb = refinedRoiRgbF3 ?? cropFloat3Roi(cleanedFramesRgbF3, width, scaledRoi);
    const roiYiq = roiRgb.map(float3RgbToYiq);

    let roiAudioWave: number[] | null = null;
    let roiDelta: Float32Array[];
    if (params.mode === 'color') {
      roiDelta = computeColorDeltaYiq(roiYiq, rw, rh, effectiveFps, params);
    } else {
      const mRes = runMotionDelta(roiYiq, rw, rh);
      roiDelta = mRes.deltaYiq;
      roiAudioWave = mRes.audioWaveform;
    }

    signalAnalysis = computeSignalSpectrum(
      roiRgb,
      roiYiq,
      rw,
      rh,
      cleanedFramesRgbF3,
      width,
      height,
      effectiveFps,
      refIdx,
      origSize,
      params,
      roiAudioWave,
      flaggedFrames.length,
    );

    if (params.mode === 'color' && params.compensate_exposure) {
      const bgSeries = stabYiq.map((fr) => {
        let sy = 0;
        let si = 0;
        let sq = 0;
        let cnt = 0;
        for (let y = 0; y < height; y += 2) {
          for (let x = 0; x < width; x += 2) {
            if (x >= rx && x < rx + rw && y >= ry && y < ry + rh) continue;
            const o = (y * width + x) * 3;
            sy += fr[o];
            si += fr[o + 1];
            sq += fr[o + 2];
            cnt++;
          }
        }
        if (cnt === 0) return new Float32Array(3);
        return Float32Array.from([sy / cnt, si / cnt, sq / cnt]);
      });
      applyTemporalFilterInPlace(bgSeries, effectiveFps, params.f_low, params.f_high, params.filter_type);
      for (let t = 0; t < nFrames; t++) {
        const dy = bgSeries[t][0] * params.alpha;
        const di = bgSeries[t][1] * params.alpha * params.chrom_attenuation;
        const dq = bgSeries[t][2] * params.alpha * params.chrom_attenuation;
        const patch = roiDelta[t];
        for (let i = 0; i < patch.length; i += 3) {
          patch[i] -= dy;
          patch[i + 1] -= di;
          patch[i + 2] -= dq;
        }
      }
    }

    if (params.reject_outlier_frames !== false && flaggedFrames.length > 0) {
      for (let t = 0; t < nFrames; t++) {
        const env = frameEnvelope[t];
        if (env < 0.999) {
          const p = roiDelta[t];
          for (let i = 0; i < p.length; i++) p[i] *= env;
        }
      }
    }

    const feather = isObjectTrack
      ? createEllipticalForegroundFeatherMask(framesRgba[refIdx], width, height, scaledRoi, 8)
      : createFeatherMask(rw, rh, 8);

    const brushWeights = buildBrushMaskWeights(
      params.brush_mask,
      rw,
      rh,
      width,
      height,
      scaledRoi,
    );
    if (brushWeights) {
      for (let i = 0; i < feather.length; i++) {
        feather[i] *= brushWeights[i];
      }
    }
    if (params.mode === 'color' && params.apply_skin_mask_video) {
      const { mask, pct } = computeSkinMaskRgbFloat3(roiRgb[Math.min(refIdx, nFrames - 1)], rw, rh);
      if (pct >= 5.0) {
        for (let i = 0; i < feather.length; i++) {
          feather[i] *= mask[i] ? 1.0 : 0.1;
        }
      }
    }

    if (refinedRoiRgbF3 && params.output_stabilized) {
      for (let t = 0; t < nFrames; t++) {
        const dstFrame = stabYiq[t];
        const srcPatch = roiYiq[t];
        for (let y = 0; y < rh; y++) {
          for (let x = 0; x < rw; x++) {
            const w = feather[y * rw + x];
            const s = (y * rw + x) * 3;
            const d = ((ry + y) * width + (rx + x)) * 3;
            dstFrame[d] = dstFrame[d] * (1 - w) + srcPatch[s] * w;
            dstFrame[d + 1] = dstFrame[d + 1] * (1 - w) + srcPatch[s + 1] * w;
            dstFrame[d + 2] = dstFrame[d + 2] * (1 - w) + srcPatch[s + 2] * w;
          }
        }
      }
    }

    if (nonRigidMeshes && !params.output_stabilized) {
      roiDeltaForUnwarp = roiDelta.map((patch) => {
        const masked = new Float32Array(patch.length);
        for (let y = 0; y < rh; y++) {
          for (let x = 0; x < rw; x++) {
            const w = feather[y * rw + x];
            const s = (y * rw + x) * 3;
            masked[s] = patch[s] * w;
            masked[s + 1] = patch[s + 1] * w;
            masked[s + 2] = patch[s + 2] * w;
          }
        }
        return masked;
      });
    }

    deltaYiq = Array.from({ length: nFrames }, (_, t) => {
      const full = new Float32Array(width * height * 3);
      const patch = roiDelta[t];
      for (let y = 0; y < rh; y++) {
        for (let x = 0; x < rw; x++) {
          const f = feather[y * rw + x];
          const src = (y * rw + x) * 3;
          const dst = ((ry + y) * width + (rx + x)) * 3;
          full[dst] = patch[src] * f;
          full[dst + 1] = patch[src + 1] * f;
          full[dst + 2] = patch[src + 2] * f;
        }
      }
      return full;
    });
  } else {
    const analysisBox = scaledRoi ?? [
      Math.floor(width * 0.25),
      Math.floor(height * 0.25),
      Math.floor(width * 0.5),
      Math.floor(height * 0.5),
    ];
    const [, , aw, ah] = analysisBox;
    const analysisRgb = cropFloat3Roi(cleanedFramesRgbF3, width, analysisBox);
    const analysisYiq = analysisRgb.map(float3RgbToYiq);

    let fullAudioWave: number[] | null = null;
    if (params.mode === 'color') {
      deltaYiq = computeColorDeltaYiq(stabYiq, width, height, effectiveFps, params);
    } else {
      const mRes = runMotionDelta(stabYiq, width, height);
      deltaYiq = mRes.deltaYiq;
      fullAudioWave = mRes.audioWaveform;
    }

    signalAnalysis = computeSignalSpectrum(
      analysisRgb,
      analysisYiq,
      aw,
      ah,
      cleanedFramesRgbF3,
      width,
      height,
      effectiveFps,
      refIdx,
      origSize,
      params,
      fullAudioWave,
      flaggedFrames.length,
    );

    const brushWeightsFull = buildBrushMaskWeights(
      params.brush_mask,
      width,
      height,
      width,
      height,
      null,
    );
    const skinInfoFull =
      params.mode === 'color' && params.apply_skin_mask_video
        ? computeSkinMaskRgbFloat3(cleanedFramesRgbF3[Math.min(refIdx, nFrames - 1)], width, height)
        : null;
    const applySkinFull = skinInfoFull !== null && skinInfoFull.pct >= 5.0;

    if (brushWeightsFull || applySkinFull) {
      for (let t = 0; t < nFrames; t++) {
        const d = deltaYiq[t];
        for (let p = 0; p < width * height; p++) {
          let w = brushWeightsFull ? brushWeightsFull[p] : 1;
          if (applySkinFull && skinInfoFull) {
            w *= skinInfoFull.mask[p] ? 1.0 : 0.1;
          }
          if (w < 0.999) {
            d[p * 3] *= w;
            d[p * 3 + 1] *= w;
            d[p * 3 + 2] *= w;
          }
        }
      }
    }

    if (params.reject_outlier_frames !== false && flaggedFrames.length > 0) {
      for (let t = 0; t < nFrames; t++) {
        const env = frameEnvelope[t];
        if (env < 0.999) {
          const d = deltaYiq[t];
          for (let i = 0; i < d.length; i++) d[i] *= env;
        }
      }
    }
  }

  onProgress?.('filtering', 85, 'Compositing magnified frames');
  let magnifiedFramesRgba: Uint8ClampedArray[];

  if (!params.stabilize || params.output_stabilized || !transforms) {
    magnifiedFramesRgba = stabYiq.map((base, t) => {
      const d = deltaYiq[t];
      const sum = new Float32Array(base.length);
      for (let i = 0; i < base.length; i++) {
        sum[i] = base[i] + d[i];
      }
      return yiqFloat3ToRgba(sum);
    });
  } else {
    let deltaRgb: Float32Array[];
    if (roiDeltaForUnwarp && nonRigidMeshes && scaledRoi) {
      const [rx, ry, rw, rh] = scaledRoi;
      const roiRgb = roiDeltaForUnwarp.map(yiqToRgbFloat3);
      const unwarpedRoiRgb = unwarpNonRigidFloat3Roi(roiRgb, rw, rh, nonRigidMeshes);
      deltaRgb = Array.from({ length: nFrames }, (_, t) => {
        const full = new Float32Array(width * height * 3);
        const patch = unwarpedRoiRgb[t];
        for (let y = 0; y < rh; y++) {
          const srcStart = y * rw * 3;
          const dstStart = ((ry + y) * width + rx) * 3;
          full.set(patch.subarray(srcStart, srcStart + rw * 3), dstStart);
        }
        return full;
      });
    } else {
      deltaRgb = deltaYiq.map(yiqToRgbFloat3);
    }

    const unwarpedDelta = unwarpFloat3Frames(deltaRgb, width, height, transforms, 'zero');
    magnifiedFramesRgba = framesRgba.map((orig, t) => {
      const d = unwarpedDelta[t];
      const out = new Uint8ClampedArray(orig.length);
      for (let p = 0; p < width * height; p++) {
        const s = p * 4;
        const f = p * 3;
        out[s] = Math.min(255, Math.max(0, Math.round(orig[s] + d[f] * 255)));
        out[s + 1] = Math.min(255, Math.max(0, Math.round(orig[s + 1] + d[f + 1] * 255)));
        out[s + 2] = Math.min(255, Math.max(0, Math.round(orig[s + 2] + d[f + 2] * 255)));
        out[s + 3] = 255;
      }
      return out;
    });
  }

  const elapsed = Number(((performance.now() - t0) / 1000).toFixed(3));
  return {
    magnifiedFramesRgba,
    cache: nextCache,
    metrics: {
      processed_width: width,
      processed_height: height,
      processing_seconds: elapsed,
      effective_fps: Number(effectiveFps.toFixed(2)),
      stabilization_mse_before: mseBefore !== null ? Number(mseBefore.toFixed(4)) : null,
      stabilization_mse_after: mseAfter !== null ? Number(mseAfter.toFixed(4)) : null,
      stabilization_reduction_pct: reductionPct,
      stabilization_scope: stabilizationScope,
      tracked_boxes: trackedBoxes,
      quality_score: qualityScore,
      flagged_frames: flaggedFrames,
      quality_warnings: qualityWarnings,
      signal_analysis: signalAnalysis,
    },
  };
}
