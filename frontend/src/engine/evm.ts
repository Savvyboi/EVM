/**
 * Pure TypeScript Eulerian Video Magnification (EVM) engine:
 * - Float32 NTSC RGB <-> YIQ conversion
 * - In-place Gaussian & Laplacian pyramids
 * - Phase-Based Riesz Pyramid Motion Magnification (Wadhwa et al., 2014)
 * - Cache-friendly detrended Radix-2 FFT & 2nd-order Butterworth SOS filtfilt
 * - Band-split trajectory stabilization, exposure flicker compensation,
 *   ROI crop & moving-object tracking, and Signal Spectrum / BPM analysis
 */

import type { EVMParams, JobMetrics, SignalSpectrum } from '../api/client';
import {
  buildForegroundWeights,
  computeMotionMseFloat3,
  computeObjectTransforms,
  computeRigidTransforms,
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
  filterType: 'butterworth' | 'ideal',
): Float32Array[] {
  if (filterType === 'ideal') {
    return idealBandpassVolumeInPlace(frames, fps, fLow, fHigh);
  }
  return butterworthBandpassVolumeInPlace(frames, fps, fLow, fHigh);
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

function computeRieszMotionDeltaYiq(
  framesYiq: Float32Array[],
  width: number,
  height: number,
  fps: number,
  params: EVMParams,
): Float32Array[] {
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

  const deltaParam = params.lambda_c / (8.0 * (1.0 + Math.max(0, params.alpha)));
  const lambdaMax = Math.hypot(width, height) / 3.0;

  for (let l = 0; l < effLevels - 1; l++) {
    const { width: lw, height: lh } = levelShapes[l];
    const nPix = lw * lh;
    const stepFromCoarsest = effLevels - 2 - l;
    const lambdaL = lambdaMax / Math.pow(2, stepFromCoarsest);
    const alphaEff = Math.min(
      params.alpha,
      Math.max(0, lambdaL / (8.0 * Math.max(1e-6, deltaParam)) - 1.0),
    );

    const lvlFrames = yPyrVolumes[l];
    if (alphaEff <= 1e-6) {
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

    const maxPhaseShift = 2.5;
    for (let t = 0; t < nFrames; t++) {
      const d1Smooth = smoothWeighted3x3(psi1Vol[t], ampArr[t], lw, lh);
      const d2Smooth = smoothWeighted3x3(psi2Vol[t], ampArr[t], lw, lh);
      const img = lvlFrames[t];
      const r1 = r1Arr[t];
      const r2 = r2Arr[t];

      for (let p = 0; p < nPix; p++) {
        let d1 = d1Smooth[p] * alphaEff;
        let d2 = d2Smooth[p] * alphaEff;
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
  return deltaYiq;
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

  const deltaParam = params.lambda_c / (8.0 * (1.0 + Math.max(0, params.alpha)));
  const lambdaMax = Math.hypot(width, height) / 3.0;

  // Filter pyramid levels IN-PLACE (~45% lower peak RAM)
  for (let l = 0; l < effLevels - 1; l++) {
    const stepFromCoarsest = effLevels - 2 - l;
    const lambdaL = lambdaMax / Math.pow(2, stepFromCoarsest);
    const alphaEff = Math.min(
      params.alpha,
      Math.max(0, lambdaL / (8.0 * Math.max(1e-6, deltaParam)) - 1.0),
    );

    if (alphaEff <= 1e-6) {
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

function computeSignalSpectrum(
  targetYiqFrames: Float32Array[],
  tw: number,
  th: number,
  fps: number,
  mode: 'color' | 'motion',
  fLow: number,
  fHigh: number,
  filterType: 'butterworth' | 'ideal',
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
    };
  }

  // For motion mode, compute directional gradient weights from frame 0 so vibrating edges don't cancel
  const gradSign = new Float32Array(tw * th);
  const f0 = targetYiqFrames[0];
  let gradCount = 0;
  if (mode === 'motion' && tw >= 4 && th >= 4) {
    for (let y = 1; y < th - 1; y++) {
      for (let x = 1; x < tw - 1; x++) {
        const idx = y * tw + x;
        const gx = f0[(idx + 1) * 3] - f0[(idx - 1) * 3];
        const gy = f0[(idx + tw) * 3] - f0[(idx - tw) * 3];
        const gMag = Math.hypot(gx, gy);
        if (gMag > 0.04) {
          const proj = gx + 0.7 * gy;
          gradSign[idx] = proj >= 0 ? 1 : -1;
          gradCount++;
        }
      }
    }
  }

  const rawSeries: Float32Array[] = Array.from({ length: nFrames }, (_, t) => {
    const fr = targetYiqFrames[t];
    let sum = 0;
    if (mode === 'color') {
      // Y + I chrominance boost captures subtle red/pulse changes cleanly
      for (let p = 0; p < tw * th; p++) {
        sum += fr[p * 3] + 1.4 * fr[p * 3 + 1];
      }
      return Float32Array.from([sum / (tw * th)]);
    }

    if (gradCount >= 8) {
      for (let p = 0; p < tw * th; p++) {
        if (gradSign[p] !== 0) sum += gradSign[p] * fr[p * 3];
      }
      return Float32Array.from([sum / gradCount]);
    }

    for (let p = 0; p < tw * th; p++) sum += fr[p * 3];
    return Float32Array.from([sum / (tw * th)]);
  });

  applyTemporalFilterInPlace(rawSeries, fps, fLow, fHigh, filterType);

  const waveform = rawSeries.map((s) => Number(s[0].toFixed(5)));

  // High-resolution zero-padded Radix-2 FFT spectrum
  let nFft = 1;
  while (nFft < nFrames * 4) nFft <<= 1;
  nFft = Math.max(256, nFft);

  const re = new Float64Array(nFft);
  const im = new Float64Array(nFft);
  for (let t = 0; t < nFrames; t++) {
    // Hann window reduces spectral leakage
    const win = 0.5 * (1 - Math.cos((2 * Math.PI * t) / (nFrames - 1)));
    re[t] = waveform[t] * win;
  }
  fftRadix2(re, im, false);

  const maxFreqShow = Math.min(0.5 * fps, 15.0);
  const freqs: number[] = [];
  const magnitudes: number[] = [];
  let peakFreq: number | null = null;
  let peakMag = -1;

  for (let k = 1; k <= nFft / 2; k++) {
    const f = (k * fps) / nFft;
    if (f > maxFreqShow) break;
    const mag = Math.hypot(re[k], im[k]);
    freqs.push(Number(f.toFixed(3)));
    magnitudes.push(Number(mag.toFixed(4)));
    if (f >= fLow * 0.9 && f <= fHigh * 1.1 && mag > peakMag) {
      peakMag = mag;
      peakFreq = Number(f.toFixed(2));
    }
  }

  let snr: number | null = null;
  if (magnitudes.length > 3 && peakMag > 0) {
    const sorted = [...magnitudes].sort((a, b) => a - b);
    const median = sorted[Math.floor(sorted.length / 2)];
    snr = Number((peakMag / Math.max(1e-6, median)).toFixed(1));
  }

  const peakBpm =
    peakFreq !== null && peakFreq >= 0.45 && peakFreq <= 3.5
      ? Number((peakFreq * 60).toFixed(1))
      : null;

  return {
    times,
    waveform,
    freqs,
    magnitudes,
    peak_freq_hz: peakFreq,
    peak_bpm: peakBpm,
    snr,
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
  const maxHz = Math.max(0.6, Math.min(nyquist - 0.15, 10.0));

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

  const halfSpan = Math.max(0.35, Math.min(1.0, bestFreq * 0.35));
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
  const bandKey =
    params.band_split_stabilization && params.mode === 'motion' && params.f_low >= 0.75
      ? params.f_low.toFixed(2)
      : 'full';
  return [
    videoId,
    params.stabilize ? '1' : '0',
    params.tracking_mode,
    scaledRoi ? scaledRoi.join(',') : 'none',
    params.non_rigid_refinement ? '1' : '0',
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
          params.reference_frame,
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
          params.reference_frame,
        );
      }

      // Band-Split Stabilization: keep tremors >= f_low intact while canceling macro arm swing < 0.65 * f_low
      if (params.band_split_stabilization && params.mode === 'motion' && params.f_low >= 0.75) {
        transforms = smoothTransformsBandSplit(transforms, fps, params.f_low);
      }

      stabRgbF3 = warpRgbaToFloat3Rgb(framesRgba, width, height, transforms);

      if (isObjectTrack && scaledRoi && params.non_rigid_refinement) {
        onProgress?.('stabilizing', 40, 'Refining coarse limb flex inside target ROI');
        const [, , rw, rh] = scaledRoi;
        const croppedStab = cropFloat3Roi(stabRgbF3, width, scaledRoi);
        const nrRes = refineNonRigidRoiFloat3(croppedStab, rw, rh, params.reference_frame);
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

  onProgress?.(
    'filtering',
    48,
    params.mode === 'motion' && params.motion_algorithm === 'riesz'
      ? 'Running phase-based Riesz magnification'
      : `Running ${params.mode} magnification (${params.filter_type})`,
  );
  const stabYiq = stabRgbF3.map(float3RgbToYiq);

  const runMotionDelta = (vol: Float32Array[], vw: number, vh: number) =>
    params.motion_algorithm === 'riesz'
      ? computeRieszMotionDeltaYiq(vol, vw, vh, fps, params)
      : computeLinearMotionDeltaYiq(vol, vw, vh, fps, params);

  let deltaYiq: Float32Array[];
  let roiDeltaForUnwarp: Float32Array[] | null = null;
  let signalAnalysis: SignalSpectrum;

  if (isRoiMode && scaledRoi) {
    const [rx, ry, rw, rh] = scaledRoi;
    const roiYiq = refinedRoiRgbF3
      ? refinedRoiRgbF3.map(float3RgbToYiq)
      : stabYiq.map((frame) => {
          const patch = new Float32Array(rw * rh * 3);
          for (let y = 0; y < rh; y++) {
            const srcStart = ((ry + y) * width + rx) * 3;
            const dstStart = y * rw * 3;
            patch.set(frame.subarray(srcStart, srcStart + rw * 3), dstStart);
          }
          return patch;
        });

    signalAnalysis = computeSignalSpectrum(
      roiYiq,
      rw,
      rh,
      fps,
      params.mode,
      params.f_low,
      params.f_high,
      params.filter_type,
    );

    const roiDelta =
      params.mode === 'color'
        ? computeColorDeltaYiq(roiYiq, rw, rh, fps, params)
        : runMotionDelta(roiYiq, rw, rh);

    // Exposure / auto-white-balance flicker removal in color mode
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
      applyTemporalFilterInPlace(bgSeries, fps, params.f_low, params.f_high, params.filter_type);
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

    const feather = isObjectTrack
      ? createEllipticalForegroundFeatherMask(framesRgba[0], width, height, scaledRoi, 8)
      : createFeatherMask(rw, rh, 8);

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
    const [ax, ay, aw, ah] = analysisBox;
    const analysisPatch = stabYiq.map((frame) => {
      const patch = new Float32Array(aw * ah * 3);
      for (let y = 0; y < ah; y++) {
        const srcStart = ((ay + y) * width + ax) * 3;
        patch.set(frame.subarray(srcStart, srcStart + aw * 3), y * aw * 3);
      }
      return patch;
    });
    signalAnalysis = computeSignalSpectrum(
      analysisPatch,
      aw,
      ah,
      fps,
      params.mode,
      params.f_low,
      params.f_high,
      params.filter_type,
    );

    deltaYiq =
      params.mode === 'color'
        ? computeColorDeltaYiq(stabYiq, width, height, fps, params)
        : runMotionDelta(stabYiq, width, height);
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
      stabilization_mse_before: mseBefore !== null ? Number(mseBefore.toFixed(4)) : null,
      stabilization_mse_after: mseAfter !== null ? Number(mseAfter.toFixed(4)) : null,
      stabilization_reduction_pct: reductionPct,
      stabilization_scope: stabilizationScope,
      tracked_boxes: trackedBoxes,
      signal_analysis: signalAnalysis,
    },
  };
}
