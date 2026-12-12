/**
 * Pure TypeScript Eulerian Video Magnification (EVM) engine:
 * - NTSC RGB <-> YIQ conversion
 * - Gaussian & Laplacian pyramids
 * - Exact-length Bluestein FFT ideal bandpass & 2nd-order Butterworth SOS filtfilt
 * - Color magnification, motion magnification (Wu et al. spatial attenuation),
 *   ROI crop & lock, and inverse delta unwarping
 */

import type { EVMParams, JobMetrics } from '../api/client';
import {
  buildForegroundWeights,
  computeMotionMseRgba,
  computeObjectTransforms,
  computeRigidTransforms,
  refineNonRigidRoiRgba,
  unwarpFloat3Frames,
  unwarpNonRigidFloat3Roi,
  warpRgbaFrames,
  type NonRigidMeshGrid,
  type SimilarityTransform,
} from './stabilizer';

export type ProgressCallback = (
  status: 'stabilizing' | 'filtering',
  progress: number,
  message: string,
) => void;

// Exact NTSC RGB <-> YIQ matrices
const RGB_TO_YIQ = [
  0.299, 0.587, 0.114,
  0.596, -0.274, -0.322,
  0.211, -0.523, 0.312,
];

// Computed exact inverse of RGB_TO_YIQ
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

// ---------- Spatial Pyramids ----------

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
  // 5-tap Burt-Adelson kernel [1, 4, 6, 4, 1] / 16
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
  // Zero-insert 2x upsample + 2 * [1, 4, 6, 4, 1]/16 separable filter
  // For even target indices (2k): (s[k-1] + 6*s[k] + s[k+1]) / 8
  // For odd target indices (2k+1): (4*s[k] + 4*s[k+1]) / 8 = 0.5*(s[k] + s[k+1])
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

// ---------- Temporal Bandpass Filters ----------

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

interface BluesteinPlan {
  n: number;
  m: number;
  chirpR: Float64Array;
  chirpI: Float64Array;
  bFftR: Float64Array;
  bFftI: Float64Array;
  passMask: Uint8Array;
}

function createBluesteinPlan(n: number, fps: number, fLow: number, fHigh: number): BluesteinPlan {
  let m = 1;
  while (m < 2 * n - 1) m <<= 1;

  const chirpR = new Float64Array(n);
  const chirpI = new Float64Array(n);
  for (let k = 0; k < n; k++) {
    const angle = (Math.PI * ((k * k) % (2 * n))) / n;
    chirpR[k] = Math.cos(angle);
    chirpI[k] = -Math.sin(angle);
  }

  const bFftR = new Float64Array(m);
  const bFftI = new Float64Array(m);
  bFftR[0] = chirpR[0];
  bFftI[0] = -chirpI[0];
  for (let k = 1; k < n; k++) {
    bFftR[k] = chirpR[k];
    bFftI[k] = -chirpI[k];
    bFftR[m - k] = chirpR[k];
    bFftI[m - k] = -chirpI[k];
  }
  fftRadix2(bFftR, bFftI, false);

  const passMask = new Uint8Array(n);
  for (let k = 0; k < n; k++) {
    const bin = k <= n / 2 ? k : n - k;
    const freq = (bin * fps) / n;
    if (freq >= fLow && freq <= fHigh) {
      passMask[k] = 1;
    }
  }

  return { n, m, chirpR, chirpI, bFftR, bFftI, passMask };
}

function bluesteinTransform(
  inR: Float64Array,
  inI: Float64Array,
  plan: BluesteinPlan,
  inverse: boolean,
  aR: Float64Array,
  aI: Float64Array,
  outR: Float64Array,
  outI: Float64Array,
): void {
  const { n, m, chirpR, chirpI, bFftR, bFftI } = plan;
  aR.fill(0);
  aI.fill(0);

  if (!inverse) {
    for (let k = 0; k < n; k++) {
      aR[k] = inR[k] * chirpR[k] - inI[k] * chirpI[k];
      aI[k] = inR[k] * chirpI[k] + inI[k] * chirpR[k];
    }
  } else {
    // IDFT(X) = conj(DFT(conj(X))) / n
    for (let k = 0; k < n; k++) {
      const xr = inR[k];
      const xi = -inI[k];
      aR[k] = xr * chirpR[k] - xi * chirpI[k];
      aI[k] = xr * chirpI[k] + xi * chirpR[k];
    }
  }

  fftRadix2(aR, aI, false);
  for (let k = 0; k < m; k++) {
    const ar = aR[k];
    const ai = aI[k];
    aR[k] = ar * bFftR[k] - ai * bFftI[k];
    aI[k] = ar * bFftI[k] + ai * bFftR[k];
  }
  fftRadix2(aR, aI, true);

  if (!inverse) {
    for (let k = 0; k < n; k++) {
      outR[k] = aR[k] * chirpR[k] - aI[k] * chirpI[k];
      outI[k] = aR[k] * chirpI[k] + aI[k] * chirpR[k];
    }
  } else {
    const invN = 1 / n;
    for (let k = 0; k < n; k++) {
      const xr = aR[k] * chirpR[k] - aI[k] * chirpI[k];
      const xi = aR[k] * chirpI[k] + aI[k] * chirpR[k];
      outR[k] = xr * invN;
      outI[k] = -xi * invN;
    }
  }
}

export function idealBandpassVolume(
  frames: Float32Array[],
  fps: number,
  fLow: number,
  fHigh: number,
): Float32Array[] {
  const nFrames = frames.length;
  const nElems = frames[0].length;
  const out = Array.from({ length: nFrames }, () => new Float32Array(nElems));
  if (nFrames < 2) return out;

  const plan = createBluesteinPlan(nFrames, fps, fLow, fHigh);
  const inR = new Float64Array(nFrames);
  const inI = new Float64Array(nFrames);
  const specR = new Float64Array(nFrames);
  const specI = new Float64Array(nFrames);
  const recR = new Float64Array(nFrames);
  const recI = new Float64Array(nFrames);
  const scratchR = new Float64Array(plan.m);
  const scratchI = new Float64Array(plan.m);

  for (let idx = 0; idx < nElems; idx++) {
    for (let t = 0; t < nFrames; t++) {
      inR[t] = frames[t][idx];
      inI[t] = 0;
    }
    bluesteinTransform(inR, inI, plan, false, scratchR, scratchI, specR, specI);
    for (let k = 0; k < nFrames; k++) {
      if (!plan.passMask[k]) {
        specR[k] = 0;
        specI[k] = 0;
      }
    }
    bluesteinTransform(specR, specI, plan, true, scratchR, scratchI, recR, recI);
    for (let t = 0; t < nFrames; t++) {
      out[t][idx] = recR[t];
    }
  }
  return out;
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

  // Lowpass order-2 prototype pole p = (-1 + i) / sqrt(2)
  const pr = -Math.SQRT1_2;
  const pi = Math.SQRT1_2;
  const bpr = bw * pr;
  const bpi = bw * pi;

  // Discriminant D = (B*p)^2 - 4 * w0^2
  const dr = bpr * bpr - bpi * bpi - 4 * w0Sq;
  const di = 2 * bpr * bpi;
  const dMag = Math.hypot(dr, di);
  const sr = Math.sqrt(0.5 * (dMag + dr));
  const si = (di >= 0 ? 1 : -1) * Math.sqrt(0.5 * (dMag - dr));

  // Two conjugate pole pairs in s-plane
  const sPoles: Array<[number, number]> = [
    [0.5 * (bpr + sr), 0.5 * (bpi + si)],
    [0.5 * (bpr - sr), 0.5 * (bpi - si)],
  ];

  // Bilinear transform z = (1 + s) / (1 - s)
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

  // Normalize cascade gain to 1.0 at center frequency omega0 = 2 * atan(sqrt(w0Sq))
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

function runSosFilter(
  sig: Float64Array,
  len: number,
  sections: BiquadSos[],
): void {
  for (const s of sections) {
    // Steady-state initial conditions for step x[0]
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

export function butterworthBandpassVolume(
  frames: Float32Array[],
  fps: number,
  fLow: number,
  fHigh: number,
): Float32Array[] {
  const nFrames = frames.length;
  const nElems = frames[0].length;
  if (nFrames < 6) {
    return idealBandpassVolume(frames, fps, fLow, fHigh);
  }

  const out = Array.from({ length: nFrames }, () => new Float32Array(nElems));
  const sections = designButterworthOrder2Bandpass(fps, fLow, fHigh);
  const padLen = Math.min(nFrames - 1, 15);
  const totalLen = nFrames + 2 * padLen;
  const buf = new Float64Array(totalLen);

  for (let idx = 0; idx < nElems; idx++) {
    const first = frames[0][idx];
    const last = frames[nFrames - 1][idx];

    // Odd-reflection padding (matches scipy.signal.sosfiltfilt)
    for (let p = 0; p < padLen; p++) {
      buf[p] = 2 * first - frames[padLen - p][idx];
    }
    for (let t = 0; t < nFrames; t++) {
      buf[padLen + t] = frames[t][idx];
    }
    for (let p = 0; p < padLen; p++) {
      buf[padLen + nFrames + p] = 2 * last - frames[nFrames - 2 - p][idx];
    }

    runSosFilter(buf, totalLen, sections);
    buf.reverse();
    runSosFilter(buf, totalLen, sections);
    buf.reverse();

    for (let t = 0; t < nFrames; t++) {
      out[t][idx] = buf[padLen + t];
    }
  }

  return out;
}

function applyTemporalFilterVolume(
  frames: Float32Array[],
  fps: number,
  fLow: number,
  fHigh: number,
  filterType: 'butterworth' | 'ideal',
): Float32Array[] {
  if (filterType === 'ideal') {
    return idealBandpassVolume(frames, fps, fLow, fHigh);
  }
  return butterworthBandpassVolume(frames, fps, fLow, fHigh);
}

// ---------- Pipeline Helpers & Orchestrator ----------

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

  const filtered = applyTemporalFilterVolume(
    coarsest,
    fps,
    params.f_low,
    params.f_high,
    params.filter_type,
  );

  const alpha = params.alpha;
  const chrom = params.chrom_attenuation;
  for (let t = 0; t < nFrames; t++) {
    const arr = filtered[t];
    for (let i = 0; i < arr.length; i += 3) {
      arr[i] *= alpha;
      arr[i + 1] *= alpha * chrom;
      arr[i + 2] *= alpha * chrom;
    }
  }

  return filtered.map((lvl) => upsampleLevelToShape(lvl, shapes));
}

function computeMotionDeltaYiq(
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
  const deltaVolumes: Float32Array[][] = new Array(effLevels);

  for (let l = 0; l < effLevels - 1; l++) {
    const stepFromCoarsest = effLevels - 2 - l;
    const lambdaL = lambdaMax / Math.pow(2, stepFromCoarsest);
    const alphaEff = Math.min(
      params.alpha,
      Math.max(0, lambdaL / (8.0 * Math.max(1e-6, deltaParam)) - 1.0),
    );

    if (alphaEff <= 1e-6) {
      const len = pyrVolumes[l][0].length;
      deltaVolumes[l] = Array.from({ length: nFrames }, () => new Float32Array(len));
    } else {
      const filtered = applyTemporalFilterVolume(
        pyrVolumes[l],
        fps,
        params.f_low,
        params.f_high,
        params.filter_type,
      );
      const chromScale = alphaEff * params.chrom_attenuation;
      for (let t = 0; t < nFrames; t++) {
        const arr = filtered[t];
        for (let i = 0; i < arr.length; i += 3) {
          arr[i] *= alphaEff;
          arr[i + 1] *= chromScale;
          arr[i + 2] *= chromScale;
        }
      }
      deltaVolumes[l] = filtered;
    }
  }

  // Zero coarsest DC residual
  const dcLen = pyrVolumes[effLevels - 1][0].length;
  deltaVolumes[effLevels - 1] = Array.from({ length: nFrames }, () => new Float32Array(dcLen));

  const deltaYiq: Float32Array[] = new Array(nFrames);
  for (let t = 0; t < nFrames; t++) {
    const framePyr: PyramidLevel[] = deltaVolumes.map((vol, l) => ({
      data: vol[t],
      width: levelShapes[l].width,
      height: levelShapes[l].height,
    }));
    deltaYiq[t] = collapseLaplacianPyramid(framePyr);
  }
  return deltaYiq;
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
    // Combine rectangular border feather with foreground affinity so sliding background corners don't halo
    combined[i] = edgeMask[i] * Math.min(1, fgWeights[i] * 1.35);
  }
  return combined;
}

function cropRgbaRoi(
  framesRgba: Uint8ClampedArray[],
  width: number,
  roi: [number, number, number, number],
): Uint8ClampedArray[] {
  const [rx, ry, rw, rh] = roi;
  return framesRgba.map((frame) => {
    const patch = new Uint8ClampedArray(rw * rh * 4);
    for (let y = 0; y < rh; y++) {
      const srcStart = ((ry + y) * width + rx) * 4;
      patch.set(frame.subarray(srcStart, srcStart + rw * 4), y * rw * 4);
    }
    return patch;
  });
}

export function runBrowserEvmPipeline(
  framesRgba: Uint8ClampedArray[],
  width: number,
  height: number,
  fps: number,
  params: EVMParams,
  origSize: [number, number] = [width, height],
  onProgress?: ProgressCallback,
): { magnifiedFramesRgba: Uint8ClampedArray[]; metrics: JobMetrics } {
  const t0 = performance.now();
  const nFrames = framesRgba.length;
  const scaledRoi = scaleAndClampRoi(params.roi, origSize, [width, height]);
  const isObjectTrack = params.tracking_mode === 'object_track' && scaledRoi !== null;
  const isRoiMode = (params.tracking_mode === 'roi_crop' || isObjectTrack) && scaledRoi !== null;

  let mseBefore: number | null = null;
  let mseAfter: number | null = null;
  let reductionPct: number | null = null;
  let transforms: SimilarityTransform[] | null = null;
  let trackedBoxes: number[][] | null = null;
  let nonRigidMeshes: NonRigidMeshGrid[] | null = null;
  let stabRgba: Uint8ClampedArray[];
  let refinedRoiRgba: Uint8ClampedArray[] | null = null;

  if (params.stabilize) {
    onProgress?.(
      'stabilizing',
      15,
      isObjectTrack ? 'Locking onto moving target object' : 'Tracking camera shake on-device',
    );
    mseBefore = computeMotionMseRgba(
      framesRgba,
      width,
      height,
      24,
      isRoiMode ? scaledRoi : null,
    );

    if (isObjectTrack && scaledRoi) {
      const objRes = computeObjectTransforms(framesRgba, width, height, scaledRoi, (frac) => {
        onProgress?.('stabilizing', 15 + 22 * frac, 'Tracking target translation, rotation & scale');
      });
      transforms = objRes.transforms;
      trackedBoxes = objRes.trackedBoxes;
    } else {
      transforms = computeRigidTransforms(framesRgba, width, height, scaledRoi, (frac) => {
        onProgress?.('stabilizing', 15 + 22 * frac, 'Tracking motion across frames');
      });
    }

    stabRgba = warpRgbaFrames(framesRgba, width, height, transforms);

    if (isObjectTrack && scaledRoi && params.non_rigid_refinement) {
      onProgress?.('stabilizing', 40, 'Refining coarse limb flex inside target ROI');
      const [, , rw, rh] = scaledRoi;
      const croppedStab = cropRgbaRoi(stabRgba, width, scaledRoi);
      const nrRes = refineNonRigidRoiRgba(croppedStab, rw, rh);
      refinedRoiRgba = nrRes.refinedFrames;
      nonRigidMeshes = nrRes.meshes;
      mseAfter = computeMotionMseRgba(refinedRoiRgba, rw, rh, 4, null);
    } else {
      mseAfter = computeMotionMseRgba(
        stabRgba,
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
    stabRgba = framesRgba;
  }

  onProgress?.('filtering', 48, `Running ${params.mode} magnification (${params.filter_type})`);
  const stabYiq = stabRgba.map(rgbaToYiqFloat3);

  let deltaYiq: Float32Array[];
  let roiDeltaForUnwarp: Float32Array[] | null = null;

  if (isRoiMode && scaledRoi) {
    const [rx, ry, rw, rh] = scaledRoi;
    const roiYiq = refinedRoiRgba
      ? refinedRoiRgba.map(rgbaToYiqFloat3)
      : stabYiq.map((frame) => {
          const patch = new Float32Array(rw * rh * 3);
          for (let y = 0; y < rh; y++) {
            const srcStart = ((ry + y) * width + rx) * 3;
            const dstStart = y * rw * 3;
            patch.set(frame.subarray(srcStart, srcStart + rw * 3), dstStart);
          }
          return patch;
        });

    const roiDelta =
      params.mode === 'color'
        ? computeColorDeltaYiq(roiYiq, rw, rh, fps, params)
        : computeMotionDeltaYiq(roiYiq, rw, rh, fps, params);

    const feather = isObjectTrack
      ? createEllipticalForegroundFeatherMask(framesRgba[0], width, height, scaledRoi, 8)
      : createFeatherMask(rw, rh, 8);

    if (refinedRoiRgba && params.output_stabilized) {
      // Blend refined stabilized ROI smoothly into stabYiq so stabilized output shows aligned target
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
    deltaYiq =
      params.mode === 'color'
        ? computeColorDeltaYiq(stabYiq, width, height, fps, params)
        : computeMotionDeltaYiq(stabYiq, width, height, fps, params);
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
    metrics: {
      processed_width: width,
      processed_height: height,
      processing_seconds: elapsed,
      stabilization_mse_before: mseBefore !== null ? Number(mseBefore.toFixed(4)) : null,
      stabilization_mse_after: mseAfter !== null ? Number(mseAfter.toFixed(4)) : null,
      stabilization_reduction_pct: reductionPct,
      stabilization_scope: params.stabilize ? (isRoiMode ? 'roi' : 'frame') : null,
      tracked_boxes: trackedBoxes,
    },
  };
}
