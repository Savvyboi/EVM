/**
 * Coarse-to-fine 3-DOF Rigid Inverse-Compositional Lucas-Kanade (IC-LK)
 * video stabilizer & inverse warper in pure TypeScript.
 */

export interface RigidTransform {
  tx: number;
  ty: number;
  theta: number;
}

export type RoiRect = [number, number, number, number] | null;

function rgbaToGray(rgba: Uint8ClampedArray, width: number, height: number): Float32Array {
  const n = width * height;
  const gray = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const o = i * 4;
    gray[i] = 0.299 * rgba[o] + 0.587 * rgba[o + 1] + 0.114 * rgba[o + 2];
  }
  return gray;
}

function downsampleGray2x(
  src: Float32Array,
  w: number,
  h: number,
): { data: Float32Array; w: number; h: number } {
  const nw = Math.max(2, Math.floor(w / 2));
  const nh = Math.max(2, Math.floor(h / 2));
  const out = new Float32Array(nw * nh);
  for (let y = 0; y < nh; y++) {
    const sy = Math.min(h - 1, y * 2);
    const sy1 = Math.min(h - 1, sy + 1);
    for (let x = 0; x < nw; x++) {
      const sx = Math.min(w - 1, x * 2);
      const sx1 = Math.min(w - 1, sx + 1);
      out[y * nw + x] =
        0.25 * (src[sy * w + sx] + src[sy * w + sx1] + src[sy1 * w + sx] + src[sy1 * w + sx1]);
    }
  }
  return { data: out, w: nw, h: nh };
}

function buildGrayPyramid(
  gray: Float32Array,
  width: number,
  height: number,
  levels = 3,
): Array<{ data: Float32Array; w: number; h: number }> {
  const pyr: Array<{ data: Float32Array; w: number; h: number }> = [
    { data: gray, w: width, h: height },
  ];
  for (let l = 1; l < levels; l++) {
    const prev = pyr[l - 1];
    if (prev.w < 16 || prev.h < 16) break;
    pyr.push(downsampleGray2x(prev.data, prev.w, prev.h));
  }
  return pyr;
}

function solveSymmetric3x3(H: Float64Array, b: Float64Array): [number, number, number] | null {
  // Gaussian elimination with partial pivoting for 3x3 system H * dp = b
  const A = [
    [H[0], H[1], H[2], b[0]],
    [H[3], H[4], H[5], b[1]],
    [H[6], H[7], H[8], b[2]],
  ];

  for (let col = 0; col < 3; col++) {
    let pivotRow = col;
    let maxVal = Math.abs(A[col][col]);
    for (let r = col + 1; r < 3; r++) {
      const v = Math.abs(A[r][col]);
      if (v > maxVal) {
        maxVal = v;
        pivotRow = r;
      }
    }
    if (maxVal < 1e-9) return null;
    if (pivotRow !== col) {
      const tmp = A[col];
      A[col] = A[pivotRow];
      A[pivotRow] = tmp;
    }
    const diag = A[col][col];
    for (let r = col + 1; r < 3; r++) {
      const factor = A[r][col] / diag;
      for (let c = col; c < 4; c++) {
        A[r][c] -= factor * A[col][c];
      }
    }
  }

  const x2 = A[2][3] / A[2][2];
  const x1 = (A[1][3] - A[1][2] * x2) / A[1][1];
  const x0 = (A[0][3] - A[0][1] * x1 - A[0][2] * x2) / A[0][0];
  if (!Number.isFinite(x0) || !Number.isFinite(x1) || !Number.isFinite(x2)) return null;
  return [x0, x1, x2];
}

interface LevelTemplate {
  w: number;
  h: number;
  cx: number;
  cy: number;
  px: Float32Array;
  py: Float32Array;
  tVal: Float32Array;
  j0: Float32Array;
  j1: Float32Array;
  j2: Float32Array;
  count: number;
}

function buildLevelTemplate(
  data: Float32Array,
  w: number,
  h: number,
  roiScaled: [number, number, number, number] | null,
  stride: number,
): LevelTemplate {
  const cx = w / 2;
  const cy = h / 2;
  const margin = Math.max(2, Math.min(8, Math.floor(Math.min(w, h) / 10)));

  let xMin = margin;
  let yMin = margin;
  let xMax = w - margin;
  let yMax = h - margin;

  if (roiScaled) {
    xMin = Math.max(margin, roiScaled[0]);
    yMin = Math.max(margin, roiScaled[1]);
    xMax = Math.min(w - margin, roiScaled[0] + roiScaled[2]);
    yMax = Math.min(h - margin, roiScaled[1] + roiScaled[3]);
    if (xMax - xMin < 8 || yMax - yMin < 8) {
      xMin = margin;
      yMin = margin;
      xMax = w - margin;
      yMax = h - margin;
    }
  }

  const xs: number[] = [];
  const ys: number[] = [];
  const tv: number[] = [];
  const j0s: number[] = [];
  const j1s: number[] = [];
  const j2s: number[] = [];

  for (let y = yMin; y < yMax; y += stride) {
    for (let x = xMin; x < xMax; x += stride) {
      const idx = y * w + x;
      const ix = 0.5 * (data[idx + 1] - data[idx - 1]);
      const iy = 0.5 * (data[idx + w] - data[idx - w]);
      if (ix * ix + iy * iy < 4.0) continue; // skip flat textureless pixels
      xs.push(x);
      ys.push(y);
      tv.push(data[idx]);
      j0s.push(ix);
      j1s.push(iy);
      j2s.push(-ix * (y - cy) + iy * (x - cx));
    }
  }

  // Fallback to full frame if ROI lacked textured pixels
  if (xs.length < 40 && roiScaled) {
    return buildLevelTemplate(data, w, h, null, stride);
  }

  return {
    w,
    h,
    cx,
    cy,
    px: Float32Array.from(xs),
    py: Float32Array.from(ys),
    tVal: Float32Array.from(tv),
    j0: Float32Array.from(j0s),
    j1: Float32Array.from(j1s),
    j2: Float32Array.from(j2s),
    count: xs.length,
  };
}

export function computeRigidTransforms(
  framesRgba: Uint8ClampedArray[],
  width: number,
  height: number,
  roi: RoiRect = null,
  onProgress?: (frac: number) => void,
): RigidTransform[] {
  const nFrames = framesRgba.length;
  if (nFrames === 0) return [];

  const transforms: RigidTransform[] = [{ tx: 0, ty: 0, theta: 0 }];
  if (nFrames === 1) {
    onProgress?.(1);
    return transforms;
  }

  const gray0 = rgbaToGray(framesRgba[0], width, height);
  const pyr0 = buildGrayPyramid(gray0, width, height, 3);
  const numLevels = pyr0.length;

  const templates: LevelTemplate[] = pyr0.map((lvl, lIdx) => {
    const scale = 1 / Math.pow(2, lIdx);
    const roiScaled: [number, number, number, number] | null = roi
      ? [
          Math.round(roi[0] * scale),
          Math.round(roi[1] * scale),
          Math.round(roi[2] * scale),
          Math.round(roi[3] * scale),
        ]
      : null;
    const stride = lIdx === 0 ? 2 : 1;
    return buildLevelTemplate(lvl.data, lvl.w, lvl.h, roiScaled, stride);
  });

  const H = new Float64Array(9);
  const b = new Float64Array(3);
  const huberTau = 15.0;

  let prevTx = 0;
  let prevTy = 0;
  let prevTheta = 0;

  for (let t = 1; t < nFrames; t++) {
    const grayT = rgbaToGray(framesRgba[t], width, height);
    const pyrT = buildGrayPyramid(grayT, width, height, numLevels);

    // Seed from previous frame at coarsest scale
    const coarsestScale = 1 / Math.pow(2, numLevels - 1);
    let tx = prevTx * coarsestScale;
    let ty = prevTy * coarsestScale;
    let theta = prevTheta;

    for (let l = numLevels - 1; l >= 0; l--) {
      const tmpl = templates[l];
      const imgT = pyrT[l].data;
      const w = tmpl.w;
      const h = tmpl.h;
      const cx = tmpl.cx;
      const cy = tmpl.cy;

      if (tmpl.count >= 12) {
        const maxIters = l === 0 ? 8 : 12;
        for (let iter = 0; iter < maxIters; iter++) {
          const cosT = Math.cos(theta);
          const sinT = Math.sin(theta);

          H.fill(0);
          b.fill(0);
          let validCount = 0;

          for (let k = 0; k < tmpl.count; k++) {
            const dx = tmpl.px[k] - cx;
            const dy = tmpl.py[k] - cy;
            const wx = cx + dx * cosT - dy * sinT + tx;
            const wy = cy + dx * sinT + dy * cosT + ty;

            if (wx < 0 || wx >= w - 1.001 || wy < 0 || wy >= h - 1.001) continue;

            const x0 = Math.floor(wx);
            const y0 = Math.floor(wy);
            const fx = wx - x0;
            const fy = wy - y0;
            const o = y0 * w + x0;
            const sampled =
              (1 - fx) * (1 - fy) * imgT[o] +
              fx * (1 - fy) * imgT[o + 1] +
              (1 - fx) * fy * imgT[o + w] +
              fx * fy * imgT[o + w + 1];

            const err = sampled - tmpl.tVal[k];
            const absErr = Math.abs(err);
            const weight = absErr > huberTau ? huberTau / absErr : 1.0;

            const j0 = tmpl.j0[k];
            const j1 = tmpl.j1[k];
            const j2 = tmpl.j2[k];
            const wj0 = weight * j0;
            const wj1 = weight * j1;
            const wj2 = weight * j2;

            H[0] += wj0 * j0;
            H[1] += wj0 * j1;
            H[2] += wj0 * j2;
            H[4] += wj1 * j1;
            H[5] += wj1 * j2;
            H[8] += wj2 * j2;

            b[0] += wj0 * err;
            b[1] += wj1 * err;
            b[2] += wj2 * err;
            validCount++;
          }

          if (validCount < 10) break;
          H[3] = H[1];
          H[6] = H[2];
          H[7] = H[5];

          // Light Levenberg-Marquardt damping on rotation diagonal
          H[8] += 1e-3;

          const dp = solveSymmetric3x3(H, b);
          if (!dp) break;

          const [dtx, dty, dtheta] = dp;
          if (!Number.isFinite(dtx) || Math.abs(dtx) > 40 || Math.abs(dty) > 40) break;

          // Baker-Matthews inverse composition: W(p_new) = W(p) o W(dp)^-1
          const cd = Math.cos(dtheta);
          const sd = Math.sin(dtheta);
          const ix = -(dtx * cd + dty * sd);
          const iy = -(-dtx * sd + dty * cd);

          tx += ix * cosT - iy * sinT;
          ty += ix * sinT + iy * cosT;
          theta -= dtheta;

          if (Math.abs(dtx) < 0.01 && Math.abs(dty) < 0.01 && Math.abs(dtheta) < 1e-4) {
            break;
          }
        }
      }

      if (l > 0) {
        tx *= 2.0;
        ty *= 2.0;
      }
    }

    // Sanity clamp in case a frame is completely occluded/corrupted
    if (!Number.isFinite(tx) || !Number.isFinite(ty) || !Number.isFinite(theta)) {
      tx = prevTx;
      ty = prevTy;
      theta = prevTheta;
    }

    transforms.push({ tx, ty, theta });
    prevTx = tx;
    prevTy = ty;
    prevTheta = theta;
    onProgress?.((t + 1) / nFrames);
  }

  return transforms;
}

export function warpRgbaFrames(
  framesRgba: Uint8ClampedArray[],
  width: number,
  height: number,
  transforms: RigidTransform[],
): Uint8ClampedArray[] {
  const cx = width / 2;
  const cy = height / 2;

  return framesRgba.map((frame, t) => {
    const { tx, ty, theta } = transforms[t];
    if (Math.abs(tx) < 1e-5 && Math.abs(ty) < 1e-5 && Math.abs(theta) < 1e-6) {
      return new Uint8ClampedArray(frame);
    }
    const cosT = Math.cos(theta);
    const sinT = Math.sin(theta);
    const out = new Uint8ClampedArray(frame.length);

    for (let y = 0; y < height; y++) {
      const dy = y - cy;
      for (let x = 0; x < width; x++) {
        const dx = x - cx;
        const wx = Math.min(width - 1.0001, Math.max(0, cx + dx * cosT - dy * sinT + tx));
        const wy = Math.min(height - 1.0001, Math.max(0, cy + dx * sinT + dy * cosT + ty));

        const x0 = Math.floor(wx);
        const y0 = Math.floor(wy);
        const x1 = Math.min(width - 1, x0 + 1);
        const y1 = Math.min(height - 1, y0 + 1);
        const fx = wx - x0;
        const fy = wy - y0;
        const w00 = (1 - fx) * (1 - fy);
        const w10 = fx * (1 - fy);
        const w01 = (1 - fx) * fy;
        const w11 = fx * fy;

        const o00 = (y0 * width + x0) * 4;
        const o10 = (y0 * width + x1) * 4;
        const o01 = (y1 * width + x0) * 4;
        const o11 = (y1 * width + x1) * 4;
        const dst = (y * width + x) * 4;

        out[dst] = Math.round(w00 * frame[o00] + w10 * frame[o10] + w01 * frame[o01] + w11 * frame[o11]);
        out[dst + 1] = Math.round(
          w00 * frame[o00 + 1] + w10 * frame[o10 + 1] + w01 * frame[o01 + 1] + w11 * frame[o11 + 1],
        );
        out[dst + 2] = Math.round(
          w00 * frame[o00 + 2] + w10 * frame[o10 + 2] + w01 * frame[o01 + 2] + w11 * frame[o11 + 2],
        );
        out[dst + 3] = 255;
      }
    }
    return out;
  });
}

export function unwarpFloat3Frames(
  framesF3: Float32Array[],
  width: number,
  height: number,
  transforms: RigidTransform[],
  borderMode: 'replicate' | 'zero' = 'zero',
): Float32Array[] {
  const cx = width / 2;
  const cy = height / 2;

  return framesF3.map((frame, t) => {
    const { tx, ty, theta } = transforms[t];
    const cosT = Math.cos(theta);
    const sinT = Math.sin(theta);
    const out = new Float32Array(frame.length);

    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        // Inverse of W(p): x_stab = cx + R(-theta) * (x_orig - c - t)
        const ox = x - cx - tx;
        const oy = y - cy - ty;
        let sx = cx + ox * cosT + oy * sinT;
        let sy = cy - ox * sinT + oy * cosT;

        if (borderMode === 'zero') {
          if (sx < 0 || sx > width - 1 || sy < 0 || sy > height - 1) {
            continue;
          }
        } else {
          sx = Math.min(width - 1.0001, Math.max(0, sx));
          sy = Math.min(height - 1.0001, Math.max(0, sy));
        }

        const x0 = Math.floor(sx);
        const y0 = Math.floor(sy);
        const x1 = Math.min(width - 1, x0 + 1);
        const y1 = Math.min(height - 1, y0 + 1);
        const fx = sx - x0;
        const fy = sy - y0;
        const w00 = (1 - fx) * (1 - fy);
        const w10 = fx * (1 - fy);
        const w01 = (1 - fx) * fy;
        const w11 = fx * fy;

        const o00 = (y0 * width + x0) * 3;
        const o10 = (y0 * width + x1) * 3;
        const o01 = (y1 * width + x0) * 3;
        const o11 = (y1 * width + x1) * 3;
        const dst = (y * width + x) * 3;

        out[dst] = w00 * frame[o00] + w10 * frame[o10] + w01 * frame[o01] + w11 * frame[o11];
        out[dst + 1] =
          w00 * frame[o00 + 1] + w10 * frame[o10 + 1] + w01 * frame[o01 + 1] + w11 * frame[o11 + 1];
        out[dst + 2] =
          w00 * frame[o00 + 2] + w10 * frame[o10 + 2] + w01 * frame[o01 + 2] + w11 * frame[o11 + 2];
      }
    }
    return out;
  });
}

export function computeMotionMseRgba(
  framesRgba: Uint8ClampedArray[],
  width: number,
  height: number,
  cropMargin = 24,
): number {
  if (framesRgba.length < 2) return 0;
  const m = Math.min(cropMargin, Math.max(0, Math.floor(Math.min(width, height) / 8)));
  let totalSq = 0;
  let count = 0;

  for (let t = 1; t < framesRgba.length; t++) {
    const a = framesRgba[t - 1];
    const b = framesRgba[t];
    for (let y = m; y < height - m; y++) {
      for (let x = m; x < width - m; x++) {
        const o = (y * width + x) * 4;
        const dr = b[o] - a[o];
        const dg = b[o + 1] - a[o + 1];
        const db = b[o + 2] - a[o + 2];
        totalSq += dr * dr + dg * dg + db * db;
        count += 3;
      }
    }
  }
  return count > 0 ? totalSq / count : 0;
}
