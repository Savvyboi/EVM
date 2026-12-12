/**
 * Coarse-to-fine 4-DOF Similarity Inverse-Compositional Lucas-Kanade (IC-LK)
 * global & moving-object stabilizer, plus coarse regularized non-rigid mesh refinement.
 */

export interface SimilarityTransform {
  tx: number;
  ty: number;
  theta: number;
  scale: number;
  cx: number;
  cy: number;
}

export type RigidTransform = SimilarityTransform;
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

function solveLinear4x4(H: Float64Array, b: Float64Array): [number, number, number, number] | null {
  const A = [
    [H[0], H[1], H[2], H[3], b[0]],
    [H[4], H[5], H[6], H[7], b[1]],
    [H[8], H[9], H[10], H[11], b[2]],
    [H[12], H[13], H[14], H[15], b[3]],
  ];

  for (let col = 0; col < 4; col++) {
    let pivotRow = col;
    let maxVal = Math.abs(A[col][col]);
    for (let r = col + 1; r < 4; r++) {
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
    for (let r = col + 1; r < 4; r++) {
      const factor = A[r][col] / diag;
      for (let c = col; c < 5; c++) {
        A[r][c] -= factor * A[col][c];
      }
    }
  }

  const x3 = A[3][4] / A[3][3];
  const x2 = (A[2][4] - A[2][3] * x3) / A[2][2];
  const x1 = (A[1][4] - A[1][2] * x2 - A[1][3] * x3) / A[1][1];
  const x0 = (A[0][4] - A[0][1] * x1 - A[0][2] * x2 - A[0][3] * x3) / A[0][0];
  if (!Number.isFinite(x0) || !Number.isFinite(x1) || !Number.isFinite(x2) || !Number.isFinite(x3)) {
    return null;
  }
  return [x0, x1, x2, x3];
}

export function buildForegroundWeights(
  rgba: Uint8ClampedArray,
  width: number,
  height: number,
  roi: [number, number, number, number],
): Float32Array {
  const [rx, ry, rw, rh] = roi;
  // Estimate background color from a 3px ring outside the ROI (or ROI corners if touching frame edge)
  let bgR = 0;
  let bgG = 0;
  let bgB = 0;
  let bgCount = 0;

  const xStart = Math.max(0, rx - 4);
  const yStart = Math.max(0, ry - 4);
  const xEnd = Math.min(width - 1, rx + rw + 3);
  const yEnd = Math.min(height - 1, ry + rh + 3);

  for (let y = yStart; y <= yEnd; y++) {
    for (let x = xStart; x <= xEnd; x++) {
      const insideRoi = x >= rx && x < rx + rw && y >= ry && y < ry + rh;
      if (insideRoi) continue;
      const o = (y * width + x) * 4;
      bgR += rgba[o];
      bgG += rgba[o + 1];
      bgB += rgba[o + 2];
      bgCount++;
    }
  }

  const hasBorder = bgCount >= 8;
  if (hasBorder) {
    bgR /= bgCount;
    bgG /= bgCount;
    bgB /= bgCount;
  }

  const weights = new Float32Array(rw * rh);
  const halfW = Math.max(1, rw * 0.5);
  const halfH = Math.max(1, rh * 0.5);

  for (let ly = 0; ly < rh; ly++) {
    const ny = (ly + 0.5 - halfH) / halfH;
    for (let lx = 0; lx < rw; lx++) {
      const nx = (lx + 0.5 - halfW) / halfW;
      // Smooth elliptical center prior inside the ROI
      const r2 = nx * nx + ny * ny;
      const spatialPrior = Math.max(0.08, Math.min(1.0, Math.exp(-1.1 * Math.max(0, r2 - 0.35))));

      let colorContrast = 1.0;
      if (hasBorder) {
        const o = ((ry + ly) * width + (rx + lx)) * 4;
        const diff = Math.hypot(rgba[o] - bgR, rgba[o + 1] - bgG, rgba[o + 2] - bgB);
        // Downweight pixels near ROI corners that match surrounding background color
        if (r2 > 0.65 && diff < 22) {
          colorContrast = 0.2;
        }
      }

      weights[ly * rw + lx] = spatialPrior * colorContrast;
    }
  }
  return weights;
}

interface LevelTemplate {
  w: number;
  h: number;
  cx: number;
  cy: number;
  px: Float32Array;
  py: Float32Array;
  tVal: Float32Array;
  priorW: Float32Array;
  j0: Float32Array;
  j1: Float32Array;
  j2: Float32Array;
  j3: Float32Array;
  count: number;
}

function buildLevelTemplate(
  data: Float32Array,
  w: number,
  h: number,
  roiScaled: [number, number, number, number] | null,
  stride: number,
  fgWeights: Float32Array | null,
  fgRoi: [number, number, number, number] | null,
  allowScale: boolean,
): LevelTemplate {
  const cx = roiScaled ? roiScaled[0] + roiScaled[2] / 2 : w / 2;
  const cy = roiScaled ? roiScaled[1] + roiScaled[3] / 2 : h / 2;
  const edgePad = Math.max(1, Math.min(4, Math.floor(Math.min(w, h) / 16)));

  let xMin = edgePad;
  let yMin = edgePad;
  let xMax = w - edgePad;
  let yMax = h - edgePad;

  if (roiScaled) {
    xMin = Math.max(1, roiScaled[0]);
    yMin = Math.max(1, roiScaled[1]);
    xMax = Math.min(w - 1, roiScaled[0] + roiScaled[2]);
    yMax = Math.min(h - 1, roiScaled[1] + roiScaled[3]);
  }

  const buildWithThreshold = (gradThresh: number): LevelTemplate | null => {
    const xs: number[] = [];
    const ys: number[] = [];
    const tv: number[] = [];
    const pw: number[] = [];
    const j0s: number[] = [];
    const j1s: number[] = [];
    const j2s: number[] = [];
    const j3s: number[] = [];

    for (let y = yMin; y < yMax; y += stride) {
      for (let x = xMin; x < xMax; x += stride) {
        const idx = y * w + x;
        const ix = 0.5 * (data[idx + 1] - data[idx - 1]);
        const iy = 0.5 * (data[idx + w] - data[idx - w]);
        if (ix * ix + iy * iy < gradThresh) continue;

        let prior = 1.0;
        if (fgWeights && fgRoi && roiScaled) {
          const lx = Math.min(
            fgRoi[2] - 1,
            Math.max(0, Math.round(((x - roiScaled[0]) / Math.max(1, roiScaled[2])) * fgRoi[2])),
          );
          const ly = Math.min(
            fgRoi[3] - 1,
            Math.max(0, Math.round(((y - roiScaled[1]) / Math.max(1, roiScaled[3])) * fgRoi[3])),
          );
          prior = fgWeights[ly * fgRoi[2] + lx];
          if (prior < 0.12) continue;
        }

        const dx = x - cx;
        const dy = y - cy;
        xs.push(x);
        ys.push(y);
        tv.push(data[idx]);
        pw.push(prior);
        j0s.push(ix);
        j1s.push(iy);
        j2s.push(-ix * dy + iy * dx);
        j3s.push(allowScale ? ix * dx + iy * dy : 0);
      }
    }

    const minRequired = roiScaled ? Math.max(8, Math.min(24, Math.floor(((xMax - xMin) * (yMax - yMin)) / 16))) : 24;
    if (xs.length < minRequired) return null;

    return {
      w,
      h,
      cx,
      cy,
      px: Float32Array.from(xs),
      py: Float32Array.from(ys),
      tVal: Float32Array.from(tv),
      priorW: Float32Array.from(pw),
      j0: Float32Array.from(j0s),
      j1: Float32Array.from(j1s),
      j2: Float32Array.from(j2s),
      j3: Float32Array.from(j3s),
      count: xs.length,
    };
  };

  // Try crisp gradients first, relax threshold before ever falling back to full frame
  return (
    buildWithThreshold(4.0) ??
    buildWithThreshold(0.8) ??
    buildWithThreshold(0.05) ??
    (roiScaled
      ? buildLevelTemplate(data, w, h, null, stride, null, null, allowScale)
      : {
          w,
          h,
          cx,
          cy,
          px: new Float32Array(0),
          py: new Float32Array(0),
          tVal: new Float32Array(0),
          priorW: new Float32Array(0),
          j0: new Float32Array(0),
          j1: new Float32Array(0),
          j2: new Float32Array(0),
          j3: new Float32Array(0),
          count: 0,
        })
  );
}

function solveIcLkAtLevel(
  tmpl: LevelTemplate,
  imgT: Float32Array,
  initTx: number,
  initTy: number,
  initTheta: number,
  initScale: number,
  allowScale: boolean,
  maxIters: number,
): { tx: number; ty: number; theta: number; scale: number } {
  let tx = initTx;
  let ty = initTy;
  let theta = initTheta;
  let scale = initScale;

  if (tmpl.count < 8) {
    return { tx, ty, theta, scale };
  }

  const w = tmpl.w;
  const h = tmpl.h;
  const cx = tmpl.cx;
  const cy = tmpl.cy;
  const huberTau = 18.0;

  const H = new Float64Array(16);
  const b = new Float64Array(4);
  const sampledArr = new Float32Array(tmpl.count);
  const validMask = new Uint8Array(tmpl.count);

  for (let iter = 0; iter < maxIters; iter++) {
    const a = scale * Math.cos(theta);
    const sSin = scale * Math.sin(theta);

    let sumDiff = 0;
    let sumWeight = 0;
    let validCount = 0;

    for (let k = 0; k < tmpl.count; k++) {
      const dx = tmpl.px[k] - cx;
      const dy = tmpl.py[k] - cy;
      const wx = cx + a * dx - sSin * dy + tx;
      const wy = cy + sSin * dx + a * dy + ty;

      if (wx < 0 || wx >= w - 1.001 || wy < 0 || wy >= h - 1.001) {
        validMask[k] = 0;
        continue;
      }

      const x0 = Math.floor(wx);
      const y0 = Math.floor(wy);
      const fx = wx - x0;
      const fy = wy - y0;
      const o = y0 * w + x0;
      const val =
        (1 - fx) * (1 - fy) * imgT[o] +
        fx * (1 - fy) * imgT[o + 1] +
        (1 - fx) * fy * imgT[o + w] +
        fx * fy * imgT[o + w + 1];

      sampledArr[k] = val;
      validMask[k] = 1;
      const pw = tmpl.priorW[k];
      sumDiff += pw * (val - tmpl.tVal[k]);
      sumWeight += pw;
      validCount++;
    }

    if (validCount < 8 || sumWeight <= 1e-6) break;

    // Zero-mean illumination offset removal so shading changes on moving objects don't drift
    const meanOffset = sumDiff / sumWeight;

    H.fill(0);
    b.fill(0);

    for (let k = 0; k < tmpl.count; k++) {
      if (!validMask[k]) continue;
      const err = sampledArr[k] - tmpl.tVal[k] - meanOffset;
      const absErr = Math.abs(err);
      const huber = absErr > huberTau ? huberTau / absErr : 1.0;
      const weight = tmpl.priorW[k] * huber;

      const j0 = tmpl.j0[k];
      const j1 = tmpl.j1[k];
      const j2 = tmpl.j2[k];
      const j3 = tmpl.j3[k];
      const w0 = weight * j0;
      const w1 = weight * j1;
      const w2 = weight * j2;
      const w3 = weight * j3;

      H[0] += w0 * j0;
      H[1] += w0 * j1;
      H[2] += w0 * j2;
      H[3] += w0 * j3;
      H[5] += w1 * j1;
      H[6] += w1 * j2;
      H[7] += w1 * j3;
      H[10] += w2 * j2;
      H[11] += w2 * j3;
      H[15] += w3 * j3;

      b[0] += w0 * err;
      b[1] += w1 * err;
      b[2] += w2 * err;
      b[3] += w3 * err;
    }

    H[4] = H[1];
    H[8] = H[2];
    H[9] = H[6];
    H[12] = H[3];
    H[13] = H[7];
    H[14] = H[11];

    // Regularize rotation and scale (if disabled, lock ds = 0)
    H[10] += 1e-2;
    H[15] = allowScale ? H[15] + 1e-2 : 1.0;
    if (!allowScale) b[3] = 0;

    const dp = solveLinear4x4(H, b);
    if (!dp) break;

    const [dtx, dty, dtheta, dscale] = dp;
    if (
      !Number.isFinite(dtx) ||
      Math.abs(dtx) > 45 ||
      Math.abs(dty) > 45 ||
      Math.abs(dtheta) > 0.5
    ) {
      break;
    }

    // Baker-Matthews SE(2)+Scale inverse composition: W(p_new) = W(p) o W(dp)^-1
    const sd = allowScale ? Math.min(1.15, Math.max(0.85, 1.0 + dscale)) : 1.0;
    const invSd = 1.0 / sd;
    const cd = Math.cos(dtheta);
    const sdSin = Math.sin(dtheta);
    const ix = -invSd * (dtx * cd + dty * sdSin);
    const iy = -invSd * (-dtx * sdSin + dty * cd);

    tx += a * ix - sSin * iy;
    ty += sSin * ix + a * iy;
    theta -= dtheta;
    scale = allowScale ? Math.min(1.5, Math.max(0.65, scale * invSd)) : 1.0;

    if (
      Math.abs(dtx) < 0.01 &&
      Math.abs(dty) < 0.01 &&
      Math.abs(dtheta) < 1e-4 &&
      Math.abs(dscale) < 1e-4
    ) {
      break;
    }
  }

  return { tx, ty, theta, scale };
}

function runInternalStabilization(
  framesRgba: Uint8ClampedArray[],
  width: number,
  height: number,
  roi: RoiRect,
  allowScale: boolean,
  useFgWeights: boolean,
  onProgress?: (frac: number) => void,
): SimilarityTransform[] {
  const nFrames = framesRgba.length;
  const cx0 = roi ? roi[0] + roi[2] / 2 : width / 2;
  const cy0 = roi ? roi[1] + roi[3] / 2 : height / 2;
  if (nFrames === 0) return [];

  const transforms: SimilarityTransform[] = [{ tx: 0, ty: 0, theta: 0, scale: 1.0, cx: cx0, cy: cy0 }];
  if (nFrames === 1) {
    onProgress?.(1);
    return transforms;
  }

  const fgWeights = useFgWeights && roi ? buildForegroundWeights(framesRgba[0], width, height, roi) : null;
  const gray0 = rgbaToGray(framesRgba[0], width, height);
  const pyr0 = buildGrayPyramid(gray0, width, height, 3);
  const numLevels = pyr0.length;

  const templates: LevelTemplate[] = pyr0.map((lvl, lIdx) => {
    const s = 1 / Math.pow(2, lIdx);
    const roiScaled: [number, number, number, number] | null = roi
      ? [
          Math.round(roi[0] * s),
          Math.round(roi[1] * s),
          Math.max(4, Math.round(roi[2] * s)),
          Math.max(4, Math.round(roi[3] * s)),
        ]
      : null;
    const stride = lIdx === 0 ? 2 : 1;
    return buildLevelTemplate(lvl.data, lvl.w, lvl.h, roiScaled, stride, fgWeights, roi, allowScale);
  });

  let prevTx = 0;
  let prevTy = 0;
  let prevTheta = 0;
  let prevScale = 1.0;

  for (let t = 1; t < nFrames; t++) {
    const grayT = rgbaToGray(framesRgba[t], width, height);
    const pyrT = buildGrayPyramid(grayT, width, height, numLevels);

    const coarsestScale = 1 / Math.pow(2, numLevels - 1);
    let tx = prevTx * coarsestScale;
    let ty = prevTy * coarsestScale;
    let theta = prevTheta;
    let scale = prevScale;

    for (let l = numLevels - 1; l >= 0; l--) {
      const res = solveIcLkAtLevel(
        templates[l],
        pyrT[l].data,
        tx,
        ty,
        theta,
        scale,
        allowScale,
        l === 0 ? 10 : 14,
      );
      tx = res.tx;
      ty = res.ty;
      theta = res.theta;
      scale = res.scale;

      if (l > 0) {
        tx *= 2.0;
        ty *= 2.0;
      }
    }

    if (!Number.isFinite(tx) || !Number.isFinite(ty) || !Number.isFinite(theta) || !Number.isFinite(scale)) {
      tx = prevTx;
      ty = prevTy;
      theta = prevTheta;
      scale = prevScale;
    }

    transforms.push({ tx, ty, theta, scale, cx: cx0, cy: cy0 });
    prevTx = tx;
    prevTy = ty;
    prevTheta = theta;
    prevScale = scale;
    onProgress?.((t + 1) / nFrames);
  }

  return transforms;
}

export function computeRigidTransforms(
  framesRgba: Uint8ClampedArray[],
  width: number,
  height: number,
  roi: RoiRect = null,
  onProgress?: (frac: number) => void,
): SimilarityTransform[] {
  return runInternalStabilization(framesRgba, width, height, roi, false, false, onProgress);
}

export function computeObjectTransforms(
  framesRgba: Uint8ClampedArray[],
  width: number,
  height: number,
  roi: [number, number, number, number],
  onProgress?: (frac: number) => void,
): { transforms: SimilarityTransform[]; trackedBoxes: number[][] } {
  const transforms = runInternalStabilization(framesRgba, width, height, roi, true, true, onProgress);
  const [rx, ry, rw, rh] = roi;
  const cx0 = rx + rw / 2;
  const cy0 = ry + rh / 2;

  // Frame 0 box [cx, cy, w, h, angleRad] mapped into Frame t coordinates
  const trackedBoxes = transforms.map((tr) => [
    Number((cx0 + tr.tx).toFixed(2)),
    Number((cy0 + tr.ty).toFixed(2)),
    Number((rw * tr.scale).toFixed(2)),
    Number((rh * tr.scale).toFixed(2)),
    Number(tr.theta.toFixed(4)),
  ]);

  return { transforms, trackedBoxes };
}

export function warpRgbaFrames(
  framesRgba: Uint8ClampedArray[],
  width: number,
  height: number,
  transforms: SimilarityTransform[],
): Uint8ClampedArray[] {
  return framesRgba.map((frame, t) => {
    const { tx, ty, theta, scale, cx, cy } = transforms[t];
    if (
      Math.abs(tx) < 1e-5 &&
      Math.abs(ty) < 1e-5 &&
      Math.abs(theta) < 1e-6 &&
      Math.abs(scale - 1) < 1e-6
    ) {
      return new Uint8ClampedArray(frame);
    }
    const a = scale * Math.cos(theta);
    const b = scale * Math.sin(theta);
    const out = new Uint8ClampedArray(frame.length);

    for (let y = 0; y < height; y++) {
      const dy = y - cy;
      for (let x = 0; x < width; x++) {
        const dx = x - cx;
        const wx = Math.min(width - 1.0001, Math.max(0, cx + a * dx - b * dy + tx));
        const wy = Math.min(height - 1.0001, Math.max(0, cy + b * dx + a * dy + ty));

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
  transforms: SimilarityTransform[],
  borderMode: 'replicate' | 'zero' = 'zero',
): Float32Array[] {
  return framesF3.map((frame, t) => {
    const { tx, ty, theta, scale, cx, cy } = transforms[t];
    const invS = 1 / Math.max(0.1, scale);
    const cosT = Math.cos(theta);
    const sinT = Math.sin(theta);
    const out = new Float32Array(frame.length);

    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        // Inverse of W(p): x_stab = c + (1/s) * R(-theta) * (x_orig - c - t)
        const ox = x - cx - tx;
        const oy = y - cy - ty;
        let sx = cx + invS * (ox * cosT + oy * sinT);
        let sy = cy + invS * (-ox * sinT + oy * cosT);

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

// ---------- Coarse Regularized Non-Rigid Mesh Refinement (for flexing limbs/arms) ----------

export interface NonRigidMeshGrid {
  cols: number;
  rows: number;
  ux: Float32Array;
  uy: Float32Array;
}

function solve2x2(a00: number, a01: number, a11: number, b0: number, b1: number): [number, number] | null {
  const det = a00 * a11 - a01 * a01;
  if (det < 1e-4) return null;
  return [(a11 * b0 - a01 * b1) / det, (a00 * b1 - a01 * b0) / det];
}

export function refineNonRigidRoiRgba(
  roiFramesRgba: Uint8ClampedArray[],
  rw: number,
  rh: number,
): { refinedFrames: Uint8ClampedArray[]; meshes: NonRigidMeshGrid[] } {
  const nFrames = roiFramesRgba.length;
  const cols = 5;
  const rows = 5;
  const emptyMesh: NonRigidMeshGrid = {
    cols,
    rows,
    ux: new Float32Array(cols * rows),
    uy: new Float32Array(cols * rows),
  };
  if (nFrames <= 1 || rw < 24 || rh < 24) {
    return {
      refinedFrames: roiFramesRgba.map((f) => new Uint8ClampedArray(f)),
      meshes: Array.from({ length: nFrames }, () => emptyMesh),
    };
  }

  const gray0 = rgbaToGray(roiFramesRgba[0], rw, rh);
  const patchRx = Math.max(6, Math.floor(rw / 6));
  const patchRy = Math.max(6, Math.floor(rh / 6));

  // Precompute gradient of Frame 0 for patch IC-LK
  const gradX0 = new Float32Array(rw * rh);
  const gradY0 = new Float32Array(rw * rh);
  for (let y = 1; y < rh - 1; y++) {
    for (let x = 1; x < rw - 1; x++) {
      const idx = y * rw + x;
      gradX0[idx] = 0.5 * (gray0[idx + 1] - gray0[idx - 1]);
      gradY0[idx] = 0.5 * (gray0[idx + rw] - gray0[idx - rw]);
    }
  }

  const meshes: NonRigidMeshGrid[] = [emptyMesh];
  const refinedFrames: Uint8ClampedArray[] = [new Uint8ClampedArray(roiFramesRgba[0])];

  let prevUx = new Float32Array(cols * rows);
  let prevUy = new Float32Array(cols * rows);

  for (let t = 1; t < nFrames; t++) {
    const grayT = rgbaToGray(roiFramesRgba[t], rw, rh);
    const ux = new Float32Array(prevUx);
    const uy = new Float32Array(prevUy);

    for (let gy = 0; gy < rows; gy++) {
      const ny = Math.round((gy / (rows - 1)) * (rh - 1));
      for (let gx = 0; gx < cols; gx++) {
        const nx = Math.round((gx / (cols - 1)) * (rw - 1));
        const nIdx = gy * cols + gx;

        const xMin = Math.max(1, nx - patchRx);
        const xMax = Math.min(rw - 2, nx + patchRx);
        const yMin = Math.max(1, ny - patchRy);
        const yMax = Math.min(rh - 2, ny + patchRy);

        let curUx = ux[nIdx];
        let curUy = uy[nIdx];

        for (let iter = 0; iter < 5; iter++) {
          let h00 = 0;
          let h01 = 0;
          let h11 = 0;
          let b0 = 0;
          let b1 = 0;
          let sumDiff = 0;
          let count = 0;

          // First pass: illumination mean offset
          for (let y = yMin; y <= yMax; y += 2) {
            for (let x = xMin; x <= xMax; x += 2) {
              const wx = x + curUx;
              const wy = y + curUy;
              if (wx < 0 || wx >= rw - 1.001 || wy < 0 || wy >= rh - 1.001) continue;
              const x0 = Math.floor(wx);
              const y0 = Math.floor(wy);
              const fx = wx - x0;
              const fy = wy - y0;
              const o = y0 * rw + x0;
              const val =
                (1 - fx) * (1 - fy) * grayT[o] +
                fx * (1 - fy) * grayT[o + 1] +
                (1 - fx) * fy * grayT[o + rw] +
                fx * fy * grayT[o + rw + 1];
              sumDiff += val - gray0[y * rw + x];
              count++;
            }
          }
          if (count < 8) break;
          const meanOff = sumDiff / count;

          for (let y = yMin; y <= yMax; y += 2) {
            for (let x = xMin; x <= xMax; x += 2) {
              const wx = x + curUx;
              const wy = y + curUy;
              if (wx < 0 || wx >= rw - 1.001 || wy < 0 || wy >= rh - 1.001) continue;
              const x0 = Math.floor(wx);
              const y0 = Math.floor(wy);
              const fx = wx - x0;
              const fy = wy - y0;
              const o = y0 * rw + x0;
              const val =
                (1 - fx) * (1 - fy) * grayT[o] +
                fx * (1 - fy) * grayT[o + 1] +
                (1 - fx) * fy * grayT[o + rw] +
                fx * fy * grayT[o + rw + 1];
              const idx = y * rw + x;
              const ix = gradX0[idx];
              const iy = gradY0[idx];
              const err = val - gray0[idx] - meanOff;
              h00 += ix * ix;
              h01 += ix * iy;
              h11 += iy * iy;
              b0 += ix * err;
              b1 += iy * err;
            }
          }

          const step = solve2x2(h00 + 5.0, h01, h11 + 5.0, b0, b1);
          if (!step) break;
          curUx = Math.max(-8, Math.min(8, curUx - step[0]));
          curUy = Math.max(-8, Math.min(8, curUy - step[1]));
          if (Math.abs(step[0]) < 0.03 && Math.abs(step[1]) < 0.03) break;
        }

        ux[nIdx] = curUx;
        uy[nIdx] = curUy;
      }
    }

    // Two passes of spatial smoothing across the 5x5 control mesh so only smooth macro flex is compensated
    for (let pass = 0; pass < 2; pass++) {
      const sUx = new Float32Array(ux);
      const sUy = new Float32Array(uy);
      for (let gy = 0; gy < rows; gy++) {
        for (let gx = 0; gx < cols; gx++) {
          let sumX = 0;
          let sumY = 0;
          let wSum = 0;
          for (let dy = -1; dy <= 1; dy++) {
            const ny = gy + dy;
            if (ny < 0 || ny >= rows) continue;
            for (let dx = -1; dx <= 1; dx++) {
              const nx = gx + dx;
              if (nx < 0 || nx >= cols) continue;
              const w = dx === 0 && dy === 0 ? 4 : 1;
              sumX += w * sUx[ny * cols + nx];
              sumY += w * sUy[ny * cols + nx];
              wSum += w;
            }
          }
          ux[gy * cols + gx] = sumX / wSum;
          uy[gy * cols + gx] = sumY / wSum;
        }
      }
    }

    meshes.push({ cols, rows, ux, uy });
    prevUx = ux;
    prevUy = uy;

    // Warp roiFramesRgba[t] using bilinearly interpolated 5x5 displacement mesh
    const src = roiFramesRgba[t];
    const warped = new Uint8ClampedArray(src.length);
    for (let y = 0; y < rh; y++) {
      const gyF = (y / Math.max(1, rh - 1)) * (rows - 1);
      const gy0 = Math.min(rows - 2, Math.floor(gyF));
      const gfy = gyF - gy0;
      for (let x = 0; x < rw; x++) {
        const gxF = (x / Math.max(1, rw - 1)) * (cols - 1);
        const gx0 = Math.min(cols - 2, Math.floor(gxF));
        const gfx = gxF - gx0;

        const m00 = gy0 * cols + gx0;
        const m10 = m00 + 1;
        const m01 = m00 + cols;
        const m11 = m01 + 1;
        const mw00 = (1 - gfx) * (1 - gfy);
        const mw10 = gfx * (1 - gfy);
        const mw01 = (1 - gfx) * gfy;
        const mw11 = gfx * gfy;

        const dispX = mw00 * ux[m00] + mw10 * ux[m10] + mw01 * ux[m01] + mw11 * ux[m11];
        const dispY = mw00 * uy[m00] + mw10 * uy[m10] + mw01 * uy[m01] + mw11 * uy[m11];

        const wx = Math.min(rw - 1.0001, Math.max(0, x + dispX));
        const wy = Math.min(rh - 1.0001, Math.max(0, y + dispY));
        const x0 = Math.floor(wx);
        const y0 = Math.floor(wy);
        const x1 = Math.min(rw - 1, x0 + 1);
        const y1 = Math.min(rh - 1, y0 + 1);
        const fx = wx - x0;
        const fy = wy - y0;
        const w00 = (1 - fx) * (1 - fy);
        const w10 = fx * (1 - fy);
        const w01 = (1 - fx) * fy;
        const w11 = fx * fy;

        const o00 = (y0 * rw + x0) * 4;
        const o10 = (y0 * rw + x1) * 4;
        const o01 = (y1 * rw + x0) * 4;
        const o11 = (y1 * rw + x1) * 4;
        const dst = (y * rw + x) * 4;

        warped[dst] = Math.round(w00 * src[o00] + w10 * src[o10] + w01 * src[o01] + w11 * src[o11]);
        warped[dst + 1] = Math.round(
          w00 * src[o00 + 1] + w10 * src[o10 + 1] + w01 * src[o01 + 1] + w11 * src[o11 + 1],
        );
        warped[dst + 2] = Math.round(
          w00 * src[o00 + 2] + w10 * src[o10 + 2] + w01 * src[o01 + 2] + w11 * src[o11 + 2],
        );
        warped[dst + 3] = 255;
      }
    }
    refinedFrames.push(warped);
  }

  return { refinedFrames, meshes };
}

export function unwarpNonRigidFloat3Roi(
  deltaRoiF3: Float32Array[],
  rw: number,
  rh: number,
  meshes: NonRigidMeshGrid[],
): Float32Array[] {
  return deltaRoiF3.map((frame, t) => {
    if (t === 0 || !meshes[t]) return new Float32Array(frame);
    const { cols, rows, ux, uy } = meshes[t];
    const out = new Float32Array(frame.length);

    for (let y = 0; y < rh; y++) {
      const gyF = (y / Math.max(1, rh - 1)) * (rows - 1);
      const gy0 = Math.min(rows - 2, Math.floor(gyF));
      const gfy = gyF - gy0;
      for (let x = 0; x < rw; x++) {
        const gxF = (x / Math.max(1, rw - 1)) * (cols - 1);
        const gx0 = Math.min(cols - 2, Math.floor(gxF));
        const gfx = gxF - gx0;

        const m00 = gy0 * cols + gx0;
        const m10 = m00 + 1;
        const m01 = m00 + cols;
        const m11 = m01 + 1;
        const mw00 = (1 - gfx) * (1 - gfy);
        const mw10 = gfx * (1 - gfy);
        const mw01 = (1 - gfx) * gfy;
        const mw11 = gfx * gfy;

        const dispX = mw00 * ux[m00] + mw10 * ux[m10] + mw01 * ux[m01] + mw11 * ux[m11];
        const dispY = mw00 * uy[m00] + mw10 * uy[m10] + mw01 * uy[m01] + mw11 * uy[m11];

        const sx = x - dispX;
        const sy = y - dispY;
        if (sx < 0 || sx > rw - 1 || sy < 0 || sy > rh - 1) continue;

        const x0 = Math.floor(sx);
        const y0 = Math.floor(sy);
        const x1 = Math.min(rw - 1, x0 + 1);
        const y1 = Math.min(rh - 1, y0 + 1);
        const fx = sx - x0;
        const fy = sy - y0;
        const w00 = (1 - fx) * (1 - fy);
        const w10 = fx * (1 - fy);
        const w01 = (1 - fx) * fy;
        const w11 = fx * fy;

        const o00 = (y0 * rw + x0) * 3;
        const o10 = (y0 * rw + x1) * 3;
        const o01 = (y1 * rw + x0) * 3;
        const o11 = (y1 * rw + x1) * 3;
        const dst = (y * rw + x) * 3;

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
  roi: RoiRect = null,
): number {
  if (framesRgba.length < 2) return 0;

  let xMin: number;
  let yMin: number;
  let xMax: number;
  let yMax: number;

  if (roi) {
    const padX = Math.max(2, Math.floor(roi[2] / 10));
    const padY = Math.max(2, Math.floor(roi[3] / 10));
    xMin = Math.max(0, roi[0] + padX);
    yMin = Math.max(0, roi[1] + padY);
    xMax = Math.min(width, roi[0] + roi[2] - padX);
    yMax = Math.min(height, roi[1] + roi[3] - padY);
    if (xMax <= xMin || yMax <= yMin) {
      xMin = Math.max(0, roi[0]);
      yMin = Math.max(0, roi[1]);
      xMax = Math.min(width, roi[0] + roi[2]);
      yMax = Math.min(height, roi[1] + roi[3]);
    }
  } else {
    const m = Math.min(cropMargin, Math.max(0, Math.floor(Math.min(width, height) / 8)));
    xMin = m;
    yMin = m;
    xMax = width - m;
    yMax = height - m;
  }

  let totalSq = 0;
  let count = 0;

  for (let t = 1; t < framesRgba.length; t++) {
    const a = framesRgba[t - 1];
    const b = framesRgba[t];
    for (let y = yMin; y < yMax; y++) {
      for (let x = xMin; x < xMax; x++) {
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
