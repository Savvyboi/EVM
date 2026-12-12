/**
 * Deterministic synthetic test video generator for on-device browser demos and unit tests.
 * Supports:
 * - 'color': shaky scene with 1.5 Hz subtle color pulse
 * - 'motion': shaky scene with 2.0 Hz subtle sub-pixel radial motion
 * - 'moving_arm': static textured room + independently translating/rotating/scaling arm with 1.5 Hz pulse & 2.0 Hz tremor
 */

export interface SyntheticOptions {
  durationSec?: number;
  fps?: number;
  width?: number;
  height?: number;
  signalType?: 'color' | 'motion' | 'moving_arm';
  shakeAmp?: number;
  seed?: number;
}

export interface SyntheticResult {
  framesRgba: Uint8ClampedArray[];
  width: number;
  height: number;
  fps: number;
  frameCount: number;
  durationSeconds: number;
  signalFreqHz: number;
  shakeX: number[];
  shakeY: number[];
  defaultRoi?: [number, number, number, number];
}

function createMulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function boxMuller(rng: () => number): number {
  const u1 = Math.max(1e-7, rng());
  const u2 = rng();
  return Math.sqrt(-2.0 * Math.log(u1)) * Math.cos(2.0 * Math.PI * u2);
}

function buildTexturedCanvas(
  canvasW: number,
  canvasH: number,
  seed: number,
): Float32Array {
  const rng = createMulberry32(seed);
  const rawNoise = new Float32Array(canvasW * canvasH);
  for (let i = 0; i < rawNoise.length; i++) {
    rawNoise[i] = boxMuller(rng) * 24.0;
  }

  const blurTmp = new Float32Array(canvasW * canvasH);
  for (let y = 0; y < canvasH; y++) {
    const row = y * canvasW;
    for (let x = 0; x < canvasW; x++) {
      const xm = Math.max(0, x - 1);
      const xp = Math.min(canvasW - 1, x + 1);
      blurTmp[row + x] =
        0.25 * rawNoise[row + xm] + 0.5 * rawNoise[row + x] + 0.25 * rawNoise[row + xp];
    }
  }
  const smoothNoise = new Float32Array(canvasW * canvasH);
  for (let y = 0; y < canvasH; y++) {
    const ym = Math.max(0, y - 1) * canvasW;
    const y0 = y * canvasW;
    const yp = Math.min(canvasH - 1, y + 1) * canvasW;
    for (let x = 0; x < canvasW; x++) {
      smoothNoise[y0 + x] =
        0.25 * blurTmp[ym + x] + 0.5 * blurTmp[y0 + x] + 0.25 * blurTmp[yp + x];
    }
  }

  const canvas = new Float32Array(canvasW * canvasH * 3);
  for (let y = 0; y < canvasH; y++) {
    for (let x = 0; x < canvasW; x++) {
      const idx = y * canvasW + x;
      const wave1 = 22.0 * Math.sin(x * 0.14) * Math.cos(y * 0.14);
      const wave2 = 16.0 * Math.sin((x + y) * 0.09);
      const base = 95.0 + wave1 + wave2 + smoothNoise[idx];
      const o = idx * 3;
      canvas[o] = Math.min(235, Math.max(20, base + 14.0));
      canvas[o + 1] = Math.min(235, Math.max(20, base + 4.0));
      canvas[o + 2] = Math.min(235, Math.max(20, base - 12.0));
    }
  }

  for (let gy = 18; gy < canvasH - 10; gy += 28) {
    for (let gx = 18; gx < canvasW - 10; gx += 28) {
      for (let dy = -2; dy <= 2; dy++) {
        for (let dx = -2; dx <= 2; dx++) {
          const o = ((gy + dy) * canvasW + (gx + dx)) * 3;
          canvas[o] = 58;
          canvas[o + 1] = 48;
          canvas[o + 2] = 40;
        }
      }
      for (let dy = -2; dy <= 2; dy++) {
        for (let dx = -2; dx <= 2; dx++) {
          if (dx * dx + dy * dy <= 4) {
            const o = ((gy + 7 + dy) * canvasW + (gx + 7 + dx)) * 3;
            canvas[o] = 200;
            canvas[o + 1] = 210;
            canvas[o + 2] = 205;
          }
        }
      }
    }
  }

  const pass1 = new Float32Array(canvas.length);
  for (let y = 0; y < canvasH; y++) {
    const row = y * canvasW;
    for (let x = 0; x < canvasW; x++) {
      const xm = Math.max(0, x - 1);
      const xp = Math.min(canvasW - 1, x + 1);
      for (let c = 0; c < 3; c++) {
        pass1[(row + x) * 3 + c] =
          0.25 * canvas[(row + xm) * 3 + c] +
          0.5 * canvas[(row + x) * 3 + c] +
          0.25 * canvas[(row + xp) * 3 + c];
      }
    }
  }
  const pass2 = new Float32Array(canvas.length);
  for (let y = 0; y < canvasH; y++) {
    const ym = Math.max(0, y - 1) * canvasW;
    const y0 = y * canvasW;
    const yp = Math.min(canvasH - 1, y + 1) * canvasW;
    for (let x = 0; x < canvasW; x++) {
      for (let c = 0; c < 3; c++) {
        pass2[(y0 + x) * 3 + c] =
          0.25 * pass1[(ym + x) * 3 + c] +
          0.5 * pass1[(y0 + x) * 3 + c] +
          0.25 * pass1[(yp + x) * 3 + c];
      }
    }
  }
  return pass2;
}

function generateMovingArmFrames(
  nFrames: number,
  fps: number,
  width: number,
  height: number,
  seed: number,
): SyntheticResult {
  const margin = 16;
  const bgW = width + 2 * margin;
  const bgH = height + 2 * margin;
  const bgCanvas = buildTexturedCanvas(bgW, bgH, seed);

  // Darken background slightly so skin-tone arm stands out cleanly
  for (let i = 0; i < bgCanvas.length; i++) {
    bgCanvas[i] *= 0.72;
  }

  const cx0 = width * 0.5;
  const cy0 = height * 0.5;
  const halfLen = Math.round(width * 0.15); // ~48 px half-length -> 96 px arm
  const radius0 = Math.round(height * 0.08); // ~19 px half-thickness -> 38 px thick

  const roiPad = 8;
  const roiX = Math.max(0, Math.round(cx0 - halfLen - radius0 - roiPad));
  const roiY = Math.max(0, Math.round(cy0 - radius0 - roiPad));
  const roiW = Math.min(width - roiX, (halfLen + radius0 + roiPad) * 2);
  const roiH = Math.min(height - roiY, (radius0 + roiPad) * 2);

  const shakeX: number[] = new Array(nFrames);
  const shakeY: number[] = new Array(nFrames);
  const framesRgba: Uint8ClampedArray[] = new Array(nFrames);

  for (let t = 0; t < nFrames; t++) {
    const timeS = t / fps;

    // Mild background handheld jitter (+-2.5 px)
    const bgDx = 2.5 * Math.sin(2 * Math.PI * 0.31 * timeS);
    const bgDy = 2.0 * Math.sin(2 * Math.PI * 0.27 * timeS);
    shakeX[t] = bgDx;
    shakeY[t] = bgDy;

    // Large independent arm motion: +-28 px X, +-14 px Y, +-14 deg rotation, +-5% scale
    const armTx = 28.0 * Math.sin(2 * Math.PI * 0.25 * timeS);
    const armTy = 14.0 * Math.sin(2 * Math.PI * 0.35 * timeS);
    const armAngle = 0.24 * Math.sin(2 * Math.PI * 0.22 * timeS);
    const armScale = 1.0 + 0.05 * Math.sin(2 * Math.PI * 0.18 * timeS);

    // Embedded physiological signals on the moving arm:
    // 1.5 Hz skin-color pulse (+-3.2 intensity) + 2.0 Hz micro-tremor (+-0.4 px)
    const pulseDelta = 3.2 * Math.sin(2 * Math.PI * 1.5 * timeS);
    const tremorDelta = 0.4 * Math.sin(2 * Math.PI * 2.0 * timeS);

    const armCx = cx0 + armTx;
    const armCy = cy0 + armTy;
    const cosA = Math.cos(armAngle);
    const sinA = Math.sin(armAngle);
    const invScale = 1 / armScale;

    const out = new Uint8ClampedArray(width * height * 4);
    for (let y = 0; y < height; y++) {
      const sy = Math.min(bgH - 1.001, Math.max(0, y + margin + bgDy));
      const y0 = Math.floor(sy);
      const y1 = Math.min(bgH - 1, y0 + 1);
      const fy = sy - y0;
      const fy1 = 1 - fy;

      for (let x = 0; x < width; x++) {
        const sx = Math.min(bgW - 1.001, Math.max(0, x + margin + bgDx));
        const x0 = Math.floor(sx);
        const x1 = Math.min(bgW - 1, x0 + 1);
        const fx = sx - x0;
        const fx1 = 1 - fx;

        const w00 = fx1 * fy1;
        const w10 = fx * fy1;
        const w01 = fx1 * fy;
        const w11 = fx * fy;
        const o00 = (y0 * bgW + x0) * 3;
        const o10 = (y0 * bgW + x1) * 3;
        const o01 = (y1 * bgW + x0) * 3;
        const o11 = (y1 * bgW + x1) * 3;

        let r =
          w00 * bgCanvas[o00] + w10 * bgCanvas[o10] + w01 * bgCanvas[o01] + w11 * bgCanvas[o11];
        let g =
          w00 * bgCanvas[o00 + 1] +
          w10 * bgCanvas[o10 + 1] +
          w01 * bgCanvas[o01 + 1] +
          w11 * bgCanvas[o11 + 1];
        let b =
          w00 * bgCanvas[o00 + 2] +
          w10 * bgCanvas[o10 + 2] +
          w01 * bgCanvas[o01 + 2] +
          w11 * bgCanvas[o11 + 2];

        // Transform pixel into arm-local coordinates (inverted arm pose)
        const dx = x - armCx;
        const dy = y - armCy;
        const lx = (dx * cosA + dy * sinA) * invScale;
        const ly = (-dx * sinA + dy * cosA) * invScale;

        // Capsule distance along local X axis [-halfLen, +halfLen]
        const clampedX = Math.max(-halfLen, Math.min(halfLen, lx));
        const capDist = Math.hypot(lx - clampedX, ly);
        const effRad = radius0 + tremorDelta;
        const alpha = Math.min(1, Math.max(0, effRad - capDist + 0.5));

        if (alpha > 0) {
          // Natural arm texture: watchband stripe + subtle skin creases/vein texture for strong tracking
          const band = Math.exp(-Math.pow((lx + 18) / 4.5, 2));
          const crease =
            8.0 * Math.sin(lx * 0.28) * Math.cos(ly * 0.34) +
            6.0 * Math.sin((lx - ly) * 0.45);
          const armR = (196 + crease + pulseDelta) * (1 - 0.55 * band) + 46 * (0.55 * band);
          const armG = (154 + crease * 0.7 - pulseDelta * 0.3) * (1 - 0.55 * band) + 54 * (0.55 * band);
          const armB = (132 + crease * 0.5 - pulseDelta * 0.2) * (1 - 0.55 * band) + 68 * (0.55 * band);

          r = r * (1 - alpha) + armR * alpha;
          g = g * (1 - alpha) + armG * alpha;
          b = b * (1 - alpha) + armB * alpha;
        }

        const dst = (y * width + x) * 4;
        out[dst] = Math.min(255, Math.max(0, Math.round(r)));
        out[dst + 1] = Math.min(255, Math.max(0, Math.round(g)));
        out[dst + 2] = Math.min(255, Math.max(0, Math.round(b)));
        out[dst + 3] = 255;
      }
    }
    framesRgba[t] = out;
  }

  return {
    framesRgba,
    width,
    height,
    fps,
    frameCount: nFrames,
    durationSeconds: Number((nFrames / fps).toFixed(3)),
    signalFreqHz: 1.5,
    shakeX,
    shakeY,
    defaultRoi: [roiX, roiY, roiW, roiH],
  };
}

export function generateSyntheticRgbaFrames(options: SyntheticOptions = {}): SyntheticResult {
  const durationSec = options.durationSec ?? 4.0;
  const fps = options.fps ?? 24;
  const width = options.width ?? 320;
  const height = options.height ?? 240;
  const signalType = options.signalType ?? 'motion';
  const shakeAmp = options.shakeAmp ?? 15.0;
  const seed = options.seed ?? 42;

  const nFrames = Math.max(2, Math.round(durationSec * fps));

  if (signalType === 'moving_arm') {
    return generateMovingArmFrames(nFrames, fps, width, height, seed);
  }

  const margin = Math.max(24, Math.ceil(shakeAmp) + 16);
  const canvasW = width + 2 * margin;
  const canvasH = height + 2 * margin;

  const bgCanvas = buildTexturedCanvas(canvasW, canvasH, seed);
  const cx = margin + width / 2;
  const cy = margin + height / 2;
  const baseRadius = Math.min(width, height) * 0.15;

  const dist = new Float32Array(canvasW * canvasH);
  for (let y = 0; y < canvasH; y++) {
    const dy = y - cy;
    for (let x = 0; x < canvasW; x++) {
      const dx = x - cx;
      dist[y * canvasW + x] = Math.hypot(dx, dy);
    }
  }

  const dxArr: number[] = new Array(nFrames);
  const dyArr: number[] = new Array(nFrames);
  if (shakeAmp > 0) {
    let maxAbsX = 1e-6;
    let maxAbsY = 1e-6;
    for (let t = 0; t < nFrames; t++) {
      const timeS = t / fps;
      const dxr =
        0.65 * Math.sin(2.0 * Math.PI * 0.23 * timeS) +
        0.35 * Math.sin(2.0 * Math.PI * 0.41 * timeS);
      const dyr =
        0.6 * Math.sin(2.0 * Math.PI * 0.19 * timeS) +
        0.4 * Math.sin(2.0 * Math.PI * 0.37 * timeS);
      dxArr[t] = dxr;
      dyArr[t] = dyr;
      if (Math.abs(dxr) > maxAbsX) maxAbsX = Math.abs(dxr);
      if (Math.abs(dyr) > maxAbsY) maxAbsY = Math.abs(dyr);
    }
    for (let t = 0; t < nFrames; t++) {
      dxArr[t] = (shakeAmp * dxArr[t]) / maxAbsX;
      dyArr[t] = (shakeAmp * dyArr[t]) / maxAbsY;
    }
  } else {
    dxArr.fill(0);
    dyArr.fill(0);
  }

  const signalFreqHz = signalType === 'color' ? 1.5 : 2.0;
  const baseR = 150.0;
  const baseG = 118.0;
  const baseB = 110.0;

  const canvasFrame = new Float32Array(bgCanvas.length);
  const framesRgba: Uint8ClampedArray[] = new Array(nFrames);

  for (let t = 0; t < nFrames; t++) {
    const timeS = t / fps;
    const rDelta =
      signalType === 'color' ? 2.5 * Math.sin(2.0 * Math.PI * signalFreqHz * timeS) : 0.0;
    const radT =
      signalType === 'motion'
        ? baseRadius + 0.5 * Math.sin(2.0 * Math.PI * signalFreqHz * timeS)
        : baseRadius;

    const cR = baseR + rDelta;
    for (let i = 0; i < dist.length; i++) {
      const a = Math.min(1.0, Math.max(0.0, radT - dist[i] + 0.5));
      const invA = 1.0 - a;
      const o = i * 3;
      canvasFrame[o] = bgCanvas[o] * invA + cR * a;
      canvasFrame[o + 1] = bgCanvas[o + 1] * invA + baseG * a;
      canvasFrame[o + 2] = bgCanvas[o + 2] * invA + baseB * a;
    }

    const out = new Uint8ClampedArray(width * height * 4);
    const sxOffset = margin + dxArr[t];
    const syOffset = margin + dyArr[t];

    for (let y = 0; y < height; y++) {
      const sy = Math.min(canvasH - 1.001, Math.max(0, y + syOffset));
      const y0 = Math.floor(sy);
      const y1 = Math.min(canvasH - 1, y0 + 1);
      const fy = sy - y0;
      const fy1 = 1.0 - fy;

      for (let x = 0; x < width; x++) {
        const sx = Math.min(canvasW - 1.001, Math.max(0, x + sxOffset));
        const x0 = Math.floor(sx);
        const x1 = Math.min(canvasW - 1, x0 + 1);
        const fx = sx - x0;
        const fx1 = 1.0 - fx;

        const w00 = fx1 * fy1;
        const w10 = fx * fy1;
        const w01 = fx1 * fy;
        const w11 = fx * fy;

        const o00 = (y0 * canvasW + x0) * 3;
        const o10 = (y0 * canvasW + x1) * 3;
        const o01 = (y1 * canvasW + x0) * 3;
        const o11 = (y1 * canvasW + x1) * 3;

        const dst = (y * width + x) * 4;
        out[dst] = Math.round(
          w00 * canvasFrame[o00] + w10 * canvasFrame[o10] + w01 * canvasFrame[o01] + w11 * canvasFrame[o11],
        );
        out[dst + 1] = Math.round(
          w00 * canvasFrame[o00 + 1] +
            w10 * canvasFrame[o10 + 1] +
            w01 * canvasFrame[o01 + 1] +
            w11 * canvasFrame[o11 + 1],
        );
        out[dst + 2] = Math.round(
          w00 * canvasFrame[o00 + 2] +
            w10 * canvasFrame[o10 + 2] +
            w01 * canvasFrame[o01 + 2] +
            w11 * canvasFrame[o11 + 2],
        );
        out[dst + 3] = 255;
      }
    }
    framesRgba[t] = out;
  }

  return {
    framesRgba,
    width,
    height,
    fps,
    frameCount: nFrames,
    durationSeconds: Number((nFrames / fps).toFixed(3)),
    signalFreqHz,
    shakeX: dxArr,
    shakeY: dyArr,
  };
}
