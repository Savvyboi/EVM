/**
 * Acoustic & Multi-Modal EVM Engine (Features 1–5):
 * 1. Stroboscopic Aliasing Lock (computeAliasedFrequency, detectMicPeakFrequency)
 * 2. Pocket Acoustic Camera envelope extraction & MP4 audio decoding
 * 3. Ring-Down Modal Damping estimator (computeRingDownDamping)
 * 4. Acoustic Heart Sound (PCG) + Optical rPPG fusion (computePcgOpticalFusion)
 * 5. Real-Time Live Mic Analyzer & Live Optical Sonifier
 */

export interface AliasResult {
  aliasHz: number;
  isAliased: boolean;
  nearDcWarning: boolean;
  suggestedBand: { f_low: number; f_high: number };
}

export interface MicPeakResult {
  peakHz: number | null;
  snrDb: number;
}

export interface AudioEnvelopeBundle {
  acousticEnvelope: number[];
  pcgEnvelope: number[];
  dominantAudioHz: number | null;
}

export interface RingDownResult {
  dampingRatioZeta: number | null;
  decayTimeS: number | null;
  envelope: number[];
  fitCurve: number[];
  impactFrameIdx: number;
}

export interface PcgFusionResult {
  pcgBpm: number | null;
  pttMs: number | null;
  agreementPct: number | null;
}

export interface LiveMicSnapshot {
  dbLevel: number;
  peakHz: number | null;
  snrDb: number;
  aliasHz: number | null;
  isAliased: boolean;
  nearDcWarning: boolean;
  suggestedBand: { f_low: number; f_high: number } | null;
}

interface NavigatorMediaWithAudio {
  mediaDevices?: {
    getUserMedia(constraints: MediaStreamConstraints): Promise<MediaStream>;
  };
}

interface WindowWithAudioContext {
  AudioContext?: typeof AudioContext;
  webkitAudioContext?: typeof AudioContext;
}

function getAudioContextCtor(): typeof AudioContext | null {
  if (typeof window === 'undefined') return null;
  const w = window as unknown as WindowWithAudioContext;
  return w.AudioContext ?? w.webkitAudioContext ?? null;
}

function radix2Fft(re: Float64Array, im: Float64Array): void {
  const n = re.length;
  let j = 0;
  for (let i = 0; i < n; i++) {
    if (i < j) {
      [re[i], re[j]] = [re[j], re[i]];
      [im[i], im[j]] = [im[j], im[i]];
    }
    let m = n >> 1;
    while (m >= 1 && j >= m) {
      j -= m;
      m >>= 1;
    }
    j += m;
  }
  for (let size = 2; size <= n; size <<= 1) {
    const half = size >> 1;
    const step = (-2 * Math.PI) / size;
    for (let i = 0; i < n; i += size) {
      for (let k = 0; k < half; k++) {
        const angle = step * k;
        const wr = Math.cos(angle);
        const wi = Math.sin(angle);
        const idx = i + k + half;
        const tRe = wr * re[idx] - wi * im[idx];
        const tIm = wr * im[idx] + wi * re[idx];
        re[idx] = re[i + k] - tRe;
        im[idx] = im[i + k] - tIm;
        re[i + k] += tRe;
        im[i + k] += tIm;
      }
    }
  }
}

export function computeAliasedFrequency(trueHz: number, cameraFps: number): AliasResult {
  const fps = Math.max(2, cameraFps);
  const f0 = Math.max(0.1, trueHz);
  const kHarm = Math.round(f0 / fps);
  const rawAlias = Math.abs(f0 - kHarm * fps);
  const aliasHz = Number(rawAlias.toFixed(3));
  const isAliased = f0 > 0.5 * fps;
  const nearDcWarning = aliasHz < 0.25 || Math.abs(aliasHz - 0.5 * fps) < 0.2;

  const nyquistSafe = Math.max(0.4, 0.48 * fps);
  const center = Math.max(0.15, Math.min(nyquistSafe - 0.1, aliasHz < 0.15 ? 0.35 : aliasHz));
  const halfBw = Math.max(0.2, Math.min(1.0, center * 0.28 + 0.15));
  const fLow = Math.max(0.05, Number(Math.max(0.1, center - halfBw).toFixed(2)));
  const fHigh = Number(Math.min(nyquistSafe, Math.max(fLow + 0.1, center + halfBw)).toFixed(2));

  return {
    aliasHz,
    isAliased,
    nearDcWarning,
    suggestedBand: {
      f_low: fLow,
      f_high: fHigh,
    },
  };
}

export function detectMicPeakFrequency(
  magnitudes: Float32Array | ArrayLike<number>,
  sampleRate: number,
  fftSize: number,
  minHz = 8,
  maxHz = 2000,
): MicPeakResult {
  const len = magnitudes.length;
  if (len < 4 || sampleRate <= 0 || fftSize <= 0) {
    return { peakHz: null, snrDb: 0 };
  }
  const df = sampleRate / fftSize;
  const kMin = Math.max(1, Math.floor(minHz / df));
  const kMax = Math.min(len - 2, Math.ceil(maxHz / df));
  if (kMax <= kMin) return { peakHz: null, snrDb: 0 };

  let bestK = kMin;
  let bestVal = -Infinity;
  let minFinite = Infinity;
  const vals: number[] = [];
  for (let k = kMin; k <= kMax; k++) {
    const v = magnitudes[k];
    if (!Number.isFinite(v)) continue;
    vals.push(v);
    if (v < minFinite) minFinite = v;
    if (v > bestVal) {
      bestVal = v;
      bestK = k;
    }
  }
  if (vals.length === 0 || !Number.isFinite(bestVal)) {
    return { peakHz: null, snrDb: 0 };
  }

  vals.sort((a, b) => a - b);
  const median = vals[Math.floor(vals.length / 2)];
  // AnalyserNode.getFloatFrequencyData gives dBFS (<= 0), linear spectra give >= 0
  const isDbScale = bestVal <= 0 && minFinite < 0;
  let snrDb = 0;
  if (isDbScale) {
    if (bestVal <= -105) {
      return { peakHz: null, snrDb: 0 };
    }
    snrDb = Number(Math.max(0, bestVal - median).toFixed(1));
  } else {
    if (bestVal <= 0) {
      return { peakHz: null, snrDb: 0 };
    }
    snrDb = Number((20 * Math.log10(Math.max(1e-9, bestVal) / Math.max(1e-9, median))).toFixed(1));
  }

  if (snrDb < 2.0) {
    return { peakHz: null, snrDb };
  }

  // Parabolic interpolation around peak bin
  const ym = magnitudes[bestK - 1];
  const y0 = magnitudes[bestK];
  const yp = magnitudes[bestK + 1];
  const denom = 2 * (ym - 2 * y0 + yp);
  const delta =
    Number.isFinite(ym) && Number.isFinite(y0) && Number.isFinite(yp) && Math.abs(denom) > 1e-9
      ? Math.max(-0.5, Math.min(0.5, (ym - yp) / denom))
      : 0;
  const peakHz = Number(((bestK + delta) * df).toFixed(2));
  return { peakHz, snrDb };
}

function butterworthBandpass1D(data: Float64Array, fs: number, fLow: number, fHigh: number): Float64Array {
  const n = data.length;
  if (n < 8 || fs <= 0 || fLow >= fHigh) return new Float64Array(data);
  const dt = 1 / fs;
  const rcHi = 1 / (2 * Math.PI * Math.max(0.01, fHigh));
  const rcLo = 1 / (2 * Math.PI * Math.max(0.01, fLow));
  const aHi = dt / (rcHi + dt);
  const aLo = rcLo / (rcLo + dt);

  const forwardPass = (src: Float64Array): Float64Array => {
    const out = new Float64Array(n);
    let lp = src[0];
    let hp = 0;
    let prevLp = src[0];
    for (let i = 0; i < n; i++) {
      lp = lp + aHi * (src[i] - lp);
      hp = aLo * (hp + lp - prevLp);
      prevLp = lp;
      out[i] = hp;
    }
    return out;
  };

  const fwd = forwardPass(data);
  const revIn = new Float64Array(n);
  for (let i = 0; i < n; i++) revIn[i] = fwd[n - 1 - i];
  const bwd = forwardPass(revIn);
  const finalOut = new Float64Array(n);
  for (let i = 0; i < n; i++) finalOut[i] = bwd[n - 1 - i];
  return finalOut;
}

export function extractAudioEnvelopesForVideo(
  monoSamples: Float32Array,
  sampleRate: number,
  durationSec: number,
  frameCount: number,
): AudioEnvelopeBundle {
  const nSamples = monoSamples.length;
  const nFrames = Math.max(1, frameCount);
  if (nSamples < 8 || sampleRate <= 0 || durationSec <= 0) {
    return {
      acousticEnvelope: new Array(nFrames).fill(0),
      pcgEnvelope: new Array(nFrames).fill(0),
      dominantAudioHz: null,
    };
  }

  // 1. Acoustic RMS energy envelope aligned to each video frame window
  const acousticRaw = new Float64Array(nFrames);
  const usedSamples = Math.min(nSamples, Math.max(nFrames, Math.round(durationSec * sampleRate)));
  const winHalf = Math.max(1, Math.floor(usedSamples / nFrames / 2));
  let maxAc = 1e-9;
  for (let f = 0; f < nFrames; f++) {
    const center = Math.round(((f + 0.5) / nFrames) * usedSamples);
    const i0 = Math.max(0, center - winHalf);
    const i1 = Math.min(nSamples, center + winHalf + 1);
    let sumSq = 0;
    for (let i = i0; i < i1; i++) {
      const v = monoSamples[i];
      sumSq += v * v;
    }
    const rms = Math.sqrt(sumSq / Math.max(1, i1 - i0));
    acousticRaw[f] = rms;
    if (rms > maxAc) maxAc = rms;
  }
  const acousticEnvelope =
    maxAc <= 1e-4
      ? new Array<number>(nFrames).fill(0)
      : Array.from(acousticRaw, (v) => Number((v / maxAc).toFixed(4)));

  // 2. Phonocardiogram (PCG) S1/S2 envelope: downsample to ~1000 Hz, 25–140 Hz bandpass, square & pool
  const targetPcgFs = Math.min(sampleRate, 1000);
  const stride = Math.max(1, Math.floor(sampleRate / targetPcgFs));
  const effPcgFs = sampleRate / stride;
  const dsLen = Math.max(16, Math.floor(usedSamples / stride));
  const ds = new Float64Array(dsLen);
  for (let i = 0; i < dsLen; i++) {
    let acc = 0;
    const base = i * stride;
    for (let s = 0; s < stride && base + s < nSamples; s++) {
      acc += monoSamples[base + s];
    }
    ds[i] = acc / stride;
  }
  const pcgBand = butterworthBandpass1D(ds, effPcgFs, 25, Math.min(140, effPcgFs * 0.42));
  const pcgRaw = new Float64Array(nFrames);
  const pcgWin = Math.max(1, Math.floor(dsLen / nFrames / 2));
  let maxPcg = 1e-9;
  for (let f = 0; f < nFrames; f++) {
    const center = Math.round(((f + 0.5) / nFrames) * dsLen);
    const i0 = Math.max(0, center - pcgWin);
    const i1 = Math.min(dsLen, center + pcgWin + 1);
    let e = 0;
    for (let i = i0; i < i1; i++) e += pcgBand[i] * pcgBand[i];
    const val = Math.sqrt(e / Math.max(1, i1 - i0));
    pcgRaw[f] = val;
    if (val > maxPcg) maxPcg = val;
  }
  const pcgEnvelope =
    maxPcg <= 1e-4
      ? new Array<number>(nFrames).fill(0)
      : Array.from(pcgRaw, (v) => Number((v / maxPcg).toFixed(4)));

  // 3. Dominant audio frequency (downsample cleanly up to ~4000 Hz)
  let dominantAudioHz: number | null = null;
  const domTargetFs = Math.min(sampleRate, 4096);
  const domStride = Math.max(1, Math.floor(sampleRate / domTargetFs));
  const domFs = sampleRate / domStride;
  const fftN = 2048;
  const take = Math.min(fftN, Math.floor(usedSamples / domStride));
  if (take >= 128) {
    const re = new Float64Array(fftN);
    const im = new Float64Array(fftN);
    let mean = 0;
    for (let i = 0; i < take; i++) mean += monoSamples[i * domStride];
    mean /= take;
    for (let i = 0; i < take; i++) {
      const w = 0.5 * (1 - Math.cos((2 * Math.PI * i) / Math.max(1, take - 1)));
      re[i] = (monoSamples[i * domStride] - mean) * w;
    }
    radix2Fft(re, im);
    const mags = new Float32Array(fftN / 2);
    for (let k = 0; k < fftN / 2; k++) mags[k] = Math.hypot(re[k], im[k]);
    const res = detectMicPeakFrequency(mags, domFs, fftN, 15, Math.min(1800, domFs * 0.45));
    dominantAudioHz = res.peakHz;
  }

  return { acousticEnvelope, pcgEnvelope, dominantAudioHz };
}

export async function decodeVideoAudioTrack(
  file: File,
  startTime: number,
  endTime: number,
  frameCount: number,
): Promise<AudioEnvelopeBundle | null> {
  const Ctx = getAudioContextCtor();
  if (!Ctx) return null;
  let ctx: AudioContext | null = null;
  try {
    const arrBuf = await file.arrayBuffer();
    ctx = new Ctx();
    const audioBuf = await ctx.decodeAudioData(arrBuf);
    const sr = audioBuf.sampleRate;
    const nCh = audioBuf.numberOfChannels;
    if (nCh === 0 || audioBuf.length < 16) return null;

    const s0 = Math.max(0, Math.min(audioBuf.length - 1, Math.floor(startTime * sr)));
    const s1 = Math.max(s0 + 1, Math.min(audioBuf.length, Math.ceil(endTime * sr)));
    const len = s1 - s0;
    const mono = new Float32Array(len);
    for (let ch = 0; ch < nCh; ch++) {
      const chData = audioBuf.getChannelData(ch);
      for (let i = 0; i < len; i++) {
        mono[i] += chData[s0 + i] / nCh;
      }
    }
    return extractAudioEnvelopesForVideo(mono, sr, len / sr, frameCount);
  } catch {
    return null;
  } finally {
    if (ctx) {
      await ctx.close().catch(() => {});
    }
  }
}

export function computeRingDownDamping(
  waveform: number[],
  fps: number,
  dominantHz: number | null,
): RingDownResult {
  const n = waveform.length;
  if (n < 10 || fps <= 0) {
    return {
      dampingRatioZeta: null,
      decayTimeS: null,
      envelope: new Array(n).fill(0),
      fitCurve: new Array(n).fill(0),
      impactFrameIdx: 0,
    };
  }

  let impactIdx = 0;
  let peakAbs = 0;
  for (let i = 0; i < n; i++) {
    const a = Math.abs(waveform[i]);
    if (a > peakAbs) {
      peakAbs = a;
      impactIdx = i;
    }
  }
  if (peakAbs < 1e-8) {
    return {
      dampingRatioZeta: null,
      decayTimeS: null,
      envelope: new Array(n).fill(0),
      fitCurve: new Array(n).fill(0),
      impactFrameIdx: 0,
    };
  }

  // Sliding RMS envelope normalized cleanly
  const halfWin = Math.max(1, Math.round(0.35 * (fps / Math.max(0.5, dominantHz ?? 2))));
  const env = new Array<number>(n).fill(0);
  let maxEnv = 1e-9;
  for (let i = 0; i < n; i++) {
    const i0 = Math.max(0, i - halfWin);
    const i1 = Math.min(n - 1, i + halfWin);
    let sq = 0;
    for (let j = i0; j <= i1; j++) sq += waveform[j] * waveform[j];
    const r = Math.sqrt(sq / Math.max(1, i1 - i0 + 1));
    env[i] = r;
    if (r > maxEnv) maxEnv = r;
  }

  // Find envelope maximum near impactIdx
  let envPeakIdx = impactIdx;
  let envPeak = 0;
  for (let i = Math.max(0, impactIdx - halfWin); i < Math.min(n, impactIdx + halfWin * 2 + 1); i++) {
    if (env[i] > envPeak) {
      envPeak = env[i];
      envPeakIdx = i;
    }
  }

  // Log-linear regression ln(E(t)) = a - sigma * t over decaying post-impact window
  const xs: number[] = [];
  const ys: number[] = [];
  for (let i = envPeakIdx; i < n; i++) {
    if (env[i] < envPeak * 0.08) break;
    xs.push((i - envPeakIdx) / fps);
    ys.push(Math.log(Math.max(1e-9, env[i])));
  }

  let sigma = 0;
  let a0 = Math.log(Math.max(1e-9, envPeak));
  if (xs.length >= 4) {
    const mx = xs.reduce((a, b) => a + b, 0) / xs.length;
    const my = ys.reduce((a, b) => a + b, 0) / ys.length;
    let sxx = 0;
    let sxy = 0;
    for (let k = 0; k < xs.length; k++) {
      sxx += (xs[k] - mx) * (xs[k] - mx);
      sxy += (xs[k] - mx) * (ys[k] - my);
    }
    const slope = sxx > 1e-9 ? sxy / sxx : 0;
    if (slope < -1e-4) {
      sigma = -slope;
      a0 = my - slope * mx;
    }
  }

  if (sigma <= 1e-4) {
    return {
      dampingRatioZeta: null,
      decayTimeS: null,
      envelope: env.map((v) => Number(v.toFixed(5))),
      fitCurve: new Array(n).fill(0),
      impactFrameIdx: envPeakIdx,
    };
  }

  const decayTimeS = Number(Math.min(60, 1 / sigma).toFixed(3));
  const fn = dominantHz && dominantHz > 0.2 ? dominantHz : null;
  const dampingRatioZeta = fn
    ? Number(Math.min(0.99, Math.max(0.0005, sigma / (2 * Math.PI * fn))).toFixed(4))
    : null;

  const fitCurve = new Array<number>(n).fill(0);
  for (let i = envPeakIdx; i < n; i++) {
    const dt = (i - envPeakIdx) / fps;
    fitCurve[i] = Number(Math.exp(a0 - sigma * dt).toFixed(5));
  }

  return {
    dampingRatioZeta,
    decayTimeS,
    envelope: env.map((v) => Number(v.toFixed(5))),
    fitCurve,
    impactFrameIdx: envPeakIdx,
  };
}

export function computePcgOpticalFusion(
  opticalWave: number[],
  pcgEnvelope: number[],
  fps: number,
): PcgFusionResult {
  const n = Math.min(opticalWave.length, pcgEnvelope.length);
  if (n < 16 || fps <= 4) {
    return { pcgBpm: null, pttMs: null, agreementPct: null };
  }

  const optArr = new Float64Array(n);
  const pcgArr = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    optArr[i] = opticalWave[i];
    pcgArr[i] = pcgEnvelope[i];
  }

  const fLo = 0.65;
  const fHi = Math.min(3.2, fps * 0.44);
  const optBp = butterworthBandpass1D(optArr, fps, fLo, fHi);
  const pcgBp = butterworthBandpass1D(pcgArr, fps, fLo, fHi);

  // PCG FFT peak BPM
  let nFft = 256;
  while (nFft < n * 4) nFft <<= 1;
  const re = new Float64Array(nFft);
  const im = new Float64Array(nFft);
  for (let i = 0; i < n; i++) {
    const w = 0.5 * (1 - Math.cos((2 * Math.PI * i) / Math.max(1, n - 1)));
    re[i] = pcgBp[i] * w;
  }
  radix2Fft(re, im);

  let bestK = 1;
  let bestMag = -1;
  for (let k = 1; k <= nFft / 2; k++) {
    const f = (k * fps) / nFft;
    if (f < fLo || f > fHi) continue;
    const m = Math.hypot(re[k], im[k]);
    if (m > bestMag) {
      bestMag = m;
      bestK = k;
    }
  }
  const pcgFreq = bestMag > 1e-8 ? (bestK * fps) / nFft : 0;
  const pcgBpm = pcgFreq > 0 ? Number((pcgFreq * 60).toFixed(1)) : null;

  // Cross-correlation over physiological Pulse Transit Time window (40..420ms: PCG leads optical pulse)
  let optE = 0;
  let pcgE = 0;
  for (let i = 0; i < n; i++) {
    optE += optBp[i] * optBp[i];
    pcgE += pcgBp[i] * pcgBp[i];
  }
  const denom = Math.sqrt(optE * pcgE);
  if (denom < 1e-9) {
    return { pcgBpm, pttMs: null, agreementPct: null };
  }

  const lagMin = Math.max(1, Math.round(0.04 * fps));
  const lagMax = Math.min(Math.floor(n / 3), Math.max(lagMin + 1, Math.round(0.42 * fps)));
  let bestLag = lagMin;
  let bestCorr = -Infinity;
  for (let lag = lagMin; lag <= lagMax; lag++) {
    let dot = 0;
    for (let i = 0; i + lag < n; i++) {
      // Positive lag means optBp[i + lag] follows pcgBp[i]
      dot += optBp[i + lag] * pcgBp[i];
    }
    const corr = dot / denom;
    if (corr > bestCorr) {
      bestCorr = corr;
      bestLag = lag;
    }
  }

  const pttMs = Number(((bestLag / fps) * 1000).toFixed(1));
  const agreementPct = Number(Math.min(100, Math.max(0, bestCorr * 100)).toFixed(1));
  return { pcgBpm, pttMs, agreementPct };
}

export class LiveMicAnalyzer {
  private stream: MediaStream | null = null;
  private ctx: AudioContext | null = null;
  private analyser: AnalyserNode | null = null;
  private proc: ScriptProcessorNode | null = null;
  private gainZero: GainNode | null = null;
  private timeBuf: Float32Array<ArrayBuffer> = new Float32Array(new ArrayBuffer(2048 * 4));
  private freqBuf: Float32Array<ArrayBuffer> = new Float32Array(new ArrayBuffer(2048 * 4));
  private recording = false;
  private recChunks: Float32Array[] = [];
  private recTotalSamples = 0;

  async start(): Promise<boolean> {
    if (this.ctx) return true;
    const nav = typeof navigator !== 'undefined' ? (navigator as unknown as NavigatorMediaWithAudio) : null;
    const Ctx = getAudioContextCtor();
    if (!nav?.mediaDevices?.getUserMedia || !Ctx) return false;

    try {
      const stream = await nav.mediaDevices.getUserMedia({
        audio: {
          echoCancellation: false,
          noiseSuppression: false,
          autoGainControl: false,
        },
        video: false,
      });
      const ctx = new Ctx();
      if (ctx.state === 'suspended') {
        await ctx.resume();
      }
      const source = ctx.createMediaStreamSource(stream);
      const analyser = ctx.createAnalyser();
      analyser.fftSize = 4096;
      analyser.smoothingTimeConstant = 0.65;

      const proc = ctx.createScriptProcessor(2048, 1, 1);
      const gainZero = ctx.createGain();
      gainZero.gain.value = 0;

      proc.onaudioprocess = (ev) => {
        if (!this.recording) return;
        const input = ev.inputBuffer.getChannelData(0);
        this.recChunks.push(new Float32Array(input));
        this.recTotalSamples += input.length;
      };

      source.connect(analyser);
      analyser.connect(proc);
      proc.connect(gainZero);
      gainZero.connect(ctx.destination);

      this.stream = stream;
      this.ctx = ctx;
      this.analyser = analyser;
      this.proc = proc;
      this.gainZero = gainZero;
      this.timeBuf = new Float32Array(new ArrayBuffer(analyser.fftSize * 4));
      this.freqBuf = new Float32Array(new ArrayBuffer(analyser.frequencyBinCount * 4));
      return true;
    } catch {
      this.stop();
      return false;
    }
  }

  sampleStatus(cameraFps: number): LiveMicSnapshot {
    if (!this.analyser || !this.ctx) {
      return {
        dbLevel: -90,
        peakHz: null,
        snrDb: 0,
        aliasHz: null,
        isAliased: false,
        nearDcWarning: false,
        suggestedBand: null,
      };
    }

    this.analyser.getFloatTimeDomainData(this.timeBuf);
    let sq = 0;
    for (let i = 0; i < this.timeBuf.length; i++) {
      sq += this.timeBuf[i] * this.timeBuf[i];
    }
    const rms = Math.sqrt(sq / Math.max(1, this.timeBuf.length));
    const dbLevel = Number(Math.max(-90, 20 * Math.log10(Math.max(1e-5, rms))).toFixed(1));

    this.analyser.getFloatFrequencyData(this.freqBuf);
    const { peakHz, snrDb } = detectMicPeakFrequency(
      this.freqBuf,
      this.ctx.sampleRate,
      this.analyser.fftSize,
      10,
      2000,
    );

    if (peakHz === null) {
      return {
        dbLevel,
        peakHz: null,
        snrDb,
        aliasHz: null,
        isAliased: false,
        nearDcWarning: false,
        suggestedBand: null,
      };
    }

    const alias = computeAliasedFrequency(peakHz, cameraFps);
    return {
      dbLevel,
      peakHz,
      snrDb,
      aliasHz: alias.aliasHz,
      isAliased: alias.isAliased,
      nearDcWarning: alias.nearDcWarning,
      suggestedBand: alias.suggestedBand,
    };
  }

  startRecording(): void {
    this.recChunks = [];
    this.recTotalSamples = 0;
    this.recording = true;
  }

  stopRecording(): { samples: Float32Array; sampleRate: number } | null {
    this.recording = false;
    if (!this.ctx || this.recTotalSamples === 0) {
      this.recChunks = [];
      return null;
    }
    const merged = new Float32Array(this.recTotalSamples);
    let offset = 0;
    for (const chunk of this.recChunks) {
      merged.set(chunk, offset);
      offset += chunk.length;
    }
    this.recChunks = [];
    this.recTotalSamples = 0;
    return { samples: merged, sampleRate: this.ctx.sampleRate };
  }

  get isActive(): boolean {
    return this.ctx !== null;
  }

  stop(): void {
    this.recording = false;
    this.recChunks = [];
    this.recTotalSamples = 0;
    this.proc?.disconnect();
    this.gainZero?.disconnect();
    this.analyser?.disconnect();
    if (this.stream) {
      this.stream.getTracks().forEach((tr) => tr.stop());
      this.stream = null;
    }
    if (this.ctx) {
      void this.ctx.close().catch(() => {});
      this.ctx = null;
    }
    this.analyser = null;
    this.proc = null;
    this.gainZero = null;
  }
}

export class LiveOpticalSonifier {
  private ctx: AudioContext | null = null;
  private osc: OscillatorNode | null = null;
  private gain: GainNode | null = null;
  private mode: 'vibration' | 'heartbeat' = 'vibration';
  private volume = 0.45;
  private runningNorm = 0.05;

  start(mode: 'vibration' | 'heartbeat' = 'vibration'): boolean {
    this.mode = mode;
    if (this.ctx) return true;
    const Ctx = getAudioContextCtor();
    if (!Ctx) return false;
    try {
      const ctx = new Ctx();
      if (ctx.state === 'suspended') {
        void ctx.resume();
      }
      const osc = ctx.createOscillator();
      const gain = ctx.createGain();
      osc.type = mode === 'heartbeat' ? 'sine' : 'triangle';
      osc.frequency.value = mode === 'heartbeat' ? 68 : 220;
      gain.gain.value = 0;
      osc.connect(gain);
      gain.connect(ctx.destination);
      osc.start();

      this.ctx = ctx;
      this.osc = osc;
      this.gain = gain;
      return true;
    } catch {
      this.stop();
      return false;
    }
  }

  setMode(mode: 'vibration' | 'heartbeat'): void {
    this.mode = mode;
    if (this.osc) {
      this.osc.type = mode === 'heartbeat' ? 'sine' : 'triangle';
      if (mode === 'heartbeat' && this.ctx) {
        this.osc.frequency.setTargetAtTime(68, this.ctx.currentTime, 0.03);
      }
    }
  }

  setVolume(vol: number): void {
    this.volume = Math.min(1, Math.max(0, vol));
  }

  pushSample(opticalDelta: number): void {
    if (!this.ctx || !this.osc || !this.gain) return;
    const absVal = Math.abs(opticalDelta);
    this.runningNorm = Math.max(1e-3, this.runningNorm * 0.96 + absVal * 0.04);
    const normAmp = Math.min(1, absVal / Math.max(2.5, this.runningNorm * 2.2));
    const now = this.ctx.currentTime;

    if (this.mode === 'heartbeat') {
      const targetGain = opticalDelta > 0.3 ? normAmp * this.volume * 0.45 : 0.0;
      this.gain.gain.setTargetAtTime(targetGain, now, 0.02);
    } else {
      const freq = 140 + Math.min(480, normAmp * 340);
      const targetGain = normAmp * this.volume * 0.25;
      this.osc.frequency.setTargetAtTime(freq, now, 0.025);
      this.gain.gain.setTargetAtTime(targetGain, now, 0.025);
    }
  }

  stop(): void {
    try {
      this.osc?.stop();
    } catch {
      // already stopped
    }
    this.osc?.disconnect();
    this.gain?.disconnect();
    if (this.ctx) {
      void this.ctx.close().catch(() => {});
      this.ctx = null;
    }
    this.osc = null;
    this.gain = null;
  }
}
