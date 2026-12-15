/**
 * Visual Microphone — browser-side audio synthesis, speed shifting, and WAV export
 * for micro-vibration waveforms extracted by the Riesz phase engine.
 */

export function prepareAudioSamples(
  waveform: number[],
  fps: number,
  speedMultiplier = 1,
  targetSampleRate = 44100,
): Float32Array {
  if (!waveform || waveform.length < 2 || fps <= 0) {
    return new Float32Array(0);
  }
  const mult = Math.max(1, speedMultiplier);
  const srcDur = (waveform.length - 1) / fps;
  const outDur = Math.max(0.25, Math.min(30, srcDur / mult));
  const outLen = Math.max(64, Math.round(outDur * targetSampleRate));

  // Normalize waveform around zero and scale peak to 0.8
  let mean = 0;
  for (let i = 0; i < waveform.length; i++) mean += waveform[i];
  mean /= waveform.length;
  let maxAbs = 0;
  for (let i = 0; i < waveform.length; i++) {
    const a = Math.abs(waveform[i] - mean);
    if (a > maxAbs) maxAbs = a;
  }
  const norm = maxAbs > 1e-9 ? 0.8 / maxAbs : 0;

  // Apply short 20ms cosine fade-in/out to prevent speaker click
  const fadeSamples = Math.min(Math.floor(outLen * 0.1), Math.round(0.02 * targetSampleRate));
  const samples = new Float32Array(outLen);
  const nIn = waveform.length;

  for (let i = 0; i < outLen; i++) {
    const frac = (i / Math.max(1, outLen - 1)) * (nIn - 1);
    const i0 = Math.min(nIn - 1, Math.floor(frac));
    const i1 = Math.min(nIn - 1, i0 + 1);
    const alpha = frac - i0;
    const v = ((waveform[i0] - mean) * (1 - alpha) + (waveform[i1] - mean) * alpha) * norm;

    let env = 1;
    if (i < fadeSamples) {
      env = 0.5 * (1 - Math.cos((Math.PI * i) / Math.max(1, fadeSamples)));
    } else if (i >= outLen - fadeSamples) {
      env = 0.5 * (1 - Math.cos((Math.PI * (outLen - 1 - i)) / Math.max(1, fadeSamples)));
    }
    samples[i] = Math.max(-1, Math.min(1, v * env));
  }
  return samples;
}

export function playVibrationAudio(
  waveform: number[],
  fps: number,
  speedMultiplier = 10,
  onEnded?: () => void,
): { stop: () => void; durationSec: number } {
  const sampleRate = 44100;
  const samples = prepareAudioSamples(waveform, fps, speedMultiplier, sampleRate);
  if (samples.length === 0 || typeof AudioContext === 'undefined') {
    onEnded?.();
    return { stop: () => {}, durationSec: 0 };
  }
  const ctx = new AudioContext({ sampleRate });
  const buffer = ctx.createBuffer(1, samples.length, sampleRate);
  buffer.getChannelData(0).set(samples);

  const src = ctx.createBufferSource();
  src.buffer = buffer;
  src.connect(ctx.destination);
  let stoppedManually = false;
  src.onended = () => {
    void ctx.close().catch(() => {});
    if (!stoppedManually) onEnded?.();
  };
  src.start();

  return {
    durationSec: Number((samples.length / sampleRate).toFixed(2)),
    stop: () => {
      stoppedManually = true;
      try {
        src.stop();
      } catch {
        // already stopped
      }
      void ctx.close().catch(() => {});
    },
  };
}

export function encodeWavBlob(samples: Float32Array, sampleRate = 44100): Blob {
  const numChannels = 1;
  const bitsPerSample = 16;
  const byteRate = sampleRate * numChannels * (bitsPerSample / 8);
  const blockAlign = numChannels * (bitsPerSample / 8);
  const dataSize = samples.length * blockAlign;
  const buf = new ArrayBuffer(44 + dataSize);
  const view = new DataView(buf);

  const writeStr = (offset: number, s: string) => {
    for (let i = 0; i < s.length; i++) view.setUint8(offset + i, s.charCodeAt(i));
  };

  writeStr(0, 'RIFF');
  view.setUint32(4, 36 + dataSize, true);
  writeStr(8, 'WAVE');
  writeStr(12, 'fmt ');
  view.setUint32(16, 16, true); // PCM chunk size
  view.setUint16(20, 1, true); // PCM format
  view.setUint16(22, numChannels, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, byteRate, true);
  view.setUint16(32, blockAlign, true);
  view.setUint16(34, bitsPerSample, true);
  writeStr(36, 'data');
  view.setUint32(40, dataSize, true);

  let offset = 44;
  for (let i = 0; i < samples.length; i++) {
    const s = Math.max(-1, Math.min(1, samples[i]));
    view.setInt16(offset, s < 0 ? s * 0x8000 : s * 0x7fff, true);
    offset += 2;
  }
  return new Blob([buf], { type: 'audio/wav' });
}
