/**
 * Browser-native video probe & frame decoder using HTMLVideoElement + Canvas2D.
 * Supports clip trimming (startTime..endTime), iOS Safari blank frame 0 recovery,
 * truncated tail timeout guards, and Infinity WebM duration fallback.
 */

export interface ProbedVideoInfo {
  duration: number;
  width: number;
  height: number;
  previewUrl: string;
}

export interface DecodedVideoFrames {
  framesRgba: Uint8ClampedArray[];
  width: number;
  height: number;
  origWidth: number;
  origHeight: number;
  fps: number;
  frameCount: number;
  durationSeconds: number;
  thumbnailDataUrl: string;
  frameTimestamps: number[];
  vfrJitterPct: number;
  clippedNotice?: string;
}

export function frameRgbaToDataUrl(
  rgba: Uint8ClampedArray,
  width: number,
  height: number,
): string {
  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext('2d');
  if (!ctx) return '';
  const imgData = new ImageData(new Uint8ClampedArray(rgba), width, height);
  ctx.putImageData(imgData, 0, 0);
  return canvas.toDataURL('image/jpeg', 0.9);
}

function waitForEventWithTimeout(
  el: EventTarget,
  eventName: string,
  timeoutMs = 3000,
): Promise<boolean> {
  return new Promise((resolve, reject) => {
    const timer = window.setTimeout(() => {
      cleanup();
      resolve(false);
    }, timeoutMs);

    const onOk = () => {
      cleanup();
      resolve(true);
    };
    const onErr = () => {
      cleanup();
      reject(new Error(`Media element failed while waiting for ${eventName}`));
    };
    const cleanup = () => {
      window.clearTimeout(timer);
      el.removeEventListener(eventName, onOk);
      el.removeEventListener('error', onErr);
    };

    el.addEventListener(eventName, onOk, { once: true });
    el.addEventListener('error', onErr, { once: true });
  });
}

export async function probeLocalVideoFile(file: File): Promise<ProbedVideoInfo> {
  const previewUrl = URL.createObjectURL(file);
  const video = document.createElement('video');
  video.muted = true;
  video.playsInline = true;
  video.preload = 'metadata';
  video.src = previewUrl;
  video.load();

  try {
    if (video.readyState < 1) {
      const ok = await waitForEventWithTimeout(video, 'loadedmetadata', 6000);
      if (!ok) {
        throw new Error('Timed out reading video metadata. Try an MP4/MOV clip.');
      }
    }
    const duration = Number.isFinite(video.duration) && video.duration > 0 ? video.duration : 4.0;
    return {
      duration,
      width: video.videoWidth || 320,
      height: video.videoHeight || 240,
      previewUrl,
    };
  } catch (err) {
    URL.revokeObjectURL(previewUrl);
    throw err;
  } finally {
    video.removeAttribute('src');
    video.load();
  }
}

function isBlankFrame(data: Uint8ClampedArray): boolean {
  // Sample sparsely across frame; all-zero RGB indicates decoder hadn't painted yet
  const step = Math.max(16, Math.floor(data.length / 200) * 4);
  for (let i = 0; i < data.length; i += step) {
    if (data[i] > 2 || data[i + 1] > 2 || data[i + 2] > 2) return false;
  }
  return true;
}

export async function decodeVideoFile(
  file: File,
  options: {
    maxWidth?: number;
    targetFps?: number;
    maxDurationSec?: number;
    startTime?: number;
    endTime?: number;
    onProgress?: (pct: number) => void;
  } = {},
): Promise<DecodedVideoFrames> {
  const maxWidth = options.maxWidth ?? 400;
  const targetFps = options.targetFps ?? 24;
  const maxDurationSec = options.maxDurationSec ?? 6.0;

  const objectUrl = URL.createObjectURL(file);
  const video = document.createElement('video');
  video.muted = true;
  video.playsInline = true;
  video.preload = 'auto';
  video.src = objectUrl;
  video.load();

  try {
    if (video.readyState < 1) {
      const okMeta = await waitForEventWithTimeout(video, 'loadedmetadata', 6000);
      if (!okMeta) {
        throw new Error('Timed out reading video metadata. Try an MP4/MOV clip.');
      }
    }
    if (video.readyState < 2) {
      await waitForEventWithTimeout(video, 'loadeddata', 2500);
    }

    const origWidth = video.videoWidth || 320;
    const origHeight = video.videoHeight || 240;
    const rawDuration =
      Number.isFinite(video.duration) && video.duration > 0 ? video.duration : 4.0;

    let procW = origWidth;
    let procH = origHeight;
    if (origWidth > maxWidth) {
      const scale = maxWidth / origWidth;
      procW = Math.max(16, Math.floor((origWidth * scale) / 2) * 2);
      procH = Math.max(16, Math.floor((origHeight * scale) / 2) * 2);
    } else {
      procW = Math.max(16, Math.floor(origWidth / 2) * 2);
      procH = Math.max(16, Math.floor(origHeight / 2) * 2);
    }

    const trimStart = Math.max(0, Math.min(rawDuration - 0.5, options.startTime ?? 0));
    const maxEnd = Math.min(rawDuration, trimStart + maxDurationSec);
    const trimEnd = Math.max(trimStart + 0.5, Math.min(maxEnd, options.endTime ?? maxEnd));
    const usedDuration = trimEnd - trimStart;

    const frameCount = Math.max(12, Math.min(144, Math.round(usedDuration * targetFps)));
    const effectiveFps = frameCount / usedDuration;

    const canvas = document.createElement('canvas');
    canvas.width = procW;
    canvas.height = procH;
    const ctx = canvas.getContext('2d', { willReadFrequently: true });
    if (!ctx) throw new Error('Canvas 2D context unavailable');

    const framesRgba: Uint8ClampedArray[] = [];
    const frameTimestamps: number[] = [];
    let thumbnailDataUrl = '';

    for (let i = 0; i < frameCount; i++) {
      // Slight 1ms offset on t=0 helps iOS Safari paint frame 0 reliably
      const rawT = trimStart + i / effectiveFps;
      const t = Math.min(Math.max(0.001, rawT), Math.max(0.001, rawDuration - 0.01));
      const alreadyAtFrame = Math.abs(video.currentTime - t) < 1e-4 && video.readyState >= 2;
      if (!alreadyAtFrame) {
        const seekWait = waitForEventWithTimeout(video, 'seeked', 3000);
        video.currentTime = t;
        const okSeek = await seekWait;
        if (!okSeek && framesRgba.length > 0) {
          break;
        }
      }

      const actualMediaTime = Number.isFinite(video.currentTime) ? video.currentTime : t;
      ctx.drawImage(video, 0, 0, procW, procH);
      let data = ctx.getImageData(0, 0, procW, procH).data;
      if (i === 0 && isBlankFrame(data)) {
        await new Promise((r) => requestAnimationFrame(r));
        ctx.drawImage(video, 0, 0, procW, procH);
        data = ctx.getImageData(0, 0, procW, procH).data;
      }

      framesRgba.push(new Uint8ClampedArray(data));
      frameTimestamps.push(Number((actualMediaTime - trimStart).toFixed(4)));
      if (i === 0) {
        thumbnailDataUrl = canvas.toDataURL('image/jpeg', 0.9);
      }
      options.onProgress?.(Math.round(((i + 1) / frameCount) * 100));
    }

    if (framesRgba.length === 0) {
      throw new Error('Could not decode any frames from this video.');
    }

    let vfrJitterPct = 0;
    if (frameTimestamps.length > 3) {
      const dts: number[] = [];
      for (let i = 1; i < frameTimestamps.length; i++) {
        dts.push(Math.max(1e-4, frameTimestamps[i] - frameTimestamps[i - 1]));
      }
      const meanDt = dts.reduce((a, b) => a + b, 0) / dts.length;
      const stdDt = Math.sqrt(
        dts.reduce((acc, d) => acc + (d - meanDt) * (d - meanDt), 0) / dts.length,
      );
      vfrJitterPct = Number(((stdDt / Math.max(1e-5, meanDt)) * 100).toFixed(2));
    }

    const actualCount = framesRgba.length;
    const actualDuration = actualCount / effectiveFps;
    const wasTrimmed = rawDuration > usedDuration + 0.25;
    const clippedNotice = wasTrimmed
      ? `Processed ${trimStart.toFixed(1)}s–${(trimStart + actualDuration).toFixed(1)}s (${procW}×${procH} @ ${effectiveFps.toFixed(0)} fps) for mobile memory safety.`
      : undefined;

    return {
      framesRgba,
      width: procW,
      height: procH,
      origWidth,
      origHeight,
      fps: Number(effectiveFps.toFixed(2)),
      frameCount: actualCount,
      durationSeconds: Number(actualDuration.toFixed(3)),
      thumbnailDataUrl,
      frameTimestamps,
      vfrJitterPct,
      clippedNotice,
    };
  } finally {
    video.removeAttribute('src');
    video.load();
    URL.revokeObjectURL(objectUrl);
  }
}
