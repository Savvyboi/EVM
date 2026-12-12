/**
 * Browser-native video frame decoder using HTMLVideoElement + Canvas2D.
 * Fixes i=0 seeked hangs, mobile VFR frame stalls, and Infinity WebM durations.
 */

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
      resolve(false); // timed out gracefully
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

export async function decodeVideoFile(
  file: File,
  options: {
    maxWidth?: number;
    targetFps?: number;
    maxDurationSec?: number;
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
      // Wait briefly for first frame to be decoded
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

    const usedDuration = Math.min(rawDuration, maxDurationSec);
    const frameCount = Math.max(12, Math.min(144, Math.round(usedDuration * targetFps)));
    const effectiveFps = frameCount / usedDuration;

    const canvas = document.createElement('canvas');
    canvas.width = procW;
    canvas.height = procH;
    const ctx = canvas.getContext('2d', { willReadFrequently: true });
    if (!ctx) throw new Error('Canvas 2D context unavailable');

    const framesRgba: Uint8ClampedArray[] = [];
    let thumbnailDataUrl = '';

    for (let i = 0; i < frameCount; i++) {
      const t = Math.min(Math.max(0, i / effectiveFps), Math.max(0, rawDuration - 0.01));
      const alreadyAtFrame = Math.abs(video.currentTime - t) < 1e-4 && video.readyState >= 2;
      if (!alreadyAtFrame) {
        const seekWait = waitForEventWithTimeout(video, 'seeked', 3000);
        video.currentTime = t;
        const okSeek = await seekWait;
        if (!okSeek && framesRgba.length > 0) {
          // Graceful stop on truncated/corrupt tail frame instead of hanging forever
          break;
        }
      }

      ctx.drawImage(video, 0, 0, procW, procH);
      const data = ctx.getImageData(0, 0, procW, procH).data;
      framesRgba.push(new Uint8ClampedArray(data));
      if (i === 0) {
        thumbnailDataUrl = canvas.toDataURL('image/jpeg', 0.9);
      }
      options.onProgress?.(Math.round(((i + 1) / frameCount) * 100));
    }

    if (framesRgba.length === 0) {
      throw new Error('Could not decode any frames from this video.');
    }

    const actualCount = framesRgba.length;
    const actualDuration = actualCount / effectiveFps;
    const clippedNotice =
      rawDuration > maxDurationSec + 0.25
        ? `Clipped to first ${maxDurationSec.toFixed(0)}s (${procW}×${procH} @ ${effectiveFps.toFixed(0)} fps) for mobile memory safety.`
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
      clippedNotice,
    };
  } finally {
    video.removeAttribute('src');
    video.load();
    URL.revokeObjectURL(objectUrl);
  }
}
