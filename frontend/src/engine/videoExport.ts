/**
 * Export processed RGBA frames to a downloadable MP4 (WebCodecs + mp4-muxer)
 * with automatic MediaRecorder fallback for older browsers.
 */

import { ArrayBufferTarget, Muxer } from 'mp4-muxer';

export interface ExportedVideo {
  blob: Blob;
  extension: 'mp4' | 'webm';
}

async function exportWithWebCodecs(
  framesRgba: Uint8ClampedArray[],
  width: number,
  height: number,
  fps: number,
): Promise<ExportedVideo> {
  const evenW = width % 2 === 0 ? width : width - 1;
  const evenH = height % 2 === 0 ? height : height - 1;
  const bitrate = Math.max(800_000, Math.min(4_000_000, Math.round(evenW * evenH * fps * 0.25)));

  const target = new ArrayBufferTarget();
  const muxer = new Muxer({
    target,
    video: {
      codec: 'avc',
      width: evenW,
      height: evenH,
    },
    fastStart: 'in-memory',
  });

  let encodeError: Error | null = null;
  const encoder = new VideoEncoder({
    output: (chunk, meta) => muxer.addVideoChunk(chunk, meta),
    error: (err) => {
      encodeError = err instanceof Error ? err : new Error(String(err));
    },
  });

  const codecCandidates = ['avc1.42001f', 'avc1.42E01E', 'avc1.42001e', 'avc1.4d401f'];
  let chosenCodec: string | null = null;
  for (const codec of codecCandidates) {
    const support = await VideoEncoder.isConfigSupported({
      codec,
      width: evenW,
      height: evenH,
      bitrate,
      framerate: fps,
    });
    if (support.supported) {
      chosenCodec = codec;
      break;
    }
  }
  if (!chosenCodec) {
    throw new Error('H.264 WebCodecs encoder unsupported');
  }

  encoder.configure({
    codec: chosenCodec,
    width: evenW,
    height: evenH,
    bitrate,
    framerate: fps,
  });

  const canvas = document.createElement('canvas');
  canvas.width = evenW;
  canvas.height = evenH;
  const ctx = canvas.getContext('2d');
  if (!ctx) throw new Error('Canvas 2D unavailable');

  const frameDurationUs = Math.round(1_000_000 / fps);
  for (let i = 0; i < framesRgba.length; i++) {
    if (encodeError) throw encodeError;
    const imgData = new ImageData(new Uint8ClampedArray(framesRgba[i]), width, height);
    ctx.putImageData(imgData, 0, 0);
    const vf = new VideoFrame(canvas, {
      timestamp: i * frameDurationUs,
      duration: frameDurationUs,
    });
    encoder.encode(vf, { keyFrame: i % Math.max(1, Math.round(fps)) === 0 });
    vf.close();
  }

  await encoder.flush();
  encoder.close();
  if (encodeError) throw encodeError;
  muxer.finalize();

  return {
    blob: new Blob([target.buffer], { type: 'video/mp4' }),
    extension: 'mp4',
  };
}

async function exportWithMediaRecorder(
  framesRgba: Uint8ClampedArray[],
  width: number,
  height: number,
  fps: number,
): Promise<ExportedVideo> {
  if (typeof MediaRecorder === 'undefined') {
    throw new Error('Video export is not supported in this browser.');
  }

  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext('2d');
  if (!ctx) throw new Error('Canvas 2D unavailable');

  const candidates: Array<{ mime: string; ext: 'mp4' | 'webm' }> = [
    { mime: 'video/mp4;codecs=avc1', ext: 'mp4' },
    { mime: 'video/mp4', ext: 'mp4' },
    { mime: 'video/webm;codecs=vp9', ext: 'webm' },
    { mime: 'video/webm;codecs=vp8', ext: 'webm' },
    { mime: 'video/webm', ext: 'webm' },
  ];
  const chosen = candidates.find((c) => MediaRecorder.isTypeSupported(c.mime)) ?? {
    mime: '',
    ext: 'webm' as const,
  };

  const stream = canvas.captureStream(fps);
  const recorder = chosen.mime
    ? new MediaRecorder(stream, { mimeType: chosen.mime })
    : new MediaRecorder(stream);

  const chunks: BlobPart[] = [];
  recorder.ondataavailable = (e) => {
    if (e.data && e.data.size > 0) chunks.push(e.data);
  };

  const stopped = new Promise<Blob>((resolve) => {
    recorder.onstop = () => {
      resolve(new Blob(chunks, { type: chosen.mime || 'video/webm' }));
    };
  });

  recorder.start();
  const intervalMs = Math.max(10, Math.round(1000 / fps));
  for (let i = 0; i < framesRgba.length; i++) {
    const imgData = new ImageData(new Uint8ClampedArray(framesRgba[i]), width, height);
    ctx.putImageData(imgData, 0, 0);
    await new Promise((r) => setTimeout(r, intervalMs));
  }
  recorder.stop();
  const blob = await stopped;
  return { blob, extension: chosen.ext };
}

export async function exportFramesToVideoBlob(
  framesRgba: Uint8ClampedArray[],
  width: number,
  height: number,
  fps: number,
): Promise<ExportedVideo> {
  if (typeof VideoEncoder !== 'undefined' && typeof VideoFrame !== 'undefined') {
    try {
      return await exportWithWebCodecs(framesRgba, width, height, fps);
    } catch {
      // Fall through to MediaRecorder
    }
  }
  return exportWithMediaRecorder(framesRgba, width, height, fps);
}
