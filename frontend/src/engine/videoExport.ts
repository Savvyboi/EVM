/**
 * Export processed RGBA frames to a downloadable MP4 (WebCodecs + mp4-muxer)
 * with automatic MediaRecorder fallback for older browsers.
 */

import { ArrayBufferTarget, Muxer } from 'mp4-muxer';
import type { JobMetrics, ScaleCalibration } from '../api/client';
import { scaleCalibration } from './evm';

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

export async function exportAnnotatedFramesToVideoBlob(
  framesRgba: Uint8ClampedArray[],
  width: number,
  height: number,
  fps: number,
  metrics: JobMetrics | null,
  origSize?: [number, number],
  calibration?: ScaleCalibration | null,
  includeHud = true,
): Promise<ExportedVideo> {
  if (!includeHud) {
    return exportFramesToVideoBlob(framesRgba, width, height, fps);
  }
  const barH = 76;
  const outW = Math.max(320, width % 2 === 0 ? width : width + 1);
  const outH = (height % 2 === 0 ? height : height + 1) + barH;

  const compCanvas = document.createElement('canvas');
  compCanvas.width = outW;
  compCanvas.height = outH;
  const ctx = compCanvas.getContext('2d', { willReadFrequently: true });
  if (!ctx) throw new Error('Canvas 2D unavailable for annotated export');

  const srcCanvas = document.createElement('canvas');
  srcCanvas.width = width;
  srcCanvas.height = height;
  const srcCtx = srcCanvas.getContext('2d');
  if (!srcCtx) throw new Error('Canvas 2D unavailable');
  const srcImg = srcCtx.createImageData(width, height);

  const analysis = metrics?.signal_analysis ?? null;
  const wave = analysis?.waveform ?? [];
  const probes = analysis?.probe_signals ?? [];
  const boxes = metrics?.tracked_boxes ?? null;
  const wMin = wave.length > 0 ? Math.min(...wave) : -1;
  const wMax = wave.length > 0 ? Math.max(...wave) : 1;
  const wSpan = Math.max(1e-6, wMax - wMin);
  const effFps = metrics?.effective_fps ?? fps;
  const refW = origSize ? origSize[0] : (metrics?.processed_width ?? width);
  const refH = origSize ? origSize[1] : (metrics?.processed_height ?? height);
  const sx = width / Math.max(1, refW);
  const sy = height / Math.max(1, refH);

  // Compute clean scale bar length in pixels
  let scaleBarPx = 0;
  let scaleBarLabel = '';
  if (calibration && calibration.px_distance > 1e-3 && calibration.real_mm > 0) {
    const pxScaled = calibration.px_distance * 0.5 * (sx + sy);
    const barPx = Math.max(24, Math.min(Math.round(width * 0.25), Math.round(pxScaled)));
    const phys = scaleCalibration(barPx / Math.max(1e-3, 0.5 * (sx + sy)), calibration);
    scaleBarPx = barPx;
    scaleBarLabel = `${phys.value.toFixed(phys.value >= 10 ? 1 : 2)} ${phys.unit}`;
  }

  const annotated: Uint8ClampedArray[] = new Array(framesRgba.length);
  for (let t = 0; t < framesRgba.length; t++) {
    srcImg.data.set(framesRgba[t]);
    srcCtx.putImageData(srcImg, 0, 0);

    ctx.fillStyle = '#0b1120';
    ctx.fillRect(0, 0, outW, outH);
    const drawX = Math.floor((outW - width) / 2);
    ctx.drawImage(srcCanvas, drawX, 0);

    // Tracked reticle overlay ([cx, cy, bw, bh, angle])
    if (boxes && boxes[t]) {
      const [cx, cy, bw, bh, angle] = boxes[t];
      ctx.save();
      ctx.translate(drawX + cx, cy);
      ctx.rotate(angle || 0);
      ctx.strokeStyle = 'rgba(56, 189, 248, 0.85)';
      ctx.lineWidth = 1.5;
      ctx.setLineDash([4, 3]);
      ctx.strokeRect(-bw / 2, -bh / 2, bw, bh);
      ctx.setLineDash([]);
      ctx.beginPath();
      ctx.moveTo(-6, 0);
      ctx.lineTo(6, 0);
      ctx.moveTo(0, -6);
      ctx.lineTo(0, 6);
      ctx.stroke();
      ctx.restore();
    }

    // Physical scale bar overlay in bottom-right of video pane
    if (scaleBarPx > 0) {
      const barRight = drawX + width - 10;
      const barLeft = barRight - scaleBarPx;
      const barTop = height - 12;
      ctx.save();
      ctx.fillStyle = 'rgba(15, 23, 42, 0.7)';
      ctx.fillRect(barLeft - 4, barTop - 16, scaleBarPx + 8, 22);
      ctx.strokeStyle = '#f8fafc';
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(barLeft, barTop);
      ctx.lineTo(barRight, barTop);
      ctx.moveTo(barLeft, barTop - 4);
      ctx.lineTo(barLeft, barTop + 3);
      ctx.moveTo(barRight, barTop - 4);
      ctx.lineTo(barRight, barTop + 3);
      ctx.stroke();
      ctx.font = 'bold 10px ui-monospace, monospace';
      ctx.fillStyle = '#f8fafc';
      ctx.textAlign = 'center';
      ctx.fillText(scaleBarLabel, (barLeft + barRight) * 0.5, barTop - 4);
      ctx.restore();
    }

    // Draw sensor pins on frame if any
    if (probes.length > 0) {
      for (const p of probes) {
        const px = drawX + p.x * sx;
        const py = p.y * sy;
        ctx.save();
        ctx.fillStyle = p.color;
        ctx.strokeStyle = '#ffffff';
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        ctx.arc(px, py, 5, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();
        ctx.font = 'bold 10px ui-monospace, monospace';
        ctx.fillStyle = '#ffffff';
        ctx.fillText(p.label, px + 7, py + 3);
        ctx.restore();
      }
    }

    // Telemetry bottom bar
    const barY = outH - barH;
    ctx.fillStyle = '#0f172a';
    ctx.fillRect(0, barY, outW, barH);
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.25)';
    ctx.beginPath();
    ctx.moveTo(0, barY);
    ctx.lineTo(outW, barY);
    ctx.stroke();

    // Header badge text inside bar
    ctx.font = 'bold 11px ui-monospace, SFMono-Regular, monospace';
    ctx.fillStyle = '#e2e8f0';
    const timeSec = (t / effFps).toFixed(2);
    let summary = `t=${timeSec}s`;
    if (analysis?.peak_freq_hz != null) {
      summary += `  ${analysis.peak_freq_hz.toFixed(2)}Hz`;
    }
    if (analysis?.peak_bpm != null) {
      summary += ` (${Math.round(analysis.peak_bpm)} BPM)`;
    }
    if (analysis?.hrv_rmssd_ms != null) {
      summary += `  HRV:${analysis.hrv_rmssd_ms.toFixed(0)}ms`;
    }
    if (analysis?.breathing_rpm != null) {
      summary += `  BR:${analysis.breathing_rpm.toFixed(1)}/m`;
    }
    if (analysis?.snr_db != null) {
      summary += `  SNR:${analysis.snr_db.toFixed(1)}dB`;
    } else if (metrics?.quality_score != null) {
      summary += `  Q:${metrics.quality_score}`;
    }
    ctx.fillText(summary, 10, barY + 15);

    // Waveform plot + playhead
    if (wave.length >= 2) {
      const plotX = 10;
      const plotW = outW - 20;
      const plotTop = barY + 24;
      const plotH = barH - 32;
      ctx.strokeStyle = '#38bdf8';
      ctx.lineWidth = 1.75;
      ctx.beginPath();
      for (let i = 0; i < wave.length; i++) {
        const x = plotX + (i / Math.max(1, wave.length - 1)) * plotW;
        const y = plotTop + plotH - ((wave[i] - wMin) / wSpan) * plotH;
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.stroke();

      const headX = plotX + (t / Math.max(1, wave.length - 1)) * plotW;
      ctx.strokeStyle = '#22c55e';
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(headX, plotTop - 2);
      ctx.lineTo(headX, plotTop + plotH + 2);
      ctx.stroke();
    }

    const compData = ctx.getImageData(0, 0, outW, outH).data;
    annotated[t] = new Uint8ClampedArray(compData);
  }

  return exportFramesToVideoBlob(annotated, outW, outH, fps);
}
