/// <reference lib="webworker" />
import type { EVMParams, JobMetrics } from '../api/client';
import { runBrowserEvmPipeline } from './evm';
import { generateSyntheticRgbaFrames } from './synthetic';

export type WorkerRequest =
  | {
      type: 'run';
      framesBuffers: ArrayBuffer[];
      width: number;
      height: number;
      fps: number;
      params: EVMParams;
      origSize: [number, number];
    }
  | {
      type: 'synthetic';
      signalType: 'color' | 'motion' | 'moving_arm';
    };

export type WorkerResponse =
  | {
      type: 'progress';
      status: 'stabilizing' | 'filtering';
      progress: number;
      message: string;
    }
  | {
      type: 'done';
      magnifiedBuffers: ArrayBuffer[];
      metrics: JobMetrics;
    }
  | {
      type: 'synthetic_done';
      framesBuffers: ArrayBuffer[];
      width: number;
      height: number;
      fps: number;
      frameCount: number;
      durationSeconds: number;
      defaultRoi?: [number, number, number, number];
    }
  | {
      type: 'error';
      error: string;
    };

self.onmessage = (event: MessageEvent<WorkerRequest>) => {
  const msg = event.data;
  try {
    if (msg.type === 'synthetic') {
      const res = generateSyntheticRgbaFrames({
        durationSec: 4.0,
        fps: 24,
        width: 320,
        height: 240,
        signalType: msg.signalType,
        shakeAmp: 15.0,
        seed: 42,
      });
      const buffers = res.framesRgba.map((u) => u.buffer as ArrayBuffer);
      const reply: WorkerResponse = {
        type: 'synthetic_done',
        framesBuffers: buffers,
        width: res.width,
        height: res.height,
        fps: res.fps,
        frameCount: res.frameCount,
        durationSeconds: res.durationSeconds,
        defaultRoi: res.defaultRoi,
      };
      self.postMessage(reply, buffers);
      return;
    }

    const framesRgba = msg.framesBuffers.map((buf) => new Uint8ClampedArray(buf));
    const { magnifiedFramesRgba, metrics } = runBrowserEvmPipeline(
      framesRgba,
      msg.width,
      msg.height,
      msg.fps,
      msg.params,
      msg.origSize,
      (status, progress, message) => {
        const prog: WorkerResponse = { type: 'progress', status, progress, message };
        self.postMessage(prog);
      },
    );

    const magnifiedBuffers = magnifiedFramesRgba.map((u) => u.buffer as ArrayBuffer);
    const done: WorkerResponse = { type: 'done', magnifiedBuffers, metrics };
    self.postMessage(done, magnifiedBuffers);
  } catch (err) {
    const fail: WorkerResponse = {
      type: 'error',
      error: err instanceof Error ? err.message : String(err),
    };
    self.postMessage(fail);
  }
};
