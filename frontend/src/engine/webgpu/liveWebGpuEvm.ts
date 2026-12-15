/**
 * WebGPU Compute Shader Live EVM Acceleration with strict zero-dep local WebGPU types.
 * Provides real-time pixel-parallel temporal IIR magnification in Live Camera Mode
 * when WebGPU is supported, and exposes capability checks for CPU fallback.
 */

interface WebGpuDeviceLike {
  createShaderModule(desc: { code: string }): unknown;
  createBuffer(desc: { size: number; usage: number }): WebGpuBufferLike;
  createComputePipeline(desc: unknown): unknown;
  createBindGroup(desc: unknown): unknown;
  createCommandEncoder(): WebGpuCommandEncoderLike;
  queue: {
    writeBuffer(buf: WebGpuBufferLike, offset: number, data: ArrayBufferView): void;
    submit(cmds: unknown[]): void;
  };
  destroy(): void;
}

interface WebGpuBufferLike {
  mapAsync(mode: number): Promise<void>;
  getMappedRange(): ArrayBuffer;
  unmap(): void;
  destroy(): void;
}

interface WebGpuCommandEncoderLike {
  beginComputePass(): {
    setPipeline(p: unknown): void;
    setBindGroup(i: number, bg: unknown): void;
    dispatchWorkgroups(x: number, y?: number, z?: number): void;
    end(): void;
  };
  copyBufferToBuffer(src: WebGpuBufferLike, so: number, dst: WebGpuBufferLike, doff: number, size: number): void;
  finish(): unknown;
}

interface NavigatorWithGpu {
  gpu?: {
    requestAdapter(): Promise<{ requestDevice(): Promise<WebGpuDeviceLike> } | null>;
  };
}

export function isWebGpuAvailable(): boolean {
  if (typeof navigator === 'undefined') return false;
  return typeof (navigator as unknown as NavigatorWithGpu).gpu !== 'undefined';
}

const LIVE_EVM_WGSL = /* wgsl */ `
struct Params {
  count: u32,
  lowA: f32,
  highA: f32,
  alpha: f32,
  chromAtten: f32,
  pad0: f32,
  pad1: f32,
  pad2: f32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> srcRgba: array<u32>;
@group(0) @binding(2) var<storage, read_write> lowState: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> highState: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> dstRgba: array<u32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  if (idx >= params.count) { return; }

  let packed = srcRgba[idx];
  let r = f32(packed & 0xFFu);
  let g = f32((packed >> 8u) & 0xFFu);
  let b = f32((packed >> 16u) & 0xFFu);
  let a = (packed >> 24u) & 0xFFu;

  let cur = vec4<f32>(r, g, b, 0.0);
  let lpL = lowState[idx] * (1.0 - params.lowA) + cur * params.lowA;
  let lpH = highState[idx] * (1.0 - params.highA) + cur * params.highA;
  lowState[idx] = lpL;
  highState[idx] = lpH;

  let band = lpH - lpL;
  let lum = 0.299 * band.r + 0.587 * band.g + 0.114 * band.b;
  let chromR = band.r - lum;
  let chromG = band.g - lum;
  let chromB = band.b - lum;

  let dr = (lum + chromR * params.chromAtten) * params.alpha;
  let dg = (lum + chromG * params.chromAtten) * params.alpha;
  let db = (lum + chromB * params.chromAtten) * params.alpha;

  let oru = u32(clamp(r + dr, 0.0, 255.0));
  let ogu = u32(clamp(g + dg, 0.0, 255.0));
  let obu = u32(clamp(b + db, 0.0, 255.0));
  dstRgba[idx] = oru | (ogu << 8u) | (obu << 16u) | (a << 24u);
}
`;

export class WebGpuLiveEvmEngine {
  private device: WebGpuDeviceLike | null = null;
  private pipeline: unknown = null;
  private pixelCount = 0;
  private paramBuf: WebGpuBufferLike | null = null;
  private srcBuf: WebGpuBufferLike | null = null;
  private lowBuf: WebGpuBufferLike | null = null;
  private highBuf: WebGpuBufferLike | null = null;
  private dstBuf: WebGpuBufferLike | null = null;
  private readBuf: WebGpuBufferLike | null = null;
  private bindGroup: unknown = null;
  private initialized = false;

  async init(): Promise<boolean> {
    if (!isWebGpuAvailable()) return false;
    try {
      const adapter = await (navigator as unknown as NavigatorWithGpu).gpu!.requestAdapter();
      if (!adapter) return false;
      const dev = await adapter.requestDevice();
      this.device = dev;
      const module = dev.createShaderModule({ code: LIVE_EVM_WGSL });
      this.pipeline = dev.createComputePipeline({
        layout: 'auto',
        compute: { module, entryPoint: 'main' },
      });
      return true;
    } catch {
      this.dispose();
      return false;
    }
  }

  private ensureBuffers(count: number) {
    const dev = this.device;
    if (!dev) return;
    if (this.pixelCount === count && this.srcBuf) return;

    this.paramBuf?.destroy();
    this.srcBuf?.destroy();
    this.lowBuf?.destroy();
    this.highBuf?.destroy();
    this.dstBuf?.destroy();
    this.readBuf?.destroy();

    const STORAGE = 0x80;
    const COPY_DST = 0x08;
    const COPY_SRC = 0x04;
    const UNIFORM = 0x40;
    const MAP_READ = 0x01;

    this.pixelCount = count;
    this.initialized = false;
    this.paramBuf = dev.createBuffer({ size: 32, usage: UNIFORM | COPY_DST });
    this.srcBuf = dev.createBuffer({ size: count * 4, usage: STORAGE | COPY_DST });
    this.lowBuf = dev.createBuffer({ size: count * 16, usage: STORAGE | COPY_DST });
    this.highBuf = dev.createBuffer({ size: count * 16, usage: STORAGE | COPY_DST });
    this.dstBuf = dev.createBuffer({ size: count * 4, usage: STORAGE | COPY_SRC });
    this.readBuf = dev.createBuffer({ size: count * 4, usage: COPY_DST | MAP_READ });

    const pipelineLike = this.pipeline as { getBindGroupLayout(i: number): unknown };
    this.bindGroup = dev.createBindGroup({
      layout: pipelineLike.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.paramBuf } },
        { binding: 1, resource: { buffer: this.srcBuf } },
        { binding: 2, resource: { buffer: this.lowBuf } },
        { binding: 3, resource: { buffer: this.highBuf } },
        { binding: 4, resource: { buffer: this.dstBuf } },
      ],
    });
  }

  async processFrame(
    rgba: Uint8ClampedArray,
    alpha: number,
    lowA: number,
    highA: number,
    chromAtten: number,
  ): Promise<Uint8ClampedArray | null> {
    if (!this.device || !this.pipeline) return null;
    const count = Math.floor(rgba.length / 4);
    if (count <= 0) return null;

    this.ensureBuffers(count);
    if (!this.initialized) {
      const seed = new Float32Array(count * 4);
      for (let i = 0; i < count; i++) {
        seed[i * 4] = rgba[i * 4];
        seed[i * 4 + 1] = rgba[i * 4 + 1];
        seed[i * 4 + 2] = rgba[i * 4 + 2];
      }
      this.device.queue.writeBuffer(this.lowBuf!, 0, seed);
      this.device.queue.writeBuffer(this.highBuf!, 0, seed);
      this.initialized = true;
    }

    const pArr = new ArrayBuffer(32);
    const uView = new Uint32Array(pArr);
    const fView = new Float32Array(pArr);
    uView[0] = count;
    fView[1] = lowA;
    fView[2] = highA;
    fView[3] = alpha;
    fView[4] = chromAtten;
    this.device.queue.writeBuffer(this.paramBuf!, 0, uView);
    this.device.queue.writeBuffer(this.srcBuf!, 0, new Uint32Array(rgba.buffer, rgba.byteOffset, count));

    const enc = this.device.createCommandEncoder();
    const pass = enc.beginComputePass();
    pass.setPipeline(this.pipeline);
    pass.setBindGroup(0, this.bindGroup);
    pass.dispatchWorkgroups(Math.ceil(count / 64));
    pass.end();
    enc.copyBufferToBuffer(this.dstBuf!, 0, this.readBuf!, 0, count * 4);
    this.device.queue.submit([enc.finish()]);

    await this.readBuf!.mapAsync(0x01);
    const mapped = new Uint8ClampedArray(this.readBuf!.getMappedRange());
    const out = new Uint8ClampedArray(mapped);
    this.readBuf!.unmap();
    return out;
  }

  reset() {
    this.initialized = false;
  }

  dispose() {
    this.paramBuf?.destroy();
    this.srcBuf?.destroy();
    this.lowBuf?.destroy();
    this.highBuf?.destroy();
    this.dstBuf?.destroy();
    this.readBuf?.destroy();
    this.device?.destroy();
    this.device = null;
    this.pipeline = null;
  }
}
