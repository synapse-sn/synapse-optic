/**
 * ROCm-Free 크로스플랫폼 WebGPU (WGSL Compute Shader) 스파이킹 신경망 가속기 & 검증기
 *
 * - 지원 환경: Tauri v2 WebView / Svelte 브라우저(`navigator.gpu`) 및 Headless Chromium CDP WebGPU(D3D12/Vulkan/Metal)
 * - ROCm / CUDA 의존성 0%: 표준 그래픽 드라이버(DirectX 12, Vulkan, Metal)만으로 AMD·NVIDIA·Intel·Apple GPU 가속 및 CPU 자동 폴백 지원
 * - 포함 커널:
 *   1) `WGSL_RETINA_LIF_SHADER`: 16x16 타일 국소 대비 적응형 망막 T=4 LIF 스파이크 인코더
 *   2) `WGSL_SNN_MATH_BATCH_SHADER`: `.snnmath`(SNMT v1) 400->192 T=4 은닉 LIF + 592->K 클래스 병렬 배치 추론 커널
 */
import { existsSync, mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

export interface SnmtParsedWeights {
  readonly featDim: number;
  readonly hiddenDim: number;
  readonly numClasses: number;
  readonly lifSteps: number;
  readonly leak: number;
  readonly theta: number;
  readonly labels: readonly string[];
  readonly wHidden: Float32Array;
  readonly bHidden: Float32Array;
  readonly wOut: Float32Array;
  readonly bOut: Float32Array;
}

export interface WebGpuSnnTestReport {
  readonly ok: boolean;
  readonly webgpuAvailable: boolean;
  readonly rocmRequired: false;
  readonly adapterInfo: {
    readonly vendor: string;
    readonly architecture: string;
    readonly device: string;
    readonly description: string;
    readonly isFallbackAdapter: boolean;
  };
  readonly retinaKernel: {
    readonly width: number;
    readonly height: number;
    readonly totalSpikes: number;
    readonly activePixels: number;
    readonly cpuGpuExactMatchRate: number;
    readonly dispatchMs: number;
  };
  readonly mathLifBatchKernel: {
    readonly batchSize: number;
    readonly numClasses: number;
    readonly gpuDispatchMs: number;
    readonly perSampleUs: number;
    readonly cpuGpuLabelMatchRate: number;
    readonly maxLogitAbsDiff: number;
    readonly meanCosineSimilarity: number;
  };
  readonly errorMessage?: string;
}

/**
 * WGSL 커널 1: 적응형 망막 T=4 LIF 스파이크 인코더 (@workgroup_size(16, 16))
 * params: [width, height, timeSteps, bgLum]
 */
export const WGSL_RETINA_LIF_SHADER = /* wgsl */ `
struct RetinaParams {
  width: u32,
  height: u32,
  time_steps: u32,
  bg_lum: f32,
  leak: f32,
  threshold: f32,
};

@group(0) @binding(0) var<uniform> params: RetinaParams;
@group(0) @binding(1) var<storage, read> pixels_u32: array<u32>;
@group(0) @binding(2) var<storage, read_write> spike_counts: array<u32>;

fn read_px(x: u32, y: u32) -> f32 {
  let idx = y * params.width + x;
  return f32(pixels_u32[idx] & 0xFFu);
}

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let x = gid.x;
  let y = gid.y;
  if (x >= params.width || y >= params.height) {
    return;
  }

  let px = read_px(x, y);
  let diff = params.bg_lum - px;
  let idx = y * params.width + x;
  if (diff < 18.0) {
    spike_counts[idx] = 0u;
    return;
  }

  let xl = select(0u, x - 1u, x > 0u);
  let xr = min(params.width - 1u, x + 1u);
  let yu = select(0u, y - 1u, y > 0u);
  let yd = min(params.height - 1u, y + 1u);

  let gx = abs(read_px(xr, y) - read_px(xl, y));
  let gy = abs(read_px(x, yd) - read_px(x, yu));
  let grad = clamp((gx + gy) / 255.0, 0.0, 1.0);
  let ink = clamp(diff / max(32.0, params.bg_lum - 15.0), 0.0, 1.0);
  let drive = 0.65 * ink + 0.35 * grad;

  var v: f32 = 0.0;
  var spikes: u32 = 0u;
  for (var t: u32 = 0u; t < params.time_steps; t = t + 1u) {
    v = v * params.leak + drive;
    if (v >= params.threshold) {
      spikes = spikes + 1u;
      v = v - params.threshold;
    }
  }
  spike_counts[idx] = spikes;
}
`;

/**
 * WGSL 커널 2: `.snnmath`(SNMT v1) 배치 병렬 스파이킹 분류기 (@workgroup_size(64))
 * 각 GPU 스레드 1개가 패치 1개의 (400 -> 192 T=4 LIF 적분 + 592 -> K 클래스 로짓) 전체를 병렬 수행합니다.
 */
export const WGSL_SNN_MATH_BATCH_SHADER = /* wgsl */ `
struct MathLifParams {
  batch_size: u32,
  feat_dim: u32,
  hidden_dim: u32,
  num_classes: u32,
  lif_steps: u32,
  leak: f32,
  theta: f32,
  pad0: f32,
};

@group(0) @binding(0) var<uniform> params: MathLifParams;
@group(0) @binding(1) var<storage, read> batch_feats: array<f32>;
@group(0) @binding(2) var<storage, read> w_hidden: array<f32>;
@group(0) @binding(3) var<storage, read> b_hidden: array<f32>;
@group(0) @binding(4) var<storage, read> w_out: array<f32>;
@group(0) @binding(5) var<storage, read> b_out: array<f32>;
@group(0) @binding(6) var<storage, read_write> out_logits: array<f32>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let b = gid.x;
  if (b >= params.batch_size) {
    return;
  }

  let feat_base = b * params.feat_dim;
  let concat_dim = params.feat_dim + params.hidden_dim;

  // 1) 은닉 LIF 층 (최대 256 뉴런 로컬 레지스터 배열)
  var h_rates: array<f32, 256>;
  let inv_steps = 1.0 / f32(max(1u, params.lif_steps));

  for (var h: u32 = 0u; h < params.hidden_dim; h = h + 1u) {
    let w_off = h * params.feat_dim;
    var drive: f32 = b_hidden[h];
    for (var i: u32 = 0u; i < params.feat_dim; i = i + 1u) {
      drive = drive + w_hidden[w_off + i] * batch_feats[feat_base + i];
    }

    var v: f32 = 0.0;
    var sp: u32 = 0u;
    for (var t: u32 = 0u; t < params.lif_steps; t = t + 1u) {
      v = v * params.leak + drive;
      if (v >= params.theta) {
        sp = sp + 1u;
        v = v - params.theta;
      }
    }
    h_rates[h] = f32(sp) * inv_steps;
  }

  // 2) 출력 Readout 선형 투영 (feats || h_rates -> num_classes)
  let logit_base = b * params.num_classes;
  for (var c: u32 = 0u; c < params.num_classes; c = c + 1u) {
    let row_off = c * concat_dim;
    var sum: f32 = b_out[c];
    for (var i: u32 = 0u; i < params.feat_dim; i = i + 1u) {
      sum = sum + w_out[row_off + i] * batch_feats[feat_base + i];
    }
    for (var h: u32 = 0u; h < params.hidden_dim; h = h + 1u) {
      sum = sum + w_out[row_off + params.feat_dim + h] * h_rates[h];
    }
    out_logits[logit_base + c] = sum;
  }
}
`;

const BROWSER_CANDIDATES: readonly string[] = [
  ...(process.env.SYNAPSE_WEBGPU_BROWSER ? [process.env.SYNAPSE_WEBGPU_BROWSER] : []),
  "C:/Program Files/Google/Chrome/Application/chrome.exe",
  "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe",
  "/usr/bin/google-chrome",
  "/usr/bin/chromium",
  "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
];

/** `.snnmath` (SNMT v1) 가중치 바이너리를 파싱하여 WebGPU Storage Buffer 업로드용 Float32Array 구조체로 변환 */
export function parseSnmtWeights(snmtBytes: Uint8Array): SnmtParsedWeights {
  if (snmtBytes.byteLength < 36) {
    throw new Error("유효하지 않은 .snnmath 파일 크기입니다.");
  }
  const magic = String.fromCharCode(snmtBytes[0], snmtBytes[1], snmtBytes[2], snmtBytes[3]);
  if (magic !== "SNMT") {
    throw new Error(`유효하지 않은 .snnmath 매직 헤더입니다: ${magic}`);
  }
  const view = new DataView(snmtBytes.buffer, snmtBytes.byteOffset, snmtBytes.byteLength);
  let pos = 4;
  const version = view.getUint32(pos, true);
  pos += 4;
  if (version !== 1) {
    throw new Error(`지원하지 않는 .snnmath 버전입니다: ${version}`);
  }
  const featDim = view.getUint32(pos, true);
  pos += 4;
  const hiddenDim = view.getUint32(pos, true);
  pos += 4;
  const numClasses = view.getUint32(pos, true);
  pos += 4;
  const lifSteps = view.getUint32(pos, true);
  pos += 4;
  const leak = view.getFloat32(pos, true);
  pos += 4;
  const theta = view.getFloat32(pos, true);
  pos += 4;
  const labelBytesLen = view.getUint32(pos, true);
  pos += 4;

  const labelSlice = snmtBytes.subarray(pos, pos + labelBytesLen);
  const labels = new TextDecoder("utf-8").decode(labelSlice).split("\n");
  pos += labelBytesLen;

  const readFloats = (count: number): Float32Array => {
    const out = new Float32Array(count);
    for (let i = 0; i < count; i++) {
      out[i] = view.getFloat32(pos, true);
      pos += 4;
    }
    return out;
  };

  const concatDim = featDim + hiddenDim;
  const wHidden = readFloats(hiddenDim * featDim);
  const bHidden = readFloats(hiddenDim);
  const wOut = readFloats(numClasses * concatDim);
  const bOut = readFloats(numClasses);

  return {
    featDim,
    hiddenDim,
    numClasses,
    lifSteps,
    leak,
    theta,
    labels,
    wHidden,
    bHidden,
    wOut,
    bOut,
  };
}

/** CPU 기준 `.snnmath` 배치 추론 (WebGPU WGSL 출력과의 수치 패리티 대조용) */
export function evaluateSnmtBatchCpu(
  weights: SnmtParsedWeights,
  batchFeats: Float32Array,
  batchSize: number
): Float32Array {
  const { featDim, hiddenDim, numClasses, lifSteps, leak, theta, wHidden, bHidden, wOut, bOut } =
    weights;
  const concatDim = featDim + hiddenDim;
  const outLogits = new Float32Array(batchSize * numClasses);
  const hRates = new Float32Array(hiddenDim);

  for (let b = 0; b < batchSize; b++) {
    const fBase = b * featDim;
    for (let h = 0; h < hiddenDim; h++) {
      const wOff = h * featDim;
      let drive = bHidden[h];
      for (let i = 0; i < featDim; i++) {
        drive += wHidden[wOff + i] * batchFeats[fBase + i];
      }
      let v = 0;
      let sp = 0;
      for (let t = 0; t < lifSteps; t++) {
        v = v * leak + drive;
        if (v >= theta) {
          sp++;
          v -= theta;
        }
      }
      hRates[h] = sp / Math.max(1, lifSteps);
    }

    const lBase = b * numClasses;
    for (let c = 0; c < numClasses; c++) {
      const rOff = c * concatDim;
      let sum = bOut[c];
      for (let i = 0; i < featDim; i++) {
        sum += wOut[rOff + i] * batchFeats[fBase + i];
      }
      for (let h = 0; h < hiddenDim; h++) {
        sum += wOut[rOff + featDim + h] * hRates[h];
      }
      outLogits[lBase + c] = sum;
    }
  }
  return outLogits;
}

/** CPU 기준 망막 T=4 LIF 스파이크 인코더 (WebGPU WGSL 망막 커널과의 1:1 패리티 대조용) */
export function evaluateRetinaLifCpu(
  pixels: Uint8Array,
  width: number,
  height: number,
  timeSteps = 4,
  bgLum = 252,
  leak = 0.75,
  threshold = 0.35
): Uint32Array {
  const out = new Uint32Array(width * height);
  const readPx = (x: number, y: number) => pixels[y * width + x];

  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const idx = y * width + x;
      const diff = bgLum - readPx(x, y);
      if (diff < 18.0) {
        out[idx] = 0;
        continue;
      }
      const xl = x > 0 ? x - 1 : 0;
      const xr = Math.min(width - 1, x + 1);
      const yu = y > 0 ? y - 1 : 0;
      const yd = Math.min(height - 1, y + 1);
      const gx = Math.abs(readPx(xr, y) - readPx(xl, y));
      const gy = Math.abs(readPx(x, yd) - readPx(x, yu));
      const grad = Math.min(1, Math.max(0, (gx + gy) / 255.0));
      const ink = Math.min(1, Math.max(0, diff / Math.max(32.0, bgLum - 15.0)));
      const drive = 0.65 * ink + 0.35 * grad;

      let v = 0;
      let sp = 0;
      for (let t = 0; t < timeSteps; t++) {
        v = v * leak + drive;
        if (v >= threshold) {
          sp++;
          v -= threshold;
        }
      }
      out[idx] = sp;
    }
  }
  return out;
}

function buildBrowserWebGpuEvalExpression(payloadJson: string): string {
  return `(async () => {
    const payload = ${payloadJson};
    if (!navigator.gpu) {
      return { ok: false, webgpuAvailable: false, error: "navigator.gpu가 비활성화되어 있습니다." };
    }
    const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" })
      || await navigator.gpu.requestAdapter();
    if (!adapter) {
      return { ok: false, webgpuAvailable: false, error: "WebGPU 어댑터를 획득하지 못했습니다." };
    }
    const info = adapter.info || (adapter.requestAdapterInfo ? await adapter.requestAdapterInfo() : {});
    const device = await adapter.requestDevice();

    const b64ToBytes = (b64) => {
      const bin = atob(b64);
      const u8 = new Uint8Array(bin.length);
      for (let i = 0; i < bin.length; i++) u8[i] = bin.charCodeAt(i);
      return u8;
    };
    const b64ToF32 = (b64) => {
      const u8 = b64ToBytes(b64);
      return new Float32Array(u8.buffer, u8.byteOffset, u8.byteLength / 4);
    };

    // --- 1) Retina LIF WGSL Compute Pipeline 실행 ---
    const retPixelsU8 = b64ToBytes(payload.retinaPixelsB64);
    const retPixelsU32 = new Uint32Array(retPixelsU8.length);
    for (let i = 0; i < retPixelsU8.length; i++) retPixelsU32[i] = retPixelsU8[i];

    const retUniformBuf = device.createBuffer({
      size: 32,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST
    });
    const retParamAb = new ArrayBuffer(32);
    const retDv = new DataView(retParamAb);
    retDv.setUint32(0, payload.retinaWidth, true);
    retDv.setUint32(4, payload.retinaHeight, true);
    retDv.setUint32(8, 4, true);
    retDv.setFloat32(12, 252.0, true);
    retDv.setFloat32(16, 0.75, true);
    retDv.setFloat32(20, 0.35, true);
    device.queue.writeBuffer(retUniformBuf, 0, retParamAb);

    const retInBuf = device.createBuffer({
      size: retPixelsU32.byteLength,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST
    });
    device.queue.writeBuffer(retInBuf, 0, retPixelsU32);

    const retOutBuf = device.createBuffer({
      size: retPixelsU32.byteLength,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC
    });
    const retReadBuf = device.createBuffer({
      size: retPixelsU32.byteLength,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST
    });

    const retModule = device.createShaderModule({ code: payload.retinaShader });
    const retPipeline = device.createComputePipeline({
      layout: "auto",
      compute: { module: retModule, entryPoint: "main" }
    });
    const retBg = device.createBindGroup({
      layout: retPipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: retUniformBuf } },
        { binding: 1, resource: { buffer: retInBuf } },
        { binding: 2, resource: { buffer: retOutBuf } }
      ]
    });

    const tRet0 = performance.now();
    {
      const enc = device.createCommandEncoder();
      const pass = enc.beginComputePass();
      pass.setPipeline(retPipeline);
      pass.setBindGroup(0, retBg);
      pass.dispatchWorkgroups(
        Math.ceil(payload.retinaWidth / 16),
        Math.ceil(payload.retinaHeight / 16),
        1
      );
      pass.end();
      enc.copyBufferToBuffer(retOutBuf, 0, retReadBuf, 0, retPixelsU32.byteLength);
      device.queue.submit([enc.finish()]);
      await retReadBuf.mapAsync(GPUMapMode.READ);
    }
    const retDispatchMs = performance.now() - tRet0;
    const retSpikesGpu = Array.from(new Uint32Array(retReadBuf.getMappedRange()));
    retReadBuf.unmap();

    // --- 2) .snnmath 배치 스파이킹 WGSL Compute Pipeline 실행 ---
    const batchFeats = b64ToF32(payload.batchFeatsB64);
    const wHidden = b64ToF32(payload.wHiddenB64);
    const bHidden = b64ToF32(payload.bHiddenB64);
    const wOut = b64ToF32(payload.wOutB64);
    const bOut = b64ToF32(payload.bOutB64);

    const makeStorageBuf = (f32Arr) => {
      const buf = device.createBuffer({
        size: f32Arr.byteLength,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST
      });
      device.queue.writeBuffer(buf, 0, f32Arr);
      return buf;
    };

    const mathUniformBuf = device.createBuffer({
      size: 32,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST
    });
    const mAb = new ArrayBuffer(32);
    const mDv = new DataView(mAb);
    mDv.setUint32(0, payload.batchSize, true);
    mDv.setUint32(4, payload.featDim, true);
    mDv.setUint32(8, payload.hiddenDim, true);
    mDv.setUint32(12, payload.numClasses, true);
    mDv.setUint32(16, payload.lifSteps, true);
    mDv.setFloat32(20, payload.leak, true);
    mDv.setFloat32(24, payload.theta, true);
    mDv.setFloat32(28, 0.0, true);
    device.queue.writeBuffer(mathUniformBuf, 0, mAb);

    const bufFeats = makeStorageBuf(batchFeats);
    const bufWH = makeStorageBuf(wHidden);
    const bufBH = makeStorageBuf(bHidden);
    const bufWO = makeStorageBuf(wOut);
    const bufBO = makeStorageBuf(bOut);

    const outByteLen = payload.batchSize * payload.numClasses * 4;
    const bufLogitsOut = device.createBuffer({
      size: outByteLen,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC
    });
    const bufLogitsRead = device.createBuffer({
      size: outByteLen,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST
    });

    const mathModule = device.createShaderModule({ code: payload.mathShader });
    const mathPipeline = device.createComputePipeline({
      layout: "auto",
      compute: { module: mathModule, entryPoint: "main" }
    });
    const mathBg = device.createBindGroup({
      layout: mathPipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: mathUniformBuf } },
        { binding: 1, resource: { buffer: bufFeats } },
        { binding: 2, resource: { buffer: bufWH } },
        { binding: 3, resource: { buffer: bufBH } },
        { binding: 4, resource: { buffer: bufWO } },
        { binding: 5, resource: { buffer: bufBO } },
        { binding: 6, resource: { buffer: bufLogitsOut } }
      ]
    });

    // 워밍업 1회 후 정밀 GPU 디스패치 시간 측정
    {
      const warmEnc = device.createCommandEncoder();
      const warmPass = warmEnc.beginComputePass();
      warmPass.setPipeline(mathPipeline);
      warmPass.setBindGroup(0, mathBg);
      warmPass.dispatchWorkgroups(Math.ceil(payload.batchSize / 64), 1, 1);
      warmPass.end();
      device.queue.submit([warmEnc.finish()]);
      await device.queue.onSubmittedWorkDone();
    }

    const tMath0 = performance.now();
    {
      const enc = device.createCommandEncoder();
      const pass = enc.beginComputePass();
      pass.setPipeline(mathPipeline);
      pass.setBindGroup(0, mathBg);
      pass.dispatchWorkgroups(Math.ceil(payload.batchSize / 64), 1, 1);
      pass.end();
      enc.copyBufferToBuffer(bufLogitsOut, 0, bufLogitsRead, 0, outByteLen);
      device.queue.submit([enc.finish()]);
      await bufLogitsRead.mapAsync(GPUMapMode.READ);
    }
    const mathDispatchMs = performance.now() - tMath0;
    const gpuLogits = Array.from(new Float32Array(bufLogitsRead.getMappedRange()));
    bufLogitsRead.unmap();
    device.destroy();

    return {
      ok: true,
      webgpuAvailable: true,
      adapterInfo: {
        vendor: String(info.vendor || ""),
        architecture: String(info.architecture || ""),
        device: String(info.device || ""),
        description: String(info.description || ""),
        isFallbackAdapter: Boolean(adapter.isFallbackAdapter)
      },
      retDispatchMs,
      retSpikesGpu,
      mathDispatchMs,
      gpuLogits
    };
  })()`;
}

function f32ToBase64(arr: Float32Array): string {
  return Buffer.from(arr.buffer, arr.byteOffset, arr.byteLength).toString("base64");
}

/**
 * 실제 로컬 Chromium(Chrome/Edge) WebGPU(D3D12/Vulkan/Metal) 인스턴스에서
 * WGSL 스파이킹 커널 2종을 실행하고 CPU SNN 엔진과의 수치 정합성을 검증합니다.
 */
export async function runChromiumWebGpuSnnParityTest(params: {
  readonly mathWeightsPath: string;
  readonly retinaImage: { readonly width: number; readonly height: number; readonly pixels: Uint8Array };
  readonly batchFeatures: Float32Array;
  readonly batchSize: number;
}): Promise<WebGpuSnnTestReport> {
  const browserPath = BROWSER_CANDIDATES.find((p) => existsSync(p));
  if (!browserPath) {
    return {
      ok: false,
      webgpuAvailable: false,
      rocmRequired: false,
      adapterInfo: { vendor: "", architecture: "", device: "", description: "", isFallbackAdapter: false },
      retinaKernel: { width: 0, height: 0, totalSpikes: 0, activePixels: 0, cpuGpuExactMatchRate: 0, dispatchMs: 0 },
      mathLifBatchKernel: {
        batchSize: 0,
        numClasses: 0,
        gpuDispatchMs: 0,
        perSampleUs: 0,
        cpuGpuLabelMatchRate: 0,
        maxLogitAbsDiff: 0,
        meanCosineSimilarity: 0,
      },
      errorMessage: "WebGPU 검증을 실행할 로컬 Chromium(Chrome/Edge) 브라우저를 찾을 수 없습니다.",
    };
  }

  const weightsRaw = new Uint8Array(readFileSync(params.mathWeightsPath));
  const weights = parseSnmtWeights(weightsRaw);
  const cpuRetina = evaluateRetinaLifCpu(
    params.retinaImage.pixels,
    params.retinaImage.width,
    params.retinaImage.height
  );
  const cpuLogits = evaluateSnmtBatchCpu(weights, params.batchFeatures, params.batchSize);

  const userDataDir = mkdtempSync(join(tmpdir(), "synapse-webgpu-snn-"));
  let proc: ReturnType<typeof Bun.spawn> | null = null;
  // W3C WebGPU 명세상 navigator.gpu는 [SecureContext](https:// 또는 http://127.0.0.1)에서만 노출됨
  const localSecureServer = Bun.serve({
    hostname: "127.0.0.1",
    port: 0,
    fetch() {
      return new Response("<!doctype html><meta charset='utf-8'><title>Synapse WebGPU</title>", {
        headers: { "Content-Type": "text/html; charset=utf-8" },
      });
    },
  });
  const secureOriginUrl = `http://127.0.0.1:${localSecureServer.port}/`;

  try {
    proc = Bun.spawn(
      [
        browserPath,
        "--headless=new",
        "--enable-unsafe-webgpu",
        "--ignore-gpu-blocklist",
        "--enable-gpu-rasterization",
        "--no-first-run",
        "--no-default-browser-check",
        "--disable-background-networking",
        "--remote-debugging-port=0",
        `--user-data-dir=${userDataDir}`,
        secureOriginUrl,
      ],
      {
        stdout: "ignore",
        stderr: "pipe",
      }
    );

    // stderr에서 DevTools listening on ws://127.0.0.1:<port>/... 추출
    let browserWsUrl = "";
    const reader = (proc.stderr as ReadableStream<Uint8Array>).getReader();
    const decoder = new TextDecoder();
    let stderrAcc = "";
    const deadline = Date.now() + 8000;

    while (Date.now() < deadline) {
      const { value, done } = await reader.read();
      if (done) break;
      stderrAcc += decoder.decode(value, { stream: true });
      const m = stderrAcc.match(/DevTools listening on (ws:\/\/[^\r\n]+)/);
      if (m) {
        browserWsUrl = m[1].trim();
        break;
      }
    }
    reader.releaseLock();

    if (!browserWsUrl) {
      throw new Error("Chromium CDP WebSocket 엔드포인트를 획득하지 못했습니다.");
    }

    const portMatch = browserWsUrl.match(/:(\d+)\//);
    if (!portMatch) {
      throw new Error(`유효하지 않은 CDP 포트 URL입니다: ${browserWsUrl}`);
    }
    const targetsResp = await fetch(`http://127.0.0.1:${portMatch[1]}/json/list`);
    const targets = (await targetsResp.json()) as Array<{
      type: string;
      url?: string;
      webSocketDebuggerUrl?: string;
    }>;
    const pageWsUrl =
      targets.find((t) => t.type === "page" && t.url?.startsWith(secureOriginUrl) && t.webSocketDebuggerUrl)
        ?.webSocketDebuggerUrl ??
      targets.find((t) => t.type === "page" && t.webSocketDebuggerUrl)?.webSocketDebuggerUrl ??
      browserWsUrl;

    const payloadJson = JSON.stringify({
      retinaShader: WGSL_RETINA_LIF_SHADER,
      retinaWidth: params.retinaImage.width,
      retinaHeight: params.retinaImage.height,
      retinaPixelsB64: Buffer.from(
        params.retinaImage.pixels.buffer,
        params.retinaImage.pixels.byteOffset,
        params.retinaImage.pixels.byteLength
      ).toString("base64"),
      mathShader: WGSL_SNN_MATH_BATCH_SHADER,
      batchSize: params.batchSize,
      featDim: weights.featDim,
      hiddenDim: weights.hiddenDim,
      numClasses: weights.numClasses,
      lifSteps: weights.lifSteps,
      leak: weights.leak,
      theta: weights.theta,
      batchFeatsB64: f32ToBase64(params.batchFeatures),
      wHiddenB64: f32ToBase64(weights.wHidden),
      bHiddenB64: f32ToBase64(weights.bHidden),
      wOutB64: f32ToBase64(weights.wOut),
      bOutB64: f32ToBase64(weights.bOut),
    });

    const evalExpr = buildBrowserWebGpuEvalExpression(payloadJson);

    const evalRes = await new Promise<{
      ok: boolean;
      webgpuAvailable: boolean;
      adapterInfo?: WebGpuSnnTestReport["adapterInfo"];
      retDispatchMs?: number;
      retSpikesGpu?: number[];
      mathDispatchMs?: number;
      gpuLogits?: number[];
      error?: string;
    }>((resolvePromise, rejectPromise) => {
      const ws = new WebSocket(pageWsUrl);
      const timer = setTimeout(() => {
        ws.close();
        rejectPromise(new Error("WebGPU WGSL 커널 실행 시간이 초과되었습니다."));
      }, 15000);

      ws.addEventListener("open", () => {
        ws.send(
          JSON.stringify({
            id: 1,
            method: "Runtime.evaluate",
            params: {
              expression: evalExpr,
              awaitPromise: true,
              returnByValue: true,
            },
          })
        );
      });

      ws.addEventListener("message", (ev) => {
        try {
          const msg = JSON.parse(String(ev.data)) as {
            id?: number;
            result?: { result?: { value?: unknown }; exceptionDetails?: { text?: string } };
          };
          if (msg.id === 1) {
            clearTimeout(timer);
            ws.close();
            if (msg.result?.exceptionDetails) {
              rejectPromise(new Error(msg.result.exceptionDetails.text ?? "CDP 평가 예외"));
              return;
            }
            resolvePromise((msg.result?.result?.value ?? { ok: false, webgpuAvailable: false }) as any);
          }
        } catch (e) {
          clearTimeout(timer);
          ws.close();
          rejectPromise(e instanceof Error ? e : new Error(String(e)));
        }
      });

      ws.addEventListener("error", () => {
        clearTimeout(timer);
        rejectPromise(new Error("CDP WebSocket 연결 오류가 발생했습니다."));
      });
    });

    if (!evalRes.ok || !evalRes.retSpikesGpu || !evalRes.gpuLogits || !evalRes.adapterInfo) {
      return {
        ok: false,
        webgpuAvailable: evalRes.webgpuAvailable,
        rocmRequired: false,
        adapterInfo: evalRes.adapterInfo ?? {
          vendor: "",
          architecture: "",
          device: "",
          description: "",
          isFallbackAdapter: false,
        },
        retinaKernel: { width: 0, height: 0, totalSpikes: 0, activePixels: 0, cpuGpuExactMatchRate: 0, dispatchMs: 0 },
        mathLifBatchKernel: {
          batchSize: 0,
          numClasses: 0,
          gpuDispatchMs: 0,
          perSampleUs: 0,
          cpuGpuLabelMatchRate: 0,
          maxLogitAbsDiff: 0,
          meanCosineSimilarity: 0,
        },
        errorMessage: evalRes.error ?? "WebGPU 커널 실행 실패",
      };
    }

    // 1) Retina LIF 패리티 집계
    let retMatches = 0;
    let totalSpikes = 0;
    let activePixels = 0;
    for (let i = 0; i < cpuRetina.length; i++) {
      const g = evalRes.retSpikesGpu[i] ?? 0;
      if (g === cpuRetina[i]) retMatches++;
      totalSpikes += g;
      if (g > 0) activePixels++;
    }

    // 2) .snnmath 배치 LIF 패리티 집계
    let labelMatches = 0;
    let maxAbsDiff = 0;
    let cosSum = 0;
    const K = weights.numClasses;

    for (let b = 0; b < params.batchSize; b++) {
      let bestCpu = 0;
      let bestGpu = 0;
      let maxC = -Infinity;
      let maxG = -Infinity;
      let dot = 0;
      let nc = 0;
      let ng = 0;

      for (let c = 0; c < K; c++) {
        const cv = cpuLogits[b * K + c];
        const gv = evalRes.gpuLogits[b * K + c];
        const d = Math.abs(cv - gv);
        if (d > maxAbsDiff) maxAbsDiff = d;
        if (cv > maxC) {
          maxC = cv;
          bestCpu = c;
        }
        if (gv > maxG) {
          maxG = gv;
          bestGpu = c;
        }
        dot += cv * gv;
        nc += cv * cv;
        ng += gv * gv;
      }
      if (bestCpu === bestGpu) labelMatches++;
      cosSum += nc > 0 && ng > 0 ? dot / Math.sqrt(nc * ng) : 1.0;
    }

    const gpuMs = evalRes.mathDispatchMs ?? 0;
    return {
      ok: true,
      webgpuAvailable: true,
      rocmRequired: false,
      adapterInfo: evalRes.adapterInfo,
      retinaKernel: {
        width: params.retinaImage.width,
        height: params.retinaImage.height,
        totalSpikes,
        activePixels,
        cpuGpuExactMatchRate: Number((retMatches / Math.max(1, cpuRetina.length)).toFixed(6)),
        dispatchMs: Number((evalRes.retDispatchMs ?? 0).toFixed(3)),
      },
      mathLifBatchKernel: {
        batchSize: params.batchSize,
        numClasses: K,
        gpuDispatchMs: Number(gpuMs.toFixed(3)),
        perSampleUs: Number(((gpuMs * 1000) / Math.max(1, params.batchSize)).toFixed(2)),
        cpuGpuLabelMatchRate: Number((labelMatches / Math.max(1, params.batchSize)).toFixed(6)),
        maxLogitAbsDiff: Number(maxAbsDiff.toFixed(6)),
        meanCosineSimilarity: Number((cosSum / Math.max(1, params.batchSize)).toFixed(6)),
      },
    };
  } catch (err) {
    return {
      ok: false,
      webgpuAvailable: false,
      rocmRequired: false,
      adapterInfo: { vendor: "", architecture: "", device: "", description: "", isFallbackAdapter: false },
      retinaKernel: { width: 0, height: 0, totalSpikes: 0, activePixels: 0, cpuGpuExactMatchRate: 0, dispatchMs: 0 },
      mathLifBatchKernel: {
        batchSize: 0,
        numClasses: 0,
        gpuDispatchMs: 0,
        perSampleUs: 0,
        cpuGpuLabelMatchRate: 0,
        maxLogitAbsDiff: 0,
        meanCosineSimilarity: 0,
      },
      errorMessage: `WebGPU 테스트 실행 중 오류가 발생했습니다: ${
        err instanceof Error ? err.message : String(err)
      }`,
    };
  } finally {
    try {
      localSecureServer.stop(true);
    } catch {
      // 임시 로컬 서버 종료 예외 무시
    }
    if (proc) {
      try {
        proc.kill();
        await proc.exited;
      } catch {
        // 프로세스 정리 예외 무시
      }
    }
    try {
      rmSync(userDataDir, { recursive: true, force: true });
    } catch {
      // 임시 프로필 삭제 예외 무시
    }
  }
}
