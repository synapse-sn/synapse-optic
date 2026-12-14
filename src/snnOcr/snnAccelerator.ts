/**
 * 분리형 Zero-ONNX 하드웨어 가속기 매니저 (`synapse_snn_accel` 동적 브리지 + CPU/WebGPU 안전 폴백)
 *
 * 핵심 원칙:
 * 1) 100% Zero-ONNX (`onnxLoaded: false` 고정, `onnxruntime-node` 의존성 0개)
 * 2) NVIDIA GPU -> CUDA 자동 인식, AMD Radeon -> ROCm/HIP 자동 인식, 미설치/RPi 3B+ -> CPU SIMD 자동 폴백
 * 3) 가속기 DLL/SO가 존재하지 않는 단독 배포 환경에서도 예외 없이 `SnnOcrNativeBridge` 코어로 무결점 자동 폴백
 */
import { CString, FFIType, dlopen, ptr, type Pointer } from "bun:ffi";
import { existsSync } from "node:fs";
import { SNN_ACCEL_CONFIG } from "./config";
import {
  SnnOcrNativeBridge,
  type NativePageOutput,
  type RawGrayscaleImage,
} from "./nativeBridge";

export type AccelBackendPreference = "auto" | "cuda" | "rocm" | "wgpu" | "cpu";
export type AccelSelectedBackend = "cuda" | "rocm" | "wgpu" | "cpu_simd";

export interface SnnAcceleratorProbeInfo {
  readonly ok: boolean;
  readonly onnxLoaded: false;
  readonly acceleratorLibLoaded: boolean;
  readonly acceleratorLibPath: string | null;
  readonly selectedBackend: AccelSelectedBackend;
  readonly deviceName: string;
  readonly vendor: string;
  readonly simdIsa: string;
  readonly cudaAvailable: boolean;
  readonly cudaDeviceName: string;
  readonly cudaRtcReady: boolean;
  readonly rocmAvailable: boolean;
  readonly rocmDeviceName: string;
  readonly rocmRtcReady: boolean;
  readonly webgpuAvailable: boolean;
  readonly vramTotalMb: number;
  readonly runtimeLibPath: string;
  readonly fallbackReason: string | null;
}

export interface SnnBatchLineResult {
  readonly text: string;
  readonly confidenceMargin: number;
  readonly minMargin: number;
  readonly firingRate: number;
  readonly seqLen: number;
}

export interface SnnMegaBatchOutput {
  readonly ok: boolean;
  readonly onnxLoaded: false;
  readonly backend: AccelSelectedBackend;
  readonly deviceName: string;
  readonly gpuDispatched: boolean;
  readonly count: number;
  readonly results: readonly SnnBatchLineResult[];
  readonly durationMs: number;
}

export interface SnnAcceleratedPageOutput extends NativePageOutput {
  readonly onnxLoaded: false;
  readonly backend: AccelSelectedBackend;
  readonly deviceName: string;
  readonly gpuDispatched: boolean;
  readonly batchedLineCount: number;
}

export interface SnnAcceleratorOptions {
  readonly accelLibraryPath?: string;
  readonly coreLibraryPath?: string;
  readonly preferredBackend?: AccelBackendPreference;
  readonly fallbackBridge?: SnnOcrNativeBridge;
}

interface RawAccelProbePayload {
  readonly ok: boolean;
  readonly selectedBackend?: string;
  readonly deviceName?: string;
  readonly vendor?: string;
  readonly simdIsa?: string;
  readonly cudaAvailable?: boolean;
  readonly cudaDeviceName?: string;
  readonly cudaRtcReady?: boolean;
  readonly rocmAvailable?: boolean;
  readonly rocmDeviceName?: string;
  readonly rocmRtcReady?: boolean;
  readonly vramTotalMb?: number;
  readonly runtimeLibPath?: string;
  readonly fallbackReason?: string | null;
  readonly error?: string;
}

interface RawAccelBatchPayload {
  readonly ok: boolean;
  readonly backend?: string;
  readonly deviceName?: string;
  readonly gpuDispatched?: boolean;
  readonly count?: number;
  readonly results?: readonly SnnBatchLineResult[];
  readonly durationMs?: number;
  readonly error?: string;
}

interface RawAccelPagePayload extends NativePageOutput {
  readonly backend?: string;
  readonly deviceName?: string;
  readonly gpuDispatched?: boolean;
  readonly batchedLineCount?: number;
}

function toCStringBytes(str: string): Uint8Array {
  return new TextEncoder().encode(`${str}\0`);
}

function normalizeSelectedBackend(raw?: string): AccelSelectedBackend {
  if (raw === "cuda") return "cuda";
  if (raw === "rocm" || raw === "hip") return "rocm";
  if (raw === "wgpu") return "wgpu";
  return "cpu_simd";
}

function hasRuntimeWebGpu(): boolean {
  const nav = (globalThis as unknown as { navigator?: { gpu?: unknown } }).navigator;
  return Boolean(nav && nav.gpu);
}

function detectHostFallbackSimd(): string {
  if (process.arch === "x64") return "x86_64-avx2";
  if (process.arch === "arm64") return "aarch64-neon";
  return process.arch;
}

export class SnnAcceleratorManager {
  private readonly preferredBackend: AccelBackendPreference;
  private readonly coreLibraryPath?: string;
  private fallbackBridge: SnnOcrNativeBridge | null;
  private accelLibPath: string | null = null;
  private lib: ReturnType<typeof SnnAcceleratorManager.openLibrary> | null = null;
  private libLoadError: string | null = null;

  private static openLibrary(libPath: string) {
    return dlopen(libPath, {
      snn_accel_probe: {
        args: [FFIType.ptr],
        returns: FFIType.ptr,
      },
      snn_accel_recognize_lines_batch: {
        args: [
          FFIType.ptr,
          FFIType.ptr,
          FFIType.u32,
          FFIType.u32,
          FFIType.ptr,
          FFIType.u32,
          FFIType.ptr,
          FFIType.ptr,
          FFIType.ptr,
        ],
        returns: FFIType.ptr,
      },
      snn_accel_recognize_page: {
        args: [
          FFIType.ptr,
          FFIType.ptr,
          FFIType.u32,
          FFIType.ptr,
          FFIType.u32,
          FFIType.u32,
        ],
        returns: FFIType.ptr,
      },
      snn_accel_free_string: {
        args: [FFIType.ptr],
        returns: FFIType.void,
      },
    });
  }

  constructor(options: SnnAcceleratorOptions = {}) {
    this.preferredBackend = options.preferredBackend ?? SNN_ACCEL_CONFIG.DEFAULT_PREFERRED_BACKEND;
    this.coreLibraryPath = options.coreLibraryPath;
    this.fallbackBridge = options.fallbackBridge ?? null;

    try {
      const candidates = options.accelLibraryPath
        ? [options.accelLibraryPath]
        : SNN_ACCEL_CONFIG.ACCEL_LIB_CANDIDATES;
      const found = candidates.find((p) => existsSync(p)) ?? null;
      if (found) {
        this.lib = SnnAcceleratorManager.openLibrary(found);
        this.accelLibPath = found;
      } else {
        this.libLoadError =
          "분리형 가속기 라이브러리(synapse_snn_accel)가 감지되지 않아 기본 SNN 코어 경로로 동작합니다.";
      }
    } catch (err) {
      const detail = err instanceof Error ? err.message : String(err);
      this.lib = null;
      this.accelLibPath = null;
      this.libLoadError = `가속기 라이브러리 로드 중 예외가 발생하여 기본 SNN 코어로 전환했습니다: ${detail}`;
    }
  }

  public isNativeAcceleratorLoaded(): boolean {
    return this.lib !== null;
  }

  private ensureFallbackBridge(): SnnOcrNativeBridge {
    if (!this.fallbackBridge) {
      this.fallbackBridge = new SnnOcrNativeBridge(this.coreLibraryPath);
    }
    return this.fallbackBridge;
  }

  private consumeJsonPtr<T extends { readonly ok: boolean; readonly error?: string }>(
    rawPtr: Pointer | null
  ): T {
    if (!this.lib) {
      throw new Error("[SnnAcceleratorManager] 가속기 라이브러리가 초기화되지 않았습니다.");
    }
    if (!rawPtr) {
      throw new Error("[SnnAcceleratorManager] 네이티브 가속기가 null 응답 포인터를 반환했습니다.");
    }
    try {
      const jsonText = new CString(rawPtr).toString();
      const parsed = JSON.parse(jsonText) as T;
      if (!parsed.ok) {
        throw new Error(
          `[SnnAcceleratorManager] 네이티브 가속기 오류: ${parsed.error ?? "알 수 없는 내부 오류"}`
        );
      }
      return parsed;
    } finally {
      this.lib.symbols.snn_accel_free_string(rawPtr);
    }
  }

  /**
   * 현재 시스템의 GPU(NVIDIA CUDA / AMD ROCm HIP / WebGPU) 및 CPU SIMD 가용 상태를 진단합니다. (Zero-ONNX)
   */
  public probe(preferred?: AccelBackendPreference): SnnAcceleratorProbeInfo {
    const pref = preferred ?? this.preferredBackend;
    const wgpuAvail = hasRuntimeWebGpu();

    if (pref === "wgpu" && wgpuAvail) {
      return {
        ok: true,
        onnxLoaded: false,
        acceleratorLibLoaded: Boolean(this.lib),
        acceleratorLibPath: this.accelLibPath,
        selectedBackend: "wgpu",
        deviceName: "WebGPU WGSL Compute Adapter",
        vendor: "WebGPU",
        simdIsa: detectHostFallbackSimd(),
        cudaAvailable: false,
        cudaDeviceName: "",
        cudaRtcReady: false,
        rocmAvailable: false,
        rocmDeviceName: "",
        rocmRtcReady: false,
        webgpuAvailable: true,
        vramTotalMb: 0,
        runtimeLibPath: "navigator.gpu",
        fallbackReason: null,
      };
    }

    if (this.lib) {
      try {
        const nativePref = pref === "wgpu" ? "auto" : pref;
        const prefBytes = toCStringBytes(nativePref);
        const rawPtr = this.lib.symbols.snn_accel_probe(ptr(prefBytes)) as Pointer | null;
        const raw = this.consumeJsonPtr<RawAccelProbePayload>(rawPtr);
        const wgpuFallbackNote =
          pref === "wgpu"
            ? "현재 런타임에 navigator.gpu가 비활성화되어 네이티브 GPU/SIMD 백엔드로 전환했습니다."
            : null;
        return {
          ok: true,
          onnxLoaded: false,
          acceleratorLibLoaded: true,
          acceleratorLibPath: this.accelLibPath,
          selectedBackend: normalizeSelectedBackend(raw.selectedBackend),
          deviceName: raw.deviceName ?? "CPU SIMD",
          vendor: raw.vendor ?? "CPU",
          simdIsa: raw.simdIsa ?? detectHostFallbackSimd(),
          cudaAvailable: Boolean(raw.cudaAvailable),
          cudaDeviceName: raw.cudaDeviceName ?? "",
          cudaRtcReady: Boolean(raw.cudaRtcReady),
          rocmAvailable: Boolean(raw.rocmAvailable),
          rocmDeviceName: raw.rocmDeviceName ?? "",
          rocmRtcReady: Boolean(raw.rocmRtcReady),
          webgpuAvailable: wgpuAvail,
          vramTotalMb: raw.vramTotalMb ?? 0,
          runtimeLibPath: raw.runtimeLibPath ?? "",
          fallbackReason: raw.fallbackReason ?? wgpuFallbackNote,
        };
      } catch (err) {
        const msg = err instanceof Error ? err.message : String(err);
        return {
          ok: true,
          onnxLoaded: false,
          acceleratorLibLoaded: false,
          acceleratorLibPath: this.accelLibPath,
          selectedBackend: "cpu_simd",
          deviceName: `CPU SIMD (${detectHostFallbackSimd()})`,
          vendor: "CPU",
          simdIsa: detectHostFallbackSimd(),
          cudaAvailable: false,
          cudaDeviceName: "",
          cudaRtcReady: false,
          rocmAvailable: false,
          rocmDeviceName: "",
          rocmRtcReady: false,
          webgpuAvailable: wgpuAvail,
          vramTotalMb: 0,
          runtimeLibPath: "",
          fallbackReason: `가속기 프로브 예외로 CPU 폴백됨: ${msg}`,
        };
      }
    }

    return {
      ok: true,
      onnxLoaded: false,
      acceleratorLibLoaded: false,
      acceleratorLibPath: null,
      selectedBackend: "cpu_simd",
      deviceName: `CPU SIMD (${detectHostFallbackSimd()})`,
      vendor: "CPU",
      simdIsa: detectHostFallbackSimd(),
      cudaAvailable: false,
      cudaDeviceName: "",
      cudaRtcReady: false,
      rocmAvailable: false,
      rocmDeviceName: "",
      rocmRtcReady: false,
      webgpuAvailable: wgpuAvail,
      vramTotalMb: 0,
      runtimeLibPath: "",
      fallbackReason: this.libLoadError,
    };
  }

  /**
   * 여러 페이지/문서에서 추출한 N개의 라인 이미지를 단일 패킹 버퍼로 묶어 Zero-ONNX 메가배치 추론합니다.
   */
  public recognizeLinesBatch(
    weightsPath: string,
    crops: readonly RawGrayscaleImage[],
    options?: {
      readonly preferredBackend?: AccelBackendPreference;
      readonly earlyExit?: boolean;
      readonly maxChunkSize?: number;
    }
  ): SnnMegaBatchOutput {
    const t0 = performance.now();
    if (crops.length === 0) {
      return {
        ok: true,
        onnxLoaded: false,
        backend: "cpu_simd",
        deviceName: `CPU SIMD (${detectHostFallbackSimd()})`,
        gpuDispatched: false,
        count: 0,
        results: [],
        durationMs: 0,
      };
    }

    const pref = options?.preferredBackend ?? this.preferredBackend;
    const earlyExitFlag = options?.earlyExit === false ? 0 : 1;
    const chunkSize = Math.max(1, options?.maxChunkSize ?? SNN_ACCEL_CONFIG.DEFAULT_MEGA_BATCH_CHUNK_SIZE);

    if (this.lib) {
      try {
        const wBytes = toCStringBytes(weightsPath);
        const pBytes = toCStringBytes(pref === "wgpu" ? "auto" : pref);
        const mergedResults: SnnBatchLineResult[] = [];
        let activeBackend: AccelSelectedBackend = "cpu_simd";
        let activeDevice = "CPU SIMD";
        let anyGpuDispatched = false;

        for (let start = 0; start < crops.length; start += chunkSize) {
          const slice = crops.slice(start, start + chunkSize);
          const n = slice.length;
          const widths = new Uint32Array(n);
          const heights = new Uint32Array(n);
          const offsets = new Uint32Array(n);

          let totalBytes = 0;
          for (let i = 0; i < n; i++) {
            const c = slice[i];
            const byteLen = c.width * c.height;
            if (c.pixels.byteLength < byteLen) {
              throw new Error(
                `[SnnAcceleratorManager] 크롭 #${start + i}의 픽셀 버퍼 길이가 부족합니다 (${c.pixels.byteLength} < ${byteLen}).`
              );
            }
            widths[i] = c.width;
            heights[i] = c.height;
            offsets[i] = totalBytes;
            totalBytes += byteLen;
          }

          const packed = new Uint8Array(Math.max(1, totalBytes));
          for (let i = 0; i < n; i++) {
            const c = slice[i];
            const byteLen = c.width * c.height;
            if (byteLen > 0) {
              packed.set(c.pixels.subarray(0, byteLen), offsets[i]);
            }
          }

          const rawPtr = this.lib.symbols.snn_accel_recognize_lines_batch(
            ptr(wBytes),
            ptr(pBytes),
            earlyExitFlag,
            n,
            ptr(packed),
            totalBytes,
            ptr(widths),
            ptr(heights),
            ptr(offsets)
          ) as Pointer | null;
          const parsed = this.consumeJsonPtr<RawAccelBatchPayload>(rawPtr);
          activeBackend = normalizeSelectedBackend(parsed.backend);
          activeDevice = parsed.deviceName ?? activeDevice;
          anyGpuDispatched = anyGpuDispatched || Boolean(parsed.gpuDispatched);
          if (parsed.results) {
            mergedResults.push(...parsed.results);
          }
        }

        return {
          ok: true,
          onnxLoaded: false,
          backend: activeBackend,
          deviceName: activeDevice,
          gpuDispatched: anyGpuDispatched,
          count: mergedResults.length,
          results: mergedResults,
          durationMs: Number((performance.now() - t0).toFixed(3)),
        };
      } catch (err) {
        // 네이티브 가속기 호출 실패 시 기본 SNN 브리지로 안전 폴백하되 입력 경로 오류는 즉시 전달
        if (!existsSync(weightsPath)) {
          const msg = err instanceof Error ? err.message : String(err);
          throw new Error(`[SnnAcceleratorManager] 가중치 파일 경로 확인 실패: ${msg}`);
        }
      }
    }

    const fallback = this.ensureFallbackBridge();
    const results: SnnBatchLineResult[] = crops.map((crop) => {
      if (crop.width < 2 || crop.height < 4) {
        return {
          text: "",
          confidenceMargin: 0,
          minMargin: 0,
          firingRate: 0,
          seqLen: 0,
        };
      }
      const r = fallback.recognizeLine(weightsPath, crop);
      return {
        text: r.text,
        confidenceMargin: r.confidenceMargin,
        minMargin: r.minMargin,
        firingRate: r.firingRate,
        seqLen: r.seqLen,
      };
    });

    return {
      ok: true,
      onnxLoaded: false,
      backend: "cpu_simd",
      deviceName: `CPU Fallback (${detectHostFallbackSimd()})`,
      gpuDispatched: false,
      count: results.length,
      results,
      durationMs: Number((performance.now() - t0).toFixed(3)),
    };
  }

  /**
   * 단일 문서 페이지 내 모든 표 셀(점선 소거 + 다줄 분리)과 본문 라인을 단일 메가배치로 가속 추론합니다.
   */
  public recognizePage(
    weightsPath: string,
    image: RawGrayscaleImage,
    options?: {
      readonly preferredBackend?: AccelBackendPreference;
      readonly earlyExit?: boolean;
      readonly maxThreads?: number;
    }
  ): SnnAcceleratedPageOutput {
    if (image.pixels.byteLength < image.width * image.height) {
      throw new Error(
        `[SnnAcceleratorManager] 페이지 픽셀 버퍼 크기가 부족합니다 (${image.pixels.byteLength} < ${image.width * image.height}).`
      );
    }

    const pref = options?.preferredBackend ?? this.preferredBackend;
    const earlyExitFlag = options?.earlyExit === false ? 0 : 1;

    if (this.lib) {
      try {
        const wBytes = toCStringBytes(weightsPath);
        const pBytes = toCStringBytes(pref === "wgpu" ? "auto" : pref);
        const rawPtr = this.lib.symbols.snn_accel_recognize_page(
          ptr(wBytes),
          ptr(pBytes),
          earlyExitFlag,
          ptr(image.pixels),
          image.width,
          image.height
        ) as Pointer | null;
        const parsed = this.consumeJsonPtr<RawAccelPagePayload>(rawPtr);
        return {
          ...parsed,
          onnxLoaded: false,
          backend: normalizeSelectedBackend(parsed.backend),
          deviceName: parsed.deviceName ?? "CPU SIMD",
          gpuDispatched: Boolean(parsed.gpuDispatched),
          batchedLineCount: parsed.batchedLineCount ?? 0,
          earlyExit: options?.earlyExit !== false,
        };
      } catch (err) {
        if (!existsSync(weightsPath)) {
          const msg = err instanceof Error ? err.message : String(err);
          throw new Error(`[SnnAcceleratorManager] 가중치 파일 경로 확인 실패: ${msg}`);
        }
      }
    }

    const fallback = this.ensureFallbackBridge();
    const res = fallback.recognizePageV2(weightsPath, image, {
      earlyExit: options?.earlyExit !== false,
      maxThreads: options?.maxThreads ?? 0,
    });
    const lineCount =
      res.blocks.filter((b) => b.tableIndex === null).length +
      res.tables.reduce((acc, t) => acc + t.cells.length, 0);

    return {
      ...res,
      onnxLoaded: false,
      backend: "cpu_simd",
      deviceName: `CPU SIMD (${detectHostFallbackSimd()})`,
      gpuDispatched: false,
      batchedLineCount: lineCount,
    };
  }
}
