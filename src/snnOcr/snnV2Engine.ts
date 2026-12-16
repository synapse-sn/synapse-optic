/**
 * Synapse Optic Pure SNN v2 엔진 (Zero-ONNX 전환용 병렬 구현 — 원본 synapseSnnOcr.ts / localSpecialistAdapter.ts 무수정 유지)
 *
 * 설계 원칙:
 * 1) 구조화 문서(HWP/HWPX/DOCX/XLSX/PPTX): kordoc을 `ocr: false` 순수 파서로만 호출 -> ONNX Runtime 로드 0회, 88MB 표 재파싱 0회
 * 2) 디지털 PDF: 1차 텍스트층 순수 파싱(`ocr: false`) -> 윤곽선/스캔 PDF로 판정될 때만 래스터 PNG 추출 후 Rust SNN으로 인식
 * 3) 이미지(PNG/JPG/WebP/TIFF): Rust 네이티브 SNN 파이프라인(dewarp -> 2단 물리 분할 -> Retina/V1/SDSA 인식) +
 *    Q12 Cortex 리스코어링 + 한국어 시험지/자모 복원 + Markdown 가중치 팩(`.weights.md`) 보정
 */
import { existsSync } from "node:fs";
import {
  SNN_OCR_CONFIG,
  LOCAL_SPECIALIST_CONFIG,
  resolveImageFilterMask,
  type ImageFilterName,
} from "./config";
import { applyForeignScriptGuard } from "./foreignScriptGuard";
import { restoreBorderlessPdfTables } from "./borderlessTableRefiner";
import { serializeTableToHtml } from "./htmlTableSerializer";
import {
  applyMarkdownWeightPack,
  type MarkdownWeightPack,
  type MdWeightApplyResult,
} from "./mdWeightPack";
import {
  decodePngToGrayscale,
  SnnOcrNativeBridge,
  type NativeTwoColumnPlan,
  type RawGrayscaleImage,
} from "./nativeBridge";
import {
  normalizeMarkdownTablesAndEscapes,
  removeSinglePageGeometricChrome,
  type PdfBlockWithBbox,
} from "./documentStructureRefiner";
import { refinePdfMarkdownWithRustVectorTables } from "./pdfVectorTableEngine";
import { restoreKoreanExamAndJamoArtifacts } from "./snnExamJamoRestorer";
import {
  SnnAcceleratorManager,
  type AccelBackendPreference,
  type SnnAcceleratorProbeInfo,
  type SnnMegaBatchOutput,
} from "./snnAccelerator";
import type { SnnOcrBlockResult, SnnOcrPageResult } from "./synapseSnnOcr";

export type DetectedInputKind =
  | "hwp_ole"
  | "ooxml_or_hwpx_zip"
  | "pdf"
  | "png"
  | "raster_image"
  | "xml_or_text";

export interface SnnV2EngineOptions {
  readonly libraryPath?: string;
  readonly weightsPath?: string;
  /** 100% 무부동소수점(SNI8 순수 정수 가중치 & 정수 추론 루프) 모드 활성화 */
  readonly zeroFp32?: boolean;
  readonly koreanDocumentMode?: boolean;
  readonly headingFormat?: "markdown" | "html";
  readonly removeHeaderFooter?: boolean;
  readonly htmlTables?: boolean;
  /** Experimental: reconstruct aligned numeric tables on text-layer PDFs. */
  readonly restoreBorderlessTables?: boolean;
  readonly plainMarkdown?: boolean;
  readonly enableDewarp?: boolean;
  readonly enableTwoColumnSplit?: boolean;
  /** RPi 3B+ / 저전력 엣지용 T=2 동적 타임스텝 조기 종료 활성화 여부 (기본: true) */
  readonly earlyExit?: boolean;
  /** 병렬 라인 추론 워커 스레드 상한 (0 = 코어/발열 기준 자동 선택) */
  readonly maxThreads?: number;
  /** RPi 3B+ RAM 보호용 입력 이미지 장변 최대 해상도 상한 (px, 기본: 0 = 무제한, 예: 1680) */
  readonly maxLongEdgePx?: number;
  /** 분리형 Zero-ONNX 하드웨어 가속기 선호 백엔드 ("auto" | "cuda" | "rocm" | "wgpu" | "cpu") */
  readonly accelBackend?: AccelBackendPreference;
  /** 분리형 가속기 네이티브 라이브러리(.dll/.so) 경로 직접 지정 */
  readonly accelLibraryPath?: string;
  /** 착탈식 전처리·레이아웃 필터 목록 (`shadow`, `unrule`, `sharpen`, `sauvola`, `no-table`) */
  readonly imageFilters?: readonly ImageFilterName[];
  readonly mdWeightPack?: MarkdownWeightPack | null;
}

export interface SnnV2AcceleratorSummary {
  readonly backend: string;
  readonly deviceName: string;
  readonly gpuDispatched: boolean;
  readonly batchedLineCount: number;
}

export interface SnnV2PageResult extends SnnOcrPageResult {
  readonly inputKind: DetectedInputKind;
  readonly onnxLoaded: false;
  readonly pipelinePath:
    | "kordoc_text_only"
    | "pdf_text_only"
    | "pdf_raster_to_snn"
    | "pure_snn_v2_image";
  readonly accelerator?: SnnV2AcceleratorSummary;
  readonly mdApplied?: MdWeightApplyResult;
}

interface KordocParseResult {
  readonly success: boolean;
  readonly markdown?: string;
  readonly error?: string;
  readonly blocks?: readonly PdfBlockWithBbox[];
  readonly pageImages?: ReadonlyArray<{ readonly data: Uint8Array }>;
}

interface KordocModule {
  readonly parse: (
    input: ArrayBuffer | Buffer,
    options?: Record<string, unknown>
  ) => Promise<KordocParseResult>;
}

/**
 * 파일 시그니처(매직 바이트)로 구조화 문서 / PDF / 이미지를 판별합니다.
 */
export function detectInputKind(bytes: Uint8Array): DetectedInputKind {
  if (bytes.length >= 8) {
    // PNG: 89 50 4E 47 0D 0A 1A 0A
    if (bytes[0] === 0x89 && bytes[1] === 0x50 && bytes[2] === 0x4e && bytes[3] === 0x47) {
      return "png";
    }
    // OLE2 Compound File (HWP 5.x, XLS, DOC, PPT): D0 CF 11 E0 A1 B1 1A E1
    if (bytes[0] === 0xd0 && bytes[1] === 0xcf && bytes[2] === 0x11 && bytes[3] === 0xe0) {
      return "hwp_ole";
    }
    // PDF: %PDF-
    if (bytes[0] === 0x25 && bytes[1] === 0x50 && bytes[2] === 0x44 && bytes[3] === 0x46) {
      return "pdf";
    }
    // ZIP container (HWPX, DOCX, XLSX, PPTX): PK\x03\x04
    if (bytes[0] === 0x50 && bytes[1] === 0x4b && bytes[2] === 0x03 && bytes[3] === 0x04) {
      return "ooxml_or_hwpx_zip";
    }
    // JPEG / WebP / GIF / BMP / TIFF
    if (
      (bytes[0] === 0xff && bytes[1] === 0xd8) ||
      (bytes[0] === 0x52 && bytes[1] === 0x49 && bytes[2] === 0x46 && bytes[3] === 0x46) ||
      (bytes[0] === 0x47 && bytes[1] === 0x49 && bytes[2] === 0x46) ||
      (bytes[0] === 0x42 && bytes[1] === 0x4d) ||
      (bytes[0] === 0x49 && bytes[1] === 0x49 && bytes[2] === 0x2a) ||
      (bytes[0] === 0x4d && bytes[1] === 0x4d && bytes[2] === 0x00)
    ) {
      return "raster_image";
    }
  }
  return "xml_or_text";
}

function cropGrayscale(
  img: RawGrayscaleImage,
  x: number,
  y: number,
  w: number,
  h: number
): RawGrayscaleImage | null {
  const x0 = Math.max(0, Math.min(img.width, Math.floor(x)));
  const y0 = Math.max(0, Math.min(img.height, Math.floor(y)));
  const x1 = Math.max(x0, Math.min(img.width, Math.ceil(x + w)));
  const y1 = Math.max(y0, Math.min(img.height, Math.ceil(y + h)));
  const cw = x1 - x0;
  const ch = y1 - y0;
  if (cw < 8 || ch < 8) return null;

  const pixels = new Uint8Array(cw * ch);
  for (let row = 0; row < ch; row++) {
    const srcOff = (y0 + row) * img.width + x0;
    pixels.set(img.pixels.subarray(srcOff, srcOff + cw), row * cw);
  }
  return { width: cw, height: ch, pixels };
}

export class SynapseSnnV2Engine {
  private bridge: SnnOcrNativeBridge | null = null;
  private accelerator: SnnAcceleratorManager | null = null;
  private weightsPath: string | null = null;
  private mathWeightsPath: string | null | undefined = undefined;
  private kordocPromise: Promise<KordocModule | null> | null = null;

  private readonly koreanMode: boolean;
  private readonly headingFormat: "markdown" | "html";
  private readonly removeHeaderFooter: boolean;
  private readonly htmlTables: boolean;
  private readonly plainMarkdown: boolean;
  private readonly enableDewarp: boolean;
  private readonly enableTwoColumnSplit: boolean;
  private readonly earlyExit: boolean;
  private readonly maxThreads: number;
  private readonly maxLongEdgePx: number;
  private readonly accelBackend: AccelBackendPreference;
  private readonly imageFilterMask: number;
  private readonly disableTables: boolean;
  private readonly mdPack: MarkdownWeightPack | null;

  constructor(private readonly options: SnnV2EngineOptions = {}) {
    this.koreanMode = options.koreanDocumentMode ?? true;
    this.headingFormat = options.headingFormat ?? "markdown";
    this.removeHeaderFooter =
      options.removeHeaderFooter ??
      Boolean(options.mdWeightPack?.layoutProfile.remove_header_footer);
    this.htmlTables = options.htmlTables ?? true;
    this.plainMarkdown = options.plainMarkdown ?? true;
    this.enableDewarp = options.enableDewarp ?? true;
    this.enableTwoColumnSplit = options.enableTwoColumnSplit ?? true;
    this.maxThreads = options.maxThreads ?? 0;
    this.maxLongEdgePx = options.maxLongEdgePx ?? 0;
    this.accelBackend = options.accelBackend ?? "auto";
    this.imageFilterMask = resolveImageFilterMask(options.imageFilters);
    this.disableTables = Boolean(options.imageFilters?.includes("no-table"));
    // RPi 3B+/단독 저전력 CPU 모드에서는 T=2 조기 종료를 기본 활성화하고, 메가배치 가속 모드에서는 재시도 오버헤드가 없는 원패스 T=4를 기본 사용
    this.earlyExit =
      options.earlyExit ?? (this.accelBackend === "cpu" || this.maxLongEdgePx > 0);
    this.mdPack = options.mdWeightPack ?? null;
  }

  /**
   * Rust 네이티브 브리지 & .snnbin 가중치를 실제 이미지 OCR이 필요할 때만 지연 로드합니다.
   * (HWP/DOCX 순수 텍스트 파싱 시 Rust DLL과 20MB 가중치조차 올리지 않아 메모리 최소화)
   */
  private ensureNativeSnn(): {
    bridge: SnnOcrNativeBridge;
    accel: SnnAcceleratorManager;
    weightsPath: string;
  } {
    if (!this.bridge) {
      this.bridge = new SnnOcrNativeBridge(this.options.libraryPath);
    }
    if (!this.weightsPath) {
      const custom = this.options.weightsPath;
      if (custom) {
        if (!existsSync(custom)) {
          throw new Error(`[SynapseSnnV2Engine] SNN 가중치 파일을 찾을 수 없습니다: ${custom}`);
        }
        this.weightsPath = custom;
      } else if (this.options.zeroFp32) {
        const foundInt = SNN_OCR_CONFIG.ZERO_FP32_WEIGHTS_CANDIDATES.find((p) => existsSync(p));
        if (!foundInt) {
          throw new Error(
            "[SynapseSnnV2Engine] SNI8 순수 정수 가중치(synapse_ko_snn_v4_moe_int8.snnbin / v3_int8.snnbin)를 찾을 수 없습니다."
          );
        }
        this.weightsPath = foundInt;
      } else {
        const found = SNN_OCR_CONFIG.WEIGHTS_CANDIDATES.find((p) => existsSync(p));
        if (!found) {
          throw new Error(
            "[SynapseSnnV2Engine] synapse_ko_snn_v1.snnbin 가중치를 찾을 수 없습니다."
          );
        }
        this.weightsPath = found;
      }
    }
    if (!this.accelerator) {
      this.accelerator = new SnnAcceleratorManager({
        accelLibraryPath: this.options.accelLibraryPath,
        coreLibraryPath: this.options.libraryPath,
        preferredBackend: this.accelBackend,
        fallbackBridge: this.bridge,
      });
    }
    return { bridge: this.bridge, accel: this.accelerator, weightsPath: this.weightsPath };
  }

  /** 순수 Rust 2D 수식·기호 인식기(`synapse_math_symbol_v1.snnmath`, 0.38 MiB) 경로 지연 탐색 */
  private resolveMathWeightsPath(): string | null {
    if (this.mathWeightsPath !== undefined) return this.mathWeightsPath;
    const candidates = (SNN_OCR_CONFIG as { MATH_WEIGHTS_CANDIDATES?: readonly string[] })
      .MATH_WEIGHTS_CANDIDATES ?? [
      "D:\\synapse\\optic\\native-ocr\\weights\\synapse_math_symbol_v1.snnmath",
      "native-ocr/weights/synapse_math_symbol_v1.snnmath",
      "weights/synapse_math_symbol_v1.snnmath",
    ];
    this.mathWeightsPath = candidates.find((p) => existsSync(p)) ?? null;
    return this.mathWeightsPath;
  }

  /** 저신뢰 단일 기호/수식 블록을 순수 Rust 2D 수식 SNN(`snn_math_symbol`)으로 인라인 보강 */
  private tryRefineMathSymbolBlock(
    bridge: SnnOcrNativeBridge,
    img: RawGrayscaleImage,
    bbox: { readonly x: number; readonly y: number; readonly width: number; readonly height: number },
    text: string,
    confidenceMargin: number
  ): string {
    const mathPath = this.resolveMathWeightsPath();
    if (!mathPath) return text;
    const isShortSymbolBox =
      text.length <= 3 &&
      confidenceMargin < 2.2 &&
      bbox.height >= 12 &&
      bbox.width >= 10 &&
      bbox.width <= bbox.height * 2.2;
    if (!isShortSymbolBox) return text;

    const sub = cropGrayscaleRegion(img, bbox.x, bbox.y, bbox.width, bbox.height);
    if (!sub) return text;
    try {
      const pred = bridge.classifyMathSymbol(mathPath, sub);
      if (pred.probability >= 0.72 && pred.label && pred.label.trim().length > 0) {
        return pred.label.trim();
      }
    } catch {
      // 개별 수식 패치 분류 실패 시 기본 SNN 출력 유지
    }
    return text;
  }

  /**
   * Zero-ONNX 하드웨어 가속기(CUDA / ROCm HIP / WebGPU / CPU SIMD) 진단 정보 반환
   */
  public probeAccelerator(): SnnAcceleratorProbeInfo {
    const { accel } = this.ensureNativeSnn();
    return accel.probe(this.accelBackend);
  }

  /**
   * 여러 페이지/문서에서 모은 N개의 그레이스케일 라인 크롭을 단일 Zero-ONNX 메가배치로 가속 추론
   */
  public recognizeLinesMegaBatch(crops: readonly RawGrayscaleImage[]): SnnMegaBatchOutput {
    const { accel, weightsPath } = this.ensureNativeSnn();
    return accel.recognizeLinesBatch(weightsPath, crops, {
      preferredBackend: this.accelBackend,
      earlyExit: this.earlyExit,
    });
  }

  private async loadKordoc(): Promise<KordocModule | null> {
    if (!this.kordocPromise) {
      this.kordocPromise = (async () => {
        try {
          const mod = (await import("kordoc")) as Partial<KordocModule>;
          return typeof mod.parse === "function" ? (mod as KordocModule) : null;
        } catch {
          return null;
        }
      })();
    }
    return this.kordocPromise;
  }

  private async decodeAnyImageToGrayscale(bytes: Uint8Array, kind: DetectedInputKind): Promise<RawGrayscaleImage> {
    if (kind === "png") {
      try {
        return decodePngToGrayscale(bytes);
      } catch {
        // 팔레트/인터레이스 PNG는 네이티브 Rust 디코더 또는 sharp로 폴백
      }
    }
    // 1순위: Rust 네이티브 범용 이미지 디코더 (sharp 없이 JPG/WEBP/BMP/GIF/TIFF/PNG 완전 지원)
    try {
      const { bridge } = this.ensureNativeSnn();
      return bridge.decodeImageToGrayscale(bytes);
    } catch {
      // 구버전 DLL 등에서는 sharp 폴백 시도
    }
    const sharpMod = (await import("sharp")) as unknown as
      | ((buf: Buffer) => any)
      | { default?: (buf: Buffer) => any };
    const sharpFn = typeof sharpMod === "function" ? sharpMod : sharpMod.default;
    if (!sharpFn) {
      throw new Error("[SynapseSnnV2Engine] 이미지 디코딩에 실패했습니다 (Rust 디코더/sharp 모두 사용 불가).");
    }
    const buf = Buffer.from(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    const { data, info } = await sharpFn(buf)
      .rotate()
      .greyscale()
      .raw()
      .toBuffer({ resolveWithObject: true });
    return {
      width: info.width,
      height: info.height,
      pixels: new Uint8Array(data.buffer, data.byteOffset, data.byteLength),
    };
  }

  private limitLongEdgeIfNeeded(img: RawGrayscaleImage): RawGrayscaleImage {
    if (this.maxLongEdgePx <= 0) return img;
    const longEdge = Math.max(img.width, img.height);
    if (longEdge <= this.maxLongEdgePx) return img;

    const ratio = this.maxLongEdgePx / longEdge;
    const dstW = Math.max(16, Math.round(img.width * ratio));
    const dstH = Math.max(16, Math.round(img.height * ratio));
    const out = new Uint8Array(dstW * dstH);

    for (let dy = 0; dy < dstH; dy++) {
      const sy = Math.min(img.height - 1, Math.floor((dy * img.height) / dstH));
      const srcRow = sy * img.width;
      const dstRow = dy * dstW;
      for (let dx = 0; dx < dstW; dx++) {
        const sx = Math.min(img.width - 1, Math.floor((dx * img.width) / dstW));
        out[dstRow + dx] = img.pixels[srcRow + sx];
      }
    }
    return { width: dstW, height: dstH, pixels: out };
  }

  private upscaleLowDpiIfNeeded(img: RawGrayscaleImage): RawGrayscaleImage {
    if (this.maxLongEdgePx > 0) return img;
    const pixelsCount = img.width * img.height;
    const aspect =
      Math.max(img.width, img.height) / Math.max(1, Math.min(img.width, img.height));
    if (
      pixelsCount >= SNN_OCR_CONFIG.IMAGE_ENHANCE.MIN_UPSCALE_PIXELS ||
      pixelsCount < 16_384 ||
      aspect > SNN_OCR_CONFIG.IMAGE_ENHANCE.MAX_UPSCALE_ASPECT
    ) {
      return img;
    }

    const scale = Math.min(
      2.0,
      Math.sqrt(SNN_OCR_CONFIG.IMAGE_ENHANCE.TARGET_UPSCALE_PIXELS / pixelsCount)
    );
    if (scale <= 1.06) return img;

    const dstW = Math.round(img.width * scale);
    const dstH = Math.round(img.height * scale);
    const out = new Uint8Array(dstW * dstH);
    const srcW = img.width;
    const srcH = img.height;
    const src = img.pixels;

    for (let dy = 0; dy < dstH; dy++) {
      const sy = Math.max(0, Math.min(srcH - 1, (dy + 0.5) / scale - 0.5));
      const y0 = Math.floor(sy);
      const y1 = Math.min(srcH - 1, y0 + 1);
      const wy = sy - y0;
      const wy0 = 1 - wy;
      const r0 = y0 * srcW;
      const r1 = y1 * srcW;
      const dstOff = dy * dstW;

      for (let dx = 0; dx < dstW; dx++) {
        const sx = Math.max(0, Math.min(srcW - 1, (dx + 0.5) / scale - 0.5));
        const x0 = Math.floor(sx);
        const x1 = Math.min(srcW - 1, x0 + 1);
        const wx = sx - x0;
        const wx0 = 1 - wx;
        const v =
          (src[r0 + x0] * wx0 + src[r0 + x1] * wx) * wy0 +
          (src[r1 + x0] * wx0 + src[r1 + x1] * wx) * wy;
        out[dstOff + dx] = v < 0 ? 0 : v > 255 ? 255 : Math.round(v);
      }
    }
    return { width: dstW, height: dstH, pixels: out };
  }

  private postprocessText(
    raw: string,
    pdfBlocks?: readonly PdfBlockWithBbox[],
    stripCjkForCleanDoc: boolean = false
  ): {
    text: string;
    foreignRemovedCount: number;
    mdApplied?: MdWeightApplyResult;
  } {
    const structCleaned = normalizeMarkdownTablesAndEscapes(raw, this.removeHeaderFooter);
    const chromeCleaned = this.removeHeaderFooter
      ? removeSinglePageGeometricChrome(structCleaned, pdfBlocks)
      : structCleaned;
    const exam = this.koreanMode
      ? restoreKoreanExamAndJamoArtifacts(chromeCleaned)
      : { text: chromeCleaned, restoredCount: 0 };
    const guarded = applyForeignScriptGuard(
      exam.text,
      this.koreanMode,
      true,
      stripCjkForCleanDoc && this.removeHeaderFooter
    );
    if (this.mdPack) {
      const mdApplied = applyMarkdownWeightPack(guarded.cleanedText, this.mdPack);
      return {
        text: mdApplied.text,
        foreignRemovedCount: guarded.foreignRemovedCount,
        mdApplied,
      };
    }
    return {
      text: guarded.cleanedText,
      foreignRemovedCount: guarded.foreignRemovedCount,
    };
  }

  private runRustSnnOnGrayscale(gray: RawGrayscaleImage): {
    fullText: string;
    blocks: SnnOcrBlockResult[];
    tablesHtml: string[];
    retina: SnnOcrPageResult["retina"];
    twoColumnReordered: boolean;
    accelerator: SnnV2AcceleratorSummary;
  } {
    const { bridge, accel, weightsPath } = this.ensureNativeSnn();

    // 0) RPi 3B+ RAM 보호 상한 또는 저해상도 문서 바이리니어 고선명 업스케일
    let working =
      this.maxLongEdgePx > 0
        ? this.limitLongEdgeIfNeeded(gray)
        : this.upscaleLowDpiIfNeeded(gray);

    // 0.5) 착탈식 순수 정수 전처리 비전 필터 적용 (`shadow | unrule | sharpen | sauvola`)
    if (this.imageFilterMask !== 0) {
      try {
        working = bridge.applyImageFilters(working, this.imageFilterMask);
      } catch {
        // 구버전 DLL 등에서는 원본 유지
      }
    }

    // 1) 곡면 촬영본 평탄화 (평면 스캔은 1~2ms 내 자동 스킵)
    if (this.enableDewarp) {
      try {
        const dewarped = bridge.dewarpImage(working);
        if (dewarped.applied) {
          working = dewarped.image;
        }
      } catch {
        // 곡면 보정 예외 시 원본 유지
      }
    }

    // 2) 2단 시험지/공문 물리 분할
    let plan: NativeTwoColumnPlan | null = null;
    if (this.enableTwoColumnSplit) {
      try {
        const p = bridge.detectTwoColumn(working);
        if (p.isTwoColumn) plan = p;
      } catch {
        plan = null;
      }
    }

    const recognizeSingle = (img: RawGrayscaleImage) => {
      const nativeRes =
        this.maxThreads > 0 && this.accelBackend === "cpu"
          ? {
              ...bridge.recognizePageV2(weightsPath, img, {
                earlyExit: this.earlyExit,
                maxThreads: this.maxThreads,
              }),
              backend: "cpu_simd" as const,
              deviceName: `CPU SIMD (threads=${this.maxThreads})`,
              gpuDispatched: false,
              batchedLineCount: 0,
            }
          : accel.recognizePage(weightsPath, img, {
              preferredBackend: this.accelBackend,
              earlyExit: this.earlyExit,
              maxThreads: this.maxThreads,
            });
      const tablesHtml: string[] = nativeRes.tables.map((tbl) => {
        if (this.disableTables) {
          // `no-table` 필터: 거짓 표 오검출 방지를 위해 셀 텍스트만 읽기 순서대로 평문 추출
          const byRow = new Map<number, string[]>();
          for (const cell of tbl.cells) {
            const t = (cell.text ?? "").trim();
            if (!t) continue;
            const arr = byRow.get(cell.row) ?? [];
            arr.push(t);
            byRow.set(cell.row, arr);
          }
          return Array.from(byRow.entries())
            .sort((a, b) => a[0] - b[0])
            .map(([, cols]) => cols.join(" "))
            .join("\n");
        }
        return serializeTableToHtml(
          {
            rows: tbl.rows,
            cols: tbl.cols,
            bbox: tbl.bbox,
            cells: tbl.cells.map((cell) => ({
              row: cell.row,
              col: cell.col,
              rowspan: cell.rowspan,
              colspan: cell.colspan,
              isHeader: cell.isHeader,
              text: cell.text ?? "",
              bbox: cell.bbox,
            })),
          },
          { border: SNN_OCR_CONFIG.DEFAULT_HTML_TABLE_BORDER }
        );
      });

      const blocks: SnnOcrBlockResult[] = [];
      const chunks: string[] = [];

      const textHeights = nativeRes.blocks
        .filter((b) => b.tableIndex === null && b.bbox.height >= 6)
        .map((b) => b.bbox.height)
        .sort((a, b) => a - b);
      const medBlkH =
        textHeights.length > 0 ? textHeights[Math.floor(textHeights.length / 2)] : 20;
      const canStripScanChrome =
        this.removeHeaderFooter && nativeRes.blocks.length >= 3 && img.height >= 360;

      for (let bi = 0; bi < nativeRes.blocks.length; bi++) {
        const blk = nativeRes.blocks[bi];
        if (blk.tableIndex !== null) {
          const html = tablesHtml[blk.tableIndex] ?? "";
          blocks.push({
            order: blk.order,
            kind: "table",
            text: html,
            html,
            confidenceMargin: 1.0,
            firingRate: 0,
            source: "local_snn",
            bbox: blk.bbox,
          });
          if (html) chunks.push(html);
          continue;
        }
        const rawText = (blk.text ?? "").trim();
        const text = this.tryRefineMathSymbolBlock(
          bridge,
          img,
          blk.bbox,
          rawText,
          blk.confidenceMargin ?? 0
        );
        if (canStripScanChrome && text.length <= 46 && blk.bbox.height <= medBlkH * 1.18) {
          const isTopEdge =
            bi === 0 &&
            blk.bbox.y + blk.bbox.height <=
              img.height * SNN_OCR_CONFIG.IMAGE_ENHANCE.SCAN_HEADER_EDGE_RATIO;
          const isBottomEdge =
            bi >= nativeRes.blocks.length - 2 &&
            blk.bbox.y >=
              img.height * (1 - SNN_OCR_CONFIG.IMAGE_ENHANCE.SCAN_FOOTER_EDGE_RATIO);
          if (isTopEdge || isBottomEdge) {
            continue;
          }
        }
        const html =
          blk.kind === "h1" ? `<h1>${text}</h1>` : blk.kind === "h2" ? `<h2>${text}</h2>` : text;
        blocks.push({
          order: blk.order,
          kind: blk.kind,
          text,
          html,
          confidenceMargin: blk.confidenceMargin ?? 0,
          firingRate: blk.firingRate ?? 0,
          source: "local_snn",
          bbox: blk.bbox,
        });
        if (text) {
          chunks.push(
            this.headingFormat === "html"
              ? html
              : blk.kind === "h1"
                ? `# ${text}`
                : blk.kind === "h2"
                  ? `## ${text}`
                  : text
          );
        }
      }

      return {
        chunks,
        blocks,
        tablesHtml,
        retina: nativeRes.retina,
        accelerator: {
          backend: nativeRes.backend,
          deviceName: nativeRes.deviceName,
          gpuDispatched: nativeRes.gpuDispatched,
          batchedLineCount: nativeRes.batchedLineCount,
        },
      };
    };

    if (plan) {
      const subRegions: Array<{
        img: RawGrayscaleImage;
        offsetX: number;
        offsetY: number;
      }> = [];
      if (plan.hasTopHeader && plan.yTop >= 24) {
        const r = cropGrayscale(working, 0, 0, working.width, plan.yTop);
        if (r) subRegions.push({ img: r, offsetX: 0, offsetY: 0 });
      }
      const left = cropGrayscale(
        working,
        0,
        plan.yTop,
        plan.xLeftEnd,
        Math.max(16, plan.yBottom - plan.yTop)
      );
      if (left) subRegions.push({ img: left, offsetX: 0, offsetY: plan.yTop });
      const right = cropGrayscale(
        working,
        plan.xRightStart,
        plan.yTop,
        Math.max(16, working.width - plan.xRightStart),
        Math.max(16, plan.yBottom - plan.yTop)
      );
      if (right) subRegions.push({ img: right, offsetX: plan.xRightStart, offsetY: plan.yTop });
      if (plan.hasBottomFooter && working.height - plan.yBottom >= 20) {
        const b = cropGrayscale(
          working,
          0,
          plan.yBottom,
          working.width,
          working.height - plan.yBottom
        );
        if (b) subRegions.push({ img: b, offsetX: 0, offsetY: plan.yBottom });
      }

      const allChunks: string[] = [];
      const allBlocks: SnnOcrBlockResult[] = [];
      const allTables: string[] = [];
      let retina: SnnOcrPageResult["retina"] = {
        totalTiles: 0,
        activeTiles: 0,
        skippedTiles: 0,
        tileSparsity: 0,
        pixelSparsity: 0,
      };
      let accelBackendName = "cpu_simd";
      let accelDevName = "CPU SIMD";
      let anyGpu = false;
      let totalBatchedLines = 0;
      for (const reg of subRegions) {
        const sub = recognizeSingle(reg.img);
        allChunks.push(...sub.chunks);
        for (const blk of sub.blocks) {
          allBlocks.push({
            ...blk,
            order: allBlocks.length,
            bbox: {
              x: blk.bbox.x + reg.offsetX,
              y: blk.bbox.y + reg.offsetY,
              width: blk.bbox.width,
              height: blk.bbox.height,
            },
          });
        }
        allTables.push(...sub.tablesHtml);
        retina = sub.retina;
        accelBackendName = sub.accelerator.backend;
        accelDevName = sub.accelerator.deviceName;
        anyGpu = anyGpu || sub.accelerator.gpuDispatched;
        totalBatchedLines += sub.accelerator.batchedLineCount;
      }
      return {
        fullText: allChunks.join("\n"),
        blocks: allBlocks,
        tablesHtml: allTables,
        retina,
        twoColumnReordered: true,
        accelerator: {
          backend: accelBackendName,
          deviceName: accelDevName,
          gpuDispatched: anyGpu,
          batchedLineCount: totalBatchedLines,
        },
      };
    }

    const single = recognizeSingle(working);
    return {
      fullText: single.chunks.join("\n"),
      blocks: single.blocks,
      tablesHtml: single.tablesHtml,
      retina: single.retina,
      twoColumnReordered: false,
      accelerator: single.accelerator,
    };
  }

  /**
   * Zero-ONNX 통합 문서·이미지 인식 진입점
   */
  public async recognize(bytes: Uint8Array): Promise<SnnV2PageResult> {
    const t0 = performance.now();
    const kind = detectInputKind(bytes);

    // 1) 구조화 문서(HWP/HWPX/DOCX/XLSX/PPTX/XML): kordoc 순수 파싱 (`ocr: false`, ONNX 0회)
    if (kind === "hwp_ole" || kind === "ooxml_or_hwpx_zip" || kind === "xml_or_text") {
      const kordoc = await this.loadKordoc();
      if (!kordoc) {
        throw new Error("[SynapseSnnV2Engine] HWP/오피스 문서 파싱을 위해 kordoc 모듈이 필요합니다.");
      }
      const buf = Buffer.from(bytes.buffer, bytes.byteOffset, bytes.byteLength);
      const parsed = await kordoc.parse(buf, {
        ocr: false,
        htmlTables: this.htmlTables,
        plain: this.plainMarkdown,
        removeHeaderFooter: this.removeHeaderFooter,
        images: false,
      });
      if (!parsed.success) {
        throw new Error(parsed.error ?? "[SynapseSnnV2Engine] 문서 파싱에 실패했습니다.");
      }

      const post = this.postprocessText(parsed.markdown ?? "", parsed.blocks, true);
      const tablesHtml = post.text.match(/<table\b[\s\S]*?<\/table>/gi) ?? [];
      return {
        ok: true,
        inputKind: kind,
        onnxLoaded: false,
        pipelinePath: "kordoc_text_only",
        fullText: post.text,
        retina: {
          totalTiles: 0,
          activeTiles: 0,
          skippedTiles: 0,
          tileSparsity: 1,
          pixelSparsity: 1,
        },
        blocks: [
          {
            order: 0,
            kind: "p",
            text: post.text,
            html: post.text,
            confidenceMargin: 5.0,
            firingRate: 0,
            source: "local_snn",
            bbox: { x: 0, y: 0, width: 0, height: 0 },
          },
        ],
        tablesHtml,
        foreignRemovedCount: post.foreignRemovedCount,
        escalatedCount: 0,
        stdpCacheHits: 0,
        mdApplied: post.mdApplied,
        durationMs: Number((performance.now() - t0).toFixed(3)),
      };
    }

    // 2) PDF: 텍스트층 순수 파싱 우선 (`ocr: false`), 깨진 글리프/스캔본이면 래스터 PNG -> Rust SNN 직행
    if (kind === "pdf") {
      const kordoc = await this.loadKordoc();
      if (!kordoc) {
        throw new Error("[SynapseSnnV2Engine] PDF 처리를 위해 kordoc 모듈이 필요합니다.");
      }
      const buf = Buffer.from(bytes.buffer, bytes.byteOffset, bytes.byteLength);
      const textParsed = await kordoc.parse(buf, {
        ocr: false,
        htmlTables: this.htmlTables,
        plain: this.plainMarkdown,
        removeHeaderFooter: this.removeHeaderFooter,
        images: false,
      });
      const rawMd = textParsed.success ? textParsed.markdown ?? "" : "";
      const plainText = rawMd.replace(/<[^>]+>/g, " ");
      const alnumCount = (plainText.match(/[A-Za-z0-9가-힣]/g) ?? []).length;
      const puaOrBrokenCount = (plainText.match(/[\uE000-\uF8FF\uFFFD□]/g) ?? []).length;
      const isTextHealthy =
        textParsed.success && alnumCount >= 40 && puaOrBrokenCount * 10 <= alnumCount;

      if (isTextHealthy) {
        let vectorRefinedMd = rawMd;
        if (this.htmlTables) {
          try {
            const { bridge } = this.ensureNativeSnn();
            const vecRes = await refinePdfMarkdownWithRustVectorTables(
              bytes,
              rawMd,
              textParsed.blocks,
              bridge,
              []
            );
            vectorRefinedMd = vecRes.markdown;
          } catch {
            vectorRefinedMd = rawMd;
          }
        }
        const repaired =
          (this.options.restoreBorderlessTables ?? true) && this.htmlTables
            ? restoreBorderlessPdfTables(vectorRefinedMd, textParsed.blocks)
            : vectorRefinedMd;
        const post = this.postprocessText(repaired, textParsed.blocks, true);
        const tablesHtml = post.text.match(/<table\b[\s\S]*?<\/table>/gi) ?? [];
        return {
          ok: true,
          inputKind: kind,
          onnxLoaded: false,
          pipelinePath: "pdf_text_only",
          fullText: post.text,
          retina: {
            totalTiles: 0,
            activeTiles: 0,
            skippedTiles: 0,
            tileSparsity: 1,
            pixelSparsity: 1,
          },
          blocks: [
            {
              order: 0,
              kind: "p",
              text: post.text,
              html: post.text,
              confidenceMargin: 5.0,
              firingRate: 0,
              source: "local_snn",
              bbox: { x: 0, y: 0, width: 0, height: 0 },
            },
          ],
          tablesHtml,
          foreignRemovedCount: post.foreignRemovedCount,
          escalatedCount: 0,
          stdpCacheHits: 0,
          mdApplied: post.mdApplied,
          durationMs: Number((performance.now() - t0).toFixed(3)),
        };
      }

      // 스캔 PDF -> 페이지 PNG 렌더링 후 Rust SNN으로 직접 인식 (ONNX 0회)
      const imgParsed = await kordoc.parse(buf, {
        ocr: false,
        pageImages: "png",
        images: false,
      });
      const pages = imgParsed.success ? imgParsed.pageImages ?? [] : [];
      if (pages.length === 0) {
        if (!textParsed.success && textParsed.error) {
          throw new Error(`[SynapseSnnV2Engine] PDF 파싱 실패: ${textParsed.error}`);
        }
        const post = this.postprocessText(rawMd);
        return {
          ok: true,
          inputKind: kind,
          onnxLoaded: false,
          pipelinePath: "pdf_text_only",
          fullText: post.text,
          retina: { totalTiles: 0, activeTiles: 0, skippedTiles: 0, tileSparsity: 1, pixelSparsity: 1 },
          blocks: [],
          tablesHtml: [],
          foreignRemovedCount: post.foreignRemovedCount,
          escalatedCount: 0,
          stdpCacheHits: 0,
          mdApplied: post.mdApplied,
          durationMs: Number((performance.now() - t0).toFixed(3)),
        };
      }

      const pageTexts: string[] = [];
      const allBlocks: SnnOcrBlockResult[] = [];
      const allTables: string[] = [];
      let lastRetina: SnnOcrPageResult["retina"] = {
        totalTiles: 0,
        activeTiles: 0,
        skippedTiles: 0,
        tileSparsity: 1,
        pixelSparsity: 1,
      };
      let twoCol = false;
      const decodedGrays = await Promise.all(
        pages.map((p) => this.decodeAnyImageToGrayscale(p.data, "png"))
      );
      let accelSummary: SnnV2AcceleratorSummary | undefined;
      for (const gray of decodedGrays) {
        const snn = this.runRustSnnOnGrayscale(gray);
        if (snn.fullText.trim()) pageTexts.push(snn.fullText.trim());
        allBlocks.push(...snn.blocks);
        allTables.push(...snn.tablesHtml);
        lastRetina = snn.retina;
        twoCol = twoCol || snn.twoColumnReordered;
        accelSummary = {
          backend: snn.accelerator.backend,
          deviceName: snn.accelerator.deviceName,
          gpuDispatched: Boolean(accelSummary?.gpuDispatched || snn.accelerator.gpuDispatched),
          batchedLineCount:
            (accelSummary?.batchedLineCount ?? 0) + snn.accelerator.batchedLineCount,
        };
      }

      const post = this.postprocessText(pageTexts.join("\n\n"));
      return {
        ok: true,
        inputKind: kind,
        onnxLoaded: false,
        pipelinePath: "pdf_raster_to_snn",
        fullText: post.text,
        retina: lastRetina,
        blocks: allBlocks,
        tablesHtml: allTables,
        foreignRemovedCount: post.foreignRemovedCount,
        escalatedCount: 0,
        stdpCacheHits: 0,
        twoColumnReordered: twoCol,
        accelerator: accelSummary,
        mdApplied: post.mdApplied,
        durationMs: Number((performance.now() - t0).toFixed(3)),
      };
    }

    // 3) 이미지(PNG/JPG/WebP/TIFF): 순수 Rust SNN v2 파이프라인 (ONNX 0회)
    const gray = await this.decodeAnyImageToGrayscale(bytes, kind);
    const snn = this.runRustSnnOnGrayscale(gray);
    const post = this.postprocessText(snn.fullText);

    return {
      ok: true,
      inputKind: kind,
      onnxLoaded: false,
      pipelinePath: "pure_snn_v2_image",
      fullText: post.text,
      retina: snn.retina,
      blocks: snn.blocks,
      tablesHtml: snn.tablesHtml,
      foreignRemovedCount: post.foreignRemovedCount,
      escalatedCount: 0,
      stdpCacheHits: 0,
      twoColumnReordered: snn.twoColumnReordered,
      accelerator: snn.accelerator,
      mdApplied: post.mdApplied,
      durationMs: Number((performance.now() - t0).toFixed(3)),
    };
  }
}
