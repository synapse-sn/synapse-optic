/**
 * Bun FFI 네이티브 Rust SNN-OCR 브리지 & 순수 TypeScript PNG 그레이스케일 디코더
 */
import { CString, FFIType, dlopen, ptr, type Pointer } from "bun:ffi";
import { existsSync } from "node:fs";
import { inflateSync } from "node:zlib";
import { SNN_OCR_CONFIG } from "./config";
import type { TableBBox } from "./htmlTableSerializer";

export interface RawGrayscaleImage {
  readonly width: number;
  readonly height: number;
  readonly pixels: Uint8Array;
}

export interface NativeRetinaStats {
  readonly totalTiles: number;
  readonly activeTiles: number;
  readonly skippedTiles: number;
  readonly tileSparsity: number;
  readonly pixelSparsity: number;
}

export interface NativeTableCell {
  readonly row: number;
  readonly col: number;
  readonly rowspan: number;
  readonly colspan: number;
  readonly isHeader: boolean;
  readonly text?: string;
  readonly confidenceMargin?: number;
  readonly firingRate?: number;
  readonly bbox: TableBBox;
}

export interface NativeTableResult {
  readonly rows: number;
  readonly cols: number;
  readonly bbox: TableBBox;
  readonly cells: readonly NativeTableCell[];
}

export interface NativeLayoutBlock {
  readonly order: number;
  readonly kind: "h1" | "h2" | "p" | "table";
  readonly tableIndex: number | null;
  readonly text?: string;
  readonly confidenceMargin?: number;
  readonly firingRate?: number;
  readonly spikeDensity?: number;
  readonly bbox: TableBBox;
}

export interface NativeLayoutOutput {
  readonly ok: boolean;
  readonly retina: NativeRetinaStats;
  readonly tables: readonly NativeTableResult[];
  readonly blocks: readonly NativeLayoutBlock[];
  readonly durationMs: number;
  readonly error?: string;
}

export interface NativeLineOutput {
  readonly ok: boolean;
  readonly text: string;
  readonly confidenceMargin: number;
  readonly minMargin: number;
  readonly decodedTokens: number;
  readonly firingRate: number;
  readonly seqLen: number;
  readonly durationMs: number;
  readonly error?: string;
}

export interface NativePageOutput extends NativeLayoutOutput {
  readonly vocabCheckSize?: number;
  readonly workerThreads?: number;
  readonly earlyExit?: boolean;
}

export interface NativeDetectedLine2D {
  readonly x: number;
  readonly y: number;
  readonly width: number;
  readonly height: number;
  readonly spikeDensity: number;
}

export interface NativeDetectLines2DOutput {
  readonly ok: boolean;
  readonly count: number;
  readonly lines: readonly NativeDetectedLine2D[];
  readonly durationMs: number;
  readonly error?: string;
}

export interface NativeModelInspectV2Output {
  readonly ok: boolean;
  readonly vocabSize: number;
  readonly dModel: number;
  readonly numBlocks: number;
  readonly timeSteps: number;
  readonly formatVersion?: number;
  readonly expertCount?: number;
  readonly memoryBytes: number;
  readonly fp32WeightBytes?: number;
  readonly zeroFp32?: boolean;
  readonly quantFormat?: "SNI8" | "SNOC_FP32";
  readonly ctcHead8StateBytes: number;
  readonly compressionRatio8State: number;
  readonly zeroFlopsAlifReady: boolean;
  readonly error?: string;
}

export interface NativeZeroFp32LineOutput {
  readonly ok: boolean;
  readonly zeroFp32: boolean;
  readonly text: string;
  readonly confidenceMarginQ12: number;
  readonly minMarginQ12: number;
  readonly decodedTokens: number;
  readonly firingRateQ16: number;
  readonly expertId: number;
  readonly seqLen: number;
  readonly durationUs: number;
  readonly error?: string;
}

export interface NativeTwoColumnPlan {
  readonly ok: boolean;
  readonly isTwoColumn: boolean;
  readonly splitMode: "single" | "ruled_divider" | "whitespace_canyon";
  readonly xLeftEnd: number;
  readonly xRightStart: number;
  readonly yTop: number;
  readonly yBottom: number;
  readonly hasTopHeader: boolean;
  readonly hasBottomFooter: boolean;
  readonly durationMs: number;
  readonly error?: string;
}

export interface NativeDewarpOutput {
  readonly ok: boolean;
  readonly applied: boolean;
  readonly estimatedSagPx: number;
  readonly r2Fit: number;
  readonly validPairs: number;
  readonly quadA2: number;
  readonly quadA1: number;
  readonly durationMs: number;
  readonly image: RawGrayscaleImage;
  readonly error?: string;
}

export interface NativeMathFeatureMeta {
  readonly ok: boolean;
  readonly featDim: number;
  readonly firingRate: number;
  readonly ringScore: number;
  readonly radicalRoofScore: number;
  readonly fractionBarScore: number;
  readonly durationMs: number;
  readonly features: Float32Array;
  readonly error?: string;
}

export interface NativeMathSymbolOutput {
  readonly ok: boolean;
  readonly label: string;
  readonly top2Label: string;
  readonly probability: number;
  readonly confidenceMargin: number;
  readonly firingRate: number;
  readonly ringScore: number;
  readonly radicalRoofScore: number;
  readonly fractionBarScore: number;
  readonly durationMs: number;
  readonly error?: string;
}

export interface NativePdfVectorTableItem {
  readonly x0Q4: number;
  readonly y0Q4: number;
  readonly x1Q4: number;
  readonly y1Q4: number;
  readonly rows: number;
  readonly cols: number;
  readonly populatedCells: number;
  readonly ruledScore: number;
  readonly html: string;
}

export interface NativePdfVectorTableOutput {
  readonly ok: boolean;
  readonly tables: readonly NativePdfVectorTableItem[];
  readonly durationMs: number;
  readonly error?: string;
}

export const MATH_V1_FEAT_DIM = 400;

const PNG_SIGNATURE = [137, 80, 78, 71, 13, 10, 26, 10];

function paethPredictor(a: number, b: number, c: number): number {
  const p = a + b - c;
  const pa = Math.abs(p - a);
  const pb = Math.abs(p - b);
  const pc = Math.abs(p - c);
  if (pa <= pb && pa <= pc) return a;
  if (pb <= pc) return b;
  return c;
}

/**
 * 순수 TypeScript + node:zlib 기반 PNG 디코더 (8비트 Grayscale / RGB / RGBA 지원)
 */
export function decodePngToGrayscale(pngBytes: Uint8Array): RawGrayscaleImage {
  if (pngBytes.length < 24) {
    throw new Error("유효하지 않은 PNG 바이트 길이입니다.");
  }
  for (let i = 0; i < PNG_SIGNATURE.length; i++) {
    if (pngBytes[i] !== PNG_SIGNATURE[i]) {
      throw new Error("PNG 시그니처가 일치하지 않습니다.");
    }
  }

  const view = new DataView(pngBytes.buffer, pngBytes.byteOffset, pngBytes.byteLength);
  let pos = 8;
  let width = 0;
  let height = 0;
  let bitDepth = 0;
  let colorType = 0;
  const idatParts: Uint8Array[] = [];

  while (pos + 12 <= pngBytes.length) {
    const len = view.getUint32(pos, false);
    const type = String.fromCharCode(
      pngBytes[pos + 4],
      pngBytes[pos + 5],
      pngBytes[pos + 6],
      pngBytes[pos + 7]
    );
    const dataStart = pos + 8;
    const dataEnd = dataStart + len;
    if (dataEnd + 4 > pngBytes.length) {
      throw new Error("손상된 PNG 청크 경계입니다.");
    }

    if (type === "IHDR") {
      width = view.getUint32(dataStart, false);
      height = view.getUint32(dataStart + 4, false);
      bitDepth = pngBytes[dataStart + 8];
      colorType = pngBytes[dataStart + 9];
    } else if (type === "IDAT") {
      idatParts.push(pngBytes.subarray(dataStart, dataEnd));
    } else if (type === "IEND") {
      break;
    }
    pos = dataEnd + 4;
  }

  if (width === 0 || height === 0 || bitDepth !== 8) {
    throw new Error(`지원하지 않는 PNG 형식입니다 (${width}x${height}, bitDepth=${bitDepth}).`);
  }

  const channels =
    colorType === 0 ? 1 : colorType === 2 ? 3 : colorType === 6 ? 4 : colorType === 4 ? 2 : 0;
  if (channels === 0) {
    throw new Error(`지원하지 않는 PNG 컬러 타입입니다: ${colorType}`);
  }

  const totalIdatLen = idatParts.reduce((s, p) => s + p.length, 0);
  const compressed = new Uint8Array(totalIdatLen);
  let offset = 0;
  for (const part of idatParts) {
    compressed.set(part, offset);
    offset += part.length;
  }

  const raw = new Uint8Array(inflateSync(compressed));
  const stride = width * channels;
  const pixels = new Uint8Array(width * height);
  const prevRow = new Uint8Array(stride);
  const currRow = new Uint8Array(stride);

  for (let y = 0; y < height; y++) {
    const rowOff = y * (stride + 1);
    const filter = raw[rowOff];
    for (let x = 0; x < stride; x++) {
      const xVal = raw[rowOff + 1 + x];
      const a = x >= channels ? currRow[x - channels] : 0;
      const b = prevRow[x];
      const c = x >= channels ? prevRow[x - channels] : 0;
      let recon = xVal;
      if (filter === 1) recon = (xVal + a) & 0xff;
      else if (filter === 2) recon = (xVal + b) & 0xff;
      else if (filter === 3) recon = (xVal + ((a + b) >> 1)) & 0xff;
      else if (filter === 4) recon = (xVal + paethPredictor(a, b, c)) & 0xff;
      currRow[x] = recon;
    }

    const outRow = y * width;
    if (channels === 1 || channels === 2) {
      for (let x = 0; x < width; x++) {
        pixels[outRow + x] = currRow[x * channels];
      }
    } else {
      for (let x = 0; x < width; x++) {
        const base = x * channels;
        // ITU-R BT.601 휘도 변환
        pixels[outRow + x] = Math.round(
          currRow[base] * 0.299 + currRow[base + 1] * 0.587 + currRow[base + 2] * 0.114
        );
      }
    }
    prevRow.set(currRow);
  }

  return { width, height, pixels };
}

export class SnnOcrNativeBridge {
  private readonly lib: ReturnType<typeof dlopen>;
  public readonly libraryPath: string;

  constructor(customLibraryPath?: string) {
    const resolved = this.resolveLibraryPath(customLibraryPath);
    if (!resolved) {
      throw new Error(
        `[SnnOcrNativeBridge] Rust SNN-OCR 라이브러리(synapse_snn_ocr)를 찾을 수 없습니다. (cargo build --release 필요)`
      );
    }
    this.libraryPath = resolved;
    this.lib = dlopen(resolved, {
      snn_ocr_analyze_layout: {
        args: [FFIType.ptr, FFIType.u32, FFIType.u32],
        returns: FFIType.ptr,
      },
      snn_ocr_recognize_line: {
        args: [FFIType.cstring, FFIType.ptr, FFIType.u32, FFIType.u32],
        returns: FFIType.ptr,
      },
      snn_ocr_recognize_line_zero_fp32: {
        args: [FFIType.cstring, FFIType.ptr, FFIType.u32, FFIType.u32, FFIType.u32],
        returns: FFIType.ptr,
      },
      snn_ocr_recognize_page: {
        args: [FFIType.cstring, FFIType.ptr, FFIType.u32, FFIType.u32],
        returns: FFIType.ptr,
      },
      snn_ocr_recognize_page_v2: {
        args: [FFIType.cstring, FFIType.ptr, FFIType.u32, FFIType.u32, FFIType.u32, FFIType.u32],
        returns: FFIType.ptr,
      },
      snn_ocr_detect_lines_2d: {
        args: [FFIType.cstring, FFIType.ptr, FFIType.u32, FFIType.u32],
        returns: FFIType.ptr,
      },
      snn_ocr_inspect_model_v2: {
        args: [FFIType.cstring],
        returns: FFIType.ptr,
      },
      snn_ocr_detect_two_column: {
        args: [FFIType.ptr, FFIType.u32, FFIType.u32],
        returns: FFIType.ptr,
      },
      snn_ocr_dewarp_image: {
        args: [FFIType.ptr, FFIType.u32, FFIType.u32, FFIType.ptr],
        returns: FFIType.ptr,
      },
      snn_ocr_extract_math_features: {
        args: [FFIType.ptr, FFIType.u32, FFIType.u32, FFIType.ptr],
        returns: FFIType.ptr,
      },
      snn_ocr_classify_math_symbol: {
        args: [FFIType.cstring, FFIType.ptr, FFIType.u32, FFIType.u32],
        returns: FFIType.ptr,
      },
      snn_ocr_reconstruct_pdf_tables_q4: {
        args: [FFIType.ptr, FFIType.u32],
        returns: FFIType.ptr,
      },
      snn_ocr_probe_image_dims: {
        args: [FFIType.ptr, FFIType.u32, FFIType.ptr, FFIType.ptr],
        returns: FFIType.i32,
      },
      snn_ocr_decode_image_to_gray: {
        args: [FFIType.ptr, FFIType.u32, FFIType.ptr, FFIType.u32, FFIType.ptr, FFIType.ptr],
        returns: FFIType.i32,
      },
      snn_ocr_apply_image_filters: {
        args: [FFIType.ptr, FFIType.u32, FFIType.u32, FFIType.u32, FFIType.ptr],
        returns: FFIType.i32,
      },
      snn_ocr_free_string: {
        args: [FFIType.ptr],
        returns: FFIType.void,
      },
    });
  }

  private resolveLibraryPath(customPath?: string): string | null {
    if (customPath && existsSync(customPath)) {
      return customPath;
    }
    for (const candidate of SNN_OCR_CONFIG.NATIVE_LIB_CANDIDATES) {
      if (existsSync(candidate)) {
        return candidate;
      }
    }
    return null;
  }

  private consumeCStringJson<T extends { ok: boolean; error?: string }>(resPtr: Pointer | null): T {
    if (!resPtr) {
      throw new Error("[SnnOcrNativeBridge] 네이티브 함수가 null 포인터를 반환했습니다.");
    }
    let jsonText = "";
    try {
      jsonText = new CString(resPtr).toString();
    } finally {
      this.lib.symbols.snn_ocr_free_string(resPtr);
    }
    const parsed = JSON.parse(jsonText) as T;
    if (!parsed.ok) {
      throw new Error(`[SnnOcrNativeBridge] 네이티브 처리 실패: ${parsed.error ?? "알 수 없는 오류"}`);
    }
    return parsed;
  }

  public analyzeLayout(img: RawGrayscaleImage): NativeLayoutOutput {
    const resPtr = this.lib.symbols.snn_ocr_analyze_layout(
      ptr(img.pixels),
      img.width,
      img.height
    ) as Pointer | null;
    return this.consumeCStringJson<NativeLayoutOutput>(resPtr);
  }

  public recognizeLine(weightsPath: string, img: RawGrayscaleImage): NativeLineOutput {
    const pathC = Buffer.from(`${weightsPath}\0`, "utf-8");
    const resPtr = this.lib.symbols.snn_ocr_recognize_line(
      ptr(pathC),
      ptr(img.pixels),
      img.width,
      img.height
    ) as Pointer | null;
    return this.consumeCStringJson<NativeLineOutput>(resPtr);
  }

  public recognizePage(weightsPath: string, img: RawGrayscaleImage): NativePageOutput {
    const pathC = Buffer.from(`${weightsPath}\0`, "utf-8");
    const resPtr = this.lib.symbols.snn_ocr_recognize_page(
      ptr(pathC),
      ptr(img.pixels),
      img.width,
      img.height
    ) as Pointer | null;
    return this.consumeCStringJson<NativePageOutput>(resPtr);
  }

  public recognizePageV2(
    weightsPath: string,
    img: RawGrayscaleImage,
    options: { readonly earlyExit?: boolean; readonly maxThreads?: number } = {}
  ): NativePageOutput {
    const pathC = Buffer.from(`${weightsPath}\0`, "utf-8");
    const resPtr = this.lib.symbols.snn_ocr_recognize_page_v2(
      ptr(pathC),
      ptr(img.pixels),
      img.width,
      img.height,
      options.earlyExit ? 1 : 0,
      Math.max(0, Math.floor(options.maxThreads ?? 0))
    ) as Pointer | null;
    return this.consumeCStringJson<NativePageOutput>(resPtr);
  }

  public detectLines2d(img: RawGrayscaleImage, weightsPath = ""): NativeDetectLines2DOutput {
    const pathC = Buffer.from(`${weightsPath}\0`, "utf-8");
    const resPtr = this.lib.symbols.snn_ocr_detect_lines_2d(
      ptr(pathC),
      ptr(img.pixels),
      img.width,
      img.height
    ) as Pointer | null;
    return this.consumeCStringJson<NativeDetectLines2DOutput>(resPtr);
  }

  public inspectModelV2(weightsPath: string): NativeModelInspectV2Output {
    const pathC = Buffer.from(`${weightsPath}\0`, "utf-8");
    const resPtr = this.lib.symbols.snn_ocr_inspect_model_v2(ptr(pathC)) as Pointer | null;
    return this.consumeCStringJson<NativeModelInspectV2Output>(resPtr);
  }

  public recognizeLineZeroFp32(
    weightsPath: string,
    img: RawGrayscaleImage,
    earlyExit = false
  ): NativeZeroFp32LineOutput {
    const pathC = Buffer.from(`${weightsPath}\0`, "utf-8");
    const resPtr = this.lib.symbols.snn_ocr_recognize_line_zero_fp32(
      ptr(pathC),
      ptr(img.pixels),
      img.width,
      img.height,
      earlyExit ? 1 : 0
    ) as Pointer | null;
    return this.consumeCStringJson<NativeZeroFp32LineOutput>(resPtr);
  }

  /**
   * 2단 다단 문서(수능 시험지·공보·약학·실사 문제집) 여백/수직 구분선 물리 분할 계획 초고속 검출
   */
  public detectTwoColumn(img: RawGrayscaleImage): NativeTwoColumnPlan {
    const resPtr = this.lib.symbols.snn_ocr_detect_two_column(
      ptr(img.pixels),
      img.width,
      img.height
    ) as Pointer | null;
    return this.consumeCStringJson<NativeTwoColumnPlan>(resPtr);
  }

  /**
   * 순수 CPU Rust 곡면 문서 메쉬 평탄화 (ROCm 불필요, 평면 문서 및 표는 무변형 반환)
   */
  public dewarpImage(img: RawGrayscaleImage): NativeDewarpOutput {
    const outPixels = new Uint8Array(img.width * img.height);
    const resPtr = this.lib.symbols.snn_ocr_dewarp_image(
      ptr(img.pixels),
      img.width,
      img.height,
      ptr(outPixels)
    ) as Pointer | null;
    const meta = this.consumeCStringJson<Omit<NativeDewarpOutput, "image">>(resPtr);
    return {
      ...meta,
      image: meta.applied ? { width: img.width, height: img.height, pixels: outPixels } : img,
    };
  }

  /**
   * 2D 수식·원문자 패치의 400차원 V1-LIF 스파이크 특징 벡터 추출 (순수 CPU 학습기용)
   */
  public extractMathFeatures(img: RawGrayscaleImage): NativeMathFeatureMeta {
    const features = new Float32Array(MATH_V1_FEAT_DIM);
    const resPtr = this.lib.symbols.snn_ocr_extract_math_features(
      ptr(img.pixels),
      img.width,
      img.height,
      ptr(features)
    ) as Pointer | null;
    const meta = this.consumeCStringJson<Omit<NativeMathFeatureMeta, "features">>(resPtr);
    return {
      ...meta,
      features,
    };
  }

  /**
   * 순수 CPU 학습 `.snnmath` 가중치 기반 2D 수식·원문자·기호 분류
   */
  public classifyMathSymbol(weightsPath: string, img: RawGrayscaleImage): NativeMathSymbolOutput {
    const pathC = Buffer.from(`${weightsPath}\0`, "utf-8");
    const resPtr = this.lib.symbols.snn_ocr_classify_math_symbol(
      ptr(pathC),
      ptr(img.pixels),
      img.width,
      img.height
    ) as Pointer | null;
    return this.consumeCStringJson<NativeMathSymbolOutput>(resPtr);
  }

  /**
   * 원시 PDF 벡터 선분·음영 사각형·글리프 `Q4` 바이너리 패킷을 전달하여 순수 정수 위상 격자 HTML 표 목록을 복원합니다.
   */
  public reconstructPdfTablesQ4(packet: Uint8Array): NativePdfVectorTableOutput {
    if (packet.byteLength < 28) {
      throw new Error("[SnnOcrNativeBridge] PDFV 패킷 길이가 너무 짧습니다.");
    }
    const resPtr = this.lib.symbols.snn_ocr_reconstruct_pdf_tables_q4(
      ptr(packet),
      packet.byteLength
    ) as Pointer | null;
    return this.consumeCStringJson<NativePdfVectorTableOutput>(resPtr);
  }

  /**
   * Rust 네이티브 범용 이미지 디코더 (sharp 없이 PNG/JPEG/WebP/BMP/GIF/TIFF -> 8비트 그레이스케일)
   */
  public decodeImageToGrayscale(encodedBytes: Uint8Array): RawGrayscaleImage {
    if (encodedBytes.byteLength === 0) {
      throw new Error("[SnnOcrNativeBridge] 빈 이미지 바이트는 디코딩할 수 없습니다.");
    }
    const dimW = new Uint32Array(1);
    const dimH = new Uint32Array(1);
    const probeRc = this.lib.symbols.snn_ocr_probe_image_dims(
      ptr(encodedBytes),
      encodedBytes.byteLength,
      ptr(dimW),
      ptr(dimH)
    ) as number;
    if (probeRc !== 0 || dimW[0] === 0 || dimH[0] === 0) {
      throw new Error(`[SnnOcrNativeBridge] 이미지 헤더 분석 실패 (code=${probeRc})`);
    }
    const cap = dimW[0] * dimH[0];
    const pixels = new Uint8Array(cap);
    const outW = new Uint32Array(1);
    const outH = new Uint32Array(1);
    const decRc = this.lib.symbols.snn_ocr_decode_image_to_gray(
      ptr(encodedBytes),
      encodedBytes.byteLength,
      ptr(pixels),
      cap,
      ptr(outW),
      ptr(outH)
    ) as number;
    if (decRc <= 0 || outW[0] === 0 || outH[0] === 0) {
      throw new Error(`[SnnOcrNativeBridge] 네이티브 이미지 디코딩 실패 (code=${decRc})`);
    }
    return {
      width: outW[0],
      height: outH[0],
      pixels: decRc === cap ? pixels : pixels.subarray(0, decRc),
    };
  }

  /**
   * 순수 정수 전처리 비전 필터 파이프라인 적용 (`shadow | unrule | sharpen | sauvola`)
   */
  public applyImageFilters(img: RawGrayscaleImage, filterMask: number): RawGrayscaleImage {
    if (filterMask === 0) return img;
    const outPixels = new Uint8Array(img.width * img.height);
    const rc = this.lib.symbols.snn_ocr_apply_image_filters(
      ptr(img.pixels),
      img.width,
      img.height,
      filterMask >>> 0,
      ptr(outPixels)
    ) as number;
    if (rc !== 0) {
      throw new Error(`[SnnOcrNativeBridge] 전처리 이미지 필터 적용 실패 (code=${rc})`);
    }
    return {
      width: img.width,
      height: img.height,
      pixels: outPixels,
    };
  }
}
