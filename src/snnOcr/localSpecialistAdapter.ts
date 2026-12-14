/**
 * 로컬 오프라인 하이브리드 어댑터 (100% 자체 Rust 2단 물리 분할 + SNN VCG + 자모 복원 + 88MB 표 검출)
 *
 * - 외부 클라우드 API 및 Qwen 등 외부 VLM 호출 0회 ($0 비용, 100% 로컬 추론)
 * - 파이프라인:
 *   1) Rust 네이티브 O(1) 누적합 `detectTwoColumn`으로 2단 시험지·문제집(수직 구분선/여백 협곡) 초고속 검출
 *   2) 2단 문서인 경우 [상단 전폭 헤더 -> 좌측 단 -> 우측 단 -> 하단 바닥글] 물리 서브 이미지로 분해 인식 (단간 \t 엉킴 원천 차단 및 해상도 2배 확보)
 *   3) 비-2단 문서에서 카메라 기울임(deskewAngle) + 단간 탭(\t) 혼선이 감지되면 회전 보정 후 Rust 2단 분할 재적용
 *   4) 12셀 이상 데이터 표 문서는 88MB PP-OCRv5 Server Det 무손실 승급 (tables 0.922 유지)
 *   5) 20.18MB SNN 좌뇌 VCG 원문자(㉠~㉤, ⓐ~ⓔ)·수치 외과적 이식 + 한국어 단독 자모·선지·<보기> 복원
 */
import { copyFileSync, existsSync, mkdirSync } from "node:fs";
import { homedir } from "node:os";
import { join } from "node:path";
import {
  VcgTruthfulConsensusArbiter,
  cleanBrokenLatexFragments,
  hasMalformedThousandsGrouping,
} from "./biophysConsensus";
import {
  BioPhysSequenceRescorer,
  type OpticalCharSlot,
} from "./biophysSequenceRescorer";
import { encodeGrayscalePng } from "./confidenceCascade";
import { LOCAL_SPECIALIST_CONFIG, SNN_OCR_CONFIG } from "./config";
import {
  normalizeMarkdownTablesAndEscapes,
  removeSinglePageGeometricChrome,
  type PdfBlockWithBbox,
} from "./documentStructureRefiner";
import { applyForeignScriptGuard } from "./foreignScriptGuard";
import {
  decodePngToGrayscale,
  type NativeTwoColumnPlan,
  type RawGrayscaleImage,
  type SnnOcrNativeBridge,
} from "./nativeBridge";
import { restoreKoreanExamAndJamoArtifacts } from "./snnExamJamoRestorer";

interface SpecialistOcrLine {
  readonly text: string;
  readonly box: { readonly x: number; readonly y: number; readonly w: number; readonly h: number };
  readonly confidence: number;
  readonly chars?: readonly OpticalCharSlot[];
}

interface SpecialistOcrPageLines {
  readonly pageNumber: number;
  readonly width: number;
  readonly height: number;
  readonly scale: number;
  readonly deskewAngle: number;
  readonly dewarp?: { readonly cx: number; readonly knots: ReadonlyArray<readonly [number, number]> };
  readonly lines: readonly SpecialistOcrLine[];
}

interface SpecialistParseSuccess {
  readonly success: true;
  readonly markdown: string;
  readonly blocks?: readonly PdfBlockWithBbox[];
  readonly pageImages?: ReadonlyArray<{ readonly data: Uint8Array }>;
  readonly ocrLines?: readonly SpecialistOcrPageLines[];
}

interface SpecialistParseFailure {
  readonly success: false;
  readonly error: string;
}

interface SpecialistModuleApi {
  readonly parse: (
    input: ArrayBuffer | Buffer,
    options?: Record<string, unknown>
  ) => Promise<SpecialistParseSuccess | SpecialistParseFailure>;
}

type SharpChainLike = {
  metadata(): Promise<{ width?: number; height?: number; orientation?: number }>;
  rotate(angle?: number, options?: { background?: string }): SharpChainLike;
  extract(region: { left: number; top: number; width: number; height: number }): SharpChainLike;
  resize(width: number, height: number, opts?: { fit?: "fill" }): SharpChainLike;
  png(): { toBuffer(): Promise<Buffer> };
  greyscale(): {
    raw(): {
      toBuffer(opts: {
        resolveWithObject: true;
      }): Promise<{ data: Buffer; info: { width: number; height: number } }>;
      toBuffer(): Promise<Buffer>;
    };
  };
};

type SharpLikeFn = (input: Buffer) => SharpChainLike;

export interface HybridSpecialistResult {
  readonly ok: boolean;
  readonly markdown: string;
  readonly vcgGraftedCount: number;
  readonly sequenceRescoredCount: number;
  readonly twoColumnReordered: boolean;
  readonly curvilinearDewarped?: boolean;
  readonly examJamoRestoredCount: number;
  readonly snnLineProbes: number;
  readonly foreignRemovedCount: number;
  readonly errorMessage?: string;
}

const SPECIALIST_FILENAMES = [
  "det.onnx",
  "det_server.onnx",
  "rec_korean.onnx",
  "rec_korean.yml",
  "rec_korean_hw.onnx",
  "rec_korean_hw_v1.2.onnx",
  "rec_korean_hw_v1.2.yml",
] as const;

function needsSnnLeftBrainProbe(text: string): boolean {
  if (!text || text.length < 2) return false;
  if (
    /[\u2460-\u2468]/.test(text) &&
    /[가-힣~～]/.test(text) &&
    !/^[\u2460-\u2464]\s/.test(text.trim())
  ) {
    return true;
  }
  if (/(?:윗글|밑줄|<보기>|[가-힣],\s*[~～]\s*[가-힣])/.test(text)) {
    return true;
  }
  if (hasMalformedThousandsGrouping(text) || /[\u314F-\u3163]/.test(text)) {
    return true;
  }
  return false;
}

function cropGrayscaleBox(
  gray: RawGrayscaleImage,
  box: { readonly x: number; readonly y: number; readonly w: number; readonly h: number },
  pad: number
): RawGrayscaleImage | null {
  const x0 = Math.max(0, Math.floor(box.x - pad));
  const y0 = Math.max(0, Math.floor(box.y - pad));
  const x1 = Math.min(gray.width, Math.ceil(box.x + box.w + pad));
  const y1 = Math.min(gray.height, Math.ceil(box.y + box.h + pad));
  const cw = x1 - x0;
  const ch = y1 - y0;
  if (cw < 8 || ch < 8) return null;

  const pixels = new Uint8Array(cw * ch);
  for (let y = 0; y < ch; y++) {
    const srcOff = (y0 + y) * gray.width + x0;
    pixels.set(gray.pixels.subarray(srcOff, srcOff + cw), y * cw);
  }
  return { width: cw, height: ch, pixels };
}

function sanitizeMarkdownPreservingTables(md: string): string {
  const lines = md.split("\n");
  let tableDepth = 0;
  const out: string[] = [];

  for (const line of lines) {
    const opens = (line.match(/<table\b/gi) ?? []).length;
    const closes = (line.match(/<\/table>/gi) ?? []).length;
    if (opens > 0 || tableDepth > 0) {
      out.push(line);
      tableDepth = Math.max(0, tableDepth + opens - closes);
      continue;
    }
    out.push(cleanBrokenLatexFragments(line));
  }
  return out.join("\n");
}

function calcWeightedConf(lines: readonly SpecialistOcrLine[]): number {
  let num = 0;
  let den = 0;
  for (const l of lines) {
    const w = Math.max(1, l.text.trim().length);
    num += l.confidence * w;
    den += w;
  }
  return den > 0 ? num / den : 1.0;
}

export interface LocalSpecialistFormatOptions {
  readonly removeHeaderFooter?: boolean;
  readonly htmlTables?: boolean;
  readonly plainMarkdown?: boolean;
}

function stripEdgePageNumberChrome(md: string): string {
  const blocks = md.split(/\n{2,}/);
  if (blocks.length < 2) return md;
  const pageNumRe = /^[\s#*>-]*[-–—―(\[]?\s*\d{1,4}(?:\s*[/|]\s*\d{1,4})?\s*(?:쪽|페이지|p\.?)?\s*[-–—―)\]]?\s*$/i;
  let start = 0;
  let end = blocks.length;
  if (pageNumRe.test(blocks[0].trim())) start++;
  if (end - start >= 2 && pageNumRe.test(blocks[end - 1].trim())) end--;
  return blocks.slice(start, end).join("\n\n");
}

export class LocalSpecialistHybridAdapter {
  private apiPromise: Promise<SpecialistModuleApi | null> | null = null;
  private sharpFnPromise: Promise<SharpLikeFn | null> | null = null;
  private readonly sequenceRescorer: BioPhysSequenceRescorer;
  private readonly mathWeightsPath: string | null;
  private readonly removeHeaderFooter: boolean;
  private readonly htmlTables: boolean;
  private readonly plainMarkdown: boolean;
  private cacheSeeded = false;

  constructor(
    private readonly bridge: SnnOcrNativeBridge,
    private readonly snnWeightsPath: string,
    private readonly arbiter: VcgTruthfulConsensusArbiter = new VcgTruthfulConsensusArbiter(),
    private readonly koreanMode: boolean = true,
    formatOptions: LocalSpecialistFormatOptions = {}
  ) {
    this.sequenceRescorer = new BioPhysSequenceRescorer();
    this.mathWeightsPath =
      SNN_OCR_CONFIG.MATH_WEIGHTS_CANDIDATES.find((p) => existsSync(p)) ?? null;
    this.removeHeaderFooter = formatOptions.removeHeaderFooter ?? false;
    this.htmlTables = formatOptions.htmlTables ?? true;
    this.plainMarkdown = formatOptions.plainMarkdown ?? true;
  }

  /**
   * 우뇌 텍스트에 원문자 숫자(①~⑨) 앵커가 없던 상태에서 좌뇌가 원문자(㉠~㉤, ⓐ~ⓔ) 공백 삽입을 제안한 경우,
   * 순수 CPU `.snnmath` V1-LIF 스파이킹 분류기로 실제 원형 폐곡선(ringScore)이 존재하는지 광학 검증합니다.
   */
  private hasOpticalCircledEvidenceInCrop(
    crop: RawGrayscaleImage,
    currentLineText: string
  ): boolean {
    const win = Math.min(crop.width, Math.max(16, crop.height));
    if (win < 14) return false;
    // 선지 번호(①~⑤)가 맨 앞에 있는 줄이면 앞쪽 선지 기호 영역을 건너뛰어 본문 내 실제 원문자만 검사
    const skipLeadingChoicePx = /^[\s#]*[\u2460-\u2468]/.test(currentLineText)
      ? Math.min(Math.floor(crop.width * 0.45), Math.round(crop.height * 1.45))
      : 0;
    const step = Math.max(8, Math.floor(win * 0.6));
    let maxChecks = 0;

    for (let x = skipLeadingChoicePx; x + 12 <= crop.width && maxChecks < 64; x += step) {
      const w = Math.min(win, crop.width - x);
      if (w < 12) break;
      const sub = cropGrayscaleBox(crop, { x, y: 0, w, h: crop.height }, 0);
      if (!sub) continue;
      maxChecks++;
      try {
        if (this.mathWeightsPath && existsSync(this.mathWeightsPath)) {
          const pred = this.bridge.classifyMathSymbol(this.mathWeightsPath, sub);
          if (
            pred.ringScore >= 0.52 ||
            (/^[\u3260-\u327F\u24D0-\u24E9]$/.test(pred.label) && pred.probability >= 0.45)
          ) {
            return true;
          }
        } else {
          const feat = this.bridge.extractMathFeatures(sub);
          if (feat.ringScore >= 0.52) {
            return true;
          }
        }
      } catch {
        // 개별 패치 검증 실패 시 다음 슬라이딩 윈도우 계속 확인
      }
    }
    return false;
  }

  private ensureOfflineSpecialistCache(): void {
    if (this.cacheSeeded) return;
    this.cacheSeeded = true;

    try {
      const targetCacheDir = join(homedir(), ".cache", "kordoc", "models", "ppocr");
      let sourceDir: string | null = null;
      for (const cand of LOCAL_SPECIALIST_CONFIG.WEIGHTS_DIR_CANDIDATES) {
        if (cand !== targetCacheDir && existsSync(join(cand, "det.onnx"))) {
          sourceDir = cand;
          break;
        }
      }
      if (!sourceDir) return;

      mkdirSync(targetCacheDir, { recursive: true });
      for (const fname of SPECIALIST_FILENAMES) {
        const srcFile = join(sourceDir, fname);
        const dstFile = join(targetCacheDir, fname);
        if (existsSync(srcFile) && !existsSync(dstFile)) {
          copyFileSync(srcFile, dstFile);
        }
      }
    } catch {
      // 읽기 전용 환경 무시
    }
  }

  private async loadSpecialistApi(): Promise<SpecialistModuleApi | null> {
    if (!this.apiPromise) {
      this.apiPromise = (async () => {
        try {
          this.ensureOfflineSpecialistCache();
          const spec = LOCAL_SPECIALIST_CONFIG.MODULE_SPECIFIER;
          const mod = (await import(spec)) as Partial<SpecialistModuleApi>;
          return typeof mod.parse === "function" ? (mod as SpecialistModuleApi) : null;
        } catch {
          return null;
        }
      })();
    }
    return this.apiPromise;
  }

  private async loadSharpFn(): Promise<SharpLikeFn | null> {
    if (!this.sharpFnPromise) {
      this.sharpFnPromise = (async () => {
        try {
          const sharpSpec = "sharp";
          const mod = (await import(sharpSpec)) as unknown as
            | SharpLikeFn
            | { default?: SharpLikeFn };
          return typeof mod === "function" ? mod : mod.default ?? null;
        } catch {
          return null;
        }
      })();
    }
    return this.sharpFnPromise;
  }

  private async decodeOrientedGrayscale(
    sharpFn: SharpLikeFn | null,
    buf: Buffer,
    fallbackInput?: Uint8Array | RawGrayscaleImage
  ): Promise<RawGrayscaleImage | null> {
    try {
      if (sharpFn) {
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
      if (fallbackInput && !(fallbackInput instanceof Uint8Array)) {
        return fallbackInput;
      }
      if (
        fallbackInput instanceof Uint8Array &&
        fallbackInput.length >= 8 &&
        fallbackInput[0] === 137 &&
        fallbackInput[1] === 80
      ) {
        return decodePngToGrayscale(fallbackInput);
      }
    } catch {
      return null;
    }
    return null;
  }

  /** 단일 이미지/서브 리전에 대해 파싱 + BioPhys Q12 리랭킹 + SNN 좌뇌 VCG 외과적 이식 수행 */
  private async runSingleRegionPipeline(
    api: SpecialistModuleApi,
    sharpFn: SharpLikeFn | null,
    regionBuf: Buffer,
    predecodedGray: RawGrayscaleImage | null,
    allowServerDetTableUpgrade: boolean
  ): Promise<{
    ok: boolean;
    markdown: string;
    blocks?: readonly PdfBlockWithBbox[];
    deskewAngle: number;
    baseConf?: number;
    vcgGrafted: number;
    seqRescored: number;
    snnProbes: number;
    error?: string;
  }> {
    let parsed = await api.parse(regionBuf, {
      ocr: true,
      ocrDet: "mobile",
      htmlTables: this.htmlTables,
      plain: this.plainMarkdown,
      removeHeaderFooter: this.removeHeaderFooter,
      images: false,
      ocrLines: true,
      ocrChars: LOCAL_SPECIALIST_CONFIG.DEFAULT_OCR_CHAR_ALTERNATIVES,
    });

    if (parsed.success === false) {
      return {
        ok: false,
        markdown: "",
        deskewAngle: 0,
        vcgGrafted: 0,
        seqRescored: 0,
        snnProbes: 0,
        error: parsed.error,
      };
    }

    const initLines = parsed.ocrLines?.[0]?.lines ?? [];
    const baseConf = calcWeightedConf(initLines);
    const mCells = (parsed.markdown.match(/<t[dh]\b/gi) ?? []).length;

    if (allowServerDetTableUpgrade && mCells >= 12) {
      const serverDetAvailable = LOCAL_SPECIALIST_CONFIG.WEIGHTS_DIR_CANDIDATES.some((dir) =>
        existsSync(join(dir, "det_server.onnx"))
      );
      if (serverDetAvailable && LOCAL_SPECIALIST_CONFIG.DEFAULT_DETECTOR_VARIANT === "server") {
        const srvParsed = await api.parse(regionBuf, {
          ocr: true,
          ocrDet: "server",
          htmlTables: this.htmlTables,
          plain: this.plainMarkdown,
          removeHeaderFooter: this.removeHeaderFooter,
          images: false,
          ocrLines: true,
          ocrChars: LOCAL_SPECIALIST_CONFIG.DEFAULT_OCR_CHAR_ALTERNATIVES,
        });
        if (srvParsed.success) {
          const sCells = (srvParsed.markdown.match(/<t[dh]\b/gi) ?? []).length;
          const srvLines = srvParsed.ocrLines?.[0]?.lines ?? [];
          const srvConf = calcWeightedConf(srvLines);
          if (
            (sCells > mCells && srvConf >= baseConf - 0.012) ||
            (sCells === mCells && srvConf > baseConf + 0.002)
          ) {
            parsed = srvParsed;
          }
        }
      }
    }

    let markdown = parsed.markdown;
    const pageLines = parsed.ocrLines?.[0];
    const deskewAngle = pageLines?.deskewAngle ?? 0;

    let seqRescored = 0;
    const lineReplacements = new Map<string, string>();
    if (pageLines && this.sequenceRescorer.isReady()) {
      for (const line of pageLines.lines) {
        if (!line.chars || line.chars.length < 3) continue;
        const rescored = this.sequenceRescorer.rescoreLineChars(line.text, line.chars);
        if (rescored.correctedCount > 0 && rescored.text !== line.text && markdown.includes(line.text)) {
          markdown = markdown.replace(line.text, rescored.text);
          lineReplacements.set(line.text, rescored.text);
          seqRescored += rescored.correctedCount;
        }
      }
    }

    let vcgGrafted = 0;
    let snnProbes = 0;
    if (pageLines && pageLines.deskewAngle === 0 && !pageLines.dewarp) {
      const probeTargets = pageLines.lines
        .filter((l) => needsSnnLeftBrainProbe(lineReplacements.get(l.text) ?? l.text))
        .slice(0, LOCAL_SPECIALIST_CONFIG.MAX_SNN_LINE_PROBES_PER_PAGE);

      if (probeTargets.length > 0) {
        let gray = predecodedGray;
        if (!gray || gray.width !== pageLines.width || gray.height !== pageLines.height) {
          if (sharpFn) {
            try {
              const rawG = await sharpFn(regionBuf)
                .rotate()
                .resize(pageLines.width, pageLines.height, { fit: "fill" })
                .greyscale()
                .raw()
                .toBuffer();
              gray = {
                width: pageLines.width,
                height: pageLines.height,
                pixels: new Uint8Array(rawG.buffer, rawG.byteOffset, rawG.byteLength),
              };
            } catch {
              gray = null;
            }
          }
        }

        if (gray) {
          for (const line of probeTargets) {
            const currentLineText = lineReplacements.get(line.text) ?? line.text;
            const crop = cropGrayscaleBox(
              gray,
              line.box,
              LOCAL_SPECIALIST_CONFIG.LINE_CROP_PADDING_PX
            );
            if (!crop) continue;
            snnProbes++;
            try {
              const snnLine = this.bridge.recognizeLine(this.snnWeightsPath, crop);
              if (!snnLine.ok || !snnLine.text) continue;

              const outcome = this.arbiter.arbitrateLine(
                `line:${line.box.x},${line.box.y}`,
                {
                  text: snnLine.text,
                  confidenceMargin: snnLine.confidenceMargin,
                  firingRate: snnLine.firingRate,
                },
                {
                  text: currentLineText,
                  confidence: line.confidence,
                }
              );

              if (
                (outcome.winner === "vcg_symbol_graft" || outcome.winner === "left_snn") &&
                outcome.text !== currentLineText &&
                currentLineText.trim().length >= 2 &&
                markdown.includes(currentLineText)
              ) {
                const hadCircledAnchorInRight = /[\u2460-\u2468]/.test(
                  currentLineText.replace(/^[\s#]*[\u2460-\u2468]/, "")
                );
                if (
                  outcome.winner === "vcg_symbol_graft" &&
                  !hadCircledAnchorInRight &&
                  !this.hasOpticalCircledEvidenceInCrop(crop, currentLineText)
                ) {
                  continue;
                }
                markdown = markdown.replace(currentLineText, outcome.text);
                vcgGrafted++;
              }
            } catch {
              // 개별 크롭 예외 무시
            }
          }
        }
      }
    }

    return {
      ok: true,
      markdown,
      blocks: parsed.blocks,
      deskewAngle,
      baseConf,
      vcgGrafted,
      seqRescored,
      snnProbes,
    };
  }

  /**
   * PDF 입력에서 글꼴 윤곽선화(Outlined)·ToUnicode 누락·90도 회전 스캔으로 텍스트가 유실된 페이지를
   * Rust Retina 스파이크 밀도 대조 후 래스터 PNG 시각 OCR(+90/270도 회전 복원)로 자동 구출합니다.
   */
  private async rescueUnderExtractedOrRotatedPdf(
    api: SpecialistModuleApi,
    sharpFn: SharpLikeFn | null,
    pdfBuf: Buffer,
    currentMarkdown: string
  ): Promise<{
    rescued: boolean;
    markdown: string;
    vcgGrafted: number;
    seqRescored: number;
    snnProbes: number;
  }> {
    const plain = currentMarkdown.replace(/<[^>]+>/g, " ");
    const alnumCount = (plain.match(/[A-Za-z0-9가-힣]/g) ?? []).length;
    const hangulCount = (plain.match(/[가-힣]/g) ?? []).length;
    const bulletCircles = (plain.match(/[○●◎◇◆□■△▲▽▼ㆍ·➀➁➂➃➄①②③④⑤]/g) ?? []).length;

    const looksUnderExtracted = this.koreanMode
      ? alnumCount < 110 ||
        (hangulCount < 30 && alnumCount < 260) ||
        bulletCircles > Math.max(10, alnumCount * 0.45)
      : alnumCount < 40;

    if (!looksUnderExtracted) {
      return { rescued: false, markdown: currentMarkdown, vcgGrafted: 0, seqRescored: 0, snnProbes: 0 };
    }

    try {
      const imgParsed = await api.parse(pdfBuf, {
        pages: [1],
        ocr: false,
        pageImages: "png",
        images: false,
      });
      if (
        imgParsed.success === false ||
        !imgParsed.pageImages ||
        imgParsed.pageImages.length === 0
      ) {
        return { rescued: false, markdown: currentMarkdown, vcgGrafted: 0, seqRescored: 0, snnProbes: 0 };
      }

      const rawPng = imgParsed.pageImages[0].data;
      const pngBuf = Buffer.from(rawPng.buffer, rawPng.byteOffset, rawPng.byteLength);
      const pageGray = await this.decodeOrientedGrayscale(sharpFn, pngBuf, rawPng);

      // Rust Retina로 실제 종이 위 잉크 활성 타일 수 확인 (진짜 백지 문서는 불필요한 OCR 생략)
      if (pageGray) {
        const layout = this.bridge.analyzeLayout(pageGray);
        if (layout.retina.activeTiles < 18) {
          return { rescued: false, markdown: currentMarkdown, vcgGrafted: 0, seqRescored: 0, snnProbes: 0 };
        }
      }

      let bestRes = await this.runSingleRegionPipeline(api, sharpFn, pngBuf, pageGray, true);

      // 90도 / 270도 회전된 가로형 스캔 표(낮은 OCR 신뢰도 < 0.72) 자동 방향 복원
      if (sharpFn && bestRes.ok && (bestRes.baseConf ?? 1) < 0.72) {
        for (const deg of [90, 270] as const) {
          const rotBuf = await sharpFn(pngBuf).rotate(deg).png().toBuffer();
          const rotRes = await this.runSingleRegionPipeline(api, sharpFn, rotBuf, null, false);
          if (
            rotRes.ok &&
            (rotRes.baseConf ?? 0) > (bestRes.baseConf ?? 0) + 0.08
          ) {
            bestRes = rotRes;
          }
        }
      }

      if (!bestRes.ok) {
        return { rescued: false, markdown: currentMarkdown, vcgGrafted: 0, seqRescored: 0, snnProbes: 0 };
      }

      const newPlain = bestRes.markdown.replace(/<[^>]+>/g, " ");
      const newAlnum = (newPlain.match(/[A-Za-z0-9가-힣]/g) ?? []).length;
      const newHangul = (newPlain.match(/[가-힣]/g) ?? []).length;

      if (
        newAlnum > Math.max(alnumCount + 35, alnumCount * 1.35) ||
        (this.koreanMode && hangulCount < 25 && newHangul >= 45)
      ) {
        return {
          rescued: true,
          markdown: bestRes.markdown,
          vcgGrafted: bestRes.vcgGrafted,
          seqRescored: bestRes.seqRescored,
          snnProbes: bestRes.snnProbes,
        };
      }
    } catch {
      // 래스터 복원 예외 시 기존 파싱 결과 유지
    }

    return { rescued: false, markdown: currentMarkdown, vcgGrafted: 0, seqRescored: 0, snnProbes: 0 };
  }

  /** Rust 2단 분할 계획에 따라 [상단 헤더 -> 좌측 단 -> 우측 단 -> 하단 바닥글] 서브 이미지 순차 인식 */
  private async executeTwoColumnSplitRecognition(
    api: SpecialistModuleApi,
    sharpFn: SharpLikeFn,
    orientedSourceBuf: Buffer,
    imgW: number,
    imgH: number,
    plan: NativeTwoColumnPlan
  ): Promise<{
    markdown: string;
    vcgGrafted: number;
    seqRescored: number;
    snnProbes: number;
  }> {
    const regions: Array<{ left: number; top: number; width: number; height: number }> = [];
    if (plan.hasTopHeader && plan.yTop >= 24) {
      regions.push({ left: 0, top: 0, width: imgW, height: plan.yTop });
    }
    regions.push({
      left: 0,
      top: plan.yTop,
      width: plan.xLeftEnd,
      height: Math.max(16, plan.yBottom - plan.yTop),
    });
    regions.push({
      left: plan.xRightStart,
      top: plan.yTop,
      width: Math.max(16, imgW - plan.xRightStart),
      height: Math.max(16, plan.yBottom - plan.yTop),
    });
    if (plan.hasBottomFooter && imgH - plan.yBottom >= 20) {
      regions.push({ left: 0, top: plan.yBottom, width: imgW, height: imgH - plan.yBottom });
    }

    const parts: string[] = [];
    let vcgGrafted = 0;
    let seqRescored = 0;
    let snnProbes = 0;

    for (const reg of regions) {
      const subPng = await sharpFn(orientedSourceBuf).rotate().extract(reg).png().toBuffer();
      const subRes = await this.runSingleRegionPipeline(api, sharpFn, subPng, null, false);
      if (subRes.ok && subRes.markdown.trim().length > 0) {
        parts.push(subRes.markdown.trim());
        vcgGrafted += subRes.vcgGrafted;
        seqRescored += subRes.seqRescored;
        snnProbes += subRes.snnProbes;
      }
    }

    return {
      markdown: parts.join("\n\n"),
      vcgGrafted,
      seqRescored,
      snnProbes,
    };
  }

  public async isAvailable(): Promise<boolean> {
    const api = await this.loadSpecialistApi();
    return api !== null;
  }

  public async recognizeHybridDocument(
    imageInput: Uint8Array | RawGrayscaleImage
  ): Promise<HybridSpecialistResult> {
    try {
      const api = await this.loadSpecialistApi();
      if (!api) {
        return {
          ok: false,
          markdown: "",
          vcgGraftedCount: 0,
          sequenceRescoredCount: 0,
          twoColumnReordered: false,
          examJamoRestoredCount: 0,
          snnLineProbes: 0,
          foreignRemovedCount: 0,
          errorMessage: "로컬 2D ONNX 스페셜리스트 모듈을 불러올 수 없습니다.",
        };
      }

      const sharpFn = await this.loadSharpFn();
      const rawBytes =
        imageInput instanceof Uint8Array
          ? imageInput
          : encodeGrayscalePng(imageInput.pixels, imageInput.width, imageInput.height);
      const inputBuf = Buffer.from(rawBytes.buffer, rawBytes.byteOffset, rawBytes.byteLength);

      const fullGray = await this.decodeOrientedGrayscale(sharpFn, inputBuf, imageInput);
      const initTwoColPlan = fullGray ? this.bridge.detectTwoColumn(fullGray) : null;

      let markdown = "";
      let pdfBlocks: readonly PdfBlockWithBbox[] | undefined;
      let vcgGraftedCount = 0;
      let sequenceRescoredCount = 0;
      let snnLineProbes = 0;
      let twoColumnReordered = false;
      let curvilinearDewarped = false;
      const isPdfBuffer =
        inputBuf.length >= 5 &&
        inputBuf[0] === 0x25 &&
        inputBuf[1] === 0x50 &&
        inputBuf[2] === 0x44 &&
        inputBuf[3] === 0x46;

      // 케이스 A: 수직 구분선이 명확한 2단 시험지/공문(ruled_divider)은 즉시 물리 2단 분해 추론
      if (sharpFn && fullGray && initTwoColPlan?.isTwoColumn && initTwoColPlan.splitMode === "ruled_divider") {
        const splitRes = await this.executeTwoColumnSplitRecognition(
          api,
          sharpFn,
          inputBuf,
          fullGray.width,
          fullGray.height,
          initTwoColPlan
        );
        markdown = splitRes.markdown;
        vcgGraftedCount = splitRes.vcgGrafted;
        sequenceRescoredCount = splitRes.seqRescored;
        snnLineProbes = splitRes.snnProbes;
        twoColumnReordered = true;
      } else {
        // 케이스 B: 1차 전폭 추론 후, 곡면 문서(dewarp_grid.rs)·여백 협곡·기울어진 2단 촬영본 검증
        let singleRes = await this.runSingleRegionPipeline(api, sharpFn, inputBuf, fullGray, true);
        if (!singleRes.ok) {
          return {
            ok: false,
            markdown: "",
            vcgGraftedCount: 0,
            sequenceRescoredCount: 0,
            twoColumnReordered: false,
            curvilinearDewarped: false,
            examJamoRestoredCount: 0,
            snnLineProbes: 0,
            foreignRemovedCount: 0,
            errorMessage: singleRes.error,
          };
        }

        // B-0: 순수 CPU Rust 곡면 문서 메쉬 평탄화 (평면 스캔본/표는 1.5ms 내 자동 스킵, 실제 휜 촬영본만 비교 채택)
        if (fullGray && !initTwoColPlan?.isTwoColumn) {
          try {
            const dewarpOut = this.bridge.dewarpImage(fullGray);
            if (dewarpOut.applied) {
              const dewarpedPngBytes = encodeGrayscalePng(
                dewarpOut.image.pixels,
                dewarpOut.image.width,
                dewarpOut.image.height
              );
              const dewarpedBuf = Buffer.from(
                dewarpedPngBytes.buffer,
                dewarpedPngBytes.byteOffset,
                dewarpedPngBytes.byteLength
              );
              const dewarpSingle = await this.runSingleRegionPipeline(
                api,
                sharpFn,
                dewarpedBuf,
                dewarpOut.image,
                true
              );
              if (
                dewarpSingle.ok &&
                (dewarpSingle.baseConf ?? 0) >= (singleRes.baseConf ?? 0) + 0.004 &&
                dewarpSingle.markdown.trim().length >= singleRes.markdown.trim().length * 0.96
              ) {
                singleRes = dewarpSingle;
                curvilinearDewarped = true;
              }
            }
          } catch {
            // 곡면 보정 예외 시 원본 1차 결과 안전 유지
          }
        }

        markdown = singleRes.markdown;
        pdfBlocks = singleRes.blocks;
        vcgGraftedCount = singleRes.vcgGrafted;
        sequenceRescoredCount = singleRes.seqRescored;
        snnLineProbes = singleRes.snnProbes;

        // PDF 윤곽선(Outlined) 폰트 누락 또는 90도 회전 스캔 문서 자동 래스터 복원
        if (isPdfBuffer) {
          const pdfRescue = await this.rescueUnderExtractedOrRotatedPdf(
            api,
            sharpFn,
            inputBuf,
            markdown
          );
          if (pdfRescue.rescued) {
            markdown = pdfRescue.markdown;
            pdfBlocks = undefined;
            vcgGraftedCount += pdfRescue.vcgGrafted;
            sequenceRescoredCount += pdfRescue.seqRescored;
            snnLineProbes += pdfRescue.snnProbes;
          }
        }

        const tabCount = (markdown.match(/\t/g) ?? []).length;
        const mCells = (markdown.match(/<t[dh]\b/gi) ?? []).length;
        const looksLikeExamOrMultiColProse =
          tabCount >= 1 || /(?:\[\d{5}-\d{4}\]|옳은 것|옳지 않은|적절한 것|<보기>|5지선다형)/.test(markdown);

        // B-1: 구분선 없는 여백 협곡이 검출되었고 순수 무테두리 통계표가 아닌 실제 2단 문서인 경우 물리 분할 재추론
        if (
          sharpFn &&
          fullGray &&
          initTwoColPlan?.isTwoColumn &&
          initTwoColPlan.splitMode === "whitespace_canyon" &&
          (looksLikeExamOrMultiColProse || mCells < 12)
        ) {
          const splitRes = await this.executeTwoColumnSplitRecognition(
            api,
            sharpFn,
            inputBuf,
            fullGray.width,
            fullGray.height,
            initTwoColPlan
          );
          if (splitRes.markdown.trim().length > 0) {
            markdown = splitRes.markdown;
            vcgGraftedCount = splitRes.vcgGrafted;
            sequenceRescoredCount = splitRes.seqRescored;
            snnLineProbes = splitRes.snnProbes;
            twoColumnReordered = true;
          }
        } else if (
          // B-2: 카메라 기울기(deskewAngle) 때문에 1차에 협곡이 가려졌던 2단 촬영본을 수평 정렬 후 Rust 2단 재검출
          sharpFn &&
          Math.abs(singleRes.deskewAngle) >= 0.35 &&
          looksLikeExamOrMultiColProse &&
          tabCount >= 2
        ) {
          try {
            const deskewedPng = await sharpFn(inputBuf)
              .rotate()
              .rotate(-singleRes.deskewAngle, { background: "#ffffff" })
              .png()
              .toBuffer();
            const deskewGray = await this.decodeOrientedGrayscale(sharpFn, deskewedPng);
            if (deskewGray) {
              const deskewPlan = this.bridge.detectTwoColumn(deskewGray);
              if (deskewPlan.isTwoColumn) {
                const splitRes = await this.executeTwoColumnSplitRecognition(
                  api,
                  sharpFn,
                  deskewedPng,
                  deskewGray.width,
                  deskewGray.height,
                  deskewPlan
                );
                if (splitRes.markdown.trim().length > 0) {
                  markdown = splitRes.markdown;
                  vcgGraftedCount = splitRes.vcgGrafted;
                  sequenceRescoredCount = splitRes.seqRescored;
                  snnLineProbes = splitRes.snnProbes;
                  twoColumnReordered = true;
                }
              }
            }
          } catch {
            // 기울기 재분할 예외 시 1차 결과 안전 유지
          }
        }
      }

      const examRestored = this.koreanMode
        ? restoreKoreanExamAndJamoArtifacts(markdown)
        : { text: markdown, restoredCount: 0 };
      const sanitized = sanitizeMarkdownPreservingTables(examRestored.text);
      const structureNormalized = this.removeHeaderFooter
        ? normalizeMarkdownTablesAndEscapes(
            removeSinglePageGeometricChrome(sanitized, pdfBlocks),
            true
          )
        : sanitized;
      const hfCleaned = this.removeHeaderFooter
        ? stripEdgePageNumberChrome(structureNormalized)
        : structureNormalized;
      const guarded = applyForeignScriptGuard(hfCleaned, this.koreanMode, true);

      return {
        ok: true,
        markdown: guarded.cleanedText,
        vcgGraftedCount,
        sequenceRescoredCount,
        twoColumnReordered,
        curvilinearDewarped,
        examJamoRestoredCount: examRestored.restoredCount,
        snnLineProbes,
        foreignRemovedCount: guarded.foreignRemovedCount,
      };
    } catch (err) {
      return {
        ok: false,
        markdown: "",
        vcgGraftedCount: 0,
        sequenceRescoredCount: 0,
        twoColumnReordered: false,
        examJamoRestoredCount: 0,
        snnLineProbes: 0,
        foreignRemovedCount: 0,
        errorMessage: `하이브리드 로컬 추론 중 오류가 발생했습니다: ${
          err instanceof Error ? err.message : String(err)
        }`,
      };
    }
  }
}
