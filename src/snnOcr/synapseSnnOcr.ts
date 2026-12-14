/**
 * Synapse SNN-OCR 통합 파사드 (Stage 4 BioPhys x SNN x Local 2D Specialist 하이브리드 지원)
 * - Retina 스파이크 여백 프루닝 -> 능동 추론(Active Inference EFE) 게이트
 * - 고마진 단순 인쇄면은 20.18MB SNN 단독 초고속 처리, 필기체/복합표/기울임 문서는 로컬 2D 스페셜리스트 + SNN VCG 진실 합의 수행
 * - 외국어 환각 차단(NFKC) -> 막전위 불확실성 기반 선택적 캐스케이드 & STDP 캐시
 * - OpticOcrEngineFn 플러그인 규격 완벽 호환
 */
import { existsSync } from "node:fs";
import type { OpticOcrEngineFn } from "../ocr";
import {
  ActiveInferenceEpistemicGate,
  CausalGraveyardStore,
  VcgTruthfulConsensusArbiter,
} from "./biophysConsensus";
import { ConfidenceCascadeResolver, type PatchResolveCandidate } from "./confidenceCascade";
import { SNN_OCR_CONFIG } from "./config";
import { applyForeignScriptGuard } from "./foreignScriptGuard";
import { serializeTableToHtml, type TableBBox } from "./htmlTableSerializer";
import { LocalSpecialistHybridAdapter } from "./localSpecialistAdapter";
import {
  SnnOcrNativeBridge,
  decodePngToGrayscale,
  type NativeLayoutOutput,
  type NativeLineOutput,
  type NativeRetinaStats,
  type RawGrayscaleImage,
} from "./nativeBridge";

export type SnnOcrImageInput = RawGrayscaleImage | Uint8Array;
export type SnnOcrHybridMode = "snn_only" | "biophys_hybrid";

export interface SnnOcrEngineOptions {
  readonly libraryPath?: string;
  readonly weightsPath?: string;
  readonly koreanDocumentMode?: boolean;
  readonly headingFormat?: "markdown" | "html";
  readonly removeHeaderFooter?: boolean;
  readonly htmlTables?: boolean;
  readonly plainMarkdown?: boolean;
  readonly confidenceMarginThreshold?: number;
  readonly maxEscalationRatio?: number;
  /** 추론 모드: 순수 SNN 단독("snn_only") 또는 BioPhys x 로컬 2D 스페셜리스트 하이브리드("biophys_hybrid") */
  readonly hybridMode?: SnnOcrHybridMode;
  /** 저신뢰 영역에 대해서만 선택적으로 호출할 외부 VLM/OCR 폴백 엔진 */
  readonly fallbackOcrEngine?: OpticOcrEngineFn;
}

export interface SnnOcrBlockResult {
  readonly order: number;
  readonly kind: "h1" | "h2" | "p" | "table";
  readonly text: string;
  readonly html: string;
  readonly confidenceMargin: number;
  readonly firingRate: number;
  readonly source:
    | "local_snn"
    | "stdp_cache"
    | "vlm_escalated"
    | "local_specialist_consensus"
    | "local_fallback";
  readonly bbox: TableBBox;
}

export interface SnnOcrPageResult {
  readonly ok: boolean;
  readonly fullText: string;
  readonly retina: NativeRetinaStats;
  readonly blocks: readonly SnnOcrBlockResult[];
  readonly tablesHtml: readonly string[];
  readonly foreignRemovedCount: number;
  readonly escalatedCount: number;
  readonly stdpCacheHits: number;
  readonly vcgGraftedCount?: number;
  readonly sequenceRescoredCount?: number;
  readonly twoColumnReordered?: boolean;
  readonly durationMs: number;
}

function isRawGrayscaleImage(input: SnnOcrImageInput): input is RawGrayscaleImage {
  return (
    typeof input === "object" &&
    !(input instanceof Uint8Array) &&
    "pixels" in input &&
    "width" in input &&
    "height" in input
  );
}

function isPngSignature(bytes: Uint8Array): boolean {
  return (
    bytes.length >= 8 &&
    bytes[0] === 137 &&
    bytes[1] === 80 &&
    bytes[2] === 78 &&
    bytes[3] === 71
  );
}

export class SynapseSnnOcrEngine {
  private readonly bridge: SnnOcrNativeBridge;
  private readonly weightsPath: string;
  private readonly koreanMode: boolean;
  private readonly headingFormat: "markdown" | "html";
  private readonly hybridMode: SnnOcrHybridMode;
  private readonly cascade: ConfidenceCascadeResolver;
  private readonly graveyard: CausalGraveyardStore;
  private readonly epistemicGate: ActiveInferenceEpistemicGate;
  private readonly vcgArbiter: VcgTruthfulConsensusArbiter;
  private readonly specialistAdapter: LocalSpecialistHybridAdapter;
  private readonly fallbackEngine?: OpticOcrEngineFn;

  constructor(options: SnnOcrEngineOptions = {}) {
    this.bridge = new SnnOcrNativeBridge(options.libraryPath);
    this.weightsPath = this.resolveWeightsPath(options.weightsPath);
    this.koreanMode = options.koreanDocumentMode ?? true;
    this.headingFormat = options.headingFormat ?? "markdown";
    this.hybridMode = options.hybridMode ?? "snn_only";
    this.cascade = new ConfidenceCascadeResolver(
      options.confidenceMarginThreshold ?? SNN_OCR_CONFIG.DEFAULT_CONFIDENCE_MARGIN_THRESHOLD,
      options.maxEscalationRatio ?? SNN_OCR_CONFIG.DEFAULT_MAX_ESCALATION_RATIO
    );
    this.graveyard = new CausalGraveyardStore();
    this.epistemicGate = new ActiveInferenceEpistemicGate(this.graveyard);
    this.vcgArbiter = new VcgTruthfulConsensusArbiter(this.graveyard, this.cascade.wal);
    this.specialistAdapter = new LocalSpecialistHybridAdapter(
      this.bridge,
      this.weightsPath,
      this.vcgArbiter,
      this.koreanMode,
      {
        removeHeaderFooter: options.removeHeaderFooter ?? false,
        htmlTables: options.htmlTables ?? true,
        plainMarkdown: options.plainMarkdown ?? true,
      }
    );
    this.fallbackEngine = options.fallbackOcrEngine;
  }

  private resolveWeightsPath(customPath?: string): string {
    if (customPath) {
      if (!existsSync(customPath)) {
        throw new Error(
          `[SynapseSnnOcrEngine] 지정한 SNN 가중치 파일을 찾을 수 없습니다: ${customPath}`
        );
      }
      return customPath;
    }
    for (const cand of SNN_OCR_CONFIG.WEIGHTS_CANDIDATES) {
      if (existsSync(cand)) {
        return cand;
      }
    }
    throw new Error(
      "[SynapseSnnOcrEngine] 학습된 .snnbin 가중치 파일(synapse_ko_snn_v1.snnbin)을 찾을 수 없습니다."
    );
  }

  public getStdpCacheSize(): number {
    return this.cascade.getStdpCacheSize();
  }

  public getVcgArbiter(): VcgTruthfulConsensusArbiter {
    return this.vcgArbiter;
  }

  private normalizeImage(input: SnnOcrImageInput): RawGrayscaleImage {
    if (isRawGrayscaleImage(input)) {
      return input;
    }
    return decodePngToGrayscale(input);
  }

  /**
   * Retina 여백 프루닝, V1 표 격자 검출, 다단 읽기 순서만 초고속 분석
   */
  public analyzeLayout(input: SnnOcrImageInput): NativeLayoutOutput {
    const img = this.normalizeImage(input);
    return this.bridge.analyzeLayout(img);
  }

  /**
   * 단일 텍스트 라인 이미지 직접 인식
   */
  public recognizeLine(input: SnnOcrImageInput): NativeLineOutput {
    const img = this.normalizeImage(input);
    const raw = this.bridge.recognizeLine(this.weightsPath, img);
    const guard = applyForeignScriptGuard(raw.text, this.koreanMode);
    return {
      ...raw,
      text: guard.cleanedText,
    };
  }

  /**
   * BioPhys 능동 추론(EFE) + 로컬 2D 스페셜리스트 + 20.18MB SNN VCG 진실 합의 통합 페이지 추론
   * (JPEG/WebP/TIFF 원본 바이트도 직접 수용하며, 백지 페이지는 Retina 스파이크 게이트가 0.2ms 내 즉시 스킵)
   */
  public async recognizePageHybrid(input: SnnOcrImageInput): Promise<SnnOcrPageResult> {
    const t0 = performance.now();

    // PNG 또는 RawGrayscaleImage인 경우 Retina 여백 게이트(2ms)를 먼저 평가 (팔레트/1비트 PNG는 sharp 스페셜리스트로 안전 위임)
    const canDecodeNatively = isRawGrayscaleImage(input) || isPngSignature(input);
    let nativeGray: RawGrayscaleImage | null = null;
    let nativeLayout: NativeLayoutOutput | null = null;

    if (canDecodeNatively) {
      try {
        nativeGray = this.normalizeImage(input);
        nativeLayout = this.bridge.analyzeLayout(nativeGray);
        if (nativeLayout.retina.activeTiles === 0) {
          return {
            ok: true,
            fullText: "",
            retina: nativeLayout.retina,
            blocks: [],
            tablesHtml: [],
            foreignRemovedCount: 0,
            escalatedCount: 0,
            stdpCacheHits: 0,
            vcgGraftedCount: 0,
            durationMs: Number((performance.now() - t0).toFixed(3)),
          };
        }
      } catch {
        nativeGray = null;
        nativeLayout = null;
      }
    }

    // 단순 1~3줄 단문이고 표가 없는 페이지에 한해 SNN 초고속 Fast-Path 평가
    let snnResult: SnnOcrPageResult | null = null;
    if (
      nativeGray &&
      nativeLayout &&
      nativeLayout.tables.length === 0 &&
      nativeLayout.blocks.length > 0 &&
      nativeLayout.blocks.length <= 3
    ) {
      snnResult = await this.recognizePagePureSnn(nativeGray, this.fallbackEngine, t0);
      const margins = snnResult.blocks.map((b) => b.confidenceMargin);
      const meanMargin = margins.reduce((a, b) => a + b, 0) / margins.length;
      const minMargin = Math.min(...margins);
      const gate = this.epistemicGate.evaluatePageRouting({
        activeTiles: snnResult.retina.activeTiles,
        meanMargin,
        minMargin,
        blockTexts: snnResult.blocks.map((b) => b.text),
        tableCount: 0,
      });
      if (gate.usePureSnnFastPath) {
        return snnResult;
      }
    }

    const hybridRes = await this.specialistAdapter.recognizeHybridDocument(input);
    if (!hybridRes.ok) {
      if (snnResult) {
        return snnResult;
      }
      if (nativeGray) {
        return this.recognizePagePureSnn(nativeGray, this.fallbackEngine, t0);
      }
      throw new Error(
        hybridRes.errorMessage ?? "[SynapseSnnOcrEngine] 하이브리드 문서 인식에 실패했습니다."
      );
    }

    let finalMarkdown = hybridRes.markdown;
    const extractedTables = finalMarkdown.match(/<table\b[\s\S]*?<\/table>/gi) ?? [];

    // SNN V1.5 병합 표 구조 구제: 우뇌가 표를 놓쳤으나 좌뇌 V1.5가 명확한 다행·다열 병합 표를 검출한 경우에만 SNN 표 복원
    if (
      extractedTables.length === 0 &&
      nativeGray &&
      nativeLayout &&
      nativeLayout.tables.length > 0 &&
      finalMarkdown.length < 60
    ) {
      snnResult = snnResult ?? (await this.recognizePagePureSnn(nativeGray, this.fallbackEngine, t0));
      if (snnResult.tablesHtml.length > 0) {
        finalMarkdown = [finalMarkdown, ...snnResult.tablesHtml].filter(Boolean).join("\n\n");
      }
    }

    const retinaStats: NativeRetinaStats = nativeLayout?.retina ?? {
      totalTiles: 1,
      activeTiles: finalMarkdown.length > 0 ? 1 : 0,
      skippedTiles: finalMarkdown.length > 0 ? 0 : 1,
      tileSparsity: finalMarkdown.length > 0 ? 0 : 1,
      pixelSparsity: finalMarkdown.length > 0 ? 0.85 : 1,
    };

    return {
      ok: true,
      fullText: finalMarkdown,
      retina: retinaStats,
      blocks: [
        {
          order: 0,
          kind: extractedTables.length > 0 && finalMarkdown.trim().startsWith("<table") ? "table" : "p",
          text: finalMarkdown,
          html: finalMarkdown,
          confidenceMargin: 3.5,
          firingRate: 0.12,
          source: "local_specialist_consensus",
          bbox: { x: 0, y: 0, width: 0, height: 0 },
        },
      ],
      tablesHtml: extractedTables,
      foreignRemovedCount:
        (snnResult?.foreignRemovedCount ?? 0) + hybridRes.foreignRemovedCount,
      escalatedCount: hybridRes.snnLineProbes,
      stdpCacheHits: 0,
      vcgGraftedCount: hybridRes.vcgGraftedCount,
      sequenceRescoredCount: hybridRes.sequenceRescoredCount,
      twoColumnReordered: hybridRes.twoColumnReordered,
      durationMs: Number((performance.now() - t0).toFixed(3)),
    };
  }

  /**
   * 전체 문서 이미지 SNN-OCR 실행 (설정된 hybridMode에 따라 순수 SNN 또는 BioPhys 하이브리드 구동)
   */
  public async recognizePage(
    input: SnnOcrImageInput,
    overrideFallbackEngine?: OpticOcrEngineFn
  ): Promise<SnnOcrPageResult> {
    if (this.hybridMode === "biophys_hybrid" && !overrideFallbackEngine) {
      return this.recognizePageHybrid(input);
    }
    const t0 = performance.now();
    const img = this.normalizeImage(input);
    return this.recognizePagePureSnn(img, overrideFallbackEngine ?? this.fallbackEngine, t0);
  }

  private async recognizePagePureSnn(
    img: RawGrayscaleImage,
    activeFallbackEngine: OpticOcrEngineFn | undefined,
    t0: number
  ): Promise<SnnOcrPageResult> {
    const nativeRes = this.bridge.recognizePage(this.weightsPath, img);

    let foreignRemovedCount = 0;
    const candidates: PatchResolveCandidate[] = [];

    for (const blk of nativeRes.blocks) {
      if (blk.tableIndex !== null) continue;
      const g = applyForeignScriptGuard(blk.text ?? "", this.koreanMode);
      foreignRemovedCount += g.foreignRemovedCount;
      candidates.push({
        id: `blk:${blk.order}`,
        bbox: blk.bbox,
        localText: g.cleanedText,
        confidenceMargin: blk.confidenceMargin ?? 0,
      });
    }

    for (let ti = 0; ti < nativeRes.tables.length; ti++) {
      const tbl = nativeRes.tables[ti];
      for (const cell of tbl.cells) {
        const g = applyForeignScriptGuard(cell.text ?? "", this.koreanMode);
        foreignRemovedCount += g.foreignRemovedCount;
        candidates.push({
          id: `tbl:${ti}:r${cell.row}:c${cell.col}`,
          bbox: cell.bbox,
          localText: g.cleanedText,
          confidenceMargin: cell.confidenceMargin ?? 0,
        });
      }
    }

    const resolvedMap = await this.cascade.resolveCandidates(
      img.pixels,
      img.width,
      img.height,
      candidates,
      activeFallbackEngine
    );

    let escalatedCount = 0;
    let stdpCacheHits = 0;
    for (const r of resolvedMap.values()) {
      if (r.escalated) escalatedCount++;
      if (r.stdpCacheHit) stdpCacheHits++;
    }

    const tablesHtml: string[] = nativeRes.tables.map((tbl, ti) =>
      serializeTableToHtml(
        {
          rows: tbl.rows,
          cols: tbl.cols,
          bbox: tbl.bbox,
          cells: tbl.cells.map((cell) => {
            const resolved = resolvedMap.get(`tbl:${ti}:r${cell.row}:c${cell.col}`);
            const guard = applyForeignScriptGuard(
              resolved?.text ?? cell.text ?? "",
              this.koreanMode
            );
            if (resolved?.escalated) foreignRemovedCount += guard.foreignRemovedCount;
            return {
              row: cell.row,
              col: cell.col,
              rowspan: cell.rowspan,
              colspan: cell.colspan,
              isHeader: cell.isHeader,
              text: guard.cleanedText,
              bbox: cell.bbox,
            };
          }),
        },
        { border: SNN_OCR_CONFIG.DEFAULT_HTML_TABLE_BORDER }
      )
    );

    const blocks: SnnOcrBlockResult[] = [];
    const outputChunks: string[] = [];

    for (const blk of nativeRes.blocks) {
      if (blk.tableIndex !== null) {
        const html = tablesHtml[blk.tableIndex] ?? "";
        blocks.push({
          order: blk.order,
          kind: "table",
          text: html,
          html,
          confidenceMargin: 1.0,
          firingRate: 0.0,
          source: "local_snn",
          bbox: blk.bbox,
        });
        if (html) outputChunks.push(html);
        continue;
      }

      const resolved = resolvedMap.get(`blk:${blk.order}`);
      const guard = applyForeignScriptGuard(resolved?.text ?? blk.text ?? "", this.koreanMode);
      const text = guard.cleanedText;
      const html =
        blk.kind === "h1"
          ? `<h1>${text}</h1>`
          : blk.kind === "h2"
            ? `<h2>${text}</h2>`
            : text;

      blocks.push({
        order: blk.order,
        kind: blk.kind,
        text,
        html,
        confidenceMargin: blk.confidenceMargin ?? 0,
        firingRate: blk.firingRate ?? 0,
        source: resolved?.source ?? "local_snn",
        bbox: blk.bbox,
      });

      if (text) {
        outputChunks.push(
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
      ok: true,
      fullText: outputChunks.join("\n"),
      retina: nativeRes.retina,
      blocks,
      tablesHtml,
      foreignRemovedCount,
      escalatedCount,
      stdpCacheHits,
      durationMs: Number((performance.now() - t0).toFixed(3)),
    };
  }

  /**
   * 기존 optic/src/ocr.ts 의 OpticOcrEngineFn 플러그인 규격에 바로 꽂아 쓰는 어댑터 반환
   */
  public asOpticOcrEngine(): OpticOcrEngineFn {
    return async ({ mimeType, bytes }) => {
      if (this.hybridMode === "biophys_hybrid") {
        const res = await this.recognizePageHybrid(bytes);
        return res.fullText;
      }
      if (!mimeType.toLowerCase().includes("png")) {
        throw new Error(
          `[SynapseSnnOcrEngine] 순수 SNN 모드는 image/png 입력을 지원합니다 (수신: ${mimeType}). 하이브리드 모드를 사용하면 JPEG/WebP/TIFF도 처리됩니다.`
        );
      }
      const res = await this.recognizePage(bytes);
      return res.fullText;
    };
  }
}
