/**
 * KoOCR 스타일 5대 카테고리 x 25페이지 한국어 복합 문서 벤치마크 실행기
 * - 로컬 SynapseSnnOcrEngine (비용 $0, 외부 API 호출 0회) 실측
 * - 카테고리별/전체 1-CER, 병합 표 구조·셀 정확도, 레이아웃 순서 점수, 지연시간, 희소성, 신뢰도 게이트 통계 산출
 */
import { readFileSync, writeFileSync } from "node:fs";
import { SNN_OCR_CONFIG, SynapseSnnOcrEngine, SynapseSnnV2Engine } from "../src/snnOcr";

const MANIFEST_PATH = "D:/synapse/optic/benchmarks/koocr_suite/manifest.json";
const REPORT_PATH = "D:/synapse/optic/benchmarks/koocr_style_report.json";

interface ExpectedCell {
  row: number;
  col: number;
  rowspan: number;
  colspan: number;
  text: string;
}

interface ManifestPage {
  id: string;
  category: string;
  imagePath: string;
  width: number;
  height: number;
  expectedReadingOrderTexts: string[];
  expectedTables: Array<{
    rows: number;
    cols: number;
    cells: ExpectedCell[];
  }>;
}

interface Manifest {
  suiteName: string;
  totalPages: number;
  categories: string[];
  pages: ManifestPage[];
}

function levenshtein(a: string, b: string): number {
  if (a === b) return 0;
  if (!a.length) return b.length;
  if (!b.length) return a.length;
  const prev = Array.from({ length: b.length + 1 }, (_, i) => i);
  for (let i = 1; i <= a.length; i++) {
    const curr = [i];
    for (let j = 1; j <= b.length; j++) {
      const cost = a[i - 1] === b[j - 1] ? 0 : 1;
      curr.push(Math.min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost));
    }
    for (let j = 0; j < prev.length; j++) prev[j] = curr[j];
  }
  return prev[b.length];
}

function normalizeText(s: string): string {
  return s.normalize("NFKC").replace(/\s+/g, " ").trim();
}

function unescapeHtml(s: string): string {
  return s
    .replace(/&lt;/g, "<")
    .replace(/&gt;/g, ">")
    .replace(/&amp;/g, "&")
    .replace(/&quot;/g, '"');
}

function extractTableCellTexts(tableHtml: string): string[] {
  const cells: string[] = [];
  const re = /<t[hd][^>]*>([\s\S]*?)<\/t[hd]>/gi;
  let m: RegExpExecArray | null;
  while ((m = re.exec(tableHtml)) !== null) {
    cells.push(normalizeText(unescapeHtml(m[1])));
  }
  return cells;
}

function evaluateTablePage(
  tablesHtml: readonly string[],
  expectedTables: ManifestPage["expectedTables"]
): { structureScore: number; cellOneMinusCer: number } {
  if (expectedTables.length === 0) {
    return { structureScore: 1, cellOneMinusCer: 1 };
  }

  let structSum = 0;
  let totalCellChars = 0;
  let totalCellEdits = 0;

  for (let ti = 0; ti < expectedTables.length; ti++) {
    const expTbl = expectedTables[ti];
    const html = tablesHtml[ti] ?? "";
    if (!html) continue;

    let checks = 0;
    let hits = 0;
    const trMatches = html.match(/<tr[\s>]/gi) ?? [];
    checks++;
    if (trMatches.length === expTbl.rows) hits++;

    const expectsRowspan2 = expTbl.cells.some((c) => c.rowspan === 2);
    if (expectsRowspan2) {
      checks++;
      if (html.includes('rowspan="2"')) hits++;
    }
    const expectsColspan2 = expTbl.cells.some((c) => c.colspan === 2);
    if (expectsColspan2) {
      checks++;
      if (html.includes('colspan="2"')) hits++;
    }

    const parsedCells = extractTableCellTexts(html);
    checks++;
    if (parsedCells.length === expTbl.cells.length) hits++;
    structSum += hits / Math.max(1, checks);

    const expSorted = [...expTbl.cells].sort((a, b) => (a.row !== b.row ? a.row - b.row : a.col - b.col));
    for (let ci = 0; ci < expSorted.length; ci++) {
      const expTxt = normalizeText(expSorted[ci].text);
      const predTxt = parsedCells[ci] ?? "";
      totalCellChars += Math.max(1, expTxt.length);
      totalCellEdits += levenshtein(predTxt, expTxt);
    }
  }

  return {
    structureScore: structSum / expectedTables.length,
    cellOneMinusCer: Math.max(0, 1 - totalCellEdits / Math.max(1, totalCellChars)),
  };
}

async function main() {
  const manifest = JSON.parse(readFileSync(MANIFEST_PATH, "utf-8")) as Manifest;
  const useLegacy = process.env.SYNAPSE_BENCH_LEGACY === "1";
  const legacyEngine = useLegacy
    ? new SynapseSnnOcrEngine({ koreanDocumentMode: true })
    : null;
  const v2Engine = !useLegacy
    ? new SynapseSnnV2Engine({
        koreanDocumentMode: true,
        enableTwoColumnSplit: false,
        accelBackend:
          (process.env.SYNAPSE_SNN_ACCEL as "auto" | "cuda" | "rocm" | "wgpu" | "cpu") ??
          "auto",
      })
    : null;

  // .snnbin FFI & Zero-ONNX 가속기 워밍업
  if (manifest.pages.length > 0) {
    const warmPng = new Uint8Array(readFileSync(manifest.pages[0].imagePath));
    if (v2Engine) await v2Engine.recognize(warmPng);
    else await legacyEngine!.recognizePage(warmPng);
  }

  const pageResults: Array<{
    id: string;
    category: string;
    textOneMinusCer: number;
    tableStructureScore: number;
    tableCellOneMinusCer: number;
    layoutOrderScore: number;
    compositeScore: number;
    latencyMs: number;
    tileSparsity: number;
    spikeSparsity: number;
    foreignRemovedCount: number;
    lowMarginPatches: number;
    totalPatches: number;
  }> = [];

  for (const page of manifest.pages) {
    const pngBytes = new Uint8Array(readFileSync(page.imagePath));
    const res = v2Engine
      ? await v2Engine.recognize(pngBytes)
      : await legacyEngine!.recognizePage(pngBytes);

    const nonTableBlocks = res.blocks.filter((b) => b.kind !== "table");
    const predJoined = nonTableBlocks.map((b) => normalizeText(b.text)).join("\n");
    const expJoined = page.expectedReadingOrderTexts.map(normalizeText).join("\n");
    const textEdits = levenshtein(predJoined, expJoined);
    const textOneMinusCer = Math.max(0, 1 - textEdits / Math.max(1, expJoined.length));

    const firstIsH1 = res.blocks[0]?.kind === "h1" ? 1 : 0;
    const countAlign = Math.max(
      0,
      1 - Math.abs(nonTableBlocks.length - page.expectedReadingOrderTexts.length) / Math.max(1, page.expectedReadingOrderTexts.length)
    );
    const layoutOrderScore = 0.5 * firstIsH1 + 0.5 * countAlign;

    const tblEval = evaluateTablePage(res.tablesHtml, page.expectedTables);
    const compositeScore =
      0.6 * textOneMinusCer + 0.3 * (0.5 * tblEval.structureScore + 0.5 * tblEval.cellOneMinusCer) + 0.1 * layoutOrderScore;

    const firingRates = nonTableBlocks.map((b) => b.firingRate).filter((r) => r > 0);
    const meanFr = firingRates.length ? firingRates.reduce((a, b) => a + b, 0) / firingRates.length : 0.23;

    const lowMargin = nonTableBlocks.filter(
      (b) => b.confidenceMargin < SNN_OCR_CONFIG.DEFAULT_CONFIDENCE_MARGIN_THRESHOLD
    ).length;

    pageResults.push({
      id: page.id,
      category: page.category,
      textOneMinusCer: Number(textOneMinusCer.toFixed(4)),
      tableStructureScore: Number(tblEval.structureScore.toFixed(4)),
      tableCellOneMinusCer: Number(tblEval.cellOneMinusCer.toFixed(4)),
      layoutOrderScore: Number(layoutOrderScore.toFixed(4)),
      compositeScore: Number(compositeScore.toFixed(4)),
      latencyMs: Number(res.durationMs.toFixed(2)),
      tileSparsity: Number(res.retina.tileSparsity.toFixed(4)),
      spikeSparsity: Number((1 - meanFr).toFixed(4)),
      foreignRemovedCount: res.foreignRemovedCount,
      lowMarginPatches: lowMargin,
      totalPatches: nonTableBlocks.length,
    });
  }

  const avg = (arr: number[]) => arr.reduce((a, b) => a + b, 0) / Math.max(1, arr.length);

  const byCategory: Record<string, Record<string, number>> = {};
  for (const cat of manifest.categories) {
    const items = pageResults.filter((r) => r.category === cat);
    byCategory[cat] = {
      pages: items.length,
      textOneMinusCer: Number(avg(items.map((x) => x.textOneMinusCer)).toFixed(4)),
      tableStructureScore: Number(avg(items.map((x) => x.tableStructureScore)).toFixed(4)),
      tableCellOneMinusCer: Number(avg(items.map((x) => x.tableCellOneMinusCer)).toFixed(4)),
      layoutOrderScore: Number(avg(items.map((x) => x.layoutOrderScore)).toFixed(4)),
      compositeScore: Number(avg(items.map((x) => x.compositeScore)).toFixed(4)),
      avgLatencyMs: Number(avg(items.map((x) => x.latencyMs)).toFixed(2)),
      meanTileSparsity: Number(avg(items.map((x) => x.tileSparsity)).toFixed(4)),
    };
  }

  const totalLow = pageResults.reduce((s, x) => s + x.lowMarginPatches, 0);
  const totalPatches = pageResults.reduce((s, x) => s + x.totalPatches, 0);

  const report = {
    suiteName: manifest.suiteName,
    totalPages: pageResults.length,
    overall: {
      compositeScore: Number(avg(pageResults.map((x) => x.compositeScore)).toFixed(4)),
      textOneMinusCer: Number(avg(pageResults.map((x) => x.textOneMinusCer)).toFixed(4)),
      tableStructureScore: Number(avg(pageResults.map((x) => x.tableStructureScore)).toFixed(4)),
      tableCellOneMinusCer: Number(avg(pageResults.map((x) => x.tableCellOneMinusCer)).toFixed(4)),
      layoutOrderScore: Number(avg(pageResults.map((x) => x.layoutOrderScore)).toFixed(4)),
      avgPageLatencyMs: Number(avg(pageResults.map((x) => x.latencyMs)).toFixed(2)),
      meanTileSparsity: Number(avg(pageResults.map((x) => x.tileSparsity)).toFixed(4)),
      meanSpikeSparsity: Number(avg(pageResults.map((x) => x.spikeSparsity)).toFixed(4)),
      totalForeignRemoved: pageResults.reduce((s, x) => s + x.foreignRemovedCount, 0),
      lowMarginPatchRatio: Number((totalLow / Math.max(1, totalPatches)).toFixed(4)),
      localZeroCostRatio: Number((1 - totalLow / Math.max(1, totalPatches)).toFixed(4)),
    },
    byCategory,
    pages: pageResults,
  };

  writeFileSync(REPORT_PATH, JSON.stringify(report, null, 2), "utf-8");
  process.stdout.write(JSON.stringify({ overall: report.overall, byCategory: report.byCategory }, null, 2) + "\n");
}

main();
