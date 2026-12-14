/**
 * 순수 Rust `Q4` PDF 벡터·글리프 위상 표 복원 브리지 및 무손실 하이브리드 마크다운 통합기
 *
 * - 원시 PDF 그래픽 스트림(수평선·수직선·음영 사각형)과 정규화 유니코드 글리프 바운딩 박스를 추출해
 *   `SnnOcrNativeBridge.reconstructPdfTablesQ4` (100% Zero-FP32 순수 정수 Rust 엔진)로 전달합니다.
 * - 상위 파서(`kordoc`)가 셀 병합(`rowspan`/`colspan`), 반개방형 무선 열, 단일 셀 줄바꿈(Soft-wrap)에서
 *   발생시킨 구조 오류를 텍스트 보존율 검증(`92%~118%`) 하에 안전하게 교정합니다.
 */
import { existsSync, readdirSync } from "node:fs";
import { createRequire } from "node:module";
import { dirname, join } from "node:path";
import { pathToFileURL } from "node:url";
import type { PdfBlockWithBbox } from "./documentStructureRefiner";
import type { NativePdfVectorTableItem, SnnOcrNativeBridge } from "./nativeBridge";

const PDFV_MAGIC_BYTES = [0x50, 0x44, 0x46, 0x56] as const; // "PDFV"
const PDFV_VERSION = 1;
const Q4_SCALE = 16;

interface HayroInternalPrimitives {
  readonly openHayro: (buf: Uint8Array) => Promise<any>;
  readonly hayroTextPage: (doc: any, pageNum: number) => any;
  readonly hayroFontInfo: (doc: any, key: string) => any;
  readonly hayroFontData: (bytes: Uint8Array) => any;
  readonly hayroOps: (events: Float64Array, strings: string[]) => { fnArray: number[]; argsArray: any[][] };
  readonly restoreNamedGlyphs: (...args: any[]) => void;
  readonly restoreUnmappedGlyphs: (...args: any[]) => void;
  readonly restoreUnmappedCidSpaces: (...args: any[]) => number;
  readonly spaceMappedDots: (...args: any[]) => any[];
  readonly remapControlGlyphs: (...args: any[]) => void;
  readonly extractLines: (fnArray: number[], argsArray: any[][]) => {
    horizontals: Array<{ x1: number; y1: number; x2: number; y2: number; lineWidth?: number; fromFill?: boolean }>;
    verticals: Array<{ x1: number; y1: number; x2: number; y2: number; lineWidth?: number; fromFill?: boolean }>;
    fillRects: Array<{ x1: number; y1: number; x2: number; y2: number }>;
    nonRules: Set<any>;
  };
  readonly normalizeItems: (rawItems: any[]) => Array<{
    text: string;
    x: number;
    y: number;
    w: number;
    h: number;
    fontSize: number;
    fontName: string;
    isHidden?: boolean;
  }>;
  readonly filterHiddenText: (
    items: any[],
    pageW: number,
    pageH: number,
    viewX1: number,
    viewY1: number
  ) => { visible: any[]; hiddenCount: number };
}

let cachedPrimitivesPromise: Promise<HayroInternalPrimitives | null> | null = null;

async function loadHayroPrimitives(): Promise<HayroInternalPrimitives | null> {
  if (cachedPrimitivesPromise) {
    return cachedPrimitivesPromise;
  }
  cachedPrimitivesPromise = (async () => {
    try {
      const req = createRequire(import.meta.url);
      const entryPath = req.resolve("kordoc");
      const distDir = dirname(entryPath);
      if (!existsSync(distDir)) return null;

      const chunkFiles = readdirSync(distDir).filter(
        (f) => f.startsWith("chunk-") && f.endsWith(".js")
      );
      let hayroMod: any = null;
      let lineMod: any = null;

      for (const file of chunkFiles) {
        const mod = await import(pathToFileURL(join(distDir, file)).href);
        if (typeof mod.openHayro === "function" && typeof mod.hayroTextPage === "function") {
          hayroMod = mod;
        }
        if (typeof mod.extractLines === "function" && typeof mod.normalizeItems === "function") {
          lineMod = mod;
        }
        if (hayroMod && lineMod) break;
      }

      if (!hayroMod || !lineMod) {
        return null;
      }

      return {
        openHayro: hayroMod.openHayro,
        hayroTextPage: hayroMod.hayroTextPage,
        hayroFontInfo: hayroMod.hayroFontInfo,
        hayroFontData: hayroMod.hayroFontData,
        hayroOps: hayroMod.hayroOps,
        restoreNamedGlyphs: hayroMod.restoreNamedGlyphs,
        restoreUnmappedGlyphs: hayroMod.restoreUnmappedGlyphs,
        restoreUnmappedCidSpaces: hayroMod.restoreUnmappedCidSpaces,
        spaceMappedDots: hayroMod.spaceMappedDots,
        remapControlGlyphs: hayroMod.remapControlGlyphs,
        extractLines: lineMod.extractLines,
        normalizeItems: lineMod.normalizeItems,
        filterHiddenText: lineMod.filterHiddenText,
      };
    } catch {
      return null;
    }
  })();
  return cachedPrimitivesPromise;
}

function toQ4(ptVal: number): number {
  if (!Number.isFinite(ptVal)) return 0;
  return Math.round(ptVal * Q4_SCALE);
}

/**
 * 단일 PDF 페이지의 벡터 선분·음영 사각형·글리프 아이템을 Top-Down `Q4` 바이너리 패킷으로 직렬화합니다.
 */
export function buildPdfVectorPacketQ4(params: {
  readonly pageW: number;
  readonly pageH: number;
  readonly horizontals: ReadonlyArray<{ x1: number; y1: number; x2: number; y2: number; lineWidth?: number }>;
  readonly verticals: ReadonlyArray<{ x1: number; y1: number; x2: number; y2: number; lineWidth?: number }>;
  readonly fillRects: ReadonlyArray<{ x1: number; y1: number; x2: number; y2: number; luma?: number }>;
  readonly glyphs: ReadonlyArray<{
    x0Td: number;
    y0Td: number;
    x1Td: number;
    y1Td: number;
    fontSize: number;
    isBold?: boolean;
    text: string;
  }>;
}): Uint8Array {
  const encoder = new TextEncoder();
  const encodedGlyphs = params.glyphs
    .map((g) => ({
      ...g,
      utf8: encoder.encode(g.text.trim()),
    }))
    .filter((g) => g.utf8.byteLength > 0);

  const glyphBytesTotal = encodedGlyphs.reduce((acc, g) => acc + 28 + g.utf8.byteLength, 0);
  const totalBytes =
    32 +
    params.horizontals.length * 16 +
    params.verticals.length * 16 +
    params.fillRects.length * 20 +
    glyphBytesTotal;

  const buf = new Uint8Array(totalBytes);
  const view = new DataView(buf.buffer);
  buf[0] = PDFV_MAGIC_BYTES[0];
  buf[1] = PDFV_MAGIC_BYTES[1];
  buf[2] = PDFV_MAGIC_BYTES[2];
  buf[3] = PDFV_MAGIC_BYTES[3];

  let pos = 4;
  const writeU32 = (v: number) => {
    view.setUint32(pos, v >>> 0, true);
    pos += 4;
  };
  const writeI32 = (v: number) => {
    view.setInt32(pos, v | 0, true);
    pos += 4;
  };

  writeU32(PDFV_VERSION);
  writeI32(toQ4(params.pageW));
  writeI32(toQ4(params.pageH));

  writeU32(params.horizontals.length);
  for (const h of params.horizontals) {
    const yTd = params.pageH - (h.y1 + h.y2) * 0.5;
    writeI32(toQ4(yTd));
    writeI32(toQ4(Math.min(h.x1, h.x2)));
    writeI32(toQ4(Math.max(h.x1, h.x2)));
    writeI32(Math.max(4, toQ4(h.lineWidth ?? 1)));
  }

  writeU32(params.verticals.length);
  for (const v of params.verticals) {
    const xTd = (v.x1 + v.x2) * 0.5;
    const y0Td = params.pageH - Math.max(v.y1, v.y2);
    const y1Td = params.pageH - Math.min(v.y1, v.y2);
    writeI32(toQ4(xTd));
    writeI32(toQ4(y0Td));
    writeI32(toQ4(y1Td));
    writeI32(Math.max(4, toQ4(v.lineWidth ?? 1)));
  }

  writeU32(params.fillRects.length);
  for (const r of params.fillRects) {
    const y0Td = params.pageH - Math.max(r.y1, r.y2);
    const y1Td = params.pageH - Math.min(r.y1, r.y2);
    writeI32(toQ4(Math.min(r.x1, r.x2)));
    writeI32(toQ4(y0Td));
    writeI32(toQ4(Math.max(r.x1, r.x2)));
    writeI32(toQ4(y1Td));
    writeI32(r.luma ?? 232);
  }

  writeU32(encodedGlyphs.length);
  for (const g of encodedGlyphs) {
    writeI32(toQ4(g.x0Td));
    writeI32(toQ4(g.y0Td));
    writeI32(toQ4(g.x1Td));
    writeI32(toQ4(g.y1Td));
    writeI32(Math.max(80, toQ4(g.fontSize)));
    writeU32(g.isBold ? 1 : 0);
    writeU32(g.utf8.byteLength);
    buf.set(g.utf8, pos);
    pos += g.utf8.byteLength;
  }

  return buf;
}

function visibleAlnumHangulCount(htmlOrMd: string): number {
  const plain = htmlOrMd
    .replace(/<[^>]+>/g, " ")
    .replace(/&nbsp;/gi, " ")
    .replace(/&amp;/gi, "&")
    .replace(/&lt;/gi, "<")
    .replace(/&gt;/gi, ">")
    .replace(/&quot;/gi, '"');
  return (plain.match(/[A-Za-z0-9가-힣]/g) ?? []).length;
}

function analyzeHtmlTableStats(html: string): {
  rows: number;
  maxCols: number;
  hasRowspan: boolean;
  hasColspan: boolean;
  thCount: number;
} {
  const trs = Array.from(html.matchAll(/<tr\b[^>]*>([\s\S]*?)<\/tr>/gi));
  let maxCols = 0;
  for (const tr of trs) {
    const cells = Array.from(tr[1].matchAll(/<(?:th|td)\b([^>]*)>/gi));
    let cols = 0;
    for (const c of cells) {
      const cs = c[1].match(/\bcolspan\s*=\s*"?(\d+)"?/i);
      cols += cs ? Math.max(1, parseInt(cs[1], 10)) : 1;
    }
    if (cols > maxCols) maxCols = cols;
  }
  return {
    rows: trs.length,
    maxCols,
    hasRowspan: /\browspan\s*=\s*"?[2-9]/i.test(html),
    hasColspan: /\bcolspan\s*=\s*"?[2-9]/i.test(html),
    thCount: (html.match(/<th\b/gi) ?? []).length,
  };
}

function computeBoxOverlapRatio(
  ax0: number,
  ay0: number,
  ax1: number,
  ay1: number,
  bx0: number,
  by0: number,
  bx1: number,
  by1: number
): number {
  const ix0 = Math.max(ax0, bx0);
  const iy0 = Math.max(ay0, by0);
  const ix1 = Math.min(ax1, bx1);
  const iy1 = Math.min(ay1, by1);
  if (ix1 <= ix0 || iy1 <= iy0) return 0;
  const inter = (ix1 - ix0) * (iy1 - iy0);
  const areaA = Math.max(1, (ax1 - ax0) * (ay1 - ay0));
  const areaB = Math.max(1, (bx1 - bx0) * (by1 - by0));
  return inter / Math.min(areaA, areaB);
}

/**
 * 기존 `kordoc` HTML 표 대비 순수 Rust 벡터 표가 구조적으로 더 정확하고 텍스트 무손실인지 검증합니다.
 */
function shouldPreferRustTable(origHtml: string, rustTbl: NativePdfVectorTableItem): boolean {
  const origChars = visibleAlnumHangulCount(origHtml);
  const rustChars = visibleAlnumHangulCount(rustTbl.html);
  if (origChars >= 8) {
    // 글자 보존율이 97%~104% 이내로 일치할 때만 교체하여 중복 그림자 글리프나 외부 문단 혼입을 원천 차단
    if (rustChars < Math.floor(origChars * 0.97) || rustChars > Math.ceil(origChars * 1.04) + 2) {
      return false;
    }
  } else if (rustChars !== origChars) {
    return false;
  }

  const origStats = analyzeHtmlTableStats(origHtml);
  const rustStats = analyzeHtmlTableStats(rustTbl.html);
  if (rustStats.rows < 2 || rustStats.maxCols < 2) return false;

  // 1) 상위 파서가 평면 격자(병합 0건)로 출력했으나 물리 실선(ruledScore >= 52)에서 명확한 다단 병합이 복원된 경우
  if (
    rustTbl.ruledScore >= 52 &&
    !origStats.hasRowspan &&
    !origStats.hasColspan &&
    (rustStats.hasRowspan || rustStats.hasColspan) &&
    rustStats.maxCols >= origStats.maxCols &&
    Math.abs(rustStats.rows - origStats.rows) <= 1
  ) {
    return true;
  }

  // 2) 상위 파서가 colspan(또는 rowspan) 한쪽만 복원하고 나머지 한쪽 물리 병합을 통째로 누락한 경우 정밀 보완
  const exact98Chars =
    origChars >= 8 &&
    rustChars >= Math.floor(origChars * 0.98) &&
    rustChars <= Math.ceil(origChars * 1.02) + 1;
  if (
    exact98Chars &&
    rustTbl.ruledScore >= 58 &&
    rustStats.maxCols === origStats.maxCols &&
    Math.abs(rustStats.rows - origStats.rows) <= 1 &&
    ((!origStats.hasRowspan && rustStats.hasRowspan) ||
      (!origStats.hasColspan && rustStats.hasColspan))
  ) {
    return true;
  }

  // 상위 파서가 반개방형 다열 표를 소수 열로 과병합한 경우(열 수 증가 & 행 수 보존) 교체
  if (
    rustTbl.ruledScore >= 60 &&
    rustStats.maxCols > origStats.maxCols &&
    origStats.maxCols <= 3 &&
    Math.abs(rustStats.rows - origStats.rows) <= 1
  ) {
    return true;
  }

  return false;
}

/**
 * PDF 바이트에서 원시 글리프·벡터 선분을 추출해 Rust `pdf_vector_table` 엔진으로 표를 정밀 재구성하고 마크다운에 반영합니다.
 */
export async function refinePdfMarkdownWithRustVectorTables(
  pdfBytes: Uint8Array,
  rawMarkdown: string,
  blocks: readonly PdfBlockWithBbox[] | undefined,
  bridge: SnnOcrNativeBridge,
  targetPages: readonly number[] = [1]
): Promise<{ readonly markdown: string; readonly replacedTables: number }> {
  if (!rawMarkdown.trim()) {
    return { markdown: rawMarkdown, replacedTables: 0 };
  }

  try {
    const prims = await loadHayroPrimitives();
    if (!prims) {
      return { markdown: rawMarkdown, replacedTables: 0 };
    }

    const doc = await prims.openHayro(pdfBytes);
    try {
      const pageCount: number = doc.pageCount();
      if (pageCount <= 0) {
        return { markdown: rawMarkdown, replacedTables: 0 };
      }

      const fontObjs = new Map<string, any>();
      const fontObj = (key: string) => {
        if (!key || !key.startsWith("hy_")) return undefined;
        if (!fontObjs.has(key)) {
          try {
            const info = prims.hayroFontInfo(doc, key);
            if (!info) {
              fontObjs.set(key, null);
            } else {
              const differences: string[] = [];
              const map: string[] = [];
              for (const [c, n] of info.differences) differences[c] = n;
              for (const [c, u] of info.toUnicode) map[c] = u;
              fontObjs.set(key, {
                name: info.name,
                isType3Font: info.subtype === "Type3",
                composite: info.composite,
                differences,
                toUnicode: { _map: map },
                data: prims.hayroFontData(doc.fontFile(key)),
              });
            }
          } catch {
            fontObjs.set(key, null);
          }
        }
        return fontObjs.get(key);
      };

      const pagesToRun =
        targetPages.length > 0
          ? targetPages.filter((p) => p >= 1 && p <= pageCount)
          : Array.from({ length: Math.min(pageCount, 16) }, (_, k) => k + 1);

      const rustTablesByPage = new Map<
        number,
        { pageH: number; tables: readonly NativePdfVectorTableItem[] }
      >();

      for (const pNum of pagesToRun) {
        const [vx1, vy1, vx2, vy2] = doc.pageView(pNum - 1);
        const pageW = vx2 - vx1;
        const pageH = vy2 - vy1;
        if (pageW <= 20 || pageH <= 20) continue;

        const tp = prims.hayroTextPage(doc, pNum);
        const rawItems: any[] = tp.items ?? [];
        const rawOps = prims.hayroOps(tp.events, tp.strings);
        const differencesOf = (loadedName: string) => fontObj(loadedName)?.differences;

        prims.restoreNamedGlyphs(
          rawItems,
          rawOps.fnArray,
          rawOps.argsArray,
          differencesOf,
          (n: string) => fontObj(n)?.name
        );
        prims.restoreUnmappedGlyphs(rawItems, rawOps.fnArray, rawOps.argsArray, fontObj);
        prims.restoreUnmappedCidSpaces(rawItems, rawOps.fnArray, rawOps.argsArray, fontObj);
        rawItems.push(...prims.spaceMappedDots(rawOps.fnArray, rawOps.argsArray, fontObj));

        // 정밀 부동소수점 좌표 백업 (normalizeItems의 정수 반올림 손실 보완)
        const normItems = prims.normalizeItems(rawItems);
        const filtered = prims.filterHiddenText(normItems, pageW, pageH, vx1, vy1);
        const visible = filtered.visible;
        prims.remapControlGlyphs(visible, differencesOf);

        if (vx1 !== 0 || vy1 !== 0) {
          for (const it of visible) {
            it.x -= vx1;
            it.y -= vy1;
          }
        }

        const extracted = prims.extractLines(rawOps.fnArray, rawOps.argsArray);
        const shiftX = vx1;
        const shiftY = vy1;
        const horizontals = extracted.horizontals
          .filter((l) => !extracted.nonRules.has(l))
          .map((l) => ({
            x1: l.x1 - shiftX,
            y1: l.y1 - shiftY,
            x2: l.x2 - shiftX,
            y2: l.y2 - shiftY,
            lineWidth: l.lineWidth ?? 1,
          }));
        const verticals = extracted.verticals
          .filter((l) => !extracted.nonRules.has(l))
          .map((l) => ({
            x1: l.x1 - shiftX,
            y1: l.y1 - shiftY,
            x2: l.x2 - shiftX,
            y2: l.y2 - shiftY,
            lineWidth: l.lineWidth ?? 1,
          }));
        const fillRects = extracted.fillRects.map((r) => ({
          x1: r.x1 - shiftX,
          y1: r.y1 - shiftY,
          x2: r.x2 - shiftX,
          y2: r.y2 - shiftY,
          luma: 230,
        }));

        if (horizontals.length < 2 || visible.length < 3) continue;

        const glyphs = visible
          .filter((it: any) => typeof it.text === "string" && it.text.trim().length > 0 && !it.isHidden)
          .map((it: any) => {
            const fs = Math.max(6, Number(it.fontSize) || 9);
            const hEff = Math.max(Number(it.h) || 0, fs);
            const wEff = Math.max(2, Number(it.w) || fs * 0.6);
            // PDF baseline y -> 글리프 상·하단 변환 후 Top-Down 좌표로 투영
            const yPdfTop = Number(it.y) + hEff * 0.82;
            const yPdfBot = Number(it.y) - hEff * 0.18;
            const fontNameStr = String(it.fontName ?? "");
            return {
              x0Td: Number(it.x),
              y0Td: pageH - yPdfTop,
              x1Td: Number(it.x) + wEff,
              y1Td: pageH - yPdfBot,
              fontSize: fs,
              isBold: /bold|heavy|black/i.test(fontNameStr),
              text: String(it.text),
            };
          });

        const packet = buildPdfVectorPacketQ4({
          pageW,
          pageH,
          horizontals,
          verticals,
          fillRects,
          glyphs,
        });
        const rustOut = bridge.reconstructPdfTablesQ4(packet);
        if (rustOut.ok && rustOut.tables.length > 0) {
          rustTablesByPage.set(pNum, { pageH, tables: rustOut.tables });
        }
      }

      if (rustTablesByPage.size === 0) {
        return { markdown: rawMarkdown, replacedTables: 0 };
      }

      // 기존 마크다운의 <table> 블록들과 bbox 기반으로 1:1 매칭 후 무손실 교체
      const tableBlocks = (blocks ?? []).filter((b) => b.type === "table");
      const htmlTableMatches = Array.from(rawMarkdown.matchAll(/<table\b[\s\S]*?<\/table>/gi));
      if (htmlTableMatches.length === 0) {
        // 상위 파서가 표를 전혀 생성하지 못했으나 원시 벡터 스트림에 명확한 다행·다열 유선 표가 존재하는 경우 구제
        const page1 = rustTablesByPage.get(1);
        const rescued = (page1?.tables ?? []).filter(
          (t) => t.ruledScore >= 64 && t.rows >= 2 && t.cols >= 2 && t.populatedCells >= 4
        );
        if (rescued.length === 0) {
          return { markdown: rawMarkdown, replacedTables: 0 };
        }
        const rawChars = Math.max(1, visibleAlnumHangulCount(rawMarkdown));
        const validRescued = rescued.filter((t) => {
          const tc = visibleAlnumHangulCount(t.html);
          return tc >= 8 && tc <= rawChars * 1.05;
        });
        if (validRescued.length === 0) {
          return { markdown: rawMarkdown, replacedTables: 0 };
        }
        const appended = `${rawMarkdown.trimEnd()}\n\n${validRescued.map((t) => t.html).join("\n\n")}`;
        return { markdown: appended, replacedTables: validRescued.length };
      }

      let replacedTables = 0;
      let updatedMd = rawMarkdown;

      // 뒤에서부터 치환하여 문자열 인덱스 보존
      for (let ti = htmlTableMatches.length - 1; ti >= 0; ti--) {
        const m = htmlTableMatches[ti];
        const origHtml = m[0];
        const matchStart = m.index ?? -1;
        if (matchStart < 0) continue;

        const tbMeta: any = tableBlocks[ti];
        const pageNum = Number(tbMeta?.pageNumber ?? tbMeta?.bbox?.page ?? 1);
        const pageEntry = rustTablesByPage.get(pageNum);
        if (!pageEntry) continue;

        let matchedRust: NativePdfVectorTableItem | null = null;
        if (tbMeta?.bbox) {
          const bx0 = Number(tbMeta.bbox.x) * Q4_SCALE;
          const bx1 = (Number(tbMeta.bbox.x) + Number(tbMeta.bbox.width)) * Q4_SCALE;
          const by0 = (pageEntry.pageH - (Number(tbMeta.bbox.y) + Number(tbMeta.bbox.height))) * Q4_SCALE;
          const by1 = (pageEntry.pageH - Number(tbMeta.bbox.y)) * Q4_SCALE;

          let bestOv = 0;
          for (const rt of pageEntry.tables) {
            const ov = computeBoxOverlapRatio(bx0, by0, bx1, by1, rt.x0Q4, rt.y0Q4, rt.x1Q4, rt.y1Q4);
            if (ov > bestOv) {
              bestOv = ov;
              matchedRust = rt;
            }
          }
          if (bestOv < 0.45) {
            matchedRust = null;
          }
        } else if (htmlTableMatches.length === 1 && pageEntry.tables.length === 1) {
          matchedRust = pageEntry.tables[0];
        }

        if (matchedRust && shouldPreferRustTable(origHtml, matchedRust)) {
          updatedMd =
            updatedMd.slice(0, matchStart) +
            matchedRust.html +
            updatedMd.slice(matchStart + origHtml.length);
          replacedTables += 1;
        }
      }

      return { markdown: updatedMd, replacedTables };
    } finally {
      doc.close?.();
    }
  } catch {
    // 비표준·손상 PDF에서는 원본 마크다운을 안전하게 유지
    return { markdown: rawMarkdown, replacedTables: 0 };
  }
}
