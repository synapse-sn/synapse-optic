import type { PdfBlockWithBbox } from "./documentStructureRefiner";

type Box = NonNullable<PdfBlockWithBbox["bbox"]>;
type Cell = { text: string; box: Box; midY: number };
type Row = { y: number; cells: Cell[]; usable: boolean };
type ColumnTrack = { xMin: number; xMax: number; center: number };
type GridCell = { text: string; colspan: number };
type CandidateTable = { rows: Row[]; tracks: ColumnTrack[]; grid: GridCell[][] };

const MIN_ROWS = 2;
const MAX_COLUMNS = 16;
const MAX_BLOCKS = 4096;
const MAX_REGION_CELLS = 240;
const TEXT_TYPES = new Set(["text", "paragraph", "line", "p"]);
const NON_CELL = /^(?:[#>*|+`-]\s|자료\s*:|출처\s*:|비고\s*:|주\s*[:)])|[<>`|\r\n]/u;
const NUMBER = /^(?:[△▲▼−+\-]?\s*\d[\d,.]*(?:\s*(?:[%‰]|원|명|개|건|천|만|억|조|호|년|월|일))?|[—–\-·]+)$/u;
const YEAR_HEADER = /^(?:19|20)\d{2}(?:\s*년(?:도)?)?$/u;
const SENTENCE_END_RE = /(?:다|요|니다|음|함)\.\s*$/u;

function median(values: number[]): number {
  const sorted = [...values].sort((a, b) => a - b);
  return sorted[Math.floor(sorted.length / 2)] ?? 0;
}

function pageRows(cells: Cell[], lineHeight: number): Row[] {
  const rows: Row[] = [];
  for (const cell of [...cells].sort((a, b) => b.midY - a.midY || a.box.x - b.box.x)) {
    const last = rows.at(-1);
    if (last && Math.abs(last.y - cell.midY) <= lineHeight * 0.48) last.cells.push(cell);
    else rows.push({ y: cell.midY, cells: [cell], usable: false });
  }
  for (const row of rows) {
    row.cells.sort((a, b) => a.box.x - b.box.x);
    row.usable =
      row.cells.length >= 2 &&
      row.cells.length <= MAX_COLUMNS &&
      row.cells.every(
        (cell, i) =>
          i === 0 ||
          cell.box.x - (row.cells[i - 1].box.x + row.cells[i - 1].box.width) >= lineHeight * 0.28
      );
  }
  return rows;
}

/**
 * 후보 행 집합의 셀 X-좌표 구간을 병합하여 공통 열 슬롯(Column Tracks)을 추정합니다.
 * - 빈 셀이나 병합(colspan) 셀이 포함된 행도 정렬 일관성을 유지한 채 복원할 수 있습니다.
 */
function buildColumnTracks(
  rows: readonly Row[],
  lineHeight: number,
  minAnchorRows = 2
): ColumnTrack[] | null {
  const maxColsInGroup = Math.max(...rows.map((r) => r.cells.length));
  if (maxColsInGroup < 2 || maxColsInGroup > MAX_COLUMNS) return null;

  // 최다 셀 행(기준 행)들의 X구간을 기반으로 초기 열 트랙 생성 (병합 셀이 많은 표는 1개 기준 행도 허용)
  const anchorRows = rows.filter((r) => r.cells.length === maxColsInGroup);
  const effectiveMinAnchor = rows.length >= 3 && maxColsInGroup >= 3 ? 1 : minAnchorRows;
  if (anchorRows.length < effectiveMinAnchor) return null;

  const tracks: ColumnTrack[] = [];
  for (let col = 0; col < maxColsInGroup; col++) {
    const colBoxes = anchorRows.map((r) => r.cells[col].box);
    const aligned =
      colBoxes.length <= 1 ||
      [0, 0.5, 1].some((offset) => {
        const xs = colBoxes.map((b) => b.x + offset * b.width);
        return Math.max(...xs) - Math.min(...xs) <= lineHeight * 1.35;
      });
    if (!aligned) return null;
    const xMin = Math.min(...colBoxes.map((b) => b.x));
    const xMax = Math.max(...colBoxes.map((b) => b.x + b.width));
    tracks.push({ xMin, xMax, center: (xMin + xMax) / 2 });
  }

  // 열 트랙 간 겹침이 없어야 유효한 표 열 구조
  for (let c = 1; c < tracks.length; c++) {
    if (tracks[c].xMin < tracks[c - 1].xMax - lineHeight * 0.2) {
      return null;
    }
  }
  return tracks;
}

function mapRowsToGrid(
  rows: readonly Row[],
  tracks: readonly ColumnTrack[],
  lineHeight: number
): GridCell[][] | null {
  const numCols = tracks.length;
  const grid: GridCell[][] = [];

  for (const row of rows) {
    const outRow: GridCell[] = [];
    let colCursor = 0;

    for (const cell of row.cells) {
      const cLeft = cell.box.x;
      const cRight = cell.box.x + cell.box.width;
      const cCenter = (cLeft + cRight) / 2;

      // 셀이 걸쳐 있는 시작·끝 열 트랙 탐색
      let startCol = -1;
      let endCol = -1;
      for (let c = colCursor; c < numCols; c++) {
        const tr = tracks[c];
        const overlaps =
          Math.min(cRight, tr.xMax) - Math.max(cLeft, tr.xMin) >= -lineHeight * 0.45;
        if (overlaps) {
          if (startCol === -1) startCol = c;
          endCol = c;
        }
      }
      if (startCol === -1) {
        // 가장 가까운 열 트랙(허용 오차 이내)에 매칭
        let bestC = -1;
        let bestDist = Infinity;
        for (let c = colCursor; c < numCols; c++) {
          const d = Math.abs(cCenter - tracks[c].center);
          if (d < bestDist && d <= lineHeight * 1.1) {
            bestDist = d;
            bestC = c;
          }
        }
        if (bestC === -1) return null;
        startCol = bestC;
        endCol = bestC;
      }

      while (colCursor < startCol) {
        outRow.push({ text: "", colspan: 1 });
        colCursor++;
      }
      const span = Math.max(1, endCol - startCol + 1);
      outRow.push({ text: cell.text, colspan: span });
      colCursor = endCol + 1;
    }

    while (colCursor < numCols) {
      outRow.push({ text: "", colspan: 1 });
      colCursor++;
    }
    grid.push(outRow);
  }
  return grid;
}

function looksTabularGrid(grid: readonly GridCell[][], numCols: number): boolean {
  if (grid.length < MIN_ROWS || numCols < 2) return false;
  const [header, ...data] = grid;
  const flatHeader = header.map((c) => c.text);
  if (flatHeader.length > 0 && NUMBER.test(flatHeader[0])) return false;

  // 1) 수치 통계표 판별 (2열 이상): 비숫자 좌측 스텁 + 하나 이상의 데이터 열에서 60%+ 숫자 값
  const headerValidForNumeric = header
    .slice(1)
    .every((c) => !c.text || !NUMBER.test(c.text) || YEAR_HEADER.test(c.text));

  if (headerValidForNumeric) {
    for (let col = 1; col < numCols; col++) {
      const vals: string[] = [];
      for (const r of data) {
        let cur = 0;
        for (const cell of r) {
          if (cur <= col && col < cur + cell.colspan) {
            if (cell.text && NUMBER.test(cell.text) && /\d/u.test(cell.text)) {
              vals.push(cell.text);
            }
            break;
          }
          cur += cell.colspan;
        }
      }
      if (vals.length >= Math.max(2, Math.ceil(data.length * 0.6)) && new Set(vals).size >= 2) {
        return true;
      }
    }
  }

  // 2) 비숫자 텍스트 표 판별 (3열 이상 엄격 조건: 다단 산문 오탐 방지)
  if (numCols >= 3 && grid.length >= 3) {
    const allCells = grid.flat().filter((c) => c.text.length > 0);
    if (allCells.length < grid.length * 2) return false;
    const avgLen = allCells.reduce((s, c) => s + c.text.length, 0) / allCells.length;
    const sentenceLikeCount = allCells.filter((c) => SENTENCE_END_RE.test(c.text)).length;
    if (avgLen <= 24 && sentenceLikeCount * 4 < allCells.length) {
      return true;
    }
  }

  return false;
}

function regions(blocks: readonly PdfBlockWithBbox[]): CandidateTable[] {
  if (blocks.length > MAX_BLOCKS) return [];
  const pages = new Map<number, Cell[]>();
  for (const b of blocks) {
    const box = b.bbox;
    const text = b.text?.trim();
    if (!box || !text || !TEXT_TYPES.has(b.type) || text.length > 100 || NON_CELL.test(text)) continue;
    if (
      ![box.page, box.x, box.y, box.width, box.height].every(Number.isFinite) ||
      box.width <= 0 ||
      box.height <= 0
    ) {
      continue;
    }
    const cells = pages.get(box.page) ?? [];
    cells.push({ box, text, midY: box.y + box.height / 2 });
    pages.set(box.page, cells);
  }
  const result: CandidateTable[] = [];
  for (const cells of pages.values()) {
    if (cells.length < MIN_ROWS * 2) continue;
    const h = median(cells.map((c) => c.box.height));
    const rows = pageRows(cells, h);
    for (let start = 0; start + MIN_ROWS <= rows.length; ) {
      if (!rows[start].usable) {
        start++;
        continue;
      }
      const group = [rows[start]];
      let end = start + 1;
      for (; end < rows.length; end++) {
        const next = rows[end];
        const gap = group.at(-1)!.y - next.y;
        const maxCols = Math.max(group[0].cells.length, next.cells.length);
        if (
          !next.usable ||
          gap > h * 3.4 ||
          gap < h * 0.6 ||
          (group.length + 1) * maxCols > MAX_REGION_CELLS
        ) {
          break;
        }
        // 행별 셀 수가 동일하거나, 빈 셀/병합 셀로 인해 최대 1~2칸 차이 나는 경우까지 허용 후 열 트랙 정렬로 검증
        if (Math.abs(next.cells.length - group[0].cells.length) > 2) {
          break;
        }
        const candRows = [...group, next];
        // 첫 행이 colspan 병합 헤더(셀 수 < maxCols)인 경우 2행째에서 기준 행 1개로 트랙을 임시 허용
        const reqAnchors = candRows.length <= 2 ? 1 : 2;
        const tr = buildColumnTracks(candRows, h, reqAnchors);
        if (!tr || !mapRowsToGrid(candRows, tr, h)) break;
        group.push(next);
      }
      const tracks = group.length >= MIN_ROWS ? buildColumnTracks(group, h, 2) : null;
      const grid = tracks ? mapRowsToGrid(group, tracks, h) : null;
      if (tracks && grid && looksTabularGrid(grid, tracks.length)) {
        result.push({ rows: group, tracks, grid });
        start = end;
      } else {
        start++;
      }
    }
  }
  return result;
}

const escapeRegex = (text: string): string => text.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
const escapeHtml = (text: string): string =>
  text.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");

/**
 * PDF 텍스트 블록 좌표 기반 무선/병합 표 복원기
 * - 공통 열 트랙 클러스터링으로 빈 셀 및 `colspan` 병합 셀, 3열 이상 비숫자 텍스트 표까지 안전하게 복원합니다.
 * - 기존 `<table>` 및 코드 펜스 블록은 절대 수정하지 않습니다.
 */
export function restoreBorderlessPdfTables(
  markdown: string,
  blocks?: readonly PdfBlockWithBbox[]
): string {
  if (!blocks || !markdown || markdown.length > 1_000_000) return markdown;
  const candidates = regions(blocks);
  if (candidates.length === 0) return markdown;
  const protectedParts =
    /(<table\b[^>]*>[\s\S]*?<\/table\s*>|^\s*```[^\n]*\n[\s\S]*?^\s*```[^\n]*)/gim;
  const parts = markdown.split(protectedParts);
  for (const candidate of candidates) {
    const fragments = candidate.rows.flatMap((row) =>
      row.cells.map((cell) => {
        const cleanToks = cell.text
          .replace(/\\([~*\[\]_])/g, "$1")
          .split(/\s+/u)
          .filter(Boolean)
          .map((t) => escapeRegex(t));
        return `(?:\\*\\*|__)?${cleanToks.join("[ \\t]+")}(?:\\*\\*|__)?`;
      })
    );
    const pattern = new RegExp(
      `^[ \\t]*${fragments.join("[ \\t\\r\\n]{1,36}")}[ \\t]*(?=\\r?$)`,
      "gm"
    );
    let target: { part: number; index: number; length: number } | undefined;
    let multiple = false;
    for (let i = 0; i < parts.length; i += 2) {
      for (const match of parts[i].matchAll(pattern)) {
        if (target) {
          multiple = true;
          break;
        }
        target = { part: i, index: match.index, length: match[0].length };
      }
      if (multiple) break;
    }
    if (!target || multiple) continue;
    const html = `<table>\n${candidate.grid
      .map((row, rowIndex) => {
        const tag = rowIndex === 0 ? "th" : "td";
        return `<tr>${row
          .map((c) => {
            const attr = c.colspan > 1 ? ` colspan="${c.colspan}"` : "";
            return `<${tag}${attr}>${escapeHtml(c.text)}</${tag}>`;
          })
          .join("")}</tr>`;
      })
      .join("\n")}\n</table>`;
    const { part, index, length } = target;
    parts[part] = parts[part].slice(0, index) + html + parts[part].slice(index + length);
  }
  return parts.join("");
}
