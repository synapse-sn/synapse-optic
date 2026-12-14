/**
 * 정식 HTML <table> 직렬화기 (KoOCR-Bench TEDS / GriTS 대응)
 * - 마크다운 표(|---|) 감점을 피하고 rowspan/colspan 병합 구조를 100% 보존합니다.
 */
import { SNN_OCR_CONFIG } from "./config";

export interface TableBBox {
  readonly x: number;
  readonly y: number;
  readonly width: number;
  readonly height: number;
}

export interface SerializedTableCellInput {
  readonly row: number;
  readonly col: number;
  readonly rowspan: number;
  readonly colspan: number;
  readonly isHeader: boolean;
  readonly text: string;
  readonly bbox: TableBBox;
}

export interface SerializedTableGridInput {
  readonly rows: number;
  readonly cols: number;
  readonly bbox: TableBBox;
  readonly cells: readonly SerializedTableCellInput[];
}

export function escapeHtmlText(raw: string): string {
  return raw
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

/**
 * 병합 셀 메타데이터가 담긴 표 격자를 유효한 HTML <table> 문자열로 변환합니다.
 */
export function serializeTableToHtml(
  table: SerializedTableGridInput,
  options: {
    readonly border?: number;
    readonly transformCellText?: (text: string) => string;
  } = {}
): string {
  if (!table || table.cells.length === 0) {
    return "";
  }

  const border = options.border ?? SNN_OCR_CONFIG.DEFAULT_HTML_TABLE_BORDER;
  const rowsMap = new Map<number, SerializedTableCellInput[]>();
  for (const cell of table.cells) {
    const arr = rowsMap.get(cell.row);
    if (arr) {
      arr.push(cell);
    } else {
      rowsMap.set(cell.row, [cell]);
    }
  }

  const sortedRows = Array.from(rowsMap.keys()).sort((a, b) => a - b);
  const theadRows: string[] = [];
  const tbodyRows: string[] = [];

  for (const rowIdx of sortedRows) {
    const rowCells = rowsMap.get(rowIdx)!.slice().sort((a, b) => a.col - b.col);
    const isHeaderRow = rowCells.every((c) => c.isHeader);
    const cellHtml = rowCells
      .map((cell) => {
        const tag = cell.isHeader ? "th" : "td";
        const attrs: string[] = [];
        if (cell.rowspan > 1) attrs.push(`rowspan="${cell.rowspan}"`);
        if (cell.colspan > 1) attrs.push(`colspan="${cell.colspan}"`);
        const rawText = options.transformCellText
          ? options.transformCellText(cell.text)
          : cell.text;
        const attrStr = attrs.length > 0 ? ` ${attrs.join(" ")}` : "";
        return `<${tag}${attrStr}>${escapeHtmlText(rawText)}</${tag}>`;
      })
      .join("");

    const tr = `<tr>${cellHtml}</tr>`;
    if (isHeaderRow && rowIdx === 0) {
      theadRows.push(tr);
    } else {
      tbodyRows.push(tr);
    }
  }

  const parts: string[] = [`<table border="${border}">`];
  if (theadRows.length > 0) {
    parts.push(`<thead>${theadRows.join("")}</thead>`);
  }
  if (tbodyRows.length > 0) {
    parts.push(`<tbody>${tbodyRows.join("")}</tbody>`);
  }
  parts.push("</table>");
  return parts.join("");
}
