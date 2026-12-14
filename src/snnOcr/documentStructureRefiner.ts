/**
 * 한국어·글로벌 복합 문서 구조 정밀 복원기 (documentStructureRefiner.ts)
 *
 * 100% 자체 순수 CPU 알고리즘 (외부 VLM / Qwen / ROCm 의존성 0%)
 * - 기능 1: HTML `<table>` 2차원 점유 격자(Occupancy Grid) 재구성 후
 *          100% 빈 유령 행·열 제거, 상단 전폭 표 제목 행 분리, 하단 쪽번호 행 제거,
 *          다단 계층 헤더(`rowspan`/`colspan` 그룹 헤더 하위 행) 및 좌측 스텁 열 `<th>` 승격
 * - 기능 2: 단일 페이지 PDF의 기하 좌표(`bbox`) 기반 상단 기관 배너·하단 쪽번호·측면 세로 탭 분리 제거
 * - 기능 3: 불필요한 마크다운 역슬래시 이스케이프(`\~`, `\*`, `\[`, `\]`) 정규화
 */

export interface PdfBlockWithBbox {
  readonly type: string;
  readonly text?: string;
  readonly level?: number;
  readonly bbox?: {
    readonly page: number;
    readonly x: number;
    readonly y: number;
    readonly width: number;
    readonly height: number;
  };
}

interface ParsedCellSpec {
  text: string;
  innerHtml: string;
  rowspan: number;
  colspan: number;
  isHeader: boolean;
}

interface GridPlacement {
  readonly id: number;
  row: number;
  col: number;
  rowspan: number;
  colspan: number;
  text: string;
  innerHtml: string;
  isHeader: boolean;
}

const PAGE_NUMBER_LINE_RE =
  /^[\s#*>-]*[-–—―(\[<〈《]?\s*(?:[가-힣A-Za-z0-9·]{1,12}\s*[-–—―|·/]\s*)?(?:제\s*)?\d{1,4}(?:\s*[/|-]\s*\d{1,4})?(?:\s*(?:쪽|페이지|page|p\.?))?\s*[-–—―)\]>〉》]?\s*$/i;

const RUNNING_CHROME_EDGE_RE =
  /^(?:[\s#*>-]*)(?:(?:[-–—―(\[<]?\s*\d{1,4}(?:\s*[/|-]\s*\d{1,4})?\s*[-–—―)\]>]?)\s*[|·\-–—]\s*[가-힣A-Za-z0-9\s()·\-]{2,36}|[가-힣A-Za-z0-9\s()·\-]{2,36}\s*[|·\-–—]\s*(?:[-–—―(\[<]?\s*\d{1,4}(?:\s*[/|-]\s*\d{1,4})?\s*[-–—―)\]>]?))(?:\s*[*_]*)$/;

const FOOTNOTE_PREFIX_RE = /^(?:주\s*\d*\)|주\s*:|\*|※|자료\s*:|출처\s*:|비고\s*:|\(단[, ])/;

function cleanCellInnerHtml(rawHtml: string): string {
  return rawHtml
    .replace(/<\/?(?:p|div|span)\b[^>]*>/gi, " ")
    .replace(/\*\*([^*]+)\*\*/g, "$1")
    .replace(/__([^_]+)__/g, "$1")
    .replace(/\\([~*\[\]_])/g, "$1")
    .replace(/\s+/g, " ")
    .trim();
}

function decodeBasicHtmlEntities(s: string): string {
  return s
    .replace(/&nbsp;/gi, " ")
    .replace(/&amp;/gi, "&")
    .replace(/&lt;/gi, "<")
    .replace(/&gt;/gi, ">")
    .replace(/&quot;/gi, '"')
    .replace(/&#39;/gi, "'");
}

function stripTagsToText(html: string): string {
  return decodeBasicHtmlEntities(
    html
      .replace(/<br\s*\/?>/gi, " ")
      .replace(/<[^>]+>/g, "")
  )
    .replace(/\s+/g, " ")
    .trim();
}

function isPurelyNumericDataText(text: string): boolean {
  const t = text.trim();
  if (!t) return false;
  // 순수 수치, 증감 기호(△, ▲, -, +), 백분율, 소수점, 천단위 쉼표, 결측 기호(-, ·)만 있는 데이터 셀 판별
  if (/^[-–—·.]+$/.test(t)) return true;
  return /^[△▲▼+-]?\s*\d[\d,.\s/%()~～-]*$/.test(t) && !/[가-힣A-Za-z]/.test(t);
}

function isTableCaptionText(text: string): boolean {
  const t = text.trim();
  if (!t || t.length > 140) return false;
  return /^(?:\[?\s*표\s*[\dⅠⅡⅢⅣⅤⅥⅦⅧⅨⅩ-]|<\s*표\s*[\dⅠⅡⅢⅣⅤⅥⅦⅧⅨⅩ-]|Table\s+\d)/i.test(t);
}

function parseHtmlTableToPlacements(tableHtml: string): {
  placements: GridPlacement[];
  numRows: number;
  numCols: number;
} | null {
  if ((tableHtml.match(/<table\b/gi) ?? []).length >= 2) {
    return null;
  }
  const trMatches = Array.from(tableHtml.matchAll(/<tr\b[^>]*>([\s\S]*?)<\/tr>/gi));
  if (trMatches.length === 0) return null;

  const rowSpecs: ParsedCellSpec[][] = [];
  const totalTrs = trMatches.length;

  for (let rIdx = 0; rIdx < totalTrs; rIdx++) {
    const trBody = trMatches[rIdx][1];
    const inThead = false;
    const cellMatches = Array.from(
      trBody.matchAll(/<(th|td)\b([^>]*)>([\s\S]*?)<\/\1>/gi)
    );
    const specs: ParsedCellSpec[] = [];
    for (const cm of cellMatches) {
      const tag = cm[1].toLowerCase();
      const attrs = cm[2] ?? "";
      const rawInner = (cm[3] ?? "").trim();
      const rsMatch = attrs.match(/\browspan\s*=\s*"?(\d+)"?/i);
      const csMatch = attrs.match(/\bcolspan\s*=\s*"?(\d+)"?/i);
      let rowspan = rsMatch ? parseInt(rsMatch[1], 10) : 1;
      let colspan = csMatch ? parseInt(csMatch[1], 10) : 1;
      if (rsMatch && rsMatch[1] === "0") {
        rowspan = Math.max(1, totalTrs - rIdx);
      }
      if (!Number.isFinite(rowspan) || rowspan < 1) rowspan = 1;
      if (!Number.isFinite(colspan) || colspan < 1) colspan = 1;

      const cleanedInner = cleanCellInnerHtml(rawInner);
      specs.push({
        text: stripTagsToText(cleanedInner),
        innerHtml: cleanedInner,
        rowspan,
        colspan,
        isHeader: tag === "th" || inThead,
      });
    }
    rowSpecs.push(specs);
  }

  // 2차원 점유 격자 배치
  const grid: number[][] = [];
  const placements: GridPlacement[] = [];
  let maxCols = 0;

  const ensureGridRow = (r: number) => {
    while (grid.length <= r) {
      grid.push([]);
    }
  };

  for (let r = 0; r < rowSpecs.length; r++) {
    ensureGridRow(r);
    let c = 0;
    for (const spec of rowSpecs[r]) {
      while (grid[r][c] !== undefined) {
        c++;
      }
      const id = placements.length;
      const p: GridPlacement = {
        id,
        row: r,
        col: c,
        rowspan: spec.rowspan,
        colspan: spec.colspan,
        text: spec.text,
        innerHtml: spec.innerHtml,
        isHeader: spec.isHeader,
      };
      placements.push(p);
      for (let dr = 0; dr < spec.rowspan; dr++) {
        ensureGridRow(r + dr);
        for (let dc = 0; dc < spec.colspan; dc++) {
          grid[r + dr][c + dc] = id;
        }
      }
      maxCols = Math.max(maxCols, c + spec.colspan);
      c += spec.colspan;
    }
  }

  if (placements.length === 0 || maxCols === 0) return null;
  return {
    placements,
    numRows: grid.length,
    numCols: maxCols,
  };
}

function rebuildHtmlFromPlacements(
  placements: readonly GridPlacement[],
  activeRows: readonly number[],
  activeCols: readonly number[]
): string {
  if (activeRows.length === 0 || activeCols.length === 0) return "";
  const rowMap = new Map<number, number>();
  activeRows.forEach((oldR, newR) => rowMap.set(oldR, newR));
  const colMap = new Map<number, number>();
  activeCols.forEach((oldC, newC) => colMap.set(oldC, newC));

  interface MappedCell {
    row: number;
    col: number;
    rowspan: number;
    colspan: number;
    innerHtml: string;
    text: string;
    isHeader: boolean;
  }

  const mapped: MappedCell[] = [];
  for (const p of placements) {
    const keptRows: number[] = [];
    for (let r = p.row; r < p.row + p.rowspan; r++) {
      const nr = rowMap.get(r);
      if (nr !== undefined) keptRows.push(nr);
    }
    const keptCols: number[] = [];
    for (let c = p.col; c < p.col + p.colspan; c++) {
      const nc = colMap.get(c);
      if (nc !== undefined) keptCols.push(nc);
    }
    if (keptRows.length === 0 || keptCols.length === 0) continue;

    mapped.push({
      row: keptRows[0],
      col: keptCols[0],
      rowspan: keptRows.length,
      colspan: keptCols.length,
      innerHtml: p.innerHtml,
      text: p.text,
      isHeader: p.isHeader,
    });
  }

  if (mapped.length === 0) return "";

  mapped.sort((a, b) => a.row - b.row || a.col - b.col);

  let R = activeRows.length;
  const C = activeCols.length;

  // 1) 충돌 없는 2차원 점유 격자(occ[r][c] = mapped index | -1) 구축
  const buildCleanGrid = (cells: MappedCell[], rowsCount: number) => {
    const occ: number[][] = Array.from({ length: rowsCount }, () =>
      new Array<number>(C).fill(-1)
    );
    const clean: MappedCell[] = [];
    for (const raw of cells) {
      if (raw.row < 0 || raw.row >= rowsCount || raw.col < 0 || raw.col >= C) continue;
      let startCol = raw.col;
      while (startCol < C && occ[raw.row][startCol] !== -1) {
        startCol++;
      }
      if (startCol >= C) continue;

      let maxColspan = Math.min(raw.colspan, C - startCol);
      for (let dc = 1; dc < maxColspan; dc++) {
        if (occ[raw.row][startCol + dc] !== -1) {
          maxColspan = dc;
          break;
        }
      }
      let maxRowspan = Math.min(raw.rowspan, rowsCount - raw.row);
      for (let dr = 1; dr < maxRowspan; dr++) {
        let blocked = false;
        for (let dc = 0; dc < maxColspan; dc++) {
          if (occ[raw.row + dr][startCol + dc] !== -1) {
            blocked = true;
            break;
          }
        }
        if (blocked) {
          maxRowspan = dr;
          break;
        }
      }

      const idx = clean.length;
      const placed: MappedCell = {
        ...raw,
        col: startCol,
        colspan: Math.max(1, maxColspan),
        rowspan: Math.max(1, maxRowspan),
      };
      clean.push(placed);
      for (let dr = 0; dr < placed.rowspan; dr++) {
        for (let dc = 0; dc < placed.colspan; dc++) {
          occ[placed.row + dr][placed.col + dc] = idx;
        }
      }
    }
    return { clean, occ };
  };

  let { clean: gridCells, occ } = buildCleanGrid(mapped, R);
  if (gridCells.length === 0) return "";

  // 2) 다단 계층 컬럼 헤더 범위(headerBandEnd) 추정
  const computeHeaderBandEnd = (cells: readonly MappedCell[], rowsCount: number): number => {
    let hEnd = 0;
    for (const m of cells) {
      if (m.row === 0 && m.rowspan > 1 && m.rowspan <= Math.min(4, rowsCount - 1)) {
        hEnd = Math.max(hEnd, m.rowspan - 1);
      }
    }
    for (let r = 0; r <= Math.min(2, hEnd + 1); r++) {
      if (r + 1 >= rowsCount) break;
      const rowCells = cells.filter((m) => m.row === r);
      const hasGroupColspan = rowCells.some((m) => m.colspan >= 2 && m.text.length > 0);
      if (!hasGroupColspan) continue;
      const nextRowCells = cells.filter((m) => m.row === r + 1 && m.text.length > 0);
      const numericCount = nextRowCells.filter((m) => isPurelyNumericDataText(m.text)).length;
      if (nextRowCells.length > 0 && numericCount * 2 < nextRowCells.length) {
        hEnd = Math.max(hEnd, r + 1);
      }
    }
    return hEnd;
  };

  let headerBandEnd = computeHeaderBandEnd(gridCells, R);

  // 3) PDF 줄바꿈으로 인해 별도 <tr>로 쪼개진 다중 줄 파편 행(Continuation Row) 자동 병합
  const SUMMARY_ROW_RE = /^(?:합\s*계|소\s*계|총\s*계|계|평\s*균|total|subtotal|sum)$/i;
  if (C >= 3 && R >= headerBandEnd + 3) {
    const removedRows = new Set<number>();
    for (let r = headerBandEnd + 2; r < R; r++) {
      if (removedRows.has(r - 1)) continue;
      // r행에 위에서 내려오는 rowspan이 하나라도 걸려 있으면 구조 행이므로 건드리지 않음
      let hasSpanFromAbove = false;
      for (let c = 0; c < C; c++) {
        const cid = occ[r][c];
        if (cid !== -1 && gridCells[cid].row < r) {
          hasSpanFromAbove = true;
          break;
        }
      }
      if (hasSpanFromAbove) continue;

      const curRowCells = gridCells.filter((m) => m.row === r);
      if (curRowCells.some((m) => m.rowspan > 1 || m.colspan > 1)) continue;
      const curNonEmpty = curRowCells.filter((m) => m.text.length > 0);
      if (
        curNonEmpty.length === 0 ||
        curNonEmpty.length > Math.max(1, Math.floor(C * 0.34))
      ) {
        continue;
      }
      if (
        curNonEmpty.some(
          (m) => isPurelyNumericDataText(m.text) || SUMMARY_ROW_RE.test(m.text.trim())
        )
      ) {
        continue;
      }

      // 직전 행(r-1)이 데이터로 충실히 채워져 있고, 파편 열의 직전 셀도 단일 비숫자 셀인지 확인
      let prevFilledCols = 0;
      for (let c = 0; c < C; c++) {
        const pid = occ[r - 1][c];
        if (pid !== -1 && gridCells[pid].text.length > 0) prevFilledCols++;
      }
      if (prevFilledCols < Math.max(2, Math.ceil(C * 0.55))) continue;

      // 직전 셀이 열린 괄호·연결 부호로 끝났거나 파편 셀이 닫는 괄호·기관/지표 접미사로 끝나는 명백한 줄바꿈 끊김일 때만 안전 병합
      let canMergeAll = true;
      for (const frag of curNonEmpty) {
        const pid = occ[r - 1][frag.col];
        if (pid === -1) {
          canMergeAll = false;
          break;
        }
        const prevCell = gridCells[pid];
        if (
          prevCell.row !== r - 1 ||
          prevCell.col !== frag.col ||
          prevCell.rowspan !== 1 ||
          prevCell.colspan !== 1 ||
          prevCell.text.length === 0 ||
          isPurelyNumericDataText(prevCell.text)
        ) {
          canMergeAll = false;
          break;
        }
        const prevTrim = prevCell.text.trim();
        const fragTrim = frag.text.trim();
        const openParens =
          (prevTrim.match(/[(\[（]/g)?.length ?? 0) >
          (prevTrim.match(/[)\]）]/g)?.length ?? 0);
        const endsConnector = /[,·/~\-–—및등의에을를과와]$/.test(prevTrim);
        const closesParens = /^[^(\[（]*[)\]）]$/.test(fragTrim);
        const shortTailSuffix =
          prevTrim.length >= 3 &&
          fragTrim.length <= 4 &&
          /^(?:연구원|진흥원|위원회|공사|공단|센터|협회|학회|본부|부문|사업|율|비율|현황|기준)$/.test(fragTrim);
        if (!openParens && !endsConnector && !closesParens && !shortTailSuffix) {
          canMergeAll = false;
          break;
        }
      }
      if (!canMergeAll) continue;

      for (const frag of curNonEmpty) {
        const prevCell = gridCells[occ[r - 1][frag.col]];
        prevCell.text = `${prevCell.text} ${frag.text}`.replace(/\s+/g, " ").trim();
        prevCell.innerHtml = `${prevCell.innerHtml} ${frag.innerHtml}`
          .replace(/\s+/g, " ")
          .trim();
      }
      removedRows.add(r);
    }

    if (removedRows.size > 0) {
      const compressRow = new Map<number, number>();
      let nextR = 0;
      for (let r = 0; r < R; r++) {
        if (!removedRows.has(r)) {
          compressRow.set(r, nextR++);
        }
      }
      const surviving: MappedCell[] = [];
      for (const m of gridCells) {
        if (removedRows.has(m.row)) continue;
        const nr = compressRow.get(m.row);
        if (nr === undefined) continue;
        let span = 0;
        for (let rr = m.row; rr < m.row + m.rowspan; rr++) {
          if (!removedRows.has(rr)) span++;
        }
        surviving.push({ ...m, row: nr, rowspan: Math.max(1, span) });
      }
      R = nextR;
      const rebuiltGrid = buildCleanGrid(surviving, R);
      gridCells = rebuiltGrid.clean;
      occ = rebuiltGrid.occ;
      headerBandEnd = computeHeaderBandEnd(gridCells, R);
    }
  }

  // 4) 상단 그룹 헤더 빈 슬롯 colspan 치유 + 본문 좌측 스텁 암묵적 rowspan(반복 생략) 치유 + 3단 계층 스텁 판별
  // 4-A) 상단 헤더 대역(r <= headerBandEnd)에서 그룹 헤더 오른쪽의 단일 빈 슬롯(<td></td>)을 colspan으로 흡수
  if (C >= 3 && headerBandEnd >= 1) {
    let headerSpanChanged = false;
    for (let r = 0; r < headerBandEnd; r++) {
      for (let c = 0; c < C - 1; c++) {
        const cid = occ[r][c];
        if (cid === -1) continue;
        const hCell = gridCells[cid];
        if (hCell.row !== r || hCell.col + hCell.colspan - 1 !== c || hCell.text.length === 0) {
          continue;
        }
        let nextC = c + 1;
        while (nextC < C) {
          const nid = occ[r][nextC];
          if (nid === -1) break;
          const nCell = gridCells[nid];
          // 오른쪽 칸이 (r, nextC)에서 시작하는 1x1 빈 셀이고, 바로 아래 행(r+1)에는 실제 하위 헤더가 존재할 때만 흡수
          const belowId = occ[r + 1]?.[nextC] ?? -1;
          const belowHasText = belowId !== -1 && gridCells[belowId].text.length > 0;
          if (
            nCell.row === r &&
            nCell.col === nextC &&
            nCell.rowspan === 1 &&
            nCell.colspan === 1 &&
            nCell.text.length === 0 &&
            belowHasText
          ) {
            hCell.colspan += 1;
            nCell.col = -1; // 제거 마킹
            headerSpanChanged = true;
            nextC++;
          } else {
            break;
          }
        }
      }
    }
    if (headerSpanChanged) {
      const rebuilt = buildCleanGrid(
        gridCells.filter((m) => m.col >= 0),
        R
      );
      gridCells = rebuilt.clean;
      occ = rebuilt.occ;
    }
  }

  const bodyRowsCount = R - (headerBandEnd + 1);
  let col0IsStub = false;
  let col1IsSubStub = false;
  let col2IsSubSubStub = false;
  if (bodyRowsCount >= 2 && C >= 2) {
    const col0Body = gridCells.filter(
      (m) => m.row > headerBandEnd && m.col === 0 && m.text.length > 0
    );
    const col0NonNum = col0Body.filter((m) => !isPurelyNumericDataText(m.text)).length;
    col0IsStub = col0Body.length > 0 && col0NonNum * 2 >= col0Body.length;

    // 4-B) 좌측 스텁 열(col = 0)의 반복 생략 빈 셀(Implicit Rowspan / Ditto) 치유:
    //      위 행 col=0에 비수치 분류명이 있고 아래 행 col=0이 1x1 빈 셀이면서 우측(col>=1)에 실제 데이터가 존재하면 rowspan 확장
    if (col0IsStub && C >= 3) {
      let stubSpanChanged = false;
      for (let r = headerBandEnd + 1; r < R - 1; r++) {
        const cid = occ[r][0];
        if (cid === -1) continue;
        const sCell = gridCells[cid];
        if (
          sCell.col !== 0 ||
          sCell.colspan !== 1 ||
          sCell.row + sCell.rowspan - 1 !== r ||
          sCell.text.length === 0 ||
          isPurelyNumericDataText(sCell.text) ||
          SUMMARY_ROW_RE.test(sCell.text.trim())
        ) {
          continue;
        }
        let nr = r + 1;
        while (nr < R) {
          const belowId = occ[nr][0];
          if (belowId === -1) break;
          const bCell = gridCells[belowId];
          const rightHasData = gridCells.some(
            (m) => m.row === nr && m.col >= 1 && m.text.length > 0
          );
          if (
            bCell.row === nr &&
            bCell.col === 0 &&
            bCell.rowspan === 1 &&
            bCell.colspan === 1 &&
            bCell.text.length === 0 &&
            rightHasData
          ) {
            sCell.rowspan += 1;
            bCell.col = -1;
            stubSpanChanged = true;
            nr++;
          } else {
            break;
          }
        }
      }
      if (stubSpanChanged) {
        const rebuilt = buildCleanGrid(
          gridCells.filter((m) => m.col >= 0),
          R
        );
        gridCells = rebuilt.clean;
        occ = rebuilt.occ;
      }
    }

    const col0Updated = gridCells.filter(
      (m) => m.row > headerBandEnd && m.col === 0 && m.text.length > 0
    );
    const col0HasMultiRowGroup = col0Updated.some((m) => m.rowspan >= 2);
    if (col0IsStub && C >= 3) {
      const col1Body = gridCells.filter(
        (m) => m.row > headerBandEnd && m.col === 1 && m.text.length > 0
      );
      const col1NonNum = col1Body.filter((m) => !isPurelyNumericDataText(m.text)).length;
      col1IsSubStub =
        (col0HasMultiRowGroup && col1Body.length > 0 && col1NonNum * 2 >= col1Body.length) ||
        (col1Body.length >= 2 && col1NonNum * 4 >= col1Body.length * 3);

      // col = 1 서브 스텁도 부모 col = 0 그룹 내부에서 반복 생략 빈 셀이 있으면 안전하게 rowspan 확장
      if (col1IsSubStub && C >= 4) {
        let subSpanChanged = false;
        for (let r = headerBandEnd + 1; r < R - 1; r++) {
          const cid = occ[r][1];
          if (cid === -1) continue;
          const s1 = gridCells[cid];
          if (
            s1.col !== 1 ||
            s1.colspan !== 1 ||
            s1.row + s1.rowspan - 1 !== r ||
            s1.text.length === 0 ||
            isPurelyNumericDataText(s1.text) ||
            SUMMARY_ROW_RE.test(s1.text.trim())
          ) {
            continue;
          }
          const parentId = occ[r][0];
          let nr = r + 1;
          while (nr < R) {
            // 반드시 같은 부모 대분류(col=0) 범위 내부에서만 확장
            if (parentId !== -1 && occ[nr][0] !== parentId) break;
            const b1Id = occ[nr][1];
            if (b1Id === -1) break;
            const b1 = gridCells[b1Id];
            const rightHasData = gridCells.some(
              (m) => m.row === nr && m.col >= 2 && m.text.length > 0
            );
            if (
              b1.row === nr &&
              b1.col === 1 &&
              b1.rowspan === 1 &&
              b1.colspan === 1 &&
              b1.text.length === 0 &&
              rightHasData
            ) {
              s1.rowspan += 1;
              b1.col = -1;
              subSpanChanged = true;
              nr++;
            } else {
              break;
            }
          }
        }
        if (subSpanChanged) {
          const rebuilt = buildCleanGrid(
            gridCells.filter((m) => m.col >= 0),
            R
          );
          gridCells = rebuilt.clean;
          occ = rebuilt.occ;
        }
      }

      // 4-C) 3단 계층 스텁(대분류 col=0 / 중분류 col=1 / 소분류 col=2) 승격
      if (col1IsSubStub && C >= 4) {
        const col1Updated = gridCells.filter(
          (m) => m.row > headerBandEnd && m.col === 1 && m.text.length > 0
        );
        const col1HasGroup = col1Updated.some((m) => m.rowspan >= 2);
        const col2Body = gridCells.filter(
          (m) => m.row > headerBandEnd && m.col === 2 && m.text.length > 0
        );
        const col2NonNum = col2Body.filter((m) => !isPurelyNumericDataText(m.text)).length;
        const rightHasNumeric = gridCells.some(
          (m) => m.row > headerBandEnd && m.col >= 3 && isPurelyNumericDataText(m.text)
        );
        col2IsSubSubStub =
          col1HasGroup &&
          rightHasNumeric &&
          col2Body.length >= 2 &&
          col2NonNum * 5 >= col2Body.length * 4;
      }
    }
  }

  for (const m of gridCells) {
    const isFourDigitYearHeader = /^(?:19|20)\d{2}(?:\s*년)?$/.test(m.text.trim());
    if (!m.text) {
      m.isHeader = false;
    } else if (
      m.row <= headerBandEnd &&
      (m.row === 0 || !isPurelyNumericDataText(m.text) || isFourDigitYearHeader)
    ) {
      m.isHeader = true;
    } else if (
      m.row > 0 &&
      m.row <= headerBandEnd &&
      isPurelyNumericDataText(m.text) &&
      !isFourDigitYearHeader
    ) {
      m.isHeader = false;
    } else if (col0IsStub && m.col === 0 && !isPurelyNumericDataText(m.text)) {
      m.isHeader = true;
    } else if (col1IsSubStub && m.col === 1 && !isPurelyNumericDataText(m.text)) {
      m.isHeader = true;
    } else if (col2IsSubSubStub && m.col === 2 && !isPurelyNumericDataText(m.text)) {
      m.isHeader = true;
    }
  }

  // 5) 100% 완전 직사각형(Watertight Rectangular) HTML 직렬화 — 빈 슬롯 <td></td> 패딩 및 전 행 <tr> 보장
  const lines: string[] = ["<table>"];
  for (let r = 0; r < R; r++) {
    lines.push(" <tr>");
    let c = 0;
    while (c < C) {
      const cid = occ[r][c];
      if (cid === -1) {
        lines.push("  <td></td>");
        c++;
        continue;
      }
      const cell = gridCells[cid];
      if (cell.row === r && cell.col === c) {
        const tag = cell.isHeader ? "th" : "td";
        const attrs: string[] = [];
        if (cell.colspan > 1) attrs.push(`colspan="${cell.colspan}"`);
        if (cell.rowspan > 1) attrs.push(`rowspan="${cell.rowspan}"`);
        const attrStr = attrs.length > 0 ? ` ${attrs.join(" ")}` : "";
        lines.push(`  <${tag}${attrStr}>${cell.innerHtml}</${tag}>`);
        c += cell.colspan;
      } else {
        // 위 행의 rowspan이 덮고 있는 슬롯은 HTML 규격에 따라 태그 생략
        c++;
      }
    }
    lines.push(" </tr>");
  }
  lines.push("</table>");
  return lines.join("\n");
}

/**
 * 단일 HTML `<table>`의 유령 빈 행·열 정리, 캡션/쪽번호 행 분리, 다단 `<th>` 승격 수행
 */
export function normalizeSingleHtmlTable(
  tableHtml: string,
  removeHeaderFooter: boolean
): string {
  const parsed = parseHtmlTableToPlacements(tableHtml);
  if (!parsed) return tableHtml;

  const { placements, numRows, numCols } = parsed;
  const nonEmptyCells = placements.filter((p) => p.text.length > 0);

  // 비어 있거나 쪽번호 1개만 들어 있는 장식용 미니 표 처리
  if (nonEmptyCells.length === 0) {
    return "";
  }
  if (nonEmptyCells.length === 1) {
    const onlyText = nonEmptyCells[0].text;
    if (removeHeaderFooter && (PAGE_NUMBER_LINE_RE.test(onlyText) || RUNNING_CHROME_EDGE_RE.test(onlyText))) {
      return "";
    }
    if (numRows <= 2 && numCols <= 2) {
      return onlyText;
    }
  }

  // 1행짜리 2~3칸 장식용 머리글/바닥글 미니 표(쪽번호 + 기관/문서명) 제거
  if (
    removeHeaderFooter &&
    numRows === 1 &&
    numCols <= 3 &&
    nonEmptyCells.length <= 3 &&
    nonEmptyCells.every((c) => c.text.length <= 44) &&
    nonEmptyCells.some((c) => PAGE_NUMBER_LINE_RE.test(c.text) || RUNNING_CHROME_EDGE_RE.test(c.text))
  ) {
    return "";
  }

  // 행별 / 열별 텍스트 존재 여부 확인
  const rowHasText = new Array<boolean>(numRows).fill(false);
  const colHasText = new Array<boolean>(numCols).fill(false);
  for (const p of nonEmptyCells) {
    for (let r = p.row; r < p.row + p.rowspan; r++) rowHasText[r] = true;
    for (let c = p.col; c < p.col + p.colspan; c++) colHasText[c] = true;
  }

  let extractedTopCaption = "";
  const activeRowSet = new Set<number>();
  for (let r = 0; r < numRows; r++) {
    if (rowHasText[r]) activeRowSet.add(r);
  }

  // 상단 0행이 전폭 단일 셀 표 제목([표 1-...] 등)이면 표 밖 상단 문단으로 분리
  if (numCols >= 2 && activeRowSet.has(0)) {
    const row0Cells = placements.filter((p) => p.row === 0 && p.text.length > 0);
    const nonEmptyColCount = colHasText.filter(Boolean).length;
    const spansAll =
      row0Cells.length === 1 &&
      row0Cells[0].rowspan === 1 &&
      row0Cells[0].colspan >= Math.max(2, nonEmptyColCount - 1);
    if (spansAll && isTableCaptionText(row0Cells[0].text) && activeRowSet.size >= 3) {
      extractedTopCaption = row0Cells[0].text;
      activeRowSet.delete(0);
    }
  }

  // 하단 마지막 행이 전폭 쪽번호("105 / 113" 등)인 경우 제거
  if (removeHeaderFooter && activeRowSet.size >= 2) {
    const sortedRows = Array.from(activeRowSet).sort((a, b) => a - b);
    const lastR = sortedRows[sortedRows.length - 1];
    const lastRowCells = placements.filter(
      (p) => p.row <= lastR && p.row + p.rowspan > lastR && p.text.length > 0
    );
    if (
      lastRowCells.length === 1 &&
      lastRowCells[0].row === lastR &&
      PAGE_NUMBER_LINE_RE.test(lastRowCells[0].text)
    ) {
      activeRowSet.delete(lastR);
    }
  }

  // 남은 활성 행 기준으로 100% 비어 있는 유령 열 제거
  const activeColHasText = new Array<boolean>(numCols).fill(false);
  for (const p of nonEmptyCells) {
    let inActiveRow = false;
    for (let r = p.row; r < p.row + p.rowspan; r++) {
      if (activeRowSet.has(r)) {
        inActiveRow = true;
        break;
      }
    }
    if (!inActiveRow) continue;
    for (let c = p.col; c < p.col + p.colspan; c++) {
      activeColHasText[c] = true;
    }
  }

  const activeRows = Array.from(activeRowSet).sort((a, b) => a - b);
  const activeCols: number[] = [];
  for (let c = 0; c < numCols; c++) {
    if (activeColHasText[c]) activeCols.push(c);
  }

  const rebuilt = rebuildHtmlFromPlacements(placements, activeRows, activeCols);
  if (!rebuilt) return extractedTopCaption;
  return extractedTopCaption ? `${extractedTopCaption}\n\n${rebuilt}` : rebuilt;
}

function replaceTopLevelHtmlTables(
  markdown: string,
  replacer: (tableHtml: string) => string
): string {
  const tagRe = /<\/?table\b[^>]*>/gi;
  let depth = 0;
  let startIdx = -1;
  let cursor = 0;
  const parts: string[] = [];
  let match: RegExpExecArray | null;

  while ((match = tagRe.exec(markdown)) !== null) {
    const token = match[0];
    const isClose = token.startsWith("</");
    if (!isClose) {
      if (depth === 0) {
        parts.push(markdown.slice(cursor, match.index));
        startIdx = match.index;
      }
      depth++;
    } else if (depth > 0) {
      depth--;
      if (depth === 0 && startIdx >= 0) {
        const endIdx = match.index + token.length;
        parts.push(replacer(markdown.slice(startIdx, endIdx)));
        cursor = endIdx;
        startIdx = -1;
      }
    }
  }
  parts.push(markdown.slice(cursor));
  return parts.join("");
}

/**
 * 마크다운 전체 내 모든 HTML `<table>` 정규화 및 불필요한 역슬래시 기호 이스케이프 해제
 */
export function normalizeMarkdownTablesAndEscapes(
  markdown: string,
  removeHeaderFooter: boolean
): string {
  if (!markdown) return "";

  const tableNormalized = replaceTopLevelHtmlTables(markdown, (tbl) =>
    normalizeSingleHtmlTable(tbl, removeHeaderFooter)
  );

  // kordoc 이 방출한 \~ \* \[ \] \_ 역슬래시 이스케이프 해제 (수식 제어어 \frac 등은 영문 뒤라 영향 없음)
  return tableNormalized
    .replace(/\\([~*\[\]_])/g, "$1")
    .replace(/\n{3,}/g, "\n\n")
    .trim();
}

function buildFlexibleChromeLineRegex(rawText: string): RegExp {
  const normalized = rawText
    .replace(/\\([~*\[\]_])/g, "$1")
    .replace(/\*\*|__/g, "")
    .trim();
  const tokens = normalized
    .split(/\s+/)
    .filter(Boolean)
    .map((tok) => tok.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"));
  const body = tokens.join("\\s+");
  return new RegExp(`^(?:[#*>\\-\\s*_]*)${body}(?:[*_\\s]*)$`, "m");
}

function estimatePageDimensions(blocks: readonly PdfBlockWithBbox[]): {
  pageWidth: number;
  pageHeight: number;
} {
  let maxRight = 0;
  let maxTop = 0;
  for (const b of blocks) {
    if (!b.bbox) continue;
    maxRight = Math.max(maxRight, b.bbox.x + Math.max(0, b.bbox.width));
    maxTop = Math.max(maxTop, b.bbox.y + Math.max(0, b.bbox.height));
  }
  // 가로형 A4 (842 x 595) / B5 (516 x 729) / 일반 세로형 A4·Letter (595 x 792~842) 자동 판별
  if (maxRight > 640 && maxTop <= 625) {
    return { pageWidth: Math.max(maxRight, 792), pageHeight: Math.max(maxTop, 595) };
  }
  if (maxRight <= 545 && maxTop <= 750) {
    return { pageWidth: Math.max(maxRight, 516), pageHeight: Math.max(maxTop, 729) };
  }
  return { pageWidth: Math.max(maxRight, 595), pageHeight: Math.max(maxTop, 792) };
}

/**
 * 단일 페이지 PDF 블록 기하 좌표(`bbox`) 및 가장자리 패턴 기반 러닝헤더·쪽번호·세로 탭 제거
 */
export function removeSinglePageGeometricChrome(
  markdown: string,
  blocks?: readonly PdfBlockWithBbox[]
): string {
  if (!markdown) return "";
  let out = markdown;

  // 1) PDF 블록 bbox가 제공된 경우: 용지 방향별 실제 높이 추정 후 상단/하단 러닝헤더·푸터·측면 세로 탭 식별
  if (blocks && blocks.length >= 2) {
    const { pageWidth: maxRight, pageHeight: maxTop } = estimatePageDimensions(blocks);

    const headChromeItems: Array<{ text: string; y: number; x: number }> = [];
    const tailChromeItems: Array<{ text: string; y: number; x: number }> = [];

    for (let i = 0; i < blocks.length; i++) {
      const b = blocks[i];
      if (!b.bbox || b.type === "table" || b.type === "image") continue;
      const rawTxt = (b.text ?? "").replace(/\s+/g, " ").trim();
      if (!rawTxt || rawTxt.length > 84) continue;

      const yBottom = b.bbox.y;
      const yTop = b.bbox.y + Math.max(0, b.bbox.height);
      const h = Math.max(0, b.bbox.height);

      // 같은 Y줄(좌우 분할 머리글 쌍)은 건너뛰고 실제 다음/이전 줄과의 수직 간격 계산
      let gapToNext = 999;
      for (let j = i + 1; j < blocks.length; j++) {
        const nb = blocks[j]?.bbox;
        if (!nb) continue;
        if (Math.abs(nb.y - yBottom) <= 4.5) continue;
        gapToNext = yBottom - (nb.y + Math.max(0, nb.height));
        break;
      }
      let gapToPrev = 999;
      for (let j = i - 1; j >= 0; j--) {
        const pb = blocks[j]?.bbox;
        if (!pb) continue;
        if (Math.abs(pb.y - yBottom) <= 4.5) continue;
        gapToPrev = pb.y - yTop;
        break;
      }

      // 표 단위 주석 (예: (단위 : 명), (단위: %), Unit : Person) 및 표/그림 캡션은 절대 제거 금지
      const isUnitAnnotation = /^[\(\[\s]*(?:단위|unit|기준)\s*[:：]/i.test(rawTxt);
      const isLargeMainTitle = h >= 13.5 || isTableCaptionText(rawTxt) || isUnitAnnotation;
      const isSentenceBody = rawTxt.length >= 24 && /(?:다|요|함|음|임)\.?$/.test(rawTxt);
      const isNumberedSectionTitle =
        /^(?:제\s*\d+\s*[장절편]|[ⅠⅡⅢⅣⅤⅥⅦⅧⅨⅩ]+\.|[1-9]\.\s+\S|[가-힣]\.\s+\S)/.test(rawTxt);
      const isRunningHeadSignal =
        PAGE_NUMBER_LINE_RE.test(rawTxt) || RUNNING_CHROME_EDGE_RE.test(rawTxt);
      const isIsolatedTopRunningHead =
        yBottom >= maxTop * 0.905 &&
        h <= 12.5 &&
        (gapToNext >= 14.0 || (yBottom >= maxTop * 0.925 && isRunningHeadSignal));

      if (
        i <= 5 &&
        yBottom >= maxTop * 0.895 &&
        h <= 13.2 &&
        !isLargeMainTitle &&
        !isSentenceBody &&
        (!isNumberedSectionTitle || isIsolatedTopRunningHead) &&
        (isRunningHeadSignal || yBottom >= maxTop * 0.915 || gapToNext >= 16.0)
      ) {
        headChromeItems.push({ text: rawTxt, y: yBottom, x: b.bbox.x });
        continue;
      }

      // 하단 가장자리 쪽번호 / 기관지 푸터 (표 주석 주), *, ※, 자료:, 출처:, 단위: 및 서술문은 보존)
      if (
        i >= Math.max(0, blocks.length - 8) &&
        yTop <= maxTop * 0.105 &&
        h <= 22.0 &&
        !FOOTNOTE_PREFIX_RE.test(rawTxt) &&
        !isUnitAnnotation &&
        !isSentenceBody &&
        (gapToPrev >= 10.0 || yTop <= maxTop * 0.085 || PAGE_NUMBER_LINE_RE.test(rawTxt))
      ) {
        tailChromeItems.push({ text: rawTxt, y: yBottom, x: b.bbox.x });
        continue;
      }

      // 좌·우측 바깥 여백의 세로 1~2글자 인덱스 탭 (예: 사 / 회 / · / 문 / 화)
      const isOuterSidebar = b.bbox.x <= maxRight * 0.055 || b.bbox.x >= maxRight * 0.915;
      if (isOuterSidebar && rawTxt.length <= 2) {
        if (i < blocks.length / 2) headChromeItems.push({ text: rawTxt, y: yBottom, x: b.bbox.x });
        else tailChromeItems.push({ text: rawTxt, y: yBottom, x: b.bbox.x });
      }
    }

    const expandSameLinePairs = (items: Array<{ text: string; y: number; x: number }>): string[] => {
      const texts: string[] = [];
      const sorted = [...items].sort((a, b) => b.y - a.y || a.x - b.x);
      let idx = 0;
      while (idx < sorted.length) {
        const rowGroup = [sorted[idx]];
        let next = idx + 1;
        while (next < sorted.length && Math.abs(sorted[next].y - sorted[idx].y) <= 4.5) {
          rowGroup.push(sorted[next]);
          next++;
        }
        if (rowGroup.length >= 2) {
          rowGroup.sort((a, b) => a.x - b.x);
          texts.push(rowGroup.map((g) => g.text).join(" "));
        }
        for (const g of rowGroup) {
          texts.push(g.text);
        }
        idx = next;
      }
      return texts;
    };

    const headChromeTexts = expandSameLinePairs(headChromeItems);
    const tailChromeTexts = expandSameLinePairs(tailChromeItems);

    // 앞쪽 420자 범위에서만 상단 러닝헤더 제거
    if (headChromeTexts.length > 0) {
      let headSlice = out.slice(0, 420);
      const rest = out.slice(420);
      for (const ht of headChromeTexts) {
        headSlice = headSlice.replace(buildFlexibleChromeLineRegex(ht), "");
      }
      out = `${headSlice}${rest}`;
    }

    // 뒤쪽 420자 범위에서만 하단 러닝푸터 제거
    if (tailChromeTexts.length > 0) {
      const splitPos = Math.max(0, out.length - 420);
      const body = out.slice(0, splitPos);
      let tailSlice = out.slice(splitPos);
      for (const tt of tailChromeTexts) {
        tailSlice = tailSlice.replace(buildFlexibleChromeLineRegex(tt), "");
      }
      out = `${body}${tailSlice}`;
    }
  }

  // 2) 텍스트 기반 최상단·최하단 잔여 쪽번호·기관 결합 푸터 및 연속 1글자 측면 탭(3줄 이상) 정리
  const paragraphs = out
    .split(/\n{2,}/)
    .map((p) => p.trim())
    .filter((p) => p.length > 0);

  while (
    paragraphs.length >= 2 &&
    (PAGE_NUMBER_LINE_RE.test(paragraphs[paragraphs.length - 1]) ||
      (RUNNING_CHROME_EDGE_RE.test(paragraphs[paragraphs.length - 1]) &&
        !FOOTNOTE_PREFIX_RE.test(paragraphs[paragraphs.length - 1])))
  ) {
    paragraphs.pop();
  }

  // 문서 끝에 붙은 3개 이상의 연속 1글자 세로 탭 파편(예: 사\n\n회\n\n·\n\n문\n\n화) 제거
  let trailingSingleCharRun = 0;
  for (let i = paragraphs.length - 1; i >= 0; i--) {
    if (paragraphs[i].length <= 2 && !/^\d+$/.test(paragraphs[i])) {
      trailingSingleCharRun++;
    } else {
      break;
    }
  }
  if (trailingSingleCharRun >= 3 && paragraphs.length > trailingSingleCharRun) {
    paragraphs.splice(paragraphs.length - trailingSingleCharRun, trailingSingleCharRun);
  }

  while (
    paragraphs.length >= 2 &&
    (PAGE_NUMBER_LINE_RE.test(paragraphs[0]) ||
      (RUNNING_CHROME_EDGE_RE.test(paragraphs[0]) && !isTableCaptionText(paragraphs[0])))
  ) {
    paragraphs.shift();
  }

  return paragraphs.join("\n\n").trim();
}
