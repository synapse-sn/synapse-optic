/**
 * 2단 다단 문서(수능 시험지·특허·약학 첨부문서) 위상 읽기 순서 교정기
 *
 * 원인:
 * - 페이지 하단 중앙 쪽번호("12 20") 등이 중앙 여백(Gutter)을 가로지르면 전역 수직 XY-Cut이 차단되어
 *   좌측 단(예: 29번 문항)과 우측 단(예: 30번 문항)이 y좌표 순으로 행 단위 인터리빙됨.
 * 해결:
 * - 상단 헤더 및 하단 바닥글/쪽번호 대역을 분리한 본문 영역에서 명확한 중앙 수직 여백이 존재하고,
 *   실제로 우측 단 블록이 좌측 단 블록보다 먼저 섞여 나온(Interleaved) 경우에만
 *   [상단 전폭 헤더] -> [좌측 단] -> [우측 단] -> [하단 바닥글/쪽번호] 순으로 무손실 재정렬합니다.
 */

export interface PositionedBlockLike {
  readonly type: string;
  readonly text?: string;
  readonly bbox?: {
    readonly page: number;
    readonly x: number;
    readonly y: number; // PDF pt (아래 원점, 위로 증가)
    readonly width: number;
    readonly height: number;
  };
  readonly table?: unknown;
}

export interface TwoColumnReorderResult<T extends PositionedBlockLike> {
  readonly reordered: boolean;
  readonly blocks: readonly T[];
}

/** 좌측 또는 우측 단일 컬럼 내부에서 상단 소제목 배지("단답형" 등)가 문항 첫 줄 아래로 밀린 역전만 미세 정렬 */
function fixIntraColumnTopBadgeInversion<T extends PositionedBlockLike>(colBlocks: readonly T[]): T[] {
  const arr = colBlocks.slice();
  for (let i = 1; i < arr.length; i++) {
    const prev = arr[i - 1];
    const curr = arr[i];
    if (!prev.bbox || !curr.bbox) continue;
    if (curr.type === "table" || prev.type === "table") continue;
    const prevTop = prev.bbox.y + prev.bbox.height;
    const currTop = curr.bbox.y + curr.bbox.height;
    const currBottom = curr.bbox.y;
    // PDF 좌표계는 y가 위로 증가: 뒤따라 나온 짧은 배지 블록이 앞 블록 상단보다 완전히 위에 있는 경우 교환
    if (
      currBottom >= prevTop - 2 &&
      currTop > prevTop + 8 &&
      (curr.text?.trim().length ?? 99) <= 16
    ) {
      arr[i - 1] = curr;
      arr[i] = prev;
    }
  }
  return arr;
}

export function solveTwoColumnInterleaving<T extends PositionedBlockLike>(
  blocks: readonly T[],
  pageWidthPt: number,
  pageHeightPt: number
): TwoColumnReorderResult<T> {
  if (blocks.length < 6 || pageWidthPt <= 100 || pageHeightPt <= 100) {
    return { reordered: false, blocks };
  }

  const gutterMin = pageWidthPt * 0.44;
  const gutterMax = pageWidthPt * 0.56;
  const midX = pageWidthPt * 0.5;
  const topHeaderY = pageHeightPt * 0.87;
  const bottomFooterY = pageHeightPt * 0.13;

  const leadingUnpositioned: T[] = [];
  const topHeaders: T[] = [];
  const bottomFooters: T[] = [];
  const bodyBlocks: T[] = [];

  for (const blk of blocks) {
    if (!blk.bbox) {
      if (blk.type === "image") {
        leadingUnpositioned.push(blk);
      } else {
        bodyBlocks.push(blk);
      }
      continue;
    }

    const x0 = blk.bbox.x;
    const x1 = blk.bbox.x + blk.bbox.width;
    const topY = blk.bbox.y + blk.bbox.height;
    const crossesCenter = x0 < gutterMax && x1 > gutterMin;

    if (topY >= topHeaderY && crossesCenter) {
      topHeaders.push(blk);
    } else if (topY <= bottomFooterY && (crossesCenter || blk.bbox.y <= pageHeightPt * 0.09)) {
      bottomFooters.push(blk);
    } else {
      bodyBlocks.push(blk);
    }
  }

  if (bodyBlocks.length < 6) {
    return { reordered: false, blocks };
  }

  const leftCol: T[] = [];
  const rightCol: T[] = [];
  const seqSides: Array<"L" | "R"> = [];

  for (const blk of bodyBlocks) {
    if (!blk.bbox) {
      return { reordered: false, blocks };
    }
    const x0 = blk.bbox.x;
    const x1 = blk.bbox.x + blk.bbox.width;
    // 본문 한가운데에 좌우 단을 가로지르는 전폭 블록이 하나라도 있으면 일반 단일단/복합 레이아웃이므로 원본 순서 보존
    if (x1 <= midX + pageWidthPt * 0.02) {
      leftCol.push(blk);
      seqSides.push("L");
    } else if (x0 >= midX - pageWidthPt * 0.02) {
      rightCol.push(blk);
      seqSides.push("R");
    } else {
      return { reordered: false, blocks };
    }
  }

  if (leftCol.length < 3 || rightCol.length < 3) {
    return { reordered: false, blocks };
  }

  // 이미 모든 L 블록이 R 블록보다 앞에 배치되어 있다면 정상 2단 순서이므로 수정 불필요
  let seenRight = false;
  let hasInterleaving = false;
  for (const side of seqSides) {
    if (side === "R") {
      seenRight = true;
    } else if (seenRight && side === "L") {
      hasInterleaving = true;
      break;
    }
  }

  if (!hasInterleaving) {
    return { reordered: false, blocks };
  }

  const cleanLeft = fixIntraColumnTopBadgeInversion(leftCol);
  const cleanRight = fixIntraColumnTopBadgeInversion(rightCol);

  // 하단 바닥글은 위(큰 y)에서 아래(작은 y) 순으로 정렬
  bottomFooters.sort((a, b) => (b.bbox?.y ?? 0) - (a.bbox?.y ?? 0));

  return {
    reordered: true,
    blocks: [
      ...leadingUnpositioned,
      ...topHeaders,
      ...cleanLeft,
      ...cleanRight,
      ...bottomFooters,
    ],
  };
}
