/**
 * 디스크 I/O 제로 인메모리 한국어 문서·표·글상자·크롬 합성기 (순수 정수 PRNG 기반)
 * - 부동소수점 난수 대신 결정론적 32비트 정수 연산으로 그레이스케일 문서 패치(`RawGrayscaleImage`)와
 *   4채널 정답 마스크(`[글줄 중심핵, 표 격자선, 머리·바닥글 크롬, 제목 영역]`)를 즉시 생성합니다.
 */
import type { RawGrayscaleImage } from "../snnOcr/nativeBridge";
import { SNN_TRAINER_CONFIG } from "./config";

export interface SyntheticDocSample {
  readonly image: RawGrayscaleImage;
  readonly targetMasks: Uint8Array;
  readonly gridWidth: number;
  readonly gridHeight: number;
}

class IntPrng {
  private s: number;
  constructor(seed: number) {
    this.s = (seed | 1) >>> 0;
  }
  public nextU32(): number {
    let x = this.s;
    x ^= x << 13;
    x ^= x >>> 17;
    x ^= x << 5;
    this.s = x >>> 0;
    return this.s;
  }
  public range(minIncl: number, maxExcl: number): number {
    if (maxExcl <= minIncl) return minIncl;
    return minIncl + (this.nextU32() % (maxExcl - minIncl));
  }
}

/** 글자 획의 고주파 수직·수평·대각 패턴을 모사하여 텍스트 줄을 렌더링하고 중심핵 마스크를 표시 */
function drawGlyphLine(
  pixels: Uint8Array,
  masks: Uint8Array,
  w: number,
  h: number,
  gw: number,
  x0: number,
  x1: number,
  y0: number,
  lineH: number,
  inkDark: number,
  isChrome: boolean,
  isHeading: boolean,
  rng: IntPrng
): void {
  const yEnd = Math.min(h, y0 + lineH);
  let curX = x0;
  while (curX + 6 <= x1) {
    const charW = isHeading ? rng.range(9, 13) : rng.range(6, 10);
    const cxEnd = Math.min(x1, curX + charW);
    for (let y = y0; y < yEnd; y++) {
      for (let x = curX; x < cxEnd; x++) {
        // 자모 획 밀도(~55%)와 미세 획 간격 모사
        const strokeHit = ((x * 3 + y * 5 + rng.range(0, 3)) & 3) !== 0;
        if (strokeHit) {
          pixels[y * w + x] = Math.max(8, inkDark + rng.range(-8, 12));
        }
      }
    }
    // 글줄 중심부(상하 20% 수축 Shrink Mask)에 마스크 기록 -> 인접 줄 분리 능력 확보
    const shrinkY0 = y0 + Math.max(1, Math.floor(lineH / 5));
    const shrinkY1 = Math.max(shrinkY0 + 1, yEnd - Math.max(1, Math.floor(lineH / 5)));
    for (let y = shrinkY0; y < shrinkY1; y++) {
      const gy = Math.floor(y / 4);
      for (let x = curX; x < cxEnd; x++) {
        const gx = Math.floor(x / 4);
        const base = (gy * gw + gx) * 4;
        if (isChrome) {
          masks[base + 2] = 1;
        } else {
          masks[base + 0] = 1;
          if (isHeading) masks[base + 3] = 1;
        }
      }
    }
    // 자간 또는 어절 공백
    curX = cxEnd + (rng.range(0, 5) === 0 ? rng.range(5, 9) : rng.range(1, 3));
  }
}

export function generateSyntheticDocSample(
  seed: number,
  width: number = SNN_TRAINER_CONFIG.SYNTH_PAGE_WIDTH,
  height: number = SNN_TRAINER_CONFIG.SYNTH_PAGE_HEIGHT
): SyntheticDocSample {
  const rng = new IntPrng(seed);
  const w = Math.floor(width / 4) * 4;
  const h = Math.floor(height / 4) * 4;
  const gw = Math.floor(w / 4);
  const gh = Math.floor(h / 4);

  const bgBase = rng.range(228, 250);
  const slopeX = rng.range(-12, 13);
  const pixels = new Uint8Array(w * h);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const shade = Math.floor((x * slopeX) / w) + rng.range(-4, 5);
      pixels[y * w + x] = Math.max(175, Math.min(255, bgBase + shade));
    }
  }

  const masks = new Uint8Array(gh * gw * 4);
  const inkDark = rng.range(18, 55);

  // 1) 상단 러닝헤더 크롬 (50% 확률)
  if (rng.range(0, 2) === 1) {
    drawGlyphLine(pixels, masks, w, h, gw, 12, w - 40, 4, 8, inkDark + 25, true, false, rng);
  }

  // 2) 상단 문서 제목(Heading, 굵고 큰 글줄)
  const titleY = 20;
  drawGlyphLine(pixels, masks, w, h, gw, 16, w - 24, titleY, 14, inkDark, false, true, rng);

  // 3) 본문 일반 텍스트 줄 2~3개
  let curY = titleY + 22;
  const bodyLines = rng.range(2, 4);
  for (let li = 0; li < bodyLines && curY + 12 < h - 56; li++) {
    drawGlyphLine(pixels, masks, w, h, gw, 12, w - rng.range(14, 36), curY, 10, inkDark, false, false, rng);
    curY += rng.range(14, 18);
  }

  // 4) 레이아웃 시나리오 분기:
  //    - 35% 확률: 공책 줄무늬 + 단일 1x1 <보기> 사각 글상자 (하드 네거티브: 표 격자 아님! masks[ch=1]=0!)
  //    - 65% 확률: 정식 다행·다열 유선 표 격자 (masks[ch=1]=1)
  const isNotebookOrCalloutMode = rng.range(0, 20) < 7;

  if (isNotebookOrCalloutMode) {
    const boxTop = Math.min(h - 52, Math.max(curY + 4, 76));
    const boxBot = Math.min(h - 16, boxTop + 36);
    const boxLeft = 14;
    const boxRight = w - 14;

    // 1x1 <보기> 사각 테두리 (표 격자 채널 masks[base+1]을 0으로 유지하여 단일 글상자 오탐 억제 학습)
    for (let x = boxLeft; x <= boxRight; x++) {
      pixels[boxTop * w + x] = inkDark + 10;
      pixels[boxBot * w + x] = inkDark + 10;
    }
    for (let y = boxTop; y <= boxBot; y++) {
      pixels[y * w + boxLeft] = inkDark + 10;
      pixels[y * w + boxRight] = inkDark + 10;
    }
    // 상자 내부 지문 줄 2개 (line_core 채널만 1)
    if (boxTop + 14 < boxBot) {
      drawGlyphLine(pixels, masks, w, h, gw, boxLeft + 8, boxRight - 12, boxTop + 5, 9, inkDark + 6, false, false, rng);
    }
    if (boxTop + 27 < boxBot) {
      drawGlyphLine(pixels, masks, w, h, gw, boxLeft + 8, boxRight - 28, boxTop + 18, 9, inkDark + 6, false, false, rng);
    }
    // 빈 공책 가로줄 노이즈 (글자가 없는 순수 얇은 수평선 -> 모든 채널 0)
    const ruleY = Math.min(h - 14, boxBot + 6);
    if (ruleY + 2 < h - 12) {
      const faintRule = Math.max(150, bgBase - 34);
      for (let x = 8; x < w - 8; x++) {
        pixels[ruleY * w + x] = faintRule;
      }
    }
  } else {
    const tblTop = Math.min(h - 48, Math.max(curY + 4, 80));
    const tblRows = 2;
    const rowH = 16;
    const tblBot = Math.min(h - 14, tblTop + tblRows * rowH);
    const tblLeft = 12;
    const tblRight = w - 12;

    for (let r = 0; r <= tblRows; r++) {
      const ry = tblTop + r * rowH;
      if (ry + 2 >= h) continue;
      for (let dy = 0; dy < 2; dy++) {
        for (let x = tblLeft; x <= tblRight; x++) {
          pixels[(ry + dy) * w + x] = inkDark;
          masks[(Math.floor((ry + dy) / 4) * gw + Math.floor(x / 4)) * 4 + 1] = 1;
        }
      }
    }

    const cols = 3;
    const colW = Math.floor((tblRight - tblLeft) / cols);
    for (let c = 0; c <= cols; c++) {
      const cx = c === cols ? tblRight : tblLeft + c * colW;
      for (let y = tblTop; y <= tblBot; y++) {
        for (let dx = 0; dx < 2 && cx + dx < w; dx++) {
          pixels[y * w + cx + dx] = inkDark;
          masks[(Math.floor(y / 4) * gw + Math.floor((cx + dx) / 4)) * 4 + 1] = 1;
        }
      }
    }

    for (let r = 0; r < tblRows; r++) {
      const cellY = tblTop + r * rowH + 4;
      if (cellY + 8 >= tblBot) continue;
      for (let c = 0; c < cols; c++) {
        const cx0 = tblLeft + c * colW + 5;
        const cx1 = tblLeft + (c + 1) * colW - 5;
        if (cx1 - cx0 >= 12) {
          drawGlyphLine(pixels, masks, w, h, gw, cx0, cx1, cellY, 8, inkDark + 8, false, false, rng);
        }
      }
    }
  }

  // 5) 하단 쪽번호 바닥글 크롬 (60% 확률)
  if (rng.range(0, 5) >= 2 && h >= 20) {
    const footX = Math.floor(w / 2) - 12;
    drawGlyphLine(pixels, masks, w, h, gw, footX, footX + 24, h - 10, 8, inkDark + 20, true, false, rng);
  }

  return {
    image: { width: w, height: h, pixels },
    targetMasks: masks,
    gridWidth: gw,
    gridHeight: gh,
  };
}
