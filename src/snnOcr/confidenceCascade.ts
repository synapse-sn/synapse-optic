/**
 * 막전위 불확실성 게이트 & STDP 온라인 폰트/패턴 캐스케이드 관리자 (BioPhys PID + Causal-WAL 연동)
 * - 신뢰도 마진(V_top1 - V_top2)이 높은 영역은 로컬 SNN 결과를 즉시 확정 (비용 $0)
 * - 저신뢰 영역만 PNG 패치로 잘라내 로컬 스페셜리스트/외부 폴백(OpticOcrEngineFn)에 선택적 에스컬레이션
 * - 확정된 결과는 STDP 시그니처 캐시 및 TemporalRingWal에 각인하여 재등장 시 즉시 재사용
 */
import { deflateSync } from "node:zlib";
import type { OpticOcrEngineFn } from "../ocr";
import { HomeostaticPidController, TemporalRingWal } from "./biophysConsensus";
import { SNN_OCR_CONFIG } from "./config";
import type { TableBBox } from "./htmlTableSerializer";

const CRC_TABLE: Uint32Array = (() => {
  const table = new Uint32Array(256);
  for (let n = 0; n < 256; n++) {
    let c = n;
    for (let k = 0; k < 8; k++) {
      c = (c & 1) !== 0 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    }
    table[n] = c >>> 0;
  }
  return table;
})();

function crc32(buf: Uint8Array): number {
  let c = 0xffffffff;
  for (let i = 0; i < buf.length; i++) {
    c = CRC_TABLE[(c ^ buf[i]) & 0xff] ^ (c >>> 8);
  }
  return (c ^ 0xffffffff) >>> 0;
}

function makePngChunk(type: string, data: Uint8Array): Uint8Array {
  const chunk = new Uint8Array(12 + data.length);
  const view = new DataView(chunk.buffer);
  view.setUint32(0, data.length, false);
  for (let i = 0; i < 4; i++) {
    chunk[4 + i] = type.charCodeAt(i);
  }
  chunk.set(data, 8);
  const crc = crc32(chunk.subarray(4, 8 + data.length));
  view.setUint32(8 + data.length, crc, false);
  return chunk;
}

/**
 * 순수 TypeScript + node:zlib 기반 8비트 그레이스케일 PNG 인코더 (저신뢰 BBox 크롭 전송용)
 */
export function encodeGrayscalePng(
  pixels: Uint8Array,
  width: number,
  height: number
): Uint8Array {
  if (width <= 0 || height <= 0 || pixels.length < width * height) {
    throw new Error(`유효하지 않은 PNG 인코딩 크기입니다: ${width}x${height}`);
  }

  const rawScanlines = new Uint8Array(height * (width + 1));
  for (let y = 0; y < height; y++) {
    const dstOff = y * (width + 1);
    rawScanlines[dstOff] = 0; // Filter None
    rawScanlines.set(pixels.subarray(y * width, (y + 1) * width), dstOff + 1);
  }

  const ihdr = new Uint8Array(13);
  const ihdrView = new DataView(ihdr.buffer);
  ihdrView.setUint32(0, width, false);
  ihdrView.setUint32(4, height, false);
  ihdr[8] = 8; // Bit depth 8
  ihdr[9] = 0; // Color type 0 (Grayscale)
  ihdr[10] = 0;
  ihdr[11] = 0;
  ihdr[12] = 0;

  const compressed = new Uint8Array(deflateSync(rawScanlines));
  const signature = new Uint8Array([137, 80, 78, 71, 13, 10, 26, 10]);
  const ihdrChunk = makePngChunk("IHDR", ihdr);
  const idatChunk = makePngChunk("IDAT", compressed);
  const iendChunk = makePngChunk("IEND", new Uint8Array(0));

  const out = new Uint8Array(
    signature.length + ihdrChunk.length + idatChunk.length + iendChunk.length
  );
  let pos = 0;
  for (const part of [signature, ihdrChunk, idatChunk, iendChunk]) {
    out.set(part, pos);
    pos += part.length;
  }
  return out;
}

/**
 * 크롭 패치의 8x4 이진 잉크 시그니처 해시 계산 (STDP 온라인 폰트/패턴 캐싱용)
 */
export function computePatchSignature(
  pixels: Uint8Array,
  imgWidth: number,
  imgHeight: number,
  bbox: TableBBox
): string {
  const x0 = Math.max(0, Math.min(imgWidth, bbox.x));
  const y0 = Math.max(0, Math.min(imgHeight, bbox.y));
  const x1 = Math.max(x0, Math.min(imgWidth, bbox.x + bbox.width));
  const y1 = Math.max(y0, Math.min(imgHeight, bbox.y + bbox.height));
  const cw = x1 - x0;
  const ch = y1 - y0;
  if (cw === 0 || ch === 0) return "empty";

  const cols = 8;
  const rows = 4;
  let bits = 0;
  for (let r = 0; r < rows; r++) {
    const sy0 = y0 + Math.floor((r * ch) / rows);
    const sy1 = Math.max(sy0 + 1, y0 + Math.floor(((r + 1) * ch) / rows));
    for (let c = 0; c < cols; c++) {
      const sx0 = x0 + Math.floor((c * cw) / cols);
      const sx1 = Math.max(sx0 + 1, x0 + Math.floor(((c + 1) * cw) / cols));
      let sum = 0;
      let cnt = 0;
      for (let y = sy0; y < sy1; y++) {
        for (let x = sx0; x < sx1; x++) {
          sum += 255 - pixels[y * imgWidth + x];
          cnt++;
        }
      }
      if (cnt > 0 && sum / cnt >= 30) {
        bits |= 1 << (r * cols + c);
      }
    }
  }
  return `${cw}x${ch}:${(bits >>> 0).toString(16)}`;
}

export interface PatchResolveCandidate {
  readonly id: string;
  readonly bbox: TableBBox;
  readonly localText: string;
  readonly confidenceMargin: number;
}

export interface PatchResolveOutput {
  readonly text: string;
  readonly source:
    | "local_snn"
    | "stdp_cache"
    | "vlm_escalated"
    | "local_specialist_consensus"
    | "local_fallback";
  readonly escalated: boolean;
  readonly stdpCacheHit: boolean;
}

export class ConfidenceCascadeResolver {
  private readonly stdpCache = new Map<string, string>();
  public readonly pidController: HomeostaticPidController;
  public readonly wal: TemporalRingWal;

  constructor(
    private readonly marginThreshold: number = SNN_OCR_CONFIG.DEFAULT_CONFIDENCE_MARGIN_THRESHOLD,
    private readonly maxEscalationRatio: number = SNN_OCR_CONFIG.DEFAULT_MAX_ESCALATION_RATIO
  ) {
    this.pidController = new HomeostaticPidController(marginThreshold);
    this.wal = new TemporalRingWal();
  }

  public getStdpCacheSize(): number {
    return this.stdpCache.size;
  }

  public clearStdpCache(): void {
    this.stdpCache.clear();
  }

  /**
   * 전체 후보 중 막전위 마진이 임계치 미만인 패치만 선별해 폴백 엔진으로 위임하고 STDP 캐시 및 Causal-WAL에 기록합니다.
   */
  public async resolveCandidates(
    fullGrayPixels: Uint8Array,
    imgWidth: number,
    imgHeight: number,
    candidates: readonly PatchResolveCandidate[],
    fallbackEngine?: OpticOcrEngineFn
  ): Promise<Map<string, PatchResolveOutput>> {
    const out = new Map<string, PatchResolveOutput>();
    if (candidates.length === 0) return out;

    const meanMargin =
      candidates.reduce((acc, c) => acc + c.confidenceMargin, 0) / candidates.length;
    const pidOut = this.pidController.step(meanMargin);
    this.wal.append(
      "HOMEOSTATIC_CHECKPOINT",
      "page_cascade",
      `meanMargin=${meanMargin.toFixed(2)},forget=${pidOut.recommendedForgettingRate.toFixed(2)}`,
      pidOut.controlSignal
    );

    const maxEscalations = Math.max(1, Math.ceil(candidates.length * this.maxEscalationRatio));
    const uncertain: Array<{ cand: PatchResolveCandidate; sig: string }> = [];

    for (const cand of candidates) {
      if (cand.confidenceMargin >= this.marginThreshold) {
        out.set(cand.id, {
          text: cand.localText,
          source: "local_snn",
          escalated: false,
          stdpCacheHit: false,
        });
        continue;
      }

      const sig = computePatchSignature(fullGrayPixels, imgWidth, imgHeight, cand.bbox);
      const cached = this.stdpCache.get(sig);
      if (cached !== undefined) {
        out.set(cand.id, {
          text: cached,
          source: "stdp_cache",
          escalated: false,
          stdpCacheHit: true,
        });
        continue;
      }

      uncertain.push({ cand, sig });
    }

    uncertain.sort((a, b) => a.cand.confidenceMargin - b.cand.confidenceMargin);

    let escalatedCount = 0;
    for (const { cand, sig } of uncertain) {
      if (!fallbackEngine || escalatedCount >= maxEscalations) {
        out.set(cand.id, {
          text: cand.localText,
          source: "local_fallback",
          escalated: false,
          stdpCacheHit: false,
        });
        continue;
      }

      try {
        const crop = cropRegion(fullGrayPixels, imgWidth, imgHeight, cand.bbox);
        if (crop.width < 2 || crop.height < 2) {
          out.set(cand.id, {
            text: cand.localText,
            source: "local_fallback",
            escalated: false,
            stdpCacheHit: false,
          });
          continue;
        }
        const pngBytes = encodeGrayscalePng(crop.pixels, crop.width, crop.height);
        escalatedCount++;
        const resolved = (await fallbackEngine({ mimeType: "image/png", bytes: pngBytes })).trim();
        if (resolved) {
          this.rememberStdp(sig, resolved);
          this.wal.append("RULE_ASSERT", cand.id, `stdp_imprint:${sig}`, 1.0);
          out.set(cand.id, {
            text: resolved,
            source: "vlm_escalated",
            escalated: true,
            stdpCacheHit: false,
          });
        } else {
          out.set(cand.id, {
            text: cand.localText,
            source: "local_fallback",
            escalated: true,
            stdpCacheHit: false,
          });
        }
      } catch {
        out.set(cand.id, {
          text: cand.localText,
          source: "local_fallback",
          escalated: false,
          stdpCacheHit: false,
        });
      }
    }

    return out;
  }

  private rememberStdp(signature: string, confirmedText: string): void {
    if (
      this.stdpCache.size >= SNN_OCR_CONFIG.MAX_STDP_CACHE_SIZE &&
      !this.stdpCache.has(signature)
    ) {
      const oldest = this.stdpCache.keys().next().value;
      if (oldest !== undefined) {
        this.stdpCache.delete(oldest);
      }
    }
    this.stdpCache.set(signature, confirmedText);
  }
}

function cropRegion(
  pixels: Uint8Array,
  imgW: number,
  imgH: number,
  bbox: TableBBox
): { pixels: Uint8Array; width: number; height: number } {
  const x0 = Math.max(0, Math.min(imgW, bbox.x));
  const y0 = Math.max(0, Math.min(imgH, bbox.y));
  const x1 = Math.max(x0, Math.min(imgW, bbox.x + bbox.width));
  const y1 = Math.max(y0, Math.min(imgH, bbox.y + bbox.height));
  const cw = x1 - x0;
  const ch = y1 - y0;
  const out = new Uint8Array(cw * ch);
  for (let y = 0; y < ch; y++) {
    const srcOff = (y0 + y) * imgW + x0;
    out.set(pixels.subarray(srcOff, srcOff + cw), y * cw);
  }
  return { pixels: out, width: cw, height: ch };
}
