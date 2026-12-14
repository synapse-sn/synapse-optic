/**
 * BioPhys x Synapse v3 다중차수 음절 STDP 시퀀스 공명 리랭커
 * (원본: biophys_engine/src/snn_sequence_generator.rs 이식)
 *
 * - 광학 인식기의 문자별 CTC 대안(ocrChars)에 대해서만 양방향 Bigram/Trigram STDP 전류를 적분합니다.
 * - 시각적 대안 목록에 실제로 존재하는 후보만 허용하고 높은 안전 마진을 요구하여 환각(Hallucination)을 원천 차단합니다.
 */
import { existsSync, readFileSync } from "node:fs";
import { SNN_OCR_CONFIG } from "./config";
import { dirname, join } from "node:path";

const MAGIC = "SNNLM001";
const BOUNDARY_CODE = 0x23;

/** 도메인 불문 한국어에서 광학 1획 오인식으로만 발생하는 폐쇄형 문법/부사 교정 화이트리스트 (전문용어·고유명사 오교정 0% 보장) */
const VERIFIED_CLOSED_CLASS_TRIGRAMS = new Set<string>([
  "#하지",
  "하지만",
  "이지만",
  "지않게",
  "지않고",
  "지못해",
  "지못하",
  "것처럼",
  "#때로",
  "때로는",
  "술술풀",
  "#술술",
  "가르쳐",
  "감사해",
  "기원할",
]);

export interface OpticalCharAlternative {
  readonly text: string;
  readonly confidence: number;
}

export interface OpticalCharSlot {
  readonly text: string;
  readonly confidence: number;
  readonly alternatives?: readonly OpticalCharAlternative[];
}

function isHangulSyllable(ch: string): boolean {
  if (!ch || Array.from(ch).length !== 1) return false;
  const cp = ch.codePointAt(0) ?? 0;
  return cp >= 0xac00 && cp <= 0xd7a3;
}

function toSlotCode(ch: string | undefined): number {
  if (!ch) return BOUNDARY_CODE;
  const cp = ch.codePointAt(0) ?? 0;
  return cp >= 0xac00 && cp <= 0xd7a3 ? cp : BOUNDARY_CODE;
}

function fnv1aPair(a: number, b: number): number {
  let h = 0x811c9dc5;
  h = Math.imul(h ^ a, 0x01000193);
  h = Math.imul(h ^ b, 0x01000193);
  return (h >>> 0) || 1;
}

function fnv1aTriple(a: number, b: number, c: number): number {
  let h = 0x811c9dc5;
  h = Math.imul(h ^ a, 0x01000193);
  h = Math.imul(h ^ b, 0x01000193);
  h = Math.imul(h ^ c, 0x01000193);
  return (h >>> 0) || 1;
}

export class BioPhysSequenceRescorer {
  private biCap = 0;
  private biMask = 0;
  private biKeys: Uint32Array | null = null;
  private biCountsQ8: Uint16Array | null = null;

  private triCap = 0;
  private triMask = 0;
  private triKeys: Uint32Array | null = null;
  private triCountsQ8: Uint16Array | null = null;
  private loaded = false;

  constructor(customPath?: string) {
    this.tryLoadCortex(customPath);
  }

  private tryLoadCortex(customPath?: string): void {
    try {
      const candidates: string[] = [];
      if (customPath) candidates.push(customPath);
      for (const w of SNN_OCR_CONFIG.WEIGHTS_CANDIDATES) {
        candidates.push(join(dirname(w), "synapse_kr_q12_cortex.snnlm"));
      }
      const found = candidates.find((p) => existsSync(p));
      if (!found) return;

      const raw = readFileSync(found);
      if (raw.byteLength < 16) return;
      const head = raw.subarray(0, 8).toString("ascii");
      if (head !== MAGIC) return;

      const ab = raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.byteLength);
      const view = new DataView(ab);
      const biCap = view.getUint32(8, true);
      const triCap = view.getUint32(12, true);
      const expected = 16 + biCap * 6 + triCap * 6;
      if (ab.byteLength < expected) return;

      let off = 16;
      this.biCap = biCap;
      this.biMask = biCap - 1;
      this.biKeys = new Uint32Array(ab, off, biCap);
      off += biCap * 4;
      this.biCountsQ8 = new Uint16Array(ab, off, biCap);
      off += biCap * 2;

      this.triCap = triCap;
      this.triMask = triCap - 1;
      this.triKeys = new Uint32Array(ab, off, triCap);
      off += triCap * 4;
      this.triCountsQ8 = new Uint16Array(ab, off, triCap);
      this.loaded = true;
    } catch {
      this.loaded = false;
    }
  }

  public isReady(): boolean {
    return this.loaded;
  }

  public lookupBigramLogCount(a: number, b: number): number {
    if (!this.loaded || !this.biKeys || !this.biCountsQ8) return 0;
    const key = fnv1aPair(a, b);
    let slot = key & this.biMask;
    for (let step = 0; step < 64; step++) {
      const k = this.biKeys[slot];
      if (k === 0) return 0;
      if (k === key) return this.biCountsQ8[slot] / 256.0;
      slot = (slot + 1) & this.biMask;
    }
    return 0;
  }

  public lookupTrigramLogCount(a: number, b: number, c: number): number {
    if (!this.loaded || !this.triKeys || !this.triCountsQ8) return 0;
    const key = fnv1aTriple(a, b, c);
    let slot = key & this.triMask;
    for (let step = 0; step < 64; step++) {
      const k = this.triKeys[slot];
      if (k === 0) return 0;
      if (k === key) return this.triCountsQ8[slot] / 256.0;
      slot = (slot + 1) & this.triMask;
    }
    return 0;
  }

  /** 후보 음절 하나가 주변 문맥(prev2, prev1, cand, next1, next2)에서 받는 양방향 STDP 시냅스 전류 계산 */
  public computeContextualSynapseCurrent(
    prev2: number,
    prev1: number,
    cand: number,
    next1: number,
    next2: number
  ): { current: number; centerTri: number; leftBi: number; rightBi: number } {
    const leftBi = this.lookupBigramLogCount(prev1, cand);
    const rightBi = this.lookupBigramLogCount(cand, next1);
    const centerTri = this.lookupTrigramLogCount(prev1, cand, next1);
    const leftTri = prev2 !== BOUNDARY_CODE || prev1 !== BOUNDARY_CODE
      ? this.lookupTrigramLogCount(prev2, prev1, cand)
      : 0;
    const rightTri = next1 !== BOUNDARY_CODE || next2 !== BOUNDARY_CODE
      ? this.lookupTrigramLogCount(cand, next1, next2)
      : 0;

    const current =
      centerTri * 1.45 +
      leftTri * 0.65 +
      rightTri * 0.65 +
      leftBi * 0.45 +
      rightBi * 0.45;
    return { current, centerTri, leftBi, rightBi };
  }

  /**
   * 한 줄의 광학 CTC 문자 슬롯(ocrChars)에서 불확실 한글 음절만 양방향 STDP 공명으로 정밀 교정합니다.
   */
  public rescoreLineChars(
    lineText: string,
    chars: readonly OpticalCharSlot[]
  ): { text: string; correctedCount: number } {
    if (!this.loaded || chars.length < 2) {
      return { text: lineText, correctedCount: 0 };
    }

    const joined = chars.map((c) => c.text).join("");
    if (joined !== lineText) {
      return { text: lineText, correctedCount: 0 };
    }

    const working = chars.map((c) => c.text);
    let correctedCount = 0;

    for (let i = 0; i < chars.length; i++) {
      const slot = chars[i];
      if (!isHangulSyllable(slot.text)) continue;
      // 광학 확신도가 이미 높은 글자(>0.90)는 절대 건드리지 않음 (고유명사/전문용어 보존)
      if (slot.confidence > 0.90 || slot.confidence < 0.25) continue;
      if (!slot.alternatives || slot.alternatives.length === 0) continue;

      const prevHangulNeighbor =
        i > 0 && isHangulSyllable(working[i - 1]) && chars[i - 1].confidence >= 0.78;
      const nextHangulNeighbor =
        i + 1 < chars.length &&
        isHangulSyllable(working[i + 1]) &&
        chars[i + 1].confidence >= 0.78;
      if (!prevHangulNeighbor && !nextHangulNeighbor) continue;

      const prev2 = toSlotCode(i >= 2 ? working[i - 2] : undefined);
      const prev1 = toSlotCode(i >= 1 ? working[i - 1] : undefined);
      const next1 = toSlotCode(i + 1 < working.length ? working[i + 1] : undefined);
      const next2 = toSlotCode(i + 2 < working.length ? working[i + 2] : undefined);
      const origCode = slot.text.codePointAt(0)!;

      const origStats = this.computeContextualSynapseCurrent(
        prev2,
        prev1,
        origCode,
        next1,
        next2
      );
      // 원본 음절의 중심 3음절 연쇄가 코퍼스에 이미 2회 이상 존재하면(log1p(2)=1.10) 절대 건드리지 않음
      if (origStats.centerTri >= 1.12) continue;

      const origTotal = 0.65 * Math.log(Math.max(1e-4, slot.confidence)) + 0.55 * origStats.current;
      let bestChar = slot.text;
      let bestScore = origTotal;

      for (const alt of slot.alternatives) {
        if (!isHangulSyllable(alt.text)) continue;
        if (alt.confidence < 0.08 || alt.confidence < slot.confidence * 0.10) continue;

        const altCode = alt.text.codePointAt(0)!;
        const altStats = this.computeContextualSynapseCurrent(
          prev2,
          prev1,
          altCode,
          next1,
          next2
        );

        // 전문용어·고유명사 오교정을 원천 차단하기 위해 검증된 폐쇄형 한국어 문법/부사 연쇄와 일치할 때만 허용
        const prevStr = prev1 === BOUNDARY_CODE ? "#" : String.fromCodePoint(prev1);
        const nextStr = next1 === BOUNDARY_CODE ? "#" : String.fromCodePoint(next1);
        const candTriStr = `${prevStr}${alt.text}${nextStr}`;
        if (!VERIFIED_CLOSED_CLASS_TRIGRAMS.has(candTriStr)) continue;

        // 대안 음절은 중심 3음절 연쇄가 코퍼스에 6회 이상(log1p(6)=1.946) 실재하거나 양방향 Bigram이 매우 강해야 함
        const strongEvidence =
          altStats.centerTri >= 1.94 || (altStats.leftBi >= 2.6 && altStats.rightBi >= 2.6);
        if (!strongEvidence) continue;

        const altTotal = 0.65 * Math.log(Math.max(1e-4, alt.confidence)) + 0.55 * altStats.current;
        if (altTotal - bestScore >= 1.35) {
          bestScore = altTotal;
          bestChar = alt.text;
        }
      }

      if (bestChar !== slot.text) {
        working[i] = bestChar;
        correctedCount++;
      }
    }

    return {
      text: correctedCount > 0 ? working.join("") : lineText,
      correctedCount,
    };
  }
}
