/**
 * BioPhys x Synapse v3 초학제적 진실 합의 및 능동 추론 제어 모듈
 *
 * 대화 be4005a2-980b-4372-8043-867349d7b479 (biophys_engine) 핵심 자산 이식:
 * 1. HangulJamoSpikeAnalyzer: 한글 음절 3채널 자모 분해, 음운 전이 전류, 한국어 조사/어미 어간 분석
 * 2. CausalGraveyardStore: OCR 실패 가설 묘지 (고립 자모, 천단위 쉼표 깨짐, 원문자 손실, 반복 발작 억제)
 * 3. HomeostaticPidController & ActiveInferenceEpistemicGate: 예상 자유 에너지(EFE) 기반 동적 라우팅
 * 4. TemporalRingWal: 2의 거듭제곱 링버퍼 기반 무잠금 Causal-WAL (asOfLsn 0ms 스냅샷)
 * 5. VcgTruthfulConsensusArbiter: 좌뇌(20.18MB SNN-OCR) x 우뇌(2D ONNX 스페셜리스트) VCG 진실 합의 및 원문자 외과적 이식
 */
import { BIOPHYS_CONSENSUS_CONFIG } from "./config";

// ============================================================================
// 1. 한글 자모 스파이크 분석기 & 한국어 형태소 어미 검증기
// ============================================================================

export interface HangulJamoSpike {
  readonly choseong: number;
  readonly jungseong: number;
  readonly jongseong: number;
  readonly hasBatchim: boolean;
}

const KOREAN_SUFFIXES: readonly string[] = [
  "으로부터",
  "로부터",
  "으로서",
  "로서",
  "으로써",
  "로써",
  "에서는",
  "에서도",
  "에게는",
  "에게서",
  "이라고",
  "라고",
  "이라는",
  "라는",
  "입니다",
  "습니다",
  "이었다",
  "였다",
  "하였다",
  "되었다",
  "에서",
  "에게",
  "으로",
  "까지",
  "부터",
  "처럼",
  "보다",
  "마저",
  "조차",
  "밖에",
  "이나",
  "이며",
  "이란",
  "한다",
  "하지",
  "하며",
  "하여",
  "하고",
  "했다",
  "했던",
  "된다",
  "되지",
  "되며",
  "되어",
  "되고",
  "됐다",
  "되는",
  "는다",
  "은다",
  "었다",
  "았다",
  "겠다",
  "니다",
  "에는",
  "에도",
  "에서의",
  "로의",
  "과의",
  "와의",
  "하는",
  "이다",
  "이고",
  "은",
  "는",
  "이",
  "가",
  "을",
  "를",
  "의",
  "에",
  "로",
  "와",
  "과",
  "도",
  "만",
];

/** PP-OCRv5 사전에 없으나 Synapse SNN(204 vocab)이 직접 발화하는 원문자 자모/알파벳 */
const SNN_NATIVE_CIRCLED_RE = /[\u3260-\u327F\u24D0-\u24E9]/g;
const RIGHT_BRAIN_CIRCLED_DIGIT_RE = /[\u2460-\u2473]/g;

export class HangulJamoSpikeAnalyzer {
  /** 완성형 한글 음절(가~힣)을 초성(19)·중성(21)·종성(28) 스파이크로 분해 */
  public static decomposeSyllable(ch: string): HangulJamoSpike | null {
    if (!ch) return null;
    const code = ch.codePointAt(0) ?? 0;
    if (code < 0xac00 || code > 0xd7a3) {
      return null;
    }
    const sIndex = code - 0xac00;
    const choseong = Math.floor(sIndex / (21 * 28));
    const jungseong = Math.floor((sIndex % (21 * 28)) / 28);
    const jongseong = sIndex % 28;
    return {
      choseong,
      jungseong,
      jongseong,
      hasBatchim: jongseong !== 0,
    };
  }

  /** 인접한 두 한글 음절 사이의 음운 전이 전류 산출 (korean_snn_tokenizer.rs 이식) */
  public static phonologicalTransitionCurrent(prev: string, curr: string): number {
    const p = this.decomposeSyllable(prev);
    const c = this.decomposeSyllable(curr);
    if (!p || !c) return 0.5;
    let current = 0.25;
    if (p.hasBatchim !== c.hasBatchim) {
      current += 0.2;
    }
    if (c.choseong === 11) {
      current += 0.25;
    }
    return current;
  }

  /** 한국어 어절 끝 조사/어미 제거 (어근 2음절 이상 보존, biophys_associative_cortex.rs 이식) */
  public static stripKoreanSuffix(word: string): string {
    const chars = Array.from(word);
    for (const suf of KOREAN_SUFFIXES) {
      if (word.endsWith(suf)) {
        const sufLen = Array.from(suf).length;
        if (chars.length - sufLen >= 2 && chars.length > sufLen) {
          return chars.slice(0, chars.length - sufLen).join("");
        }
      }
    }
    return word;
  }

  /**
   * 문자열을 76차원 정규화 자모-스파이크 특징 벡터로 인코딩 (VCG 코사인 유사도용)
   * [0..18]: 초성 19채널, [19..39]: 중성 21채널, [40..67]: 종성 28채널,
   * [68..75]: 숫자·영문·원문자자모·원문자영문·원문자숫자·괄호·문장부호·음운전이 채널
   */
  public static encodeJamoSpikeVector(text: string): Float32Array {
    const vec = new Float32Array(76);
    const chars = Array.from(text.normalize("NFC"));
    let prevChar = "";

    for (const ch of chars) {
      if (/\s/.test(ch)) continue;
      const decomp = this.decomposeSyllable(ch);
      if (decomp) {
        vec[decomp.choseong] += 1.0;
        vec[19 + decomp.jungseong] += 1.0;
        vec[40 + decomp.jongseong] += 1.0;
        if (prevChar) {
          vec[75] += this.phonologicalTransitionCurrent(prevChar, ch);
        }
        prevChar = ch;
        continue;
      }
      prevChar = "";
      const cp = ch.codePointAt(0) ?? 0;
      if (cp >= 0x30 && cp <= 0x39) {
        vec[68] += 1.0;
      } else if ((cp >= 0x41 && cp <= 0x5a) || (cp >= 0x61 && cp <= 0x7a)) {
        vec[69] += 1.0;
      } else if (cp >= 0x3260 && cp <= 0x327f) {
        vec[70] += 1.5; // 원문자 한글 자모/음절 (㉠~㉭)
      } else if (cp >= 0x24d0 && cp <= 0x24e9) {
        vec[71] += 1.5; // 원문자 영소문자 (ⓐ~ⓩ)
      } else if (cp >= 0x2460 && cp <= 0x2473) {
        vec[72] += 1.2; // 원문자 숫자 (①~⑳)
      } else if (/[()[\]{}「」『』【】<>]/.test(ch)) {
        vec[73] += 0.8;
      } else {
        vec[74] += 0.5;
      }
    }

    let normSq = 0;
    for (let i = 0; i < vec.length; i++) {
      normSq += vec[i] * vec[i];
    }
    if (normSq > 0) {
      const invNorm = 1.0 / Math.sqrt(normSq);
      for (let i = 0; i < vec.length; i++) {
        vec[i] *= invNorm;
      }
    }
    return vec;
  }

  /** 한국어 음절·조사·수치 구조 기반 언어적 타당성 점수 산출 (0.0 ~ 1.0) */
  public static computeLinguisticPlausibility(text: string): number {
    const trimmed = text.trim();
    if (!trimmed) return 0;

    const chars = Array.from(trimmed);
    let validCount = 0;
    let orphanVowelJamo = 0;
    let midWordConsonantJamo = 0;

    for (let i = 0; i < chars.length; i++) {
      const ch = chars[i];
      const cp = ch.codePointAt(0) ?? 0;
      if (cp >= 0xac00 && cp <= 0xd7a3) {
        validCount += 1.0;
      } else if (cp >= 0x314f && cp <= 0x3163) {
        // 단독 모음 자모(ㅏ, ㅓ, ㅡ, ㅣ 등)는 정상 문서에서 거의 등장하지 않는 OCR 깨짐 신호
        orphanVowelJamo++;
      } else if (cp >= 0x3131 && cp <= 0x314e) {
        // 글머리 기호(ㄱ., ㄴ., [ㄱ])는 허용하되 완성형 음절 한가운데 끼인 자음은 감점
        const prevIsSyll = i > 0 && /[가-힣]/.test(chars[i - 1]);
        const nextIsSyll = i + 1 < chars.length && /[가-힣]/.test(chars[i + 1]);
        if (prevIsSyll && nextIsSyll) {
          midWordConsonantJamo++;
        } else {
          validCount += 0.7;
        }
      } else if (/[A-Za-z0-9\s.,:%()[\]「」『』【】<>+\-*/=~～\u2460-\u2473\u24d0-\u24e9\u3260-\u327f]/.test(ch)) {
        validCount += 0.9;
      } else {
        validCount += 0.5;
      }
    }

    // 한국어 어절의 어미/조사 결합 자연스러움 보너스
    const words = trimmed.split(/\s+/).filter((w) => /[가-힣]{3,}/.test(w));
    let suffixBonus = 0;
    if (words.length > 0) {
      let matchedStems = 0;
      for (const w of words) {
        const cleanW = w.replace(/^[^가-힣]+|[^가-힣]+$/g, "");
        if (cleanW.length >= 3 && this.stripKoreanSuffix(cleanW) !== cleanW) {
          matchedStems++;
        }
      }
      suffixBonus = Math.min(0.08, (matchedStems / words.length) * 0.1);
    }

    const rawRatio = validCount / Math.max(1, chars.length);
    const penalty = orphanVowelJamo * 0.22 + midWordConsonantJamo * 0.18;
    return Math.max(0, Math.min(1, rawRatio + suffixBonus - penalty));
  }
}

// ============================================================================
// 2. 실패 가설 묘지 (Causal Graveyard) — OCR 인지 함정 탐지기
// ============================================================================

export interface OcrFailureHypothesis {
  readonly id: string;
  readonly description: string;
  readonly penaltyWeight: number;
  readonly counterMeasure: string;
}

export interface GraveyardInspectionResult {
  readonly triggeredIds: readonly string[];
  readonly totalPenalty: number;
  readonly hasCriticalTrap: boolean;
}

/** 천단위 쉼표 자릿수 불일치 검사 (예: "37,369,00", "102,,260") */
export function hasMalformedThousandsGrouping(text: string): boolean {
  const matches = text.matchAll(/(?<![\d.,])\d+(?:,\d*)*,\d+(?![\d,])/g);
  for (const m of matches) {
    const parts = m[0].split(",");
    const head = parts[0] ?? "";
    const rest = parts.slice(1);
    if (head.length === 0 || head.length > 3 || rest.some((g) => g.length !== 3)) {
      return true;
    }
  }
  return false;
}

export class CausalGraveyardStore {
  private readonly hypotheses = new Map<string, OcrFailureHypothesis>();

  constructor(seedDefaults: boolean = true) {
    if (seedDefaults) {
      this.seedDefaultOcrTraps();
    }
  }

  private seedDefaultOcrTraps(): void {
    this.assertTrap({
      id: "TRAP_FOREIGN_SCRIPT_HALLUCINATION",
      description: "한국어 문서 내 가나/키릴/히브리/중국어 전각 구두점 환각",
      penaltyWeight: 0.85,
      counterMeasure: "ForeignScriptGuard 정규화 및 대안 뇌 채택",
    });
    this.assertTrap({
      id: "TRAP_ORPHAN_MIDWORD_JAMO",
      description: "완성형 음절 내부 고립 모음/자음 자모 파편화 (예: 대ㅏ한)",
      penaltyWeight: 0.45,
      counterMeasure: "형태소 연속성이 높은 대안 후보로 교체",
    });
    this.assertTrap({
      id: "TRAP_THOUSANDS_COMMA_CORRUPTION",
      description: "회계·통계 수치의 천단위 쉼표 자릿수 붕괴 (예: 37,369,00)",
      penaltyWeight: 0.55,
      counterMeasure: "고신뢰 수치 시퀀스 또는 자릿수 보존 후보 채택",
    });
    this.assertTrap({
      id: "TRAP_CIRCLED_MARK_SUBSTITUTION",
      description: "수능·공문서 원문자 자모/영문(㉠~㉤, ⓐ~ⓔ)이 ①~⑨로 오치환되거나 누락됨",
      penaltyWeight: 0.5,
      counterMeasure: "204-어휘 SNN 좌뇌 원문자 스파이크 외과적 이식(Graft)",
    });
    this.assertTrap({
      id: "TRAP_REPEATED_CHAR_STUTTER",
      description: "CTC 블랭크 붕괴로 인한 동일 음절/기호 5회 이상 비정상 연쇄",
      penaltyWeight: 0.65,
      counterMeasure: "반복 발작 후보 억제",
    });
    this.assertTrap({
      id: "TRAP_UNMATCHED_LATEX_FRAGMENT",
      description: "수식 오탐으로 발생한 깨진 LaTeX 제어열(\\frac, \\fc 등)",
      penaltyWeight: 0.6,
      counterMeasure: "깨진 제어열 정화 및 원문 텍스트 복원",
    });
  }

  public assertTrap(hypothesis: OcrFailureHypothesis): void {
    this.hypotheses.set(hypothesis.id, hypothesis);
  }

  public getTrapCount(): number {
    return this.hypotheses.size;
  }

  public inspectCandidate(text: string, peerText?: string): GraveyardInspectionResult {
    const triggered: string[] = [];
    let totalPenalty = 0;

    const addTrap = (id: string) => {
      const h = this.hypotheses.get(id);
      if (h && !triggered.includes(id)) {
        triggered.push(id);
        totalPenalty += h.penaltyWeight;
      }
    };

    if (/[\u3040-\u30FF\u31F0-\u31FF\u0400-\u04FF\u0590-\u05FF\u3002\uFF0C\uFF1A\uFF1B\uFF01\uFF1F]/.test(text)) {
      addTrap("TRAP_FOREIGN_SCRIPT_HALLUCINATION");
    }
    if (/[\u314F-\u3163]/.test(text) || /[가-힣][\u3131-\u314E][가-힣]/.test(text)) {
      addTrap("TRAP_ORPHAN_MIDWORD_JAMO");
    }
    if (hasMalformedThousandsGrouping(text)) {
      addTrap("TRAP_THOUSANDS_COMMA_CORRUPTION");
    }
    if (/([가-힣A-Za-z])\1{4,}/.test(text)) {
      addTrap("TRAP_REPEATED_CHAR_STUTTER");
    }
    if (/\\(?:fc|frac\b|sqrt\b|[a-zA-Z]{1,3}\})/.test(text) && (text.match(/\$/g)?.length ?? 0) % 2 !== 0) {
      addTrap("TRAP_UNMATCHED_LATEX_FRAGMENT");
    }
    if (peerText) {
      const peerCircled = peerText.match(SNN_NATIVE_CIRCLED_RE) ?? [];
      const selfCircled = text.match(SNN_NATIVE_CIRCLED_RE) ?? [];
      if (peerCircled.length > selfCircled.length) {
        addTrap("TRAP_CIRCLED_MARK_SUBSTITUTION");
      }
    }

    return {
      triggeredIds: triggered,
      totalPenalty,
      hasCriticalTrap: totalPenalty >= 0.45,
    };
  }
}

// ============================================================================
// 3. 항상성 PID 제어기 & 능동 추론 (Active Inference / EFE) 게이트
// ============================================================================

export interface HomeostaticOutput {
  readonly error: number;
  readonly controlSignal: number;
  readonly adaptiveMarginThreshold: number;
  readonly recommendedForgettingRate: number;
}

export class HomeostaticPidController {
  private integral = 0;
  private prevError = 0;

  constructor(
    public readonly setpoint: number = BIOPHYS_CONSENSUS_CONFIG.PID_SETPOINT_MARGIN,
    public readonly kp: number = BIOPHYS_CONSENSUS_CONFIG.PID_KP,
    public readonly ki: number = BIOPHYS_CONSENSUS_CONFIG.PID_KI,
    public readonly kd: number = BIOPHYS_CONSENSUS_CONFIG.PID_KD
  ) {}

  public step(measuredMargin: number, dt: number = 1.0): HomeostaticOutput {
    const safeDt = dt > 0 ? dt : 1.0;
    const error = this.setpoint - measuredMargin;
    this.integral = Math.max(
      -BIOPHYS_CONSENSUS_CONFIG.PID_INTEGRAL_CLAMP,
      Math.min(BIOPHYS_CONSENSUS_CONFIG.PID_INTEGRAL_CLAMP, this.integral + error * safeDt)
    );
    const derivative = (error - this.prevError) / safeDt;
    this.prevError = error;

    const raw = this.kp * error + this.ki * this.integral + this.kd * derivative;
    const controlSignal = Math.max(-1.0, Math.min(1.0, raw / Math.max(1.0, this.setpoint)));
    const adaptiveMarginThreshold = Math.max(
      0.8,
      Math.min(3.5, this.setpoint + controlSignal * 0.65)
    );
    const recommendedForgettingRate = Math.max(
      0.01,
      Math.min(0.5, 0.05 + Math.max(0, controlSignal) * 0.45)
    );

    return {
      error,
      controlSignal,
      adaptiveMarginThreshold,
      recommendedForgettingRate,
    };
  }

  public reset(): void {
    this.integral = 0;
    this.prevError = 0;
  }
}

export interface EpistemicPatchCandidate {
  readonly id: string;
  readonly tokenCost: number;
  readonly confidenceMargin: number;
  readonly relevance: number;
  readonly hasTrap: boolean;
}

export interface EpistemicGateDecision {
  readonly usePureSnnFastPath: boolean;
  readonly expectedFreeEnergyReduction: number;
  readonly reason: string;
}

export class ActiveInferenceEpistemicGate {
  constructor(
    private readonly graveyard: CausalGraveyardStore = new CausalGraveyardStore()
  ) {}

  /**
   * 페이지 수준 능동 추론 라우팅:
   * - 여백 100%(activeTiles === 0)이거나 모든 블록이 초고마진 + 무결점일 때만 SNN 단독 확정
   * - 필기체·저대비·기울임·다단·복합표 등 불확실성이 감지되면 예상 자유 에너지 감소량(EFE)에 따라 2D 스페셜리스트 + VCG 합의 가동
   */
  public evaluatePageRouting(params: {
    readonly activeTiles: number;
    readonly meanMargin: number;
    readonly minMargin: number;
    readonly blockTexts: readonly string[];
    readonly tableCount: number;
  }): EpistemicGateDecision {
    if (params.activeTiles === 0) {
      return {
        usePureSnnFastPath: true,
        expectedFreeEnergyReduction: 0,
        reason: "retina_blank_page_pruned",
      };
    }

    let trapCount = 0;
    for (const txt of params.blockTexts) {
      if (this.graveyard.inspectCandidate(txt).hasCriticalTrap) {
        trapCount++;
      }
    }

    const epistemicGain = Math.max(
      0,
      Math.min(
        1,
        (BIOPHYS_CONSENSUS_CONFIG.PURE_SNN_FASTPATH_MARGIN - params.meanMargin) /
          BIOPHYS_CONSENSUS_CONFIG.PURE_SNN_FASTPATH_MARGIN +
          trapCount * 0.2
      )
    );
    const relevance = params.tableCount > 0 || params.blockTexts.length >= 6 ? 0.9 : 0.65;
    const efeReduction =
      epistemicGain * BIOPHYS_CONSENSUS_CONFIG.FEP_EPISTEMIC_WEIGHT +
      relevance * BIOPHYS_CONSENSUS_CONFIG.FEP_RELEVANCE_WEIGHT -
      BIOPHYS_CONSENSUS_CONFIG.FEP_COMPUTE_PENALTY * Math.min(80, params.blockTexts.length + 1);

    const canFastPath =
      trapCount === 0 &&
      params.blockTexts.length > 0 &&
      params.tableCount === 0 &&
      params.meanMargin >= BIOPHYS_CONSENSUS_CONFIG.PURE_SNN_FASTPATH_MARGIN &&
      params.minMargin >= BIOPHYS_CONSENSUS_CONFIG.PURE_SNN_FASTPATH_MIN_LINE_MARGIN;

    return {
      usePureSnnFastPath: canFastPath,
      expectedFreeEnergyReduction: Number(efeReduction.toFixed(4)),
      reason: canFastPath ? "high_margin_pure_snn_locked" : "efe_specialist_consensus_engaged",
    };
  }

  /** 패치 수준 예산 내 최대 자유 에너지 감소 밀도 선택 (ActiveInferenceContextSelector 이식) */
  public selectPatchesByFreeEnergy(
    candidates: readonly EpistemicPatchCandidate[],
    budget: number
  ): string[] {
    if (budget <= 0 || candidates.length === 0) return [];

    const scored = candidates
      .map((c) => {
        const epistemicGain = Math.max(
          0,
          Math.min(1, 1 - c.confidenceMargin / BIOPHYS_CONSENSUS_CONFIG.PURE_SNN_FASTPATH_MARGIN)
        ) + (c.hasTrap ? 0.35 : 0);
        const cost = Math.max(1, c.tokenCost);
        const efe =
          epistemicGain * BIOPHYS_CONSENSUS_CONFIG.FEP_EPISTEMIC_WEIGHT +
          c.relevance * BIOPHYS_CONSENSUS_CONFIG.FEP_RELEVANCE_WEIGHT -
          BIOPHYS_CONSENSUS_CONFIG.FEP_COMPUTE_PENALTY * cost;
        return {
          id: c.id,
          cost,
          efe,
          density: efe / cost,
        };
      })
      .filter((x) => x.efe > 0)
      .sort((a, b) => b.density - a.density || b.efe - a.efe || a.id.localeCompare(b.id));

    const selected: string[] = [];
    let used = 0;
    for (const item of scored) {
      if (used + item.cost <= budget) {
        selected.push(item.id);
        used += item.cost;
      }
    }
    return selected;
  }
}

// ============================================================================
// 4. 순환 링버퍼 Causal-WAL (TemporalRingWal)
// ============================================================================

export type CausalWalEventType =
  | "RULE_ASSERT"
  | "CONSENSUS_GRAFT"
  | "HOMEOSTATIC_CHECKPOINT"
  | "GRAVEYARD_TRAP";

export interface CausalWalEntry {
  readonly lsn: number;
  readonly timestampMs: number;
  readonly eventType: CausalWalEventType;
  readonly entityId: string;
  readonly detail: string;
  readonly utilityQ12: number;
}

export class TemporalRingWal {
  private readonly capacity: number;
  private readonly bitMask: number;
  private readonly slots: Array<CausalWalEntry | null>;
  private writeCursor = 0;
  private nextLsn = 1;

  constructor(requestedCapacity: number = BIOPHYS_CONSENSUS_CONFIG.WAL_RING_CAPACITY) {
    let cap = 16;
    while (cap < requestedCapacity) {
      cap <<= 1;
    }
    this.capacity = cap;
    this.bitMask = cap - 1;
    this.slots = new Array<CausalWalEntry | null>(cap).fill(null);
  }

  public append(
    eventType: CausalWalEventType,
    entityId: string,
    detail: string,
    utilityFloat: number = 0
  ): number {
    const lsn = this.nextLsn++;
    const idx = this.writeCursor & this.bitMask;
    this.slots[idx] = {
      lsn,
      timestampMs: Date.now(),
      eventType,
      entityId,
      detail,
      utilityQ12: Math.round(utilityFloat * 4096),
    };
    this.writeCursor++;
    return lsn;
  }

  public getCurrentLsn(): number {
    return this.nextLsn - 1;
  }

  public snapshotAtLsn(asOfLsn: number): readonly CausalWalEntry[] {
    const entries: CausalWalEntry[] = [];
    for (const slot of this.slots) {
      if (slot && slot.lsn <= asOfLsn) {
        entries.push(slot);
      }
    }
    entries.sort((a, b) => a.lsn - b.lsn);
    return entries;
  }
}

// ============================================================================
// 5. VCG 듀얼 뇌 진실성 합의기 (VcgTruthfulConsensusArbiter)
// ============================================================================

export interface LeftBrainSnnCandidate {
  readonly text: string;
  readonly confidenceMargin: number;
  readonly firingRate?: number;
}

export interface RightBrainSpecialistCandidate {
  readonly text: string;
  readonly confidence: number; // 0.0 ~ 1.0
}

export interface VcgConsensusOutcome {
  readonly text: string;
  readonly winner: "left_snn" | "right_specialist" | "vcg_symbol_graft" | "unanimous";
  readonly similarity: number;
  readonly utility: number;
  readonly graftedSymbols: readonly string[];
  readonly suppressedTraps: readonly string[];
}

function cosineSimilarity(a: Float32Array, b: Float32Array): number {
  if (a.length !== b.length || a.length === 0) return 0;
  let dot = 0;
  let na = 0;
  let nb = 0;
  for (let i = 0; i < a.length; i++) {
    dot += a[i] * b[i];
    na += a[i] * a[i];
    nb += b[i] * b[i];
  }
  if (na === 0 || nb === 0) return 0;
  return dot / (Math.sqrt(na) * Math.sqrt(nb));
}

function leftMarginTooLowForChoiceGap(snnMargin: number): boolean {
  return snnMargin < BIOPHYS_CONSENSUS_CONFIG.SNN_SYMBOL_GRAFT_MIN_MARGIN + 0.85;
}

/** 깨진 단일 LaTeX 제어 파편 정화 (짝 맞는 정상 수식은 보존) */
export function cleanBrokenLatexFragments(text: string): string {
  const dollarCount = (text.match(/\$/g) ?? []).length;
  if (dollarCount === 0) return text;
  if (dollarCount % 2 !== 0) {
    return text
      .replace(/\$\\+[A-Za-z{}]+/g, "")
      .replace(/\\+(?:fc|frac|sqrt)\b[{}]?/g, "")
      .replace(/\$/g, "")
      .replace(/[ \t]{2,}/g, " ")
      .trim();
  }
  return text;
}

export class VcgTruthfulConsensusArbiter {
  public consensusRounds = 0;
  public totalUtilityGenerated = 0;

  constructor(
    public readonly graveyard: CausalGraveyardStore = new CausalGraveyardStore(),
    public readonly wal: TemporalRingWal = new TemporalRingWal()
  ) {}

  /**
   * PP-OCRv5 사전에 없는 원문자(㉠~㉤, ⓐ~ⓔ)를 SNN 좌뇌가 발화했을 때
   * 주변 한글 문맥 앵커를 대조하여 우뇌 문장에 외과적으로 이식(Graft)합니다.
   */
  public graftOutOfDictSymbols(
    snnText: string,
    snnMargin: number,
    specialistText: string
  ): { text: string; grafted: string[] } {
    if (snnMargin < BIOPHYS_CONSENSUS_CONFIG.SNN_SYMBOL_GRAFT_MIN_MARGIN) {
      return { text: specialistText, grafted: [] };
    }
    const snnSymbols = Array.from(snnText.matchAll(/([\u3260-\u327F\u24D0-\u24E9])/g));
    if (snnSymbols.length === 0) {
      return { text: specialistText, grafted: [] };
    }

    let updated = specialistText;
    const grafted: string[] = [];

    // 케이스 1: 우뇌가 원문자 자모/알파벳을 사전에 있는 ①~⑨로 잘못 치환한 경우 (예: "②~②를" <- "ⓐ~ⓔ를")
    const rightDigits = Array.from(updated.matchAll(RIGHT_BRAIN_CIRCLED_DIGIT_RE));
    if (rightDigits.length === snnSymbols.length) {
      let replaced = updated;
      let validContext = false;
      for (let i = snnSymbols.length - 1; i >= 0; i--) {
        const sym = snnSymbols[i][0];
        const symIdx = snnSymbols[i].index ?? 0;
        const rMatch = rightDigits[i];
        const rIdx = rMatch.index ?? 0;

        // 앞 또는 뒤 1~2음절 한글/물결 문맥이 일치할 때만 안전 치환 (실제 ①~⑤ 선지 번호 오치환 방지!)
        const snnAfter = snnText.slice(symIdx + sym.length).trimStart()[0] ?? "";
        const rightAfter = replaced.slice(rIdx + rMatch[0].length).trimStart()[0] ?? "";
        const snnBefore = snnText.slice(0, symIdx).trimEnd().slice(-1);
        const rightBefore = replaced.slice(0, rIdx).trimEnd().slice(-1);

        if (
          (snnAfter && snnAfter === rightAfter) ||
          (snnBefore && snnBefore === rightBefore) ||
          /[~～,]/.test(rightAfter) ||
          /[~～,]/.test(rightBefore)
        ) {
          replaced =
            replaced.slice(0, rIdx) + sym + replaced.slice(rIdx + rMatch[0].length);
          grafted.unshift(sym);
          validContext = true;
        }
      }
      if (validContext && grafted.length > 0) {
        return { text: replaced, grafted };
      }
    }

    // 케이스 2: 우뇌가 고리째 통째로 누락한 경우 (예: SNN "윗글의 ㉠에 대한" vs 우뇌 "윗글의 에 대한" 또는 "때, ~에")
    for (const match of snnSymbols) {
      const sym = match[0];
      if (updated.includes(sym)) continue;
      const idx = match.index ?? 0;
      const beforeAnchor = snnText
        .slice(Math.max(0, idx - 4), idx)
        .replace(/\s+/g, "");
      const afterAnchor = snnText
        .slice(idx + sym.length, idx + sym.length + 4)
        .replace(/\s+/g, "");

      if (beforeAnchor.length >= 1 && afterAnchor.length >= 1) {
        const rawB = beforeAnchor.slice(-1);
        const rawA = afterAnchor[0];
        // 선지 기호(①~⑨) 직후에 영문 대문자 식별자(예: "④ C는 D보다")가 이미 존재하거나 저마진이면 오이식 차단
        if (/[\u2460-\u2468]/.test(rawB) && leftMarginTooLowForChoiceGap(snnMargin)) {
          continue;
        }
        const bChar = rawB.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
        const aChar = rawA.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
        const latinProtectedRe = new RegExp(`${bChar}\\s*[A-Z]\\s*${aChar}`);
        if (latinProtectedRe.test(updated)) {
          continue;
        }
        const gapRe = new RegExp(`(${bChar}\\s*)(?=\\s*${aChar})`);
        if (gapRe.test(updated)) {
          updated = updated.replace(gapRe, `$1${sym}`);
          grafted.push(sym);
        }
      }
    }

    return { text: updated, grafted };
  }

  /**
   * 좌뇌(Synapse SNN-OCR)와 우뇌(로컬 2D 스페셜리스트) 간 라인/셀 VCG 진실성 경매 합의
   */
  public arbitrateLine(
    entityId: string,
    left: LeftBrainSnnCandidate,
    right: RightBrainSpecialistCandidate
  ): VcgConsensusOutcome {
    this.consensusRounds++;
    const cleanLeft = left.text.trim();
    const cleanRight = cleanBrokenLatexFragments(right.text.trim());

    if (!cleanRight && cleanLeft) {
      return {
        text: cleanLeft,
        winner: "left_snn",
        similarity: 0,
        utility: 0,
        graftedSymbols: [],
        suppressedTraps: [],
      };
    }
    if (!cleanLeft && cleanRight) {
      return {
        text: cleanRight,
        winner: "right_specialist",
        similarity: 0,
        utility: 0,
        graftedSymbols: [],
        suppressedTraps: [],
      };
    }

    const leftVec = HangulJamoSpikeAnalyzer.encodeJamoSpikeVector(cleanLeft);
    const rightVec = HangulJamoSpikeAnalyzer.encodeJamoSpikeVector(cleanRight);
    const similarity = cosineSimilarity(leftVec, rightVec);

    const baseValue = similarity * BIOPHYS_CONSENSUS_CONFIG.VCG_TRUTH_REWARD_FACTOR;
    const externality = (1.0 - similarity) * BIOPHYS_CONSENSUS_CONFIG.VCG_PENALTY_MULTIPLIER;
    const utility = baseValue - externality;
    this.totalUtilityGenerated += utility;

    if (cleanLeft === cleanRight) {
      return {
        text: cleanRight,
        winner: "unanimous",
        similarity: 1.0,
        utility: BIOPHYS_CONSENSUS_CONFIG.VCG_TRUTH_REWARD_FACTOR,
        graftedSymbols: [],
        suppressedTraps: [],
      };
    }

    // 1단계: SNN 원문자(㉠~㉤, ⓐ~ⓔ) 외과적 이식 시도
    const graftRes = this.graftOutOfDictSymbols(
      cleanLeft,
      left.confidenceMargin,
      cleanRight
    );

    const leftTraps = this.graveyard.inspectCandidate(cleanLeft, cleanRight);
    const rightTraps = this.graveyard.inspectCandidate(cleanRight, cleanLeft);

    if (graftRes.grafted.length > 0 && !leftTraps.triggeredIds.includes("TRAP_REPEATED_CHAR_STUTTER")) {
      this.wal.append(
        "CONSENSUS_GRAFT",
        entityId,
        `grafted=${graftRes.grafted.join("")}`,
        utility
      );
      return {
        text: graftRes.text,
        winner: "vcg_symbol_graft",
        similarity,
        utility,
        graftedSymbols: graftRes.grafted,
        suppressedTraps: rightTraps.triggeredIds,
      };
    }

    // 2단계: 우뇌가 천단위 쉼표 깨짐 함정에 걸렸고 좌뇌 SNN이 정상 자릿수 + 고마진일 때 좌뇌 수치 채택
    if (
      rightTraps.triggeredIds.includes("TRAP_THOUSANDS_COMMA_CORRUPTION") &&
      !leftTraps.hasCriticalTrap &&
      left.confidenceMargin >= BIOPHYS_CONSENSUS_CONFIG.SNN_NUMERIC_RESCUE_MIN_MARGIN &&
      similarity >= BIOPHYS_CONSENSUS_CONFIG.VCG_PARTIAL_SIMILARITY
    ) {
      this.wal.append(
        "GRAVEYARD_TRAP",
        entityId,
        "TRAP_THOUSANDS_COMMA_CORRUPTION->left_snn",
        utility
      );
      return {
        text: cleanLeft,
        winner: "left_snn",
        similarity,
        utility,
        graftedSymbols: [],
        suppressedTraps: rightTraps.triggeredIds,
      };
    }

    // 3단계: 언어적 타당성 + 모델 보정 신뢰도 + 함정 감점 종합 비교
    const leftPlausibility = HangulJamoSpikeAnalyzer.computeLinguisticPlausibility(cleanLeft);
    const rightPlausibility = HangulJamoSpikeAnalyzer.computeLinguisticPlausibility(cleanRight);
    const normLeftConf = Math.max(0, Math.min(1, left.confidenceMargin / 4.2));
    const normRightConf = Math.max(0, Math.min(1, right.confidence));

    const leftScore =
      normLeftConf * 0.55 + leftPlausibility * 0.45 - leftTraps.totalPenalty;
    const rightScore =
      normRightConf * 0.62 + rightPlausibility * 0.38 - rightTraps.totalPenalty;

    if (
      left.confidenceMargin >= BIOPHYS_CONSENSUS_CONFIG.SNN_LINE_OVERRIDE_MIN_MARGIN &&
      rightTraps.hasCriticalTrap &&
      !leftTraps.hasCriticalTrap &&
      leftScore > rightScore + 0.08
    ) {
      this.wal.append(
        "GRAVEYARD_TRAP",
        entityId,
        `${rightTraps.triggeredIds.join(",")}->left_snn`,
        utility
      );
      return {
        text: cleanLeft,
        winner: "left_snn",
        similarity,
        utility,
        graftedSymbols: [],
        suppressedTraps: rightTraps.triggeredIds,
      };
    }

    return {
      text: cleanRight,
      winner: "right_specialist",
      similarity,
      utility,
      graftedSymbols: [],
      suppressedTraps: [],
    };
  }
}
