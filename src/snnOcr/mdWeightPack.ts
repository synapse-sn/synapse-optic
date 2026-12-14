/**
 * Synapse Optic Markdown Weight Pack (`.weights.md`) 파서 및 추론 보정 엔진
 * - ONNX 없이 경량 SNN + 도메인 지식(.md 가중치)으로 정확도를 끌어올리기 위한 심볼릭 가중치 로더
 * - 외부 의존성 0개, Git diff 및 사람 직접 편집 가능, 다중 팩 스택 병합 지원
 */
import { existsSync, readFileSync } from "node:fs";
import type { CausalGraveyardStore } from "./biophysConsensus";

export interface MdLexiconEntry {
  readonly term: string;
  readonly weight: number;
  readonly category: string;
}

export interface MdConfusionRule {
  readonly wrong: string;
  readonly right: string;
  readonly weight: number;
  readonly mode: "literal" | "regex";
  readonly context?: string;
  readonly regex: RegExp;
  readonly contextRegex?: RegExp;
}

export interface MdTrapRule {
  readonly id: string;
  readonly pattern: string;
  readonly penalty: number;
  readonly countermeasure: string;
  readonly regex: RegExp;
}

export interface MarkdownWeightPack {
  readonly name: string;
  readonly version: string;
  readonly domain: string;
  readonly description: string;
  readonly sourcePath?: string;
  readonly parameters: Readonly<Record<string, number | boolean | string>>;
  readonly layoutProfile: Readonly<Record<string, number | boolean | string>>;
  readonly lexicon: readonly MdLexiconEntry[];
  readonly confusionRules: readonly MdConfusionRule[];
  readonly trapRules: readonly MdTrapRule[];
}

export interface MdWeightApplyResult {
  readonly text: string;
  readonly appliedRules: readonly string[];
  readonly totalWeightDelta: number;
  readonly matchedLexiconTerms: readonly string[];
  readonly lexiconScore: number;
  readonly triggeredTraps: readonly {
    readonly id: string;
    readonly penalty: number;
    readonly countermeasure: string;
  }[];
  readonly totalTrapPenalty: number;
}

function escapeRegExp(literal: string): string {
  return literal.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

function parseScalar(raw: string): number | boolean | string {
  const trimmed = raw.trim();
  if (trimmed === "true") return true;
  if (trimmed === "false") return false;
  if (/^-?\d+(?:\.\d+)?$/.test(trimmed)) return Number(trimmed);
  return trimmed.replace(/^["'`]|["'`]$/g, "");
}

function unescapeCell(cell: string): string {
  return cell
    .trim()
    .replace(/^`(.*)`$/, "$1")
    .replace(/\\\|/g, "|")
    .replace(/\\n/g, "\n");
}

function splitMarkdownRow(line: string): string[] {
  const trimmed = line.trim().replace(/^\|/, "").replace(/\|$/, "");
  const cols: string[] = [];
  let cur = "";
  let inCode = false;
  for (let i = 0; i < trimmed.length; i++) {
    if (trimmed[i] === "\\" && trimmed[i + 1] === "|") {
      cur += "\\|";
      i++;
      continue;
    }
    if (trimmed[i] === "`") {
      inCode = !inCode;
      cur += trimmed[i];
      continue;
    }
    if (trimmed[i] === "|" && !inCode) {
      cols.push(unescapeCell(cur));
      cur = "";
      continue;
    }
    cur += trimmed[i];
  }
  cols.push(unescapeCell(cur));
  return cols;
}

function isSeparatorRow(cols: readonly string[]): boolean {
  return cols.length > 0 && cols.every((c) => /^:?-{2,}:?$/.test(c.trim()));
}

function normalizeSectionKey(heading: string): string {
  const h = heading.toLowerCase().trim();
  if (h.includes("parameter") || h.includes("파라미터") || h.includes("설정")) {
    return "parameters";
  }
  if (h.includes("layout") || h.includes("레이아웃")) {
    return "layout";
  }
  if (h.includes("lexicon") || h.includes("어휘") || h.includes("사전")) {
    return "lexicon";
  }
  if (h.includes("confusion") || h.includes("교정") || h.includes("치환")) {
    return "confusion";
  }
  if (h.includes("trap") || h.includes("함정") || h.includes("패널티")) {
    return "traps";
  }
  return "other";
}

/**
 * `.weights.md` 마크다운 텍스트를 구조화된 가중치 팩으로 파싱합니다.
 */
export function parseMarkdownWeightPack(
  markdown: string,
  sourcePath?: string
): MarkdownWeightPack {
  const lines = markdown.replace(/\r\n/g, "\n").split("\n");
  let idx = 0;

  let name = "unnamed-pack";
  let version = "1.0.0";
  let domain = "general";
  let description = "";

  // 1) YAML 프론트매터 파싱
  if (lines[0]?.trim() === "---") {
    idx = 1;
    while (idx < lines.length && lines[idx].trim() !== "---") {
      const m = lines[idx].match(/^([A-Za-z0-9_-]+)\s*:\s*(.+)$/);
      if (m) {
        const k = m[1].toLowerCase();
        const v = String(parseScalar(m[2]));
        if (k === "name") name = v;
        else if (k === "version") version = v;
        else if (k === "domain") domain = v;
        else if (k === "description") description = v;
      }
      idx++;
    }
    if (lines[idx]?.trim() === "---") idx++;
  }

  const parameters: Record<string, number | boolean | string> = {};
  const layoutProfile: Record<string, number | boolean | string> = {};
  const lexicon: MdLexiconEntry[] = [];
  const confusionRules: MdConfusionRule[] = [];
  const trapRules: MdTrapRule[] = [];

  let currentSection = "other";
  let tableHeaderSeen = false;

  for (; idx < lines.length; idx++) {
    const line = lines[idx].trim();
    if (!line || line.startsWith("<!--")) continue;

    const headingMatch = line.match(/^##\s+(.+)$/);
    if (headingMatch) {
      currentSection = normalizeSectionKey(headingMatch[1]);
      tableHeaderSeen = false;
      continue;
    }

    // 키-값 리스트 (- key: value)
    if (currentSection === "parameters" || currentSection === "layout") {
      const kv = line.match(/^[-*]\s+`?([A-Za-z0-9_.-]+)`?\s*:\s*(.+)$/);
      if (kv) {
        const key = kv[1];
        const rawVal = kv[2].replace(/\s+#.*$/, "").trim();
        const parsed = parseScalar(rawVal);
        if (currentSection === "parameters") {
          parameters[key] = parsed;
        } else {
          layoutProfile[key] = parsed;
        }
      }
      continue;
    }

    // 마크다운 테이블 행 파싱
    if (line.startsWith("|")) {
      const cols = splitMarkdownRow(line);
      if (isSeparatorRow(cols)) {
        tableHeaderSeen = true;
        continue;
      }
      if (!tableHeaderSeen) {
        continue;
      }

      if (currentSection === "lexicon" && cols.length >= 2) {
        const term = cols[0];
        const weight = Number(cols[1]);
        const category = cols[2] || "general";
        if (term && Number.isFinite(weight)) {
          lexicon.push({ term, weight, category });
        }
      } else if (currentSection === "confusion" && cols.length >= 3) {
        const wrong = cols[0];
        const right = cols[1];
        const weight = Number(cols[2]);
        const mode = cols[3]?.toLowerCase() === "regex" ? "regex" : "literal";
        const context = cols[4] && cols[4] !== "-" ? cols[4] : undefined;
        if (!wrong || !Number.isFinite(weight)) continue;

        try {
          const regex =
            mode === "regex"
              ? new RegExp(wrong, "g")
              : new RegExp(escapeRegExp(wrong), "g");
          const contextRegex = context ? new RegExp(context) : undefined;
          confusionRules.push({
            wrong,
            right,
            weight,
            mode,
            context,
            regex,
            contextRegex,
          });
        } catch {
          // 잘못된 정규식 행은 안전하게 건너뜀
        }
      } else if (currentSection === "traps" && cols.length >= 3) {
        const id = cols[0];
        const pattern = cols[1];
        const penalty = Number(cols[2]);
        const countermeasure = cols[3] || "md_weight_trap";
        if (!id || !pattern || !Number.isFinite(penalty)) continue;
        try {
          trapRules.push({
            id,
            pattern,
            penalty,
            countermeasure,
            regex: new RegExp(pattern),
          });
        } catch {
          // 잘못된 정규식 행은 안전하게 건너뜀
        }
      }
    }
  }

  // 가중치가 높은 교정 규칙을 우선 적용하도록 정렬
  confusionRules.sort((a, b) => b.weight - a.weight);

  return {
    name,
    version,
    domain,
    description,
    sourcePath,
    parameters,
    layoutProfile,
    lexicon,
    confusionRules,
    trapRules,
  };
}

export function loadMarkdownWeightPack(filePath: string): MarkdownWeightPack {
  if (!existsSync(filePath)) {
    throw new Error(`[MdWeightPack] 가중치 마크다운 파일을 찾을 수 없습니다: ${filePath}`);
  }
  const raw = readFileSync(filePath, "utf-8");
  return parseMarkdownWeightPack(raw, filePath);
}

/**
 * 여러 도메인 `.weights.md` 팩을 순서대로 병합합니다 (뒤쪽 팩이 파라미터/동일 키 우선).
 */
export function mergeMarkdownWeightPacks(
  packs: readonly MarkdownWeightPack[]
): MarkdownWeightPack {
  if (packs.length === 0) {
    return parseMarkdownWeightPack("");
  }
  if (packs.length === 1) {
    return packs[0];
  }

  const parameters: Record<string, number | boolean | string> = {};
  const layoutProfile: Record<string, number | boolean | string> = {};
  const lexiconMap = new Map<string, MdLexiconEntry>();
  const confusionRules: MdConfusionRule[] = [];
  const trapMap = new Map<string, MdTrapRule>();

  for (const p of packs) {
    Object.assign(parameters, p.parameters);
    Object.assign(layoutProfile, p.layoutProfile);
    for (const lex of p.lexicon) {
      lexiconMap.set(lex.term, lex);
    }
    confusionRules.push(...p.confusionRules);
    for (const trap of p.trapRules) {
      trapMap.set(trap.id, trap);
    }
  }

  confusionRules.sort((a, b) => b.weight - a.weight);

  return {
    name: packs.map((p) => p.name).join("+"),
    version: packs[packs.length - 1].version,
    domain: packs.map((p) => p.domain).join(","),
    description: packs.map((p) => p.description).filter(Boolean).join(" / "),
    parameters,
    layoutProfile,
    lexicon: Array.from(lexiconMap.values()),
    confusionRules,
    trapRules: Array.from(trapMap.values()),
  };
}

/**
 * `.weights.md`의 함정 규칙을 BioPhys CausalGraveyardStore에 주입합니다.
 */
export function applyPackToGraveyard(
  pack: MarkdownWeightPack,
  graveyard: CausalGraveyardStore
): number {
  let added = 0;
  for (const trap of pack.trapRules) {
    graveyard.assertTrap({
      id: trap.id,
      description: `[MD Weight: ${pack.name}] ${trap.pattern}`,
      penaltyWeight: trap.penalty,
      counterMeasure: trap.countermeasure,
    });
    added++;
  }
  return added;
}

/**
 * OCR/파싱 결과 텍스트에 `.weights.md`의 교정 규칙, 어휘 공명 점수, 함정 진단을 적용합니다.
 * HTML `<table>` 태그는 깨뜨리지 않고 본문 텍스트 구간에만 안전하게 교정을 수행합니다.
 */
export function applyMarkdownWeightPack(
  inputText: string,
  pack: MarkdownWeightPack
): MdWeightApplyResult {
  if (!inputText) {
    return {
      text: "",
      appliedRules: [],
      totalWeightDelta: 0,
      matchedLexiconTerms: [],
      lexiconScore: 0,
      triggeredTraps: [],
      totalTrapPenalty: 0,
    };
  }

  const appliedRules: string[] = [];
  let totalWeightDelta = 0;

  // 실제 HTML 태그(<table...>, <td> 등)만 보호하고 <보기> 같은 한국어 꺾쇠 표기는 그대로 교정
  const htmlTagSplitRe = /(<\/?[A-Za-z][A-Za-z0-9]*(?:\s[^>]*)?\/?>)/g;
  const htmlTagExactRe = /^<\/?[A-Za-z][A-Za-z0-9]*(?:\s[^>]*)?\/?>$/;
  const segments = inputText.split(htmlTagSplitRe);

  for (const rule of pack.confusionRules) {
    if (rule.contextRegex && !rule.contextRegex.test(segments.join(""))) {
      continue;
    }

    let matchedInPass = false;
    for (let i = 0; i < segments.length; i++) {
      const seg = segments[i];
      if (!seg || htmlTagExactRe.test(seg)) continue;
      rule.regex.lastIndex = 0;
      const replaced = seg.replace(rule.regex, rule.right);
      if (replaced !== seg) {
        segments[i] = replaced;
        matchedInPass = true;
      }
    }

    if (matchedInPass) {
      appliedRules.push(`${rule.wrong} -> ${rule.right}`);
      totalWeightDelta += rule.weight;
    }
  }

  const finalText = segments.join("");

  // 도메인 어휘 공명 점수 계산
  const matchedLexiconTerms: string[] = [];
  let lexiconScore = 0;
  for (const lex of pack.lexicon) {
    if (finalText.includes(lex.term)) {
      matchedLexiconTerms.push(lex.term);
      lexiconScore += lex.weight;
    }
  }

  // 잔존 함정 패턴 진단
  const triggeredTraps: Array<{
    readonly id: string;
    readonly penalty: number;
    readonly countermeasure: string;
  }> = [];
  let totalTrapPenalty = 0;
  for (const trap of pack.trapRules) {
    if (trap.regex.test(finalText)) {
      triggeredTraps.push({
        id: trap.id,
        penalty: trap.penalty,
        countermeasure: trap.countermeasure,
      });
      totalTrapPenalty += trap.penalty;
    }
  }

  return {
    text: finalText,
    appliedRules,
    totalWeightDelta: Number(totalWeightDelta.toFixed(3)),
    matchedLexiconTerms,
    lexiconScore: Number(lexiconScore.toFixed(3)),
    triggeredTraps,
    totalTrapPenalty: Number(totalTrapPenalty.toFixed(3)),
  };
}
