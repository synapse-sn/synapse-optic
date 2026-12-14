/**
 * 외국어 환각 차단 가드 및 NFKC 유니코드 정규화기
 * - KoOCR-Bench의 foreign 페널티(한글 문서 내 가나/키릴/히브리/중국어 전각 구두점 오출력) 원천 방어
 */

export interface ForeignGuardResult {
  readonly cleanedText: string;
  readonly foreignRemovedCount: number;
  readonly removedSampleChars: readonly string[];
}

const DISALLOWED_FOREIGN_SCRIPTS = [
  // 일본어 히라가나 / 가타카나 / 반각 가타카나
  /[\u3040-\u309F\u30A0-\u30FF\u31F0-\u31FF\uFF65-\uFF9F]/g,
  // 키릴 문자 (러시아어 등)
  /[\u0400-\u04FF\u0500-\u052F]/g,
  // 히브리 / 아랍 / 데바나가리 / 태국 문자
  /[\u0590-\u05FF\u0600-\u06FF\u0900-\u097F\u0E00-\u0E7F]/g,
] as const;

const CONTROL_CHARS_REGEX = /[\u0000-\u0008\u000B\u000C\u000E-\u001F\u007F\uFFFD]/g;

/**
 * 원문자(㉠~㉤, ⓐ~ⓔ, ①~⑩)와 단위(㎎, ℃)는 유지하고 전각 영숫자·중국어 구두점만 안전 반각으로 변환
 */
function normalizePreservingSymbols(raw: string): string {
  const nfc = raw.normalize("NFC");
  let out = "";
  for (let i = 0; i < nfc.length; i++) {
    const code = nfc.charCodeAt(i);
    if (code === 0x3000) {
      out += " ";
    } else if (code === 0x3002) {
      out += ".";
    } else if (code === 0x3001) {
      out += ",";
    } else if (code >= 0xff01 && code <= 0xff5e) {
      out += String.fromCharCode(code - 0xfee0);
    } else {
      out += nfc[i];
    }
  }
  return out;
}

const PAREN_HANJA_GLOSS_RE =
  /([가-힣A-Za-z0-9])\s*[(\[（〔][\u3400-\u4DBF\u4E00-\u9FFF\uF900-\uFAFF\s·,、]{1,16}[)\]）〕]/g;
const CJK_AND_EMOJI_RE =
  /[\u3400-\u4DBF\u4E00-\u9FFF\uF900-\uFAFF\u{1F600}-\u{1F64F}\u{1F300}-\u{1F5FF}\u{1F680}-\u{1F6FF}\u{1F1E0}-\u{1F1FF}]/gu;

/**
 * 한국어 문서 기준 원문자 보존 정규화 및 비정상 외국어 문자 오출력 제거
 * - 다중 라인 문서 구조(\n)를 유지하려면 preserveNewlines=true 지정
 * - stripCjkAndEmoji=true 지정 시 병기 괄호 한자 및 잔여 한자·이모지를 정리하여 순수 한글/영숫자 문서 규격 보장
 */
export function applyForeignScriptGuard(
  rawText: string,
  koreanDocumentMode: boolean = true,
  preserveNewlines: boolean = false,
  stripCjkAndEmoji: boolean = false
): ForeignGuardResult {
  if (!rawText) {
    return { cleanedText: "", foreignRemovedCount: 0, removedSampleChars: [] };
  }

  let normalized = normalizePreservingSymbols(rawText).replace(CONTROL_CHARS_REGEX, "");
  let removedCount = 0;
  const removedSamples: string[] = [];

  if (koreanDocumentMode) {
    for (const pattern of DISALLOWED_FOREIGN_SCRIPTS) {
      normalized = normalized.replace(pattern, (match) => {
        removedCount += match.length;
        if (removedSamples.length < 8) {
          removedSamples.push(match);
        }
        return "";
      });
    }

    if (stripCjkAndEmoji) {
      normalized = normalized.replace(PAREN_HANJA_GLOSS_RE, "$1");
      normalized = normalized.replace(CJK_AND_EMOJI_RE, (match) => {
        removedCount += match.length;
        if (removedSamples.length < 8) {
          removedSamples.push(match);
        }
        return "";
      });
    }
  }

  const cleanedText = preserveNewlines
    ? normalized
        .split("\n")
        .map((line) => line.replace(/[ \t]{2,}/g, " ").trimEnd())
        .join("\n")
        .trim()
    : normalized.replace(/[ \t]{2,}/g, " ").trim();

  return {
    cleanedText,
    foreignRemovedCount: removedCount,
    removedSampleChars: removedSamples,
  };
}
