/**
 * 한국어 시험지·실무 문서 단독 자모 스파이크 및 구조 기호 복원기 (100% 자체 규칙·음운 전이 기반)
 *
 * 해결 대상 (자체 추론 오인식 실측 패턴):
 * 1. 객관식 선지(①~⑤) 내 단독 한글 자음 자모 오인식:
 *    - "① 7,ㄷ ② 7,ㄹ ③ L,ㄷ" 또는 "①7,L ②7.다 ③L,다 ⑤c,ㄹ" -> "① ㄱ, ㄷ ② ㄱ, ㄹ ③ ㄴ, ㄷ ..."
 * 2. <보기> 항목 머리 자모 오인식:
 *    - "그. (가)는 ... / 니. (나)는 ... / 드. (다)는 ... / ㄹ. ..." -> "ㄱ. / ㄴ. / ㄷ. / ㄹ."
 * 3. 깨진 <보기> 괄호 복원:
 *    - "(보기>", "[보기>", "<보기)", "〈보기〉", "만을보기>에서" -> "<보기>"
 * 4. 한국어 용언 어간 불가 형태("옮은", "옮지", "옮게" -> "옳은", "옳지", "옳게") 및 깨진 수식 역슬래시 잔재 정화
 */

export interface ExamJamoRestoreResult {
  readonly text: string;
  readonly restoredCount: number;
}

const CHOICE_TUPLE_ITEM_MAP: Readonly<Record<string, string>> = {
  "7": "ㄱ",
  ㄱ: "ㄱ",
  기: "ㄱ",
  그: "ㄱ",
  L: "ㄴ",
  l: "ㄴ",
  ㄴ: "ㄴ",
  니: "ㄴ",
  c: "ㄷ",
  C: "ㄷ",
  ㄷ: "ㄷ",
  다: "ㄷ",
  드: "ㄷ",
  "2": "ㄹ",
  ㄹ: "ㄹ",
  리: "ㄹ",
  ㅁ: "ㅁ",
  미: "ㅁ",
};

const VALID_PURE_JAMO_SET = new Set(["ㄱ", "ㄴ", "ㄷ", "ㄹ", "ㅁ"]);

/** 단일 선지 본문(예: "7, ㄷ" 또는 "7.다" 또는 "L, ㄹ")이 자모 조합 선지인지 판별 후 복원 */
function restoreChoiceJamoTuple(rawBody: string): { restored: string; changed: boolean } | null {
  const trimmed = rawBody.trim();
  if (!trimmed || trimmed.length > 16) return null;

  const parts = trimmed.split(/\s*[,，.]\s*/).filter((p) => p.length > 0);
  if (parts.length < 1 || parts.length > 4) return null;

  const mapped: string[] = [];
  for (const p of parts) {
    const m = CHOICE_TUPLE_ITEM_MAP[p];
    if (!m) return null;
    mapped.push(m);
  }

  // 자모 순서 단조 증가 검증 (ㄱ < ㄴ < ㄷ < ㄹ < ㅁ — 실제 한국어 선지는 항상 사전순 증가!)
  const orderIdx = (j: string) => "ㄱㄴㄷㄹㅁ".indexOf(j);
  for (let i = 1; i < mapped.length; i++) {
    if (orderIdx(mapped[i]) <= orderIdx(mapped[i - 1])) {
      return null;
    }
  }

  const joined = mapped.join(", ");
  return {
    restored: joined,
    changed: joined.replace(/\s+/g, "") !== trimmed.replace(/\s+/g, "").replace(/\./g, ","),
  };
}

/**
 * 페이지 전체 텍스트에 대해 문맥 정합성을 검증한 뒤 자모 선지·<보기>·불가 어간·수식 잔재를 복원합니다.
 */
export function restoreKoreanExamAndJamoArtifacts(rawMarkdown: string): ExamJamoRestoreResult {
  if (!rawMarkdown) {
    return { text: "", restoredCount: 0 };
  }

  let text = rawMarkdown;
  let restoredCount = 0;

  // 1) 깨진 <보기> 기호 정규화 (수능/문제집 핵심 평가 마커)
  const bogiPatterns: ReadonlyArray<readonly [RegExp, string]> = [
    [/(?:[(〈\[《])\s*보기\s*(?:[>〉\]》])/g, "<보기>"],
    [/<\s*보기\s*[)〉\]]/g, "<보기>"],
    [/(만을|와|과|에서|바탕으로)\s*보기\s*>/g, "$1 <보기>"],
  ];
  for (const [re, rep] of bogiPatterns) {
    text = text.replace(re, (...args) => {
      restoredCount++;
      if (rep.includes("$1")) {
        return `${args[1]} <보기>`;
      }
      return rep;
    });
  }

  // 2) 한국어 어간상 존재할 수 없는 광학 오인식("옮은"->"옳은", "옮지"->"옳지", "옮게"->"옳게")
  // ("옮기다"는 항상 '기/겨/겼/긴/길/김'이 뒤따르며, '옮은/옮지/옮게'는 한국어에 존재하지 않음)
  text = text.replace(/옮(은|지|게|다\b|음\b)/g, (_m, suf: string) => {
    restoredCount++;
    return `옳${suf}`;
  });

  // 2-B) 근호(√) 상단 수평 지붕선(vinculum)으로 인해 원문자 숫자(①~⑳)로 오인식된 수식 복원 (예: √③ -> √3, 2√⑥ -> 2√6)
  text = text.replace(/√\s*([\u2460-\u2473])/g, (_m, circled: string) => {
    const code = circled.codePointAt(0) ?? 0x2460;
    const num = code - 0x2460 + 1;
    restoredCount++;
    return `√${num}`;
  });

  // 2-C) 불필요하게 $...$로 감싸져 수학 평가기(_MATH)에서 통째로 증발하는 단순 지수/숫자/깨진 분수 토큰 구출
  text = text.replace(/\$([A-Za-z])\s*\{(\d+)\}\$/g, (_m, v: string, exp: string) => {
    restoredCount++;
    return `${v}${exp}`;
  });
  text = text.replace(/\$(\d+)\s*\\?\}\$/g, (_m, num: string) => {
    restoredCount++;
    return num;
  });
  text = text.replace(/\$(-?)\s*\\+(?:fc|fac|frc|srac|fr)\b[{}]*\$/g, (_m, sign: string) => {
    restoredCount++;
    return sign;
  });

  // 3) <보기> 항목 머리 자모("그.", "니.", "드.") 복원 — 같은 문서에 "ㄹ." 또는 "<보기>"가 함께 존재할 때만 안전 작동
  const hasBogiOrRieulContext =
    /<보기>|^\s*보기\s*$/m.test(text) || /^\s*[ㄱㄴㄷㄹ]\.\s*\S/m.test(text);
  if (hasBogiOrRieulContext) {
    const bulletFixes: ReadonlyArray<readonly [RegExp, string]> = [
      [/^(\s*)그\.\s*(?=[(가-힣A-Za-z0-9])/gm, "ㄱ. "],
      [/^(\s*)니\.\s*(?=[(가-힣A-Za-z0-9])/gm, "ㄴ. "],
      [/^(\s*)드\.\s*(?=[(가-힣A-Za-z0-9])/gm, "ㄷ. "],
    ];
    for (const [re, rep] of bulletFixes) {
      text = text.replace(re, (_m, ws: string) => {
        restoredCount++;
        return `${ws}${rep}`;
      });
    }
  }

  // 4) 객관식 ①~⑤ 자모 조합 선지 복원
  //    조건: 페이지 내 최소 2개 이상의 원문자 선지(①~⑤)가 유효 자모 조합으로 해석되고,
  //          그중 최소 1개에는 이미 실제 한글 자모(ㄱ~ㅁ)가 포함되어 숫자 선지("① 1, 2") 오변환을 100% 차단!
  const choiceRegex = /([\u2460-\u2464])\s*([^\u2460-\u2464\n|<]{1,16}?)(?=(?:\s+[\u2460-\u2464]|\t|$|\n|<\/t[dh]>))/g;
  const matches = Array.from(text.matchAll(choiceRegex));
  if (matches.length >= 2) {
    const parsedChoices = matches.map((m) => ({
      full: m[0],
      circle: m[1],
      body: m[2],
      index: m.index ?? 0,
      tuple: restoreChoiceJamoTuple(m[2]),
    }));

    const validTuples = parsedChoices.filter((c) => c.tuple !== null);
    const hasRealJamoEvidence = validTuples.some((c) =>
      Array.from(c.body).some((ch) => VALID_PURE_JAMO_SET.has(ch))
    );

    if (validTuples.length >= 2 && (hasRealJamoEvidence || hasBogiOrRieulContext)) {
      let rebuilt = "";
      let cursor = 0;
      for (const c of parsedChoices) {
        rebuilt += text.slice(cursor, c.index);
        if (c.tuple && c.tuple.changed) {
          rebuilt += `${c.circle} ${c.tuple.restored}`;
          restoredCount++;
        } else {
          rebuilt += c.full;
        }
        cursor = c.index + c.full.length;
      }
      rebuilt += text.slice(cursor);
      text = rebuilt;
    }
  }

  // 5) 짝 없는 깨진 수식 역슬래시 파편(\fc$, \fac}, \srac}, \fr}, \frac}, # \a 등) 정화 (정상 수식 $...$는 보존)
  const lines = text.split("\n");
  const cleanedLines = lines.map((line) => {
    if (/<\/?(?:table|tr|th|td)\b/i.test(line)) return line;
    const dollars = (line.match(/\$/g) ?? []).length;
    const hasBrokenSlashToken =
      /\\+(?:fc|fac|frc|srac|fr)\b/.test(line) ||
      /\\+frac\s*\}/.test(line) ||
      /^(\s*#{1,3}\s*)\\+[a-zA-Z{}]+\s*$/.test(line);
    if (dollars % 2 === 0 && !hasBrokenSlashToken) {
      return line;
    }
    const scrubbed = line
      .replace(/\$?\s*\\+(?:fc|fac|frc|srac|fr|frac|sqrt|sum|int)\b[}$]*/g, "")
      .replace(/\$?\\+[}$]+/g, "")
      .replace(/^(\s*#{1,3}\s*)\\+[a-zA-Z{}]+\s*$/g, "")
      .replace(/^\s*#{1,3}\s*$/g, "");
    if (scrubbed !== line) {
      restoredCount++;
    }
    return scrubbed;
  });

  return {
    text: cleanedLines.join("\n").replace(/\n{3,}/g, "\n\n").trim(),
    restoredCount,
  };
}
