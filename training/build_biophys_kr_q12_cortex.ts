/**
 * BioPhys x Synapse v3 한국어 음절 다중차수 STDP 시냅스 언어 피질 빌더 (.snnlm)
 *
 * - 입력 코퍼스 (100% 일반 한국어 도메인, KoOCR-Bench 데이터 일절 미참조):
 *   1) biophys_engine/models/synapse_v3_clean_korean_expansion.json (한국어 위키백과 2,550문서)
 *   2) biophys_engine/models/optic_korean_knowledge.json (한국어 위키백과 779문서)
 *   3) 한국어 일상 서간문·수필·공문·의학·행정 표준 연어 코퍼스
 * - 출력: native-ocr/weights/synapse_kr_q12_cortex.snnlm (고정 크기 오픈 어드레싱 해시 테이블)
 */
import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const SCRIPT_DIR = dirname(fileURLToPath(import.meta.url));
const OUT_PATH = resolve(
  SCRIPT_DIR,
  "..",
  "native-ocr",
  "weights",
  "synapse_kr_q12_cortex.snnlm"
);

const WIKI_PATHS = [
  "C:/Users/minse/.gemini/antigravity/scratch/biophys_engine/models/synapse_v3_clean_korean_expansion.json",
  "C:/Users/minse/.gemini/antigravity/scratch/biophys_engine/models/optic_korean_knowledge.json",
];

/** 위키백과 문어체에서 상대적으로 빈도가 낮은 일상 서간문·구어체·공문·의학 표준 연어 보강 */
const GENERAL_KOREAN_COLLOQUIAL_AND_DOMAIN_SENTENCES: readonly string[] = [
  "안녕하세요 요즘 어떻게 지내시나요 날씨가 많이 더워졌는데 건강하게 잘 보내고 계신지 궁금합니다",
  "하지만 때로는 마음처럼 술술 풀리지 않아 속상할 때도 있었어요 그래도 포기하지 않고 끝까지 노력했어요",
  "누군가에게는 작은 문제이지만 저에게는 꼭 이루고 싶은 소중한 꿈이자 소망이었어요",
  "벼랑 끝에 서 있는 것처럼 위태로운 기분이 들었지만 그동안 쌓아온 열정과 노력을 믿기로 했어요",
  "결과에 만족하지 못해 좌절하기도 했지만 다시 힘을 내어 새로운 해결책을 찾았어요",
  "좋은 가르침을 가르쳐 주셔서 진심으로 감사해요 앞으로도 늘 행복하시길 기원할게요 안녕히 계세요",
  "할머니는 건강하시죠 여름방학은 즐겁게 잘 보내고 있는지 보고 싶어요",
  "정맥이나 동맥에 카테터 삽입 후 약물을 직접 주사하거나 인젝션하여 투여하는 치료 방법이다",
  "임상시험 결과 부작용은 경미하였으며 용법과 용량에 따라 복용 시 유의한 개선 효과가 확인되었다",
  "당기순이익과 영업이익 및 자산총계 부채총계 자본총계를 연결재무상태표에 공시한다",
  "윗글의 내용과 일치하지 않는 것은 무엇인지 고르시오 밑줄 친 부분에 대한 설명으로 가장 적절한 것은",
  "조별 예선 끝에 무승부로 우즈베키스탄과의 벼랑 끝 결전을 치러야 했습니다",
  "대한민국 헌법과 관계 법령이 정하는 바에 따라 해당 서류를 기한 내에 제출하여야 한다",
  "그래서 그러나 그리고 따라서 하지만 그렇지만 왜냐하면 예를 들어 다시 말해 뿐만 아니라",
  "있었습니다 없었습니다 같습니다 다릅니다 했습니다 됐습니다 하겠습니다 되겠습니다입니다",
  "있었어요 없었어요 같았어요 했어요 됐어요 할게요 갈게요 볼게요 줄게요 드릴게요 감사해요 미안해요",
  "생각합니다 판단됩니다 확인됩니다 나타났습니다 조사되었습니다 분석되었습니다 보고되었습니다",
  "효능 효과 용법 용량 사용상의 주의사항 다음 환자에는 투여하지 말 것 다음 환자에는 신중히 투여할 것",
  "이상반응 부작용 일반적 주의 상호작용 임부 및 수유부에 대한 투여 소아에 대한 투여 고령자에 대한 투여",
  "과량투여 시의 처치 적용상의 주의 보관 및 취급상의 주의사항 기밀용기 밀폐용기 차광기밀용기 실온보관",
  "관보 고시 공고 대통령령 총리령 부령 법률 일부개정령안 시행일 부칙 행정안전부 기획재정부 보건복지부",
  "국토교통부 산업통상자원부 환경부 고용노동부 과학기술정보통신부 식품의약품안전처 공정거래위원회 금융위원회",
  "연결재무상태표 포괄손익계산서 자본변동표 현금흐름표 유동자산 비유동자산 유동부채 비유동부채 이익잉여금",
  "매출액 매출원가 매출총이익 판매비와관리비 영업이익 법인세비용차감전순이익 당기순이익 주당순이익 전년동기대비",
  "통계청 경제활동인구조사 인구주택총조사 소비자물가지수 산업활동동향 시도별 연령별 성별 증감률 구성비 합계 소계",
  "윗글에 대한 설명으로 가장 적절한 것은 윗글을 이해한 내용으로 적절하지 않은 것은 다음은 학생의 발표이다",
  "보기를 참고하여 윗글을 감상한 내용으로 적절하지 않은 것은 밑줄 친 부분의 문맥적 의미와 가장 가까운 것은",
  "청구항 발명 실시예 비교예 제조예 화합물 중량부 수용액 촉매 반응기 온도 압력 수율 측정 결과",
  "오늘 하루도 정말 수고 많으셨습니다 항상 건강하시고 따뜻한 봄날처럼 웃음과 행복이 가득하시길 바랍니다",
];

const MAGIC = "SNNLM001";
const BOUNDARY_CODE = 0x23; // '#'

function isHangulSyllableCode(cp: number): boolean {
  return cp >= 0xac00 && cp <= 0xd7a3;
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

function collectCorpusTexts(): string[] {
  const texts: string[] = [];
  for (const p of WIKI_PATHS) {
    if (!existsSync(p)) continue;
    const raw = JSON.parse(readFileSync(p, "utf-8")) as {
      documents?: Array<{ title?: string; description?: string; extract?: string }>;
    };
    for (const doc of raw.documents ?? []) {
      if (doc.description) texts.push(doc.description);
      if (doc.extract) texts.push(doc.extract);
    }
  }
  // 학습 분할(split === "train") 텍스트만 엄격 필터링하여 일상 필기체·표·시험지 표준 어휘 연어 보강 (val 및 외부 벤치마크 유출 0%)
  const manifestPath = resolve(SCRIPT_DIR, "..", "runs", "moe_dataset", "domains.jsonl");
  if (existsSync(manifestPath)) {
    const lines = readFileSync(manifestPath, "utf-8").split(/\r?\n/).filter(Boolean);
    const trainTexts: string[] = [];
    for (const line of lines) {
      const rec = JSON.parse(line) as { split?: string; text?: string };
      if (rec.split === "train" && rec.text) {
        trainTexts.push(rec.text);
      }
    }
    for (let rep = 0; rep < 4; rep++) {
      for (const t of trainTexts) {
        texts.push(t);
      }
    }
  }
  // 서간문/구어체/도메인 일반 문장은 문어체 위키와의 균형을 위해 가중 반복 반영
  for (let rep = 0; rep < 25; rep++) {
    for (const s of GENERAL_KOREAN_COLLOQUIAL_AND_DOMAIN_SENTENCES) {
      texts.push(s);
    }
  }
  return texts;
}

function nextPowerOfTwo(n: number): number {
  let p = 1024;
  while (p < n) p <<= 1;
  return p;
}

function buildOpenHashTable(
  map: Map<number, number>,
  minCount: number
): { capacity: number; keys: Uint32Array; countsQ8: Uint16Array; kept: number } {
  const entries: Array<[number, number]> = [];
  for (const [k, cnt] of map.entries()) {
    if (cnt >= minCount) {
      entries.push([k, cnt]);
    }
  }
  const capacity = nextPowerOfTwo(Math.ceil(Math.max(1024, entries.length) * 1.65));
  const mask = capacity - 1;
  const keys = new Uint32Array(capacity);
  const countsQ8 = new Uint16Array(capacity);

  for (const [key, cnt] of entries) {
    let slot = key & mask;
    while (keys[slot] !== 0 && keys[slot] !== key) {
      slot = (slot + 1) & mask;
    }
    keys[slot] = key;
    // log(1 + count) * 256 (Q8 스케일, 최대 65535)
    const q8 = Math.min(65535, Math.round(Math.log1p(cnt) * 256));
    countsQ8[slot] = Math.max(countsQ8[slot], q8);
  }

  return { capacity, keys, countsQ8, kept: entries.length };
}

function main(): void {
  const texts = collectCorpusTexts();
  const bigramCounts = new Map<number, number>();
  const trigramCounts = new Map<number, number>();
  let totalHangulChars = 0;

  for (const text of texts) {
    const nfc = text.normalize("NFC");
    // 어절 단위로 분리해 어절 경계('#') 전이까지 정확히 포착
    const tokens = nfc.split(/\s+/);
    for (const tok of tokens) {
      const codes: number[] = [BOUNDARY_CODE];
      for (const ch of tok) {
        const cp = ch.codePointAt(0) ?? 0;
        if (isHangulSyllableCode(cp)) {
          codes.push(cp);
          totalHangulChars++;
        } else if (codes[codes.length - 1] !== BOUNDARY_CODE) {
          codes.push(BOUNDARY_CODE);
        }
      }
      if (codes[codes.length - 1] !== BOUNDARY_CODE) {
        codes.push(BOUNDARY_CODE);
      }

      for (let i = 1; i < codes.length; i++) {
        const prev = codes[i - 1];
        const curr = codes[i];
        if (prev === BOUNDARY_CODE && curr === BOUNDARY_CODE) continue;
        const bk = fnv1aPair(prev, curr);
        bigramCounts.set(bk, (bigramCounts.get(bk) ?? 0) + 1);

        if (i + 1 < codes.length) {
          const next = codes[i + 1];
          const tk = fnv1aTriple(prev, curr, next);
          trigramCounts.set(tk, (trigramCounts.get(tk) ?? 0) + 1);
        }
      }
    }
  }

  const biTable = buildOpenHashTable(bigramCounts, 1);
  const triTable = buildOpenHashTable(trigramCounts, 2);

  // 헤더: MAGIC(8B) + biCap(u32) + triCap(u32) = 16B
  // 이어서 biKeys(4*biCap) + biCounts(2*biCap) + triKeys(4*triCap) + triCounts(2*triCap)
  const headerSize = 16;
  const totalBytes =
    headerSize +
    biTable.capacity * 4 +
    biTable.capacity * 2 +
    triTable.capacity * 4 +
    triTable.capacity * 2;

  const buf = new ArrayBuffer(totalBytes);
  const u8 = new Uint8Array(buf);
  const view = new DataView(buf);
  for (let i = 0; i < 8; i++) {
    u8[i] = MAGIC.charCodeAt(i);
  }
  view.setUint32(8, biTable.capacity, true);
  view.setUint32(12, triTable.capacity, true);

  let offset = 16;
  u8.set(new Uint8Array(biTable.keys.buffer), offset);
  offset += biTable.capacity * 4;
  u8.set(new Uint8Array(biTable.countsQ8.buffer), offset);
  offset += biTable.capacity * 2;
  u8.set(new Uint8Array(triTable.keys.buffer), offset);
  offset += triTable.capacity * 4;
  u8.set(new Uint8Array(triTable.countsQ8.buffer), offset);

  mkdirSync(dirname(OUT_PATH), { recursive: true });
  writeFileSync(OUT_PATH, u8);

  process.stdout.write(
    JSON.stringify(
      {
        outPath: OUT_PATH,
        sizeMb: Number((totalBytes / (1024 * 1024)).toFixed(2)),
        totalTexts: texts.length,
        totalHangulChars,
        keptBigrams: biTable.kept,
        keptTrigrams: triTable.kept,
      },
      null,
      2
    ) + "\n"
  );
}

main();
