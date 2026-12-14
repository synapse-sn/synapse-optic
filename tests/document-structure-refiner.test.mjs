import assert from "node:assert/strict";
import { test } from "node:test";
import {
  normalizeMarkdownTablesAndEscapes,
  removeSinglePageGeometricChrome,
} from "../src/snnOcr/documentStructureRefiner.ts";

test("가로(Landscape A4 842x595) 문서 상단 머리글 및 하단 쪽번호 제거", () => {
  const blocks = [
    { type: "paragraph", text: "2026년 산업동향 보고서", bbox: { page: 1, x: 40, y: 565, width: 180, height: 10 } },
    { type: "paragraph", text: "1. 개요 및 주요 현황 분석", bbox: { page: 1, x: 40, y: 420, width: 320, height: 14 } },
    { type: "paragraph", text: "본 보고서는 국내 제조업 전반의 생산성과 수출 지표를 종합 분석합니다.", bbox: { page: 1, x: 40, y: 380, width: 720, height: 12 } },
    { type: "paragraph", text: "- 12 -", bbox: { page: 1, x: 400, y: 20, width: 40, height: 10 } },
  ];
  const md = [
    "**2026년 산업동향 보고서**",
    "",
    "1. 개요 및 주요 현황 분석",
    "",
    "본 보고서는 국내 제조업 전반의 생산성과 수출 지표를 종합 분석합니다.",
    "",
    "- 12 -",
  ].join("\n");

  const cleaned = removeSinglePageGeometricChrome(md, blocks);
  assert.ok(!cleaned.includes("2026년 산업동향 보고서"), "가로 페이지 상단 머리글이 제거되어야 함");
  assert.ok(!cleaned.includes("- 12 -"), "하단 쪽번호가 제거되어야 함");
  assert.ok(cleaned.includes("본 보고서는 국내 제조업"), "본문은 유지되어야 함");
});

test("같은 Y좌표 좌우 분할 머리글 쌍 제거 및 각주 보호", () => {
  const blocks = [
    { type: "paragraph", text: "제3장 정책제언", bbox: { page: 1, x: 40, y: 805, width: 90, height: 10 } },
    { type: "paragraph", text: "KDI 연구보고서", bbox: { page: 1, x: 460, y: 805, width: 95, height: 10 } },
    { type: "paragraph", text: "정책 실행을 위한 단계별 로드맵은 다음과 같다.", bbox: { page: 1, x: 40, y: 650, width: 420, height: 12 } },
    { type: "paragraph", text: "주: 2025년 기준 잠정치임.", bbox: { page: 1, x: 40, y: 38, width: 160, height: 9 } },
  ];
  const md = [
    "제3장 정책제언    KDI 연구보고서",
    "",
    "정책 실행을 위한 단계별 로드맵은 다음과 같다.",
    "",
    "주: 2025년 기준 잠정치임.",
  ].join("\n");

  const cleaned = removeSinglePageGeometricChrome(md, blocks);
  assert.ok(!cleaned.includes("KDI 연구보고서"), "좌우 분할 머리글 쌍이 제거되어야 함");
  assert.ok(cleaned.includes("주: 2025년 기준 잠정치임."), "각주(주:)는 절대 제거되면 안 됨");
});

test("HTML 표 내부 마크다운 굵은글씨 제거 및 1행 장식 바닥글 표 제거", () => {
  const md = [
    "<table><tr><th>**항목**</th><th>__값__</th></tr><tr><td><p>매출</p></td><td>100</td></tr></table>",
    "",
    "<table><tr><td>한국개발연구원</td><td>- 4 -</td></tr></table>",
  ].join("\n");

  const normalized = normalizeMarkdownTablesAndEscapes(md, true);
  assert.ok(normalized.includes("<th>항목</th>"), "표 셀 내부 ** 제거");
  assert.ok(normalized.includes("<th>값</th>"), "표 셀 내부 __ 제거");
  assert.ok(normalized.includes("<td>매출</td>"), "표 셀 내부 <p> 제거");
  assert.ok(!normalized.includes("- 4 -"), "1행 장식 바닥글 표 제거");
});

test("상단 여백 인접 표 단위 주석((단위 : 명), Unit : Person)은 보존", () => {
  const blocks = [
    { type: "paragraph", text: "(단위 : 명)", bbox: { page: 1, x: 480, y: 540, width: 65, height: 9 } },
    { type: "paragraph", text: "Unit : Person", bbox: { page: 1, x: 480, y: 526, width: 70, height: 9 } },
    { type: "paragraph", text: "본문 통계 표 설명입니다.", bbox: { page: 1, x: 40, y: 400, width: 220, height: 11 } },
  ];
  const md = "(단위 : 명)\n\nUnit : Person\n\n본문 통계 표 설명입니다.";
  const cleaned = removeSinglePageGeometricChrome(md, blocks);
  assert.ok(cleaned.includes("(단위 : 명)"), "한글 표 단위 주석 보존");
  assert.ok(cleaned.includes("Unit : Person"), "영문 표 단위 주석 보존");
});

test("비정형 rowspan/부족 열 표를 완전 직사각형 격자로 패딩하고 다중 줄 파편 행을 병합", () => {
  const raw = [
    "<table>",
    "<tr><th>기관명</th><th>예산</th><th>집행액</th></tr>",
    "<tr><td>한국개발</td><td>1,200</td><td>1,150</td></tr>",
    "<tr><td>연구원</td><td></td><td></td></tr>",
    "<tr><td>산업연구원</td><td>980</td></tr>",
    "</table>",
  ].join("\n");

  const out = normalizeMarkdownTablesAndEscapes(raw, true);
  assert.ok(out.includes("한국개발 연구원"), "쪼개진 다중 줄 파편 행이 직전 셀로 병합되어야 함");
  assert.match(
    out,
    /<th>산업연구원<\/th>\s*<td>980<\/td>\s*<td><\/td>/,
    "짧은 행 끝에도 직사각형 격자 유지를 위해 빈 <td></td>가 채워져야 함"
  );
});
