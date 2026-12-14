import assert from 'node:assert/strict';
import { test } from 'node:test';
import { restoreBorderlessPdfTables as restore } from '../src/snnOcr/borderlessTableRefiner.ts';

const rows = [['구분', '건수', '비율'], ['국어', '100', '20%'], ['수학', '230', '45%']];
const md = rows.map((r) => r.join('\t')).join('\n');
const fixture = (content = rows, page = 1) => content.flatMap((r, y) => r.map((text, x) => ({
  type: 'paragraph', text, bbox: { page, x: 20 + 72 * x, y: 710 - 17 * y, width: 17 + text.length, height: 10 },
})));

test('reconstructs numeric table in order without dropping neighboring text', () => {
  const input = `제목\n\n${md}\n\n출처: 통계청`;
  const result = restore(input, fixture().reverse());
  assert.match(result, /^제목\n\n<table>\n<tr><th>구분<\/th><th>건수<\/th><th>비율<\/th><\/tr>/);
  assert.match(result, /<tr><td>수학<\/td><td>230<\/td><td>45%<\/td><\/tr>\n<\/table>\n\n출처: 통계청$/);
});

test('does not turn two-column prose into a table', () => {
  const prose = [['첫 제목', '둘째 제목'], ['왼쪽 본문 첫줄', '오른쪽 본문 첫줄'], ['왼쪽 본문 둘째줄', '오른쪽 본문 둘째줄']];
  const input = prose.map((r) => r.join('    ')).join('\n');
  assert.equal(restore(input, fixture(prose)), input);
});

test('does not touch already-rendered HTML or fenced code', () => {
  for (const input of [`<table>\n${md}\n</table>`, `\`\`\`text\n${md}\n\`\`\``]) {
    assert.equal(restore(input, fixture()), input);
  }
});

test('leaves a duplicate or noncontiguous source span unchanged', () => {
  for (const input of [`${md}\n\n${md}`, md.replace('국어', '다른 본문\n국어')]) {
    assert.equal(restore(input, fixture()), input);
  }
});

test('does not create a table across PDF page boundaries or misaligned columns', () => {
  const across = fixture().map((b, i) => ({ ...b, bbox: { ...b.bbox, page: i < 6 ? 1 : 2 } }));
  const shifted = fixture().map((b, i) => ({ ...b, bbox: { ...b.bbox, x: b.bbox.x + (i === 7 ? 21 : 0) } }));
  assert.equal(restore(md, across), md);
  assert.equal(restore(md, shifted), md);
});

test('escapes cell text for HTML and handles CRLF', () => {
  const content = [['구분 & 종류', '수량'], ['A', '3'], ['B', '4']];
  const input = content.map((r) => r.join('  ')).join('\r\n');
  assert.match(restore(input, fixture(content)), /<th>구분 &amp; 종류<\/th>/);
});

test('reconstructs statistical borderless tables with 4-digit year headers', () => {
  const yrRows = [['구분', '2022', '2023년'], ['수출액', '1,240', '1,580'], ['수입액', '980', '1,120']];
  const yrMd = yrRows.map((r) => r.join('   ')).join('\n');
  const res = restore(yrMd, fixture(yrRows));
  assert.match(res, /<th>구분<\/th><th>2022<\/th><th>2023년<\/th>/);
  assert.match(res, /<td>수출액<\/td><td>1,240<\/td><td>1,580<\/td>/);
});

test('reconstructs borderless tables with empty cells and colspan merged cells', () => {
  const blocks = [
    { type: 'paragraph', text: '항목', bbox: { page: 1, x: 20, y: 710, width: 30, height: 10 } },
    { type: 'paragraph', text: '상반기 합계', bbox: { page: 1, x: 100, y: 710, width: 120, height: 10 } },
    { type: 'paragraph', text: '구분', bbox: { page: 1, x: 20, y: 693, width: 30, height: 10 } },
    { type: 'paragraph', text: '1분기', bbox: { page: 1, x: 100, y: 693, width: 30, height: 10 } },
    { type: 'paragraph', text: '2분기', bbox: { page: 1, x: 180, y: 693, width: 30, height: 10 } },
    { type: 'paragraph', text: '매출', bbox: { page: 1, x: 20, y: 676, width: 30, height: 10 } },
    { type: 'paragraph', text: '120', bbox: { page: 1, x: 100, y: 676, width: 25, height: 10 } },
    { type: 'paragraph', text: '150', bbox: { page: 1, x: 180, y: 676, width: 25, height: 10 } },
    { type: 'paragraph', text: '비고', bbox: { page: 1, x: 20, y: 659, width: 30, height: 10 } },
    { type: 'paragraph', text: '270', bbox: { page: 1, x: 180, y: 659, width: 25, height: 10 } },
  ];
  const input = '항목  상반기 합계\n구분  1분기  2분기\n매출  120  150\n비고  270';
  const res = restore(input, blocks);
  assert.match(res, /colspan="2"/);
  assert.match(res, /<td>비고<\/td><td><\/td><td>270<\/td>/);
});

test('reconstructs 3-column non-numeric schedule/regulation borderless tables', () => {
  const sched = [
    ['단계', '담당부서', '주요내용'],
    ['접수', '기획팀', '서류검토'],
    ['심사', '평가팀', '현장실사'],
    ['확정', '운영팀', '결과통보'],
  ];
  const input = sched.map((r) => r.join('   ')).join('\n');
  const res = restore(input, fixture(sched));
  assert.match(res, /<table>\n<tr><th>단계<\/th><th>담당부서<\/th><th>주요내용<\/th><\/tr>/);
  assert.match(res, /<tr><td>확정<\/td><td>운영팀<\/td><td>결과통보<\/td><\/tr>/);
});
