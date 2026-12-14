import { describe, expect, test } from "bun:test";
import { SnnOcrNativeBridge, buildPdfVectorPacketQ4 } from "../src/snnOcr";

describe("Rust Q4 PDF 벡터·글리프 위상 표 복원 브리지 검증", () => {
  test("반개방형 다단 병합 헤더(rowspan/colspan) 및 단일 셀 줄바꿈(Soft-wrap)을 무손실 복원한다", () => {
    const bridge = new SnnOcrNativeBridge();
    const pageH = 842;
    const pdfY = (topDownY) => pageH - topDownY;

    const packet = buildPdfVectorPacketQ4({
      pageW: 595,
      pageH,
      horizontals: [
        { x1: 40, y1: pdfY(50), x2: 440, y2: pdfY(50), lineWidth: 1 },
        { x1: 180, y1: pdfY(75), x2: 440, y2: pdfY(75), lineWidth: 1 },
        { x1: 40, y1: pdfY(100), x2: 440, y2: pdfY(100), lineWidth: 1 },
        { x1: 40, y1: pdfY(190), x2: 440, y2: pdfY(190), lineWidth: 1 },
      ],
      verticals: [
        { x1: 180, y1: pdfY(190), x2: 180, y2: pdfY(50), lineWidth: 1 },
        { x1: 310, y1: pdfY(190), x2: 310, y2: pdfY(75), lineWidth: 1 },
      ],
      fillRects: [],
      glyphs: [
        { x0Td: 85, y0Td: 68, x1Td: 95, y1Td: 78, fontSize: 10, text: "구" },
        { x0Td: 110, y0Td: 68, x1Td: 120, y1Td: 78, fontSize: 10, text: "분" },
        { x0Td: 275, y0Td: 58, x1Td: 345, y1Td: 68, fontSize: 10, text: "2025년 실적" },
        { x0Td: 230, y0Td: 83, x1Td: 255, y1Td: 93, fontSize: 10, text: "건수" },
        { x0Td: 360, y0Td: 83, x1Td: 385, y1Td: 93, fontSize: 10, text: "금액" },
        { x0Td: 60, y0Td: 110, x1Td: 130, y1Td: 120, fontSize: 10, text: "지방자치단체" },
        { x0Td: 60, y0Td: 126, x1Td: 120, y1Td: 136, fontSize: 10, text: "행정안전부" },
        { x0Td: 235, y0Td: 118, x1Td: 258, y1Td: 128, fontSize: 10, text: "120" },
        { x0Td: 360, y0Td: 118, x1Td: 395, y1Td: 128, fontSize: 10, text: "4,500" },
        { x0Td: 60, y0Td: 158, x1Td: 100, y1Td: 168, fontSize: 10, text: "교육청" },
        { x0Td: 238, y0Td: 158, x1Td: 255, y1Td: 168, fontSize: 10, text: "85" },
        { x0Td: 360, y0Td: 158, x1Td: 395, y1Td: 168, fontSize: 10, text: "2,100" },
      ],
    });

    const out = bridge.reconstructPdfTablesQ4(packet);
    expect(out.ok).toBe(true);
    expect(out.tables.length).toBe(1);
    expect(out.tables[0].rows).toBe(4);
    expect(out.tables[0].cols).toBe(3);
    expect(out.tables[0].html).toContain('<th rowspan="2">구분</th>');
    expect(out.tables[0].html).toContain('<th colspan="2">2025년 실적</th>');
    expect(out.tables[0].html).toContain("<th>지방자치단체 행정안전부</th><td>120</td><td>4,500</td>");
  });
});
