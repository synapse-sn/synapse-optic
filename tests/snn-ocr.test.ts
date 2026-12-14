import { describe, expect, it } from "bun:test";
import { existsSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { extractTextWithOcr } from "../src/ocr";
import {
  ActiveInferenceEpistemicGate,
  BioPhysSequenceRescorer,
  CausalGraveyardStore,
  ConfidenceCascadeResolver,
  HangulJamoSpikeAnalyzer,
  HomeostaticPidController,
  SNN_OCR_CONFIG,
  SnnOcrNativeBridge,
  SynapseSnnOcrEngine,
  TemporalRingWal,
  VcgTruthfulConsensusArbiter,
  applyForeignScriptGuard,
  decodePngToGrayscale,
  encodeGrayscalePng,
  normalizeMarkdownTablesAndEscapes,
  removeSinglePageGeometricChrome,
  restoreKoreanExamAndJamoArtifacts,
  runChromiumWebGpuSnnParityTest,
  serializeTableToHtml,
  solveTwoColumnInterleaving,
  type NativeTableResult,
} from "../src/snnOcr";

function createWhiteGrayImage(width: number, height: number): Uint8Array {
  return new Uint8Array(width * height).fill(255);
}

function drawBlackHLine(buf: Uint8Array, w: number, y: number, x0: number, x1: number): void {
  for (let x = x0; x <= x1; x++) {
    buf[y * w + x] = 0;
  }
}

function drawBlackVLine(buf: Uint8Array, w: number, x: number, y0: number, y1: number): void {
  for (let y = y0; y <= y1; y++) {
    buf[y * w + x] = 0;
  }
}

function fillBlackRect(
  buf: Uint8Array,
  w: number,
  x: number,
  y: number,
  rw: number,
  rh: number
): void {
  for (let yy = y; yy < y + rh; yy++) {
    for (let xx = x; xx < x + rw; xx++) {
      buf[yy * w + xx] = 16;
    }
  }
}

describe("🧠 Synapse SNN-OCR Phase 1~2 네이티브 파이프라인 통합 검증", () => {
  it("1. [Retina & V1 & XY-Cut++] 여백 타일 75%+ 스킵, 병합 표(rowspan/colspan), 다단 읽기 순서를 정확히 분석한다", () => {
    const w = 800;
    const h = 640;
    const img = createWhiteGrayImage(w, h);

    // 1) 상단 H1 대제목 (높이 34px)
    fillBlackRect(img, w, 60, 24, 320, 34);

    // 2) 중단 2단 컬럼 (높이 14px)
    fillBlackRect(img, w, 60, 100, 260, 14);
    fillBlackRect(img, w, 60, 128, 240, 14);
    fillBlackRect(img, w, 440, 100, 260, 14);
    fillBlackRect(img, w, 440, 128, 240, 14);

    // 3) 하단 3행x3열 병합 표 (x: 80..560, y: 220..370)
    drawBlackHLine(img, w, 220, 80, 560);
    drawBlackHLine(img, w, 270, 80, 560);
    drawBlackHLine(img, w, 320, 240, 560); // (1,0)-(2,0) 수평선 생략 -> rowspan=2
    drawBlackHLine(img, w, 370, 80, 560);

    drawBlackVLine(img, w, 80, 220, 370);
    drawBlackVLine(img, w, 240, 220, 370);
    drawBlackVLine(img, w, 400, 270, 370); // (0,1)-(0,2) 수직선 생략 -> colspan=2
    drawBlackVLine(img, w, 560, 220, 370);

    const bridge = new SnnOcrNativeBridge();
    const layout = bridge.analyzeLayout({ width: w, height: h, pixels: img });

    expect(layout.ok).toBe(true);
    expect(layout.retina.tileSparsity).toBeGreaterThanOrEqual(0.75);
    expect(layout.tables.length).toBe(1);

    const tbl = layout.tables[0];
    expect(tbl.rows).toBe(3);
    expect(tbl.cols).toBe(3);
    const headerSpan = tbl.cells.find((c) => c.row === 0 && c.col === 1);
    const sideSpan = tbl.cells.find((c) => c.row === 1 && c.col === 0);
    expect(headerSpan?.colspan).toBe(2);
    expect(sideSpan?.rowspan).toBe(2);

    // 읽기 순서: H1 -> 왼쪽단(x<400) 2줄 -> 오른쪽단(x>=400) 2줄 -> Table
    expect(layout.blocks.length).toBe(6);
    expect(layout.blocks[0].kind).toBe("h1");
    expect(layout.blocks[1].bbox.x).toBeLessThan(400);
    expect(layout.blocks[2].bbox.x).toBeLessThan(400);
    expect(layout.blocks[3].bbox.x).toBeGreaterThanOrEqual(400);
    expect(layout.blocks[4].bbox.x).toBeGreaterThanOrEqual(400);
    expect(layout.blocks[5].kind).toBe("table");
  });

  it("2. [HTML Table Serializer & Foreign Script Guard] 정식 HTML <table> 및 외국어 환각 차단·NFKC 정규화를 수행한다", () => {
    const sampleTable: NativeTableResult = {
      rows: 2,
      cols: 2,
      bbox: { x: 0, y: 0, width: 200, height: 100 },
      cells: [
        { row: 0, col: 0, rowspan: 1, colspan: 2, isHeader: true, text: "통계 요약 <2026>", bbox: { x: 0, y: 0, width: 200, height: 50 } },
        { row: 1, col: 0, rowspan: 1, colspan: 1, isHeader: false, text: "매출액", bbox: { x: 0, y: 50, width: 100, height: 50 } },
        { row: 1, col: 1, rowspan: 1, colspan: 1, isHeader: false, text: "120억원", bbox: { x: 100, y: 50, width: 100, height: 50 } },
      ],
    };

    const html = serializeTableToHtml(sampleTable);
    expect(html).toContain('<table border="1">');
    expect(html).toContain('<thead><tr><th colspan="2">통계 요약 &lt;2026&gt;</th></tr></thead>');
    expect(html).toContain("<tbody><tr><td>매출액</td><td>120억원</td></tr></tbody>");

    const guarded = applyForeignScriptGuard("대한민국１００％アあД 정책보고서", true);
    expect(guarded.cleanedText).toBe("대한민국100% 정책보고서");
    expect(guarded.foreignRemovedCount).toBe(3);
  });

  it("3. [PNG 무손실 왕복 & ConfidenceCascade + STDP] 저신뢰 패치만 선택 에스컬레이션하고 STDP 캐시로 재호출을 절감한다", async () => {
    const w = 64;
    const h = 32;
    const img = createWhiteGrayImage(w, h);
    fillBlackRect(img, w, 8, 8, 24, 16);

    const png = encodeGrayscalePng(img, w, h);
    const decoded = decodePngToGrayscale(png);
    expect(decoded.width).toBe(w);
    expect(decoded.height).toBe(h);
    expect(decoded.pixels[10 * w + 12]).toBe(16);
    expect(decoded.pixels[0]).toBe(255);

    const resolver = new ConfidenceCascadeResolver(1.5, 0.5);
    let externalCalls = 0;
    const mockVlm = async (input: { mimeType: string; bytes: Uint8Array }) => {
      externalCalls++;
      expect(input.mimeType).toBe("image/png");
      // 크롭 PNG 유효성 확인
      const cropImg = decodePngToGrayscale(input.bytes);
      expect(cropImg.width).toBe(40);
      return "손글씨 교정 정답";
    };

    const candidates = [
      { id: "blk:0", bbox: { x: 0, y: 0, width: 40, height: 32 }, localText: "인쇄정답", confidenceMargin: 3.4 },
      { id: "blk:1", bbox: { x: 4, y: 4, width: 40, height: 24 }, localText: "불확실추정", confidenceMargin: 0.4 },
    ];

    const firstPass = await resolver.resolveCandidates(img, w, h, candidates, mockVlm);
    expect(externalCalls).toBe(1);
    expect(firstPass.get("blk:0")?.source).toBe("local_snn");
    expect(firstPass.get("blk:1")?.text).toBe("손글씨 교정 정답");
    expect(firstPass.get("blk:1")?.source).toBe("vlm_escalated");

    // 동일 저신뢰 패턴 재등장 시 STDP 캐시 적중으로 외부 VLM 추가 호출 0회
    const secondPass = await resolver.resolveCandidates(img, w, h, candidates, mockVlm);
    expect(externalCalls).toBe(1);
    expect(secondPass.get("blk:1")?.source).toBe("stdp_cache");
    expect(secondPass.get("blk:1")?.stdpCacheHit).toBe(true);
  });

  it("4. [OpticOcrEngine 어댑터 & 실제 학습된 .snnbin 한국어 인식] 외부 API 없이 로컬 FFI SNN 추론을 수행한다", async () => {
    const weightsExists = SNN_OCR_CONFIG.WEIGHTS_CANDIDATES.some((p) => existsSync(p));
    if (!weightsExists) {
      throw new Error("학습된 .snnbin 가중치 파일(synapse_ko_snn_v1.snnbin)이 존재해야 합니다.");
    }

    const engine = new SynapseSnnOcrEngine();
    const fixturePath = join(__dirname, "fixtures", "ko_sample_line.png");
    if (existsSync(fixturePath)) {
      const pngBytes = new Uint8Array(readFileSync(fixturePath));
      const { text } = await extractTextWithOcr(pngBytes, engine.asOpticOcrEngine(), "image/png");
      expect(text.length).toBeGreaterThan(0);

      const lineRes = engine.recognizeLine(pngBytes);
      expect(lineRes.ok).toBe(true);
      expect(lineRes.firingRate).toBeGreaterThan(0);
      expect(lineRes.firingRate).toBeLessThan(0.75);
    } else {
      // 픽스처 미생성 환경에서도 파이프라인 크래시 없음을 검증
      const blankPng = encodeGrayscalePng(createWhiteGrayImage(128, 32), 128, 32);
      const res = await engine.recognizePage(blankPng);
      expect(res.ok).toBe(true);
      expect(res.retina.tileSparsity).toBe(1);
    }
  });

  it("5. [BioPhys x Synapse v3 이식 검증] 자모 스파이크·Graveyard 인지 함정·PID/EFE·VCG 원문자 외과적 이식이 정확히 동작한다", () => {
    // 1) 한글 음절 자모 분해 및 어미 제거 검증
    const spike = HangulJamoSpikeAnalyzer.decomposeSyllable("한");
    expect(spike).not.toBeNull();
    expect(spike?.hasBatchim).toBe(true);
    expect(HangulJamoSpikeAnalyzer.stripKoreanSuffix("대한민국에서는")).toBe("대한민국");
    expect(HangulJamoSpikeAnalyzer.computeLinguisticPlausibility("정상적인 한국어 문장입니다.")).toBeGreaterThan(
      HangulJamoSpikeAnalyzer.computeLinguisticPlausibility("대ㅏ한ㅡ민ㅣ국")
    );

    // 2) Causal Graveyard 함정 탐지 검증
    const graveyard = new CausalGraveyardStore();
    expect(graveyard.getTrapCount()).toBeGreaterThanOrEqual(6);
    const commaTrap = graveyard.inspectCandidate("매출액 합계 37,369,00원");
    expect(commaTrap.triggeredIds).toContain("TRAP_THOUSANDS_COMMA_CORRUPTION");
    expect(commaTrap.hasCriticalTrap).toBe(true);

    // 3) 항상성 PID + TemporalRingWal + 능동 추론 EFE 게이트 검증
    const pid = new HomeostaticPidController(2.2);
    const pidStep = pid.step(0.9);
    expect(pidStep.controlSignal).toBeGreaterThan(0);
    expect(pidStep.adaptiveMarginThreshold).toBeGreaterThan(2.2);

    const wal = new TemporalRingWal(32);
    const lsn1 = wal.append("RULE_ASSERT", "blk:0", "init", 0.5);
    const lsn2 = wal.append("CONSENSUS_GRAFT", "blk:1", "㉠", 1.1);
    expect(wal.snapshotAtLsn(lsn1).length).toBe(1);
    expect(wal.snapshotAtLsn(lsn2).length).toBe(2);

    const gate = new ActiveInferenceEpistemicGate(graveyard);
    const blankGate = gate.evaluatePageRouting({
      activeTiles: 0,
      meanMargin: 0,
      minMargin: 0,
      blockTexts: [],
      tableCount: 0,
    });
    expect(blankGate.usePureSnnFastPath).toBe(true);

    // 4) VCG 듀얼 뇌 진실성 경매: PP-OCRv5 사전에 없는 ㉠~㉤ / ⓐ~ⓔ 원문자 외과적 이식 및 수치 구제
    const arbiter = new VcgTruthfulConsensusArbiter(graveyard, wal);
    const csatGraft = arbiter.arbitrateLine(
      "line:csat_1",
      { text: "윗글의 ㉠~㉤에 대한 설명으로 가장 적절한 것은?", confidenceMargin: 2.9 },
      { text: "윗글의 ①~⑤에 대한 설명으로 가장 적절한 것은?", confidence: 0.89 }
    );
    expect(csatGraft.winner).toBe("vcg_symbol_graft");
    expect(csatGraft.text).toBe("윗글의 ㉠~㉤에 대한 설명으로 가장 적절한 것은?");
    expect(csatGraft.graftedSymbols).toEqual(["㉠", "㉤"]);

    const numRescue = arbiter.arbitrateLine(
      "line:acct_1",
      { text: "당기순이익 37,369,000원", confidenceMargin: 2.8 },
      { text: "당기순이익 37,369,00원", confidence: 0.84 }
    );
    expect(numRescue.winner).toBe("left_snn");
    expect(numRescue.text).toBe("당기순이익 37,369,000원");
  });

  it("6. [Stage 4 BioPhys 하이브리드 모드] 백지 Retina 0ms 프루닝 및 전각 구두점 가드를 검증한다", async () => {
    const hybridEngine = new SynapseSnnOcrEngine({ hybridMode: "biophys_hybrid" });
    const blankPng = encodeGrayscalePng(createWhiteGrayImage(160, 64), 160, 64);
    const res = await hybridEngine.recognizePage(blankPng);
    expect(res.ok).toBe(true);
    expect(res.retina.tileSparsity).toBe(1);
    expect(res.fullText).toBe("");

    const guarded = applyForeignScriptGuard("항목1、항목2。 히브리א 제거\n다음 줄 유지", true, true);
    expect(guarded.cleanedText).toBe("항목1,항목2. 히브리 제거\n다음 줄 유지");
    expect(guarded.foreignRemovedCount).toBe(1);
  });

  it("7. [Stage 4.5 BioPhys Q12 시퀀스 리랭커 & 2단 위상 정렬기] 1획 혼동 음절 복원 및 다단 문항 역전을 교정한다", () => {
    const rescorer = new BioPhysSequenceRescorer();
    expect(rescorer.isReady()).toBe(true);

    // "하게만" -> "하지만" (광학 대안에 "지"가 존재하고 양방향 STDP 전류가 압도할 때만 교정)
    const rescored = rescorer.rescoreLineChars("하게만", [
      { text: "하", confidence: 0.96 },
      { text: "게", confidence: 0.56, alternatives: [{ text: "지", confidence: 0.38 }] },
      { text: "만", confidence: 0.95 },
    ]);
    expect(rescored.text).toBe("하지만");
    expect(rescored.correctedCount).toBe(1);

    // 고확신 정상 고유명사("김유신")는 절대 변조하지 않음
    const untouched = rescorer.rescoreLineChars("김유신", [
      { text: "김", confidence: 0.98 },
      { text: "유", confidence: 0.95, alternatives: [{ text: "우", confidence: 0.04 }] },
      { text: "신", confidence: 0.97 },
    ]);
    expect(untouched.text).toBe("김유신");
    expect(untouched.correctedCount).toBe(0);

    // 2단 시험지: 상단 헤더 + 인터리빙된 (우측 30번, 좌측 29번, 좌측 상단 배지 '단답형') + 하단 중앙 쪽번호
    const interleaved = [
      { type: "heading", text: "수학 영역", bbox: { page: 1, x: 80, y: 1050, width: 680, height: 30 } },
      { type: "paragraph", text: "30. 우측 문항1", bbox: { page: 1, x: 440, y: 980, width: 300, height: 20 } },
      { type: "paragraph", text: "29. 좌측 문항1", bbox: { page: 1, x: 90, y: 970, width: 300, height: 20 } },
      { type: "paragraph", text: "단답형", bbox: { page: 1, x: 100, y: 1010, width: 50, height: 15 } },
      { type: "paragraph", text: "우측 조건1", bbox: { page: 1, x: 450, y: 940, width: 280, height: 20 } },
      { type: "paragraph", text: "좌측 조건1", bbox: { page: 1, x: 100, y: 930, width: 280, height: 20 } },
      { type: "paragraph", text: "우측 조건2", bbox: { page: 1, x: 450, y: 900, width: 280, height: 20 } },
      { type: "paragraph", text: "좌측 조건2", bbox: { page: 1, x: 100, y: 890, width: 280, height: 20 } },
      { type: "paragraph", text: "12 20", bbox: { page: 1, x: 395, y: 90, width: 50, height: 20 } },
    ];
    const solved = solveTwoColumnInterleaving(interleaved, 842, 1191);
    expect(solved.reordered).toBe(true);
    expect(solved.blocks.map((b) => b.text)).toEqual([
      "수학 영역",
      "단답형",
      "29. 좌측 문항1",
      "좌측 조건1",
      "좌측 조건2",
      "30. 우측 문항1",
      "우측 조건1",
      "우측 조건2",
      "12 20",
    ]);
  });

  it("8. [Rust O(1) 네이티브 2단 물리 분할 & 단독 자모/선지 복원기] 시험지 2단 구분선 검출 및 ㄱ,ㄴ,ㄷ 선지 복원을 검증한다", () => {
    const w = 800;
    const h = 1120;
    const img = createWhiteGrayImage(w, h);
    // 상단 헤더 + 가로선
    fillBlackRect(img, w, 100, 40, 600, 24);
    drawBlackHLine(img, w, 85, 60, 740);
    // 중앙 수직 2단 구분선 (x=400, y=100..990)
    drawBlackVLine(img, w, 400, 100, 990);
    for (let r = 0; r < 14; r++) {
      fillBlackRect(img, w, 70, 120 + r * 55, 280, 14);
      fillBlackRect(img, w, 450, 125 + r * 55, 280, 14);
    }
    // 하단 중앙 쪽번호
    fillBlackRect(img, w, 385, 1040, 30, 18);

    const bridge = new SnnOcrNativeBridge();
    const plan = bridge.detectTwoColumn({ width: w, height: h, pixels: img });
    expect(plan.isTwoColumn).toBe(true);
    expect(plan.splitMode).toBe("ruled_divider");
    expect(plan.hasTopHeader).toBe(true);
    expect(plan.hasBottomFooter).toBe(true);

    const rawExam = [
      "5 다음 설명으로 옮지 않은 것만을 (보기>에서 있는 대로 고른 것은?",
      "그. 첫째 항목",
      "니. 둘째 항목",
      "드. 셋째 항목",
      "ㄹ. 넷째 항목",
      "① 7,ㄷ  ② 7,ㄹ  ③ L,다  ④ ㄱ,ㄴ,ㄹ  ⑤ c,ㄹ",
      "① \\frc}$",
    ].join("\n");
    const restored = restoreKoreanExamAndJamoArtifacts(rawExam);
    expect(restored.text).toContain("옳지 않은 것만을 <보기>에서");
    expect(restored.text).toContain("ㄱ. 첫째 항목");
    expect(restored.text).toContain("ㄴ. 둘째 항목");
    expect(restored.text).toContain("ㄷ. 셋째 항목");
    expect(restored.text).toContain("① ㄱ, ㄷ");
    expect(restored.text).toContain("③ ㄴ, ㄷ");
    expect(restored.text).toContain("⑤ ㄷ, ㄹ");
    expect(restored.text).not.toContain("\\frc");
  });

  it("9. [ROCm-Free 순수 CPU: 곡면 평탄화(dewarp_grid) + 2D 수식·원문자 SNN(.snnmath) + 근호 복원] GPU 없이 동작한다", () => {
    const bridge = new SnnOcrNativeBridge();

    // 1) 곡면 촬영 페이지 시뮬레이션 및 순수 CPU 메쉬 평탄화 검증
    const w = 640;
    const h = 640;
    const curved = createWhiteGrayImage(w, h);
    for (let lineIdx = 0; lineIdx < 10; lineIdx++) {
      const yFlat = 90 + lineIdx * 44;
      for (let x = 56; x < 584; x++) {
        if (Math.floor(x / 9) % 4 !== 0) {
          const u = (x - 320) / 268.8;
          const yCurved = Math.round(yFlat + 12 * (u * u - 0.33));
          for (let dy = 0; dy < 7; dy++) {
            const yy = Math.min(h - 1, Math.max(0, yCurved + dy));
            curved[yy * w + x] = 20;
          }
        }
      }
    }
    const dewarpOut = bridge.dewarpImage({ width: w, height: h, pixels: curved });
    expect(dewarpOut.ok).toBe(true);
    expect(dewarpOut.applied).toBe(true);
    expect(dewarpOut.r2Fit).toBeGreaterThan(0.85);
    expect(dewarpOut.estimatedSagPx).toBeGreaterThan(7.0);

    // 2) 순수 CPU 2D 수식·원문자 V1-LIF 특징 추출 및 `.snnmath` 분류기 검증
    const circledPatch = createWhiteGrayImage(44, 44);
    for (let y = 0; y < 44; y++) {
      for (let x = 0; x < 44; x++) {
        const r = Math.hypot(x - 21.5, y - 21.5);
        if (r >= 15.0 && r <= 18.0) circledPatch[y * 44 + x] = 20;
      }
    }
    const featMeta = bridge.extractMathFeatures({ width: 44, height: 44, pixels: circledPatch });
    expect(featMeta.ok).toBe(true);
    expect(featMeta.featDim).toBe(400);
    expect(featMeta.ringScore).toBeGreaterThan(0.6);

    const mathWeights = SNN_OCR_CONFIG.MATH_WEIGHTS_CANDIDATES.find((p) => existsSync(p));
    expect(mathWeights).toBeDefined();
    if (mathWeights) {
      const symPred = bridge.classifyMathSymbol(mathWeights, {
        width: 44,
        height: 44,
        pixels: circledPatch,
      });
      expect(symPred.ok).toBe(true);
      expect(symPred.ringScore).toBeGreaterThan(0.6);
    }

    // 3) 근호(√) 지붕선 오인식(√③ -> √3, 2√⑥ -> 2√6) 및 $y{2}$, \srac} 정화 검증
    const mathRaw = "쌍곡선 x2 - 2$y{2}$ = -1 위의 점(a, √②a)에서 ① √③ ② 2√⑥ ③ $5\\}$ \n# \\srac}";
    const mathFixed = restoreKoreanExamAndJamoArtifacts(mathRaw);
    expect(mathFixed.text).toContain("2y2 = -1");
    expect(mathFixed.text).toContain("√2a");
    expect(mathFixed.text).toContain("① √3");
    expect(mathFixed.text).toContain("② 2√6");
    expect(mathFixed.text).toContain("③ 5");
    expect(mathFixed.text).not.toContain("\\srac");

    // 4) 영문 대문자 식별자("④ C는 D보다") 및 불릿("연안류")에 대한 가짜 원문자 오이식 차단 검증
    const arbiter = new VcgTruthfulConsensusArbiter();
    const blockedLatin = arbiter.graftOutOfDictSymbols(
      "④ ㉡는 D보다 서리가 길다.",
      2.6,
      "④ C는 D보다 서리가 길다."
    );
    expect(blockedLatin.text).toBe("④ C는 D보다 서리가 길다.");
    expect(blockedLatin.grafted.length).toBe(0);

    const blockedBullet = arbiter.graftOutOfDictSymbols("㉣ 연안류", 2.6, "연안류");
    expect(blockedBullet.text).toBe("연안류");
    expect(blockedBullet.grafted.length).toBe(0);
  });

  it("10. [ROCm-Free WebGPU WGSL 스파이킹 가속기] 실제 GPU 어댑터에서 Retina LIF 및 .snnmath 배치 커널 1:1 패리티를 검증한다", async () => {
    const bridge = new SnnOcrNativeBridge();
    const mathWeights = SNN_OCR_CONFIG.MATH_WEIGHTS_CANDIDATES.find((p) => existsSync(p));
    expect(mathWeights).toBeDefined();
    if (!mathWeights) return;

    const rw = 256;
    const rh = 256;
    const retImg = createWhiteGrayImage(rw, rh);
    fillBlackRect(retImg, rw, 32, 32, 180, 14);
    drawBlackHLine(retImg, rw, 80, 20, 236);
    drawBlackVLine(retImg, rw, 128, 84, 220);

    const batchSize = 64;
    const batchFeatures = new Float32Array(batchSize * 400);
    for (let i = 0; i < batchSize; i++) {
      const p = createWhiteGrayImage(40, 40);
      if (i % 2 === 0) {
        for (let y = 0; y < 40; y++) {
          for (let x = 0; x < 40; x++) {
            const r = Math.hypot(x - 19.5, y - 19.5);
            if (r >= 13.5 && r <= 16.5) p[y * 40 + x] = 20;
          }
        }
      } else {
        fillBlackRect(p, 40, 12, 8, 18, 4);
        fillBlackRect(p, 40, 18, 8, 4, 24);
      }
      const ext = bridge.extractMathFeatures({ width: 40, height: 40, pixels: p });
      batchFeatures.set(ext.features, i * 400);
    }

    const report = await runChromiumWebGpuSnnParityTest({
      mathWeightsPath: mathWeights,
      retinaImage: { width: rw, height: rh, pixels: retImg },
      batchFeatures,
      batchSize,
    });

    expect(report.ok).toBe(true);
    expect(report.webgpuAvailable).toBe(true);
    expect(report.rocmRequired).toBe(false);
    expect(report.retinaKernel.cpuGpuExactMatchRate).toBeGreaterThanOrEqual(0.9999);
    expect(report.mathLifBatchKernel.cpuGpuLabelMatchRate).toBe(1);
    expect(report.mathLifBatchKernel.meanCosineSimilarity).toBeGreaterThan(0.9999);
    expect(report.mathLifBatchKernel.maxLogitAbsDiff).toBeLessThan(1e-3);
  });

  it("11. [복합 문서 구조 복원기] 다단 계층 표 <th> 승격·유령 행열 제거·단일 페이지 러닝헤더/쪽번호 분리를 검증한다", () => {
    const rawMd = [
      "2019년 국가 해양생태계 종합조사 조사연보",
      "",
      "<table>",
      " <tr><th colspan=\"4\">[표 1-5] 설문조사 요약</th></tr>",
      " <tr><th rowspan=\"10\"></th><td rowspan=\"2\">구분</td><td colspan=\"2\">주민 설문</td></tr>",
      " <tr><td>사례 수</td><td>비율(%)</td></tr>",
      " <tr><td>남성</td><td>260</td><td>50.3</td></tr>",
      " <tr><td>여성</td><td>257</td><td>49.7</td></tr>",
      " <tr><td colspan=\"4\"></td></tr>",
      " <tr><td colspan=\"4\">105 / 113</td></tr>",
      "</table>",
      "",
      "한국식물분류학회지 26(2):141\\~154.",
      "",
      "- 13 -",
    ].join("\n");

    const blocks = [
      {
        type: "paragraph",
        text: "2019년 국가 해양생태계 종합조사 조사연보",
        bbox: { page: 1, x: 60, y: 785, width: 320, height: 11 },
      },
      {
        type: "table",
        text: "",
        bbox: { page: 1, x: 50, y: 120, width: 490, height: 600 },
      },
      {
        type: "paragraph",
        text: "- 13 -",
        bbox: { page: 1, x: 275, y: 34, width: 45, height: 12 },
      },
    ];

    const chromeRemoved = removeSinglePageGeometricChrome(rawMd, blocks);
    const refined = normalizeMarkdownTablesAndEscapes(chromeRemoved, true);

    expect(refined).not.toContain("2019년 국가 해양생태계 종합조사 조사연보");
    expect(refined).not.toContain("- 13 -");
    expect(refined).not.toContain("105 / 113");
    expect(refined).toContain("[표 1-5] 설문조사 요약\n\n<table>");
    expect(refined).toContain("<th>사례 수</th>");
    expect(refined).toContain("<th>비율(%)</th>");
    expect(refined).toContain("<th>남성</th>");
    expect(refined).toContain("26(2):141~154.");
  });
});
