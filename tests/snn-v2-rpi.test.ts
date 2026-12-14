import { describe, expect, it } from "bun:test";
import { existsSync, readFileSync } from "node:fs";
import { join } from "node:path";
import {
  applyMarkdownWeightPack,
  loadMarkdownWeightPack,
  SNN_OCR_CONFIG,
  SnnOcrNativeBridge,
  SynapseSnnV2Engine,
} from "../src/snnOcr";

describe("Synapse SNN v2 & Raspberry Pi 3B+ 최적화 검증", () => {
  it("복구된 korean_default.weights.md 가중치 팩이 문맥 가드(<보기>)를 정확히 보존한다", () => {
    const packPath = join(
      import.meta.dir,
      "..",
      "native-ocr",
      "weights",
      "packs",
      "korean_default.weights.md"
    );
    const pack = loadMarkdownWeightPack(packPath);
    expect(pack.name).toBe("korean-default-pack");
    expect(pack.version).toBe("1.1.0");
    expect(pack.layoutProfile.remove_header_footer).toBe(true);

    // 1) 일반 문장에서는 줄 시작 '기. '가 'ㄱ. '로 오치환되면 안 됨
    const normalProse = "다음은 프로젝트 일정 안내입니다.\n기. 본 계획은 12월 시행 예정입니다.";
    const resNormal = applyMarkdownWeightPack(normalProse, pack);
    expect(resNormal.text).toContain("기. 본 계획은");

    // 2) <보기> 시험지 문맥에서는 '기. / 니. / 디.'가 'ㄱ. / ㄴ. / ㄷ.'로 정확히 복원되어야 함
    const examText = "〈보기〉\n기. 첫째 진술\n니. 둘째 진술\n디. 셋째 진술";
    const resExam = applyMarkdownWeightPack(examText, pack);
    expect(resExam.text).toContain("<보기>");
    expect(resExam.text).toContain("ㄱ. 첫째 진술");
    expect(resExam.text).toContain("ㄴ. 둘째 진술");
    expect(resExam.text).toContain("ㄷ. 셋째 진술");
  });

  it("Rust 네이티브 v2 모델 진단(중복제거 RAM 반감 + 8-State MX 패킹) 및 2D 라인 검출기가 동작한다", () => {
    const weightsPath = SNN_OCR_CONFIG.WEIGHTS_CANDIDATES.find((p) => existsSync(p));
    expect(weightsPath).toBeDefined();

    const bridge = new SnnOcrNativeBridge();
    const info = bridge.inspectModelV2(weightsPath!);
    expect(info.ok).toBe(true);
    expect(info.zeroFlopsAlifReady).toBe(true);
    // 기존 40.4MB 중복 적재 대신 단일 레이아웃(~20.2MB 이하)이어야 함
    expect(info.memoryBytes).toBeLessThan(22 * 1024 * 1024);
    expect(info.compressionRatio8State).toBeGreaterThan(6.5);

    // 순수 Rust 2D V1-LIF 라인 검출기 검증 (det.onnx 미사용)
    const w = 240;
    const h = 120;
    const pixels = new Uint8Array(w * h).fill(255);
    for (const ry of [28, 72]) {
      for (let y = ry; y < ry + 16; y++) {
        for (let x = 32; x < 200; x++) {
          if ((x + y) % 2 === 0) pixels[y * w + x] = 15;
        }
      }
    }
    const det = bridge.detectLines2d({ width: w, height: h, pixels });
    expect(det.ok).toBe(true);
    expect(det.count).toBeGreaterThanOrEqual(2);
  });

  it("Zero-ONNX SynapseSnnV2Engine(RPi 3B+ 프로파일)이 실제 한국어 이미지를 ONNX 없이 인식한다", async () => {
    const samplePng = join(
      import.meta.dir,
      "..",
      "benchmarks",
      "koocr_suite",
      "cat2_financial_tables_p01.png"
    );
    expect(existsSync(samplePng)).toBe(true);

    const engine = new SynapseSnnV2Engine({
      earlyExit: true,
      maxThreads: 2,
      maxLongEdgePx: 1680,
      removeHeaderFooter: true,
    });
    const res = await engine.recognize(new Uint8Array(readFileSync(samplePng)));
    expect(res.ok).toBe(true);
    expect(res.onnxLoaded).toBe(false);
    expect(res.pipelinePath).toBe("pure_snn_v2_image");
    expect(res.fullText.length).toBeGreaterThan(20);
  });
});
