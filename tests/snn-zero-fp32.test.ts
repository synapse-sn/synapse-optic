import { describe, expect, it } from "bun:test";
import { existsSync, readFileSync } from "node:fs";
import { join } from "node:path";
import {
  decodePngToGrayscale,
  SnnAcceleratorManager,
  SnnOcrNativeBridge,
  SynapseSnnV2Engine,
} from "../src/snnOcr";

const WEIGHTS_DIR = join(import.meta.dir, "..", "native-ocr", "weights");
const V3_INT8 = join(WEIGHTS_DIR, "synapse_ko_snn_v3_int8.snnbin");
const V4_MOE_INT8 = join(WEIGHTS_DIR, "synapse_ko_snn_v4_moe_int8.snnbin");
const V6_MOE_INT8 = join(WEIGHTS_DIR, "synapse_ko_snn_v6_moe_int8.snnbin");
const MAX_V6_WEIGHT_BYTES = 100 * 1024 * 1024;
const SAMPLE_LINE_PNG = join(import.meta.dir, "fixtures", "ko_sample_line.png");
const SAMPLE_TABLE_PNG = join(
  import.meta.dir,
  "..",
  "benchmarks",
  "koocr_suite",
  "cat2_financial_tables_p01.png"
);

describe("100% 무부동소수점(Zero-FP32, SNI8) 순수 정수 SNN-OCR & SNN-MoE 검증", () => {
  it("SNI8 v3(단일) 및 v4(4-Expert MoE) 가중치가 FP32 메모리 0바이트로 로드되고 RPi 3B+ 22MB 상한 이내에 상주한다", () => {
    expect(existsSync(V3_INT8)).toBe(true);
    expect(existsSync(V4_MOE_INT8)).toBe(true);

    const bridge = new SnnOcrNativeBridge();

    const infoV3 = bridge.inspectModelV2(V3_INT8);
    expect(infoV3.ok).toBe(true);
    expect(infoV3.zeroFp32).toBe(true);
    expect(infoV3.fp32WeightBytes).toBe(0);
    expect(infoV3.quantFormat).toBe("SNI8");
    expect(infoV3.expertCount).toBe(1);
    expect(infoV3.memoryBytes).toBeLessThan(6 * 1024 * 1024);

    const infoV4 = bridge.inspectModelV2(V4_MOE_INT8);
    expect(infoV4.ok).toBe(true);
    expect(infoV4.zeroFp32).toBe(true);
    expect(infoV4.fp32WeightBytes).toBe(0);
    expect(infoV4.quantFormat).toBe("SNI8");
    expect(infoV4.expertCount).toBe(4);
    // 76.8MB FP32 4-전문가 MoE 전체가 RPi 3B+ 예산(< 22MB) 안에 들어오는지 검증
    expect(infoV4.memoryBytes).toBeLessThan(21 * 1024 * 1024);

    if (existsSync(V6_MOE_INT8)) {
      const infoV6 = bridge.inspectModelV2(V6_MOE_INT8);
      expect(infoV6.ok).toBe(true);
      expect(infoV6.zeroFp32).toBe(true);
      expect(infoV6.fp32WeightBytes).toBe(0);
      expect(infoV6.quantFormat).toBe("SNI8");
      expect(infoV6.memoryBytes).toBeLessThanOrEqual(MAX_V6_WEIGHT_BYTES);

      const gray = decodePngToGrayscale(new Uint8Array(readFileSync(SAMPLE_LINE_PNG)));
      const zfpV6 = bridge.recognizeLineZeroFp32(V6_MOE_INT8, gray, false);
      expect(zfpV6.ok).toBe(true);
      expect(zfpV6.zeroFp32).toBe(true);
      expect(zfpV6.text).toContain("대한민국");
      expect(zfpV6.text).toContain("통계청");
    }
  });

  it("순수 정수 C ABI(snn_ocr_recognize_line_zero_fp32)와 메가배치 가속기가 일관된 한국어를 정확히 복원한다", () => {
    const bridge = new SnnOcrNativeBridge();
    const gray = decodePngToGrayscale(new Uint8Array(readFileSync(SAMPLE_LINE_PNG)));

    const zfpLine = bridge.recognizeLineZeroFp32(V4_MOE_INT8, gray, false);
    const compatLine = bridge.recognizeLine(V4_MOE_INT8, gray);

    expect(zfpLine.ok).toBe(true);
    expect(zfpLine.zeroFp32).toBe(true);
    expect(zfpLine.text).toContain("대한민국");
    expect(zfpLine.text).toContain("통계청");
    expect(zfpLine.text).toContain("보고서");
    expect(zfpLine.text).toBe(compatLine.text);
    expect(zfpLine.confidenceMarginQ12).toBeGreaterThan(4096);

    const accel = new SnnAcceleratorManager({ fallbackBridge: bridge });
    const batchOut = accel.recognizeLinesBatch(V4_MOE_INT8, [gray, gray, gray, gray], {
      preferredBackend: "auto",
      earlyExit: false,
    });
    expect(batchOut.ok).toBe(true);
    expect(batchOut.onnxLoaded).toBe(false);
    expect(batchOut.count).toBe(4);
    for (const ln of batchOut.results) {
      expect(ln.text).toBe(zfpLine.text);
    }
  });

  it("SynapseSnnV2Engine({ zeroFp32: true })가 ONNX 없이 전체 문서 표·텍스트 페이지를 순수 정수로 인식한다", async () => {
    const engine = new SynapseSnnV2Engine({
      zeroFp32: true,
      earlyExit: true,
      maxThreads: 4,
      removeHeaderFooter: true,
    });
    const res = await engine.recognize(new Uint8Array(readFileSync(SAMPLE_TABLE_PNG)));
    expect(res.ok).toBe(true);
    expect(res.onnxLoaded).toBe(false);
    expect(res.pipelinePath).toBe("pure_snn_v2_image");
    expect(res.fullText).toContain("<table");
    expect(res.fullText.length).toBeGreaterThan(40);
  });
});
