import { describe, expect, it } from "bun:test";
import { existsSync, readFileSync } from "node:fs";
import { join } from "node:path";
import {
  SNN_OCR_CONFIG,
  SnnAcceleratorManager,
  SnnOcrNativeBridge,
  SynapseSnnV2Engine,
  decodePngToGrayscale,
} from "../src/snnOcr";

describe("Zero-ONNX 분리형 하드웨어 가속기(CUDA / ROCm / SIMD) 검증", () => {
  it("가속기 프로브가 auto / cuda / rocm / wgpu / cpu 모든 선호 옵션에서 예외 없이 Zero-ONNX로 응답한다", () => {
    const accel = new SnnAcceleratorManager();
    const autoProbe = accel.probe("auto");
    expect(autoProbe.ok).toBe(true);
    expect(autoProbe.onnxLoaded).toBe(false);
    expect(autoProbe.acceleratorLibLoaded).toBe(true);
    expect(autoProbe.simdIsa.length).toBeGreaterThan(0);

    for (const pref of ["cuda", "rocm", "wgpu", "cpu"] as const) {
      const p = accel.probe(pref);
      expect(p.ok).toBe(true);
      expect(p.onnxLoaded).toBe(false);
      expect(p.deviceName.length).toBeGreaterThan(0);
    }

    const cpuProbe = accel.probe("cpu");
    expect(cpuProbe.selectedBackend).toBe("cpu_simd");
  });

  it("가속기 라이브러리가 없는 단독 배포 환경에서도 기본 SNN 코어로 무결점 자동 폴백한다", () => {
    const weightsPath = SNN_OCR_CONFIG.WEIGHTS_CANDIDATES.find((p) => existsSync(p));
    expect(weightsPath).toBeDefined();

    const fallbackAccel = new SnnAcceleratorManager({
      accelLibraryPath: join(import.meta.dir, "nonexistent_synapse_accel.dll"),
    });
    expect(fallbackAccel.isNativeAcceleratorLoaded()).toBe(false);

    const probe = fallbackAccel.probe("auto");
    expect(probe.ok).toBe(true);
    expect(probe.onnxLoaded).toBe(false);
    expect(probe.selectedBackend).toBe("cpu_simd");

    const samplePng = new Uint8Array(
      readFileSync(join(import.meta.dir, "fixtures", "ko_sample_line.png"))
    );
    const gray = decodePngToGrayscale(samplePng);
    const batchOut = fallbackAccel.recognizeLinesBatch(weightsPath!, [gray, gray]);
    expect(batchOut.ok).toBe(true);
    expect(batchOut.onnxLoaded).toBe(false);
    expect(batchOut.count).toBe(2);
    expect(batchOut.results[0].text).toBe(batchOut.results[1].text);
  });

  it("메가배치(GPU Auto & CPU SIMD) 추론 결과가 단건 순차 추론과 1:1 일치하며 GPU 커널이 정상 디스패치된다", () => {
    const weightsPath = SNN_OCR_CONFIG.WEIGHTS_CANDIDATES.find((p) => existsSync(p));
    expect(weightsPath).toBeDefined();

    const samplePng = new Uint8Array(
      readFileSync(join(import.meta.dir, "fixtures", "ko_sample_line.png"))
    );
    const gray = decodePngToGrayscale(samplePng);

    const bridge = new SnnOcrNativeBridge();
    const single = bridge.recognizeLine(weightsPath!, gray);

    // 16개 라인으로 메가배치 구성 (>= 128 시퀀스 스텝 충족 시 GPU CTC 커널 디스패치)
    const crops = Array.from({ length: 16 }, () => gray);
    const accel = new SnnAcceleratorManager({ fallbackBridge: bridge });
    const probe = accel.probe("auto");

    const gpuBatch = accel.recognizeLinesBatch(weightsPath!, crops, {
      preferredBackend: "auto",
      earlyExit: false,
    });
    expect(gpuBatch.ok).toBe(true);
    expect(gpuBatch.onnxLoaded).toBe(false);
    expect(gpuBatch.count).toBe(16);
    if (probe.rocmRtcReady || probe.cudaRtcReady) {
      expect(gpuBatch.gpuDispatched).toBe(true);
    }
    for (const item of gpuBatch.results) {
      expect(item.text).toBe(single.text);
    }

    const cpuBatch = accel.recognizeLinesBatch(weightsPath!, crops, {
      preferredBackend: "cpu",
      earlyExit: false,
    });
    expect(cpuBatch.backend).toBe("cpu_simd");
    for (const item of cpuBatch.results) {
      expect(item.text).toBe(single.text);
    }
  });

  it("SynapseSnnV2Engine이 분리형 가속기를 통해 Zero-ONNX 페이지 추론을 수행한다", async () => {
    const samplePagePath = join(
      import.meta.dir,
      "..",
      "benchmarks",
      "koocr_suite",
      "cat2_financial_tables_p01.png"
    );
    if (!existsSync(samplePagePath)) return;

    const engine = new SynapseSnnV2Engine({
      koreanDocumentMode: true,
      earlyExit: true,
      accelBackend: "auto",
    });
    const probe = engine.probeAccelerator();
    expect(probe.onnxLoaded).toBe(false);

    const pngBytes = new Uint8Array(readFileSync(samplePagePath));
    const res = await engine.recognize(pngBytes);
    expect(res.ok).toBe(true);
    expect(res.onnxLoaded).toBe(false);
    expect(res.accelerator).toBeDefined();
    expect(res.accelerator!.batchedLineCount).toBeGreaterThan(0);
    expect(res.tablesHtml.length).toBeGreaterThan(0);
  });
});
