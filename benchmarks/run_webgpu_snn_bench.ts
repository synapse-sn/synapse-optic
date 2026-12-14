/**
 * ROCm-Free 실제 WebGPU (WGSL Compute Shader) 스파이킹 신경망 벤치마크 & 패리티 검증기
 *
 * - ROCm / CUDA 비활성화 상태(`CUDA_VISIBLE_DEVICES=""`, `HIP_VISIBLE_DEVICES=""`)에서
 *   표준 그래픽 백엔드(D3D12 / Vulkan / Metal) WebGPU 어댑터를 직접 호출하여:
 *   1) 1024x1024 (104.8만 픽셀) Retina T=4 LIF 스파이크 인코딩 WGSL 커널
 *   2) 512-배치 `.snnmath`(400->192 T=4 LIF + 36클래스 Readout) WGSL 커널
 *   을 실행하고 Rust/CPU SNN 엔진과의 1:1 수치 정합성 및 처리 속도를 실측합니다.
 */
import { writeFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import {
  MATH_V1_FEAT_DIM,
  SNN_OCR_CONFIG,
  SnnOcrNativeBridge,
  runChromiumWebGpuSnnParityTest,
} from "../src/snnOcr";

const BENCH_DIR = dirname(fileURLToPath(import.meta.url));
const REPORT_PATH = join(BENCH_DIR, "webgpu_snn_test_report.json");

function buildSyntheticExamRetinaPage(width: number, height: number): Uint8Array {
  const pixels = new Uint8Array(width * height).fill(252);
  // 상단 헤더와 가로 구분선
  for (let y = 36; y < 62; y++) {
    for (let x = 120; x < width - 120; x++) {
      if ((x + y) % 5 !== 0) pixels[y * width + x] = 28;
    }
  }
  for (let x = 48; x < width - 48; x++) {
    pixels[82 * width + x] = 18;
    pixels[83 * width + x] = 18;
  }
  // 중앙 수직 2단 구분선
  const midX = width >> 1;
  for (let y = 96; y < height - 80; y++) {
    pixels[y * width + midX] = 20;
    pixels[y * width + midX + 1] = 20;
  }
  // 좌·우 단 본문 텍스트 블록 패턴
  for (let row = 0; row < 22; row++) {
    const y0 = 112 + row * 38;
    for (let dy = 0; dy < 14; dy++) {
      for (let x = 64; x < midX - 36; x++) {
        if (((x * 7 + row * 13 + dy * 3) % 11) < 6) {
          pixels[(y0 + dy) * width + x] = 24 + ((x + dy) % 35);
        }
      }
      for (let x = midX + 36; x < width - 64; x++) {
        if (((x * 5 + row * 17 + dy * 7) % 13) < 7) {
          pixels[(y0 + dy) * width + x] = 22 + ((x + row) % 40);
        }
      }
    }
  }
  return pixels;
}

function buildSyntheticGlyphPatch(seed: number): { width: number; height: number; pixels: Uint8Array } {
  const w = 44;
  const h = 44;
  const pixels = new Uint8Array(w * h).fill(252);
  const mode = seed % 4;
  if (mode === 0) {
    // 원문자 고리 + 내부 획
    const rOuter = 15 + (seed % 3);
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const d = Math.hypot(x - 21.5, y - 21.5);
        if (Math.abs(d - rOuter) <= 1.5 || (Math.abs(x - 21.5) <= 4 && Math.abs(y - 21.5) <= 1.5)) {
          pixels[y * w + x] = 22;
        }
      }
    }
  } else if (mode === 1) {
    // 근호(√) 지붕선 + 좌측 갈고리 + 내부 수직획
    for (let x = 15; x < 39; x++) {
      pixels[6 * w + x] = 18;
      pixels[7 * w + x] = 18;
    }
    for (let i = 0; i < 24; i++) {
      const y = 7 + i;
      const x = Math.max(4, 15 - Math.floor(i / 3));
      pixels[y * w + x] = 18;
      pixels[y * w + x + 1] = 18;
    }
    for (let y = 12; y < 32; y++) {
      pixels[y * w + 26 + (seed % 4)] = 25;
    }
  } else if (mode === 2) {
    // 2차원 분수 가로줄 + 상하 분자/분모
    for (let x = 8; x < 36; x++) pixels[21 * w + x] = 20;
    for (let y = 7; y < 17; y++) pixels[y * w + 21] = 24;
    for (let y = 25; y < 36; y++) {
      pixels[y * w + 18] = 24;
      pixels[y * w + 25] = 24;
    }
  } else {
    // 한글 자모 ㄱ/ㄴ/ㄷ 형 직각 코너
    for (let x = 10; x < 34; x++) {
      pixels[10 * w + x] = 20;
      if (seed % 2 === 0) pixels[32 * w + x] = 20;
    }
    for (let y = 10; y < 33; y++) {
      pixels[y * w + (seed % 2 === 0 ? 11 : 32)] = 20;
    }
  }
  return { width: w, height: h, pixels };
}

async function main(): Promise<void> {
  process.env.CUDA_VISIBLE_DEVICES = "";
  process.env.HIP_VISIBLE_DEVICES = "";

  const bridge = new SnnOcrNativeBridge();
  const mathWeightsPath = SNN_OCR_CONFIG.MATH_WEIGHTS_CANDIDATES[0]
    ? resolve(SNN_OCR_CONFIG.MATH_WEIGHTS_CANDIDATES[0])
    : "";

  const retinaWidth = 1024;
  const retinaHeight = 1024;
  const retinaPixels = buildSyntheticExamRetinaPage(retinaWidth, retinaHeight);

  const batchSize = 512;
  const batchFeatures = new Float32Array(batchSize * MATH_V1_FEAT_DIM);

  const tCpu0 = performance.now();
  const rustLabels: string[] = [];
  for (let b = 0; b < batchSize; b++) {
    const patch = buildSyntheticGlyphPatch(b);
    const ext = bridge.extractMathFeatures(patch);
    batchFeatures.set(ext.features, b * MATH_V1_FEAT_DIM);
    const rustPred = bridge.classifyMathSymbol(mathWeightsPath, patch);
    rustLabels.push(rustPred.label);
  }
  const rustCpuTotalMs = performance.now() - tCpu0;

  const webgpuReport = await runChromiumWebGpuSnnParityTest({
    mathWeightsPath,
    retinaImage: { width: retinaWidth, height: retinaHeight, pixels: retinaPixels },
    batchFeatures,
    batchSize,
  });

  if (!webgpuReport.ok) {
    throw new Error(webgpuReport.errorMessage ?? "WebGPU 테스트 실패");
  }

  const fullReport = {
    ...webgpuReport,
    rustCpuComparison: {
      rustCpuTotalBatchMs: Number(rustCpuTotalMs.toFixed(3)),
      webgpuReadoutDispatchMs: webgpuReport.mathLifBatchKernel.gpuDispatchMs,
      speedupVsSequentialCpuReadout: Number(
        (rustCpuTotalMs / Math.max(0.05, webgpuReport.mathLifBatchKernel.gpuDispatchMs)).toFixed(2)
      ),
    },
  };

  writeFileSync(REPORT_PATH, JSON.stringify(fullReport, null, 2), "utf-8");
  process.stdout.write(`${JSON.stringify(fullReport, null, 2)}\n`);
}

main().catch((err) => {
  process.stderr.write(
    `[run_webgpu_snn_test] 실패: ${err instanceof Error ? err.message : String(err)}\n`
  );
  process.exit(1);
});
