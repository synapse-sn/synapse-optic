/**
 * Zero-ONNX 분리형 하드웨어 가속기(CUDA / ROCm HIP / CPU SIMD) 메가배치 실측 벤치마크
 *
 * 비교 항목 (25페이지 한국어 복합 문서 스위트 `koocr_suite` 실제 라인/표 셀 대상):
 * 1) 기존 단건 순차 호출 (Line-by-Line Sequential FFI, T=4 기준선)
 * 2) Zero-ONNX CPU SIMD 메가배치 (`preferredBackend: "cpu"`, 단일 FFI 패킹 + 멀티코어 + Early-Exit)
 * 3) Zero-ONNX GPU 자동 인식 메가배치 (`preferredBackend: "auto"`, CUDA / ROCm HIP 커널 디스패치)
 * 4) 25페이지 엔드투엔드 문서 추론 속도 비교 (구형 순차 페이지 추론 vs Zero-ONNX 가속 `SynapseSnnV2Engine`)
 */
import { existsSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import {
  SNN_OCR_CONFIG,
  SnnAcceleratorManager,
  SnnOcrNativeBridge,
  SynapseSnnOcrEngine,
  SynapseSnnV2Engine,
  decodePngToGrayscale,
  loadMarkdownWeightPack,
  type RawGrayscaleImage,
} from "../src/snnOcr";

const SUITE_DIR = join(import.meta.dir, "koocr_suite");
const MANIFEST_PATH = join(SUITE_DIR, "manifest.json");
const REPORT_OUT_PATH = join(import.meta.dir, "mega_batch_accel_report.json");

interface ManifestPage {
  readonly id: string;
  readonly category: string;
  readonly imagePath: string;
}

interface Manifest {
  readonly suiteName: string;
  readonly totalPages: number;
  readonly pages: readonly ManifestPage[];
}

function cropFromPage(
  img: RawGrayscaleImage,
  x: number,
  y: number,
  width: number,
  height: number
): RawGrayscaleImage | null {
  const x0 = Math.max(0, Math.min(img.width, Math.floor(x)));
  const y0 = Math.max(0, Math.min(img.height, Math.floor(y)));
  const x1 = Math.max(x0, Math.min(img.width, Math.ceil(x + width)));
  const y1 = Math.max(y0, Math.min(img.height, Math.ceil(y + height)));
  const cw = x1 - x0;
  const ch = y1 - y0;
  if (cw < 6 || ch < 6) return null;

  const padX = 6;
  const padY = 4;
  const outW = cw + padX * 2;
  const outH = ch + padY * 2;
  const pixels = new Uint8Array(outW * outH);
  pixels.fill(255);
  for (let row = 0; row < ch; row++) {
    const srcOff = (y0 + row) * img.width + x0;
    const dstOff = (padY + row) * outW + padX;
    pixels.set(img.pixels.subarray(srcOff, srcOff + cw), dstOff);
  }
  return { width: outW, height: outH, pixels };
}

async function main(): Promise<void> {
  if (!existsSync(MANIFEST_PATH)) {
    throw new Error(`벤치마크 매니페스트를 찾을 수 없습니다: ${MANIFEST_PATH}`);
  }
  const weightsPath = SNN_OCR_CONFIG.WEIGHTS_CANDIDATES.find((p) => existsSync(p));
  if (!weightsPath) {
    throw new Error("SNN 가중치 파일(.snnbin)을 찾을 수 없습니다.");
  }

  const manifest = JSON.parse(readFileSync(MANIFEST_PATH, "utf-8")) as Manifest;
  const bridge = new SnnOcrNativeBridge();
  const accel = new SnnAcceleratorManager({ fallbackBridge: bridge });
  const probe = accel.probe("auto");

  // 25페이지 이미지 미리 로드 + 모든 본문 블록 & 표 셀 크롭 수집
  const pagePngs: Uint8Array[] = [];
  const allLineCrops: RawGrayscaleImage[] = [];

  for (const page of manifest.pages) {
    const pngBytes = new Uint8Array(readFileSync(page.imagePath));
    pagePngs.push(pngBytes);
    const gray = decodePngToGrayscale(pngBytes);
    const layout = bridge.analyzeLayout(gray);

    for (const tbl of layout.tables) {
      for (const cell of tbl.cells) {
        const crop = cropFromPage(
          gray,
          cell.bbox.x,
          cell.bbox.y,
          cell.bbox.width,
          cell.bbox.height
        );
        if (crop) allLineCrops.push(crop);
      }
    }
    for (const blk of layout.blocks) {
      if (blk.tableIndex === null) {
        const crop = cropFromPage(
          gray,
          blk.bbox.x,
          blk.bbox.y,
          blk.bbox.width,
          blk.bbox.height
        );
        if (crop) allLineCrops.push(crop);
      }
    }
  }

  // 워밍업 (모델 캐시 + GPU 커널 초기화)
  if (allLineCrops.length > 0) {
    bridge.recognizeLine(weightsPath, allLineCrops[0]);
    accel.recognizeLinesBatch(weightsPath, allLineCrops.slice(0, 16), {
      preferredBackend: "auto",
      earlyExit: true,
    });
  }

  // 1) 기존 방식: 라인 1줄씩 순차 FFI 호출 (Sequential Line-by-Line)
  const seqStart = performance.now();
  const seqTexts: string[] = [];
  for (const crop of allLineCrops) {
    const out = bridge.recognizeLine(weightsPath, crop);
    seqTexts.push(out.text);
  }
  const seqMs = performance.now() - seqStart;

  // 2) Zero-ONNX CPU SIMD 메가배치 (T=4 정밀 모드 vs T=2 Early-Exit 고속 모드)
  const cpuT4Start = performance.now();
  const cpuT4Res = accel.recognizeLinesBatch(weightsPath, allLineCrops, {
    preferredBackend: "cpu",
    earlyExit: false,
  });
  const cpuT4Ms = performance.now() - cpuT4Start;

  const cpuFastStart = performance.now();
  const cpuFastRes = accel.recognizeLinesBatch(weightsPath, allLineCrops, {
    preferredBackend: "cpu",
    earlyExit: true,
  });
  const cpuFastMs = performance.now() - cpuFastStart;

  // 3) Zero-ONNX GPU 자동 인식 메가배치 (CUDA / ROCm HIP, T=4 정밀 & Early-Exit 고속)
  const gpuT4Start = performance.now();
  const gpuT4Res = accel.recognizeLinesBatch(weightsPath, allLineCrops, {
    preferredBackend: "auto",
    earlyExit: false,
  });
  const gpuT4Ms = performance.now() - gpuT4Start;

  const gpuFastStart = performance.now();
  const gpuFastRes = accel.recognizeLinesBatch(weightsPath, allLineCrops, {
    preferredBackend: "auto",
    earlyExit: true,
  });
  const gpuFastMs = performance.now() - gpuFastStart;

  // 정합성 검증: T=4 메가배치(CPU SIMD vs GPU Auto vs 단건 순차) 텍스트 일치율
  let exactCpuVsSeq = 0;
  let exactGpuVsCpuT4 = 0;
  for (let i = 0; i < allLineCrops.length; i++) {
    const s = seqTexts[i] ?? "";
    const c4 = cpuT4Res.results[i]?.text ?? "";
    const g4 = gpuT4Res.results[i]?.text ?? "";
    if (c4 === s) exactCpuVsSeq++;
    if (g4 === c4) exactGpuVsCpuT4++;
  }

  // 4) 25페이지 전체 End-to-End 문서 벤치마크 비교 (기존 단일 코어 페이지 추론 vs Zero-ONNX 가속 SnnV2Engine)
  const legacyPageEngine = new SynapseSnnOcrEngine({
    hybridMode: "snn_only",
    koreanDocumentMode: true,
  });
  await legacyPageEngine.recognizePage(pagePngs[0]);
  const legacyPageStart = performance.now();
  for (const png of pagePngs) {
    await legacyPageEngine.recognizePage(png);
  }
  const legacyPageMs = performance.now() - legacyPageStart;

  const defaultPackPath = join(
    import.meta.dir,
    "..",
    "native-ocr",
    "weights",
    "packs",
    "korean_default.weights.md"
  );
  const mdPack = existsSync(defaultPackPath) ? loadMarkdownWeightPack(defaultPackPath) : null;
  const accelV2Engine = new SynapseSnnV2Engine({
    koreanDocumentMode: true,
    accelBackend: "auto",
    mdWeightPack: mdPack,
  });
  await accelV2Engine.recognize(pagePngs[0]);

  const accelPageStart = performance.now();
  let allZeroOnnx = true;
  let gpuPageDispatchedCount = 0;
  for (const png of pagePngs) {
    const r = await accelV2Engine.recognize(png);
    if (r.onnxLoaded !== false) allZeroOnnx = false;
    if (r.accelerator?.gpuDispatched) gpuPageDispatchedCount++;
  }
  const accelPageMs = performance.now() - accelPageStart;

  const nLines = allLineCrops.length;
  const nPages = pagePngs.length;

  const report = {
    suite: "Synapse Zero-ONNX Hardware Accelerator Mega-Batch Benchmark",
    onnxLoaded: false,
    allPagesVerifiedZeroOnnx: allZeroOnnx,
    hardwareProbe: probe,
    dataset: {
      pages: nPages,
      extractedLinesAndCells: nLines,
    },
    lineInferenceComparison: {
      sequentialSingleFfi: {
        totalMs: Number(seqMs.toFixed(2)),
        perLineMs: Number((seqMs / Math.max(1, nLines)).toFixed(3)),
        linesPerSec: Number(((nLines * 1000) / Math.max(0.001, seqMs)).toFixed(1)),
      },
      cpuSimdMegaBatchT4: {
        backend: cpuT4Res.backend,
        totalMs: Number(cpuT4Ms.toFixed(2)),
        perLineMs: Number((cpuT4Ms / Math.max(1, nLines)).toFixed(3)),
        linesPerSec: Number(((nLines * 1000) / Math.max(0.001, cpuT4Ms)).toFixed(1)),
        speedupVsSequential: Number((seqMs / Math.max(0.001, cpuT4Ms)).toFixed(2)),
        exactMatchRateVsSequential: Number((exactCpuVsSeq / Math.max(1, nLines)).toFixed(4)),
      },
      cpuSimdMegaBatchEarlyExit: {
        backend: cpuFastRes.backend,
        totalMs: Number(cpuFastMs.toFixed(2)),
        perLineMs: Number((cpuFastMs / Math.max(1, nLines)).toFixed(3)),
        linesPerSec: Number(((nLines * 1000) / Math.max(0.001, cpuFastMs)).toFixed(1)),
        speedupVsSequential: Number((seqMs / Math.max(0.001, cpuFastMs)).toFixed(2)),
      },
      gpuAutoMegaBatchT4: {
        backend: gpuT4Res.backend,
        deviceName: gpuT4Res.deviceName,
        gpuDispatched: gpuT4Res.gpuDispatched,
        totalMs: Number(gpuT4Ms.toFixed(2)),
        perLineMs: Number((gpuT4Ms / Math.max(1, nLines)).toFixed(3)),
        linesPerSec: Number(((nLines * 1000) / Math.max(0.001, gpuT4Ms)).toFixed(1)),
        speedupVsSequential: Number((seqMs / Math.max(0.001, gpuT4Ms)).toFixed(2)),
        exactMatchRateVsCpuT4: Number((exactGpuVsCpuT4 / Math.max(1, nLines)).toFixed(4)),
      },
      gpuAutoMegaBatchEarlyExit: {
        backend: gpuFastRes.backend,
        deviceName: gpuFastRes.deviceName,
        gpuDispatched: gpuFastRes.gpuDispatched,
        totalMs: Number(gpuFastMs.toFixed(2)),
        perLineMs: Number((gpuFastMs / Math.max(1, nLines)).toFixed(3)),
        linesPerSec: Number(((nLines * 1000) / Math.max(0.001, gpuFastMs)).toFixed(1)),
        speedupVsSequential: Number((seqMs / Math.max(0.001, gpuFastMs)).toFixed(2)),
      },
    },
    endToEnd25PagesComparison: {
      legacySequentialPageEngine: {
        totalMs: Number(legacyPageMs.toFixed(2)),
        msPerPage: Number((legacyPageMs / Math.max(1, nPages)).toFixed(2)),
        pagesPerSec: Number(((nPages * 1000) / Math.max(0.001, legacyPageMs)).toFixed(2)),
      },
      zeroOnnxAcceleratedSnnV2: {
        backend: probe.selectedBackend,
        deviceName: probe.deviceName,
        gpuDispatchedPages: gpuPageDispatchedCount,
        totalMs: Number(accelPageMs.toFixed(2)),
        msPerPage: Number((accelPageMs / Math.max(1, nPages)).toFixed(2)),
        pagesPerSec: Number(((nPages * 1000) / Math.max(0.001, accelPageMs)).toFixed(2)),
        speedupVsLegacyPages: Number((legacyPageMs / Math.max(0.001, accelPageMs)).toFixed(2)),
      },
    },
  };

  writeFileSync(REPORT_OUT_PATH, JSON.stringify(report, null, 2), "utf-8");
  process.stdout.write(`${JSON.stringify(report, null, 2)}\n`);
}

main().catch((err) => {
  process.stderr.write(
    `[메가배치 벤치마크 오류] ${err instanceof Error ? err.message : String(err)}\n`
  );
  process.exit(1);
});
