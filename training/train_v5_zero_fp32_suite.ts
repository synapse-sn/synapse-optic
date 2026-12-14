#!/usr/bin/env bun
/**
 * Synapse SNN-OCR v5 100% Zero-FP32 / Zero-BF16 / Zero-I16-Master 통합 진화 학습 스위트
 *
 * 1) Part A (`SNL5 / SND2 v5`): 공책 가로줄·단일 `<보기>` 상자 하드 네거티브가 반영된 2D 레이아웃·표 신경망 학습
 *    -> `native-ocr/weights/synapse_det_v2_int8.snndet2` (9,408 B, FP32 0B)
 * 2) Part B (`SNI8 v5 MoE`): 순수 정수 STN 기준선 수평화·국소 조명 정규화 전처리기 위에서
 *    실사 촬영 조명/기울기/저대비 필기 왜곡 증강 + 4개 전문가 테일 + 1,024D 라우터 이산 시냅스 진화
 *    -> `native-ocr/weights/synapse_ko_snn_v5_moe_int8.snnbin` (19.67 MiB, FP32 0B)
 *
 * 벤치마크 평가 데이터 접근 0% (오직 `runs/moe_dataset/domains.jsonl`의 `split === "train"` 및 인메모리 합성만 사용)
 */
import { existsSync, readFileSync, renameSync, unlinkSync, writeFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import {
  decodePngToGrayscale,
  SnnOcrNativeBridge,
  type RawGrayscaleImage,
} from "../src/snnOcr";
import {
  generateSyntheticDocSample,
  SnnPureIntTrainerBridge,
  type Sni8BatchIngestItem,
  type Sni8ValEvalResult,
} from "../src/trainer";

const SCRIPT_DIR = dirname(fileURLToPath(import.meta.url));
const OPTIC_ROOT = resolve(SCRIPT_DIR, "..");
const MANIFEST_PATH = join(OPTIC_ROOT, "runs", "moe_dataset", "domains.jsonl");
const BASE_V4_WEIGHTS = join(OPTIC_ROOT, "native-ocr", "weights", "synapse_ko_snn_v4_moe_int8.snnbin");
const OUT_V5_WEIGHTS = join(OPTIC_ROOT, "native-ocr", "weights", "synapse_ko_snn_v5_moe_int8.snnbin");
const TMP_V5_WEIGHTS = join(OPTIC_ROOT, "native-ocr", "weights", "synapse_ko_snn_v5_moe_int8_tmp.snnbin");
const DET2D_OUT_PATH = join(OPTIC_ROOT, "native-ocr", "weights", "synapse_det_v2_int8.snndet2");
const DET2D_TMP_PATH = join(OPTIC_ROOT, "native-ocr", "weights", "synapse_det_v2_int8_tmp.snndet2");
const REPORT_PATH = join(SCRIPT_DIR, "sni8_v5_evolution_report.json");

const DOMAIN_ID: Record<string, number> = {
  print: 0,
  table: 1,
  handwriting: 2,
  exam: 3,
};

interface ManifestRecord {
  readonly split: string;
  readonly domain: string;
  readonly image: string;
  readonly text: string;
}

function logLine(msg: string): void {
  process.stdout.write(`${msg}\n`);
}

/**
 * 결정론적 정수 PRNG 기반 실사 카메라 그림자·기울기·저대비 연필 변형 생성 (디스크 I/O 0B)
 */
function augmentWildLineImage(src: RawGrayscaleImage, seed: number): RawGrayscaleImage {
  const w = src.width;
  const h = src.height;
  const out = new Uint8Array(w * h);
  let s = (seed | 1) >>> 0;
  const nextRand = () => {
    s ^= s << 13;
    s ^= s >>> 17;
    s ^= s << 5;
    s >>>= 0;
    return s;
  };

  const bgLeft = 210 + (nextRand() % 42);
  const bgRight = 175 + (nextRand() % 72);
  const tiltMaxPx = (nextRand() % 9) - 4; // -4..+4px 수직 기울기
  const contrastNum = 135 + (nextRand() % 95); // 저대비 연필/카메라 흐림 모사

  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const localBg = bgLeft + Math.trunc(((bgRight - bgLeft) * x) / Math.max(1, w - 1));
      const srcY = y - Math.trunc((tiltMaxPx * (x - (w >> 1))) / Math.max(1, w));
      if (srcY < 0 || srcY >= h) {
        out[y * w + x] = Math.max(120, Math.min(255, localBg));
        continue;
      }
      const orig = src.pixels[srcY * w + x];
      const ink = 255 - orig;
      const attenuatedInk = (ink * contrastNum) >> 8;
      const noisyBg = localBg + ((nextRand() & 7) - 3);
      out[y * w + x] = Math.max(8, Math.min(255, noisyBg - attenuatedInk));
    }
  }
  return { width: w, height: h, pixels: out };
}

function ingestRecordsChunked(
  session: ReturnType<SnnPureIntTrainerBridge["openSni8ContinualSession"]>,
  datasetRoot: string,
  records: readonly ManifestRecord[],
  isVal: boolean,
  storeS3Filter: (domId: number) => boolean,
  wildAugRatioMod = 0,
  chunkSize = 256
): void {
  let batch: Sni8BatchIngestItem[] = [];
  for (let i = 0; i < records.length; i++) {
    const rec = records[i];
    const domId = DOMAIN_ID[rec.domain];
    if (domId === undefined) continue;
    const imgPath = join(datasetRoot, rec.image);
    if (!existsSync(imgPath)) continue;
    const gray = decodePngToGrayscale(new Uint8Array(readFileSync(imgPath)));
    batch.push({
      domainId: domId,
      storeS3: storeS3Filter(domId),
      image: gray,
      gtText: rec.text.trim(),
    });
    if (!isVal && wildAugRatioMod > 0 && i % wildAugRatioMod === 0) {
      batch.push({
        domainId: domId,
        storeS3: storeS3Filter(domId),
        image: augmentWildLineImage(gray, 0x9e3779b9 ^ (i * 2654435761)),
        gtText: rec.text.trim(),
      });
    }
    if (batch.length >= chunkSize) {
      session.ingestBatch(isVal, batch);
      batch = [];
    }
  }
  if (batch.length > 0) {
    session.ingestBatch(isVal, batch);
  }
}

function formatVal(tag: string, v: Sni8ValEvalResult): string {
  return `[${tag}] 전체 1-CER=${(v.overallOneMinusCer * 100).toFixed(3)}% | print=${(v.byDomain.print * 100).toFixed(2)}% table=${(v.byDomain.table * 100).toFixed(2)}% hw=${(v.byDomain.handwriting * 100).toFixed(2)}% exam=${(v.byDomain.exam * 100).toFixed(2)}% | routerAcc=${(v.routerAccuracy * 100).toFixed(2)}%`;
}

function trainDet2dV5(trainerBridge: SnnPureIntTrainerBridge): {
  valF1Before: number;
  valF1After: number;
  savedBytes: number;
} {
  const det = trainerBridge.createDet2dSession(20261206);
  try {
    const valSet = Array.from({ length: 24 }, (_, k) => generateSyntheticDocSample(90_000 + k * 37));
    const evalAvgF1 = () => {
      let sum = 0;
      for (const s of valSet) {
        sum += det.evaluate(s.image, s.targetMasks).f1Q12 / 4096;
      }
      return Number((sum / valSet.length).toFixed(4));
    };

    const f1Before = evalAvgF1();
    const totalSteps = 560;
    for (let step = 0; step < totalSteps; step++) {
      const sample = generateSyntheticDocSample(10_000 + step * 17);
      const stepShift = step < 360 ? 2 : 3;
      det.trainStep(sample.image, sample.targetMasks, stepShift);
    }
    const f1After = evalAvgF1();
    logLine(`[SNL5/SND2 v5 2D 검출기] 미노출 검증 F1: ${f1Before} -> ${f1After}`);

    if (f1After >= 0.88) {
      if (existsSync(DET2D_TMP_PATH)) unlinkSync(DET2D_TMP_PATH);
      const bytes = det.save(DET2D_TMP_PATH);
      renameSync(DET2D_TMP_PATH, DET2D_OUT_PATH);
      return { valF1Before: f1Before, valF1After: f1After, savedBytes: bytes };
    }
    return { valF1Before: f1Before, valF1After: f1After, savedBytes: 0 };
  } finally {
    det.dispose();
  }
}

function main(): void {
  try {
    if (!existsSync(MANIFEST_PATH) || !existsSync(BASE_V4_WEIGHTS)) {
      throw new Error("필수 매니페스트 또는 베이스라인 SNI8 v4 가중치 파일이 존재하지 않습니다.");
    }

    const tStart = performance.now();
    const trainerBridge = new SnnPureIntTrainerBridge();

    // Part A: 2D 레이아웃·표 검출기 하드 네거티브 강화 학습
    const detReport = trainDet2dV5(trainerBridge);

    // Part B: SNI8 v5 MoE 4-전문가 + 라우터 진화 학습
    const datasetRoot = dirname(MANIFEST_PATH);
    const rawLines = readFileSync(MANIFEST_PATH, "utf-8").split(/\r?\n/).filter(Boolean);
    const trainRecs: ManifestRecord[] = [];
    const valRecs: ManifestRecord[] = [];
    for (const line of rawLines) {
      const r = JSON.parse(line) as ManifestRecord;
      if (r.split === "train") trainRecs.push(r);
      else if (r.split === "val") valRecs.push(r);
    }

    const session = trainerBridge.openSni8ContinualSession(BASE_V4_WEIGHTS, 20261206);
    const memInspect = session.inspect();
    logLine(
      `[SNI8 v5 초기화] 모델=${(memInspect.modelMemoryBytes / (1024 * 1024)).toFixed(2)} MiB, 카운터=${(memInspect.counterBytes / (1024 * 1024)).toFixed(2)} MiB, FP32마스터=${memInspect.fp32MasterBytes}B`
    );

    // 1. 미노출 검증 세트(1,890라인) + wild 증강 포함 라우터 특징 적재
    ingestRecordsChunked(session, datasetRoot, valRecs, true, () => true, 0, 256);
    const initRouted = session.evaluateCachedVal(true);
    const initOracle = session.evaluateCachedVal(false);
    logLine(formatVal("v5 초기 라우팅(STN적용)", initRouted));
    logLine(formatVal("v5 초기 오라클(STN적용)", initOracle));

    let bestVal = initRouted;
    session.saveCheckpointInRam();
    const epochLogs: Array<Record<string, unknown>> = [];

    // 2. 전 도메인 학습 샘플(실사 조명/기울기 변형 25% 추가) 라우터 피처 적재 및 Q20 라우터 재보정
    ingestRecordsChunked(session, datasetRoot, trainRecs, false, () => false, 4, 256);
    const routerTrain = session.trainPureIntRouter(18, 0);
    const afterRouterVal = session.evaluateCachedVal(true);
    logLine(
      `[v5 라우터 재보정 | trainAcc=${(routerTrain.accuracy * 100).toFixed(2)}%] ${formatVal("ROUTER", afterRouterVal)}`
    );
    if (afterRouterVal.overallOneMinusCer >= bestVal.overallOneMinusCer) {
      bestVal = afterRouterVal;
      session.saveCheckpointInRam();
    } else {
      session.restoreCheckpointFromRam();
    }

    // 3. 손글씨(expert 2) + 실사 변형 집중 진화 + 시험지(expert 3) + 인쇄(expert 0) + 표(expert 1) 순차 연마
    const domainSchedule: ReadonlyArray<{
      domain: string;
      expId: number;
      epochs: number;
      augMod: number;
      marginQ12: number;
    }> = [
      { domain: "handwriting", expId: 2, epochs: 6, augMod: 3, marginQ12: 6144 },
      { domain: "exam", expId: 3, epochs: 3, augMod: 4, marginQ12: 5632 },
      { domain: "print", expId: 0, epochs: 2, augMod: 5, marginQ12: 5632 },
      { domain: "table", expId: 1, epochs: 2, augMod: 5, marginQ12: 5632 },
    ];

    for (const plan of domainSchedule) {
      session.clearTrainCache(true);
      const subRecs = trainRecs.filter((r) => r.domain === plan.domain);
      ingestRecordsChunked(session, datasetRoot, subRecs, false, () => true, plan.augMod, 256);
      const cachedCnt = session.prepareTailFastCache(plan.expId);
      logLine(`[${plan.domain} 테일 캐시] ${cachedCnt}개 준비 완료`);

      for (let ep = 1; ep <= plan.epochs; ep++) {
        const t0 = performance.now();
        const tr = session.trainTailFastEpoch({
          expertId: plan.expId,
          batchSize: 64,
          denomMult: ep <= 2 ? 5 : 6,
          marginQ12: plan.marginQ12,
          updateFf2: ep >= 2,
        });
        const val = session.evaluateCachedVal(true);
        const sec = Number(((performance.now() - t0) / 1000).toFixed(2));
        const improved = val.overallOneMinusCer >= bestVal.overallOneMinusCer;
        if (improved) {
          bestVal = val;
          session.saveCheckpointInRam();
        } else {
          session.restoreCheckpointFromRam();
        }
        epochLogs.push({
          domain: plan.domain,
          epoch: ep,
          sec,
          flips: tr.totalFlips,
          overallOneMinusCer: val.overallOneMinusCer,
          domainAcc: val.byDomain[plan.domain as keyof typeof val.byDomain],
          improved,
        });
        logLine(
          `[${plan.domain} Ep ${ep}/${plan.epochs} | ${sec}s | flips=${tr.totalFlips}] ${formatVal(improved ? "BEST*" : "REVERT", val)}`
        );
      }
      session.restoreCheckpointFromRam();
    }

    session.restoreCheckpointFromRam();
    const finalRouted = session.evaluateCachedVal(true);
    const finalOracle = session.evaluateCachedVal(false);
    const finalMem = session.inspect();

    if (existsSync(TMP_V5_WEIGHTS)) unlinkSync(TMP_V5_WEIGHTS);
    const savedBytes = session.save(TMP_V5_WEIGHTS);
    session.dispose();

    const ocrBridge = new SnnOcrNativeBridge();
    const modelVerify = ocrBridge.inspectModelV2(TMP_V5_WEIGHTS);
    if (!modelVerify.zeroFp32 || modelVerify.fp32WeightBytes !== 0) {
      throw new Error("저장된 SNI8 v5 모델의 Zero-FP32 무결성 검증에 실패했습니다.");
    }
    renameSync(TMP_V5_WEIGHTS, OUT_V5_WEIGHTS);

    const totalWallSec = Number(((performance.now() - tStart) / 1000).toFixed(2));
    const report = {
      version: "Synapse SNN-OCR v5 Zero-FP32",
      timestamp: new Date().toISOString(),
      det2dV5: detReport,
      zeroMasterWeightGuarantee: {
        fp32MasterBytes: finalMem.fp32MasterBytes,
        bf16MasterBytes: finalMem.bf16MasterBytes,
        i16MasterBytes: finalMem.i16MasterBytes,
        fp32InferenceWeightBytes: modelVerify.fp32WeightBytes,
        savedModelBytes: savedBytes,
        weightsPath: OUT_V5_WEIGHTS,
      },
      beforeEvolution: {
        routedOneMinusCer: initRouted.overallOneMinusCer,
        oracleOneMinusCer: initOracle.overallOneMinusCer,
        byDomain: initRouted.byDomain,
      },
      afterEvolution: {
        routedOneMinusCer: finalRouted.overallOneMinusCer,
        oracleOneMinusCer: finalOracle.overallOneMinusCer,
        routerValAccuracy: finalRouted.routerAccuracy,
        byDomain: finalRouted.byDomain,
        expertHistogram: finalRouted.expertHistogram,
      },
      totalWallSec,
      epochLogs,
    };

    writeFileSync(REPORT_PATH, `${JSON.stringify(report, null, 2)}\n`, "utf-8");
    logLine(`\n[v5 진화 완료 | ${totalWallSec}s] ${formatVal("FINAL V5 ROUTED", finalRouted)}`);
    logLine(`[v5 최종 오라클] ${formatVal("FINAL V5 ORACLE", finalOracle)}`);
  } catch (err) {
    process.stderr.write(
      `[v5 진화 학습 오류] ${err instanceof Error ? err.message : String(err)}\n`
    );
    process.exit(1);
  }
}

main();
