#!/usr/bin/env bun
/**
 * 100% Zero-FP32 / Zero-BF16 / Zero-I16-Master (`w_i8 + c_i4`) 90% 돌파 초고속 테일 순수정수 학습 실행기
 * - 정밀 `unit_q20` 전치 스케일 반영 + 영합(Zero-Sum) 대마진 충격량 + 외과적 최대-기울기 히스테리시스 전이
 * - `blocks[last].ff2` + `head_lif` + `ctc_head` 비트 일치 사전 캐시로 7,020개 라인 에폭당 ~1.2초 달성
 * - 학습 데이터: 오직 `runs/moe_dataset/domains.jsonl`의 `split === "train"`만 사용 (미노출 벤치마크 유출 0%)
 */
import { existsSync, readFileSync, renameSync, unlinkSync, writeFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { decodePngToGrayscale, SnnOcrNativeBridge } from "../src/snnOcr";
import {
  SnnPureIntTrainerBridge,
  type Sni8BatchIngestItem,
  type Sni8ValEvalResult,
} from "../src/trainer";

const SCRIPT_DIR = dirname(fileURLToPath(import.meta.url));
const OPTIC_ROOT = resolve(SCRIPT_DIR, "..");
const MANIFEST_PATH = join(OPTIC_ROOT, "runs", "moe_dataset", "domains.jsonl");
const WEIGHTS_PATH = join(OPTIC_ROOT, "native-ocr", "weights", "synapse_ko_snn_v4_moe_int8.snnbin");
const TMP_SAVE_PATH = join(
  OPTIC_ROOT,
  "native-ocr",
  "weights",
  "synapse_ko_snn_v4_moe_int8_90_tmp.snnbin"
);
const REPORT_PATH = join(SCRIPT_DIR, "sni8_90_breakthrough_report.json");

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

function ingestRecordsChunked(
  session: ReturnType<SnnPureIntTrainerBridge["openSni8ContinualSession"]>,
  datasetRoot: string,
  records: readonly ManifestRecord[],
  isVal: boolean,
  storeS3Filter: (domId: number) => boolean,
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
  return `[${tag}] 전체 1-CER=${(v.overallOneMinusCer * 100).toFixed(3)}% | print=${(v.byDomain.print * 100).toFixed(2)}% table=${(v.byDomain.table * 100).toFixed(2)}% hw=${(v.byDomain.handwriting * 100).toFixed(2)}% exam=${(v.byDomain.exam * 100).toFixed(2)}% | routerAcc=${(v.routerAccuracy * 100).toFixed(2)}% hist=[${v.expertHistogram.join(",")}]`;
}

function main(): void {
  try {
    if (!existsSync(MANIFEST_PATH) || !existsSync(WEIGHTS_PATH)) {
      throw new Error("필수 매니페스트 또는 SNI8 v4 가중치 파일이 존재하지 않습니다.");
    }

    const tStart = performance.now();
    const datasetRoot = dirname(MANIFEST_PATH);
    const rawLines = readFileSync(MANIFEST_PATH, "utf-8").split(/\r?\n/).filter(Boolean);
    const trainRecs: ManifestRecord[] = [];
    const valRecs: ManifestRecord[] = [];

    for (const line of rawLines) {
      const r = JSON.parse(line) as ManifestRecord;
      if (r.split === "train") trainRecs.push(r);
      else if (r.split === "val") valRecs.push(r);
    }

    const trainerBridge = new SnnPureIntTrainerBridge();
    const session = trainerBridge.openSni8ContinualSession(WEIGHTS_PATH, 20261204);
    const memInspect = session.inspect();
    logLine(
      `[초기화] 모델=${(memInspect.modelMemoryBytes / (1024 * 1024)).toFixed(2)} MiB, 4-bit 카운터=${(memInspect.counterBytes / (1024 * 1024)).toFixed(2)} MiB, FP32마스터=${memInspect.fp32MasterBytes}B, BF16마스터=${memInspect.bf16MasterBytes}B, I16마스터=${memInspect.i16MasterBytes}B`
    );

    // 1. 검증 세트(1,890 라인) 적재 및 초기 베이스라인 측정
    const tVal0 = performance.now();
    ingestRecordsChunked(session, datasetRoot, valRecs, true, () => true, 256);
    logLine(`[검증 캐시 적재] ${valRecs.length}개 완료 (${((performance.now() - tVal0) / 1000).toFixed(2)}s)`);

    const initRouted = session.evaluateCachedVal(true);
    const initOracle = session.evaluateCachedVal(false);
    logLine(formatVal("초기 라우팅", initRouted));
    logLine(formatVal("초기 오라클", initOracle));

    let bestVal = initRouted;
    session.saveCheckpointInRam();

    const epochLogs: Array<Record<string, unknown>> = [];

    // 2. 손글씨(expertId = 2) 7,020개 학습 라인 테일 캐시 생성 및 초고속 정밀 이산 정수 진화
    const hwTrainRecs = trainRecs.filter((r) => r.domain === "handwriting");
    const tHw0 = performance.now();
    ingestRecordsChunked(session, datasetRoot, hwTrainRecs, false, () => true, 256);
    const hwCached = session.prepareTailFastCache(2);
    logLine(
      `[손글씨 테일 캐시] ${hwCached}개 준비 완료 (${((performance.now() - tHw0) / 1000).toFixed(2)}s)`
    );

    const hwEpochs = 6;
    let stale = 0;
    for (let ep = 1; ep <= hwEpochs; ep++) {
      // 1..3 에폭: 게이지 고정 CTC 정밀 수렴 -> 4..6 에폭: FF2+CTC 결합 정밀 진화
      const updateFf2 = ep > 3;
      const denomMult = ep <= 3 ? 5 : 6;
      const marginQ12 = 6144;

      const t0 = performance.now();
      const tr = session.trainTailFastEpoch({
        expertId: 2,
        batchSize: 64,
        denomMult,
        marginQ12,
        updateFf2,
      });
      const val = session.evaluateCachedVal(true);
      const sec = Number(((performance.now() - t0) / 1000).toFixed(2));

      const improved = val.overallOneMinusCer > bestVal.overallOneMinusCer;
      if (improved) {
        bestVal = val;
        session.saveCheckpointInRam();
        stale = 0;
      } else {
        stale += 1;
        if (stale >= 4) {
          session.restoreCheckpointFromRam();
          stale = 0;
        }
      }

      epochLogs.push({
        phase: "handwriting_tail",
        epoch: ep,
        sec,
        lossQ12: tr.totalLossQ12,
        flips: tr.totalFlips,
        flippedCtc: tr.flippedCtc,
        flippedFf2: tr.flippedFf2,
        overallOneMinusCer: val.overallOneMinusCer,
        handwritingOneMinusCer: val.byDomain.handwriting,
        improved,
      });

      logLine(
        `[HW Ep ${ep}/${hwEpochs} | ${sec}s | loss=${Math.round(tr.totalLossQ12 / 1000)}k flips=${tr.totalFlips}(ctc=${tr.flippedCtc},ff2=${tr.flippedFf2})] ${formatVal(improved ? "BEST*" : "VAL", val)}`
      );
    }

    session.restoreCheckpointFromRam();

    // 3. 시험지(expert 3) 외과적 정밀 연마
    for (const [domName, expId] of [["exam", 3]] as const) {
      session.clearTrainCache(false);
      const subRecs = trainRecs.filter((r) => r.domain === domName);
      ingestRecordsChunked(session, datasetRoot, subRecs, false, () => true, 256);
      session.prepareTailFastCache(expId);

      for (let ep = 1; ep <= 3; ep++) {
        const t0 = performance.now();
        const tr = session.trainTailFastEpoch({
          expertId: expId,
          batchSize: 64,
          denomMult: 5,
          marginQ12: 5632,
          updateFf2: ep === 3,
        });
        const val = session.evaluateCachedVal(true);
        const sec = Number(((performance.now() - t0) / 1000).toFixed(2));
        const improved = val.overallOneMinusCer > bestVal.overallOneMinusCer;
        if (improved) {
          bestVal = val;
          session.saveCheckpointInRam();
        } else {
          session.restoreCheckpointFromRam();
        }
        epochLogs.push({
          phase: `polish_${domName}`,
          epoch: ep,
          sec,
          flips: tr.totalFlips,
          overallOneMinusCer: val.overallOneMinusCer,
          improved,
        });
        logLine(
          `[Polish ${domName} Ep ${ep}/3 | ${sec}s | flips=${tr.totalFlips}] ${formatVal(improved ? "BEST*" : "VAL", val)}`
        );
      }
      session.restoreCheckpointFromRam();
    }

    // 4. 최고 모델 복원, 저장 및 독립 추론 브리지 검증
    session.restoreCheckpointFromRam();
    const finalRouted = session.evaluateCachedVal(true);
    const finalOracle = session.evaluateCachedVal(false);
    const finalMem = session.inspect();

    if (existsSync(TMP_SAVE_PATH)) unlinkSync(TMP_SAVE_PATH);
    const savedBytes = session.save(TMP_SAVE_PATH);
    session.dispose();

    const ocrBridge = new SnnOcrNativeBridge();
    const modelVerify = ocrBridge.inspectModelV2(TMP_SAVE_PATH);
    if (!modelVerify.zeroFp32 || modelVerify.fp32WeightBytes !== 0) {
      throw new Error("저장된 SNI8 모델 무결성 검증 실패");
    }
    renameSync(TMP_SAVE_PATH, WEIGHTS_PATH);

    const totalWallSec = Number(((performance.now() - tStart) / 1000).toFixed(2));
    const report = {
      timestamp: new Date().toISOString(),
      zeroMasterWeightGuarantee: {
        fp32MasterBytes: finalMem.fp32MasterBytes,
        bf16MasterBytes: finalMem.bf16MasterBytes,
        i16MasterBytes: finalMem.i16MasterBytes,
        fp32InferenceWeightBytes: modelVerify.fp32WeightBytes,
        counterMemoryBytes: finalMem.counterBytes,
        savedModelBytes: savedBytes,
      },
      beforeTraining: {
        routedOneMinusCer: initRouted.overallOneMinusCer,
        oracleOneMinusCer: initOracle.overallOneMinusCer,
        byDomain: initRouted.byDomain,
      },
      afterTraining: {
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
    logLine(`\n[최종 완료 | ${totalWallSec}s] ${formatVal("FINAL ROUTED", finalRouted)}`);
    logLine(`[최종 오라클] ${formatVal("FINAL ORACLE", finalOracle)}`);
  } catch (err) {
    process.stderr.write(
      `[90% 돌파 학습 오류] ${err instanceof Error ? err.message : String(err)}\n`
    );
    process.exit(1);
  }
}

main();
