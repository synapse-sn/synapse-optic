#!/usr/bin/env bun
/**
 * Python 0% · PyTorch 0% · FP32/BF16/I16 마스터 가중치 0B 순수 이산 정수 SNN 학습 실행기
 * 1) SNDet v2 (`SND2`): 인메모리 Zero-Copy 합성 문서·표·글상자·크롬 데이터 스트리밍 학습 및 미노출 검증 세트 평가
 * 2) SNI8 v4 MoE 연속 각인: `runs/moe_dataset/domains.jsonl` 학습 분할(`train`)의 오인식/저마진 샘플을 대상으로
 *    `w_i8 + c_i4` Tropical Viterbi 대마진 시냅스 각인 수행 및 손실/정확도 수렴 실측
 */
import { existsSync, mkdirSync, readFileSync, unlinkSync, writeFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { decodePngToGrayscale, SnnOcrNativeBridge } from "../src/snnOcr";
import {
  generateSyntheticDocSample,
  SNN_TRAINER_CONFIG,
  SnnPureIntTrainerBridge,
} from "../src/trainer";

const SCRIPT_DIR = dirname(fileURLToPath(import.meta.url));
const OPTIC_ROOT = resolve(SCRIPT_DIR, "..");
const REPORT_OUT = join(SCRIPT_DIR, "pure_int_training_report.json");

function levenshtein(a: string, b: string): number {
  if (a === b) return 0;
  if (!a.length) return b.length;
  if (!b.length) return a.length;
  let prev = Array.from({ length: b.length + 1 }, (_, i) => i);
  for (let i = 1; i <= a.length; i++) {
    const curr = [i];
    for (let j = 1; j <= b.length; j++) {
      const cost = a[i - 1] === b[j - 1] ? 0 : 1;
      curr.push(Math.min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost));
    }
    prev = curr;
  }
  return prev[b.length];
}

function evalValidationSet(
  detSession: ReturnType<SnnPureIntTrainerBridge["createDet2dSession"]>,
  valSamples: ReturnType<typeof generateSyntheticDocSample>[]
): { meanLoss: number; meanF1: number; microF1: number } {
  let lossSum = 0;
  let f1Sum = 0;
  let tp = 0;
  let fp = 0;
  let fn = 0;
  for (const s of valSamples) {
    const r = detSession.evaluate(s.image, s.targetMasks);
    lossSum += r.loss;
    f1Sum += r.f1Q12 / 4096;
    tp += r.tp;
    fp += r.fp;
    fn += r.fn;
  }
  const n = Math.max(1, valSamples.length);
  const denom = 2 * tp + fp + fn;
  return {
    meanLoss: Math.round(lossSum / n),
    meanF1: Number((f1Sum / n).toFixed(4)),
    microF1: denom > 0 ? Number(((2 * tp) / denom).toFixed(4)) : 1.0,
  };
}

function main(): void {
  const trainerBridge = new SnnPureIntTrainerBridge();
  const ocrBridge = new SnnOcrNativeBridge();

  // =========================================================================
  // Part A: SNDet v2 순수 정수 2D 스파이킹 검출기 인메모리 학습
  // =========================================================================
  const detSession = trainerBridge.createDet2dSession(20261204);
  const detMemBefore = detSession.inspect();

  const valSamples = Array.from({ length: 32 }, (_, i) =>
    generateSyntheticDocSample(900_000 + i * 97)
  );
  const detValBefore = evalValidationSet(detSession, valSamples);

  const tDet0 = performance.now();
  let totalDetFlips = 0;
  const epochs = SNN_TRAINER_CONFIG.DET2D_STEP_SHIFTS.length;
  const stepsPerEpoch = 160;

  for (let ep = 0; ep < epochs; ep++) {
    const shift = SNN_TRAINER_CONFIG.DET2D_STEP_SHIFTS[ep];
    for (let st = 0; st < stepsPerEpoch; st++) {
      const sample = generateSyntheticDocSample(10_000 + ep * 5000 + st * 31);
      const stepRes = detSession.trainStep(sample.image, sample.targetMasks, shift);
      totalDetFlips += stepRes.flippedSynapses ?? 0;
    }
  }
  const detTrainMs = Number((performance.now() - tDet0).toFixed(2));
  const detValAfter = evalValidationSet(detSession, valSamples);

  mkdirSync(dirname(SNN_TRAINER_CONFIG.DEFAULT_DET2D_OUT_PATH), { recursive: true });
  const detSavedBytes = detSession.save(SNN_TRAINER_CONFIG.DEFAULT_DET2D_OUT_PATH);
  detSession.dispose();

  // =========================================================================
  // Part B: SNI8 v4 MoE 연속 순수 이산 정수 시냅스 각인 실증 (Train Split Only)
  // =========================================================================
  const baseV4Path = join(OPTIC_ROOT, "native-ocr", "weights", "synapse_ko_snn_v4_moe_int8.snnbin");
  const manifestPath = join(OPTIC_ROOT, "runs", "moe_dataset", "domains.jsonl");

  let continualSummary: Record<string, unknown> | null = null;
  if (existsSync(baseV4Path) && existsSync(manifestPath)) {
    const sni8Session = trainerBridge.openSni8ContinualSession(baseV4Path, 20261204);
    const sni8Mem = sni8Session.inspect();

    const domMap: Record<string, number> = { print: 0, table: 1, handwriting: 2, exam: 3 };
    const lines = readFileSync(manifestPath, "utf-8").split(/\r?\n/).filter(Boolean);
    const hardTrainBatch: Array<{
      gray: ReturnType<typeof decodePngToGrayscale>;
      text: string;
      expertId: number;
      initEdits: number;
    }> = [];

    for (let i = 0; i < lines.length && hardTrainBatch.length < 20; i += 29) {
      const rec = JSON.parse(lines[i]) as {
        split: string;
        domain: string;
        image: string;
        text: string;
      };
      if (rec.split !== "train") continue;
      const imgPath = join(dirname(manifestPath), rec.image);
      if (!existsSync(imgPath)) continue;
      const gray = decodePngToGrayscale(new Uint8Array(readFileSync(imgPath)));
      const curPred = ocrBridge.recognizeLineZeroFp32(baseV4Path, gray, false);
      const ed = levenshtein(curPred.text.trim(), rec.text.trim());
      if (ed >= 1 && ed <= 4) {
        hardTrainBatch.push({
          gray,
          text: rec.text.trim(),
          expertId: domMap[rec.domain] ?? 0,
          initEdits: ed,
        });
      }
    }

    const totalEditsBefore = hardTrainBatch.reduce((acc, it) => acc + it.initEdits, 0);
    let firstPassLoss = 0;
    let lastPassLoss = 0;
    let totalSni8Flips = 0;
    const tSni0 = performance.now();
    const passes = 12;

    for (let p = 0; p < passes; p++) {
      let passLoss = 0;
      for (const item of hardTrainBatch) {
        const st = sni8Session.trainLineStep(item.gray, item.text, {
          forcedExpert: item.expertId,
          stepShift: 2,
        });
        passLoss += st.lossQ12;
        totalSni8Flips += st.flippedSynapses;
      }
      if (p === 0) firstPassLoss = passLoss;
      if (p === passes - 1) lastPassLoss = passLoss;
    }
    const sni8TrainMs = Number((performance.now() - tSni0).toFixed(2));

    // 임시 경로로 무변환 직렬화 검증 후 정리 (원본 보정 가중치 보존)
    const tmpVerifyPath = join(OPTIC_ROOT, "runs", "snoc-v4", "tmp_continual_verify.snnbin");
    mkdirSync(dirname(tmpVerifyPath), { recursive: true });
    const sni8SavedBytes = sni8Session.save(tmpVerifyPath);
    const verifyInspect = ocrBridge.inspectModelV2(tmpVerifyPath);
    let recoveredExact = 0;
    let totalEditsAfter = 0;
    for (const item of hardTrainBatch) {
      const afterPred = ocrBridge.recognizeLineZeroFp32(tmpVerifyPath, item.gray, false);
      const edAfter = levenshtein(afterPred.text.trim(), item.text);
      totalEditsAfter += edAfter;
      if (edAfter === 0) {
        recoveredExact++;
      }
    }
    try {
      unlinkSync(tmpVerifyPath);
    } catch {
      // 임시 파일 정리 예외 무시
    }
    sni8Session.dispose();

    continualSummary = {
      inspect: sni8Mem,
      hardTrainLines: hardTrainBatch.length,
      passes,
      firstPassTropicalLossQ12: firstPassLoss,
      lastPassTropicalLossQ12: lastPassLoss,
      lossReductionRatio:
        firstPassLoss > 0
          ? Number(((firstPassLoss - lastPassLoss) / firstPassLoss).toFixed(4))
          : 0,
      totalEditsBefore,
      totalEditsAfter,
      recoveredExactLinesAfterImprint: `${recoveredExact}/${hardTrainBatch.length}`,
      totalFlippedSynapses: totalSni8Flips,
      zeroConversionSavedBytes: sni8SavedBytes,
      verifiedReloadZeroFp32: verifyInspect.zeroFp32 === true && verifyInspect.fp32WeightBytes === 0,
      elapsedMs: sni8TrainMs,
    };
  }

  const report = {
    engine: "Synapse Pure-Discrete-Integer Trainer (Rust + Bun Zero-Copy)",
    masterWeightPolicy: {
      fp32Bytes: 0,
      bf16Bytes: 0,
      i16Bytes: 0,
      synapseStorageBits: "8-bit signed weight (w_i8) + 4-bit signed hysteresis counter (c_i4) = 1.5 Bytes/synapse",
    },
    det2dTraining: {
      inspect: detMemBefore,
      epochs,
      stepsPerEpoch,
      totalSteps: epochs * stepsPerEpoch,
      totalFlippedSynapses: totalDetFlips,
      valBefore: detValBefore,
      valAfter: detValAfter,
      savedWeightsPath: SNN_TRAINER_CONFIG.DEFAULT_DET2D_OUT_PATH,
      savedBytes: detSavedBytes,
      elapsedMs: detTrainMs,
    },
    sni8ContinualPlasticity: continualSummary,
  };

  writeFileSync(REPORT_OUT, JSON.stringify(report, null, 2), "utf-8");
  process.stdout.write(`${JSON.stringify(report, null, 2)}\n`);
}

main();
