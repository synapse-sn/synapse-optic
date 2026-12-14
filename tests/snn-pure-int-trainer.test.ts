import { describe, expect, it } from "bun:test";
import { existsSync, mkdirSync, readFileSync, unlinkSync } from "node:fs";
import { join } from "node:path";
import { decodePngToGrayscale, SnnOcrNativeBridge } from "../src/snnOcr";
import {
  encodeTextToJamoIds,
  generateSyntheticDocSample,
  SnnPureIntTrainerBridge,
} from "../src/trainer";

const OPTIC_ROOT = join(import.meta.dir, "..");
const V3_INT8 = join(OPTIC_ROOT, "native-ocr", "weights", "synapse_ko_snn_v3_int8.snnbin");
const SAMPLE_LINE_PNG = join(import.meta.dir, "fixtures", "ko_sample_line.png");

describe("FP32/BF16/I16 마스터 가중치 0B 순수 이산 정수 학습기 (Rust + Bun) 검증", () => {
  it("SNDet v2 2D 검출기가 마스터 가중치 0B로 인메모리에서 학습 수렴하고 무변환 저장된다", () => {
    const bridge = new SnnPureIntTrainerBridge();
    const session = bridge.createDet2dSession(777);

    try {
      const mem = session.inspect();
      expect(mem.fp32MasterBytes).toBe(0);
      expect(mem.bf16MasterBytes).toBe(0);
      expect(mem.i16MasterBytes).toBe(0);
      expect(mem.totalSynapses).toBeGreaterThan(8000);

      const valSet = [
        generateSyntheticDocSample(501),
        generateSyntheticDocSample(502),
        generateSyntheticDocSample(503),
        generateSyntheticDocSample(504),
      ];
      const lossBefore = valSet.reduce(
        (acc, s) => acc + session.evaluate(s.image, s.targetMasks).loss,
        0
      );

      let flips = 0;
      for (let step = 0; step < 80; step++) {
        const s = generateSyntheticDocSample(100 + (step % 12));
        const r = session.trainStep(s.image, s.targetMasks, 5);
        flips += r.flippedSynapses ?? 0;
      }

      const lossAfter = valSet.reduce(
        (acc, s) => acc + session.evaluate(s.image, s.targetMasks).loss,
        0
      );
      expect(flips).toBeGreaterThan(50);
      expect(lossAfter).toBeLessThan(lossBefore);

      const masks = session.inferMasks(valSet[0].image);
      expect(masks.length).toBe(valSet[0].targetMasks.length);
    } finally {
      session.dispose();
    }
  });

  it("기존 SNI8 모델을 마스터 가중치 0B로 로드해 Tropical Viterbi 연속 시냅스 각인 후 즉시 재추론한다", () => {
    expect(existsSync(V3_INT8)).toBe(true);
    const trainer = new SnnPureIntTrainerBridge();
    const ocrBridge = new SnnOcrNativeBridge();
    const session = trainer.openSni8ContinualSession(V3_INT8, 2026);
    const tmpOut = join(OPTIC_ROOT, "runs", "tmp_test_sni8_continual.snnbin");

    try {
      const info = session.inspect();
      expect(info.fp32MasterBytes).toBe(0);
      expect(info.bf16MasterBytes).toBe(0);
      expect(info.i16MasterBytes).toBe(0);
      // 271 * 320 = 86,720 시냅스 -> 4-bit 카운터 = 43,360B + 271B 편향 카운터 = 43,631B
      expect(info.counterBytes).toBeLessThan(50_000);

      const gray = decodePngToGrayscale(new Uint8Array(readFileSync(SAMPLE_LINE_PNG)));
      const targetText = "대한민국 통계청 보고서 98.4%";
      const tokens = encodeTextToJamoIds(targetText);
      expect(tokens.length).toBeGreaterThan(15);

      const step0 = session.trainLineStep(gray, tokens, { stepShift: 3 });
      let lastLoss = step0.lossQ12;
      for (let k = 0; k < 6; k++) {
        const st = session.trainLineStep(gray, tokens, { stepShift: 3 });
        lastLoss = st.lossQ12;
      }
      expect(lastLoss).toBeLessThanOrEqual(step0.lossQ12);

      mkdirSync(join(OPTIC_ROOT, "runs"), { recursive: true });
      const written = session.save(tmpOut);
      expect(written).toBeGreaterThan(5_000_000);

      const reloadInfo = ocrBridge.inspectModelV2(tmpOut);
      expect(reloadInfo.ok).toBe(true);
      expect(reloadInfo.zeroFp32).toBe(true);
      expect(reloadInfo.fp32WeightBytes).toBe(0);
    } finally {
      session.dispose();
      try {
        if (existsSync(tmpOut)) unlinkSync(tmpOut);
      } catch {
        // 무시
      }
    }
  });

  it("초고속 테일 캐시(prepareTailFastCache + trainTailFastEpoch) 및 90%+ 돌파 리포트 무결성을 검증한다", () => {
    const trainer = new SnnPureIntTrainerBridge();
    const session = trainer.openSni8ContinualSession(V3_INT8, 9090);
    try {
      const gray = decodePngToGrayscale(new Uint8Array(readFileSync(SAMPLE_LINE_PNG)));
      const ing = session.ingestBatch(false, [
        { domainId: 0, storeS3: true, image: gray, gtText: "대한민국 통계청 보고서 984%" },
      ]);
      expect(ing.ok).toBe(true);
      expect(ing.added).toBe(1);

      const cached = session.prepareTailFastCache(0);
      expect(cached).toBe(1);

      const ep = session.trainTailFastEpoch({
        expertId: 0,
        batchSize: 8,
        denomMult: 4,
        marginQ12: 5120,
        updateFf2: false,
      });
      expect(ep.ok).toBe(true);
      expect(ep.samples).toBe(1);

      const mem = session.inspect();
      expect(mem.fp32MasterBytes).toBe(0);
      expect(mem.bf16MasterBytes).toBe(0);
      expect(mem.i16MasterBytes).toBe(0);
    } finally {
      session.dispose();
    }

    const reportPath = join(OPTIC_ROOT, "training", "sni8_90_breakthrough_report.json");
    if (existsSync(reportPath)) {
      const report = JSON.parse(readFileSync(reportPath, "utf-8")) as {
        zeroMasterWeightGuarantee: {
          fp32MasterBytes: number;
          bf16MasterBytes: number;
          i16MasterBytes: number;
          fp32InferenceWeightBytes: number;
        };
        afterTraining: { routedOneMinusCer: number };
      };
      expect(report.zeroMasterWeightGuarantee.fp32MasterBytes).toBe(0);
      expect(report.zeroMasterWeightGuarantee.bf16MasterBytes).toBe(0);
      expect(report.zeroMasterWeightGuarantee.i16MasterBytes).toBe(0);
      expect(report.zeroMasterWeightGuarantee.fp32InferenceWeightBytes).toBe(0);
      expect(report.afterTraining.routedOneMinusCer).toBeGreaterThanOrEqual(0.9);
    }
  });
});
