/**
 * Rust `synapse_snn_trainer` Zero-Copy FFI 브리지
 * - 추론 및 학습 전 과정에서 FP32 / BF16 / I16 마스터 가중치 0 바이트 검증 및 제어 제공
 */
import { CString, dlopen, FFIType, ptr, type Pointer } from "bun:ffi";
import { existsSync } from "node:fs";
import type { RawGrayscaleImage } from "../snnOcr/nativeBridge";
import { SNN_TRAINER_CONFIG } from "./config";

export interface Det2dMemoryInspect {
  readonly ok: boolean;
  readonly totalSynapses: number;
  readonly learningMemoryBytes: number;
  readonly fp32MasterBytes: 0;
  readonly bf16MasterBytes: 0;
  readonly i16MasterBytes: 0;
  readonly totalSteps: number;
  readonly error?: string;
}

export interface Det2dStepResult {
  readonly ok: boolean;
  readonly loss: number;
  readonly f1Q12: number;
  readonly tp: number;
  readonly fp: number;
  readonly fn: number;
  readonly flippedSynapses?: number;
  readonly totalSteps?: number;
  readonly error?: string;
}

export interface Sni8MemoryInspect {
  readonly ok: boolean;
  readonly modelMemoryBytes: number;
  readonly counterBytes: number;
  readonly fp32MasterBytes: 0;
  readonly bf16MasterBytes: 0;
  readonly i16MasterBytes: 0;
  readonly expertCount: number;
  readonly totalSteps: number;
  readonly error?: string;
}

export interface Sni8StepLineResult {
  readonly ok: boolean;
  readonly lossQ12: number;
  readonly activeErrorFrames: number;
  readonly flippedSynapses: number;
  readonly expertId: number;
  readonly seqLen: number;
  readonly decodedText: string;
  readonly totalSteps: number;
  readonly error?: string;
}

export interface Sni8BatchIngestItem {
  readonly domainId: number;
  readonly storeS3: boolean;
  readonly image: RawGrayscaleImage;
  readonly gtText: string;
}

export interface Sni8BatchIngestResult {
  readonly ok: boolean;
  readonly added: number;
  readonly trainCached: number;
  readonly valCached: number;
  readonly routerFeatsCached: number;
  readonly error?: string;
}

export interface Sni8EpochTrainResult {
  readonly ok: boolean;
  readonly samples: number;
  readonly totalLossQ12: number;
  readonly activeErrorFrames: number;
  readonly totalFlips: number;
  readonly flippedCtc: number;
  readonly flippedFf2: number;
  readonly flippedOut: number;
  readonly flippedPos: number;
  readonly flippedFf1: number;
  readonly flippedConv4: number;
  readonly error?: string;
}

export interface Sni8ValEvalResult {
  readonly ok: boolean;
  readonly valLines: number;
  readonly totalChars: number;
  readonly totalEdits: number;
  readonly routerCorrect: number;
  readonly domainChars: readonly [number, number, number, number];
  readonly domainEdits: readonly [number, number, number, number];
  readonly expertHistogram: readonly [number, number, number, number];
  readonly overallOneMinusCer: number;
  readonly routerAccuracy: number;
  readonly byDomain: {
    readonly print: number;
    readonly table: number;
    readonly handwriting: number;
    readonly exam: number;
  };
  readonly error?: string;
}

/** 한국어 완성형·자모·기호 문자열을 CTC 자모 토큰 ID 배열(`Uint32Array`)로 인코딩 */
export function encodeTextToJamoIds(text: string): Uint32Array {
  const v = SNN_TRAINER_CONFIG.VOCAB;
  const ids: number[] = [];

  for (const ch of text.normalize("NFC")) {
    const cp = ch.codePointAt(0) ?? 0;
    if (cp >= 0xac00 && cp <= 0xd7a3) {
      const syl = cp - 0xac00;
      const cho = Math.floor(syl / (21 * 28));
      const jung = Math.floor((syl % (21 * 28)) / 28);
      const jong = syl % 28;
      ids.push(v.CHOSEONG_OFFSET + cho);
      ids.push(v.JUNGSEONG_OFFSET + jung);
      if (jong > 0) {
        ids.push(v.JONGSEONG_OFFSET + (jong - 1));
      }
      continue;
    }
    const ci = v.CHOSEONG.indexOf(ch);
    if (ci >= 0) {
      ids.push(v.CHOSEONG_OFFSET + ci);
      continue;
    }
    const vi = v.JUNGSEONG.indexOf(ch);
    if (vi >= 0) {
      ids.push(v.JUNGSEONG_OFFSET + vi);
      continue;
    }
    const oi = v.OTHER_CHARS.indexOf(ch);
    if (oi >= 0) {
      ids.push(v.OTHER_OFFSET + oi);
    }
  }

  return new Uint32Array(ids);
}

export class SnnPureIntTrainerBridge {
  private readonly lib: ReturnType<typeof dlopen>;
  public readonly libraryPath: string;

  constructor(customLibraryPath?: string) {
    const resolved = this.resolveLibraryPath(customLibraryPath);
    if (!resolved) {
      throw new Error(
        "[SnnPureIntTrainerBridge] 순수 정수 학습 라이브러리(synapse_snn_trainer)를 찾을 수 없습니다."
      );
    }
    this.libraryPath = resolved;
    try {
      this.lib = dlopen(resolved, {
        snn_trainer_det2d_create: {
          args: [FFIType.u64],
          returns: FFIType.ptr,
        },
        snn_trainer_det2d_free: {
          args: [FFIType.ptr],
          returns: FFIType.void,
        },
        snn_trainer_det2d_inspect: {
          args: [FFIType.ptr],
          returns: FFIType.ptr,
        },
        snn_trainer_det2d_step: {
          args: [FFIType.ptr, FFIType.ptr, FFIType.u32, FFIType.u32, FFIType.ptr, FFIType.u32],
          returns: FFIType.ptr,
        },
        snn_trainer_det2d_eval: {
          args: [FFIType.ptr, FFIType.ptr, FFIType.u32, FFIType.u32, FFIType.ptr],
          returns: FFIType.ptr,
        },
        snn_trainer_det2d_infer: {
          args: [FFIType.ptr, FFIType.ptr, FFIType.u32, FFIType.u32, FFIType.ptr, FFIType.u32],
          returns: FFIType.i32,
        },
        snn_trainer_det2d_save: {
          args: [FFIType.ptr, FFIType.cstring],
          returns: FFIType.ptr,
        },
        snn_trainer_sni8_load: {
          args: [FFIType.cstring, FFIType.u64],
          returns: FFIType.ptr,
        },
        snn_trainer_sni8_free: {
          args: [FFIType.ptr],
          returns: FFIType.void,
        },
        snn_trainer_sni8_inspect: {
          args: [FFIType.ptr],
          returns: FFIType.ptr,
        },
        snn_trainer_sni8_step_line: {
          args: [
            FFIType.ptr,
            FFIType.ptr,
            FFIType.u32,
            FFIType.u32,
            FFIType.ptr,
            FFIType.u32,
            FFIType.i32,
            FFIType.u32,
          ],
          returns: FFIType.ptr,
        },
        snn_trainer_sni8_save: {
          args: [FFIType.ptr, FFIType.cstring],
          returns: FFIType.ptr,
        },
        snn_trainer_sni8_ingest_batch: {
          args: [FFIType.ptr, FFIType.u32, FFIType.ptr, FFIType.u64],
          returns: FFIType.ptr,
        },
        snn_trainer_sni8_clear_train_cache: {
          args: [FFIType.ptr, FFIType.u32],
          returns: FFIType.ptr,
        },
        snn_trainer_sni8_checkpoint: {
          args: [FFIType.ptr, FFIType.u32],
          returns: FFIType.ptr,
        },
        snn_trainer_sni8_train_router: {
          args: [FFIType.ptr, FFIType.u32, FFIType.i64],
          returns: FFIType.ptr,
        },
        snn_trainer_sni8_train_epoch: {
          args: [FFIType.ptr, FFIType.u32, FFIType.u32, FFIType.u32, FFIType.i32, FFIType.u32],
          returns: FFIType.ptr,
        },
        snn_trainer_sni8_eval_val: {
          args: [FFIType.ptr, FFIType.u32],
          returns: FFIType.ptr,
        },
        snn_trainer_sni8_prepare_tail_cache: {
          args: [FFIType.ptr, FFIType.u32],
          returns: FFIType.ptr,
        },
        snn_trainer_sni8_train_tail_epoch: {
          args: [FFIType.ptr, FFIType.u32, FFIType.u32, FFIType.u32, FFIType.i32, FFIType.u32],
          returns: FFIType.ptr,
        },
        snn_trainer_free_string: {
          args: [FFIType.ptr],
          returns: FFIType.void,
        },
      });
    } catch (err) {
      throw new Error(
        `[SnnPureIntTrainerBridge] 네이티브 학습 라이브러리 로드 실패: ${err instanceof Error ? err.message : String(err)}`
      );
    }
  }

  private resolveLibraryPath(custom?: string): string | null {
    if (custom && existsSync(custom)) return custom;
    return SNN_TRAINER_CONFIG.TRAINER_LIB_CANDIDATES.find((p) => existsSync(p)) ?? null;
  }

  private consumeJson<T extends { ok: boolean; error?: string }>(rawPtr: Pointer | null): T {
    if (!rawPtr) {
      throw new Error("[SnnPureIntTrainerBridge] Rust FFI가 null 응답을 반환했습니다.");
    }
    try {
      const jsonStr = new CString(rawPtr).toString();
      const parsed = JSON.parse(jsonStr) as T;
      if (!parsed.ok) {
        throw new Error(`[SnnPureIntTrainerBridge] ${parsed.error ?? "알 수 없는 네이티브 오류"}`);
      }
      return parsed;
    } finally {
      this.lib.symbols.snn_trainer_free_string(rawPtr);
    }
  }

  public createDet2dSession(seed = 20261204): Det2dTrainingSession {
    const handle = this.lib.symbols.snn_trainer_det2d_create(BigInt(seed)) as Pointer | null;
    if (!handle) {
      throw new Error("[SnnPureIntTrainerBridge] Det2d 학습 세션 생성에 실패했습니다.");
    }
    return new Det2dTrainingSession(this.lib, handle, (p) => this.consumeJson(p));
  }

  public openSni8ContinualSession(weightsPath: string, seed = 20261204): Sni8ContinualSession {
    if (!existsSync(weightsPath)) {
      throw new Error(`[SnnPureIntTrainerBridge] SNI8 가중치 파일이 없습니다: ${weightsPath}`);
    }
    const pathC = Buffer.from(`${weightsPath}\0`, "utf-8");
    const handle = this.lib.symbols.snn_trainer_sni8_load(ptr(pathC), BigInt(seed)) as Pointer | null;
    if (!handle) {
      throw new Error(
        `[SnnPureIntTrainerBridge] SNI8 가중치 로드에 실패했습니다 (SNI8 포맷인지 확인해 주세요): ${weightsPath}`
      );
    }
    return new Sni8ContinualSession(this.lib, handle, (p) => this.consumeJson(p));
  }
}

export class Det2dTrainingSession {
  private handle: Pointer | null;

  constructor(
    private readonly lib: ReturnType<typeof dlopen>,
    handle: Pointer,
    private readonly consume: <T extends { ok: boolean; error?: string }>(p: Pointer | null) => T
  ) {
    this.handle = handle;
  }

  private ensureOpen(): Pointer {
    if (!this.handle) {
      throw new Error("[Det2dTrainingSession] 이미 해제된 학습 세션입니다.");
    }
    return this.handle;
  }

  public inspect(): Det2dMemoryInspect {
    const h = this.ensureOpen();
    return this.consume<Det2dMemoryInspect>(this.lib.symbols.snn_trainer_det2d_inspect(h) as Pointer | null);
  }

  public trainStep(
    img: RawGrayscaleImage,
    targetMasks: Uint8Array,
    stepShift: number = SNN_TRAINER_CONFIG.DET2D_STEP_SHIFTS[1]
  ): Det2dStepResult {
    const h = this.ensureOpen();
    return this.consume<Det2dStepResult>(
      this.lib.symbols.snn_trainer_det2d_step(
        h,
        ptr(img.pixels),
        img.width,
        img.height,
        ptr(targetMasks),
        Math.max(1, Math.floor(stepShift))
      ) as Pointer | null
    );
  }

  public evaluate(img: RawGrayscaleImage, targetMasks: Uint8Array): Det2dStepResult {
    const h = this.ensureOpen();
    return this.consume<Det2dStepResult>(
      this.lib.symbols.snn_trainer_det2d_eval(
        h,
        ptr(img.pixels),
        img.width,
        img.height,
        ptr(targetMasks)
      ) as Pointer | null
    );
  }

  public inferMasks(img: RawGrayscaleImage): Uint8Array {
    const h = this.ensureOpen();
    const gh = Math.floor(img.height / SNN_TRAINER_CONFIG.DET2D_GRID_STRIDE);
    const gw = Math.floor(img.width / SNN_TRAINER_CONFIG.DET2D_GRID_STRIDE);
    const len = gh * gw * SNN_TRAINER_CONFIG.DET2D_OUT_CHANNELS;
    const out = new Uint8Array(len);
    const written = this.lib.symbols.snn_trainer_det2d_infer(
      h,
      ptr(img.pixels),
      img.width,
      img.height,
      ptr(out),
      len
    ) as number;
    if (written < 0) {
      throw new Error(`[Det2dTrainingSession] 마스크 추론 실패 (code=${written})`);
    }
    return out;
  }

  public save(outPath: string): number {
    const h = this.ensureOpen();
    const pathC = Buffer.from(`${outPath}\0`, "utf-8");
    const res = this.consume<{ ok: boolean; bytesWritten: number }>(
      this.lib.symbols.snn_trainer_det2d_save(h, ptr(pathC)) as Pointer | null
    );
    return res.bytesWritten;
  }

  public dispose(): void {
    if (this.handle) {
      this.lib.symbols.snn_trainer_det2d_free(this.handle);
      this.handle = null;
    }
  }
}

export class Sni8ContinualSession {
  private handle: Pointer | null;

  constructor(
    private readonly lib: ReturnType<typeof dlopen>,
    handle: Pointer,
    private readonly consume: <T extends { ok: boolean; error?: string }>(p: Pointer | null) => T
  ) {
    this.handle = handle;
  }

  private ensureOpen(): Pointer {
    if (!this.handle) {
      throw new Error("[Sni8ContinualSession] 이미 해제된 연속 학습 세션입니다.");
    }
    return this.handle;
  }

  public inspect(): Sni8MemoryInspect {
    const h = this.ensureOpen();
    return this.consume<Sni8MemoryInspect>(this.lib.symbols.snn_trainer_sni8_inspect(h) as Pointer | null);
  }

  public trainLineStep(
    img: RawGrayscaleImage,
    targetTextOrTokens: string | Uint32Array,
    options: { readonly forcedExpert?: number; readonly stepShift?: number } = {}
  ): Sni8StepLineResult {
    const h = this.ensureOpen();
    const tokens =
      typeof targetTextOrTokens === "string"
        ? encodeTextToJamoIds(targetTextOrTokens)
        : targetTextOrTokens;
    // 빈 배열일 때 ptr() 안전 보장용 더미 버퍼
    const safeBuf = tokens.length > 0 ? tokens : new Uint32Array([0]);
    return this.consume<Sni8StepLineResult>(
      this.lib.symbols.snn_trainer_sni8_step_line(
        h,
        ptr(img.pixels),
        img.width,
        img.height,
        ptr(safeBuf),
        tokens.length,
        options.forcedExpert ?? -1,
        Math.max(1, Math.floor(options.stepShift ?? SNN_TRAINER_CONFIG.SNI8_CONTINUAL_STEP_SHIFT))
      ) as Pointer | null
    );
  }

  public save(outPath: string): number {
    const h = this.ensureOpen();
    const pathC = Buffer.from(`${outPath}\0`, "utf-8");
    const res = this.consume<{ ok: boolean; bytesWritten: number }>(
      this.lib.symbols.snn_trainer_sni8_save(h, ptr(pathC)) as Pointer | null
    );
    return res.bytesWritten;
  }

  /** 다중 라인 그레이스케일 배치를 단일 바이너리 블롭으로 패킹하여 Rust 16코어 스템 추출기로 전달 */
  public ingestBatch(isVal: boolean, items: readonly Sni8BatchIngestItem[]): Sni8BatchIngestResult {
    const h = this.ensureOpen();
    if (items.length === 0) {
      return { ok: true, added: 0, trainCached: 0, valCached: 0, routerFeatsCached: 0 };
    }

    const encodedItems = items.map((it) => {
      const tokens = encodeTextToJamoIds(it.gtText);
      const gtBytes = Buffer.from(it.gtText, "utf-8");
      const pixBytes = it.image.width * it.image.height;
      return { it, tokens, gtBytes, pixBytes };
    });

    let totalBytes = 4;
    for (const e of encodedItems) {
      totalBytes += 10 + e.pixBytes + e.tokens.length * 2 + e.gtBytes.length;
    }

    const blob = new Uint8Array(totalBytes);
    const view = new DataView(blob.buffer);
    view.setUint32(0, encodedItems.length, true);
    let pos = 4;

    for (const e of encodedItems) {
      blob[pos] = e.it.domainId & 0xff;
      blob[pos + 1] = e.it.storeS3 ? 1 : 0;
      view.setUint16(pos + 2, e.it.image.width, true);
      view.setUint16(pos + 4, e.it.image.height, true);
      view.setUint16(pos + 6, e.tokens.length, true);
      view.setUint16(pos + 8, e.gtBytes.length, true);
      pos += 10;

      blob.set(e.it.image.pixels.subarray(0, e.pixBytes), pos);
      pos += e.pixBytes;

      for (let k = 0; k < e.tokens.length; k++) {
        view.setUint16(pos + k * 2, e.tokens[k], true);
      }
      pos += e.tokens.length * 2;

      blob.set(e.gtBytes, pos);
      pos += e.gtBytes.length;
    }

    return this.consume<Sni8BatchIngestResult>(
      this.lib.symbols.snn_trainer_sni8_ingest_batch(
        h,
        isVal ? 1 : 0,
        ptr(blob),
        BigInt(blob.byteLength)
      ) as Pointer | null
    );
  }

  public clearTrainCache(keepRouterFeats = true): void {
    const h = this.ensureOpen();
    this.consume<{ ok: boolean }>(
      this.lib.symbols.snn_trainer_sni8_clear_train_cache(h, keepRouterFeats ? 1 : 0) as Pointer | null
    );
  }

  public saveCheckpointInRam(): void {
    const h = this.ensureOpen();
    this.consume<{ ok: boolean }>(
      this.lib.symbols.snn_trainer_sni8_checkpoint(h, 0) as Pointer | null
    );
  }

  public restoreCheckpointFromRam(): boolean {
    const h = this.ensureOpen();
    const r = this.consume<{ ok: boolean; restored: boolean }>(
      this.lib.symbols.snn_trainer_sni8_checkpoint(h, 1) as Pointer | null
    );
    return r.restored;
  }

  public trainPureIntRouter(
    epochs: number,
    hwPriorOffsetQ20 = 0
  ): { readonly correct: number; readonly total: number; readonly accuracy: number } {
    const h = this.ensureOpen();
    const r = this.consume<{ ok: boolean; correct: number; total: number }>(
      this.lib.symbols.snn_trainer_sni8_train_router(
        h,
        Math.max(0, Math.floor(epochs)),
        BigInt(Math.trunc(hwPriorOffsetQ20))
      ) as Pointer | null
    );
    return {
      correct: r.correct,
      total: r.total,
      accuracy: r.total > 0 ? Number((r.correct / r.total).toFixed(5)) : 0,
    };
  }

  public trainCachedExpertEpoch(options: {
    readonly expertId: number;
    readonly batchSize?: number;
    readonly lrShift?: number;
    readonly marginQ12?: number;
    readonly layerMask?: number;
  }): Sni8EpochTrainResult {
    const h = this.ensureOpen();
    return this.consume<Sni8EpochTrainResult>(
      this.lib.symbols.snn_trainer_sni8_train_epoch(
        h,
        options.expertId,
        options.batchSize ?? 48,
        options.lrShift ?? 2,
        options.marginQ12 ?? 6144,
        options.layerMask ?? SNN_TRAINER_CONFIG.LAYER_MASKS.ALL_DEEP
      ) as Pointer | null
    );
  }

  public prepareTailFastCache(expertId: number): number {
    const h = this.ensureOpen();
    const r = this.consume<{ ok: boolean; cached: number }>(
      this.lib.symbols.snn_trainer_sni8_prepare_tail_cache(h, expertId) as Pointer | null
    );
    return r.cached;
  }

  public trainTailFastEpoch(options: {
    readonly expertId: number;
    readonly batchSize?: number;
    readonly denomMult?: number;
    readonly marginQ12?: number;
    readonly updateFf2?: boolean;
  }): {
    readonly ok: boolean;
    readonly samples: number;
    readonly totalLossQ12: number;
    readonly activeErrorFrames: number;
    readonly totalFlips: number;
    readonly flippedCtc: number;
    readonly flippedFf2: number;
  } {
    const h = this.ensureOpen();
    return this.consume(
      this.lib.symbols.snn_trainer_sni8_train_tail_epoch(
        h,
        options.expertId,
        options.batchSize ?? 64,
        options.denomMult ?? 4,
        options.marginQ12 ?? 6144,
        (options.updateFf2 ?? true) ? 1 : 0
      ) as Pointer | null
    );
  }

  public evaluateCachedVal(routed = true): Sni8ValEvalResult {
    const h = this.ensureOpen();
    const raw = this.consume<{
      ok: boolean;
      valLines: number;
      totalChars: number;
      totalEdits: number;
      routerCorrect: number;
      domainChars: [number, number, number, number];
      domainEdits: [number, number, number, number];
      expertHistogram: [number, number, number, number];
    }>(this.lib.symbols.snn_trainer_sni8_eval_val(h, routed ? 1 : 0) as Pointer | null);

    const calcAcc = (edits: number, chars: number): number =>
      chars > 0 ? Number(Math.max(0, 1 - edits / chars).toFixed(5)) : 0;

    return {
      ...raw,
      overallOneMinusCer: calcAcc(raw.totalEdits, raw.totalChars),
      routerAccuracy: raw.valLines > 0 ? Number((raw.routerCorrect / raw.valLines).toFixed(5)) : 0,
      byDomain: {
        print: calcAcc(raw.domainEdits[0], raw.domainChars[0]),
        table: calcAcc(raw.domainEdits[1], raw.domainChars[1]),
        handwriting: calcAcc(raw.domainEdits[2], raw.domainChars[2]),
        exam: calcAcc(raw.domainEdits[3], raw.domainChars[3]),
      },
    };
  }

  public dispose(): void {
    if (this.handle) {
      this.lib.symbols.snn_trainer_sni8_free(this.handle);
      this.handle = null;
    }
  }
}
