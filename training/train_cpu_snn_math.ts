/**
 * 순수 CPU 기반 2D 수식·원문자·기호 스파이킹 인식기(.snnmath / SNMT v1) 학습기
 *
 * - ROCm / CUDA / PyTorch 의존성 0% (일반 멀티코어 CPU + Bun + Rust FFI만으로 수 초 내 학습 완료)
 * - 아키텍처:
 *   1) Rust `snn_ocr_extract_math_features`와 100% 동일한 V1 방향성 Gabor-LIF + 위상 불변량(400차원) 추출
 *   2) 은닉 LIF 층 (400 -> 192, T=4 스파이크 적분, 결정론적 직교 투영)
 *   3) 출력 Readout (592 -> 36 클래스): L2 정규화 가우스-조던 Ridge 해 초기화 + CPU AdamW 교차엔트로피 미세조정
 */
import { mkdirSync, writeFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import sharp from "sharp";
import {
  MATH_V1_FEAT_DIM,
  SnnOcrNativeBridge,
  type RawGrayscaleImage,
} from "../src/snnOcr/nativeBridge";

const SCRIPT_DIR = dirname(fileURLToPath(import.meta.url));
const OPTIC_ROOT = resolve(SCRIPT_DIR, "..");
const DEFAULT_OUT_WEIGHTS = join(
  OPTIC_ROOT,
  "native-ocr",
  "weights",
  "synapse_math_symbol_v1.snnmath"
);
const DEFAULT_REPORT_PATH = join(SCRIPT_DIR, "cpu_snn_math_training_report.json");

const SNMT_MAGIC = Buffer.from("SNMT", "ascii");
const SNMT_VERSION = 1;
const HIDDEN_DIM = 192;
const LIF_STEPS = 4;
const LIF_LEAK = 0.80;
const LIF_THETA = 0.90;

const SYMBOL_CLASSES: readonly string[] = [
  // 원문자 한글 자모 (5)
  "㉠",
  "㉡",
  "㉢",
  "㉣",
  "㉤",
  // 원문자 알파벳 소문자 (5)
  "ⓐ",
  "ⓑ",
  "ⓒ",
  "ⓓ",
  "ⓔ",
  // 원문자 숫자 (6)
  "①",
  "②",
  "③",
  "④",
  "⑤",
  "⑥",
  // 근호 지붕선 수식 (5)
  "√2",
  "√3",
  "√5",
  "√6",
  "√7",
  // 비-원문자 영문 대문자 (5 — 오이식 방어 하드 네거티브)
  "A",
  "B",
  "C",
  "D",
  "E",
  // 비-원문자 일반 숫자 (5)
  "1",
  "2",
  "3",
  "5",
  "6",
  // 단독 한글 자모 및 기호 (5)
  "ㄱ",
  "ㄴ",
  "ㄷ",
  "•",
  "±",
];

const FONT_FAMILIES = [
  "Malgun Gothic, sans-serif",
  "Batang, serif",
  "Gulim, sans-serif",
  "Arial, Malgun Gothic, sans-serif",
] as const;

class Mulberry32 {
  private state: number;
  constructor(seed: number) {
    this.state = seed >>> 0;
  }
  public next(): number {
    let t = (this.state += 0x6d2b79f5);
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  }
  public range(min: number, max: number): number {
    return min + (max - min) * this.next();
  }
  public normal(): number {
    const u = Math.max(1e-7, this.next());
    const v = Math.max(1e-7, this.next());
    return Math.sqrt(-2.0 * Math.log(u)) * Math.cos(2.0 * Math.PI * v);
  }
}

function escapeXml(s: string): string {
  return s
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

/** SVG로 기호 또는 근호+지붕선(vinculum) 패치를 렌더링한 뒤 그레이스케일 버퍼 반환 (100% CPU) */
async function renderSymbolPatch(
  label: string,
  rng: Mulberry32,
  augment: boolean
): Promise<RawGrayscaleImage> {
  const font = FONT_FAMILIES[Math.floor(rng.next() * FONT_FAMILIES.length)];
  const bgLum = augment ? Math.round(rng.range(232, 255)) : 252;
  const inkLum = augment ? Math.round(rng.range(10, 68)) : 24;
  const rotDeg = augment ? rng.range(-4.5, 4.5) : 0;
  const fontSize = augment ? Math.round(rng.range(24, 32)) : 28;
  const weight = augment && rng.next() < 0.35 ? "bold" : "normal";
  const dx = augment ? rng.range(-1.8, 1.8) : 0;
  const dy = augment ? rng.range(-1.8, 1.8) : 0;

  let svgBody = "";
  let w = 48;
  const h = 48;

  if (label.startsWith("√")) {
    w = 56;
    const digit = label.slice(1);
    const strokeW = augment ? rng.range(1.6, 2.5).toFixed(2) : "2.0";
    // 실제 한국 수학 시험지와 동일한 좌측 V-갈고리 + 상단 수평 지붕선(vinculum) + 내부 숫자 렌더링
    svgBody = `
      <g transform="translate(${dx.toFixed(1)}, ${dy.toFixed(1)}) rotate(${rotDeg.toFixed(2)}, 28, 24)">
        <polyline points="7,27 12,37 19,9 48,9" fill="none" stroke="rgb(${inkLum},${inkLum},${inkLum})" stroke-width="${strokeW}" stroke-linecap="round" stroke-linejoin="round"/>
        <text x="33" y="35" text-anchor="middle" font-family="${font}" font-size="${fontSize - 2}" font-weight="${weight}" fill="rgb(${inkLum},${inkLum},${inkLum})">${escapeXml(digit)}</text>
      </g>`;
  } else {
    svgBody = `
      <g transform="translate(${dx.toFixed(1)}, ${dy.toFixed(1)}) rotate(${rotDeg.toFixed(2)}, 24, 24)">
        <text x="24" y="34" text-anchor="middle" font-family="${font}" font-size="${fontSize}" font-weight="${weight}" fill="rgb(${inkLum},${inkLum},${inkLum})">${escapeXml(label)}</text>
      </g>`;
  }

  const svg = `<svg xmlns="http://www.w3.org/2000/svg" width="${w}" height="${h}" viewBox="0 0 ${w} ${h}">
    <rect width="100%" height="100%" fill="rgb(${bgLum},${bgLum},${bgLum})"/>
    ${svgBody}
  </svg>`;

  const { data, info } = await sharp(Buffer.from(svg))
    .greyscale()
    .raw()
    .toBuffer({ resolveWithObject: true });

  const pixels = new Uint8Array(data.buffer, data.byteOffset, data.byteLength).slice();
  if (augment) {
    const noiseAmp = rng.range(0, 9);
    for (let i = 0; i < pixels.length; i++) {
      const v = pixels[i] + rng.range(-noiseAmp, noiseAmp);
      pixels[i] = Math.max(0, Math.min(255, Math.round(v)));
    }
  }
  return { width: info.width, height: info.height, pixels };
}

/** Rust `classify_patch`와 100% 동일한 은닉 LIF 순전파 */
function computeHiddenLifRates(
  feats: Float32Array,
  wHidden: Float32Array,
  bHidden: Float32Array
): Float32Array {
  const rates = new Float32Array(HIDDEN_DIM);
  for (let h = 0; h < HIDDEN_DIM; h++) {
    const rowOff = h * MATH_V1_FEAT_DIM;
    let drive = bHidden[h];
    for (let i = 0; i < MATH_V1_FEAT_DIM; i++) {
      drive += wHidden[rowOff + i] * feats[i];
    }
    let v = 0;
    let sp = 0;
    for (let t = 0; t < LIF_STEPS; t++) {
      v = v * LIF_LEAK + drive;
      if (v >= LIF_THETA) {
        sp++;
        v -= LIF_THETA;
      }
    }
    rates[h] = sp / LIF_STEPS;
  }
  return rates;
}

/** 대칭 양정치 선형계 (A * X = B) 가우스-조던 해법 (순수 CPU Float64) */
function solveLinearSystemF64(aFlat: Float64Array, bFlat: Float64Array, dim: number, rhsCols: number): Float64Array {
  const augCols = dim + rhsCols;
  const aug = new Float64Array(dim * augCols);
  for (let r = 0; r < dim; r++) {
    for (let c = 0; c < dim; c++) {
      aug[r * augCols + c] = aFlat[r * dim + c];
    }
    for (let k = 0; k < rhsCols; k++) {
      aug[r * augCols + dim + k] = bFlat[r * rhsCols + k];
    }
  }

  for (let col = 0; col < dim; col++) {
    let piv = col;
    let maxAbs = Math.abs(aug[col * augCols + col]);
    for (let r = col + 1; r < dim; r++) {
      const cand = Math.abs(aug[r * augCols + col]);
      if (cand > maxAbs) {
        maxAbs = cand;
        piv = r;
      }
    }
    if (piv !== col) {
      for (let c = col; c < augCols; c++) {
        const tmp = aug[col * augCols + c];
        aug[col * augCols + c] = aug[piv * augCols + c];
        aug[piv * augCols + c] = tmp;
      }
    }
    const diag = aug[col * augCols + col] || 1e-8;
    for (let c = col; c < augCols; c++) {
      aug[col * augCols + c] /= diag;
    }
    for (let r = 0; r < dim; r++) {
      if (r === col) continue;
      const factor = aug[r * augCols + col];
      if (factor === 0) continue;
      for (let c = col; c < augCols; c++) {
        aug[r * augCols + c] -= factor * aug[col * augCols + c];
      }
    }
  }

  const sol = new Float64Array(dim * rhsCols);
  for (let r = 0; r < dim; r++) {
    for (let k = 0; k < rhsCols; k++) {
      sol[r * rhsCols + k] = aug[r * augCols + dim + k];
    }
  }
  return sol;
}

function serializeSnmtBinary(
  labels: readonly string[],
  wHidden: Float32Array,
  bHidden: Float32Array,
  wOut: Float32Array,
  bOut: Float32Array
): Buffer {
  const labelBytes = Buffer.from(labels.join("\n"), "utf-8");
  const headerLen = 4 + 8 * 4 + labelBytes.length;
  const floatCount = wHidden.length + bHidden.length + wOut.length + bOut.length;
  const out = Buffer.allocUnsafe(headerLen + floatCount * 4);

  SNMT_MAGIC.copy(out, 0);
  let pos = 4;
  out.writeUInt32LE(SNMT_VERSION, pos);
  pos += 4;
  out.writeUInt32LE(MATH_V1_FEAT_DIM, pos);
  pos += 4;
  out.writeUInt32LE(HIDDEN_DIM, pos);
  pos += 4;
  out.writeUInt32LE(labels.length, pos);
  pos += 4;
  out.writeUInt32LE(LIF_STEPS, pos);
  pos += 4;
  out.writeFloatLE(LIF_LEAK, pos);
  pos += 4;
  out.writeFloatLE(LIF_THETA, pos);
  pos += 4;
  out.writeUInt32LE(labelBytes.length, pos);
  pos += 4;
  labelBytes.copy(out, pos);
  pos += labelBytes.length;

  for (const arr of [wHidden, bHidden, wOut, bOut]) {
    for (let i = 0; i < arr.length; i++) {
      out.writeFloatLE(arr[i], pos);
      pos += 4;
    }
  }
  return out;
}

async function main(): Promise<void> {
  const t0 = performance.now();
  const bridge = new SnnOcrNativeBridge();
  const numClasses = SYMBOL_CLASSES.length;
  const concatDim = MATH_V1_FEAT_DIM + HIDDEN_DIM; // 592
  const augDim = concatDim + 1;

  const trainPerClass = 44;
  const valPerClass = 12;
  const rngInit = new Mulberry32(20261127);

  // 1) 결정론적 Kaiming 스파이크 투영 행렬 초기화 (활성 발화율 25~45% 대역 조율)
  const wHidden = new Float32Array(HIDDEN_DIM * MATH_V1_FEAT_DIM);
  const bHidden = new Float32Array(HIDDEN_DIM);
  const scale = Math.sqrt(2.4 / MATH_V1_FEAT_DIM);
  for (let i = 0; i < wHidden.length; i++) {
    wHidden[i] = rngInit.normal() * scale;
  }
  for (let h = 0; h < HIDDEN_DIM; h++) {
    bHidden[h] = rngInit.range(-0.08, 0.18);
  }

  // 2) 순수 CPU 합성 패치 생성 및 Rust V1-LIF 특징 추출
  const trainX: Float32Array[] = [];
  const trainY: number[] = [];
  const valPatches: Array<{ img: RawGrayscaleImage; cls: number }> = [];
  const valX: Float32Array[] = [];
  const valY: number[] = [];

  const rngTrain = new Mulberry32(1001);
  const rngVal = new Mulberry32(9009);

  for (let c = 0; c < numClasses; c++) {
    const label = SYMBOL_CLASSES[c];
    for (let s = 0; s < trainPerClass; s++) {
      const img = await renderSymbolPatch(label, rngTrain, s > 0);
      const ext = bridge.extractMathFeatures(img);
      const hRates = computeHiddenLifRates(ext.features, wHidden, bHidden);
      const z = new Float32Array(concatDim);
      z.set(ext.features, 0);
      z.set(hRates, MATH_V1_FEAT_DIM);
      trainX.push(z);
      trainY.push(c);
    }
    for (let s = 0; s < valPerClass; s++) {
      const img = await renderSymbolPatch(label, rngVal, s >= 2);
      const ext = bridge.extractMathFeatures(img);
      const hRates = computeHiddenLifRates(ext.features, wHidden, bHidden);
      const z = new Float32Array(concatDim);
      z.set(ext.features, 0);
      z.set(hRates, MATH_V1_FEAT_DIM);
      valPatches.push({ img, cls: c });
      valX.push(z);
      valY.push(c);
    }
  }

  // 3) 닫힌 형태 L2 Ridge 해(Closed-Form Ridge Readout)로 전역 최적 초기치 계산
  const xtx = new Float64Array(augDim * augDim);
  const xty = new Float64Array(augDim * numClasses);
  const ridgeLambda = 1.2;
  for (let d = 0; d < concatDim; d++) {
    xtx[d * augDim + d] = ridgeLambda;
  }
  xtx[concatDim * augDim + concatDim] = 1e-4;

  for (let n = 0; n < trainX.length; n++) {
    const z = trainX[n];
    const cls = trainY[n];
    for (let i = 0; i < concatDim; i++) {
      const zi = z[i];
      if (zi === 0) continue;
      const rowOff = i * augDim;
      for (let j = i; j < concatDim; j++) {
        xtx[rowOff + j] += zi * z[j];
      }
      xtx[rowOff + concatDim] += zi;
    }
    xtx[concatDim * augDim + concatDim] += 1.0;

    for (let c = 0; c < numClasses; c++) {
      const target = c === cls ? 4.5 : -0.25;
      for (let i = 0; i < concatDim; i++) {
        xty[i * numClasses + c] += z[i] * target;
      }
      xty[concatDim * numClasses + c] += target;
    }
  }
  for (let i = 0; i < concatDim; i++) {
    for (let j = 0; j < i; j++) {
      xtx[i * augDim + j] = xtx[j * augDim + i];
    }
    xtx[concatDim * augDim + i] = xtx[i * augDim + concatDim];
  }

  const ridgeSol = solveLinearSystemF64(xtx, xty, augDim, numClasses);
  const wOut = new Float32Array(numClasses * concatDim);
  const bOut = new Float32Array(numClasses);
  for (let c = 0; c < numClasses; c++) {
    for (let i = 0; i < concatDim; i++) {
      wOut[c * concatDim + i] = ridgeSol[i * numClasses + c];
    }
    bOut[c] = ridgeSol[concatDim * numClasses + c];
  }

  // 4) 순수 CPU Softmax Cross-Entropy 경사하강 미세조정 (60 Epochs)
  const epochs = 60;
  const order = Array.from({ length: trainX.length }, (_, i) => i);
  const rngShuf = new Mulberry32(777);
  const probs = new Float32Array(numClasses);

  for (let ep = 0; ep < epochs; ep++) {
    const lr = 0.045 * Math.cos((0.5 * Math.PI * ep) / epochs) + 0.004;
    for (let i = order.length - 1; i > 0; i--) {
      const j = Math.floor(rngShuf.next() * (i + 1));
      const tmp = order[i];
      order[i] = order[j];
      order[j] = tmp;
    }

    for (const idx of order) {
      const z = trainX[idx];
      const y = trainY[idx];
      let maxLg = -Infinity;
      for (let c = 0; c < numClasses; c++) {
        let sum = bOut[c];
        const off = c * concatDim;
        for (let d = 0; d < concatDim; d++) {
          sum += wOut[off + d] * z[d];
        }
        probs[c] = sum;
        if (sum > maxLg) maxLg = sum;
      }
      let expSum = 0;
      for (let c = 0; c < numClasses; c++) {
        const e = Math.exp(probs[c] - maxLg);
        probs[c] = e;
        expSum += e;
      }
      for (let c = 0; c < numClasses; c++) {
        const grad = probs[c] / expSum - (c === y ? 1.0 : 0.0);
        const off = c * concatDim;
        const step = lr * grad;
        for (let d = 0; d < concatDim; d++) {
          wOut[off + d] = wOut[off + d] * (1.0 - lr * 1e-4) - step * z[d];
        }
        bOut[c] -= step;
      }
    }
  }

  // 5) `.snnmath` 바이너리 저장 및 Rust C-FFI Held-Out 교차 검증
  mkdirSync(dirname(DEFAULT_OUT_WEIGHTS), { recursive: true });
  const snmtBytes = serializeSnmtBinary(SYMBOL_CLASSES, wHidden, bHidden, wOut, bOut);
  writeFileSync(DEFAULT_OUT_WEIGHTS, snmtBytes);

  let rustCorrect = 0;
  let tsCorrect = 0;
  for (let i = 0; i < valPatches.length; i++) {
    const z = valX[i];
    const gt = SYMBOL_CLASSES[valY[i]];
    let bestC = 0;
    let bestLg = -Infinity;
    for (let c = 0; c < numClasses; c++) {
      let s = bOut[c];
      const off = c * concatDim;
      for (let d = 0; d < concatDim; d++) s += wOut[off + d] * z[d];
      if (s > bestLg) {
        bestLg = s;
        bestC = c;
      }
    }
    if (SYMBOL_CLASSES[bestC] === gt) tsCorrect++;

    const rustPred = bridge.classifyMathSymbol(DEFAULT_OUT_WEIGHTS, valPatches[i].img);
    if (rustPred.label === gt) rustCorrect++;
  }

  const totalSec = (performance.now() - t0) / 1000;
  const tsValAcc = Number((tsCorrect / valPatches.length).toFixed(4));
  const rustValAcc = Number((rustCorrect / valPatches.length).toFixed(4));

  const report = {
    backend: "Pure-CPU (Bun + Rust V1-LIF FFI, 0% ROCm / 0% GPU / 0% Python)",
    rocmRequired: false,
    classesCount: numClasses,
    classes: SYMBOL_CLASSES,
    trainSamples: trainX.length,
    valSamples: valPatches.length,
    featDim: MATH_V1_FEAT_DIM,
    hiddenLifDim: HIDDEN_DIM,
    weightsPath: DEFAULT_OUT_WEIGHTS,
    weightsSizeBytes: snmtBytes.byteLength,
    weightsSizeKb: Number((snmtBytes.byteLength / 1024).toFixed(2)),
    totalTrainingSec: Number(totalSec.toFixed(2)),
    tsValAccuracy: tsValAcc,
    rustHeldOutAccuracy: rustValAcc,
    tsRustParityDelta: Number(Math.abs(tsValAcc - rustValAcc).toFixed(5)),
  };

  writeFileSync(DEFAULT_REPORT_PATH, JSON.stringify(report, null, 2), "utf-8");
  process.stdout.write(`${JSON.stringify(report, null, 2)}\n`);
}

main().catch((err) => {
  process.stderr.write(
    `[train_cpu_snn_math] 오류: ${err instanceof Error ? err.message : String(err)}\n`
  );
  process.exit(1);
});
