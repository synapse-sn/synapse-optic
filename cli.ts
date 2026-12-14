#!/usr/bin/env bun
/**
 * Synapse Optic SNN-OCR CLI (v0.8.1)
 * - 추론 모드:
 *   - biophys_hybrid (기존 원본 유지: ONNX + SNN 하이브리드)
 *   - snn_v2         (Zero-ONNX 전환 엔진: HWP/오피스/PDF 순수 파싱 + 이미지 Rust SNN + MD 가중치 팩)
 *   - snn_only       (순수 20.18MB SNN PNG 단독)
 * - 실행 시간, 추정 토큰 수(출력 기준·API 0), 메모리 분해(RSS/JS Heap/Native 추정) 및 주원인 진단 자동 표시
 */
import {
  existsSync,
  mkdirSync,
  readdirSync,
  readFileSync,
  statSync,
  writeFileSync,
} from "node:fs";
import { basename, dirname, extname, join, relative, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { parseArgs } from "node:util";
import type {
  SnnOcrEngineOptions,
  SnnOcrHybridMode,
  SnnOcrPageResult,
} from "./src/snnOcr";
import {
  applyMarkdownWeightPack,
  applyPackToGraveyard,
  loadMarkdownWeightPack,
  mergeMarkdownWeightPacks,
  type MarkdownWeightPack,
  type MdWeightApplyResult,
} from "./src/snnOcr/mdWeightPack";
import {
  SynapseSnnV2Engine,
  type SnnV2PageResult,
} from "./src/snnOcr/snnV2Engine";

const CLI_VERSION = "0.8.1";

const IMAGE_EXTS = new Set([
  ".png",
  ".jpg",
  ".jpeg",
  ".webp",
  ".tif",
  ".tiff",
  ".gif",
  ".bmp",
  ".avif",
  ".heic",
]);

const SUPPORTED_EXTS = new Set([
  ...IMAGE_EXTS,
  ".pdf",
  ".hwp",
  ".hwpx",
  ".hwpml",
  ".docx",
  ".xls",
  ".xlsx",
  ".pptx",
]);

type OutputFormat = "markdown" | "text" | "json";
type Subcommand = "ocr" | "line" | "layout" | "doctor";
type CliMode = SnnOcrHybridMode | "snn_v2";

interface RunMetrics {
  readonly chars: number;
  readonly estimatedTokens: number;
  readonly apiTokens: number;
  readonly inputFileMb: number;
  readonly memoryMb: {
    readonly rss: number;
    readonly heapUsed: number;
    readonly nativeEstimated: number;
    readonly external: number;
    readonly deltaRss: number;
  };
  readonly memoryCause: string;
  readonly mdWeights?: {
    readonly packName: string;
    readonly appliedRulesCount: number;
    readonly lexiconScore: number;
    readonly matchedTerms: readonly string[];
    readonly trapPenalty: number;
  };
}

const HELP_TEXT = `
Synapse Optic OCR v${CLI_VERSION} (v6.1 Zero-FP32 · Zero-ONNX · HWP/PDF/오피스/이미지 전 형식 지원)

기본 사용법 (옵션 없이 파일만 넘기면 원본 옆에 .md 자동 저장):
  optic-ocr <파일|폴더...> [옵션]

자주 쓰는 명령어 (이것만 알면 됩니다):
  optic-ocr 문서.png                  -> 문서.md 자동 저장
  optic-ocr 공문서.hwp                -> 공문서.md 자동 저장 (HWP/HWPX/DOCX/XLSX/PPTX)
  optic-ocr 보고서.pdf -c             -> 머리글·바닥글 제거 후 보고서.md 저장
  optic-ocr 사진.jpg -p               -> 저장 없이 터미널에 바로 출력
  optic-ocr 표.png -j                 -> 표.json 저장 (-t: 표.txt 저장)
  optic-ocr 문서폴더 -r -o 결과폴더   -> 폴더 내 모든 문서 일괄 변환
  optic-ocr doctor                    -> 설치·가중치·가속기 상태 한눈에 점검

단축 옵션:
  -p, --print         저장하지 않고 화면(터미널)에 바로 출력
  -o, --output <경로> 저장 파일명 또는 출력 폴더 지정
  -c, --clean         페이지 머리글·바닥글·쪽번호 깔끔 제거 (--remove-header-footer)
  -j, --json          JSON 형식으로 출력 (-f json)
  -t, --txt, --text   순수 텍스트로 출력 (-f txt)
  -md, --md           마크다운 형식으로 출력 (-f md, 기본값)
  -f, --format <형식> 출력 형식: md (기본) | txt | json
  -r, --recursive     폴더 입력 시 하위 폴더까지 모두 변환
  -P, --preset <이름> 문서 프리셋: photo | hand | scan | exam | table
  -F, --filter <목록> 착탈식 필터: shadow,unrule,sharpen,sauvola,no-table
  -q, --quiet         진행/메모리 로그 숨김 (결과 텍스트만 출력)
  -h, --help          도움말 보기 (-v: 버전)

보조 명령 & 고급 옵션:
  line <이미지> / layout <이미지> / doctor
  -m <snn_v2|biophys_hybrid|snn_only> | --weights <경로> | --accel <auto|cpu|rocm|cuda> | --no-html-tables
`.trim();

function toMb(bytes: number): number {
  return Number((bytes / (1024 * 1024)).toFixed(1));
}

function estimateTokens(text: string): number {
  if (!text) return 0;
  let hangul = 0;
  let otherCjk = 0;
  let latinOrDigit = 0;
  let otherVisible = 0;

  for (let i = 0; i < text.length; i++) {
    const c = text.charCodeAt(i);
    if (c === 32 || c === 9 || c === 10 || c === 13) continue;
    if ((c >= 0xac00 && c <= 0xd7a3) || (c >= 0x3131 && c <= 0x318e)) {
      hangul++;
    } else if (c >= 0x4e00 && c <= 0x9fff) {
      otherCjk++;
    } else if (
      (c >= 0x30 && c <= 0x39) ||
      (c >= 0x41 && c <= 0x5a) ||
      (c >= 0x61 && c <= 0x7a)
    ) {
      latinOrDigit++;
    } else {
      otherVisible++;
    }
  }

  return Math.max(
    1,
    Math.ceil(hangul * 1.1 + otherCjk * 1.3 + latinOrDigit / 3.8 + otherVisible * 0.5)
  );
}

function getSearchRoots(): string[] {
  const scriptDir = import.meta.url.startsWith("file:")
    ? dirname(fileURLToPath(import.meta.url))
    : dirname(process.execPath);
  const exeDir = dirname(process.execPath);
  return Array.from(
    new Set([
      scriptDir,
      exeDir,
      resolve(scriptDir, ".."),
      resolve(exeDir, ".."),
      process.cwd(),
      resolve(process.cwd(), "optic"),
    ])
  );
}

function resolveMdWeightPackPaths(cliPaths: readonly string[]): string[] {
  if (cliPaths.length > 0) {
    return cliPaths.map((p) => resolve(p));
  }
  if (process.env.SYNAPSE_MD_WEIGHTS) {
    return process.env.SYNAPSE_MD_WEIGHTS.split(/[;,]/)
      .map((s) => s.trim())
      .filter(Boolean)
      .map((p) => resolve(p));
  }
  for (const root of getSearchRoots()) {
    const packDir = join(root, "native-ocr", "weights", "packs");
    if (!existsSync(packDir)) continue;
    const files = readdirSync(packDir)
      .filter((f) => f.endsWith(".weights.md"))
      .sort()
      .map((f) => join(packDir, f));
    if (files.length > 0) return files;
  }
  return [];
}

function applyMdPackParamsToEnv(pack: MarkdownWeightPack): void {
  const p = pack.parameters;
  if (typeof p.pure_snn_fastpath_margin === "number" && !process.env.SYNAPSE_PURE_SNN_FASTPATH_MARGIN) {
    process.env.SYNAPSE_PURE_SNN_FASTPATH_MARGIN = String(p.pure_snn_fastpath_margin);
  }
  if (typeof p.symbol_graft_min_margin === "number" && !process.env.SYNAPSE_SNN_GRAFT_MARGIN) {
    process.env.SYNAPSE_SNN_GRAFT_MARGIN = String(p.symbol_graft_min_margin);
  }
  if (typeof p.numeric_rescue_min_margin === "number" && !process.env.SYNAPSE_SNN_NUMERIC_MARGIN) {
    process.env.SYNAPSE_SNN_NUMERIC_MARGIN = String(p.numeric_rescue_min_margin);
  }
  if (p.enable_server_det === false && !process.env.SYNAPSE_SPECIALIST_DET) {
    process.env.SYNAPSE_SPECIALIST_DET = "mobile";
  }
}

function diagnoseMemoryCause(params: {
  ext: string;
  mode: CliMode;
  deltaRssMb: number;
  nativeEstMb: number;
  inputFileMb: number;
  result?: SnnOcrPageResult | SnnV2PageResult;
}): string {
  const { ext, mode, deltaRssMb, nativeEstMb, inputFileMb, result } = params;
  if (mode === "snn_v2") {
    const v2 = result as SnnV2PageResult | undefined;
    const pathTag =
      v2?.pipelinePath === "kordoc_text_only"
        ? "Zero-ONNX 구조화 문서 순수 파싱 (ONNX 미로드)"
        : v2?.pipelinePath === "pdf_text_only"
          ? "Zero-ONNX PDF 텍스트층 순수 파싱 (ONNX 미로드)"
          : v2?.pipelinePath === "pdf_raster_to_snn"
            ? "Zero-ONNX 스캔 PDF -> Rust SNN 직결"
            : "Zero-ONNX Rust SNN v2 이미지 파이프라인";
    const accelTag = v2?.accelerator
      ? ` [가속: ${v2.accelerator.backend}/${v2.accelerator.deviceName}]`
      : "";
    return v2?.twoColumnReordered ? `${pathTag} + 2단 물리 분할${accelTag}` : `${pathTag}${accelTag}`;
  }

  const isImage = IMAGE_EXTS.has(ext) || ext === "";
  const isPdf = ext === ".pdf";
  const tableCells = result ? (result.fullText.match(/<t[dh]\b/gi) ?? []).length : 0;
  const tags: string[] = [];

  if (mode === "snn_only") {
    tags.push("순수 SNN 가중치(.snnbin 20MB) + Rust 네이티브 버퍼");
  } else if (isImage) {
    if (tableCells >= 12 && (process.env.SYNAPSE_SPECIALIST_DET ?? "server") === "server") {
      tags.push("ONNX 서버 표 검출기(det_server 88MB) + sharp 이미지 버퍼");
    } else if (deltaRssMb >= 25 || nativeEstMb >= 140) {
      tags.push("ONNX 로컬 OCR 모델(det/rec) + sharp 이미지 픽셀 버퍼");
    } else {
      tags.push("기존 로드된 ONNX/런타임 재사용 + 이미지 버퍼");
    }
  } else if (isPdf) {
    if (deltaRssMb >= 40 || nativeEstMb >= 180) {
      tags.push("PDF 래스터화·ONNX OCR 모델 또는 pdfjs 파싱 버퍼");
    } else {
      tags.push("PDF 텍스트층 직접 파싱 (저메모리, 기본 런타임 상주분)");
    }
  } else {
    if (deltaRssMb >= 35 || nativeEstMb >= 180) {
      tags.push("문서 내장 이미지 OCR(ONNX/sharp) 또는 대용량 문서 버퍼");
    } else {
      tags.push("문서 텍스트 직접 파싱 (저메모리, 기본 런타임 상주분)");
    }
  }

  if (result?.twoColumnReordered) tags.push("2단 물리 분할 서브이미지");
  if ((result?.escalatedCount ?? 0) > 0) tags.push(`SNN 좌뇌 재검증 ${result!.escalatedCount}줄`);
  if (inputFileMb >= 10) tags.push(`대용량 원본(${inputFileMb}MB)`);
  return tags.join(" + ");
}

function captureMetrics(params: {
  text: string;
  rssBefore: number;
  inputBytes: number;
  ext: string;
  mode: CliMode;
  result?: SnnOcrPageResult | SnnV2PageResult;
  mdPack?: MarkdownWeightPack | null;
  mdApplied?: MdWeightApplyResult | null;
}): RunMetrics {
  const mem = process.memoryUsage();
  const rssMb = toMb(mem.rss);
  const heapUsedMb = toMb(mem.heapUsed);
  const nativeEstimatedMb = toMb(Math.max(0, mem.rss - mem.heapTotal));
  const externalMb = toMb((mem.external ?? 0) + (mem.arrayBuffers ?? 0));
  const deltaRssMb = toMb(mem.rss - params.rssBefore);
  const inputFileMb = toMb(params.inputBytes);

  return {
    chars: params.text.length,
    estimatedTokens: estimateTokens(params.text),
    apiTokens: 0,
    inputFileMb,
    memoryMb: {
      rss: rssMb,
      heapUsed: heapUsedMb,
      nativeEstimated: nativeEstimatedMb,
      external: externalMb,
      deltaRss: deltaRssMb,
    },
    memoryCause: diagnoseMemoryCause({
      ext: params.ext,
      mode: params.mode,
      deltaRssMb,
      nativeEstMb: nativeEstimatedMb,
      inputFileMb,
      result: params.result,
    }),
    mdWeights:
      params.mdPack && params.mdApplied
        ? {
            packName: params.mdPack.name,
            appliedRulesCount: params.mdApplied.appliedRules.length,
            lexiconScore: params.mdApplied.lexiconScore,
            matchedTerms: params.mdApplied.matchedLexiconTerms,
            trapPenalty: params.mdApplied.totalTrapPenalty,
          }
        : undefined,
  };
}

function formatTokenLine(m: RunMetrics): string {
  const base = `토큰 ~${m.estimatedTokens.toLocaleString()} tok (API 0, ${m.chars.toLocaleString()}자)`;
  if (!m.mdWeights) return base;
  return `${base} | MD가중치(${m.mdWeights.packName}: 교정 ${m.mdWeights.appliedRulesCount}건, 어휘점수 ${m.mdWeights.lexiconScore})`;
}

function formatMemoryDetailLine(m: RunMetrics): string {
  const sign = m.memoryMb.deltaRss >= 0 ? "+" : "";
  return (
    `메모리 RSS ${m.memoryMb.rss}MB (${sign}${m.memoryMb.deltaRss}MB) ` +
    `[JS Heap ${m.memoryMb.heapUsed}MB / Native ~${m.memoryMb.nativeEstimated}MB] | ` +
    `주원인: ${m.memoryCause}`
  );
}

function bootstrapRuntimeEnv(customLib?: string, customWeights?: string): void {
  const searchRoots = getSearchRoots();
  const libName =
    process.platform === "win32"
      ? "synapse_snn_ocr.dll"
      : process.platform === "darwin"
        ? "libsynapse_snn_ocr.dylib"
        : "libsynapse_snn_ocr.so";

  if (customLib) {
    process.env.SYNAPSE_SNN_OCR_LIB = resolve(customLib);
  } else if (!process.env.SYNAPSE_SNN_OCR_LIB) {
    for (const root of searchRoots) {
      const candidates = [
        join(root, libName),
        join(root, "native-ocr", "target", "release", libName),
        join(root, "native-ocr", "target", "debug", libName),
      ];
      const hit = candidates.find((p) => existsSync(p));
      if (hit) {
        process.env.SYNAPSE_SNN_OCR_LIB = hit;
        break;
      }
    }
  }

  const accelLibName =
    process.platform === "win32"
      ? "synapse_snn_accel.dll"
      : process.platform === "darwin"
        ? "libsynapse_snn_accel.dylib"
        : "libsynapse_snn_accel.so";
  if (!process.env.SYNAPSE_SNN_ACCEL_LIB) {
    for (const root of searchRoots) {
      const candidates = [
        join(root, accelLibName),
        join(root, "native-accel", "target", "release", accelLibName),
        join(root, "native-accel", "target", "debug", accelLibName),
      ];
      const hit = candidates.find((p) => existsSync(p));
      if (hit) {
        process.env.SYNAPSE_SNN_ACCEL_LIB = hit;
        break;
      }
    }
  }

  if (customWeights) {
    process.env.SYNAPSE_SNN_OCR_WEIGHTS = resolve(customWeights);
  } else if (!process.env.SYNAPSE_SNN_OCR_WEIGHTS) {
    for (const root of searchRoots) {
      const candidates = [
        join(root, "native-ocr", "weights", "synapse_ko_snn_v1.snnbin"),
        join(root, "weights", "synapse_ko_snn_v1.snnbin"),
      ];
      const hit = candidates.find((p) => existsSync(p));
      if (hit) {
        process.env.SYNAPSE_SNN_OCR_WEIGHTS = hit;
        break;
      }
    }
  }

  if (!process.env.SYNAPSE_SNN_MATH_WEIGHTS) {
    for (const root of searchRoots) {
      const candidates = [
        join(root, "native-ocr", "weights", "synapse_math_symbol_v1.snnmath"),
        join(root, "weights", "synapse_math_symbol_v1.snnmath"),
      ];
      const hit = candidates.find((p) => existsSync(p));
      if (hit) {
        process.env.SYNAPSE_SNN_MATH_WEIGHTS = hit;
        break;
      }
    }
  }

  if (!process.env.SYNAPSE_SPECIALIST_WEIGHTS_DIR) {
    for (const root of searchRoots) {
      const candidates = [
        join(root, "native-ocr", "weights", "specialists"),
        join(root, "weights", "specialists"),
      ];
      const hit = candidates.find((dir) => existsSync(join(dir, "det.onnx")));
      if (hit) {
        process.env.SYNAPSE_SPECIALIST_WEIGHTS_DIR = hit;
        break;
      }
    }
  }
}

function stripHtmlTags(markdown: string): string {
  return markdown
    .replace(/<br\s*\/?>/gi, "\n")
    .replace(/<\/(tr|p|div|h[1-6]|li)>/gi, "\n")
    .replace(/<\/t[dh]>/gi, "\t")
    .replace(/<[^>]+>/g, "")
    .replace(/[ \t]+\n/g, "\n")
    .replace(/\n{3,}/g, "\n\n")
    .trim();
}

function formatPageOutput(
  result: SnnOcrPageResult | SnnV2PageResult,
  finalText: string,
  format: OutputFormat,
  sourcePath: string,
  metrics: RunMetrics
): string {
  if (format === "json") {
    return JSON.stringify(
      {
        source: sourcePath,
        metrics,
        ...result,
        fullText: finalText,
      },
      null,
      2
    );
  }
  if (format === "text") {
    return stripHtmlTags(finalText);
  }
  return finalText;
}

function outputExtFor(format: OutputFormat): string {
  switch (format) {
    case "json":
      return ".json";
    case "text":
      return ".txt";
    default:
      return ".md";
  }
}

function collectInputFiles(
  targets: readonly string[],
  recursive: boolean
): Array<{ path: string; rootDir?: string }> {
  const collected: Array<{ path: string; rootDir?: string }> = [];

  const walk = (dirPath: string, rootDir: string) => {
    const entries = readdirSync(dirPath, { withFileTypes: true }).sort((a, b) =>
      a.name.localeCompare(b.name)
    );
    for (const entry of entries) {
      const fullPath = join(dirPath, entry.name);
      if (entry.isDirectory()) {
        if (recursive) walk(fullPath, rootDir);
        continue;
      }
      if (entry.isFile() && SUPPORTED_EXTS.has(extname(entry.name).toLowerCase())) {
        collected.push({ path: fullPath, rootDir });
      }
    }
  };

  for (const raw of targets) {
    if (raw === "-") {
      collected.push({ path: "-" });
      continue;
    }
    const abs = resolve(raw);
    if (!existsSync(abs)) {
      throw new Error(`입력 경로를 찾을 수 없습니다: ${raw}`);
    }
    const st = statSync(abs);
    if (st.isDirectory()) walk(abs, abs);
    else if (st.isFile()) collected.push({ path: abs });
  }

  return collected;
}

async function readStdinBytes(): Promise<Uint8Array> {
  const chunks: Buffer[] = [];
  for await (const chunk of process.stdin) {
    chunks.push(Buffer.isBuffer(chunk) ? chunk : Buffer.from(chunk));
  }
  const merged = Buffer.concat(chunks);
  return new Uint8Array(merged.buffer, merged.byteOffset, merged.byteLength);
}

function readFileBytes(filePath: string): Uint8Array {
  const buf = readFileSync(filePath);
  return new Uint8Array(buf.buffer, buf.byteOffset, buf.byteLength);
}

async function runDoctor(
  SNN_OCR_CONFIG: typeof import("./src/snnOcr").SNN_OCR_CONFIG,
  LOCAL_SPECIALIST_CONFIG: typeof import("./src/snnOcr").LOCAL_SPECIALIST_CONFIG,
  mdPack: MarkdownWeightPack | null,
  customLib?: string,
  customWeights?: string
): Promise<number> {
  const libCandidates = customLib ? [resolve(customLib)] : SNN_OCR_CONFIG.NATIVE_LIB_CANDIDATES;
  const weightsCandidates = customWeights
    ? [resolve(customWeights)]
    : SNN_OCR_CONFIG.WEIGHTS_CANDIDATES;

  const foundLib = libCandidates.find((p) => existsSync(p)) ?? null;
  const foundWeights = weightsCandidates.find((p) => existsSync(p)) ?? null;
  const foundMathWeights =
    SNN_OCR_CONFIG.MATH_WEIGHTS_CANDIDATES.find((p) => existsSync(p)) ?? null;
  const foundSpecialistDir =
    LOCAL_SPECIALIST_CONFIG.WEIGHTS_DIR_CANDIDATES.find((dir) =>
      existsSync(join(dir, "det.onnx"))
    ) ?? null;

  const checkModule = async (spec: string): Promise<{ ok: boolean; detail: string }> => {
    try {
      await import(spec);
      return { ok: true, detail: "로드 가능" };
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      return { ok: false, detail: `미설치/로드 실패 (${msg.split("\n")[0]})` };
    }
  };

  const kordocRes = await (async (): Promise<{ ok: boolean; detail: string }> => {
    try {
      const mod = await import("kordoc");
      return typeof mod.parse === "function"
        ? { ok: true, detail: "로드 가능" }
        : { ok: false, detail: "parse 함수 미발견" };
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      return { ok: false, detail: `미설치/로드 실패 (${msg.split("\n")[0]})` };
    }
  })();
  const sharpRes = await checkModule("sharp");
  const nativeImageDecoderOk = Boolean(foundLib);

  const rows: Array<[string, boolean, string]> = [
    ["Rust 네이티브 라이브러리", Boolean(foundLib), foundLib ?? "미발견 (cargo build --release 필요)"],
    ["SNN 한글 가중치 (.snnbin)", Boolean(foundWeights), foundWeights ?? "미발견"],
    ["SNN 수식·원문자 (.snnmath)", Boolean(foundMathWeights), foundMathWeights ?? "미발견 (선택)"],
    ["로컬 2D ONNX 스페셜리스트", Boolean(foundSpecialistDir), foundSpecialistDir ?? "미발견 (snn_v2/snn_only 가능)"],
    [
      "문서·HWP 파서 (kordoc)",
      kordocRes.ok,
      kordocRes.ok ? "로드 가능 (HWP/HWPX/DOCX/XLSX/PDF 지원)" : kordocRes.detail,
    ],
    [
      "범용 이미지 디코더",
      nativeImageDecoderOk || sharpRes.ok,
      nativeImageDecoderOk
        ? "Rust 네이티브 내장 (PNG/JPG/WEBP/BMP/GIF/TIFF 지원, sharp 불필요)"
        : sharpRes.detail,
    ],
    [
      "Markdown 가중치 팩 (.weights.md)",
      Boolean(mdPack),
      mdPack
        ? `${mdPack.name} (교정 ${mdPack.confusionRules.length}개, 어휘 ${mdPack.lexicon.length}개, 함정 ${mdPack.trapRules.length}개)`
        : "미지정 (선택, --md-weights 또는 native-ocr/weights/packs/*.weights.md)",
    ],
  ];

  console.log(`Synapse Optic OCR 환경 진단 (v${CLI_VERSION})\n`);
  for (const [label, ok, detail] of rows) {
    console.log(`  [${ok ? "OK" : "!!"}] ${label}: ${detail}`);
  }

  if (foundLib && foundWeights) {
    try {
      const { SnnOcrNativeBridge } = await import("./src/snnOcr");
      const bridge = new SnnOcrNativeBridge(foundLib);
      const info = bridge.inspectModelV2(foundWeights);
      const ramMb = (info.memoryBytes / (1024 * 1024)).toFixed(2);
      const ctcKb = (info.ctcHead8StateBytes / 1024).toFixed(1);
      const fp32Tag = info.zeroFp32
        ? `Zero-FP32=활성 (SNI8 순수 정수, FP32 가중치 0B, 전문가 ${info.expertCount ?? 1}개)`
        : `포맷=${info.quantFormat ?? "SNOC_FP32"} (전문가 ${info.expertCount ?? 1}개)`;
      console.log(
        `  [OK] RPi 3B+ & SNN v2 코어: 상주 RAM ${ramMb}MB | ${fp32Tag} | 8-State+MX ${info.compressionRatio8State.toFixed(1)}x (CTC ${ctcKb}KB)`
      );
    } catch {
      // 구버전 DLL일 경우 진단 생략
    }
  }

  try {
    const { SnnAcceleratorManager } = await import("./src/snnOcr/snnAccelerator");
    const accelMgr = new SnnAcceleratorManager({
      coreLibraryPath: foundLib ?? undefined,
    });
    const probe = accelMgr.probe();
    const vramTag = probe.vramTotalMb > 0 ? `, VRAM ${probe.vramTotalMb}MB` : "";
    const rtcTag =
      probe.selectedBackend === "rocm"
        ? `, HIPRTC=${probe.rocmRtcReady}`
        : probe.selectedBackend === "cuda"
          ? `, NVRTC=${probe.cudaRtcReady}`
          : "";
    console.log(
      `  [${probe.acceleratorLibLoaded ? "OK" : "!!"}] Zero-ONNX 하드웨어 가속기: ${probe.deviceName} (backend=${probe.selectedBackend}${vramTag}${rtcTag}, SIMD=${probe.simdIsa}, ONNX=미사용)`
    );
  } catch {
    // 가속기 모듈 점검 예외 시 생략
  }

  const mem = process.memoryUsage();
  const coreReady = Boolean(foundLib && foundWeights);
  const snnV2Ready = Boolean(coreReady && kordocRes.ok);
  const hybridReady = Boolean(coreReady && foundSpecialistDir && kordocRes.ok && sharpRes.ok);
  console.log("");
  console.log(
    `상태 요약: snn_v2(Zero-ONNX)=${snnV2Ready ? "사용 가능" : "제한됨"}, biophys_hybrid=${hybridReady ? "사용 가능" : "제한됨"}, snn_only=${coreReady ? "사용 가능" : "불가"}`
  );
  console.log(
    `기본 상주 메모리: RSS ${toMb(mem.rss)}MB [JS Heap ${toMb(mem.heapUsed)}MB / Native ~${toMb(Math.max(0, mem.rss - mem.heapTotal))}MB]`
  );
  return coreReady ? 0 : 1;
}

export async function runCli(): Promise<void> {
  const normalizedArgs = process.argv.slice(2).map((arg) => (arg === "-md" ? "--md" : arg));
  const { values, positionals } = parseArgs({
    args: normalizedArgs,
    allowPositionals: true,
    options: {
      mode: { type: "string", short: "m", default: "snn_v2" },
      output: { type: "string", short: "o" },
      format: { type: "string", short: "f", default: "markdown" },
      recursive: { type: "boolean", short: "r", default: false },
      "md-weights": { type: "string", multiple: true },
      "html-headings": { type: "boolean", default: false },
      "no-korean": { type: "boolean", default: false },
      "remove-header-footer": { type: "boolean", default: false },
      clean: { type: "boolean", short: "c", default: false },
      preset: { type: "string", short: "P" },
      filter: { type: "string", short: "F" },
      "no-html-tables": { type: "boolean", default: false },
      "borderless-tables": { type: "boolean", default: false },
      rpi: { type: "boolean", default: false },
      threads: { type: "string" },
      "no-early-exit": { type: "boolean", default: false },
      weights: { type: "string" },
      "zero-fp32": { type: "boolean", default: false },
      lib: { type: "string" },
      accel: { type: "string", default: "auto" },
      "accel-lib": { type: "string" },
      stdout: { type: "boolean", default: false },
      print: { type: "boolean", short: "p", default: false },
      json: { type: "boolean", short: "j", default: false },
      text: { type: "boolean", short: "t", default: false },
      txt: { type: "boolean", default: false },
      md: { type: "boolean", default: false },
      quiet: { type: "boolean", short: "q", default: false },
      version: { type: "boolean", short: "v", default: false },
      help: { type: "boolean", short: "h", default: false },
    },
  });

  if (values.version) {
    console.log(`synapse-optic-ocr ${CLI_VERSION}`);
    return;
  }

  if (values.help || positionals.length === 0) {
    console.log(HELP_TEXT);
    return;
  }

  const mdPackPaths = resolveMdWeightPackPaths(values["md-weights"] ?? []);
  const mdPack: MarkdownWeightPack | null =
    mdPackPaths.length > 0
      ? mergeMarkdownWeightPacks(mdPackPaths.map((p) => loadMarkdownWeightPack(p)))
      : null;
  if (mdPack) {
    applyMdPackParamsToEnv(mdPack);
  }

  if (values["accel-lib"]) {
    process.env.SYNAPSE_SNN_ACCEL_LIB = resolve(values["accel-lib"]);
  }
  bootstrapRuntimeEnv(values.lib, values.weights);

  const {
    LOCAL_SPECIALIST_CONFIG,
    OCR_FILTER_PRESETS,
    SNN_OCR_CONFIG,
    SynapseSnnOcrEngine,
  } = await import("./src/snnOcr");

  const autoZeroFp32Weights = SNN_OCR_CONFIG.ZERO_FP32_WEIGHTS_CANDIDATES.find((p) => existsSync(p));
  const useZeroFp32Default = Boolean(values["zero-fp32"]) || (!values.weights && Boolean(autoZeroFp32Weights));
  const resolvedWeightsOpt = values.weights
    ? resolve(values.weights)
    : useZeroFp32Default
      ? autoZeroFp32Weights
      : undefined;

  let command: Subcommand = "ocr";
  let targets = [...positionals];
  const first = positionals[0].toLowerCase();
  if (first === "ocr" || first === "line" || first === "layout" || first === "doctor") {
    command = first;
    targets = positionals.slice(1);
  }

  if (command === "doctor") {
    const code = await runDoctor(
      SNN_OCR_CONFIG,
      LOCAL_SPECIALIST_CONFIG,
      mdPack,
      values.lib,
      resolvedWeightsOpt
    );
    process.exit(code);
  }

  if (targets.length === 0) {
    console.error("오류: 처리할 파일 또는 폴더 경로를 지정해 주세요. (--help 참고)");
    process.exit(1);
  }

  const mode = values.mode as CliMode;
  if (mode !== "biophys_hybrid" && mode !== "snn_only" && mode !== "snn_v2") {
    console.error(`오류: 지원하지 않는 모드입니다: ${values.mode} (snn_v2 | biophys_hybrid | snn_only)`);
    process.exit(1);
  }

  const rawFmt = (
    values.json
      ? "json"
      : values.text || values.txt
        ? "text"
        : values.md
          ? "markdown"
          : values.format
  ).toLowerCase();
  const format = (rawFmt === "md" ? "markdown" : rawFmt === "txt" ? "text" : rawFmt) as OutputFormat;
  if (format !== "markdown" && format !== "text" && format !== "json") {
    console.error(`오류: 지원하지 않는 출력 형식입니다: ${values.format} (md | txt | json)`);
    process.exit(1);
  }

  const validFilters = new Set(["shadow", "unrule", "sharpen", "sauvola", "no-table"]);
  const activeFilters: Array<"shadow" | "unrule" | "sharpen" | "sauvola" | "no-table"> = [];
  let presetRemoveHeaderFooter = false;

  if (values.preset) {
    const presetKey = values.preset.trim().toLowerCase() as keyof typeof OCR_FILTER_PRESETS;
    const presetSpec = OCR_FILTER_PRESETS[presetKey];
    if (!presetSpec) {
      console.error(
        `오류: 지원하지 않는 프리셋입니다: ${values.preset} (photo | hand | scan | exam | table)`
      );
      process.exit(1);
    }
    activeFilters.push(...presetSpec.filters);
    presetRemoveHeaderFooter = presetSpec.removeHeaderFooter;
  }

  if (values.filter) {
    for (const token of values.filter.split(",").map((s) => s.trim().toLowerCase()).filter(Boolean)) {
      if (!validFilters.has(token)) {
        console.error(
          `오류: 지원하지 않는 필터입니다: ${token} (shadow | unrule | sharpen | sauvola | no-table)`
        );
        process.exit(1);
      }
      const typed = token as "shadow" | "unrule" | "sharpen" | "sauvola" | "no-table";
      if (!activeFilters.includes(typed)) activeFilters.push(typed);
    }
  }

  const removeHeaderFooter =
    Boolean(values["remove-header-footer"] || values.clean || presetRemoveHeaderFooter) ||
    mdPack?.layoutProfile.remove_header_footer === true;

  const log = (msg: string) => {
    if (!values.quiet) console.error(msg);
  };

  if (command === "line" || command === "layout") {
    const legacyEngine = new SynapseSnnOcrEngine({
      libraryPath: values.lib ? resolve(values.lib) : undefined,
      weightsPath: resolvedWeightsOpt,
      hybridMode: "snn_only",
      koreanDocumentMode: !values["no-korean"],
    });
    const rssBefore = process.memoryUsage().rss;
    const target = targets[0];
    const bytes = target === "-" ? await readStdinBytes() : readFileBytes(resolve(target));

    if (command === "line") {
      const res = legacyEngine.recognizeLine(bytes);
      const mdApplied = mdPack ? applyMarkdownWeightPack(res.text, mdPack) : null;
      const finalText = mdApplied ? mdApplied.text : res.text;
      const metrics = captureMetrics({
        text: finalText,
        rssBefore,
        inputBytes: bytes.byteLength,
        ext: target === "-" ? ".png" : extname(target).toLowerCase(),
        mode: "snn_only",
        mdPack,
        mdApplied,
      });
      const out =
        format === "json" ? JSON.stringify({ metrics, ...res, text: finalText }, null, 2) : finalText;
      if (values.output) {
        const outPath = resolve(values.output);
        mkdirSync(dirname(outPath), { recursive: true });
        writeFileSync(outPath, out, "utf-8");
        log(`[저장 완료] ${outPath} | ${formatTokenLine(metrics)}`);
        log(`  └ ${formatMemoryDetailLine(metrics)}`);
      } else {
        console.log(out);
        log(`[완료] ${formatTokenLine(metrics)}`);
        log(`  └ ${formatMemoryDetailLine(metrics)}`);
      }
      return;
    }

    const res = legacyEngine.analyzeLayout(bytes);
    const mem = process.memoryUsage();
    const out = JSON.stringify(res, null, 2);
    const memMsg = `메모리 RSS ${toMb(mem.rss)}MB (Δ${toMb(mem.rss - rssBefore)}MB) [JS Heap ${toMb(mem.heapUsed)}MB / Native ~${toMb(Math.max(0, mem.rss - mem.heapTotal))}MB] | 주원인: Rust Retina/레이아웃 픽셀 버퍼`;
    if (values.output) {
      const outPath = resolve(values.output);
      mkdirSync(dirname(outPath), { recursive: true });
      writeFileSync(outPath, out, "utf-8");
      log(`[저장 완료] ${outPath}`);
      log(`  └ ${memMsg}`);
    } else {
      console.log(out);
      log(`[완료] ${memMsg}`);
    }
    return;
  }

  const rpiProfile = Boolean(values.rpi);
  const parsedThreads = values.threads ? Number.parseInt(values.threads, 10) : 0;
  const maxThreads = Number.isFinite(parsedThreads) && parsedThreads > 0
    ? parsedThreads
    : rpiProfile
      ? 2
      : 0;

  const rawAccel = (values.accel ?? "auto").toLowerCase();
  const accelBackend =
    rawAccel === "cuda" || rawAccel === "rocm" || rawAccel === "wgpu" || rawAccel === "cpu"
      ? rawAccel
      : rpiProfile
        ? "cpu"
        : "auto";

  const snnV2Engine =
    mode === "snn_v2"
      ? new SynapseSnnV2Engine({
          libraryPath: values.lib ? resolve(values.lib) : undefined,
          accelLibraryPath: values["accel-lib"] ? resolve(values["accel-lib"]) : undefined,
          weightsPath: resolvedWeightsOpt,
          zeroFp32: useZeroFp32Default,
          koreanDocumentMode: !values["no-korean"],
          headingFormat: values["html-headings"] ? "html" : "markdown",
          removeHeaderFooter,
          htmlTables: !values["no-html-tables"],
          restoreBorderlessTables: values["borderless-tables"],
          plainMarkdown: true,
          earlyExit: values["no-early-exit"]
            ? false
            : rpiProfile
              ? true
              : undefined,
          maxThreads,
          maxLongEdgePx: rpiProfile ? 1680 : 0,
          accelBackend,
          imageFilters: activeFilters.length > 0 ? activeFilters : undefined,
          mdWeightPack: mdPack,
        })
      : null;

  const legacyEngine =
    mode !== "snn_v2"
      ? new SynapseSnnOcrEngine({
          libraryPath: values.lib ? resolve(values.lib) : undefined,
          weightsPath: resolvedWeightsOpt,
          hybridMode: mode,
          koreanDocumentMode: !values["no-korean"],
          headingFormat: values["html-headings"] ? "html" : "markdown",
          removeHeaderFooter,
          htmlTables: !values["no-html-tables"],
          plainMarkdown: true,
          confidenceMarginThreshold:
            typeof mdPack?.parameters.min_line_confidence === "number"
              ? mdPack.parameters.min_line_confidence
              : undefined,
        } satisfies SnnOcrEngineOptions)
      : null;

  if (legacyEngine && mdPack) {
    applyPackToGraveyard(mdPack, legacyEngine.getVcgArbiter().graveyard);
  }

  const inputs = collectInputFiles(targets, Boolean(values.recursive));
  if (inputs.length === 0) {
    console.error("오류: 지정된 경로에서 지원하는 문서/이미지 파일을 찾지 못했습니다.");
    process.exit(1);
  }

  const isBatch = inputs.length > 1 || inputs.some((item) => Boolean(item.rootDir));
  const outArg = values.output ? resolve(values.output) : null;
  if (isBatch && outArg) {
    mkdirSync(outArg, { recursive: true });
  }

  let failedCount = 0;
  let totalTokens = 0;
  let totalChars = 0;
  let peakRssMb = 0;

  for (let i = 0; i < inputs.length; i++) {
    const item = inputs[i];
    const label = item.path === "-" ? "stdin" : basename(item.path);
    const ext = item.path === "-" ? "" : extname(item.path).toLowerCase();

    if (mode === "snn_only" && ext && ext !== ".png") {
      log(`[건너뜀] ${label}: snn_only 모드는 PNG만 지원합니다 (--mode snn_v2 또는 biophys_hybrid 사용 권장).`);
      failedCount++;
      continue;
    }

    const rssBefore = process.memoryUsage().rss;
    try {
      const bytes = item.path === "-" ? await readStdinBytes() : readFileBytes(item.path);
      let result: SnnOcrPageResult | SnnV2PageResult;
      let mdApplied: MdWeightApplyResult | null = null;
      let finalText: string;

      if (snnV2Engine) {
        const v2 = await snnV2Engine.recognize(bytes);
        result = v2;
        mdApplied = v2.mdApplied ?? null;
        finalText = v2.fullText;
      } else {
        result = await legacyEngine!.recognizePage(bytes);
        mdApplied = mdPack ? applyMarkdownWeightPack(result.fullText, mdPack) : null;
        finalText = mdApplied ? mdApplied.text : result.fullText;
      }

      const metrics = captureMetrics({
        text: finalText,
        rssBefore,
        inputBytes: bytes.byteLength,
        ext,
        mode,
        result,
        mdPack,
        mdApplied,
      });
      totalTokens += metrics.estimatedTokens;
      totalChars += metrics.chars;
      if (metrics.memoryMb.rss > peakRssMb) peakRssMb = metrics.memoryMb.rss;

      const rendered = formatPageOutput(result, finalText, format, item.path, metrics);

      const printToStdout = Boolean(values.stdout || values.print) || item.path === "-";
      if (!printToStdout) {
        let destPath: string;
        if (outArg) {
          const outIsDir =
            isBatch || (existsSync(outArg) && statSync(outArg).isDirectory());
          if (outIsDir) {
            const rel = item.rootDir ? relative(item.rootDir, item.path) : label;
            const stem = rel.replace(/\.[^.]+$/, "");
            destPath = join(outArg, `${stem}${outputExtFor(format)}`);
          } else {
            destPath = outArg;
          }
        } else {
          // -o 생략 시 원본과 같은 폴더에 원본 파일명 그대로 (.md/.txt/.json) 자동 저장
          const stemPath = item.path.replace(/\.[^.]+$/, "");
          destPath = `${stemPath}${outputExtFor(format)}`;
        }
        mkdirSync(dirname(destPath), { recursive: true });
        writeFileSync(destPath, rendered, "utf-8");
        log(
          `[${i + 1}/${inputs.length}] ${label} -> ${destPath} (${result.durationMs}ms | ${formatTokenLine(metrics)})`
        );
        log(`  └ ${formatMemoryDetailLine(metrics)}`);
      } else {
        if (isBatch && format !== "json") {
          console.log(`<!-- file: ${item.path} -->`);
        }
        console.log(rendered);
        if (isBatch && i < inputs.length - 1 && format !== "json") {
          console.log("\n");
        }
        log(
          `[${i + 1}/${inputs.length}] ${label} 완료 (${result.durationMs}ms | ${formatTokenLine(metrics)})`
        );
        log(`  └ ${formatMemoryDetailLine(metrics)}`);
      }
    } catch (err) {
      failedCount++;
      console.error(
        `[실패] ${label}: ${err instanceof Error ? err.message : String(err)}`
      );
    }
  }

  if (isBatch && inputs.length > 1) {
    log(
      `[전체 요약] ${inputs.length - failedCount}/${inputs.length}건 성공 | 총 토큰 ~${totalTokens.toLocaleString()} tok (API 0, ${totalChars.toLocaleString()}자) | 최대 RSS ${peakRssMb}MB`
    );
  }

  if (failedCount > 0) {
    process.exit(1);
  }
}

if (import.meta.main) {
  runCli().catch((err) => {
    console.error(`[치명적 오류] ${err instanceof Error ? err.message : String(err)}`);
    process.exit(1);
  });
}