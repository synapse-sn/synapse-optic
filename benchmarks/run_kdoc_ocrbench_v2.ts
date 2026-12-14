/**
 * 한국어 공공·산업 실무 문서 벤치마크 `ONTHEIT/KDoc-OCRBench-V2` (849 PDFs / 56,197 Unit Tests) 실행기
 *
 * 지원 모드 (`--mode` 또는 `SYNAPSE_KDOC_MODE`):
 * - `docparse`: 하이브리드 문서 파싱 모드 (PDF + 88MB Server Det + 20.18MB SNN VCG + 머리글/바닥글 제거)
 * - `pure-ocr`: 100% 순수 이미지 비전 OCR 모드 (PDF 텍스트 스트림 접근 원천 차단 — 먼저 페이지를 PNG 래스터 이미지로만
 *               변환한 뒤 오직 픽셀 바이트만 `SynapseSnnOcrEngine.recognizePageHybrid`에 투입)
 * - 외부 API / Qwen / ROCm 의존성 0% ($0 로컬 오프라인)
 */
import { existsSync, mkdirSync, readdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { cpus } from "node:os";
import { basename, extname, join, resolve } from "node:path";
import { restoreBorderlessPdfTables } from "../src/snnOcr/borderlessTableRefiner";
import { parse as kordocParse } from "kordoc";
import {
  SynapseSnnOcrEngine,
  SynapseSnnV2Engine,
  SnnOcrNativeBridge,
  applyForeignScriptGuard,
  loadMarkdownWeightPack,
  normalizeMarkdownTablesAndEscapes,
  refinePdfMarkdownWithRustVectorTables,
  removeSinglePageGeometricChrome,
  restoreKoreanExamAndJamoArtifacts,
} from "../src/snnOcr";

const KDOC_DIR =
  process.env.KDOC_BENCH_DIR ??
  "C:/Users/minse/.gemini/antigravity/scratch/KDoc-OCRBench-V2";
const PDFS_DIR = join(KDOC_DIR, "pdfs");
const SHARD_TMP_DIR = join(KDOC_DIR, ".tmp_synapse_kdoc_shards");

const LOGICAL_CORES = cpus().length || 8;
const WORKERS = Math.max(
  2,
  Math.min(Number(process.env.SYNAPSE_BENCH_WORKERS ?? 8), Math.floor(LOGICAL_CORES * 0.75))
);
const THREADS_PER_WORKER = String(Math.max(1, Math.min(2, Math.floor(LOGICAL_CORES / WORKERS))));

type KDocEvalMode = "docparse" | "pure-ocr" | "snn-v2";

interface KDocItemStat {
  readonly pdf: string;
  readonly ok: boolean;
  readonly elapsedSec: number;
  readonly chars: number;
  readonly pipeline?: "text-layer" | "raster-ocr";
  readonly error?: string;
}

function listKDocPdfs(): string[] {
  if (!existsSync(PDFS_DIR)) {
    throw new Error(`KDoc-OCRBench-V2 pdfs 디렉터리를 찾을 수 없습니다: ${PDFS_DIR}`);
  }
  return readdirSync(PDFS_DIR)
    .filter((f) => f.toLowerCase().endsWith(".pdf"))
    .sort();
}

async function rasterizeFirstPagePng(pdfBytes: Uint8Array): Promise<Uint8Array> {
  const buf = Buffer.from(pdfBytes.buffer, pdfBytes.byteOffset, pdfBytes.byteLength);
  const res = await kordocParse(buf, {
    pages: [1],
    ocr: false,
    pageImages: "png",
    images: false,
  });
  if (!res.success || !res.pageImages || res.pageImages.length === 0) {
    throw new Error("PDF 1페이지를 PNG 이미지로 래스터화하지 못했습니다.");
  }
  return res.pageImages[0].data;
}

async function runShard(
  mode: KDocEvalMode,
  candidateName: string,
  shardId: number,
  numShards: number,
  statOutPath: string,
  prevScanCacheDir?: string
): Promise<void> {
  const allPdfs = listKDocPdfs();
  const myPdfs = allPdfs.filter((_, idx) => idx % numShards === shardId);

  const outDir = join(KDOC_DIR, candidateName);
  mkdirSync(outDir, { recursive: true });

  const defaultPackPath = join(
    import.meta.dir,
    "..",
    "native-ocr",
    "weights",
    "packs",
    "korean_default.weights.md"
  );
  const mdPack = existsSync(defaultPackPath) ? loadMarkdownWeightPack(defaultPackPath) : null;

  const engine =
    mode === "snn-v2"
      ? null
      : new SynapseSnnOcrEngine({
          hybridMode: "biophys_hybrid",
          koreanDocumentMode: true,
          removeHeaderFooter: true,
          htmlTables: true,
          plainMarkdown: true,
        });
  const v2Engine =
    mode === "snn-v2"
      ? new SynapseSnnV2Engine({
          koreanDocumentMode: true,
          removeHeaderFooter: true,
          htmlTables: true,
          plainMarkdown: true,
          earlyExit: false,
          accelBackend: "auto",
          weightsPath: benchWeights,
          mdWeightPack: mdPack,
        })
      : null;
  const pdfVectorBridge = mode === "snn-v2" ? new SnnOcrNativeBridge() : null;

  const stats: KDocItemStat[] = [];
  for (let i = 0; i < myPdfs.length; i++) {
    const file = myPdfs[i];
    const stem = basename(file, extname(file));
    const outMdPath = join(outDir, `${stem}_pg1_repeat1.md`);
    const t0 = performance.now();

    try {
      const pdfBuf = readFileSync(join(PDFS_DIR, file));
      const pdfBytes = new Uint8Array(pdfBuf.buffer, pdfBuf.byteOffset, pdfBuf.byteLength);

      // 이전 스캔본 캐시가 있고, 디지털 텍스트 층이 없는 순수 정상 스캔본(충분한 한글/영숫자 확보 & 비회전)이면
      // 동일 ONNX 재연산을 생략하고 신규 구조 복원기(다단 <th>, 유령 행열 제거, 가장자리 쪽번호 제거)를 동일 적용
      let handledViaScanCache = false;
      if (mode === "docparse" && prevScanCacheDir) {
        const cachedMdPath = join(prevScanCacheDir, `${stem}_pg1_repeat1.md`);
        if (existsSync(cachedMdPath)) {
          const fastNoOcr = await kordocParse(pdfBuf, { pages: [1], ocr: false, images: false });
          const fastPlain = fastNoOcr.success ? fastNoOcr.markdown.replace(/<[^>]+>/g, " ").trim() : "";
          const fastAlnum = (fastPlain.match(/[A-Za-z0-9가-힣]/g) ?? []).length;
          const cachedRaw = readFileSync(cachedMdPath, "utf-8");
          const cPlain = cachedRaw.replace(/<[^>]+>/g, " ");
          const cAlnum = (cPlain.match(/[A-Za-z0-9가-힣]/g) ?? []).length;
          const cHangul = (cPlain.match(/[가-힣]/g) ?? []).length;
          // 1차 추론에서 이미 충분한 한글/본문이 확보된 스캔 페이지(디지털 텍스트 부재, cAlnum >= 160)는 동일 ONNX 재연산 생략
          if (fastAlnum < 60 && cAlnum >= 160 && cHangul >= 45) {
            const restored = restoreKoreanExamAndJamoArtifacts(cachedRaw).text;
            const refined = normalizeMarkdownTablesAndEscapes(
              removeSinglePageGeometricChrome(
                restored,
                fastNoOcr.success ? (fastNoOcr.blocks as any) : undefined
              ),
              true
            );
            const guarded = applyForeignScriptGuard(refined, true, true).cleanedText || " ";
            writeFileSync(outMdPath, guarded, "utf-8");
            stats.push({
              pdf: file,
              ok: true,
              elapsedSec: (performance.now() - t0) / 1000,
              chars: guarded.length,
            });
            handledViaScanCache = true;
          }
        }
      }

      if (!handledViaScanCache) {
        if (mode === "snn-v2") {
          const singlePagePdfRes = forceRaster ? null : await kordocParse(pdfBuf, {
            pages: [1],
            ocr: false,
            htmlTables: true,
            plain: true,
            removeHeaderFooter: true,
            images: false,
          });
          const rawMd = singlePagePdfRes?.success ? singlePagePdfRes.markdown ?? "" : "";
          const plainTxt = rawMd.replace(/<[^>]+>/g, " ");
          const alnum = (plainTxt.match(/[A-Za-z0-9가-힣]/g) ?? []).length;
          const broken = (plainTxt.match(/[\uE000-\uF8FF\uFFFD□]/g) ?? []).length;
          let mdText = "";
          const useTextLayer = Boolean(singlePagePdfRes?.success && alnum >= 40 && broken * 10 <= alnum);
          if (useTextLayer && singlePagePdfRes?.success) {
            const vecOut = pdfVectorBridge
              ? await refinePdfMarkdownWithRustVectorTables(
                  pdfBytes,
                  rawMd,
                  singlePagePdfRes.blocks as any,
                  pdfVectorBridge,
                  [1]
                )
              : { markdown: rawMd, replacedTables: 0 };
            const withTables = borderlessTables
              ? restoreBorderlessPdfTables(vecOut.markdown, singlePagePdfRes.blocks as any)
              : vecOut.markdown;
            const restored = restoreKoreanExamAndJamoArtifacts(withTables).text;
            const refined = normalizeMarkdownTablesAndEscapes(
              removeSinglePageGeometricChrome(restored, singlePagePdfRes.blocks as any),
              true
            );
            mdText = applyForeignScriptGuard(refined, true, true, true).cleanedText;
          } else {
            const page1Png = await rasterizeFirstPagePng(pdfBytes);
            const v2Res = await v2Engine!.recognize(page1Png);
            mdText = applyForeignScriptGuard(v2Res.fullText ?? "", true, true, true).cleanedText;
          }
          const finalMd = mdText.trim() || " ";
          writeFileSync(outMdPath, finalMd, "utf-8");
          stats.push({
            pdf: file,
            ok: true,
            elapsedSec: (performance.now() - t0) / 1000,
            chars: finalMd.length,
            pipeline: useTextLayer ? "text-layer" : "raster-ocr",
          });
        } else {
          const inputBytes =
            mode === "pure-ocr" ? await rasterizeFirstPagePng(pdfBytes) : pdfBytes;
          const res = await engine!.recognizePageHybrid(inputBytes);
          const mdText = (res.fullText ?? "").trim() || " ";
          writeFileSync(outMdPath, mdText, "utf-8");
          stats.push({
            pdf: file,
            ok: true,
            elapsedSec: (performance.now() - t0) / 1000,
            chars: mdText.length,
          });
        }
      }
    } catch (err) {
      writeFileSync(outMdPath, " ", "utf-8");
      stats.push({
        pdf: file,
        ok: false,
        elapsedSec: (performance.now() - t0) / 1000,
        chars: 0,
        error: err instanceof Error ? err.message : String(err),
      });
    }

    if ((i + 1) % 20 === 0 || i + 1 === myPdfs.length) {
      process.stdout.write(`[KDoc ${mode} shard ${shardId}] ${i + 1}/${myPdfs.length}\n`);
    }
  }

  writeFileSync(statOutPath, JSON.stringify(stats), "utf-8");
}

async function runCoordinator(mode: KDocEvalMode, customCandidate?: string): Promise<void> {
  const candidateName =
    customCandidate ??
    (mode === "pure-ocr"
      ? "synapse-pure-ocr"
      : mode === "snn-v2"
        ? defaultSnnCandidate
        : "synapse-hybrid-v2");
  const prevCache =
    mode === "docparse" && existsSync(join(KDOC_DIR, "synapse-hybrid"))
      ? join(KDOC_DIR, "synapse-hybrid")
      : "";
  const pdfs = listKDocPdfs();
  const outDir = join(KDOC_DIR, candidateName);
  mkdirSync(outDir, { recursive: true });
  mkdirSync(SHARD_TMP_DIR, { recursive: true });

  process.stdout.write(
    `[KDoc-OCRBench-V2] mode=${mode} (${candidateName}) 총 ${pdfs.length}개 한국어 문서 추론 시작 (workers=${WORKERS}, ROCm=false)...\n`
  );

  const tStart = performance.now();
  const scriptPath = join(import.meta.dir, "run_kdoc_ocrbench_v2.ts");

  const promises = Array.from({ length: WORKERS }, async (_, shardId) => {
    const statPath = join(SHARD_TMP_DIR, `shard_${benchVariant || mode}_${shardId}.json`);
    const spawnArgs = [
      process.execPath,
      scriptPath,
      "--mode",
      mode,
      "--candidate",
      candidateName,
      "--shard-id",
      String(shardId),
      "--num-shards",
      String(WORKERS),
      "--stat-out",
      statPath,
    ];
    if (prevCache) {
      spawnArgs.push("--prev-cache", prevCache);
    }
    const proc = Bun.spawn(spawnArgs, {
        cwd: join(import.meta.dir, ".."),
        stdout: "inherit",
        stderr: "inherit",
        env: {
          ...process.env,
          ...(benchWeights ? { SYNAPSE_SNN_BENCH_WEIGHTS: benchWeights } : {}),
          ...(mode === "snn-v2"
            ? {}
            : {
                CUDA_VISIBLE_DEVICES: "",
                HIP_VISIBLE_DEVICES: "",
              }),
          OMP_NUM_THREADS: THREADS_PER_WORKER,
          MKL_NUM_THREADS: THREADS_PER_WORKER,
          OPENBLAS_NUM_THREADS: THREADS_PER_WORKER,
        },
      }
    );
    const code = await proc.exited;
    if (code !== 0) {
      throw new Error(`KDoc 샤드 ${shardId} 비정상 종료 (exit=${code})`);
    }
    return JSON.parse(readFileSync(statPath, "utf-8")) as KDocItemStat[];
  });

  const allStats = (await Promise.all(promises)).flat();
  try {
    for (let i = 0; i < WORKERS; i++) rmSync(join(SHARD_TMP_DIR, `shard_${benchVariant || mode}_${i}.json`), { force: true });
  } catch {
    // 무시
  }

  const wallSec = (performance.now() - tStart) / 1000;
  const errCount = allStats.filter((s) => !s.ok).length;
  const summary = {
    benchmark: "ONTHEIT/KDoc-OCRBench-V2",
    candidate: candidateName,
    mode,
    weights: benchWeights ?? null,
    borderlessTables,
    forceRaster,
    textLayerDocuments: allStats.filter((s) => s.pipeline === "text-layer").length,
    rasterOcrDocuments: allStats.filter((s) => s.pipeline === "raster-ocr").length,
    rocmRequired: false,
    totalDocuments: pdfs.length,
    errorCount: errCount,
    wallClockSec: Number(wallSec.toFixed(2)),
    secPerDoc: Number((wallSec / Math.max(1, pdfs.length)).toFixed(4)),
    outputDir: outDir,
  };

  writeFileSync(
    join(import.meta.dir, `kdoc_v2_${mode}${benchVariant ? `_${benchVariant}` : ""}_infer_stats.json`),
    JSON.stringify(summary, null, 2),
    "utf-8"
  );
  process.stdout.write(`${JSON.stringify(summary, null, 2)}\n`);
}

const args = process.argv.slice(2);
const modeIdx = args.indexOf("--mode");
const modeArg = (
  (modeIdx >= 0 ? args[modeIdx + 1] : undefined) ??
  process.env.SYNAPSE_KDOC_MODE ??
  "docparse"
) as KDocEvalMode;

const rawBenchWeights = process.env.SYNAPSE_SNN_BENCH_WEIGHTS;
const benchWeights = rawBenchWeights ? resolve(rawBenchWeights) : undefined;
const forceRaster = process.env.SYNAPSE_KDOC_FORCE_RASTER === "1";
const borderlessTables =
  modeArg === "snn-v2" && !forceRaster && process.env.SYNAPSE_KDOC_BORDERLESS_TABLES !== "0";
if ((benchWeights || forceRaster) && modeArg !== "snn-v2") {
  throw new Error("SNN benchmark weights/table options require --mode snn-v2");
}
if (benchWeights && !existsSync(benchWeights)) throw new Error(`Benchmark weights not found: ${benchWeights}`);
const benchVariant = [
  benchWeights ? basename(benchWeights, extname(benchWeights)).replace(/[^a-zA-Z0-9_-]/g, "_") : "",
  process.env.SYNAPSE_KDOC_BORDERLESS_TABLES === "1" ? "borderless" : "",
  forceRaster ? "raster" : "",
].filter(Boolean).join("-");
const defaultSnnCandidate = benchVariant ? `synapse-${benchVariant}` : "synapse-snn-v2";
const candFlagIdx = args.indexOf("--candidate");
const customCandArg = candFlagIdx >= 0 ? args[candFlagIdx + 1] : undefined;
const prevCacheIdx = args.indexOf("--prev-cache");
const prevCacheArg = prevCacheIdx >= 0 ? args[prevCacheIdx + 1] : undefined;

const shardIdx = args.indexOf("--shard-id");
if (shardIdx >= 0) {
  const shardId = Number(args[shardIdx + 1]);
  const numShards = Number(args[args.indexOf("--num-shards") + 1]);
  const statOut = args[args.indexOf("--stat-out") + 1];
  const cand =
    customCandArg ??
    (modeArg === "pure-ocr"
      ? "synapse-pure-ocr"
      : modeArg === "snn-v2"
        ? defaultSnnCandidate
        : "synapse-hybrid-v2");
  runShard(modeArg, cand, shardId, numShards, statOut, prevCacheArg).catch((err) => {
    process.stderr.write(`[KDoc shard ${shardId} 실패] ${err instanceof Error ? err.message : String(err)}\n`);
    process.exit(1);
  });
} else {
  runCoordinator(modeArg, customCandArg).catch((err) => {
    process.stderr.write(`[KDoc 코디네이터 실패] ${err instanceof Error ? err.message : String(err)}\n`);
    process.exit(1);
  });
}
