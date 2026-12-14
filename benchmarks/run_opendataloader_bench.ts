/**
 * 글로벌 표준 문서 파싱 벤치마크 `OpenDataLoader-Bench` (200 PDFs) 공식 추론 실행기
 *
 * - 외부 클라우드 API / Qwen 호출 0회 ($0 비용, ROCm 불필요 순수 CPU 로컬 추론)
 * - 출력 경로: `opendataloader-bench/prediction/synapse-hybrid/markdown/<doc_id>.md` 및 `summary.json`
 * - 채점: 원본 무수정 `opendataloader-bench/src/evaluator.py --engine synapse-hybrid`
 */
import { existsSync, mkdirSync, readdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { cpus } from "node:os";
import { basename, extname, join } from "node:path";
import { SynapseSnnOcrEngine, SynapseSnnV2Engine } from "../src/snnOcr";

const ODL_BENCH_DIR =
  process.env.ODL_BENCH_DIR ??
  "C:/Users/minse/.gemini/antigravity/scratch/opendataloader-bench";
const PDFS_DIR = join(ODL_BENCH_DIR, "pdfs");
const BENCH_MODE = process.env.SYNAPSE_BENCH_MODE === "snn_v2" ? "snn_v2" : "biophys_hybrid";
const ENGINE_NAME = BENCH_MODE === "snn_v2" ? "synapse-snn-v2" : "synapse-hybrid";
const PRED_ENGINE_DIR = join(ODL_BENCH_DIR, "prediction", ENGINE_NAME);
const PRED_MD_DIR = join(PRED_ENGINE_DIR, "markdown");
const SHARD_TMP_DIR = join(ODL_BENCH_DIR, `.tmp_synapse_shards_${ENGINE_NAME}`);

const LOGICAL_CORES = cpus().length || 8;
const WORKERS = Math.max(
  2,
  Math.min(Number(process.env.SYNAPSE_BENCH_WORKERS ?? 8), Math.floor(LOGICAL_CORES * 0.75))
);
const THREADS_PER_WORKER = String(Math.max(1, Math.min(2, Math.floor(LOGICAL_CORES / WORKERS))));

interface ShardItemStat {
  readonly docId: string;
  readonly ok: boolean;
  readonly elapsedSec: number;
  readonly chars: number;
  readonly error?: string;
}

function listPdfFiles(): string[] {
  if (!existsSync(PDFS_DIR)) {
    throw new Error(`OpenDataLoader-Bench pdfs 디렉터리를 찾을 수 없습니다: ${PDFS_DIR}`);
  }
  return readdirSync(PDFS_DIR)
    .filter((f) => f.toLowerCase().endsWith(".pdf"))
    .sort();
}

async function runShard(shardId: number, numShards: number, statOutPath: string): Promise<void> {
  const allPdfs = listPdfFiles();
  const myPdfs = allPdfs.filter((_, idx) => idx % numShards === shardId);

  mkdirSync(PRED_MD_DIR, { recursive: true });
  const hybridEngine =
    BENCH_MODE === "biophys_hybrid"
      ? new SynapseSnnOcrEngine({
          hybridMode: "biophys_hybrid",
          koreanDocumentMode: false,
          removeHeaderFooter: true,
          htmlTables: false,
          plainMarkdown: true,
        })
      : null;
  const v2Engine =
    BENCH_MODE === "snn_v2"
      ? new SynapseSnnV2Engine({
          koreanDocumentMode: false,
          removeHeaderFooter: true,
          htmlTables: false,
          plainMarkdown: true,
          earlyExit: true,
          maxThreads: 2,
        })
      : null;

  const stats: ShardItemStat[] = [];
  for (let i = 0; i < myPdfs.length; i++) {
    const file = myPdfs[i];
    const docId = basename(file, extname(file));
    const pdfPath = join(PDFS_DIR, file);
    const outMdPath = join(PRED_MD_DIR, `${docId}.md`);
    const t0 = performance.now();

    try {
      const pdfBytes = new Uint8Array(readFileSync(pdfPath));
      const res = v2Engine
        ? await v2Engine.recognize(pdfBytes)
        : await hybridEngine!.recognizePageHybrid(pdfBytes);
      writeFileSync(outMdPath, res.fullText ?? "", "utf-8");
      stats.push({
        docId,
        ok: true,
        elapsedSec: (performance.now() - t0) / 1000,
        chars: (res.fullText ?? "").length,
      });
    } catch (err) {
      writeFileSync(outMdPath, "", "utf-8");
      stats.push({
        docId,
        ok: false,
        elapsedSec: (performance.now() - t0) / 1000,
        chars: 0,
        error: err instanceof Error ? err.message : String(err),
      });
    }

    if ((i + 1) % 10 === 0 || i + 1 === myPdfs.length) {
      process.stdout.write(`[ODL shard ${shardId}] ${i + 1}/${myPdfs.length}\n`);
    }
  }

  writeFileSync(statOutPath, JSON.stringify(stats), "utf-8");
}

async function runCoordinator(): Promise<void> {
  const pdfs = listPdfFiles();
  mkdirSync(PRED_MD_DIR, { recursive: true });
  mkdirSync(SHARD_TMP_DIR, { recursive: true });

  process.stdout.write(
    `[OpenDataLoader-Bench] 총 ${pdfs.length}개 PDF 파싱 시작 (workers=${WORKERS}, ROCm=false)...\n`
  );

  const tStart = performance.now();
  const scriptPath = join(import.meta.dir, "run_opendataloader_bench.ts");

  const promises = Array.from({ length: WORKERS }, async (_, shardId) => {
    const statPath = join(SHARD_TMP_DIR, `shard_${shardId}.json`);
    const proc = Bun.spawn(
      [
        process.execPath,
        scriptPath,
        "--shard-id",
        String(shardId),
        "--num-shards",
        String(WORKERS),
        "--stat-out",
        statPath,
      ],
      {
        cwd: join(import.meta.dir, ".."),
        stdout: "inherit",
        stderr: "inherit",
        env: {
          ...process.env,
          CUDA_VISIBLE_DEVICES: "",
          HIP_VISIBLE_DEVICES: "",
          OMP_NUM_THREADS: THREADS_PER_WORKER,
          MKL_NUM_THREADS: THREADS_PER_WORKER,
          OPENBLAS_NUM_THREADS: THREADS_PER_WORKER,
        },
      }
    );
    const code = await proc.exited;
    if (code !== 0) {
      throw new Error(`ODL 샤드 ${shardId} 비정상 종료 (exit=${code})`);
    }
    return JSON.parse(readFileSync(statPath, "utf-8")) as ShardItemStat[];
  });

  const allStats = (await Promise.all(promises)).flat();
  try {
    rmSync(SHARD_TMP_DIR, { recursive: true, force: true });
  } catch {
    // 무시
  }

  const wallSec = (performance.now() - tStart) / 1000;
  const errCount = allStats.filter((s) => !s.ok).length;

  const summary = {
    engine_name: ENGINE_NAME,
    engine_version: "0.7.0-rocm-free-cpu",
    processor: `Pure-CPU (${LOGICAL_CORES} logical cores, 0% ROCm)`,
    document_count: pdfs.length,
    total_elapsed: Number(wallSec.toFixed(4)),
    elapsed_per_doc: Number((wallSec / Math.max(1, pdfs.length)).toFixed(4)),
    error_count: errCount,
    date: new Date().toISOString().slice(0, 10),
  };

  writeFileSync(join(PRED_ENGINE_DIR, "summary.json"), JSON.stringify(summary, null, 2), "utf-8");
  process.stdout.write(`${JSON.stringify(summary, null, 2)}\n`);
}

const args = process.argv.slice(2);
const shardIdx = args.indexOf("--shard-id");
if (shardIdx >= 0) {
  const shardId = Number(args[shardIdx + 1]);
  const numShards = Number(args[args.indexOf("--num-shards") + 1]);
  const statOut = args[args.indexOf("--stat-out") + 1];
  runShard(shardId, numShards, statOut).catch((err) => {
    process.stderr.write(`[ODL shard ${shardId} 실패] ${err instanceof Error ? err.message : String(err)}\n`);
    process.exit(1);
  });
} else {
  runCoordinator().catch((err) => {
    process.stderr.write(`[ODL 코디네이터 실패] ${err instanceof Error ? err.message : String(err)}\n`);
    process.exit(1);
  });
}
