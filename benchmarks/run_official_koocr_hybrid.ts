/**
 * 공식 KoOCR-Bench v2.0c (schift-io/koocr-bench-v2) 877 공개 페이지
 * Stage 4.5 BioPhys x 20.18MB SNN x 88MB Server Det & AIHub 손글씨 하이브리드 추론 실행기
 *
 * - 외부 클라우드 API 호출 0회 ($0 비용, 100% 로컬 추론)
 * - ONNX 스레드 피닝(OMP_NUM_THREADS=2) + 독립 OS 자식 프로세스(Bun.spawn 샤딩) 병렬 처리
 */
import { existsSync, mkdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { cpus } from "node:os";
import { basename, extname, join, resolve } from "node:path";
import {
  SynapseSnnOcrEngine,
  SynapseSnnV2Engine,
  loadMarkdownWeightPack,
} from "../src/snnOcr";

const BENCH_DIR =
  process.env.KOOCR_BENCH_DIR ??
  "C:/Users/minse/.gemini/antigravity/scratch/koocr-bench-v2";
const KOOCR_MODE = process.env.SYNAPSE_KOOCR_MODE === "snn_v2" ? "snn_v2" : "biophys_hybrid";
const rawBenchWeights = process.env.SYNAPSE_SNN_BENCH_WEIGHTS;
const benchWeights = rawBenchWeights ? resolve(rawBenchWeights) : undefined;
if (benchWeights && KOOCR_MODE !== "snn_v2") throw new Error("Benchmark weights require SYNAPSE_KOOCR_MODE=snn_v2");
if (benchWeights && !existsSync(benchWeights)) throw new Error(`Benchmark weights not found: ${benchWeights}`);
const runTag = benchWeights ? `_${basename(benchWeights, extname(benchWeights)).replace(/[^a-zA-Z0-9_-]/g, "_")}` : "";
const MANIFEST_PATH = join(BENCH_DIR, "manifest.jsonl");
const PREDS_OUT_PATH =
  KOOCR_MODE === "snn_v2"
    ? join(BENCH_DIR, `preds_synapse_snn_v2${runTag}.jsonl`)
    : join(BENCH_DIR, "preds_synapse_snn.jsonl");
const STATS_OUT_PATH = join(
  import.meta.dir,
  KOOCR_MODE === "snn_v2"
    ? `official_koocr_v2_snnv2${runTag}_infer_stats.json`
    : "official_koocr_v2_infer_stats.json"
);
const SHARD_TMP_DIR = join(BENCH_DIR, `.tmp_shards_${KOOCR_MODE}${runTag}`);

const LOGICAL_CORES = cpus().length || 8;
const DEFAULT_WORKERS = Math.max(
  2,
  Math.min(
    Number(process.env.SYNAPSE_KOOCR_WORKERS ?? 6),
    Math.floor(LOGICAL_CORES * 0.75)
  )
);
const THREADS_PER_WORKER = String(
  Math.max(1, Math.min(2, Math.floor(LOGICAL_CORES / DEFAULT_WORKERS)))
);

interface ManifestRow {
  readonly idx: number;
  readonly id: string;
  readonly slice: string;
  readonly image: string;
}

interface ShardPageOutput {
  readonly idx: number;
  readonly id: string;
  readonly slice: string;
  readonly ok: boolean;
  readonly text: string;
  readonly elapsedSec: number;
  readonly vcgGrafted: number;
  readonly seqRescored: number;
  readonly twoColFixed: number;
  readonly snnProbes: number;
  readonly foreignRemoved: number;
  readonly error?: string;
}

function loadManifestTasks(sliceFilter?: ReadonlySet<string>): ManifestRow[] {
  if (!existsSync(MANIFEST_PATH)) {
    throw new Error(`공식 manifest.jsonl 파일을 찾을 수 없습니다: ${MANIFEST_PATH}`);
  }
  const rows = readFileSync(MANIFEST_PATH, "utf-8")
    .split(/\r?\n/)
    .filter((l) => l.trim().length > 0)
    .map((line, idx) => {
      const parsed = JSON.parse(line) as { id: string; slice?: string; image: string };
      const inferredSlice = parsed.slice ?? parsed.id.split("/")[0] ?? "unknown";
      return {
        idx,
        id: parsed.id,
        slice: inferredSlice,
        image: parsed.image,
      };
    });
  if (!sliceFilter || sliceFilter.size === 0) {
    return rows;
  }
  return rows.filter((r) => sliceFilter.has(r.slice) || sliceFilter.has(r.id.split("/")[0]));
}

async function runShardWorker(
  shardId: number,
  numShards: number,
  outFile: string,
  sliceFilter?: ReadonlySet<string>
): Promise<void> {
  const allTasks = loadManifestTasks(sliceFilter);
  const myTasks = allTasks.filter((_, pos) => pos % numShards === shardId);

  const defaultPackPath = join(
    import.meta.dir,
    "..",
    "native-ocr",
    "weights",
    "packs",
    "korean_default.weights.md"
  );
  const mdPack = existsSync(defaultPackPath) ? loadMarkdownWeightPack(defaultPackPath) : null;

  const hybridEngine =
    KOOCR_MODE === "biophys_hybrid"
      ? new SynapseSnnOcrEngine({
          hybridMode: "biophys_hybrid",
          koreanDocumentMode: true,
        })
      : null;
  const v2Engine =
    KOOCR_MODE === "snn_v2"
      ? new SynapseSnnV2Engine({
          koreanDocumentMode: true,
          earlyExit: false,
          maxThreads: 2,
          weightsPath: benchWeights,
          accelBackend:
            (process.env.SYNAPSE_SNN_ACCEL as "auto" | "cuda" | "rocm" | "wgpu" | "cpu") ??
            "auto",
          mdWeightPack: mdPack,
        })
      : null;

  const outputs: ShardPageOutput[] = [];
  for (let i = 0; i < myTasks.length; i++) {
    const row = myTasks[i];
    const t0 = performance.now();
    try {
      const imgPath = join(BENCH_DIR, row.image);
      const rawBytes = new Uint8Array(readFileSync(imgPath));
      const res = v2Engine
        ? await v2Engine.recognize(rawBytes)
        : await hybridEngine!.recognizePageHybrid(rawBytes);
      outputs.push({
        idx: row.idx,
        id: row.id,
        slice: row.slice,
        ok: true,
        text: res.fullText,
        elapsedSec: (performance.now() - t0) / 1000,
        vcgGrafted: res.vcgGraftedCount ?? 0,
        seqRescored: res.sequenceRescoredCount ?? 0,
        twoColFixed: res.twoColumnReordered ? 1 : 0,
        snnProbes: res.escalatedCount,
        foreignRemoved: res.foreignRemovedCount,
      });
    } catch (err) {
      outputs.push({
        idx: row.idx,
        id: row.id,
        slice: row.slice,
        ok: false,
        text: "",
        elapsedSec: (performance.now() - t0) / 1000,
        vcgGrafted: 0,
        seqRescored: 0,
        twoColFixed: 0,
        snnProbes: 0,
        foreignRemoved: 0,
        error: err instanceof Error ? err.message : String(err),
      });
    }

    if ((i + 1) % 15 === 0 || i + 1 === myTasks.length) {
      process.stdout.write(`[shard ${shardId}] ${i + 1}/${myTasks.length}\n`);
    }
  }

  writeFileSync(outFile, JSON.stringify(outputs), "utf-8");
}

async function runCoordinator(sliceCsv?: string): Promise<void> {
  const sliceFilter = sliceCsv
    ? new Set(
        sliceCsv
          .split(",")
          .map((s) => s.trim())
          .filter(Boolean)
      )
    : undefined;
  const allManifest = loadManifestTasks();
  const tasks = loadManifestTasks(sliceFilter);
  const total = tasks.length;

  mkdirSync(SHARD_TMP_DIR, { recursive: true });
  process.stdout.write(
    `[KoOCR-Bench v2 Stage 6 ROCm-Free CPU] 총 ${total}/${allManifest.length}페이지 추론 시작 (processes=${DEFAULT_WORKERS}, threadsPerWorker=${THREADS_PER_WORKER})...\n`
  );

  const tStart = performance.now();
  const scriptPath = join(import.meta.dir, "run_official_koocr_hybrid.ts");

  const shardPromises = Array.from({ length: DEFAULT_WORKERS }, async (_, shardId) => {
    const shardOutPath = join(SHARD_TMP_DIR, `shard_${shardId}.json`);
    const spawnArgs = [
      process.execPath,
      "run",
      scriptPath,
      "--shard-id",
      String(shardId),
      "--num-shards",
      String(DEFAULT_WORKERS),
      "--shard-out",
      shardOutPath,
    ];
    if (sliceCsv) {
      spawnArgs.push("--slices", sliceCsv);
    }
    const proc = Bun.spawn(spawnArgs, {
        cwd: join(import.meta.dir, ".."),
        stdout: "inherit",
        stderr: "inherit",
        env: {
          ...process.env,
          ...(benchWeights ? { SYNAPSE_SNN_BENCH_WEIGHTS: benchWeights } : {}),
          OMP_NUM_THREADS: THREADS_PER_WORKER,
          MKL_NUM_THREADS: THREADS_PER_WORKER,
          OPENBLAS_NUM_THREADS: THREADS_PER_WORKER,
        },
      }
    );
    const exitCode = await proc.exited;
    if (exitCode !== 0) {
      throw new Error(`샤드 워커 ${shardId}가 비정상 종료되었습니다 (exit=${exitCode})`);
    }
    return JSON.parse(readFileSync(shardOutPath, "utf-8")) as ShardPageOutput[];
  });

  const shardArrays = await Promise.all(shardPromises);
  const merged = shardArrays.flat().sort((a, b) => a.idx - b.idx);

  try {
    rmSync(SHARD_TMP_DIR, { recursive: true, force: true });
  } catch {
    // 임시 디렉터리 삭제 실패 무시
  }

  const wallSec = (performance.now() - tStart) / 1000;
  const errors: Array<{ id: string; slice: string; error?: string }> = [];
  let totalVcgGrafted = 0;
  let totalSeqRescored = 0;
  let totalTwoColFixed = 0;
  let totalSnnProbes = 0;
  let totalForeignRemoved = 0;
  let sumSingleSec = 0;

  const existingMap = new Map<string, string>();
  if (sliceFilter && existsSync(PREDS_OUT_PATH)) {
    for (const ln of readFileSync(PREDS_OUT_PATH, "utf-8").split(/\r?\n/)) {
      if (!ln.trim()) continue;
      const obj = JSON.parse(ln) as { id: string; text: string };
      existingMap.set(obj.id, obj.text);
    }
  }
  for (const r of merged) {
    sumSingleSec += r.elapsedSec;
    totalVcgGrafted += r.vcgGrafted;
    totalSeqRescored += r.seqRescored;
    totalTwoColFixed += r.twoColFixed;
    totalSnnProbes += r.snnProbes;
    totalForeignRemoved += r.foreignRemoved;
    if (!r.ok) {
      errors.push({ id: r.id, slice: r.slice, error: r.error });
    }
    existingMap.set(r.id, r.text);
  }

  const jsonlLines: string[] = sliceFilter
    ? allManifest.map((m) => JSON.stringify({ id: m.id, text: existingMap.get(m.id) ?? "" }))
    : merged.map((r) => JSON.stringify({ id: r.id, text: r.text }));

  writeFileSync(PREDS_OUT_PATH, jsonlLines.join("\n") + "\n", "utf-8");

  const stats = {
    mode: KOOCR_MODE,
    weights: benchWeights ?? null,
    rocmRequired: false,
    evaluatedPages: merged.length,
    totalPages: allManifest.length,
    workers: DEFAULT_WORKERS,
    threadsPerWorker: Number(THREADS_PER_WORKER),
    errorCount: errors.length,
    errorsSample: errors.slice(0, 10),
    wallClockSec: Number(wallSec.toFixed(2)),
    meanWallSecPerPage: Number((wallSec / Math.max(1, merged.length)).toFixed(4)),
    meanSingleWorkerSecPerPage: Number((sumSingleSec / Math.max(1, merged.length)).toFixed(4)),
    totalSnnLeftBrainProbes: totalSnnProbes,
    totalVcgSymbolAndNumericGrafts: totalVcgGrafted,
    totalBioPhysQ12CharCorrections: totalSeqRescored,
    totalTwoColumnPagesReordered: totalTwoColFixed,
    totalForeignRemoved: totalForeignRemoved,
    predsPath: PREDS_OUT_PATH,
  };

  writeFileSync(STATS_OUT_PATH, JSON.stringify(stats, null, 2), "utf-8");
  process.stdout.write(JSON.stringify(stats, null, 2) + "\n");
}

const args = process.argv.slice(2);
const slicesFlagIdx = args.indexOf("--slices");
const sliceCsvArg =
  (slicesFlagIdx >= 0 ? args[slicesFlagIdx + 1] : undefined) ??
  process.env.SYNAPSE_KOOCR_SLICES;
const shardIdxFlag = args.indexOf("--shard-id");
if (shardIdxFlag >= 0) {
  const shardId = Number(args[shardIdxFlag + 1]);
  const numShards = Number(args[args.indexOf("--num-shards") + 1]);
  const outFile = args[args.indexOf("--shard-out") + 1];
  const filterSet = sliceCsvArg
    ? new Set(
        sliceCsvArg
          .split(",")
          .map((s) => s.trim())
          .filter(Boolean)
      )
    : undefined;
  runShardWorker(shardId, numShards, outFile, filterSet).catch((err) => {
    process.stderr.write(
      `[Shard ${shardId} 오류] ${err instanceof Error ? err.stack ?? err.message : String(err)}\n`
    );
    process.exit(1);
  });
} else {
  runCoordinator(sliceCsvArg).catch((err) => {
    process.stderr.write(
      `[KoOCR-Bench Hybrid 오류] ${err instanceof Error ? err.stack ?? err.message : String(err)}\n`
    );
    process.exit(1);
  });
}
