#!/usr/bin/env bun
/**
 * Synapse Optic 단독 실행 파일(`optic-ocr.exe`) 빌더
 * - 1단계: `Bun.build` + 플러그인으로 `kordoc` 내부의 동적 `createRequire`("cfb") 호출과
 *          `hayro-pdf.wasm` 파일 로드를 인라인 치환해 단일 번들로 결합
 * - 2단계: `bun build --compile`로 `optic-ocr.exe` 생성 (node_modules 없이 HWP/HWPX/PDF/Office/이미지 전 형식 지원)
 */
import { existsSync, readFileSync, rmSync } from "node:fs";
import { dirname, join } from "node:path";
import type { BunPlugin } from "bun";

const inlineKordocAssetsPlugin: BunPlugin = {
  name: "inline-kordoc-assets",
  setup(build) {
    build.onLoad({ filter: /[\\/]kordoc[\\/]dist[\\/].*\.js$/ }, (args) => {
      let contents = readFileSync(args.path, "utf-8");
      if (contents.includes('"cfb"')) {
        contents = contents.replace(/\brequire\d+\(\s*"cfb"\s*\)/g, 'require("cfb")');
      }
      if (contents.includes("./hayro-pdf.wasm")) {
        const wasmPath = join(dirname(args.path), "hayro-pdf.wasm");
        if (existsSync(wasmPath)) {
          const b64 = readFileSync(wasmPath).toString("base64");
          contents = contents.replace(
            /async function wasmBytes\(\)\s*\{[\s\S]*?return res\.arrayBuffer\(\);\s*\}/,
            `async function wasmBytes() { return Buffer.from("${b64}", "base64"); }`
          );
        }
      }
      return { contents, loader: "js" };
    });
  },
};

const tmpBundle = "dist/_cli_standalone.js";
const outFile = process.platform === "win32" ? "optic-ocr.exe" : "optic-ocr";

const bundleRes = await Bun.build({
  entrypoints: ["cli.ts"],
  outdir: "dist",
  naming: "_cli_standalone.js",
  target: "bun",
  external: ["onnxruntime-node", "sharp"],
  plugins: [inlineKordocAssetsPlugin],
});

if (!bundleRes.success) {
  for (const log of bundleRes.logs) {
    process.stderr.write(`${log.message}\n`);
  }
  process.exit(1);
}

try {
  const proc = Bun.spawnSync(
    [
      "bun",
      "build",
      "--compile",
      tmpBundle,
      "--outfile",
      outFile,
      "--external",
      "onnxruntime-node",
      "--external",
      "sharp",
    ],
    { stdout: "inherit", stderr: "inherit" }
  );
  if (proc.exitCode !== 0) {
    process.exit(proc.exitCode ?? 1);
  }
  process.stdout.write(`[build:cli] 단독 실행 파일 빌드 완료: ${outFile} (kordoc + cfb + hayro-pdf.wasm 내장)\n`);
} finally {
  rmSync(tmpBundle, { force: true });
}
