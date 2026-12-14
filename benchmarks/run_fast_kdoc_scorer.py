"""
Windows 멀티프로세스(spawn) 기반 KDoc-OCRBench-V2 (olmOCR-Bench 규격 57,046 테스트) 고속 채점기
- 원본 `olmocr.bench.tests`의 `load_tests`, `BaselineTest`, `test.run(md_content)` 및
  `olmocr.bench.utils.calculate_bootstrap_ci`를 단 1줄도 수정하지 않고 그대로 호출하며,
  Python GIL 병목이 있던 ThreadPoolExecutor 대신 8-프로세스 ProcessPoolExecutor로 병렬 실행합니다.
"""
import collections
import concurrent.futures
import glob
import os
import sys

OLMOCR_ROOT = r"C:\Users\minse\.gemini\antigravity\scratch\olmocr"
if OLMOCR_ROOT not in sys.path:
    sys.path.insert(0, OLMOCR_ROOT)

from pypdf import PdfReader
from olmocr.bench.tests import BaselineTest, load_tests
from olmocr.bench.utils import calculate_bootstrap_ci

_CAND_DIR = ""
_TESTS_BY_PDF = {}


def _init_worker(cand_dir: str):
    global _CAND_DIR
    _CAND_DIR = cand_dir


def _score_pdf_batch(item):
    pdf_name, serialized_tests = item
    stem = os.path.splitext(pdf_name)[0]
    md_path = os.path.join(_CAND_DIR, f"{stem}_pg1_repeat1.md")
    if not os.path.exists(md_path):
        return [(src_jsonl, t.type, 0.0) for src_jsonl, t in serialized_tests]

    with open(md_path, "r", encoding="utf-8") as f:
        md_content = f.read()

    out = []
    for src_jsonl, test_obj in serialized_tests:
        try:
            passed, _ = test_obj.run(md_content)
            out.append((src_jsonl, test_obj.type, 1.0 if passed else 0.0))
        except Exception:
            out.append((src_jsonl, test_obj.type, 0.0))
    return out


def main():
    bench_dir = sys.argv[1] if len(sys.argv) > 1 else r"C:\Users\minse\.gemini\antigravity\scratch\KDoc-OCRBench-V2"
    candidate = sys.argv[2] if len(sys.argv) > 2 else "synapse-hybrid"
    cand_dir = os.path.join(bench_dir, candidate)
    pdf_dir = os.path.join(bench_dir, "pdfs")

    pdf_basenames = sorted(
        os.path.relpath(p, pdf_dir)
        for p in glob.glob(os.path.join(pdf_dir, "**/*.pdf"), recursive=True)
    )
    jsonl_files = sorted(glob.glob(os.path.join(bench_dir, "*.jsonl")))

    by_pdf = collections.defaultdict(list)
    total_loaded = 0
    for jp in jsonl_files:
        jb = os.path.basename(jp)
        tests = load_tests(jp)
        for t in tests:
            by_pdf[t.pdf].append((jb, t))
            total_loaded += 1

    for pdf in pdf_basenames:
        if not any(t.type == "baseline" for _, t in by_pdf[pdf]):
            bt = BaselineTest(id=f"{pdf}_baseline", pdf=pdf, page=1, type="baseline")
            by_pdf[pdf].append(("baseline", bt))
            total_loaded += 1

    jobs = [(pdf, by_pdf[pdf]) for pdf in pdf_basenames]
    jsonl_results = collections.defaultdict(lambda: {"total": 0, "passed": 0, "scores": []})
    type_scores = collections.defaultdict(list)

    workers = min(8, os.cpu_count() or 4)
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=workers, initializer=_init_worker, initargs=(cand_dir,)
    ) as ex:
        for pdf_out in ex.map(_score_pdf_batch, jobs, chunksize=8):
            for jb, ttype, sc in pdf_out:
                jsonl_results[jb]["total"] += 1
                if sc > 0.5:
                    jsonl_results[jb]["passed"] += 1
                jsonl_results[jb]["scores"].append(sc)
                type_scores[ttype].append(sc)

    jsonl_scores = []
    splits = []
    rates = []
    for jb in sorted(jsonl_results.keys()):
        r = jsonl_results[jb]
        if r["scores"]:
            splits.append(len(r["scores"]))
            jsonl_scores.extend(r["scores"])
            rates.append(r["passed"] / r["total"])

    overall = sum(rates) / len(rates) if rates else 0.0
    ci = calculate_bootstrap_ci(jsonl_scores, n_bootstrap=1000, ci_level=0.95, splits=splits)
    half_w = ((ci[1] - ci[0]) / 2.0) * 100.0

    print("=" * 60)
    print(f"{candidate:20s} : Average Score: {overall * 100:0.1f}% ± {half_w:0.1f}% (over {total_loaded} tests)")
    for ttype in sorted(type_scores.keys()):
        arr = type_scores[ttype]
        print(f"    {ttype:8s}: {sum(arr)/len(arr)*100:0.1f}% ({int(sum(arr))}/{len(arr)} tests)")
    print("\n    Results by JSONL file:")
    for jb in sorted(jsonl_results.keys()):
        r = jsonl_results[jb]
        print(f"        {jb:30s}: {r['passed']/r['total']*100:0.1f}% ({r['passed']}/{r['total']} tests)")


if __name__ == "__main__":
    main()
