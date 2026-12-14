"""
Windows 멀티프로세스(spawn) 기반 공식 KoOCR-Bench v1.3r 채점 실행 래퍼
- 원본 scorer/koocr_score_v13r.py의 채점 함수(score_one)를 단 1줄도 변형하지 않고 그대로 임포트해
  Windows spawn 멀티코어(8워커)로 병렬 실행합니다.
"""
import collections
import concurrent.futures
import json
import os
import sys

BENCH_DIR = r"C:\Users\minse\.gemini\antigravity\scratch\koocr-bench-v2"
SCORER_DIR = os.path.join(BENCH_DIR, "scorer")
ODLB_DIR = os.path.join(SCORER_DIR, "odlb_src")

_MOD = None


def _init_worker():
    global _MOD
    os.chdir(BENCH_DIR)
    os.environ["ODLB_SRC"] = ODLB_DIR
    if ODLB_DIR not in sys.path:
        sys.path.insert(0, ODLB_DIR)
    if SCORER_DIR not in sys.path:
        sys.path.insert(0, SCORER_DIR)

    # koocr_score_v13r.py 최하단 top-level 실행부(line 466+)만 건너뛰고 상단 공식 함수들을 그대로 컴파일 로드
    src_path = os.path.join(SCORER_DIR, "koocr_score_v13r.py")
    with open(src_path, "r", encoding="utf-8") as f:
        src = f.read()
    cut = src.index("\nimport multiprocessing as _mp")
    ns = {"__file__": src_path, "__name__": "koocr_score_v13r_mod"}
    sys.argv = ["koocr_score_v13r.py", "manifest.jsonl", "--tier", "full"]
    exec(compile(src[:cut], src_path, "exec"), ns)
    _MOD = ns


def _eval_job(job):
    return _MOD["score_one"](job)


def main():
    os.chdir(BENCH_DIR)
    spec = sys.argv[1] if len(sys.argv) > 1 else "SynapseHybrid=preds_synapse_snn.jsonl"
    eng, pred_path = spec.split("=", 1)

    manifest = []
    with open("manifest.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if "full" in r["tier"]:
                manifest.append(r)

    preds = {}
    with open(pred_path, "r", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            preds[d["id"]] = d.get("text") or ""

    jobs = [(eng, r, preds.get(r["id"])) for r in manifest]
    res = collections.defaultdict(lambda: collections.defaultdict(list))

    workers = min(8, os.cpu_count() or 4)
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=workers, initializer=_init_worker
    ) as ex:
        for eng_out, sl, s_dict, _pid in ex.map(_eval_job, jobs, chunksize=4):
            for k, v in s_dict.items():
                res[(eng_out, sl)][k] += v

    print("tier=full")
    for (eng_k, sl), s_dict in sorted(res.items(), key=lambda x: (x[0][1], x[0][0])):
        parts = [
            f"{k} {sum(v) / len(v):.4f}"
            for k, v in s_dict.items()
            if k != "missing" and v
        ]
        n_cnt = max(
            (len(v) for k, v in s_dict.items() if k != "missing"), default=0
        )
        print(
            f"{sl:14s} {eng_k:10s} n={n_cnt:4d} missing={len(s_dict['missing'])} "
            + " ".join(parts)
        )


if __name__ == "__main__":
    main()
