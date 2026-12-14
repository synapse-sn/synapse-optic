#!/usr/bin/env python3
"""
AI-Hub 공개 한국어 손글씨 문장 데이터셋 (`jeina/korean_ocr_public_2`, `13.한국어글자체/01.손글씨`)
D 드라이브 전용 스트리밍 다운로더 및 무누출(Zero-Leakage) H=48 학습 매니페스트 빌더
- 저장 위치: D:\\synapse\\optic\\runs\\aihub_handwriting\\
- C 드라이브 캐시 미사용, D 드라이브 여유 공간 실시간 검사
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import sys
import time
import urllib.parse
import urllib.request
import zipfile

from PIL import Image

from model_spike_jamo import load_vocab, text_to_jamo_ids
from stream_pack_v6 import OPTIC_ROOT, check_d_drive_budget
from verify_zero_leakage import BenchmarkBlocklist

REPO_BASE = "https://huggingface.co/datasets/jeina/korean_ocr_public_2/resolve/main"
SUBDIR_PATH = "13.한국어글자체/01.손글씨"
FILES_TO_FETCH = [
    ("handwriting_data_info_clean.json", 280_700_000),
    ("01_handwriting_sentence_images.zip", 1_240_800_000),
]

OUT_ROOT = OPTIC_ROOT / "runs" / "aihub_handwriting"
CROPS_DIR = OUT_ROOT / "crops"
MANIFEST_OUT = OUT_ROOT / "manifest_aihub_hw.jsonl"
MAX_SAMPLES = 26000


def download_with_resume(filename: str, dst: Path) -> None:
    url = f"{REPO_BASE}/{urllib.parse.quote(SUBDIR_PATH + '/' + filename)}"
    existing = dst.stat().st_size if dst.exists() else 0
    headers = {"User-Agent": "SynapseOpticTrainer/1.0"}
    if existing > 0:
        headers["Range"] = f"bytes={existing}-"

    req = urllib.request.Request(url, headers=headers)
    try:
        resp = urllib.request.urlopen(req, timeout=60)
    except urllib.error.HTTPError as e:
        if e.code == 416 and existing > 0:
            print(f"[Download] 이미 완료됨: {dst.name} ({existing / (1024*1024):.1f} MiB)", flush=True)
            return
        raise

    status = getattr(resp, "status", 200)
    mode = "ab" if (existing > 0 and status == 206) else "wb"
    written = existing if mode == "ab" else 0
    total_rem = int(resp.headers.get("Content-Length", "0") or "0")
    total_all = written + total_rem if total_rem > 0 else 0
    t0 = time.time()
    last_log = t0

    with resp, dst.open(mode) as f:
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            f.write(chunk)
            written += len(chunk)
            now = time.time()
            if now - last_log >= 10.0:
                mb = written / (1024 * 1024)
                tot_mb = total_all / (1024 * 1024) if total_all else 0.0
                spd = (written - existing) / max(0.1, now - t0) / (1024 * 1024)
                print(f"[Download] {filename}: {mb:.1f}/{tot_mb:.1f} MiB ({spd:.1f} MiB/s)", flush=True)
                last_log = now
    print(f"[Download] 완료: {filename} ({written / (1024*1024):.1f} MiB)", flush=True)


def build_manifest(json_path: Path, zip_path: Path) -> None:
    vocab = load_vocab()
    known_chars = set(vocab["otherChars"]) | set(vocab["choseong"]) | set(vocab["jungseong"])
    blocklist = BenchmarkBlocklist()
    blocklist.index_koocr(Path("C:/Users/minse/.gemini/antigravity/scratch/koocr-bench-v2"))

    print(f"[Parse] 어노테이션 JSON 파싱 중: {json_path.name}...", flush=True)
    data = json.loads(json_path.read_text(encoding="utf-8"))
    id_to_file = {}
    for im in data.get("images", []):
        iid = im.get("id")
        fn = im.get("file_name")
        if iid is not None and fn:
            id_to_file[iid] = str(fn)

    file_to_text = {}
    for ann in data.get("annotations", []):
        iid = ann.get("image_id")
        txt = str(ann.get("text", "")).strip()
        if not txt or iid not in id_to_file:
            continue
        if len(txt) < 2 or len(txt) > 64:
            continue
        if not all((ch in known_chars or 0xAC00 <= ord(ch) <= 0xD7A3) for ch in txt):
            continue
        ids = text_to_jamo_ids(txt, vocab)
        if not ids:
            continue
        fn = id_to_file[iid]
        file_to_text[Path(fn).name] = txt

    print(f"[Parse] 유효 문장 레이블={len(file_to_text):,}건 | ZIP 매칭 및 무누출 추출 시작...", flush=True)
    CROPS_DIR.mkdir(parents=True, exist_ok=True)
    rng = random.Random(20261214)

    candidates = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            bname = Path(info.filename).name
            if bname in file_to_text:
                candidates.append((info.filename, bname, file_to_text[bname]))

    rng.shuffle(candidates)
    selected = candidates[:MAX_SAMPLES]
    print(f"[Extract] ZIP 내 매칭={len(candidates):,}건 -> 최대 {len(selected):,}건 추출", flush=True)

    rows = []
    violations = 0
    with zipfile.ZipFile(zip_path, "r") as zf:
        for idx, (zname, bname, text) in enumerate(selected, 1):
            raw = zf.read(zname)
            sha = hashlib.sha256(raw).hexdigest()
            if sha in blocklist.sha256_set:
                violations += 1
                continue
            dst_img = CROPS_DIR / bname
            if not dst_img.exists():
                dst_img.write_bytes(raw)
            split = "val" if (idx % 12 == 0 and len(rows) < 24000) else "train"
            rows.append(
                {
                    "image": f"crops/{bname}",
                    "text": text,
                    "domain": "handwriting",
                    "split": split,
                    "source_id": f"aihub_hw_sent/{bname}",
                }
            )
            if idx % 5000 == 0 or idx == len(selected):
                print(f"[Extract] {idx}/{len(selected)} 추출 완료 (위반={violations})", flush=True)

    with MANIFEST_OUT.open("w", encoding="utf-8") as mf:
        for r in rows:
            mf.write(json.dumps(r, ensure_ascii=False) + "\n")

    train_n = sum(1 for r in rows if r["split"] == "train")
    val_n = sum(1 for r in rows if r["split"] == "val")
    print(
        f"[Done] AI-Hub 실사 손글씨 매니페스트 완료: total={len(rows)} (train={train_n}, val={val_n}), zeroLeakageViolations={violations}",
        flush=True,
    )


def main() -> None:
    budget = check_d_drive_budget()
    if budget["freeGb"] < 20.0:
        raise RuntimeError(f"D 드라이브 여유 공간 부족: {budget['freeGb']} GB")
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    for fname, _ in FILES_TO_FETCH:
        download_with_resume(fname, OUT_ROOT / fname)
    build_manifest(OUT_ROOT / FILES_TO_FETCH[0][0], OUT_ROOT / FILES_TO_FETCH[1][0])


if __name__ == "__main__":
    main()
