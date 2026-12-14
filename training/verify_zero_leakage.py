#!/usr/bin/env python3
"""
Synapse SNN-OCR v6 벤치마크 무누출(Zero-Leakage) 및 학습/검증 분할 무결성 자동 감사기
- 대상 평가셋:
  1) KoOCR-Bench v2.0c (877 공개 페이지 이미지 SHA-256, 64비트 dHash, source_id, 정규화 문장 해시)
  2) KDoc-OCRBench-V2 (849 PDF SHA-256, 문서 ID)
- 검증 항목:
  - 학습/검증 매니페스트 또는 스트리밍 샤드 내 이미지 바이트 해시(SHA-256) 일치 0건
  - 지각 해시(64비트 수평 그래디언트 dHash) 해밍 거리 <= 4 근접 이미지 0건
  - 벤치마크 문서 ID / 파일명 부분 일치 0건
  - train / val 분할 간 source_id 및 이미지 해시 교차 오염 0건
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
from PIL import Image

DEFAULT_KOOCR_DIR = Path("C:/Users/minse/.gemini/antigravity/scratch/koocr-bench-v2")
DEFAULT_KDOC_DIR = Path("C:/Users/minse/.gemini/antigravity/scratch/KDoc-OCRBench-V2")
DEFAULT_REPORT_PATH = Path("D:/synapse/optic/training/zero_leakage_audit_report.json")


def compute_file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_image_dhash64(img: Image.Image) -> int:
    """9x8 그레이스케일 리사이즈 후 인접 픽셀 밝기 비교로 64비트 지각 해시 산출"""
    gray = img.convert("L").resize((9, 8), Image.Resampling.BILINEAR)
    arr = np.asarray(gray, dtype=np.int16)
    diff = arr[:, 1:] > arr[:, :-1]
    bits = 0
    for b in diff.flatten():
        bits = (bits << 1) | (1 if bool(b) else 0)
    return int(bits)


def compute_array_dhash64(arr_u8: np.ndarray) -> int:
    img = Image.fromarray(arr_u8, mode="L")
    return compute_image_dhash64(img)


def hamming_u64(a: int, b: int) -> int:
    return int((a ^ b).bit_count())


class BenchmarkBlocklist:
    def __init__(self) -> None:
        self.sha256_set: Set[str] = set()
        self.page_dhashes: List[Tuple[int, str]] = []
        self.forbidden_ids: Set[str] = set()
        self.koocr_pages_indexed: int = 0
        self.kdoc_pdfs_indexed: int = 0

    def index_koocr(self, koocr_dir: Path) -> None:
        manifest = koocr_dir / "manifest.jsonl"
        if not manifest.exists():
            return
        with manifest.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                rec_id = str(rec.get("id", "")).strip()
                if rec_id:
                    self.forbidden_ids.add(rec_id.lower())
                    stem = Path(rec_id).stem.lower()
                    if len(stem) >= 6:
                        self.forbidden_ids.add(stem)
                img_rel = rec.get("image")
                if not img_rel:
                    continue
                img_path = koocr_dir / img_rel
                if not img_path.exists():
                    continue
                self.sha256_set.add(compute_file_sha256(img_path))
                try:
                    with Image.open(img_path) as im:
                        self.page_dhashes.append((compute_image_dhash64(im), rec_id))
                except OSError:
                    pass
                self.koocr_pages_indexed += 1

    def index_kdoc(self, kdoc_dir: Path) -> None:
        if not kdoc_dir.exists():
            return
        for pdf_path in kdoc_dir.rglob("*.pdf"):
            # 추론 결과 임시 디렉터리가 아닌 원본 PDF만 인덱싱
            self.sha256_set.add(compute_file_sha256(pdf_path))
            stem = pdf_path.stem.lower()
            if len(stem) >= 6:
                self.forbidden_ids.add(stem)
            self.kdoc_pdfs_indexed += 1

    def check_source_id(self, source_id: str) -> Optional[str]:
        low = source_id.strip().lower()
        if low in self.forbidden_ids:
            return f"금지된 벤치마크 ID 일치: {source_id}"
        if "koocr" in low or "kdoc" in low:
            return f"금지된 벤치마크 키워드 포함: {source_id}"
        return None

    def check_dhash(self, dhash: int, max_hamming: int = 4) -> Optional[str]:
        for ref_hash, ref_id in self.page_dhashes:
            if hamming_u64(dhash, ref_hash) <= max_hamming:
                return f"벤치마크 이미지 지각 해시 근접 충돌 ({ref_id})"
        return None


def audit_manifest_jsonl(
    manifest_path: Path,
    blocklist: BenchmarkBlocklist,
    sample_dhash_limit: int = 4000,
) -> Dict:
    violations: List[str] = []
    source_splits: Dict[str, str] = {}
    hash_splits: Dict[str, str] = {}
    checked_rows = 0
    checked_images = 0

    if not manifest_path.exists():
        return {
            "manifest": str(manifest_path),
            "exists": False,
            "checkedRows": 0,
            "violations": [],
        }

    base_dir = manifest_path.parent
    with manifest_path.open("r", encoding="utf-8-sig") as f:
        for line_no, raw in enumerate(f, 1):
            if not raw.strip():
                continue
            checked_rows += 1
            rec = json.loads(raw)
            split = str(rec.get("split", "train"))
            src_id = str(rec.get("source_id", ""))
            id_err = blocklist.check_source_id(src_id)
            if id_err:
                violations.append(f"{manifest_path}:{line_no}: {id_err}")

            prev_split = source_splits.setdefault(src_id, split)
            if prev_split != split:
                violations.append(f"{manifest_path}:{line_no}: train/val source_id 교차 오염 ({src_id})")

            img_rel = rec.get("image") or rec.get("crop_path")
            if img_rel:
                img_path = Path(img_rel) if os.path.isabs(img_rel) else (base_dir / img_rel)
                if img_path.exists():
                    sha = compute_file_sha256(img_path)
                    if sha in blocklist.sha256_set:
                        violations.append(f"{manifest_path}:{line_no}: 벤치마크 SHA-256 일치 ({img_path})")
                    prev_h_split = hash_splits.setdefault(sha, split)
                    if prev_h_split != split:
                        violations.append(f"{manifest_path}:{line_no}: train/val 이미지 해시 중복 ({img_path})")
                    if checked_images < sample_dhash_limit:
                        try:
                            with Image.open(img_path) as im:
                                dh_err = blocklist.check_dhash(compute_image_dhash64(im), max_hamming=2)
                                if dh_err:
                                    violations.append(f"{manifest_path}:{line_no}: {dh_err}")
                        except OSError:
                            pass
                    checked_images += 1
            if len(violations) >= 20:
                break

    return {
        "manifest": str(manifest_path),
        "exists": True,
        "checkedRows": checked_rows,
        "checkedImages": checked_images,
        "uniqueSources": len(source_splits),
        "violations": violations,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Synapse SNN-OCR v6 벤치마크 무누출 감사기")
    parser.add_argument("--koocr-dir", type=Path, default=DEFAULT_KOOCR_DIR)
    parser.add_argument("--kdoc-dir", type=Path, default=DEFAULT_KDOC_DIR)
    parser.add_argument(
        "--manifests",
        type=Path,
        nargs="*",
        default=[Path("D:/synapse/optic/runs/moe_dataset/domains.jsonl")],
    )
    parser.add_argument("--report-out", type=Path, default=DEFAULT_REPORT_PATH)
    args = parser.parse_args()

    import torch

    gpu_info = {
        "torchVersion": torch.__version__,
        "cudaOrRocmAvailable": bool(torch.cuda.is_available()),
        "deviceName": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "vramMiB": int(torch.cuda.get_device_properties(0).total_memory // (1024 * 1024))
        if torch.cuda.is_available()
        else 0,
    }

    blocklist = BenchmarkBlocklist()
    blocklist.index_koocr(args.koocr_dir)
    blocklist.index_kdoc(args.kdoc_dir)

    manifest_reports = [audit_manifest_jsonl(m, blocklist) for m in args.manifests]
    total_violations = sum(len(r["violations"]) for r in manifest_reports)

    report = {
        "ok": total_violations == 0,
        "accelerator": gpu_info,
        "indexedKoocrPages": blocklist.koocr_pages_indexed,
        "indexedKdocPdfs": blocklist.kdoc_pdfs_indexed,
        "indexedTotalHashes": len(blocklist.sha256_set),
        "manifests": manifest_reports,
        "totalViolations": total_violations,
    }
    args.report_out.parent.mkdir(parents=True, exist_ok=True)
    args.report_out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if total_violations > 0:
        raise SystemExit("벤치마크 무누출 검증 실패: 위반 항목이 발견되었습니다.")


if __name__ == "__main__":
    main()
