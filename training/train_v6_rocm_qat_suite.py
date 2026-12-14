#!/usr/bin/env python3
"""
Synapse SNN-OCR v6 (`SNI8 v6`, ~71.5 MiB, 런타임 FP32 0 Byte) ROCm gfx1200 초고속 2단계 분리형 QAT 파이프라인
- 실행 위치: D:\\synapse\\optic (D 드라이브 여유 공간 실시간 보호, 호스트 RAM 점유 < 2 GB)
- 핵심 혁신:
  1) Rust DLL (`snn_ocr_preprocess_line_u8_ffi`) 12스레드 직결 H=48 전처리 -> 학습-추론 분포 불일치 0%
  2) 완전 함수 보존 Net2Net 웜스타트 (`c4=320` 전 채널 복사 + 무-BN `1/3` 수직 평균 `vband_lin` + 6번째 블록 0-잔차 개방) -> 스텝 0부터 고성능 유지
  3) ROCm gfx1200 MIOpen/SDPA 병목 완전 제거 (순수 rocBLAS GEMM + 한글 초·중·종성 슬롯 정합 정규화 + 저대비 `BLANK` 붕괴 억제)
  4) Phase A (공동 학습 H=48 스템 + 범용 공유 전문가 `shared_expert`) ->
     Phase B (고정밀 `s3` 스파이크 캐싱 + 4대 도메인 특화 전문가 `print/table/handwriting/exam` 개별 집중 학습 + OHEM) ->
     Phase C (`Bit-Exact INT8 FakeQuant STE` + BN 동결 QAT) ->
     Phase D (실제 Rust 정수 스템 위에서의 `464D` Q20 라우터 LBFGS 보정 및 무부동소수점 `.snnbin` 직렬화)
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import concurrent.futures
import copy
import json
import math
import os
from pathlib import Path
import random
import shutil
import sys
import time
import traceback
from typing import Dict, List, Optional, Sequence, Tuple

os.environ.pop("HSA_OVERRIDE_GFX_VERSION", None)
os.environ.setdefault("MIOPEN_FIND_MODE", "FAST")
os.environ.setdefault("MIOPEN_USER_DB_PATH", str(Path(__file__).resolve().parent / ".miopen_cache"))
os.environ.setdefault("PYTORCH_ALLOC_CONF", "max_split_size_mb:256")

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F

from build_moe_domain_dataset import render_smartpen_strokes_u8
from model_spike_jamo import greedy_ctc_decode, levenshtein_distance, load_vocab, text_to_jamo_ids
from model_spike_jamo_v6 import (
    HEIGHT_V6,
    SpikeJamoV6SharedMoeNet,
    V6ExpertTail,
    export_sni8_v6_zero_fp32,
    warm_start_v6_from_v3_checkpoints,
)
from recalibrate_zero_fp32_router import DOMAINS, DOM_TO_IDX, FastRustZeroFp32, fit_q20_router
from stream_pack_v6 import (
    DEFAULT_DLL_PATH,
    EXISTING_MOE_MANIFEST,
    OPTIC_ROOT,
    STROKES_JSONL_PATH,
    RustPreprocessBridge,
    augment_physical_document_crop_u8,
    check_d_drive_budget,
)
from synth_ko_doc_gen import (
    discover_font_pools,
    font_supports_text,
    render_handwriting_line_u8,
    render_line_image_u8,
    sample_document_line,
)
from verify_zero_leakage import BenchmarkBlocklist

MAX_TRAIN_WIDTH_V6 = 1024
MAX_VAL_WIDTH_V6 = 1280


class PreprocessedSample:
    __slots__ = ("ink_u8", "raw_gray", "target", "domain_id", "text", "last_loss", "slot_counts")

    def __init__(
        self,
        ink_u8: np.ndarray,
        target: Tuple[int, ...],
        domain_id: int,
        text: str,
        raw_gray: Optional[np.ndarray] = None,
    ) -> None:
        self.ink_u8 = ink_u8
        self.raw_gray = raw_gray
        self.target = target
        self.domain_id = domain_id
        self.text = text
        self.last_loss = 1.0
        c_cnt = sum(1 for t in target if 1 <= t < 20)
        v_cnt = sum(1 for t in target if 20 <= t < 41)
        f_cnt = sum(1 for t in target if 41 <= t < 68)
        o_cnt = len(target) - (c_cnt + v_cnt + f_cnt)
        self.slot_counts = (c_cnt, v_cnt, f_cnt, o_cnt)


def _align_ink_width(ink_u8: np.ndarray, align: int = 8, max_w: int = MAX_TRAIN_WIDTH_V6) -> Optional[np.ndarray]:
    """어텐션 스케일(attn_scale / L)과 라우터 밀도를 보존하기 위해 과도한 버킷 패딩을 금지하고 최소 정렬(4~8px)만 수행"""
    h, w = ink_u8.shape
    if w > max_w:
        return None
    aw = ((w + align - 1) // align) * align
    if aw > max_w:
        aw = max_w
    if w == aw:
        return ink_u8
    out = np.zeros((h, aw), dtype=np.uint8)
    out[:, :w] = ink_u8
    return out


def load_manifest_samples_v6(
    manifest_path: Path,
    vocab: Dict,
    bridge: RustPreprocessBridge,
) -> Tuple[List[PreprocessedSample], List[PreprocessedSample]]:
    base_dir = manifest_path.parent
    raw_rows = []
    with manifest_path.open("r", encoding="utf-8-sig") as f:
        for line in f:
            if line.strip():
                raw_rows.append(json.loads(line))

    def process_one(rec: Dict) -> Optional[Tuple[str, PreprocessedSample]]:
        dom = rec["domain"]
        if dom not in DOM_TO_IDX:
            return None
        dom_id = DOM_TO_IDX[dom]
        split = rec["split"]
        text = str(rec["text"])
        ids = tuple(text_to_jamo_ids(text, vocab))
        if not ids:
            return None
        img_p = base_dir / rec["image"]
        if not img_p.exists():
            return None
        with Image.open(img_p) as im:
            gray = np.asarray(im.convert("L"), dtype=np.uint8)
        max_w = MAX_VAL_WIDTH_V6 if split == "val" else MAX_TRAIN_WIDTH_V6
        align_px = 16
        ink = bridge.preprocess(gray, dst_h=HEIGHT_V6, max_w=max_w)
        padded = _align_ink_width(ink, align=align_px, max_w=max_w)
        if padded is None:
            return None
        repeats = sum(1 for a, b in zip(ids, ids[1:]) if a == b)
        if (padded.shape[1] // 2) < len(ids) + repeats + 2:
            return None
        keep_raw = gray if (split == "val" or hash(rec["image"]) % 4 == 0) else None
        return split, PreprocessedSample(padded, ids, dom_id, text, raw_gray=keep_raw)

    train_list: List[PreprocessedSample] = []
    val_list: List[PreprocessedSample] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        for item in ex.map(process_one, raw_rows):
            if item is None:
                continue
            sp, sample = item
            if sp == "val":
                val_list.append(sample)
            else:
                train_list.append(sample)
    return train_list, val_list


def generate_physical_augmented_samples_v6(
    vocab: Dict,
    bridge: RustPreprocessBridge,
    total_extra: int,
    seed: int = 20261207,
) -> List[PreprocessedSample]:
    rng = random.Random(seed)
    print_fonts, hand_fonts = discover_font_pools()
    known_chars = set(vocab["otherChars"]) | set(vocab["choseong"]) | set(vocab["jungseong"])

    smartpen_records: List[Tuple[str, List]] = []
    if STROKES_JSONL_PATH.exists():
        with STROKES_JSONL_PATH.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                txt = str(rec.get("text", "")).strip()
                strokes = rec.get("strokes")
                if txt and strokes and all((ch in known_chars or 0xAC00 <= ord(ch) <= 0xD7A3) for ch in txt):
                    smartpen_records.append((txt, strokes))

    domain_probs = [("handwriting", 0.44), ("table", 0.68), ("exam", 0.86), ("print", 1.00)]
    samples: List[PreprocessedSample] = []
    attempts = 0
    while len(samples) < total_extra and attempts < total_extra * 3:
        attempts += 1
        r_dom = rng.random()
        dom = "print"
        for d_name, cum_p in domain_probs:
            if r_dom <= cum_p:
                dom = d_name
                break
        dom_id = DOM_TO_IDX[dom]

        raw_gray: Optional[np.ndarray] = None
        text = ""
        if dom == "handwriting" and smartpen_records and rng.random() < 0.54:
            text, strokes = rng.choice(smartpen_records)
            raw_gray = render_smartpen_strokes_u8(strokes, rng, augment=True)
        else:
            style = "handwriting" if dom == "handwriting" else "print"
            text = sample_document_line(rng, vocab, split="train", style=style)
            if dom == "table" and rng.random() < 0.65:
                num_a = f"{rng.randint(1, 999):,}.{rng.randint(0, 9)}"
                num_b = f"{rng.randint(10, 98765):,}"
                prefix = rng.choice(["제2025-", "고시 제", "합계 ", "소계 ", "증감률 ", "(단위: 백만원) "])
                text = f"{prefix}{num_a} {num_b}%"
            elif dom == "exam" and rng.random() < 0.55:
                marker = rng.choice(["①", "②", "③", "④", "⑤", "㉠", "㉡", "㉢", "<보기>"])
                expr = rng.choice(["f(x)=2x+1", "a/b >= 0", "(가)와 (나)", "100㎎/㎖", "p<0.05"])
                text = f"{marker} {expr} {text[:14]}".strip()

            pool = hand_fonts if dom == "handwriting" else print_fonts
            font_entry = None
            for _ in range(6):
                cand = rng.choice(pool)
                if font_supports_text(cand, text):
                    font_entry = cand
                    break
            if font_entry is None:
                for cand in print_fonts:
                    if font_supports_text(cand, text):
                        font_entry = cand
                        break
            if font_entry is None:
                continue
            if dom == "handwriting":
                raw_gray = render_handwriting_line_u8(text, font_entry, rng.randint(22, 34), rng, augment=True)
            else:
                raw_gray = render_line_image_u8(text, font_entry, rng.randint(16, 28), rng, augment=True)

        if raw_gray is None or raw_gray.size == 0:
            continue
        ids = tuple(text_to_jamo_ids(text, vocab))
        if not ids:
            continue

        aug_gray = augment_physical_document_crop_u8(raw_gray, dom, rng)
        ink = bridge.preprocess(aug_gray, dst_h=HEIGHT_V6, max_w=MAX_TRAIN_WIDTH_V6)
        padded = _align_ink_width(ink, align=16, max_w=MAX_TRAIN_WIDTH_V6)
        if padded is None:
            continue
        repeats = sum(1 for a, b in zip(ids, ids[1:]) if a == b)
        if (padded.shape[1] // 2) < len(ids) + repeats + 2:
            continue
        keep_raw = aug_gray if len(samples) < 2048 else None
        samples.append(PreprocessedSample(padded, ids, dom_id, text, raw_gray=keep_raw))

    return samples


def freeze_bn_running_stats(module: nn.Module) -> None:
    for m in module.modules():
        if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d)):
            m.eval()


class SlotJamoConsistencyHead(nn.Module):
    """
    SDPA 없이 rocBLAS 순수 GEMM만으로 동작하는 초고속 한글 자모 슬롯(공백/초성/중성/종성/기호) 밀도 보조 헤드
    - 각 샘플의 평균 초성·중성·종성·비공백 발화 비율을 직접 감독하여 저대비 손글씨 BLANK 붕괴 및 종성 탈락을 방지합니다.
    """

    def __init__(self, d_model: int = 512) -> None:
        super().__init__()
        self.proj = nn.Linear(d_model, 5)  # [blank, choseong, jungseong, jongseong, other]

    def compute_loss(self, pooled: torch.Tensor, batch: Sequence[PreprocessedSample]) -> torch.Tensor:
        # pooled: [B, L, D] -> CPU에서 즉시 구성된 [B, 5] 비율 텐서를 비동기 1회 전송 (GPU 동기화 0회)
        probs = self.proj(pooled).float().softmax(dim=-1).mean(dim=1)  # [B, 5]
        L = float(max(1, pooled.shape[1]))
        ratios_np = np.zeros((len(batch), 5), dtype=np.float32)
        for bi, item in enumerate(batch):
            c_cnt, v_cnt, f_cnt, o_cnt = item.slot_counts
            t_len = float(max(1, len(item.target)))
            tot_fg = min(L * 0.85, t_len)
            scale = tot_fg / (t_len * L)
            r1 = c_cnt * scale
            r2 = v_cnt * scale
            r3 = f_cnt * scale
            r4 = o_cnt * scale
            ratios_np[bi, 1] = r1
            ratios_np[bi, 2] = r2
            ratios_np[bi, 3] = r3
            ratios_np[bi, 4] = r4
            ratios_np[bi, 0] = max(0.05, 1.0 - (r1 + r2 + r3 + r4))
        target_ratios = torch.from_numpy(ratios_np).to(device=probs.device, non_blocking=True)
        return F.smooth_l1_loss(probs, target_ratios) * 4.0


PIXEL_BUDGET_QCFS_V6 = 6144
PIXEL_BUDGET_SNN_V6 = 2560


def effective_batch_size_for_width(bw: int, max_bs: int, mode: str = "snn") -> int:
    """실측 기반 폭 반비례 배치 예산: QCFS(T=1)는 BW<=6144(2.6GB, 83img/s), SNN(T=4)은 BW<=2560(3.9GB, 18.3img/s)로 WDDM 스필 원천 차단"""
    budget = PIXEL_BUDGET_QCFS_V6 if mode == "qcfs" else PIXEL_BUDGET_SNN_V6
    cap_bs = 32 if mode == "qcfs" else min(max_bs, 16)
    return max(3, min(cap_bs, budget // max(64, bw)))


def select_stratified_ohem_subset(
    samples: Sequence[PreprocessedSample],
    target_count: int,
    rng: random.Random,
) -> List[PreprocessedSample]:
    """전체 데이터셋에서 OHEM 최고 손실 상위 50% + 도메인 균등 무작위 50%를 중복 없이 추출"""
    if len(samples) <= target_count:
        return list(samples)
    by_loss = sorted(samples, key=lambda s: s.last_loss, reverse=True)
    hard_quota = target_count // 2
    chosen = list(by_loss[:hard_quota])
    chosen_ids = {id(s) for s in chosen}
    rem_by_dom: Dict[int, List[PreprocessedSample]] = defaultdict(list)
    for s in samples:
        if id(s) not in chosen_ids:
            rem_by_dom[s.domain_id].append(s)
    per_dom = max(1, (target_count - len(chosen)) // max(1, len(rem_by_dom)))
    for d_items in rem_by_dom.values():
        rng.shuffle(d_items)
        chosen.extend(d_items[:per_dom])
    return chosen


def build_width_batches(
    samples: Sequence[PreprocessedSample],
    batch_size: int,
    rng: random.Random,
    ohem_boost: bool = False,
    mode: str = "snn",
) -> List[List[PreprocessedSample]]:
    pool = list(samples)
    if ohem_boost and len(pool) >= 64:
        sorted_by_loss = sorted(pool, key=lambda s: s.last_loss, reverse=True)
        pool.extend(sorted_by_loss[: max(16, len(sorted_by_loss) // 5)])

    buckets: Dict[int, List[PreprocessedSample]] = defaultdict(list)
    for s in pool:
        buckets[int(s.ink_u8.shape[1])].append(s)

    batches: List[List[PreprocessedSample]] = []
    for bw, items in buckets.items():
        rng.shuffle(items)
        eff_bs = effective_batch_size_for_width(bw, batch_size, mode=mode)
        for i in range(0, len(items), eff_bs):
            chunk = items[i : i + eff_bs]
            if len(chunk) >= 2:
                batches.append(chunk)
    rng.shuffle(batches)
    return batches


@torch.no_grad()
def evaluate_pytorch_val(
    model: SpikeJamoV6SharedMoeNet,
    val_samples: Sequence[PreprocessedSample],
    vocab: Dict,
    device: torch.device,
    batch_size: int = 32,
    shared_only: bool = False,
) -> Dict[str, float]:
    was_training = model.training
    model.eval()
    dom_chars = [0, 0, 0, 0]
    dom_edits = [0, 0, 0, 0]

    buckets: Dict[Tuple[int, int], List[PreprocessedSample]] = defaultdict(list)
    for s in val_samples:
        buckets[(s.domain_id, int(s.ink_u8.shape[1]))].append(s)

    for (dom_id, bw), items in buckets.items():
        eff_bs = effective_batch_size_for_width(bw, batch_size, mode=model.mode)
        for i in range(0, len(items), eff_bs):
            chunk = items[i : i + eff_bs]
            arr = np.stack([c.ink_u8 for c in chunk], axis=0)[:, None, :, :]
            x = torch.from_numpy(arr).to(device=device, dtype=torch.float32) / 255.0
            if shared_only:
                _, _, s3 = model.forward_stem(x)
                logits, _ = model.shared_expert.forward_from_s3(s3)
            else:
                logits, _ = model.forward_domain(x, dom_id)
            preds = greedy_ctc_decode(logits.float().cpu(), vocab)
            for pred, item in zip(preds, chunk):
                dom_chars[dom_id] += max(1, len(item.text))
                dom_edits[dom_id] += levenshtein_distance(pred, item.text)

    model.train(was_training)
    tot_c = sum(dom_chars)
    tot_e = sum(dom_edits)
    out = {"overall1MinusCer": round(max(0.0, 1.0 - tot_e / max(1, tot_c)), 5)}
    for d_idx, d_name in enumerate(DOMAINS):
        out[d_name] = round(max(0.0, 1.0 - dom_edits[d_idx] / max(1, dom_chars[d_idx])), 5)
    return out


def evaluate_rust_sni8_val(
    rust_ffi: FastRustZeroFp32,
    weights_path: Path,
    val_samples: Sequence[PreprocessedSample],
) -> Dict[str, float]:
    weights_c = str(weights_path).encode("utf-8")
    valid_items = [s for s in val_samples if s.raw_gray is not None]

    def run_one(s: PreprocessedSample) -> Tuple[int, int, int, int]:
        res = rust_ffi.recognize_zero_fp32(weights_c, s.raw_gray)
        pred = str(res.get("text", ""))
        routed = int(res.get("expertId", 0))
        return s.domain_id, max(1, len(s.text)), levenshtein_distance(pred, s.text), int(routed == s.domain_id)

    dom_chars = [0, 0, 0, 0]
    dom_edits = [0, 0, 0, 0]
    router_ok = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        for dom_id, c_len, ed, r_hit in ex.map(run_one, valid_items):
            dom_chars[dom_id] += c_len
            dom_edits[dom_id] += ed
            router_ok += r_hit

    tot_c = sum(dom_chars)
    tot_e = sum(dom_edits)
    res_map: Dict[str, float] = {
        "overall1MinusCer": round(max(0.0, 1.0 - tot_e / max(1, tot_c)), 5),
        "routerAcc": round(router_ok / max(1, len(valid_items)), 5),
    }
    for d_idx, d_name in enumerate(DOMAINS):
        res_map[d_name] = round(max(0.0, 1.0 - dom_edits[d_idx] / max(1, dom_chars[d_idx])), 5)
    return res_map


def main() -> None:
    parser = argparse.ArgumentParser(description="Synapse SNN-OCR v6 초고속 2단계 분리형 ROCm QAT 학습기")
    parser.add_argument("--extra-synth", type=int, default=6000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--shared-epochs", type=int, default=4)
    parser.add_argument("--spec-epochs", type=int, default=1)
    parser.add_argument("--qat-epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=6.5e-4)
    parser.add_argument(
        "--out-weights",
        type=Path,
        default=OPTIC_ROOT / "native-ocr" / "weights" / "synapse_ko_snn_v6_moe_int8.snnbin",
    )
    parser.add_argument(
        "--report-out",
        type=Path,
        default=OPTIC_ROOT / "training" / "sni8_v6_qat_report.json",
    )
    parser.add_argument("--fresh", action="store_true", help="기존 중간 체크포인트를 무시하고 처음부터 학습")
    args = parser.parse_args()

    t_start = time.time()
    d_budget = check_d_drive_budget()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("ROCm GPU가 활성화되지 않았습니다. run_rocm_env.ps1을 통해 실행하십시오.")

    vocab = load_vocab()
    blank_id = int(vocab["blankId"])
    tmp_dir = OPTIC_ROOT / "runs" / "v6_qat"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    live_log_path = tmp_dir / "live_progress.log"

    def log_line(msg: str) -> None:
        stamp = time.strftime("%H:%M:%S")
        line = f"[{stamp}] {msg}"
        print(line, flush=True)
        with live_log_path.open("a", encoding="utf-8") as lf:
            lf.write(line + "\n")

    worker_dll_path = tmp_dir / f"_worker_synapse_snn_ocr_{os.getpid()}.dll"
    if DEFAULT_DLL_PATH.exists():
        shutil.copy2(DEFAULT_DLL_PATH, worker_dll_path)
    else:
        worker_dll_path = DEFAULT_DLL_PATH
    bridge = RustPreprocessBridge(worker_dll_path)

    log_line(f"[Phase 0] GPU={torch.cuda.get_device_name(0)} | RustFFI={bridge.uses_rust_ffi} | D드라이브 여유={d_budget['freeGb']}GB")
    audit_json_path = OPTIC_ROOT / "training" / "zero_leakage_audit_report.json"
    if audit_json_path.exists():
        audit_data = json.loads(audit_json_path.read_text(encoding="utf-8"))
        if int(audit_data.get("totalViolations", -1)) != 0:
            raise RuntimeError("벤치마크 무누출 감사 보고서에 위반 항목이 존재합니다.")
        log_line(f"[Zero-Leakage] 사전 검증 완료 보고서 확인 (위반=0건, 검사행={audit_data.get('scannedRows', 0)})")
    else:
        blocklist = BenchmarkBlocklist()
        blocklist.index_koocr(Path("C:/Users/minse/.gemini/antigravity/scratch/koocr-bench-v2"))

    train_base, val_samples = load_manifest_samples_v6(EXISTING_MOE_MANIFEST, vocab, bridge)
    extra_samples = generate_physical_augmented_samples_v6(vocab, bridge, total_extra=args.extra_synth)
    train_samples = train_base + extra_samples
    log_line(
        f"[Data] 적재 완료: train={len(train_samples)} (기본 {len(train_base)} + 물리증강 {len(extra_samples)}), val={len(val_samples)}"
    )

    model = SpikeJamoV6SharedMoeNet(
        vocab_size=int(vocab["vocabSize"]),
        d_model=512,
        num_heads=16,
        num_blocks=6,
        shared_gate_q8=96,
    )
    snoc_v4_dir = OPTIC_ROOT / "runs" / "snoc-v4"
    warm_info = warm_start_v6_from_v3_checkpoints(
        model,
        shared_ckpt_path=OPTIC_ROOT / "training" / "stage_b_snn_v3_20mb.pt",
        specialist_ckpt_paths=[
            snoc_v4_dir / "print.pt",
            snoc_v4_dir / "table.pt",
            snoc_v4_dir / "handwriting.pt",
            snoc_v4_dir / "exam.pt",
        ],
    )
    model.set_mode("snn")
    model = model.to(device)
    slot_head = SlotJamoConsistencyHead(d_model=512).to(device)

    phase_a_ckpt_path = tmp_dir / "phase_a_ckpt.pt"
    start_shared_ep = 1
    history: List[Dict] = []
    if not args.fresh and phase_a_ckpt_path.exists():
        ck_a = torch.load(phase_a_ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ck_a["model"])
        slot_head.load_state_dict(ck_a["slot_head"])
        start_shared_ep = int(ck_a["completed_epoch"]) + 1
        history = list(ck_a.get("history", []))
        init_val = ck_a.get("init_val", {})
        log_line(f"[Resume Phase A] 완료된 에폭={start_shared_ep - 1}/{args.shared_epochs} 체크포인트 복원 완료")
    else:
        init_val = evaluate_pytorch_val(model, val_samples, vocab, device, shared_only=True)
        log_line(f"[WarmStart] 복사 텐서={warm_info['copiedTensors']} | 스텝 0 H=48 SharedVal={init_val}")

    rng = random.Random(20261207)

    # =========================================================================
    # Phase A: 공동 Unfrozen H=48 스템 + 범용 공유 전문가 (`shared_expert`) 적응
    # =========================================================================
    stem_and_shared_params = (
        list(model.conv1.parameters())
        + list(model.bn1.parameters())
        + list(model.conv2.parameters())
        + list(model.bn2.parameters())
        + list(model.conv3.parameters())
        + list(model.bn3.parameters())
        + list(model.shared_expert.parameters())
        + list(slot_head.parameters())
    )
    opt_shared = torch.optim.AdamW(stem_and_shared_params, lr=args.lr, weight_decay=1e-4)

    for ep in range(start_shared_ep, args.shared_epochs + 1):
        t0 = time.time()
        # Ep 1~2: 고속 QCFS(T=1, 83 img/s) 전체 데이터 수직 H=48 + 3밴드 + 6블록 표현 학습
        # Ep 3: T=4 실제 LIF 스파이크(mode="snn") 전환 정밀 적응 (OHEM+계층화 6,400라인)
        # Ep 4: T=4 SNN + Bit-Exact INT8 FakeQuant QAT + BN 동결 (OHEM+계층화 3,600라인)
        use_qcfs = ep <= max(1, args.shared_epochs - 2)
        is_qat = ep == args.shared_epochs
        cur_mode = "qcfs" if use_qcfs else "snn"
        model.set_mode(cur_mode)
        model.train()
        model.set_qat(is_qat)
        if use_qcfs:
            ep_lr = args.lr * (1.0 if ep == 1 else 0.55)
            ep_pool = train_samples
        elif not is_qat:
            ep_lr = args.lr * 0.35
            ep_pool = select_stratified_ohem_subset(train_samples, 6400, rng)
        else:
            freeze_bn_running_stats(model)
            ep_lr = args.lr * 0.15
            ep_pool = select_stratified_ohem_subset(train_samples, 3600, rng)
        for pg in opt_shared.param_groups:
            pg["lr"] = ep_lr

        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        batches = build_width_batches(
            ep_pool,
            batch_size=args.batch_size,
            rng=rng,
            ohem_boost=(use_qcfs and ep > 1),
            mode=cur_mode,
        )
        loss_sum = 0.0
        steps = 0
        total_b = len(batches)
        for bi_step, chunk in enumerate(batches, 1):
            opt_shared.zero_grad(set_to_none=True)
            arr = np.stack([c.ink_u8 for c in chunk], axis=0)[:, None, :, :]
            x = torch.from_numpy(arr).to(device=device, dtype=torch.float32, non_blocking=True) / 255.0
            _, _, s3 = model.forward_stem(x)
            logits, pooled = model.shared_expert.forward_from_s3(s3)
            log_probs = logits.float().log_softmax(dim=-1)

            targets = torch.tensor([tok for c in chunk for tok in c.target], device=device, dtype=torch.long)
            target_lengths = torch.tensor([len(c.target) for c in chunk], dtype=torch.long)
            input_lengths = torch.full((len(chunk),), logits.shape[1], dtype=torch.long)

            per_ctc = F.ctc_loss(
                log_probs.transpose(0, 1),
                targets,
                input_lengths,
                target_lengths,
                blank=blank_id,
                reduction="none",
                zero_infinity=True,
            )
            sample_l = (per_ctc / target_lengths.to(device).clamp_min(1).float()).detach()
            loss_ctc = (per_ctc / target_lengths.to(device).clamp_min(1).float()).mean()
            loss_slot = slot_head.compute_loss(pooled.float(), chunk)
            non_blank_prob = 1.0 - log_probs[:, :, blank_id].exp()
            min_den = (target_lengths.to(device).float() / float(max(1, logits.shape[1]))) * 0.60
            loss_anti_blank = F.relu(min_den - non_blank_prob.mean(dim=1)).mean()

            loss = loss_ctc + 0.15 * loss_slot + 0.25 * loss_anti_blank
            loss.backward()
            gn = float(torch.nn.utils.clip_grad_norm_(stem_and_shared_params, 1.0).item())
            lv = float(loss.detach().item())
            if not (math.isfinite(lv) and math.isfinite(gn)):
                opt_shared.zero_grad(set_to_none=True)
                continue
            for c_obj, sl_v in zip(chunk, sample_l.cpu().tolist()):
                if math.isfinite(sl_v):
                    c_obj.last_loss = float(sl_v)
            opt_shared.step()
            loss_sum += lv
            steps += 1
            if bi_step == 50 or bi_step % 200 == 0 or bi_step == total_b:
                vram_gib = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
                log_line(
                    f"  [Phase A({cur_mode},qat={is_qat}) Ep {ep} step {bi_step}/{total_b}] loss={loss_sum/max(1,steps):.4f} vram={vram_gib:.2f}GiB elapsed={time.time()-t0:.1f}s"
                )

        model.set_mode("snn")
        sh_val = evaluate_pytorch_val(model, val_samples, vocab, device, shared_only=True)
        rec = {
            "phase": f"PhaseA-{cur_mode}",
            "epoch": ep,
            "mode": cur_mode,
            "qat": is_qat,
            "poolSize": len(ep_pool),
            "meanLoss": round(loss_sum / max(1, steps), 4),
            "sharedSnnVal": sh_val,
            "elapsedSec": round(time.time() - t0, 1),
        }
        history.append(rec)
        torch.save(
            {
                "completed_epoch": ep,
                "model": model.state_dict(),
                "slot_head": slot_head.state_dict(),
                "history": history,
                "init_val": init_val,
            },
            phase_a_ckpt_path,
        )
        log_line(f"[Phase A Ep {ep}/{args.shared_epochs}] {json.dumps(rec, ensure_ascii=False)}")

    # 스템 및 공유 전문가 확정 동결 후, T=4 SNN + H=48 + 3밴드 + 6블록이 완숙된 공유 전문가 상태를 4대 특화 전문가의 출발점으로 이식
    model.set_mode("snn")
    model.eval()
    model.shared_expert.set_qat(True)
    adapted_shared_state = copy.deepcopy(model.shared_expert.state_dict())
    for sp_init in model.specialists:
        sp_init.load_state_dict(adapted_shared_state)
    for m_freeze in (model.conv1, model.bn1, model.conv2, model.bn2, model.conv3, model.bn3, model.shared_expert):
        for p in m_freeze.parameters():
            p.requires_grad_(False)

    # =========================================================================
    # Phase B & C: 4대 도메인 전문가 개별 집중 파인튜닝 + Bit-Exact INT8 QAT
    # =========================================================================
    ws = model.shared_gate_q8 / 256.0
    wr = 1.0 - ws
    domain_train_pools: Dict[int, List[PreprocessedSample]] = defaultdict(list)
    for s in train_samples:
        domain_train_pools[s.domain_id].append(s)

    total_spec_eps = args.spec_epochs + args.qat_epochs
    for dom_id, dom_name in enumerate(DOMAINS):
        sp_tail: V6ExpertTail = model.specialists[dom_id]
        spec_ckpt_path = tmp_dir / f"spec_{dom_name}_done.pt"
        if not args.fresh and spec_ckpt_path.exists():
            ck_sp = torch.load(spec_ckpt_path, map_location=device, weights_only=False)
            sp_tail.load_state_dict(ck_sp["state"])
            sp_tail.eval()
            sp_tail.set_qat(True)
            for p in sp_tail.parameters():
                p.requires_grad_(False)
            log_line(f"[Resume Specialist-{dom_name}] 완료 체크포인트 복원 (val={ck_sp.get('best_acc')})")
            continue
        for p in sp_tail.parameters():
            p.requires_grad_(True)
        sp_opt = torch.optim.AdamW(
            list(sp_tail.parameters()) + list(slot_head.parameters()),
            lr=args.lr * (0.32 if dom_name == "handwriting" else 0.22),
            weight_decay=1e-4,
        )
        full_dom_pool = domain_train_pools[dom_id]
        dom_quota_snn = 2800 if dom_name == "handwriting" else 2000
        dom_quota_qat = 1600 if dom_name == "handwriting" else 1200
        dom_pool = select_stratified_ohem_subset(full_dom_pool, dom_quota_snn, rng)
        # 선택된 도메인 서브셋에 대해 동결된 공유 전문가 로짓(sh_logits, fp16)을 단 1회만 사전 계산
        sh_logits_map: Dict[int, torch.Tensor] = {}
        with torch.no_grad():
            by_w_all: Dict[int, List[PreprocessedSample]] = defaultdict(list)
            for item_p in dom_pool:
                by_w_all[int(item_p.ink_u8.shape[1])].append(item_p)
            for w_key, w_items in by_w_all.items():
                eff_bs_c = effective_batch_size_for_width(w_key, args.batch_size, mode="snn")
                for ci in range(0, len(w_items), eff_bs_c):
                    c_chunk = w_items[ci : ci + eff_bs_c]
                    arr_c = np.stack([c.ink_u8 for c in c_chunk], axis=0)[:, None, :, :]
                    x_c = torch.from_numpy(arr_c).to(device=device, dtype=torch.float32, non_blocking=True) / 255.0
                    _, _, s3_c = model.forward_stem(x_c)
                    sh_l, _ = model.shared_expert.forward_from_s3(s3_c)
                    sh_cpu = sh_l.detach().to(dtype=torch.float16, device="cpu")
                    for idx_c, item_c in enumerate(c_chunk):
                        sh_logits_map[id(item_c)] = sh_cpu[idx_c]

        dom_val_items = [v for v in val_samples if v.domain_id == dom_id]
        init_dom_m = evaluate_pytorch_val(model, dom_val_items, vocab, device)
        best_dom_acc = init_dom_m[dom_name]
        best_sp_state = copy.deepcopy(sp_tail.state_dict())

        for ep in range(1, total_spec_eps + 1):
            t0 = time.time()
            in_qat = ep > args.spec_epochs
            sp_tail.train()
            sp_tail.set_qat(in_qat)
            if in_qat:
                freeze_bn_running_stats(sp_tail)
                for pg in sp_opt.param_groups:
                    pg["lr"] = args.lr * 0.10
                ep_dom_pool = select_stratified_ohem_subset(dom_pool, dom_quota_qat, rng)
            else:
                if ep > 1:
                    for pg in sp_opt.param_groups:
                        pg["lr"] *= 0.65
                ep_dom_pool = dom_pool

            batches = build_width_batches(ep_dom_pool, batch_size=args.batch_size, rng=rng, ohem_boost=False, mode="snn")
            loss_sum = 0.0
            steps = 0
            for chunk in batches:
                sp_opt.zero_grad(set_to_none=True)
                arr = np.stack([c.ink_u8 for c in chunk], axis=0)[:, None, :, :]
                x = torch.from_numpy(arr).to(device=device, dtype=torch.float32) / 255.0

                with torch.no_grad():
                    _, _, s3 = model.forward_stem(x)
                sh_logits = torch.stack([sh_logits_map[id(c)] for c in chunk], dim=0).to(
                    device=device, dtype=torch.float32, non_blocking=True
                )

                sp_logits, sp_pooled = sp_tail.forward_from_s3(s3)
                logits = sh_logits * ws + sp_logits * wr
                log_probs = logits.float().log_softmax(dim=-1)

                targets = torch.tensor([tok for c in chunk for tok in c.target], device=device, dtype=torch.long)
                target_lengths = torch.tensor([len(c.target) for c in chunk], dtype=torch.long)
                input_lengths = torch.full((len(chunk),), logits.shape[1], dtype=torch.long)

                per_ctc = F.ctc_loss(
                    log_probs.transpose(0, 1),
                    targets,
                    input_lengths,
                    target_lengths,
                    blank=blank_id,
                    reduction="none",
                    zero_infinity=True,
                )
                sample_l = (per_ctc / target_lengths.to(device).clamp_min(1).float()).detach()
                for c_obj, sl_v in zip(chunk, sample_l.tolist()):
                    if math.isfinite(sl_v):
                        c_obj.last_loss = float(sl_v)
                loss_ctc = sample_l.mean()
                loss_slot = slot_head.compute_loss(sp_pooled.float(), chunk)
                non_blank_prob = 1.0 - log_probs[:, :, blank_id].exp()
                min_den = (target_lengths.to(device).float() / float(max(1, logits.shape[1]))) * 0.62
                loss_anti_blank = F.relu(min_den - non_blank_prob.mean(dim=1)).mean()

                loss = loss_ctc + 0.12 * loss_slot + 0.25 * loss_anti_blank
                loss.backward()
                gn = float(torch.nn.utils.clip_grad_norm_(sp_tail.parameters(), 1.0).item())
                lv = float(loss.detach().item())
                if not (math.isfinite(lv) and math.isfinite(gn)):
                    sp_opt.zero_grad(set_to_none=True)
                    continue
                sp_opt.step()
                loss_sum += lv
                steps += 1

            val_m = evaluate_pytorch_val(model, dom_val_items, vocab, device)
            dom_acc = val_m[dom_name]
            if dom_acc >= best_dom_acc or in_qat:
                if dom_acc >= best_dom_acc:
                    best_dom_acc = dom_acc
                best_sp_state = copy.deepcopy(sp_tail.state_dict())

            rec = {
                "phase": f"Specialist-{dom_name}",
                "epoch": ep,
                "qat": in_qat,
                "meanLoss": round(loss_sum / max(1, steps), 4),
                "domainVal1MinusCer": dom_acc,
                "elapsedSec": round(time.time() - t0, 1),
            }
            history.append(rec)
            log_line(f"[{dom_name} Ep {ep}/{total_spec_eps}] {json.dumps(rec, ensure_ascii=False)}")

        del sh_logits_map
        sp_tail.load_state_dict(best_sp_state)
        sp_tail.eval()
        sp_tail.set_qat(True)
        torch.save({"state": best_sp_state, "best_acc": best_dom_acc}, spec_ckpt_path)
        for p in sp_tail.parameters():
            p.requires_grad_(False)

    # =========================================================================
    # Phase D: 464D Rust Q20 정수 라우터 재보정 + SNI8 v6 무부동소수점 익스포트
    # =========================================================================
    model.eval()
    tmp_uncal_path = tmp_dir / f"tmp_uncal_sni8_v6_{os.getpid()}.snnbin"
    export_sni8_v6_zero_fp32(model, tmp_uncal_path)

    rust_ffi = FastRustZeroFp32(worker_dll_path)
    router_feat_dim = 8 + model.c3 + model.c1 + model.c2 + 8
    router_candidates = [s for s in train_samples if s.raw_gray is not None]
    rng.shuffle(router_candidates)
    router_subset = router_candidates[:5000]

    tmp_c = str(tmp_uncal_path).encode("utf-8")

    def extract_one_r(s: PreprocessedSample) -> Tuple[np.ndarray, int]:
        return rust_ffi.extract_q20(tmp_c, s.raw_gray, feat_dim=router_feat_dim), s.domain_id

    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        r_pairs = list(ex.map(extract_one_r, router_subset))

    x_q20 = np.stack([p[0] for p in r_pairs], axis=0)
    y_dom = np.array([p[1] for p in r_pairs], dtype=np.int64)
    w_q16, b_q36, train_router_acc = fit_q20_router(x_q20, y_dom, handwriting_margin_bias=-0.15)
    log_line(f"[Router] 464D Q20 정수 라우터 보정 완료: train_acc={train_router_acc:.4f}")

    final_bytes = export_sni8_v6_zero_fp32(
        model,
        args.out_weights,
        router_weights_q16=w_q16,
        router_bias_q36=b_q36,
    )
    if tmp_uncal_path.exists():
        tmp_uncal_path.unlink()

    v5_path = OPTIC_ROOT / "native-ocr" / "weights" / "synapse_ko_snn_v5_moe_int8.snnbin"
    v5_rust_val = evaluate_rust_sni8_val(rust_ffi, v5_path, val_samples) if v5_path.exists() else {}
    v6_rust_val = evaluate_rust_sni8_val(rust_ffi, args.out_weights, val_samples)

    report = {
        "ok": True,
        "modelVersion": 6,
        "weightsPath": str(args.out_weights),
        "weightsBytes": final_bytes,
        "weightsMiB": round(final_bytes / (1024 * 1024), 2),
        "fp32WeightBytes": 0,
        "inputHeight": HEIGHT_V6,
        "dModel": 512,
        "numBlocks": 6,
        "architecture": "H=48 + 3-Band Vertical Topology (c4=320) + 1 Shared + 4 Routed SNN-MoE",
        "trainSamples": len(train_samples),
        "valSamples": len(val_samples),
        "routerTrainAcc": round(train_router_acc, 5),
        "initPytorchVal": init_val,
        "v5RustZeroFp32Val": v5_rust_val,
        "v6RustZeroFp32Val": v6_rust_val,
        "history": history,
        "wallClockSec": round(time.time() - t_start, 2),
    }
    args.report_out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    log_line(f"[Done] SNI8 v6 완료: v6Val={v6_rust_val} | 용량={report['weightsMiB']}MiB | 소요={report['wallClockSec']}s")
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    del bridge
    del rust_ffi
    if worker_dll_path != DEFAULT_DLL_PATH:
        try:
            worker_dll_path.unlink(missing_ok=True)
        except OSError:
            pass


if __name__ == "__main__":
    try:
        main()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)
    except BaseException:
        err_txt = traceback.format_exc()
        print(err_txt, file=sys.stderr, flush=True)
        try:
            err_log = OPTIC_ROOT / "runs" / "v6_qat" / "live_progress.log"
            with err_log.open("a", encoding="utf-8") as ef:
                ef.write(f"[FATAL]\n{err_txt}\n")
        except OSError:
            pass
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)
