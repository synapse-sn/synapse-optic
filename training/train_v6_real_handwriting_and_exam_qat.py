#!/usr/bin/env python3
"""
Synapse SNN-OCR v6.1: 실사 AI-Hub 한국어 손글씨 + 수능/실사 복합 문서 집중 QAT 강화기
- 기존 Phase A(H=48 스템 + 공유 전문가) 및 print/table 전문가 체크포인트를 100% 보존하여 치명적 망각(0%) 차단
- 1) H=48 손글씨 전문가(`specialists[2]`): AI-Hub 실사 한국어 손글씨 문장(최대 14,000라인) + 물리 공책줄/연필/그림자 증강으로
     QCFS 고속 표현 학습 -> T=4 SNN 전환 -> Bit-Exact INT8 FakeQuant QAT 3단계 집중 수렴
- 2) H=48 시험·실사 전문가(`specialists[3]`): 수능 기호(①~⑤, ㉠~㉤, ⓐ~ⓔ, <보기>) + 수식/부등호 + 실사 저조도/원근 증강 QAT
- 3) 464D Q20 정수 라우터 재보정: AI-Hub 실사 손글씨 특징을 포함시켜 실제 펜글씨가 손글씨 전문가로 정확히 라우팅되도록 정렬
- 4) 무부동소수점 `.snnbin` (68.18 MiB, 0B FP32) 직렬화 + AI-Hub 실사 손글씨 홀드아웃 & 기존 4도메인 홀드아웃 동시 검증
"""

from __future__ import annotations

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

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from model_spike_jamo import load_vocab, text_to_jamo_ids
from model_spike_jamo_v6 import (
    HEIGHT_V6,
    SpikeJamoV6SharedMoeNet,
    V6ExpertTail,
    export_sni8_v6_zero_fp32,
)
from recalibrate_zero_fp32_router import DOMAINS, DOM_TO_IDX, FastRustZeroFp32, fit_q20_router
from stream_pack_v6 import (
    DEFAULT_DLL_PATH,
    EXISTING_MOE_MANIFEST,
    OPTIC_ROOT,
    RustPreprocessBridge,
    augment_physical_document_crop_u8,
)
from synth_ko_doc_gen import discover_font_pools, font_supports_text, render_line_image_u8, sample_document_line
from train_v6_rocm_qat_suite import (
    MAX_TRAIN_WIDTH_V6,
    MAX_VAL_WIDTH_V6,
    PreprocessedSample,
    SlotJamoConsistencyHead,
    _align_ink_width,
    build_width_batches,
    effective_batch_size_for_width,
    evaluate_pytorch_val,
    evaluate_rust_sni8_val,
    freeze_bn_running_stats,
    load_manifest_samples_v6,
    select_stratified_ohem_subset,
)

AIHUB_MANIFEST = OPTIC_ROOT / "runs" / "aihub_handwriting" / "manifest_aihub_hw.jsonl"


def load_aihub_real_handwriting(
    manifest_path: Path,
    vocab: Dict,
    bridge: RustPreprocessBridge,
    max_train: int = 12000,
    max_val: int = 1000,
) -> Tuple[List[PreprocessedSample], List[PreprocessedSample]]:
    base_dir = manifest_path.parent
    raw_rows = [json.loads(l) for l in manifest_path.open("r", encoding="utf-8") if l.strip()]
    rng = random.Random(20261214)
    train_raw = [r for r in raw_rows if r.get("split") == "train"]
    val_raw = [r for r in raw_rows if r.get("split") == "val"]
    rng.shuffle(train_raw)
    rng.shuffle(val_raw)
    chosen_raw = train_raw[:max_train] + val_raw[:max_val]
    hw_id = DOM_TO_IDX["handwriting"]

    def proc_one(idx_rec: Tuple[int, Dict]) -> Optional[Tuple[str, PreprocessedSample]]:
        idx, rec = idx_rec
        split = rec["split"]
        text = str(rec["text"])
        ids = tuple(text_to_jamo_ids(text, vocab))
        if not ids:
            return None
        img_p = base_dir / rec["image"]
        if not img_p.exists():
            return None
        try:
            with Image.open(img_p) as im:
                gray = np.asarray(im.convert("L"), dtype=np.uint8)
        except OSError:
            return None
        # 학습용 실사 손글씨의 30%에 공책 가로줄·연필 저대비·조명 그림자 물리 증강을 추가 결합
        proc_gray = gray
        if split == "train" and (idx % 10) < 3:
            local_rng = random.Random(20261214 + idx)
            proc_gray = augment_physical_document_crop_u8(gray, "handwriting", local_rng)
        max_w = MAX_VAL_WIDTH_V6 if split == "val" else MAX_TRAIN_WIDTH_V6
        ink = bridge.preprocess(proc_gray, dst_h=HEIGHT_V6, max_w=max_w)
        padded = _align_ink_width(ink, align=16, max_w=max_w)
        if padded is None:
            return None
        repeats = sum(1 for a, b in zip(ids, ids[1:]) if a == b)
        if (padded.shape[1] // 2) < len(ids) + repeats + 2:
            return None
        keep_raw = gray if (split == "val" or idx % 5 == 0) else None
        return split, PreprocessedSample(padded, ids, hw_id, text, raw_gray=keep_raw)

    tr_out: List[PreprocessedSample] = []
    va_out: List[PreprocessedSample] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        for item in ex.map(proc_one, enumerate(chosen_raw)):
            if item is None:
                continue
            sp, smp = item
            if sp == "val":
                va_out.append(smp)
            else:
                tr_out.append(smp)
    return tr_out, va_out


def build_exam_and_realphoto_samples(
    vocab: Dict,
    bridge: RustPreprocessBridge,
    count: int = 1600,
) -> List[PreprocessedSample]:
    """수능 원문자·기호·2D 수식 표기 + 실사 촬영 저조도/블러 문서 크롭 생성"""
    rng = random.Random(20261215)
    print_fonts, _ = discover_font_pools()
    exam_id = DOM_TO_IDX["exam"]
    markers = ["㉠", "㉡", "㉢", "㉣", "㉤", "ⓐ", "ⓑ", "ⓒ", "ⓓ", "ⓔ", "①", "②", "③", "④", "⑤", "<보기>"]
    math_exprs = [
        "f(x)=x+1",
        "a/b ≤ 0",
        "x ≥ 2",
        "√(a+b)",
        "100㎎/㎖",
        "25℃ ± 2℃",
        "A∩B=∅",
        "f'(x)≠0",
        "p<0.05",
        "(가)와 (나)",
        "3×10^4",
        "x+y=12",
    ]
    out: List[PreprocessedSample] = []
    attempts = 0
    while len(out) < count and attempts < count * 4:
        attempts += 1
        m1 = rng.choice(markers)
        m2 = rng.choice(markers)
        expr = rng.choice(math_exprs)
        base = sample_document_line(rng, vocab, split="train", style="print")[:18].strip()
        mode = rng.randint(0, 3)
        if mode == 0:
            text = f"{m1} {base}"
        elif mode == 1:
            text = f"<보기> {m1} {expr} {m2}"
        elif mode == 2:
            text = f"{rng.choice(['①', '②', '③', '④', '⑤'])} {expr} ({base[:10]})"
        else:
            text = f"{base[:10]} {expr} {base[10:]}"
        ids = tuple(text_to_jamo_ids(text, vocab))
        if not ids:
            continue
        font_entry = None
        for _ in range(10):
            cand = rng.choice(print_fonts)
            if font_supports_text(cand, text):
                font_entry = cand
                break
        if font_entry is None:
            continue
        gray = render_line_image_u8(text, font_entry, rng.randint(17, 27), rng, augment=(rng.random() < 0.45))
        if rng.random() < 0.35:
            gray = augment_physical_document_crop_u8(gray, "exam", rng)
        ink = bridge.preprocess(gray, dst_h=HEIGHT_V6, max_w=MAX_TRAIN_WIDTH_V6)
        padded = _align_ink_width(ink, align=16, max_w=MAX_TRAIN_WIDTH_V6)
        if padded is None:
            continue
        repeats = sum(1 for a, b in zip(ids, ids[1:]) if a == b)
        if (padded.shape[1] // 2) < len(ids) + repeats + 2:
            continue
        out.append(PreprocessedSample(padded, ids, exam_id, text, raw_gray=(gray if len(out) < 500 else None)))
    return out


def cache_shared_logits_for_pool(
    model: SpikeJamoV6SharedMoeNet,
    pool: Sequence[PreprocessedSample],
    device: torch.device,
    mode: str,
) -> Dict[int, torch.Tensor]:
    model.set_mode(mode)
    model.eval()
    sh_map: Dict[int, torch.Tensor] = {}
    with torch.no_grad():
        by_w: Dict[int, List[PreprocessedSample]] = defaultdict(list)
        for item in pool:
            by_w[int(item.ink_u8.shape[1])].append(item)
        for w_k, w_items in by_w.items():
            ebs = effective_batch_size_for_width(w_k, 32, mode=mode)
            for ci in range(0, len(w_items), ebs):
                c_chunk = w_items[ci : ci + ebs]
                arr_c = np.stack([c.ink_u8 for c in c_chunk], axis=0)[:, None, :, :]
                x_c = torch.from_numpy(arr_c).to(device=device, dtype=torch.float32, non_blocking=True) / 255.0
                _, _, s3_c = model.forward_stem(x_c)
                sh_l, _ = model.shared_expert.forward_from_s3(s3_c)
                sh_cpu = sh_l.detach().to(dtype=torch.float16, device="cpu")
                for idx_c, item_c in enumerate(c_chunk):
                    sh_map[id(item_c)] = sh_cpu[idx_c]
    return sh_map


def main() -> None:
    t0_all = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("ROCm GPU가 필요합니다.")
    if not AIHUB_MANIFEST.exists():
        raise FileNotFoundError(f"AI-Hub 실사 손글씨 매니페스트가 없습니다: {AIHUB_MANIFEST}")

    vocab = load_vocab()
    blank_id = int(vocab["blankId"])
    tmp_dir = OPTIC_ROOT / "runs" / "v6_qat"
    live_log = tmp_dir / "v61_real_hw_progress.log"

    def log(msg: str) -> None:
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        with live_log.open("a", encoding="utf-8") as lf:
            lf.write(line + "\n")

    worker_dll = tmp_dir / f"_v61_worker_{os.getpid()}.dll"
    shutil.copy2(DEFAULT_DLL_PATH, worker_dll)
    bridge = RustPreprocessBridge(worker_dll)

    log(f"[Phase 0] GPU={torch.cuda.get_device_name(0)} | AI-Hub 실사 손글씨 + 수능/실사 QAT 강화 시작")
    base_train, base_val = load_manifest_samples_v6(EXISTING_MOE_MANIFEST, vocab, bridge)
    aihub_train, aihub_val = load_aihub_real_handwriting(AIHUB_MANIFEST, vocab, bridge, max_train=12000, max_val=1000)
    exam_extra = build_exam_and_realphoto_samples(vocab, bridge, count=1600)
    log(
        f"[Data] base_train={len(base_train)}, aihub_real_hw_train={len(aihub_train)}, "
        f"aihub_real_hw_val={len(aihub_val)}, exam_extra={len(exam_extra)}"
    )

    model = SpikeJamoV6SharedMoeNet(
        vocab_size=int(vocab["vocabSize"]),
        d_model=512,
        num_heads=16,
        num_blocks=6,
        shared_gate_q8=96,
    )
    ck_a = torch.load(tmp_dir / "phase_a_ckpt.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(ck_a["model"])
    for dom_id, dom_name in enumerate(DOMAINS):
        sp_p = tmp_dir / f"spec_{dom_name}_done.pt"
        if sp_p.exists():
            ck_sp = torch.load(sp_p, map_location="cpu", weights_only=False)
            model.specialists[dom_id].load_state_dict(ck_sp["state"])
    model.set_mode("snn")
    model.set_qat(True)
    model.eval()
    model = model.to(device)

    slot_head = SlotJamoConsistencyHead(d_model=512).to(device)
    slot_head.load_state_dict(ck_a["slot_head"])

    for m_f in (model.conv1, model.bn1, model.conv2, model.bn2, model.conv3, model.bn3, model.shared_expert):
        for p in m_f.parameters():
            p.requires_grad_(False)
    for sp in model.specialists:
        for p in sp.parameters():
            p.requires_grad_(False)

    init_aihub_val = evaluate_pytorch_val(model, aihub_val, vocab, device)
    log(f"[Before] AI-Hub 실사 손글씨 홀드아웃 Val (기존 v6) = {init_aihub_val}")

    ws = model.shared_gate_q8 / 256.0
    wr = 1.0 - ws
    rng = random.Random(20261214)
    logs_out = []

    # =========================================================================
    # Stage 1: H=48 손글씨 전문가 (`specialists[2]`) AI-Hub 실사 손글씨 집중 QAT
    # =========================================================================
    hw_id = DOM_TO_IDX["handwriting"]
    hw_tail: V6ExpertTail = model.specialists[hw_id]
    for p in hw_tail.parameters():
        p.requires_grad_(True)

    base_hw_train = [s for s in base_train if s.domain_id == hw_id]
    rng.shuffle(base_hw_train)
    # 동결된 T=4 SNN 스템·공유 전문가 + 초장폭(W=960, eff_bs=3) BN 붕괴 원천 차단:
    # 전 에폭 BN 러닝 통계 동결 + 4-스텝 기울기 누적(유효 배치 12~24) + 안정 학습률(1.2e-4 -> 4.5e-5)
    hw_full_pool = aihub_train + base_hw_train[:800]
    hw_opt = torch.optim.AdamW(list(hw_tail.parameters()) + list(slot_head.parameters()), lr=1.2e-4, weight_decay=1e-4)
    best_hw_real = init_aihub_val["handwriting"]
    best_hw_state = copy.deepcopy(hw_tail.state_dict())
    accum_steps = 4

    for ep, mode, in_qat, quota, lr_val in [
        (1, "snn", False, len(hw_full_pool), 1.2e-4),
        (2, "snn", True, 3000, 4.5e-5),
    ]:
        t_ep = time.time()
        ep_pool = hw_full_pool if quota >= len(hw_full_pool) else select_stratified_ohem_subset(hw_full_pool, quota, rng)
        sh_map = cache_shared_logits_for_pool(model, ep_pool, device, mode=mode)
        model.set_mode(mode)
        hw_tail.train()
        freeze_bn_running_stats(hw_tail)
        hw_tail.set_qat(in_qat)
        for pg in hw_opt.param_groups:
            pg["lr"] = lr_val

        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        batches = build_width_batches(ep_pool, batch_size=32, rng=rng, ohem_boost=False, mode=mode)
        loss_sum = 0.0
        steps = 0
        hw_opt.zero_grad(set_to_none=True)
        for bi, chunk in enumerate(batches, 1):
            arr = np.stack([c.ink_u8 for c in chunk], axis=0)[:, None, :, :]
            x = torch.from_numpy(arr).to(device=device, dtype=torch.float32, non_blocking=True) / 255.0
            with torch.no_grad():
                _, _, s3 = model.forward_stem(x)
            sh_logits = torch.stack([sh_map[id(c)] for c in chunk], dim=0).to(
                device=device, dtype=torch.float32, non_blocking=True
            )
            sp_logits, sp_pooled = hw_tail.forward_from_s3(s3)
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
            per_sample_ctc = per_ctc / target_lengths.to(device).clamp_min(1).float()
            for c_obj, sl_v in zip(chunk, per_sample_ctc.detach().cpu().tolist()):
                if math.isfinite(sl_v):
                    c_obj.last_loss = float(sl_v)
            loss_ctc = per_sample_ctc.mean()
            loss_slot = slot_head.compute_loss(sp_pooled.float(), chunk)
            non_blank_prob = 1.0 - log_probs[:, :, blank_id].exp()
            min_den = (target_lengths.to(device).float() / float(max(1, logits.shape[1]))) * 0.62
            loss_anti_blank = F.relu(min_den - non_blank_prob.mean(dim=1)).mean()

            loss = loss_ctc + 0.10 * loss_slot + 0.20 * loss_anti_blank
            lv = float(loss.detach().item())
            if not math.isfinite(lv):
                continue
            (loss / float(accum_steps)).backward()
            loss_sum += lv
            steps += 1
            if bi % accum_steps == 0 or bi == len(batches):
                gn = float(torch.nn.utils.clip_grad_norm_(hw_tail.parameters(), 1.0).item())
                if math.isfinite(gn):
                    hw_opt.step()
                hw_opt.zero_grad(set_to_none=True)
            if bi == 100 or bi % 300 == 0 or bi == len(batches):
                vg = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
                log(f"  [HW({mode},qat={in_qat}) Ep {ep} step {bi}/{len(batches)}] loss={loss_sum/max(1,steps):.4f} vram={vg:.2f}GiB elapsed={time.time()-t_ep:.1f}s")

        del sh_map
        model.set_mode("snn")
        hw_tail.eval()
        hw_tail.set_qat(True)
        real_val_m = evaluate_pytorch_val(model, aihub_val, vocab, device)
        if real_val_m["handwriting"] >= best_hw_real:
            best_hw_real = real_val_m["handwriting"]
            best_hw_state = copy.deepcopy(hw_tail.state_dict())
        rec = {
            "phase": f"RealHW-{mode}",
            "epoch": ep,
            "qat": in_qat,
            "pool": len(ep_pool),
            "meanLoss": round(loss_sum / max(1, steps), 4),
            "aihubRealVal": real_val_m["handwriting"],
            "sec": round(time.time() - t_ep, 1),
        }
        logs_out.append(rec)
        log(f"[RealHW Ep {ep}/2] {json.dumps(rec, ensure_ascii=False)}")

    hw_tail.load_state_dict(best_hw_state)
    hw_tail.eval()
    hw_tail.set_qat(True)
    torch.save({"state": best_hw_state, "best_acc": best_hw_real}, tmp_dir / "spec_handwriting_real_done.pt")
    for p in hw_tail.parameters():
        p.requires_grad_(False)

    # =========================================================================
    # Stage 2: H=48 수능·실사 전문가 (`specialists[3]`) 기호·수식·실사 보강 QAT
    # =========================================================================
    ex_id = DOM_TO_IDX["exam"]
    ex_tail: V6ExpertTail = model.specialists[ex_id]
    for p in ex_tail.parameters():
        p.requires_grad_(True)
    base_ex_train = [s for s in base_train if s.domain_id == ex_id]
    rng.shuffle(base_ex_train)
    ex_pool = base_ex_train[:1800] + exam_extra
    ex_val_items = [v for v in base_val if v.domain_id == ex_id]
    ex_opt = torch.optim.AdamW(list(ex_tail.parameters()) + list(slot_head.parameters()), lr=1.5e-4, weight_decay=1e-4)

    best_ex_acc = evaluate_pytorch_val(model, ex_val_items, vocab, device)["exam"]
    best_ex_state = copy.deepcopy(ex_tail.state_dict())

    for ep, in_qat, quota, lr_val in [(1, False, len(ex_pool), 1.5e-4), (2, True, 1600, 5.5e-5)]:
        t_ep = time.time()
        ep_pool = ex_pool if quota >= len(ex_pool) else select_stratified_ohem_subset(ex_pool, quota, rng)
        sh_map = cache_shared_logits_for_pool(model, ep_pool, device, mode="snn")
        model.set_mode("snn")
        ex_tail.train()
        freeze_bn_running_stats(ex_tail)
        ex_tail.set_qat(in_qat)
        for pg in ex_opt.param_groups:
            pg["lr"] = lr_val

        batches = build_width_batches(ep_pool, batch_size=32, rng=rng, ohem_boost=False, mode="snn")
        loss_sum = 0.0
        steps = 0
        for chunk in batches:
            ex_opt.zero_grad(set_to_none=True)
            arr = np.stack([c.ink_u8 for c in chunk], axis=0)[:, None, :, :]
            x = torch.from_numpy(arr).to(device=device, dtype=torch.float32, non_blocking=True) / 255.0
            with torch.no_grad():
                _, _, s3 = model.forward_stem(x)
            sh_logits = torch.stack([sh_map[id(c)] for c in chunk], dim=0).to(
                device=device, dtype=torch.float32, non_blocking=True
            )
            sp_logits, sp_pooled = ex_tail.forward_from_s3(s3)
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
            per_sample_ctc = per_ctc / target_lengths.to(device).clamp_min(1).float()
            for c_obj, sl_v in zip(chunk, per_sample_ctc.detach().cpu().tolist()):
                if math.isfinite(sl_v):
                    c_obj.last_loss = float(sl_v)
            loss = per_sample_ctc.mean() + 0.10 * slot_head.compute_loss(sp_pooled.float(), chunk)
            loss.backward()
            gn = float(torch.nn.utils.clip_grad_norm_(ex_tail.parameters(), 1.0).item())
            lv = float(loss.detach().item())
            if not (math.isfinite(lv) and math.isfinite(gn)):
                ex_opt.zero_grad(set_to_none=True)
                continue
            ex_opt.step()
            loss_sum += lv
            steps += 1
        del sh_map
        ex_tail.eval()
        ex_tail.set_qat(True)
        cur_ex = evaluate_pytorch_val(model, ex_val_items, vocab, device)["exam"]
        if cur_ex >= best_ex_acc:
            best_ex_acc = cur_ex
            best_ex_state = copy.deepcopy(ex_tail.state_dict())
        rec = {
            "phase": "ExamMathReal",
            "epoch": ep,
            "qat": in_qat,
            "meanLoss": round(loss_sum / max(1, steps), 4),
            "examVal": cur_ex,
            "bestExamVal": best_ex_acc,
            "sec": round(time.time() - t_ep, 1),
        }
        logs_out.append(rec)
        log(f"[ExamMath Ep {ep}/2] {json.dumps(rec, ensure_ascii=False)}")

    ex_tail.load_state_dict(best_ex_state)
    ex_tail.eval()
    ex_tail.set_qat(True)
    torch.save({"state": best_ex_state, "best_acc": best_ex_acc}, tmp_dir / "spec_exam_real_done.pt")
    for p in ex_tail.parameters():
        p.requires_grad_(False)

    # =========================================================================
    # Stage 3: AI-Hub 실사 손글씨 포함 464D Q20 정수 라우터 재보정 + SNI8 v6 직렬화
    # =========================================================================
    model.set_mode("snn")
    model.eval()
    tmp_uncal = tmp_dir / f"tmp_v61_uncal_{os.getpid()}.snnbin"
    export_sni8_v6_zero_fp32(model, tmp_uncal)

    rust_ffi = FastRustZeroFp32(worker_dll)
    router_feat_dim = 8 + model.c3 + model.c1 + model.c2 + 8
    by_dom_r: Dict[int, List[PreprocessedSample]] = defaultdict(list)
    for s in base_train:
        if s.raw_gray is not None:
            by_dom_r[s.domain_id].append(s)
    for s in aihub_train:
        if s.raw_gray is not None:
            by_dom_r[hw_id].append(s)
    router_sub: List[PreprocessedSample] = []
    for d_i in range(4):
        pool_d = by_dom_r[d_i]
        rng.shuffle(pool_d)
        router_sub.extend(pool_d[:1400])

    tmp_c = str(tmp_uncal).encode("utf-8")

    def ext_one(s: PreprocessedSample) -> Tuple[np.ndarray, int]:
        return rust_ffi.extract_q20(tmp_c, s.raw_gray, feat_dim=router_feat_dim), s.domain_id

    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        r_pairs = list(ex.map(ext_one, router_sub))
    x_q20 = np.stack([p[0] for p in r_pairs], axis=0)
    y_dom = np.array([p[1] for p in r_pairs], dtype=np.int64)
    w_q16, b_q36, r_acc = fit_q20_router(x_q20, y_dom, handwriting_margin_bias=-0.12)
    tmp_uncal.unlink(missing_ok=True)
    log(f"[Router] AI-Hub 실사 손글씨 포함 464D Q20 라우터 보정 완료: train_acc={r_acc:.4f}")

    out_weights = OPTIC_ROOT / "native-ocr" / "weights" / "synapse_ko_snn_v6_moe_int8.snnbin"
    final_bytes = export_sni8_v6_zero_fp32(model, out_weights, router_weights_q16=w_q16, router_bias_q36=b_q36)

    v61_base_val = evaluate_rust_sni8_val(rust_ffi, out_weights, base_val)
    v61_aihub_val = evaluate_rust_sni8_val(rust_ffi, out_weights, aihub_val)

    rep_out = OPTIC_ROOT / "training" / "sni8_v61_real_hw_report.json"
    report = {
        "ok": True,
        "version": "v6.1-real-handwriting-exam",
        "weightsPath": str(out_weights),
        "weightsBytes": final_bytes,
        "weightsMiB": round(final_bytes / (1024 * 1024), 2),
        "fp32WeightBytes": 0,
        "aihubRealTrain": len(aihub_train),
        "aihubRealVal": len(aihub_val),
        "initAihubPytorchVal": init_aihub_val,
        "v61RustBaseVal": v61_base_val,
        "v61RustAihubRealVal": v61_aihub_val,
        "routerTrainAcc": round(r_acc, 5),
        "logs": logs_out,
        "wallClockSec": round(time.time() - t0_all, 2),
    }
    rep_out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    log(
        f"[Done] v6.1 완료: baseVal={v61_base_val} | aihubRealVal={v61_aihub_val} | "
        f"용량={report['weightsMiB']}MiB | 소요={report['wallClockSec']}s"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    try:
        main()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)
    except BaseException:
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)
