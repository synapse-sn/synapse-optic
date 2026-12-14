"""
AMD Radeon RX 9060 XT (ROCm gfx1200) 기반 Synapse SNN-OCR 20MB (SNOC v2) 대규모 학습 & Parity 검증기
- 아키텍처: Conv2d(1->64->128->256->320) + 5x Positional-DwConv1d(k=5) SDSA 블록 (d_model=320, heads=8, 20.18 MB)
- 데이터셋: 인쇄 명조/고딕 25종 + 실제 한국어 손글씨 OFL 폰트 14종, 글리프 검증(두부 0%) 56,000 라인 학습
"""

import argparse
import json
import math
import os
import random
import shutil
import time
from typing import Dict, List, Optional, Tuple

# 시스템 전역 HSA_OVERRIDE_GFX_VERSION 충돌 방지 (ROCm 미설치 CPU 환경에서도 무해)
os.environ.pop("HSA_OVERRIDE_GFX_VERSION", None)
if os.environ.get("SYNAPSE_SNN_DEVICE", "").lower() == "cpu":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["HIP_VISIBLE_DEVICES"] = ""
else:
    os.environ.setdefault("HIP_VISIBLE_DEVICES", "0")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from gpu_accelerator import (
    TrainingAcceleratorInfo,
    VramBucketCache,
    detect_training_accelerator,
    generate_dataset_parallel,
)
from model_spike_jamo import (
    SpikeJamoOcrNet,
    export_snnbin,
    greedy_ctc_decode,
    levenshtein_distance,
    load_vocab,
    load_warm_start_checkpoint,
    text_to_jamo_ids,
)
from synth_ko_doc_gen import (
    discover_font_pools,
    font_supports_text,
    render_handwriting_line_u8,
    render_line_image_u8,
    sample_document_line,
)
from verify_snnbin_parity import verify_folded_and_held_out_parity

OPTIC_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WEIGHTS_OUT_PATH = os.path.join(OPTIC_DIR, "native-ocr", "weights", "synapse_ko_snn_v1.snnbin")
RUST_DLL_PATH = os.path.join(OPTIC_DIR, "native-ocr", "target", "release", "synapse_snn_ocr.dll")
REPORT_OUT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "rocm_training_report.json")

WIDTH_BUCKETS = [64, 128, 192, 256, 320, 384, 512]


def bucket_pad_width(w: int) -> int:
    for bw in WIDTH_BUCKETS:
        if w <= bw:
            return bw
    return 512


def _pick_supported_font(
    pool: List[Tuple[str, int]],
    fallback_pool: List[Tuple[str, int]],
    text: str,
    rng: random.Random,
) -> Optional[Tuple[str, int]]:
    for _ in range(8):
        cand = rng.choice(pool)
        if font_supports_text(cand, text):
            return cand
    for cand in fallback_pool:
        if font_supports_text(cand, text):
            return cand
    return None


def generate_split_dataset(
    vocab: Dict,
    fonts: List[Tuple[str, int]],
    count: int,
    seed: int,
    augment: bool,
    print_fonts: Optional[List[Tuple[str, int]]] = None,
    hand_fonts: Optional[List[Tuple[str, int]]] = None,
    seq_stride: int = 2,
    hand_ratio_override: Optional[float] = None,
) -> Dict[int, List[Tuple[np.ndarray, List[int], str]]]:
    """길이 버킷별 (u8 [32, W] 이미지, 자모 토큰 ID 열, 정답 문자열) 데이터셋 생성"""
    rng = random.Random(seed)
    np.random.seed(seed)
    buckets: Dict[int, List[Tuple[np.ndarray, List[int], str]]] = {bw: [] for bw in WIDTH_BUCKETS}

    if print_fonts is None or hand_fonts is None:
        p_pool, h_pool = discover_font_pools()
    else:
        p_pool, h_pool = print_fonts, hand_fonts

    hand_ratio = hand_ratio_override if hand_ratio_override is not None else (0.35 if augment else 0.25)

    attempts = 0
    generated = 0
    while generated < count and attempts < count * 2:
        attempts += 1
        use_hand = rng.random() < hand_ratio
        style = "handwriting" if use_hand else "print"
        text = sample_document_line(rng, vocab, split="train" if augment else "val", style=style)
        ids = text_to_jamo_ids(text, vocab)
        if not ids:
            continue

        target_pool = h_pool if use_hand else p_pool
        font_entry = _pick_supported_font(target_pool, p_pool, text, rng)
        if font_entry is None:
            continue
        # 만약 선택된 폰트가 인쇄 풀로 폴백되었다면 스타일도 정합하게 맞춤
        is_actual_hand_font = font_entry in h_pool

        if use_hand:
            fsize = rng.randint(20, 30) if augment else rng.randint(21, 27)
            img_u8 = render_handwriting_line_u8(text, font_entry, fsize, rng, augment=augment)
        else:
            fsize = rng.randint(17, 27) if (augment and not is_actual_hand_font) else rng.randint(18, 25)
            img_u8 = render_line_image_u8(text, font_entry, fsize, rng, augment=augment)

        bw = bucket_pad_width(img_u8.shape[1])
        if img_u8.shape[1] != bw:
            canvas = np.full((32, bw), 255, dtype=np.uint8)
            canvas[:, : img_u8.shape[1]] = img_u8[:, :bw]
            img_u8 = canvas

        repeats = sum(1 for i in range(1, len(ids)) if ids[i] == ids[i - 1])
        if (bw // max(1, seq_stride)) < len(ids) + repeats + 4:
            continue
        buckets[bw].append((img_u8, ids, text))
        generated += 1

    return {bw: items for bw, items in buckets.items() if len(items) > 0}


def subsample_buckets(
    buckets: Dict[int, List[Tuple[np.ndarray, List[int], str]]],
    max_total: int,
    seed: int,
) -> Dict[int, List[Tuple[np.ndarray, List[int], str]]]:
    """Stage B 스파이크 미세조정을 위해 버킷 비율을 보존하며 서브샘플링"""
    cur_total = sum(len(v) for v in buckets.values())
    if cur_total <= max_total:
        return buckets
    rng = random.Random(seed)
    ratio = max_total / float(max(1, cur_total))
    out: Dict[int, List[Tuple[np.ndarray, List[int], str]]] = {}
    for bw, items in buckets.items():
        k = max(1, int(round(len(items) * ratio)))
        out[bw] = rng.sample(items, min(len(items), k))
    return out


def iter_bucket_batches(
    buckets: Dict[int, List[Tuple[np.ndarray, List[int], str]]],
    batch_size: int,
    shuffle: bool,
    rng: random.Random,
    seq_stride: int = 2,
):
    """동일 폭 버킷 단위 미니배치 이터레이터"""
    batches = []
    for bw, items in buckets.items():
        idxs = list(range(len(items)))
        if shuffle:
            rng.shuffle(idxs)
        for s in range(0, len(idxs), batch_size):
            batches.append((bw, [items[i] for i in idxs[s : s + batch_size]]))

    if shuffle:
        rng.shuffle(batches)

    for bw, sub in batches:
        b = len(sub)
        imgs_u8 = np.stack([x[0] for x in sub], axis=0)
        x_f32 = 1.0 - imgs_u8.astype(np.float32) / 255.0
        x_tensor = torch.from_numpy(x_f32).unsqueeze(1)

        tgt_lens_list: List[int] = [len(ids) for _, ids, _ in sub]
        max_t = max(1, max(tgt_lens_list))
        tgts_2d = torch.ones((b, max_t), dtype=torch.long)
        texts: List[str] = []
        for row_i, (_, ids, txt) in enumerate(sub):
            tgts_2d[row_i, : len(ids)] = torch.tensor(ids, dtype=torch.long)
            texts.append(txt)

        seq_len = bw // max(1, seq_stride)
        in_lens = torch.full((b,), seq_len, dtype=torch.long)
        yield (
            x_tensor,
            tgts_2d,
            in_lens,
            torch.tensor(tgt_lens_list, dtype=torch.long),
            texts,
            imgs_u8,
        )


@torch.no_grad()
def evaluate_model(
    model: SpikeJamoOcrNet,
    val_buckets,
    vocab: Dict,
    device: torch.device,
    mode: str,
    use_bf16: bool = True,
) -> Dict:
    model.eval()
    model.set_mode(mode)
    total_chars = 0
    total_edits = 0
    exact_matches = 0
    total_samples = 0
    firing_rates = []

    for x_cpu, _, _, _, gt_texts, _ in iter_bucket_batches(
        val_buckets, batch_size=64, shuffle=False, rng=random.Random(0), seq_stride=model.seq_stride
    ):
        x = x_cpu.to(device)
        if use_bf16 and device.type in ("cuda", "cpu"):
            with torch.amp.autocast(device.type, dtype=torch.bfloat16):
                logits = model(x)
        else:
            logits = model(x.float())
        preds = greedy_ctc_decode(logits.float(), vocab)
        if mode == "snn":
            firing_rates.append(model.get_mean_firing_rate())

        for pred, gt in zip(preds, gt_texts):
            total_samples += 1
            if pred == gt:
                exact_matches += 1
            total_chars += max(1, len(gt))
            total_edits += levenshtein_distance(pred, gt)

    cer = total_edits / max(1, total_chars)
    acc = max(0.0, 1.0 - cer)
    mean_fr = float(sum(firing_rates) / max(1, len(firing_rates))) if firing_rates else 0.0
    return {
        "mode": mode,
        "samples": total_samples,
        "cer": round(cer, 5),
        "accuracyOneMinusCer": round(acc, 5),
        "exactLineMatchRate": round(exact_matches / max(1, total_samples), 4),
        "meanFiringRate": round(mean_fr, 4),
        "spikeSparsity": round(1.0 - mean_fr, 4) if mode == "snn" else None,
    }


def resolve_compute_backend(requested: str = "auto") -> Tuple[torch.device, str, TrainingAcceleratorInfo]:
    """NVIDIA CUDA / AMD ROCm HIP / Apple MPS / 순수 멀티코어 CPU 자동 인식 (Zero-ONNX)"""
    accel = detect_training_accelerator(requested)
    if accel.fallback_reason:
        print(f"[Accelerator] {accel.fallback_reason}", flush=True)
    label = f"{accel.device_name} ({accel.selected_backend})"
    return accel.device, label, accel


def parse_cli_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Synapse SNN-OCR 하드웨어 독립형 학습기 (순수 CPU / MPS / CUDA / ROCm 모두 지원)"
    )
    parser.add_argument(
        "--device",
        type=str,
        default=os.environ.get("SYNAPSE_SNN_DEVICE", "auto"),
        choices=["auto", "cpu", "cuda", "rocm", "mps"],
        help="연산 백엔드 선택 (기본값: auto — ROCm 없어도 순수 CPU로 즉시 동작)",
    )
    parser.add_argument(
        "--profile",
        type=str,
        default="v3_90",
        choices=["v3_90", "v3_resume", "v3_stage_b", "full", "cpu_compact", "smoke"],
        help="학습 프로파일 (v3_90, v3_resume, v3_stage_b: Stage B T=4 LIF 집중 수렴, full, cpu_compact, smoke)",
    )
    parser.add_argument(
        "--snoc-version",
        type=int,
        default=3,
        choices=[2, 3],
        help=".snnbin 아키텍처 버전 (3: 고해상도 stride_w=2 기본값, 2: 구형 stride_w=4)",
    )
    parser.add_argument(
        "--warm-start",
        type=str,
        default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "stage_a_qcfs_20mb.pt"),
        help="사전학습 백본 체크포인트 경로 (존재 시 무손실 전이 학습 수행)",
    )
    parser.add_argument(
        "--weights-out",
        type=str,
        default=WEIGHTS_OUT_PATH,
        help="출력 .snnbin 파일 경로",
    )
    parser.add_argument(
        "--report-out",
        type=str,
        default=REPORT_OUT_PATH,
        help="학습 리포트 JSON 저장 경로",
    )
    parser.add_argument(
        "--skip-backup",
        action="store_true",
        help="기존 가중치 백업 생략 여부",
    )
    return parser.parse_args()


def main():
    args = parse_cli_args()
    device, backend_name, accel_info = resolve_compute_backend(args.device)
    is_cuda = device.type == "cuda"
    use_amp_bf16 = accel_info.bf16_amp_enabled
    conv2_stride_w = 1 if int(args.snoc_version) >= 3 else 2
    seq_stride = 2 * conv2_stride_w
    print(
        f"[Backend] Zero-ONNX 가속 활성화: {backend_name} | SNOC=v{args.snoc_version}(seq_stride={seq_stride}) | vendor={accel_info.vendor} | VRAM={accel_info.vram_total_mb}MB | bf16_amp={use_amp_bf16}",
        flush=True,
    )

    vocab = load_vocab()
    print_fonts, hand_fonts = discover_font_pools()
    all_fonts = print_fonts + hand_fonts
    print(
        f"[Data] 어휘집={vocab['vocabSize']} | 인쇄 폰트={len(print_fonts)}종 | 손글씨·궁체 폰트={len(hand_fonts)}종",
        flush=True,
    )

    weights_out_path = os.path.abspath(args.weights_out)
    report_out_path = os.path.abspath(args.report_out)

    if not args.skip_backup and weights_out_path == os.path.abspath(WEIGHTS_OUT_PATH):
        bak_v2_path = os.path.join(os.path.dirname(WEIGHTS_OUT_PATH), "synapse_ko_snn_v2_20mb.bak")
        if os.path.exists(WEIGHTS_OUT_PATH) and not os.path.exists(bak_v2_path):
            shutil.copy2(WEIGHTS_OUT_PATH, bak_v2_path)
            print(f"[Backup] 기존 SNOC v2 20MB 가중치 백업 완료: {bak_v2_path}", flush=True)

    stage_b_max_samples = None
    stage_a_lr = 1.2e-3
    stage_b_lr = 3.0e-4
    warm_start_active = bool(
        args.warm_start and os.path.exists(args.warm_start) and args.profile in ("v3_90", "v3_resume", "v3_stage_b", "full")
    )
    if warm_start_active:
        # RDNA 4(gfx1200)에서 사전학습 가중치 고해상도 미세조정 시 bf16 러닝 통계 오염 및 발산 원천 차단
        use_amp_bf16 = False

    train_seed = 20261201
    if args.profile == "smoke":
        train_count, val_count = 64, 24
        model_cfg = dict(c1=32, c2=64, c3=128, d_model=128, num_heads=4, num_blocks=2)
        stage_a_epochs, stage_a_batch = 1, 16
        stage_b_epochs, stage_b_batch = 1, 8
    elif args.profile == "cpu_compact":
        train_count, val_count = 4800, 300
        model_cfg = dict(c1=48, c2=96, c3=160, d_model=192, num_heads=6, num_blocks=3)
        stage_a_epochs, stage_a_batch = 8, 32
        stage_b_epochs, stage_b_batch = 4, 16
    elif args.profile == "v3_stage_b":
        train_count, val_count = 28000, 1000
        train_seed = 20261209
        model_cfg = dict(c1=64, c2=128, c3=256, d_model=320, num_heads=10, num_blocks=5)
        stage_a_epochs = 0
        stage_a_batch = 64 if is_cuda else 32
        stage_a_lr = 1.0e-4
        stage_b_epochs = 3
        stage_b_batch = 20 if is_cuda else 16
        stage_b_lr = 2.2e-4
        stage_b_max_samples = None
    elif args.profile == "v3_resume":
        train_count, val_count = 64000, 1000
        train_seed = 20261205
        model_cfg = dict(c1=64, c2=128, c3=256, d_model=320, num_heads=10, num_blocks=5)
        stage_a_epochs = 2
        stage_a_batch = 64 if is_cuda else 32
        stage_a_lr = 1.0e-4
        stage_b_epochs = 3
        stage_b_batch = 24 if is_cuda else 16
        stage_b_lr = 1.0e-4
        stage_b_max_samples = 16000
    elif args.profile == "v3_90":
        train_count, val_count = 64000, 1000
        model_cfg = dict(c1=64, c2=128, c3=256, d_model=320, num_heads=10, num_blocks=5)
        stage_a_epochs = 6
        stage_a_batch = 64 if is_cuda else 32
        stage_a_lr = 2.5e-4 if warm_start_active else 8.0e-4
        stage_b_epochs = 3
        stage_b_batch = 24 if is_cuda else 16
        stage_b_lr = 1.0e-4
        stage_b_max_samples = 16000
    else:
        train_count, val_count = 56000, 900
        model_cfg = dict(c1=64, c2=128, c3=256, d_model=320, num_heads=10, num_blocks=5)
        stage_a_epochs = 18
        stage_a_batch = 64 if is_cuda else 32
        stage_b_epochs = 6
        stage_b_batch = 32 if is_cuda else 16

    t_data0 = time.perf_counter()
    train_buckets = generate_dataset_parallel(
        lambda cnt, sd: generate_split_dataset(
            vocab,
            all_fonts,
            count=cnt,
            seed=sd,
            augment=True,
            print_fonts=print_fonts,
            hand_fonts=hand_fonts,
            seq_stride=seq_stride,
        ),
        total_count=train_count,
        base_seed=train_seed,
        width_buckets=WIDTH_BUCKETS,
    )
    val_buckets = generate_dataset_parallel(
        lambda cnt, sd: generate_split_dataset(
            vocab,
            all_fonts,
            count=cnt,
            seed=sd,
            augment=False,
            print_fonts=print_fonts,
            hand_fonts=hand_fonts,
            seq_stride=seq_stride,
        ),
        total_count=val_count,
        base_seed=999999,
        width_buckets=WIDTH_BUCKETS,
    )
    train_total = sum(len(v) for v in train_buckets.values())
    val_total = sum(len(v) for v in val_buckets.values())
    train_cache = VramBucketCache(train_buckets, accel_info)
    print(
        f"[Data] 생성 완료 ({time.perf_counter() - t_data0:.2f}s): 학습={train_total}라인, 검증(Held-Out)={val_total}라인 | VRAM 상주={train_cache.vram_resident}",
        flush=True,
    )

    model = SpikeJamoOcrNet(
        vocab_size=int(vocab["vocabSize"]),
        time_steps=4,
        conv2_stride_w=conv2_stride_w,
        **model_cfg,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[Model] SpikeJamoOcrNet 초기화 ({args.profile}, SNOC v{args.snoc_version}): params={n_params:,}", flush=True)

    if warm_start_active:
        model_cpu = model.cpu()
        full_cnt, part_cnt = load_warm_start_checkpoint(model_cpu, args.warm_start)
        model = model_cpu.to(device)
        print(
            f"[Warm-Start] 사전학습 가중치 승계 완료 ({args.warm_start}): 전체일치={full_cnt}개, 어휘확장부분일치={part_cnt}개",
            flush=True,
        )

    stage_a_ckpt = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        f"stage_a_qcfs_{args.profile}.pt" if args.profile not in ("full", "v3_90", "v3_resume", "v3_stage_b") else "stage_a_qcfs_v3_20mb.pt",
    )
    ctc_loss_fn = nn.CTCLoss(blank=int(vocab["blankId"]), zero_infinity=True)

    if is_cuda:
        torch.cuda.reset_peak_memory_stats(device)
    rng = random.Random(42)

    # === Stage A: QCFS (L=4) 사전학습 / 고해상도 전이학습 ===
    model.set_mode("qcfs")
    steps_per_epoch = max(1, sum((len(v) + stage_a_batch - 1) // stage_a_batch for v in train_buckets.values()))
    optimizer = torch.optim.AdamW(model.parameters(), lr=stage_a_lr, weight_decay=1e-4)
    if warm_start_active:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=max(1, stage_a_epochs * steps_per_epoch),
            eta_min=1.5e-5,
        )
    else:
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=stage_a_lr,
            epochs=stage_a_epochs,
            steps_per_epoch=steps_per_epoch,
            pct_start=0.15,
        )

    t_train0 = time.perf_counter()
    best_a_acc = -1.0
    best_a_state = None
    stage_a_val = None
    print(
        f"[Stage A] QCFS(L=4) 고해상도 학습 시작 ({stage_a_epochs} epochs, batch={stage_a_batch}, lr={stage_a_lr}, fp32={not use_amp_bf16}, device={device})...",
        flush=True,
    )
    for ep in range(1, stage_a_epochs + 1):
        model.train()
        ep_loss = 0.0
        n_batches = 0
        skipped_batches = 0
        for x, tgts_d, in_lens_cpu, tgt_lens_cpu, _ in train_cache.iter_batches(
            stage_a_batch, True, rng, seq_stride=seq_stride
        ):
            optimizer.zero_grad(set_to_none=True)
            if use_amp_bf16 and is_cuda:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    logits = model(x)
            else:
                logits = model(x.float())
            log_probs = F.log_softmax(logits.float(), dim=-1).transpose(0, 1)
            loss = ctc_loss_fn(log_probs, tgts_d, in_lens_cpu, tgt_lens_cpu)
            loss_val = float(loss.detach().item())
            if not math.isfinite(loss_val):
                skipped_batches += 1
                scheduler.step()
                continue
            loss.backward()
            grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0 if warm_start_active else 2.0).item())
            if not math.isfinite(grad_norm):
                skipped_batches += 1
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                continue
            optimizer.step()
            scheduler.step()
            ep_loss += loss_val
            n_batches += 1

        val_a = evaluate_model(model, val_buckets, vocab, device, "qcfs", use_bf16=False)
        cur_lr = float(optimizer.param_groups[0]["lr"])
        print(
            f"  [Stage A Ep {ep:02d}/{stage_a_epochs}] loss={ep_loss/max(1,n_batches):.4f} | val(1-CER)={val_a['accuracyOneMinusCer']:.4f} | exact={val_a['exactLineMatchRate']:.3f} | lr={cur_lr:.2e} | skip={skipped_batches}",
            flush=True,
        )
        if val_a["accuracyOneMinusCer"] >= best_a_acc:
            best_a_acc = val_a["accuracyOneMinusCer"]
            best_a_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            stage_a_val = val_a
            torch.save(best_a_state, stage_a_ckpt)

    if best_a_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_a_state.items()})
    if stage_a_val is None:
        stage_a_val = evaluate_model(model, val_buckets, vocab, device, "qcfs", use_bf16=False)
    if is_cuda:
        torch.cuda.empty_cache()

    # === Stage B: T=4 실제 이진 스파이크 LIF + ATan Surrogate 미세조정 ===
    train_b_buckets = (
        subsample_buckets(train_buckets, stage_b_max_samples, seed=20261202)
        if stage_b_max_samples is not None
        else train_buckets
    )
    train_b_cache = VramBucketCache(train_b_buckets, accel_info) if stage_b_max_samples is not None else train_cache
    model.set_mode("snn")
    init_snn_val = evaluate_model(model, val_buckets, vocab, device, "snn", use_bf16=False)
    best_acc = init_snn_val["accuracyOneMinusCer"]
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    print(
        f"[Stage B Init] Stage A 승계 직후 T=4 SNN val(1-CER)={best_acc:.4f} | exact={init_snn_val['exactLineMatchRate']:.3f}",
        flush=True,
    )

    steps_per_epoch_b = max(1, sum((len(v) + stage_b_batch - 1) // stage_b_batch for v in train_b_buckets.values()))
    opt_b = torch.optim.AdamW(model.parameters(), lr=stage_b_lr, weight_decay=1e-4)
    sched_b = torch.optim.lr_scheduler.CosineAnnealingLR(opt_b, T_max=max(1, stage_b_epochs * steps_per_epoch_b), eta_min=1e-5)

    print(
        f"[Stage B] T=4 LIF + ATan Surrogate SNN 미세조정 시작 ({stage_b_epochs} epochs, lines={sum(len(v) for v in train_b_buckets.values())}, batch={stage_b_batch}, lr={stage_b_lr})...",
        flush=True,
    )

    for ep in range(1, stage_b_epochs + 1):
        model.train()
        ep_loss = 0.0
        n_batches = 0
        for x, tgts_d, in_lens_cpu, tgt_lens_cpu, _ in train_b_cache.iter_batches(
            stage_b_batch, True, rng, seq_stride=seq_stride
        ):
            opt_b.zero_grad(set_to_none=True)
            if use_amp_bf16 and is_cuda:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    logits = model(x)
            else:
                logits = model(x.float())
            log_probs = F.log_softmax(logits.float(), dim=-1).transpose(0, 1)
            loss = ctc_loss_fn(log_probs, tgts_d, in_lens_cpu, tgt_lens_cpu)
            loss_val = float(loss.detach().item())
            if not math.isfinite(loss_val):
                sched_b.step()
                continue
            loss.backward()
            grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
            if not math.isfinite(grad_norm):
                opt_b.zero_grad(set_to_none=True)
                sched_b.step()
                continue
            opt_b.step()
            sched_b.step()
            ep_loss += loss_val
            n_batches += 1

        val_b = evaluate_model(model, val_buckets, vocab, device, "snn", use_bf16=False)
        print(
            f"  [Stage B Ep {ep:02d}/{stage_b_epochs}] loss={ep_loss/max(1,n_batches):.4f} | val(1-CER)={val_b['accuracyOneMinusCer']:.4f} | exact={val_b['exactLineMatchRate']:.3f} | firingRate={val_b['meanFiringRate']:.3f}",
            flush=True,
        )
        if val_b["accuracyOneMinusCer"] >= best_acc:
            best_acc = val_b["accuracyOneMinusCer"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            stage_b_ckpt = os.path.join(os.path.dirname(os.path.abspath(__file__)), "stage_b_snn_v3_20mb.pt")
            torch.save(best_state, stage_b_ckpt)

    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

    pre_recal_val = evaluate_model(model, val_buckets, vocab, device, "snn", use_bf16=False)
    pre_recal_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    # FP32 정밀 BatchNorm 러닝 통계 재보정 (Folded .snnbin FP32 정합성 극대화)
    model.train()
    model.set_mode("snn")
    with torch.no_grad():
        for step_i, (x_dev, _, _, _, _) in enumerate(
            train_b_cache.iter_batches(stage_b_batch, True, rng, seq_stride=seq_stride)
        ):
            _ = model(x_dev.float())
            if step_i >= 50:
                break

    final_snn_val = evaluate_model(model, val_buckets, vocab, device, "snn", use_bf16=False)
    if final_snn_val["accuracyOneMinusCer"] < pre_recal_val["accuracyOneMinusCer"] - 0.002:
        model.load_state_dict({k: v.to(device) for k, v in pre_recal_state.items()})
        final_snn_val = pre_recal_val

    train_sec = time.perf_counter() - t_train0
    peak_vram_mb = (torch.cuda.max_memory_allocated(device) / (1024 * 1024)) if is_cuda else 0.0

    min_export_acc = 0.85 if args.profile in ("v3_90", "v3_resume", "v3_stage_b", "full") else 0.0
    if final_snn_val["accuracyOneMinusCer"] < min_export_acc:
        raise RuntimeError(
            f"학습 검증 정확도 미달({final_snn_val['accuracyOneMinusCer']:.4f} < {min_export_acc:.2f}): 기존 가중치 보호를 위해 .snnbin 내보내기를 중단합니다."
        )

    os.makedirs(os.path.dirname(weights_out_path), exist_ok=True)
    export_snnbin(model, weights_out_path)
    snnbin_bytes = os.path.getsize(weights_out_path)
    print(f"[Export] .snnbin 저장 완료: {weights_out_path} ({snnbin_bytes / (1024*1024):.2f} MB)", flush=True)

    parity_out = verify_folded_and_held_out_parity(
        val_buckets=val_buckets,
        vocab=vocab,
        weights_path=weights_out_path,
        dll_path=RUST_DLL_PATH,
        python_val_acc=final_snn_val["accuracyOneMinusCer"],
    )
    parity = parity_out["parity"]
    rust_held_out_val = parity_out["rustHeldOutVal"]
    print(
        f"[Parity] Folded 일치={parity['exactFloatMatches']}/{parity['checkedSamples']} | Cosine={parity['meanCosineSimilarity']} | Rust Val(1-CER)={rust_held_out_val['accuracyOneMinusCer']} (Δ={parity['accuracyParityDelta']})",
        flush=True,
    )

    report = {
        "backend": backend_name,
        "selectedAccelerator": accel_info.selected_backend,
        "vendor": accel_info.vendor,
        "onnxLoaded": False,
        "vramResidentDataset": train_cache.vram_resident,
        "bf16AmpEnabled": use_amp_bf16,
        "deviceType": device.type,
        "rocmRequired": False,
        "profile": args.profile,
        "torchVersion": torch.__version__,
        "hipVersion": accel_info.hip_version,
        "cudaVersion": accel_info.cuda_version,
        "trainLines": train_total,
        "valLines": val_total,
        "totalTrainingSec": round(train_sec, 2),
        "peakVramMb": round(peak_vram_mb, 1),
        "weightsFile": weights_out_path,
        "weightsSizeMb": round(snnbin_bytes / (1024 * 1024), 3),
        "stageAQcfsVal": stage_a_val,
        "finalSnnVal": final_snn_val,
        "rustHeldOutVal": rust_held_out_val,
        "pythonRustParity": parity,
    }
    os.makedirs(os.path.dirname(report_out_path), exist_ok=True)
    with open(report_out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    os._exit(0)


if __name__ == "__main__":
    main()
