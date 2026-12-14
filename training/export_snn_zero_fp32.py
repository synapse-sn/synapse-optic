#!/usr/bin/env python3
"""
Synapse SNN-OCR / SNN-MoE 100% 무부동소수점(Zero-FP32) 순수 정수(`SNI8` v3 / v4) 양자화 및 고도화 보정 익스포터
- 대상: `SNOC v3` 단일 모델 (20.26 MB -> ~5.1 MB) 및 `SNOC v4` 4-전문가 MoE (76.8 MiB -> ~19.4 MiB)
- 고도화 기법:
  1) 채널별 최적 클리핑 그리드 탐색 (Optimal L2 Clipping Search): 이상치 시냅스로 인한 양자화 해상도 손실 방지
  2) 활성화 인지 1차 모멘트 막전위 드리프트 보정 (Activation-Aware Mean-Drift Bias Compensation):
     학습 분할(train split) 소량 샘플의 실제 채널별 발화율 r_k를 측정하여 E[Delta W * r] = 0 이 되도록 편향 정밀 보정
  3) 대수적 역치 흡수 (Algebraic Threshold Absorption): 출력 뉴런별 스케일을 정수 역치(theta_i32)에 완전 흡수
"""

from __future__ import annotations

import argparse
import json
import os
import struct
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

SNOC_MAGIC = b"SNOC"
SNI8_MAGIC = b"SNI8"
ROUTER_BASE_FEATURES = 8
EXPERT_COUNT = 4
CLIP_GRID = np.array([0.84, 0.87, 0.90, 0.92, 0.94, 0.96, 0.98, 0.99, 1.00], dtype=np.float64)


def expected_sni8_bytes(
    version: int,
    vocab: int,
    c1: int,
    c2: int,
    c3: int,
    d: int,
    blocks: int,
    router_feat_dim: int = 0,
) -> int:
    conv_b = lambda out_c, in_c: 9 * out_c * in_c + 8 * out_c
    lin_b = lambda out_d, in_d: out_d * in_d + 8 * out_d
    stem = conv_b(c1, 1) + conv_b(c2, c1) + conv_b(c3, c2)
    pos_dw = 4 * d + 5 * d + 4 * d + 4 * d
    one_blk = (
        pos_dw
        + 4 * d
        + 3 * lin_b(d, d)
        + 4 * d
        + lin_b(d, d)
        + 4 * d
        + lin_b(2 * d, d)
        + lin_b(d, 2 * d)
    )
    ctc = vocab * d + 8 * vocab
    tail = conv_b(d, c3) + blocks * one_blk + 4 * d + ctc
    if version == 4:
        router = 4 + EXPERT_COUNT * (4 * router_feat_dim + 8)
        return 48 + stem + router + EXPERT_COUNT * (4 + tail)
    return 48 + stem + tail


def optimal_symmetric_int8_per_row(
    w_2d: np.ndarray,
    enable_clip_search: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    [rows, cols] FP32 행렬에 대해 행별 최적 클리핑 INT8 가중치 q_i8 [rows, cols]와
    행별 실수 스텝 scale [rows] (w_hat = q_i8 * scale[:, None]) 반환.
    """
    w = np.asarray(w_2d, dtype=np.float64)
    rows, _ = w.shape
    max_abs = np.max(np.abs(w), axis=1)
    safe_max = np.where(max_abs > 1e-10, max_abs, 1e-4)

    if not enable_clip_search:
        scales = safe_max / 127.0
        q = np.clip(np.rint(w / scales[:, None]), -127, 127).astype(np.int8)
        return q, scales

    best_scales = safe_max / 127.0
    best_q = np.clip(np.rint(w / best_scales[:, None]), -127, 127)
    best_err = np.sum((w - best_q * best_scales[:, None]) ** 2, axis=1)

    for alpha in CLIP_GRID[:-1]:
        cand_scales = (safe_max * float(alpha)) / 127.0
        cand_q = np.clip(np.rint(w / cand_scales[:, None]), -127, 127)
        cand_err = np.sum((w - cand_q * cand_scales[:, None]) ** 2, axis=1)
        improved = cand_err < best_err
        if np.any(improved):
            best_err = np.where(improved, cand_err, best_err)
            best_scales = np.where(improved, cand_scales, best_scales)
            best_q[improved] = cand_q[improved]

    # 완전 영행(max_abs <= 1e-10)은 정확히 0으로 보존
    zero_rows = max_abs <= 1e-10
    if np.any(zero_rows):
        best_q[zero_rows] = 0
        best_scales[zero_rows] = 0.0

    return best_q.astype(np.int8), best_scales


def compensate_bias_drift(
    w_fp: np.ndarray,
    q_i8: np.ndarray,
    scales: np.ndarray,
    bias_fp: np.ndarray,
    mean_input: Optional[np.ndarray],
) -> np.ndarray:
    """활성화 기댓값 E[x]가 주어졌을 때 E[(W - W_hat) @ x] 막전위 편향을 보정합니다."""
    b = np.asarray(bias_fp, dtype=np.float64).copy()
    if mean_input is None:
        return b
    r = np.asarray(mean_input, dtype=np.float64).reshape(-1)
    if r.shape[0] != w_fp.shape[1]:
        return b
    w_hat = q_i8.astype(np.float64) * scales[:, None]
    drift = (w_fp.astype(np.float64) - w_hat) @ r
    return b + drift


class SnocReader:
    def __init__(self, data: bytes):
        self.data = data
        self.pos = 0

    def read_u32(self) -> int:
        v = struct.unpack_from("<I", self.data, self.pos)[0]
        self.pos += 4
        return int(v)

    def read_f32(self) -> float:
        v = struct.unpack_from("<f", self.data, self.pos)[0]
        self.pos += 4
        return float(v)

    def read_f32_arr(self, shape: Tuple[int, ...]) -> np.ndarray:
        cnt = 1
        for s in shape:
            cnt *= s
        nbytes = cnt * 4
        arr = np.frombuffer(self.data, dtype="<f4", count=cnt, offset=self.pos).copy().reshape(shape)
        self.pos += nbytes
        return arr


def parse_snoc_file(path: Path) -> Dict:
    raw = path.read_bytes()
    if len(raw) < 48 or raw[:4] != SNOC_MAGIC:
        raise ValueError(f"{path}: 유효한 SNOC 파일이 아닙니다.")
    r = SnocReader(raw)
    r.pos = 4
    version = r.read_u32()
    if version not in (3, 4):
        raise ValueError(f"{path}: SNOC v3 또는 v4 파일만 지원합니다 (현재 v{version}).")

    vocab_size = r.read_u32()
    time_steps = r.read_u32()
    c1 = r.read_u32()
    c2 = r.read_u32()
    c3 = r.read_u32()
    d_model = r.read_u32()
    num_heads = r.read_u32()
    num_blocks = r.read_u32()
    stem_leak = r.read_f32()
    attn_scale = r.read_f32()

    def read_conv(out_c: int, in_c: int) -> Dict:
        w = r.read_f32_arr((out_c, in_c, 3, 3))
        b = r.read_f32_arr((out_c,))
        th = r.read_f32()
        return {"w": w, "b": b, "theta": th}

    def read_lin(out_d: int, in_d: int, has_lif: bool) -> Dict:
        w = r.read_f32_arr((out_d, in_d))
        b = r.read_f32_arr((out_d,))
        th = r.read_f32() if has_lif else None
        return {"w": w, "b": b, "theta": th}

    def read_expert(exp_leak: float) -> Dict:
        conv4 = read_conv(d_model, c3)
        ffn_dim = d_model * 2
        blocks = []
        for _ in range(num_blocks):
            pos_in_th = r.read_f32()
            pos_w = r.read_f32_arr((d_model, 5))
            pos_b = r.read_f32_arr((d_model,))
            in_th = r.read_f32()
            q_proj = read_lin(d_model, d_model, True)
            k_proj = read_lin(d_model, d_model, True)
            v_proj = read_lin(d_model, d_model, True)
            attn_th = r.read_f32()
            out_proj = read_lin(d_model, d_model, False)
            ff_in_th = r.read_f32()
            ff1 = read_lin(ffn_dim, d_model, True)
            ff2 = read_lin(d_model, ffn_dim, False)
            blocks.append(
                {
                    "pos_in_theta": pos_in_th,
                    "pos_w": pos_w,
                    "pos_b": pos_b,
                    "in_theta": in_th,
                    "q_proj": q_proj,
                    "k_proj": k_proj,
                    "v_proj": v_proj,
                    "attn_theta": attn_th,
                    "out_proj": out_proj,
                    "ff_in_theta": ff_in_th,
                    "ff1": ff1,
                    "ff2": ff2,
                }
            )
        head_th = r.read_f32()
        ctc_head = read_lin(vocab_size, d_model, False)
        return {
            "leak": exp_leak,
            "conv4": conv4,
            "blocks": blocks,
            "head_theta": head_th,
            "ctc_head": ctc_head,
        }

    conv1 = read_conv(c1, 1)
    conv2 = read_conv(c2, c1)
    conv3 = read_conv(c3, c2)

    router = None
    experts = []
    if version == 4:
        # 파일 길이로부터 8D vs (8+c3)D 라우터 차원 자동 판별
        conv_cnt = lambda o, i: 9 * o * i + o + 1
        tail_cnt = conv_cnt(d_model, c3) + num_blocks * (8 * d_model * d_model + 13 * d_model + 8) + 1 + vocab_size * (d_model + 1)
        rem_floats = (len(raw) - r.pos) // 4
        router_floats = rem_floats - EXPERT_COUNT * (1 + tail_cnt)
        router_width = router_floats // EXPERT_COUNT
        if router_width not in (ROUTER_BASE_FEATURES + 1, ROUTER_BASE_FEATURES + c3 + 1):
            raise ValueError(f"알 수 없는 SNOC v4 라우터 폭: {router_width}")
        router = r.read_f32_arr((EXPERT_COUNT, router_width))
        for _ in range(EXPERT_COUNT):
            exp_leak = r.read_f32()
            experts.append(read_expert(exp_leak))
    else:
        experts.append(read_expert(stem_leak))

    if r.pos != len(raw):
        raise ValueError(f"{path}: 파싱 후 잔여 바이트 존재 ({r.pos} != {len(raw)})")

    return {
        "version": version,
        "vocab_size": vocab_size,
        "time_steps": time_steps,
        "c1": c1,
        "c2": c2,
        "c3": c3,
        "d_model": d_model,
        "num_heads": num_heads,
        "num_blocks": num_blocks,
        "stem_leak": stem_leak,
        "attn_scale": attn_scale,
        "conv1": conv1,
        "conv2": conv2,
        "conv3": conv3,
        "router": router,
        "experts": experts,
        "fp32_file_bytes": len(raw),
    }


def collect_calibration_stats(
    parsed: Dict,
    manifest_path: Optional[Path],
    max_samples_per_domain: int = 32,
) -> Optional[Dict]:
    """
    학습 분할(split == 'train') 크롭 소량만 사용하여 각 층의 입력 채널별 평균 발화율을 측정합니다.
    (벤치마크 데이터 무결성 100% 보장)
    """
    if manifest_path is None or not manifest_path.exists():
        return None
    try:
        import torch
        import torch.nn.functional as F
        from PIL import Image
    except ImportError:
        return None

    DOM_ORDER = ("print", "table", "handwriting", "exam")
    root_dir = manifest_path.parent
    samples_by_dom: Dict[str, List[Path]] = {d: [] for d in DOM_ORDER}
    with manifest_path.open("r", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            if rec.get("split") != "train":
                continue
            dom = rec.get("domain", "print")
            lst = samples_by_dom.setdefault(dom, [])
            if len(lst) < max_samples_per_domain:
                crop_rel = rec.get("image") or rec.get("crop_path") or rec.get("image_path")
                if crop_rel:
                    p = Path(crop_rel) if os.path.isabs(crop_rel) else (root_dir / crop_rel)
                    if not p.exists():
                        p2 = manifest_path.parent.parent.parent / crop_rel
                        if p2.exists():
                            p = p2
                    if p.exists():
                        lst.append(p)

    tagged_paths: List[Tuple[int, Path]] = []
    for d_idx, dom in enumerate(DOM_ORDER):
        for p in samples_by_dom.get(dom, []):
            tagged_paths.append((d_idx, p))
    if not tagged_paths:
        return None

    def run_lif_seq(cur: torch.Tensor, leak: float, theta: float) -> torch.Tensor:
        mem = torch.zeros_like(cur[0])
        outs = []
        for t in range(cur.shape[0]):
            v = mem * leak + cur[t]
            s = (v >= theta).to(torch.float32)
            mem = v - s * theta
            outs.append(s)
        return torch.stack(outs, dim=0)

    T = parsed["time_steps"]
    stem_leak = parsed["stem_leak"]
    c1_d, c2_d, c3_d = parsed["conv1"], parsed["conv2"], parsed["conv3"]
    w1 = torch.from_numpy(c1_d["w"])
    b1 = torch.from_numpy(c1_d["b"])
    w2 = torch.from_numpy(c2_d["w"])
    b2 = torch.from_numpy(c2_d["b"])
    w3 = torch.from_numpy(c3_d["w"])
    b3 = torch.from_numpy(c3_d["b"])

    ink_mean_sum = 0.0
    ink_cnt = 0
    s1_sum = np.zeros(parsed["c1"], dtype=np.float64)
    s2_sum = np.zeros(parsed["c2"], dtype=np.float64)
    s3_sum = np.zeros(parsed["c3"], dtype=np.float64)
    n_samples = 0

    exp_stats = []
    for _ in parsed["experts"]:
        exp_stats.append(
            {
                "s3_rate": np.zeros(parsed["c3"], dtype=np.float64),
                "blocks": [
                    {
                        "pos_in": np.zeros(parsed["d_model"], dtype=np.float64),
                        "s_in": np.zeros(parsed["d_model"], dtype=np.float64),
                        "attn_s": np.zeros(parsed["d_model"], dtype=np.float64),
                        "s_ff_in": np.zeros(parsed["d_model"], dtype=np.float64),
                        "ff1_s": np.zeros(parsed["d_model"] * 2, dtype=np.float64),
                    }
                    for _ in range(parsed["num_blocks"])
                ],
                "head_s": np.zeros(parsed["d_model"], dtype=np.float64),
                "count": 0,
            }
        )

    with torch.no_grad():
        for dom_i, p in tagged_paths:
            img = Image.open(p).convert("L")
            arr = np.asarray(img, dtype=np.float32)
            h, w = arr.shape
            raw_w = max(16, min(1024, int(round(w * 32.0 / max(1, h)))))
            pad_w = ((raw_w + 3) // 4) * 4
            ten = torch.from_numpy(arr)[None, None, :, :]
            resized = F.interpolate(ten, size=(32, raw_w), mode="bilinear", align_corners=False)
            ink = torch.clamp(1.0 - resized / 255.0, 0.0, 1.0)
            if pad_w > raw_w:
                ink = F.pad(ink, (0, pad_w - raw_w, 0, 0), value=0.0)

            ink_mean_sum += float(ink.mean().item())
            ink_cnt += 1

            c1_cur = F.conv2d(ink, w1, b1, stride=(2, 2), padding=1).unsqueeze(0).expand(T, -1, -1, -1, -1)
            s1 = run_lif_seq(c1_cur, stem_leak, c1_d["theta"])
            c2_cur = F.conv2d(s1.reshape(T, parsed["c1"], s1.shape[3], s1.shape[4]), w2, b2, stride=(2, 1), padding=1).unsqueeze(1)
            s2 = run_lif_seq(c2_cur, stem_leak, c2_d["theta"])
            c3_cur = F.conv2d(s2.reshape(T, parsed["c2"], s2.shape[3], s2.shape[4]), w3, b3, stride=(2, 1), padding=1).unsqueeze(1)
            s3 = run_lif_seq(c3_cur, stem_leak, c3_d["theta"])

            s3_mean_vec = s3.mean(dim=(0, 1, 3, 4)).numpy()
            s1_sum += s1.mean(dim=(0, 1, 3, 4)).numpy()
            s2_sum += s2.mean(dim=(0, 1, 3, 4)).numpy()
            s3_sum += s3_mean_vec
            n_samples += 1

            target_e_idxs = [dom_i] if len(parsed["experts"]) > 1 else [0]
            for e_idx in target_e_idxs:
                exp = parsed["experts"][e_idx]
                exp_stats[e_idx]["s3_rate"] += s3_mean_vec
                e_leak = exp["leak"]
                w4 = torch.from_numpy(exp["conv4"]["w"])
                b4 = torch.from_numpy(exp["conv4"]["b"])
                c4_cur = F.conv2d(s3.reshape(T, parsed["c3"], s3.shape[3], s3.shape[4]), w4, b4, stride=(2, 1), padding=1).unsqueeze(1)
                s4 = run_lif_seq(c4_cur, e_leak, exp["conv4"]["theta"])
                # [T, 1, D, H4, W4] -> mean H4 -> [T, L, D]
                x = s4[:, 0].mean(dim=2).permute(0, 2, 1).contiguous()
                L, D = x.shape[1], x.shape[2]
                H = parsed["num_heads"]
                hd = D // H

                for b_idx, blk in enumerate(exp["blocks"]):
                    s_pos = run_lif_seq(x, e_leak, blk["pos_in_theta"])
                    exp_stats[e_idx]["blocks"][b_idx]["pos_in"] += s_pos.mean(dim=(0, 1)).numpy()
                    pw = torch.from_numpy(blk["pos_w"]).unsqueeze(1)
                    pb = torch.from_numpy(blk["pos_b"])
                    pos_out = F.conv1d(s_pos.permute(0, 2, 1), pw, pb, padding=2, groups=D).permute(0, 2, 1)
                    x = x + pos_out

                    s_in = run_lif_seq(x, e_leak, blk["in_theta"])
                    exp_stats[e_idx]["blocks"][b_idx]["s_in"] += s_in.mean(dim=(0, 1)).numpy()

                    qs = run_lif_seq(F.linear(s_in, torch.from_numpy(blk["q_proj"]["w"]), torch.from_numpy(blk["q_proj"]["b"])), e_leak, blk["q_proj"]["theta"])
                    ks = run_lif_seq(F.linear(s_in, torch.from_numpy(blk["k_proj"]["w"]), torch.from_numpy(blk["k_proj"]["b"])), e_leak, blk["k_proj"]["theta"])
                    vs = run_lif_seq(F.linear(s_in, torch.from_numpy(blk["v_proj"]["w"]), torch.from_numpy(blk["v_proj"]["b"])), e_leak, blk["v_proj"]["theta"])

                    qh = qs.view(T, L, H, hd).permute(0, 2, 1, 3)
                    kh = ks.view(T, L, H, hd).permute(0, 2, 1, 3)
                    vh = vs.view(T, L, H, hd).permute(0, 2, 1, 3)
                    kv = torch.matmul(kh.transpose(-1, -2), vh)
                    ctx = torch.matmul(qh, kv) * (parsed["attn_scale"] / float(max(1, L)))
                    ctx = ctx.permute(0, 2, 1, 3).reshape(T, L, D)
                    attn_s = run_lif_seq(ctx, e_leak, blk["attn_theta"])
                    exp_stats[e_idx]["blocks"][b_idx]["attn_s"] += attn_s.mean(dim=(0, 1)).numpy()

                    x = x + F.linear(attn_s, torch.from_numpy(blk["out_proj"]["w"]), torch.from_numpy(blk["out_proj"]["b"]))
                    s_ff_in = run_lif_seq(x, e_leak, blk["ff_in_theta"])
                    exp_stats[e_idx]["blocks"][b_idx]["s_ff_in"] += s_ff_in.mean(dim=(0, 1)).numpy()

                    ff1_s = run_lif_seq(F.linear(s_ff_in, torch.from_numpy(blk["ff1"]["w"]), torch.from_numpy(blk["ff1"]["b"])), e_leak, blk["ff1"]["theta"])
                    exp_stats[e_idx]["blocks"][b_idx]["ff1_s"] += ff1_s.mean(dim=(0, 1)).numpy()

                    x = x + F.linear(ff1_s, torch.from_numpy(blk["ff2"]["w"]), torch.from_numpy(blk["ff2"]["b"]))

                s_head = run_lif_seq(x, e_leak, exp["head_theta"])
                exp_stats[e_idx]["head_s"] += s_head.mean(dim=(0, 1)).numpy()
                exp_stats[e_idx]["count"] += 1

    inv_n = 1.0 / max(1, n_samples)
    for es in exp_stats:
        inv_e = 1.0 / max(1, es["count"])
        es["s3_rate"] *= inv_e
        es["head_s"] *= inv_e
        for bs in es["blocks"]:
            for k in bs:
                bs[k] *= inv_e

    return {
        "num_samples": n_samples,
        "ink_mean": ink_mean_sum / max(1, ink_cnt),
        "s1_rate": s1_sum * inv_n,
        "s2_rate": s2_sum * inv_n,
        "s3_rate": s3_sum * inv_n,
        "experts": exp_stats,
    }


def pack_threshold_absorbed_layer(
    w_2d: np.ndarray,
    bias_fp: np.ndarray,
    theta_fp: float,
    input_scale: float,
    transpose_for_scatter: bool,
    mean_input: Optional[np.ndarray] = None,
    enable_clip_search: bool = True,
) -> bytes:
    """
    출력 뉴런별 양자화 스케일을 정수 역치(theta_i32)와 정수 편향(bias_i32)에 완전 흡수하여 직렬화.
    """
    q_i8, scales = optimal_symmetric_int8_per_row(w_2d, enable_clip_search=enable_clip_search)
    b_corr = compensate_bias_drift(w_2d, q_i8, scales, bias_fp, mean_input)

    out_d = w_2d.shape[0]
    bias_i32 = np.zeros(out_d, dtype="<i4")
    theta_i32 = np.zeros(out_d, dtype="<i4")

    for od in range(out_d):
        sc = float(scales[od])
        ref_mag = max(abs(float(b_corr[od])), float(theta_fp), 1e-3) * input_scale
        max_allowed_m = float(1 << 23) / ref_mag
        if sc <= 1e-12:
            m_od = min(4096.0, max_allowed_m)
        else:
            m_od = min(1.0 / sc, max_allowed_m)
            # m_od가 상한 클램프되었으면 q_i8도 새 스케일에 맞춰 재양자화
            if m_od < (1.0 / sc) * 0.999999:
                q_i8[od] = np.clip(np.rint(w_2d[od] * m_od), -127, 127).astype(np.int8)

        eff = input_scale * m_od
        bias_i32[od] = int(np.rint(b_corr[od] * eff))
        theta_i32[od] = max(1, int(np.rint(theta_fp * eff)))

    w_bytes = np.ascontiguousarray(q_i8.T if transpose_for_scatter else q_i8, dtype=np.int8).tobytes()
    return w_bytes + bias_i32.tobytes() + theta_i32.tobytes()


def pack_residual_q12_layer(
    w_2d: np.ndarray,
    bias_fp: np.ndarray,
    transpose_for_scatter: bool,
    mean_input: Optional[np.ndarray] = None,
    enable_clip_search: bool = True,
) -> bytes:
    """잔차 스트림(Q12) 또는 CTC Readout(Q12) 합산용 INT8 + unit_q20 + bias_q12 직렬화."""
    q_i8, scales = optimal_symmetric_int8_per_row(w_2d, enable_clip_search=enable_clip_search)
    b_corr = compensate_bias_drift(w_2d, q_i8, scales, bias_fp, mean_input)

    unit_q20 = np.clip(np.rint(scales * float(1 << 20)), 0, (1 << 31) - 1).astype("<u4")
    bias_q12 = np.clip(np.rint(b_corr * 4096.0), -(1 << 30), (1 << 30) - 1).astype("<i4")
    w_bytes = np.ascontiguousarray(q_i8.T if transpose_for_scatter else q_i8, dtype=np.int8).tobytes()
    return w_bytes + unit_q20.tobytes() + bias_q12.tobytes()


def export_snoc_to_sni8(
    in_path: Path,
    out_path: Path,
    manifest_path: Optional[Path] = None,
    calib_samples_per_domain: int = 32,
    enable_clip_search: bool = True,
) -> Dict:
    parsed = parse_snoc_file(in_path)
    calib = collect_calibration_stats(parsed, manifest_path, max_samples_per_domain=calib_samples_per_domain)

    version = parsed["version"]
    vocab = parsed["vocab_size"]
    steps = parsed["time_steps"]
    c1, c2, c3, d = parsed["c1"], parsed["c2"], parsed["c3"], parsed["d_model"]
    heads, blocks = parsed["num_heads"], parsed["num_blocks"]

    stem_leak_q12 = max(0, min(4096, int(round(parsed["stem_leak"] * 4096.0))))
    attn_scale_q14 = max(1, int(round(parsed["attn_scale"] * 16384.0)))

    buf = bytearray()
    buf.extend(SNI8_MAGIC)
    buf.extend(
        struct.pack(
            "<11I",
            version,
            vocab,
            steps,
            c1,
            c2,
            c3,
            d,
            heads,
            blocks,
            stem_leak_q12,
            attn_scale_q14,
        )
    )

    # 1. Conv1 (dense row-major, input_scale = 255.0)
    c1_w = parsed["conv1"]["w"].reshape(c1, 9)
    c1_mean = np.full(9, calib["ink_mean"], dtype=np.float64) if calib else None
    buf.extend(
        pack_threshold_absorbed_layer(
            c1_w,
            parsed["conv1"]["b"],
            parsed["conv1"]["theta"],
            input_scale=255.0,
            transpose_for_scatter=False,
            mean_input=c1_mean,
            enable_clip_search=enable_clip_search,
        )
    )

    # 2. Conv2 & Conv3 (scatter layout: [(ic * 9 + ky * 3 + kx), oc])
    c2_w = parsed["conv2"]["w"].reshape(c2, c1 * 9)
    c2_mean = np.repeat(calib["s1_rate"], 9) if calib else None
    buf.extend(
        pack_threshold_absorbed_layer(
            c2_w,
            parsed["conv2"]["b"],
            parsed["conv2"]["theta"],
            input_scale=1.0,
            transpose_for_scatter=True,
            mean_input=c2_mean,
            enable_clip_search=enable_clip_search,
        )
    )

    c3_w = parsed["conv3"]["w"].reshape(c3, c2 * 9)
    c3_mean = np.repeat(calib["s2_rate"], 9) if calib else None
    buf.extend(
        pack_threshold_absorbed_layer(
            c3_w,
            parsed["conv3"]["b"],
            parsed["conv3"]["theta"],
            input_scale=1.0,
            transpose_for_scatter=True,
            mean_input=c3_mean,
            enable_clip_search=enable_clip_search,
        )
    )

    def pack_one_expert(exp: Dict, e_idx: int) -> bytes:
        eb = bytearray()
        ec = calib["experts"][e_idx] if calib else None

        c4_w = exp["conv4"]["w"].reshape(d, c3 * 9)
        c4_mean = np.repeat(ec["s3_rate"], 9) if ec is not None else None
        eb.extend(
            pack_threshold_absorbed_layer(
                c4_w,
                exp["conv4"]["b"],
                exp["conv4"]["theta"],
                input_scale=1.0,
                transpose_for_scatter=True,
                mean_input=c4_mean,
                enable_clip_search=enable_clip_search,
            )
        )

        for b_idx, blk in enumerate(exp["blocks"]):
            bc = ec["blocks"][b_idx] if ec else None

            # pos_dwconv: in_theta_q12[d] + weight_k_major_i8[5, d] + unit_q20[d] + bias_q12[d]
            pos_th_q12 = np.full(d, max(1, int(round(blk["pos_in_theta"] * 4096.0))), dtype="<i4")
            eb.extend(pos_th_q12.tobytes())

            pos_q, pos_sc = optimal_symmetric_int8_per_row(blk["pos_w"], enable_clip_search=enable_clip_search)
            pos_b = blk["pos_b"].astype(np.float64).copy()
            if bc is not None:
                # depthwise: 각 채널 c에 대해 5개 탭의 합 오차 * pos_in[c] 보정
                pos_hat = pos_q.astype(np.float64) * pos_sc[:, None]
                pos_b += np.sum(blk["pos_w"].astype(np.float64) - pos_hat, axis=1) * bc["pos_in"]
            pos_unit_q20 = np.clip(np.rint(pos_sc * float(1 << 20)), 0, (1 << 31) - 1).astype("<u4")
            pos_bias_q12 = np.clip(np.rint(pos_b * 4096.0), -(1 << 30), (1 << 30) - 1).astype("<i4")
            eb.extend(np.ascontiguousarray(pos_q.T, dtype=np.int8).tobytes())  # [5, d]
            eb.extend(pos_unit_q20.tobytes())
            eb.extend(pos_bias_q12.tobytes())

            in_th_q12 = np.full(d, max(1, int(round(blk["in_theta"] * 4096.0))), dtype="<i4")
            eb.extend(in_th_q12.tobytes())

            s_in_mean = bc["s_in"] if bc is not None else None
            for proj_key in ("q_proj", "k_proj", "v_proj"):
                pr = blk[proj_key]
                eb.extend(
                    pack_threshold_absorbed_layer(
                        pr["w"],
                        pr["b"],
                        pr["theta"],
                        input_scale=1.0,
                        transpose_for_scatter=True,
                        mean_input=s_in_mean,
                        enable_clip_search=enable_clip_search,
                    )
                )

            attn_th_q14 = np.full(d, max(1, int(round(blk["attn_theta"] * 16384.0))), dtype="<i4")
            eb.extend(attn_th_q14.tobytes())

            eb.extend(
                pack_residual_q12_layer(
                    blk["out_proj"]["w"],
                    blk["out_proj"]["b"],
                    transpose_for_scatter=True,
                    mean_input=(bc["attn_s"] if bc is not None else None),
                    enable_clip_search=enable_clip_search,
                )
            )

            ff_in_th_q12 = np.full(d, max(1, int(round(blk["ff_in_theta"] * 4096.0))), dtype="<i4")
            eb.extend(ff_in_th_q12.tobytes())

            eb.extend(
                pack_threshold_absorbed_layer(
                    blk["ff1"]["w"],
                    blk["ff1"]["b"],
                    blk["ff1"]["theta"],
                    input_scale=1.0,
                    transpose_for_scatter=True,
                    mean_input=(bc["s_ff_in"] if bc is not None else None),
                    enable_clip_search=enable_clip_search,
                )
            )

            eb.extend(
                pack_residual_q12_layer(
                    blk["ff2"]["w"],
                    blk["ff2"]["b"],
                    transpose_for_scatter=True,
                    mean_input=(bc["ff1_s"] if bc is not None else None),
                    enable_clip_search=enable_clip_search,
                )
            )

        head_th_q12 = np.full(d, max(1, int(round(exp["head_theta"] * 4096.0))), dtype="<i4")
        eb.extend(head_th_q12.tobytes())

        eb.extend(
            pack_residual_q12_layer(
                exp["ctc_head"]["w"],
                exp["ctc_head"]["b"],
                transpose_for_scatter=False,
                mean_input=(ec["head_s"] if ec is not None else None),
                enable_clip_search=enable_clip_search,
            )
        )
        return bytes(eb)

    router_feat_dim = 0
    if version == 4:
        router = parsed["router"]
        router_feat_dim = router.shape[1] - 1
        buf.extend(struct.pack("<I", router_feat_dim))
        for exp_id in range(EXPERT_COUNT):
            w_row = router[exp_id, :-1].astype(np.float64)
            b_val = float(router[exp_id, -1])
            w_q16 = np.clip(np.rint(w_row * 65536.0), -(1 << 30), (1 << 30) - 1).astype("<i4")
            b_q36 = int(round(b_val * 65536.0 * 1048576.0))
            buf.extend(w_q16.tobytes())
            buf.extend(struct.pack("<q", b_q36))

        for exp_id, exp in enumerate(parsed["experts"]):
            exp_leak_q12 = max(0, min(4096, int(round(exp["leak"] * 4096.0))))
            buf.extend(struct.pack("<I", exp_leak_q12))
            buf.extend(pack_one_expert(exp, exp_id))
    else:
        buf.extend(pack_one_expert(parsed["experts"][0], 0))

    exp_len = expected_sni8_bytes(version, vocab, c1, c2, c3, d, blocks, router_feat_dim)
    if len(buf) != exp_len:
        raise AssertionError(f"SNI8 직렬화 크기 불일치: 실제 {len(buf)} != 기대값 {exp_len}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(buf)

    fp32_b = parsed["fp32_file_bytes"]
    sni8_b = len(buf)
    return {
        "input": str(in_path),
        "output": str(out_path),
        "version": version,
        "calibrated_samples": calib["num_samples"] if calib else 0,
        "clip_search": enable_clip_search,
        "fp32_bytes": fp32_b,
        "sni8_bytes": sni8_b,
        "fp32_mib": round(fp32_b / (1024 * 1024), 3),
        "sni8_mib": round(sni8_b / (1024 * 1024), 3),
        "compression_ratio": round(fp32_b / max(1, sni8_b), 3),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="SNOC v3/v4 -> Zero-FP32 SNI8 양자화 익스포터")
    parser.add_argument("--input", type=Path, required=True, help="입력 FP32 .snnbin (v3 또는 v4)")
    parser.add_argument("--out", type=Path, required=True, help="출력 Zero-FP32 .snnbin (SNI8)")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("runs/moe_dataset/domains.jsonl"),
        help="학습 분할 발화율 드리프트 보정용 매니페스트 경로",
    )
    parser.add_argument("--calib-per-domain", type=int, default=32)
    parser.add_argument("--no-clip-search", action="store_true")
    args = parser.parse_args()

    report = export_snoc_to_sni8(
        args.input,
        args.out,
        manifest_path=args.manifest,
        calib_samples_per_domain=args.calib_per_domain,
        enable_clip_search=not args.no_clip_search,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
