#!/usr/bin/env python3
"""
Synapse SNN-OCR v6 (`SNI8 v6`, 상한 100 MiB, 런타임 FP32 0 Byte) 차세대 아키텍처 & 직접 정수 익스포터
- 입력 해상도: H=48, 가변 폭 W (16..1280, 4배수 정렬)
- 수직 위상 보존: Conv1..4 통과 후 H4=3(상단 초성·위첨자 / 중단 중성·본문 / 하단 종성·아래첨자) 3밴드를
  평균 붕괴시키지 않고 `vband_proj` ([d_model, 3 * c3])로 수직 위치를 보존한 채 트랜스포머에 전달
- DeepSeek-MoE형 `1 공유 범용 전문가 + 4 도메인 특화 전문가` (d_model=512, heads=16, blocks=6, ~67.0 MiB SNI8)
- 훈련 전용 보조 모듈 (익스포트 시 완전 제거되어 추론 비용 0):
  1) 양방향 한국어 음절 어텐션 보조 디코더 (`SyllableAuxDecoder`, 2,350 완성형 음절 + 기호)
  2) 행별 대칭 INT8 가짜 양자화(`FakeQuantSTE`) 기반 진정한 양자화 인지 학습 (`Stage C Bit-Exact SNN-QAT`)
  3) Net2Net 폭/깊이 확장 웜스타트 (`d=320, B=5` -> `d=512, B=6` 무손실 지식 승계)
"""

from __future__ import annotations

import math
import os
import struct
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from export_snn_zero_fp32 import (
    CLIP_GRID,
    compensate_bias_drift,
    optimal_symmetric_int8_per_row,
    pack_residual_q12_layer,
    pack_threshold_absorbed_layer,
)
from model_spike_jamo import (
    DualModeSpikingNode,
    SdsaTransformerBlock,
    _safe_bn1d,
    _safe_bn2d,
    fold_conv1d_bn,
    fold_conv_bn,
    fold_linear_bn,
)

SNI8_MAGIC = b"SNI8"
SNI8_VERSION_V6 = 6
SNI8_EXPERT_COUNT = 4
SNI8_V6_VERTICAL_BANDS = 3
HEIGHT_V6 = 48


class _Int8PerRowFakeQuantSTE(torch.autograd.Function):
    """행별 대칭 INT8 [-127..127] 가짜 양자화 (순전파는 양자화 오차 반영, 역전파는 STE 통과)"""

    @staticmethod
    def forward(ctx, w: torch.Tensor) -> torch.Tensor:
        w_flat = w.reshape(w.shape[0], -1)
        max_abs = w_flat.abs().amax(dim=1, keepdim=True).clamp_min(1e-5)
        scale = (max_abs * 0.97) / 127.0
        q = torch.clamp(torch.round(w_flat / scale), -127.0, 127.0)
        return (q * scale).reshape_as(w)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> torch.Tensor:
        return grad_output


def maybe_fake_quant_weight(w: torch.Tensor, enabled: bool) -> torch.Tensor:
    if not enabled:
        return w
    return _Int8PerRowFakeQuantSTE.apply(w)


class V6SdsaBlock(SdsaTransformerBlock):
    """INT8 FakeQuant QAT 모드를 지원하는 확장형 SDSA 트랜스포머 블록"""

    def __init__(
        self,
        d_model: int = 512,
        num_heads: int = 16,
        leak: float = 0.75,
        theta: float = 1.0,
        attn_scale: float = 2.0,
        zero_residual_init: bool = False,
    ) -> None:
        super().__init__(d_model=d_model, num_heads=num_heads, leak=leak, theta=theta, attn_scale=attn_scale)
        self.qat_enabled = False
        if zero_residual_init:
            # Net2Net 깊이 확장 블록(6번째 블록)은 스텝 0에서 정확한 항등 사상(0 잔차)으로 시작하며 gamma 기울기로 자연 개방됨
            nn.init.zeros_(self.pos_bn.weight)
            nn.init.zeros_(self.out_bn.weight)
            nn.init.zeros_(self.ff2_bn.weight)

    def _linear_bn_qat(self, lin: nn.Linear, bn: nn.BatchNorm1d, x: torch.Tensor) -> torch.Tensor:
        t, b, l, _ = x.shape
        w = maybe_fake_quant_weight(lin.weight, self.qat_enabled)
        y = F.linear(x.reshape(t * b * l, -1), w, lin.bias)
        y = _safe_bn1d(bn, y)
        return y.reshape(t, b, l, -1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.qat_enabled:
            return super().forward(x)
        t, b, l, d = x.shape
        s_pos_in = self.pos_in_lif(x)
        w5 = maybe_fake_quant_weight(self.pos_conv.weight.squeeze(1), True)
        xp = F.pad(s_pos_in, (0, 0, 2, 2))
        pos_y = (
            xp[:, :, 0:l, :] * w5[:, 0]
            + xp[:, :, 1 : l + 1, :] * w5[:, 1]
            + xp[:, :, 2 : l + 2, :] * w5[:, 2]
            + xp[:, :, 3 : l + 3, :] * w5[:, 3]
            + xp[:, :, 4 : l + 4, :] * w5[:, 4]
        )
        if self.pos_conv.bias is not None:
            pos_y = pos_y + self.pos_conv.bias
        pos_out = _safe_bn1d(self.pos_bn, pos_y.reshape(t * b * l, d)).reshape(t, b, l, d)
        x0 = x + pos_out

        s_in = self.in_lif(x0)
        q_s = self.q_lif(self._linear_bn_qat(self.q_lin, self.q_bn, s_in))
        k_s = self.k_lif(self._linear_bn_qat(self.k_lin, self.k_bn, s_in))
        v_s = self.v_lif(self._linear_bn_qat(self.v_lin, self.v_bn, s_in))

        qh = q_s.view(t, b, l, self.num_heads, self.head_dim).permute(0, 1, 3, 2, 4)
        kh = k_s.view(t, b, l, self.num_heads, self.head_dim).permute(0, 1, 3, 2, 4)
        vh = v_s.view(t, b, l, self.num_heads, self.head_dim).permute(0, 1, 3, 2, 4)

        scale = self.attn_scale / float(max(1, l))
        kv = torch.matmul(kh.transpose(-1, -2), vh)
        ctx = torch.matmul(qh, kv) * scale
        ctx = ctx.permute(0, 1, 3, 2, 4).reshape(t, b, l, d)

        attn_s = self.attn_lif(ctx)
        x1 = x0 + self._linear_bn_qat(self.out_lin, self.out_bn, attn_s)

        s_ff_in = self.ff_in_lif(x1)
        ff1_s = self.ff1_lif(self._linear_bn_qat(self.ff1_lin, self.ff1_bn, s_ff_in))
        ff2 = self._linear_bn_qat(self.ff2_lin, self.ff2_bn, ff1_s)
        return x1 + ff2


class V6ExpertTail(nn.Module):
    """수직 3밴드 위상 보존(`H4=3 -> 3*c3 -> d_model`)을 내장한 v6 전문가 테일"""

    def __init__(
        self,
        c3: int = 256,
        d_model: int = 512,
        num_heads: int = 16,
        num_blocks: int = 6,
        vocab_size: int = 271,
        leak: float = 0.75,
        theta: float = 1.0,
        attn_scale: float = 2.0,
    ) -> None:
        super().__init__()
        self.c3 = c3
        self.c4 = min(d_model, 320)
        self.d_model = d_model
        self.num_heads = num_heads
        self.num_blocks = num_blocks
        self.vocab_size = vocab_size
        self.leak = float(leak)
        self.qat_enabled = False

        self.conv4 = nn.Conv2d(c3, self.c4, 3, stride=(2, 1), padding=1, bias=True)
        self.bn4 = nn.BatchNorm2d(self.c4)
        self.lif4 = DualModeSpikingNode(leak=leak, theta=theta)

        self.vband_in_dim = SNI8_V6_VERTICAL_BANDS * self.c4
        self.vband_lin = nn.Linear(self.vband_in_dim, d_model, bias=True)

        self.blocks = nn.ModuleList(
            [
                V6SdsaBlock(
                    d_model=d_model,
                    num_heads=num_heads,
                    leak=leak,
                    theta=theta,
                    attn_scale=attn_scale,
                    zero_residual_init=(bi >= 5),
                )
                for bi in range(num_blocks)
            ]
        )
        self.head_lif = DualModeSpikingNode(leak=leak, theta=theta)
        self.ctc_head = nn.Linear(d_model, vocab_size, bias=True)

    def set_qat(self, enabled: bool) -> None:
        self.qat_enabled = enabled
        for blk in self.blocks:
            blk.qat_enabled = enabled

    def forward_from_s3(self, s3: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        입력 s3: [T, B, c3, H3=6, W3]
        반환: (logits [B, W3, vocab_size], pooled_spikes [B, W3, d_model])
        """
        t, b, c, h, w = s3.shape
        w4_conv = maybe_fake_quant_weight(self.conv4.weight, self.qat_enabled)
        y4 = _safe_bn2d(self.bn4, F.conv2d(s3.reshape(t * b, c, h, w), w4_conv, self.conv4.bias, stride=(2, 1), padding=1))
        _, oc, h4, w4 = y4.shape
        s4 = self.lif4(y4.reshape(t, b, oc, h4, w4))

        # Rust `project_s4_to_x_q12`와 정확히 동일한 채널 배치: band yy(0..3) * c3 + c(0..c3)
        # s4: [T, B, c3, H4=3, W4] -> permute [T, B, W4, H4, c3] -> reshape [T*B*W4, H4*c3]
        if h4 < SNI8_V6_VERTICAL_BANDS:
            s4 = F.pad(s4, (0, 0, 0, SNI8_V6_VERTICAL_BANDS - h4))
        elif h4 > SNI8_V6_VERTICAL_BANDS:
            s4 = s4[:, :, :, :SNI8_V6_VERTICAL_BANDS, :]

        s4_flat = s4.permute(0, 1, 4, 3, 2).contiguous().reshape(t * b * w4, self.vband_in_dim)
        vb_w = maybe_fake_quant_weight(self.vband_lin.weight, self.qat_enabled)
        x = F.linear(s4_flat, vb_w, self.vband_lin.bias).reshape(t, b, w4, self.d_model)

        for blk in self.blocks:
            x = blk(x)

        s_out = self.head_lif(x)
        pooled = s_out.mean(dim=0)  # [B, W4, d_model]
        ctc_w = maybe_fake_quant_weight(self.ctc_head.weight, self.qat_enabled)
        logits = F.linear(pooled, ctc_w, self.ctc_head.bias)
        return logits, pooled


class SyllableAuxDecoder(nn.Module):
    """
    훈련 전용 한국어 음절 문맥 크로스-어텐션 보조 디코더 (SVTRv2 / PP-OCRv4 방식)
    - 익스포트 시 완전히 버려지므로 런타임 가중치/연산량 증가 = 0 Byte
    - 시각 백본 특징 `pooled [B, L, D]`가 완성형 한글 음절 조합 규칙을 내재화하도록 강제합니다.
    """

    def __init__(self, d_model: int = 512, char_vocab_size: int = 2560, num_heads: int = 8) -> None:
        super().__init__()
        self.char_vocab_size = char_vocab_size
        self.pad_id = 0
        self.bos_id = 1
        self.eos_id = 2
        self.unk_id = 3
        self.emb = nn.Embedding(char_vocab_size, d_model, padding_idx=0)
        self.pos_emb = nn.Embedding(256, d_model)
        self.self_attn = nn.MultiheadAttention(d_model, num_heads=num_heads, batch_first=True)
        self.cross_attn = nn.MultiheadAttention(d_model, num_heads=num_heads, batch_first=True)
        self.ln1 = nn.LayerNorm(d_model)
        self.ln_mid = nn.LayerNorm(d_model)
        self.ln2 = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, char_vocab_size)

    @staticmethod
    def encode_text_to_char_ids(text: str, max_len: int = 96, char_vocab_size: int = 2560) -> Tuple[List[int], List[int]]:
        """자주 쓰이는 한글 완성형 해시 버킷 + ASCII 매핑으로 사전 파일 없이 결정론적 음절 타겟 생성"""
        inp = [1]  # BOS
        tgt = []
        for ch in text[: max_len - 1]:
            cp = ord(ch)
            if 32 <= cp < 127:
                cid = 4 + (cp - 32)  # 4..98
            elif 0xAC00 <= cp <= 0xD7A3:
                cid = 100 + ((cp - 0xAC00) % (char_vocab_size - 104))
            else:
                cid = 3  # UNK
            inp.append(cid)
            tgt.append(cid)
        tgt.append(2)  # EOS
        return inp, tgt

    def compute_loss(self, visual_mem: torch.Tensor, texts: Sequence[str]) -> torch.Tensor:
        b = visual_mem.shape[0]
        device = visual_mem.device
        inps, tgts = [], []
        max_t = 0
        for s in texts:
            i_ids, t_ids = self.encode_text_to_char_ids(s, char_vocab_size=self.char_vocab_size)
            inps.append(i_ids)
            tgts.append(t_ids)
            max_t = max(max_t, len(t_ids))
        inp_ten = torch.zeros((b, max_t), dtype=torch.long, device=device)
        tgt_ten = torch.zeros((b, max_t), dtype=torch.long, device=device)
        for idx, (i_ids, t_ids) in enumerate(zip(inps, tgts)):
            inp_ten[idx, : len(i_ids)] = torch.tensor(i_ids, dtype=torch.long, device=device)
            tgt_ten[idx, : len(t_ids)] = torch.tensor(t_ids, dtype=torch.long, device=device)

        pos = torch.arange(max_t, device=device).unsqueeze(0)
        q0 = self.ln1(self.emb(inp_ten) + self.pos_emb(pos))
        causal_mask = torch.triu(torch.ones((max_t, max_t), device=device, dtype=torch.bool), diagonal=1)
        sa_out, _ = self.self_attn(q0, q0, q0, attn_mask=causal_mask, need_weights=False)
        q1 = self.ln_mid(q0 + sa_out)
        # 크로스 어텐션은 텍스트 쿼리(max_t)가 시각 시퀀스 전체(L_vis)를 자유롭게 참조하므로 정방 마스크를 씌우지 않음
        ca_out, _ = self.cross_attn(q1, visual_mem, visual_mem, need_weights=False)
        h = self.ln2(q1 + ca_out)
        logits = self.head(h)
        return F.cross_entropy(logits.reshape(-1, self.char_vocab_size), tgt_ten.reshape(-1), ignore_index=0)


class SpikeJamoV6SharedMoeNet(nn.Module):
    """Synapse SNN-OCR v6 (`H=48`, 2D 3밴드 보존, `1 공유 전문가 + 4 특화 전문가`) 통합 네트워크"""

    def __init__(
        self,
        vocab_size: int = 271,
        time_steps: int = 4,
        c1: int = 64,
        c2: int = 128,
        c3: int = 256,
        d_model: int = 512,
        num_heads: int = 16,
        num_blocks: int = 6,
        stem_leak: float = 0.75,
        expert_leaks: Tuple[float, float, float, float] = (0.75, 0.75, 0.78, 0.75),
        shared_gate_q8: int = 96,
        theta: float = 1.0,
        attn_scale: float = 2.0,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.time_steps = time_steps
        self.c1 = c1
        self.c2 = c2
        self.c3 = c3
        self.d_model = d_model
        self.num_heads = num_heads
        self.num_blocks = num_blocks
        self.stem_leak = float(stem_leak)
        self.attn_scale = float(attn_scale)
        self.shared_gate_q8 = int(shared_gate_q8)
        self.mode = "snn"
        self.qat_enabled = False

        # 공동 학습(Unfrozen) 멀티스케일 스템 (H=48 -> H1=24 -> H2=12 -> H3=6, W'=W/2)
        self.conv1 = nn.Conv2d(1, c1, 3, stride=(2, 2), padding=1, bias=True)
        self.bn1 = nn.BatchNorm2d(c1)
        self.lif1 = DualModeSpikingNode(leak=stem_leak, theta=theta)

        self.conv2 = nn.Conv2d(c1, c2, 3, stride=(2, 1), padding=1, bias=True)
        self.bn2 = nn.BatchNorm2d(c2)
        self.lif2 = DualModeSpikingNode(leak=stem_leak, theta=theta)

        self.conv3 = nn.Conv2d(c2, c3, 3, stride=(2, 1), padding=1, bias=True)
        self.bn3 = nn.BatchNorm2d(c3)
        self.lif3 = DualModeSpikingNode(leak=stem_leak, theta=theta)

        # 상시 활성 공유 범용 전문가 1개 + 도메인 특화 전문가 4개 (print, table, handwriting, exam)
        self.shared_expert = V6ExpertTail(
            c3=c3,
            d_model=d_model,
            num_heads=num_heads,
            num_blocks=num_blocks,
            vocab_size=vocab_size,
            leak=stem_leak,
            theta=theta,
            attn_scale=attn_scale,
        )
        self.specialists = nn.ModuleList(
            [
                V6ExpertTail(
                    c3=c3,
                    d_model=d_model,
                    num_heads=num_heads,
                    num_blocks=num_blocks,
                    vocab_size=vocab_size,
                    leak=lk,
                    theta=theta,
                    attn_scale=attn_scale,
                )
                for lk in expert_leaks
            ]
        )

    def set_mode(self, mode: str) -> None:
        if mode not in ("qcfs", "snn"):
            raise ValueError(f"지원하지 않는 모드입니다: {mode}")
        self.mode = mode
        for m in self.modules():
            if isinstance(m, DualModeSpikingNode):
                m.mode = mode

    def set_qat(self, enabled: bool) -> None:
        self.qat_enabled = enabled
        self.shared_expert.set_qat(enabled)
        for sp in self.specialists:
            sp.set_qat(enabled)

    def forward_stem(self, x_ink: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """x_ink: [B, 1, 48, W] (0.0..1.0 정규화 잉크)"""
        steps = 1 if self.mode == "qcfs" else self.time_steps
        w1 = maybe_fake_quant_weight(self.conv1.weight, self.qat_enabled)
        c1 = _safe_bn2d(self.bn1, F.conv2d(x_ink, w1, self.conv1.bias, stride=(2, 2), padding=1))
        s1 = self.lif1(c1.unsqueeze(0).expand(steps, -1, -1, -1, -1))

        t, b, ch1, h1, wd1 = s1.shape
        w2 = maybe_fake_quant_weight(self.conv2.weight, self.qat_enabled)
        y2 = _safe_bn2d(self.bn2, F.conv2d(s1.reshape(t * b, ch1, h1, wd1), w2, self.conv2.bias, stride=(2, 1), padding=1))
        s2 = self.lif2(y2.reshape(t, b, self.c2, y2.shape[2], y2.shape[3]))

        _, _, ch2, h2, wd2 = s2.shape
        w3 = maybe_fake_quant_weight(self.conv3.weight, self.qat_enabled)
        y3 = _safe_bn2d(self.bn3, F.conv2d(s2.reshape(t * b, ch2, h2, wd2), w3, self.conv3.bias, stride=(2, 1), padding=1))
        s3 = self.lif3(y3.reshape(t, b, self.c3, y3.shape[2], y3.shape[3]))
        return s1, s2, s3

    def forward_domain(self, x_ink: torch.Tensor, domain_id: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """특정 도메인 배치에 대해 공유 전문가 + 해당 도메인 전문가 혼합 추론"""
        _, _, s3 = self.forward_stem(x_ink)
        sh_logits, sh_pool = self.shared_expert.forward_from_s3(s3)
        sp_logits, sp_pool = self.specialists[domain_id].forward_from_s3(s3)
        ws = self.shared_gate_q8 / 256.0
        wr = 1.0 - ws
        logits = sh_logits * ws + sp_logits * wr
        pooled = sh_pool * ws + sp_pool * wr
        return logits, pooled


def warm_start_v6_from_v3_checkpoints(
    model_v6: SpikeJamoV6SharedMoeNet,
    shared_ckpt_path: Optional[Path],
    specialist_ckpt_paths: Optional[Sequence[Optional[Path]]] = None,
) -> Dict[str, int]:
    """
    기존 v3/v4 체크포인트(`d=320, B=5`)의 학습된 스템·어텐션·FFN·CTC 지식을
    Net2Net 부분 슬라이스 복사로 `v6`(`d=512, B=6`)에 무손실 이식합니다.
    """
    copied_tensors = 0

    def copy_slice(dst: torch.Tensor, src: torch.Tensor) -> None:
        nonlocal copied_tensors
        slices = tuple(slice(0, min(ds, ss)) for ds, ss in zip(dst.shape, src.shape))
        dst[slices].copy_(src[slices].to(dst.dtype))
        copied_tensors += 1

    def load_tail_from_v3_state(tail: V6ExpertTail, st: Dict[str, torch.Tensor]) -> None:
        # conv4: v3 [320, 256, 3, 3] 전 채널을 무손실 복사하고, vband_lin [512, 3*320]이 스텝 0에서 정확히 1/3 수직 평균과 동치가 되게 초기화
        if "conv4.weight" in st:
            copy_slice(tail.conv4.weight, st["conv4.weight"])
            copy_slice(tail.conv4.bias, st["conv4.bias"])
            copy_slice(tail.bn4.weight, st["bn4.weight"])
            copy_slice(tail.bn4.bias, st["bn4.bias"])
            copy_slice(tail.bn4.running_mean, st["bn4.running_mean"])
            copy_slice(tail.bn4.running_var, st["bn4.running_var"])

        nn.init.zeros_(tail.vband_lin.weight)
        nn.init.zeros_(tail.vband_lin.bias)
        c4 = tail.c4
        for band_i in range(SNI8_V6_VERTICAL_BANDS):
            for ch in range(min(c4, tail.d_model)):
                tail.vband_lin.weight[ch, band_i * c4 + ch] = 1.0 / float(SNI8_V6_VERTICAL_BANDS)
        if tail.d_model > c4:
            # 상위 확장 채널(320..512)은 상-하 수직 차분(초성 vs 종성, 분자 vs 분모) 특징을 즉시 포착하도록 비대칭 미소 초기화
            nn.init.normal_(tail.vband_lin.weight[c4:, :], mean=0.0, std=0.025)

        for bi in range(min(len(tail.blocks), 5)):
            blk = tail.blocks[bi]
            # Net2Net 함수 보존 초기화: 확장 채널(320..512)이 기존 0..320 채널을 초기 오염시키지 않도록 소규모 정규화 및 교차항 0 설정
            for lin_m in (blk.q_lin, blk.k_lin, blk.v_lin, blk.out_lin, blk.ff1_lin, blk.ff2_lin):
                nn.init.normal_(lin_m.weight, mean=0.0, std=0.015)
                if lin_m.bias is not None:
                    nn.init.zeros_(lin_m.bias)
            pfx = f"blocks.{bi}."
            for k_sub in (
                "pos_conv.weight",
                "pos_conv.bias",
                "pos_bn.weight",
                "pos_bn.bias",
                "pos_bn.running_mean",
                "pos_bn.running_var",
                "q_lin.weight",
                "q_lin.bias",
                "q_bn.weight",
                "q_bn.bias",
                "q_bn.running_mean",
                "q_bn.running_var",
                "k_lin.weight",
                "k_lin.bias",
                "k_bn.weight",
                "k_bn.bias",
                "k_bn.running_mean",
                "k_bn.running_var",
                "v_lin.weight",
                "v_lin.bias",
                "v_bn.weight",
                "v_bn.bias",
                "v_bn.running_mean",
                "v_bn.running_var",
                "out_lin.weight",
                "out_lin.bias",
                "out_bn.weight",
                "out_bn.bias",
                "out_bn.running_mean",
                "out_bn.running_var",
                "ff1_lin.weight",
                "ff1_lin.bias",
                "ff1_bn.weight",
                "ff1_bn.bias",
                "ff1_bn.running_mean",
                "ff1_bn.running_var",
                "ff2_lin.weight",
                "ff2_lin.bias",
                "ff2_bn.weight",
                "ff2_bn.bias",
                "ff2_bn.running_mean",
                "ff2_bn.running_var",
            ):
                full_k = pfx + k_sub
                if full_k in st:
                    target_param = dict(blk.named_parameters()).get(k_sub)
                    if target_param is None:
                        target_param = dict(blk.named_buffers()).get(k_sub)
                    if target_param is not None:
                        copy_slice(target_param, st[full_k])

        if "ctc_head.weight" in st:
            nn.init.zeros_(tail.ctc_head.weight)
            copy_slice(tail.ctc_head.weight, st["ctc_head.weight"])
            copy_slice(tail.ctc_head.bias, st["ctc_head.bias"])
        for bi in range(min(len(tail.blocks), 5)):
            blk = tail.blocks[bi]
            if blk.out_lin.weight.shape[0] > 320:
                blk.out_lin.weight[:320, 320:].zero_()
            if blk.ff2_lin.weight.shape[0] > 320:
                blk.ff2_lin.weight[:320, 640:].zero_()

    with torch.no_grad():
        base_state = None
        if shared_ckpt_path is not None and shared_ckpt_path.exists():
            base_state = torch.load(shared_ckpt_path, map_location="cpu", weights_only=True)
            for stem_k in (
                "conv1.weight",
                "conv1.bias",
                "bn1.weight",
                "bn1.bias",
                "bn1.running_mean",
                "bn1.running_var",
                "conv2.weight",
                "conv2.bias",
                "bn2.weight",
                "bn2.bias",
                "bn2.running_mean",
                "bn2.running_var",
                "conv3.weight",
                "conv3.bias",
                "bn3.weight",
                "bn3.bias",
                "bn3.running_mean",
                "bn3.running_var",
            ):
                if stem_k in base_state:
                    dst_t = dict(model_v6.named_parameters()).get(stem_k)
                    if dst_t is None:
                        dst_t = dict(model_v6.named_buffers()).get(stem_k)
                    if dst_t is not None:
                        copy_slice(dst_t, base_state[stem_k])
            load_tail_from_v3_state(model_v6.shared_expert, base_state)

        for idx, sp in enumerate(model_v6.specialists):
            sp_path = specialist_ckpt_paths[idx] if (specialist_ckpt_paths and idx < len(specialist_ckpt_paths)) else None
            if sp_path is not None and sp_path.exists():
                sp_state = torch.load(sp_path, map_location="cpu", weights_only=True)
                load_tail_from_v3_state(sp, sp_state)
            elif base_state is not None:
                load_tail_from_v3_state(sp, base_state)

    return {"copiedTensors": copied_tensors}


def expected_sni8_v6_bytes(
    vocab: int,
    c1: int,
    c2: int,
    c3: int,
    d: int,
    blocks: int,
    router_feat_dim: int,
) -> int:
    conv_b = lambda out_c, in_c: 9 * out_c * in_c + 8 * out_c
    lin_b = lambda out_d, in_d: out_d * in_d + 8 * out_d
    stem = conv_b(c1, 1) + conv_b(c2, c1) + conv_b(c3, c2)
    pos_dw = 17 * d
    one_blk = pos_dw + 4 * d + 3 * lin_b(d, d) + 4 * d + lin_b(d, d) + 4 * d + lin_b(2 * d, d) + lin_b(d, 2 * d)
    ctc = vocab * d + 8 * vocab
    c4 = min(d, 320)
    tail_v6 = conv_b(c4, c3) + lin_b(d, SNI8_V6_VERTICAL_BANDS * c4) + blocks * one_blk + 4 * d + ctc
    router = 4 + SNI8_EXPERT_COUNT * (4 * router_feat_dim + 8)
    return 48 + stem + 4 + router + (SNI8_EXPERT_COUNT + 1) * (4 + tail_v6)


def _pack_dense_conv_sni8(w_f: np.ndarray, b_f: np.ndarray, theta: float) -> bytes:
    out_c = w_f.shape[0]
    return pack_threshold_absorbed_layer(
        w_f.reshape(out_c, -1),
        b_f,
        theta,
        input_scale=255.0,
        transpose_for_scatter=False,
        mean_input=None,
        enable_clip_search=True,
    )


def _pack_spike_conv_sni8(w_f: np.ndarray, b_f: np.ndarray, theta: float) -> bytes:
    out_c, in_c, kh, kw = w_f.shape
    return pack_threshold_absorbed_layer(
        w_f.reshape(out_c, in_c * kh * kw),
        b_f,
        theta,
        input_scale=1.0,
        transpose_for_scatter=True,
        mean_input=None,
        enable_clip_search=True,
    )


def _pack_spike_linear_sni8(w_f: np.ndarray, b_f: np.ndarray, theta: float) -> bytes:
    out_d, in_d = w_f.shape
    return pack_threshold_absorbed_layer(
        w_f.reshape(out_d, in_d),
        b_f,
        theta,
        input_scale=1.0,
        transpose_for_scatter=True,
        mean_input=None,
        enable_clip_search=True,
    )


def _pack_residual_linear_sni8(w_f: np.ndarray, b_f: np.ndarray, transpose_weights: bool = True) -> bytes:
    out_d, in_d = w_f.shape
    return pack_residual_q12_layer(
        w_f.reshape(out_d, in_d),
        b_f,
        transpose_for_scatter=transpose_weights,
        mean_input=None,
        enable_clip_search=True,
    )


def _pack_v6_expert(tail: V6ExpertTail) -> bytes:
    buf = bytearray()
    leak_q12 = int(round(tail.leak * 4096.0))
    buf.extend(struct.pack("<I", leak_q12))

    wf4, bf4 = fold_conv_bn(tail.conv4, tail.bn4)
    buf.extend(_pack_spike_conv_sni8(wf4.numpy(), bf4.numpy(), float(tail.lif4.theta)))

    wf_vb, bf_vb = fold_linear_bn(tail.vband_lin, None)
    buf.extend(_pack_residual_linear_sni8(wf_vb.numpy(), bf_vb.numpy(), transpose_weights=True))

    d = tail.d_model
    for blk in tail.blocks:
        pos_in_th = np.full(d, max(1, int(round(float(blk.pos_in_lif.theta) * 4096.0))), dtype="<i4")
        buf.extend(pos_in_th.tobytes())

        wf_pos, bf_pos = fold_conv1d_bn(blk.pos_conv, blk.pos_bn)
        # Rust pos_dwconv weight_k_major_i8: [k(0..5), d] == q_i8.T
        q_pos, sc_pos = optimal_symmetric_int8_per_row(wf_pos.numpy(), enable_clip_search=True)
        buf.extend(np.ascontiguousarray(q_pos.T, dtype="<i1").tobytes())
        buf.extend(np.clip(np.rint(sc_pos * float(1 << 20)), 0, (1 << 31) - 1).astype("<u4").tobytes())
        buf.extend(np.clip(np.rint(bf_pos.numpy() * 4096.0), -500_000_000, 500_000_000).astype("<i4").tobytes())

        in_th = np.full(d, max(1, int(round(float(blk.in_lif.theta) * 4096.0))), dtype="<i4")
        buf.extend(in_th.tobytes())

        for lin, bn, lif in (
            (blk.q_lin, blk.q_bn, blk.q_lif),
            (blk.k_lin, blk.k_bn, blk.k_lif),
            (blk.v_lin, blk.v_bn, blk.v_lif),
        ):
            wf, bf = fold_linear_bn(lin, bn)
            buf.extend(_pack_spike_linear_sni8(wf.numpy(), bf.numpy(), float(lif.theta)))

        attn_th = np.full(d, max(1, int(round(float(blk.attn_lif.theta) * 16384.0))), dtype="<i4")
        buf.extend(attn_th.tobytes())

        wf_out, bf_out = fold_linear_bn(blk.out_lin, blk.out_bn)
        buf.extend(_pack_residual_linear_sni8(wf_out.numpy(), bf_out.numpy(), transpose_weights=True))

        ff_in_th = np.full(d, max(1, int(round(float(blk.ff_in_lif.theta) * 4096.0))), dtype="<i4")
        buf.extend(ff_in_th.tobytes())

        wf_ff1, bf_ff1 = fold_linear_bn(blk.ff1_lin, blk.ff1_bn)
        buf.extend(_pack_spike_linear_sni8(wf_ff1.numpy(), bf_ff1.numpy(), float(blk.ff1_lif.theta)))

        wf_ff2, bf_ff2 = fold_linear_bn(blk.ff2_lin, blk.ff2_bn)
        buf.extend(_pack_residual_linear_sni8(wf_ff2.numpy(), bf_ff2.numpy(), transpose_weights=True))

    head_th = np.full(d, max(1, int(round(float(tail.head_lif.theta) * 4096.0))), dtype="<i4")
    buf.extend(head_th.tobytes())

    wf_ctc, bf_ctc = fold_linear_bn(tail.ctc_head, None)
    # CTC head는 Rust에서 row-major `[vocab, d]`로 읽음 (`transpose_weights=False`)
    buf.extend(_pack_residual_linear_sni8(wf_ctc.numpy(), bf_ctc.numpy(), transpose_weights=False))
    return bytes(buf)


def export_sni8_v6_zero_fp32(
    model: SpikeJamoV6SharedMoeNet,
    out_path: Path,
    router_weights_q16: Optional[np.ndarray] = None,
    router_bias_q36: Optional[np.ndarray] = None,
) -> int:
    """학습된 SpikeJamoV6SharedMoeNet을 FP32 0 Byte `SNI8 v6` 바이너리로 직렬화"""
    model_WasTraining = model.training
    model.eval()
    try:
        router_feat_dim = 8 + model.c3 + model.c1 + model.c2 + 8  # 464D 멀티스케일 라우터
        if router_weights_q16 is None:
            router_weights_q16 = np.zeros((SNI8_EXPERT_COUNT, router_feat_dim), dtype="<i4")
        if router_bias_q36 is None:
            router_bias_q36 = np.zeros(SNI8_EXPERT_COUNT, dtype="<i8")

        out = bytearray()
        out.extend(SNI8_MAGIC)
        out.extend(
            struct.pack(
                "<IIIIIIIIIII",
                SNI8_VERSION_V6,
                int(model.vocab_size),
                int(model.time_steps),
                int(model.c1),
                int(model.c2),
                int(model.c3),
                int(model.d_model),
                int(model.num_heads),
                int(model.num_blocks),
                int(round(model.stem_leak * 4096.0)),
                int(round(model.attn_scale * 16384.0)),
            )
        )

        wf1, bf1 = fold_conv_bn(model.conv1, model.bn1)
        out.extend(_pack_dense_conv_sni8(wf1.numpy(), bf1.numpy(), float(model.lif1.theta)))
        wf2, bf2 = fold_conv_bn(model.conv2, model.bn2)
        out.extend(_pack_spike_conv_sni8(wf2.numpy(), bf2.numpy(), float(model.lif2.theta)))
        wf3, bf3 = fold_conv_bn(model.conv3, model.bn3)
        out.extend(_pack_spike_conv_sni8(wf3.numpy(), bf3.numpy(), float(model.lif3.theta)))

        out.extend(struct.pack("<II", int(model.shared_gate_q8), int(router_feat_dim)))
        for eid in range(SNI8_EXPERT_COUNT):
            out.extend(np.asarray(router_weights_q16[eid], dtype="<i4").tobytes())
            out.extend(struct.pack("<q", int(router_bias_q36[eid])))

        out.extend(_pack_v6_expert(model.shared_expert))
        for sp in model.specialists:
            out.extend(_pack_v6_expert(sp))

        expected = expected_sni8_v6_bytes(
            model.vocab_size,
            model.c1,
            model.c2,
            model.c3,
            model.d_model,
            model.num_blocks,
            router_feat_dim,
        )
        if len(out) != expected:
            raise RuntimeError(f"SNI8 v6 바이트 길이 불일치: 실제 {len(out)} != 기대값 {expected}")

        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(bytes(out))
        return len(out)
    finally:
        model.train(model_WasTraining)


if __name__ == "__main__":
    import json
    from recalibrate_zero_fp32_router import FastRustZeroFp32

    net = SpikeJamoV6SharedMoeNet(vocab_size=271, c1=16, c2=32, c3=64, d_model=64, num_heads=4, num_blocks=2)
    aux = SyllableAuxDecoder(d_model=64, num_heads=4)
    _, pool_smoke = net.forward_domain(torch.rand(2, 1, 48, 128), 0)
    aux_loss = float(aux.compute_loss(pool_smoke, ["대한민국 관보 제2025-18호", "효능·효과 및 용법·용량"]).item())
    tmp_p = Path("D:/synapse/optic/runs/v6_qat/_smoke_v6.snnbin")
    sz = export_sni8_v6_zero_fp32(net, tmp_p)
    ffi = FastRustZeroFp32(Path("D:/synapse/optic/native-ocr/target/release/synapse_snn_ocr.dll"))
    dummy_img = np.full((48, 128), 245, dtype=np.uint8)
    dummy_img[14:34, 24:100] = 30
    feat_dim = 8 + 64 + 16 + 32 + 8
    q20 = ffi.extract_q20(str(tmp_p).encode("utf-8"), dummy_img, feat_dim=feat_dim)
    rec = ffi.recognize_zero_fp32(str(tmp_p).encode("utf-8"), dummy_img)
    tmp_p.unlink()
    print(json.dumps({"smokeOk": True, "auxLoss": round(aux_loss, 3), "bytes": sz, "q20Len": int(len(q20)), "zeroFp32": rec.get("zeroFp32")}))
