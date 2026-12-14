"""
Synapse SNN-OCR 모델 정의 및 .snnbin(SNOC v1) 바이너리 익스포터
- Stage A: QCFS (Quantized Clip-Floor-Shift, L=4) 기반 고속 ANN 사전학습
- Stage B: T=4 LIF 뉴런 + ATan Surrogate Gradient 미세조정
- Rust sdsa_recognizer.rs 와 수학적으로 100% 동치인 폴딩 및 순전파 규격 보장
"""

import json
import os
import struct
from typing import Dict, List, Tuple

import torch
import torch.nn as nn

VOCAB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "vocab.json")
SNOC_MAGIC = b"SNOC"
SNOC_VERSION_V1 = 1
SNOC_VERSION = 2
SNOC_VERSION_V3 = 3


def load_vocab(path: str = VOCAB_PATH) -> Dict:
    """공유 어휘집 vocab.json 로드"""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def text_to_jamo_ids(text: str, vocab: Dict) -> List[int]:
    """한글 완성형 문자를 초성(1..19)/중성(20..40)/종성(41..67)/기타(68..) 토큰 ID로 분해"""
    cho_off = int(vocab["choseongOffset"])
    jung_off = int(vocab["jungseongOffset"])
    jong_off = int(vocab["jongseongOffset"])
    other_off = int(vocab["otherOffset"])
    other_map = {ch: other_off + i for i, ch in enumerate(vocab["otherChars"])}
    compat_cho = {ch: cho_off + i for i, ch in enumerate(vocab["choseong"])}
    compat_jung = {ch: jung_off + i for i, ch in enumerate(vocab["jungseong"])}

    ids: List[int] = []
    for ch in text:
        code = ord(ch)
        if 0xAC00 <= code <= 0xD7A3:
            syllable = code - 0xAC00
            c = syllable // (21 * 28)
            v = (syllable % (21 * 28)) // 28
            f = syllable % 28
            ids.append(cho_off + c)
            ids.append(jung_off + v)
            if f > 0:
                ids.append(jong_off + (f - 1))
        elif ch in compat_cho:
            ids.append(compat_cho[ch])
        elif ch in compat_jung:
            ids.append(compat_jung[ch])
        elif ch in other_map:
            ids.append(other_map[ch])
    return ids


def jamo_ids_to_text(token_ids: List[int], vocab: Dict) -> str:
    """토큰 ID 시퀀스를 완성형 한글/영문/숫자 문자열로 복원 (Rust jamo_automata.rs 와 동일)"""
    blank_id = int(vocab["blankId"])
    cho_off = int(vocab["choseongOffset"])
    cho_list = vocab["choseong"]
    jung_off = int(vocab["jungseongOffset"])
    jung_list = vocab["jungseong"]
    jong_off = int(vocab["jongseongOffset"])
    jong_list = vocab["jongseong"]
    other_off = int(vocab["otherOffset"])
    other_chars = vocab["otherChars"]

    out: List[str] = []
    cur_cho = None
    cur_jung = None
    cur_jong = None

    def flush():
        nonlocal cur_cho, cur_jung, cur_jong
        if cur_cho is not None and cur_jung is not None and cur_jong is not None:
            out.append(chr(0xAC00 + (cur_cho * 21 + cur_jung) * 28 + (cur_jong + 1)))
        elif cur_cho is not None and cur_jung is not None:
            out.append(chr(0xAC00 + (cur_cho * 21 + cur_jung) * 28))
        elif cur_cho is not None:
            out.append(cho_list[cur_cho])
        elif cur_jung is not None:
            out.append(jung_list[cur_jung])
        elif cur_jong is not None:
            out.append(jong_list[cur_jong])
        cur_cho = None
        cur_jung = None
        cur_jong = None

    for tid in token_ids:
        if tid == blank_id:
            continue
        if cho_off <= tid < cho_off + len(cho_list):
            flush()
            cur_cho = tid - cho_off
        elif jung_off <= tid < jung_off + len(jung_list):
            v = tid - jung_off
            if cur_cho is not None and cur_jung is None and cur_jong is None:
                cur_jung = v
            else:
                flush()
                cur_jung = v
        elif jong_off <= tid < jong_off + len(jong_list):
            f = tid - jong_off
            if cur_cho is not None and cur_jung is not None and cur_jong is None:
                cur_jong = f
            else:
                flush()
                cur_jong = f
        elif tid >= other_off:
            flush()
            oi = tid - other_off
            if 0 <= oi < len(other_chars):
                out.append(other_chars[oi])

    flush()
    return "".join(out)


def greedy_ctc_decode(logits_btv: torch.Tensor, vocab: Dict, lengths: List[int] = None) -> List[str]:
    """[B, L, V] 로짓 배치에 대한 Greedy CTC 디코딩"""
    preds = logits_btv.argmax(dim=-1).detach().cpu().tolist()
    blank_id = int(vocab["blankId"])
    out_texts: List[str] = []
    for b, row in enumerate(preds):
        seq = row[: lengths[b]] if lengths is not None else row
        collapsed: List[int] = []
        prev = -1
        for tid in seq:
            if tid != blank_id and tid != prev:
                collapsed.append(tid)
            prev = tid
        out_texts.append(jamo_ids_to_text(collapsed, vocab))
    return out_texts


def levenshtein_distance(a: str, b: str) -> int:
    """문자 단위 레벤슈타인 편집 거리 (CER 계산용)"""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i]
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            curr.append(min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


class _QcfsSteFunction(torch.autograd.Function):
    """QCFS(Quantized Clip-Floor-Shift) 순전파/역전파 (L=4 양자화 계단 활성화)"""

    @staticmethod
    def forward(ctx, x: torch.Tensor, threshold: float, quant_steps: int):
        scaled = (x / threshold) * quant_steps + 0.5
        quantized = torch.clamp(torch.floor(scaled) / quant_steps, 0.0, 1.0)
        ctx.save_for_backward(x)
        ctx.threshold = threshold
        return quantized

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        (x,) = ctx.saved_tensors
        in_range = (x >= 0.0) & (x <= ctx.threshold)
        slope = torch.where(in_range, 1.0, 0.05).to(grad_output.dtype)
        return grad_output * (slope / ctx.threshold), None, None


class _AtanSurrogateSpike(torch.autograd.Function):
    """ATan 대리 기울기(Surrogate Gradient) 이진 스파이크 발화 함수"""

    @staticmethod
    def forward(ctx, v_minus_theta: torch.Tensor, alpha: float = 2.0):
        ctx.save_for_backward(v_minus_theta)
        ctx.alpha = alpha
        return (v_minus_theta >= 0.0).to(v_minus_theta.dtype)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        (v_diff,) = ctx.saved_tensors
        pi = 3.141592653589793
        denom = 1.0 + (pi * ctx.alpha * v_diff).pow(2)
        grad_in = grad_output * (ctx.alpha / (2.0 * denom))
        return grad_in, None


class DualModeSpikingNode(nn.Module):
    """Stage A(QCFS)와 Stage B(T=4 LIF Soft Reset)를 전환 가능한 뉴런 레이어"""

    def __init__(self, leak: float = 0.75, theta: float = 1.0, quant_steps: int = 4):
        super().__init__()
        self.leak = float(leak)
        self.theta = float(theta)
        self.quant_steps = int(quant_steps)
        self.mode = "snn"  # "qcfs" | "snn"
        self.last_firing_rate = 0.0

    def forward(self, seq_x: torch.Tensor) -> torch.Tensor:
        # seq_x shape: [T, B, ...]
        if self.mode == "qcfs":
            return _QcfsSteFunction.apply(seq_x, self.theta, self.quant_steps)

        time_steps = seq_x.shape[0]
        mem = torch.zeros_like(seq_x[0])
        spikes = []
        for t in range(time_steps):
            mem = mem * self.leak + seq_x[t]
            s = _AtanSurrogateSpike.apply(mem - self.theta, 2.0)
            mem = mem - s * self.theta  # Soft Reset
            spikes.append(s)
        out = torch.stack(spikes, dim=0)
        if not self.training:
            with torch.no_grad():
                self.last_firing_rate = float(out.float().mean().item())
        return out


def _safe_bn2d(bn: nn.BatchNorm2d, x: torch.Tensor) -> torch.Tensor:
    """ROCm gfx1200 MIOpen BatchNorm 우회용 무동기화(Zero-Sync) 단일 패스 ATen FP32 BatchNorm2d"""
    xf = x.float()
    if bn.training:
        n_elem = xf.shape[0] * xf.shape[2] * xf.shape[3]
        var_biased, mean = torch.var_mean(xf, dim=(0, 2, 3), correction=0)
        if n_elem > 1:
            with torch.no_grad():
                m = bn.momentum if bn.momentum is not None else 0.1
                var_unbiased = var_biased * (float(n_elem) / float(n_elem - 1))
                valid = torch.isfinite(mean) & torch.isfinite(var_unbiased)
                bn.running_mean.copy_(torch.where(valid, bn.running_mean * (1.0 - m) + mean * m, bn.running_mean))
                bn.running_var.copy_(
                    torch.where(valid, bn.running_var * (1.0 - m) + var_unbiased.clamp_min(0.0) * m, bn.running_var)
                )
                if bn.num_batches_tracked is not None:
                    bn.num_batches_tracked.add_(1)
        inv = torch.rsqrt(var_biased.clamp_min(0.0) + bn.eps)
        out = (xf - mean[None, :, None, None]) * inv[None, :, None, None]
    else:
        inv = torch.rsqrt(bn.running_var.float().clamp_min(0.0) + bn.eps)
        out = (xf - bn.running_mean.float()[None, :, None, None]) * inv[None, :, None, None]
    out = out * bn.weight.float()[None, :, None, None] + bn.bias.float()[None, :, None, None]
    return out.to(x.dtype)


def _safe_bn1d(bn: nn.BatchNorm1d, x: torch.Tensor) -> torch.Tensor:
    """ROCm gfx1200 MIOpen BatchNorm 우회용 무동기화(Zero-Sync) 단일 패스 ATen FP32 BatchNorm1d"""
    xf = x.float()
    if bn.training:
        n_elem = xf.shape[0]
        var_biased, mean = torch.var_mean(xf, dim=0, correction=0)
        if n_elem > 1:
            with torch.no_grad():
                m = bn.momentum if bn.momentum is not None else 0.1
                var_unbiased = var_biased * (float(n_elem) / float(n_elem - 1))
                valid = torch.isfinite(mean) & torch.isfinite(var_unbiased)
                bn.running_mean.copy_(torch.where(valid, bn.running_mean * (1.0 - m) + mean * m, bn.running_mean))
                bn.running_var.copy_(
                    torch.where(valid, bn.running_var * (1.0 - m) + var_unbiased.clamp_min(0.0) * m, bn.running_var)
                )
                if bn.num_batches_tracked is not None:
                    bn.num_batches_tracked.add_(1)
        inv = torch.rsqrt(var_biased.clamp_min(0.0) + bn.eps)
        out = (xf - mean[None, :]) * inv[None, :]
    else:
        inv = torch.rsqrt(bn.running_var.float().clamp_min(0.0) + bn.eps)
        out = (xf - bn.running_mean.float()[None, :]) * inv[None, :]
    out = out * bn.weight.float()[None, :] + bn.bias.float()[None, :]
    return out.to(x.dtype)


class SdsaTransformerBlock(nn.Module):
    """위치 보존 Spiking Depthwise Conv1d + 곱셈 없는 Spiking Self-Attention + Spiking FFN 블록 (SNOC v2)"""

    def __init__(self, d_model: int = 320, num_heads: int = 10, leak: float = 0.75, theta: float = 1.0, attn_scale: float = 2.0):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.attn_scale = attn_scale
        ffn_dim = d_model * 2

        self.pos_in_lif = DualModeSpikingNode(leak=leak, theta=theta)
        self.pos_conv = nn.Conv1d(d_model, d_model, kernel_size=5, padding=2, groups=d_model, bias=True)
        self.pos_bn = nn.BatchNorm1d(d_model)

        self.in_lif = DualModeSpikingNode(leak=leak, theta=theta)

        self.q_lin = nn.Linear(d_model, d_model, bias=True)
        self.q_bn = nn.BatchNorm1d(d_model)
        self.q_lif = DualModeSpikingNode(leak=leak, theta=theta)

        self.k_lin = nn.Linear(d_model, d_model, bias=True)
        self.k_bn = nn.BatchNorm1d(d_model)
        self.k_lif = DualModeSpikingNode(leak=leak, theta=theta)

        self.v_lin = nn.Linear(d_model, d_model, bias=True)
        self.v_bn = nn.BatchNorm1d(d_model)
        self.v_lif = DualModeSpikingNode(leak=leak, theta=theta)

        self.attn_lif = DualModeSpikingNode(leak=leak, theta=theta)
        self.out_lin = nn.Linear(d_model, d_model, bias=True)
        self.out_bn = nn.BatchNorm1d(d_model)

        self.ff_in_lif = DualModeSpikingNode(leak=leak, theta=theta)
        self.ff1_lin = nn.Linear(d_model, ffn_dim, bias=True)
        self.ff1_bn = nn.BatchNorm1d(ffn_dim)
        self.ff1_lif = DualModeSpikingNode(leak=leak, theta=theta)

        self.ff2_lin = nn.Linear(ffn_dim, d_model, bias=True)
        self.ff2_bn = nn.BatchNorm1d(d_model)

        # 5블록 심층 잔차 경로 초기 폭주 방지를 위한 Residual BN 스케일 안정화
        nn.init.constant_(self.pos_bn.weight, 0.25)
        nn.init.constant_(self.out_bn.weight, 0.5)
        nn.init.constant_(self.ff2_bn.weight, 0.5)

    @staticmethod
    def _linear_bn(lin: nn.Linear, bn: nn.BatchNorm1d, x: torch.Tensor) -> torch.Tensor:
        # x shape: [T, B, L, D_in]
        t, b, l, _ = x.shape
        y = lin(x.reshape(t * b * l, -1))
        y = _safe_bn1d(bn, y)
        return y.reshape(t, b, l, -1)

    def _pos_dwconv_bn(self, s_pos_in: torch.Tensor) -> torch.Tensor:
        # MIOpen gfx1200 groups=D 1D 커널 및 BatchNorm 메모리 오염 우회: 순수 텐서 슬라이스 동치 연산 [T, B, L, D]
        t, b, l, d = s_pos_in.shape
        w5 = self.pos_conv.weight.squeeze(1)  # [D, 5]
        xp = torch.nn.functional.pad(s_pos_in, (0, 0, 2, 2))
        y = (
            xp[:, :, 0:l, :] * w5[:, 0]
            + xp[:, :, 1 : l + 1, :] * w5[:, 1]
            + xp[:, :, 2 : l + 2, :] * w5[:, 2]
            + xp[:, :, 3 : l + 3, :] * w5[:, 3]
            + xp[:, :, 4 : l + 4, :] * w5[:, 4]
        )
        if self.pos_conv.bias is not None:
            y = y + self.pos_conv.bias
        y = _safe_bn1d(self.pos_bn, y.reshape(t * b * l, d))
        return y.reshape(t, b, l, d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        t, b, l, d = x.shape
        s_pos_in = self.pos_in_lif(x)
        pos_out = self._pos_dwconv_bn(s_pos_in)
        x0 = x + pos_out

        s_in = self.in_lif(x0)

        q_s = self.q_lif(self._linear_bn(self.q_lin, self.q_bn, s_in))
        k_s = self.k_lif(self._linear_bn(self.k_lin, self.k_bn, s_in))
        v_s = self.v_lif(self._linear_bn(self.v_lin, self.v_bn, s_in))

        qh = q_s.view(t, b, l, self.num_heads, self.head_dim).permute(0, 1, 3, 2, 4)
        kh = k_s.view(t, b, l, self.num_heads, self.head_dim).permute(0, 1, 3, 2, 4)
        vh = v_s.view(t, b, l, self.num_heads, self.head_dim).permute(0, 1, 3, 2, 4)

        scale = self.attn_scale / float(max(1, l))
        kv = torch.matmul(kh.transpose(-1, -2), vh)
        ctx = torch.matmul(qh, kv) * scale
        ctx = ctx.permute(0, 1, 3, 2, 4).reshape(t, b, l, d)

        attn_s = self.attn_lif(ctx)
        proj = self._linear_bn(self.out_lin, self.out_bn, attn_s)
        x1 = x0 + proj

        s_ff_in = self.ff_in_lif(x1)
        ff1_s = self.ff1_lif(self._linear_bn(self.ff1_lin, self.ff1_bn, s_ff_in))
        ff2 = self._linear_bn(self.ff2_lin, self.ff2_bn, ff1_s)
        return x1 + ff2


class SpikeJamoOcrNet(nn.Module):
    """Synapse SNN-OCR 한국어 자모 CTC 네트워크 (SNOC v2 / SNOC v3 고해상도 stride_w=2 지원)"""

    def __init__(
        self,
        vocab_size: int = 271,
        time_steps: int = 4,
        c1: int = 64,
        c2: int = 128,
        c3: int = 256,
        d_model: int = 320,
        num_heads: int = 10,
        num_blocks: int = 5,
        leak: float = 0.75,
        theta: float = 1.0,
        attn_scale: float = 2.0,
        conv2_stride_w: int = 2,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.time_steps = time_steps
        self.c1 = c1
        self.c2 = c2
        self.c3 = c3
        self.d_model = d_model
        self.num_heads = num_heads
        self.num_blocks = num_blocks
        self.leak = leak
        self.attn_scale = attn_scale
        self.conv2_stride_w = int(conv2_stride_w)
        self.seq_stride = 2 * self.conv2_stride_w
        self.mode = "snn"

        self.conv1 = nn.Conv2d(1, c1, 3, stride=(2, 2), padding=1, bias=True)
        self.bn1 = nn.BatchNorm2d(c1)
        self.lif1 = DualModeSpikingNode(leak=leak, theta=theta)

        self.conv2 = nn.Conv2d(c1, c2, 3, stride=(2, self.conv2_stride_w), padding=1, bias=True)
        self.bn2 = nn.BatchNorm2d(c2)
        self.lif2 = DualModeSpikingNode(leak=leak, theta=theta)

        self.conv3 = nn.Conv2d(c2, c3, 3, stride=(2, 1), padding=1, bias=True)
        self.bn3 = nn.BatchNorm2d(c3)
        self.lif3 = DualModeSpikingNode(leak=leak, theta=theta)

        self.conv4 = nn.Conv2d(c3, d_model, 3, stride=(2, 1), padding=1, bias=True)
        self.bn4 = nn.BatchNorm2d(d_model)
        self.lif4 = DualModeSpikingNode(leak=leak, theta=theta)

        self.blocks = nn.ModuleList(
            [
                SdsaTransformerBlock(
                    d_model=d_model,
                    num_heads=num_heads,
                    leak=leak,
                    theta=theta,
                    attn_scale=attn_scale,
                )
                for _ in range(num_blocks)
            ]
        )

        self.head_lif = DualModeSpikingNode(leak=leak, theta=theta)
        self.ctc_head = nn.Linear(d_model, vocab_size, bias=True)

    def set_mode(self, mode: str):
        if mode not in ("qcfs", "snn"):
            raise ValueError(f"지원하지 않는 실행 모드입니다: {mode}")
        self.mode = mode
        for m in self.modules():
            if isinstance(m, DualModeSpikingNode):
                m.mode = mode

    def _conv_bn_seq(
        self, conv: nn.Conv2d, bn: nn.BatchNorm2d, lif: DualModeSpikingNode, seq_x: torch.Tensor
    ) -> torch.Tensor:
        t, b, c, h, w = seq_x.shape
        y = _safe_bn2d(bn, conv(seq_x.reshape(t * b, c, h, w)))
        _, oc, oh, ow = y.shape
        return lif(y.reshape(t, b, oc, oh, ow))

    def get_mean_firing_rate(self) -> float:
        rates = [m.last_firing_rate for m in self.modules() if isinstance(m, DualModeSpikingNode)]
        return float(sum(rates) / max(1, len(rates)))

    def forward(self, x_img: torch.Tensor) -> torch.Tensor:
        # x_img shape: [B, 1, 32, W]
        steps = 1 if self.mode == "qcfs" else self.time_steps

        c1 = _safe_bn2d(self.bn1, self.conv1(x_img))
        s1 = self.lif1(c1.unsqueeze(0).expand(steps, -1, -1, -1, -1))
        s2 = self._conv_bn_seq(self.conv2, self.bn2, self.lif2, s1)
        s3 = self._conv_bn_seq(self.conv3, self.bn3, self.lif3, s2)
        s4 = self._conv_bn_seq(self.conv4, self.bn4, self.lif4, s3)

        # Height axis mean pool -> [T, B, L, D]
        x = s4.mean(dim=3).permute(0, 1, 3, 2).contiguous()

        for blk in self.blocks:
            x = blk(x)

        s_out = self.head_lif(x)
        pooled = s_out.mean(dim=0)  # [B, L, D]
        return self.ctc_head(pooled)  # [B, L, V]


def fold_conv_bn(conv: nn.Conv2d, bn: nn.BatchNorm2d) -> Tuple[torch.Tensor, torch.Tensor]:
    """Conv2d + BatchNorm2d 가중치를 추론 전용 단일 Conv(W, b)로 무손실 폴딩"""
    w = conv.weight.detach().float().cpu()
    b = conv.bias.detach().float().cpu() if conv.bias is not None else torch.zeros(conv.out_channels)
    gamma = bn.weight.detach().float().cpu()
    beta = bn.bias.detach().float().cpu()
    mean = bn.running_mean.detach().float().cpu()
    var = bn.running_var.detach().float().cpu()
    scale = gamma / torch.sqrt(var + bn.eps)
    w_folded = w * scale.view(-1, 1, 1, 1)
    b_folded = (b - mean) * scale + beta
    return w_folded.contiguous(), b_folded.contiguous()


def fold_linear_bn(lin: nn.Linear, bn: nn.BatchNorm1d = None) -> Tuple[torch.Tensor, torch.Tensor]:
    """Linear (+ 선택적 BatchNorm1d) 가중치를 단일 Linear(W, b)로 무손실 폴딩"""
    w = lin.weight.detach().float().cpu()
    b = lin.bias.detach().float().cpu() if lin.bias is not None else torch.zeros(lin.out_features)
    if bn is None:
        return w.contiguous(), b.contiguous()
    gamma = bn.weight.detach().float().cpu()
    beta = bn.bias.detach().float().cpu()
    mean = bn.running_mean.detach().float().cpu()
    var = bn.running_var.detach().float().cpu()
    scale = gamma / torch.sqrt(var + bn.eps)
    w_folded = w * scale.view(-1, 1)
    b_folded = (b - mean) * scale + beta
    return w_folded.contiguous(), b_folded.contiguous()


def fold_conv1d_bn(conv: nn.Conv1d, bn: nn.BatchNorm1d) -> Tuple[torch.Tensor, torch.Tensor]:
    """Depthwise Conv1d [D, 1, K] + BatchNorm1d [D] 가중치를 [D, K] 및 [D]로 무손실 폴딩"""
    w = conv.weight.detach().float().cpu().squeeze(1)  # [D, K]
    b = conv.bias.detach().float().cpu() if conv.bias is not None else torch.zeros(conv.out_channels)
    gamma = bn.weight.detach().float().cpu()
    beta = bn.bias.detach().float().cpu()
    mean = bn.running_mean.detach().float().cpu()
    var = bn.running_var.detach().float().cpu()
    scale = gamma / torch.sqrt(var + bn.eps)
    w_folded = w * scale.view(-1, 1)
    b_folded = (b - mean) * scale + beta
    return w_folded.contiguous(), b_folded.contiguous()


def _write_tensor(f, tensor: torch.Tensor):
    f.write(tensor.detach().float().cpu().numpy().astype("<f4").tobytes())


def load_warm_start_checkpoint(model: SpikeJamoOcrNet, ckpt_path: str) -> Tuple[int, int]:
    """
    기존 사전학습 체크포인트(.pt)로부터 백본 가중치와 기존 어휘(0..204) 헤드 가중치를 무손실 승계합니다.
    (conv2 커널 [128, 64, 3, 3]은 stride=(2,2)->(2,1) 전환 시에도 100% 호환)
    """
    state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    own_state = model.state_dict()
    loaded_full = 0
    loaded_partial = 0

    with torch.no_grad():
        for k, v in state.items():
            if k not in own_state:
                continue
            dst = own_state[k]
            if dst.shape == v.shape:
                dst.copy_(v.to(dst.dtype))
                loaded_full += 1
            elif k == "ctc_head.weight" and dst.ndim == 2 and v.ndim == 2 and dst.shape[1] == v.shape[1]:
                n_copy = min(dst.shape[0], v.shape[0])
                dst[:n_copy].copy_(v[:n_copy].to(dst.dtype))
                if dst.shape[0] > n_copy:
                    nn.init.normal_(dst[n_copy:], mean=0.0, std=0.02)
                loaded_partial += 1
            elif k == "ctc_head.bias" and dst.ndim == 1 and v.ndim == 1:
                n_copy = min(dst.shape[0], v.shape[0])
                dst[:n_copy].copy_(v[:n_copy].to(dst.dtype))
                if dst.shape[0] > n_copy:
                    dst[n_copy:].fill_(-2.5)
                loaded_partial += 1
    model.load_state_dict(own_state)
    return loaded_full, loaded_partial


def export_snnbin(model: SpikeJamoOcrNet, out_path: str):
    """학습된 SpikeJamoOcrNet을 Rust SnnOcrModel(.snnbin SNOC v2/v3)과 100% 호환되는 바이너리로 저장"""
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    out_version = SNOC_VERSION_V3 if int(model.conv2.stride[1]) == 1 else SNOC_VERSION
    with open(out_path, "wb") as f:
        f.write(SNOC_MAGIC)
        f.write(
            struct.pack(
                "<IIIIIIIIIff",
                out_version,
                int(model.vocab_size),
                int(model.time_steps),
                int(model.c1),
                int(model.c2),
                int(model.c3),
                int(model.d_model),
                int(model.num_heads),
                int(model.num_blocks),
                float(model.leak),
                float(model.attn_scale),
            )
        )

        for conv, bn, lif in [
            (model.conv1, model.bn1, model.lif1),
            (model.conv2, model.bn2, model.lif2),
            (model.conv3, model.bn3, model.lif3),
            (model.conv4, model.bn4, model.lif4),
        ]:
            wf, bf = fold_conv_bn(conv, bn)
            _write_tensor(f, wf)
            _write_tensor(f, bf)
            f.write(struct.pack("<f", float(lif.theta)))

        for blk in model.blocks:
            f.write(struct.pack("<f", float(blk.pos_in_lif.theta)))
            wf_pos, bf_pos = fold_conv1d_bn(blk.pos_conv, blk.pos_bn)
            _write_tensor(f, wf_pos)
            _write_tensor(f, bf_pos)

            f.write(struct.pack("<f", float(blk.in_lif.theta)))
            for lin, bn, lif in [
                (blk.q_lin, blk.q_bn, blk.q_lif),
                (blk.k_lin, blk.k_bn, blk.k_lif),
                (blk.v_lin, blk.v_bn, blk.v_lif),
            ]:
                wf, bf = fold_linear_bn(lin, bn)
                _write_tensor(f, wf)
                _write_tensor(f, bf)
                f.write(struct.pack("<f", float(lif.theta)))

            f.write(struct.pack("<f", float(blk.attn_lif.theta)))
            wf_out, bf_out = fold_linear_bn(blk.out_lin, blk.out_bn)
            _write_tensor(f, wf_out)
            _write_tensor(f, bf_out)

            f.write(struct.pack("<f", float(blk.ff_in_lif.theta)))
            wf_ff1, bf_ff1 = fold_linear_bn(blk.ff1_lin, blk.ff1_bn)
            _write_tensor(f, wf_ff1)
            _write_tensor(f, bf_ff1)
            f.write(struct.pack("<f", float(blk.ff1_lif.theta)))

            wf_ff2, bf_ff2 = fold_linear_bn(blk.ff2_lin, blk.ff2_bn)
            _write_tensor(f, wf_ff2)
            _write_tensor(f, bf_ff2)

        f.write(struct.pack("<f", float(model.head_lif.theta)))
        wf_ctc, bf_ctc = fold_linear_bn(model.ctc_head, None)
        _write_tensor(f, wf_ctc)
        _write_tensor(f, bf_ctc)
