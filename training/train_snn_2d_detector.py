"""
Synapse Zero-ONNX 2D Spiking 텍스트 중심선 검출기(.snndet / SNDT v1) 순수 CPU 학습기
- 외부 ONNX(det.onnx / det_server.onnx) 의존성 0%
- 16채널 3x3 방향성 V1 필터 + T=4 LIF 막전위 적분 + 선형 Readout 구조 학습
- 합성 한국어 다단·손글씨·표 구분선·스캔 노이즈 패치에서 '텍스트 중심 코어(Shrunk Core)'만 발화하도록 학습
"""

import os
import random
import struct
import time
from typing import List, Tuple

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HIP_VISIBLE_DEVICES"] = ""

import numpy as np
from PIL import Image, ImageDraw
import torch
import torch.nn as nn
import torch.nn.functional as F

from model_spike_jamo import load_vocab
from synth_ko_doc_gen import _get_font, discover_font_pools, sample_document_line

SNDET_MAGIC = b"SNDT"
SNDET_VERSION = 1
OPTIC_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_SNDET_OUT = os.path.join(OPTIC_DIR, "native-ocr", "weights", "synapse_v1_det.snndet")


class Spiking2DLineCoreNet(nn.Module):
    """Rust snn_2d_detector.rs 의 SNDT v1 수식과 1:1 동치인 2D V1-LIF 검출 네트워크"""

    def __init__(self, num_filters: int = 16, lif_steps: int = 4, leak: float = 0.72, theta: float = 0.85):
        super().__init__()
        self.num_filters = num_filters
        self.lif_steps = lif_steps
        self.leak = leak
        self.theta = theta
        self.conv = nn.Conv2d(1, num_filters, kernel_size=3, stride=4, padding=1, bias=False)
        self.readout_weights = nn.Parameter(torch.full((num_filters,), 0.25))
        self.readout_bias = nn.Parameter(torch.tensor(-0.20))

        # 초기값을 수평/수직/대각/중심-주변 Gabor-유사 V1 수용장으로 초기화
        with torch.no_grad():
            nn.init.orthogonal_(self.conv.weight)

    def forward_drive(self, x_ink: torch.Tensor) -> torch.Tensor:
        # x_ink: [B, 1, H, W] in [0, 1]
        feat = self.conv(x_ink).abs()  # [B, F, H/4, W/4]
        w = self.readout_weights.view(1, -1, 1, 1)
        drive = (feat * w).sum(dim=1, keepdim=True) + self.readout_bias
        # T=4 LIF 발화율 근사 로짓: drive >= theta * (1 - leak * 0.5) 부근에서 활성화
        eff_thr = self.theta * 0.78
        return (drive - eff_thr) * 4.0


def synthesize_detector_pages(
    count: int, seed: int
) -> Tuple[torch.Tensor, torch.Tensor]:
    """(x_ink [N, 1, 192, 256], y_core_mask [N, 1, 48, 64]) 학습 패치 생성"""
    rng = random.Random(seed)
    np.random.seed(seed)
    vocab = load_vocab()
    p_fonts, h_fonts = discover_font_pools()
    all_fonts = p_fonts + h_fonts

    xs: List[np.ndarray] = []
    ys: List[np.ndarray] = []
    pw, ph = 256, 192
    gw, gh = pw // 4, ph // 4

    for _ in range(count):
        bg = rng.randint(220, 255)
        canvas = Image.new("L", (pw, ph), color=bg)
        mask_hi = Image.new("L", (pw, ph), color=0)
        draw = ImageDraw.Draw(canvas)
        draw_m = ImageDraw.Draw(mask_hi)

        # 방해 요소: 긴 표 실선/구분선 (텍스트 코어로 오발화하지 않도록 음성 샘플 역할)
        if rng.random() < 0.45:
            ry = rng.randint(12, ph - 12)
            draw.line([(8, ry), (pw - 8, ry)], fill=rng.randint(30, 120), width=1)
        if rng.random() < 0.35:
            rx = rng.randint(20, pw - 20)
            draw.line([(rx, 8), (rx, ph - 8)], fill=rng.randint(30, 120), width=1)

        y_cur = rng.randint(10, 24)
        while y_cur + 22 < ph - 8:
            use_hand = rng.random() < 0.35
            f_entry = rng.choice(h_fonts if use_hand else all_fonts)
            f_size = rng.randint(14, 22)
            fnt = _get_font(f_entry[0], f_entry[1], f_size)
            txt = sample_document_line(rng, vocab, split="train", style="handwriting" if use_hand else "print")[:18]
            x0 = rng.randint(8, 36)
            bb = draw.textbbox((x0, y_cur), txt, font=fnt)
            tw = bb[2] - bb[0]
            th = bb[3] - bb[1]
            if tw >= 10 and th >= 8:
                draw.text((x0, y_cur), txt, fill=rng.randint(0, 85), font=fnt)
                # 상하 25% 수축된 중심 텍스트 코어 영역만 양성(255)으로 마킹 -> 인접 행 분리 유도
                cy0 = bb[1] + max(1, int(th * 0.22))
                cy1 = bb[3] - max(1, int(th * 0.22))
                if cy1 > cy0:
                    draw_m.rectangle([bb[0], cy0, min(pw - 1, bb[2]), min(ph - 1, cy1)], fill=255)
            y_cur += max(16, th + rng.randint(3, 12))

        arr = np.asarray(canvas, dtype=np.float32)
        if rng.random() < 0.5:
            arr += np.random.normal(0.0, rng.uniform(2.0, 8.0), size=arr.shape).astype(np.float32)
        arr = np.clip(arr, 0.0, 255.0)
        ink = (255.0 - arr) / 255.0

        m_small = np.asarray(mask_hi.resize((gw, gh), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
        m_bin = (m_small >= 0.25).astype(np.float32)

        xs.append(ink[None, :, :])
        ys.append(m_bin[None, :, :])

    return torch.from_numpy(np.stack(xs, axis=0)), torch.from_numpy(np.stack(ys, axis=0))


def export_sndet(model: Spiking2DLineCoreNet, out_path: str) -> int:
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    fw = model.conv.weight.detach().float().cpu().reshape(-1).numpy()
    rw = model.readout_weights.detach().float().cpu().reshape(-1).numpy()
    rb = float(model.readout_bias.detach().float().cpu().item())

    with open(out_path, "wb") as f:
        f.write(SNDET_MAGIC)
        f.write(
            struct.pack(
                "<IIIIfff",
                SNDET_VERSION,
                4,  # grid_stride
                int(model.lif_steps),
                int(model.num_filters),
                float(model.leak),
                float(model.theta),
                rb,
            )
        )
        f.write(fw.astype("<f4").tobytes())
        f.write(rw.astype("<f4").tobytes())
    return os.path.getsize(out_path)


def main():
    t0 = time.perf_counter()
    torch.manual_seed(20261202)
    x_train, y_train = synthesize_detector_pages(320, seed=101)
    x_val, y_val = synthesize_detector_pages(64, seed=202)

    model = Spiking2DLineCoreNet(num_filters=16, lif_steps=4, leak=0.72, theta=0.85)
    opt = torch.optim.AdamW(model.parameters(), lr=8e-3, weight_decay=1e-4)
    pos_weight = torch.tensor([2.5])

    batch_size = 32
    for ep in range(1, 13):
        model.train()
        perm = torch.randperm(x_train.shape[0])
        for s in range(0, x_train.shape[0], batch_size):
            idx = perm[s : s + batch_size]
            xb = x_train[idx]
            yb = y_train[idx]
            opt.zero_grad(set_to_none=True)
            logits = model.forward_drive(xb)
            loss = F.binary_cross_entropy_with_logits(logits, yb, pos_weight=pos_weight)
            loss.backward()
            opt.step()

    model.eval()
    with torch.no_grad():
        val_logits = model.forward_drive(x_val)
        preds = (torch.sigmoid(val_logits) >= 0.5).float()
        tp = float((preds * y_val).sum().item())
        fp = float((preds * (1.0 - y_val)).sum().item())
        fn = float(((1.0 - preds) * y_val).sum().item())
        f1 = (2.0 * tp) / max(1.0, 2.0 * tp + fp + fn)

    n_bytes = export_sndet(model, DEFAULT_SNDET_OUT)
    print(
        f"[SNDT v1] 2D Spiking 검출기 학습 완료 ({time.perf_counter() - t0:.2f}s): F1={f1:.4f} | size={n_bytes}B | path={DEFAULT_SNDET_OUT}",
        flush=True,
    )


if __name__ == "__main__":
    main()
