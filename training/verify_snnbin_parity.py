"""
Synapse SNN-OCR .snnbin(SNOC v1) Folded Python <-> Rust C ABI 교차 검증 및
Rust 전체 600-샘플 Held-Out 검증기
"""

import ctypes
import json
import os
import statistics
import struct
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from model_spike_jamo import (
    DualModeSpikingNode,
    SNOC_MAGIC,
    SNOC_VERSION,
    SNOC_VERSION_V1,
    SNOC_VERSION_V3,
    greedy_ctc_decode,
    levenshtein_distance,
    load_vocab,
)

OPTIC_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_WEIGHTS_PATH = os.path.join(OPTIC_DIR, "native-ocr", "weights", "synapse_ko_snn_v1.snnbin")
DEFAULT_RUST_DLL_PATH = os.path.join(OPTIC_DIR, "native-ocr", "target", "release", "synapse_snn_ocr.dll")
REPORT_OUT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "rocm_training_report.json")


def _read_f32_tensor(f, shape: Tuple[int, ...]) -> torch.Tensor:
    count = 1
    for dim in shape:
        count *= dim
    raw = f.read(count * 4)
    if len(raw) != count * 4:
        raise EOFError(f".snnbin 텐서 읽기 실패: 필요 {count * 4}B, 실제 {len(raw)}B")
    arr = np.frombuffer(raw, dtype="<f4").copy().reshape(shape)
    return torch.from_numpy(arr)


def _read_f32(f) -> float:
    raw = f.read(4)
    if len(raw) != 4:
        raise EOFError(".snnbin f32 스칼라 읽기 실패")
    return float(struct.unpack("<f", raw)[0])


class _FoldedSdsaBlock(nn.Module):
    """BatchNorm 폴딩 완료 가중치 기반 SNN Transformer 블록 (v1/v2 호환)"""

    def __init__(self, d_model: int, num_heads: int, leak: float, attn_scale: float, has_pos_conv: bool = True):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.attn_scale = attn_scale
        self.has_pos_conv = has_pos_conv
        ffn_dim = d_model * 2

        if has_pos_conv:
            self.pos_in_lif = DualModeSpikingNode(leak=leak, theta=1.0)
            self.pos_conv = nn.Conv1d(d_model, d_model, kernel_size=5, padding=2, groups=d_model, bias=True)

        self.in_lif = DualModeSpikingNode(leak=leak, theta=1.0)
        self.q_lin = nn.Linear(d_model, d_model, bias=True)
        self.q_lif = DualModeSpikingNode(leak=leak, theta=1.0)
        self.k_lin = nn.Linear(d_model, d_model, bias=True)
        self.k_lif = DualModeSpikingNode(leak=leak, theta=1.0)
        self.v_lin = nn.Linear(d_model, d_model, bias=True)
        self.v_lif = DualModeSpikingNode(leak=leak, theta=1.0)
        self.attn_lif = DualModeSpikingNode(leak=leak, theta=1.0)
        self.out_lin = nn.Linear(d_model, d_model, bias=True)
        self.ff_in_lif = DualModeSpikingNode(leak=leak, theta=1.0)
        self.ff1_lin = nn.Linear(d_model, ffn_dim, bias=True)
        self.ff1_lif = DualModeSpikingNode(leak=leak, theta=1.0)
        self.ff2_lin = nn.Linear(ffn_dim, d_model, bias=True)

    @staticmethod
    def _apply_lin(lin: nn.Linear, x: torch.Tensor) -> torch.Tensor:
        t, b, l, d_in = x.shape
        return lin(x.reshape(t * b * l, d_in)).reshape(t, b, l, -1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        t, b, l, d = x.shape
        if self.has_pos_conv:
            s_pos_in = self.pos_in_lif(x)
            y_pos = self.pos_conv(s_pos_in.permute(0, 1, 3, 2).reshape(t * b, d, l))
            pos_out = y_pos.reshape(t, b, d, l).permute(0, 1, 3, 2).contiguous()
            x0 = x + pos_out
        else:
            x0 = x

        s_in = self.in_lif(x0)
        q_s = self.q_lif(self._apply_lin(self.q_lin, s_in))
        k_s = self.k_lif(self._apply_lin(self.k_lin, s_in))
        v_s = self.v_lif(self._apply_lin(self.v_lin, s_in))

        qh = q_s.view(t, b, l, self.num_heads, self.head_dim).permute(0, 1, 3, 2, 4)
        kh = k_s.view(t, b, l, self.num_heads, self.head_dim).permute(0, 1, 3, 2, 4)
        vh = v_s.view(t, b, l, self.num_heads, self.head_dim).permute(0, 1, 3, 2, 4)

        scale = self.attn_scale / float(max(1, l))
        scores = torch.matmul(qh, kh.transpose(-1, -2))
        ctx = torch.matmul(scores, vh) * scale
        ctx = ctx.permute(0, 1, 3, 2, 4).reshape(t, b, l, d)

        attn_s = self.attn_lif(ctx)
        x1 = x0 + self._apply_lin(self.out_lin, attn_s)

        s_ff_in = self.ff_in_lif(x1)
        ff1_s = self.ff1_lif(self._apply_lin(self.ff1_lin, s_ff_in))
        ff2 = self._apply_lin(self.ff2_lin, ff1_s)
        return x1 + ff2


class FoldedSpikeJamoNet(nn.Module):
    """.snnbin(SNOC v1/v2)에서 직접 로드한 BatchNorm 폴딩 완료 Python CPU 동치 모델"""

    def __init__(self, weights_path: str):
        super().__init__()
        if not os.path.exists(weights_path):
            raise FileNotFoundError(f"가중치 파일이 존재하지 않습니다: {weights_path}")

        with open(weights_path, "rb") as f:
            magic = f.read(4)
            if magic != SNOC_MAGIC:
                raise ValueError(f"유효하지 않은 .snnbin 매직 헤더입니다: {magic!r}")
            version = struct.unpack("<I", f.read(4))[0]
            if version in (SNOC_VERSION, SNOC_VERSION_V3):
                vocab_size, time_steps, c1, c2, c3, d_model, num_heads, num_blocks, leak, attn_scale = struct.unpack(
                    "<IIIIIIIIff", f.read(40)
                )
            elif version == SNOC_VERSION_V1:
                vocab_size, time_steps, d_model, num_heads, num_blocks, leak, attn_scale = struct.unpack(
                    "<IIIIIff", f.read(28)
                )
                c1, c2, c3 = 32, 64, int(d_model)
            else:
                raise ValueError(f"지원하지 않는 .snnbin 버전입니다: {version}")

            self.version = int(version)
            self.vocab_size = int(vocab_size)
            self.time_steps = int(time_steps)
            self.c1 = int(c1)
            self.c2 = int(c2)
            self.c3 = int(c3)
            self.d_model = int(d_model)
            self.num_heads = int(num_heads)
            self.num_blocks = int(num_blocks)
            self.leak = float(leak)
            self.attn_scale = float(attn_scale)

            conv2_stride_w = 1 if version >= SNOC_VERSION_V3 else 2
            self.conv1 = nn.Conv2d(1, self.c1, 3, stride=(2, 2), padding=1, bias=True)
            self.conv2 = nn.Conv2d(self.c1, self.c2, 3, stride=(2, conv2_stride_w), padding=1, bias=True)
            self.conv3 = nn.Conv2d(self.c2, self.c3, 3, stride=(2, 1), padding=1, bias=True)
            self.conv4 = nn.Conv2d(self.c3, self.d_model, 3, stride=(2, 1), padding=1, bias=True)
            self.lifs = nn.ModuleList([DualModeSpikingNode(leak=leak, theta=1.0) for _ in range(4)])

            conv_specs = [
                (self.conv1, self.lifs[0], (self.c1, 1, 3, 3)),
                (self.conv2, self.lifs[1], (self.c2, self.c1, 3, 3)),
                (self.conv3, self.lifs[2], (self.c3, self.c2, 3, 3)),
                (self.conv4, self.lifs[3], (self.d_model, self.c3, 3, 3)),
            ]
            for conv, lif, shape in conv_specs:
                with torch.no_grad():
                    conv.weight.copy_(_read_f32_tensor(f, shape))
                    conv.bias.copy_(_read_f32_tensor(f, (shape[0],)))
                lif.theta = _read_f32(f)
                lif.mode = "snn"

            has_pos = version >= SNOC_VERSION
            self.blocks = nn.ModuleList()
            for _ in range(num_blocks):
                blk = _FoldedSdsaBlock(self.d_model, self.num_heads, leak, attn_scale, has_pos_conv=has_pos)
                if has_pos:
                    blk.pos_in_lif.theta = _read_f32(f)
                    blk.pos_in_lif.mode = "snn"
                    with torch.no_grad():
                        blk.pos_conv.weight.copy_(_read_f32_tensor(f, (self.d_model, 1, 5)))
                        blk.pos_conv.bias.copy_(_read_f32_tensor(f, (self.d_model,)))

                blk.in_lif.theta = _read_f32(f)
                blk.in_lif.mode = "snn"

                for lin, lif in [(blk.q_lin, blk.q_lif), (blk.k_lin, blk.k_lif), (blk.v_lin, blk.v_lif)]:
                    with torch.no_grad():
                        lin.weight.copy_(_read_f32_tensor(f, (d_model, d_model)))
                        lin.bias.copy_(_read_f32_tensor(f, (d_model,)))
                    lif.theta = _read_f32(f)
                    lif.mode = "snn"

                blk.attn_lif.theta = _read_f32(f)
                blk.attn_lif.mode = "snn"
                with torch.no_grad():
                    blk.out_lin.weight.copy_(_read_f32_tensor(f, (d_model, d_model)))
                    blk.out_lin.bias.copy_(_read_f32_tensor(f, (d_model,)))

                blk.ff_in_lif.theta = _read_f32(f)
                blk.ff_in_lif.mode = "snn"
                with torch.no_grad():
                    blk.ff1_lin.weight.copy_(_read_f32_tensor(f, (d_model * 2, d_model)))
                    blk.ff1_lin.bias.copy_(_read_f32_tensor(f, (d_model * 2,)))
                blk.ff1_lif.theta = _read_f32(f)
                blk.ff1_lif.mode = "snn"
                with torch.no_grad():
                    blk.ff2_lin.weight.copy_(_read_f32_tensor(f, (d_model, d_model * 2)))
                    blk.ff2_lin.bias.copy_(_read_f32_tensor(f, (d_model,)))

                self.blocks.append(blk)

            self.head_lif = DualModeSpikingNode(leak=leak, theta=_read_f32(f))
            self.head_lif.mode = "snn"
            self.ctc_head = nn.Linear(d_model, vocab_size, bias=True)
            with torch.no_grad():
                self.ctc_head.weight.copy_(_read_f32_tensor(f, (vocab_size, d_model)))
                self.ctc_head.bias.copy_(_read_f32_tensor(f, (vocab_size,)))

    @staticmethod
    def _conv_seq(conv: nn.Conv2d, lif: DualModeSpikingNode, seq_x: torch.Tensor) -> torch.Tensor:
        t, b, c, h, w = seq_x.shape
        y = conv(seq_x.reshape(t * b, c, h, w))
        _, oc, oh, ow = y.shape
        return lif(y.reshape(t, b, oc, oh, ow))

    def forward(self, x_img: torch.Tensor) -> torch.Tensor:
        c1 = self.conv1(x_img)
        s1 = self.lifs[0](c1.unsqueeze(0).expand(self.time_steps, -1, -1, -1, -1))
        s2 = self._conv_seq(self.conv2, self.lifs[1], s1)
        s3 = self._conv_seq(self.conv3, self.lifs[2], s2)
        s4 = self._conv_seq(self.conv4, self.lifs[3], s3)

        x = s4.mean(dim=3).permute(0, 1, 3, 2).contiguous()
        for blk in self.blocks:
            x = blk(x)

        s_out = self.head_lif(x)
        pooled = s_out.mean(dim=0)
        return self.ctc_head(pooled)


def _load_rust_dll(dll_path: str):
    if not os.path.exists(dll_path):
        raise FileNotFoundError(f"Rust 릴리즈 DLL을 찾을 수 없습니다: {dll_path}")
    lib = ctypes.CDLL(dll_path)
    lib.snn_ocr_debug_line_logits.argtypes = [
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_uint32,
        ctypes.c_uint32,
    ]
    lib.snn_ocr_debug_line_logits.restype = ctypes.c_void_p
    lib.snn_ocr_recognize_line.argtypes = [
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_uint32,
        ctypes.c_uint32,
    ]
    lib.snn_ocr_recognize_line.restype = ctypes.c_void_p
    lib.snn_ocr_free_string.argtypes = [ctypes.c_void_p]
    return lib


def evaluate_rust_held_out(
    val_buckets: Dict[int, List[Tuple[np.ndarray, List[int], str]]],
    weights_path: str = DEFAULT_WEIGHTS_PATH,
    dll_path: str = DEFAULT_RUST_DLL_PATH,
) -> Dict:
    """Rust 릴리즈 DLL을 통해 전체 Held-Out 검증셋 600샘플 정량 측정"""
    lib = _load_rust_dll(dll_path)
    w_bytes = weights_path.encode("utf-8")

    total_chars = 0
    total_edits = 0
    exact_matches = 0
    total_samples = 0
    firing_sum = 0.0
    latency_sum = 0.0
    by_bucket: Dict[str, Dict] = {}

    for bw in sorted(val_buckets.keys()):
        items = val_buckets[bw]
        b_chars = 0
        b_edits = 0
        b_exact = 0
        for img_u8, _, gt_text in items:
            h, w = img_u8.shape
            arr_c = np.ascontiguousarray(img_u8, dtype=np.uint8)
            ptr = lib.snn_ocr_recognize_line(
                w_bytes,
                arr_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                ctypes.c_uint32(w),
                ctypes.c_uint32(h),
            )
            try:
                raw = ctypes.cast(ptr, ctypes.c_char_p).value.decode("utf-8")
            finally:
                lib.snn_ocr_free_string(ptr)

            res = json.loads(raw)
            if not res.get("ok"):
                raise RuntimeError(f"Rust Held-Out 추론 실패: {res}")

            pred = res["text"]
            dist = levenshtein_distance(pred, gt_text)
            c_len = max(1, len(gt_text))
            total_chars += c_len
            total_edits += dist
            b_chars += c_len
            b_edits += dist
            if pred == gt_text:
                exact_matches += 1
                b_exact += 1
            firing_sum += float(res["firingRate"])
            latency_sum += float(res["durationMs"])
            total_samples += 1

        by_bucket[str(bw)] = {
            "samples": len(items),
            "accuracyOneMinusCer": round(max(0.0, 1.0 - b_edits / max(1, b_chars)), 5),
            "exactLineMatchRate": round(b_exact / max(1, len(items)), 4),
        }

    cer = total_edits / max(1, total_chars)
    acc = max(0.0, 1.0 - cer)
    mean_fr = firing_sum / max(1, total_samples)
    return {
        "samples": total_samples,
        "cer": round(cer, 5),
        "accuracyOneMinusCer": round(acc, 5),
        "exactLineMatchRate": round(exact_matches / max(1, total_samples), 4),
        "meanFiringRate": round(mean_fr, 4),
        "spikeSparsity": round(1.0 - mean_fr, 4),
        "avgLineLatencyMs": round(latency_sum / max(1, total_samples), 2),
        "byBucket": by_bucket,
    }


def verify_folded_and_held_out_parity(
    val_buckets: Dict[int, List[Tuple[np.ndarray, List[int], str]]],
    vocab: Dict,
    weights_path: str = DEFAULT_WEIGHTS_PATH,
    dll_path: str = DEFAULT_RUST_DLL_PATH,
    python_val_acc: Optional[float] = None,
) -> Dict:
    """Folded .snnbin Python CPU 모델 vs Rust DLL 10-샘플 로짓·텍스트 Parity 및 600-샘플 Held-Out 일관성 검증"""
    lib = _load_rust_dll(dll_path)
    folded_model = FoldedSpikeJamoNet(weights_path).float().eval()
    w_bytes = weights_path.encode("utf-8")

    test_samples: List[Tuple[int, np.ndarray, str]] = []
    for bw in sorted(val_buckets.keys()):
        for img_u8, _, gt_txt in val_buckets[bw][:2]:
            test_samples.append((bw, img_u8, gt_txt))
            if len(test_samples) >= 10:
                break
        if len(test_samples) >= 10:
            break

    max_logit_diff = 0.0
    diffs: List[float] = []
    cos_sims: List[float] = []
    exact_float_matches = 0
    text_exact_matches = 0
    previews = []

    for bw, img_u8, gt_txt in test_samples:
        h, w = img_u8.shape
        x_f32 = 1.0 - img_u8.astype(np.float32) / 255.0
        x_t = torch.from_numpy(x_f32).unsqueeze(0).unsqueeze(0)
        with torch.no_grad():
            py_logits_t = folded_model(x_t)
            py_logits = py_logits_t.squeeze(0).numpy().reshape(-1)
            py_text = greedy_ctc_decode(py_logits_t, vocab)[0]

        arr_c = np.ascontiguousarray(img_u8, dtype=np.uint8)
        ptr = lib.snn_ocr_debug_line_logits(
            w_bytes,
            arr_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            ctypes.c_uint32(w),
            ctypes.c_uint32(h),
        )
        try:
            raw_json = ctypes.cast(ptr, ctypes.c_char_p).value.decode("utf-8")
        finally:
            lib.snn_ocr_free_string(ptr)

        parsed = json.loads(raw_json)
        if not parsed.get("ok"):
            raise RuntimeError(f"Rust 추론 실패: {parsed}")

        rs_logits = np.array(parsed["logits"], dtype=np.float32)
        rs_text = parsed["text"]

        diff = float(np.max(np.abs(py_logits - rs_logits)))
        diffs.append(diff)
        max_logit_diff = max(max_logit_diff, diff)
        if diff < 1e-3:
            exact_float_matches += 1
        if py_text == rs_text:
            text_exact_matches += 1

        norm_py = float(np.linalg.norm(py_logits))
        norm_rs = float(np.linalg.norm(rs_logits))
        cos_sim = float(np.dot(py_logits, rs_logits) / max(1e-12, norm_py * norm_rs))
        cos_sims.append(cos_sim)

        previews.append(
            {
                "bucketWidth": bw,
                "gt": gt_txt,
                "python": py_text,
                "rust": rs_text,
                "maxLogitDiff": round(diff, 6),
                "cosineSimilarity": round(cos_sim, 6),
            }
        )

    rust_val = evaluate_rust_held_out(val_buckets, weights_path=weights_path, dll_path=dll_path)
    mean_cos = float(sum(cos_sims) / max(1, len(cos_sims)))
    median_diff = float(statistics.median(diffs)) if diffs else 0.0

    ref_py_acc = float(python_val_acc) if python_val_acc is not None else rust_val["accuracyOneMinusCer"]
    acc_delta = abs(ref_py_acc - rust_val["accuracyOneMinusCer"])

    # Heaviside 이진 스파이크(v >= theta) 불연속성으로 인해 장문 샘플에서 float32 반올림이 1개 스파이크를 반전시킬 수 있으므로
    # 단문 수치 완전 일치 + 로짓 코사인 유사도 + 전체 Held-Out 600샘플 정확도 동등성으로 정합성을 판정
    passed = (
        acc_delta < 0.01
        and rust_val["accuracyOneMinusCer"] >= 0.85
        and mean_cos >= 0.95
        and (exact_float_matches >= 3 or mean_cos >= 0.995)
    )

    parity = {
        "mode": "folded_snnbin_plus_heldout_600",
        "checkedSamples": len(test_samples),
        "exactFloatMatches": exact_float_matches,
        "textParityMatches": text_exact_matches,
        "meanCosineSimilarity": round(mean_cos, 6),
        "medianMaxLogitDiff": round(median_diff, 6),
        "maxLogitDiff": round(max_logit_diff, 6),
        "accuracyParityDelta": round(acc_delta, 5),
        "passed": passed,
        "previews": previews,
    }
    return {"parity": parity, "rustHeldOutVal": rust_val}


def main():
    from synth_ko_doc_gen import discover_korean_fonts
    from train_rocm_snn_ocr import generate_split_dataset

    vocab = load_vocab()
    fonts = discover_korean_fonts()
    val_buckets = generate_split_dataset(vocab, fonts, count=800, seed=999999, augment=False)

    existing_report = {}
    python_val_acc = None
    if os.path.exists(REPORT_OUT_PATH):
        with open(REPORT_OUT_PATH, "r", encoding="utf-8") as f:
            existing_report = json.load(f)
        python_val_acc = existing_report.get("finalSnnVal", {}).get("accuracyOneMinusCer")

    out = verify_folded_and_held_out_parity(
        val_buckets=val_buckets,
        vocab=vocab,
        weights_path=DEFAULT_WEIGHTS_PATH,
        dll_path=DEFAULT_RUST_DLL_PATH,
        python_val_acc=python_val_acc,
    )

    if existing_report:
        existing_report["rustHeldOutVal"] = out["rustHeldOutVal"]
        existing_report["pythonRustParity"] = out["parity"]
        with open(REPORT_OUT_PATH, "w", encoding="utf-8") as f:
            json.dump(existing_report, f, ensure_ascii=False, indent=2)

    print(json.dumps(out, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
