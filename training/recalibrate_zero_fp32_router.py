#!/usr/bin/env python3
"""
SNI8 v4 양자화 인지 비트 일치(Bit-Exact Quantization-Aware) 264D 라우터 재보정 및 고속 패리티 검증기
- 학습 분할(`split == 'train'`) 이미지들에 대해 실제 Rust `ZeroFp32SnnModel::extract_router_features_q20` C ABI를
  16스레드 병렬(GIL 해제)로 호출하여, 정수 양자화된 Conv1..3 스템의 정확한 Q20 발화율 분포 위에서
  Z-score 정규화 다항 로지스틱 회귀를 피팅합니다 (벤치마크 데이터 유출 0%).
- 피팅된 라우터 가중치(`w_q16: i32`, `bias_q36: i64`)를 `synapse_ko_snn_v4_moe_int8.snnbin`의
  라우터 슬롯에 무손실 패치하고, 16스레드 병렬로 Held-Out 1,890개 검증 라인의 `1-CER`을 즉시 재검증합니다!
"""

from __future__ import annotations

import concurrent.futures
import ctypes
import json
import os
import struct
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F

from model_spike_jamo import levenshtein_distance

DOMAINS = ("print", "table", "handwriting", "exam")
DOM_TO_IDX = {d: i for i, d in enumerate(DOMAINS)}


class FastRustZeroFp32:
    def __init__(self, dll_path: Path):
        # ctypes.CDLL은 호출 시 자동으로 Python GIL을 해제하므로 ThreadPoolExecutor에서 진정한 멀티코어 병렬화 달성
        self.lib = ctypes.CDLL(str(dll_path))

        self.lib.snn_ocr_extract_router_features_q20.argtypes = [
            ctypes.c_char_p,
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_uint32,
        ]
        self.lib.snn_ocr_extract_router_features_q20.restype = ctypes.c_int32

        self.lib.snn_ocr_recognize_line_zero_fp32.argtypes = [
            ctypes.c_char_p,
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
        ]
        self.lib.snn_ocr_recognize_line_zero_fp32.restype = ctypes.c_void_p

        self.lib.snn_ocr_recognize_line.argtypes = [
            ctypes.c_char_p,
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_uint32,
            ctypes.c_uint32,
        ]
        self.lib.snn_ocr_recognize_line.restype = ctypes.c_void_p

        self.lib.snn_ocr_free_string.argtypes = [ctypes.c_void_p]
        self.lib.snn_ocr_free_string.restype = None

    def extract_q20(self, weights_c: bytes, gray: np.ndarray, feat_dim: int = 264) -> np.ndarray:
        h, w = gray.shape
        out = np.zeros(feat_dim, dtype=np.int64)
        n = self.lib.snn_ocr_extract_router_features_q20(
            weights_c,
            gray.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            w,
            h,
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            feat_dim,
        )
        if n <= 0:
            raise RuntimeError(f"라우터 특징 추출 실패: code={n}")
        return out[:n]

    def recognize_zero_fp32(self, weights_c: bytes, gray: np.ndarray) -> Dict:
        h, w = gray.shape
        ptr_v = self.lib.snn_ocr_recognize_line_zero_fp32(
            weights_c,
            gray.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            w,
            h,
            0,
        )
        try:
            return json.loads(ctypes.string_at(ptr_v).decode("utf-8"))
        finally:
            self.lib.snn_ocr_free_string(ptr_v)


def fit_q20_router(
    x_q20: np.ndarray,
    y_np: np.ndarray,
    handwriting_margin_bias: float = -0.35,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Q20 특징 -> [0, 1] 실수 변환 후 강한 이상치 방어(sigma >= 5e-4) Z-score 로지스틱 회귀 피팅."""
    x_f64 = torch.from_numpy(x_q20.astype(np.float64) / float(1 << 20))
    y = torch.from_numpy(y_np.astype(np.int64))
    _, feat_dim = x_f64.shape

    mu = x_f64.mean(dim=0)
    # 죽은 채널 가중치 폭주 방지를 위해 sigma 하한을 5e-4로 안전 클램프
    sigma = x_f64.std(dim=0, unbiased=False).clamp_min(5e-4)
    x_norm = (x_f64 - mu) / sigma

    counts = torch.bincount(y, minlength=len(DOMAINS)).double().clamp_min(1.0)
    class_weights = counts.sum() / (len(DOMAINS) * counts)

    linear = nn.Linear(feat_dim, len(DOMAINS), dtype=torch.double)
    nn.init.zeros_(linear.weight)
    nn.init.zeros_(linear.bias)

    opt = torch.optim.LBFGS(linear.parameters(), lr=0.8, max_iter=350, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        logits = linear(x_norm)
        loss = F.cross_entropy(logits, y, weight=class_weights) + 1.5e-3 * linear.weight.square().sum()
        loss.backward()
        return loss

    opt.step(closure)

    with torch.no_grad():
        w_folded = (linear.weight / sigma.unsqueeze(0)).numpy()
        b_folded = (linear.bias - (torch.from_numpy(w_folded) * mu.unsqueeze(0)).sum(dim=1)).numpy()
        b_folded[2] += handwriting_margin_bias

    w_q16 = np.clip(np.rint(w_folded * 65536.0), -(1 << 30), (1 << 30) - 1).astype("<i4")
    b_q36 = np.rint(b_folded * 65536.0 * float(1 << 20)).astype("<i8")

    # 정수 Q36 라우팅 정확도 확인
    scores = x_q20.astype(np.float64) @ w_q16.T.astype(np.float64) + b_q36.astype(np.float64)
    preds = np.argmax(scores, axis=1)
    train_acc = float(np.mean(preds == y_np))
    return w_q16, b_q36, train_acc


def patch_sni8_v4_router(sni8_path: Path, out_path: Path, w_q16: np.ndarray, b_q36: np.ndarray) -> None:
    raw = bytearray(sni8_path.read_bytes())
    if raw[:4] != b"SNI8":
        raise ValueError("SNI8 파일이 아닙니다.")
    (
        version,
        _vocab,
        _steps,
        c1,
        c2,
        c3,
        _d,
        _heads,
        _blocks,
        _leak,
        _attn,
    ) = struct.unpack_from("<11I", raw, 4)
    if version != 4:
        raise ValueError("SNI8 v4 파일이 아닙니다.")

    conv_b = lambda oc, ic: 9 * oc * ic + 8 * oc
    stem_bytes = conv_b(c1, 1) + conv_b(c2, c1) + conv_b(c3, c2)
    router_pos = 48 + stem_bytes
    old_feat_dim = struct.unpack_from("<I", raw, router_pos)[0]
    old_router_end = router_pos + 4 + len(DOMAINS) * (4 * old_feat_dim + 8)

    new_feat_dim = int(w_q16.shape[1])
    new_router = bytearray()
    new_router.extend(struct.pack("<I", new_feat_dim))
    for exp_id in range(len(DOMAINS)):
        new_router.extend(w_q16[exp_id].astype("<i4").tobytes())
        new_router.extend(struct.pack("<q", int(b_q36[exp_id])))

    rebuilt = bytes(raw[:router_pos]) + bytes(new_router) + bytes(raw[old_router_end:])
    out_path.write_bytes(rebuilt)


def main() -> None:
    optic_dir = Path(__file__).resolve().parent.parent
    dll_path = optic_dir / "native-ocr" / "target" / "release" / "synapse_snn_ocr.dll"
    manifest_path = optic_dir / "runs" / "moe_dataset" / "domains.jsonl"
    sni8_v4_path = optic_dir / "native-ocr" / "weights" / "synapse_ko_snn_v4_moe_int8.snnbin"
    recal_tmp_path = optic_dir / "native-ocr" / "weights" / "synapse_ko_snn_v4_moe_int8_recal.snnbin"

    bridge = FastRustZeroFp32(dll_path)
    root = manifest_path.parent

    train_recs = []
    val_recs = []
    with manifest_path.open("r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["split"] == "train":
                train_recs.append(r)
            elif r["split"] == "val":
                val_recs.append(r)

    sampled_train = train_recs
    target_feat_dim = 1024

    weights_c = str(sni8_v4_path).encode("utf-8")
    # 1회 워밍업(모델 캐시 적재)
    g0 = np.ascontiguousarray(np.asarray(Image.open(root / sampled_train[0]["image"]).convert("L"), dtype=np.uint8))
    bridge.extract_q20(weights_c, g0, target_feat_dim)

    t0 = time.perf_counter()
    workers = min(12, os.cpu_count() or 4)

    def _feat_job(rec: Dict) -> Tuple[int, np.ndarray]:
        gray = np.ascontiguousarray(np.asarray(Image.open(root / rec["image"]).convert("L"), dtype=np.uint8))
        return DOM_TO_IDX[rec["domain"]], bridge.extract_q20(weights_c, gray, target_feat_dim)

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        train_out = list(ex.map(_feat_job, sampled_train))
        val_feat_out = list(ex.map(_feat_job, val_recs))

    x_train = np.stack([x for _, x in train_out], axis=0)
    y_train = np.array([y for y, _ in train_out], dtype=np.int64)
    x_val = np.stack([x for _, x in val_feat_out], axis=0)
    y_val = np.array([y for y, _ in val_feat_out], dtype=np.int64)

    w_q16, b_q36, train_acc = fit_q20_router(x_train, y_train, handwriting_margin_bias=-0.18)
    val_scores = x_val.astype(np.float64) @ w_q16.T.astype(np.float64) + b_q36.astype(np.float64)
    val_preds = np.argmax(val_scores, axis=1)
    val_router_acc = float(np.mean(val_preds == y_val))
    feat_sec = time.perf_counter() - t0

    # 새 파일 경로로 저장해 Rust MODEL_CACHE가 갱신된 가중치를 새로 로드하도록 보장 후 원자적 교체
    patch_sni8_v4_router(sni8_v4_path, recal_tmp_path, w_q16, b_q36)
    recal_c = str(recal_tmp_path).encode("utf-8")
    bridge.recognize_zero_fp32(recal_c, g0)

    t1 = time.perf_counter()

    def _eval_val_job(rec: Dict) -> Tuple[str, int, int, int]:
        gray = np.ascontiguousarray(np.asarray(Image.open(root / rec["image"]).convert("L"), dtype=np.uint8))
        out = bridge.recognize_zero_fp32(recal_c, gray)
        pred = out["text"].strip()
        gt = rec["text"].strip()
        return rec["domain"], max(1, len(gt)), levenshtein_distance(pred, gt), int(out["expertId"])

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        eval_rows = list(ex.map(_eval_val_job, val_recs))
    eval_wall_s = time.perf_counter() - t1

    per_dom = {d: {"chars": 0, "edits": 0} for d in DOMAINS}
    exp_hist = [0, 0, 0, 0]
    for dom, c, e, exp_id in eval_rows:
        per_dom[dom]["chars"] += c
        per_dom[dom]["edits"] += e
        if 0 <= exp_id < 4:
            exp_hist[exp_id] += 1

    tot_c = sum(v["chars"] for v in per_dom.values())
    tot_e = sum(v["edits"] for v in per_dom.values())
    new_1_minus_cer = round(max(0.0, 1.0 - tot_e / max(1, tot_c)), 5)

    os.replace(recal_tmp_path, sni8_v4_path)

    summary = {
        "sampled_train_lines": len(sampled_train),
        "val_lines": len(val_recs),
        "router_train_acc": round(train_acc, 5),
        "router_val_acc": round(val_router_acc, 5),
        "feature_and_fit_sec": round(feat_sec, 2),
        "val_1890_parallel_wall_sec": round(eval_wall_s, 3),
        "val_parallel_ms_per_line": round((eval_wall_s * 1000.0) / max(1, len(val_recs)), 3),
        "recalibrated_v4_sni8_1_minus_cer": new_1_minus_cer,
        "by_domain": {
            d: round(max(0.0, 1.0 - v["edits"] / max(1, v["chars"])), 5)
            for d, v in per_dom.items()
        },
        "expert_histogram": exp_hist,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
