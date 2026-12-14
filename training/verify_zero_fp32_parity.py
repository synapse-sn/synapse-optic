#!/usr/bin/env python3
"""
FP32 (`SNOC v3`/`v4`) vs 100% Zero-FP32 (`SNI8 v3`/`v4`) Rust 네이티브 C ABI 정밀 교차 검증기
- Held-Out 검증 세트(`runs/moe_dataset/domains.jsonl`의 `split == "val"`, 1,890개 라인) 전체에 대해:
  1) 모델 인스펙션 (`fp32WeightBytes == 0`, `zeroFp32 == true`, 메모리 압축 배율) 검증
  2) 로짓 코사인 유사도(Cosine Similarity) 측정 (`snn_ocr_debug_line_logits`)
  3) 순수 정수 전용 엔드포인트(`snn_ocr_recognize_line_zero_fp32`)와 일반 엔드포인트(`snn_ocr_recognize_line`)의 텍스트 100% 일치 확인
  4) 4개 도메인(`print`, `table`, `handwriting`, `exam`)별 `1 - CER` 및 추론 지연시간 비교 리포트 저장
"""

from __future__ import annotations

import ctypes
import json
import os
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image

from model_spike_jamo import levenshtein_distance

DOMAINS = ("print", "table", "handwriting", "exam")


class RustSnnBridge:
    def __init__(self, dll_path: Path):
        self.lib = ctypes.CDLL(str(dll_path))

        self.lib.snn_ocr_inspect_model_v2.argtypes = [ctypes.c_char_p]
        self.lib.snn_ocr_inspect_model_v2.restype = ctypes.c_void_p

        self.lib.snn_ocr_recognize_line.argtypes = [
            ctypes.c_char_p,
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_uint32,
            ctypes.c_uint32,
        ]
        self.lib.snn_ocr_recognize_line.restype = ctypes.c_void_p

        self.lib.snn_ocr_recognize_line_zero_fp32.argtypes = [
            ctypes.c_char_p,
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
        ]
        self.lib.snn_ocr_recognize_line_zero_fp32.restype = ctypes.c_void_p

        self.lib.snn_ocr_debug_line_logits.argtypes = [
            ctypes.c_char_p,
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_uint32,
            ctypes.c_uint32,
        ]
        self.lib.snn_ocr_debug_line_logits.restype = ctypes.c_void_p

        self.lib.snn_ocr_free_string.argtypes = [ctypes.c_void_p]
        self.lib.snn_ocr_free_string.restype = None

    def _consume(self, ptr_val: int) -> Dict:
        if not ptr_val:
            raise RuntimeError("Rust FFI null 반환")
        try:
            raw = ctypes.string_at(ptr_val).decode("utf-8")
            return json.loads(raw)
        finally:
            self.lib.snn_ocr_free_string(ptr_val)

    def inspect(self, weights: Path) -> Dict:
        return self._consume(self.lib.snn_ocr_inspect_model_v2(str(weights).encode("utf-8")))

    def recognize_line(self, weights: Path, gray: np.ndarray) -> Dict:
        h, w = gray.shape
        c_buf = gray.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
        return self._consume(self.lib.snn_ocr_recognize_line(str(weights).encode("utf-8"), c_buf, w, h))

    def recognize_line_zero_fp32(self, weights: Path, gray: np.ndarray, early_exit: bool = False) -> Dict:
        h, w = gray.shape
        c_buf = gray.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
        return self._consume(
            self.lib.snn_ocr_recognize_line_zero_fp32(
                str(weights).encode("utf-8"),
                c_buf,
                w,
                h,
                1 if early_exit else 0,
            )
        )

    def debug_logits(self, weights: Path, gray: np.ndarray) -> Dict:
        h, w = gray.shape
        c_buf = gray.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
        return self._consume(self.lib.snn_ocr_debug_line_logits(str(weights).encode("utf-8"), c_buf, w, h))


def load_val_dataset(manifest_path: Path) -> List[Tuple[str, str, np.ndarray]]:
    root = manifest_path.parent
    items = []
    with manifest_path.open("r", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            if rec.get("split") != "val":
                continue
            p = root / rec["image"]
            gray = np.ascontiguousarray(np.asarray(Image.open(p).convert("L"), dtype=np.uint8))
            items.append((rec["domain"], rec["text"], gray))
    return items


def eval_model(
    bridge: RustSnnBridge,
    weights: Path,
    val_items: List[Tuple[str, str, np.ndarray]],
    use_zero_fp32_abi: bool,
) -> Dict:
    info = bridge.inspect(weights)
    # 1회 워밍업(캐시 적재)
    if use_zero_fp32_abi:
        bridge.recognize_line_zero_fp32(weights, val_items[0][2], False)
    else:
        bridge.recognize_line(weights, val_items[0][2])

    per_dom = {d: {"chars": 0, "edits": 0, "lines": 0} for d in DOMAINS}
    expert_hist = [0, 0, 0, 0]
    t0 = time.perf_counter()
    preds = []

    for dom, gt, gray in val_items:
        if use_zero_fp32_abi:
            res = bridge.recognize_line_zero_fp32(weights, gray, False)
            exp_id = int(res.get("expertId", 0))
            if 0 <= exp_id < 4:
                expert_hist[exp_id] += 1
        else:
            res = bridge.recognize_line(weights, gray)
        pred = res["text"].strip()
        gt_s = gt.strip()
        preds.append(pred)
        c = max(1, len(gt_s))
        e = levenshtein_distance(pred, gt_s)
        per_dom[dom]["chars"] += c
        per_dom[dom]["edits"] += e
        per_dom[dom]["lines"] += 1

    elapsed_s = time.perf_counter() - t0
    tot_c = sum(v["chars"] for v in per_dom.values())
    tot_e = sum(v["edits"] for v in per_dom.values())

    return {
        "inspect": info,
        "overall_1_minus_cer": round(max(0.0, 1.0 - tot_e / max(1, tot_c)), 5),
        "by_domain": {
            d: round(max(0.0, 1.0 - v["edits"] / max(1, v["chars"])), 5)
            for d, v in per_dom.items()
        },
        "total_lines": len(val_items),
        "elapsed_sec": round(elapsed_s, 3),
        "ms_per_line": round((elapsed_s * 1000.0) / max(1, len(val_items)), 3),
        "expert_histogram": expert_hist if use_zero_fp32_abi else None,
        "_preds": preds,
    }


def main() -> None:
    optic_dir = Path(__file__).resolve().parent.parent
    dll_path = optic_dir / "native-ocr" / "target" / "release" / "synapse_snn_ocr.dll"
    manifest_path = optic_dir / "runs" / "moe_dataset" / "domains.jsonl"

    w_v3_fp32 = optic_dir / "native-ocr" / "weights" / "synapse_ko_snn_v3.snnbin"
    w_v3_sni8 = optic_dir / "native-ocr" / "weights" / "synapse_ko_snn_v3_int8.snnbin"
    w_v4_fp32 = optic_dir / "native-ocr" / "weights" / "synapse_ko_snn_v4_moe.snnbin"
    w_v4_sni8 = optic_dir / "native-ocr" / "weights" / "synapse_ko_snn_v4_moe_int8.snnbin"

    bridge = RustSnnBridge(dll_path)
    val_items = load_val_dataset(manifest_path)

    # 1) 32개 샘플 로짓 코사인 유사도 & 일반 ABI vs Zero-FP32 ABI 일치성 확인
    cosines_v3 = []
    cosines_v4 = []
    abi_exact_matches = 0
    step = max(1, len(val_items) // 32)
    probe_items = val_items[::step][:32]

    for _, _, gray in probe_items:
        d3_fp = np.array(bridge.debug_logits(w_v3_fp32, gray)["logits"], dtype=np.float64)
        d3_i8 = np.array(bridge.debug_logits(w_v3_sni8, gray)["logits"], dtype=np.float64)
        cos3 = float(np.dot(d3_fp, d3_i8) / (np.linalg.norm(d3_fp) * np.linalg.norm(d3_i8) + 1e-12))
        cosines_v3.append(cos3)

        d4_fp = np.array(bridge.debug_logits(w_v4_fp32, gray)["logits"], dtype=np.float64)
        d4_i8 = np.array(bridge.debug_logits(w_v4_sni8, gray)["logits"], dtype=np.float64)
        cos4 = float(np.dot(d4_fp, d4_i8) / (np.linalg.norm(d4_fp) * np.linalg.norm(d4_i8) + 1e-12))
        cosines_v4.append(cos4)

        r_std = bridge.recognize_line(w_v4_sni8, gray)["text"]
        r_zfp = bridge.recognize_line_zero_fp32(w_v4_sni8, gray, False)["text"]
        if r_std == r_zfp:
            abi_exact_matches += 1

    res_v3_fp32 = eval_model(bridge, w_v3_fp32, val_items, use_zero_fp32_abi=False)
    res_v3_sni8 = eval_model(bridge, w_v3_sni8, val_items, use_zero_fp32_abi=True)
    res_v4_fp32 = eval_model(bridge, w_v4_fp32, val_items, use_zero_fp32_abi=False)
    res_v4_sni8 = eval_model(bridge, w_v4_sni8, val_items, use_zero_fp32_abi=True)

    v3_exact = sum(a == b for a, b in zip(res_v3_fp32.pop("_preds"), res_v3_sni8.pop("_preds")))
    v4_exact = sum(a == b for a, b in zip(res_v4_fp32.pop("_preds"), res_v4_sni8.pop("_preds")))

    report = {
        "val_lines": len(val_items),
        "abi_zero_fp32_vs_standard_exact_match": f"{abi_exact_matches}/{len(probe_items)}",
        "mean_logit_cosine_v3": round(float(np.mean(cosines_v3)), 6),
        "mean_logit_cosine_v4_moe": round(float(np.mean(cosines_v4)), 6),
        "v3_exact_line_agreement_rate": round(v3_exact / max(1, len(val_items)), 5),
        "v4_exact_line_agreement_rate": round(v4_exact / max(1, len(val_items)), 5),
        "v3_fp32": res_v3_fp32,
        "v3_zero_fp32_sni8": res_v3_sni8,
        "v4_moe_fp32": res_v4_fp32,
        "v4_moe_zero_fp32_sni8": res_v4_sni8,
        "cer_delta_v3_pp": round((res_v3_sni8["overall_1_minus_cer"] - res_v3_fp32["overall_1_minus_cer"]) * 100.0, 3),
        "cer_delta_v4_moe_pp": round((res_v4_sni8["overall_1_minus_cer"] - res_v4_fp32["overall_1_minus_cer"]) * 100.0, 3),
        "speedup_v3_x": round(res_v3_fp32["elapsed_sec"] / max(1e-6, res_v3_sni8["elapsed_sec"]), 3),
        "speedup_v4_moe_x": round(res_v4_fp32["elapsed_sec"] / max(1e-6, res_v4_sni8["elapsed_sec"]), 3),
    }

    out_json = optic_dir / "runs" / "snoc-v4" / "zero_fp32_parity_report.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
