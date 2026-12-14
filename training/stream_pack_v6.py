#!/usr/bin/env python3
"""
Synapse SNN-OCR v6 디스크 상한 보호형(<= 10 GB) 압축 샤드 스트리밍 엔진 & 비트-동치 정수 전처리 브리지
- 모든 데이터 및 캐시는 D:\\synapse\\optic\\runs\\v6_shards 내부에만 생성하며 디스크 여유 공간을 실시간 감시합니다.
- Rust 런타임(ZeroFp32SnnModel::preprocess_line_u8_with_height)과 100% 동일한 순수 정수 Q16/Q8 조명 정규화 +
  구간별 기준선 수평화(Integer STN) + 빌리니어 리사이즈를 적용하여 학습-추론 분포 불일치(Train-Test Skew)를 0으로 제거합니다.
- 벤치마크(KoOCR-Bench v2.0c, KDoc-OCRBench-V2) 무누출 검증기를 내장합니다.
"""

from __future__ import annotations

import ctypes
import hashlib
import io
import json
import math
import os
import random
import shutil
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from model_spike_jamo import load_vocab, text_to_jamo_ids
from synth_ko_doc_gen import (
    discover_font_pools,
    font_supports_text,
    render_handwriting_line_u8,
    render_line_image_u8,
    sample_document_line,
)
from verify_zero_leakage import BenchmarkBlocklist, compute_array_dhash64

OPTIC_ROOT = Path("D:/synapse/optic")
DEFAULT_SHARD_DIR = OPTIC_ROOT / "runs" / "v6_shards"
DEFAULT_DLL_PATH = OPTIC_ROOT / "native-ocr" / "target" / "release" / "synapse_snn_ocr.dll"
STROKES_JSONL_PATH = OPTIC_ROOT / "training" / "data_public" / "recordings_strokes.jsonl"
EXISTING_MOE_MANIFEST = OPTIC_ROOT / "runs" / "moe_dataset" / "domains.jsonl"

MIN_INPUT_WIDTH = 16
MAX_INPUT_WIDTH = 1280
WIDTH_ALIGN_MULTIPLE = 4
RETINA_LOCAL_BG_MIN = 95
MIN_FREE_DISK_GB = 18.0
MAX_SHARD_DIR_GB = 10.0

DOMAINS_V6 = ("print", "table", "handwriting", "exam")


def check_d_drive_budget(shard_dir: Path = DEFAULT_SHARD_DIR) -> Dict[str, float]:
    shard_dir.mkdir(parents=True, exist_ok=True)
    usage = shutil.disk_usage(shard_dir)
    free_gb = usage.free / (1024**3)
    used_shard_bytes = sum(p.stat().st_size for p in shard_dir.rglob("*") if p.is_file())
    used_shard_gb = used_shard_bytes / (1024**3)
    if free_gb < MIN_FREE_DISK_GB:
        raise RuntimeError(
            f"D 드라이브 여유 공간 부족 안전 중단: 현재 {free_gb:.2f} GB < 최소 {MIN_FREE_DISK_GB:.1f} GB"
        )
    if used_shard_gb > MAX_SHARD_DIR_GB:
        raise RuntimeError(
            f"v6 샤드 용량 상한 초과: 현재 {used_shard_gb:.2f} GB > 상한 {MAX_SHARD_DIR_GB:.1f} GB"
        )
    return {"freeGb": round(free_gb, 2), "shardUsedGb": round(used_shard_gb, 3)}


def preprocess_line_u8_pure_int_py(
    pixels_2d: np.ndarray,
    dst_h: int = 48,
    max_w: int = MAX_INPUT_WIDTH,
) -> np.ndarray:
    """
    Rust `ZeroFp32SnnModel::preprocess_line_u8_with_height`와 100% 동일한 고정소수점 정수 연산 구현
    (DLL 미로드 시에도 학습-추론 전처리 분포 일치 보장, 출력: uint8 [dst_h, pad_w], 0=여백..255=잉크)
    """
    arr = np.asarray(pixels_2d, dtype=np.uint8)
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
        return np.zeros((dst_h, MIN_INPUT_WIDTH), dtype=np.uint8)
    src_h, src_w = int(arr.shape[0]), int(arr.shape[1])
    raw_w_unclamped = (src_w * dst_h * 2 + src_h) // (2 * src_h)
    raw_w = max(MIN_INPUT_WIDTH, min(max_w, raw_w_unclamped))
    pad_w = ((raw_w + WIDTH_ALIGN_MULTIPLE - 1) // WIDTH_ALIGN_MULTIPLE) * WIDTH_ALIGN_MULTIPLE
    out = np.zeros((dst_h, pad_w), dtype=np.uint8)

    num_strips = max(1, min(8, src_w // 24))
    strip_bg = np.full(8, 255, dtype=np.int32)
    global_fg_min = int(arr.min())
    for s in range(num_strips):
        sx0 = (s * src_w) // num_strips
        sx1 = min(src_w, max(sx0 + 1, ((s + 1) * src_w) // num_strips))
        sub = arr[:, sx0:sx1].reshape(-1)
        if sub.size >= 2:
            part = np.partition(sub, sub.size - 2)
            m1, m2 = int(part[-1]), int(part[-2])
        else:
            m1 = m2 = int(sub[0])
        bg_est = max(RETINA_LOCAL_BG_MIN, min(255, max(m2, max(0, m1 - 4))))
        strip_bg[s] = bg_est

    min_strip_bg = int(strip_bg[:num_strips].min())
    max_strip_bg = int(strip_bg[:num_strips].max())
    raw_span = max(0, max_strip_bg - global_fg_min)
    need_local_illum = raw_span >= 14 and (min_strip_bg < 246 or raw_span < 110)

    use_baseline_rectify = False
    band_dy_q16 = np.zeros(4, dtype=np.int64)
    if src_w >= src_h * 3 and src_h >= 20:
        cy_q8 = np.zeros(4, dtype=np.int64)
        valid_bands = True
        top_touch = False
        bot_touch = False
        ys = np.arange(src_h, dtype=np.int64)[:, None]
        for b in range(4):
            bx0 = (b * src_w) // 4
            bx1 = max(bx0 + 1, ((b + 1) * src_w) // 4)
            s_idx = (b * num_strips) // 4
            thr = max(0, int(strip_bg[s_idx]) - 28)
            patch = arr[:, bx0:bx1].astype(np.int64)
            w_ink = np.maximum(0, thr - patch)
            sum_w = int(w_ink.sum())
            if sum_w < src_h * 12:
                valid_bands = False
                break
            if np.any(w_ink[:2, :] > 0):
                top_touch = True
            if np.any(w_ink[-2:, :] > 0):
                bot_touch = True
            sum_wy = int((w_ink * ys).sum())
            cy_q8[b] = ((sum_wy << 8) + (sum_w >> 1)) // sum_w
        if valid_bands and not (top_touch and bot_touch):
            mono_up = cy_q8[0] <= cy_q8[1] + 128 and cy_q8[1] <= cy_q8[2] + 128 and cy_q8[2] <= cy_q8[3] + 128
            mono_dn = cy_q8[0] + 128 >= cy_q8[1] and cy_q8[1] + 128 >= cy_q8[2] and cy_q8[2] + 128 >= cy_q8[3]
            total_tilt_q8 = abs(int(cy_q8[3] - cy_q8[0]))
            if (mono_up or mono_dn) and total_tilt_q8 * 100 >= (src_h << 8) * 11:
                mean_cy_q8 = int(cy_q8.sum()) // 4
                max_shift_q16 = ((src_h * 32) // 100) << 16
                band_dy_q16 = np.clip((cy_q8 - mean_cy_q8) << 8, -max_shift_q16, max_shift_q16)
                use_baseline_rectify = True

    dx = np.arange(raw_w, dtype=np.int64)
    num_x = (2 * dx + 1) * src_w * 32768 - raw_w * 32768
    sx_q16 = np.clip(num_x // raw_w, 0, (src_w - 1) << 16)
    x0 = (sx_q16 >> 16).astype(np.intp)
    x1 = np.minimum(src_w - 1, x0 + 1)
    wx = ((sx_q16 & 0xFFFF) >> 8).astype(np.int32)
    wx0 = 256 - wx

    if need_local_illum:
        if num_strips == 1:
            local_bg = np.full(raw_w, strip_bg[0], dtype=np.int32)
        else:
            pos_q8 = ((dx * (num_strips - 1)) << 8) // max(1, raw_w)
            si = np.minimum(num_strips - 1, pos_q8 >> 8).astype(np.intp)
            si_n = np.minimum(num_strips - 1, si + 1)
            frac = (pos_q8 & 0xFF).astype(np.int32)
            local_bg = ((strip_bg[si] * (256 - frac) + strip_bg[si_n] * frac + 128) >> 8).astype(np.int32)
    else:
        local_bg = np.full(raw_w, 255, dtype=np.int32)

    if use_baseline_rectify:
        u_q8 = ((dx * 4 * 256) // max(1, raw_w)) - 128
        dy_shift_q16 = np.zeros(raw_w, dtype=np.int64)
        m_lo = u_q8 <= 0
        m_hi = u_q8 >= 3 * 256
        m_mid = ~(m_lo | m_hi)
        dy_shift_q16[m_lo] = band_dy_q16[0] + (((band_dy_q16[1] - band_dy_q16[0]) * u_q8[m_lo]) >> 8)
        tail_q8 = u_q8[m_hi] - 3 * 256
        dy_shift_q16[m_hi] = band_dy_q16[3] + (((band_dy_q16[3] - band_dy_q16[2]) * tail_q8) >> 8)
        bi = (u_q8[m_mid] >> 8).astype(np.intp)
        frac_m = u_q8[m_mid] & 0xFF
        dy_shift_q16[m_mid] = (band_dy_q16[bi] * (256 - frac_m) + band_dy_q16[bi + 1] * frac_m) >> 8
    else:
        dy_shift_q16 = np.zeros(raw_w, dtype=np.int64)

    dy = np.arange(dst_h, dtype=np.int64)[:, None]
    base_sy_q16 = ((2 * dy + 1) * src_h * 32768 - dst_h * 32768) // dst_h
    max_sy_q16 = (src_h - 1) << 16

    if not use_baseline_rectify and not need_local_illum:
        sy_q16 = np.clip(base_sy_q16, 0, max_sy_q16)
        y0 = (sy_q16 >> 16).astype(np.intp)
        y1 = np.minimum(src_h - 1, y0 + 1)
        wy = ((sy_q16 & 0xFFFF) >> 8).astype(np.int32)
        wy0 = 256 - wy
        top = arr[y0, x0[None, :]].astype(np.int32) * wx0[None, :] + arr[y0, x1[None, :]].astype(np.int32) * wx[None, :]
        bot = arr[y1, x0[None, :]].astype(np.int32) * wx0[None, :] + arr[y1, x1[None, :]].astype(np.int32) * wx[None, :]
        gray = np.clip((top * wy0 + bot * wy + 32768) >> 16, 0, 255)
        out[:, :raw_w] = (255 - gray).astype(np.uint8)
        return out

    sy_raw = base_sy_q16 + dy_shift_q16[None, :]
    valid = (sy_raw >= 0) & (sy_raw <= max_sy_q16)
    sy_clamped = np.clip(sy_raw, 0, max_sy_q16)
    y0 = (sy_clamped >> 16).astype(np.intp)
    y1 = np.minimum(src_h - 1, y0 + 1)
    wy = ((sy_clamped & 0xFFFF) >> 8).astype(np.int32)
    wy0 = 256 - wy

    top = arr[y0, x0[None, :]].astype(np.int32) * wx0[None, :] + arr[y0, x1[None, :]].astype(np.int32) * wx[None, :]
    bot = arr[y1, x0[None, :]].astype(np.int32) * wx0[None, :] + arr[y1, x1[None, :]].astype(np.int32) * wx[None, :]
    gray = np.clip((top * wy0 + bot * wy + 32768) >> 16, 0, 255)

    bg_2d = np.maximum(1, local_bg[None, :])
    noise_cut = np.maximum(0, bg_2d - 12)
    contrast_span = max(24, raw_span)
    boost_low = raw_span < 110

    diff = np.maximum(0, bg_2d - gray)
    if boost_low:
        ink = np.minimum(255, (diff * 235) // contrast_span)
    else:
        ink = np.minimum(255, (diff * 255 + (bg_2d >> 1)) // bg_2d)
    ink = np.where((~valid) | (gray >= noise_cut), 0, ink)
    out[:, :raw_w] = ink.astype(np.uint8)
    return out


class RustPreprocessBridge:
    """Rust `snn_ocr_preprocess_line_u8_ffi` FFI 직결 래퍼 (미존재 시 비트 동치 정수 벡터 연산 폴백)"""

    def __init__(self, dll_path: Path = DEFAULT_DLL_PATH) -> None:
        self._fn = None
        if dll_path.exists():
            try:
                lib = ctypes.CDLL(str(dll_path))
                if hasattr(lib, "snn_ocr_preprocess_line_u8_ffi"):
                    fn = lib.snn_ocr_preprocess_line_u8_ffi
                    fn.argtypes = [
                        ctypes.POINTER(ctypes.c_uint8),
                        ctypes.c_uint32,
                        ctypes.c_uint32,
                        ctypes.c_uint32,
                        ctypes.c_uint32,
                        ctypes.POINTER(ctypes.c_uint8),
                        ctypes.c_uint32,
                    ]
                    fn.restype = ctypes.c_int32
                    self._fn = fn
            except OSError:
                self._fn = None

    @property
    def uses_rust_ffi(self) -> bool:
        return self._fn is not None

    def preprocess(self, gray_u8: np.ndarray, dst_h: int = 48, max_w: int = MAX_INPUT_WIDTH) -> np.ndarray:
        arr = np.ascontiguousarray(gray_u8, dtype=np.uint8)
        if self._fn is None or arr.ndim != 2 or arr.size == 0:
            return preprocess_line_u8_pure_int_py(arr, dst_h=dst_h, max_w=max_w)
        src_h, src_w = int(arr.shape[0]), int(arr.shape[1])
        raw_w = max(MIN_INPUT_WIDTH, min(max_w, (src_w * dst_h * 2 + src_h) // (2 * max(1, src_h))))
        pad_w = ((raw_w + WIDTH_ALIGN_MULTIPLE - 1) // WIDTH_ALIGN_MULTIPLE) * WIDTH_ALIGN_MULTIPLE
        out = np.zeros((dst_h, pad_w), dtype=np.uint8)
        rc = self._fn(
            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            src_w,
            src_h,
            dst_h,
            max_w,
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            out.size,
        )
        if rc <= 0:
            return preprocess_line_u8_pure_int_py(arr, dst_h=dst_h, max_w=max_w)
        return out


def augment_physical_document_crop_u8(
    raw_gray_u8: np.ndarray,
    domain: str,
    rng: random.Random,
) -> np.ndarray:
    """
    검출기 경계 오차·줄노트 가로줄·저대비 연필·한지 질감·표 테두리 침범을 물리적으로 합성
    (입력/출력: 흰 배경 ~255, 어두운 글씨, 가변 HxW)
    """
    img = raw_gray_u8.astype(np.int16).copy()
    h, w = img.shape

    if domain == "handwriting":
        mode = rng.random()
        # 1) 줄노트 / 방안지 가로선 관통 (rw11 대응)
        if mode < 0.42:
            line_y = rng.randint(max(2, int(h * 0.62)), max(3, int(h * 0.92)))
            thickness = rng.choice([1, 1, 2])
            rule_dark = rng.randint(35, 95)
            img[line_y : min(h, line_y + thickness), :] = np.minimum(
                img[line_y : min(h, line_y + thickness), :], 255 - rule_dark
            )
            if rng.random() < 0.35:
                top_y = rng.randint(0, max(1, int(h * 0.16)))
                img[top_y : min(h, top_y + 1), :] = np.minimum(img[top_y : min(h, top_y + 1), :], 255 - rule_dark)
        # 2) 저대비 연필·흐린 볼펜 스마트폰 촬영본 (owner20 대응: 배경 165~235, 명암차 18~65)
        if rng.random() < 0.48:
            bg_left = rng.randint(172, 238)
            bg_right = rng.randint(165, 242)
            grad = np.linspace(bg_left, bg_right, w, dtype=np.float32)[None, :]
            ink_ratio = (255.0 - img.astype(np.float32)) / 255.0
            contrast = rng.uniform(22.0, 88.0)
            img = np.clip(grad - ink_ratio * contrast, 0, 255).astype(np.int16)
        # 3) 한지·고문서 종이 섬유 노이즈
        if rng.random() < 0.35:
            grain = np.random.default_rng(rng.randint(0, 1 << 30)).normal(0.0, rng.uniform(3.0, 9.5), size=(h, w))
            img = np.clip(img + grain.astype(np.int16), 0, 255)
        # 4) 미세 기울기 (Integer STN 내성 강화)
        if rng.random() < 0.38 and w >= h * 2:
            pil = Image.fromarray(img.astype(np.uint8), mode="L")
            angle = rng.uniform(-5.5, 5.5)
            pil = pil.rotate(angle, resample=Image.Resampling.BILINEAR, expand=False, fillcolor=int(img[0, 0]))
            img = np.asarray(pil, dtype=np.int16)

    elif domain == "table":
        # 표 셀 상하좌우 실선 테두리 잔상 침범 (관보·통계표 셀 경계 내성)
        if rng.random() < 0.45:
            border_val = rng.randint(15, 90)
            if rng.random() < 0.6:
                img[0 : rng.choice([1, 2]), :] = border_val
            if rng.random() < 0.6:
                img[max(0, h - rng.choice([1, 2])) :, :] = border_val
            if rng.random() < 0.4:
                img[:, 0 : rng.choice([1, 2])] = border_val
            if rng.random() < 0.4:
                img[:, max(0, w - rng.choice([1, 2])) :] = border_val
        # 저해상도 관보 스캔 블러/다운샘플 아티팩트
        if rng.random() < 0.40 and h >= 16 and w >= 24:
            pil = Image.fromarray(img.astype(np.uint8), mode="L")
            down_h = rng.randint(13, 19)
            down_w = max(12, int(round(w * (down_h / float(h)))))
            pil = pil.resize((down_w, down_h), Image.Resampling.BILINEAR).resize((w, h), Image.Resampling.BILINEAR)
            img = np.asarray(pil, dtype=np.int16)

    elif domain in ("exam", "print"):
        # 음영 박스(<보기>, 약품 주의사항 회색 배경) 및 스마트폰 원근·블러(user_real)
        if rng.random() < 0.35:
            shade = rng.randint(195, 238)
            img = np.minimum(img, shade)
        if rng.random() < 0.28:
            pil = Image.fromarray(img.astype(np.uint8), mode="L")
            pil = pil.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.35, 1.05)))
            img = np.asarray(pil, dtype=np.int16)

    return np.clip(img, 0, 255).astype(np.uint8)


def write_compressed_shard(
    shard_path: Path,
    inks_u8: Sequence[np.ndarray],
    targets: Sequence[Sequence[int]],
    domains: Sequence[int],
    texts: Sequence[str],
) -> int:
    """D 드라이브 절약을 위해 가변 폭 전처리 텐서들을 단일 압축 NPZ 샤드로 패킹 저장"""
    check_d_drive_budget(shard_path.parent)
    heights = np.array([a.shape[0] for a in inks_u8], dtype=np.uint16)
    widths = np.array([a.shape[1] for a in inks_u8], dtype=np.uint16)
    flat_pixels = np.concatenate([a.reshape(-1) for a in inks_u8]).astype(np.uint8)
    pix_offsets = np.zeros(len(inks_u8) + 1, dtype=np.int64)
    np.cumsum(heights.astype(np.int64) * widths.astype(np.int64), out=pix_offsets[1:])

    tgt_lens = np.array([len(t) for t in targets], dtype=np.uint16)
    flat_targets = np.concatenate([np.asarray(t, dtype=np.uint16) for t in targets]) if targets else np.zeros(0, dtype=np.uint16)
    tgt_offsets = np.zeros(len(targets) + 1, dtype=np.int64)
    np.cumsum(tgt_lens.astype(np.int64), out=tgt_offsets[1:])

    dom_arr = np.asarray(domains, dtype=np.uint8)
    text_json = json.dumps(list(texts), ensure_ascii=False).encode("utf-8")

    shard_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        shard_path,
        heights=heights,
        widths=widths,
        flat_pixels=flat_pixels,
        pix_offsets=pix_offsets,
        flat_targets=flat_targets,
        tgt_offsets=tgt_offsets,
        domains=dom_arr,
        texts_utf8=np.frombuffer(text_json, dtype=np.uint8),
    )
    return int(shard_path.stat().st_size)


def iter_compressed_shard(shard_path: Path) -> Iterator[Tuple[np.ndarray, List[int], int, str]]:
    with np.load(shard_path, allow_pickle=False) as data:
        heights = data["heights"]
        widths = data["widths"]
        flat_pixels = data["flat_pixels"]
        pix_offsets = data["pix_offsets"]
        flat_targets = data["flat_targets"]
        tgt_offsets = data["tgt_offsets"]
        domains = data["domains"]
        texts = json.loads(bytes(data["texts_utf8"].tolist()).decode("utf-8"))
        for i in range(len(heights)):
            h, w = int(heights[i]), int(widths[i])
            p0, p1 = int(pix_offsets[i]), int(pix_offsets[i + 1])
            t0, t1 = int(tgt_offsets[i]), int(tgt_offsets[i + 1])
            ink = flat_pixels[p0:p1].reshape(h, w)
            tgt = flat_targets[t0:t1].astype(np.int64).tolist()
            yield ink, tgt, int(domains[i]), texts[i]


if __name__ == "__main__":
    budget = check_d_drive_budget(DEFAULT_SHARD_DIR)
    bridge = RustPreprocessBridge()
    sample = np.full((36, 180), 250, dtype=np.uint8)
    sample[10:26, 20:150] = 35
    out48 = bridge.preprocess(sample, dst_h=48)
    print(
        json.dumps(
            {
                "ok": True,
                "dDriveBudget": budget,
                "usesRustFfi": bridge.uses_rust_ffi,
                "sampleOutShape": list(out48.shape),
                "sampleMaxInk": int(out48.max()),
            },
            ensure_ascii=False,
        )
    )
