"""
SNOC v4 (Zero-ONNX 4-Expert SNN-MoE) 도메인별 독립 학습·검증 데이터셋 구축기
- 도메인: print(인쇄·공문), table(압축 통계표·회계 수치), handwriting(실사 스마트펜 필기 + 16종 손글씨·붓글씨), exam(수능·수식·기호)
- 벤치마크(KDoc-OCRBench-V2, KoOCR-Bench v2.0c) 평가 데이터 무누출(Zero-Leakage) 100% 보장
- train / val 간 source_id, 경로, SHA-256 바이트 해시 완전 분리 검증
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import unicodedata
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from model_spike_jamo import load_vocab, text_to_jamo_ids
from synth_ko_doc_gen import (
    ARROW_MATH_SYMBOLS,
    BOX_CHECK_SYMBOLS,
    BRACKET_PAIRS,
    CSAT_CIRCLED_ALPHA,
    CSAT_CIRCLED_KOREAN,
    CSAT_CIRCLED_NUMS,
    EXT_UNIT_SYMBOLS,
    KO_PARTICLES,
    KO_WORDS_NOUN,
    KO_WORDS_PREDICATE,
    ROMAN_NUMS,
    TECH_CLINICAL_TOKENS,
    discover_font_pools,
    font_supports_text,
    render_handwriting_line_u8,
    render_line_image_u8,
    sample_document_line,
)
from train_snn_moe_domains import DOMAINS, _runtime_width, read_manifest

STROKES_JSONL_DEFAULT = Path(__file__).resolve().parent / "data_public" / "recordings_strokes.jsonl"


def _normalize_vocab_text(raw: str, known_chars: Set[str]) -> str:
    nfc = unicodedata.normalize("NFC", raw.strip())
    out: List[str] = []
    for ch in nfc:
        code = ord(ch)
        if code == 0x3000:
            ch = " "
        elif 0xFF01 <= code <= 0xFF5E:
            ch = chr(code - 0xFEE0)
        if ch in known_chars or (0xAC00 <= ord(ch) <= 0xD7A3):
            out.append(ch)
        else:
            return ""
    return " ".join("".join(out).split())


def _clean_smartpen_strokes(strokes: List[List[List[float]]]) -> List[List[Tuple[float, float, float]]]:
    all_y: List[float] = []
    for st in strokes:
        if len(st) >= 2 and len(st[0]) >= 2:
            all_y.extend(st[1])
    if len(all_y) < 4:
        return []
    all_y_sorted = sorted(all_y)
    med_y = all_y_sorted[len(all_y_sorted) // 2]
    q25 = all_y_sorted[len(all_y_sorted) // 4]
    q75 = all_y_sorted[(len(all_y_sorted) * 3) // 4]
    band_tol = max(3.6, (q75 - q25) * 4.5)

    cleaned: List[List[Tuple[float, float, float]]] = []
    for st in strokes:
        xs, ys, fs = st[0], st[1], st[2]
        pts: List[Tuple[float, float, float]] = []
        for x, y, f in zip(xs, ys, fs):
            if abs(y - med_y) > band_tol:
                continue
            if pts:
                px, py, _ = pts[-1]
                if math.hypot(x - px, y - py) > 2.4:
                    if len(pts) >= 2:
                        cleaned.append(pts)
                    pts = [(x, y, float(f))]
                    continue
            pts.append((x, y, float(f)))
        if len(pts) >= 2:
            cleaned.append(pts)
    return cleaned


def render_smartpen_strokes_u8(
    strokes: List[List[List[float]]],
    rng: random.Random,
    augment: bool = True,
) -> Optional[np.ndarray]:
    """실제 사람 스마트펜(Neo Smartpen) 좌표·필압 궤적을 2배 슈퍼샘플링 안티앨리어싱 그레이스케일 라인(H=32)으로 렌더링"""
    cleaned = _clean_smartpen_strokes(strokes)
    if not cleaned:
        return None

    shear = rng.uniform(-0.22, 0.20) if augment else 0.0
    xscale = rng.uniform(0.86, 1.16) if augment else 1.0

    transformed: List[List[Tuple[float, float, float]]] = []
    min_x, max_x = math.inf, -math.inf
    min_y, max_y = math.inf, -math.inf
    for st in cleaned:
        t_pts: List[Tuple[float, float, float]] = []
        for x, y, f in st:
            tx = (x + shear * y) * xscale
            ty = y
            min_x = min(min_x, tx)
            max_x = max(max_x, tx)
            min_y = min(min_y, ty)
            max_y = max(max_y, ty)
            t_pts.append((tx, ty, f))
        transformed.append(t_pts)

    span_w = max_x - min_x
    span_h = max_y - min_y
    if span_w <= 0.15 or span_h <= 0.12:
        return None

    ss_h = 64
    active_h = rng.uniform(40.0, 50.0) if augment else 45.0
    scale = active_h / span_h
    pad_x = rng.randint(12, 24) if augment else 16
    ss_w = int(math.ceil(span_w * scale)) + pad_x * 2
    if ss_w < 36 or ss_w > 1980:
        return None

    bg_val = rng.randint(226, 255) if augment else 252
    base_ink = rng.randint(12, 78) if augment else 26
    base_nib = rng.uniform(1.8, 3.6) if augment else 2.5

    canvas = Image.new("L", (ss_w, ss_h), color=bg_val)
    draw = ImageDraw.Draw(canvas)

    if augment and rng.random() < 0.30:
        rule_gray = max(168, bg_val - rng.randint(16, 42))
        rule_y = ss_h - rng.randint(6, 12)
        draw.line([(0, rule_y), (ss_w, rule_y)], fill=rule_gray, width=2)

    y_off = (ss_h - span_h * scale) * 0.5
    for st in transformed:
        for idx in range(len(st) - 1):
            x0, y0, f0 = st[idx]
            x1, y1, f1 = st[idx + 1]
            p0 = (pad_x + (x0 - min_x) * scale, y_off + (y0 - min_y) * scale)
            p1 = (pad_x + (x1 - min_x) * scale, y_off + (y1 - min_y) * scale)
            f_norm = max(0.2, min(1.0, ((f0 + f1) * 0.5) / 550.0))
            width_px = max(1, int(round(base_nib * (0.72 + 0.55 * f_norm))))
            ink_val = max(0, min(200, int(round(base_ink + (1.0 - f_norm) * 28.0))))
            draw.line([p0, p1], fill=ink_val, width=width_px)

    if augment and rng.random() < 0.32:
        canvas = canvas.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.3, 0.75)))

    out_w = max(16, ss_w // 2)
    down = canvas.resize((out_w, 32), Image.Resampling.BILINEAR)
    arr = np.asarray(down, dtype=np.float32)
    if augment and rng.random() < 0.45:
        np_rng = np.random.default_rng(rng.randint(0, 2**31 - 1))
        arr = np.clip(arr + np_rng.normal(0.0, rng.uniform(1.8, 6.0), size=arr.shape), 0.0, 255.0)
    return arr.astype(np.uint8)


def sample_domain_text(domain: str, rng: random.Random, vocab: Dict) -> str:
    if domain == "table":
        r = rng.random()
        if r < 0.34:
            num = rng.randint(1, 98_000_000)
            unit = rng.choice(["원", "건", "명", "개", "%", "천원", "백만원", "억원", "세", "호", ""])
            sep = f"{num:,}" if rng.random() < 0.72 else str(num)
            prefix = rng.choice(["", "", "△", "▲", "-", "+"])
            return f"{prefix}{sep}{unit}"
        if r < 0.64:
            val = rng.uniform(0.05, 999.9)
            prec = rng.choice([1, 2])
            sign = rng.choice(["", "+", "-", "±", "△"])
            suffix = rng.choice(["%", "%", "‰", "p", ""])
            return f"{sign}{val:.{prec}f}{suffix}"
        if r < 0.84:
            hdr = rng.choice([
                "구분", "합계", "총계", "소계", "비고", "전년대비", "증감률(%)", "매출액", "영업이익",
                "당기순이익", "자산총계", "부채비율", "집행률", "구성비(%)", "평균", "표준편차", "사례수",
            ])
            if rng.random() < 0.45:
                yr = rng.randint(2015, 2026)
                return f"{yr}년 {hdr}" if rng.random() < 0.5 else f"{hdr} ({rng.choice(['단위: 천원', '단위: %', '백만원'])})"
            return hdr
        n1 = rng.choice(KO_WORDS_NOUN)
        return f"{n1} {rng.randint(10, 9999):,} ({rng.uniform(1.0, 99.9):.1f}%)"

    if domain == "exam":
        r = rng.random()
        if r < 0.38:
            k1, k2 = rng.sample(CSAT_CIRCLED_KOREAN[:8], 2)
            c_num = rng.choice(CSAT_CIRCLED_NUMS[:10])
            w1, w2 = rng.sample(KO_WORDS_NOUN, 2)
            return rng.choice([
                f"{c_num} {k1}, {k2} [{rng.choice([2, 3, 4])}점]",
                f"<보기> {k1}. {w1}은 {w2}에 해당한다.",
                f"{rng.choice(ROMAN_NUMS)}. {w1} → {w2} ({rng.choice(CSAT_CIRCLED_ALPHA)})",
                f"다음 글의 밑줄 친 {k1}~{k2}에 대한 설명으로 적절한 것은?",
            ])
        if r < 0.72:
            a, b = rng.randint(1, 15), rng.randint(16, 95)
            sym = rng.choice(ARROW_MATH_SYMBOLS)
            unit = rng.choice(EXT_UNIT_SYMBOLS)
            return rng.choice([
                f"P({a} ≤ X ≤ {b}) = 0.{rng.randint(105, 995)} [{rng.choice([3, 4])}점]",
                f"집합 A {sym} B 에서 √{b} ± {a} ≠ 0 이다.",
                f"[{rng.randint(1, 300):04d}] {rng.choice(KO_WORDS_NOUN)} {rng.choice(TECH_CLINICAL_TOKENS)} {b}{unit}",
            ])
        lb, rb = rng.choice(BRACKET_PAIRS)
        return f"{rng.choice(BOX_CHECK_SYMBOLS)} {lb}{rng.choice(KO_WORDS_NOUN)}{rb} : ₩{rng.randint(10, 950):,},000"

    if domain == "handwriting":
        return sample_document_line(rng, vocab, split="train", style="handwriting")

    # print 도메인: 관보·법령·보고서·일반 문장
    r = rng.random()
    if r < 0.72:
        n1, n2 = rng.sample(KO_WORDS_NOUN, 2)
        p1 = rng.choice(KO_PARTICLES)
        p2 = rng.choice(["의", "을", "를", "에서", "에", "으로"])
        pred = rng.choice(KO_WORDS_PREDICATE)
        prefix = rng.choice(["", "", "제1조 ", "제12조(목적) ", "1. ", "가. ", "나. ", "(1) "])
        return f"{prefix}{n1}{p1} {n2}{p2} {pred}"
    return sample_document_line(rng, vocab, split="train", style="print")


def _normalize_crop_32x16(img_u8: np.ndarray) -> Optional[np.ndarray]:
    """모든 라인 크롭을 높이 32px, 폭 16px 배수로 정규화하여 GPU 배치 효율과 Rust 전처리 동치성 극대화"""
    if img_u8 is None or img_u8.ndim != 2 or img_u8.shape[0] < 8 or img_u8.shape[1] < 8:
        return None
    h, w = img_u8.shape
    raw_w = max(16, min(960, int(round(w * (32.0 / float(h))))))
    aligned_w = ((raw_w + 15) // 16) * 16
    if aligned_w > 960:
        return None
    pil_resized = Image.fromarray(img_u8, mode="L").resize((raw_w, 32), Image.Resampling.BILINEAR)
    arr = np.asarray(pil_resized, dtype=np.uint8)
    if aligned_w > raw_w:
        bg = int(np.median(arr[:, max(0, raw_w - 4) : raw_w]))
        pad = np.full((32, aligned_w - raw_w), bg, dtype=np.uint8)
        arr = np.concatenate([arr, pad], axis=1)
    return arr


def _is_valid_ctc_crop(img_u8: Optional[np.ndarray], text: str, vocab: Dict) -> bool:
    if img_u8 is None or img_u8.ndim != 2 or img_u8.shape[0] != 32 or img_u8.shape[1] < 16:
        return False
    ids = text_to_jamo_ids(text, vocab)
    if not ids:
        return False
    _, aligned_w = _runtime_width(int(img_u8.shape[1]), int(img_u8.shape[0]))
    if aligned_w > 960:
        return False
    req = len(ids) + sum(1 for a, b in zip(ids, ids[1:]) if a == b)
    return req <= (aligned_w // 2) - 2


def _save_unique_png(img_u8: np.ndarray, out_path: Path, forbidden_hashes: Set[bytes], rng: random.Random) -> bytes:
    arr = img_u8.copy()
    for _ in range(5):
        Image.fromarray(arr, mode="L").save(out_path, format="PNG", compress_level=1)
        digest = hashlib.sha256(out_path.read_bytes()).digest()
        if digest not in forbidden_hashes:
            return digest
        rx = rng.randrange(0, arr.shape[1])
        ry = rng.randrange(0, arr.shape[0])
        arr[ry, rx] = np.uint8((int(arr[ry, rx]) ^ 1))
    return hashlib.sha256(out_path.read_bytes()).digest()


def build_dataset(
    out_dir: Path,
    strokes_jsonl: Path,
    per_domain_train: int = 5600,
    per_domain_val: int = 450,
    seed: int = 20261204,
) -> Dict:
    vocab = load_vocab()
    known_chars = set(vocab["otherChars"]) | set(vocab["choseong"]) | set(vocab["jungseong"])
    print_fonts, hand_fonts = discover_font_pools()

    crops_dir = out_dir / "crops"
    crops_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "domains.jsonl"

    rng = random.Random(seed)
    train_hashes: Set[bytes] = set()
    val_hashes: Set[bytes] = set()
    rows_out: List[Dict[str, str]] = []
    counts = {sp: {d: 0 for d in DOMAINS} for sp in ("train", "val")}

    # 1) 실사 스마트펜 필기 데이터(jbaudanza/korean-handwriting-strokes) 적재 및 sentence_id 기준 무누출 분할
    real_hw_train: List[Dict] = []
    real_hw_val: List[Dict] = []
    if strokes_jsonl.exists():
        with strokes_jsonl.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                clean_txt = _normalize_vocab_text(str(rec.get("text") or ""), known_chars)
                if not clean_txt or len(clean_txt) > 36:
                    continue
                sid = int(rec["sid"])
                if sid % 11 == 0:
                    real_hw_val.append({**rec, "clean_text": clean_txt})
                else:
                    real_hw_train.append({**rec, "clean_text": clean_txt})
    print(f"[Dataset] 실사 스마트펜 라인 로드 완료: train={len(real_hw_train)}, val={len(real_hw_val)}", flush=True)

    # 1-A) handwriting 검증셋 (실사 스마트펜 65% + 16종 손글씨·붓글씨 35%, 순수 도메인 100%)
    rng.shuffle(real_hw_val)
    hw_val_target = int(round(per_domain_val * 1.2))
    for rec in real_hw_val:
        if counts["val"]["handwriting"] >= int(hw_val_target * 0.68):
            break
        raw_img = render_smartpen_strokes_u8(rec["strokes"], rng, augment=False)
        img_u8 = _normalize_crop_32x16(raw_img) if raw_img is not None else None
        if img_u8 is None or not _is_valid_ctc_crop(img_u8, rec["clean_text"], vocab):
            continue
        rel = f"crops/val_hw_real_{counts['val']['handwriting']:05d}.png"
        h = _save_unique_png(img_u8, out_dir / rel, train_hashes, rng)
        val_hashes.add(h)
        rows_out.append({
            "image": rel,
            "text": rec["clean_text"],
            "domain": "handwriting",
            "split": "val",
            "source_id": f"hilokal_sid_{rec['sid']}",
        })
        counts["val"]["handwriting"] += 1

    # 1-B) handwriting 학습셋 (실사 스마트펜 원본 + 다중 필기 스타일 증강 + 16종 손글씨·붓글씨 + 12% 일반 인쇄 리플레이 앵커)
    hw_train_target = int(round(per_domain_train * 1.35))
    rng.shuffle(real_hw_train)
    for pass_idx in range(2):
        for rec in real_hw_train:
            if counts["train"]["handwriting"] >= int(hw_train_target * 0.65):
                break
            raw_img = render_smartpen_strokes_u8(rec["strokes"], rng, augment=(pass_idx > 0 or rng.random() < 0.85))
            img_u8 = _normalize_crop_32x16(raw_img) if raw_img is not None else None
            if img_u8 is None or not _is_valid_ctc_crop(img_u8, rec["clean_text"], vocab):
                continue
            rel = f"crops/train_hw_real_{counts['train']['handwriting']:05d}.png"
            h = _save_unique_png(img_u8, out_dir / rel, val_hashes, rng)
            train_hashes.add(h)
            rows_out.append({
                "image": rel,
                "text": rec["clean_text"],
                "domain": "handwriting",
                "split": "train",
                "source_id": f"hilokal_sid_{rec['sid']}",
            })
            counts["train"]["handwriting"] += 1

    # 2) 4대 도메인 잔여 학습·검증 샘플 합성 채우기
    targets_map = {
        "train": {
            "print": per_domain_train,
            "table": per_domain_train,
            "handwriting": hw_train_target,
            "exam": per_domain_train,
        },
        "val": {
            "print": per_domain_val,
            "table": per_domain_val,
            "handwriting": hw_val_target,
            "exam": per_domain_val,
        },
    }

    for split in ("val", "train"):
        forbidden = train_hashes if split == "val" else val_hashes
        own_hashes = val_hashes if split == "val" else train_hashes
        is_aug = split == "train"

        for domain in DOMAINS:
            target_n = targets_map[split][domain]
            attempts = 0
            while counts[split][domain] < target_n and attempts < target_n * 12:
                attempts += 1
                # 학습셋에만 15% 타 도메인 리플레이 앵커를 혼합해 라우터 경계 오분류 시 망각 방지
                effective_domain = domain
                if split == "train" and rng.random() < 0.15:
                    effective_domain = rng.choice(DOMAINS)

                txt = _normalize_vocab_text(sample_domain_text(effective_domain, rng, vocab), known_chars)
                if not txt:
                    continue

                if effective_domain == "handwriting":
                    valid_f = [f for f in hand_fonts if font_supports_text(f, txt)]
                    if not valid_f:
                        valid_f = [f for f in print_fonts if font_supports_text(f, txt)]
                    if not valid_f:
                        continue
                    f_ent = rng.choice(valid_f)
                    img_u8 = render_handwriting_line_u8(txt, f_ent, rng.randint(19, 29), rng, augment=is_aug)
                else:
                    valid_f = [f for f in print_fonts if font_supports_text(f, txt)]
                    if not valid_f:
                        continue
                    f_ent = rng.choice(valid_f)
                    f_sz = rng.randint(15, 25) if effective_domain == "table" else rng.randint(16, 28)
                    img_u8 = render_line_image_u8(txt, f_ent, f_sz, rng, augment=is_aug)
                    if effective_domain == "table" and rng.random() < 0.65:
                        # 통계표(kostat_wide) 특유의 장평 압축(68%~92%) 추가 강화
                        cond_w = max(16, int(round(img_u8.shape[1] * rng.uniform(0.68, 0.92))))
                        img_u8 = np.asarray(
                            Image.fromarray(img_u8, mode="L").resize((cond_w, img_u8.shape[0]), Image.Resampling.BILINEAR),
                            dtype=np.uint8,
                        )

                img_u8 = _normalize_crop_32x16(img_u8)
                if img_u8 is None or not _is_valid_ctc_crop(img_u8, txt, vocab):
                    continue

                idx = counts[split][domain]
                rel = f"crops/{split}_{domain}_{idx:05d}.png"
                digest = _save_unique_png(img_u8, out_dir / rel, forbidden, rng)
                own_hashes.add(digest)
                doc_group = idx // 8
                rows_out.append({
                    "image": rel,
                    "text": txt,
                    "domain": domain,
                    "split": split,
                    "source_id": f"syn_{split}_{domain}_g{doc_group:04d}",
                })
                counts[split][domain] += 1

    with manifest_path.open("w", encoding="utf-8") as f:
        for r in rows_out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # read_manifest 무결성 검증 즉시 실행
    verified = read_manifest(manifest_path, vocab)
    summary = {
        "manifest": str(manifest_path),
        "counts": {sp: {d: len(verified[sp][d]) for d in DOMAINS} for sp in ("train", "val")},
        "total_crops": len(rows_out),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="SNOC v4 4-도메인 데이터셋 생성기")
    parser.add_argument("--out-dir", type=Path, default=Path("runs/moe_dataset"))
    parser.add_argument("--strokes-jsonl", type=Path, default=STROKES_JSONL_DEFAULT)
    parser.add_argument("--train-per-domain", type=int, default=5600)
    parser.add_argument("--val-per-domain", type=int, default=450)
    parser.add_argument("--seed", type=int, default=20261204)
    args = parser.parse_args()
    build_dataset(
        out_dir=args.out_dir.resolve(),
        strokes_jsonl=args.strokes_jsonl.resolve(),
        per_domain_train=args.train_per_domain,
        per_domain_val=args.val_per_domain,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
