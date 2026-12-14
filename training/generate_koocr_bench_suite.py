"""
KoOCR 스타일 5대 카테고리 x 5페이지 (총 25페이지) 한국어 복합 문서 벤치마크 데이터셋 생성기
- 학습 데이터와 시드 완전 분리 (seed = 20261201)
- 출력: D:\\synapse\\optic\\benchmarks\\koocr_suite\\{cat}_pXX.png + manifest.json
"""

import json
import os
import random
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

BENCH_DIR = r"D:\synapse\optic\benchmarks\koocr_suite"
MANIFEST_PATH = os.path.join(BENCH_DIR, "manifest.json")

FONT_PATHS = {
    "malgun": r"C:\Windows\Fonts\malgun.ttf",
    "malgun_bd": r"C:\Windows\Fonts\malgunbd.ttf",
    "malgun_sl": r"C:\Windows\Fonts\malgunsl.ttf",
    "gulim": r"C:\Windows\Fonts\gulim.ttc",
    "batang": r"C:\Windows\Fonts\batang.ttc",
    "nanum_rg": r"C:\Windows\Fonts\NanumSquareNeoOTF-Rg.otf",
    "nanum_bd": r"C:\Windows\Fonts\NanumSquareNeoOTF-Bd.otf",
    "nanum_lt": r"C:\Windows\Fonts\NanumSquareNeoOTF-Lt.otf",
    "noto_serif": r"C:\Windows\Fonts\NotoSerifKR-VF.ttf",
}


def load_font(key: str, size: int) -> ImageFont.FreeTypeFont:
    path = FONT_PATHS.get(key, FONT_PATHS["malgun"])
    if not os.path.exists(path):
        path = FONT_PATHS["malgun"]
    return ImageFont.truetype(path, size, index=0)


def draw_merged_3x3_table(
    draw: ImageDraw.ImageDraw,
    font_hdr: ImageFont.FreeTypeFont,
    font_cell: ImageFont.FreeTypeFont,
    fg: int,
    xs: List[int],
    ys: List[int],
    cells: Dict[Tuple[int, int], Tuple[str, int, int]],
    line_width: int = 2,
):
    """3x3 병합 표 (0,1: colspan=2, 1,0: rowspan=2) 또는 일반 셀 렌더링"""
    # 외곽 및 내부 수평선 (y[2]는 (1,0)-(2,0) rowspan=2 때문에 x[1]..x[3]만 그림)
    draw.line([(xs[0], ys[0]), (xs[3], ys[0])], fill=fg, width=line_width)
    draw.line([(xs[0], ys[1]), (xs[3], ys[1])], fill=fg, width=line_width)
    draw.line([(xs[1], ys[2]), (xs[3], ys[2])], fill=fg, width=line_width)
    draw.line([(xs[0], ys[3]), (xs[3], ys[3])], fill=fg, width=line_width)

    # 수직선 (x[2]는 (0,1)-(0,2) colspan=2 때문에 y[1]..y[3]만 그림)
    draw.line([(xs[0], ys[0]), (xs[0], ys[3])], fill=fg, width=line_width)
    draw.line([(xs[1], ys[0]), (xs[1], ys[3])], fill=fg, width=line_width)
    draw.line([(xs[2], ys[1]), (xs[2], ys[3])], fill=fg, width=line_width)
    draw.line([(xs[3], ys[0]), (xs[3], ys[3])], fill=fg, width=line_width)

    out_cells = []
    for (r, c), (text, rs, cs) in cells.items():
        x0, x1 = xs[c], xs[c + cs]
        y0, y1 = ys[r], ys[r + rs]
        fnt = font_hdr if (r == 0 or c == 0) else font_cell
        tb = draw.textbbox((0, 0), text, font=fnt)
        tw = tb[2] - tb[0]
        th = tb[3] - tb[1]
        tx = x0 + max(12, (x1 - x0 - tw) // 2) - tb[0]
        ty = y0 + max(10, (y1 - y0 - th) // 2) - tb[1]
        draw.text((tx, ty), text, fill=fg, font=fnt)
        out_cells.append(
            {
                "row": r,
                "col": c,
                "rowspan": rs,
                "colspan": cs,
                "text": text,
            }
        )
    return out_cells


def render_category_page(cat: str, idx: int, rng: random.Random) -> Dict:
    w, h = 960, 1040
    bg = 255
    fg = 0
    if cat == "cat5_low_contrast_light_font":
        bg = rng.randint(228, 244)
        fg = rng.randint(60, 82)
    elif cat == "cat3_scanned_degraded":
        bg = 248
        fg = rng.randint(12, 28)

    page = Image.new("L", (w, h), color=bg)
    draw = ImageDraw.Draw(page)

    if cat == "cat5_low_contrast_light_font":
        body_key = rng.choice(["malgun_sl", "nanum_lt", "noto_serif"])
        f_title = load_font("malgun", 31)
        f_body = load_font(body_key, 20)
        f_hdr = load_font(body_key, 20)
    elif cat == "cat2_financial_tables":
        body_key = rng.choice(["malgun", "gulim", "batang"])
        f_title = load_font("malgun_bd", 31)
        f_body = load_font(body_key, 20)
        f_hdr = load_font("malgun_bd", 20)
    else:
        body_key = rng.choice(["malgun", "nanum_rg", "gulim"])
        f_title = load_font("malgun_bd", 32)
        f_body = load_font(body_key, 20)
        f_hdr = load_font("malgun_bd", 20)

    orgs = ["통계청", "기획재정부", "한국은행", "행정안전부", "산업통상자원부", "과학기술정보통신부"]
    regions_a = ["서울특별시", "인천광역시", "부산광역시", "대구광역시"]
    regions_b = ["경기도", "강원특별자치도", "충청남도", "제주특별자치도"]
    year = 2023 + (idx % 5)
    doc_no = 10 + idx * 7 + rng.randint(1, 5)

    expected_texts: List[str] = []
    expected_tables: List[Dict] = []

    if cat in ("cat1_gazette_clean", "cat3_scanned_degraded", "cat5_low_contrast_light_font"):
        org = orgs[(idx + hash(cat)) % len(orgs)]
        title = f"대한민국 {org} 공고 제{year}-{doc_no}호"
        left_lines = [
            f"{org}는 수출입 동향을 분석한다.",
            f"경제성장률은 전년대비 {1.8 + idx * 0.4:.1f}% 증가했다.",
            "시냅스 시스템은 보안을 강화한다.",
        ]
        right_lines = [
            "행정안전부는 처리 절차를 개선한다.",
            f"예산안 집행률은 {94.2 + idx * 0.9:.1f}%를 달성했다.",
            "데이터베이스 토큰 검증을 보장한다.",
        ]
        draw.text((76, 44), title, fill=fg, font=f_title)
        for i, txt in enumerate(left_lines):
            draw.text((70, 146 + i * 44), txt, fill=fg, font=f_body)
        for i, txt in enumerate(right_lines):
            draw.text((510, 146 + i * 44), txt, fill=fg, font=f_body)

        v1 = 10500 + idx * 1230
        v2 = 7420 + idx * 810
        cells = {
            (0, 0): ("구분", 1, 1),
            (0, 1): (f"{year}년 실적", 1, 2),
            (1, 0): ("수도권", 2, 1),
            (1, 1): (regions_a[idx % len(regions_a)], 1, 1),
            (1, 2): (f"{v1:,}건", 1, 1),
            (2, 1): (regions_b[idx % len(regions_b)], 1, 1),
            (2, 2): (f"{v2:,}건", 1, 1),
        }
        tbl_cells = draw_merged_3x3_table(
            draw,
            f_hdr,
            f_body,
            fg,
            [90, 350, 610, 870],
            [360, 422, 484, 546],
            cells,
            line_width=3 if cat == "cat3_scanned_degraded" else 2,
        )
        expected_texts = [title, *left_lines, *right_lines]
        expected_tables = [{"rows": 3, "cols": 3, "cells": tbl_cells}]

    elif cat == "cat2_financial_tables":
        title = f"{year}년도 재무 결산 요약 보고서"
        summary_lines = [
            f"전년대비 매출액은 +{11.5 + idx * 1.2:.2f}% 성장했다.",
            f"부채비율은 {42.1 + idx * 0.7:.1f}% 수준을 유지했다.",
        ]
        draw.text((80, 46), title, fill=fg, font=f_title)
        for i, txt in enumerate(summary_lines):
            draw.text((80, 138 + i * 42), txt, fill=fg, font=f_body)

        rev1 = 31200 + idx * 2400
        rev2 = 4890 + idx * 650
        cells = {
            (0, 0): ("항목", 1, 1),
            (0, 1): ("결산 및 증감(%)", 1, 2),
            (1, 0): ("손익", 2, 1),
            (1, 1): ("매출액", 1, 1),
            (1, 2): (f"{rev1:,}원", 1, 1),
            (2, 1): ("영업이익", 1, 1),
            (2, 2): (f"{rev2:,}원", 1, 1),
        }
        tbl_cells = draw_merged_3x3_table(
            draw, f_hdr, f_body, fg, [85, 345, 610, 875], [290, 355, 420, 485], cells
        )
        expected_texts = [title, *summary_lines]
        expected_tables = [{"rows": 3, "cols": 3, "cells": tbl_cells}]

    elif cat == "cat4_mixed_tech_legal":
        title = f"제{doc_no}조 (시냅스 보안 기준)"
        body_lines = [
            "기관은 SQLite WAL 암호화 검증을 유지한다.",
            "API v1.0 토큰은 ROCm 서버에서 인증한다.",
            f"{year}.11.26 기준 처리량 효율이 확인되었다.",
            "표준 절차 규정에 따라 위험평가를 산출한다.",
        ]
        draw.text((80, 44), title, fill=fg, font=f_title)
        for i, txt in enumerate(body_lines):
            draw.text((80, 140 + i * 42), txt, fill=fg, font=f_body)

        cells = {
            (0, 0): ("구분", 1, 1),
            (0, 1): ("성능 및 지연시간", 1, 2),
            (1, 0): ("코어", 2, 1),
            (1, 1): ("Rust", 1, 1),
            (1, 2): (f"{18 + idx * 2}ms", 1, 1),
            (2, 1): ("SNN-OCR", 1, 1),
            (2, 2): (f"{91 + idx}%", 1, 1),
        }
        tbl_cells = draw_merged_3x3_table(
            draw, f_hdr, f_body, fg, [90, 340, 610, 870], [375, 438, 501, 564], cells
        )
        expected_texts = [title, *body_lines]
        expected_tables = [{"rows": 3, "cols": 3, "cells": tbl_cells}]

    if cat == "cat3_scanned_degraded":
        # 현실적인 스캔 조명 그림자 그라디언트 (188..244) + 저DPI 리샘플 + 미세 센서 노이즈
        lw = int(round(w * 0.90))
        lh = int(round(h * 0.90))
        page = page.resize((lw, lh), Image.Resampling.BILINEAR).resize((w, h), Image.Resampling.BILINEAR)
        arr = np.asarray(page, dtype=np.float32)
        grad_x = np.linspace(0.78, 0.98, w, dtype=np.float32)[None, :]
        grad_y = np.linspace(0.97, 0.85, h, dtype=np.float32)[:, None]
        arr = arr * (0.5 * grad_x + 0.5 * grad_y)
        np_rng = np.random.default_rng(20261201 + idx)
        arr = np.clip(arr + np_rng.normal(0.0, 3.8, size=arr.shape), 0, 255).astype(np.uint8)
        page = Image.fromarray(arr, mode="L")

    filename = f"{cat}_p{idx:02d}.png"
    out_path = os.path.join(BENCH_DIR, filename)
    page.save(out_path)

    return {
        "id": f"{cat}_p{idx:02d}",
        "category": cat,
        "imagePath": out_path,
        "width": w,
        "height": h,
        "expectedReadingOrderTexts": expected_texts,
        "expectedTables": expected_tables,
    }


def main():
    os.makedirs(BENCH_DIR, exist_ok=True)
    rng = random.Random(20261201)
    categories = [
        "cat1_gazette_clean",
        "cat2_financial_tables",
        "cat3_scanned_degraded",
        "cat4_mixed_tech_legal",
        "cat5_low_contrast_light_font",
    ]
    pages = []
    for cat in categories:
        for i in range(1, 6):
            pages.append(render_category_page(cat, i, rng))

    manifest = {
        "suiteName": "Synapse KoOCR-Style 25-Page Multi-Category Benchmark",
        "totalPages": len(pages),
        "categories": categories,
        "pages": pages,
    }
    with open(MANIFEST_PATH, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    print(f"Generated {len(pages)} benchmark pages -> {MANIFEST_PATH}", flush=True)


if __name__ == "__main__":
    main()
