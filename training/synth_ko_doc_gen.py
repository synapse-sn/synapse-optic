"""
한국어 공문서·관보·통계표·기술문서·수능·의학·손글씨 합성 라인 데이터 생성기 (20MB SNOC v2 대응)
- Windows 시스템 인쇄 폰트 + OFL 공개 명조/고딕/손글씨 폰트 39종 통합 풀 지원
- 글리프 실존 검증(_font_supports_text)으로 미지원 문자 두부(□) 렌더링 오염 원천 차단
"""

import glob
import os
import random
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

OFL_FONTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fonts_ofl")

SYSTEM_PRINT_FONT_CANDIDATES = [
    r"C:\Windows\Fonts\malgun.ttf",
    r"C:\Windows\Fonts\malgunbd.ttf",
    r"C:\Windows\Fonts\malgunsl.ttf",
    r"C:\Windows\Fonts\gulim.ttc",
    r"C:\Windows\Fonts\batang.ttc",
    r"C:\Windows\Fonts\NanumBarunGothic.ttf",
    r"C:\Windows\Fonts\NanumBarunGothic.otf",
    r"C:\Windows\Fonts\NanumSquareNeoOTF-Rg.otf",
    r"C:\Windows\Fonts\NanumSquareNeoOTF-Bd.otf",
    r"C:\Windows\Fonts\NanumSquareNeoOTF-Lt.otf",
    r"C:\Windows\Fonts\NanumSquareNeoOTF-Eb.otf",
    r"C:\Windows\Fonts\NanumSquareNeoOTF-Hv.otf",
    r"C:\Windows\Fonts\NotoSansKR-VF.ttf",
    r"C:\Windows\Fonts\NotoSerifKR-VF.ttf",
]

OFL_PRINT_FONT_NAMES = [
    "NanumMyeongjo-Regular.ttf",
    "NanumMyeongjo-Bold.ttf",
    "NanumGothic-Regular.ttf",
    "NanumGothic-Bold.ttf",
    "GowunBatang-Regular.ttf",
    "GowunBatang-Bold.ttf",
    "GowunDodum-Regular.ttf",
    "SongMyung-Regular.ttf",
    "GothicA1-Regular.ttf",
    "GothicA1-Bold.ttf",
    "Sunflower-Medium.ttf",
]

OFL_HANDWRITING_FONT_NAMES = [
    "NanumPenScript-Regular.ttf",
    "NanumBrushScript-Regular.ttf",
    "Gaegu-Regular.ttf",
    "Gaegu-Bold.ttf",
    "HiMelody-Regular.ttf",
    "GamjaFlower-Regular.ttf",
    "YeonSung-Regular.ttf",
    "PoorStory-Regular.ttf",
    "SingleDay-Regular.ttf",
    "Dongle-Regular.ttf",
    "Dokdo-Regular.ttf",
    "EastSeaDokdo-Regular.ttf",
    "CuteFont-Regular.ttf",
    "Stylish-Regular.ttf",
]

CSAT_CIRCLED_KOREAN = ["㉠", "㉡", "㉢", "㉣", "㉤", "㉥", "㉦", "㉧", "㉨", "㉩", "㉪", "㉫", "㉬", "㉭"]
CSAT_CIRCLED_ALPHA = ["ⓐ", "ⓑ", "ⓒ", "ⓓ", "ⓔ"]
CSAT_CIRCLED_NUMS = ["①", "②", "③", "④", "⑤", "⑥", "⑦", "⑧", "⑨", "⑩", "⑪", "⑫", "⑬", "⑭", "⑮"]
ROMAN_NUMS = ["Ⅰ", "Ⅱ", "Ⅲ", "Ⅳ", "Ⅴ", "Ⅵ", "Ⅶ", "Ⅷ", "Ⅸ", "Ⅹ"]
BOX_CHECK_SYMBOLS = ["□", "■", "○", "●", "△", "▲", "▼", "◇", "◆", "★", "☆"]
ARROW_MATH_SYMBOLS = ["→", "←", "↑", "↓", "↔", "⇒", "∈", "⊂", "∪", "∩", "√", "∞", "≠", "≈", "°", "′", "″"]
EXT_UNIT_SYMBOLS = ["℃", "㎡", "㎎", "㎏", "‰", "ℓ", "㎠", "㎢", "㎥", "㎍", "㎖", "㎗", "㎉", "₩", "$"]
TECH_PATENT_SYMBOLS = ["±", "×", "÷", "≤", "≥", "℃", "㎡", "㎎", "㎏", "‰", "§", "※", "—", "…", "ㆍ"] + EXT_UNIT_SYMBOLS
BRACKET_PAIRS = [("「", "」"), ("『", "』"), ("【", "】"), ("〔", "〕"), ("〈", "〉"), ("《", "》"), ("{", "}")]

KO_WORDS_NOUN = [
    "대한민국", "관보", "통계청", "기획재정부", "산업통상자원부", "과학기술정보통신부", "행정안전부",
    "위원회", "공고", "고시", "훈령", "예규", "법령", "시행령", "시행규칙", "부칙", "별표", "붙임",
    "합계", "총계", "소계", "비고", "구분", "항목", "단위", "전년대비", "증감률", "매출액",
    "영업이익", "당기순이익", "자산총계", "부채비율", "예산안", "결산", "집행률", "평가점수",
    "보고서", "요약", "분석", "결과", "원인", "대책", "추진계획", "세부사항", "적용범위",
    "인공지능", "신경망", "스파이킹", "메모리", "아키텍처", "데이터베이스", "알고리즘", "보안",
    "암호화", "인증", "토큰", "검증", "불변식", "성능", "지연시간", "처리량", "효율", "정확도",
    "문제", "정답", "해설", "문항", "배점", "보기", "다음", "설명", "옳은", "적절한",
    "의약품", "복용법", "주의사항", "용법용량", "유효기간", "보관방법", "제조번호", "성분함량",
    "시냅스", "커넥톰", "옵틱", "브라우저", "스냅샷", "접근성", "문서", "페이지", "행렬",
    "경제성장률", "물가지수", "고용률", "수출입", "반도체", "클라우드", "서버", "네트워크",
    "사용자", "관리자", "시스템", "설정", "정책", "규정", "절차", "기준", "목표", "현황",
    "서울특별시", "부산광역시", "대전광역시", "인천광역시", "경기도", "세종특별자치시",
    "수도권", "비수도권", "강원특별자치도", "충청남도", "전라북도", "경상남도", "제주특별자치도",
    "제조업", "서비스업", "금융기관", "연구개발", "특허청", "출원번호", "등록일자",
    "한국은행", "금융감독원", "국세청", "조달청", "공정거래위원회", "개인정보보호위원회",
    "소비자물가", "기준금리", "환율", "경상수지", "설비투자", "건설투자", "고용안정",
    "신규채용", "안전관리", "위험평가", "점검결과", "시정조치", "이행여부", "계약금액",
    "자금조달", "지적면적", "편입면적", "소재지", "소유자", "관계인", "소견서", "진단명",
    "주민등록번호", "이비인후과", "정형외과", "신경외과", "내과", "항암화학요법", "모집단", "표준편차",
    "모평균", "신뢰구간", "확률변수", "정규분포", "실시예", "청구항", "도면", "구성요소",
]

KO_WORDS_PREDICATE = [
    "한다", "된다", "있다", "없다", "한다.", "된다.", "바란다.", "검증한다", "보장한다",
    "포함한다", "제외한다", "적용한다", "유지한다", "강화한다", "차단한다", "산출한다",
    "증가했다", "감소했다", "유지했다", "달성했다", "확인되었다", "권장한다", "명시한다",
    "필요하다", "중요하다", "가능하다", "불가능하다", "유효하다", "정확하다",
    "개선한다.", "제출한다.", "공표한다.", "승인되었다.", "검토중이다.", "완료되었다.",
]

KO_PARTICLES = ["은", "는", "이", "가", "을", "를", "의", "에", "에서", "으로", "와", "과", "및", "등"]

TECH_CLINICAL_TOKENS = [
    "ROCm", "SNN-OCR", "CPU", "GPU", "HTML", "API", "JSON", "SQLite", "Rust", "Tauri",
    "Therapy", "Radiation", "Neurosurgery", "Laboratory", "Report", "Serum", "Normal",
    "Positive", "Negative", "mg/mL", "mL", "mg", "kg", "cm", "mm", "pH", "TMZ", "B02.9",
    "Table", "Figure", " Section", "Model", "System", "Control", "Data", "Test", "Result",
]

HANDWRITING_PROSE_SNIPPETS = [
    "봄바람이 불어오는 언덕 위에서 푸른 하늘을 바라보며 편지를 쓴다.",
    "오늘 수업 시간에 배운 역사 기록과 핵심 개념을 공책에 정리하였다.",
    "백성을 가르치는 바른 소리라 하여 훈민정음이라 이름하였다.",
    "조용한 아침 창가로 따뜻한 햇살이 스며들고 새소리가 들려온다.",
    "작은 습관이 모여 큰 변화를 만든다는 사실을 늘 기억하자.",
    "도서관에서 빌려온 책을 읽으며 마음에 남는 문장을 필사했다.",
    "약속 시간보다 십 분 먼저 도착하여 여유롭게 하루를 시작했다.",
    "가을비 내리는 저녁 무렵 따뜻한 차 한 잔과 함께 일기를 적는다.",
    "서로 배려하고 경청하는 태도가 건강한 공동체의 밑거름이 된다.",
    "실험 결과를 꼼꼼히 관찰하고 오차의 원인을 다시 계산해 보았다.",
    "우리말의 아름다운 고유어와 속담을 일상 대화에서 자주 사용하자.",
    "오랜만에 만난 친구와 산책로를 걸으며 지난 이야기를 나누었다.",
]

_FONT_OBJ_CACHE: Dict[Tuple[str, int, int], ImageFont.FreeTypeFont] = {}
_NOTDEF_SIGNATURE_CACHE: Dict[Tuple[str, int], bytes] = {}
_GLYPH_SUPPORT_CACHE: Dict[Tuple[str, int, str], bool] = {}


def _get_font(path: str, idx: int, size: int) -> ImageFont.FreeTypeFont:
    key = (path, idx, size)
    fnt = _FONT_OBJ_CACHE.get(key)
    if fnt is None:
        fnt = ImageFont.truetype(path, size, index=idx)
        _FONT_OBJ_CACHE[key] = fnt
    return fnt


def font_supports_text(font_entry: Tuple[str, int], text: str) -> bool:
    """해당 폰트가 문자열 내 모든 비공백 글리프를 두부(□/.notdef) 없이 지원하는지 검증"""
    path, idx = font_entry
    sig_key = (path, idx)
    if sig_key not in _NOTDEF_SIGNATURE_CACHE:
        probe_font = _get_font(path, idx, 20)
        _NOTDEF_SIGNATURE_CACHE[sig_key] = bytes(probe_font.getmask("\ufffe"))
    notdef_bytes = _NOTDEF_SIGNATURE_CACHE[sig_key]
    probe_font = _get_font(path, idx, 20)

    for ch in text:
        if ch == " ":
            continue
        ck = (path, idx, ch)
        ok = _GLYPH_SUPPORT_CACHE.get(ck)
        if ok is None:
            try:
                mask = probe_font.getmask(ch)
                bb = mask.getbbox()
                raw = bytes(mask)
                ok = (bb is not None) and (len(raw) > 0) and (raw != notdef_bytes)
            except Exception:
                ok = False
            _GLYPH_SUPPORT_CACHE[ck] = ok
        if not ok:
            return False
    return True


def _probe_font_list(paths: List[str]) -> List[Tuple[str, int]]:
    out: List[Tuple[str, int]] = []
    for p in paths:
        if not os.path.exists(p):
            continue
        # .ttc 컬렉션(gulim.ttc: 굴림/굴림체/돋움/돋움체, batang.ttc: 바탕/바탕체/궁서/궁서체) 전 인덱스 해금
        indices = list(range(6)) if p.lower().endswith(".ttc") else [0]
        for idx in indices:
            try:
                fnt = _get_font(p, idx, 22)
                if bytes(fnt.getmask("가")) != bytes(fnt.getmask("\ufffe")):
                    out.append((p, idx))
            except Exception:
                continue
    return out


def discover_font_pools() -> Tuple[List[Tuple[str, int]], List[Tuple[str, int]]]:
    """(인쇄체 폰트 풀, 실제 손글씨·궁체 서체 풀) 분리 탐색"""
    ofl_print_paths = [os.path.join(OFL_FONTS_DIR, fn) for fn in OFL_PRINT_FONT_NAMES]
    ofl_hand_paths = [os.path.join(OFL_FONTS_DIR, fn) for fn in OFL_HANDWRITING_FONT_NAMES]

    print_fonts = _probe_font_list(SYSTEM_PRINT_FONT_CANDIDATES + ofl_print_paths)
    hand_fonts = _probe_font_list(ofl_hand_paths)

    # batang.ttc 내 궁서/궁서체(index 2, 3)는 전통 붓글씨/서간체 손글씨(국립한글박물관 스타일) 커버리지에 추가
    batang_path = r"C:\Windows\Fonts\batang.ttc"
    if os.path.exists(batang_path):
        for gung_idx in (2, 3):
            if (batang_path, gung_idx) in print_fonts and (batang_path, gung_idx) not in hand_fonts:
                hand_fonts.append((batang_path, gung_idx))

    if not print_fonts:
        for p in glob.glob(r"C:\Windows\Fonts\*.*"):
            if any(k in os.path.basename(p).lower() for k in ("malgun", "gulim", "batang", "nanum", "noto")):
                print_fonts.extend(_probe_font_list([p]))
    if not print_fonts:
        raise RuntimeError("시스템에서 한국어 인쇄 폰트를 찾을 수 없습니다.")
    if not hand_fonts:
        hand_fonts = list(print_fonts)
    return print_fonts, hand_fonts


def discover_korean_fonts(min_size: int = 16, max_size: int = 30) -> List[Tuple[str, int]]:
    """하위 호환용 통합 한국어 폰트 목록 반환"""
    p_fonts, h_fonts = discover_font_pools()
    return p_fonts + h_fonts


def build_random_ko_syllable(rng: random.Random, vocab: Dict) -> str:
    """초성 19 x 중성 21 x 종성 28 전체 조합 커버리지 보장을 위한 임의 음절 생성"""
    c = rng.randrange(0, 19)
    v = rng.randrange(0, 21)
    f = rng.randrange(1, 28) if rng.random() < 0.55 else 0
    return chr(0xAC00 + (c * 21 + v) * 28 + f)


def sample_document_line(rng: random.Random, vocab: Dict, split: str = "train", style: str = "print") -> str:
    """다양한 도메인(표·수능·의학·관보·특허·일상 손글씨·희귀 음절) 균형 라인 생성"""
    other_chars = vocab["otherChars"]

    if style == "handwriting" and rng.random() < 0.55:
        r_hw = rng.random()
        if r_hw < 0.50:
            base = rng.choice(HANDWRITING_PROSE_SNIPPETS)
            words = base.split()
            if len(words) > 5 and rng.random() < 0.6:
                s = rng.randint(0, len(words) - 4)
                e = min(len(words), s + rng.randint(3, 6))
                return " ".join(words[s:e])
            return base
        elif r_hw < 0.80:
            n1 = rng.choice(KO_WORDS_NOUN)
            p1 = rng.choice(KO_PARTICLES)
            n2 = rng.choice(KO_WORDS_NOUN)
            pred = rng.choice(KO_WORDS_PREDICATE)
            return f"{n1}{p1} {n2} {pred}"
        else:
            y = rng.randint(1995, 2026)
            m = rng.randint(1, 12)
            d = rng.randint(1, 28)
            return f"{y}년 {m}월 {d}일 {rng.choice(KO_WORDS_NOUN)} 기록"

    mode = rng.random()
    if mode < 0.20:
        # 1) 표 헤더 / 회계 금액 / 통계 수치 셀
        kind = rng.random()
        if kind < 0.34:
            return rng.choice([
                "구분", "합계", "총계", "소계", "비고", "전년대비", "품목명", "단가", "수량", "증감(%)",
                "항목", "성명", "진료과", "진단명", "소유자", "소재지", "지번", "소견서", "자금조달",
            ])
        elif kind < 0.68:
            num = rng.randint(1, 9_999_999)
            unit = rng.choice(["원", "건", "명", "개", "%", "천원", "백만원", "세", "점", ""])
            sep = f"{num:,}" if rng.random() < 0.65 else str(num)
            return f"{sep}{unit}"
        else:
            val = rng.uniform(0.1, 99.9)
            sign = rng.choice(["+", "-", "±", ""])
            return f"{sign}{val:.2f}%"

    elif mode < 0.36:
        # 2) 수능·학술·공문서 기호(원문자·로마자·체크박스·집합/부등호·화살표·<보기>) 스타일
        sym_kind = rng.random()
        if sym_kind < 0.36:
            k_mark = rng.choice(CSAT_CIRCLED_KOREAN)
            a_mark = rng.choice(CSAT_CIRCLED_ALPHA)
            n_mark = rng.choice(CSAT_CIRCLED_NUMS)
            w1 = rng.choice(KO_WORDS_NOUN)
            w2 = rng.choice(KO_WORDS_NOUN)
            return rng.choice([
                f"{n_mark} {k_mark}, {a_mark}  {rng.choice(CSAT_CIRCLED_NUMS[:5])} {w1}",
                f"<보기> {k_mark} {w1}은 {w2}와 같다.",
                f"{rng.choice(ROMAN_NUMS)}. {w1} → {w2} 추진 현황 [{rng.choice([2, 3, 4])}점]",
                f"{rng.choice(BOX_CHECK_SYMBOLS)} {w1}: ₩{rng.randint(10, 990):,},000 ($120)",
            ])
        elif sym_kind < 0.72:
            a = rng.randint(1, 9)
            b = rng.randint(10, 40)
            m_sym = rng.choice(ARROW_MATH_SYMBOLS)
            return rng.choice([
                f"신뢰구간이 {a}.2 ≤ m ≤ {b}.5 이다. [{rng.choice([3, 4])}점]",
                f"집합 A {m_sym} B 에서 √{b} ≠ {a} 이 성립한다.",
                f"확률변수 X가 정규분포 N({b}, {a})을 따를 때 P(X ≥ {b})의 값은?",
            ])
        else:
            lb, rb = rng.choice(BRACKET_PAIRS)
            n1 = rng.choice(KO_WORDS_NOUN)
            n2 = rng.choice(KO_WORDS_NOUN)
            return f"{rng.choice(CSAT_CIRCLED_NUMS)} {lb}{n1}{rb} {n2} 및 {rng.choice(KO_WORDS_PREDICATE)}"

    elif mode < 0.52:
        # 3) 의학·제약·기술 영한 혼용 + 확장 단위기호 라인
        en1 = rng.choice(TECH_CLINICAL_TOKENS)
        en2 = rng.choice(TECH_CLINICAL_TOKENS)
        n1 = rng.choice(KO_WORDS_NOUN)
        if rng.random() < 0.50:
            unit = rng.choice(EXT_UNIT_SYMBOLS + ["mg", "mL", "%"])
            return f"[{rng.randint(1, 450):04d}] {n1} {en1} {rng.randint(1, 250)}{unit}"
        return f"{n1} ({en1} | {en2}) {rng.choice(KO_WORDS_PREDICATE)}"

    elif mode < 0.76:
        # 4) 관보·KDI 보고서·특허·법령 자연어 문장
        n1 = rng.choice(KO_WORDS_NOUN)
        p1 = rng.choice(KO_PARTICLES)
        n2 = rng.choice(KO_WORDS_NOUN)
        p2 = rng.choice(["의", "을", "를", "에서", "에", ""])
        pred = rng.choice(KO_WORDS_PREDICATE)
        if rng.random() < 0.32:
            head_prefix = rng.choice(["가.", "나.", "다.", "1.", "2.", "(1)", "(2)", "제1조", "제24조", "□", "○", "■"])
            return f"{head_prefix} {n1}{p1} {n2}{p2} {pred}"
        return f"{n1}{p1} {n2}{p2} {pred}"

    elif mode < 0.88:
        # 5) 일상·문학·역사 산문 구절
        base = rng.choice(HANDWRITING_PROSE_SNIPPETS)
        words = base.split()
        if len(words) > 5:
            s = rng.randint(0, len(words) - 4)
            return " ".join(words[s : s + 4])
        return base

    else:
        # 6) 전 11,172 한글 음절 + 영숫자 + 특수기호 균등 커버리지 라인
        chunks = []
        target_chars = rng.randint(4, 13)
        for _ in range(target_chars):
            r = rng.random()
            if r < 0.65:
                chunks.append(build_random_ko_syllable(rng, vocab))
            elif r < 0.88:
                ch = rng.choice(other_chars.strip())
                chunks.append(ch)
            else:
                chunks.append(" ")
        text = " ".join("".join(chunks).split())
        return text if text else rng.choice(KO_WORDS_NOUN)


def _elastic_warp_np(arr_f: np.ndarray, rng: random.Random, strong: bool = False) -> np.ndarray:
    """순수 numpy 빌리니어 샘플링 기반 자연스러운 탄성 필기 왜곡"""
    h, w = arr_f.shape
    if h < 4 or w < 4:
        return arr_f
    amp_x = rng.uniform(0.6, 1.45) if strong else rng.uniform(0.35, 0.95)
    amp_y = rng.uniform(0.5, 1.25) if strong else rng.uniform(0.35, 0.85)
    fx1, fy1 = rng.uniform(0.05, 0.14), rng.uniform(0.09, 0.20)
    phx, phy = rng.uniform(0.0, 6.28), rng.uniform(0.0, 6.28)

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    dx = amp_x * np.sin(yy * fy1 + phx)
    dy = amp_y * np.sin(xx * fx1 + phy)

    sx = np.clip(xx + dx, 0.0, w - 1.001)
    sy = np.clip(yy + dy, 0.0, h - 1.001)
    x0 = np.floor(sx).astype(np.int32)
    y0 = np.floor(sy).astype(np.int32)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    wx = sx - x0
    wy = sy - y0

    return (
        (1.0 - wx) * (1.0 - wy) * arr_f[y0, x0]
        + wx * (1.0 - wy) * arr_f[y0, x1]
        + (1.0 - wx) * wy * arr_f[y1, x0]
        + wx * wy * arr_f[y1, x1]
    )


def render_handwriting_line_u8(
    text: str,
    font_entry: Tuple[str, int],
    font_size: int,
    rng: random.Random,
    augment: bool = True,
) -> np.ndarray:
    """OFL 실제 한국어 손글씨 폰트 + 글자별 베이스라인 흔들림·기울기·펜/붓 농도·한지 배경 시뮬레이션"""
    font_path, font_idx = font_entry
    base_size = max(18, font_size)
    # Rust crop_line_with_margin 의 배경 대비 정규화 이후 분포(흰 배경 + 연필/붓/볼펜 농도)와 일치
    bg_val = rng.randint(225, 255) if augment else 255
    fg_val = rng.randint(8, 88) if augment else 24

    pad_x = rng.randint(7, 14) if augment else 9
    pad_y = rng.randint(4, 9) if augment else 6
    est_w = max(96, int(len(text) * base_size * 1.15) + pad_x * 4)
    est_h = base_size + pad_y * 2 + 10

    canvas = Image.new("L", (est_w, est_h), color=bg_val)
    draw = ImageDraw.Draw(canvas)

    # 실사 줄노트/양식지 가로 배경선 시뮬레이션 (공책 가로줄을 'ㅡ'/'—'로 오인식하는 현상 방지)
    if augment and rng.random() < 0.32:
        rule_gray = max(165, bg_val - rng.randint(18, 48))
        rule_y = est_h - pad_y - rng.randint(0, 4)
        draw.line([(0, rule_y), (est_w, rule_y)], fill=rule_gray, width=1)
        if rng.random() < 0.35:
            top_rule_y = max(1, pad_y - rng.randint(0, 3))
            draw.line([(0, top_rule_y), (est_w, top_rule_y)], fill=rule_gray, width=1)

    x_cur = float(pad_x)
    base_y = pad_y + 3
    shear = rng.uniform(-0.26, 0.22) if augment else rng.uniform(-0.08, 0.08)
    char_gap_bias = rng.uniform(-1.5, 3.2) if augment else 0.5
    use_bold_stroke = augment and (rng.random() < 0.28)

    max_x_used = pad_x + 12
    for ch in text:
        if ch == " ":
            x_cur += base_size * rng.uniform(0.28, 0.62)
            continue
        c_size = max(14, int(round(base_size * (rng.uniform(0.86, 1.16) if augment else 1.0))))
        fnt = _get_font(font_path, font_idx, c_size)
        bb = draw.textbbox((0, 0), ch, font=fnt)
        cw = max(4, bb[2] - bb[0])
        dy = rng.randint(-4, 4) if augment else rng.randint(-1, 1)
        if int(x_cur) + cw + pad_x >= est_w:
            break
        local_fg = max(0, min(155, fg_val + (rng.randint(-15, 22) if augment else 0)))
        stroke_w = 1 if (use_bold_stroke and rng.random() < 0.65) else 0
        draw.text(
            (int(round(x_cur)) - bb[0], base_y + dy - bb[1]),
            ch,
            fill=local_fg,
            font=fnt,
            stroke_width=stroke_w,
        )
        x_cur += max(3.0, cw + char_gap_bias + (rng.uniform(-1.4, 2.8) if augment else 0.0))
        max_x_used = max(max_x_used, int(round(x_cur)) + pad_x)

    crop_w = min(est_w, max_x_used)
    img = canvas.crop((0, 0, crop_w, est_h))

    img = img.transform(
        (crop_w, est_h),
        Image.Transform.AFFINE,
        (1.0, shear, -shear * (est_h * 0.5), 0.0, 1.0, 0.0),
        resample=Image.Resampling.BILINEAR,
        fillcolor=bg_val,
    )
    if augment and rng.random() < 0.30:
        img = img.rotate(rng.uniform(-2.6, 2.6), resample=Image.Resampling.BILINEAR, expand=False, fillcolor=bg_val)

    scale = 32.0 / float(est_h)
    aspect_jitter = rng.uniform(0.82, 1.15) if augment else 1.0
    raw_w = max(16, min(512, int(round(crop_w * scale * aspect_jitter))))
    arr_f = np.asarray(img.resize((raw_w, 32), Image.Resampling.BILINEAR), dtype=np.float32)
    if augment:
        arr_f = _elastic_warp_np(arr_f, rng, strong=(rng.random() < 0.50))
        if rng.random() < 0.45:
            s0, s1 = rng.uniform(0.80, 0.96), rng.uniform(0.88, 1.00)
            arr_f = arr_f * np.linspace(s0, s1, raw_w, dtype=np.float32)[None, :]
        if rng.random() < 0.45:
            arr_f = arr_f + np.random.normal(0.0, rng.uniform(2.0, 9.5), size=arr_f.shape).astype(np.float32)

    arr = np.clip(arr_f, 0.0, 255.0).astype(np.uint8)
    pad_w = ((raw_w + 3) // 4) * 4
    if pad_w != raw_w:
        padded = np.full((32, pad_w), 255, dtype=np.uint8)
        padded[:, :raw_w] = arr
        return padded
    return arr


def render_line_image_u8(
    text: str,
    font_entry: Tuple[str, int],
    font_size: int,
    rng: random.Random,
    augment: bool = True,
) -> np.ndarray:
    """인쇄·스캔·관보 장평압축·표 테두리 간섭 한국어 라인 이미지를 uint8 [32, W<=512] 규격으로 렌더링"""
    font_path, font_idx = font_entry
    font = _get_font(font_path, font_idx, font_size)

    dummy = Image.new("L", (1400, 80), color=255)
    draw_d = ImageDraw.Draw(dummy)
    bbox = draw_d.textbbox((0, 0), text, font=font)
    tw = max(8, bbox[2] - bbox[0])
    th = max(8, bbox[3] - bbox[1])

    pad_x = rng.randint(3, 12) if augment else 8
    pad_y = rng.randint(2, 8) if augment else 5
    canvas_w = tw + pad_x * 2
    canvas_h = th + pad_y * 2

    bg_val = rng.randint(226, 255) if augment else 255
    fg_val = rng.randint(0, 72) if augment else 0

    img = Image.new("L", (canvas_w, canvas_h), color=bg_val)
    draw = ImageDraw.Draw(img)
    draw.text((pad_x - bbox[0], pad_y - bbox[1]), text, fill=fg_val, font=font)

    # 표 셀 크롭 시 가장자리에 남는 1~2px 표 테두리 잔재 시뮬레이션
    if augment and rng.random() < 0.24:
        border_gray = rng.randint(20, 140)
        if rng.random() < 0.5:
            draw.line([(0, 0), (canvas_w - 1, 0)], fill=border_gray, width=1)
        if rng.random() < 0.5:
            draw.line([(0, canvas_h - 1), (canvas_w - 1, canvas_h - 1)], fill=border_gray, width=1)
        if rng.random() < 0.35:
            draw.line([(0, 0), (0, canvas_h - 1)], fill=border_gray, width=1)
        if rng.random() < 0.35:
            draw.line([(canvas_w - 1, 0), (canvas_w - 1, canvas_h - 1)], fill=border_gray, width=1)

    if augment:
        if rng.random() < 0.25:
            angle = rng.uniform(-1.8, 1.8)
            img = img.rotate(angle, resample=Image.Resampling.BILINEAR, expand=False, fillcolor=bg_val)
        if rng.random() < 0.26:
            dpi_scale = rng.uniform(0.58, 0.86)
            lw = max(8, int(round(canvas_w * dpi_scale)))
            lh = max(8, int(round(canvas_h * dpi_scale)))
            img = img.resize((lw, lh), Image.Resampling.BILINEAR).resize(
                (canvas_w, canvas_h), Image.Resampling.BILINEAR
            )
        if rng.random() < 0.20:
            img = img.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.3, 0.8)))

    scale = 32.0 / float(canvas_h)
    # 한국 공문서·통계청 표(kostat_wide)·관보의 장평 압축(70%~92%) 시뮬레이션
    condense = rng.uniform(0.70, 0.94) if (augment and rng.random() < 0.28) else 1.0
    raw_w = max(16, min(512, int(round(canvas_w * scale * condense))))
    resized = img.resize((raw_w, 32), Image.Resampling.BILINEAR)
    arr = np.asarray(resized, dtype=np.uint8)

    if augment:
        arr_f = arr.astype(np.float32)
        if rng.random() < 0.25:
            gamma = rng.uniform(0.75, 1.35)
            arr_f = np.clip((arr_f / 255.0) ** gamma * 255.0, 0.0, 255.0)
        if rng.random() < 0.30:
            s0 = rng.uniform(0.78, 0.96)
            s1 = rng.uniform(0.88, 1.00)
            if rng.random() < 0.5:
                grad = np.linspace(s0, s1, raw_w, dtype=np.float32)[None, :]
            else:
                grad = np.linspace(s0, s1, 32, dtype=np.float32)[:, None]
            arr_f = arr_f * grad
        if rng.random() < 0.45:
            sigma = rng.uniform(2.0, 9.0)
            np_noise = np.random.normal(0.0, sigma, size=arr_f.shape).astype(np.float32)
            arr_f = arr_f + np_noise
        arr = np.clip(arr_f, 0.0, 255.0).astype(np.uint8)

    pad_w = ((raw_w + 3) // 4) * 4
    if pad_w != raw_w:
        padded = np.full((32, pad_w), 255, dtype=np.uint8)
        padded[:, :raw_w] = arr
        return padded
    return arr
