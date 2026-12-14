"""
공식 KoOCR-Bench v2.0c (schift-io/koocr-bench-v2) 877 공개 페이지 추론 실행기
- 순수 Rust 네이티브 SNN-OCR DLL (synapse_snn_ocr.dll + synapse_ko_snn_v1.snnbin, 5.27 MB, CPU 단독)
- 외부 API 호출 0회, 공식 scorer/koocr_score_v13r.py 호환 JSONL 출력 생성
"""

import concurrent.futures
import ctypes
import html
import json
import os
import re
import time
import unicodedata
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageOps

RUST_DLL_PATH = r"D:\synapse\optic\native-ocr\target\release\synapse_snn_ocr.dll"
WEIGHTS_PATH = r"D:\synapse\optic\native-ocr\weights\synapse_ko_snn_v1.snnbin"
BENCH_DIR = r"C:\Users\minse\.gemini\antigravity\scratch\koocr-bench-v2"
MANIFEST_PATH = os.path.join(BENCH_DIR, "manifest.jsonl")
PREDS_OUT_PATH = os.path.join(BENCH_DIR, "preds_synapse_snn.jsonl")
STATS_OUT_PATH = r"D:\synapse\optic\benchmarks\official_koocr_v2_infer_stats.json"

MAX_SIDE_PX = 2560
MAX_WORKERS = min(8, os.cpu_count() or 4)

_FOREIGN_SCRIPT_RE = re.compile(
    r"[\u3040-\u309F\u30A0-\u30FF\u31F0-\u31FF\uFF65-\uFF9F\u0400-\u04FF\u0500-\u052F\u0600-\u06FF\u0900-\u097F\u0E00-\u0E7F]+"
)
_CONTROL_CHARS_RE = re.compile(r"[\u0000-\u0008\u000B\u000C\u000E-\u001F\u007F\uFFFD]")
_MULTI_SPACE_RE = re.compile(r"[ \t]{2,}")

_WORKER_LIB = None
_WORKER_WEIGHTS_BYTES: Optional[bytes] = None


def _normalize_preserving_symbols(raw_text: str) -> str:
    """원문자(㉠~㉤, ⓐ~ⓔ, ①~⑩)와 단위 기호는 유지하고 전각 영숫자·문장부호만 반각으로 변환"""
    nfc = unicodedata.normalize("NFC", raw_text)
    out_chars: List[str] = []
    for ch in nfc:
        code = ord(ch)
        if code == 0x3000:
            out_chars.append(" ")
        elif 0xFF01 <= code <= 0xFF5E:
            out_chars.append(chr(code - 0xFEE0))
        else:
            out_chars.append(ch)
    return "".join(out_chars)


def apply_foreign_script_guard(raw_text: str) -> Tuple[str, int]:
    """원문자 보존 NFC 정규화 및 비정상 외국어(가나/키릴/아랍 등) 환각 제거"""
    if not raw_text:
        return "", 0
    normalized = _CONTROL_CHARS_RE.sub("", _normalize_preserving_symbols(raw_text))
    removed_count = 0

    def _repl(match: re.Match) -> str:
        nonlocal removed_count
        removed_count += len(match.group(0))
        return ""

    normalized = _FOREIGN_SCRIPT_RE.sub(_repl, normalized)
    cleaned = _MULTI_SPACE_RE.sub(" ", normalized).strip()
    return cleaned, removed_count


def escape_html_text(raw: str) -> str:
    return html.escape(raw, quote=True)


def serialize_table_to_html(table: Dict[str, Any], border: int = 1) -> str:
    """병합 셀(rowspan/colspan) 보존 정식 HTML <table> 직렬화"""
    cells = table.get("cells") or []
    if not cells:
        return ""

    rows_map: Dict[int, List[Dict[str, Any]]] = {}
    for cell in cells:
        r = int(cell.get("row", 0))
        rows_map.setdefault(r, []).append(cell)

    thead_rows: List[str] = []
    tbody_rows: List[str] = []

    for r_idx in sorted(rows_map.keys()):
        row_cells = sorted(rows_map[r_idx], key=lambda c: int(c.get("col", 0)))
        is_header_row = all(bool(c.get("isHeader", False)) for c in row_cells)
        cell_parts: List[str] = []
        for cell in row_cells:
            tag = "th" if cell.get("isHeader", False) else "td"
            attrs: List[str] = []
            rs = int(cell.get("rowspan", 1))
            cs = int(cell.get("colspan", 1))
            if rs > 1:
                attrs.append(f'rowspan="{rs}"')
            if cs > 1:
                attrs.append(f'colspan="{cs}"')
            attr_str = (" " + " ".join(attrs)) if attrs else ""
            txt, _ = apply_foreign_script_guard(str(cell.get("text", "")))
            cell_parts.append(f"<{tag}{attr_str}>{escape_html_text(txt)}</{tag}>")
        tr = f"<tr>{''.join(cell_parts)}</tr>"
        if is_header_row and r_idx == 0:
            thead_rows.append(tr)
        else:
            tbody_rows.append(tr)

    parts = [f'<table border="{border}">']
    if thead_rows:
        parts.append(f"<thead>{''.join(thead_rows)}</thead>")
    if tbody_rows:
        parts.append(f"<tbody>{''.join(tbody_rows)}</tbody>")
    parts.append("</table>")
    return "".join(parts)


def _worker_init():
    global _WORKER_LIB, _WORKER_WEIGHTS_BYTES
    lib = ctypes.CDLL(RUST_DLL_PATH)
    lib.snn_ocr_recognize_page.argtypes = [
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_uint32,
        ctypes.c_uint32,
    ]
    lib.snn_ocr_recognize_page.restype = ctypes.c_void_p
    lib.snn_ocr_free_string.argtypes = [ctypes.c_void_p]
    _WORKER_LIB = lib
    _WORKER_WEIGHTS_BYTES = WEIGHTS_PATH.encode("utf-8")


def _process_page(task: Tuple[int, str, str, str]) -> Dict[str, Any]:
    idx, page_id, slice_name, rel_image_path = task
    t0 = time.perf_counter()
    img_path = os.path.join(BENCH_DIR, rel_image_path)
    try:
        with Image.open(img_path) as im:
            im = ImageOps.exif_transpose(im)
            gray = im.convert("L")
            w, h = gray.size
            max_dim = max(w, h)
            if max_dim > MAX_SIDE_PX:
                scale = MAX_SIDE_PX / float(max_dim)
                nw = max(16, int(round(w * scale)))
                nh = max(16, int(round(h * scale)))
                gray = gray.resize((nw, nh), Image.Resampling.BILINEAR)
                w, h = nw, nh
            arr = np.ascontiguousarray(np.asarray(gray, dtype=np.uint8))

        ptr = _WORKER_LIB.snn_ocr_recognize_page(
            _WORKER_WEIGHTS_BYTES,
            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            ctypes.c_uint32(w),
            ctypes.c_uint32(h),
        )
        try:
            raw_json = ctypes.cast(ptr, ctypes.c_char_p).value.decode("utf-8")
        finally:
            _WORKER_LIB.snn_ocr_free_string(ptr)

        parsed = json.loads(raw_json)
        if not parsed.get("ok"):
            raise RuntimeError(parsed.get("error", "알 수 없는 네이티브 OCR 오류"))

        tables = parsed.get("tables") or []
        tables_html = [serialize_table_to_html(tbl, border=1) for tbl in tables]

        chunks: List[str] = []
        foreign_removed = 0
        for tbl in tables:
            for cell in tbl.get("cells") or []:
                _, rcnt = apply_foreign_script_guard(str(cell.get("text", "")))
                foreign_removed += rcnt

        for blk in parsed.get("blocks") or []:
            tbl_idx = blk.get("tableIndex")
            if tbl_idx is not None:
                if 0 <= int(tbl_idx) < len(tables_html):
                    t_html = tables_html[int(tbl_idx)]
                    if t_html:
                        chunks.append(t_html)
                continue
            txt, rcnt = apply_foreign_script_guard(str(blk.get("text", "")))
            foreign_removed += rcnt
            if not txt:
                continue
            kind = blk.get("kind", "p")
            if kind == "h1":
                chunks.append(f"# {txt}")
            elif kind == "h2":
                chunks.append(f"## {txt}")
            else:
                chunks.append(txt)

        full_text = "\n\n".join(chunks)
        retina = parsed.get("retina") or {}
        return {
            "idx": idx,
            "id": page_id,
            "slice": slice_name,
            "ok": True,
            "text": full_text,
            "elapsedSec": time.perf_counter() - t0,
            "tileSparsity": float(retina.get("tileSparsity", 0.0)),
            "foreignRemoved": foreign_removed,
        }
    except Exception as e:
        return {
            "idx": idx,
            "id": page_id,
            "slice": slice_name,
            "ok": False,
            "error": str(e),
            "text": "",
            "elapsedSec": time.perf_counter() - t0,
            "tileSparsity": 0.0,
            "foreignRemoved": 0,
        }


def main():
    if not os.path.exists(MANIFEST_PATH):
        raise FileNotFoundError(f"공식 manifest.jsonl을 찾을 수 없습니다: {MANIFEST_PATH}")
    if not os.path.exists(RUST_DLL_PATH):
        raise FileNotFoundError(f"Rust 릴리즈 DLL을 찾을 수 없습니다: {RUST_DLL_PATH}")
    if not os.path.exists(WEIGHTS_PATH):
        raise FileNotFoundError(f".snnbin 가중치를 찾을 수 없습니다: {WEIGHTS_PATH}")

    tasks: List[Tuple[int, str, str, str]] = []
    with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if not line.strip():
                continue
            row = json.loads(line)
            tasks.append((i, row["id"], row.get("slice", "unknown"), row["image"]))

    total = len(tasks)
    print(f"[KoOCR-Bench v2] 877/총 {total}페이지 추론 시작 (workers={MAX_WORKERS}, weights={os.path.getsize(WEIGHTS_PATH)/(1024*1024):.2f}MB)...", flush=True)

    t_start = time.perf_counter()
    results: List[Optional[Dict[str, Any]]] = [None] * total
    done_cnt = 0

    with concurrent.futures.ProcessPoolExecutor(max_workers=MAX_WORKERS, initializer=_worker_init) as ex:
        for res in ex.map(_process_page, tasks, chunksize=4):
            results[res["idx"]] = res
            done_cnt += 1
            if done_cnt % 100 == 0 or done_cnt == total:
                elapsed = time.perf_counter() - t_start
                print(f"  진행 {done_cnt}/{total} ({elapsed:.1f}s, {elapsed/done_cnt:.2f}s/page)", flush=True)

    total_sec = time.perf_counter() - t_start
    errors = []
    tile_sparsities: List[float] = []
    foreign_total = 0

    with open(PREDS_OUT_PATH, "w", encoding="utf-8") as out_f:
        for r in results:
            assert r is not None
            if not r["ok"]:
                errors.append({"id": r["id"], "slice": r["slice"], "error": r.get("error")})
            else:
                tile_sparsities.append(r["tileSparsity"])
                foreign_total += int(r["foreignRemoved"])
            out_f.write(json.dumps({"id": r["id"], "text": r["text"]}, ensure_ascii=False) + "\n")

    stats = {
        "totalPages": total,
        "errorCount": len(errors),
        "errorsSample": errors[:10],
        "wallClockSec": round(total_sec, 2),
        "meanWallSecPerPage": round(total_sec / max(1, total), 4),
        "meanSingleThreadSecPerPage": round(sum(r["elapsedSec"] for r in results if r) / max(1, total), 4),
        "meanTileSparsity": round(sum(tile_sparsities) / max(1, len(tile_sparsities)), 4),
        "totalForeignRemoved": foreign_total,
        "predsPath": PREDS_OUT_PATH,
    }
    with open(STATS_OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    print(json.dumps(stats, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
