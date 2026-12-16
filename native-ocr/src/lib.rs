//! Synapse SNN-OCR C ABI 브리지 (Bun FFI 연동)
//! - Stage 1: Retina InkCoder 여백 타일 프루닝
//! - Stage 2A/2B: V1 표 격자 복원 & XY-Cut++ 다단 읽기 순서 분류
//! - Stage 3: T=4 Spike-Driven Transformer + 한글 자모 CTC 인식

pub mod column_splitter;
pub mod config;
pub mod dewarp_grid;
pub mod image_filters;
pub mod jamo_automata;
pub mod pdf_vector_table;
pub mod retina_inkcoder;
pub mod sdsa_recognizer;
pub mod snn_2d_detector;
pub mod snn_integer_alif;
pub mod snn_math_symbol;
pub mod snn_mulfree_engine;
pub mod snn_q12_cortex;
pub mod snn_v2_quant_loader;
pub mod snn_zero_fp32;
pub mod v1_table_grid;
pub mod xy_reading_order;

use std::ffi::{CStr, CString};
use std::fmt::Write as _;
use std::os::raw::c_char;
use std::slice;
use std::time::Instant;

use config::{
    DEFAULT_TIME_STEPS, DESKTOP_DEFAULT_MAX_THREADS, LINE_CROP_INK_THRESHOLD,
    LINE_CROP_MIN_PAD_X, LINE_CROP_MIN_PAD_Y, LINE_CROP_PAD_X_RATIO, LINE_CROP_PAD_Y_RATIO,
    MATH_FEAT_DIM, MAX_IMAGE_DIM, MAX_IMAGE_PIXELS, OTHER_CHARS, OTHER_OFFSET, RETINA_LOCAL_BG_MIN,
    RPI_DEFAULT_MAX_THREADS,
};
use retina_inkcoder::encode_retina_spikes;
use sdsa_recognizer::SnnOcrModel;
use snn_2d_detector::{detect_text_lines_snn_2d, Snn2DDetectorWeights};
use snn_integer_alif::Packed8StateMxMatrix;
use v1_table_grid::{detect_tables, BBox};
use xy_reading_order::{analyze_reading_order, BlockKind, LayoutBlock};

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn to_c_string_ptr(s: String) -> *mut c_char {
    let sanitized = s.replace('\0', "");
    match CString::new(sanitized) {
        Ok(cs) => cs.into_raw(),
        Err(_) => CString::new("{\"ok\":false,\"error\":\"CString 직렬화 실패\"}")
            .unwrap()
            .into_raw(),
    }
}

fn err_json(msg: &str) -> *mut c_char {
    to_c_string_ptr(format!("{{\"ok\":false,\"error\":{}}}", json_escape(msg)))
}

unsafe fn validate_image_ptr<'a>(
    pixels: *const u8,
    width: u32,
    height: u32,
) -> Result<(&'a [u8], usize, usize), String> {
    if pixels.is_null() {
        return Err("이미지 픽셀 포인터가 null입니다.".to_string());
    }
    let w = width as usize;
    let h = height as usize;
    if w == 0 || h == 0 || w > MAX_IMAGE_DIM || h > MAX_IMAGE_DIM {
        return Err(format!("유효하지 않은 이미지 크기입니다: {w}x{h}"));
    }
    let total = w
        .checked_mul(h)
        .ok_or_else(|| "이미지 크기 곱셈 오버플로가 발생했습니다.".to_string())?;
    if total > MAX_IMAGE_PIXELS {
        return Err("이미지 총 픽셀 수가 허용 상한을 초과했습니다.".to_string());
    }
    let buf = unsafe { slice::from_raw_parts(pixels, total) };
    Ok((buf, w, h))
}

fn crop_grayscale(pixels: &[u8], img_w: usize, img_h: usize, bbox: BBox) -> (Vec<u8>, usize, usize) {
    let x0 = bbox.x.min(img_w);
    let y0 = bbox.y.min(img_h);
    let x1 = (bbox.x + bbox.width).min(img_w);
    let y1 = (bbox.y + bbox.height).min(img_h);
    let cw = x1.saturating_sub(x0);
    let ch = y1.saturating_sub(y0);
    if cw == 0 || ch == 0 {
        return (Vec::new(), 0, 0);
    }
    let mut out = Vec::with_capacity(cw * ch);
    for y in y0..y1 {
        let off = y * img_w;
        out.extend_from_slice(&pixels[off + x0..off + x1]);
    }
    (out, cw, ch)
}

/// 표 셀 크롭 내부에 남은 점선·실선 잔재를 배경색으로 지워 문자 인식 왜곡 방지
fn scrub_cell_dashed_rules(buf: &mut [u8], cw: usize, ch: usize) {
    if cw < 12 || ch < 6 || buf.len() < cw * ch {
        return;
    }
    let corners = [
        buf[0],
        buf[cw - 1],
        buf[(ch - 1) * cw],
        buf[(ch - 1) * cw + (cw - 1)],
    ];
    let bg_val = (*corners.iter().max().unwrap_or(&255)).clamp(RETINA_LOCAL_BG_MIN, 255);
    let dark_thr = bg_val.saturating_sub(30);

    let row_dark_ratio = |y: usize| -> (f32, usize) {
        let row = &buf[y * cw..(y + 1) * cw];
        let mut dark = 0usize;
        let mut trans = 0usize;
        let mut prev_dark = row[0] < dark_thr;
        for &px in row {
            let is_d = px < dark_thr;
            if is_d {
                dark += 1;
            }
            if is_d != prev_dark {
                trans += 1;
                prev_dark = is_d;
            }
        }
        (dark as f32 / cw as f32, trans)
    };

    let mut clear_rows = Vec::new();
    for y in 0..ch {
        let (ratio, trans) = row_dark_ratio(y);
        let looks_like_rule = ratio >= 0.45 || (ratio >= 0.25 && trans >= 8);
        if !looks_like_rule {
            continue;
        }
        let up_clear = y < 2 || row_dark_ratio(y - 2).0 < 0.10;
        let dn_clear = y + 2 >= ch || row_dark_ratio(y + 2).0 < 0.10;
        if up_clear && dn_clear {
            clear_rows.push(y);
        }
    }

    let mut erase_mask = vec![false; ch];
    for y in clear_rows {
        erase_mask[y] = true;
        if y > 0 && row_dark_ratio(y - 1).0 >= 0.20 {
            erase_mask[y - 1] = true;
        }
        if y + 1 < ch && row_dark_ratio(y + 1).0 >= 0.20 {
            erase_mask[y + 1] = true;
        }
    }
    for (y, &do_erase) in erase_mask.iter().enumerate() {
        if do_erase {
            buf[y * cw..(y + 1) * cw].fill(bg_val);
        }
    }
}

/// 표 셀 내부 전용 다줄 수평 라인 분할기 (셀 내부의 자간 넓은 제목이 세로 컬럼으로 쪼개지는 현상 방지)
fn extract_cell_line_bboxes(cell_retina: &retina_inkcoder::RetinaSpikeResult) -> Vec<BBox> {
    let cw = cell_retina.width;
    let ch = cell_retina.height;
    if cw < 4 || ch < 6 {
        return Vec::new();
    }
    let mx = if cw > 8 { 2usize } else { 0usize };
    let my = if ch > 8 { 1usize } else { 0usize };
    let mut row_counts = vec![0usize; ch];
    for y in my..(ch - my) {
        let row = &cell_retina.spike_map[y * cw + mx..y * cw + (cw - mx)];
        row_counts[y] = row.iter().filter(|&&v| v > 0).count();
    }

    let min_hits = if cw >= 160 { 2usize } else { 1usize };
    let mut raw_runs: Vec<(usize, usize)> = Vec::new();
    let mut y = my;
    while y < ch - my {
        if row_counts[y] < min_hits {
            y += 1;
            continue;
        }
        let s = y;
        let mut e = y;
        let mut gap = 0usize;
        y += 1;
        while y < ch - my {
            if row_counts[y] >= min_hits {
                e = y;
                gap = 0;
            } else {
                gap += 1;
                if gap >= 2 {
                    break;
                }
            }
            y += 1;
        }
        if e + 1 - s >= 5 {
            raw_runs.push((s, e + 1));
        }
    }

    fn split_cell_run_valley(
        row_counts: &[usize],
        y0: usize,
        y1: usize,
        out: &mut Vec<(usize, usize)>,
    ) {
        let h = y1.saturating_sub(y0);
        if h <= 36 || h < 20 {
            out.push((y0, y1));
            return;
        }
        let peak = row_counts[y0..y1].iter().copied().max().unwrap_or(0);
        let margin = (h / 4).max(7);
        if y0 + margin >= y1.saturating_sub(margin) {
            out.push((y0, y1));
            return;
        }
        let mut best_y = y0 + margin;
        let mut best_v = usize::MAX;
        for yy in (y0 + margin)..(y1 - margin) {
            if row_counts[yy] < best_v {
                best_v = row_counts[yy];
                best_y = yy;
            }
        }
        if h > 64 || best_v * 3 <= peak {
            split_cell_run_valley(row_counts, y0, best_y, out);
            split_cell_run_valley(row_counts, best_y, y1, out);
        } else {
            out.push((y0, y1));
        }
    }

    let mut refined: Vec<(usize, usize)> = Vec::new();
    for (r0, r1) in raw_runs {
        split_cell_run_valley(&row_counts, r0, r1, &mut refined);
    }

    let mut bboxes = Vec::with_capacity(refined.len());
    for (ry0, ry1) in refined {
        let mut min_x = cw;
        let mut max_x = 0usize;
        let mut found = false;
        for yy in ry0..ry1 {
            let off = yy * cw;
            for xx in mx..(cw - mx) {
                if cell_retina.spike_map[off + xx] > 0 {
                    found = true;
                    min_x = min_x.min(xx);
                    max_x = max_x.max(xx);
                }
            }
        }
        if found && max_x >= min_x {
            let x0 = min_x.saturating_sub(2);
            let y0 = ry0.saturating_sub(2);
            let x1 = (max_x + 3).min(cw);
            let y1 = (ry1 + 2).min(ch);
            if x1 > x0 + 2 && y1 > y0 + 4 {
                bboxes.push(BBox {
                    x: x0,
                    y: y0,
                    width: x1 - x0,
                    height: y1 - y0,
                });
            }
        }
    }
    bboxes
}

/// 학습 데이터(render_line_image_u8)와 동일한 비례 흰색 여백 및 스캔 배경 대비 정규화 라인 패치 추출
pub fn crop_line_with_margin(
    pixels: &[u8],
    img_w: usize,
    img_h: usize,
    bbox: BBox,
) -> (Vec<u8>, usize, usize) {
    let (raw, cw, ch) = crop_grayscale(pixels, img_w, img_h, bbox);
    if cw == 0 || ch == 0 {
        return (raw, cw, ch);
    }

    let corners = [
        raw[0],
        raw[cw - 1],
        raw[(ch - 1) * cw],
        raw[(ch - 1) * cw + (cw - 1)],
    ];
    let bg_val = (*corners.iter().max().unwrap_or(&255)).clamp(RETINA_LOCAL_BG_MIN, 255);
    // 1차: 표준 인쇄·관보·수능 음영 박스 안전 임계치(bg - 35, 상한 220)로 탐색
    let primary_thr = bg_val.saturating_sub(35).min(220);

    let mut min_x = cw;
    let mut max_x = 0usize;
    let mut min_y = ch;
    let mut max_y = 0usize;
    let mut fg_min = 255u8;
    let mut primary_hits = 0usize;
    let mut found = false;
    let mut used_faint_fallback = false;

    for y in 0..ch {
        let off = y * cw;
        for x in 0..cw {
            let px = raw[off + x];
            if px < primary_thr {
                found = true;
                primary_hits += 1;
                min_x = min_x.min(x);
                max_x = max_x.max(x);
                min_y = min_y.min(y);
                max_y = max_y.max(y);
                if px < fg_min {
                    fg_min = px;
                }
            }
        }
    }

    // 2차 폴백: 1차에서 전혀 안 잡혔거나, 1~몇 픽셀의 진한 점만 잡혀 전체 줄 폭의 35% 미만으로 잘려나갈 위기인
    // 저대비 볼펜/연필 손글씨 크롭에 대해 완화 임계치로 전체 문장 영역을 온전히 구제
    let primary_span_w = if found { max_x - min_x + 1 } else { 0 };
    let suspect_partial_clip = found
        && cw >= 36
        && (primary_hits < (cw / 10).max(8) || primary_span_w * 100 < cw * 35);

    if !found || suspect_partial_clip {
        let faint_thr = bg_val.saturating_sub(15).min(238).max(LINE_CROP_INK_THRESHOLD.min(bg_val.saturating_sub(12)));
        let mut f_min_x = cw;
        let mut f_max_x = 0usize;
        let mut f_min_y = ch;
        let mut f_max_y = 0usize;
        let mut f_fg_min = 255u8;
        let mut faint_hits = 0usize;

        for y in 0..ch {
            let off = y * cw;
            for x in 0..cw {
                let px = raw[off + x];
                if px < faint_thr {
                    faint_hits += 1;
                    f_min_x = f_min_x.min(x);
                    f_max_x = f_max_x.max(x);
                    f_min_y = f_min_y.min(y);
                    f_max_y = f_max_y.max(y);
                    if px < f_fg_min {
                        f_fg_min = px;
                    }
                }
            }
        }

        let faint_span_w = if faint_hits > 0 { f_max_x - f_min_x + 1 } else { 0 };
        let use_faint_box = if !found {
            faint_hits > 0
        } else {
            faint_hits >= primary_hits.saturating_mul(3)
                && faint_span_w * 10 >= primary_span_w.saturating_mul(18)
        };

        if use_faint_box {
            found = true;
            used_faint_fallback = true;
            min_x = f_min_x;
            max_x = f_max_x;
            min_y = f_min_y;
            max_y = f_max_y;
            fg_min = fg_min.min(f_fg_min);
        }
    }

    if !found {
        return (raw, cw, ch);
    }

    let tw = max_x - min_x + 1;
    let th = max_y - min_y + 1;
    let pad_y = ((th as f32) * LINE_CROP_PAD_Y_RATIO)
        .round()
        .max(LINE_CROP_MIN_PAD_Y as f32) as usize;
    let pad_x = ((th as f32) * LINE_CROP_PAD_X_RATIO)
        .round()
        .max(LINE_CROP_MIN_PAD_X as f32) as usize;

    let out_w = tw + pad_x * 2;
    let out_h = th + pad_y * 2;
    let canvas_bg = if bg_val < 250 { 255u8 } else { bg_val };
    let mut out = vec![canvas_bg; out_w * out_h];

    let contrast_span = bg_val.saturating_sub(fg_min);
    let stretch_faint = used_faint_fallback && contrast_span >= 22;

    for dy in 0..th {
        let src_off = (min_y + dy) * cw + min_x;
        let dst_off = (pad_y + dy) * out_w + pad_x;
        if stretch_faint {
            let span_i32 = (contrast_span as i32).max(1);
            for dx in 0..tw {
                let px = raw[src_off + dx];
                if px >= bg_val {
                    out[dst_off + dx] = 255;
                } else {
                    let norm = 28 + (((px.saturating_sub(fg_min) as i32) * 227) / span_i32);
                    out[dst_off + dx] = norm.clamp(0, 255) as u8;
                }
            }
        } else if bg_val < 250 {
            let scale = 255.0f32 / (bg_val as f32);
            for dx in 0..tw {
                let px = raw[src_off + dx];
                out[dst_off + dx] = ((px as f32) * scale).round().clamp(0.0, 255.0) as u8;
            }
        } else {
            out[dst_off..dst_off + tw].copy_from_slice(&raw[src_off..src_off + tw]);
        }
    }
    (out, out_w, out_h)
}

/// 공책 가로 줄무늬·종이 그림자·밑줄 잔재 등 실제 자모 세로/대각 획이 없는 노이즈 라인 크롭 기각 (100% 정수 연산)
pub fn has_real_glyph_strokes(pixels: &[u8], w: usize, h: usize) -> bool {
    if w < 3 || h < 4 || pixels.len() < w.saturating_mul(h) {
        return false;
    }
    let bg = pixels[0]
        .max(pixels[w - 1])
        .max(pixels[(h - 1) * w])
        .clamp(RETINA_LOCAL_BG_MIN, 255);
    let fg_thr = bg.saturating_sub(15);
    let mut fg_cnt = 0usize;
    let mut h_edge: u64 = 0; // 좌우 픽셀 차 합 (= 수직·대각 글자 획 에지)
    let mut v_edge: u64 = 0; // 상하 픽셀 차 합 (= 수평선 에지)

    for y in 0..h {
        let off = y * w;
        for x in 0..w {
            let p = pixels[off + x];
            if p <= fg_thr {
                fg_cnt += 1;
            }
            if x + 1 < w {
                h_edge += p.abs_diff(pixels[off + x + 1]) as u64;
            }
            if y + 1 < h {
                v_edge += p.abs_diff(pixels[off + w + x]) as u64;
            }
        }
    }
    if fg_cnt < 3 || h_edge < 32 {
        return false;
    }
    // 긴 수평 공책 줄/밑줄은 상하 변화(v_edge)만 크고 좌우 글자 획 변화(h_edge)가 극단적으로 작음
    if w >= h * 4 && h <= 24 && v_edge > h_edge.saturating_mul(6) {
        return false;
    }
    true
}

/// 표 셀 내부 점선 소거 + 다줄 수평 분리 + 정규화 라인 패치 목록 추출 (분리형 가속기 공유용)
pub fn extract_cell_line_crops(
    pixels: &[u8],
    img_w: usize,
    img_h: usize,
    cell_bbox: BBox,
    time_steps: usize,
) -> Vec<(Vec<u8>, usize, usize)> {
    let (mut cell_buf, cw, ch) = crop_grayscale(pixels, img_w, img_h, cell_bbox);
    scrub_cell_dashed_rules(&mut cell_buf, cw, ch);
    if cw < 4 || ch < 6 {
        return Vec::new();
    }
    let cell_retina = encode_retina_spikes(&cell_buf, cw, ch, time_steps);
    let cell_lines = extract_cell_line_bboxes(&cell_retina);
    if cell_lines.is_empty() {
        let (cb, pcw, pch) = crop_line_with_margin(
            &cell_buf,
            cw,
            ch,
            BBox {
                x: 0,
                y: 0,
                width: cw,
                height: ch,
            },
        );
        if pcw >= 2 && pch >= 4 {
            return vec![(cb, pcw, pch)];
        }
        return Vec::new();
    }

    let mut crops = Vec::with_capacity(cell_lines.len());
    for sub_bbox in &cell_lines {
        let (lb, lw, lh) = crop_line_with_margin(&cell_buf, cw, ch, *sub_bbox);
        if lw >= 2 && lh >= 4 {
            crops.push((lb, lw, lh));
        }
    }
    crops
}

/// 본문 블록이 손글씨 접촉·괄호 걸침 등으로 다줄 뭉침 상태(`height >= median_h * 1.85`)일 때 줄 단위로 정밀 재분할
pub fn extract_block_line_crops(
    pixels: &[u8],
    img_w: usize,
    img_h: usize,
    block_bbox: BBox,
    median_line_h: f32,
    time_steps: usize,
) -> Vec<(Vec<u8>, usize, usize)> {
    let split_thr_h = (median_line_h * 1.70).max(34.0) as usize;
    if block_bbox.height >= split_thr_h && block_bbox.width >= 16 {
        let (sub_buf, cw, ch) = crop_grayscale(pixels, img_w, img_h, block_bbox);
        if cw >= 8 && ch >= split_thr_h {
            let sub_retina = encode_retina_spikes(&sub_buf, cw, ch, time_steps);
            let sub_lines = extract_cell_line_bboxes(&sub_retina);
            if sub_lines.len() >= 2 {
                let mut multi = Vec::with_capacity(sub_lines.len());
                for sb in &sub_lines {
                    let (lb, lw, lh) = crop_line_with_margin(&sub_buf, cw, ch, *sb);
                    if lw >= 2 && lh >= 4 && has_real_glyph_strokes(&lb, lw, lh) {
                        multi.push((lb, lw, lh));
                    }
                }
                if !multi.is_empty() {
                    return multi;
                }
            }
        }
    }

    let single = crop_line_with_margin(pixels, img_w, img_h, block_bbox);
    if single.1 >= 2 && single.2 >= 4 && has_real_glyph_strokes(&single.0, single.1, single.2) {
        vec![single]
    } else {
        Vec::new()
    }
}

/// `native-ocr` 및 `native-accel` 공용 페이지 레이아웃 파이프라인 (`Retina` + `V1 Table` + `XY-Cut++` + `SND2` 4채널 순수 정수 검출기 통합)
pub fn analyze_page_layout_with_snd2(
    buf: &[u8],
    w: usize,
    h: usize,
    time_steps: usize,
) -> (
    retina_inkcoder::RetinaSpikeResult,
    Vec<v1_table_grid::TableGrid>,
    xy_reading_order::LayoutAnalysisResult,
) {
    let retina = encode_retina_spikes(buf, w, h, time_steps);
    let tables = detect_tables(&retina);
    let mut layout = analyze_reading_order(&retina, &tables);

    // 공책 가로줄·종이 테두리 그림자·측면 바인더 링 등 실제 자모 획이 없는 가짜 비-표 블록 사전 정리
    if !layout.blocks.is_empty() {
        let edge_x = (w / 110).max(4);
        let edge_y = (h / 120).max(4);
        layout.blocks.retain(|blk| {
            if blk.table_index.is_some() {
                return true;
            }
            // 페이지 최외곽 스캔 그림자 얇은 스트립 제거
            if w >= 320 && h >= 320 {
                let near_lr_edge = blk.bbox.x <= edge_x || blk.bbox.x + blk.bbox.width + edge_x >= w;
                let near_tb_edge = blk.bbox.y <= edge_y || blk.bbox.y + blk.bbox.height + edge_y >= h;
                if near_lr_edge && blk.bbox.width <= 14 && blk.bbox.height >= h / 7 {
                    return false;
                }
                if near_tb_edge && blk.bbox.height <= 10 && blk.bbox.width >= w / 5 {
                    return false;
                }
            }
            let (cb, cw, ch) = crop_grayscale(buf, w, h, blk.bbox);
            has_real_glyph_strokes(&cb, cw, ch)
        });
    }

    let non_tbl_count = layout.blocks.iter().filter(|b| b.table_index.is_none()).count();
    let non_tbl_area: usize = layout
        .blocks
        .iter()
        .filter(|b| b.table_index.is_none())
        .map(|b| b.bbox.width.saturating_mul(b.bbox.height))
        .sum();
    let active_ink_area = retina.active_tiles.saturating_mul(16 * 16);

    // 연필/흐린 펜 손글씨는 retina.active_tiles == 0 일 수 있으므로 원본 픽셀 명암차도 확인
    let has_faint_page_ink = if retina.active_tiles > 0 {
        true
    } else {
        let mut min_p = 255u8;
        let mut max_p = 0u8;
        for &p in buf.iter().step_by(7) {
            if p < min_p {
                min_p = p;
            }
            if p > max_p {
                max_p = p;
            }
        }
        max_p.saturating_sub(min_p) >= 26
    };

    let need_snd2_rescue = tables.is_empty()
        && has_faint_page_ink
        && (non_tbl_count == 0
            || (retina.active_tiles >= 32
                && non_tbl_count <= 3
                && non_tbl_area.saturating_mul(3) < active_ink_area));

    if let Some(snd2) = snn_2d_detector::PureIntSnd2Detector::load_default_cached() {
        if need_snd2_rescue || non_tbl_count > 0 {
            let snd2_grid = snd2.infer_masks(buf, w, h);

            // (a) 기존 XY-Cut 블록에 SND2 채널 3(heading) 승격 적용
            for blk in &mut layout.blocks {
                if blk.table_index.is_some() {
                    continue;
                }
                let (is_heading, _is_chrome) =
                    snn_2d_detector::PureIntSnd2Detector::classify_bbox_on_grid(
                        &snd2_grid,
                        blk.bbox.x,
                        blk.bbox.y,
                        blk.bbox.width,
                        blk.bbox.height,
                        h,
                    );
                if is_heading && matches!(blk.kind, BlockKind::Paragraph) && blk.bbox.height >= 16 {
                    blk.kind = BlockKind::H2;
                }
            }

            // (b) XY-Cut 누락·연필 손글씨·저커버리지 페이지에 대해 SND2 4채널 라인 구제
            if need_snd2_rescue {
                let snd2_lines =
                    snn_2d_detector::PureIntSnd2Detector::extract_line_boxes_from_grid(
                        &snd2_grid, w, h,
                    );
                let mut next_order = layout.blocks.len();
                for dl in snd2_lines {
                    if dl.is_chrome {
                        continue;
                    }
                    let cand_bbox = BBox {
                        x: dl.x,
                        y: dl.y,
                        width: dl.width,
                        height: dl.height,
                    };
                    let (cb, cw, ch) = crop_grayscale(buf, w, h, cand_bbox);
                    if !has_real_glyph_strokes(&cb, cw, ch) {
                        continue;
                    }
                    let dl_area = dl.width.saturating_mul(dl.height).max(1);
                    let overlaps_existing = layout.blocks.iter().any(|eb| {
                        let x0 = eb.bbox.x.max(dl.x);
                        let y0 = eb.bbox.y.max(dl.y);
                        let x1 = (eb.bbox.x + eb.bbox.width).min(dl.x + dl.width);
                        let y1 = (eb.bbox.y + eb.bbox.height).min(dl.y + dl.height);
                        if x1 <= x0 || y1 <= y0 {
                            return false;
                        }
                        let inter = (x1 - x0) * (y1 - y0);
                        inter * 4 >= dl_area
                    });
                    if overlaps_existing {
                        continue;
                    }
                    layout.blocks.push(LayoutBlock {
                        order: next_order,
                        kind: if dl.is_heading {
                            BlockKind::H2
                        } else {
                            BlockKind::Paragraph
                        },
                        bbox: cand_bbox,
                        table_index: None,
                        spike_density: (dl.spike_density_q12 as f32) / 4096.0,
                    });
                    next_order += 1;
                }
            }
        }
    } else if non_tbl_count == 0 && tables.is_empty() && has_faint_page_ink {
        let det_w = snn_2d_detector::Snn2DDetectorWeights::load_default_cached();
        let det_lines = detect_text_lines_snn_2d(buf, w, h, Some(det_w));
        for (idx, dl) in det_lines.into_iter().enumerate() {
            layout.blocks.push(LayoutBlock {
                order: idx,
                kind: BlockKind::Paragraph,
                bbox: BBox {
                    x: dl.x,
                    y: dl.y,
                    width: dl.width,
                    height: dl.height,
                },
                table_index: None,
                spike_density: dl.spike_density,
            });
        }
    }

    // 주류 텍스트 줄 높이 대비 극미세 배경 티끌·얼룩 파편 블록 제거 (손글씨·실사 과검출 억제)
    let mut free_heights: Vec<usize> = layout
        .blocks
        .iter()
        .filter(|b| b.table_index.is_none())
        .map(|b| b.bbox.height)
        .collect();
    if tables.is_empty() && free_heights.len() >= 5 {
        free_heights.sort_unstable();
        let q75_h = free_heights[(free_heights.len() * 3) / 4];
        if q75_h >= 20 {
            let min_speck_h = (q75_h * 30 / 100).max(9);
            layout.blocks.retain(|b| {
                if b.table_index.is_some() {
                    return true;
                }
                !(b.bbox.height < min_speck_h && b.bbox.width < q75_h * 2)
            });
        }
    }

    // order 재정렬
    for (idx, blk) in layout.blocks.iter_mut().enumerate() {
        blk.order = idx;
    }

    (retina, tables, layout)
}

fn serialize_layout_json(
    retina: &retina_inkcoder::RetinaSpikeResult,
    tables: &[v1_table_grid::TableGrid],
    layout: &xy_reading_order::LayoutAnalysisResult,
    duration_ms: f64,
) -> String {
    let mut s = String::with_capacity(4096);
    s.push_str("{\"ok\":true");
    s.push_str(&format!(
        ",\"retina\":{{\"totalTiles\":{},\"activeTiles\":{},\"skippedTiles\":{},\"tileSparsity\":{:.4},\"pixelSparsity\":{:.4}}}",
        retina.total_tiles,
        retina.active_tiles,
        retina.skipped_tiles,
        retina.tile_sparsity,
        retina.pixel_sparsity
    ));

    s.push_str(",\"tables\":[");
    for (ti, tbl) in tables.iter().enumerate() {
        if ti > 0 {
            s.push(',');
        }
        s.push_str(&format!(
            "{{\"rows\":{},\"cols\":{},\"bbox\":{{\"x\":{},\"y\":{},\"width\":{},\"height\":{}}},\"cells\":[",
            tbl.rows, tbl.cols, tbl.bbox.x, tbl.bbox.y, tbl.bbox.width, tbl.bbox.height
        ));
        for (ci, cell) in tbl.cells.iter().enumerate() {
            if ci > 0 {
                s.push(',');
            }
            s.push_str(&format!(
                "{{\"row\":{},\"col\":{},\"rowspan\":{},\"colspan\":{},\"isHeader\":{},\"bbox\":{{\"x\":{},\"y\":{},\"width\":{},\"height\":{}}}}}",
                cell.row, cell.col, cell.rowspan, cell.colspan, cell.is_header, cell.bbox.x, cell.bbox.y, cell.bbox.width, cell.bbox.height
            ));
        }
        s.push_str("]}");
    }
    s.push(']');

    s.push_str(",\"blocks\":[");
    for (bi, blk) in layout.blocks.iter().enumerate() {
        if bi > 0 {
            s.push(',');
        }
        let tbl_idx_str = match blk.table_index {
            Some(idx) => idx.to_string(),
            None => "null".to_string(),
        };
        s.push_str(&format!(
            "{{\"order\":{},\"kind\":{},\"tableIndex\":{},\"spikeDensity\":{:.4},\"bbox\":{{\"x\":{},\"y\":{},\"width\":{},\"height\":{}}}}}",
            blk.order,
            json_escape(blk.kind.as_str()),
            tbl_idx_str,
            blk.spike_density,
            blk.bbox.x,
            blk.bbox.y,
            blk.bbox.width,
            blk.bbox.height
        ));
    }
    s.push(']');
    s.push_str(&format!(",\"durationMs\":{duration_ms:.3}}}"));
    s
}

/// Phase 1 레이아웃 분석 C ABI (Retina 스파이크 희소성 + V1 표 + XY-Cut++ 블록 JSON 반환)
///
/// # Safety
/// `pixels`는 최소 `width * height` 바이트 이상의 유효한 그레이스케일 버퍼여야 합니다.
#[no_mangle]
pub unsafe extern "C" fn snn_ocr_analyze_layout(
    pixels: *const u8,
    width: u32,
    height: u32,
) -> *mut c_char {
    let t0 = Instant::now();
    let (buf, w, h) = match unsafe { validate_image_ptr(pixels, width, height) } {
        Ok(v) => v,
        Err(e) => return err_json(&e),
    };

    let retina = encode_retina_spikes(buf, w, h, DEFAULT_TIME_STEPS);
    let tables = detect_tables(&retina);
    let layout = analyze_reading_order(&retina, &tables);
    let ms = t0.elapsed().as_secs_f64() * 1000.0;

    to_c_string_ptr(serialize_layout_json(&retina, &tables, &layout, ms))
}

/// 단일 텍스트 라인 SNN 인식 C ABI
///
/// # Safety
/// `weights_path`는 유효한 UTF-8 C 문자열, `pixels`는 `width * height` 바이트 버퍼여야 합니다.
#[no_mangle]
pub unsafe extern "C" fn snn_ocr_recognize_line(
    weights_path: *const c_char,
    pixels: *const u8,
    width: u32,
    height: u32,
) -> *mut c_char {
    let t0 = Instant::now();
    if weights_path.is_null() {
        return err_json("가중치 파일 경로 포인터가 null입니다.");
    }
    let path_str = match unsafe { CStr::from_ptr(weights_path) }.to_str() {
        Ok(s) => s,
        Err(_) => return err_json("가중치 경로가 유효한 UTF-8이 아닙니다."),
    };
    let (buf, w, h) = match unsafe { validate_image_ptr(pixels, width, height) } {
        Ok(v) => v,
        Err(e) => return err_json(&e),
    };

    let model = match SnnOcrModel::load_cached(path_str) {
        Ok(m) => m,
        Err(e) => return err_json(&e),
    };

    let out = model.recognize_line_adaptive(buf, w, h);
    let ms = t0.elapsed().as_secs_f64() * 1000.0;

    to_c_string_ptr(format!(
        "{{\"ok\":true,\"text\":{},\"confidenceMargin\":{:.4},\"minMargin\":{:.4},\"decodedTokens\":{},\"firingRate\":{:.4},\"seqLen\":{},\"durationMs\":{:.3}}}",
        json_escape(&out.decode.text),
        out.decode.confidence_margin,
        out.decode.min_margin,
        out.decode.decoded_tokens,
        out.firing_rate,
        out.seq_len,
        ms
    ))
}

/// 단일 라인 raw CTC 로짓 반환 (Python <-> Rust 수치 정합성 교차 검증용 C ABI)
///
/// # Safety
/// `weights_path`와 `pixels`가 유효해야 합니다.
#[no_mangle]
pub unsafe extern "C" fn snn_ocr_debug_line_logits(
    weights_path: *const c_char,
    pixels: *const u8,
    width: u32,
    height: u32,
) -> *mut c_char {
    if weights_path.is_null() {
        return err_json("가중치 파일 경로 포인터가 null입니다.");
    }
    let path_str = match unsafe { CStr::from_ptr(weights_path) }.to_str() {
        Ok(s) => s,
        Err(_) => return err_json("가중치 경로가 유효한 UTF-8이 아닙니다."),
    };
    let (buf, w, h) = match unsafe { validate_image_ptr(pixels, width, height) } {
        Ok(v) => v,
        Err(e) => return err_json(&e),
    };
    let model = match SnnOcrModel::load_cached(path_str) {
        Ok(m) => m,
        Err(e) => return err_json(&e),
    };
    let (logits, seq_len, firing_rate, decoded_text) = if let Some(z) = model.zero_fp32_model() {
        let (ink_u8, in_h, in_w) = snn_zero_fp32::ZeroFp32SnnModel::preprocess_line_u8(buf, w, h);
        let (logits_q12, feat) =
            z.forward_logits_q12_with_steps(&ink_u8, in_h, in_w, z.time_steps);
        let dec = jamo_automata::decode_ctc_syllable_rescored_q12(
            &logits_q12,
            feat.seq_len,
            z.vocab_size,
        );
        let logits_f32: Vec<f32> = logits_q12.into_iter().map(|v| (v as f32) * (1.0 / 4096.0)).collect();
        let fr = (feat.firing_rate_q16() as f32) * (1.0 / 65536.0);
        (logits_f32, feat.seq_len, fr, dec.text)
    } else {
        let (norm, in_h, in_w) = SnnOcrModel::preprocess_line(buf, w, h);
        let (logits, seq_len, firing_rate) = model.forward_logits(&norm, in_h, in_w);
        let out = model.recognize_line(buf, w, h);
        (logits, seq_len, firing_rate, out.decode.text)
    };

    let mut json = format!(
        "{{\"ok\":true,\"seqLen\":{},\"vocabSize\":{},\"firingRate\":{:.5},\"text\":{},\"logits\":[",
        seq_len,
        model.vocab_size,
        firing_rate,
        json_escape(&decoded_text)
    );
    for (i, val) in logits.iter().enumerate() {
        if i > 0 {
            json.push(',');
        }
        json.push_str(&format!("{val:.5}"));
    }
    json.push_str("]}");
    to_c_string_ptr(json)
}

/// 100% 무부동소수점(Zero-FP32) 순수 정수 라인 인식 C ABI (JSON 직렬화까지 Q12/Q16 정수 연산만 사용)
///
/// # Safety
/// `weights_path`와 `pixels`가 유효해야 합니다.
#[no_mangle]
pub unsafe extern "C" fn snn_ocr_recognize_line_zero_fp32(
    weights_path: *const c_char,
    pixels: *const u8,
    width: u32,
    height: u32,
    early_exit: u32,
) -> *mut c_char {
    let t0 = Instant::now();
    if weights_path.is_null() {
        return err_json("가중치 파일 경로 포인터가 null입니다.");
    }
    let path_str = match unsafe { CStr::from_ptr(weights_path) }.to_str() {
        Ok(s) => s,
        Err(_) => return err_json("가중치 경로가 유효한 UTF-8이 아닙니다."),
    };
    let (buf, w, h) = match unsafe { validate_image_ptr(pixels, width, height) } {
        Ok(v) => v,
        Err(e) => return err_json(&e),
    };
    let model = match SnnOcrModel::load_cached(path_str) {
        Ok(m) => m,
        Err(e) => return err_json(&e),
    };
    let Some(z) = model.zero_fp32_model() else {
        return err_json("지정된 가중치는 SNI8 순수 정수 포맷이 아닙니다.");
    };

    let out = z.recognize_line_adaptive_mode_q12(buf, w, h, early_exit != 0);
    let elapsed_us = t0.elapsed().as_micros();

    to_c_string_ptr(format!(
        "{{\"ok\":true,\"zeroFp32\":true,\"text\":{},\"confidenceMarginQ12\":{},\"minMarginQ12\":{},\"decodedTokens\":{},\"firingRateQ16\":{},\"expertId\":{},\"seqLen\":{},\"durationUs\":{}}}",
        json_escape(&out.decode.text),
        out.decode.confidence_margin_q12,
        out.decode.min_margin_q12,
        out.decode.decoded_tokens,
        out.firing_rate_q16,
        out.expert_id,
        out.seq_len,
        elapsed_us
    ))
}

/// SNI8 모델의 정수 스템(`Conv1..3`)으로부터 264D Q20 라우터 특징을 추출하여 `out_i64` 버퍼에 직접 기록
///
/// # Safety
/// `weights_path`, `pixels`, `out_i64`가 유효해야 합니다.
#[no_mangle]
pub unsafe extern "C" fn snn_ocr_extract_router_features_q20(
    weights_path: *const c_char,
    pixels: *const u8,
    width: u32,
    height: u32,
    out_i64: *mut i64,
    max_len: u32,
) -> i32 {
    if weights_path.is_null() || out_i64.is_null() {
        return -1;
    }
    let Ok(path_str) = (unsafe { CStr::from_ptr(weights_path) }).to_str() else {
        return -2;
    };
    let Ok((buf, w, h)) = (unsafe { validate_image_ptr(pixels, width, height) }) else {
        return -3;
    };
    let Ok(model) = SnnOcrModel::load_cached(path_str) else {
        return -4;
    };
    let Some(z) = model.zero_fp32_model() else {
        return -5;
    };
    let feats = z.extract_router_features_q20(buf, w, h);
    let copy_n = feats.len().min(max_len as usize);
    let dst = unsafe { slice::from_raw_parts_mut(out_i64, copy_n) };
    dst.copy_from_slice(&feats[..copy_n]);
    copy_n as i32
}

/// 페이지 전체(Stage 1 망막 프루닝 + Stage 2 표/다단 + Stage 3 블록·셀별 SNN 자모 인식) 통합 C ABI
///
/// # Safety
/// `weights_path`와 `pixels`가 유효해야 합니다.
#[no_mangle]
pub unsafe extern "C" fn snn_ocr_recognize_page(
    weights_path: *const c_char,
    pixels: *const u8,
    width: u32,
    height: u32,
) -> *mut c_char {
    let default_threads = std::thread::available_parallelism()
        .map(|n| n.get().min(RPI_DEFAULT_MAX_THREADS))
        .unwrap_or(2) as u32;
    unsafe { snn_ocr_recognize_page_v2(weights_path, pixels, width, height, 0, default_threads) }
}

/// RPi 3B+ & SNN v2 고도화 페이지 통합 추론 C ABI
/// - `early_exit != 0`: T=2 동적 조기 종료 활성화
/// - `max_threads`: `std::thread::scope` 병렬 워커 수 (0이면 기본 `min(코어수, 3)` 자동 선택)
/// - `snn_2d_detector` 폴백: 저대비/기울기 스캔에서 기본 투영이 텍스트 블록을 놓치면 2D V1-LIF 검출기로 즉시 구제
///
/// # Safety
/// `weights_path`와 `pixels`가 유효해야 합니다.
#[no_mangle]
pub unsafe extern "C" fn snn_ocr_recognize_page_v2(
    weights_path: *const c_char,
    pixels: *const u8,
    width: u32,
    height: u32,
    early_exit: u32,
    max_threads: u32,
) -> *mut c_char {
    let t0 = Instant::now();
    if weights_path.is_null() {
        return err_json("가중치 파일 경로 포인터가 null입니다.");
    }
    let path_str = match unsafe { CStr::from_ptr(weights_path) }.to_str() {
        Ok(s) => s,
        Err(_) => return err_json("가중치 경로가 유효한 UTF-8이 아닙니다."),
    };
    let (buf, w, h) = match unsafe { validate_image_ptr(pixels, width, height) } {
        Ok(v) => v,
        Err(e) => return err_json(&e),
    };
    let model = match SnnOcrModel::load_cached(path_str) {
        Ok(m) => m,
        Err(e) => return err_json(&e),
    };

    let json = recognize_page_json_internal(&model, buf, w, h, early_exit != 0, max_threads as usize, t0);
    to_c_string_ptr(json)
}

/// 비-표 자유 본문 영역에서 종이 질감·배경 노이즈가 초저신뢰 1~2글자 환각으로 디코딩된 파편을 걸러냅니다.
/// (표 셀 내부의 단일 숫자 `'0'`, 결측치 `'-'` 등은 이 함수를 거치지 않아 100% 보존됩니다.)
pub fn is_plausible_free_block_line(
    text: &str,
    confidence_margin: f32,
    crop_w: usize,
    crop_h: usize,
) -> bool {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return false;
    }
    let char_cnt = trimmed.chars().filter(|c| !c.is_whitespace()).count();
    if char_cnt == 0 {
        return false;
    }
    // 짧은 1~2글자 파편이면서 마진이 극단적으로 낮은 경우(배경 얼룩/먼지 환각) 억제
    if char_cnt == 1 && confidence_margin < 1.05 && crop_w < crop_h.saturating_mul(2) {
        return false;
    }
    if char_cnt == 2 && confidence_margin < 0.72 && crop_w < crop_h.saturating_mul(2) {
        return false;
    }
    true
}

pub fn recognize_page_json_internal(
    model: &SnnOcrModel,
    buf: &[u8],
    w: usize,
    h: usize,
    use_early_exit: bool,
    requested_threads: usize,
    t0: Instant,
) -> String {
    let default_cap = if cfg!(any(target_arch = "arm", target_arch = "aarch64")) {
        RPI_DEFAULT_MAX_THREADS
    } else {
        DESKTOP_DEFAULT_MAX_THREADS
    };
    let worker_count = if requested_threads == 0 {
        std::thread::available_parallelism()
            .map(|n| n.get().min(default_cap))
            .unwrap_or(2)
    } else {
        requested_threads.clamp(1, 16)
    };

    let (retina, tables, layout) = analyze_page_layout_with_snd2(buf, w, h, model.time_steps);

    // 1) 표 셀 추론 (병렬 실행)
    let recognize_one_cell = |cell_bbox: BBox| -> (String, f32, f32) {
        let (mut cell_buf, cw, ch) = crop_grayscale(buf, w, h, cell_bbox);
        scrub_cell_dashed_rules(&mut cell_buf, cw, ch);
        if cw < 4 || ch < 6 {
            return (String::new(), 1.0, 0.0);
        }
        let cell_retina = encode_retina_spikes(&cell_buf, cw, ch, model.time_steps);
        let cell_lines = extract_cell_line_bboxes(&cell_retina);
        if cell_lines.is_empty() {
            let (cb, pcw, pch) = crop_line_with_margin(
                &cell_buf,
                cw,
                ch,
                BBox {
                    x: 0,
                    y: 0,
                    width: cw,
                    height: ch,
                },
            );
            if pcw >= 2 && pch >= 4 {
                let out = model.recognize_line_adaptive_mode(&cb, pcw, pch, use_early_exit);
                return (
                    out.decode.text.trim().to_string(),
                    out.decode.confidence_margin,
                    out.firing_rate,
                );
            }
            (String::new(), 1.0, 0.0)
        } else {
            let mut parts = Vec::new();
            let mut conf_sum = 0.0f32;
            let mut fr_sum = 0.0f32;
            for sub_bbox in &cell_lines {
                let (lb, lw, lh) = crop_line_with_margin(&cell_buf, cw, ch, *sub_bbox);
                if lw >= 2 && lh >= 4 {
                    let out = model.recognize_line_adaptive_mode(&lb, lw, lh, use_early_exit);
                    let t_trimmed = out.decode.text.trim().to_string();
                    if !t_trimmed.is_empty() {
                        parts.push(t_trimmed);
                    }
                    conf_sum += out.decode.confidence_margin;
                    fr_sum += out.firing_rate;
                }
            }
            let cnt = cell_lines.len().max(1) as f32;
            (parts.join(" "), conf_sum / cnt, fr_sum / cnt)
        }
    };

    let mut flat_cell_bboxes: Vec<BBox> = Vec::new();
    for tbl in &tables {
        for cell in &tbl.cells {
            flat_cell_bboxes.push(cell.bbox);
        }
    }

    let flat_cell_results: Vec<(String, f32, f32)> = if worker_count <= 1 || flat_cell_bboxes.len() < 4 {
        flat_cell_bboxes.iter().map(|&b| recognize_one_cell(b)).collect()
    } else {
        // AtomicUsize 동적 Work-Stealing (긴 셀 1개가 전체 워커를 지연시키는 Straggler 제거)
        let cursor = std::sync::atomic::AtomicUsize::new(0);
        let n = flat_cell_bboxes.len();
        let workers = worker_count.min(n);
        let per_worker: Vec<Vec<(usize, (String, f32, f32))>> = std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(workers);
            for _ in 0..workers {
                let cursor_ref = &cursor;
                let f_ref = &recognize_one_cell;
                let bboxes_ref = &flat_cell_bboxes;
                handles.push(scope.spawn(move || {
                    let mut local = Vec::new();
                    loop {
                        let idx = cursor_ref.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if idx >= n {
                            break;
                        }
                        local.push((idx, f_ref(bboxes_ref[idx])));
                    }
                    local
                }));
            }
            handles.into_iter().filter_map(|h| h.join().ok()).collect()
        });
        let mut ordered: Vec<Option<(String, f32, f32)>> = vec![None; n];
        for part in per_worker {
            for (idx, val) in part {
                ordered[idx] = Some(val);
            }
        }
        ordered.into_iter().flatten().collect()
    };

    // 2) 비-표 본문 블록 추론 (다줄 뭉침 블록 정밀 분리 + `std::thread::scope` 멀티스레드 병렬 실행)
    let mut non_tbl_heights: Vec<usize> = layout
        .blocks
        .iter()
        .filter(|b| b.table_index.is_none() && b.bbox.height >= 6)
        .map(|b| b.bbox.height)
        .collect();
    non_tbl_heights.sort_unstable();
    let median_blk_h = if non_tbl_heights.is_empty() {
        22.0f32
    } else {
        non_tbl_heights[non_tbl_heights.len() / 2] as f32
    };

    let recognize_one_block = |blk: &LayoutBlock| -> (String, f32, f32) {
        if blk.table_index.is_some() {
            return (String::new(), 1.0, 0.0);
        }
        let line_crops =
            extract_block_line_crops(buf, w, h, blk.bbox, median_blk_h, model.time_steps);
        if line_crops.is_empty() {
            return (String::new(), 1.0, 0.0);
        }
        if line_crops.len() == 1 {
            let (ref lb, lw, lh) = line_crops[0];
            let out = model.recognize_line_adaptive_mode(lb, lw, lh, use_early_exit);
            if !is_plausible_free_block_line(&out.decode.text, out.decode.confidence_margin, lw, lh) {
                return (String::new(), out.decode.confidence_margin, out.firing_rate);
            }
            return (out.decode.text, out.decode.confidence_margin, out.firing_rate);
        }
        let mut lines_txt = Vec::with_capacity(line_crops.len());
        let mut c_sum = 0.0f32;
        let mut f_sum = 0.0f32;
        for (lb, lw, lh) in &line_crops {
            let out = model.recognize_line_adaptive_mode(lb, *lw, *lh, use_early_exit);
            let t_trim = out.decode.text.trim();
            if is_plausible_free_block_line(t_trim, out.decode.confidence_margin, *lw, *lh) {
                lines_txt.push(t_trim.to_string());
            }
            c_sum += out.decode.confidence_margin;
            f_sum += out.firing_rate;
        }
        let cnt = line_crops.len().max(1) as f32;
        (lines_txt.join("\n"), c_sum / cnt, f_sum / cnt)
    };

    let block_results: Vec<(String, f32, f32)> = if worker_count <= 1 || layout.blocks.len() < 4 {
        layout.blocks.iter().map(recognize_one_block).collect()
    } else {
        // AtomicUsize 동적 Work-Stealing (긴 문단/다줄 블록 Straggler 제거)
        let cursor = std::sync::atomic::AtomicUsize::new(0);
        let n = layout.blocks.len();
        let workers = worker_count.min(n);
        let per_worker: Vec<Vec<(usize, (String, f32, f32))>> = std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(workers);
            for _ in 0..workers {
                let cursor_ref = &cursor;
                let f_ref = &recognize_one_block;
                let blocks_ref = &layout.blocks;
                handles.push(scope.spawn(move || {
                    let mut local = Vec::new();
                    loop {
                        let idx = cursor_ref.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if idx >= n {
                            break;
                        }
                        local.push((idx, f_ref(&blocks_ref[idx])));
                    }
                    local
                }));
            }
            handles.into_iter().filter_map(|h| h.join().ok()).collect()
        });
        let mut ordered: Vec<Option<(String, f32, f32)>> = vec![None; n];
        for part in per_worker {
            for (idx, val) in part {
                ordered[idx] = Some(val);
            }
        }
        ordered.into_iter().flatten().collect()
    };

    let mut s = String::with_capacity(8192);
    s.push_str("{\"ok\":true");
    s.push_str(&format!(
        ",\"retina\":{{\"totalTiles\":{},\"activeTiles\":{},\"skippedTiles\":{},\"tileSparsity\":{:.4},\"pixelSparsity\":{:.4}}}",
        retina.total_tiles, retina.active_tiles, retina.skipped_tiles, retina.tile_sparsity, retina.pixel_sparsity
    ));

    let mut cell_cursor = 0usize;
    s.push_str(",\"tables\":[");
    for (ti, tbl) in tables.iter().enumerate() {
        if ti > 0 {
            s.push(',');
        }
        s.push_str(&format!(
            "{{\"rows\":{},\"cols\":{},\"bbox\":{{\"x\":{},\"y\":{},\"width\":{},\"height\":{}}},\"cells\":[",
            tbl.rows, tbl.cols, tbl.bbox.x, tbl.bbox.y, tbl.bbox.width, tbl.bbox.height
        ));
        for (ci, cell) in tbl.cells.iter().enumerate() {
            if ci > 0 {
                s.push(',');
            }
            let (ref text, conf, fr) = flat_cell_results[cell_cursor];
            cell_cursor += 1;
            s.push_str(&format!(
                "{{\"row\":{},\"col\":{},\"rowspan\":{},\"colspan\":{},\"isHeader\":{},\"text\":{},\"confidenceMargin\":{:.4},\"firingRate\":{:.4},\"bbox\":{{\"x\":{},\"y\":{},\"width\":{},\"height\":{}}}}}",
                cell.row,
                cell.col,
                cell.rowspan,
                cell.colspan,
                cell.is_header,
                json_escape(text),
                conf,
                fr,
                cell.bbox.x,
                cell.bbox.y,
                cell.bbox.width,
                cell.bbox.height
            ));
        }
        s.push_str("]}");
    }
    s.push(']');

    s.push_str(",\"blocks\":[");
    for (bi, blk) in layout.blocks.iter().enumerate() {
        if bi > 0 {
            s.push(',');
        }
        let (ref text, conf, fr) = block_results[bi];
        let tbl_idx_str = match blk.table_index {
            Some(idx) => idx.to_string(),
            None => "null".to_string(),
        };
        s.push_str(&format!(
            "{{\"order\":{},\"kind\":{},\"tableIndex\":{},\"text\":{},\"confidenceMargin\":{:.4},\"firingRate\":{:.4},\"bbox\":{{\"x\":{},\"y\":{},\"width\":{},\"height\":{}}}}}",
            blk.order,
            json_escape(blk.kind.as_str()),
            tbl_idx_str,
            json_escape(text),
            conf,
            fr,
            blk.bbox.x,
            blk.bbox.y,
            blk.bbox.width,
            blk.bbox.height
        ));
    }
    s.push(']');

    let ms = t0.elapsed().as_secs_f64() * 1000.0;
    s.push_str(&format!(
        ",\"vocabCheckSize\":{},\"workerThreads\":{},\"earlyExit\":{},\"durationMs\":{:.3}}}",
        OTHER_OFFSET + OTHER_CHARS.chars().count(),
        worker_count,
        use_early_exit,
        ms
    ));
    s
}

/// 2단 다단 문서(수능 시험지·공보·약학·실사 문제집) 여백/수직 구분선 네이티브 검출 C ABI
///
/// # Safety
/// `pixels`는 최소 `width * height` 바이트의 유효한 읽기 버퍼여야 합니다.
#[no_mangle]
pub unsafe extern "C" fn snn_ocr_detect_two_column(
    pixels: *const u8,
    width: u32,
    height: u32,
) -> *mut c_char {
    let t0 = Instant::now();
    let (buf, w, h) = match unsafe { validate_image_ptr(pixels, width, height) } {
        Ok(v) => v,
        Err(msg) => return err_json(&msg),
    };

    let retina = encode_retina_spikes(buf, w, h, DEFAULT_TIME_STEPS);
    let tables = detect_tables(&retina);
    let plan = column_splitter::detect_two_column_split(buf, w, h, &retina, &tables);
    let ms = t0.elapsed().as_secs_f64() * 1000.0;

    let json = format!(
        "{{\"ok\":true,\"isTwoColumn\":{},\"splitMode\":{},\"xLeftEnd\":{},\"xRightStart\":{},\"yTop\":{},\"yBottom\":{},\"hasTopHeader\":{},\"hasBottomFooter\":{},\"durationMs\":{:.3}}}",
        plan.is_two_column,
        json_escape(plan.split_mode),
        plan.x_left_end,
        plan.x_right_start,
        plan.y_top,
        plan.y_bottom,
        plan.has_top_header,
        plan.has_bottom_footer,
        ms
    );
    to_c_string_ptr(json)
}

/// 곡면 촬영 문서 메쉬 평탄화 C ABI (100% 순수 CPU 연산, ROCm 불필요)
///
/// # Safety
/// `pixels`는 `width * height` 바이트 읽기 버퍼, `out_pixels`는 `width * height` 바이트 쓰기 가능 버퍼여야 합니다.
#[no_mangle]
pub unsafe extern "C" fn snn_ocr_dewarp_image(
    pixels: *const u8,
    width: u32,
    height: u32,
    out_pixels: *mut u8,
) -> *mut c_char {
    let t0 = Instant::now();
    if out_pixels.is_null() {
        return err_json("출력 픽셀 버퍼 포인터가 null입니다.");
    }
    let (buf, w, h) = match unsafe { validate_image_ptr(pixels, width, height) } {
        Ok(v) => v,
        Err(msg) => return err_json(&msg),
    };
    let out_slice = unsafe { slice::from_raw_parts_mut(out_pixels, w * h) };

    let retina = encode_retina_spikes(buf, w, h, DEFAULT_TIME_STEPS);
    let tables = detect_tables(&retina);
    let res = dewarp_grid::dewarp_curvilinear_grayscale(buf, w, h, &retina, &tables, out_slice);
    let ms = t0.elapsed().as_secs_f64() * 1000.0;

    let json = format!(
        "{{\"ok\":true,\"applied\":{},\"estimatedSagPx\":{:.3},\"r2Fit\":{:.4},\"validPairs\":{},\"quadA2\":{:.4},\"quadA1\":{:.4},\"durationMs\":{:.3}}}",
        res.applied,
        res.estimated_sag_px,
        res.r2_fit,
        res.valid_pairs,
        res.quad_a2,
        res.quad_a1,
        ms
    );
    to_c_string_ptr(json)
}

/// 2D 수식·기호 패치의 V1-LIF 스파이크 특징 벡터(400차원 f32) 추출 C ABI (순수 CPU 학습기 연동용)
///
/// # Safety
/// `pixels`는 `width * height` 바이트, `out_feats`는 `MATH_FEAT_DIM` 개 이상의 `f32` 쓰기 버퍼여야 합니다.
#[no_mangle]
pub unsafe extern "C" fn snn_ocr_extract_math_features(
    pixels: *const u8,
    width: u32,
    height: u32,
    out_feats: *mut f32,
) -> *mut c_char {
    let t0 = Instant::now();
    if out_feats.is_null() {
        return err_json("특징 출력 버퍼 포인터가 null입니다.");
    }
    let (buf, w, h) = match unsafe { validate_image_ptr(pixels, width, height) } {
        Ok(v) => v,
        Err(msg) => return err_json(&msg),
    };

    let mut local_feats = [0.0f32; MATH_FEAT_DIM];
    let (fr, ring, roof, frac) =
        snn_math_symbol::extract_math_v1_lif_features(buf, w, h, &mut local_feats);
    let dst = unsafe { slice::from_raw_parts_mut(out_feats, MATH_FEAT_DIM) };
    dst.copy_from_slice(&local_feats);
    let ms = t0.elapsed().as_secs_f64() * 1000.0;

    to_c_string_ptr(format!(
        "{{\"ok\":true,\"featDim\":{},\"firingRate\":{:.4},\"ringScore\":{:.4},\"radicalRoofScore\":{:.4},\"fractionBarScore\":{:.4},\"durationMs\":{:.3}}}",
        MATH_FEAT_DIM, fr, ring, roof, frac, ms
    ))
}

/// 순수 CPU 학습 `.snnmath`(SNMT v1) 가중치 기반 2D 수식·원문자·기호 분류 C ABI
///
/// # Safety
/// `weights_path`는 유효한 UTF-8 C 문자열, `pixels`는 `width * height` 바이트 버퍼여야 합니다.
#[no_mangle]
pub unsafe extern "C" fn snn_ocr_classify_math_symbol(
    weights_path: *const c_char,
    pixels: *const u8,
    width: u32,
    height: u32,
) -> *mut c_char {
    let t0 = Instant::now();
    if weights_path.is_null() {
        return err_json(".snnmath 가중치 경로 포인터가 null입니다.");
    }
    let path_str = match unsafe { CStr::from_ptr(weights_path) }.to_str() {
        Ok(s) => s,
        Err(_) => return err_json(".snnmath 경로가 유효한 UTF-8이 아닙니다."),
    };
    let (buf, w, h) = match unsafe { validate_image_ptr(pixels, width, height) } {
        Ok(v) => v,
        Err(msg) => return err_json(&msg),
    };

    let model = match snn_math_symbol::SnnMathSymbolModel::load_cached(path_str) {
        Ok(m) => m,
        Err(e) => return err_json(&e),
    };
    let pred = model.classify_patch(buf, w, h);
    let ms = t0.elapsed().as_secs_f64() * 1000.0;

    to_c_string_ptr(format!(
        "{{\"ok\":true,\"label\":{},\"top2Label\":{},\"probability\":{:.4},\"confidenceMargin\":{:.4},\"firingRate\":{:.4},\"ringScore\":{:.4},\"radicalRoofScore\":{:.4},\"fractionBarScore\":{:.4},\"durationMs\":{:.3}}}",
        json_escape(&pred.label),
        json_escape(&pred.top2_label),
        pred.probability,
        pred.confidence_margin,
        pred.firing_rate,
        pred.ring_enclosure_score,
        pred.radical_roof_score,
        pred.fraction_bar_score,
        ms
    ))
}

/// 순수 Rust V1-LIF 2D 텍스트 라인 바운딩 박스 검출기 C ABI (det.onnx 대체용)
///
/// # Safety
/// `pixels`는 `width * height` 바이트 버퍼여야 하며, `weights_path`가 null 또는 빈 문자열이면 내장 V1 프리셋을 사용합니다.
#[no_mangle]
pub unsafe extern "C" fn snn_ocr_detect_lines_2d(
    weights_path: *const c_char,
    pixels: *const u8,
    width: u32,
    height: u32,
) -> *mut c_char {
    let t0 = Instant::now();
    let (buf, w, h) = match unsafe { validate_image_ptr(pixels, width, height) } {
        Ok(v) => v,
        Err(msg) => return err_json(&msg),
    };

    // 커스텀 경로가 없으면 순수 정수 SNDet v2 (`SND2`) 우선 사용
    if weights_path.is_null() {
        if let Some(snd2) = snn_2d_detector::PureIntSnd2Detector::load_default_cached() {
            let lines = snd2.detect_lines(buf, w, h);
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            let mut json = format!(
                "{{\"ok\":true,\"engine\":\"SND2-PureInt\",\"count\":{},\"lines\":[",
                lines.len()
            );
            for (i, ln) in lines.iter().enumerate() {
                if i > 0 {
                    json.push(',');
                }
                json.push_str(&format!(
                    "{{\"x\":{},\"y\":{},\"width\":{},\"height\":{},\"spikeDensity\":{:.4},\"isHeading\":{},\"isChrome\":{},\"isTable\":{}}}",
                    ln.x,
                    ln.y,
                    ln.width,
                    ln.height,
                    (ln.spike_density_q12 as f32) / 4096.0,
                    ln.is_heading,
                    ln.is_chrome,
                    ln.is_table
                ));
            }
            json.push_str(&format!("],\"durationMs\":{:.3}}}", ms));
            return to_c_string_ptr(json);
        }
    }

    let custom_weights = if !weights_path.is_null() {
        match unsafe { CStr::from_ptr(weights_path) }.to_str() {
            Ok(s) if !s.trim().is_empty() => match Snn2DDetectorWeights::load_from_file(s) {
                Ok(cw) => Some(cw),
                Err(e) => return err_json(&e),
            },
            _ => None,
        }
    } else {
        None
    };

    let lines = detect_text_lines_snn_2d(buf, w, h, custom_weights.as_ref());
    let ms = t0.elapsed().as_secs_f64() * 1000.0;
    let mut json = format!("{{\"ok\":true,\"count\":{},\"lines\":[", lines.len());
    for (i, ln) in lines.iter().enumerate() {
        if i > 0 {
            json.push(',');
        }
        json.push_str(&format!(
            "{{\"x\":{},\"y\":{},\"width\":{},\"height\":{},\"spikeDensity\":{:.4}}}",
            ln.x, ln.y, ln.width, ln.height, ln.spike_density
        ));
    }
    json.push_str(&format!("],\"durationMs\":{:.3}}}", ms));
    to_c_string_ptr(json)
}

/// RPi 3B+ & SNN v2 메모리/압축 진단 C ABI (중복 제거된 상주 RAM 및 8-State + OCP MX 패킹 비율 조회)
///
/// # Safety
/// `weights_path`는 유효한 UTF-8 C 문자열이어야 합니다.
#[no_mangle]
pub unsafe extern "C" fn snn_ocr_inspect_model_v2(weights_path: *const c_char) -> *mut c_char {
    if weights_path.is_null() {
        return err_json("가중치 파일 경로 포인터가 null입니다.");
    }
    let path_str = match unsafe { CStr::from_ptr(weights_path) }.to_str() {
        Ok(s) => s,
        Err(_) => return err_json("가중치 경로가 유효한 UTF-8이 아닙니다."),
    };
    let model = match SnnOcrModel::load_cached(path_str) {
        Ok(m) => m,
        Err(e) => return err_json(&e),
    };
    let (ctc_8state_bytes, ratio_8state, zero_fp32, fp32_bytes, quant_fmt) =
        if let Some(z) = model.zero_fp32_model() {
            let i8_ctc_bytes = z.primary.ctc_head.weight_i8.len()
                + (z.primary.ctc_head.unit_q20.len() + z.primary.ctc_head.bias_q12.len()) * 4;
            let raw_fp32_ctc = (z.vocab_size * z.d_model + z.vocab_size) * 4;
            let est_8state = (z.vocab_size * z.d_model * 4) / 8 + z.vocab_size * 4 + 64;
            let ratio = (raw_fp32_ctc as f32) / (est_8state.max(1) as f32);
            let _ = i8_ctc_bytes;
            (est_8state, ratio, true, 0usize, "SNI8")
        } else {
            let ctc_packed = match Packed8StateMxMatrix::from_fp32_row_major(
                &model.ctc_head.weight,
                &model.ctc_head.bias,
                model.ctc_head.out_d,
                model.ctc_head.in_d,
                model.head_lif_theta,
            ) {
                Ok(p) => p,
                Err(e) => return err_json(&e),
            };
            (
                ctc_packed.memory_bytes(),
                ctc_packed.compression_ratio_vs_fp32(),
                false,
                model.memory_footprint_bytes(),
                "SNOC_FP32",
            )
        };

    to_c_string_ptr(format!(
        "{{\"ok\":true,\"vocabSize\":{},\"dModel\":{},\"numBlocks\":{},\"timeSteps\":{},\"formatVersion\":{},\"expertCount\":{},\"memoryBytes\":{},\"fp32WeightBytes\":{},\"zeroFp32\":{},\"quantFormat\":\"{}\",\"ctcHead8StateBytes\":{},\"compressionRatio8State\":{:.3},\"zeroFlopsAlifReady\":true}}",
        model.vocab_size,
        model.d_model,
        model.num_blocks,
        model.time_steps,
        model.format_version,
        model.expert_count(),
        model.memory_footprint_bytes(),
        fp32_bytes,
        zero_fp32,
        quant_fmt,
        ctc_8state_bytes,
        ratio_8state
    ))
}

/// 원시 PDF 벡터 선분·음영 사각형·글리프 `Q4` 바이너리 패킷을 받아 복원된 HTML `<table>` 배열 JSON을 반환합니다.
///
/// # Safety
/// `packet_ptr`는 최소 `packet_len` 바이트 이상의 유효한 읽기 버퍼여야 합니다.
#[no_mangle]
pub unsafe extern "C" fn snn_ocr_reconstruct_pdf_tables_q4(
    packet_ptr: *const u8,
    packet_len: u32,
) -> *mut c_char {
    let t0 = Instant::now();
    if packet_ptr.is_null() || packet_len < 28 {
        return err_json("유효하지 않은 PDFV 패킷 포인터 또는 길이입니다.");
    }
    let slice = unsafe { slice::from_raw_parts(packet_ptr, packet_len as usize) };
    let tables = match pdf_vector_table::reconstruct_pdf_tables_from_packet(slice) {
        Ok(t) => t,
        Err(msg) => return err_json(msg),
    };

    let dur_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let mut json = String::with_capacity(256 + tables.len() * 512);
    json.push_str("{\"ok\":true,\"tables\":[");
    for (idx, tbl) in tables.iter().enumerate() {
        if idx > 0 {
            json.push(',');
        }
        let _ = write!(
            json,
            "{{\"x0Q4\":{},\"y0Q4\":{},\"x1Q4\":{},\"y1Q4\":{},\"rows\":{},\"cols\":{},\"populatedCells\":{},\"ruledScore\":{},\"html\":{}}}",
            tbl.x0_q4,
            tbl.y0_q4,
            tbl.x1_q4,
            tbl.y1_q4,
            tbl.rows,
            tbl.cols,
            tbl.populated_cells,
            tbl.ruled_score,
            json_escape(&tbl.html),
        );
    }
    let _ = write!(json, "],\"durationMs\":{:.3}}}", dur_ms);
    to_c_string_ptr(json)
}

/// 학습-추론 분포 불일치(Train-Test Skew) 0% 달성을 위한 순수 정수 전처리 C ABI 브리지
///
/// # Safety
/// `pixels`는 `src_w * src_h` 바이트 이상, `out_buf`는 `out_cap` 바이트 이상의 유효한 쓰기 버퍼여야 합니다.
#[no_mangle]
pub unsafe extern "C" fn snn_ocr_preprocess_line_u8_ffi(
    pixels: *const u8,
    src_w: u32,
    src_h: u32,
    dst_h: u32,
    max_w: u32,
    out_buf: *mut u8,
    out_cap: u32,
) -> i32 {
    if pixels.is_null() || out_buf.is_null() || src_w == 0 || src_h == 0 {
        return -1;
    }
    let w = src_w as usize;
    let h = src_h as usize;
    if w > MAX_IMAGE_DIM || h > MAX_IMAGE_DIM || w.saturating_mul(h) > MAX_IMAGE_PIXELS {
        return -2;
    }
    let src = unsafe { slice::from_raw_parts(pixels, w * h) };
    let (ink, oh, ow) = snn_zero_fp32::ZeroFp32SnnModel::preprocess_line_u8_with_dims(
        src,
        w,
        h,
        dst_h as usize,
        max_w as usize,
    );
    let needed = oh.saturating_mul(ow);
    if needed > out_cap as usize || ink.len() < needed {
        return -3;
    }
    let dst = unsafe { slice::from_raw_parts_mut(out_buf, needed) };
    dst.copy_from_slice(&ink[..needed]);
    ow as i32
}

/// 범용 이미지(PNG/JPEG/WebP/BMP/GIF/TIFF) 헤더에서 너비·높이 조회 (C ABI)
///
/// # Safety
/// `bytes`는 `len` 바이트 이상의 유효한 읽기 버퍼, `out_w`/`out_h`는 유효한 쓰기 포인터여야 합니다.
#[no_mangle]
pub unsafe extern "C" fn snn_ocr_probe_image_dims(
    bytes: *const u8,
    len: u32,
    out_w: *mut u32,
    out_h: *mut u32,
) -> i32 {
    if bytes.is_null() || out_w.is_null() || out_h.is_null() || len == 0 {
        return -1;
    }
    let slice_bytes = unsafe { slice::from_raw_parts(bytes, len as usize) };
    let cursor = std::io::Cursor::new(slice_bytes);
    let reader = match image::ImageReader::new(cursor).with_guessed_format() {
        Ok(r) => r,
        Err(_) => return -2,
    };
    let (w, h) = match reader.into_dimensions() {
        Ok(d) => d,
        Err(_) => return -3,
    };
    if w == 0 || h == 0 || (w as usize) > MAX_IMAGE_DIM || (h as usize) > MAX_IMAGE_DIM
        || (w as usize).saturating_mul(h as usize) > MAX_IMAGE_PIXELS
    {
        return -4;
    }
    unsafe {
        *out_w = w;
        *out_h = h;
    }
    0
}

/// 범용 이미지(PNG/JPEG/WebP/BMP/GIF/TIFF)를 8비트 그레이스케일 버퍼로 디코딩 (C ABI)
///
/// # Safety
/// `bytes`는 `len` 바이트 이상, `out_buf`는 `out_cap` 바이트 이상, `out_w`/`out_h`는 유효한 쓰기 포인터여야 합니다.
#[no_mangle]
pub unsafe extern "C" fn snn_ocr_decode_image_to_gray(
    bytes: *const u8,
    len: u32,
    out_buf: *mut u8,
    out_cap: u32,
    out_w: *mut u32,
    out_h: *mut u32,
) -> i32 {
    if bytes.is_null() || out_buf.is_null() || out_w.is_null() || out_h.is_null() || len == 0 {
        return -1;
    }
    let slice_bytes = unsafe { slice::from_raw_parts(bytes, len as usize) };
    let dyn_img = match image::load_from_memory(slice_bytes) {
        Ok(im) => im,
        Err(_) => return -2,
    };
    let gray = dyn_img.into_luma8();
    let (w, h) = gray.dimensions();
    let needed = (w as usize).saturating_mul(h as usize);
    if w == 0 || h == 0 || (w as usize) > MAX_IMAGE_DIM || (h as usize) > MAX_IMAGE_DIM
        || needed > MAX_IMAGE_PIXELS
    {
        return -3;
    }
    if needed > out_cap as usize {
        return -4;
    }
    let dst = unsafe { slice::from_raw_parts_mut(out_buf, needed) };
    dst.copy_from_slice(gray.as_raw());
    unsafe {
        *out_w = w;
        *out_h = h;
    }
    needed as i32
}

/// 순수 정수 전처리 비전 필터 파이프라인 적용 (`shadow | unrule | sharpen | sauvola`, C ABI)
///
/// # Safety
/// `pixels`와 `out_buf`는 각각 `width * height` 바이트 이상의 유효한 버퍼여야 합니다.
#[no_mangle]
pub unsafe extern "C" fn snn_ocr_apply_image_filters(
    pixels: *const u8,
    width: u32,
    height: u32,
    filter_mask: u32,
    out_buf: *mut u8,
) -> i32 {
    if pixels.is_null() || out_buf.is_null() || width == 0 || height == 0 {
        return -1;
    }
    let w = width as usize;
    let h = height as usize;
    let total = w.saturating_mul(h);
    if w > MAX_IMAGE_DIM || h > MAX_IMAGE_DIM || total > MAX_IMAGE_PIXELS {
        return -2;
    }
    let src = unsafe { slice::from_raw_parts(pixels, total) };
    let filtered = image_filters::apply_filter_pipeline(src, w, h, filter_mask);
    let dst = unsafe { slice::from_raw_parts_mut(out_buf, total) };
    dst.copy_from_slice(&filtered);
    0
}

/// C ABI가 할당한 JSON 문자열 포인터를 안전하게 해제
///
/// # Safety
/// `ptr`은 본 라이브러리가 반환한 `*mut c_char`이거나 null이어야 합니다.
#[no_mangle]
pub unsafe extern "C" fn snn_ocr_free_string(ptr: *mut c_char) {
    if !ptr.is_null() {
        unsafe {
            let _ = CString::from_raw(ptr);
        }
    }
}
