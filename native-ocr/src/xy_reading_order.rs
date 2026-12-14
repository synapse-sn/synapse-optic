//! 스파이크 밀도 투영 기반 재귀적 XY-Cut++ 다단 읽기 순서 및 제목 계층 분류기
use crate::config::{
    HEADING_H1_RATIO, HEADING_H2_RATIO, XY_BAND_GAP_HEIGHT_RATIO, XY_BAND_GAP_MIN_PX,
    XY_COLUMN_GAP_MIN_PX, XY_LINE_GAP_MIN_PX, XY_LINE_PADDING_PX, XY_MIN_LINE_HEIGHT_PX,
};
use crate::retina_inkcoder::RetinaSpikeResult;
use crate::v1_table_grid::{BBox, TableGrid};

/// 레이아웃 요소 유형
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BlockKind {
    H1,
    H2,
    Paragraph,
    Table,
}

impl BlockKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            BlockKind::H1 => "h1",
            BlockKind::H2 => "h2",
            BlockKind::Paragraph => "p",
            BlockKind::Table => "table",
        }
    }
}

/// 읽기 순서(order)가 부여된 문서 블록
#[derive(Debug, Clone)]
pub struct LayoutBlock {
    pub order: usize,
    pub kind: BlockKind,
    pub bbox: BBox,
    pub table_index: Option<usize>,
    pub spike_density: f32,
}

/// XY-Cut++ 전체 레이아웃 분석 결과
#[derive(Debug, Clone)]
pub struct LayoutAnalysisResult {
    pub blocks: Vec<LayoutBlock>,
}

fn is_inside_any_table(x: usize, y: usize, tables: &[TableGrid]) -> bool {
    let margin = 2usize;
    for t in tables {
        let b = t.bbox;
        if x + margin >= b.x
            && x <= b.x + b.width + margin
            && y + margin >= b.y
            && y <= b.y + b.height + margin
        {
            return true;
        }
    }
    false
}

fn erase_thin_ruling_lines(mask: &mut [u8], w: usize, h: usize) {
    let min_hlen = 65usize;
    let min_vlen = 45usize;
    let mut to_erase: Vec<usize> = Vec::new();

    // 긴 수평 구분선 제거 (양측 ±7px 모두 여백인 얇은 실선만 제거해 글자/사각 블록 보호)
    for y in 0..h {
        let row_off = y * w;
        let mut x = 0usize;
        while x < w {
            if mask[row_off + x] == 0 {
                x += 1;
                continue;
            }
            let start = x;
            let mut end = x;
            let mut gaps = 0usize;
            x += 1;
            while x < w {
                if mask[row_off + x] > 0 {
                    end = x;
                    gaps = 0;
                } else {
                    gaps += 1;
                    if gaps > 3 {
                        break;
                    }
                }
                x += 1;
            }
            let seg_len = end + 1 - start;
            if seg_len >= min_hlen {
                let mut thin_ok = 0usize;
                for xx in start..=end {
                    let up_clear = y < 7 || mask[(y - 7) * w + xx] == 0;
                    let dn_clear = y + 7 >= h || mask[(y + 7) * w + xx] == 0;
                    if up_clear && dn_clear {
                        thin_ok += 1;
                    }
                }
                if thin_ok * 2 >= seg_len {
                    for xx in start..=end {
                        let up_clear = y < 7 || mask[(y - 7) * w + xx] == 0;
                        let dn_clear = y + 7 >= h || mask[(y + 7) * w + xx] == 0;
                        if up_clear && dn_clear {
                            for yy in y.saturating_sub(4)..=(y + 4).min(h - 1) {
                                if mask[yy * w + xx] > 0 {
                                    to_erase.push(yy * w + xx);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // 긴 수직 다단 분할선 제거 (양측 ±8px 모두 여백인 얇은 세로선 제거)
    for x in 0..w {
        let mut y = 0usize;
        while y < h {
            if mask[y * w + x] == 0 {
                y += 1;
                continue;
            }
            let start = y;
            let mut end = y;
            let mut gaps = 0usize;
            y += 1;
            while y < h {
                if mask[y * w + x] > 0 {
                    end = y;
                    gaps = 0;
                } else {
                    gaps += 1;
                    if gaps > 3 {
                        break;
                    }
                }
                y += 1;
            }
            let seg_len = end + 1 - start;
            if seg_len >= min_vlen {
                let mut thin_ok = 0usize;
                for yy in start..=end {
                    let l_clear = x < 8 || mask[yy * w + x - 8] == 0;
                    let r_clear = x + 8 >= w || mask[yy * w + x + 8] == 0;
                    if l_clear && r_clear {
                        thin_ok += 1;
                    }
                }
                if thin_ok * 2 >= seg_len {
                    for xx in x.saturating_sub(4)..=(x + 4).min(w - 1) {
                        for yy in start..=end {
                            if mask[yy * w + xx] > 0 {
                                to_erase.push(yy * w + xx);
                            }
                        }
                    }
                }
            }
        }
    }

    // 중앙 여백 거터(gutter)로 둘러싸인 미세 기울기/안티앨리어싱 2단 세로 분할선 제거 (수능·논문 대응)
    if w >= 420 && h >= 180 {
        let y_lo = h / 14;
        let y_hi = (h * 13) / 14;
        let span_y = y_hi.saturating_sub(y_lo).max(1);
        let x_lo = (w * 3) / 10;
        let x_hi = (w * 7) / 10;
        for xc in x_lo..x_hi {
            if xc < 26 || xc + 26 >= w {
                continue;
            }
            let mut ridge_rows = 0usize;
            let mut gutter_noise_rows = 0usize;
            for yy in y_lo..y_hi {
                let row = &mask[yy * w..(yy + 1) * w];
                let has_ridge = row[xc.saturating_sub(2)..=(xc + 2)].iter().any(|&v| v > 0);
                let l_dirty = row[(xc - 24)..(xc - 7)].iter().any(|&v| v > 0);
                let r_dirty = row[(xc + 8)..=(xc + 24)].iter().any(|&v| v > 0);
                if has_ridge {
                    ridge_rows += 1;
                }
                if l_dirty || r_dirty {
                    gutter_noise_rows += 1;
                }
            }
            if ridge_rows * 100 >= span_y * 20 && gutter_noise_rows * 100 <= span_y * 8 {
                for yy in 0..h {
                    let row = &mask[yy * w..(yy + 1) * w];
                    let l_ok = row[(xc - 20)..(xc - 6)].iter().all(|&v| v == 0);
                    let r_ok = row[(xc + 7)..=(xc + 20)].iter().all(|&v| v == 0);
                    if l_ok && r_ok {
                        for xx in xc.saturating_sub(5)..=(xc + 5) {
                            if mask[yy * w + xx] > 0 {
                                to_erase.push(yy * w + xx);
                            }
                        }
                    }
                }
            }
        }
    }

    for idx in to_erase {
        mask[idx] = 0;
    }
}

/// 수직 구간 [y0..y1], 수평 구간 [x0..x1] 내 비-표 영역 스파이크 마스크 복사 + 구분선 제거
fn build_non_table_mask(retina: &RetinaSpikeResult, tables: &[TableGrid]) -> Vec<u8> {
    let w = retina.width;
    let h = retina.height;
    let mut mask = retina.spike_map.clone();
    if !tables.is_empty() {
        for y in 0..h {
            let row_off = y * w;
            for x in 0..w {
                if mask[row_off + x] > 0 && is_inside_any_table(x, y, tables) {
                    mask[row_off + x] = 0;
                }
            }
        }
    }
    erase_thin_ruling_lines(&mut mask, w, h);
    mask
}

/// 표 박스만 1로 채워 합친 레이아웃 전용 마스크 (제거된 수능 분할선·장식선 제외)
fn build_layout_mask(text_mask: &[u8], w: usize, h: usize, tables: &[TableGrid]) -> Vec<u8> {
    let mut layout_mask = text_mask.to_vec();
    for t in tables {
        let x0 = t.bbox.x.min(w);
        let y0 = t.bbox.y.min(h);
        let x1 = (t.bbox.x + t.bbox.width).min(w);
        let y1 = (t.bbox.y + t.bbox.height).min(h);
        for y in y0..y1 {
            layout_mask[y * w + x0..y * w + x1].fill(1);
        }
    }
    layout_mask
}

/// 수평 스파이크 투영에 기반해 gap >= min_gap 인 구간으로 Y-대역 분할 (고립 1픽셀 노이즈 무시)
fn split_y_intervals(
    mask: &[u8],
    img_w: usize,
    x0: usize,
    y0: usize,
    x1: usize,
    y1: usize,
    min_gap: usize,
) -> Vec<(usize, usize)> {
    let span_x = x1.saturating_sub(x0);
    let min_row_hits = if span_x >= 120 { 2 } else { 1 };
    let mut active_rows = Vec::with_capacity(y1 - y0);
    for y in y0..y1 {
        let row = &mask[y * img_w + x0..y * img_w + x1];
        let cnt = row.iter().filter(|&&v| v > 0).count();
        active_rows.push(cnt >= min_row_hits);
    }

    let mut intervals = Vec::new();
    let mut i = 0usize;
    while i < active_rows.len() {
        if !active_rows[i] {
            i += 1;
            continue;
        }
        let start = i;
        let mut end = i;
        let mut gap = 0usize;
        i += 1;
        while i < active_rows.len() {
            if active_rows[i] {
                end = i;
                gap = 0;
            } else {
                gap += 1;
                if gap >= min_gap {
                    break;
                }
            }
            i += 1;
        }
        intervals.push((y0 + start, y0 + end + 1));
    }
    intervals
}

/// 수직 스파이크 투영으로 다단(좌우 컬럼) 분리 (고립 1픽셀 노이즈 무시)
fn split_x_columns(
    mask: &[u8],
    img_w: usize,
    x0: usize,
    y0: usize,
    x1: usize,
    y1: usize,
    min_col_gap: usize,
) -> Vec<(usize, usize)> {
    let span_x = x1.saturating_sub(x0);
    let span_y = y1.saturating_sub(y0);
    if span_x <= min_col_gap * 2 {
        return vec![(x0, x1)];
    }

    let min_col_hits = if span_y >= 120 { 2 } else { 1 };
    let mut col_counts = vec![0usize; span_x];
    for y in y0..y1 {
        let row = &mask[y * img_w + x0..y * img_w + x1];
        for (dx, &v) in row.iter().enumerate() {
            if v > 0 {
                col_counts[dx] += 1;
            }
        }
    }

    let mut cols = Vec::new();
    let mut i = 0usize;
    while i < span_x {
        if col_counts[i] < min_col_hits {
            i += 1;
            continue;
        }
        let start = i;
        let mut end = i;
        let mut gap = 0usize;
        i += 1;
        while i < span_x {
            if col_counts[i] >= min_col_hits {
                end = i;
                gap = 0;
            } else {
                gap += 1;
                if gap >= min_col_gap {
                    break;
                }
            }
            i += 1;
        }
        cols.push((x0 + start, x0 + end + 1));
    }

    if cols.is_empty() {
        vec![(x0, x1)]
    } else {
        cols
    }
}

/// 접촉된 하강획 등으로 합쳐진 다중 행 블록을 최소 스파이크 골짜기에서 재귀 분할
fn split_tall_line_by_valley(
    mask: &[u8],
    w: usize,
    cx0: usize,
    cx1: usize,
    ly0: usize,
    ly1: usize,
    est_line_h: usize,
    out: &mut Vec<(usize, usize)>,
) {
    let h = ly1.saturating_sub(ly0);
    let max_single_h = ((est_line_h as f32) * 1.72).round() as usize;
    if h <= max_single_h.max(28) {
        out.push((ly0, ly1));
        return;
    }

    let min_step = (est_line_h.max(12) * 2) / 3;
    if ly1 <= ly0 + min_step * 2 {
        out.push((ly0, ly1));
        return;
    }

    let mut row_counts = vec![0usize; h];
    let mut peak = 0usize;
    for dy in 0..h {
        let cnt = mask[(ly0 + dy) * w + cx0..(ly0 + dy) * w + cx1]
            .iter()
            .filter(|&&v| v > 0)
            .count();
        row_counts[dy] = cnt;
        if cnt > peak {
            peak = cnt;
        }
    }

    let force_split = h > est_line_h.max(12) * 4;
    let search_lo = if force_split { (h / 4).max(min_step) } else { min_step };
    let search_hi = if force_split { (h * 3 / 4).min(h - min_step) } else { h - min_step };
    if search_lo >= search_hi {
        out.push((ly0, ly1));
        return;
    }

    let mut best_dy = search_lo;
    let mut best_val = usize::MAX;
    for dy in search_lo..search_hi {
        if row_counts[dy] < best_val {
            best_val = row_counts[dy];
            best_dy = dy;
        }
    }

    if force_split || best_val * 5 <= peak * 2 {
        let split_y = ly0 + best_dy;
        split_tall_line_by_valley(mask, w, cx0, cx1, ly0, split_y, est_line_h, out);
        split_tall_line_by_valley(mask, w, cx0, cx1, split_y, ly1, est_line_h, out);
    } else {
        out.push((ly0, ly1));
    }
}

/// 라인 [x0..x1, y0..y1] 의 좌우 실제 잉크 경계를 타이트하게 트리밍
fn trim_line_bbox(
    mask: &[u8],
    img_w: usize,
    img_h: usize,
    x0: usize,
    y0: usize,
    x1: usize,
    y1: usize,
) -> Option<(BBox, f32)> {
    let mut min_x = x1;
    let mut max_x = x0;
    let mut spike_hits = 0usize;

    for y in y0..y1 {
        let row_off = y * img_w;
        for x in x0..x1 {
            if mask[row_off + x] > 0 {
                spike_hits += 1;
                if x < min_x {
                    min_x = x;
                }
                if x > max_x {
                    max_x = x;
                }
            }
        }
    }

    if spike_hits == 0 || max_x < min_x {
        return None;
    }

    let tx0 = min_x.saturating_sub(XY_LINE_PADDING_PX);
    let ty0 = y0.saturating_sub(XY_LINE_PADDING_PX);
    let tx1 = (max_x + 1 + XY_LINE_PADDING_PX).min(img_w);
    let ty1 = (y1 + XY_LINE_PADDING_PX).min(img_h);
    let bw = tx1.saturating_sub(tx0);
    let bh = ty1.saturating_sub(ty0);

    if bh < XY_MIN_LINE_HEIGHT_PX || bw < 4 {
        return None;
    }

    let area = (bw * bh).max(1) as f32;
    Some((
        BBox {
            x: tx0,
            y: ty0,
            width: bw,
            height: bh,
        },
        spike_hits as f32 / area,
    ))
}

/// 후보 X-컬럼 분할이 실제 다단 문서(2단/3단 본문 또는 표 포함)인지 검증하고,
/// 큰 글씨·손글씨의 일반 어절 띄어쓰기 공백이 수직 컬럼으로 오분할된 경우 인접 구간을 병합합니다.
fn merge_spurious_word_gap_columns(
    cols: Vec<(usize, usize)>,
    text_mask: &[u8],
    img_w: usize,
    by0: usize,
    by1: usize,
    tables: &[TableGrid],
) -> Vec<(usize, usize)> {
    if cols.len() <= 1 {
        return cols;
    }
    // 실질적인 다단 컬럼 최소 폭: 페이지 폭의 18% 이상(소형 테스트 이미지 호환을 위해 상한 완화 포함)
    let min_true_col_w = ((img_w * 18) / 100).max(48);
    let col_has_table = |cx0: usize, cx1: usize| -> bool {
        tables.iter().any(|t| {
            let tx = t.bbox.x + t.bbox.width / 2;
            let ty = t.bbox.y + t.bbox.height / 2;
            tx >= cx0 && tx < cx1 && ty >= by0 && ty < by1
        })
    };
    let col_line_count = |cx0: usize, cx1: usize| -> usize {
        split_y_intervals(text_mask, img_w, cx0, by0, cx1, by1, XY_LINE_GAP_MIN_PX).len()
    };

    let mut valid_prose_cols = 0usize;
    let mut any_tbl = false;
    for &(cx0, cx1) in &cols {
        if col_has_table(cx0, cx1) {
            any_tbl = true;
            valid_prose_cols += 1;
        } else if cx1.saturating_sub(cx0) >= min_true_col_w && col_line_count(cx0, cx1) >= 2 {
            valid_prose_cols += 1;
        }
    }

    // 표도 없고 2개 이상의 진정한 다행 컬럼도 성립하지 않으면(예: 손글씨 어절 간격 정렬) 단일 폭으로 유지
    if !any_tbl && valid_prose_cols < 2 {
        let first_x0 = cols.first().map(|c| c.0).unwrap_or(0);
        let last_x1 = cols.last().map(|c| c.1).unwrap_or(img_w);
        return vec![(first_x0, last_x1)];
    }

    // 진정한 다단 중에서도 좁은 파편(문항 번호·인용 부호 단독 분리 등)은 가장 가까운 인접 컬럼에 흡수
    let mut merged: Vec<(usize, usize)> = Vec::with_capacity(cols.len());
    for (cx0, cx1) in cols {
        let cw = cx1.saturating_sub(cx0);
        if cw < min_true_col_w / 2 && !col_has_table(cx0, cx1) {
            if let Some(last) = merged.last_mut() {
                if cx0.saturating_sub(last.1) <= min_true_col_w {
                    last.1 = cx1;
                    continue;
                }
            }
        }
        merged.push((cx0, cx1));
    }
    merged
}

/// 페이지 전체에서 표 + 다단 텍스트 라인을 XY-Cut++ 순서대로 추출하고 제목 계층을 분류합니다.
pub fn analyze_reading_order(
    retina: &RetinaSpikeResult,
    tables: &[TableGrid],
) -> LayoutAnalysisResult {
    let w = retina.width;
    let h = retina.height;
    if w == 0 || h == 0 {
        return LayoutAnalysisResult { blocks: Vec::new() };
    }

    let text_mask = build_non_table_mask(retina, tables);
    // 본문 행 높이에 비례한 적응형 대역 임계치로 다단 본문의 정상 행간이 수평 대역으로 쪼개지지 않게 보호
    let raw_line_runs = split_y_intervals(&text_mask, w, 0, 0, w, h, XY_LINE_GAP_MIN_PX);
    let mut run_heights: Vec<usize> = raw_line_runs
        .iter()
        .map(|(y0, y1)| y1.saturating_sub(*y0))
        .filter(|&lh| lh >= XY_MIN_LINE_HEIGHT_PX)
        .collect();
    run_heights.sort_unstable();
    let est_line_h = if run_heights.is_empty() {
        14usize
    } else {
        run_heights[(run_heights.len() - 1) / 2]
    };
    let adaptive_band_gap = XY_BAND_GAP_MIN_PX
        .max(((est_line_h as f32) * XY_BAND_GAP_HEIGHT_RATIO).round() as usize);

    // 구분선을 제거하고 표 박스만 결합한 레이아웃 마스크로 Y-대역 -> X-컬럼 재귀 분할
    let layout_mask = build_layout_mask(&text_mask, w, h, tables);
    let bands = split_y_intervals(&layout_mask, w, 0, 0, w, h, adaptive_band_gap);

    let mut raw_text_items: Vec<(BBox, f32)> = Vec::new();
    let mut placed_tables = vec![false; tables.len()];
    let mut ordered_items: Vec<(Option<usize>, BBox, f32)> = Vec::new();

    let single_line_col_gap = (w / 4).max(XY_COLUMN_GAP_MIN_PX * 4);
    let scaled_multi_col_gap = XY_COLUMN_GAP_MIN_PX
        .max((est_line_h * 14) / 10)
        .max(w / 28);

    for (by0, by1) in bands {
        let band_lines = split_y_intervals(&text_mask, w, 0, by0, w, by1, XY_LINE_GAP_MIN_PX);
        let is_multiline_band = band_lines.len() >= 2;
        let band_col_gap = if is_multiline_band {
            scaled_multi_col_gap
        } else {
            single_line_col_gap
        };
        let raw_cols = split_x_columns(&layout_mask, w, 0, by0, w, by1, band_col_gap);
        let cols = merge_spurious_word_gap_columns(raw_cols, &text_mask, w, by0, by1, tables);

        for (cx0, cx1) in cols {
            let sub_bands = if by1.saturating_sub(by0) > est_line_h.max(12) * 4
                && cx1.saturating_sub(cx0) > 280
            {
                split_y_intervals(&layout_mask, w, cx0, by0, cx1, by1, adaptive_band_gap)
            } else {
                vec![(by0, by1)]
            };

            for (sby0, sby1) in sub_bands {
                let sub_cols = if sby1.saturating_sub(sby0) > est_line_h.max(12) * 4
                    && cx1.saturating_sub(cx0) > (w * 55) / 100
                {
                    let raw_sub = split_x_columns(&layout_mask, w, cx0, sby0, cx1, sby1, scaled_multi_col_gap);
                    merge_spurious_word_gap_columns(raw_sub, &text_mask, w, sby0, sby1, tables)
                } else {
                    vec![(cx0, cx1)]
                };

                for (scx0, scx1) in sub_cols {
                    let mut local_elements: Vec<(usize, Option<usize>, BBox, f32)> = Vec::new();

                    for (t_idx, tbl) in tables.iter().enumerate() {
                        if placed_tables[t_idx] {
                            continue;
                        }
                        let cy = tbl.bbox.y + tbl.bbox.height / 2;
                        let cx = tbl.bbox.x + tbl.bbox.width / 2;
                        if cy >= sby0 && cy < sby1 && cx >= scx0 && cx < scx1 {
                            placed_tables[t_idx] = true;
                            local_elements.push((tbl.bbox.y, Some(t_idx), tbl.bbox, 0.0));
                        }
                    }

                    let line_ys = split_y_intervals(
                        &text_mask,
                        w,
                        scx0,
                        sby0,
                        scx1,
                        sby1,
                        XY_LINE_GAP_MIN_PX,
                    );
                    let mut refined_ys: Vec<(usize, usize)> = Vec::new();
                    for (ly0, ly1) in line_ys {
                        split_tall_line_by_valley(
                            &text_mask,
                            w,
                            scx0,
                            scx1,
                            ly0,
                            ly1,
                            est_line_h,
                            &mut refined_ys,
                        );
                    }
                    for (ry0, ry1) in refined_ys {
                        if let Some((bbox, density)) =
                            trim_line_bbox(&text_mask, w, h, scx0, ry0, scx1, ry1)
                        {
                            raw_text_items.push((bbox, density));
                            local_elements.push((bbox.y, None, bbox, density));
                        }
                    }

                    local_elements.sort_by_key(|item| item.0);
                    for (_, t_idx, bbox, density) in local_elements {
                        ordered_items.push((t_idx, bbox, density));
                    }
                }
            }
        }
    }

    // 혹시 대역 밖에 남은 표가 있다면 y좌표 순으로 추가
    for (t_idx, tbl) in tables.iter().enumerate() {
        if !placed_tables[t_idx] {
            ordered_items.push((Some(t_idx), tbl.bbox, 0.0));
        }
    }

    // 중앙값 라인 높이 및 중앙값 스파이크 밀도 계산 (볼드 소제목 H2 복원율 향상)
    let mut heights: Vec<usize> = raw_text_items.iter().map(|(b, _)| b.height).collect();
    heights.sort_unstable();
    let median_h = if heights.is_empty() {
        16.0f32
    } else {
        heights[heights.len() / 2] as f32
    };
    let mut densities: Vec<f32> = raw_text_items.iter().map(|(_, d)| *d).collect();
    densities.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let median_d = if densities.is_empty() {
        0.25f32
    } else {
        densities[densities.len() / 2]
    };

    let mut blocks = Vec::with_capacity(ordered_items.len());
    for (order, (table_index, bbox, spike_density)) in ordered_items.into_iter().enumerate() {
        let kind = if table_index.is_some() {
            BlockKind::Table
        } else if (bbox.height as f32) <= median_h.max(8.0) * 3.2 && spike_density >= 0.06 {
            let ratio = bbox.height as f32 / median_h.max(8.0);
            if ratio >= HEADING_H1_RATIO {
                BlockKind::H1
            } else if ratio >= HEADING_H2_RATIO
                || (ratio >= 1.10
                    && spike_density >= (median_d * 1.25).max(0.20)
                    && bbox.width < (w * 72) / 100)
            {
                BlockKind::H2
            } else {
                BlockKind::Paragraph
            }
        } else {
            BlockKind::Paragraph
        };

        blocks.push(LayoutBlock {
            order,
            kind,
            bbox,
            table_index,
            spike_density,
        });
    }

    LayoutAnalysisResult { blocks }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::retina_inkcoder::encode_retina_spikes;

    fn fill_rect(buf: &mut [u8], w: usize, x: usize, y: usize, rw: usize, rh: usize) {
        for yy in y..(y + rh) {
            for xx in x..(x + rw) {
                buf[yy * w + xx] = 10;
            }
        }
    }

    #[test]
    fn test_xy_cut_multicolumn_reading_order_and_heading() {
        let w = 400usize;
        let h = 300usize;
        let mut img = vec![255u8; w * h];

        // 상단 전체 폭 대제목 (높이 34px)
        fill_rect(&mut img, w, 40, 20, 260, 34);

        // 중단 2단 컬럼 (Y gap >= 20, X column gap = 50px)
        // 왼쪽 컬럼 줄 1, 줄 2 (높이 16px)
        fill_rect(&mut img, w, 30, 90, 140, 16);
        fill_rect(&mut img, w, 30, 120, 140, 16);

        // 오른쪽 컬럼 줄 1, 줄 2 (높이 16px)
        fill_rect(&mut img, w, 220, 90, 140, 16);
        fill_rect(&mut img, w, 220, 120, 140, 16);

        let retina = encode_retina_spikes(&img, w, h, 4);
        let layout = analyze_reading_order(&retina, &[]);
        assert_eq!(layout.blocks.len(), 5);

        // 순서: 제목(H1) -> 왼쪽1 -> 왼쪽2 -> 오른쪽1 -> 오른쪽2
        assert_eq!(layout.blocks[0].kind, BlockKind::H1);
        assert!(layout.blocks[1].bbox.x < 100 && layout.blocks[1].bbox.y < 110);
        assert!(layout.blocks[2].bbox.x < 100 && layout.blocks[2].bbox.y >= 110);
        assert!(layout.blocks[3].bbox.x >= 200 && layout.blocks[3].bbox.y < 110);
        assert!(layout.blocks[4].bbox.x >= 200 && layout.blocks[4].bbox.y >= 110);
    }

    #[test]
    fn test_xy_cut_wide_line_spacing_two_columns() {
        let w = 960usize;
        let h = 400usize;
        let mut img = vec![255u8; w * h];

        // H1 제목 (y=45, h=30)
        fill_rect(&mut img, w, 80, 45, 360, 30);

        // 2단 본문 (행 높이 18px, 행간 26px > XY_BAND_GAP_MIN_PX=14, 열 간격 80px)
        for &y in &[145usize, 189, 233] {
            fill_rect(&mut img, w, 70, y, 340, 18);
            fill_rect(&mut img, w, 510, y, 360, 18);
        }

        let retina = encode_retina_spikes(&img, w, h, 4);
        let layout = analyze_reading_order(&retina, &[]);
        assert_eq!(layout.blocks.len(), 7);
        assert_eq!(layout.blocks[0].kind, BlockKind::H1);
        // 왼쪽 컬럼 3줄 우선
        assert!(layout.blocks[1].bbox.x < 450 && layout.blocks[1].bbox.y < 170);
        assert!(layout.blocks[2].bbox.x < 450 && layout.blocks[2].bbox.y >= 170 && layout.blocks[2].bbox.y < 220);
        assert!(layout.blocks[3].bbox.x < 450 && layout.blocks[3].bbox.y >= 220);
        // 오른쪽 컬럼 3줄 후속
        assert!(layout.blocks[4].bbox.x >= 450 && layout.blocks[4].bbox.y < 170);
        assert!(layout.blocks[5].bbox.x >= 450 && layout.blocks[5].bbox.y >= 170 && layout.blocks[5].bbox.y < 220);
        assert!(layout.blocks[6].bbox.x >= 450 && layout.blocks[6].bbox.y >= 220);
    }

    #[test]
    fn test_xy_cut_erases_csat_dividers_and_splits_columns() {
        let w = 600usize;
        let h = 420usize;
        let mut img = vec![255u8; w * h];

        // 상단 전체 폭 구분선 (2px)
        fill_rect(&mut img, w, 40, 40, 520, 2);
        // 중앙 세로 다단 분할선 (2px, 높이 300px)
        fill_rect(&mut img, w, 300, 60, 2, 300);

        // 왼쪽 단 2줄
        fill_rect(&mut img, w, 50, 80, 210, 18);
        fill_rect(&mut img, w, 50, 120, 210, 18);

        // 오른쪽 단 <보기> 박스(1px 테두리) + 내부 2줄
        fill_rect(&mut img, w, 330, 80, 220, 1);
        fill_rect(&mut img, w, 330, 170, 220, 1);
        fill_rect(&mut img, w, 330, 80, 1, 91);
        fill_rect(&mut img, w, 550, 80, 1, 91);
        fill_rect(&mut img, w, 350, 96, 170, 18);
        fill_rect(&mut img, w, 350, 134, 170, 18);

        let retina = encode_retina_spikes(&img, w, h, 4);
        let layout = analyze_reading_order(&retina, &[]);
        assert_eq!(layout.blocks.len(), 4);
        assert!(layout.blocks[0].bbox.x < 280);
        assert!(layout.blocks[1].bbox.x < 280);
        assert!(layout.blocks[2].bbox.x >= 320 && layout.blocks[2].bbox.y < 125);
        assert!(layout.blocks[3].bbox.x >= 320 && layout.blocks[3].bbox.y >= 125);
    }

    #[test]
    fn test_xy_cut_preserves_spaced_single_line_title_and_erases_gutter_divider() {
        let w = 640usize;
        let h = 420usize;
        let mut img = vec![255u8; w * h];

        // 상단 자간 넓은 1줄 문서 제목 ("소   견   서" 형태: 글자 사이 36px 간격 > 18px)
        fill_rect(&mut img, w, 180, 24, 28, 28);
        fill_rect(&mut img, w, 244, 24, 28, 28);
        fill_rect(&mut img, w, 308, 24, 28, 28);

        // 중단 4px 두께 안티앨리어싱 중앙 세로 분할선 (x=319..323, y=80..360)
        fill_rect(&mut img, w, 319, 80, 4, 280);

        // 좌측 단 3줄 / 우측 단 3줄
        for &y in &[95usize, 135, 175] {
            fill_rect(&mut img, w, 50, y, 220, 18);
            fill_rect(&mut img, w, 365, y, 220, 18);
        }

        let retina = encode_retina_spikes(&img, w, h, 4);
        let layout = analyze_reading_order(&retina, &[]);
        // 자간 넓은 1줄 제목은 쪼개지지 않고 단일 블록(blocks[0])으로 유지 + 좌 3줄 + 우 3줄 = 총 7블록
        assert_eq!(layout.blocks.len(), 7);
        assert!(layout.blocks[0].bbox.width >= 140);
        assert!(layout.blocks[1].bbox.x < 300);
        assert!(layout.blocks[3].bbox.x < 300);
        assert!(layout.blocks[4].bbox.x >= 340);
        assert!(layout.blocks[6].bbox.x >= 340);
    }

    #[test]
    fn test_xy_cut_keeps_lined_notebook_handwriting_lines_unfragmented() {
        let w = 1200usize;
        let h = 500usize;
        let mut img = vec![255u8; w * h];

        // 줄노트 가로선 3개 + 각 줄 위에 띄어쓰기 간격(44px > 18px)이 있는 5어절 큰 손글씨 배치
        for &base_y in &[120usize, 240, 360] {
            fill_rect(&mut img, w, 40, base_y, 1120, 2);
            for w_idx in 0..5usize {
                let wx = 90 + w_idx * 185; // 단어 폭 130px (< 18% page width), 간격 55px
                fill_rect(&mut img, w, wx, base_y - 28, 130, 36);
            }
        }

        let retina = encode_retina_spikes(&img, w, h, 4);
        let layout = analyze_reading_order(&retina, &[]);
        assert_eq!(
            layout.blocks.len(),
            3,
            "줄노트 위 5어절 손글씨 3줄이 가로선 절단이나 어절 세로 분할 없이 정확히 3개 줄 블록으로 유지되어야 함: got {}",
            layout.blocks.len()
        );
    }
}
