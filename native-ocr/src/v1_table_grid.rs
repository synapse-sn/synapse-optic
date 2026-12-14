//! V1 방향 선택성 시냅스 기반 표 선분 검출 및 병합 셀(rowspan/colspan) HTML 격자 복원기
use crate::config::{
    V1_BOUNDARY_HIT_RATIO, V1_CELL_CROP_INSET_PX, V1_GAP_TOLERANCE_PX, V1_LINE_MERGE_TOL_PX,
    V1_MIN_HLINE_PX, V1_MIN_VLINE_PX, V1_THREE_LINE_GUTTER_MIN_PX, V1_THREE_LINE_MIN_COLS,
    V1_THREE_LINE_MIN_HLINES,
};
use crate::retina_inkcoder::RetinaSpikeResult;

/// 2D 사각 영역 좌표
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BBox {
    pub x: usize,
    pub y: usize,
    pub width: usize,
    pub height: usize,
}

/// 복원된 개별 표 셀 메타데이터
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TableCell {
    pub row: usize,
    pub col: usize,
    pub rowspan: usize,
    pub colspan: usize,
    pub is_header: bool,
    pub bbox: BBox,
}

/// 복원된 표 전체 구조
#[derive(Debug, Clone)]
pub struct TableGrid {
    pub bbox: BBox,
    pub rows: usize,
    pub cols: usize,
    pub cells: Vec<TableCell>,
}

#[derive(Debug, Clone, Copy)]
struct HSegment {
    y: usize,
    x0: usize,
    x1: usize,
}

#[derive(Debug, Clone, Copy)]
struct VSegment {
    x: usize,
    y0: usize,
    y1: usize,
}

/// 수평(0도) 방향 선택성 선분 추출 (세선 검증 포함)
fn detect_horizontal_segments(retina: &RetinaSpikeResult) -> Vec<HSegment> {
    let w = retina.width;
    let h = retina.height;
    let min_len = V1_MIN_HLINE_PX.max(w / 18).min(96);
    let mut raw: Vec<HSegment> = Vec::new();

    for y in 0..h {
        let row = &retina.spike_map[y * w..(y + 1) * w];
        let mut x = 0usize;
        while x < w {
            if row[x] == 0 {
                x += 1;
                continue;
            }
            let start = x;
            let mut end = x;
            let mut gaps = 0usize;
            x += 1;
            while x < w {
                if row[x] > 0 {
                    end = x;
                    gaps = 0;
                } else {
                    gaps += 1;
                    if gaps > V1_GAP_TOLERANCE_PX {
                        break;
                    }
                }
                x += 1;
            }
            let seg_len = end + 1 - start;
            if seg_len >= min_len {
                let mut thin_ok = 0usize;
                for xx in start..=end {
                    let up_clear = y < 4 || retina.spike_map[(y - 4) * w + xx] == 0;
                    let dn_clear = y + 4 >= h || retina.spike_map[(y + 4) * w + xx] == 0;
                    if up_clear && dn_clear {
                        thin_ok += 1;
                    }
                }
                if thin_ok * 5 >= seg_len * 2 {
                    raw.push(HSegment { y, x0: start, x1: end });
                }
            }
        }
    }

    merge_horizontal_segments(raw)
}

fn merge_horizontal_segments(mut raw: Vec<HSegment>) -> Vec<HSegment> {
    if raw.is_empty() {
        return raw;
    }
    raw.sort_by_key(|s| (s.y, s.x0));
    let mut merged: Vec<HSegment> = Vec::new();

    for seg in raw {
        if let Some(existing) = merged.iter_mut().find(|m| {
            m.y.abs_diff(seg.y) <= V1_LINE_MERGE_TOL_PX
                && !(seg.x1 + 3 < m.x0 || seg.x0 > m.x1 + 3)
        }) {
            existing.x0 = existing.x0.min(seg.x0);
            existing.x1 = existing.x1.max(seg.x1);
            existing.y = (existing.y + seg.y) / 2;
        } else {
            merged.push(seg);
        }
    }
    merged
}

/// 수직(90도) 방향 선택성 선분 추출 (세선 검증 및 한글 모음 획 오탐 차단)
fn detect_vertical_segments(retina: &RetinaSpikeResult) -> Vec<VSegment> {
    let w = retina.width;
    let h = retina.height;
    let min_len = if h >= 400 {
        (h / 45).clamp(38, 64)
    } else {
        V1_MIN_VLINE_PX.min((h / 6).max(16))
    };
    let mut raw: Vec<VSegment> = Vec::new();

    for x in 0..w {
        let mut y = 0usize;
        while y < h {
            if retina.spike_map[y * w + x] == 0 {
                y += 1;
                continue;
            }
            let start = y;
            let mut end = y;
            let mut gaps = 0usize;
            y += 1;
            while y < h {
                if retina.spike_map[y * w + x] > 0 {
                    end = y;
                    gaps = 0;
                } else {
                    gaps += 1;
                    if gaps > V1_GAP_TOLERANCE_PX {
                        break;
                    }
                }
                y += 1;
            }
            let seg_len = end + 1 - start;
            if seg_len >= min_len {
                let mut thin_ok = 0usize;
                for yy in start..=end {
                    let left_clear = x < 4 || retina.spike_map[yy * w + x - 4] == 0;
                    let right_clear = x + 4 >= w || retina.spike_map[yy * w + x + 4] == 0;
                    if left_clear && right_clear {
                        thin_ok += 1;
                    }
                }
                if thin_ok * 5 >= seg_len * 2 {
                    raw.push(VSegment { x, y0: start, y1: end });
                }
            }
        }
    }

    merge_vertical_segments(raw)
}

fn merge_vertical_segments(mut raw: Vec<VSegment>) -> Vec<VSegment> {
    if raw.is_empty() {
        return raw;
    }
    raw.sort_by_key(|s| (s.x, s.y0));
    let mut merged: Vec<VSegment> = Vec::new();

    for seg in raw {
        if let Some(existing) = merged.iter_mut().find(|m| {
            m.x.abs_diff(seg.x) <= V1_LINE_MERGE_TOL_PX
                && !(seg.y1 + 3 < m.y0 || seg.y0 > m.y1 + 3)
        }) {
            existing.y0 = existing.y0.min(seg.y0);
            existing.y1 = existing.y1.max(seg.y1);
            existing.x = (existing.x + seg.x) / 2;
        } else {
            merged.push(seg);
        }
    }
    merged
}

fn cluster_coords(mut vals: Vec<usize>, tol: usize) -> Vec<usize> {
    if vals.is_empty() {
        return vals;
    }
    vals.sort_unstable();
    let mut clusters: Vec<usize> = Vec::new();
    let mut sum = vals[0];
    let mut cnt = 1usize;
    let mut anchor = vals[0];

    for &v in &vals[1..] {
        if v.saturating_sub(anchor) <= tol {
            sum += v;
            cnt += 1;
        } else {
            clusters.push(sum / cnt);
            sum = v;
            cnt = 1;
            anchor = v;
        }
    }
    clusters.push(sum / cnt);
    clusters
}

/// 수직 경계선 x_line이 수직 범위 [y_a, y_b]에 실제로 존재하는지 확인
fn has_vertical_wall(v_segs: &[VSegment], x_line: usize, y_a: usize, y_b: usize) -> bool {
    let span = y_b.saturating_sub(y_a);
    if span == 0 {
        return false;
    }
    let mut covered = 0usize;
    for seg in v_segs {
        if seg.x.abs_diff(x_line) <= V1_LINE_MERGE_TOL_PX + 1 {
            let ov_start = seg.y0.max(y_a);
            let ov_end = seg.y1.min(y_b);
            if ov_end > ov_start {
                covered += ov_end - ov_start;
            }
        }
    }
    (covered as f32 / span as f32) >= V1_BOUNDARY_HIT_RATIO
}

/// 수평 경계선 y_line이 수평 범위 [x_a, x_b]에 실제로 존재하는지 확인
fn has_horizontal_wall(h_segs: &[HSegment], y_line: usize, x_a: usize, x_b: usize) -> bool {
    let span = x_b.saturating_sub(x_a);
    if span == 0 {
        return false;
    }
    let mut covered = 0usize;
    for seg in h_segs {
        if seg.y.abs_diff(y_line) <= V1_LINE_MERGE_TOL_PX + 1 {
            let ov_start = seg.x0.max(x_a);
            let ov_end = seg.x1.min(x_b);
            if ov_end > ov_start {
                covered += ov_end - ov_start;
            }
        }
    }
    (covered as f32 / span as f32) >= V1_BOUNDARY_HIT_RATIO
}

/// 교차하는 수평/수직 선분 집합을 연결 요소(표 단위)로 묶어 격자 및 병합 셀을 복원합니다.
pub fn detect_tables(retina: &RetinaSpikeResult) -> Vec<TableGrid> {
    let h_segs = detect_horizontal_segments(retina);
    if h_segs.len() < 2 {
        return Vec::new();
    }
    let v_segs = detect_vertical_segments(retina);
    let mut tables = Vec::new();

    if v_segs.len() < 2 {
        let mut three_line_used = vec![false; h_segs.len()];
        detect_three_line_tables(retina, &h_segs, &mut three_line_used, &mut tables);
        tables.sort_by_key(|t| (t.bbox.y, t.bbox.x));
        return tables;
    }

    // 수평선/수직선 이분 그래프 연결 요소 탐색 (다중 표 지원)
    let mut h_visited = vec![false; h_segs.len()];
    let mut v_visited = vec![false; v_segs.len()];
    let tol = V1_LINE_MERGE_TOL_PX + 2;

    for h_start in 0..h_segs.len() {
        if h_visited[h_start] {
            continue;
        }
        let mut comp_h = Vec::new();
        let mut comp_v = Vec::new();
        let mut stack_h = vec![h_start];
        let mut stack_v = Vec::new();
        h_visited[h_start] = true;

        while !stack_h.is_empty() || !stack_v.is_empty() {
            while let Some(hi) = stack_h.pop() {
                let hs = h_segs[hi];
                comp_h.push(hs);
                for (vi, vs) in v_segs.iter().enumerate() {
                    if !v_visited[vi]
                        && vs.x + tol >= hs.x0
                        && vs.x <= hs.x1 + tol
                        && hs.y + tol >= vs.y0
                        && hs.y <= vs.y1 + tol
                    {
                        v_visited[vi] = true;
                        stack_v.push(vi);
                    }
                }
            }
            while let Some(vi) = stack_v.pop() {
                let vs = v_segs[vi];
                comp_v.push(vs);
                for (hi, hs) in h_segs.iter().enumerate() {
                    if !h_visited[hi]
                        && vs.x + tol >= hs.x0
                        && vs.x <= hs.x1 + tol
                        && hs.y + tol >= vs.y0
                        && hs.y <= vs.y1 + tol
                    {
                        h_visited[hi] = true;
                        stack_h.push(hi);
                    }
                }
            }
        }

        if comp_h.is_empty() || comp_v.is_empty() {
            continue;
        }

        let w_img = retina.width;
        let comp_min_x = comp_h.iter().map(|s| s.x0).min().unwrap_or(0);
        let comp_max_x = comp_h.iter().map(|s| s.x1).max().unwrap_or(0);
        let comp_w = comp_max_x.saturating_sub(comp_min_x);
        let long_hs: Vec<HSegment> = comp_h
            .iter()
            .copied()
            .filter(|s| s.x1 + 1 - s.x0 >= comp_w / 2)
            .collect();
        let (span_x0, span_x1) = if long_hs.is_empty() {
            (comp_min_x, comp_max_x)
        } else {
            (
                long_hs.iter().map(|s| s.x0).min().unwrap_or(comp_min_x),
                long_hs.iter().map(|s| s.x1).max().unwrap_or(comp_max_x),
            )
        };
        let span_x1_clamped = span_x1.min(w_img.saturating_sub(1));
        let span_w = span_x1_clamped.saturating_sub(span_x0).max(1);

        // 좌우 외곽선이 열려 있어 소계선/하단 마감선이 헤더 세로선과 분리된 경우 동일 폭 X-범위 수평선 흡수
        let header_max_y = comp_h.iter().map(|s| s.y).max().unwrap_or(0);
        for (hi2, hs2) in h_segs.iter().enumerate() {
            if h_visited[hi2] || hs2.y <= header_max_y {
                continue;
            }
            if hs2.x0.abs_diff(span_x0) > 24 || hs2.x1.abs_diff(span_x1) > 24 {
                continue;
            }
            let touches_any_v = v_segs.iter().any(|vs| {
                vs.x + tol >= hs2.x0
                    && vs.x <= hs2.x1 + tol
                    && hs2.y + tol >= vs.y0
                    && hs2.y <= vs.y1 + tol
            });
            if touches_any_v {
                continue;
            }
            h_visited[hi2] = true;
            comp_h.push(*hs2);
        }

        if comp_h.len() < 2 {
            continue;
        }

        let mut rows_y = cluster_coords(
            comp_h.iter().map(|s| s.y).collect(),
            V1_LINE_MERGE_TOL_PX + 1,
        );
        let mut cols_x = cluster_coords(
            comp_v.iter().map(|s| s.x).collect(),
            V1_LINE_MERGE_TOL_PX + 1,
        );
        if rows_y.len() < 2 || cols_x.is_empty() {
            continue;
        }
        let raw_v_cluster_cnt = cols_x.len();

        // 열린 좌/우 외곽 경계선 복원
        if cols_x[0] > span_x0 + 20 {
            cols_x.insert(0, span_x0);
        }
        if span_x1 > *cols_x.last().unwrap() + 20 {
            cols_x.push(span_x1);
        }
        if cols_x.len() < 2 {
            continue;
        }

        let phys_rows = rows_y.len() - 1;
        let phys_cols = cols_x.len() - 1;
        let tbl_y0 = rows_y[0];
        let tbl_y1 = *rows_y.last().unwrap();

        // 1) 단일 1x1 사각 박스(<보기> 지문 상자·약품 주의사항 박스·종이 외곽선)는 절대 표로 세분화하지 않음
        if phys_rows == 1 && phys_cols == 1 {
            continue;
        }
        // 2) 좌·우 외곽 세로선 없이 중앙 세로선 1개만 긴 상·하단 배너 가로선과 교차한 2단 시험지 프레임 배제
        if raw_v_cluster_cnt == 1
            && phys_cols == 2
            && phys_rows <= 2
            && tbl_y1.saturating_sub(tbl_y0) * 100 >= retina.height * 44
        {
            continue;
        }
        // 3) 내부 세로 열 구분선이 전혀 없는 단일 열(phys_cols == 1) 다문단 안내 상자(약품 효능·용법 박스, 수능 지문 박스) 배제:
        //    첫 헤더 밴드가 지나치게 높거나(>95px), 상단 헤더 구간(rows_y[0]..rows_y[1])에 다열 공백 분리가 없으면 줄글 상자임
        if phys_cols == 1 {
            let hdr_h = rows_y[1].saturating_sub(rows_y[0]);
            if hdr_h > 95 {
                continue;
            }
            let mut hdr_col_hits = vec![0usize; span_w + 1];
            let mut hdr_active_rows = 0usize;
            for yy in (rows_y[0] + 3)..rows_y[1].saturating_sub(3) {
                let row = &retina.spike_map[yy * w_img..(yy + 1) * w_img];
                let mut any = false;
                for xx in span_x0..=span_x1_clamped {
                    if row[xx] > 0 {
                        hdr_col_hits[xx - span_x0] += 1;
                        any = true;
                    }
                }
                if any {
                    hdr_active_rows += 1;
                }
            }
            let margin_h = 24usize.min(span_w / 6);
            let mut hdr_gutters = 0usize;
            let mut hx = margin_h;
            let hx_end = span_w.saturating_sub(margin_h);
            while hx < hx_end {
                if hdr_col_hits[hx] == 0 {
                    let gs = hx;
                    while hx < hx_end && hdr_col_hits[hx] == 0 {
                        hx += 1;
                    }
                    if hx - gs >= V1_THREE_LINE_GUTTER_MIN_PX {
                        let l_ok = (0..gs).filter(|&k| hdr_col_hits[k] >= 2).count() >= 5;
                        let r_ok = (hx..hdr_col_hits.len()).filter(|&k| hdr_col_hits[k] >= 2).count() >= 5;
                        if l_ok && r_ok {
                            hdr_gutters += 1;
                        }
                    }
                } else {
                    hx += 1;
                }
            }
            if hdr_active_rows == 0 || hdr_gutters == 0 {
                continue;
            }
        }

        // 반-개방형 광폭 표 열 세분화: 세로 실선이 없는 구간(>=88px) 내부에 수직 공백 거터가 존재하고,
        // 실제 데이터 행 밴드에서 거터 좌·우 양쪽에 동시에 값이 나타날 때만 다열로 분할 (회계표 '적요' 단일 문장 열 오분할 원천 방지)
        let body_y0 = if rows_y.len() >= 3 { rows_y[1] } else { tbl_y0 };
        let mut inferred_vcols: Vec<usize> = Vec::new();
        if tbl_y1 > body_y0 + 20 {
            for ck in 0..(cols_x.len() - 1) {
                let cx0 = cols_x[ck];
                let cx1 = cols_x[ck + 1];
                let seg_w = cx1.saturating_sub(cx0);
                if seg_w < 88 {
                    continue;
                }
                // 좌·우 세로 실선과 본문 모든 행 경계에 수평 실선이 100% 그어진 완전 밀폐 격자 열(회계전표 적요 열 등)만 분할 제외
                let left_boxed = has_vertical_wall(&comp_v, cx0, body_y0, tbl_y1);
                let right_boxed = has_vertical_wall(&comp_v, cx1, body_y0, tbl_y1);
                let unruled_tall_band = (1..rows_y.len().saturating_sub(1)).any(|r| {
                    rows_y[r + 1].saturating_sub(rows_y[r]) >= 46
                        || !has_horizontal_wall(&comp_h, rows_y[r + 1], cx0, cx1)
                });
                if left_boxed && right_boxed && rows_y.len() >= 6 && !unruled_tall_band {
                    continue;
                }
                let mut col_hits = vec![0usize; seg_w + 1];
                let mut active_rows_cnt = 0usize;
                let cx1_clamped = cx1.min(w_img.saturating_sub(1));
                for y in (body_y0 + 3)..tbl_y1.saturating_sub(3) {
                    if rows_y.iter().any(|&ry| ry.abs_diff(y) <= 3) {
                        continue;
                    }
                    let row = &retina.spike_map[y * w_img..(y + 1) * w_img];
                    let mut row_any = false;
                    for x in cx0..=cx1_clamped {
                        if row[x] > 0 {
                            col_hits[x - cx0] += 1;
                            row_any = true;
                        }
                    }
                    if row_any {
                        active_rows_cnt += 1;
                    }
                }
                if active_rows_cnt < 10 {
                    continue;
                }
                let noise_tol = (active_rows_cnt / 40).min(1);
                let min_gutter_px = if seg_w < 140 {
                    7usize
                } else {
                    V1_THREE_LINE_GUTTER_MIN_PX
                };
                let min_both_pct = if seg_w < 140 { 65usize } else { 55usize };
                let margin_in = 16usize.min(seg_w / 6);
                let lx_end = seg_w.saturating_sub(margin_in);
                let mut lx = margin_in;
                let mut prev_split_local = 0usize;
                while lx < lx_end {
                    if col_hits[lx] <= noise_tol {
                        let gs = lx;
                        while lx < lx_end && col_hits[lx] <= noise_tol {
                            lx += 1;
                        }
                        if lx - gs >= min_gutter_px {
                            let mid_local = (gs + lx) / 2;
                            let left_ink = (prev_split_local..gs).filter(|&k| col_hits[k] >= 3).count();
                            let right_ink = (lx..col_hits.len()).filter(|&k| col_hits[k] >= 3).count();
                            if left_ink >= 5 && right_ink >= 5 {
                                // 픽셀 y 단위가 아닌 16px 텍스트 줄 밴드 단위로 거터 좌·우 동시 점유율 검증 ('-' 등 낮은 기호 열 보존 + 회계표 단일 문장 열 오분할 방지)
                                let split_x = cx0 + mid_local;
                                let mut active_bands = 0usize;
                                let mut both_bands = 0usize;
                                let mut by = body_y0 + 3;
                                let by_end = tbl_y1.saturating_sub(3);
                                while by < by_end {
                                    let b_next = (by + 16).min(by_end);
                                    let mut l_hits = 0usize;
                                    let mut r_hits = 0usize;
                                    for yy in by..b_next {
                                        if rows_y.iter().any(|&ry| ry.abs_diff(yy) <= 3) {
                                            continue;
                                        }
                                        let row = &retina.spike_map[yy * w_img..(yy + 1) * w_img];
                                        for x in (cx0 + prev_split_local)..(cx0 + gs) {
                                            if row[x] > 0 {
                                                l_hits += 1;
                                            }
                                        }
                                        for x in (cx0 + lx)..=cx1_clamped {
                                            if row[x] > 0 {
                                                r_hits += 1;
                                            }
                                        }
                                    }
                                    if l_hits >= 4 || r_hits >= 4 {
                                        active_bands += 1;
                                        if l_hits >= 4 && r_hits >= 4 {
                                            both_bands += 1;
                                        }
                                    }
                                    by = b_next;
                                }
                                let min_req_bands = if seg_w < 140 { 3 } else { 2 };
                                if active_bands >= min_req_bands && both_bands * 100 >= active_bands * min_both_pct {
                                    inferred_vcols.push(split_x);
                                    prev_split_local = lx;
                                }
                            }
                        }
                    } else {
                        lx += 1;
                    }
                }
            }
        }
        if !inferred_vcols.is_empty() {
            cols_x.extend(inferred_vcols.iter().copied());
            cols_x = cluster_coords(cols_x, V1_LINE_MERGE_TOL_PX + 1);
        }

        // 표 내부 점선(dashed) 수평 구분선 검출
        let mut inferred_ys: Vec<usize> = Vec::new();
        for y in (tbl_y0 + 12)..tbl_y1.saturating_sub(12) {
            if rows_y.iter().any(|&ry| ry.abs_diff(y) < 12) {
                continue;
            }
            let row = &retina.spike_map[y * w_img..y * w_img + w_img];
            let mut hits = 0usize;
            let mut trans = 0usize;
            let mut prev = row[span_x0] > 0;
            for x in span_x0..=span_x1_clamped {
                let on = row[x] > 0;
                if on {
                    hits += 1;
                }
                if on != prev {
                    trans += 1;
                    prev = on;
                }
            }
            let up_hits = if y >= 3 {
                (span_x0..=span_x1_clamped)
                    .filter(|&x| retina.spike_map[(y - 3) * w_img + x] > 0)
                    .count()
            } else {
                0
            };
            let dn_hits = if y + 3 < retina.height {
                (span_x0..=span_x1_clamped)
                    .filter(|&x| retina.spike_map[(y + 3) * w_img + x] > 0)
                    .count()
            } else {
                0
            };
            if (hits as f32 / span_w as f32) >= 0.26
                && trans >= 10
                && (up_hits as f32 / span_w as f32) < 0.08
                && (dn_hits as f32 / span_w as f32) < 0.08
            {
                inferred_ys.push(y);
            }
        }
        if !inferred_ys.is_empty() {
            let dashed_clustered = cluster_coords(inferred_ys, 4);
            inferred_ys = dashed_clustered.clone();
            rows_y.extend(dashed_clustered);
            rows_y = cluster_coords(rows_y, 4);
        }

        // 실선/점선이 없는 무괘선 본문 영역만 텍스트 간 여백 골짜기로 행 분할 (유선 병합 행 보호)
        let num_cols_tentative = cols_x.len().saturating_sub(1);
        let valley_thr = span_w / 120;
        let row_ink_count = |yy: usize| -> usize {
            let mut cnt = 0usize;
            for x in span_x0..=span_x1_clamped {
                if cols_x.iter().any(|&cx| cx.abs_diff(x) <= 3) {
                    continue;
                }
                if retina.spike_map[yy * w_img + x] > 0 {
                    cnt += 1;
                }
            }
            cnt
        };
        let mut valley_ys: Vec<usize> = Vec::new();
        let orig_row_lines = rows_y.len();
        for r in 0..(rows_y.len() - 1) {
            let ry0 = rows_y[r];
            let ry1 = rows_y[r + 1];
            let band_h = ry1.saturating_sub(ry0);
            if band_h < 38 {
                continue;
            }
            // 부분 수평선(rowspan 경계)이 이미 존재하는 구간은 절대 여백 분할하지 않음
            let has_partial_h = comp_h
                .iter()
                .any(|hs| hs.y > ry0 + 8 && hs.y + 8 < ry1);
            if has_partial_h {
                continue;
            }
            // 내부 세로 구분선이 있는 유선 표에서는 2개 이상의 독립 열이 동일한 수평 여백 골짜기 위·아래에
            // 모두 데이터를 가질 때만 다행 구간으로 분할 (단일 '적요/비고' 열 줄바꿈 오분할 원천 방지)
            let has_internal_vwalls = (1..num_cols_tentative)
                .any(|k| has_vertical_wall(&comp_v, cols_x[k], ry0, ry1));
            let require_multicol_sync = has_internal_vwalls && orig_row_lines >= 4 && band_h < 180;

            let mut prev_cut = ry0;
            let mut seen_ink_above = false;
            let mut y = ry0 + 3;
            let y_limit = ry1.saturating_sub(3);
            while y < y_limit {
                let ink = row_ink_count(y);
                if ink > valley_thr {
                    seen_ink_above = true;
                    y += 1;
                    continue;
                }
                let v_start = y;
                while y < y_limit && row_ink_count(y) <= valley_thr {
                    y += 1;
                }
                if seen_ink_above && y - v_start >= 3 {
                    let has_ink_below = (y..y_limit).any(|yy| row_ink_count(yy) > valley_thr);
                    if has_ink_below {
                        let mid = (v_start + y - 1) / 2;
                        let min_row_step = if require_multicol_sync { 15 } else { 16 };
                        if mid.saturating_sub(prev_cut) >= min_row_step
                            && ry1.saturating_sub(mid) >= min_row_step
                        {
                            let mut accept_cut = true;
                            if require_multicol_sync && num_cols_tentative >= 2 {
                                // 다음 골짜기(또는 ry1)까지의 로컬 하단 범위 내에서만 다열 동시 행 분리 확인
                                let next_blk_end = (y + 28).min(y_limit);
                                let mut cols_above_or_below = 0usize;
                                let mut cols_both = 0usize;
                                for c_idx in 0..num_cols_tentative {
                                    let cx_a = (cols_x[c_idx] + 3).min(cols_x[c_idx + 1]);
                                    let cx_b = cols_x[c_idx + 1].saturating_sub(3).max(cx_a);
                                    if cx_b <= cx_a {
                                        continue;
                                    }
                                    let mut up_px = 0usize;
                                    for yy in prev_cut.max(ry0 + 2)..v_start {
                                        for xx in cx_a..=cx_b.min(w_img - 1) {
                                            if retina.spike_map[yy * w_img + xx] > 0 {
                                                up_px += 1;
                                            }
                                        }
                                    }
                                    let mut dn_px = 0usize;
                                    for yy in y..next_blk_end {
                                        for xx in cx_a..=cx_b.min(w_img - 1) {
                                            if retina.spike_map[yy * w_img + xx] > 0 {
                                                dn_px += 1;
                                            }
                                        }
                                    }
                                    if up_px >= 4 || dn_px >= 4 {
                                        cols_above_or_below += 1;
                                        if up_px >= 4 && dn_px >= 4 {
                                            cols_both += 1;
                                        }
                                    }
                                }
                                accept_cut = cols_both >= 2
                                    && cols_both * 100 >= cols_above_or_below.max(1) * 50;
                            }
                            if accept_cut {
                                valley_ys.push(mid);
                                prev_cut = mid;
                                seen_ink_above = false;
                            }
                        }
                    }
                }
            }
        }
        if !valley_ys.is_empty() {
            inferred_ys.extend(valley_ys.iter().copied());
            rows_y.extend(valley_ys);
            rows_y.sort_unstable();
        }

        let num_rows = rows_y.len() - 1;
        let num_cols = cols_x.len() - 1;
        if num_rows < 2 || num_cols < 2 {
            continue;
        }
        let mut cell_used = vec![false; num_rows * num_cols];
        let mut cells = Vec::new();

        for r in 0..num_rows {
            let row_has_any_vwall = (1..num_cols)
                .any(|k| has_vertical_wall(&comp_v, cols_x[k], rows_y[r], rows_y[r + 1]));

            for c in 0..num_cols {
                if cell_used[r * num_cols + c] {
                    continue;
                }

                // 오른쪽 방향으로 경계선 없이 이어진 colspan 확장 (가상 거터 열 경계는 실제 글자 교차 여부로 그룹 헤더 판별)
                let mut colspan = 1usize;
                while c + colspan < num_cols {
                    let boundary_x = cols_x[c + colspan];
                    let is_inferred_vcol =
                        inferred_vcols.iter().any(|&iv| iv.abs_diff(boundary_x) <= 4);
                    if !is_inferred_vcol && (row_has_any_vwall || r == 0) {
                        if has_vertical_wall(&comp_v, boundary_x, rows_y[r], rows_y[r + 1]) {
                            break;
                        }
                        colspan += 1;
                    } else {
                        let y_a = rows_y[r] + 3;
                        let y_b = rows_y[r + 1].saturating_sub(3);
                        let interior_h = y_b.saturating_sub(y_a);
                        let mut cross_hits = 0usize;
                        if interior_h > 0 && boundary_x >= 2 && boundary_x + 2 < w_img {
                            for yy in y_a..y_b {
                                if retina.spike_map[yy * w_img + boundary_x - 2] > 0
                                    && retina.spike_map[yy * w_img + boundary_x + 2] > 0
                                {
                                    cross_hits += 1;
                                }
                            }
                        }
                        if interior_h > 0 && cross_hits * 100 > interior_h * 16 {
                            colspan += 1;
                        } else {
                            break;
                        }
                    }
                }

                // 아래쪽 방향으로 모든 span 열에 경계선(실선 또는 점선/여백 분할)이 없는 rowspan 확장
                let mut rowspan = 1usize;
                'outer: while r + rowspan < num_rows {
                    let boundary_y = rows_y[r + rowspan];
                    if inferred_ys.iter().any(|&iy| iy.abs_diff(boundary_y) <= 4) {
                        break 'outer;
                    }
                    for cc in c..(c + colspan) {
                        if has_horizontal_wall(&comp_h, boundary_y, cols_x[cc], cols_x[cc + 1]) {
                            break 'outer;
                        }
                    }
                    rowspan += 1;
                }

                for rr in r..(r + rowspan) {
                    for cc in c..(c + colspan) {
                        cell_used[rr * num_cols + cc] = true;
                    }
                }

                let raw_x0 = cols_x[c];
                let raw_y0 = rows_y[r];
                let raw_x1 = cols_x[c + colspan];
                let raw_y1 = rows_y[r + rowspan];

                let inset_x0 = (raw_x0 + V1_CELL_CROP_INSET_PX).min(raw_x1);
                let inset_y0 = (raw_y0 + V1_CELL_CROP_INSET_PX).min(raw_y1);
                let inset_x1 = raw_x1.saturating_sub(V1_CELL_CROP_INSET_PX).max(inset_x0);
                let inset_y1 = raw_y1.saturating_sub(V1_CELL_CROP_INSET_PX).max(inset_y0);

                cells.push(TableCell {
                    row: r,
                    col: c,
                    rowspan,
                    colspan,
                    is_header: r == 0,
                    bbox: BBox {
                        x: inset_x0,
                        y: inset_y0,
                        width: inset_x1.saturating_sub(inset_x0),
                        height: inset_y1.saturating_sub(inset_y0),
                    },
                });
            }
        }

        if cells.len() < 4 {
            continue;
        }
        // 2열 이하의 거대 장문 섹션 상자(약품 설명서 좌측 항목명 + 우측 15줄 문단 등, 평균 행 높이 >= 150px) 배제
        let total_tbl_h = rows_y.last().copied().unwrap_or(0).saturating_sub(rows_y[0]);
        if num_cols <= 2
            && num_rows <= 5
            && total_tbl_h >= num_rows * 150
            && span_w * 100 >= w_img * 42
        {
            continue;
        }

        let x0 = cols_x[0];
        let y0 = rows_y[0];
        let x1 = *cols_x.last().unwrap_or(&x0);
        let y1 = *rows_y.last().unwrap_or(&y0);

        tables.push(TableGrid {
            bbox: BBox {
                x: x0,
                y: y0,
                width: x1.saturating_sub(x0),
                height: y1.saturating_sub(y0),
            },
            rows: num_rows,
            cols: num_cols,
            cells,
        });
    }

    // 세로 실선이 전혀 없는 3선 표(Three-Line / 가로선 전용 통계·학술 표) 수직 여백 협곡 열 추론
    let mut three_line_used = vec![false; h_segs.len()];
    detect_three_line_tables(retina, &h_segs, &mut three_line_used, &mut tables);

    tables.sort_by_key(|t| (t.bbox.y, t.bbox.x));
    tables
}

fn detect_three_line_tables(
    retina: &RetinaSpikeResult,
    h_segs: &[HSegment],
    h_visited: &mut [bool],
    tables: &mut Vec<TableGrid>,
) {
    let w_img = retina.width;
    let h_img = retina.height;
    if w_img < 160 || h_img < 80 {
        return;
    }

    for i in 0..h_segs.len() {
        if h_visited[i] {
            continue;
        }
        let base = h_segs[i];
        let span_w = base.x1.saturating_sub(base.x0);
        if span_w < 140 {
            continue;
        }

        let x_tol = (span_w / 18).clamp(24, 48);
        let mut group = vec![base];
        let mut group_indices = vec![i];
        for j in (i + 1)..h_segs.len() {
            if h_visited[j] {
                continue;
            }
            let cand = h_segs[j];
            if cand.x0.abs_diff(base.x0) <= x_tol && cand.x1.abs_diff(base.x1) <= x_tol {
                group.push(cand);
                group_indices.push(j);
            }
        }

        if group.len() < V1_THREE_LINE_MIN_HLINES {
            continue;
        }

        let mut rows_y = cluster_coords(
            group.iter().map(|s| s.y).collect(),
            V1_LINE_MERGE_TOL_PX + 1,
        );
        if rows_y.len() < V1_THREE_LINE_MIN_HLINES {
            continue;
        }

        let y_top = rows_y[0];
        let y_bot = *rows_y.last().unwrap();
        let total_h = y_bot.saturating_sub(y_top);
        if total_h < 44 || total_h > (h_img * 82) / 100 {
            continue;
        }
        // 첫 구간(표 헤더 구간)이 비정상적으로 높으면 일반 지문/문단 구분선이므로 제외
        let first_band_h = rows_y[1].saturating_sub(rows_y[0]);
        if first_band_h > (h_img * 18 / 100).max(115) || first_band_h * 100 > total_h * 58 {
            continue;
        }
        // 기존에 검출된 유선 표와 겹치면 건너뜀
        let overlaps_existing = tables.iter().any(|t| {
            let tx1 = t.bbox.x + t.bbox.width;
            let ty1 = t.bbox.y + t.bbox.height;
            !(base.x1 < t.bbox.x || base.x0 > tx1 || y_bot < t.bbox.y || y_top > ty1)
        });
        if overlaps_existing {
            continue;
        }

        let span_x0 = group.iter().map(|s| s.x0).min().unwrap_or(base.x0);
        let span_x1 = group
            .iter()
            .map(|s| s.x1)
            .max()
            .unwrap_or(base.x1)
            .min(w_img.saturating_sub(1));

        // 가로선 자체(±3px)를 제외한 텍스트 스파이크 열 투영으로 일관된 수직 여백 거터 추출
        let mut col_hits = vec![0usize; span_x1 - span_x0 + 1];
        let mut text_rows_count = 0usize;
        for y in (y_top + 3)..y_bot.saturating_sub(3) {
            if rows_y.iter().any(|&ry| ry.abs_diff(y) <= 3) {
                continue;
            }
            let row = &retina.spike_map[y * w_img..(y + 1) * w_img];
            let mut row_any = false;
            for x in span_x0..=span_x1 {
                if row[x] > 0 {
                    col_hits[x - span_x0] += 1;
                    row_any = true;
                }
            }
            if row_any {
                text_rows_count += 1;
            }
        }
        if text_rows_count < 8 {
            continue;
        }

        let noise_tol = (text_rows_count / 32).min(1);
        let mut gutters: Vec<usize> = Vec::new();
        let margin_in = 22usize.min((span_x1 - span_x0) / 6);
        let mut lx = margin_in;
        let lx_end = (span_x1 - span_x0).saturating_sub(margin_in);
        while lx < lx_end {
            if col_hits[lx] <= noise_tol {
                let gs = lx;
                while lx < lx_end && col_hits[lx] <= noise_tol {
                    lx += 1;
                }
                if lx - gs >= V1_THREE_LINE_GUTTER_MIN_PX {
                    let has_left_ink = (0..gs).any(|k| col_hits[k] >= 3);
                    let has_right_ink = (lx..col_hits.len()).any(|k| col_hits[k] >= 3);
                    if has_left_ink && has_right_ink {
                        gutters.push(span_x0 + (gs + lx) / 2);
                    }
                }
            } else {
                lx += 1;
            }
        }

        let mut cols_x = vec![span_x0];
        cols_x.extend(gutters);
        cols_x.push(span_x1);
        if cols_x.len() < V1_THREE_LINE_MIN_COLS + 1 {
            continue;
        }

        // 검증: 헤더 구간(rows_y[0]..rows_y[1])과 본문 구간 모두 최소 2개 이상의 열에 실제 잉크가 존재해야 표로 인정 (일반 문단 오탐 방지)
        let count_occupied_cols = |ya: usize, yb: usize, cols: &[usize]| -> usize {
            let mut occ = 0usize;
            for c in 0..(cols.len() - 1) {
                let cx0 = (cols[c] + 2).min(cols[c + 1]);
                let cx1 = cols[c + 1].saturating_sub(2).max(cx0);
                let mut hits = 0usize;
                for y in (ya + 3)..yb.saturating_sub(3) {
                    if rows_y.iter().any(|&ry| ry.abs_diff(y) <= 3) {
                        continue;
                    }
                    for x in cx0..=cx1 {
                        if retina.spike_map[y * w_img + x] > 0 {
                            hits += 1;
                        }
                    }
                }
                if hits >= 6 {
                    occ += 1;
                }
            }
            occ
        };

        let header_occ = count_occupied_cols(rows_y[0], rows_y[1], &cols_x);
        let body_occ = count_occupied_cols(rows_y[1], y_bot, &cols_x);
        if header_occ < 2 || body_occ < 2 {
            continue;
        }

        // 본문 16px 줄 밴드 단위로 실제 다열 동시 점유 검증 (지문+선지 여백 오탐 방지)
        let first_gutter = cols_x[1];
        let mut active_3line_bands = 0usize;
        let mut multi_col_bands = 0usize;
        let mut by_chk = rows_y[1] + 3;
        while by_chk + 4 < y_bot {
            let b_end = (by_chk + 16).min(y_bot.saturating_sub(3));
            let mut l_cnt = 0usize;
            let mut r_cnt = 0usize;
            for yy in by_chk..b_end {
                if rows_y.iter().any(|&ry| ry.abs_diff(yy) <= 3) {
                    continue;
                }
                let row = &retina.spike_map[yy * w_img..(yy + 1) * w_img];
                for x in span_x0..first_gutter.saturating_sub(3) {
                    if row[x] > 0 {
                        l_cnt += 1;
                    }
                }
                for x in (first_gutter + 3)..=span_x1 {
                    if row[x] > 0 {
                        r_cnt += 1;
                    }
                }
            }
            if l_cnt >= 4 || r_cnt >= 4 {
                active_3line_bands += 1;
                if l_cnt >= 4 && r_cnt >= 4 {
                    multi_col_bands += 1;
                }
            }
            by_chk = b_end;
        }
        if active_3line_bands < 2 || multi_col_bands * 100 < active_3line_bands * 55 {
            continue;
        }

        // 본문 구간(rows_y[r]..rows_y[r+1]) 내부의 다행 여백 골짜기 분할
        let valley_thr = (span_x1 - span_x0) / 120;
        let row_ink = |yy: usize| -> usize {
            (span_x0..=span_x1)
                .filter(|&x| retina.spike_map[yy * w_img + x] > 0)
                .count()
        };
        let mut extra_ys = Vec::new();
        for r in 0..(rows_y.len() - 1) {
            let ry0 = rows_y[r];
            let ry1 = rows_y[r + 1];
            if ry1.saturating_sub(ry0) < 46 {
                continue;
            }
            let mut prev_cut = ry0;
            let mut seen_ink = false;
            let mut y = ry0 + 3;
            let y_lim = ry1.saturating_sub(3);
            while y < y_lim {
                if row_ink(y) > valley_thr {
                    seen_ink = true;
                    y += 1;
                    continue;
                }
                let vs = y;
                while y < y_lim && row_ink(y) <= valley_thr {
                    y += 1;
                }
                if seen_ink && y - vs >= 4 && (y..y_lim).any(|yy| row_ink(yy) > valley_thr) {
                    let mid = (vs + y - 1) / 2;
                    if mid.saturating_sub(prev_cut) >= 15 && ry1.saturating_sub(mid) >= 15 {
                        extra_ys.push(mid);
                        prev_cut = mid;
                        seen_ink = false;
                    }
                }
            }
        }
        rows_y.extend(extra_ys);
        rows_y.sort_unstable();

        let num_rows = rows_y.len() - 1;
        let num_cols = cols_x.len() - 1;
        let mut cells = Vec::with_capacity(num_rows * num_cols);
        for r in 0..num_rows {
            for c in 0..num_cols {
                let inset_x0 = (cols_x[c] + V1_CELL_CROP_INSET_PX).min(cols_x[c + 1]);
                let inset_y0 = (rows_y[r] + V1_CELL_CROP_INSET_PX).min(rows_y[r + 1]);
                let inset_x1 = cols_x[c + 1].saturating_sub(V1_CELL_CROP_INSET_PX).max(inset_x0);
                let inset_y1 = rows_y[r + 1].saturating_sub(V1_CELL_CROP_INSET_PX).max(inset_y0);
                cells.push(TableCell {
                    row: r,
                    col: c,
                    rowspan: 1,
                    colspan: 1,
                    is_header: r == 0,
                    bbox: BBox {
                        x: inset_x0,
                        y: inset_y0,
                        width: inset_x1.saturating_sub(inset_x0),
                        height: inset_y1.saturating_sub(inset_y0),
                    },
                });
            }
        }

        for &idx in &group_indices {
            h_visited[idx] = true;
        }
        tables.push(TableGrid {
            bbox: BBox {
                x: span_x0,
                y: y_top,
                width: span_x1.saturating_sub(span_x0),
                height: y_bot.saturating_sub(y_top),
            },
            rows: num_rows,
            cols: num_cols,
            cells,
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::retina_inkcoder::encode_retina_spikes;

    fn draw_hline(buf: &mut [u8], w: usize, y: usize, x0: usize, x1: usize) {
        for x in x0..=x1 {
            buf[y * w + x] = 0;
        }
    }

    fn draw_vline(buf: &mut [u8], w: usize, x: usize, y0: usize, y1: usize) {
        for y in y0..=y1 {
            buf[y * w + x] = 0;
        }
    }

    #[test]
    fn test_v1_detects_merged_colspan_and_rowspan_table() {
        let w = 320usize;
        let h = 240usize;
        let mut img = vec![255u8; w * h];

        // 3행 x 3열 표: [20..260] x [20..170], 열경계 x=20, 100, 180, 260, 행경계 y=20, 70, 120, 170
        draw_hline(&mut img, w, 20, 20, 260);
        draw_hline(&mut img, w, 70, 20, 260);
        draw_hline(&mut img, w, 120, 100, 260); // (1,0)-(2,0) 사이 구분선 생략 -> rowspan=2!
        draw_hline(&mut img, w, 170, 20, 260);

        draw_vline(&mut img, w, 20, 20, 170);
        draw_vline(&mut img, w, 100, 20, 170);
        draw_vline(&mut img, w, 180, 70, 170); // 0행 (0,1)-(0,2) 사이 구분선 생략 -> colspan=2!
        draw_vline(&mut img, w, 260, 20, 170);

        let retina = encode_retina_spikes(&img, w, h, 4);
        let tables = detect_tables(&retina);
        assert_eq!(tables.len(), 1);
        let tbl = &tables[0];
        assert_eq!(tbl.rows, 3);
        assert_eq!(tbl.cols, 3);

        // (0, 1) 셀은 colspan == 2 여야 함
        let merged_header = tbl.cells.iter().find(|c| c.row == 0 && c.col == 1).unwrap();
        assert_eq!(merged_header.colspan, 2);
        assert_eq!(merged_header.rowspan, 1);

        // (1, 0) 셀은 rowspan == 2 여야 함
        let merged_side = tbl.cells.iter().find(|c| c.row == 1 && c.col == 0).unwrap();
        assert_eq!(merged_side.rowspan, 2);
        assert_eq!(merged_side.colspan, 1);
    }

    #[test]
    fn test_v1_recovers_open_borders_and_unruled_body_rows() {
        let w = 420usize;
        let h = 280usize;
        let mut img = vec![255u8; w * h];

        // 1) 좌우 외곽선이 열려 있고 헤더만 세로선으로 구분된 3열 x 3행 표 (x=20..380, y=30..210)
        draw_hline(&mut img, w, 30, 20, 380);
        draw_hline(&mut img, w, 80, 20, 380);
        draw_hline(&mut img, w, 210, 20, 380);
        // 헤더 내부 세로선 2개만 존재 (좌 x=20, 우 x=380 외곽선은 생략!)
        draw_vline(&mut img, w, 140, 30, 80);
        draw_vline(&mut img, w, 260, 30, 80);

        // 본문 2행(y=96..118, y=156..178) -> 3열 분리된 텍스트 블록 (여백 골짜기로 분할되어야 함)
        for &(yy, hh) in &[(96usize, 20usize), (156usize, 20usize)] {
            for y in yy..(yy + hh) {
                for x in 36..110 {
                    img[y * w + x] = 20;
                }
                for x in 156..230 {
                    img[y * w + x] = 20;
                }
                for x in 276..350 {
                    img[y * w + x] = 20;
                }
            }
        }

        // 2) 소형 1x1 가짜 박스(<보기> 배지, y=230..260, x=40..120) -> 표에서 제외되어야 함
        draw_hline(&mut img, w, 230, 40, 120);
        draw_hline(&mut img, w, 260, 40, 120);
        draw_vline(&mut img, w, 40, 230, 260);
        draw_vline(&mut img, w, 120, 230, 260);

        let retina = encode_retina_spikes(&img, w, h, 4);
        let tables = detect_tables(&retina);
        assert_eq!(tables.len(), 1);
        let tbl = &tables[0];
        assert_eq!(tbl.cols, 3);
        assert_eq!(tbl.rows, 3);
        assert!(tbl.bbox.x <= 24);
        assert!(tbl.bbox.x + tbl.bbox.width >= 376);
        assert_eq!(tbl.cells.len(), 9);
    }

    #[test]
    fn test_v1_detects_three_line_borderless_column_table() {
        let w = 440usize;
        let h = 240usize;
        let mut img = vec![255u8; w * h];

        // 세로선이 전혀 없는 전형적 통계·학술 3선 표 (상단선 y=25, 헤더하단선 y=65, 표하단선 y=185)
        draw_hline(&mut img, w, 25, 30, 410);
        draw_hline(&mut img, w, 65, 30, 410);
        draw_hline(&mut img, w, 185, 30, 410);

        // 헤더(y=36..54) 및 본문 2행(y=80..100, y=135..155)에 3열 텍스트 배치 (열 간격 28px)
        for &ry in &[36usize, 80, 135] {
            for y in ry..(ry + 18) {
                for x in 45..135 {
                    img[y * w + x] = 15;
                }
                for x in 168..265 {
                    img[y * w + x] = 15;
                }
                for x in 298..392 {
                    img[y * w + x] = 15;
                }
            }
        }

        let retina = encode_retina_spikes(&img, w, h, 4);
        let tables = detect_tables(&retina);
        assert_eq!(tables.len(), 1);
        assert_eq!(tables[0].cols, 3);
        assert_eq!(tables[0].rows, 3);
        assert_eq!(tables[0].cells.len(), 9);
    }

    #[test]
    fn test_v1_subdivides_semi_open_wide_statistical_table() {
        let w = 520usize;
        let h = 240usize;
        let mut img = vec![255u8; w * h];

        // 좌측 스텁 구분 세로선(x=120)만 있고 우측 데이터 영역(x=120..490, 폭 370px)에는 세로선이 없는 반-개방형 통계표
        draw_hline(&mut img, w, 25, 25, 490);
        draw_hline(&mut img, w, 65, 25, 490);
        draw_hline(&mut img, w, 195, 25, 490);
        draw_vline(&mut img, w, 25, 25, 195);
        draw_vline(&mut img, w, 120, 25, 195);
        draw_vline(&mut img, w, 490, 25, 195);

        // 상위 헤더에 좌측 스텁 + 우측 그룹 헤더(colspan=3 가로지름) 배치
        for y in 36..52 {
            for x in 40..100 {
                img[y * w + x] = 15;
            }
            for x in 150..460 {
                img[y * w + x] = 15;
            }
        }

        // 본문 2행(y=82..102, y=140..160)에 스텁 + 3개 무선 숫자 열 배치
        for &ry in &[82usize, 140] {
            for y in ry..(ry + 18) {
                for x in 40..100 {
                    img[y * w + x] = 15;
                }
                for x in 145..225 {
                    img[y * w + x] = 15;
                }
                for x in 255..335 {
                    img[y * w + x] = 15;
                }
                for x in 365..455 {
                    img[y * w + x] = 15;
                }
            }
        }

        let retina = encode_retina_spikes(&img, w, h, 4);
        let tables = detect_tables(&retina);
        assert_eq!(tables.len(), 1);
        assert_eq!(tables[0].cols, 4, "우측 광폭 무선 구간이 3개 열로 세분화되어 총 4열이어야 함");
        let grp_hdr = tables[0]
            .cells
            .iter()
            .find(|c| c.row == 0 && c.col == 1)
            .expect("우측 상위 그룹 헤더 셀이 존재해야 함");
        assert_eq!(grp_hdr.colspan, 3, "상위 그룹 헤더는 colspan=3으로 보존되어야 함");
    }

    #[test]
    fn test_v1_rejects_exam_callout_box_and_two_column_frame() {
        let w = 520usize;
        let h = 420usize;
        let mut img = vec![255u8; w * h];

        // 1) 다줄 지문과 선지 여백이 들어 있는 단일 1x1 <보기> 사각 박스 -> 절대 표로 오탐되면 안 됨!
        draw_hline(&mut img, w, 40, 30, 480);
        draw_hline(&mut img, w, 170, 30, 480);
        draw_vline(&mut img, w, 30, 40, 170);
        draw_vline(&mut img, w, 480, 40, 170);
        for &ry in &[60usize, 95, 130] {
            for y in ry..(ry + 16) {
                for x in 50..210 {
                    img[y * w + x] = 20;
                }
                for x in 260..440 {
                    img[y * w + x] = 20;
                }
            }
        }

        // 2) 상·하단 배너선 + 중앙 2단 분할선 1개만 있는 시험지 페이지 프레임 -> 표로 오탐되면 안 됨!
        draw_hline(&mut img, w, 195, 20, 500);
        draw_hline(&mut img, w, 405, 20, 500);
        draw_vline(&mut img, w, 260, 195, 405);

        let retina = encode_retina_spikes(&img, w, h, 4);
        let tables = detect_tables(&retina);
        assert!(
            tables.is_empty(),
            "단일 1x1 <보기> 상자 및 2단 시험지 분할 프레임은 표에서 완전히 제외되어야 함: got {}",
            tables.len()
        );
    }

    #[test]
    fn test_v1_rejects_drug_label_section_box_and_splits_multicol_unruled_rows() {
        let w = 640usize;
        let h = 620usize;
        let mut img = vec![255u8; w * h];

        // 1) 상단: 내부 세로 열 구분선이 없는 단일 열 다문단 의약품 첨부문서 박스 (섹션 가로선 3개) -> 비-표 판정
        draw_hline(&mut img, w, 20, 30, 600);
        draw_hline(&mut img, w, 70, 30, 600);
        draw_hline(&mut img, w, 220, 30, 600);
        draw_vline(&mut img, w, 30, 20, 220);
        draw_vline(&mut img, w, 600, 20, 220);
        // 헤더 단일 문구 (공백 다열 거터 없음)
        for y in 36..52 {
            for x in 50..210 {
                img[y * w + x] = 20;
            }
        }
        // 본문 들여쓰기 불릿 + 문단 (과거에는 불릿 뒤 여백 때문에 2열 표로 오탐되었음)
        for &ry in &[92usize, 124, 156, 188] {
            for y in ry..(ry + 14) {
                for x in 48..62 {
                    img[y * w + x] = 20;
                }
                for x in 80..560 {
                    img[y * w + x] = 20;
                }
            }
        }

        // 2) 하단: 내부 세로선이 있는 정식 통계표(행 실선은 4개뿐이나 2번째 밴드 높이 108px 안에 3개 무괘선 행 존재)
        draw_hline(&mut img, w, 270, 40, 580);
        draw_hline(&mut img, w, 305, 40, 580);
        draw_hline(&mut img, w, 415, 40, 580);
        draw_hline(&mut img, w, 455, 40, 580);
        draw_vline(&mut img, w, 40, 270, 455);
        draw_vline(&mut img, w, 220, 270, 455);
        draw_vline(&mut img, w, 400, 270, 455);
        draw_vline(&mut img, w, 580, 270, 455);
        for &ry in &[280usize, 316, 350, 384, 426] {
            for y in ry..(ry + 14) {
                for &(cx0, cx1) in &[(60usize, 180usize), (250, 360), (430, 540)] {
                    for x in cx0..cx1 {
                        img[y * w + x] = 20;
                    }
                }
            }
        }

        let retina = encode_retina_spikes(&img, w, h, 4);
        let tables = detect_tables(&retina);
        assert_eq!(tables.len(), 1, "상단 의약품 섹션 상자는 기각되고 하단 통계표 1개만 검출되어야 함");
        assert_eq!(tables[0].rows, 5, "108px 무괘선 밴드 내 3개 데이터 행이 다열 동시 골짜기로 정확히 복원되어야 함");
        assert_eq!(tables[0].cols, 3);
    }
}
