//! Rust 네이티브 2단 다단 문서(수능·공보·약학·실사 문제집) O(1) 누적합 초고속 여백/구분선 검출기
//!
//! - 행별 스파이크 1차원 누적합(Prefix Sum)으로 해자·협곡·수평선 관통 검사를 O(1)에 수행합니다 (< 0.8ms/page).
//! - 모드 A (Ruled Divider): 중앙 수직 구분선(1~8px) + 좌우 여백 해자 검출
//! - 모드 B (Whitespace Canyon): 구분선 없는 순수 수직 여백 협곡(비대칭 38%~60% 문제집 포함) 검출

use crate::retina_inkcoder::RetinaSpikeResult;
use crate::v1_table_grid::TableGrid;

#[derive(Debug, Clone)]
pub struct TwoColumnSplitPlan {
    pub is_two_column: bool,
    pub split_mode: &'static str,
    pub x_left_end: usize,
    pub x_right_start: usize,
    pub y_top: usize,
    pub y_bottom: usize,
    pub has_top_header: bool,
    pub has_bottom_footer: bool,
}

impl TwoColumnSplitPlan {
    pub fn none(w: usize, h: usize) -> Self {
        Self {
            is_two_column: false,
            split_mode: "single",
            x_left_end: w,
            x_right_start: w,
            y_top: 0,
            y_bottom: h,
            has_top_header: false,
            has_bottom_footer: false,
        }
    }
}

pub fn detect_two_column_split(
    pixels: &[u8],
    w: usize,
    h: usize,
    retina: &RetinaSpikeResult,
    tables: &[TableGrid],
) -> TwoColumnSplitPlan {
    if w < 600 || h < 700 || (h as f32) < (w as f32) * 0.88 {
        return TwoColumnSplitPlan::none(w, h);
    }

    for tbl in tables {
        // 3열×3행 이상의 실질 데이터 표가 중앙 거터를 가로지를 때만 2단 분할을 보류 (2열 단순 프레임은 허용)
        if tbl.cols < 3 || tbl.rows < 3 {
            continue;
        }
        let tx0 = tbl.bbox.x;
        let tx1 = tbl.bbox.x + tbl.bbox.width;
        if tx0 < (w * 36) / 100
            && tx1 > (w * 64) / 100
            && tbl.bbox.width >= (w * 35) / 100
            && tbl.bbox.height >= (h * 12) / 100
        {
            return TwoColumnSplitPlan::none(w, h);
        }
    }

    let num_strips = 64usize;
    let strip_h = (h / num_strips).max(8);
    let actual_strips = h / strip_h;
    if actual_strips < 32 {
        return TwoColumnSplitPlan::none(w, h);
    }

    // 행별 스파이크 1D 누적합 테이블 생성: prefix[y * stride + x] = 0..x 구간의 활성 스파이크 픽셀 수
    let stride = w + 1;
    let mut prefix = vec![0u16; h * stride];
    for y in 0..h {
        let s_off = y * w;
        let p_off = y * stride;
        let mut acc = 0u16;
        for x in 0..w {
            if retina.spike_map[s_off + x] > 0 {
                acc += 1;
            }
            prefix[p_off + x + 1] = acc;
        }
    }

    let range_spikes = |y: usize, x0: usize, x1: usize| -> u16 {
        let p_off = y * stride;
        prefix[p_off + x1] - prefix[p_off + x0]
    };

    let search_x0 = (w * 38) / 100;
    let search_x1 = (w * 60) / 100;
    let moat_px = ((w * 10) / 1000).clamp(9, 20);
    let rule_half_px = 4usize;
    let canyon_half_px = ((w * 6) / 1000).clamp(8, 15);
    let hrule_half = ((w * 8) / 100).max(36);
    let margin_need = (moat_px + rule_half_px).max(canyon_half_px) + hrule_half + 4;

    if search_x0 + 4 >= search_x1 || margin_need * 2 >= w {
        return TwoColumnSplitPlan::none(w, h);
    }

    let eval_row = |y: usize, xc: usize| -> (bool, bool, bool, bool) {
        // 1) 수평 괘선 관통 여부 O(1) 판별: [xc - hrule_half .. xc + hrule_half] 구간의 72% 이상이 스파이크면 수평선
        let h_spikes = range_spikes(y, xc - hrule_half, xc + hrule_half) as usize;
        if h_spikes * 100 >= (2 * hrule_half) * 72 {
            return (true, false, false, false);
        }

        // 2) 여백 협곡 O(1) 판별
        let canyon_clean = range_spikes(y, xc - canyon_half_px, xc + canyon_half_px + 1) == 0;

        // 3) 수직 구분선 + 해자 O(1) 판별
        let lx0 = xc - moat_px - rule_half_px;
        let lx1 = xc - rule_half_px;
        let rx0 = xc + rule_half_px + 1;
        let rx1 = xc + rule_half_px + 1 + moat_px;
        let moats_clean = range_spikes(y, lx0, lx1) == 0 && range_spikes(y, rx0, rx1) == 0;

        let mut center_rule = false;
        if moats_clean {
            if range_spikes(y, xc - rule_half_px, xc + rule_half_px + 1) > 0 {
                center_rule = true;
            } else {
                let row_off = y * w;
                let local_bg = ((pixels[row_off + lx0] as u16
                    + pixels[row_off + lx1 - 1] as u16
                    + pixels[row_off + rx0] as u16
                    + pixels[row_off + rx1 - 1] as u16)
                    / 4) as u8;
                let dark_thr = local_bg.saturating_sub(20);
                center_rule = pixels[row_off + xc - rule_half_px..=row_off + xc + rule_half_px]
                    .iter()
                    .any(|&p| p < dark_thr);
            }
        }
        (false, moats_clean, center_rule, canyon_clean)
    };

    let mut best_len = 0usize;
    let mut best_s0 = 0usize;
    let mut best_s1 = 0usize;
    let mut best_x = w / 2;
    let mut best_is_ruled = false;

    let mut xc = search_x0.max(margin_need);
    let xc_max = search_x1.min(w - margin_need - 1);
    while xc <= xc_max {
        let mut r_s0 = 0usize;
        let mut r_len = 0usize;
        let mut r_vcount = 0usize;

        let mut c_s0 = 0usize;
        let mut c_len = 0usize;

        for s in 0..actual_strips {
            let sy0 = s * strip_h;
            let sy1 = ((s + 1) * strip_h).min(h);
            let sh = sy1 - sy0;

            let mut dirty_moat = 0usize;
            let mut center_rule = 0usize;
            let mut dirty_canyon = 0usize;
            let mut has_hrule = false;

            for y in sy0..sy1 {
                let (hr, m_ok, c_rl, can_ok) = eval_row(y, xc);
                if hr {
                    has_hrule = true;
                    break;
                }
                if !m_ok {
                    dirty_moat += 1;
                }
                if c_rl {
                    center_rule += 1;
                }
                if !can_ok {
                    dirty_canyon += 1;
                }
            }

            let ruled_strip_ok =
                !has_hrule && dirty_moat <= 2 && (center_rule <= 2 || center_rule * 100 >= sh * 70);
            if ruled_strip_ok {
                if r_len == 0 {
                    r_s0 = s;
                    r_vcount = 0;
                }
                r_len += 1;
                if center_rule * 100 >= sh * 70 {
                    r_vcount += 1;
                }
            } else {
                if r_vcount * 3 >= r_len && r_len >= 28 && (!best_is_ruled || r_len > best_len) {
                    best_len = r_len;
                    best_s0 = r_s0;
                    best_s1 = s;
                    best_x = xc;
                    best_is_ruled = true;
                }
                r_len = 0;
                r_vcount = 0;
            }

            let canyon_strip_ok = !has_hrule && dirty_canyon <= 2;
            if canyon_strip_ok {
                if c_len == 0 {
                    c_s0 = s;
                }
                c_len += 1;
            } else {
                if c_len > best_len && !best_is_ruled {
                    best_len = c_len;
                    best_s0 = c_s0;
                    best_s1 = s;
                    best_x = xc;
                    best_is_ruled = false;
                }
                c_len = 0;
            }
        }

        if r_vcount * 3 >= r_len && r_len >= 28 && (!best_is_ruled || r_len > best_len) {
            best_len = r_len;
            best_s0 = r_s0;
            best_s1 = actual_strips;
            best_x = xc;
            best_is_ruled = true;
        }
        if c_len > best_len && !best_is_ruled {
            best_len = c_len;
            best_s0 = c_s0;
            best_s1 = actual_strips;
            best_x = xc;
            best_is_ruled = false;
        }

        xc += 2;
    }

    if best_len == 0 {
        return TwoColumnSplitPlan::none(w, h);
    }

    let mut body_y0 = best_s0 * strip_h;
    let mut body_y1 = (best_s1 * strip_h).min(h);

    while body_y0 > 0 {
        let py = body_y0 - 1;
        let (hr, m_ok, c_rl, can_ok) = eval_row(py, best_x);
        if hr {
            body_y0 = (py + 3).min(h);
            break;
        }
        let ok = if best_is_ruled { m_ok } else { can_ok };
        if !ok {
            if c_rl {
                body_y0 = (py + 2).min(h);
            }
            break;
        }
        body_y0 = py;
    }

    while body_y1 < h {
        let (hr, m_ok, _, can_ok) = eval_row(body_y1, best_x);
        if hr {
            body_y1 = body_y1.saturating_sub(2);
            break;
        }
        let ok = if best_is_ruled { m_ok } else { can_ok };
        if !ok {
            break;
        }
        body_y1 += 1;
    }

    let body_h = body_y1.saturating_sub(body_y0);
    let min_body_pct = if best_is_ruled { 52 } else { 58 };
    if body_h * 100 < h * min_body_pct || body_y0 * 100 > h * 28 || body_y1 * 100 < h * 78 {
        return TwoColumnSplitPlan::none(w, h);
    }

    let left_check_x0 = (w * 5) / 100;
    let left_check_x1 = best_x.saturating_sub(if best_is_ruled {
        moat_px + rule_half_px
    } else {
        canyon_half_px
    });
    let right_check_x0 = (best_x
        + if best_is_ruled {
            moat_px + rule_half_px
        } else {
            canyon_half_px
        })
    .min(w);
    let right_check_x1 = (w * 95) / 100;

    if left_check_x1 <= left_check_x0 + 50 || right_check_x1 <= right_check_x0 + 50 {
        return TwoColumnSplitPlan::none(w, h);
    }

    let left_col_w = left_check_x1 - left_check_x0;
    let right_col_w = right_check_x1 - right_check_x0;
    let mut left_active_rows = 0usize;
    let mut right_active_rows = 0usize;
    let mut left_prose_rows = 0usize;
    let mut right_prose_rows = 0usize;

    for y in body_y0..body_y1 {
        let l_hits = range_spikes(y, left_check_x0, left_check_x1) as usize;
        let r_hits = range_spikes(y, right_check_x0, right_check_x1) as usize;
        if l_hits >= 4 {
            left_active_rows += 1;
        }
        if r_hits >= 4 {
            right_active_rows += 1;
        }
        if l_hits * 100 >= left_col_w * 28 {
            left_prose_rows += 1;
        }
        if r_hits * 100 >= right_col_w * 28 {
            right_prose_rows += 1;
        }
    }

    if best_is_ruled {
        if left_active_rows * 100 < body_h * 8 || right_active_rows * 100 < body_h * 6 {
            return TwoColumnSplitPlan::none(w, h);
        }
    } else if left_active_rows * 100 < body_h * 15
        || right_active_rows * 100 < body_h * 12
        || left_prose_rows < 18
        || right_prose_rows < 14
    {
        return TwoColumnSplitPlan::none(w, h);
    }

    let count_band_ink = |y0: usize, y1: usize| -> usize {
        let mut active = 0usize;
        for y in y0..y1 {
            if range_spikes(y, w / 20, (w * 19) / 20) >= 4 {
                active += 1;
            }
        }
        active
    };

    let has_top_header = body_y0 >= 24 && count_band_ink(0, body_y0) >= 6;
    let has_bottom_footer = h.saturating_sub(body_y1) >= 20 && count_band_ink(body_y1, h) >= 5;

    let (x_left_end, x_right_start) = if best_is_ruled {
        (
            best_x.saturating_sub(rule_half_px + 2),
            (best_x + rule_half_px + 3).min(w),
        )
    } else {
        (best_x.saturating_sub(2), (best_x + 2).min(w))
    };

    TwoColumnSplitPlan {
        is_two_column: true,
        split_mode: if best_is_ruled {
            "ruled_divider"
        } else {
            "whitespace_canyon"
        },
        x_left_end,
        x_right_start,
        y_top: if has_top_header { body_y0 } else { 0 },
        y_bottom: if has_bottom_footer { body_y1 } else { h },
        has_top_header,
        has_bottom_footer,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::retina_inkcoder::encode_retina_spikes;
    use crate::v1_table_grid::detect_tables;

    #[test]
    fn detects_ruled_two_column_exam_and_rejects_wide_table() {
        let w = 1000usize;
        let h = 1400usize;
        let mut img = vec![255u8; w * h];

        for y in 50..85 {
            for x in 120..880 {
                img[y * w + x] = 20;
            }
        }
        for x in 80..920 {
            img[110 * w + x] = 10;
            img[111 * w + x] = 10;
        }
        for y in 130..1260 {
            img[y * w + 500] = 15;
            img[y * w + 501] = 15;
        }
        for row_idx in 0..14 {
            let y0 = 160 + row_idx * 65;
            for y in y0..(y0 + 16) {
                for x in 90..450 {
                    if (x + y) % 3 != 0 {
                        img[y * w + x] = 25;
                    }
                }
            }
        }
        for row_idx in 0..12 {
            let y0 = 165 + row_idx * 70;
            for y in y0..(y0 + 16) {
                for x in 545..900 {
                    if (x + y) % 3 != 0 {
                        img[y * w + x] = 25;
                    }
                }
            }
        }
        for y in 1310..1335 {
            for x in 480..520 {
                img[y * w + x] = 20;
            }
        }

        let retina = encode_retina_spikes(&img, w, h, crate::config::DEFAULT_TIME_STEPS);
        let tables = detect_tables(&retina);
        let plan = detect_two_column_split(&img, w, h, &retina, &tables);

        assert!(plan.is_two_column);
        assert_eq!(plan.split_mode, "ruled_divider");
        assert!(plan.has_top_header);
        assert!(plan.has_bottom_footer);
        assert!(plan.y_top >= 111 && plan.y_top <= 135);
        assert!(plan.x_left_end < 500 && plan.x_right_start > 501);

        for k in 0..8 {
            let y = 250 + k * 110;
            for x in 100..900 {
                img[y * w + x] = 10;
            }
        }
        let retina_tbl = encode_retina_spikes(&img, w, h, crate::config::DEFAULT_TIME_STEPS);
        let tables_tbl = detect_tables(&retina_tbl);
        let plan_tbl = detect_two_column_split(&img, w, h, &retina_tbl, &tables_tbl);
        assert!(!plan_tbl.is_two_column);
    }
}
