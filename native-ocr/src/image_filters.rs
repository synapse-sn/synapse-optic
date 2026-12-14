//! 100% 순수 정수(0B FP32) 전처리 비전 필터 파이프라인
//! - `shadow`  (bit 0): 적분 영상 기반 O(W*H) 국소 배경 정규화로 실사 그림자·조명 편차 제거
//! - `unrule`  (bit 1): 공책 가로줄·얇은 수평 배경선만 선택 제거 (글씨 획 교차 구간 100% 보존)
//! - `sharpen` (bit 2): 3x3 정수 언샤프 마스킹으로 흐린 연필·저해상도 획 윤곽 선명화
//! - `sauvola` (bit 3): 적분 영상 기반 순수 정수 적응형 이진화 (스캔·팩스·뒷면 비침 제거)

use crate::config::{
    FILTER_BIT_SAUVOLA, FILTER_BIT_SHADOW, FILTER_BIT_SHARPEN, FILTER_BIT_UNRULE,
    SAUVOLA_K_Q8, SAUVOLA_RADIUS_PX, SHADOW_RADIUS_PX, SHARPEN_GAIN_Q4, UNRULE_DARK_DELTA,
    UNRULE_MAX_THICKNESS_PX, UNRULE_MIN_COVERAGE_PCT,
};

/// 2D 적분 영상 (합) 생성: `(w + 1) * (h + 1)` 크기 `u64`
fn build_integral_sum(pixels: &[u8], w: usize, h: usize) -> Vec<u64> {
    let stride = w + 1;
    let mut sat = vec![0u64; stride * (h + 1)];
    for y in 0..h {
        let mut row_acc = 0u64;
        let src_off = y * w;
        let prev_off = y * stride;
        let cur_off = (y + 1) * stride;
        for x in 0..w {
            row_acc += pixels[src_off + x] as u64;
            sat[cur_off + x + 1] = sat[prev_off + x + 1] + row_acc;
        }
    }
    sat
}

/// 2D 적분 영상 (합 + 제곱합) 동시 생성
fn build_integral_sum_sq(pixels: &[u8], w: usize, h: usize) -> (Vec<u64>, Vec<u64>) {
    let stride = w + 1;
    let mut sat = vec![0u64; stride * (h + 1)];
    let mut sat2 = vec![0u64; stride * (h + 1)];
    for y in 0..h {
        let mut r1 = 0u64;
        let mut r2 = 0u64;
        let src_off = y * w;
        let prev_off = y * stride;
        let cur_off = (y + 1) * stride;
        for x in 0..w {
            let v = pixels[src_off + x] as u64;
            r1 += v;
            r2 += v * v;
            sat[cur_off + x + 1] = sat[prev_off + x + 1] + r1;
            sat2[cur_off + x + 1] = sat2[prev_off + x + 1] + r2;
        }
    }
    (sat, sat2)
}

#[inline]
fn rect_sum(sat: &[u64], stride: usize, x0: usize, y0: usize, x1: usize, y1: usize) -> u64 {
    sat[y1 * stride + x1] + sat[y0 * stride + x0] - sat[y0 * stride + x1] - sat[y1 * stride + x0]
}

/// 정수 제곱근 (Babylonian / 비트 시프트 근사, 부동소수점 0회)
#[inline]
fn isqrt_u64(n: u64) -> u64 {
    if n < 2 {
        return n;
    }
    let mut x = 1u64 << ((64 - n.leading_zeros()).div_ceil(2));
    loop {
        let next = (x + n / x) >> 1;
        if next >= x {
            return x;
        }
        x = next;
    }
}

/// 1) 그림자·불균일 조명 제거 (`shadow`): 국소 배경 추정 정규화
pub fn apply_shadow_removal(pixels: &[u8], w: usize, h: usize) -> Vec<u8> {
    let sat = build_integral_sum(pixels, w, h);
    let stride = w + 1;
    let r = SHADOW_RADIUS_PX.min(w / 2).min(h / 2).max(4);
    let mut out = vec![255u8; w * h];

    for y in 0..h {
        let y0 = y.saturating_sub(r);
        let y1 = (y + r + 1).min(h);
        let row_off = y * w;
        for x in 0..w {
            let x0 = x.saturating_sub(r);
            let x1 = (x + r + 1).min(w);
            let area = ((x1 - x0) * (y1 - y0)) as u64;
            let local_mean = rect_sum(&sat, stride, x0, y0, x1, y1) / area.max(1);
            // 국소 배경을 약간 상향 추정(글씨 획 포함에 따른 평균 하락 보정)
            let est_bg = (local_mean.saturating_mul(108) / 100).clamp(48, 255);
            let px = pixels[row_off + x] as u64;
            let norm = (px.saturating_mul(248) / est_bg).min(255);
            out[row_off + x] = norm as u8;
        }
    }
    out
}

/// 2) 공책 가로줄 선택 제거 (`unrule`): 얇은 수평 배경선만 지우고 글씨 획 교차점은 보존
pub fn apply_notebook_unrule(pixels: &[u8], w: usize, h: usize) -> Vec<u8> {
    let mut out = pixels.to_vec();
    if w < 32 || h < 16 {
        return out;
    }

    // 각 행의 평균 밝기를 먼저 구한 뒤, 위·아래 주변 행(±4px) 배경 대비 어두운 픽셀 비율로 가로줄 탐지
    let mut row_means = vec![240u8; h];
    for y in 0..h {
        let row = &pixels[y * w..(y + 1) * w];
        let sum: u64 = row.iter().map(|&v| v as u64).sum();
        row_means[y] = (sum / w as u64) as u8;
    }

    let mut is_line_row = vec![false; h];
    let mut row_bg = vec![240u8; h];
    for y in 0..h {
        let up_bg = row_means[y.saturating_sub(4)];
        let dn_bg = row_means[(y + 4).min(h - 1)];
        let bg = up_bg.max(dn_bg).max(row_means[y]);
        row_bg[y] = bg;
        let dark_thr = bg.saturating_sub(UNRULE_DARK_DELTA);
        let row = &pixels[y * w..(y + 1) * w];
        let dark_cnt = row.iter().filter(|&&v| v < dark_thr).count();
        if dark_cnt * 100 >= w * UNRULE_MIN_COVERAGE_PCT {
            is_line_row[y] = true;
        }
    }

    // 연속된 얇은 수평선(두께 <= UNRULE_MAX_THICKNESS_PX)만 공책 줄로 판정
    let mut y = 0usize;
    while y < h {
        if !is_line_row[y] {
            y += 1;
            continue;
        }
        let y_start = y;
        while y < h && is_line_row[y] {
            y += 1;
        }
        let y_end = y;
        let thickness = y_end - y_start;
        if thickness > UNRULE_MAX_THICKNESS_PX || y_start < 2 || y_end + 2 >= h {
            continue;
        }

        // 위(y_start - 2)와 아래(y_end + 1) 픽셀이 모두 밝은 배경인 열만 가로줄 제거
        let above_row = (y_start - 2) * w;
        let below_row = (y_end + 1) * w;
        for x in 0..w {
            let p_above = pixels[above_row + x] as u16;
            let p_below = pixels[below_row + x] as u16;
            let ref_bg = row_bg[y_start] as u16;
            let clean_thr = ref_bg.saturating_sub(UNRULE_DARK_DELTA as u16 + 8);
            if p_above >= clean_thr && p_below >= clean_thr {
                let fill = ((p_above + p_below) / 2) as u8;
                for yy in y_start..y_end {
                    out[yy * w + x] = fill;
                }
            }
        }
    }
    out
}

/// 3) 정수 언샤프 마스킹 (`sharpen`): 흐린 획 윤곽 강화
pub fn apply_sharpen(pixels: &[u8], w: usize, h: usize) -> Vec<u8> {
    if w < 3 || h < 3 {
        return pixels.to_vec();
    }
    let mut out = pixels.to_vec();
    for y in 1..(h - 1) {
        let r_prev = (y - 1) * w;
        let r_curr = y * w;
        let r_next = (y + 1) * w;
        for x in 1..(w - 1) {
            // 3x3 정수 가우시안 커널 [1 2 1; 2 4 2; 1 2 1] / 16
            let blur = (pixels[r_prev + x - 1] as i32
                + (pixels[r_prev + x] as i32) * 2
                + pixels[r_prev + x + 1] as i32
                + (pixels[r_curr + x - 1] as i32) * 2
                + (pixels[r_curr + x] as i32) * 4
                + (pixels[r_curr + x + 1] as i32) * 2
                + pixels[r_next + x - 1] as i32
                + (pixels[r_next + x] as i32) * 2
                + pixels[r_next + x + 1] as i32)
                >> 4;
            let center = pixels[r_curr + x] as i32;
            let diff = center - blur;
            let enhanced = center + ((diff * SHARPEN_GAIN_Q4) >> 4);
            out[r_curr + x] = enhanced.clamp(0, 255) as u8;
        }
    }
    out
}

/// 4) 순수 정수 Sauvola 적응형 이진화 (`sauvola`): 스캔·팩스·뒷면 비침 제거
pub fn apply_sauvola_binarize(pixels: &[u8], w: usize, h: usize) -> Vec<u8> {
    let (sat, sat2) = build_integral_sum_sq(pixels, w, h);
    let stride = w + 1;
    let r = SAUVOLA_RADIUS_PX.min(w / 2).min(h / 2).max(4);
    let mut out = vec![255u8; w * h];

    for y in 0..h {
        let y0 = y.saturating_sub(r);
        let y1 = (y + r + 1).min(h);
        let row_off = y * w;
        for x in 0..w {
            let x0 = x.saturating_sub(r);
            let x1 = (x + r + 1).min(w);
            let area = ((x1 - x0) * (y1 - y0)) as u64;
            let s1 = rect_sum(&sat, stride, x0, y0, x1, y1);
            let s2 = rect_sum(&sat2, stride, x0, y0, x1, y1);
            let mean = s1 / area.max(1);
            let mean_sq = s2 / area.max(1);
            let var = mean_sq.saturating_sub(mean * mean);
            let std_dev = isqrt_u64(var);
            // Sauvola 임계치: T = mean * (1 + k * (std / 128 - 1))
            // 정수 Q8 근사: factor_q8 = 256 + (k_q8 * (std - 128)) / 128
            let delta = (std_dev as i64) - 128;
            let factor_q8 = (256i64 + (SAUVOLA_K_Q8 * delta) / 128).clamp(96, 320);
            let thr = ((mean as i64 * factor_q8) >> 8).clamp(24, 240) as u8;
            let px = pixels[row_off + x];
            // 소프트 클리핑: 배경(px >= thr)은 255로 정리하고 획(px < thr)은 대비 보존
            out[row_off + x] = if px >= thr {
                255
            } else {
                px.saturating_mul(2) / 3
            };
        }
    }
    out
}

/// 비트마스크 순서대로 순수 정수 전처리 필터 파이프라인 적용
pub fn apply_filter_pipeline(pixels: &[u8], w: usize, h: usize, mask: u32) -> Vec<u8> {
    let mut cur = pixels.to_vec();
    if mask == 0 || w == 0 || h == 0 {
        return cur;
    }
    if (mask & FILTER_BIT_SHADOW) != 0 {
        cur = apply_shadow_removal(&cur, w, h);
    }
    if (mask & FILTER_BIT_UNRULE) != 0 {
        cur = apply_notebook_unrule(&cur, w, h);
    }
    if (mask & FILTER_BIT_SHARPEN) != 0 {
        cur = apply_sharpen(&cur, w, h);
    }
    if (mask & FILTER_BIT_SAUVOLA) != 0 {
        cur = apply_sauvola_binarize(&cur, w, h);
    }
    cur
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_shadow_removal_equalizes_uneven_lighting() {
        let (w, h) = (64, 48);
        let mut img = vec![240u8; w * h];
        // 왼쪽 절반에 짙은 그림자(배경 100), 중앙에 글씨 획(배경 - 55)
        for y in 0..h {
            for x in 0..w {
                let bg = if x < 32 { 100u8 } else { 235u8 };
                img[y * w + x] = bg;
            }
        }
        for x in 10..20 {
            img[24 * w + x] = 45;
        }
        let out = apply_shadow_removal(&img, w, h);
        // 그림자 영역 배경이 200+ 로 균일화되고 글씨 획은 배경보다 뚜렷이 어두워야 함
        assert!(out[8 * w + 8] > 200);
        assert!(out[24 * w + 15] + 60 < out[8 * w + 8]);
    }

    #[test]
    fn test_unrule_removes_horizontal_line_and_preserves_vertical_stroke() {
        let (w, h) = (64, 32);
        let mut img = vec![245u8; w * h];
        // y=16 에 1px 공책 가로줄
        for x in 0..w {
            img[16 * w + x] = 110;
        }
        // x=20 에 세로 글씨 획 (y=8..24)
        for y in 8..24 {
            img[y * w + 20] = 35;
        }
        let out = apply_notebook_unrule(&img, w, h);
        // 빈 배경의 가로줄(x=5, y=16)은 제거되어 밝아짐
        assert!(out[16 * w + 5] > 220);
        // 글씨 획 교차점(x=20, y=16)은 어둡게 보존됨
        assert!(out[16 * w + 20] < 130);
    }

    #[test]
    fn test_sharpen_and_sauvola_preserve_text_stroke() {
        let (w, h) = (48, 32);
        let mut img = vec![230u8; w * h];
        for y in 12..18 {
            for x in 12..36 {
                img[y * w + x] = 75;
            }
        }
        let sharp = apply_sharpen(&img, w, h);
        assert!(sharp[12 * w + 20] <= img[12 * w + 20]);
        let bin = apply_sauvola_binarize(&img, w, h);
        assert_eq!(bin[2 * w + 2], 255);
        assert!(bin[15 * w + 20] < 100);
    }
}
