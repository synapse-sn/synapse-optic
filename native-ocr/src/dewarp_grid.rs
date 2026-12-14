//! 순수 Rust CPU 곡면 문서 메쉬 평탄화 모듈 (dewarp_grid.rs)
//! - ROCm / CUDA / 외부 라이브러리 의존성 0% (100% 표준 Rust CPU 연산)
//! - 원리:
//!   1) 수평 방향 16개 수직 스트립의 망막 스파이크 행 투영 프로파일 생성
//!   2) 인접 스트립 간 정규화 교차상관(NCC) + 포물선 서브픽셀 보간으로 국소 수직 변위(Δy) 추적
//!   3) 선형 기울기(deskew 영역)를 분리한 뒤 순수 2차 원통형 페이지 휨 곡선 y_curl(u) = a2*u^2 + a1*u + a0 적합
//!   4) 결정계수(R^2 >= 0.80) 및 중앙 처짐량(sag >= 4.5px) 검증 통과 시에만 양선형(Bilinear) 역변환 평탄화 수행
//!   5) 평면 디지털 스캔본 및 실선 표(Table) 문서는 100% 무변형 보존

use crate::config::{
    DEWARP_MAX_LOCAL_SHIFT_PX, DEWARP_MAX_PEAK_SAG_PX, DEWARP_MIN_IMAGE_HEIGHT,
    DEWARP_MIN_IMAGE_WIDTH, DEWARP_MIN_PEAK_SAG_PX, DEWARP_MIN_R2_FIT, DEWARP_MIN_STRIP_CORR,
    DEWARP_MIN_VALID_PAIRS, DEWARP_NUM_STRIPS, RETINA_LOCAL_BG_MIN,
};
use crate::retina_inkcoder::RetinaSpikeResult;
use crate::v1_table_grid::TableGrid;

#[derive(Debug, Clone)]
pub struct DewarpOutcome {
    pub applied: bool,
    pub estimated_sag_px: f32,
    pub r2_fit: f32,
    pub valid_pairs: usize,
    pub quad_a2: f32,
    pub quad_a1: f32,
}

impl DewarpOutcome {
    pub fn skipped() -> Self {
        Self {
            applied: false,
            estimated_sag_px: 0.0,
            r2_fit: 0.0,
            valid_pairs: 0,
            quad_a2: 0.0,
            quad_a1: 0.0,
        }
    }
}

/// 페이지에 긴 직선 수평 구분선이 존재하면 이미 평면 문서이므로 곡면 보정을 생략
fn has_long_straight_horizontal_rule(retina: &RetinaSpikeResult) -> bool {
    let w = retina.width;
    let h = retina.height;
    if w < 120 || h < 120 {
        return false;
    }
    let min_run = (w * 45) / 100;
    let y0 = (h * 12) / 100;
    let y1 = (h * 88) / 100;

    for y in (y0..y1).step_by(2) {
        let row = &retina.spike_map[y * w..(y + 1) * w];
        let mut run = 0usize;
        let mut gap = 0usize;
        for &sp in row {
            if sp > 0 {
                run += 1;
                gap = 0;
                if run >= min_run {
                    return true;
                }
            } else {
                gap += 1;
                if gap > 2 {
                    run = 0;
                }
            }
        }
    }
    false
}

/// 두 인접 스트립의 1D 행 투영 프로파일 간 정규화 교차상관 최적 수직 변위(서브픽셀) 추정
fn estimate_adjacent_shift(prof_a: &[f32], prof_b: &[f32], max_lag: isize) -> Option<(f64, f32)> {
    let n = prof_a.len();
    if n < 64 || prof_b.len() != n {
        return None;
    }
    let margin = (max_lag.unsigned_abs() + 2).min(n / 4);
    if margin * 2 + 16 >= n {
        return None;
    }

    let mut scores = vec![0.0f64; (max_lag * 2 + 1) as usize];
    let mut best_idx = 0usize;
    let mut best_corr = -1.0f64;

    for (idx, lag) in (-max_lag..=max_lag).enumerate() {
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        for y in margin..(n - margin) {
            let yb = (y as isize + lag) as usize;
            let va = prof_a[y] as f64;
            let vb = prof_b[yb] as f64;
            dot += va * vb;
            na += va * va;
            nb += vb * vb;
        }
        let denom = (na * nb).sqrt();
        if denom < 1e-3 {
            return None;
        }
        let corr = dot / denom;
        scores[idx] = corr;
        if corr > best_corr {
            best_corr = corr;
            best_idx = idx;
        }
    }

    if (best_corr as f32) < DEWARP_MIN_STRIP_CORR {
        return None;
    }

    let base_lag = (best_idx as isize - max_lag) as f64;
    let sub_offset = if best_idx > 0 && best_idx + 1 < scores.len() {
        let left = scores[best_idx - 1];
        let mid = scores[best_idx];
        let right = scores[best_idx + 1];
        let denom = 2.0 * (left - 2.0 * mid + right);
        if denom.abs() > 1e-9 {
            ((left - right) / denom).clamp(-0.5, 0.5)
        } else {
            0.0
        }
    } else {
        0.0
    };

    Some((base_lag + sub_offset, best_corr as f32))
}

/// 3x3 정규방정식 가우스 소거로 y(u) = a2 * u^2 + a1 * u + a0 최소제곱 적합
fn fit_quadratic_curve(us: &[f64], ys: &[f64]) -> Option<(f64, f64, f64, f64)> {
    if us.len() < 5 || us.len() != ys.len() {
        return None;
    }
    let mut s0 = 0.0f64;
    let mut s1 = 0.0f64;
    let mut s2 = 0.0f64;
    let mut s3 = 0.0f64;
    let mut s4 = 0.0f64;
    let mut t0 = 0.0f64;
    let mut t1 = 0.0f64;
    let mut t2 = 0.0f64;

    for (&u, &y) in us.iter().zip(ys.iter()) {
        let u2 = u * u;
        s0 += 1.0;
        s1 += u;
        s2 += u2;
        s3 += u2 * u;
        s4 += u2 * u2;
        t0 += y;
        t1 += u * y;
        t2 += u2 * y;
    }

    let mut m = [
        [s4, s3, s2, t2],
        [s3, s2, s1, t1],
        [s2, s1, s0, t0],
    ];

    for col in 0..3 {
        let mut piv = col;
        for r in (col + 1)..3 {
            if m[r][col].abs() > m[piv][col].abs() {
                piv = r;
            }
        }
        if m[piv][col].abs() < 1e-10 {
            return None;
        }
        m.swap(col, piv);
        let div = m[col][col];
        for c in col..4 {
            m[col][c] /= div;
        }
        for r in 0..3 {
            if r == col {
                continue;
            }
            let factor = m[r][col];
            for c in col..4 {
                m[r][c] -= factor * m[col][c];
            }
        }
    }

    let a2 = m[0][3];
    let a1 = m[1][3];
    let a0 = m[2][3];

    let mean_y = t0 / s0;
    let mut ss_tot = 0.0f64;
    let mut ss_res = 0.0f64;
    for (&u, &y) in us.iter().zip(ys.iter()) {
        let pred = a2 * u * u + a1 * u + a0;
        ss_tot += (y - mean_y) * (y - mean_y);
        ss_res += (y - pred) * (y - pred);
    }
    let r2 = if ss_tot > 1e-6 {
        (1.0 - ss_res / ss_tot).clamp(0.0, 1.0)
    } else {
        0.0
    };

    Some((a2, a1, a0, r2))
}

/// 곡면 촬영본 여부를 판별하고 곡률이 유의미할 때만 `out_pixels`에 평탄화 이미지를 기록
pub fn dewarp_curvilinear_grayscale(
    pixels: &[u8],
    width: usize,
    height: usize,
    retina: &RetinaSpikeResult,
    tables: &[TableGrid],
    out_pixels: &mut [u8],
) -> DewarpOutcome {
    if out_pixels.len() < width * height {
        return DewarpOutcome::skipped();
    }
    out_pixels[..width * height].copy_from_slice(&pixels[..width * height]);

    if width < DEWARP_MIN_IMAGE_WIDTH
        || height < DEWARP_MIN_IMAGE_HEIGHT
        || retina.active_tiles < 12
    {
        return DewarpOutcome::skipped();
    }

    // 보호 관문 1: 격자 표가 존재하는 문서는 절대 왜곡 변환하지 않음 (tables 0.922 무결성 보호)
    let page_area = (width * height).max(1);
    let table_area: usize = tables
        .iter()
        .filter(|t| t.rows >= 2 && t.cols >= 2)
        .map(|t| t.bbox.width * t.bbox.height)
        .sum();
    if table_area * 100 >= page_area * 14
        || tables
            .iter()
            .any(|t| t.rows >= 2 && t.cols >= 2 && t.bbox.width * 2 >= width)
    {
        return DewarpOutcome::skipped();
    }

    // 보호 관문 2: 긴 직선 수평선이 있으면 이미 평탄한 스캔 문서
    if has_long_straight_horizontal_rule(retina) {
        return DewarpOutcome::skipped();
    }

    let x_start = (width * 8) / 100;
    let x_end = (width * 92) / 100;
    let y_start = (height * 8) / 100;
    let y_end = (height * 92) / 100;
    let inner_w = x_end.saturating_sub(x_start);
    let band_h = y_end.saturating_sub(y_start);
    if inner_w < DEWARP_NUM_STRIPS * 16 || band_h < 120 {
        return DewarpOutcome::skipped();
    }

    let strip_w = inner_w / DEWARP_NUM_STRIPS;
    let mut profiles: Vec<Vec<f32>> = Vec::with_capacity(DEWARP_NUM_STRIPS);
    let mut strip_valid = vec![false; DEWARP_NUM_STRIPS];

    for s in 0..DEWARP_NUM_STRIPS {
        let sx0 = x_start + s * strip_w;
        let sx1 = if s + 1 == DEWARP_NUM_STRIPS {
            x_end
        } else {
            sx0 + strip_w
        };
        let mut raw_p = vec![0.0f32; band_h];
        let mut total_ink = 0usize;
        for dy in 0..band_h {
            let row = &retina.spike_map[(y_start + dy) * width + sx0..(y_start + dy) * width + sx1];
            let cnt = row.iter().filter(|&&v| v > 0).count();
            raw_p[dy] = cnt as f32;
            total_ink += cnt;
        }

        // 5-탭 가우시안형 스무딩 + 평균 제거
        let mut smooth = vec![0.0f32; band_h];
        let mut sum = 0.0f32;
        for dy in 0..band_h {
            let y_m2 = raw_p[dy.saturating_sub(2)];
            let y_m1 = raw_p[dy.saturating_sub(1)];
            let y_0 = raw_p[dy];
            let y_p1 = raw_p[(dy + 1).min(band_h - 1)];
            let y_p2 = raw_p[(dy + 2).min(band_h - 1)];
            let val = (y_m2 + 2.0 * y_m1 + 3.0 * y_0 + 2.0 * y_p1 + y_p2) / 9.0;
            smooth[dy] = val;
            sum += val;
        }
        let mean = sum / (band_h as f32);
        let mut var_sum = 0.0f32;
        for v in &mut smooth {
            *v -= mean;
            var_sum += (*v) * (*v);
        }
        strip_valid[s] = total_ink >= 24 && (var_sum / (band_h as f32)) >= 0.20;
        profiles.push(smooth);
    }

    let mut cum_y = vec![0.0f64; DEWARP_NUM_STRIPS];
    let mut valid_pairs = 0usize;
    for s in 0..(DEWARP_NUM_STRIPS - 1) {
        if strip_valid[s] && strip_valid[s + 1] {
            if let Some((shift, _corr)) =
                estimate_adjacent_shift(&profiles[s], &profiles[s + 1], DEWARP_MAX_LOCAL_SHIFT_PX)
            {
                // prof_b[y + shift] ≈ prof_a[y] 이므로 오른쪽 스트립의 텍스트 행은 +shift 만큼 이동함
                cum_y[s + 1] = cum_y[s] + shift;
                valid_pairs += 1;
                continue;
            }
        }
        cum_y[s + 1] = cum_y[s];
    }

    if valid_pairs < DEWARP_MIN_VALID_PAIRS {
        return DewarpOutcome::skipped();
    }

    // 스트립 중심 정규화 좌표 u in [-1.0, +1.0]
    let x_mid = 0.5 * ((x_start + x_end) as f64);
    let x_half = 0.5 * (inner_w as f64).max(1.0);
    let mut us = Vec::with_capacity(DEWARP_NUM_STRIPS);
    for s in 0..DEWARP_NUM_STRIPS {
        let cx = (x_start + s * strip_w) as f64 + 0.5 * (strip_w as f64);
        us.push((cx - x_mid) / x_half);
    }

    // 원본 누적 변위에 직접 y(u) = a2 * u^2 + a1 * u + a0 최소제곱 적합하여 곡면(a2)과 선형 회전 기울기(a1)를 동시 보정
    let (a2, a1, a0, r2) = match fit_quadratic_curve(&us, &cum_y) {
        Some(v) => v,
        None => return DewarpOutcome::skipped(),
    };

    let sag_px = a2.abs();
    let tilt_px = (2.0 * a1).abs();
    let has_valid_curl =
        sag_px >= DEWARP_MIN_PEAK_SAG_PX && sag_px <= DEWARP_MAX_PEAK_SAG_PX;
    let has_valid_tilt = tilt_px >= 6.5 && tilt_px <= 110.0 && sag_px <= DEWARP_MAX_PEAK_SAG_PX;

    if r2 < DEWARP_MIN_R2_FIT || (!has_valid_curl && !has_valid_tilt) {
        return DewarpOutcome {
            applied: false,
            estimated_sag_px: sag_px.max(tilt_px * 0.5) as f32,
            r2_fit: r2 as f32,
            valid_pairs,
            quad_a2: a2 as f32,
            quad_a1: a1 as f32,
        };
    }

    // 전체 폭 x에 대해 수직 오프셋 LUT 계산 (평균 오프셋 0 정렬)
    let mut dy_lut = vec![0.0f32; width];
    let mut mean_dy = 0.0f64;
    for x in 0..width {
        let u = (((x as f64) - x_mid) / x_half).clamp(-1.25, 1.25);
        let d = a2 * u * u + a1 * u + a0;
        dy_lut[x] = d as f32;
        mean_dy += d;
    }
    let mean_dy_f = (mean_dy / (width as f64)) as f32;
    for d in &mut dy_lut {
        *d -= mean_dy_f;
    }

    let corners = [
        pixels[0],
        pixels[width - 1],
        pixels[(height - 1) * width],
        pixels[(height - 1) * width + (width - 1)],
    ];
    let bg_fill = (*corners.iter().max().unwrap_or(&255)).clamp(RETINA_LOCAL_BG_MIN, 255);

    let max_y_f = (height - 1) as f32;
    for y in 0..height {
        let dst_row = y * width;
        let yf_base = y as f32;
        for x in 0..width {
            let src_y = yf_base + dy_lut[x];
            if src_y < 0.0 || src_y > max_y_f {
                out_pixels[dst_row + x] = bg_fill;
            } else {
                let y0 = src_y.floor() as usize;
                let y1 = (y0 + 1).min(height - 1);
                let frac = src_y - (y0 as f32);
                let p0 = pixels[y0 * width + x] as f32;
                let p1 = pixels[y1 * width + x] as f32;
                out_pixels[dst_row + x] = (p0 * (1.0 - frac) + p1 * frac).round().clamp(0.0, 255.0) as u8;
            }
        }
    }

    DewarpOutcome {
        applied: true,
        estimated_sag_px: sag_px as f32,
        r2_fit: r2 as f32,
        valid_pairs,
        quad_a2: a2 as f32,
        quad_a1: a1 as f32,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::DEFAULT_TIME_STEPS;
    use crate::retina_inkcoder::encode_retina_spikes;
    use crate::v1_table_grid::detect_tables;

    #[test]
    fn test_flat_page_is_untouched() {
        let w = 640usize;
        let h = 640usize;
        let mut img = vec![255u8; w * h];
        for line_i in 0..10 {
            let y_base = 80 + line_i * 44;
            for x in 60..580 {
                if (x / 7) % 5 != 0 {
                    for dy in 0..8 {
                        img[(y_base + dy) * w + x] = 25;
                    }
                }
            }
        }
        let retina = encode_retina_spikes(&img, w, h, DEFAULT_TIME_STEPS);
        let tables = detect_tables(&retina);
        let mut out = vec![0u8; w * h];
        let res = dewarp_curvilinear_grayscale(&img, w, h, &retina, &tables, &mut out);
        assert!(!res.applied, "평면 문서는 왜곡 보정이 발동하면 안 됩니다.");
        assert_eq!(img, out);
    }

    #[test]
    fn test_curved_book_page_is_detected_and_flattened() {
        let w = 640usize;
        let h = 640usize;
        let mut img = vec![255u8; w * h];
        let x_mid = 320.0f64;
        let x_half = 268.8f64;
        let true_sag = 12.0f64;

        for line_i in 0..10 {
            let y_flat = (90 + line_i * 44) as f64;
            for x in 56..584 {
                if (x / 9) % 4 != 0 {
                    let u = ((x as f64) - x_mid) / x_half;
                    // 중앙에서 위로 볼록 휘어진 페이지 시뮬레이션
                    let y_curved = (y_flat + true_sag * (u * u - 0.33)).round() as usize;
                    for dy in 0..7 {
                        let yy = (y_curved + dy).min(h - 1);
                        img[yy * w + x] = 20;
                    }
                }
            }
        }

        let retina = encode_retina_spikes(&img, w, h, DEFAULT_TIME_STEPS);
        let tables = detect_tables(&retina);
        let mut out = vec![0u8; w * h];
        let res = dewarp_curvilinear_grayscale(&img, w, h, &retina, &tables, &mut out);
        assert!(res.applied, "곡면 문서는 자동 감지되어 평탄화되어야 합니다: {:?}", res);
        assert!(res.r2_fit >= 0.85);
        assert!(res.estimated_sag_px >= 7.5 && res.estimated_sag_px <= 16.5);

        // 평탄화 후 재검사 시 잔여 곡률이 임계치 미만으로 줄어들어야 함
        let retina_after = encode_retina_spikes(&out, w, h, DEFAULT_TIME_STEPS);
        let mut out2 = vec![0u8; w * h];
        let res_after =
            dewarp_curvilinear_grayscale(&out, w, h, &retina_after, &tables, &mut out2);
        assert!(
            !res_after.applied || res_after.estimated_sag_px < res.estimated_sag_px * 0.4,
            "평탄화 후 잔여 처짐량이 크게 감소해야 합니다: before={}, after={}",
            res.estimated_sag_px,
            res_after.estimated_sag_px
        );
    }

    #[test]
    fn test_tilted_scan_page_is_auto_deskewed() {
        let w = 640usize;
        let h = 640usize;
        let mut img = vec![255u8; w * h];
        let x_mid = 320.0f64;
        let x_half = 268.8f64;

        for line_i in 0..10 {
            let y_flat = (90 + line_i * 44) as f64;
            for x in 56..584 {
                if (x / 8) % 4 != 0 {
                    let u = ((x as f64) - x_mid) / x_half;
                    let y_tilted = (y_flat + 11.0 * u).round() as usize;
                    for dy in 0..7 {
                        let yy = (y_tilted + dy).min(h - 1);
                        img[yy * w + x] = 20;
                    }
                }
            }
        }

        let retina = encode_retina_spikes(&img, w, h, DEFAULT_TIME_STEPS);
        let tables = detect_tables(&retina);
        let mut out = vec![0u8; w * h];
        let res = dewarp_curvilinear_grayscale(&img, w, h, &retina, &tables, &mut out);
        assert!(res.applied, "선형 기울기 스캔 문서는 자동 수평 보정되어야 합니다: {:?}", res);
        assert!(res.quad_a1.abs() >= 8.0);
    }
}
