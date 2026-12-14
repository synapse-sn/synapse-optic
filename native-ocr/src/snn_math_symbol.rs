//! 순수 Rust CPU 2D 수식·기호·원문자 스파이킹 인식기 (snn_math_symbol.rs / .snnmath)
//! - ROCm / CUDA / PyTorch 의존성 0% (학습 특징 추출과 추론 모두 100% 표준 Rust CPU에서 수행)
//! - 구성:
//!   1) 32x32 종횡비 보존 잉크 정규화 + 16차원 기하·위상 불변량(원형 외곽 고리, 근호 √ 지붕선, 분수 수평선 등)
//!   2) 24채널 V1 방향성 Gabor / 중심-주변(DoG) / 직교 획 필터 + T=4 LIF(Leaky Integrate-and-Fire) 스파이크 적분
//!   3) 4x4 공간 피라미드 풀링(384) + 위상 특징(16) = 400차원 스파이크 특징 벡터
//!   4) 은닉 LIF 층(400 -> 192, T=4) + 선형 Readout(592 -> K 클래스), `SNMT` v1 바이너리 포맷 로드

use std::fs::File;
use std::io::Read;
use std::sync::{Arc, Mutex, OnceLock};

use crate::config::{
    MATH_FEAT_DIM, MATH_LIF_LEAK, MATH_LIF_STEPS, MATH_LIF_THETA, MATH_PATCH_SIZE,
    MATH_POOL_GRID, MATH_STRUCT_FEATS, MATH_V1_CHANNELS, RETINA_LOCAL_BG_MIN, SNMT_MAGIC,
    SNMT_VERSION,
};

#[derive(Debug, Clone)]
pub struct MathSymbolPrediction {
    pub label: String,
    pub top2_label: String,
    pub probability: f32,
    pub confidence_margin: f32,
    pub firing_rate: f32,
    pub ring_enclosure_score: f32,
    pub radical_roof_score: f32,
    pub fraction_bar_score: f32,
}

pub struct SnnMathSymbolModel {
    pub feat_dim: usize,
    pub hidden_dim: usize,
    pub num_classes: usize,
    pub lif_steps: usize,
    pub leak: f32,
    pub theta: f32,
    pub labels: Vec<String>,
    pub w_hidden: Vec<f32>, // [hidden_dim * feat_dim]
    pub b_hidden: Vec<f32>, // [hidden_dim]
    pub w_out: Vec<f32>,    // [num_classes * (feat_dim + hidden_dim)]
    pub b_out: Vec<f32>,    // [num_classes]
}

static CACHED_MATH_MODEL: OnceLock<Mutex<Option<(String, Arc<SnnMathSymbolModel>)>>> =
    OnceLock::new();

fn read_u32_le(buf: &[u8], pos: &mut usize) -> Result<u32, String> {
    if *pos + 4 > buf.len() {
        return Err(".snnmath 헤더 바이트가 부족합니다.".to_string());
    }
    let val = u32::from_le_bytes([buf[*pos], buf[*pos + 1], buf[*pos + 2], buf[*pos + 3]]);
    *pos += 4;
    Ok(val)
}

fn read_f32_le(buf: &[u8], pos: &mut usize) -> Result<f32, String> {
    Ok(f32::from_bits(read_u32_le(buf, pos)?))
}

fn read_f32_vec(buf: &[u8], pos: &mut usize, count: usize) -> Result<Vec<f32>, String> {
    let bytes = count
        .checked_mul(4)
        .ok_or_else(|| ".snnmath 텐서 크기 오버플로".to_string())?;
    if *pos + bytes > buf.len() {
        return Err(format!(
            ".snnmath 가중치 바이트 부족: 필요 {bytes}B, 남은 {}B",
            buf.len().saturating_sub(*pos)
        ));
    }
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let base = *pos + i * 4;
        out.push(f32::from_le_bytes([
            buf[base],
            buf[base + 1],
            buf[base + 2],
            buf[base + 3],
        ]));
    }
    *pos += bytes;
    Ok(out)
}

/// 24채널 3x3 V1 방향성·곡률·근호·원형 에지 필터 뱅크 생성 (결정론적 상수 커널)
fn v1_filter_bank() -> [[[f32; 9]; MATH_V1_CHANNELS]; 1] {
    [[
        // 0..3: 수평 에지 / 선분 검출 (위/아래/중앙리지/이중선)
        [-1.0, -1.0, -1.0, 2.0, 2.0, 2.0, -1.0, -1.0, -1.0],
        [-1.0, -2.0, -1.0, 0.0, 0.0, 0.0, 1.0, 2.0, 1.0],
        [1.0, 2.0, 1.0, 0.0, 0.0, 0.0, -1.0, -2.0, -1.0],
        [0.5, 1.0, 0.5, 1.0, 2.0, 1.0, -1.5, -3.0, -1.5],
        // 4..7: 수직 에지 / 기둥 검출
        [-1.0, 2.0, -1.0, -1.0, 2.0, -1.0, -1.0, 2.0, -1.0],
        [-1.0, 0.0, 1.0, -2.0, 0.0, 2.0, -1.0, 0.0, 1.0],
        [1.0, 0.0, -1.0, 2.0, 0.0, -2.0, 1.0, 0.0, -1.0],
        [-1.5, 1.0, 0.5, -3.0, 2.0, 1.0, -1.5, 1.0, 0.5],
        // 8..11: +45도 대각선 (근호 상승 획 / 원호 북서-남동)
        [-1.0, -1.0, 2.0, -1.0, 2.0, -1.0, 2.0, -1.0, -1.0],
        [0.0, 1.0, 2.0, -1.0, 0.0, 1.0, -2.0, -1.0, 0.0],
        [0.0, -1.0, -2.0, 1.0, 0.0, -1.0, 2.0, 1.0, 0.0],
        [-0.5, 0.5, 1.5, -0.5, 1.5, 0.5, 1.5, -0.5, -0.5],
        // 12..15: -45도 대각선 (근호 좌측 V 꺾임 / 원호 북동-남서)
        [2.0, -1.0, -1.0, -1.0, 2.0, -1.0, -1.0, -1.0, 2.0],
        [2.0, 1.0, 0.0, 1.0, 0.0, -1.0, 0.0, -1.0, -2.0],
        [-2.0, -1.0, 0.0, -1.0, 0.0, 1.0, 0.0, 1.0, 2.0],
        [1.5, 0.5, -0.5, 0.5, 1.5, -0.5, -0.5, -0.5, 1.5],
        // 16..19: 중심-주변(ON/OFF DoG) 및 끝점/교차점 검출
        [-0.5, -0.5, -0.5, -0.5, 4.0, -0.5, -0.5, -0.5, -0.5],
        [0.5, 0.5, 0.5, 0.5, -4.0, 0.5, 0.5, 0.5, 0.5],
        [-1.0, 1.5, -1.0, 1.5, 2.0, 1.5, -1.0, 1.5, -1.0],
        [1.5, -1.0, 1.5, -1.0, 2.0, -1.0, 1.5, -1.0, 1.5],
        // 20..23: ㄱ/ㄴ/ㄷ/근호 코너 검출기 (상좌, 상우, 하좌, 하우 직각 코너)
        [1.5, 1.5, 1.0, 1.5, 0.5, -1.5, 1.0, -1.5, -2.0],
        [1.0, 1.5, 1.5, -1.5, 0.5, 1.5, -2.0, -1.5, 1.0],
        [1.0, -1.5, -2.0, 1.5, 0.5, -1.5, 1.5, 1.5, 1.0],
        [-2.0, -1.5, 1.0, -1.5, 0.5, 1.5, 1.0, 1.5, 1.5],
    ]]
}

/// 그레이스케일 패치를 32x32 종횡비 보존 잉크 맵 [0.0..1.0]으로 정규화하고 기하 메트릭 반환
fn normalize_patch_32(pixels: &[u8], width: usize, height: usize) -> ([f32; 1024], f32, f32) {
    let mut canvas = [0.0f32; 1024];
    if width == 0 || height == 0 || pixels.len() < width * height {
        return (canvas, 1.0, 0.0);
    }

    let corners = [
        pixels[0],
        pixels[width - 1],
        pixels[(height - 1) * width],
        pixels[(height - 1) * width + (width - 1)],
    ];
    let bg = (*corners.iter().max().unwrap_or(&255)).clamp(RETINA_LOCAL_BG_MIN, 255) as f32;
    let ink_thr = (bg - 28.0).max(40.0);

    let mut x0 = width;
    let mut x1 = 0usize;
    let mut y0 = height;
    let mut y1 = 0usize;
    let mut found = false;

    for y in 0..height {
        for x in 0..width {
            if (pixels[y * width + x] as f32) < ink_thr {
                found = true;
                x0 = x0.min(x);
                x1 = x1.max(x);
                y0 = y0.min(y);
                y1 = y1.max(y);
            }
        }
    }

    if !found {
        return (canvas, (width as f32) / (height.max(1) as f32), 0.0);
    }

    let bw = (x1 - x0 + 1) as f32;
    let bh = (y1 - y0 + 1) as f32;
    let aspect = (bw / bh.max(1.0)).clamp(0.15, 6.0);

    // 28x28 내부 영역에 종횡비 보존 배치 (가장자리 2px 여백 유지)
    let target_box = 28.0f32;
    let scale = (target_box / bw.max(bh)).min(4.0);
    let dst_w = (bw * scale).round().clamp(2.0, 28.0) as usize;
    let dst_h = (bh * scale).round().clamp(2.0, 28.0) as usize;
    let pad_x = (MATH_PATCH_SIZE - dst_w) / 2;
    let pad_y = (MATH_PATCH_SIZE - dst_h) / 2;

    let mut ink_sum = 0.0f32;
    for dy in 0..dst_h {
        let sy = (y0 as f32 + ((dy as f32 + 0.5) / (dst_h as f32)) * bh - 0.5)
            .clamp(y0 as f32, y1 as f32);
        let sy0 = sy.floor() as usize;
        let sy1 = (sy0 + 1).min(height - 1);
        let fy = sy - (sy0 as f32);

        for dx in 0..dst_w {
            let sx = (x0 as f32 + ((dx as f32 + 0.5) / (dst_w as f32)) * bw - 0.5)
                .clamp(x0 as f32, x1 as f32);
            let sx0 = sx.floor() as usize;
            let sx1 = (sx0 + 1).min(width - 1);
            let fx = sx - (sx0 as f32);

            let p00 = pixels[sy0 * width + sx0] as f32;
            let p01 = pixels[sy0 * width + sx1] as f32;
            let p10 = pixels[sy1 * width + sx0] as f32;
            let p11 = pixels[sy1 * width + sx1] as f32;
            let p = p00 * (1.0 - fx) * (1.0 - fy)
                + p01 * fx * (1.0 - fy)
                + p10 * (1.0 - fx) * fy
                + p11 * fx * fy;

            let ink = ((bg - p) / (bg - 20.0).max(32.0)).clamp(0.0, 1.0);
            canvas[(pad_y + dy) * MATH_PATCH_SIZE + (pad_x + dx)] = ink;
            ink_sum += ink;
        }
    }

    let fill_ratio = ink_sum / ((dst_w * dst_h).max(1) as f32);
    (canvas, aspect, fill_ratio)
}

/// 2D 수식·원문자 전용 16차원 기하·위상 불변 특징 계산
fn compute_structural_invariants(
    canvas: &[f32; 1024],
    aspect: f32,
    fill_ratio: f32,
) -> [f32; MATH_STRUCT_FEATS] {
    // 1) 원문자(①~⑨, ㉠~㉤, ⓐ~ⓔ) 외곽 폐곡선 고리 연속성 점수 (16방향 방사형 스캔)
    let dirs: [(f32, f32); 16] = [
        (1.0, 0.0),
        (0.9239, 0.3827),
        (0.7071, 0.7071),
        (0.3827, 0.9239),
        (0.0, 1.0),
        (-0.3827, 0.9239),
        (-0.7071, 0.7071),
        (-0.9239, 0.3827),
        (-1.0, 0.0),
        (-0.9239, -0.3827),
        (-0.7071, -0.7071),
        (-0.3827, -0.9239),
        (0.0, -1.0),
        (0.3827, -0.9239),
        (0.7071, -0.7071),
        (0.9239, -0.3827),
    ];
    let mut ring_hits = 0usize;
    let mut inner_moat_clear = 0usize;
    for &(ux, uy) in &dirs {
        let mut outer_hit = false;
        let mut moat_min = 1.0f32;
        let mut r = 11.2f32;
        while r <= 15.0 {
            let xx = (15.5 + ux * r).round().clamp(0.0, 31.0) as usize;
            let yy = (15.5 + uy * r).round().clamp(0.0, 31.0) as usize;
            if canvas[yy * 32 + xx] >= 0.28 {
                outer_hit = true;
                break;
            }
            r += 0.7;
        }
        let mut rm = 8.2f32;
        while rm <= 10.6 {
            let xx = (15.5 + ux * rm).round().clamp(0.0, 31.0) as usize;
            let yy = (15.5 + uy * rm).round().clamp(0.0, 31.0) as usize;
            moat_min = moat_min.min(canvas[yy * 32 + xx]);
            rm += 0.8;
        }
        if outer_hit {
            ring_hits += 1;
        }
        if moat_min < 0.25 {
            inner_moat_clear += 1;
        }
    }
    let ring_hit_ratio = (ring_hits as f32) / 16.0;
    let ring_enclosure_score = if aspect >= 0.68 && aspect <= 1.45 {
        (ring_hit_ratio * (0.5 + 0.5 * ((inner_moat_clear as f32) / 16.0))).clamp(0.0, 1.0)
    } else {
        0.0
    };

    // 2) 근호(√) 상단 수평 지붕선(vinculum) + 좌측 V-갈고리 결합 점수 (종횡비 패딩 불변 경계 기준)
    let mut min_ix = 32usize;
    let mut max_ix = 0usize;
    let mut min_iy = 32usize;
    let mut max_iy = 0usize;
    for y in 0..32 {
        for x in 0..32 {
            if canvas[y * 32 + x] >= 0.25 {
                min_ix = min_ix.min(x);
                max_ix = max_ix.max(x);
                min_iy = min_iy.min(y);
                max_iy = max_iy.max(y);
            }
        }
    }

    let (top_bar_best, radical_roof_score) = if max_ix > min_ix + 6 && max_iy > min_iy + 6 {
        let span_x = max_ix - min_ix + 1;
        let rx0 = min_ix + span_x / 3;
        let rx_len = (max_ix - rx0 + 1).max(1);
        let mut t_best = 0.0f32;
        for y in min_iy..=(min_iy + 3).min(max_iy) {
            let hits = (rx0..=max_ix)
                .filter(|&x| canvas[y * 32 + x] >= 0.25)
                .count();
            t_best = t_best.max((hits as f32) / (rx_len as f32));
        }
        let hx1 = (min_ix + (span_x * 42) / 100).min(max_ix);
        let mut l_hook = 0.0f32;
        for y in (min_iy + 2).min(max_iy)..=max_iy {
            for x in min_ix..=hx1 {
                l_hook += canvas[y * 32 + x];
            }
        }
        let b_bar = (rx0..=max_ix)
            .map(|x| canvas[max_iy * 32 + x].max(canvas[max_iy.saturating_sub(1) * 32 + x]))
            .filter(|&v| v >= 0.28)
            .count() as f32
            / (rx_len as f32);
        let r_score =
            (t_best * (l_hook / 10.0).clamp(0.0, 1.0) * (1.0 - 0.65 * b_bar)).clamp(0.0, 1.0);
        (t_best, r_score)
    } else {
        (0.0, 0.0)
    };

    // 3) 2차원 수직 분수(a / b) 중앙 가로줄 + 상·하단 분리 점수
    let mut mid_bar_best = 0.0f32;
    let mut mid_bar_y = 15usize;
    for y in 13..=18 {
        let hits = (4..=27).filter(|&x| canvas[y * 32 + x] >= 0.30).count();
        let ratio = (hits as f32) / 24.0;
        if ratio > mid_bar_best {
            mid_bar_best = ratio;
            mid_bar_y = y;
        }
    }
    let top_num_ink: f32 = (2..mid_bar_y.saturating_sub(1))
        .map(|y| (6..26).map(|x| canvas[y * 32 + x]).sum::<f32>())
        .sum::<f32>()
        / 80.0;
    let bot_den_ink: f32 = ((mid_bar_y + 2)..30)
        .map(|y| (6..26).map(|x| canvas[y * 32 + x]).sum::<f32>())
        .sum::<f32>()
        / 80.0;
    let fraction_bar_score =
        (mid_bar_best * top_num_ink.clamp(0.0, 1.0) * bot_den_ink.clamp(0.0, 1.0)).clamp(0.0, 1.0);

    // 4) 질량 중심, 중심 코어 밀도, 좌우/상하 대칭성, 수평/수직 교차수(Crossing number)
    let mut sum_w = 1e-5f32;
    let mut cx = 0.0f32;
    let mut cy = 0.0f32;
    let mut center_core = 0.0f32;
    let mut sym_lr = 0.0f32;
    let mut sym_tb = 0.0f32;

    for y in 0..32 {
        for x in 0..32 {
            let v = canvas[y * 32 + x];
            sum_w += v;
            cx += v * (x as f32 / 31.0);
            cy += v * (y as f32 / 31.0);
            if (12..=19).contains(&x) && (12..=19).contains(&y) {
                center_core += v;
            }
            sym_lr += (v - canvas[y * 32 + (31 - x)]).abs();
            sym_tb += (v - canvas[(31 - y) * 32 + x]).abs();
        }
    }
    cx /= sum_w;
    cy /= sum_w;
    center_core = (center_core / 64.0).clamp(0.0, 1.0);
    let lr_symmetry = (1.0 - sym_lr / 512.0).clamp(0.0, 1.0);
    let tb_symmetry = (1.0 - sym_tb / 512.0).clamp(0.0, 1.0);

    let count_h_cross = |y: usize| -> f32 {
        let mut trans = 0usize;
        let mut prev = canvas[y * 32] >= 0.30;
        for x in 1..32 {
            let cur = canvas[y * 32 + x] >= 0.30;
            if cur && !prev {
                trans += 1;
            }
            prev = cur;
        }
        (trans as f32 / 5.0).clamp(0.0, 1.0)
    };
    let count_v_cross = |x: usize| -> f32 {
        let mut trans = 0usize;
        let mut prev = canvas[x] >= 0.30;
        for y in 1..32 {
            let cur = canvas[y * 32 + x] >= 0.30;
            if cur && !prev {
                trans += 1;
            }
            prev = cur;
        }
        (trans as f32 / 5.0).clamp(0.0, 1.0)
    };

    [
        (aspect / 3.0).clamp(0.0, 1.5),
        (1.0 / aspect.max(0.25) / 3.0).clamp(0.0, 1.5),
        fill_ratio.clamp(0.0, 1.0),
        ring_enclosure_score,
        ring_hit_ratio,
        radical_roof_score,
        top_bar_best,
        fraction_bar_score,
        cx,
        cy,
        center_core,
        lr_symmetry,
        tb_symmetry,
        count_h_cross(10),
        count_h_cross(16),
        0.5 * (count_v_cross(16) + count_h_cross(22)),
    ]
}

/// 패치에서 400차원 V1-LIF 스파이크 특징 벡터를 추출 (학습과 추론 100% 동일 코드 경로)
pub fn extract_math_v1_lif_features(
    pixels: &[u8],
    width: usize,
    height: usize,
    out_feats: &mut [f32; MATH_FEAT_DIM],
) -> (f32, f32, f32, f32) {
    let (canvas, aspect, fill_ratio) = normalize_patch_32(pixels, width, height);
    let struct_feats = compute_structural_invariants(&canvas, aspect, fill_ratio);
    let kernels = &v1_filter_bank()[0];

    let cell_sz = MATH_PATCH_SIZE / MATH_POOL_GRID; // 8
    let mut total_spikes = 0usize;
    let total_possible = MATH_V1_CHANNELS * MATH_PATCH_SIZE * MATH_PATCH_SIZE * MATH_LIF_STEPS;

    for ch in 0..MATH_V1_CHANNELS {
        let k = &kernels[ch];
        let mut spike_rate_map = [0.0f32; 1024];

        for y in 0..MATH_PATCH_SIZE {
            let ym1 = y.saturating_sub(1);
            let yp1 = (y + 1).min(MATH_PATCH_SIZE - 1);
            for x in 0..MATH_PATCH_SIZE {
                let xm1 = x.saturating_sub(1);
                let xp1 = (x + 1).min(MATH_PATCH_SIZE - 1);

                let drive = k[0] * canvas[ym1 * 32 + xm1]
                    + k[1] * canvas[ym1 * 32 + x]
                    + k[2] * canvas[ym1 * 32 + xp1]
                    + k[3] * canvas[y * 32 + xm1]
                    + k[4] * canvas[y * 32 + x]
                    + k[5] * canvas[y * 32 + xp1]
                    + k[6] * canvas[yp1 * 32 + xm1]
                    + k[7] * canvas[yp1 * 32 + x]
                    + k[8] * canvas[yp1 * 32 + xp1];

                let pos_drive = drive.max(0.0) * 0.42;
                let mut v = 0.0f32;
                let mut sp_cnt = 0usize;
                for _t in 0..MATH_LIF_STEPS {
                    v = v * MATH_LIF_LEAK + pos_drive;
                    if v >= MATH_LIF_THETA {
                        sp_cnt += 1;
                        v -= MATH_LIF_THETA;
                    }
                }
                total_spikes += sp_cnt;
                spike_rate_map[y * 32 + x] = (sp_cnt as f32) / (MATH_LIF_STEPS as f32);
            }
        }

        // 4x4 공간 피라미드 (평균 + 최댓값 하이브리드 스파이크 풀링)
        for gy in 0..MATH_POOL_GRID {
            for gx in 0..MATH_POOL_GRID {
                let mut sum = 0.0f32;
                let mut mx = 0.0f32;
                for dy in 0..cell_sz {
                    let row_off = (gy * cell_sz + dy) * 32 + gx * cell_sz;
                    for dx in 0..cell_sz {
                        let r = spike_rate_map[row_off + dx];
                        sum += r;
                        if r > mx {
                            mx = r;
                        }
                    }
                }
                let mean = sum / ((cell_sz * cell_sz) as f32);
                let idx = ch * (MATH_POOL_GRID * MATH_POOL_GRID) + gy * MATH_POOL_GRID + gx;
                out_feats[idx] = 0.55 * mean + 0.45 * mx;
            }
        }
    }

    let base = MATH_V1_CHANNELS * MATH_POOL_GRID * MATH_POOL_GRID;
    out_feats[base..base + MATH_STRUCT_FEATS].copy_from_slice(&struct_feats);

    let firing_rate = (total_spikes as f32) / (total_possible.max(1) as f32);
    (
        firing_rate,
        struct_feats[3], // ring_enclosure_score
        struct_feats[5], // radical_roof_score
        struct_feats[7], // fraction_bar_score
    )
}

impl SnnMathSymbolModel {
    pub fn from_snmt_bytes(buf: &[u8]) -> Result<Self, String> {
        if buf.len() < 32 || &buf[0..4] != SNMT_MAGIC {
            return Err("유효한 .snnmath(SNMT) 매직 헤더가 아닙니다.".to_string());
        }
        let mut pos = 4usize;
        let ver = read_u32_le(buf, &mut pos)?;
        if ver != SNMT_VERSION {
            return Err(format!("지원하지 않는 .snnmath 버전입니다: {ver}"));
        }
        let feat_dim = read_u32_le(buf, &mut pos)? as usize;
        let hidden_dim = read_u32_le(buf, &mut pos)? as usize;
        let num_classes = read_u32_le(buf, &mut pos)? as usize;
        let lif_steps = read_u32_le(buf, &mut pos)? as usize;
        let leak = read_f32_le(buf, &mut pos)?;
        let theta = read_f32_le(buf, &mut pos)?;
        let label_bytes_len = read_u32_le(buf, &mut pos)? as usize;

        if feat_dim != MATH_FEAT_DIM || num_classes == 0 || hidden_dim == 0 {
            return Err(format!(
                ".snnmath 차원 불일치: feat_dim={feat_dim}(기대 {MATH_FEAT_DIM}), hidden={hidden_dim}, classes={num_classes}"
            ));
        }
        if pos + label_bytes_len > buf.len() {
            return Err(".snnmath 클래스 라벨 메타데이터가 손상되었습니다.".to_string());
        }
        let labels_raw = std::str::from_utf8(&buf[pos..pos + label_bytes_len])
            .map_err(|_| ".snnmath 라벨 문자열이 유효한 UTF-8이 아닙니다.".to_string())?;
        pos += label_bytes_len;

        let labels: Vec<String> = labels_raw.split('\n').map(|s| s.to_string()).collect();
        if labels.len() != num_classes {
            return Err(format!(
                ".snnmath 라벨 개수 불일치: {} vs {num_classes}",
                labels.len()
            ));
        }

        let w_hidden = read_f32_vec(buf, &mut pos, hidden_dim * feat_dim)?;
        let b_hidden = read_f32_vec(buf, &mut pos, hidden_dim)?;
        let concat_dim = feat_dim + hidden_dim;
        let w_out = read_f32_vec(buf, &mut pos, num_classes * concat_dim)?;
        let b_out = read_f32_vec(buf, &mut pos, num_classes)?;

        Ok(Self {
            feat_dim,
            hidden_dim,
            num_classes,
            lif_steps: lif_steps.max(1),
            leak,
            theta,
            labels,
            w_hidden,
            b_hidden,
            w_out,
            b_out,
        })
    }

    pub fn load_cached(path: &str) -> Result<Arc<Self>, String> {
        let mutex = CACHED_MATH_MODEL.get_or_init(|| Mutex::new(None));
        if let Ok(guard) = mutex.lock() {
            if let Some((cached_path, model)) = guard.as_ref() {
                if cached_path == path {
                    return Ok(Arc::clone(model));
                }
            }
        }
        let mut f = File::open(path)
            .map_err(|e| format!(".snnmath 파일을 열 수 없습니다 ({path}): {e}"))?;
        let mut raw = Vec::new();
        f.read_to_end(&mut raw)
            .map_err(|e| format!(".snnmath 읽기 오류: {e}"))?;
        let loaded = Arc::new(Self::from_snmt_bytes(&raw)?);
        if let Ok(mut guard) = mutex.lock() {
            *guard = Some((path.to_string(), Arc::clone(&loaded)));
        }
        Ok(loaded)
    }

    pub fn classify_patch(&self, pixels: &[u8], width: usize, height: usize) -> MathSymbolPrediction {
        let mut feats = [0.0f32; MATH_FEAT_DIM];
        let (v1_fr, ring_score, roof_score, frac_score) =
            extract_math_v1_lif_features(pixels, width, height, &mut feats);

        let mut h_rates = vec![0.0f32; self.hidden_dim];
        let mut hidden_spikes = 0usize;
        for h in 0..self.hidden_dim {
            let row = &self.w_hidden[h * self.feat_dim..(h + 1) * self.feat_dim];
            let mut drive = self.b_hidden[h];
            for i in 0..self.feat_dim {
                drive += row[i] * feats[i];
            }
            let mut v = 0.0f32;
            let mut sp = 0usize;
            for _t in 0..self.lif_steps {
                v = v * self.leak + drive;
                if v >= self.theta {
                    sp += 1;
                    v -= self.theta;
                }
            }
            hidden_spikes += sp;
            h_rates[h] = (sp as f32) / (self.lif_steps as f32);
        }

        let concat_dim = self.feat_dim + self.hidden_dim;
        let mut logits = vec![0.0f32; self.num_classes];
        let mut max_logit = f32::NEG_INFINITY;
        for c in 0..self.num_classes {
            let row = &self.w_out[c * concat_dim..(c + 1) * concat_dim];
            let mut sum = self.b_out[c];
            for i in 0..self.feat_dim {
                sum += row[i] * feats[i];
            }
            for h in 0..self.hidden_dim {
                sum += row[self.feat_dim + h] * h_rates[h];
            }
            logits[c] = sum;
            if sum > max_logit {
                max_logit = sum;
            }
        }

        let mut best_i = 0usize;
        let mut second_i = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        let mut second_v = f32::NEG_INFINITY;
        let mut exp_sum = 0.0f32;

        for (i, &lg) in logits.iter().enumerate() {
            exp_sum += (lg - max_logit).exp();
            if lg > best_v {
                second_v = best_v;
                second_i = best_i;
                best_v = lg;
                best_i = i;
            } else if lg > second_v {
                second_v = lg;
                second_i = i;
            }
        }

        let prob = ((best_v - max_logit).exp() / exp_sum.max(1e-8)).clamp(0.0, 1.0);
        let margin = if self.num_classes > 1 {
            (best_v - second_v).max(0.0)
        } else {
            best_v.max(0.0)
        };
        let hidden_fr = (hidden_spikes as f32) / ((self.hidden_dim * self.lif_steps).max(1) as f32);

        MathSymbolPrediction {
            label: self.labels[best_i].clone(),
            top2_label: self.labels[second_i].clone(),
            probability: prob,
            confidence_margin: margin,
            firing_rate: 0.5 * (v1_fr + hidden_fr),
            ring_enclosure_score: ring_score,
            radical_roof_score: roof_score,
            fraction_bar_score: frac_score,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::MATH_HIDDEN_DIM;

    #[test]
    fn test_circled_vs_plain_and_radical_structural_spikes() {
        // 1) 원문자 고리 패치 시뮬레이션 (반지름 13 외곽 원 + 내부 점)
        let mut circled = vec![255u8; 40 * 40];
        for y in 0..40 {
            for x in 0..40 {
                let dx = (x as f32) - 19.5;
                let dy = (y as f32) - 19.5;
                let r = (dx * dx + dy * dy).sqrt();
                if (r >= 14.5 && r <= 17.5) || (dx.abs() <= 4.0 && dy.abs() <= 1.5) {
                    circled[y * 40 + x] = 20;
                }
            }
        }
        let mut f_circ = [0.0f32; MATH_FEAT_DIM];
        let (_fr1, ring1, _roof1, _frac1) =
            extract_math_v1_lif_features(&circled, 40, 40, &mut f_circ);

        // 2) 단순 수직 막대('1' 또는 'I') 패치 시뮬레이션
        let mut plain_bar = vec![255u8; 40 * 40];
        for y in 5..35 {
            for x in 18..22 {
                plain_bar[y * 40 + x] = 20;
            }
        }
        let mut f_bar = [0.0f32; MATH_FEAT_DIM];
        let (_fr2, ring2, _roof2, _frac2) =
            extract_math_v1_lif_features(&plain_bar, 40, 40, &mut f_bar);

        assert!(
            ring1 > 0.65 && ring2 < 0.25,
            "원문자 폐곡선 점수가 일반 글리프와 명확히 구분되어야 합니다: ring1={ring1}, ring2={ring2}"
        );

        // 3) 근호(√) 지붕선 + 좌측 갈고리 패치 시뮬레이션
        let mut radical = vec![255u8; 44 * 40];
        for x in 15..40 {
            radical[4 * 44 + x] = 15;
            radical[5 * 44 + x] = 15;
        }
        for i in 0..22 {
            let y = 5 + i;
            let x = 15usize.saturating_sub(i / 3);
            radical[y * 44 + x] = 15;
            radical[y * 44 + x + 1] = 15;
        }
        for i in 0..8 {
            radical[(20 + i) * 44 + (3 + i)] = 15;
        }
        let mut f_rad = [0.0f32; MATH_FEAT_DIM];
        let (_fr3, _ring3, roof3, _frac3) =
            extract_math_v1_lif_features(&radical, 44, 40, &mut f_rad);
        assert!(roof3 > 0.45, "근호 지붕선 점수가 활성화되어야 합니다: roof3={roof3}");
    }

    #[test]
    fn test_snmt_binary_roundtrip_and_cpu_inference() {
        let labels = vec!["㉠".to_string(), "C".to_string(), "√3".to_string()];
        let labels_str = labels.join("\n");
        let label_bytes = labels_str.as_bytes();
        let hidden = MATH_HIDDEN_DIM;
        let concat_dim = MATH_FEAT_DIM + hidden;

        let mut buf = Vec::new();
        buf.extend_from_slice(SNMT_MAGIC);
        buf.extend_from_slice(&SNMT_VERSION.to_le_bytes());
        buf.extend_from_slice(&(MATH_FEAT_DIM as u32).to_le_bytes());
        buf.extend_from_slice(&(hidden as u32).to_le_bytes());
        buf.extend_from_slice(&(labels.len() as u32).to_le_bytes());
        buf.extend_from_slice(&(MATH_LIF_STEPS as u32).to_le_bytes());
        buf.extend_from_slice(&MATH_LIF_LEAK.to_le_bytes());
        buf.extend_from_slice(&MATH_LIF_THETA.to_le_bytes());
        buf.extend_from_slice(&(label_bytes.len() as u32).to_le_bytes());
        buf.extend_from_slice(label_bytes);

        let w_hidden = vec![0.01f32; hidden * MATH_FEAT_DIM];
        let b_hidden = vec![0.0f32; hidden];
        let mut w_out = vec![0.0f32; labels.len() * concat_dim];
        // ring_enclosure_score (base + 3) 가 높으면 클래스 0("㉠")이 발화하도록 설정
        let ring_idx = MATH_V1_CHANNELS * MATH_POOL_GRID * MATH_POOL_GRID + 3;
        w_out[ring_idx] = 8.0;
        let b_out = vec![0.0f32; labels.len()];

        for v in w_hidden
            .iter()
            .chain(b_hidden.iter())
            .chain(w_out.iter())
            .chain(b_out.iter())
        {
            buf.extend_from_slice(&v.to_le_bytes());
        }

        let model = SnnMathSymbolModel::from_snmt_bytes(&buf).expect("SNMT 로드 성공");
        let mut circled = vec![255u8; 40 * 40];
        for y in 0..40 {
            for x in 0..40 {
                let r = (((x as f32) - 19.5).powi(2) + ((y as f32) - 19.5).powi(2)).sqrt();
                if r >= 14.5 && r <= 17.5 {
                    circled[y * 40 + x] = 20;
                }
            }
        }
        let pred = model.classify_patch(&circled, 40, 40);
        assert_eq!(pred.label, "㉠");
        assert!(pred.confidence_margin > 1.0);
    }
}
