//! SNDet v2 (`SND2`) — 100% 무-마스터가중치 순수 이산 정수 4채널 2D 스파이킹 문서 검출기 & 학습기
//! - DBNet ONNX(88MB)를 대체하기 위한 다중스케일 `Conv-LIF + Dilated Conv-LIF + Skip Readout` 순수 정수 구조
//! - 다중 시정수 누설 은행 (`leak = 1/2` 빠른 획 경계 채널 + `leak = 7/8` 넓은 문맥 채널 — 비트 시프트만으로 연산!)
//! - 역치 창 대리 게이트(`|v - theta| <= theta >> 1`) 정수 역전파 + 4비트 히스테리시스 시냅스 전이 + 항상성 역치 조절

use std::fs::File;
use std::io::{Read, Write};

use crate::config::{
    DET2D_GRID_STRIDE, DET2D_H1_CHANNELS, DET2D_H2_CHANNELS, DET2D_MARGIN_INT, DET2D_OUT_CHANNELS,
    DET2D_POS_CLASS_WEIGHT, DET2D_SKIP_CONCAT_DIM, DET2D_STEM_CHANNELS, DET2D_TIME_STEPS,
    SND2_MAGIC, SND2_VERSION,
};
use crate::discrete_synapse::{DiscreteSynapseMatrix, SplitMix64Rng};
use crate::tropical_margin_loss::binary_2d_mask_margin_signal;

#[derive(Debug, Clone)]
pub struct Det2dStepMetrics {
    pub loss: i64,
    /// Q12 고정소수점 F1 점수 (`4096 == 1.000`)
    pub f1_q12: u32,
    pub tp: u64,
    pub fp: u64,
    pub fn_cnt: u64,
    pub flipped_synapses: usize,
}

/// 순수 이산 정수 2D 스파이킹 검출기 모델 및 학습 상태 (`FP32 / BF16 / I16 = 0 Byte`)
#[derive(Debug, Clone)]
pub struct PureIntDet2dTrainer {
    /// Layer 1: `3x3` Conv (`in=8 -> out=24`, rows=24, cols=72)
    pub conv1: DiscreteSynapseMatrix,
    /// Layer 2: `3x3` Dilated(d=2) Conv (`in=24 -> out=32`, rows=32, cols=216)
    pub conv2_dilated: DiscreteSynapseMatrix,
    /// Skip Readout: `(8 + 24 + 32 = 64) -> 4` 채널 (`[글줄핵, 표격자, 머리바닥글, 제목]`)
    pub readout: DiscreteSynapseMatrix,
    pub rng: SplitMix64Rng,
    pub total_steps: u64,
}

struct ForwardCache {
    gh: usize,
    gw: usize,
    /// `[gh * gw * 8]`, `0..=64` 정적 스템 특징 (나눗셈 `>> 2` 스케일)
    stem_u8: Vec<u8>,
    /// `[T][gh * gw * 24]` 이진 스파이크 및 창 게이트 마스크
    s1: Vec<Vec<u8>>,
    g1: Vec<Vec<u8>>,
    s1_ch_counts: Vec<u64>,
    /// `[T][gh * gw * 32]` 창 게이트 마스크
    g2: Vec<Vec<u8>>,
    s2_ch_counts: Vec<u64>,
    /// `[gh * gw * 64]` 다중스케일 시간 합산 특징 (`0..=16`)
    concat_feat: Vec<u8>,
    /// `[gh * gw * 4]` 최종 정수 로짓
    logits: Vec<i32>,
}

/// 비트 시프트 다중 시정수 누설: 짝수 채널은 빠른 감쇠(`v >> 1`, 0.5), 홀수 채널은 느린 감쇠(`v - (v >> 3)`, 0.875)
#[inline(always)]
fn multi_leak_shift(v: i32, ch: usize) -> i32 {
    if (ch & 1) == 0 {
        v >> 1
    } else {
        v - (v >> 3)
    }
}

impl PureIntDet2dTrainer {
    pub fn new(seed: u64) -> Self {
        let mut rng = SplitMix64Rng::new(seed);
        let conv1 = DiscreteSynapseMatrix::new_initialized(
            DET2D_H1_CHANNELS,
            DET2D_STEM_CHANNELS * 9,
            12,
            384,
            &mut rng,
        );
        let conv2_dilated = DiscreteSynapseMatrix::new_initialized(
            DET2D_H2_CHANNELS,
            DET2D_H1_CHANNELS * 9,
            10,
            64,
            &mut rng,
        );
        let readout = DiscreteSynapseMatrix::new_initialized(
            DET2D_OUT_CHANNELS,
            DET2D_SKIP_CONCAT_DIM,
            14,
            256,
            &mut rng,
        );
        Self {
            conv1,
            conv2_dilated,
            readout,
            rng,
            total_steps: 0,
        }
    }

    pub fn total_synapses(&self) -> usize {
        self.conv1.w_i8.len() + self.conv2_dilated.w_i8.len() + self.readout.w_i8.len()
    }

    pub fn total_learning_memory_bytes(&self) -> usize {
        self.conv1.total_synapse_and_state_bytes()
            + self.conv2_dilated.total_synapse_and_state_bytes()
            + self.readout.total_synapse_and_state_bytes()
            + (self.conv1.bias_i32.len()
                + self.conv1.theta_i32.len()
                + self.conv2_dilated.bias_i32.len()
                + self.conv2_dilated.theta_i32.len()
                + self.readout.bias_i32.len())
                * 4
    }

    /// 그레이스케일 이미지로부터 `1/4` 해상도 8채널 순수 정수 V1 방향성·구조 스템 특징 추출 (`0..=64` 범위)
    /// - ch0: 평균 잉크 농도, ch1: 최대 잉크 피크, ch2: 수평 에지(`|dy|`), ch3: 수직 에지(`|dx|`),
    /// - ch4: 연속 가로 실선성(표 가로선 민감), ch5: 연속 세로 실선성(표 세로선 민감),
    /// - ch6: 상단 여백 위치 신호(`0..=32`, 머리글 감지 보조), ch7: 하단 여백 위치 신호(`0..=32`, 바닥글 감지 보조)
    pub fn extract_v1_stem_grid(pixels: &[u8], width: usize, height: usize) -> (Vec<u8>, usize, usize) {
        let gh = height / DET2D_GRID_STRIDE;
        let gw = width / DET2D_GRID_STRIDE;
        if gh == 0 || gw == 0 || pixels.len() < width.saturating_mul(height) {
            return (Vec::new(), 0, 0);
        }

        // 코너 기반 적응형 배경 밝기 추정
        let c_vals = [
            pixels[0],
            pixels[width - 1],
            pixels[(height - 1) * width],
            pixels[(height - 1) * width + width - 1],
        ];
        let bg = (*c_vals.iter().max().unwrap_or(&245)).max(120) as i32;

        let mut stem = vec![0u8; gh * gw * DET2D_STEM_CHANNELS];
        let gh_denom = gh.max(1);

        for gy in 0..gh {
            let y0 = gy * DET2D_GRID_STRIDE;
            // 상·하단 12% 영역에서만 켜지는 정수 위치 단서 (`0..=32`)
            let top_cue = if gy * 100 < gh_denom * 12 {
                (((gh_denom * 12 - gy * 100) * 32) / (gh_denom * 12).max(1)) as u8
            } else {
                0
            };
            let inv_gy = gh - 1 - gy;
            let bot_cue = if inv_gy * 100 < gh_denom * 12 {
                (((gh_denom * 12 - inv_gy * 100) * 32) / (gh_denom * 12).max(1)) as u8
            } else {
                0
            };

            for gx in 0..gw {
                let x0 = gx * DET2D_GRID_STRIDE;
                let mut sum_ink = 0i32;
                let mut max_ink = 0i32;
                let mut h_grad = 0i32;
                let mut v_grad = 0i32;
                let mut full_row_hits = 0i32;
                let mut full_col_hits = 0i32;

                let mut patch = [[0i32; 4]; 4];
                for dy in 0..4 {
                    let row = &pixels[(y0 + dy) * width + x0..(y0 + dy) * width + x0 + 4];
                    let mut row_dark = 0;
                    for dx in 0..4 {
                        let ink = (bg - (row[dx] as i32)).clamp(0, 255);
                        patch[dy][dx] = ink;
                        sum_ink += ink;
                        if ink > max_ink {
                            max_ink = ink;
                        }
                        if ink >= 40 {
                            row_dark += 1;
                        }
                    }
                    if row_dark == 4 {
                        full_row_hits += 16;
                    }
                }

                for dx in 0..4 {
                    let mut col_dark = 0;
                    for dy in 0..4 {
                        if patch[dy][dx] >= 40 {
                            col_dark += 1;
                        }
                        if dy + 1 < 4 {
                            h_grad += (patch[dy + 1][dx] - patch[dy][dx]).abs();
                        }
                        if dx + 1 < 4 {
                            v_grad += (patch[dy][dx + 1] - patch[dy][dx]).abs();
                        }
                    }
                    if col_dark == 4 {
                        full_col_hits += 16;
                    }
                }

                let dst = &mut stem[(gy * gw + gx) * DET2D_STEM_CHANNELS
                    ..(gy * gw + gx + 1) * DET2D_STEM_CHANNELS];
                dst[0] = ((sum_ink >> 6).clamp(0, 64)) as u8; // 평균 잉크
                dst[1] = ((max_ink >> 2).clamp(0, 64)) as u8; // 최대 잉크
                dst[2] = ((h_grad >> 5).clamp(0, 64)) as u8; // 수평 에지
                dst[3] = ((v_grad >> 5).clamp(0, 64)) as u8; // 수직 에지
                dst[4] = full_row_hits.clamp(0, 64) as u8; // 가로 실선성
                dst[5] = full_col_hits.clamp(0, 64) as u8; // 세로 실선성
                dst[6] = top_cue;
                dst[7] = bot_cue;
            }
        }

        (stem, gh, gw)
    }

    fn forward_internal(&self, pixels: &[u8], width: usize, height: usize) -> ForwardCache {
        let (stem_u8, gh, gw) = Self::extract_v1_stem_grid(pixels, width, height);
        let cells = gh * gw;
        if cells == 0 {
            return ForwardCache {
                gh: 0,
                gw: 0,
                stem_u8,
                s1: Vec::new(),
                g1: Vec::new(),
                s1_ch_counts: vec![0; DET2D_H1_CHANNELS],
                g2: Vec::new(),
                s2_ch_counts: vec![0; DET2D_H2_CHANNELS],
                concat_feat: Vec::new(),
                logits: Vec::new(),
            };
        }

        // 1) Conv1 정적 전류 계산 (`[cells * 24]`)
        let mut cur1 = vec![0i32; cells * DET2D_H1_CHANNELS];
        for gy in 0..gh {
            for gx in 0..gw {
                let dst = &mut cur1[(gy * gw + gx) * DET2D_H1_CHANNELS
                    ..(gy * gw + gx + 1) * DET2D_H1_CHANNELS];
                dst.copy_from_slice(&self.conv1.bias_i32);

                for ky in 0..3isize {
                    let iy = gy as isize + ky - 1;
                    if iy < 0 || iy >= gh as isize {
                        continue;
                    }
                    for kx in 0..3isize {
                        let ix = gx as isize + kx - 1;
                        if ix < 0 || ix >= gw as isize {
                            continue;
                        }
                        let s_cell = &stem_u8[((iy as usize) * gw + (ix as usize)) * DET2D_STEM_CHANNELS
                            ..((iy as usize) * gw + (ix as usize) + 1) * DET2D_STEM_CHANNELS];
                        let k_idx = ((ky as usize) * 3 + (kx as usize)) * DET2D_STEM_CHANNELS;
                        for ic in 0..DET2D_STEM_CHANNELS {
                            let xv = s_cell[ic] as i32;
                            if xv == 0 {
                                continue;
                            }
                            let col = k_idx + ic;
                            for oc in 0..DET2D_H1_CHANNELS {
                                dst[oc] += xv * (self.conv1.w_i8[oc * (DET2D_STEM_CHANNELS * 9) + col] as i32);
                            }
                        }
                    }
                }
            }
        }

        // Layer 1 다중 누설 LIF 적분 + 창 게이트 기록 (`|v - th| <= th >> 1`)
        let mut mem1 = vec![0i32; cells * DET2D_H1_CHANNELS];
        let mut s1 = Vec::with_capacity(DET2D_TIME_STEPS);
        let mut g1 = Vec::with_capacity(DET2D_TIME_STEPS);
        let mut s1_ch_counts = vec![0u64; DET2D_H1_CHANNELS];

        for _ in 0..DET2D_TIME_STEPS {
            let mut spk = vec![0u8; cells * DET2D_H1_CHANNELS];
            let mut gate = vec![0u8; cells * DET2D_H1_CHANNELS];
            for idx_cell in 0..cells {
                let base = idx_cell * DET2D_H1_CHANNELS;
                for oc in 0..DET2D_H1_CHANNELS {
                    let i = base + oc;
                    let v = multi_leak_shift(mem1[i], oc).saturating_add(cur1[i]);
                    let th = self.conv1.theta_i32[oc];
                    let half_th = (th >> 1).max(16);
                    if (v - th).abs() <= half_th {
                        gate[i] = 1;
                    }
                    if v >= th {
                        spk[i] = 1;
                        s1_ch_counts[oc] += 1;
                        mem1[i] = v - th;
                    } else {
                        mem1[i] = v;
                    }
                }
            }
            s1.push(spk);
            g1.push(gate);
        }

        // 2) Layer 2: Dilated(d=2) 3x3 이진 스파이크 Conv + 다중 누설 LIF
        let mut mem2 = vec![0i32; cells * DET2D_H2_CHANNELS];
        let mut s2 = Vec::with_capacity(DET2D_TIME_STEPS);
        let mut g2 = Vec::with_capacity(DET2D_TIME_STEPS);
        let mut s2_ch_counts = vec![0u64; DET2D_H2_CHANNELS];
        let mut cur2 = vec![0i32; cells * DET2D_H2_CHANNELS];

        for t in 0..DET2D_TIME_STEPS {
            let inp1 = &s1[t];
            for cell in cur2.chunks_exact_mut(DET2D_H2_CHANNELS) {
                cell.copy_from_slice(&self.conv2_dilated.bias_i32);
            }

            for gy in 0..gh {
                for gx in 0..gw {
                    let src_cell =
                        &inp1[(gy * gw + gx) * DET2D_H1_CHANNELS..(gy * gw + gx + 1) * DET2D_H1_CHANNELS];
                    // 무발화 셀 즉시 스킵
                    if src_cell.iter().all(|&b| b == 0) {
                        continue;
                    }
                    for ky in 0..3isize {
                        let oy_i = gy as isize - (ky - 1) * 2; // dilation = 2 scatter
                        if oy_i < 0 || oy_i >= gh as isize {
                            continue;
                        }
                        for kx in 0..3isize {
                            let ox_i = gx as isize - (kx - 1) * 2;
                            if ox_i < 0 || ox_i >= gw as isize {
                                continue;
                            }
                            let dst = &mut cur2[((oy_i as usize) * gw + (ox_i as usize)) * DET2D_H2_CHANNELS
                                ..((oy_i as usize) * gw + (ox_i as usize) + 1) * DET2D_H2_CHANNELS];
                            let k_base = ((ky as usize) * 3 + (kx as usize)) * DET2D_H1_CHANNELS;
                            for ic in 0..DET2D_H1_CHANNELS {
                                if src_cell[ic] != 0 {
                                    let col = k_base + ic;
                                    for oc in 0..DET2D_H2_CHANNELS {
                                        dst[oc] += self.conv2_dilated.w_i8
                                            [oc * (DET2D_H1_CHANNELS * 9) + col]
                                            as i32;
                                    }
                                }
                            }
                        }
                    }
                }
            }

            let mut spk2 = vec![0u8; cells * DET2D_H2_CHANNELS];
            let mut gate2 = vec![0u8; cells * DET2D_H2_CHANNELS];
            for idx_cell in 0..cells {
                let base = idx_cell * DET2D_H2_CHANNELS;
                for oc in 0..DET2D_H2_CHANNELS {
                    let i = base + oc;
                    let v = multi_leak_shift(mem2[i], oc).saturating_add(cur2[i]);
                    let th = self.conv2_dilated.theta_i32[oc];
                    let half_th = (th >> 1).max(8);
                    if (v - th).abs() <= half_th {
                        gate2[i] = 1;
                    }
                    if v >= th {
                        spk2[i] = 1;
                        s2_ch_counts[oc] += 1;
                        mem2[i] = v - th;
                    } else {
                        mem2[i] = v;
                    }
                }
            }
            s2.push(spk2);
            g2.push(gate2);
        }

        // 3) Skip Concat (`[stem>>2 (0..=16), sum_t s1 * 4 (0..=16), sum_t s2 * 4 (0..=16)]`) -> Readout 4ch
        let mut concat_feat = vec![0u8; cells * DET2D_SKIP_CONCAT_DIM];
        for idx_cell in 0..cells {
            let dst = &mut concat_feat
                [idx_cell * DET2D_SKIP_CONCAT_DIM..(idx_cell + 1) * DET2D_SKIP_CONCAT_DIM];
            let st_src = &stem_u8[idx_cell * DET2D_STEM_CHANNELS..(idx_cell + 1) * DET2D_STEM_CHANNELS];
            for c in 0..DET2D_STEM_CHANNELS {
                dst[c] = st_src[c] >> 2; // 0..=16 스케일 통일
            }
            for t in 0..DET2D_TIME_STEPS {
                let s1_t = &s1[t][idx_cell * DET2D_H1_CHANNELS..(idx_cell + 1) * DET2D_H1_CHANNELS];
                for c in 0..DET2D_H1_CHANNELS {
                    dst[DET2D_STEM_CHANNELS + c] += s1_t[c] * 4;
                }
                let s2_t = &s2[t][idx_cell * DET2D_H2_CHANNELS..(idx_cell + 1) * DET2D_H2_CHANNELS];
                for c in 0..DET2D_H2_CHANNELS {
                    dst[DET2D_STEM_CHANNELS + DET2D_H1_CHANNELS + c] += s2_t[c] * 4;
                }
            }
        }

        let mut logits = vec![0i32; cells * DET2D_OUT_CHANNELS];
        for idx_cell in 0..cells {
            let feat = &concat_feat
                [idx_cell * DET2D_SKIP_CONCAT_DIM..(idx_cell + 1) * DET2D_SKIP_CONCAT_DIM];
            let out = &mut logits[idx_cell * DET2D_OUT_CHANNELS..(idx_cell + 1) * DET2D_OUT_CHANNELS];
            out.copy_from_slice(&self.readout.bias_i32);
            for od in 0..DET2D_OUT_CHANNELS {
                let w_row =
                    &self.readout.w_i8[od * DET2D_SKIP_CONCAT_DIM..(od + 1) * DET2D_SKIP_CONCAT_DIM];
                let mut acc = 0i32;
                for id in 0..DET2D_SKIP_CONCAT_DIM {
                    acc += (feat[id] as i32) * (w_row[id] as i32);
                }
                out[od] = out[od].saturating_add(acc);
            }
        }

        ForwardCache {
            gh,
            gw,
            stem_u8,
            s1,
            g1,
            s1_ch_counts,
            g2,
            s2_ch_counts,
            concat_feat,
            logits,
        }
    }

    /// 1회 순수 이산 정수 학습 스텝 (`FP32 / BF16 / I16 = 0 Byte`)
    /// - `target_masks_u8`: `[gh * gw * 4]` (`0` 또는 `1`)
    pub fn train_step(
        &mut self,
        pixels: &[u8],
        width: usize,
        height: usize,
        target_masks_u8: &[u8],
        step_shift: u32,
    ) -> Result<Det2dStepMetrics, String> {
        let cache = self.forward_internal(pixels, width, height);
        let cells = cache.gh * cache.gw;
        if cells == 0 || target_masks_u8.len() < cells * DET2D_OUT_CHANNELS {
            return Err("유효하지 않은 2D 검출기 입력 또는 타겟 마스크 크기입니다.".to_string());
        }

        let mut sig_out = vec![0i32; cells * DET2D_OUT_CHANNELS];
        let (loss, tp, fp, fn_cnt) = binary_2d_mask_margin_signal(
            &cache.logits,
            &target_masks_u8[..cells * DET2D_OUT_CHANNELS],
            DET2D_MARGIN_INT,
            DET2D_POS_CLASS_WEIGHT,
            &mut sig_out,
        );

        // 1) Readout 시냅스 신호 누적 + 은닉층(H1, H2) 정수 오차 역투영
        let mut grad_readout_w = vec![0i32; DET2D_OUT_CHANNELS * DET2D_SKIP_CONCAT_DIM];
        let mut grad_readout_b = [0i32; DET2D_OUT_CHANNELS];
        let mut d_h1 = vec![0i32; cells * DET2D_H1_CHANNELS];
        let mut d_h2 = vec![0i32; cells * DET2D_H2_CHANNELS];

        for idx_cell in 0..cells {
            let s_cell = &sig_out[idx_cell * DET2D_OUT_CHANNELS..(idx_cell + 1) * DET2D_OUT_CHANNELS];
            if s_cell.iter().all(|&v| v == 0) {
                continue;
            }
            let feat = &cache.concat_feat
                [idx_cell * DET2D_SKIP_CONCAT_DIM..(idx_cell + 1) * DET2D_SKIP_CONCAT_DIM];
            let dh1_cell =
                &mut d_h1[idx_cell * DET2D_H1_CHANNELS..(idx_cell + 1) * DET2D_H1_CHANNELS];
            let dh2_cell =
                &mut d_h2[idx_cell * DET2D_H2_CHANNELS..(idx_cell + 1) * DET2D_H2_CHANNELS];

            for od in 0..DET2D_OUT_CHANNELS {
                let so = s_cell[od];
                if so == 0 {
                    continue;
                }
                grad_readout_b[od] += so;
                let gw_row =
                    &mut grad_readout_w[od * DET2D_SKIP_CONCAT_DIM..(od + 1) * DET2D_SKIP_CONCAT_DIM];
                let w_row =
                    &self.readout.w_i8[od * DET2D_SKIP_CONCAT_DIM..(od + 1) * DET2D_SKIP_CONCAT_DIM];
                for id in 0..DET2D_SKIP_CONCAT_DIM {
                    gw_row[id] += so * (feat[id] as i32);
                }
                for c1 in 0..DET2D_H1_CHANNELS {
                    dh1_cell[c1] += so * (w_row[DET2D_STEM_CHANNELS + c1] as i32);
                }
                for c2 in 0..DET2D_H2_CHANNELS {
                    dh2_cell[c2] += so * (w_row[DET2D_STEM_CHANNELS + DET2D_H1_CHANNELS + c2] as i32);
                }
            }
        }

        // 2) Layer 2 (Dilated Conv) 역치 창 게이트 신호 및 Layer 1으로의 추가 역전파
        let mut grad_c2_w = vec![0i32; DET2D_H2_CHANNELS * DET2D_H1_CHANNELS * 9];
        let mut grad_c2_b = vec![0i32; DET2D_H2_CHANNELS];

        for t in 0..DET2D_TIME_STEPS {
            let g2_t = &cache.g2[t];
            let s1_t = &cache.s1[t];

            for gy in 0..cache.gh {
                for gx in 0..cache.gw {
                    let cell_idx = gy * cache.gw + gx;
                    let dh2_c = &d_h2[cell_idx * DET2D_H2_CHANNELS..(cell_idx + 1) * DET2D_H2_CHANNELS];
                    let g2_c = &g2_t[cell_idx * DET2D_H2_CHANNELS..(cell_idx + 1) * DET2D_H2_CHANNELS];

                    for oc in 0..DET2D_H2_CHANNELS {
                        // 역치 근접 창 게이트(`g2 == 1`)가 열린 뉴런만 학습 신호 통과!
                        if g2_c[oc] == 0 || dh2_c[oc] == 0 {
                            continue;
                        }
                        let delta = dh2_c[oc] >> 3;
                        if delta == 0 {
                            continue;
                        }
                        grad_c2_b[oc] += delta;
                        let gw_oc = &mut grad_c2_w
                            [oc * (DET2D_H1_CHANNELS * 9)..(oc + 1) * (DET2D_H1_CHANNELS * 9)];
                        for ky in 0..3isize {
                            let iy = gy as isize + (ky - 1) * 2;
                            if iy < 0 || iy >= cache.gh as isize {
                                continue;
                            }
                            for kx in 0..3isize {
                                let ix = gx as isize + (kx - 1) * 2;
                                if ix < 0 || ix >= cache.gw as isize {
                                    continue;
                                }
                                let src1 = &s1_t[((iy as usize) * cache.gw + (ix as usize))
                                    * DET2D_H1_CHANNELS
                                    ..((iy as usize) * cache.gw + (ix as usize) + 1)
                                        * DET2D_H1_CHANNELS];
                                let k_off = ((ky as usize) * 3 + (kx as usize)) * DET2D_H1_CHANNELS;
                                for ic in 0..DET2D_H1_CHANNELS {
                                    if src1[ic] != 0 {
                                        gw_oc[k_off + ic] += delta;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        // 3) Layer 1 (Stem Conv) 역치 창 게이트 신호 누적
        let mut grad_c1_w = vec![0i32; DET2D_H1_CHANNELS * DET2D_STEM_CHANNELS * 9];
        let mut grad_c1_b = vec![0i32; DET2D_H1_CHANNELS];

        for gy in 0..cache.gh {
            for gx in 0..cache.gw {
                let cell_idx = gy * cache.gw + gx;
                let dh1_c = &d_h1[cell_idx * DET2D_H1_CHANNELS..(cell_idx + 1) * DET2D_H1_CHANNELS];
                for oc in 0..DET2D_H1_CHANNELS {
                    if dh1_c[oc] == 0 {
                        continue;
                    }
                    let mut open_steps = 0i32;
                    for t in 0..DET2D_TIME_STEPS {
                        open_steps += cache.g1[t][cell_idx * DET2D_H1_CHANNELS + oc] as i32;
                    }
                    if open_steps == 0 {
                        continue;
                    }
                    let delta = ((dh1_c[oc] * open_steps) >> 5).clamp(-4096, 4096);
                    if delta == 0 {
                        continue;
                    }
                    grad_c1_b[oc] += delta;
                    let gw_oc = &mut grad_c1_w
                        [oc * (DET2D_STEM_CHANNELS * 9)..(oc + 1) * (DET2D_STEM_CHANNELS * 9)];
                    for ky in 0..3isize {
                        let iy = gy as isize + ky - 1;
                        if iy < 0 || iy >= cache.gh as isize {
                            continue;
                        }
                        for kx in 0..3isize {
                            let ix = gx as isize + kx - 1;
                            if ix < 0 || ix >= cache.gw as isize {
                                continue;
                            }
                            let st = &cache.stem_u8[((iy as usize) * cache.gw + (ix as usize))
                                * DET2D_STEM_CHANNELS
                                ..((iy as usize) * cache.gw + (ix as usize) + 1)
                                    * DET2D_STEM_CHANNELS];
                            let k_off = ((ky as usize) * 3 + (kx as usize)) * DET2D_STEM_CHANNELS;
                            for ic in 0..DET2D_STEM_CHANNELS {
                                if st[ic] != 0 {
                                    gw_oc[k_off + ic] += delta * ((st[ic] >> 2) as i32);
                                }
                            }
                        }
                    }
                }
            }
        }

        // 4) 순수 이산 히스테리시스 전이 + 발화율 항상성 조절
        let mut flipped = 0usize;
        flipped += self.readout.apply_discrete_plasticity(
            &grad_readout_w,
            &grad_readout_b,
            step_shift.saturating_sub(2).max(1),
            16,
            &mut self.rng,
        );
        flipped += self.conv2_dilated.apply_discrete_plasticity(
            &grad_c2_w,
            &grad_c2_b,
            step_shift,
            4,
            &mut self.rng,
        );
        flipped += self.conv1.apply_discrete_plasticity(
            &grad_c1_w,
            &grad_c1_b,
            step_shift.saturating_add(2),
            16,
            &mut self.rng,
        );

        let opps = (cells * DET2D_TIME_STEPS) as u64;
        self.conv1.apply_homeostatic_theta(&cache.s1_ch_counts, opps);
        self.conv2_dilated
            .apply_homeostatic_theta(&cache.s2_ch_counts, opps);
        self.total_steps += 1;

        let denom = 2 * tp + fp + fn_cnt;
        let f1_q12 = if denom == 0 {
            4096
        } else {
            (((2 * tp) << 12) / denom) as u32
        };

        Ok(Det2dStepMetrics {
            loss,
            f1_q12,
            tp,
            fp,
            fn_cnt,
            flipped_synapses: flipped,
        })
    }

    /// 학습 없이 검증 손실 및 Q12 F1 측정
    pub fn evaluate(
        &self,
        pixels: &[u8],
        width: usize,
        height: usize,
        target_masks_u8: &[u8],
    ) -> Result<Det2dStepMetrics, String> {
        let cache = self.forward_internal(pixels, width, height);
        let cells = cache.gh * cache.gw;
        if cells == 0 || target_masks_u8.len() < cells * DET2D_OUT_CHANNELS {
            return Err("유효하지 않은 2D 검출기 평가 입력 크기입니다.".to_string());
        }
        let mut dummy_sig = vec![0i32; cells * DET2D_OUT_CHANNELS];
        let (loss, tp, fp, fn_cnt) = binary_2d_mask_margin_signal(
            &cache.logits,
            &target_masks_u8[..cells * DET2D_OUT_CHANNELS],
            DET2D_MARGIN_INT,
            DET2D_POS_CLASS_WEIGHT,
            &mut dummy_sig,
        );
        let denom = 2 * tp + fp + fn_cnt;
        let f1_q12 = if denom == 0 {
            4096
        } else {
            (((2 * tp) << 12) / denom) as u32
        };
        Ok(Det2dStepMetrics {
            loss,
            f1_q12,
            tp,
            fp,
            fn_cnt,
            flipped_synapses: 0,
        })
    }

    /// 그리드 셀별 4채널 이진 예측 마스크(`0` 또는 `1`) 반환
    pub fn infer_masks(&self, pixels: &[u8], width: usize, height: usize) -> (Vec<u8>, usize, usize) {
        let cache = self.forward_internal(pixels, width, height);
        let masks: Vec<u8> = cache.logits.into_iter().map(|v| u8::from(v > 0)).collect();
        (masks, cache.gh, cache.gw)
    }

    /// 변환 단계 0초 — 메모리 상의 `w_i8` / `bias_i32` / `theta_i32`를 그대로 `.snndet2` (`SND2`) 파일로 직렬화
    pub fn save_to_file(&self, path: &str) -> Result<usize, String> {
        let mut buf = Vec::with_capacity(16384);
        buf.extend_from_slice(SND2_MAGIC);
        for v in [
            SND2_VERSION,
            DET2D_GRID_STRIDE as u32,
            DET2D_STEM_CHANNELS as u32,
            DET2D_H1_CHANNELS as u32,
            DET2D_H2_CHANNELS as u32,
            DET2D_OUT_CHANNELS as u32,
            DET2D_TIME_STEPS as u32,
        ] {
            buf.extend_from_slice(&v.to_le_bytes());
        }

        let write_mat = |dst: &mut Vec<u8>, m: &DiscreteSynapseMatrix| {
            for &w in &m.w_i8 {
                dst.push(w as u8);
            }
            for &b in &m.bias_i32 {
                dst.extend_from_slice(&b.to_le_bytes());
            }
            for &th in &m.theta_i32 {
                dst.extend_from_slice(&th.to_le_bytes());
            }
        };
        write_mat(&mut buf, &self.conv1);
        write_mat(&mut buf, &self.conv2_dilated);
        write_mat(&mut buf, &self.readout);

        let mut f = File::create(path).map_err(|e| format!("SND2 저장 실패({path}): {e}"))?;
        f.write_all(&buf)
            .map_err(|e| format!("SND2 바이트 기록 실패: {e}"))?;
        Ok(buf.len())
    }

    pub fn load_from_file(path: &str, seed: u64) -> Result<Self, String> {
        let mut f = File::open(path).map_err(|e| format!("SND2 열기 실패({path}): {e}"))?;
        let mut buf = Vec::new();
        f.read_to_end(&mut buf)
            .map_err(|e| format!("SND2 읽기 실패: {e}"))?;
        if buf.len() < 32 || &buf[0..4] != SND2_MAGIC {
            return Err("유효한 SND2 매직 헤더가 아닙니다.".to_string());
        }
        let rd_u32 = |off: usize| -> u32 {
            u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
        };
        if rd_u32(4) != SND2_VERSION {
            return Err("지원하지 않는 SND2 버전입니다.".to_string());
        }

        let mut pos = 32usize;
        let read_mat = |p: &mut usize, rows: usize, cols: usize| -> Result<DiscreteSynapseMatrix, String> {
            let w_len = rows * cols;
            if *p + w_len + rows * 8 > buf.len() {
                return Err("SND2 데이터 길이 부족".to_string());
            }
            let w_i8: Vec<i8> = buf[*p..*p + w_len].iter().map(|&b| b as i8).collect();
            *p += w_len;
            let mut bias_i32 = Vec::with_capacity(rows);
            for _ in 0..rows {
                bias_i32.push(i32::from_le_bytes([
                    buf[*p],
                    buf[*p + 1],
                    buf[*p + 2],
                    buf[*p + 3],
                ]));
                *p += 4;
            }
            let mut theta_i32 = Vec::with_capacity(rows);
            for _ in 0..rows {
                theta_i32.push(i32::from_le_bytes([
                    buf[*p],
                    buf[*p + 1],
                    buf[*p + 2],
                    buf[*p + 3],
                ]));
                *p += 4;
            }
            DiscreteSynapseMatrix::from_existing_i8(rows, cols, w_i8, bias_i32, theta_i32)
        };

        let conv1 = read_mat(&mut pos, DET2D_H1_CHANNELS, DET2D_STEM_CHANNELS * 9)?;
        let conv2_dilated = read_mat(&mut pos, DET2D_H2_CHANNELS, DET2D_H1_CHANNELS * 9)?;
        let readout = read_mat(&mut pos, DET2D_OUT_CHANNELS, DET2D_SKIP_CONCAT_DIM)?;

        Ok(Self {
            conv1,
            conv2_dilated,
            readout,
            rng: SplitMix64Rng::new(seed),
            total_steps: 0,
        })
    }
}
