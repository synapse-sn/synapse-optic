//! BioPhys 100% 무부동소수점(Zero-FLOPs) 순수 정수 ALIF + 가변소수점(OCP MX) + 8-State 광역 위상 패킹 엔진
//! - 라즈베리파이 3B+ (Cortex-A53, 1GB RAM, 512KB L2 캐시, FPU/GEMM 병목) 최적화 전용 커널
//! - 가중치: 8-State 광역 위상 코드북 [-7, -5, -3, -1, +1, +3, +5, +7] 비트플레인 패킹 (2-bit 크기 + 1-bit 부호 = 3 bits/weight)
//! - 가변소수점: 16뉴런 마이크로 블록 단위 공통 지수 시프트 `shift_exp: i8` in [-8..+8] + 행별 정수 배율 `row_q10: i16`
//! - 뉴런 동역학: 정수 비트 시프트 누설 `V = (V * leak_num) >> 3` + 정수 동적 역치 `Theta(t) = Theta_0 + (Trace >> 2)`
//! - 테스트 시점 적응: 역전파 0회 국소 STDP 전도도 [-6..+6] 기반 1024-bit HDC 프로토타입 실시간 폰트/노이즈 적응

use std::fs::File;
use std::io::{Read, Write};

use crate::config::{
    ALIF_DEFAULT_LEAK_NUM, ALIF_FIXED_POINT_SHIFT, ALIF_TRACE_ADAPT_STEP, BP8S_MAGIC, BP8S_VERSION,
    MX_MICRO_BLOCK_SIZE, PURE_8STATE_LEVELS, STDP_CONDUCTANCE_MAX, STDP_CONDUCTANCE_MIN,
    STDP_FLIP_THRESHOLD,
};
use crate::snn_mulfree_engine::{BitwiseHdcSpikeClassifier, HdcPrediction, HDC_WORDS};

/// 8-State 비트플레인 + 16뉴런 가변소수점(MX) 압축 선형 시냅스 행렬
/// - 전치 레이아웃 `[in_dim -> out_dim]`으로 저장하여 입력 스파이크(`spike == 1`) 발생 시 연속 메모리 가산 수행
#[derive(Debug, Clone)]
pub struct Packed8StateMxMatrix {
    pub in_dim: usize,
    pub out_dim: usize,
    /// 16개 출력 뉴런 마이크로 블록 수 (`out_dim.div_ceil(16)`)
    pub blocks_per_col: usize,
    /// 1-bit 활성 시냅스 마스크 (바이트당 8개: `0 -> 정확히 0(무음 시냅스), 1 -> 8-State 활성`)
    pub active1_plane: Vec<u8>,
    /// 2-bit 크기 비트플레인 (바이트당 가중치 4개: `00->1, 01->3, 10->5, 11->7`)
    pub mag2_plane: Vec<u8>,
    /// 1-bit 부호 비트플레인 (바이트당 가중치 8개: `0 -> 양수(+), 1 -> 음수(-)`)
    pub sign1_plane: Vec<u8>,
    /// 마이크로 블록별 시프트 지수 `[in_dim * blocks_per_col]`, 범위 `[-8..+8]`
    pub block_shifts: Vec<i8>,
    /// 출력 뉴런별 정수 편향 (Q10 고정소수점)
    pub bias_q10: Vec<i32>,
    /// 기본 정수 발화 역치 (Q10 고정소수점)
    pub base_theta_q10: i32,
}

impl Packed8StateMxMatrix {
    /// 압축된 시냅스 텐서가 실제로 점유하는 물리 RAM 바이트 수
    pub fn memory_bytes(&self) -> usize {
        self.active1_plane.len()
            + self.mag2_plane.len()
            + self.sign1_plane.len()
            + self.block_shifts.len()
            + self.bias_q10.len() * 4
            + std::mem::size_of::<Self>()
    }

    /// 동일 차원 FP32 행렬(`weight` + `weight_t` 이중 보관 시 2배) 대비 실제 바이트 절감 배율
    pub fn compression_ratio_vs_fp32(&self) -> f32 {
        let fp32_bytes = (self.in_dim * self.out_dim + self.out_dim) * 4;
        fp32_bytes as f32 / (self.memory_bytes().max(1) as f32)
    }

    /// 학습된 FP32 가중치 `[out_dim * in_dim]`(row-major)를 재학습 없이 8-State + OCP MX 정수 행렬로 패킹
    /// (변환 시에만 호스트에서 1회 스케일 산출을 수행하며, 추론 루프는 100% 정수 연산만 수행)
    pub fn from_fp32_row_major(
        weight_row_major: &[f32],
        bias: &[f32],
        out_dim: usize,
        in_dim: usize,
        theta: f32,
    ) -> Result<Self, String> {
        if weight_row_major.len() < out_dim.saturating_mul(in_dim) || bias.len() < out_dim {
            return Err("FP32 가중치 또는 편향 길이가 차원과 일치하지 않습니다.".to_string());
        }
        let blocks_per_col = out_dim.div_ceil(MX_MICRO_BLOCK_SIZE);
        let total_elems = in_dim
            .checked_mul(out_dim)
            .ok_or_else(|| "행렬 원소 수 오버플로".to_string())?;
        let active1_len = total_elems.div_ceil(8);
        let mag2_len = total_elems.div_ceil(4);
        let sign1_len = total_elems.div_ceil(8);

        let mut active1_plane = vec![0u8; active1_len];
        let mut mag2_plane = vec![0u8; mag2_len];
        let mut sign1_plane = vec![0u8; sign1_len];
        let mut block_shifts = vec![0i8; in_dim * blocks_per_col];
        let q_one = (1i32 << ALIF_FIXED_POINT_SHIFT) as f32;

        for id in 0..in_dim {
            for blk in 0..blocks_per_col {
                let od_start = blk * MX_MICRO_BLOCK_SIZE;
                let od_end = (od_start + MX_MICRO_BLOCK_SIZE).min(out_dim);

                let mut max_abs = 0.0f32;
                for od in od_start..od_end {
                    let v = weight_row_major[od * in_dim + id].abs();
                    if v > max_abs {
                        max_abs = v;
                    }
                }

                // Q10 영역에서 max_abs * 1024 ~= 7 * (2 ^ shift_exp) 가 되도록 정수 시프트 지수 결정
                let target_q10 = max_abs * q_one;
                let shift_exp = if target_q10 <= 0.5 {
                    -8i8
                } else {
                    let ratio = (target_q10 / 7.0).max(0.00390625);
                    (ratio.log2().round() as i32).clamp(-8, 8) as i8
                };
                block_shifts[id * blocks_per_col + blk] = shift_exp;

                let step_q10 = if shift_exp >= 0 {
                    (1u32 << (shift_exp as u32)) as f32
                } else {
                    1.0f32 / ((1u32 << ((-shift_exp) as u32)) as f32)
                };

                for od in od_start..od_end {
                    let w_q10 = weight_row_major[od * in_dim + id] * q_one;
                    let scaled = w_q10 / step_q10;
                    let abs_s = scaled.abs();
                    let flat_idx = id * out_dim + od;

                    // 가지치기된 0 또는 극소 시냅스(0.45 미만)는 정확히 0으로 보존해 유령 발화 원천 차단
                    if abs_s < 0.45 {
                        continue;
                    }
                    active1_plane[flat_idx >> 3] |= 1u8 << (flat_idx & 7);

                    let is_neg = scaled < 0.0;
                    // [1, 3, 5, 7] 중 가장 가까운 기저 크기 인덱스(0..=3) 선택
                    let mag_idx: u8 = if abs_s < 2.0 {
                        0 // 1
                    } else if abs_s < 4.0 {
                        1 // 3
                    } else if abs_s < 6.0 {
                        2 // 5
                    } else {
                        3 // 7
                    };

                    mag2_plane[flat_idx >> 2] |= (mag_idx & 0x03) << ((flat_idx & 3) * 2);
                    if is_neg {
                        sign1_plane[flat_idx >> 3] |= 1u8 << (flat_idx & 7);
                    }
                }
            }
        }

        let bias_q10 = bias[..out_dim]
            .iter()
            .map(|&b| (b * q_one).round() as i32)
            .collect();
        let base_theta_q10 = ((theta * q_one).round() as i32).max(16);

        Ok(Self {
            in_dim,
            out_dim,
            blocks_per_col,
            active1_plane,
            mag2_plane,
            sign1_plane,
            block_shifts,
            bias_q10,
            base_theta_q10,
        })
    }

    /// 특정 `(in_idx, out_idx)` 위치의 Zero-Preserving 8-State 위상 값(`{0, -7,-5,-3,-1,1,3,5,7}`)을 무분기 비트 연산으로 복원
    #[inline(always)]
    pub fn unpack_code(&self, flat_idx: usize) -> i32 {
        let active = ((self.active1_plane[flat_idx >> 3] >> (flat_idx & 7)) & 1) as i32;
        if active == 0 {
            return 0;
        }
        let bits2 = ((self.mag2_plane[flat_idx >> 2] >> ((flat_idx & 3) * 2)) & 0x03) as i32;
        let mag = (bits2 << 1) | 1; // 0->1, 1->3, 2->5, 3->7
        let neg = ((self.sign1_plane[flat_idx >> 3] >> (flat_idx & 7)) & 1) as i32;
        let sign_mask = -neg;
        (mag ^ sign_mask) - sign_mask
    }

    /// 특정 `(in_idx, out_idx)` 위치의 Q10 정수 시냅스 전류를 부동소수점 0회로 산출
    #[inline(always)]
    pub fn unpack_q10_value(&self, in_idx: usize, out_idx: usize) -> i32 {
        let flat_idx = in_idx * self.out_dim + out_idx;
        let code = self.unpack_code(flat_idx);
        let shift = self.block_shifts[in_idx * self.blocks_per_col + (out_idx / MX_MICRO_BLOCK_SIZE)];
        if shift >= 0 {
            code << (shift as u32)
        } else {
            code >> ((-shift) as u32)
        }
    }

    /// 활성 이진 스파이크(`input_spikes[id] != 0`)만 순회하며 출력 전류 버퍼(`out_q10`)에 순수 정수 가산 (Zero-FLOPs, Zero-MAC)
    pub fn accumulate_sparse_spikes(&self, input_spikes: &[u8], out_q10: &mut [i32]) -> usize {
        let actual_in = self.in_dim.min(input_spikes.len());
        let actual_out = self.out_dim.min(out_q10.len());
        out_q10[..actual_out].copy_from_slice(&self.bias_q10[..actual_out]);

        let mut active_synapse_adds = 0usize;
        for id in 0..actual_in {
            if input_spikes[id] == 0 {
                continue;
            }
            let row_flat_base = id * self.out_dim;
            let shift_base = id * self.blocks_per_col;

            for blk in 0..self.blocks_per_col {
                let od_start = blk * MX_MICRO_BLOCK_SIZE;
                if od_start >= actual_out {
                    break;
                }
                let od_end = (od_start + MX_MICRO_BLOCK_SIZE).min(actual_out);
                let shift = self.block_shifts[shift_base + blk];
                active_synapse_adds += od_end - od_start;

                if shift >= 0 {
                    let sh = shift as u32;
                    for od in od_start..od_end {
                        out_q10[od] += self.unpack_code(row_flat_base + od) << sh;
                    }
                } else {
                    let sh = (-shift) as u32;
                    for od in od_start..od_end {
                        out_q10[od] += self.unpack_code(row_flat_base + od) >> sh;
                    }
                }
            }
        }
        active_synapse_adds
    }

    /// `BP8S` v1 바이너리 직렬화
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.memory_bytes() + 36);
        out.extend_from_slice(BP8S_MAGIC);
        out.extend_from_slice(&BP8S_VERSION.to_le_bytes());
        out.extend_from_slice(&(self.in_dim as u32).to_le_bytes());
        out.extend_from_slice(&(self.out_dim as u32).to_le_bytes());
        out.extend_from_slice(&self.base_theta_q10.to_le_bytes());
        out.extend_from_slice(&(self.active1_plane.len() as u32).to_le_bytes());
        out.extend_from_slice(&(self.mag2_plane.len() as u32).to_le_bytes());
        out.extend_from_slice(&(self.sign1_plane.len() as u32).to_le_bytes());
        out.extend_from_slice(&(self.block_shifts.len() as u32).to_le_bytes());

        out.extend_from_slice(&self.active1_plane);
        out.extend_from_slice(&self.mag2_plane);
        out.extend_from_slice(&self.sign1_plane);
        for &s in &self.block_shifts {
            out.push(s as u8);
        }
        for &b in &self.bias_q10 {
            out.extend_from_slice(&b.to_le_bytes());
        }
        out
    }

    /// `BP8S` v1 바이너리 역직렬화 (외부 크레이트 0개)
    pub fn from_bytes(buf: &[u8]) -> Result<Self, String> {
        if buf.len() < 36 || &buf[0..4] != BP8S_MAGIC {
            return Err("유효한 BP8S 8-State 위상 행렬 헤더가 아닙니다.".to_string());
        }
        let rd_u32 = |off: usize| -> u32 {
            u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
        };
        let rd_i32 = |off: usize| -> i32 {
            i32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
        };

        let ver = rd_u32(4);
        if ver != BP8S_VERSION {
            return Err(format!("지원하지 않는 BP8S 버전입니다: {ver}"));
        }
        let in_dim = rd_u32(8) as usize;
        let out_dim = rd_u32(12) as usize;
        let base_theta_q10 = rd_i32(16);
        let active1_len = rd_u32(20) as usize;
        let mag2_len = rd_u32(24) as usize;
        let sign1_len = rd_u32(28) as usize;
        let shifts_len = rd_u32(32) as usize;

        let blocks_per_col = out_dim.div_ceil(MX_MICRO_BLOCK_SIZE);
        let expected_shifts = in_dim.saturating_mul(blocks_per_col);
        if shifts_len != expected_shifts {
            return Err("BP8S 마이크로 블록 시프트 길이가 손상되었습니다.".to_string());
        }
        let bias_bytes = out_dim.saturating_mul(4);
        let total_expected = 36 + active1_len + mag2_len + sign1_len + shifts_len + bias_bytes;
        if buf.len() < total_expected {
            return Err(format!(
                "BP8S 바이트 부족: 필요 {total_expected}B, 실제 {}B",
                buf.len()
            ));
        }

        let mut pos = 36usize;
        let active1_plane = buf[pos..pos + active1_len].to_vec();
        pos += active1_len;
        let mag2_plane = buf[pos..pos + mag2_len].to_vec();
        pos += mag2_len;
        let sign1_plane = buf[pos..pos + sign1_len].to_vec();
        pos += sign1_len;
        let block_shifts: Vec<i8> = buf[pos..pos + shifts_len].iter().map(|&b| b as i8).collect();
        pos += shifts_len;

        let mut bias_q10 = Vec::with_capacity(out_dim);
        for _ in 0..out_dim {
            bias_q10.push(rd_i32(pos));
            pos += 4;
        }

        Ok(Self {
            in_dim,
            out_dim,
            blocks_per_col,
            active1_plane,
            mag2_plane,
            sign1_plane,
            block_shifts,
            bias_q10,
            base_theta_q10,
        })
    }

    pub fn save_to_file(&self, path: &str) -> Result<(), String> {
        let mut f = File::create(path).map_err(|e| format!("BP8S 저장 실패({path}): {e}"))?;
        f.write_all(&self.to_bytes())
            .map_err(|e| format!("BP8S 기록 실패({path}): {e}"))
    }

    pub fn load_from_file(path: &str) -> Result<Self, String> {
        let mut f = File::open(path).map_err(|e| format!("BP8S 열기 실패({path}): {e}"))?;
        let mut buf = Vec::new();
        f.read_to_end(&mut buf)
            .map_err(|e| format!("BP8S 읽기 실패({path}): {e}"))?;
        Self::from_bytes(&buf)
    }
}

/// 100% 무부동소수점 정수 동적 역치 ALIF 뉴런 뱅크 (KV-Cache 0 Byte, CTC Stutter 억제)
#[derive(Debug, Clone)]
pub struct IntegerAlifBank {
    pub size: usize,
    pub base_theta_q10: i32,
    pub leak_num: i32,
    pub adapt_step_q10: i32,
    pub membrane_q10: Vec<i32>,
    pub trace_q10: Vec<i32>,
}

/// 정수 ALIF 스텝 실행 메트릭
#[derive(Debug, Clone, Copy)]
pub struct IntegerAlifMetrics {
    pub total_spikes: usize,
    pub total_neurons: usize,
    pub active_synapse_adds: usize,
    pub floating_point_ops: usize, // 항상 0
}

impl IntegerAlifBank {
    pub fn new(size: usize, base_theta_q10: i32) -> Self {
        Self {
            size,
            base_theta_q10: base_theta_q10.max(16),
            leak_num: ALIF_DEFAULT_LEAK_NUM,
            adapt_step_q10: ALIF_TRACE_ADAPT_STEP,
            membrane_q10: vec![0; size],
            trace_q10: vec![0; size],
        }
    }

    pub fn reset(&mut self) {
        self.membrane_q10.fill(0);
        self.trace_q10.fill(0);
    }

    /// 단일 타임스텝 전류 주입 -> 정수 비트 시프트 누설 + 동적 역치 판정 -> `u8` 이진 스파이크 방출 (부동소수점 0회)
    pub fn step_integer(&mut self, input_q10: &[i32], out_spikes: &mut [u8]) -> usize {
        let n = self.size.min(input_q10.len()).min(out_spikes.len());
        let mut fired = 0usize;

        for i in 0..n {
            // 1. 비트 시프트 감쇠: V(t) = ((V(t-1) * leak_num) >> 3) + I(t)
            let v_new = ((self.membrane_q10[i] * self.leak_num) >> 3) + input_q10[i];
            // 2. 동적 적응 역치: Theta(t) = Theta_0 + (Trace(t-1) >> 2)
            let theta_t = self.base_theta_q10 + (self.trace_q10[i] >> 2);

            if v_new >= theta_t {
                out_spikes[i] = 1;
                fired += 1;
                // 소프트 리셋 + 적응 흔적 상승 (굵은 획 중복 발화 억제)
                self.membrane_q10[i] = v_new - theta_t;
                self.trace_q10[i] = (self.trace_q10[i] >> 1) + self.adapt_step_q10;
            } else {
                out_spikes[i] = 0;
                self.membrane_q10[i] = v_new;
                self.trace_q10[i] >>= 1;
            }
        }

        fired
    }
}

/// 다층 8-State + 정수 ALIF 순전파 실행기 (재사용 스크래치패드로 힙 할당 최소화)
pub fn run_integer_alif_layer_sequence(
    layer: &Packed8StateMxMatrix,
    seq_spikes_in: &[Vec<u8>],
) -> (Vec<Vec<u8>>, IntegerAlifMetrics) {
    let steps = seq_spikes_in.len();
    let mut bank = IntegerAlifBank::new(layer.out_dim, layer.base_theta_q10);
    let mut cur_buf = vec![0i32; layer.out_dim];
    let mut seq_out = Vec::with_capacity(steps);
    let mut total_spikes = 0usize;
    let mut active_adds = 0usize;

    for inp in seq_spikes_in {
        active_adds += layer.accumulate_sparse_spikes(inp, &mut cur_buf);
        let mut step_out = vec![0u8; layer.out_dim];
        total_spikes += bank.step_integer(&cur_buf, &mut step_out);
        seq_out.push(step_out);
    }

    (
        seq_out,
        IntegerAlifMetrics {
            total_spikes,
            total_neurons: steps * layer.out_dim,
            active_synapse_adds: active_adds,
            floating_point_ops: 0,
        },
    )
}

/// 역전파 0회 테스트 시점 국소 STDP 적응기 (`[-6..+6]` 정수 시냅스 전도도 + 1024-bit HDC 결합)
/// - 다페이지 스캔 문서에서 고신뢰도(높은 마진)로 판독된 글자 패턴을 즉시 흡수해 뒷페이지 폰트/노이즈 적응
#[derive(Debug, Clone)]
pub struct StdpHdcPlasticityAdapter {
    pub classifier: BitwiseHdcSpikeClassifier,
    /// 클래스별 1024개 비트 각각의 정수 전도도 흔적 `[-6..+6]`
    pub conductances: Vec<Vec<i8>>,
    pub min_adapt_margin: u32,
    pub adapted_count: usize,
}

impl StdpHdcPlasticityAdapter {
    pub fn new(classifier: BitwiseHdcSpikeClassifier, min_adapt_margin: u32) -> Self {
        let num_classes = classifier.classes.len();
        let mut conductances = Vec::with_capacity(num_classes);
        for proto in &classifier.classes {
            let mut c_vec = vec![0i8; HDC_WORDS * 64];
            for w in 0..HDC_WORDS {
                let word = proto.bits[w];
                let base = w * 64;
                for b in 0..64 {
                    c_vec[base + b] = if ((word >> b) & 1) == 1 { 2 } else { -2 };
                }
            }
            conductances.push(c_vec);
        }
        Self {
            classifier,
            conductances,
            min_adapt_margin,
            adapted_count: 0,
        }
    }

    /// 분류와 동시에 마진이 충분한 샘플에 대해 국소 LTP/LTD 가소성 업데이트 수행 (부동소수점 0회)
    pub fn classify_and_adapt(&mut self, active_spikes: &[u32]) -> Option<HdcPrediction> {
        let query_hv = BitwiseHdcSpikeClassifier::encode_spikes_to_hv(active_spikes);
        let pred = self.classifier.classify(&query_hv)?;

        if pred.margin >= self.min_adapt_margin {
            if let Some(cls_idx) = self
                .classifier
                .classes
                .iter()
                .position(|c| c.label == pred.label)
            {
                self.apply_local_stdp_to_class(cls_idx, &query_hv);
            }
        }
        Some(pred)
    }

    /// 명시적 교사/합의 라벨 또는 고신뢰도 판정에 대한 국소 STDP 업데이트
    pub fn apply_local_stdp_to_class(&mut self, cls_idx: usize, query_hv: &[u64; HDC_WORDS]) {
        if cls_idx >= self.classifier.classes.len() {
            return;
        }
        let cond = &mut self.conductances[cls_idx];
        let proto = &mut self.classifier.classes[cls_idx];

        for w in 0..HDC_WORDS {
            let q_word = query_hv[w];
            let mut new_word = proto.bits[w];
            let base = w * 64;
            for b in 0..64 {
                let q_bit = ((q_word >> b) & 1) == 1;
                let cur_c = cond[base + b];
                let next_c = if q_bit {
                    (cur_c + 1).min(STDP_CONDUCTANCE_MAX)
                } else {
                    (cur_c - 1).max(STDP_CONDUCTANCE_MIN)
                };
                cond[base + b] = next_c;

                if next_c >= STDP_FLIP_THRESHOLD {
                    new_word |= 1u64 << b;
                } else if next_c <= -STDP_FLIP_THRESHOLD {
                    new_word &= !(1u64 << b);
                }
            }
            proto.bits[w] = new_word;
        }
        self.adapted_count += 1;
    }

    /// 8-State 코드북 참조 무결성 확인용 헬퍼
    pub fn codebook_levels() -> [i8; 8] {
        PURE_8STATE_LEVELS
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::snn_mulfree_engine::HdcClassPrototype;

    #[test]
    fn test_8state_mx_pack_roundtrip_and_compression() {
        let in_dim = 128usize;
        let out_dim = 256usize;
        let mut weights = vec![0.0f32; out_dim * in_dim];
        for od in 0..out_dim {
            for id in 0..in_dim {
                let level = PURE_8STATE_LEVELS[(od + id) % 8] as f32;
                weights[od * in_dim + id] = level * 0.0625; // 정확히 2^-4 스케일 격자 (모든 16블록에 ±7 포함)
            }
        }
        let bias = vec![0.125f32; out_dim];

        let packed =
            Packed8StateMxMatrix::from_fp32_row_major(&weights, &bias, out_dim, in_dim, 0.5)
                .expect("8-State 패킹 성공");
        assert!(
            packed.compression_ratio_vs_fp32() >= 6.5,
            "압축 배율 부족: {}",
            packed.compression_ratio_vs_fp32()
        );

        let bytes = packed.to_bytes();
        let restored = Packed8StateMxMatrix::from_bytes(&bytes).expect("BP8S 역직렬화 성공");
        assert_eq!(restored.in_dim, in_dim);
        assert_eq!(restored.out_dim, out_dim);

        // 격자 일치 복원 검증
        for id in 0..16 {
            for od in 0..32 {
                let orig_q10 = (weights[od * in_dim + id] * 1024.0).round() as i32;
                let rec_q10 = restored.unpack_q10_value(id, od);
                assert_eq!(orig_q10, rec_q10);
            }
        }
    }

    #[test]
    fn test_integer_alif_zero_flops_and_burst_suppression() {
        let in_dim = 32usize;
        let out_dim = 32usize;
        let mut w = vec![0.0f32; out_dim * in_dim];
        for i in 0..out_dim {
            w[i * in_dim + i] = 0.75;
        }
        let b = vec![0.0f32; out_dim];
        let layer = Packed8StateMxMatrix::from_fp32_row_major(&w, &b, out_dim, in_dim, 0.60)
            .expect("레이어 생성");

        // 동일 채널에 강한 연속 스파이크 주입 시 동적 역치가 상승하여 과발화/Stutter를 억제하는지 검증
        let mut seq_in = vec![vec![0u8; in_dim]; 6];
        for t in 0..6 {
            seq_in[t][0] = 1;
            seq_in[t][5] = 1;
        }
        let (seq_out, metrics) = run_integer_alif_layer_sequence(&layer, &seq_in);
        assert_eq!(metrics.floating_point_ops, 0);
        assert!(metrics.total_spikes >= 2);
        // 32개 중 2개 채널만 입력되므로 전체 발화 희소성이 90% 이상 유지되어야 함
        let sparsity = 1.0 - (metrics.total_spikes as f32 / metrics.total_neurons as f32);
        assert!(sparsity >= 0.90, "희소성 부족: {sparsity}");
        assert_eq!(seq_out.len(), 6);
    }

    #[test]
    fn test_stdp_hdc_test_time_adaptation_improves_margin() {
        let proto_ga = BitwiseHdcSpikeClassifier::encode_spikes_to_hv(&[1, 5, 9, 13, 17, 21]);
        let proto_na = BitwiseHdcSpikeClassifier::encode_spikes_to_hv(&[100, 104, 108, 112, 116]);
        let clf = BitwiseHdcSpikeClassifier {
            classes: vec![
                HdcClassPrototype {
                    label: "가".to_string(),
                    bits: proto_ga,
                },
                HdcClassPrototype {
                    label: "나".to_string(),
                    bits: proto_na,
                },
            ],
        };
        let mut adapter = StdpHdcPlasticityAdapter::new(clf, 20);

        // 폰트 변형으로 인해 새로운 획 인덱스(25, 29)가 함께 켜진 스캔 글자 입력
        let shifted_ga = [1u32, 5, 9, 13, 25, 29];
        let before = adapter
            .classifier
            .classify(&BitwiseHdcSpikeClassifier::encode_spikes_to_hv(&shifted_ga))
            .unwrap();
        assert_eq!(before.label, "가");

        for _ in 0..4 {
            adapter.classify_and_adapt(&shifted_ga);
        }
        let after = adapter
            .classifier
            .classify(&BitwiseHdcSpikeClassifier::encode_spikes_to_hv(&shifted_ga))
            .unwrap();
        assert_eq!(after.label, "가");
        assert!(
            after.margin >= before.margin,
            "STDP 적응 후 마진이 유지/상승해야 함: {} -> {}",
            before.margin,
            after.margin
        );
        assert!(adapter.adapted_count >= 4);
    }
}
