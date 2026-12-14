//! FP32 / BF16 / I16 마스터 가중치 0 바이트 순수 이산 시냅스 배열 및 메타가소성 전이기
//! - 시냅스 가중치: `w_i8: Vec<i8>` (1 Byte / 시냅스)
//! - 히스테리시스 전하 적분기: `PackedNibbleCounters` (`Vec<u8>` 바이트당 2개 4-bit 부호 니블 `[-7..+7]`, 0.5 Byte / 시냅스)
//! - 확률 전이: `SplitMix64Rng` 순수 64비트 정수 난수 비교로 무편향 기댓값 `E[Delta] = grad / 2^shift` 보장
//! - 항상성 역치 조절: `BatchNorm` 없이 정수 역치 `theta_i32` 자동 제어

use crate::config::{
    HOMEOSTATIC_MAX_RATE_Q12, HOMEOSTATIC_MAX_THETA, HOMEOSTATIC_MIN_RATE_Q12,
    HOMEOSTATIC_MIN_THETA, HYSTERESIS_FLIP_NEG, HYSTERESIS_FLIP_POS,
};

/// 부동소수점 0회 결정론적 64비트 SplitMix64 난수 생성기
#[derive(Debug, Clone)]
pub struct SplitMix64Rng {
    state: u64,
}

impl SplitMix64Rng {
    #[inline]
    pub fn new(seed: u64) -> Self {
        Self {
            state: seed ^ 0x9E37_79B9_7F4A_7C15,
        }
    }

    #[inline(always)]
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// `{-1, +1}` 결정론적 부호 초기화용
    #[inline]
    pub fn next_small_i8(&mut self, max_mag: i8) -> i8 {
        let span = (max_mag as u64) * 2 + 1;
        let r = (self.next_u64() % span) as i16 - (max_mag as i16);
        r as i8
    }
}

/// 바이트당 2개의 부호 있는 4비트 전도도 카운터(`[-7..+7]`)를 패킹하는 저장소 (`0.5 Byte / 시냅스`)
#[derive(Debug, Clone)]
pub struct PackedNibbleCounters {
    len: usize,
    bytes: Vec<u8>,
}

impl PackedNibbleCounters {
    pub fn new_zeroed(len: usize) -> Self {
        Self {
            len,
            bytes: vec![0u8; len.div_ceil(2)],
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub fn memory_bytes(&self) -> usize {
        self.bytes.len()
    }

    /// 4비트 2의 보수 부호 확장(`[-8..+7]`, 실제 사용 범위 `[-7..+7]`)
    #[inline(always)]
    pub fn get(&self, idx: usize) -> i8 {
        let byte = self.bytes[idx >> 1];
        let nib = if (idx & 1) == 0 {
            byte & 0x0F
        } else {
            (byte >> 4) & 0x0F
        };
        // 상위 비트(0x08)가 켜져 있으면 음수로 부호 확장
        ((nib as i8) << 4) >> 4
    }

    #[inline(always)]
    pub fn set(&mut self, idx: usize, val: i8) {
        let clamped = val.clamp(HYSTERESIS_FLIP_NEG, HYSTERESIS_FLIP_POS);
        let nib = (clamped as u8) & 0x0F;
        let b_idx = idx >> 1;
        if (idx & 1) == 0 {
            self.bytes[b_idx] = (self.bytes[b_idx] & 0xF0) | nib;
        } else {
            self.bytes[b_idx] = (self.bytes[b_idx] & 0x0F) | (nib << 4);
        }
    }

    pub fn clear(&mut self) {
        self.bytes.fill(0);
    }
}

/// 마스터 가중치 0 바이트 순수 이산 시냅스 행렬 (`[rows * cols]`)
#[derive(Debug, Clone)]
pub struct DiscreteSynapseMatrix {
    pub rows: usize,
    pub cols: usize,
    /// 실제 추론과 학습이 공유하는 유일한 가중치 텐서 (`1 Byte / 시냅스`)
    pub w_i8: Vec<i8>,
    /// 4비트 히스테리시스 관성 카운터 (`0.5 Byte / 시냅스`)
    pub c_i4: PackedNibbleCounters,
    /// 출력 채널별 정수 편향
    pub bias_i32: Vec<i32>,
    /// 출력 채널별 편향 히스테리시스 카운터
    pub bias_c_i8: Vec<i8>,
    /// 출력 채널별 정수 발화 역치 (대수적 스케일 흡수 + 자가 항상성 대상)
    pub theta_i32: Vec<i32>,
}

impl DiscreteSynapseMatrix {
    /// 의사직교 소규모 정수 가중치 초기화 (`f32` 연산 0회)
    pub fn new_initialized(
        rows: usize,
        cols: usize,
        init_max_mag: i8,
        init_theta: i32,
        rng: &mut SplitMix64Rng,
    ) -> Self {
        let total = rows * cols;
        let mut w_i8 = Vec::with_capacity(total);
        for _ in 0..total {
            w_i8.push(rng.next_small_i8(init_max_mag.max(1)));
        }
        Self {
            rows,
            cols,
            w_i8,
            c_i4: PackedNibbleCounters::new_zeroed(total),
            bias_i32: vec![0i32; rows],
            bias_c_i8: vec![0i8; rows],
            theta_i32: vec![init_theta.max(HOMEOSTATIC_MIN_THETA); rows],
        }
    }

    /// 기존 `SNI8` 가중치 슬라이스로부터 마스터 가중치 없이 즉시 학습 가능 상태로 래핑
    pub fn from_existing_i8(
        rows: usize,
        cols: usize,
        w_i8: Vec<i8>,
        bias_i32: Vec<i32>,
        theta_i32: Vec<i32>,
    ) -> Result<Self, String> {
        let total = rows
            .checked_mul(cols)
            .ok_or_else(|| "시냅스 행렬 차원 오버플로".to_string())?;
        if w_i8.len() != total || bias_i32.len() != rows || theta_i32.len() != rows {
            return Err("기존 i8 가중치/편향/역치 길이가 차원과 일치하지 않습니다.".to_string());
        }
        Ok(Self {
            rows,
            cols,
            w_i8,
            c_i4: PackedNibbleCounters::new_zeroed(total),
            bias_i32,
            bias_c_i8: vec![0i8; rows],
            theta_i32,
        })
    }

    /// 시냅스 가중치 + 옵티마이저 카운터가 점유하는 총 바이트 (`1.5 Bytes / 시냅스` 확인용)
    pub fn total_synapse_and_state_bytes(&self) -> usize {
        self.w_i8.len() + self.c_i4.memory_bytes()
    }

    /// `FP32`, `BF16`, `I16` 마스터 가중치 바이트 수 — 구조적으로 항상 `0`
    #[inline]
    pub const fn master_float_or_i16_bytes(&self) -> usize {
        0
    }

    /// 양수 신호(`signal > 0`)는 해당 시냅스를 강화(`+`), 음수 신호(`signal < 0`)는 억제(`-`)하도록
    /// 무편향 확률 펄스 + 4-bit 히스테리시스 전이를 수행합니다. 실제 `w_i8`이 변이한 횟수를 반환합니다.
    pub fn apply_discrete_plasticity(
        &mut self,
        signal_w: &[i32],
        signal_b: &[i32],
        step_shift: u32,
        bias_step_mul: i32,
        rng: &mut SplitMix64Rng,
    ) -> usize {
        let shift = step_shift.clamp(1, 28);
        let mask = (1u64 << shift) - 1;
        let mut flipped_count = 0usize;

        let n = self.w_i8.len().min(signal_w.len());
        for idx in 0..n {
            let sig = signal_w[idx];
            if sig == 0 {
                continue;
            }
            let sign: i32 = if sig > 0 { 1 } else { -1 };
            let mag = (sig as i64).unsigned_abs();
            let quot = (mag >> shift) as i32;
            let rem = mag & mask;
            let prob_pulse = if rem > 0 && (rng.next_u64() & mask) < rem {
                1
            } else {
                0
            };
            let total_pulses = quot.saturating_add(prob_pulse);
            if total_pulses == 0 {
                continue;
            }

            let cur_c = self.c_i4.get(idx) as i32;
            let next_c = cur_c + sign * total_pulses;

            if next_c >= HYSTERESIS_FLIP_POS as i32 {
                let steps = (next_c / (HYSTERESIS_FLIP_POS as i32)).min(4) as i16;
                let rem_c = (next_c % (HYSTERESIS_FLIP_POS as i32)) as i8;
                let old_w = self.w_i8[idx];
                let new_w = ((old_w as i16) + steps).clamp(-127, 127) as i8;
                if new_w != old_w {
                    self.w_i8[idx] = new_w;
                    flipped_count += 1;
                }
                self.c_i4.set(idx, rem_c);
            } else if next_c <= HYSTERESIS_FLIP_NEG as i32 {
                let neg_unit = -(HYSTERESIS_FLIP_NEG as i32); // 7
                let steps = ((-next_c) / neg_unit).min(4) as i16;
                let rem_c = -(((-next_c) % neg_unit) as i8);
                let old_w = self.w_i8[idx];
                let new_w = ((old_w as i16) - steps).clamp(-127, 127) as i8;
                if new_w != old_w {
                    self.w_i8[idx] = new_w;
                    flipped_count += 1;
                }
                self.c_i4.set(idx, rem_c);
            } else {
                self.c_i4.set(idx, next_c as i8);
            }
        }

        let b_step = bias_step_mul.max(1);
        let bn = self.bias_i32.len().min(signal_b.len());
        for r in 0..bn {
            let sig = signal_b[r];
            if sig == 0 {
                continue;
            }
            let sign: i32 = if sig > 0 { 1 } else { -1 };
            let mag = (sig as i64).unsigned_abs();
            let quot = (mag >> shift) as i32;
            let rem = mag & mask;
            let prob_pulse = if rem > 0 && (rng.next_u64() & mask) < rem {
                1
            } else {
                0
            };
            let pulses = quot.saturating_add(prob_pulse);
            if pulses == 0 {
                continue;
            }
            let next_bc = (self.bias_c_i8[r] as i32) + sign * pulses;
            if next_bc >= HYSTERESIS_FLIP_POS as i32 {
                let steps = next_bc / (HYSTERESIS_FLIP_POS as i32);
                self.bias_i32[r] = self.bias_i32[r].saturating_add(steps * b_step);
                self.bias_c_i8[r] = (next_bc % (HYSTERESIS_FLIP_POS as i32)) as i8;
            } else if next_bc <= HYSTERESIS_FLIP_NEG as i32 {
                let steps = (-next_bc) / 7;
                self.bias_i32[r] = self.bias_i32[r].saturating_sub(steps * b_step);
                self.bias_c_i8[r] = -(((-next_bc) % 7) as i8);
            } else {
                self.bias_c_i8[r] = next_bc as i8;
            }
        }

        flipped_count
    }

    /// BatchNorm 대체: 채널별 평균 스파이크 발화율이 목표 대역(`[6.8% .. 30.0%]`)을 벗어나면 정수 역치를 자동 조절
    pub fn apply_homeostatic_theta(
        &mut self,
        channel_spikes: &[u64],
        opportunities_per_channel: u64,
    ) {
        if opportunities_per_channel == 0 {
            return;
        }
        let n = self.theta_i32.len().min(channel_spikes.len());
        for r in 0..n {
            let rate_q12 = ((channel_spikes[r] << 12) / opportunities_per_channel) as u32;
            let cur_th = self.theta_i32[r];
            if rate_q12 > HOMEOSTATIC_MAX_RATE_Q12 {
                let delta = (cur_th >> 6).max(1);
                self.theta_i32[r] = cur_th.saturating_add(delta).min(HOMEOSTATIC_MAX_THETA);
            } else if rate_q12 < HOMEOSTATIC_MIN_RATE_Q12 {
                let delta = (cur_th >> 6).max(1);
                self.theta_i32[r] = (cur_th - delta).max(HOMEOSTATIC_MIN_THETA);
            }
        }
    }
}
