//! 기존 `SNI8` (`v3` 단일 / `v4` 4-전문가 MoE) 모델 위에서의 무-마스터가중치 심층 멀티코어 순수 이산 정수 학습기
//! - `FP32 / BF16 / I16` 마스터 가중치 사본 0 바이트: `ZeroFp32SnnModel`의 모든 학습 대상 `i8` 가중치에
//!   `0.5 Byte/시냅스` 4비트 히스테리시스 카운터(`PackedNibbleCounters`)만 연결합니다.
//! - 공유 스템(`s3`) 1비트 패킹 캐시 + `std::thread::scope` 멀티코어 병렬 미니배치 역전파 +
//!   `LZCNT`(`leading_zeros`) 기반 무부동소수점 계층별 자동 스케일 정규화 확률 전이로
//!   `conv4` + 전 트랜스포머 블록(`pos_dwconv`, `out_proj`, `ff1`, `ff2`) + `ctc_head` + `464D 라우터`를 고속 진화시킵니다.

use std::fs::File;
use std::io::Write;

use synapse_snn_ocr::config::{SNI8_MAGIC, SNI8_VERSION_V4, SNI8_VERSION_V6};
use synapse_snn_ocr::jamo_automata::decode_ctc_syllable_rescored_q12;
use synapse_snn_ocr::snn_zero_fp32::{
    mul_leak_q12, project_s4_to_x_q12, round_shr_i64, simd_add_i8_to_i32, IntResidualLinear,
    IntSnnExpert, IntSpikeConv2d, IntSpikeLinear, ZeroFp32SnnModel, SNI8_EXPERT_COUNT,
};

use crate::config::{DEFAULT_HINGE_MARGIN_Q12, HYSTERESIS_FLIP_NEG, HYSTERESIS_FLIP_POS};
use crate::discrete_synapse::{PackedNibbleCounters, SplitMix64Rng};
use crate::tropical_margin_loss::{
    sequence_tropical_margin_events_ctc_aware, sequence_tropical_margin_signal, FrameMarginEvent,
};

/// 계층 선택 비트마스크 상수
pub const LAYER_MASK_CTC_HEAD: u32 = 1 << 0;
pub const LAYER_MASK_FF2: u32 = 1 << 1;
pub const LAYER_MASK_OUT_PROJ: u32 = 1 << 2;
pub const LAYER_MASK_POS_DWCONV: u32 = 1 << 3;
pub const LAYER_MASK_FF1: u32 = 1 << 4;
pub const LAYER_MASK_CONV4: u32 = 1 << 5;
pub const LAYER_MASK_ALL_DEEP: u32 = LAYER_MASK_CTC_HEAD
    | LAYER_MASK_FF2
    | LAYER_MASK_OUT_PROJ
    | LAYER_MASK_POS_DWCONV
    | LAYER_MASK_FF1
    | LAYER_MASK_CONV4;

#[derive(Debug, Clone)]
pub struct Sni8LineStepMetrics {
    pub loss_q12: i64,
    pub active_error_frames: usize,
    pub flipped_synapses: usize,
    pub expert_id: usize,
    pub seq_len: usize,
    pub decoded_text: String,
}

#[derive(Debug, Clone)]
pub struct Sni8EpochMetrics {
    pub samples: usize,
    pub total_loss_q12: i64,
    pub active_error_frames: usize,
    pub flipped_ctc: usize,
    pub flipped_ff2: usize,
    pub flipped_out: usize,
    pub flipped_pos: usize,
    pub flipped_ff1: usize,
    pub flipped_conv4: usize,
}

impl Sni8EpochMetrics {
    pub fn total_flips(&self) -> usize {
        self.flipped_ctc
            + self.flipped_ff2
            + self.flipped_out
            + self.flipped_pos
            + self.flipped_ff1
            + self.flipped_conv4
    }
}

#[derive(Debug, Clone)]
pub struct Sni8ValMetrics {
    pub val_lines: usize,
    pub total_chars: usize,
    pub total_edits: usize,
    pub domain_chars: [usize; SNI8_EXPERT_COUNT],
    pub domain_edits: [usize; SNI8_EXPERT_COUNT],
    pub router_correct: usize,
    pub expert_histogram: [usize; SNI8_EXPERT_COUNT],
}

/// 블록별 4-bit 히스테리시스 카운터 (`0.5 Byte / 시냅스`)
#[derive(Debug, Clone)]
struct BlockDeepCounters {
    pos_w_c_i4: PackedNibbleCounters,
    out_w_c_i4: PackedNibbleCounters,
    ff1_w_c_i4: PackedNibbleCounters,
    ff2_w_c_i4: PackedNibbleCounters,
}

/// 전문가 전체 심층 4-bit 히스테리시스 상태 (`FP32 / BF16 / I16` 마스터 가중치 0 바이트)
#[derive(Debug, Clone)]
struct ExpertDeepCounters {
    conv4_w_c_i4: PackedNibbleCounters,
    blocks: Vec<BlockDeepCounters>,
    ctc_w_c_i4: PackedNibbleCounters,
    ctc_bias_c_i8: Vec<i8>,
}

impl ExpertDeepCounters {
    /// 초기 로드 시에는 CTC Head 카운터만 경량 할당(< 44KB)하고 심층 블록 카운터는 필요 시 지연 할당합니다.
    fn from_expert_head_only(exp: &IntSnnExpert) -> Self {
        Self {
            conv4_w_c_i4: PackedNibbleCounters::new_zeroed(0),
            blocks: Vec::new(),
            ctc_w_c_i4: PackedNibbleCounters::new_zeroed(exp.ctc_head.weight_i8.len()),
            ctc_bias_c_i8: vec![0i8; exp.ctc_head.bias_q12.len()],
        }
    }

    fn ensure_deep_allocated(&mut self, exp: &IntSnnExpert) {
        if self.blocks.len() == exp.blocks.len() {
            return;
        }
        self.conv4_w_c_i4 = PackedNibbleCounters::new_zeroed(exp.conv4.weight_scatter_i8.len());
        self.blocks = exp
            .blocks
            .iter()
            .map(|b| BlockDeepCounters {
                pos_w_c_i4: PackedNibbleCounters::new_zeroed(b.pos_dwconv.weight_k_major_i8.len()),
                out_w_c_i4: PackedNibbleCounters::new_zeroed(b.out_proj.weight_t_i8.len()),
                ff1_w_c_i4: PackedNibbleCounters::new_zeroed(b.ff1.weight_t_i8.len()),
                ff2_w_c_i4: PackedNibbleCounters::new_zeroed(b.ff2.weight_t_i8.len()),
            })
            .collect();
    }

    fn memory_bytes(&self) -> usize {
        let blk_b: usize = self
            .blocks
            .iter()
            .map(|b| {
                b.pos_w_c_i4.memory_bytes()
                    + b.out_w_c_i4.memory_bytes()
                    + b.ff1_w_c_i4.memory_bytes()
                    + b.ff2_w_c_i4.memory_bytes()
            })
            .sum();
        self.conv4_w_c_i4.memory_bytes()
            + blk_b
            + self.ctc_w_c_i4.memory_bytes()
            + self.ctc_bias_c_i8.len()
    }
}

/// 공유 스템 `s3` 이진 스파이크를 `u64` 비트셋으로 8배 압축 저장한 캐시 샘플
#[derive(Debug, Clone)]
pub struct CachedStemSample {
    pub domain_id: u8,
    pub h3: u16,
    pub w3: u16,
    pub time_steps: u8,
    pub c3: u16,
    pub words_per_step: usize,
    pub s3_bits: Vec<u64>,
    pub stem_spikes: u64,
    pub stem_neurons: u64,
    pub router_feats_q20: Vec<i64>,
    pub target_tokens: Vec<usize>,
    pub gt_text: String,
}

impl CachedStemSample {
    fn from_stem(
        domain_id: u8,
        c3: usize,
        s3: &[Vec<u8>],
        h3: usize,
        w3: usize,
        stem_spikes: u64,
        stem_neurons: u64,
        router_feats_q20: Vec<i64>,
        target_tokens: Vec<usize>,
        gt_text: String,
    ) -> Self {
        let time_steps = s3.len();
        let step_len = c3 * h3 * w3;
        let words_per_step = (step_len + 63) / 64;
        let mut s3_bits = vec![0u64; time_steps * words_per_step];
        for (t, st) in s3.iter().enumerate() {
            let dst = &mut s3_bits[t * words_per_step..(t + 1) * words_per_step];
            for (idx, &v) in st.iter().enumerate() {
                if v != 0 {
                    dst[idx >> 6] |= 1u64 << (idx & 63);
                }
            }
        }
        Self {
            domain_id,
            h3: h3 as u16,
            w3: w3 as u16,
            time_steps: time_steps as u8,
            c3: c3 as u16,
            words_per_step,
            s3_bits,
            stem_spikes,
            stem_neurons,
            router_feats_q20,
            target_tokens,
            gt_text,
        }
    }

    fn unpack_s3(&self) -> Vec<Vec<u8>> {
        let ts = self.time_steps as usize;
        let step_len = (self.c3 as usize) * (self.h3 as usize) * (self.w3 as usize);
        let mut out = Vec::with_capacity(ts);
        for t in 0..ts {
            let words = &self.s3_bits[t * self.words_per_step..(t + 1) * self.words_per_step];
            let mut vec_t = vec![0u8; step_len];
            for (w_idx, &word) in words.iter().enumerate() {
                if word == 0 {
                    continue;
                }
                let base = w_idx << 6;
                let mut bits = word;
                while bits != 0 {
                    let tz = bits.trailing_zeros() as usize;
                    let pos = base + tz;
                    if pos < step_len {
                        vec_t[pos] = 1;
                    }
                    bits &= bits - 1;
                }
            }
            out.push(vec_t);
        }
        out
    }
}

/// 워커 스레드별 미니배치 정수 기울기 누적 버퍼
struct ExpertGradAccum {
    conv4_w: Vec<i32>,
    pos_w: Vec<Vec<i32>>,
    out_w: Vec<Vec<i32>>,
    ff1_w: Vec<Vec<i32>>,
    ff2_w: Vec<Vec<i32>>,
    ctc_w: Vec<i32>,
    ctc_b: Vec<i32>,
    loss_sum: i64,
    active_frames: usize,
}

impl ExpertGradAccum {
    fn new_for_expert(exp: &IntSnnExpert, layer_mask: u32) -> Self {
        let n_blk = exp.blocks.len();
        Self {
            conv4_w: if (layer_mask & LAYER_MASK_CONV4) != 0 {
                vec![0i32; exp.conv4.weight_scatter_i8.len()]
            } else {
                Vec::new()
            },
            pos_w: exp
                .blocks
                .iter()
                .map(|b| {
                    if (layer_mask & LAYER_MASK_POS_DWCONV) != 0 {
                        vec![0i32; b.pos_dwconv.weight_k_major_i8.len()]
                    } else {
                        Vec::new()
                    }
                })
                .collect(),
            out_w: exp
                .blocks
                .iter()
                .map(|b| {
                    if (layer_mask & LAYER_MASK_OUT_PROJ) != 0 {
                        vec![0i32; b.out_proj.weight_t_i8.len()]
                    } else {
                        Vec::new()
                    }
                })
                .collect(),
            ff1_w: exp
                .blocks
                .iter()
                .enumerate()
                .map(|(bi, b)| {
                    // 상위 2개 블록의 FF1 은닉 스파이크 표현 집중 적응
                    if (layer_mask & LAYER_MASK_FF1) != 0 && bi + 2 >= n_blk {
                        vec![0i32; b.ff1.weight_t_i8.len()]
                    } else {
                        Vec::new()
                    }
                })
                .collect(),
            ff2_w: exp
                .blocks
                .iter()
                .map(|b| {
                    if (layer_mask & LAYER_MASK_FF2) != 0 {
                        vec![0i32; b.ff2.weight_t_i8.len()]
                    } else {
                        Vec::new()
                    }
                })
                .collect(),
            ctc_w: if (layer_mask & LAYER_MASK_CTC_HEAD) != 0 {
                vec![0i32; exp.ctc_head.weight_i8.len()]
            } else {
                Vec::new()
            },
            ctc_b: if (layer_mask & LAYER_MASK_CTC_HEAD) != 0 {
                vec![0i32; exp.ctc_head.bias_q12.len()]
            } else {
                Vec::new()
            },
            loss_sum: 0,
            active_frames: 0,
        }
    }

    fn merge_from(&mut self, other: &Self) {
        self.loss_sum += other.loss_sum;
        self.active_frames += other.active_frames;
        add_slice_i32(&mut self.conv4_w, &other.conv4_w);
        for b in 0..self.pos_w.len() {
            add_slice_i32(&mut self.pos_w[b], &other.pos_w[b]);
            add_slice_i32(&mut self.out_w[b], &other.out_w[b]);
            add_slice_i32(&mut self.ff1_w[b], &other.ff1_w[b]);
            add_slice_i32(&mut self.ff2_w[b], &other.ff2_w[b]);
        }
        add_slice_i32(&mut self.ctc_w, &other.ctc_w);
        add_slice_i32(&mut self.ctc_b, &other.ctc_b);
    }
}

#[inline(always)]
fn add_slice_i32(dst: &mut [i32], src: &[i32]) {
    let n = dst.len().min(src.len());
    for i in 0..n {
        dst[i] = dst[i].saturating_add(src[i]);
    }
}

#[inline(always)]
fn add_scaled_slice_i32(dst: &mut [i32], src: &[i32], scale: i32) {
    let n = dst.len().min(src.len());
    for i in 0..n {
        dst[i] = dst[i].saturating_add(src[i].saturating_mul(scale));
    }
}

#[inline(always)]
fn dot_i32_i8(a: &[i32], b: &[i8]) -> i64 {
    let n = a.len().min(b.len());
    let mut acc: i64 = 0;
    for i in 0..n {
        acc += (a[i] as i64) * (b[i] as i64);
    }
    acc
}

/// 외과적 최대-기울기 기준(`max_abs * denom_mult`) + 최소 분모 가드 기반 무부동소수점 4비트 히스테리시스 전이
/// - 저오류 미니배치에서 단일 프레임 노이즈가 증폭되는 현상을 원천 차단하고, 에폭당 상위 불일치 시냅스만 정밀 전이합니다.
fn apply_adaptive_hysteresis_i8(
    weights: &mut [i8],
    counters: &mut PackedNibbleCounters,
    grad: &[i32],
    denom_mult: u32,
    rng: &mut SplitMix64Rng,
) -> usize {
    if grad.is_empty() || weights.len() != grad.len() {
        return 0;
    }
    let mut max_abs: u64 = 0;
    for &g in grad {
        let a = g.unsigned_abs() as u64;
        if a > max_abs {
            max_abs = a;
        }
    }
    if max_abs == 0 {
        return 0;
    }
    let mult = (denom_mult.max(1)) as u64;
    let denom = (max_abs.saturating_mul(mult)).max(256);

    let mut flipped = 0usize;
    for idx in 0..weights.len() {
        let g = grad[idx];
        if g == 0 {
            continue;
        }
        let sign: i32 = if g > 0 { 1 } else { -1 };
        let mag = g.unsigned_abs() as u64;
        // 상위 12.5% 미만 미세 잡음은 확률 전이에서 제외하여 기존 수렴 가중치 보호
        if mag * 8 < max_abs {
            continue;
        }
        let quot = (mag / denom) as i32;
        let rem = mag % denom;
        let pulse = (quot + i32::from(rem > 0 && (rng.next_u64() % denom) < rem)).min(2);
        if pulse == 0 {
            continue;
        }

        let next_c = (counters.get(idx) as i32) + sign * pulse;
        if next_c >= HYSTERESIS_FLIP_POS as i32 {
            let old_w = weights[idx];
            let new_w = ((old_w as i16) + 1).clamp(-127, 127) as i8;
            if new_w != old_w {
                weights[idx] = new_w;
                flipped += 1;
            }
            counters.set(idx, 0);
        } else if next_c <= HYSTERESIS_FLIP_NEG as i32 {
            let old_w = weights[idx];
            let new_w = ((old_w as i16) - 1).clamp(-127, 127) as i8;
            if new_w != old_w {
                weights[idx] = new_w;
                flipped += 1;
            }
            counters.set(idx, 0);
        } else {
            counters.set(idx, next_c as i8);
        }
    }
    flipped
}

/// 최종 블록(`blocks[last].ff2`) + `head_lif` + `ctc_head` 초고속 비트 일치 학습을 위한 테일 캐시 샘플
#[derive(Debug, Clone)]
pub struct TailFastSample {
    pub expert_id: u8,
    pub seq_len: u16,
    pub time_steps: u8,
    pub d_ff: u16,
    pub words_per_step: usize,
    pub x_pre_ff2: Vec<Vec<i32>>,
    pub ff1_bits: Vec<u64>,
    pub cached_spike_counts: Vec<u8>,
    pub target_tokens: Vec<usize>,
}

impl TailFastSample {
    fn from_pre_ff2(
        expert_id: u8,
        x_pre_ff2: Vec<Vec<i32>>,
        ff1_s: &[Vec<u8>],
        cached_spike_counts: Vec<u8>,
        seq_len: usize,
        d_ff: usize,
        target_tokens: Vec<usize>,
    ) -> Self {
        let ts = ff1_s.len();
        let step_len = seq_len * d_ff;
        let words_per_step = (step_len + 63) / 64;
        let mut ff1_bits = vec![0u64; ts * words_per_step];
        for (t, st) in ff1_s.iter().enumerate() {
            let dst = &mut ff1_bits[t * words_per_step..(t + 1) * words_per_step];
            for (idx, &v) in st.iter().enumerate() {
                if v != 0 {
                    dst[idx >> 6] |= 1u64 << (idx & 63);
                }
            }
        }
        Self {
            expert_id,
            seq_len: seq_len as u16,
            time_steps: ts as u8,
            d_ff: d_ff as u16,
            words_per_step,
            x_pre_ff2,
            ff1_bits,
            cached_spike_counts,
            target_tokens,
        }
    }

    fn unpack_ff1_s(&self) -> Vec<Vec<u8>> {
        let ts = self.time_steps as usize;
        let step_len = (self.seq_len as usize) * (self.d_ff as usize);
        let mut out = Vec::with_capacity(ts);
        for t in 0..ts {
            let words = &self.ff1_bits[t * self.words_per_step..(t + 1) * self.words_per_step];
            let mut vec_t = vec![0u8; step_len];
            for (w_idx, &word) in words.iter().enumerate() {
                if word == 0 {
                    continue;
                }
                let base = w_idx << 6;
                let mut bits = word;
                while bits != 0 {
                    let tz = bits.trailing_zeros() as usize;
                    let pos = base + tz;
                    if pos < step_len {
                        vec_t[pos] = 1;
                    }
                    bits &= bits - 1;
                }
            }
            out.push(vec_t);
        }
        out
    }
}

/// 유니코드 문자 단위 정확한 편집 거리(Levenshtein Distance) 산출 (`0` 부동소수점)
pub fn unicode_levenshtein(a: &str, b: &str) -> usize {
    let ac: Vec<char> = a.chars().collect();
    let bc: Vec<char> = b.chars().collect();
    if ac == bc {
        return 0;
    }
    if ac.is_empty() {
        return bc.len();
    }
    if bc.is_empty() {
        return ac.len();
    }
    let mut prev: Vec<usize> = (0..=bc.len()).collect();
    let mut curr = vec![0usize; bc.len() + 1];
    for (i, &ca) in ac.iter().enumerate() {
        curr[0] = i + 1;
        for (j, &cb) in bc.iter().enumerate() {
            let cost = usize::from(ca != cb);
            curr[j + 1] = (prev[j + 1] + 1).min(curr[j] + 1).min(prev[j] + cost);
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    prev[bc.len()]
}

#[derive(Debug, Clone)]
pub struct PureIntSni8ContinualTrainer {
    pub model: ZeroFp32SnnModel,
    best_checkpoint: Option<(ZeroFp32SnnModel, Vec<ExpertDeepCounters>)>,
    counters: Vec<ExpertDeepCounters>,
    pub rng: SplitMix64Rng,
    pub total_steps: u64,
    pub train_samples: Vec<CachedStemSample>,
    pub tail_fast_samples: Vec<TailFastSample>,
    pub tail_mean_ff1_q12: Vec<u32>,
    pub tail_mean_spike_q12: Vec<u32>,
    pub tail_spike_cache_dirty: bool,
    pub val_samples: Vec<CachedStemSample>,
    pub router_train_feats: Vec<(u8, Vec<i64>)>,
}

impl PureIntSni8ContinualTrainer {
    pub fn load_from_sni8(path: &str, seed: u64) -> Result<Self, String> {
        let model = ZeroFp32SnnModel::load_from_file(path)?;
        let exp_count = model.expert_count();
        let mut counters = Vec::with_capacity(exp_count);
        for eid in 0..exp_count {
            counters.push(ExpertDeepCounters::from_expert_head_only(model.expert(eid)));
        }
        Ok(Self {
            model,
            best_checkpoint: None,
            counters,
            rng: SplitMix64Rng::new(seed),
            total_steps: 0,
            train_samples: Vec::new(),
            tail_fast_samples: Vec::new(),
            tail_mean_ff1_q12: Vec::new(),
            tail_mean_spike_q12: Vec::new(),
            tail_spike_cache_dirty: false,
            val_samples: Vec::new(),
            router_train_feats: Vec::new(),
        })
    }

    pub fn extra_counter_bytes(&self) -> usize {
        self.counters.iter().map(|c| c.memory_bytes()).sum()
    }

    pub fn save_best_checkpoint_in_ram(&mut self) {
        self.best_checkpoint = Some((self.model.clone(), self.counters.clone()));
    }

    pub fn restore_best_checkpoint_from_ram(&mut self) -> bool {
        if let Some((ref ckpt, ref saved_cnt)) = self.best_checkpoint {
            self.model = ckpt.clone();
            self.counters = saved_cnt.clone();
            self.tail_spike_cache_dirty = true;
            true
        } else {
            false
        }
    }

    pub fn clear_train_samples(&mut self, keep_router_feats: bool) {
        self.train_samples.clear();
        self.train_samples.shrink_to_fit();
        self.tail_fast_samples.clear();
        self.tail_fast_samples.shrink_to_fit();
        self.tail_mean_ff1_q12.clear();
        self.tail_mean_spike_q12.clear();
        self.tail_spike_cache_dirty = false;
        if !keep_router_feats {
            self.router_train_feats.clear();
            self.router_train_feats.shrink_to_fit();
        }
    }

    /// 지정 전문가(`expert_id`)의 `train_samples`를 16코어 병렬로 `blocks[last].ff2` 직전 상태 + 발화 평균 통계까지 사전 계산합니다.
    pub fn prepare_tail_fast_cache_parallel(&mut self, expert_id: usize) -> Result<usize, String> {
        if expert_id >= self.model.expert_count() {
            return Err(format!("유효하지 않은 전문가 ID: {expert_id}"));
        }
        let filtered: Vec<&CachedStemSample> = self
            .train_samples
            .iter()
            .filter(|s| s.domain_id as usize == expert_id && !s.target_tokens.is_empty())
            .collect();
        if filtered.is_empty() {
            return Err(format!("전문가 {expert_id}의 학습 샘플이 없습니다."));
        }

        let model_ref = &self.model;
        let exp_ref = model_ref.expert(expert_id);
        let d = model_ref.d_model;
        let last_blk = exp_ref.blocks.last().ok_or("블록이 비어 있습니다.")?;
        let d_ff = last_blk.ff1.out_d;
        let n_workers = std::thread::available_parallelism()
            .map(|w| w.get())
            .unwrap_or(8)
            .clamp(1, 16);
        let chunk_sz = (filtered.len() + n_workers - 1) / n_workers.max(1);

        let (built, sum_ff1, sum_spk, tot_frames) = std::thread::scope(|s| {
            let mut handles = Vec::new();
            for chunk in filtered.chunks(chunk_sz.max(1)) {
                handles.push(s.spawn(move || {
                    let mut out = Vec::with_capacity(chunk.len());
                    let mut f_acc = vec![0u64; d_ff];
                    let mut s_acc = vec![0u64; d];
                    let mut frames_cnt: u64 = 0;

                    for &smp in chunk {
                        let s3 = smp.unpack_s3();
                        let (x_pre, ff1_s, seq_len) = model_ref.extract_pre_last_ff2_state(
                            expert_id,
                            &s3,
                            smp.h3 as usize,
                            smp.w3 as usize,
                        );
                        let ts = ff1_s.len().max(1);
                        for st in &ff1_s {
                            for l in 0..seq_len {
                                let row = &st[l * d_ff..(l + 1) * d_ff];
                                for hid in 0..d_ff {
                                    f_acc[hid] += row[hid] as u64;
                                }
                            }
                        }

                        let mut x_q12 = x_pre.clone();
                        residual_linear_add_inplace(&last_blk.ff2, &ff1_s, seq_len, &mut x_q12);
                        let (s_out, _) = forward_lif_seq_with_tape(
                            &x_q12,
                            seq_len,
                            d,
                            exp_ref.leak_q12,
                            &exp_ref.head_theta_q12,
                            false,
                        );
                        let mut spk_counts = vec![0u8; seq_len * d];
                        for t in 0..s_out.len() {
                            let st = &s_out[t];
                            for k in 0..(seq_len * d) {
                                spk_counts[k] += st[k];
                            }
                        }
                        for l in 0..seq_len {
                            let row = &spk_counts[l * d..(l + 1) * d];
                            for c in 0..d {
                                s_acc[c] += row[c] as u64;
                            }
                        }
                        frames_cnt += (seq_len * ts) as u64;

                        out.push(TailFastSample::from_pre_ff2(
                            expert_id as u8,
                            x_pre,
                            &ff1_s,
                            spk_counts,
                            seq_len,
                            d_ff,
                            smp.target_tokens.clone(),
                        ));
                    }
                    (out, f_acc, s_acc, frames_cnt)
                }));
            }
            let mut all = Vec::with_capacity(filtered.len());
            let mut tot_f = vec![0u64; d_ff];
            let mut tot_s = vec![0u64; d];
            let mut tot_fr: u64 = 0;
            for h in handles {
                let (part, fa, sa, fr) = h.join().expect("테일 캐시 워커 패닉");
                all.extend(part);
                for i in 0..d_ff {
                    tot_f[i] += fa[i];
                }
                for i in 0..d {
                    tot_s[i] += sa[i];
                }
                tot_fr += fr;
            }
            (all, tot_f, tot_s, tot_fr.max(1))
        });

        self.tail_mean_ff1_q12 = sum_ff1
            .into_iter()
            .map(|v| (((v << 12) + (tot_frames >> 1)) / tot_frames) as u32)
            .collect();
        self.tail_mean_spike_q12 = sum_spk
            .into_iter()
            .map(|v| (((v << 12) + (tot_frames >> 1)) / tot_frames) as u32)
            .collect();
        self.tail_spike_cache_dirty = false;

        let cnt = built.len();
        self.tail_fast_samples = built;
        self.train_samples.clear();
        self.train_samples.shrink_to_fit();
        Ok(cnt)
    }

    fn refresh_tail_spike_counts_if_needed(&mut self, expert_id: usize) {
        if !self.tail_spike_cache_dirty || self.tail_fast_samples.is_empty() {
            return;
        }
        let d = self.model.d_model;
        let exp_ref = self.model.expert(expert_id);
        let last_blk_idx = exp_ref.blocks.len().saturating_sub(1);
        let blk_last = &exp_ref.blocks[last_blk_idx];
        let leak_q12 = exp_ref.leak_q12;
        let head_theta = &exp_ref.head_theta_q12;

        let n_workers = std::thread::available_parallelism()
            .map(|w| w.get())
            .unwrap_or(8)
            .clamp(1, 16);
        let chunk_sz = (self.tail_fast_samples.len() + n_workers - 1) / n_workers.max(1);

        let sum_spk_total = std::thread::scope(|s| {
            let mut handles = Vec::new();
            for chunk in self.tail_fast_samples.chunks_mut(chunk_sz.max(1)) {
                handles.push(s.spawn(move || {
                    let mut s_acc = vec![0u64; d];
                    let mut fr_cnt: u64 = 0;
                    for smp in chunk {
                        let seq_len = smp.seq_len as usize;
                        let ff1_s = smp.unpack_ff1_s();
                        let mut x_q12 = smp.x_pre_ff2.clone();
                        residual_linear_add_inplace(&blk_last.ff2, &ff1_s, seq_len, &mut x_q12);
                        let (s_out, _) = forward_lif_seq_with_tape(
                            &x_q12,
                            seq_len,
                            d,
                            leak_q12,
                            head_theta,
                            false,
                        );
                        smp.cached_spike_counts.fill(0);
                        for st in &s_out {
                            for k in 0..(seq_len * d) {
                                smp.cached_spike_counts[k] += st[k];
                            }
                        }
                        for l in 0..seq_len {
                            let row = &smp.cached_spike_counts[l * d..(l + 1) * d];
                            for c in 0..d {
                                s_acc[c] += row[c] as u64;
                            }
                        }
                        fr_cnt += (seq_len * s_out.len().max(1)) as u64;
                    }
                    (s_acc, fr_cnt)
                }));
            }
            let mut tot_s = vec![0u64; d];
            let mut tot_fr: u64 = 0;
            for h in handles {
                let (sa, fr) = h.join().expect("스파이크 캐시 갱신 패닉");
                for c in 0..d {
                    tot_s[c] += sa[c];
                }
                tot_fr += fr;
            }
            (tot_s, tot_fr.max(1))
        });

        self.tail_mean_spike_q12 = sum_spk_total
            .0
            .into_iter()
            .map(|v| (((v << 12) + (sum_spk_total.1 >> 1)) / sum_spk_total.1) as u32)
            .collect();
        self.tail_spike_cache_dirty = false;
    }

    /// 사전 계산된 `tail_fast_samples` 위에서 게이지 고정 대칭 마진 + 발화 평균 편향 보정으로 고속 수렴 학습합니다.
    pub fn train_tail_fast_epoch_parallel(
        &mut self,
        expert_id: usize,
        batch_size: usize,
        denom_mult: u32,
        margin_q12: i32,
        update_ff2: bool,
    ) -> Result<Sni8EpochMetrics, String> {
        if expert_id >= self.model.expert_count() {
            return Err(format!("유효하지 않은 전문가 ID: {expert_id}"));
        }
        if self.tail_fast_samples.is_empty() {
            return Err("사전 준비된 tail_fast_samples가 없습니다.".to_string());
        }
        if update_ff2 {
            let exp_tmp = self.model.expert(expert_id).clone();
            self.counters[expert_id].ensure_deep_allocated(&exp_tmp);
        } else {
            self.refresh_tail_spike_counts_if_needed(expert_id);
        }

        let n = self.tail_fast_samples.len();
        let mut indices: Vec<usize> = (0..n).collect();
        for i in (1..n).rev() {
            let j = (self.rng.next_u64() as usize) % (i + 1);
            indices.swap(i, j);
        }

        let eff_bsz = batch_size.clamp(8, 256);
        let eff_margin = if margin_q12 > 0 {
            margin_q12
        } else {
            DEFAULT_HINGE_MARGIN_Q12
        };
        let n_workers = std::thread::available_parallelism()
            .map(|w| w.get())
            .unwrap_or(8)
            .clamp(1, 16);

        let d = self.model.d_model;
        let vocab = self.model.vocab_size;
        let last_blk_idx = self.model.expert(expert_id).blocks.len().saturating_sub(1);
        let d_ff = self.model.expert(expert_id).blocks[last_blk_idx].ff1.out_d;

        let mut metrics = Sni8EpochMetrics {
            samples: n,
            total_loss_q12: 0,
            active_error_frames: 0,
            flipped_ctc: 0,
            flipped_ff2: 0,
            flipped_out: 0,
            flipped_pos: 0,
            flipped_ff1: 0,
            flipped_conv4: 0,
        };

        for batch_indices in indices.chunks(eff_bsz) {
            let (grad_ctc_w, grad_ctc_b, grad_ff2_w, b_loss, b_frames) = {
                let model_ref = &self.model;
                let exp_ref = model_ref.expert(expert_id);
                let blk_last = &exp_ref.blocks[last_blk_idx];
                let samples_ref = &self.tail_fast_samples;
                let sub_chunk = (batch_indices.len() + n_workers - 1) / n_workers.max(1);

                std::thread::scope(|s| {
                    let mut handles = Vec::new();
                    for w_slice in batch_indices.chunks(sub_chunk.max(1)) {
                        handles.push(s.spawn(move || {
                            let mut l_ctc_w = vec![0i32; vocab * d];
                            let mut l_ctc_b = vec![0i32; vocab];
                            let mut l_ff2_w = if update_ff2 {
                                vec![0i32; d_ff * d]
                            } else {
                                Vec::new()
                            };
                            let mut l_loss: i64 = 0;
                            let mut l_frames: usize = 0;
                            let mut events_buf = Vec::with_capacity(64);
                            let mut err_s_out = vec![0i32; d];
                            let mut dx_scaled = vec![0i32; d];
                            let mut local_spk = Vec::new();

                            for &idx in w_slice {
                                let smp = &samples_ref[idx];
                                let seq_len = smp.seq_len as usize;
                                let ts = smp.time_steps as usize;

                                let (ff1_opt, s_out_opt, head_v_opt) = if update_ff2 {
                                    let ff1_s = smp.unpack_ff1_s();
                                    let mut x_q12 = smp.x_pre_ff2.clone();
                                    residual_linear_add_inplace(
                                        &blk_last.ff2,
                                        &ff1_s,
                                        seq_len,
                                        &mut x_q12,
                                    );
                                    let (s_out, head_v_pre) = forward_lif_seq_with_tape(
                                        &x_q12,
                                        seq_len,
                                        d,
                                        exp_ref.leak_q12,
                                        &exp_ref.head_theta_q12,
                                        true,
                                    );
                                    local_spk.resize(seq_len * d, 0);
                                    local_spk.fill(0);
                                    for t in 0..ts {
                                        let st = &s_out[t];
                                        for k in 0..(seq_len * d) {
                                            local_spk[k] += st[k];
                                        }
                                    }
                                    (Some(ff1_s), Some(s_out), Some(head_v_pre))
                                } else {
                                    (None, None, None)
                                };

                                let spk_ref: &[u8] = if update_ff2 {
                                    &local_spk
                                } else {
                                    &smp.cached_spike_counts
                                };

                                let logits_q12 = model_ref.linear_expert_ctc_head_q12(
                                    expert_id,
                                    spk_ref,
                                    ts,
                                    seq_len,
                                );

                                let Some(loss_q12) = sequence_tropical_margin_events_ctc_aware(
                                    &logits_q12,
                                    seq_len,
                                    vocab,
                                    &smp.target_tokens,
                                    eff_margin,
                                    &mut events_buf,
                                ) else {
                                    continue;
                                };
                                l_loss += loss_q12;
                                l_frames += events_buf.len();
                                if events_buf.is_empty() {
                                    continue;
                                }

                                for ev in &events_buf {
                                    let l = ev.frame as usize;
                                    let pos_id = ev.pos_id as usize;
                                    let neg_id = ev.neg_id as usize;
                                    let p_imp = ev.pos_impulse as i32;
                                    let n_imp = ev.neg_impulse as i32;
                                    let cnt_l = &spk_ref[l * d..(l + 1) * d];

                                    // BLANK_ID(0)는 기준 게이지로 고정하고 비-Blank 자모 행만 갱신
                                    if pos_id > 0 && p_imp != 0 {
                                        l_ctc_b[pos_id] += p_imp;
                                        let gw_pos = &mut l_ctc_w[pos_id * d..(pos_id + 1) * d];
                                        for c in 0..d {
                                            let sc = cnt_l[c] as i32;
                                            if sc != 0 {
                                                gw_pos[c] += p_imp * sc;
                                            }
                                        }
                                    }
                                    if neg_id > 0 && n_imp != 0 {
                                        l_ctc_b[neg_id] += n_imp;
                                        let gw_neg = &mut l_ctc_w[neg_id * d..(neg_id + 1) * d];
                                        for c in 0..d {
                                            let sc = cnt_l[c] as i32;
                                            if sc != 0 {
                                                gw_neg[c] += n_imp * sc;
                                            }
                                        }
                                    }

                                    if !update_ff2 {
                                        continue;
                                    }
                                    let ff1_s = ff1_opt.as_ref().unwrap();
                                    let s_out = s_out_opt.as_ref().unwrap();
                                    let head_v_pre = head_v_opt.as_ref().unwrap();

                                    let u_pos =
                                        ((exp_ref.ctc_head.unit_q20[pos_id] + 128) >> 8) as i64;
                                    let u_neg =
                                        ((exp_ref.ctc_head.unit_q20[neg_id] + 128) >> 8) as i64;
                                    let w_pos =
                                        &exp_ref.ctc_head.weight_i8[pos_id * d..(pos_id + 1) * d];
                                    let w_neg =
                                        &exp_ref.ctc_head.weight_i8[neg_id * d..(neg_id + 1) * d];
                                    for c in 0..d {
                                        let term = (p_imp as i64) * (w_pos[c] as i64) * u_pos
                                            + (n_imp as i64) * (w_neg[c] as i64) * u_neg;
                                        err_s_out[c] = (term >> 8) as i32;
                                    }

                                    let mut dv_next = vec![0i32; d];
                                    for t in (0..ts).rev() {
                                        let vp_l = &head_v_pre[t][l * d..(l + 1) * d];
                                        let sp_l = &s_out[t][l * d..(l + 1) * d];
                                        for c in 0..d {
                                            let th = exp_ref.head_theta_q12[c].max(1);
                                            let diff = (vp_l[c] - th).abs();
                                            let sg_q2 = if diff <= (th >> 1) {
                                                4
                                            } else if diff <= th {
                                                2
                                            } else if diff <= th.saturating_mul(2) {
                                                1
                                            } else {
                                                0
                                            };
                                            let leak_back = if sp_l[c] == 0 {
                                                mul_leak_q12(dv_next[c], exp_ref.leak_q12)
                                            } else {
                                                0
                                            };
                                            let dx_c = ((err_s_out[c] * sg_q2) >> 2)
                                                .saturating_add(leak_back);
                                            dv_next[c] = dx_c;
                                            let u_ff2 =
                                                ((blk_last.ff2.unit_q20[c] + 128) >> 8) as i64;
                                            dx_scaled[c] = (((dx_c as i64) * u_ff2) >> 8) as i32;
                                        }

                                        let ff1_l = &ff1_s[t][l * d_ff..(l + 1) * d_ff];
                                        for hid in 0..d_ff {
                                            if ff1_l[hid] != 0 {
                                                add_slice_i32(
                                                    &mut l_ff2_w[hid * d..(hid + 1) * d],
                                                    &dx_scaled,
                                                );
                                            }
                                        }
                                    }
                                }
                            }
                            (l_ctc_w, l_ctc_b, l_ff2_w, l_loss, l_frames)
                        }));
                    }

                    let mut tot_ctc_w = vec![0i32; vocab * d];
                    let mut tot_ctc_b = vec![0i32; vocab];
                    let mut tot_ff2_w = if update_ff2 {
                        vec![0i32; d_ff * d]
                    } else {
                        Vec::new()
                    };
                    let mut tot_loss = 0i64;
                    let mut tot_frames = 0usize;
                    for h in handles {
                        let (cw, cb, fw, ls, fr) = h.join().expect("테일 학습 워커 패닉");
                        add_slice_i32(&mut tot_ctc_w, &cw);
                        add_slice_i32(&mut tot_ctc_b, &cb);
                        if update_ff2 {
                            add_slice_i32(&mut tot_ff2_w, &fw);
                        }
                        tot_loss += ls;
                        tot_frames += fr;
                    }
                    (tot_ctc_w, tot_ctc_b, tot_ff2_w, tot_loss, tot_frames)
                })
            };

            metrics.total_loss_q12 += b_loss;
            metrics.active_error_frames += b_frames;
            self.total_steps += batch_indices.len() as u64;

            if b_frames < 4 {
                continue;
            }

            let mean_spk = self.tail_mean_spike_q12.clone();
            let mean_ff1 = self.tail_mean_ff1_q12.clone();
            let mut rng_local = self.rng.clone();
            let mut cnt_local = self.counters[expert_id].clone();
            let mut ff2_flips_this_batch = 0usize;
            {
                let exp_mut = self.expert_mut(expert_id);
                let ctc_mut = &mut exp_mut.ctc_head;
                metrics.flipped_ctc += apply_drift_compensated_ctc_hysteresis(
                    &mut ctc_mut.weight_i8,
                    &mut ctc_mut.bias_q12,
                    &ctc_mut.unit_q20,
                    &mean_spk,
                    &mut cnt_local.ctc_w_c_i4,
                    &grad_ctc_w,
                    d,
                    denom_mult,
                    &mut rng_local,
                );
                apply_ctc_bias_hysteresis(
                    &mut ctc_mut.bias_q12,
                    &mut cnt_local.ctc_bias_c_i8,
                    &grad_ctc_b,
                    denom_mult + 3,
                    &mut rng_local,
                );
                if update_ff2 {
                    let ff2_mut = &mut exp_mut.blocks[last_blk_idx].ff2;
                    ff2_flips_this_batch = apply_drift_compensated_ff2_hysteresis(
                        &mut ff2_mut.weight_t_i8,
                        &mut ff2_mut.bias_q12,
                        &ff2_mut.unit_q20,
                        &mean_ff1,
                        &mut cnt_local.blocks[last_blk_idx].ff2_w_c_i4,
                        &grad_ff2_w,
                        d,
                        denom_mult + 2,
                        &mut rng_local,
                    );
                    metrics.flipped_ff2 += ff2_flips_this_batch;
                }
            }
            if ff2_flips_this_batch > 0 {
                self.tail_spike_cache_dirty = true;
            }
            self.counters[expert_id] = cnt_local;
            self.rng = rng_local;
        }

        Ok(metrics)
    }

    fn expert_mut(&mut self, expert_id: usize) -> &mut IntSnnExpert {
        if expert_id == 0 {
            &mut self.model.primary
        } else {
            &mut self
                .model
                .moe
                .as_mut()
                .expect("유효한 MoE 전문가")
                .others[expert_id - 1]
        }
    }

    /// 바이너리 패킹된 다중 라인 배치를 16코어 병렬로 공유 스템 통과 및 1-bit 압축 적재합니다.
    /// - 패킷 규격: `count: u32`, 이후 각 항목마다:
    ///   `domain_id: u8`, `store_s3: u8`, `width: u16`, `height: u16`, `tok_len: u16`, `gt_byte_len: u16`,
    ///   `pixels: [u8; w*h]`, `tokens: [u16; tok_len]`, `gt_utf8: [u8; gt_byte_len]`
    pub fn ingest_packed_batch_parallel(
        &mut self,
        is_val: bool,
        blob: &[u8],
    ) -> Result<usize, String> {
        if blob.len() < 4 {
            return Err("패킹 배치 길이가 너무 짧습니다.".to_string());
        }
        let count = u32::from_le_bytes([blob[0], blob[1], blob[2], blob[3]]) as usize;
        let mut pos = 4usize;

        struct RawItem<'a> {
            domain_id: u8,
            store_s3: bool,
            w: usize,
            h: usize,
            pixels: &'a [u8],
            tokens: Vec<usize>,
            gt_text: String,
        }

        let mut items = Vec::with_capacity(count);
        for _ in 0..count {
            if pos + 10 > blob.len() {
                return Err("패킹 배치 헤더 절단 오류".to_string());
            }
            let domain_id = blob[pos];
            let store_s3 = blob[pos + 1] != 0;
            let w = u16::from_le_bytes([blob[pos + 2], blob[pos + 3]]) as usize;
            let h = u16::from_le_bytes([blob[pos + 4], blob[pos + 5]]) as usize;
            let tok_len = u16::from_le_bytes([blob[pos + 6], blob[pos + 7]]) as usize;
            let gt_len = u16::from_le_bytes([blob[pos + 8], blob[pos + 9]]) as usize;
            pos += 10;

            let pix_bytes = w.saturating_mul(h);
            let tok_bytes = tok_len.saturating_mul(2);
            if pos + pix_bytes + tok_bytes + gt_len > blob.len() {
                return Err("패킹 배치 본문 절단 오류".to_string());
            }
            let pixels = &blob[pos..pos + pix_bytes];
            pos += pix_bytes;

            let mut tokens = Vec::with_capacity(tok_len);
            for k in 0..tok_len {
                let tid = u16::from_le_bytes([blob[pos + k * 2], blob[pos + k * 2 + 1]]) as usize;
                tokens.push(tid);
            }
            pos += tok_bytes;

            let gt_text = std::str::from_utf8(&blob[pos..pos + gt_len])
                .map_err(|e| format!("GT UTF-8 오류: {e}"))?
                .to_string();
            pos += gt_len;

            items.push(RawItem {
                domain_id,
                store_s3,
                w,
                h,
                pixels,
                tokens,
                gt_text,
            });
        }

        let model_ref = &self.model;
        let c3 = model_ref.c3;
        let n_workers = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(8)
            .clamp(1, 16);
        let chunk_sz = (items.len() + n_workers - 1) / n_workers.max(1);

        let extracted: Vec<(u8, Vec<i64>, Option<CachedStemSample>)> = if chunk_sz == 0 {
            Vec::new()
        } else {
            std::thread::scope(|s| {
                let mut handles = Vec::new();
                for chunk in items.chunks(chunk_sz) {
                    handles.push(s.spawn(move || {
                        let mut out = Vec::with_capacity(chunk.len());
                        for it in chunk {
                            let stem = model_ref.extract_stem_s3_and_router(it.pixels, it.w, it.h);
                            let r_feats = stem.router_feats_q20.clone();
                            let cached_opt = if it.store_s3 || is_val {
                                Some(CachedStemSample::from_stem(
                                    it.domain_id,
                                    c3,
                                    &stem.s3,
                                    stem.h3,
                                    stem.w3,
                                    stem.stem_spikes,
                                    stem.stem_neurons,
                                    stem.router_feats_q20,
                                    it.tokens.clone(),
                                    it.gt_text.clone(),
                                ))
                            } else {
                                None
                            };
                            out.push((it.domain_id, r_feats, cached_opt));
                        }
                        out
                    }));
                }
                let mut merged = Vec::with_capacity(items.len());
                for h in handles {
                    merged.extend(h.join().expect("스템 추출 워커 패닉"));
                }
                merged
            })
        };

        let added = extracted.len();
        for (dom_id, r_feats, sample_opt) in extracted {
            if is_val {
                if let Some(smp) = sample_opt {
                    self.val_samples.push(smp);
                }
            } else {
                self.router_train_feats.push((dom_id, r_feats));
                if let Some(smp) = sample_opt {
                    self.train_samples.push(smp);
                }
            }
        }
        Ok(added)
    }

    /// 100% 순수 정수(`i64`/`i128`, 부동소수점 0회) 다중클래스 대마진 라우터 학습 및 바이어스 정밀 보정
    pub fn train_router_pure_int(
        &mut self,
        epochs: usize,
        hw_prior_offset_q20: i64,
    ) -> Result<(usize, usize), String> {
        let Some(ref mut moe) = self.model.moe else {
            return Err("SNI8 v4 MoE 모델이 아닙니다.".to_string());
        };
        let n = self.router_train_feats.len();
        if n == 0 {
            return Err("라우터 학습 특징이 비어 있습니다.".to_string());
        }
        let dim = moe.router_feat_dim;

        if epochs > 0 {
            // 순수 정수 Z-정규화 스케일 추정: 평균(mu_q20) 및 평균절대편차(mad_q20 >= 512)
            let mut sum_feat = vec![0i128; dim];
            let mut class_cnt = [0i64; SNI8_EXPERT_COUNT];
            for &(dom, ref x) in &self.router_train_feats {
                if (dom as usize) < SNI8_EXPERT_COUNT {
                    class_cnt[dom as usize] += 1;
                }
                for j in 0..dim.min(x.len()) {
                    sum_feat[j] += x[j] as i128;
                }
            }
            let mu_q20: Vec<i64> = sum_feat.iter().map(|&s| (s / (n as i128)) as i64).collect();

            let mut sum_abs_dev = vec![0i128; dim];
            for &(_, ref x) in &self.router_train_feats {
                for j in 0..dim.min(x.len()) {
                    sum_abs_dev[j] += ((x[j] - mu_q20[j]).abs()) as i128;
                }
            }
            let mad_q20: Vec<i64> = sum_abs_dev
                .iter()
                .map(|&s| ((s / (n as i128)) as i64).max(1024))
                .collect();

            // 클래스 균형 정수 배율 (Q10 기준: 1024 == 1.0)
            let max_c = (*class_cnt.iter().max().unwrap_or(&1)).max(1);
            let mut cls_w_q10 = [1024i64; SNI8_EXPERT_COUNT];
            for c in 0..SNI8_EXPERT_COUNT {
                cls_w_q10[c] = ((max_c * 1024) / class_cnt[c].max(1)).clamp(512, 2048);
            }

            // 정규화 좌표계 위의 Q20 정수 가중치 (`z_q12` 입력: `(x - mu) * 4096 / mad`)
            let mut z_samples: Vec<(usize, Vec<i32>)> = Vec::with_capacity(n);
            for &(dom, ref x) in &self.router_train_feats {
                let mut z = vec![0i32; dim];
                for j in 0..dim.min(x.len()) {
                    let v = (((x[j] - mu_q20[j]) as i128 * 4096) / (mad_q20[j] as i128))
                        .clamp(-32768, 32768) as i32;
                    z[j] = v;
                }
                z_samples.push((dom as usize, z));
            }

            // 기존 라우터 가중치를 정규화 좌표계 초기값으로 역변환하여 승계
            let mut w_norm_q16 = vec![vec![0i64; dim]; SNI8_EXPERT_COUNT];
            let mut b_norm_q28 = [0i64; SNI8_EXPERT_COUNT];
            for c in 0..SNI8_EXPERT_COUNT {
                let mut mu_dot: i128 = 0;
                for j in 0..dim {
                    let w_orig = moe.router_weights_q16[c][j] as i128;
                    mu_dot += w_orig * (mu_q20[j] as i128);
                    // w_orig * (x - mu) == w_norm * ((x - mu) * 4096 / mad) >> 8
                    w_norm_q16[c][j] = ((w_orig * (mad_q20[j] as i128)) >> 12) as i64;
                }
                b_norm_q28[c] = ((moe.router_bias_q36[c] as i128 + mu_dot) >> 8) as i64;
            }

            let mut order: Vec<usize> = (0..n).collect();
            let margin_q28: i64 = 1i64 << 28; // 정규화 로짓 마진 1.0

            for ep in 0..epochs {
                for i in (1..n).rev() {
                    let j = (self.rng.next_u64() as usize) % (i + 1);
                    order.swap(i, j);
                }
                let lr_num: i64 = (128 >> (ep / 4).min(4)).max(8);

                for chunk in order.chunks(128) {
                    let mut dw = vec![vec![0i64; dim]; SNI8_EXPERT_COUNT];
                    let mut db = [0i64; SNI8_EXPERT_COUNT];

                    for &idx in chunk {
                        let (tgt, ref z) = z_samples[idx];
                        if tgt >= SNI8_EXPERT_COUNT {
                            continue;
                        }
                        let mut scores = [0i64; SNI8_EXPERT_COUNT];
                        for c in 0..SNI8_EXPERT_COUNT {
                            let mut acc: i64 = b_norm_q28[c];
                            let wc = &w_norm_q16[c];
                            for j in 0..dim {
                                acc += (wc[j] * (z[j] as i64)) >> 0;
                            }
                            scores[c] = acc;
                        }
                        let mut rival = if tgt == 0 { 1 } else { 0 };
                        for c in 0..SNI8_EXPERT_COUNT {
                            if c != tgt && scores[c] > scores[rival] {
                                rival = c;
                            }
                        }
                        let gap = scores[tgt] - scores[rival];
                        if gap < margin_q28 {
                            let cw = cls_w_q10[tgt];
                            db[tgt] += cw << 12;
                            db[rival] -= cw << 12;
                            for j in 0..dim {
                                let step = (cw * (z[j] as i64)) >> 6;
                                dw[tgt][j] += step;
                                dw[rival][j] -= step;
                            }
                        }
                    }

                    let bsz = chunk.len().max(1) as i64;
                    for c in 0..SNI8_EXPERT_COUNT {
                        b_norm_q28[c] += (db[c] * lr_num) / (bsz * 64);
                        for j in 0..dim {
                            // 미세 L2 정수 감쇠(`w >> 11`) + 대마진 업데이트
                            let l2 = w_norm_q16[c][j] >> 11;
                            w_norm_q16[c][j] =
                                w_norm_q16[c][j] - l2 + (dw[c][j] * lr_num) / (bsz * 64);
                        }
                    }
                }
            }

            // 정규화 가중치를 다시 원본 Q20 입력 직결 `w_q16: i32` + `b_q36: i64`로 무손실 폴딩
            for c in 0..SNI8_EXPERT_COUNT {
                let mut mu_dot: i128 = 0;
                for j in 0..dim {
                    let w_orig = (((w_norm_q16[c][j] as i128) << 12) / (mad_q20[j] as i128))
                        .clamp(-((1i128 << 30) - 1), (1i128 << 30) - 1)
                        as i32;
                    moe.router_weights_q16[c][j] = w_orig;
                    mu_dot += (w_orig as i128) * (mu_q20[j] as i128);
                }
                moe.router_bias_q36[c] = (((b_norm_q28[c] as i128) << 8) - mu_dot)
                    .clamp(i64::MIN as i128 / 2, i64::MAX as i128 / 2)
                    as i64;
            }
        }

        // 손글씨 사전 오프셋 보정 (`hw_prior_offset_q20 << 16` == Q36 스케일)
        if hw_prior_offset_q20 != 0 {
            moe.router_bias_q36[2] = moe.router_bias_q36[2]
                .saturating_add(hw_prior_offset_q20.saturating_mul(65536));
        }

        let mut correct = 0usize;
        for &(dom, ref x) in &self.router_train_feats {
            let mut best_c = 0usize;
            let mut best_s = i128::MIN;
            for c in 0..SNI8_EXPERT_COUNT {
                let mut acc = moe.router_bias_q36[c] as i128;
                for j in 0..dim.min(x.len()) {
                    acc += (moe.router_weights_q16[c][j] as i128) * (x[j] as i128);
                }
                if acc > best_s {
                    best_s = acc;
                    best_c = c;
                }
            }
            if best_c == dom as usize {
                correct += 1;
            }
        }

        Ok((correct, n))
    }

    /// 사전 캐시된 `train_samples` 중 `expert_id` 도메인 샘플 전체를 16코어 병렬 미니배치로 심층 학습합니다.
    pub fn train_cached_expert_epoch_parallel(
        &mut self,
        expert_id: usize,
        batch_size: usize,
        lr_shift: u32,
        margin_q12: i32,
        layer_mask: u32,
    ) -> Result<Sni8EpochMetrics, String> {
        if expert_id >= self.model.expert_count() {
            return Err(format!("유효하지 않은 전문가 ID: {expert_id}"));
        }
        {
            let exp_tmp = self.model.expert(expert_id).clone();
            self.counters[expert_id].ensure_deep_allocated(&exp_tmp);
        }
        let mut indices: Vec<usize> = self
            .train_samples
            .iter()
            .enumerate()
            .filter_map(|(i, s)| {
                if s.domain_id as usize == expert_id && !s.target_tokens.is_empty() {
                    Some(i)
                } else {
                    None
                }
            })
            .collect();

        if indices.is_empty() {
            return Err(format!(
                "전문가 {expert_id}에 해당하는 캐시된 학습 샘플이 없습니다."
            ));
        }

        // 결정론적 SplitMix64 Fisher-Yates 셔플
        for i in (1..indices.len()).rev() {
            let j = (self.rng.next_u64() as usize) % (i + 1);
            indices.swap(i, j);
        }

        let eff_bsz = batch_size.clamp(4, 256);
        let eff_margin = if margin_q12 > 0 {
            margin_q12
        } else {
            DEFAULT_HINGE_MARGIN_Q12
        };
        let n_workers = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(8)
            .clamp(1, 16);

        let mut metrics = Sni8EpochMetrics {
            samples: indices.len(),
            total_loss_q12: 0,
            active_error_frames: 0,
            flipped_ctc: 0,
            flipped_ff2: 0,
            flipped_out: 0,
            flipped_pos: 0,
            flipped_ff1: 0,
            flipped_conv4: 0,
        };

        for batch_indices in indices.chunks(eff_bsz) {
            let merged_grad = {
                let model_ref = &self.model;
                let exp_ref = model_ref.expert(expert_id);
                let samples_ref = &self.train_samples;
                let sub_chunk = (batch_indices.len() + n_workers - 1) / n_workers.max(1);

                std::thread::scope(|s| {
                    let mut handles = Vec::new();
                    for worker_slice in batch_indices.chunks(sub_chunk.max(1)) {
                        handles.push(s.spawn(move || {
                            let mut local = ExpertGradAccum::new_for_expert(exp_ref, layer_mask);
                            let mut events_buf = Vec::with_capacity(64);
                            for &s_idx in worker_slice {
                                accumulate_single_sample_deep_grad(
                                    model_ref,
                                    expert_id,
                                    &samples_ref[s_idx],
                                    eff_margin,
                                    layer_mask,
                                    &mut events_buf,
                                    &mut local,
                                );
                            }
                            local
                        }));
                    }
                    let mut total = ExpertGradAccum::new_for_expert(exp_ref, layer_mask);
                    for h in handles {
                        let part = h.join().expect("심층 역전파 워커 패닉");
                        total.merge_from(&part);
                    }
                    total
                })
            };

            metrics.total_loss_q12 += merged_grad.loss_sum;
            metrics.active_error_frames += merged_grad.active_frames;
            self.total_steps += batch_indices.len() as u64;

            if merged_grad.active_frames == 0 {
                continue;
            }

            let mut rng_local = self.rng.clone();
            let mut cnt_local = self.counters[expert_id].clone();
            {
                let exp_mut = self.expert_mut(expert_id);

                if (layer_mask & LAYER_MASK_CTC_HEAD) != 0 {
                    metrics.flipped_ctc += apply_adaptive_hysteresis_i8(
                        &mut exp_mut.ctc_head.weight_i8,
                        &mut cnt_local.ctc_w_c_i4,
                        &merged_grad.ctc_w,
                        lr_shift,
                        &mut rng_local,
                    );
                    apply_ctc_bias_hysteresis(
                        &mut exp_mut.ctc_head.bias_q12,
                        &mut cnt_local.ctc_bias_c_i8,
                        &merged_grad.ctc_b,
                        lr_shift + 1,
                        &mut rng_local,
                    );
                }

                for b in 0..exp_mut.blocks.len() {
                    if (layer_mask & LAYER_MASK_FF2) != 0 {
                        metrics.flipped_ff2 += apply_adaptive_hysteresis_i8(
                            &mut exp_mut.blocks[b].ff2.weight_t_i8,
                            &mut cnt_local.blocks[b].ff2_w_c_i4,
                            &merged_grad.ff2_w[b],
                            lr_shift,
                            &mut rng_local,
                        );
                    }
                    if (layer_mask & LAYER_MASK_OUT_PROJ) != 0 {
                        metrics.flipped_out += apply_adaptive_hysteresis_i8(
                            &mut exp_mut.blocks[b].out_proj.weight_t_i8,
                            &mut cnt_local.blocks[b].out_w_c_i4,
                            &merged_grad.out_w[b],
                            lr_shift + 1,
                            &mut rng_local,
                        );
                    }
                    if (layer_mask & LAYER_MASK_POS_DWCONV) != 0 {
                        metrics.flipped_pos += apply_adaptive_hysteresis_i8(
                            &mut exp_mut.blocks[b].pos_dwconv.weight_k_major_i8,
                            &mut cnt_local.blocks[b].pos_w_c_i4,
                            &merged_grad.pos_w[b],
                            lr_shift + 1,
                            &mut rng_local,
                        );
                    }
                    if !merged_grad.ff1_w[b].is_empty() {
                        metrics.flipped_ff1 += apply_adaptive_hysteresis_i8(
                            &mut exp_mut.blocks[b].ff1.weight_t_i8,
                            &mut cnt_local.blocks[b].ff1_w_c_i4,
                            &merged_grad.ff1_w[b],
                            lr_shift + 1,
                            &mut rng_local,
                        );
                    }
                }

                if (layer_mask & LAYER_MASK_CONV4) != 0 {
                    metrics.flipped_conv4 += apply_adaptive_hysteresis_i8(
                        &mut exp_mut.conv4.weight_scatter_i8,
                        &mut cnt_local.conv4_w_c_i4,
                        &merged_grad.conv4_w,
                        lr_shift + 1,
                        &mut rng_local,
                    );
                }
            }
            self.counters[expert_id] = cnt_local;
            self.rng = rng_local;
        }

        Ok(metrics)
    }

    /// 사전 캐시된 `val_samples`(1,890개 미노출 검증 라인) 전체를 16코어 병렬 평가하여 정확한 `1-CER`을 산출합니다.
    pub fn evaluate_cached_val_parallel(&self, routed: bool) -> Result<Sni8ValMetrics, String> {
        let n = self.val_samples.len();
        if n == 0 {
            return Err("캐시된 검증 샘플이 없습니다.".to_string());
        }
        let model_ref = &self.model;
        let samples_ref = &self.val_samples;
        let n_workers = std::thread::available_parallelism()
            .map(|w| w.get())
            .unwrap_or(8)
            .clamp(1, 16);
        let chunk_sz = (n + n_workers - 1) / n_workers.max(1);

        let rows: Vec<(usize, usize, usize, usize, bool)> = std::thread::scope(|s| {
            let mut handles = Vec::new();
            for chunk in samples_ref.chunks(chunk_sz.max(1)) {
                handles.push(s.spawn(move || {
                    let mut out = Vec::with_capacity(chunk.len());
                    for smp in chunk {
                        let s3 = smp.unpack_s3();
                        let dom = (smp.domain_id as usize).min(SNI8_EXPERT_COUNT - 1);

                        // Top-1 순수 라우터 일치 여부 측정
                        let r_top1 = if let Some(ref moe) = model_ref.moe {
                            let mut best_c = 0usize;
                            let mut best_sc = i128::MIN;
                            let fdim = moe.router_feat_dim.min(smp.router_feats_q20.len());
                            for c in 0..SNI8_EXPERT_COUNT {
                                let mut acc = moe.router_bias_q36[c] as i128;
                                for j in 0..fdim {
                                    acc += (moe.router_weights_q16[c][j] as i128)
                                        * (smp.router_feats_q20[j] as i128);
                                }
                                if acc > best_sc {
                                    best_sc = acc;
                                    best_c = c;
                                }
                            }
                            best_c
                        } else {
                            0
                        };

                        let rec = if routed {
                            model_ref.recognize_from_stem_q12(
                                &s3,
                                smp.h3 as usize,
                                smp.w3 as usize,
                                &smp.router_feats_q20,
                                smp.stem_spikes,
                                smp.stem_neurons,
                            )
                        } else {
                            model_ref.recognize_from_stem_forced_expert_q12(
                                dom,
                                &s3,
                                smp.h3 as usize,
                                smp.w3 as usize,
                                smp.stem_spikes,
                                smp.stem_neurons,
                            )
                        };

                        let gt_trim = smp.gt_text.trim();
                        let pred_trim = rec.decode.text.trim();
                        let chars = gt_trim.chars().count().max(1);
                        let edits = unicode_levenshtein(pred_trim, gt_trim);
                        out.push((dom, chars, edits, rec.expert_id, r_top1 == dom));
                    }
                    out
                }));
            }
            let mut all = Vec::with_capacity(n);
            for h in handles {
                all.extend(h.join().expect("검증 평가 워커 패닉"));
            }
            all
        });

        let mut vm = Sni8ValMetrics {
            val_lines: n,
            total_chars: 0,
            total_edits: 0,
            domain_chars: [0; SNI8_EXPERT_COUNT],
            domain_edits: [0; SNI8_EXPERT_COUNT],
            router_correct: 0,
            expert_histogram: [0; SNI8_EXPERT_COUNT],
        };

        for (dom, c, e, exp_id, r_ok) in rows {
            vm.total_chars += c;
            vm.total_edits += e;
            vm.domain_chars[dom] += c;
            vm.domain_edits[dom] += e;
            if r_ok {
                vm.router_correct += 1;
            }
            if exp_id < SNI8_EXPERT_COUNT {
                vm.expert_histogram[exp_id] += 1;
            }
        }
        Ok(vm)
    }

    /// 단일 텍스트 라인과 목표 자모 토큰열에 대해 순수 정수 Tropical Viterbi 대마진 각인 수행 (기존 단일 라인 API 호환)
    pub fn train_line_step(
        &mut self,
        pixels: &[u8],
        width: usize,
        height: usize,
        target_tokens: &[usize],
        forced_expert: i32,
        step_shift: u32,
    ) -> Result<Sni8LineStepMetrics, String> {
        let (ink_u8, in_h, in_w) = self.model.preprocess_for_model(pixels, width, height);
        let route = forced_expert < 0;
        let mut feat = self.model.forward_routed_features_with_steps_int(
            &ink_u8,
            in_h,
            in_w,
            self.model.time_steps,
            route,
        );
        if forced_expert >= 0 && (forced_expert as usize) < self.model.expert_count() {
            let target_eid = forced_expert as usize;
            if target_eid != feat.expert_id {
                feat = self.forward_specific_expert(&ink_u8, in_h, in_w, target_eid);
            }
        }

        let expert_id = feat.expert_id;
        let seq_len = feat.seq_len;
        let vocab = self.model.vocab_size;
        let in_d = self.model.d_model;

        let logits_q12 = self.model.linear_expert_ctc_head_q12(
            expert_id,
            &feat.spike_counts,
            feat.active_steps,
            seq_len,
        );
        let decoded = decode_ctc_syllable_rescored_q12(&logits_q12, seq_len, vocab);

        let mut sig_logits = vec![0i32; seq_len * vocab];
        let Some((loss_q12, active_error_frames)) = sequence_tropical_margin_signal(
            &logits_q12,
            seq_len,
            vocab,
            target_tokens,
            DEFAULT_HINGE_MARGIN_Q12,
            &mut sig_logits,
        ) else {
            return Ok(Sni8LineStepMetrics {
                loss_q12: 0,
                active_error_frames: 0,
                flipped_synapses: 0,
                expert_id,
                seq_len,
                decoded_text: decoded.text,
            });
        };

        if active_error_frames == 0 {
            self.total_steps += 1;
            return Ok(Sni8LineStepMetrics {
                loss_q12: 0,
                active_error_frames: 0,
                flipped_synapses: 0,
                expert_id,
                seq_len,
                decoded_text: decoded.text,
            });
        }

        let mut grad_w = vec![0i32; vocab * in_d];
        let mut grad_b = vec![0i32; vocab];
        for l in 0..seq_len {
            let s_row = &sig_logits[l * vocab..(l + 1) * vocab];
            let x_row = &feat.spike_counts[l * in_d..(l + 1) * in_d];
            for v in 0..vocab {
                let sv = s_row[v];
                if sv == 0 {
                    continue;
                }
                grad_b[v] += sv;
                let gw = &mut grad_w[v * in_d..(v + 1) * in_d];
                for id in 0..in_d {
                    let cnt = x_row[id] as i32;
                    if cnt != 0 {
                        gw[id] += sv * cnt;
                    }
                }
            }
        }

        let shift = step_shift.clamp(1, 24);
        let mask = (1u64 << shift) - 1;
        let mut flipped = 0usize;

        let mut rng_local = self.rng.clone();
        let mut cnt_local = self.counters[expert_id].clone();
        {
            let exp_mut = self.expert_mut(expert_id);
            let ctc = &mut exp_mut.ctc_head;

            for idx in 0..ctc.weight_i8.len() {
                let sig = grad_w[idx];
                if sig == 0 {
                    continue;
                }
                let sign: i32 = if sig > 0 { 1 } else { -1 };
                let mag = (sig as i64).unsigned_abs();
                let quot = (mag >> shift) as i32;
                let rem = mag & mask;
                let pulse = quot + i32::from(rem > 0 && (rng_local.next_u64() & mask) < rem);
                if pulse == 0 {
                    continue;
                }

                let next_c = (cnt_local.ctc_w_c_i4.get(idx) as i32) + sign * pulse;
                if next_c >= HYSTERESIS_FLIP_POS as i32 {
                    let steps = (next_c / 7).min(3) as i16;
                    let old_w = ctc.weight_i8[idx];
                    let new_w = ((old_w as i16) + steps).clamp(-127, 127) as i8;
                    if new_w != old_w {
                        ctc.weight_i8[idx] = new_w;
                        flipped += 1;
                    }
                    cnt_local.ctc_w_c_i4.set(idx, (next_c % 7) as i8);
                } else if next_c <= HYSTERESIS_FLIP_NEG as i32 {
                    let steps = ((-next_c) / 7).min(3) as i16;
                    let old_w = ctc.weight_i8[idx];
                    let new_w = ((old_w as i16) - steps).clamp(-127, 127) as i8;
                    if new_w != old_w {
                        ctc.weight_i8[idx] = new_w;
                        flipped += 1;
                    }
                    cnt_local.ctc_w_c_i4.set(idx, -(((-next_c) % 7) as i8));
                } else {
                    cnt_local.ctc_w_c_i4.set(idx, next_c as i8);
                }
            }

            apply_ctc_bias_hysteresis(
                &mut ctc.bias_q12,
                &mut cnt_local.ctc_bias_c_i8,
                &grad_b,
                shift,
                &mut rng_local,
            );
        }
        self.counters[expert_id] = cnt_local;
        self.rng = rng_local;
        self.total_steps += 1;

        Ok(Sni8LineStepMetrics {
            loss_q12,
            active_error_frames,
            flipped_synapses: flipped,
            expert_id,
            seq_len,
            decoded_text: decoded.text,
        })
    }

    fn forward_specific_expert(
        &mut self,
        ink_u8: &[u8],
        in_h: usize,
        in_w: usize,
        expert_id: usize,
    ) -> synapse_snn_ocr::snn_zero_fp32::RoutedIntLineFeatures {
        if let Some(ref mut moe) = self.model.moe {
            let saved = moe.router_bias_q36;
            for i in 0..SNI8_EXPERT_COUNT {
                moe.router_bias_q36[i] = if i == expert_id {
                    i64::MAX / 4
                } else {
                    i64::MIN / 4
                };
            }
            let out = self.model.forward_routed_features_with_steps_int(
                ink_u8,
                in_h,
                in_w,
                self.model.time_steps,
                true,
            );
            if let Some(ref mut moe_restore) = self.model.moe {
                moe_restore.router_bias_q36 = saved;
            }
            out
        } else {
            self.model.forward_routed_features_with_steps_int(
                ink_u8,
                in_h,
                in_w,
                self.model.time_steps,
                false,
            )
        }
    }

    /// 변환·양자화 0초: 현재 메모리 위의 `ZeroFp32SnnModel`을 그대로 표준 `SNI8` `.snnbin`으로 무손실 직렬화
    pub fn save_sni8_to_file(&self, path: &str) -> Result<usize, String> {
        let m = &self.model;
        let mut buf = Vec::with_capacity(m.memory_footprint_bytes() + 1024);
        buf.extend_from_slice(SNI8_MAGIC);
        for u in [
            m.format_version,
            m.vocab_size as u32,
            m.time_steps as u32,
            m.c1 as u32,
            m.c2 as u32,
            m.c3 as u32,
            m.d_model as u32,
            m.num_heads as u32,
            m.num_blocks as u32,
            m.stem_leak_q12 as u32,
            m.attn_scale_q14,
        ] {
            buf.extend_from_slice(&u.to_le_bytes());
        }

        let push_i8 = |dst: &mut Vec<u8>, s: &[i8]| {
            dst.extend(s.iter().map(|&v| v as u8));
        };
        let push_i32 = |dst: &mut Vec<u8>, s: &[i32]| {
            for &v in s {
                dst.extend_from_slice(&v.to_le_bytes());
            }
        };
        let push_u32 = |dst: &mut Vec<u8>, s: &[u32]| {
            for &v in s {
                dst.extend_from_slice(&v.to_le_bytes());
            }
        };

        push_i8(&mut buf, &m.conv1.weight_i8);
        push_i32(&mut buf, &m.conv1.bias_i32);
        push_i32(&mut buf, &m.conv1.theta_i32);

        for sc in [&m.conv2, &m.conv3] {
            push_i8(&mut buf, &sc.weight_scatter_i8);
            push_i32(&mut buf, &sc.bias_i32);
            push_i32(&mut buf, &sc.theta_i32);
        }

        let write_exp = |dst: &mut Vec<u8>, exp: &IntSnnExpert| {
            push_i8(dst, &exp.conv4.weight_scatter_i8);
            push_i32(dst, &exp.conv4.bias_i32);
            push_i32(dst, &exp.conv4.theta_i32);
            if let Some(ref vb) = exp.vband_proj {
                push_i8(dst, &vb.weight_t_i8);
                push_u32(dst, &vb.unit_q20);
                push_i32(dst, &vb.bias_q12);
            }

            for blk in &exp.blocks {
                push_i32(dst, &blk.pos_dwconv.in_theta_q12);
                push_i8(dst, &blk.pos_dwconv.weight_k_major_i8);
                push_u32(dst, &blk.pos_dwconv.unit_q20);
                push_i32(dst, &blk.pos_dwconv.bias_q12);

                push_i32(dst, &blk.in_theta_q12);
                for pr in [&blk.q_proj, &blk.k_proj, &blk.v_proj] {
                    push_i8(dst, &pr.weight_t_i8);
                    push_i32(dst, &pr.bias_i32);
                    push_i32(dst, &pr.theta_i32);
                }
                push_i32(dst, &blk.attn_theta_q14);

                push_i8(dst, &blk.out_proj.weight_t_i8);
                push_u32(dst, &blk.out_proj.unit_q20);
                push_i32(dst, &blk.out_proj.bias_q12);

                push_i32(dst, &blk.ff_in_theta_q12);

                push_i8(dst, &blk.ff1.weight_t_i8);
                push_i32(dst, &blk.ff1.bias_i32);
                push_i32(dst, &blk.ff1.theta_i32);

                push_i8(dst, &blk.ff2.weight_t_i8);
                push_u32(dst, &blk.ff2.unit_q20);
                push_i32(dst, &blk.ff2.bias_q12);
            }

            push_i32(dst, &exp.head_theta_q12);
            push_i8(dst, &exp.ctc_head.weight_i8);
            push_u32(dst, &exp.ctc_head.unit_q20);
            push_i32(dst, &exp.ctc_head.bias_q12);
        };

        if matches!(m.format_version, SNI8_VERSION_V4 | SNI8_VERSION_V6) {
            let moe = m.moe.as_ref().ok_or("SNI8 MoE 구조가 없습니다.")?;
            if m.format_version == SNI8_VERSION_V6 {
                buf.extend_from_slice(&(moe.shared_gate_q8 as u32).to_le_bytes());
            }
            buf.extend_from_slice(&(moe.router_feat_dim as u32).to_le_bytes());
            for eid in 0..SNI8_EXPERT_COUNT {
                push_i32(&mut buf, &moe.router_weights_q16[eid]);
                buf.extend_from_slice(&moe.router_bias_q36[eid].to_le_bytes());
            }
            if m.format_version == SNI8_VERSION_V6 {
                let sh = moe.shared_expert.as_ref().ok_or("SNI8 v6 공유 전문가가 없습니다.")?;
                buf.extend_from_slice(&(sh.leak_q12 as u32).to_le_bytes());
                write_exp(&mut buf, sh);
            }
            for eid in 0..SNI8_EXPERT_COUNT {
                let exp = m.expert(eid);
                buf.extend_from_slice(&(exp.leak_q12 as u32).to_le_bytes());
                write_exp(&mut buf, exp);
            }
        } else {
            write_exp(&mut buf, &m.primary);
        }

        let mut f = File::create(path).map_err(|e| format!("SNI8 저장 실패({path}): {e}"))?;
        f.write_all(&buf)
            .map_err(|e| format!("SNI8 기록 실패: {e}"))?;
        Ok(buf.len())
    }
}

/// 발화 평균 편향 드리프트 보정(`E[ΔW * x] == 0`)이 결합된 CTC Readout(`[vocab * d]`) 4비트 히스테리시스 전이
fn apply_drift_compensated_ctc_hysteresis(
    weights: &mut [i8],
    bias_q12: &mut [i32],
    unit_q20: &[u32],
    mean_spike_q12: &[u32],
    counters: &mut PackedNibbleCounters,
    grad: &[i32],
    d: usize,
    denom_mult: u32,
    rng: &mut SplitMix64Rng,
) -> usize {
    let mut max_abs: u64 = 0;
    for &g in grad {
        let a = g.unsigned_abs() as u64;
        if a > max_abs {
            max_abs = a;
        }
    }
    if max_abs == 0 {
        return 0;
    }
    let denom = (max_abs.saturating_mul((denom_mult.max(1)) as u64)).max(256);
    let vocab = bias_q12.len();
    let mut flipped = 0usize;

    // v = 1..vocab (BLANK_ID = 0 은 게이지 고정)
    for v in 1..vocab {
        let u_v = unit_q20[v] as i64;
        let row_off = v * d;
        for c in 0..d {
            let idx = row_off + c;
            let g = grad[idx];
            if g == 0 {
                continue;
            }
            let mag = g.unsigned_abs() as u64;
            if mag * 8 < max_abs {
                continue;
            }
            let sign: i32 = if g > 0 { 1 } else { -1 };
            let quot = (mag / denom) as i32;
            let rem = mag % denom;
            let pulse = (quot + i32::from(rem > 0 && (rng.next_u64() % denom) < rem)).min(2);
            if pulse == 0 {
                continue;
            }

            let next_c = (counters.get(idx) as i32) + sign * pulse;
            let mut dw: i32 = 0;
            if next_c >= HYSTERESIS_FLIP_POS as i32 {
                let old_w = weights[idx];
                if old_w < 127 {
                    weights[idx] = old_w + 1;
                    dw = 1;
                    flipped += 1;
                }
                counters.set(idx, 0);
            } else if next_c <= HYSTERESIS_FLIP_NEG as i32 {
                let old_w = weights[idx];
                if old_w > -127 {
                    weights[idx] = old_w - 1;
                    dw = -1;
                    flipped += 1;
                }
                counters.set(idx, 0);
            } else {
                counters.set(idx, next_c as i8);
            }

            if dw != 0 && c < mean_spike_q12.len() {
                let drift_q12 =
                    round_shr_i64((dw as i64) * (mean_spike_q12[c] as i64) * u_v, 20);
                bias_q12[v] = bias_q12[v].saturating_sub(drift_q12);
            }
        }
    }
    flipped
}

/// 발화 평균 편향 드리프트 보정(`E[ΔW * ff1_s] == 0`)이 결합된 FF2(`[d_ff * d]`) 4비트 히스테리시스 전이
fn apply_drift_compensated_ff2_hysteresis(
    weights_t: &mut [i8],
    bias_q12: &mut [i32],
    unit_q20: &[u32],
    mean_ff1_q12: &[u32],
    counters: &mut PackedNibbleCounters,
    grad: &[i32],
    d: usize,
    denom_mult: u32,
    rng: &mut SplitMix64Rng,
) -> usize {
    if grad.is_empty() || d == 0 {
        return 0;
    }
    let mut max_abs: u64 = 0;
    for &g in grad {
        let a = g.unsigned_abs() as u64;
        if a > max_abs {
            max_abs = a;
        }
    }
    if max_abs == 0 {
        return 0;
    }
    let denom = (max_abs.saturating_mul((denom_mult.max(1)) as u64)).max(512);
    let d_ff = weights_t.len() / d;
    let mut flipped = 0usize;

    for hid in 0..d_ff {
        let rate_q12 = mean_ff1_q12.get(hid).copied().unwrap_or(0) as i64;
        let row_off = hid * d;
        for c in 0..d {
            let idx = row_off + c;
            let g = grad[idx];
            if g == 0 {
                continue;
            }
            let mag = g.unsigned_abs() as u64;
            if mag * 8 < max_abs {
                continue;
            }
            let sign: i32 = if g > 0 { 1 } else { -1 };
            let quot = (mag / denom) as i32;
            let rem = mag % denom;
            let pulse = (quot + i32::from(rem > 0 && (rng.next_u64() % denom) < rem)).min(2);
            if pulse == 0 {
                continue;
            }

            let next_c = (counters.get(idx) as i32) + sign * pulse;
            let mut dw: i32 = 0;
            if next_c >= HYSTERESIS_FLIP_POS as i32 {
                let old_w = weights_t[idx];
                if old_w < 127 {
                    weights_t[idx] = old_w + 1;
                    dw = 1;
                    flipped += 1;
                }
                counters.set(idx, 0);
            } else if next_c <= HYSTERESIS_FLIP_NEG as i32 {
                let old_w = weights_t[idx];
                if old_w > -127 {
                    weights_t[idx] = old_w - 1;
                    dw = -1;
                    flipped += 1;
                }
                counters.set(idx, 0);
            } else {
                counters.set(idx, next_c as i8);
            }

            if dw != 0 && rate_q12 > 0 {
                let drift_q12 =
                    round_shr_i64((dw as i64) * rate_q12 * (unit_q20[c] as i64), 20);
                bias_q12[c] = bias_q12[c].saturating_sub(drift_q12);
            }
        }
    }
    flipped
}

fn apply_ctc_bias_hysteresis(
    bias_q12: &mut [i32],
    counters_i8: &mut [i8],
    grad_b: &[i32],
    lr_shift: u32,
    rng: &mut SplitMix64Rng,
) {
    let mut sum_abs: u64 = 0;
    let mut nz: u64 = 0;
    for &g in grad_b {
        if g != 0 {
            sum_abs = sum_abs.saturating_add(g.unsigned_abs() as u64);
            nz += 1;
        }
    }
    if nz == 0 || sum_abs == 0 {
        return;
    }
    let mean_abs = (sum_abs / nz).max(1);
    let log2_mean = (63u32.saturating_sub(mean_abs.leading_zeros())).min(24);
    let eff_shift = (log2_mean + lr_shift).clamp(1, 28);
    let mask = (1u64 << eff_shift) - 1;

    for v in 0..bias_q12.len().min(grad_b.len()) {
        let sb = grad_b[v];
        if sb == 0 {
            continue;
        }
        let sign: i32 = if sb > 0 { 1 } else { -1 };
        let mag = sb.unsigned_abs() as u64;
        let pulse =
            (((mag >> eff_shift) as i32) + i32::from((mag & mask) > 0 && (rng.next_u64() & mask) < (mag & mask)))
                .min(3);
        if pulse == 0 {
            continue;
        }
        let next_bc = (counters_i8[v] as i32) + sign * pulse;
        let step_q12 = if v == 0 { 16 } else { 32 };
        if next_bc >= 7 {
            bias_q12[v] = bias_q12[v].saturating_add(step_q12);
            counters_i8[v] = 0;
        } else if next_bc <= -7 {
            bias_q12[v] = bias_q12[v].saturating_sub(step_q12);
            counters_i8[v] = 0;
        } else {
            counters_i8[v] = next_bc as i8;
        }
    }
}

/// 단일 캐시 샘플에 대한 심층 순전파 테이프 기록 + 이벤트 구동 희소 정수 역전파
fn accumulate_single_sample_deep_grad(
    model: &ZeroFp32SnnModel,
    expert_id: usize,
    sample: &CachedStemSample,
    margin_q12: i32,
    layer_mask: u32,
    events_buf: &mut Vec<FrameMarginEvent>,
    accum: &mut ExpertGradAccum,
) {
    let s3 = sample.unpack_s3();
    let h3 = sample.h3 as usize;
    let w3 = sample.w3 as usize;
    let active_steps = model.time_steps;
    let d = model.d_model;
    let vocab = model.vocab_size;
    let expert = model.expert(expert_id);
    let leak_q12 = expert.leak_q12;
    let need_conv4_v = (layer_mask & LAYER_MASK_CONV4) != 0;

    // 1. Conv4 순전파 (+ 선택적 막전위 테이프)
    let (s4, s4_v_pre, h4, w4) =
        forward_conv4_with_tape(&expert.conv4, &s3, h3, w3, active_steps, leak_q12, need_conv4_v);

    let seq_len = w4;
    let mut x_q12 = project_s4_to_x_q12(expert, &s4, h4, w4, d, active_steps);

    // 2. 5개 SDSA 블록 순전파 + 희소 이진 스파이크 테이프 기록
    let n_blk = expert.blocks.len();
    let head_dim = d / model.num_heads;
    let seq_i32 = seq_len.max(1) as i32;
    let mut acc_c = vec![0i32; d];
    let mut scaled_theta = vec![0i32; d];
    let mut kv = vec![0u32; head_dim * head_dim];
    let mut acc = vec![0u32; head_dim];
    let mut attn_mem = vec![0i32; seq_len * d];

    let mut tape_pos_in: Vec<Vec<Vec<u8>>> = Vec::with_capacity(n_blk);
    let mut tape_attn_s: Vec<Vec<Vec<u8>>> = Vec::with_capacity(n_blk);
    let mut tape_ff_in: Vec<Vec<Vec<u8>>> = Vec::with_capacity(n_blk);
    let mut tape_ff1_s: Vec<Vec<Vec<u8>>> = Vec::with_capacity(n_blk);
    let mut tape_ff1_v: Vec<Vec<Vec<i32>>> = Vec::with_capacity(n_blk);

    for (bi, blk) in expert.blocks.iter().enumerate() {
        let (s_pos_in, _) = forward_lif_seq_with_tape(
            &x_q12,
            seq_len,
            d,
            leak_q12,
            &blk.pos_dwconv.in_theta_q12,
            false,
        );

        for t in 0..active_steps {
            let inp_t = &s_pos_in[t];
            let x_t = &mut x_q12[t];
            for l in 0..seq_len {
                acc_c.fill(0);
                for k in 0..5usize {
                    let il_i = l as isize + k as isize - 2;
                    if il_i >= 0 && (il_i as usize) < seq_len {
                        let src_l = &inp_t[(il_i as usize) * d..((il_i as usize) + 1) * d];
                        let w_k = &blk.pos_dwconv.weight_k_major_i8[k * d..(k + 1) * d];
                        for c in 0..d {
                            if src_l[c] != 0 {
                                acc_c[c] += w_k[c] as i32;
                            }
                        }
                    }
                }
                let dst_l = &mut x_t[l * d..(l + 1) * d];
                for c in 0..d {
                    let delta = if acc_c[c] != 0 {
                        round_shr_i64((acc_c[c] as i64) * (blk.pos_dwconv.unit_q20[c] as i64), 8)
                    } else {
                        0
                    };
                    dst_l[c] += blk.pos_dwconv.bias_q12[c] + delta;
                }
            }
        }

        let (s_in, _) =
            forward_lif_seq_with_tape(&x_q12, seq_len, d, leak_q12, &blk.in_theta_q12, false);
        let (q_s, _) = forward_spike_linear_with_tape(&blk.q_proj, &s_in, seq_len, leak_q12, false);
        let (k_s, _) = forward_spike_linear_with_tape(&blk.k_proj, &s_in, seq_len, leak_q12, false);
        let (v_s, _) = forward_spike_linear_with_tape(&blk.v_proj, &s_in, seq_len, leak_q12, false);

        attn_mem.fill(0);
        let mut attn_s = Vec::with_capacity(active_steps);
        for c in 0..d {
            scaled_theta[c] = blk.attn_theta_q14[c].saturating_mul(seq_i32).max(1);
        }
        for t in 0..active_steps {
            let qt = &q_s[t];
            let kt = &k_s[t];
            let vt = &v_s[t];
            let mut step_spikes = vec![0u8; seq_len * d];

            for h_idx in 0..model.num_heads {
                let h_off = h_idx * head_dim;
                kv.fill(0);
                for j in 0..seq_len {
                    let kj = &kt[j * d + h_off..j * d + h_off + head_dim];
                    let vj = &vt[j * d + h_off..j * d + h_off + head_dim];
                    for d1 in 0..head_dim {
                        if kj[d1] != 0 {
                            let row = &mut kv[d1 * head_dim..(d1 + 1) * head_dim];
                            for d2 in 0..head_dim {
                                row[d2] += vj[d2] as u32;
                            }
                        }
                    }
                }
                for i in 0..seq_len {
                    let qi = &qt[i * d + h_off..i * d + h_off + head_dim];
                    acc.fill(0);
                    for d1 in 0..head_dim {
                        if qi[d1] != 0 {
                            let row = &kv[d1 * head_dim..(d1 + 1) * head_dim];
                            for d2 in 0..head_dim {
                                acc[d2] += row[d2];
                            }
                        }
                    }
                    let base_idx = i * d + h_off;
                    for d2 in 0..head_dim {
                        let idx = base_idx + d2;
                        let cur = (acc[d2] as i64 * model.attn_scale_q14 as i64)
                            .min(i32::MAX as i64 / 2) as i32;
                        let v = mul_leak_q12(attn_mem[idx], leak_q12).saturating_add(cur);
                        let th = scaled_theta[h_off + d2];
                        if v >= th {
                            step_spikes[idx] = 1;
                            attn_mem[idx] = v - th;
                        } else {
                            attn_mem[idx] = v;
                        }
                    }
                }
            }
            attn_s.push(step_spikes);
        }

        residual_linear_add_inplace(&blk.out_proj, &attn_s, seq_len, &mut x_q12);

        let need_ff1_v = (layer_mask & LAYER_MASK_FF1) != 0 && bi + 2 >= n_blk;
        let (s_ff_in, _) =
            forward_lif_seq_with_tape(&x_q12, seq_len, d, leak_q12, &blk.ff_in_theta_q12, false);
        let (ff1_s, ff1_v) =
            forward_spike_linear_with_tape(&blk.ff1, &s_ff_in, seq_len, leak_q12, need_ff1_v);

        residual_linear_add_inplace(&blk.ff2, &ff1_s, seq_len, &mut x_q12);

        tape_pos_in.push(if (layer_mask & LAYER_MASK_POS_DWCONV) != 0 {
            s_pos_in
        } else {
            Vec::new()
        });
        tape_attn_s.push(if (layer_mask & LAYER_MASK_OUT_PROJ) != 0 {
            attn_s
        } else {
            Vec::new()
        });
        tape_ff_in.push(if need_ff1_v { s_ff_in } else { Vec::new() });
        tape_ff1_s.push(if (layer_mask & LAYER_MASK_FF2) != 0 {
            ff1_s
        } else {
            Vec::new()
        });
        tape_ff1_v.push(ff1_v);
    }

    // 3. Head LIF + CTC Readout
    let need_deep = (layer_mask & !LAYER_MASK_CTC_HEAD) != 0;
    let (s_out, head_v_pre) = forward_lif_seq_with_tape(
        &x_q12,
        seq_len,
        d,
        leak_q12,
        &expert.head_theta_q12,
        need_deep,
    );

    let mut spike_counts = vec![0u8; seq_len * d];
    for t in 0..active_steps {
        let st = &s_out[t];
        for idx in 0..(seq_len * d) {
            spike_counts[idx] += st[idx];
        }
    }

    let logits_q12 =
        model.linear_expert_ctc_head_q12(expert_id, &spike_counts, active_steps, seq_len);

    // 4. CTC 경계 인지형 Tropical Viterbi 대마진 오차 이벤트 산출
    let Some(loss_q12) = sequence_tropical_margin_events_ctc_aware(
        &logits_q12,
        seq_len,
        vocab,
        &sample.target_tokens,
        margin_q12,
        events_buf,
    ) else {
        return;
    };

    accum.loss_sum += loss_q12;
    accum.active_frames += events_buf.len();
    if events_buf.is_empty() {
        return;
    }

    // 5. 활성 오차 프레임 전용 희소 정수 역전파
    let mut err_s_out = vec![0i32; d];
    let mut dx_t = vec![vec![0i32; d]; active_steps];
    let mut ds4_cell = vec![0i32; d];

    for ev in events_buf.iter() {
        let l = ev.frame as usize;
        let pos_id = ev.pos_id as usize;
        let neg_id = ev.neg_id as usize;
        let p_imp = ev.pos_impulse as i32;
        let n_imp = ev.neg_impulse as i32;

        // 5-A. CTC Head 기울기 누적
        if (layer_mask & LAYER_MASK_CTC_HEAD) != 0 {
            accum.ctc_b[pos_id] += p_imp;
            accum.ctc_b[neg_id] += n_imp;
            let cnt_l = &spike_counts[l * d..(l + 1) * d];
            let gw_pos = &mut accum.ctc_w[pos_id * d..(pos_id + 1) * d];
            for c in 0..d {
                let sc = cnt_l[c] as i32;
                if sc != 0 {
                    gw_pos[c] += p_imp * sc;
                }
            }
            let gw_neg = &mut accum.ctc_w[neg_id * d..(neg_id + 1) * d];
            for c in 0..d {
                let sc = cnt_l[c] as i32;
                if sc != 0 {
                    gw_neg[c] += n_imp * sc;
                }
            }
        }

        if !need_deep {
            continue;
        }

        // 5-B. CTC -> Head LIF 역전파 (`unit_q20` 전치 스케일 정확히 반영)
        let u_pos = ((expert.ctc_head.unit_q20[pos_id] + 128) >> 8) as i64;
        let u_neg = ((expert.ctc_head.unit_q20[neg_id] + 128) >> 8) as i64;
        let w_pos = &expert.ctc_head.weight_i8[pos_id * d..(pos_id + 1) * d];
        let w_neg = &expert.ctc_head.weight_i8[neg_id * d..(neg_id + 1) * d];
        for c in 0..d {
            let term = (p_imp as i64) * (w_pos[c] as i64) * u_pos
                + (n_imp as i64) * (w_neg[c] as i64) * u_neg;
            err_s_out[c] = (term >> 8) as i32;
        }

        // 시간축(T=4) 정수 Surrogate BPTT
        let mut dv_next = vec![0i32; d];
        for t in (0..active_steps).rev() {
            let vp_l = &head_v_pre[t][l * d..(l + 1) * d];
            let sp_l = &s_out[t][l * d..(l + 1) * d];
            let dst = &mut dx_t[t];
            for c in 0..d {
                let th = expert.head_theta_q12[c].max(1);
                let diff = (vp_l[c] - th).abs();
                let sg_q2 = if diff <= (th >> 1) {
                    4
                } else if diff <= th {
                    2
                } else if diff <= th.saturating_mul(2) {
                    1
                } else {
                    0
                };
                let leak_back = if sp_l[c] == 0 {
                    mul_leak_q12(dv_next[c], leak_q12)
                } else {
                    0
                };
                let val = ((err_s_out[c] * sg_q2) >> 2).saturating_add(leak_back);
                dst[c] = val;
                dv_next[c] = val;
            }
        }

        // 5-C. 잔차 하이웨이 직결 블록(`ff2`, `out_proj`, `pos_dwconv`, `ff1`) 역전파
        for b in 0..n_blk {
            let blk = &expert.blocks[b];
            let d_ff = blk.ff1.out_d;

            if (layer_mask & LAYER_MASK_FF2) != 0 {
                let gw_ff2 = &mut accum.ff2_w[b];
                for t in 0..active_steps {
                    let dx = &dx_t[t];
                    let ff1_l = &tape_ff1_s[b][t][l * d_ff..(l + 1) * d_ff];
                    for hid in 0..d_ff {
                        if ff1_l[hid] != 0 {
                            add_slice_i32(&mut gw_ff2[hid * d..(hid + 1) * d], dx);
                        }
                    }
                }
            }

            if !accum.ff1_w[b].is_empty() {
                let gw_ff1 = &mut accum.ff1_w[b];
                for t in 0..active_steps {
                    let s_in_l = &tape_ff_in[b][t][l * d..(l + 1) * d];
                    if s_in_l.iter().all(|&v| v == 0) {
                        continue;
                    }
                    let dx = &dx_t[t];
                    let vp_ff1 = &tape_ff1_v[b][t][l * d_ff..(l + 1) * d_ff];
                    let mut e_ff1 = vec![0i32; d_ff];
                    let mut any_e = false;
                    for hid in 0..d_ff {
                        let th = blk.ff1.theta_i32[hid].max(1);
                        if (vp_ff1[hid] - th).abs() <= th {
                            let w_row = &blk.ff2.weight_t_i8[hid * d..(hid + 1) * d];
                            let eh = (dot_i32_i8(dx, w_row) >> 7) as i32;
                            if eh != 0 {
                                e_ff1[hid] = eh;
                                any_e = true;
                            }
                        }
                    }
                    if any_e {
                        for id in 0..d {
                            if s_in_l[id] != 0 {
                                add_slice_i32(&mut gw_ff1[id * d_ff..(id + 1) * d_ff], &e_ff1);
                            }
                        }
                    }
                }
            }

            if (layer_mask & LAYER_MASK_OUT_PROJ) != 0 {
                let gw_out = &mut accum.out_w[b];
                for t in 0..active_steps {
                    let dx = &dx_t[t];
                    let attn_l = &tape_attn_s[b][t][l * d..(l + 1) * d];
                    for id in 0..d {
                        if attn_l[id] != 0 {
                            add_slice_i32(&mut gw_out[id * d..(id + 1) * d], dx);
                        }
                    }
                }
            }

            if (layer_mask & LAYER_MASK_POS_DWCONV) != 0 {
                let gw_pos = &mut accum.pos_w[b];
                for t in 0..active_steps {
                    let dx = &dx_t[t];
                    let pos_in_t = &tape_pos_in[b][t];
                    for k in 0..5usize {
                        let il_i = l as isize + k as isize - 2;
                        if il_i >= 0 && (il_i as usize) < seq_len {
                            let src_l = &pos_in_t[(il_i as usize) * d..((il_i as usize) + 1) * d];
                            let dst_k = &mut gw_pos[k * d..(k + 1) * d];
                            for c in 0..d {
                                if src_l[c] != 0 {
                                    dst_k[c] = dst_k[c].saturating_add(dx[c]);
                                }
                            }
                        }
                    }
                }
            }
        }

        // 5-D. Conv4 공간 스파이크 추출기 역전파 (`ox == l` 활성 열만 연산)
        if need_conv4_v {
            let conv = &expert.conv4;
            let in_hw = h3 * w3;
            let out_hw = h4 * w4;
            for t in 0..active_steps {
                let dx = &dx_t[t];
                let vp_t = &s4_v_pre[t];
                let s3_t = &s3[t];
                for oy in 0..h4 {
                    let spatial_idx = oy * w4 + l;
                    let mut any_c = false;
                    for oc in 0..d {
                        let th = conv.theta_i32[oc].max(1);
                        let vp = vp_t[oc * out_hw + spatial_idx];
                        if (vp - th).abs() <= th {
                            ds4_cell[oc] = dx[oc];
                            if dx[oc] != 0 {
                                any_c = true;
                            }
                        } else {
                            ds4_cell[oc] = 0;
                        }
                    }
                    if !any_c {
                        continue;
                    }
                    for ky in 0..3usize {
                        let iy_s = (oy * conv.stride_h + ky) as isize - (conv.pad as isize);
                        if iy_s < 0 || (iy_s as usize) >= h3 {
                            continue;
                        }
                        let iy = iy_s as usize;
                        for kx in 0..3usize {
                            let ix_s = (l * conv.stride_w + kx) as isize - (conv.pad as isize);
                            if ix_s < 0 || (ix_s as usize) >= w3 {
                                continue;
                            }
                            let ix = ix_s as usize;
                            let k_idx = ky * 3 + kx;
                            for ic in 0..conv.in_c {
                                if s3_t[ic * in_hw + iy * w3 + ix] != 0 {
                                    let w_off = (ic * 9 + k_idx) * d;
                                    add_scaled_slice_i32(
                                        &mut accum.conv4_w[w_off..w_off + d],
                                        &ds4_cell,
                                        1,
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

fn forward_lif_seq_with_tape(
    currents: &[Vec<i32>],
    seq_len: usize,
    dim: usize,
    leak_q12: u16,
    theta_per_ch: &[i32],
    record_v_pre: bool,
) -> (Vec<Vec<u8>>, Vec<Vec<i32>>) {
    let total = seq_len * dim;
    let mut mem = vec![0i32; total];
    let mut out_s = Vec::with_capacity(currents.len());
    let mut out_v = if record_v_pre {
        Vec::with_capacity(currents.len())
    } else {
        Vec::new()
    };

    for cur in currents {
        let mut step_spikes = vec![0u8; total];
        let mut step_v = if record_v_pre {
            vec![0i32; total]
        } else {
            Vec::new()
        };
        for l in 0..seq_len {
            let base = l * dim;
            for c in 0..dim {
                let idx = base + c;
                let v = mul_leak_q12(mem[idx], leak_q12).saturating_add(cur[idx]);
                if record_v_pre {
                    step_v[idx] = v;
                }
                let th = theta_per_ch[c];
                if v >= th {
                    step_spikes[idx] = 1;
                    mem[idx] = v - th;
                } else {
                    mem[idx] = v;
                }
            }
        }
        out_s.push(step_spikes);
        if record_v_pre {
            out_v.push(step_v);
        }
    }
    (out_s, out_v)
}

fn forward_spike_linear_with_tape(
    lin: &IntSpikeLinear,
    seq_in: &[Vec<u8>],
    seq_len: usize,
    leak_q12: u16,
    record_v_pre: bool,
) -> (Vec<Vec<u8>>, Vec<Vec<i32>>) {
    let out_d = lin.out_d;
    let in_d = lin.in_d;
    let total = seq_len * out_d;
    let mut mem = vec![0i32; total];
    let mut cur_l = vec![0i32; out_d];
    let mut seq_out = Vec::with_capacity(seq_in.len());
    let mut seq_v = if record_v_pre {
        Vec::with_capacity(seq_in.len())
    } else {
        Vec::new()
    };

    for inp in seq_in {
        let mut step_spikes = vec![0u8; total];
        let mut step_v = if record_v_pre {
            vec![0i32; total]
        } else {
            Vec::new()
        };
        for l in 0..seq_len {
            let x_l = &inp[l * in_d..(l + 1) * in_d];
            cur_l.copy_from_slice(&lin.bias_i32);
            for id in 0..in_d {
                if x_l[id] != 0 {
                    let w_row = &lin.weight_t_i8[id * out_d..(id + 1) * out_d];
                    simd_add_i8_to_i32(&mut cur_l, w_row);
                }
            }
            let base = l * out_d;
            for od in 0..out_d {
                let idx = base + od;
                let v = mul_leak_q12(mem[idx], leak_q12).saturating_add(cur_l[od]);
                if record_v_pre {
                    step_v[idx] = v;
                }
                let th = lin.theta_i32[od];
                if v >= th {
                    step_spikes[idx] = 1;
                    mem[idx] = v - th;
                } else {
                    mem[idx] = v;
                }
            }
        }
        seq_out.push(step_spikes);
        if record_v_pre {
            seq_v.push(step_v);
        }
    }
    (seq_out, seq_v)
}

fn residual_linear_add_inplace(
    lin: &IntResidualLinear,
    seq_in: &[Vec<u8>],
    seq_len: usize,
    x_q12: &mut [Vec<i32>],
) {
    let out_d = lin.out_d;
    let in_d = lin.in_d;
    let mut acc_l = vec![0i32; out_d];

    for (t, inp) in seq_in.iter().enumerate() {
        let dst_t = &mut x_q12[t];
        for l in 0..seq_len {
            let x_l = &inp[l * in_d..(l + 1) * in_d];
            let y_l = &mut dst_t[l * out_d..(l + 1) * out_d];
            acc_l.fill(0);
            let mut any_active = false;
            for id in 0..in_d {
                if x_l[id] != 0 {
                    any_active = true;
                    let w_row = &lin.weight_t_i8[id * out_d..(id + 1) * out_d];
                    simd_add_i8_to_i32(&mut acc_l, w_row);
                }
            }
            if any_active {
                for od in 0..out_d {
                    let delta = if acc_l[od] != 0 {
                        round_shr_i64((acc_l[od] as i64) * (lin.unit_q20[od] as i64), 8)
                    } else {
                        0
                    };
                    y_l[od] += lin.bias_q12[od] + delta;
                }
            } else {
                for od in 0..out_d {
                    y_l[od] += lin.bias_q12[od];
                }
            }
        }
    }
}

fn forward_conv4_with_tape(
    conv: &IntSpikeConv2d,
    seq_in: &[Vec<u8>],
    in_h: usize,
    in_w: usize,
    time_steps: usize,
    leak_q12: u16,
    record_v_pre: bool,
) -> (Vec<Vec<u8>>, Vec<Vec<i32>>, usize, usize) {
    let out_h = (in_h + 2 * conv.pad - 3) / conv.stride_h + 1;
    let out_w = (in_w + 2 * conv.pad - 3) / conv.stride_w + 1;
    let out_hw = out_h * out_w;
    let out_c = conv.out_c;
    let out_len = out_c * out_hw;
    let mut mem = vec![0i32; out_len];
    let mut seq_out = Vec::with_capacity(time_steps);
    let mut seq_v = if record_v_pre {
        Vec::with_capacity(time_steps)
    } else {
        Vec::new()
    };
    let mut cur_hwc = vec![0i32; out_hw * out_c];

    for t in 0..time_steps {
        let inp = &seq_in[t];
        for cell in cur_hwc.chunks_exact_mut(out_c) {
            cell.copy_from_slice(&conv.bias_i32);
        }

        for ic in 0..conv.in_c {
            let in_c_off = ic * in_h * in_w;
            let w_ic_off = ic * 9;
            for iy in 0..in_h {
                let row_off = in_c_off + iy * in_w;
                for ix in 0..in_w {
                    if inp[row_off + ix] == 0 {
                        continue;
                    }
                    for ky in 0..3usize {
                        let Some(sy) = (iy + conv.pad).checked_sub(ky) else {
                            continue;
                        };
                        if sy % conv.stride_h != 0 {
                            continue;
                        }
                        let oy = sy / conv.stride_h;
                        if oy >= out_h {
                            continue;
                        }
                        let w_ky_off = (w_ic_off + ky * 3) * out_c;
                        let out_y_off = oy * out_w;
                        for kx in 0..3usize {
                            let Some(sx) = (ix + conv.pad).checked_sub(kx) else {
                                continue;
                            };
                            if sx % conv.stride_w != 0 {
                                continue;
                            }
                            let ox = sx / conv.stride_w;
                            if ox >= out_w {
                                continue;
                            }
                            let w_off = w_ky_off + kx * out_c;
                            let w_slice = &conv.weight_scatter_i8[w_off..w_off + out_c];
                            let dst_off = (out_y_off + ox) * out_c;
                            let dst = &mut cur_hwc[dst_off..dst_off + out_c];
                            simd_add_i8_to_i32(dst, w_slice);
                        }
                    }
                }
            }
        }

        let mut step_spikes = vec![0u8; out_len];
        let mut step_v = if record_v_pre {
            vec![0i32; out_len]
        } else {
            Vec::new()
        };
        for oy in 0..out_h {
            for ox in 0..out_w {
                let spatial_idx = oy * out_w + ox;
                let cell = &cur_hwc[spatial_idx * out_c..(spatial_idx + 1) * out_c];
                for oc in 0..out_c {
                    let idx = oc * out_hw + spatial_idx;
                    let v = mul_leak_q12(mem[idx], leak_q12).saturating_add(cell[oc]);
                    if record_v_pre {
                        step_v[idx] = v;
                    }
                    let th = conv.theta_i32[oc];
                    if v >= th {
                        step_spikes[idx] = 1;
                        mem[idx] = v - th;
                    } else {
                        mem[idx] = v;
                    }
                }
            }
        }
        seq_out.push(step_spikes);
        if record_v_pre {
            seq_v.push(step_v);
        }
    }

    (seq_out, seq_v, out_h, out_w)
}
