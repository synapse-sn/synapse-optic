//! 100% 무부동소수점(Zero-FP32) 순수 정수 SNN-OCR 및 4-전문가 SNN-MoE 추론 엔진 (`SNI8` v3 / v4)
//! - 모델 구조체 및 추론 루프 전체에서 `f32` / `f64` 필드와 부동소수점 연산을 완전히 제거
//! - 대수적 역치 흡수(Algebraic Threshold Absorption): 출력 뉴런별 INT8 양자화 스케일을 정수 역치(`theta_i32`)와
//!   정수 편향(`bias_i32`)에 무손실 흡수하여 시냅스 루프 내 스케일 역양자화 곱셈 0회 달성
//! - AVX2 (`_mm256_cvtepi8_epi32`, `_mm256_maddubs_epi16`) 및 NEON 정수 SIMD 벡터 가속 내장
//! - 순수 정수 Q16 빌리니어 전처리, 무나눗셈 Q14 Spiking Self-Attention, Q20xQ16 264D 채널 라우터,
//!   무여백 고속 스킵 Q12 CTC Readout 및 한글 음절 오토마타 디코더 직결

use std::fs::File;
use std::io::{BufReader, Read};

use crate::config::{
    MAX_INPUT_WIDTH, MAX_INPUT_WIDTH_V6, MIN_INPUT_WIDTH, MODEL_INPUT_HEIGHT,
    MODEL_INPUT_HEIGHT_V6, RETINA_LOCAL_BG_MIN, RPI_EARLY_EXIT_STEPS, SNI8_EARLY_EXIT_CONF_Q12,
    SNI8_EARLY_EXIT_MIN_Q12, SNI8_HW_MARGIN_CALIB_Q12, SNI8_MAGIC, SNI8_MOE_TOP2_GATE_Q20,
    SNI8_V6_PARVO_FAST_CONF_Q12, SNI8_V6_PARVO_FAST_MIN_Q12, SNI8_V6_PARVO_PEER_FILENAME,
    SNI8_V6_VERTICAL_BANDS, SNI8_VERSION_V3, SNI8_VERSION_V4, SNI8_VERSION_V6,
    WIDE_LINE_SPLIT_THRESHOLD_PX, WIDE_LINE_SPLIT_THRESHOLD_V6_PX, WIDE_LINE_TARGET_CHUNK_PX,
    WIDE_LINE_TARGET_CHUNK_V6_PX, WIDTH_ALIGN_MULTIPLE,
};
use crate::jamo_automata::{decode_ctc_syllable_rescored_q12, CtcDecodeResultQ12};
use crate::snn_q12_cortex::score_decoded_line_plausibility_q12;

pub const SNI8_EXPERT_COUNT: usize = 4;
const ROUTER_BASE_FEATURES: usize = 8;
const ROUTER_GEOM_FEATURES: usize = 8;
const HANDWRITING_EXPERT_ID: usize = 2;
const MAX_SNI8_FILE_BYTES: u64 = 128 * 1024 * 1024;

/// 연속 `u8` 잉크 입력 전용 정수 Conv2d (`Conv1`: `u8 [0..=255] * i8 [-127..=127] -> i32`)
#[derive(Debug, Clone)]
pub struct IntDenseConv2d {
    pub out_c: usize,
    pub in_c: usize,
    pub stride_h: usize,
    pub stride_w: usize,
    pub pad: usize,
    /// `[oc * (in_c * 9) + ic * 9 + ky * 3 + kx]`
    pub weight_i8: Vec<i8>,
    pub bias_i32: Vec<i32>,
    pub theta_i32: Vec<i32>,
}

/// 이진 스파이크 입력 전용 곱셈 없는 이벤트 구동 정수 Conv2d (`Conv2..4`)
#[derive(Debug, Clone)]
pub struct IntSpikeConv2d {
    pub out_c: usize,
    pub in_c: usize,
    pub stride_h: usize,
    pub stride_w: usize,
    pub pad: usize,
    /// 전치 스캐터 레이아웃 `[((ic * 9 + ky * 3 + kx) * out_c) + oc]`
    pub weight_scatter_i8: Vec<i8>,
    pub bias_i32: Vec<i32>,
    pub theta_i32: Vec<i32>,
}

/// 이진 스파이크 입력 -> 자체 LIF 직결 정수 선형층 (`q_proj`, `k_proj`, `v_proj`, `ff1`)
/// - 채널별 스케일이 `bias_i32`와 `theta_i32`에 완전 흡수되어 런타임 곱셈 0회
#[derive(Debug, Clone)]
pub struct IntSpikeLinear {
    pub out_d: usize,
    pub in_d: usize,
    /// 전치 레이아웃 `[id * out_d + od]`
    pub weight_t_i8: Vec<i8>,
    pub bias_i32: Vec<i32>,
    pub theta_i32: Vec<i32>,
}

/// 이진 스파이크 입력 -> Q12 잔차 스트림 합산 정수 선형층 (`out_proj`, `ff2`)
#[derive(Debug, Clone)]
pub struct IntResidualLinear {
    pub out_d: usize,
    pub in_d: usize,
    /// 전치 레이아웃 `[id * out_d + od]`
    pub weight_t_i8: Vec<i8>,
    /// 출력 채널별 1단위 가중치 크기 (Q20 고정소수점 -> `>> 8` 시 Q12)
    pub unit_q20: Vec<u32>,
    pub bias_q12: Vec<i32>,
}

/// 조건부 스파이크 위치 1D Depthwise Conv (`k=5, pad=2`)
#[derive(Debug, Clone)]
pub struct IntPosDwConv1d {
    pub d_model: usize,
    pub in_theta_q12: Vec<i32>,
    /// 커널 오프셋 우선 레이아웃 `[k * d_model + c]` (연속 채널 SIMD 처리용)
    pub weight_k_major_i8: Vec<i8>,
    pub unit_q20: Vec<u32>,
    pub bias_q12: Vec<i32>,
}

/// 순수 정수 Spike-Driven Self-Attention + FFN 블록
#[derive(Debug, Clone)]
pub struct IntSdsaBlock {
    pub pos_dwconv: IntPosDwConv1d,
    pub in_theta_q12: Vec<i32>,
    pub q_proj: IntSpikeLinear,
    pub k_proj: IntSpikeLinear,
    pub v_proj: IntSpikeLinear,
    pub attn_theta_q14: Vec<i32>,
    pub out_proj: IntResidualLinear,
    pub ff_in_theta_q12: Vec<i32>,
    pub ff1: IntSpikeLinear,
    pub ff2: IntResidualLinear,
}

/// 시간축 정수 합산 스파이크(`u8`, `0..=T`) -> Q12 로짓(`i32`) 정수 CTC Readout Head
#[derive(Debug, Clone)]
pub struct IntCtcHead {
    pub out_d: usize,
    pub in_d: usize,
    /// 행 우선 레이아웃 `[v * in_d + id]` (AVX2 `_mm256_maddubs_epi16` 32바이트 정렬 친화)
    pub weight_i8: Vec<i8>,
    pub unit_q20: Vec<u32>,
    pub bias_q12: Vec<i32>,
}

/// 도메인 전문가 1개의 순수 정수 가중치 (`Conv4` + 선택적 `2D VBand 투영` + `Blocks` + `Head LIF` + `CTC Head`)
#[derive(Debug, Clone)]
pub struct IntSnnExpert {
    pub leak_q12: u16,
    pub conv4: IntSpikeConv2d,
    /// `SNI8 v6` (`H=48 -> H4=3` 상·중·하 수직 위상 보존): `[d_model, 3 * c3]` 정수 잔차 투영
    pub vband_proj: Option<IntResidualLinear>,
    pub blocks: Vec<IntSdsaBlock>,
    pub head_theta_q12: Vec<i32>,
    pub ctc_head: IntCtcHead,
}

/// 순수 정수 MoE 라우터 및 추가 전문가 배열 (`f32` / `f64` 0 바이트)
#[derive(Debug, Clone)]
pub struct IntSnnMoe {
    pub router_feat_dim: usize,
    /// `[expert_id][router_feat_dim]` (Q16 고정소수점 정수 가중치)
    pub router_weights_q16: [Vec<i32>; SNI8_EXPERT_COUNT],
    /// `[expert_id]` (Q36 고정소수점 정수 편향 = `Q16 * Q20`)
    pub router_bias_q36: [i64; SNI8_EXPERT_COUNT],
    pub others: [IntSnnExpert; SNI8_EXPERT_COUNT - 1],
    /// `SNI8 v6`: 모든 도메인 라인이 공통 통과하는 상시 활성 범용 한국어 전문가
    pub shared_expert: Option<Box<IntSnnExpert>>,
    /// 공유 전문가 로짓 혼합 비율 (`Q8`: `0..=256`, 예: `96` = `37.5%`)
    pub shared_gate_q8: u16,
}

/// 100% FP32-Free 순수 정수 SNN-OCR / SNN-MoE 모델
#[derive(Debug, Clone)]
pub struct ZeroFp32SnnModel {
    pub vocab_size: usize,
    pub time_steps: usize,
    pub c1: usize,
    pub c2: usize,
    pub c3: usize,
    pub d_model: usize,
    pub num_heads: usize,
    pub num_blocks: usize,
    pub format_version: u32,
    pub stem_leak_q12: u16,
    pub attn_scale_q14: u32,
    pub conv1: IntDenseConv2d,
    pub conv2: IntSpikeConv2d,
    pub conv3: IntSpikeConv2d,
    pub primary: IntSnnExpert,
    pub moe: Option<IntSnnMoe>,
    /// 다중해상도 시각 경로: H=32 소세포(Parvo) 고속 인쇄·표 피어 + H=48 2D 3밴드 대세포/피질 경로 (합산 87.85 MiB <= 100 MiB, FP32 0B)
    pub parvo_h32_peer: Option<Box<ZeroFp32SnnModel>>,
}

/// 메가배치 / 라우터 공유 스템 추론 결과 (`u8` 스파이크 합산 피처, `f32` 0 바이트)
#[derive(Debug, Clone)]
pub struct RoutedIntLineFeatures {
    pub expert_id: usize,
    /// `[seq_len * d_model]`, 각 원소는 `0..=active_steps` 범위의 정수 스파이크 발생 횟수
    pub spike_counts: Vec<u8>,
    pub active_steps: usize,
    pub seq_len: usize,
    pub total_spikes: u64,
    pub total_neurons: u64,
}

impl RoutedIntLineFeatures {
    /// Q16 고정소수점 발화율 (`65536 == 100%`)
    #[inline]
    pub fn firing_rate_q16(&self) -> u32 {
        if self.total_neurons == 0 {
            0
        } else {
            (((self.total_spikes << 16) + (self.total_neurons >> 1)) / self.total_neurons) as u32
        }
    }
}

/// 순수 정수 단일 라인 추론 결과 (`f32` 0 바이트)
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LineRecognitionOutputQ12 {
    pub decode: CtcDecodeResultQ12,
    pub firing_rate_q16: u32,
    pub total_spikes: u64,
    pub total_neurons: u64,
    pub seq_len: usize,
    pub expert_id: usize,
}

/// 공유 스템(`Conv1..3`) 출력 스파이크 및 멀티스케일 Q20 라우터 특징 묶음
#[derive(Debug, Clone)]
pub struct StemS3Output {
    pub s3: Vec<Vec<u8>>,
    pub h3: usize,
    pub w3: usize,
    pub router_feats_q20: Vec<i64>,
    pub stem_spikes: u64,
    pub stem_neurons: u64,
}

/// 대칭 반올림 Q12 누설 감쇠 (`mem * leak_q12 / 4096`, 음수 잔류 바이어스 0)
#[inline(always)]
pub fn mul_leak_q12(mem: i32, leak_q12: u16) -> i32 {
    let prod = (mem as i64) * (leak_q12 as i64);
    if prod >= 0 {
        ((prod + 2048) >> 12) as i32
    } else {
        (-((-prod + 2048) >> 12)) as i32
    }
}

/// 대칭 반올림 우시프트 (`prod / (1 << shift)`, 양·음수 무편향)
#[inline(always)]
pub fn round_shr_i64(prod: i64, shift: u32) -> i32 {
    let half = 1i64 << (shift - 1);
    if prod >= 0 {
        ((prod + half) >> shift) as i32
    } else {
        (-((-prod + half) >> shift)) as i32
    }
}

/// CPU AVX2 지원 여부 1회 캐싱 (핫루프 내 매 호출 feature check 제거)
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline(always)]
fn has_avx2_cached() -> bool {
    static HAS_AVX2: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *HAS_AVX2.get_or_init(|| std::is_x86_feature_detected!("avx2"))
}

/// x86_64 AVX2 / aarch64 NEON 순수 정수 스파이크 가중치 가산 (`dst_i32[i] += src_i8[i]`)
#[inline]
pub fn simd_add_i8_to_i32(dst: &mut [i32], src: &[i8]) {
    let n = dst.len().min(src.len());
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if has_avx2_cached() {
            unsafe {
                simd_add_i8_to_i32_avx2(dst.as_mut_ptr(), src.as_ptr(), n);
            }
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        unsafe {
            simd_add_i8_to_i32_neon(dst.as_mut_ptr(), src.as_ptr(), n);
        }
        return;
    }
    #[allow(unreachable_code)]
    for i in 0..n {
        dst[i] += src[i] as i32;
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn simd_add_i8_to_i32_avx2(dst: *mut i32, src: *const i8, n: usize) {
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::{
        __m128i, __m256i, _mm256_add_epi32, _mm256_cvtepi8_epi32, _mm256_loadu_si256,
        _mm256_storeu_si256, _mm_loadl_epi64, _mm_loadu_si128, _mm_srli_si128,
    };
    #[cfg(target_arch = "x86")]
    use std::arch::x86::{
        __m128i, __m256i, _mm256_add_epi32, _mm256_cvtepi8_epi32, _mm256_loadu_si256,
        _mm256_storeu_si256, _mm_loadl_epi64, _mm_loadu_si128, _mm_srli_si128,
    };

    let mut i = 0usize;
    while i + 16 <= n {
        let raw16 = unsafe { _mm_loadu_si128(src.add(i) as *const __m128i) };
        let lo8 = _mm256_cvtepi8_epi32(raw16);
        let hi8 = _mm256_cvtepi8_epi32(_mm_srli_si128::<8>(raw16));

        let d0 = unsafe { _mm256_loadu_si256(dst.add(i) as *const __m256i) };
        let d1 = unsafe { _mm256_loadu_si256(dst.add(i + 8) as *const __m256i) };
        unsafe {
            _mm256_storeu_si256(dst.add(i) as *mut __m256i, _mm256_add_epi32(d0, lo8));
            _mm256_storeu_si256(dst.add(i + 8) as *mut __m256i, _mm256_add_epi32(d1, hi8));
        }
        i += 16;
    }
    if i + 8 <= n {
        let raw8 = unsafe { _mm_loadl_epi64(src.add(i) as *const __m128i) };
        let v8 = _mm256_cvtepi8_epi32(raw8);
        let d0 = unsafe { _mm256_loadu_si256(dst.add(i) as *const __m256i) };
        unsafe {
            _mm256_storeu_si256(dst.add(i) as *mut __m256i, _mm256_add_epi32(d0, v8));
        }
        i += 8;
    }
    while i < n {
        unsafe {
            *dst.add(i) += (*src.add(i)) as i32;
        }
        i += 1;
    }
}

#[cfg(target_arch = "aarch64")]
unsafe fn simd_add_i8_to_i32_neon(dst: *mut i32, src: *const i8, n: usize) {
    use std::arch::aarch64::{
        vaddw_s16, vget_high_s16, vget_low_s16, vld1_s8, vld1q_s32, vmovl_s8, vst1q_s32,
    };
    let mut i = 0usize;
    while i + 8 <= n {
        let s8 = unsafe { vld1_s8(src.add(i)) };
        let s16 = unsafe { vmovl_s8(s8) };
        let d0 = unsafe { vld1q_s32(dst.add(i)) };
        let d1 = unsafe { vld1q_s32(dst.add(i + 4)) };
        unsafe {
            vst1q_s32(dst.add(i), vaddw_s16(d0, vget_low_s16(s16)));
            vst1q_s32(dst.add(i + 4), vaddw_s16(d1, vget_high_s16(s16)));
        }
        i += 8;
    }
    while i < n {
        unsafe {
            *dst.add(i) += (*src.add(i)) as i32;
        }
        i += 1;
    }
}

/// 소범위 비부호 스파이크 합(`0..=64`)과 부호 있는 `i8` 가중치의 무포화 고속 정수 내적 (`sum x_u8[i] * w_i8[i]`)
#[inline]
pub fn simd_dot_u8_small_i8(x_u8: &[u8], w_i8: &[i8]) -> i32 {
    let n = x_u8.len().min(w_i8.len());
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if std::is_x86_feature_detected!("avx2") {
            return unsafe { simd_dot_u8_small_i8_avx2(x_u8.as_ptr(), w_i8.as_ptr(), n) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        return unsafe { simd_dot_u8_small_i8_neon(x_u8.as_ptr(), w_i8.as_ptr(), n) };
    }
    #[allow(unreachable_code)]
    {
        let mut acc = 0i32;
        for i in 0..n {
            acc += (x_u8[i] as i32) * (w_i8[i] as i32);
        }
        acc
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn simd_dot_u8_small_i8_avx2(x_ptr: *const u8, w_ptr: *const i8, n: usize) -> i32 {
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::{
        __m256i, _mm256_add_epi32, _mm256_castsi256_si128, _mm256_extracti128_si256,
        _mm256_loadu_si256, _mm256_madd_epi16, _mm256_maddubs_epi16, _mm256_set1_epi16,
        _mm256_setzero_si256, _mm_add_epi32, _mm_cvtsi128_si32, _mm_shuffle_epi32,
    };
    #[cfg(target_arch = "x86")]
    use std::arch::x86::{
        __m256i, _mm256_add_epi32, _mm256_castsi256_si128, _mm256_extracti128_si256,
        _mm256_loadu_si256, _mm256_madd_epi16, _mm256_maddubs_epi16, _mm256_set1_epi16,
        _mm256_setzero_si256, _mm_add_epi32, _mm_cvtsi128_si32, _mm_shuffle_epi32,
    };

    let ones16 = _mm256_set1_epi16(1);
    let mut acc_v = _mm256_setzero_si256();
    let mut i = 0usize;
    while i + 32 <= n {
        let vx = unsafe { _mm256_loadu_si256(x_ptr.add(i) as *const __m256i) };
        let vw = unsafe { _mm256_loadu_si256(w_ptr.add(i) as *const __m256i) };
        // x in [0..=64], w in [-127..=127] => 2-way sum <= 16,256 < 32,767 (무포화 보장)
        let prod16 = _mm256_maddubs_epi16(vx, vw);
        let prod32 = _mm256_madd_epi16(prod16, ones16);
        acc_v = _mm256_add_epi32(acc_v, prod32);
        i += 32;
    }
    let lo128 = _mm256_castsi256_si128(acc_v);
    let hi128 = _mm256_extracti128_si256::<1>(acc_v);
    let sum128 = _mm_add_epi32(lo128, hi128);
    let shuf64 = _mm_add_epi32(sum128, _mm_shuffle_epi32::<0b01_00_11_10>(sum128));
    let shuf32 = _mm_add_epi32(shuf64, _mm_shuffle_epi32::<0b10_11_00_01>(shuf64));
    let mut total = _mm_cvtsi128_si32(shuf32);
    while i < n {
        unsafe {
            total += (*x_ptr.add(i) as i32) * (*w_ptr.add(i) as i32);
        }
        i += 1;
    }
    total
}

#[cfg(target_arch = "aarch64")]
unsafe fn simd_dot_u8_small_i8_neon(x_ptr: *const u8, w_ptr: *const i8, n: usize) -> i32 {
    use std::arch::aarch64::{
        vaddvq_s32, vdupq_n_s32, vld1_s8, vld1_u8, vmull_s8, vpadalq_s16, vreinterpret_s8_u8,
    };
    let mut acc = unsafe { vdupq_n_s32(0) };
    let mut i = 0usize;
    while i + 8 <= n {
        let ux = unsafe { vld1_u8(x_ptr.add(i)) };
        let sx = unsafe { vreinterpret_s8_u8(ux) };
        let sw = unsafe { vld1_s8(w_ptr.add(i)) };
        let prod16 = unsafe { vmull_s8(sx, sw) };
        acc = unsafe { vpadalq_s16(acc, prod16) };
        i += 8;
    }
    let mut total = unsafe { vaddvq_s32(acc) };
    while i < n {
        unsafe {
            total += (*x_ptr.add(i) as i32) * (*w_ptr.add(i) as i32);
        }
        i += 1;
    }
    total
}

fn read_u32(r: &mut impl Read) -> Result<u32, String> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b).map_err(|e| format!("SNI8 u32 읽기 실패: {e}"))?;
    Ok(u32::from_le_bytes(b))
}

fn read_i64(r: &mut impl Read) -> Result<i64, String> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b).map_err(|e| format!("SNI8 i64 읽기 실패: {e}"))?;
    Ok(i64::from_le_bytes(b))
}

fn read_i8_vec(r: &mut impl Read, len: usize) -> Result<Vec<i8>, String> {
    let mut bytes = vec![0u8; len];
    r.read_exact(&mut bytes)
        .map_err(|e| format!("SNI8 i8 텐서({len}B) 읽기 실패: {e}"))?;
    Ok(bytes.into_iter().map(|b| b as i8).collect())
}

fn read_i32_vec(r: &mut impl Read, len: usize) -> Result<Vec<i32>, String> {
    let byte_len = len
        .checked_mul(4)
        .ok_or_else(|| "SNI8 i32 길이 오버플로".to_string())?;
    let mut bytes = vec![0u8; byte_len];
    r.read_exact(&mut bytes)
        .map_err(|e| format!("SNI8 i32 텐서({len}개) 읽기 실패: {e}"))?;
    let mut out = Vec::with_capacity(len);
    for c in bytes.chunks_exact(4) {
        out.push(i32::from_le_bytes([c[0], c[1], c[2], c[3]]));
    }
    Ok(out)
}

fn read_u32_vec(r: &mut impl Read, len: usize) -> Result<Vec<u32>, String> {
    let byte_len = len
        .checked_mul(4)
        .ok_or_else(|| "SNI8 u32 길이 오버플로".to_string())?;
    let mut bytes = vec![0u8; byte_len];
    r.read_exact(&mut bytes)
        .map_err(|e| format!("SNI8 u32 텐서({len}개) 읽기 실패: {e}"))?;
    let mut out = Vec::with_capacity(len);
    for c in bytes.chunks_exact(4) {
        out.push(u32::from_le_bytes([c[0], c[1], c[2], c[3]]));
    }
    Ok(out)
}

fn read_dense_conv(
    r: &mut impl Read,
    out_c: usize,
    in_c: usize,
    stride_h: usize,
    stride_w: usize,
) -> Result<IntDenseConv2d, String> {
    let w_len = out_c
        .checked_mul(in_c)
        .and_then(|v| v.checked_mul(9))
        .ok_or_else(|| "SNI8 Conv1 크기 오버플로".to_string())?;
    let weight_i8 = read_i8_vec(r, w_len)?;
    let bias_i32 = read_i32_vec(r, out_c)?;
    let theta_i32 = read_i32_vec(r, out_c)?;
    if theta_i32.iter().any(|&t| t <= 0) {
        return Err("SNI8 Conv1 역치(theta_i32)는 양수여야 합니다.".to_string());
    }
    Ok(IntDenseConv2d {
        out_c,
        in_c,
        stride_h,
        stride_w,
        pad: 1,
        weight_i8,
        bias_i32,
        theta_i32,
    })
}

fn read_spike_conv(
    r: &mut impl Read,
    out_c: usize,
    in_c: usize,
    stride_h: usize,
    stride_w: usize,
) -> Result<IntSpikeConv2d, String> {
    let w_len = in_c
        .checked_mul(9)
        .and_then(|v| v.checked_mul(out_c))
        .ok_or_else(|| "SNI8 SpikeConv 크기 오버플로".to_string())?;
    let weight_scatter_i8 = read_i8_vec(r, w_len)?;
    let bias_i32 = read_i32_vec(r, out_c)?;
    let theta_i32 = read_i32_vec(r, out_c)?;
    if theta_i32.iter().any(|&t| t <= 0) {
        return Err("SNI8 SpikeConv 역치(theta_i32)는 양수여야 합니다.".to_string());
    }
    Ok(IntSpikeConv2d {
        out_c,
        in_c,
        stride_h,
        stride_w,
        pad: 1,
        weight_scatter_i8,
        bias_i32,
        theta_i32,
    })
}

fn read_spike_linear(r: &mut impl Read, out_d: usize, in_d: usize) -> Result<IntSpikeLinear, String> {
    let w_len = in_d
        .checked_mul(out_d)
        .ok_or_else(|| "SNI8 SpikeLinear 크기 오버플로".to_string())?;
    let weight_t_i8 = read_i8_vec(r, w_len)?;
    let bias_i32 = read_i32_vec(r, out_d)?;
    let theta_i32 = read_i32_vec(r, out_d)?;
    if theta_i32.iter().any(|&t| t <= 0) {
        return Err("SNI8 SpikeLinear 역치(theta_i32)는 양수여야 합니다.".to_string());
    }
    Ok(IntSpikeLinear {
        out_d,
        in_d,
        weight_t_i8,
        bias_i32,
        theta_i32,
    })
}

fn read_residual_linear(
    r: &mut impl Read,
    out_d: usize,
    in_d: usize,
) -> Result<IntResidualLinear, String> {
    let w_len = in_d
        .checked_mul(out_d)
        .ok_or_else(|| "SNI8 ResidualLinear 크기 오버플로".to_string())?;
    let weight_t_i8 = read_i8_vec(r, w_len)?;
    let unit_q20 = read_u32_vec(r, out_d)?;
    let bias_q12 = read_i32_vec(r, out_d)?;
    Ok(IntResidualLinear {
        out_d,
        in_d,
        weight_t_i8,
        unit_q20,
        bias_q12,
    })
}

/// `SNI8` 파일의 예상 바이트 길이 산출 (헤더 무결성 및 절단 파일 차단)
pub fn expected_sni8_bytes(
    version: u32,
    vocab: u64,
    c1: u64,
    c2: u64,
    c3: u64,
    d: u64,
    blocks: u64,
    router_feat_dim: u64,
) -> u64 {
    let conv_bytes = |out_c: u64, in_c: u64| -> u64 { 9 * out_c * in_c + 8 * out_c };
    let spike_lin_bytes = |out_d: u64, in_d: u64| -> u64 { out_d * in_d + 8 * out_d };
    let res_lin_bytes = |out_d: u64, in_d: u64| -> u64 { out_d * in_d + 8 * out_d };

    let stem = conv_bytes(c1, 1) + conv_bytes(c2, c1) + conv_bytes(c3, c2);
    let pos_dw = 4 * d + 5 * d + 4 * d + 4 * d; // in_theta + weight_i8 + unit_q20 + bias_q12
    let one_block = pos_dw
        + 4 * d // in_theta_q12
        + 3 * spike_lin_bytes(d, d) // q, k, v
        + 4 * d // attn_theta_q14
        + res_lin_bytes(d, d) // out_proj
        + 4 * d // ff_in_theta_q12
        + spike_lin_bytes(2 * d, d) // ff1
        + res_lin_bytes(d, 2 * d); // ff2
    let ctc = vocab * d + 8 * vocab;
    if version == SNI8_VERSION_V6 {
        let vbands = SNI8_V6_VERTICAL_BANDS as u64;
        let c4 = d.min(320);
        let tail_v6 = conv_bytes(c4, c3)
            + res_lin_bytes(d, vbands * c4)
            + blocks * one_block
            + 4 * d
            + ctc;
        let router = 4 + (SNI8_EXPERT_COUNT as u64) * (4 * router_feat_dim + 8);
        return 48 + stem + 4 + router + ((SNI8_EXPERT_COUNT as u64) + 1) * (4 + tail_v6);
    }
    let tail = conv_bytes(d, c3) + blocks * one_block + 4 * d + ctc;

    if version == SNI8_VERSION_V4 {
        let router = 4 + (SNI8_EXPERT_COUNT as u64) * (4 * router_feat_dim + 8);
        48 + stem + router + (SNI8_EXPERT_COUNT as u64) * (4 + tail)
    } else {
        48 + stem + tail
    }
}

/// 순수 정수 시공간 + 채널 발화율(`Q20`, `1 << 20 == 1_048_576`) 라우터 특징 추출 (`f32`/`f64` 0회)
pub fn spike_router_features_q20(
    spikes: &[Vec<u8>],
    c3: usize,
    h: usize,
    w: usize,
    include_channels: bool,
) -> Vec<i64> {
    let feat_len = if include_channels {
        ROUTER_BASE_FEATURES + c3
    } else {
        ROUTER_BASE_FEATURES
    };
    let mut out = vec![0i64; feat_len];
    let hw = h.saturating_mul(w);
    if hw == 0 {
        return out;
    }

    let mut quadrants = [0u64; 4];
    let mut counts = [0u64; 4];
    let half_w = w / 2;
    let right_w = w - half_w;
    let half_h = h / 2;

    for (t, frame) in spikes.iter().take(4).enumerate() {
        let mut frame_spikes = 0u64;
        for channel in frame.chunks_exact(hw) {
            for (y, row) in channel.chunks_exact(w).enumerate() {
                let left: u64 = row[..half_w].iter().map(|&v| v as u64).sum();
                let right: u64 = row[half_w..].iter().map(|&v| v as u64).sum();
                let q = if y < half_h { 0 } else { 2 };
                quadrants[q] += left;
                quadrants[q + 1] += right;
                counts[q] += half_w as u64;
                counts[q + 1] += right_w as u64;
                frame_spikes += left + right;
            }
        }
        if !frame.is_empty() {
            let denom = frame.len() as u64;
            out[t] = (((frame_spikes << 20) + (denom >> 1)) / denom) as i64;
        }
    }
    for q in 0..4 {
        if counts[q] > 0 {
            let denom = counts[q];
            out[4 + q] = (((quadrants[q] << 20) + (denom >> 1)) / denom) as i64;
        }
    }

    if include_channels && c3 > 0 {
        let steps = spikes.len().min(4).max(1) as u64;
        let denom = steps * (hw as u64);
        let mut ch_sums = vec![0u64; c3];
        for frame in spikes.iter().take(4) {
            for (c, channel) in frame.chunks_exact(hw).take(c3).enumerate() {
                ch_sums[c] += channel.iter().map(|&v| v as u64).sum::<u64>();
            }
        }
        for c in 0..c3 {
            out[ROUTER_BASE_FEATURES + c] = (((ch_sums[c] << 20) + (denom >> 1)) / denom) as i64;
        }
    }

    out
}

/// 다중층(`s1 + s2 + s3`) 및 기하·잉크 밀도 확장 `Q20` 라우터 특징 추출 (`464D` 지원, 하위 `8D`/`264D` 100% 호환)
pub fn spike_multiscale_router_features_q20(
    ink_u8: &[u8],
    in_h: usize,
    in_w: usize,
    s1: &[Vec<u8>],
    c1: usize,
    h1: usize,
    w1: usize,
    s2: &[Vec<u8>],
    c2: usize,
    h2: usize,
    w2: usize,
    s3: &[Vec<u8>],
    c3: usize,
    h3: usize,
    w3: usize,
    target_dim: usize,
) -> Vec<i64> {
    if target_dim <= ROUTER_BASE_FEATURES {
        return spike_router_features_q20(s3, c3, h3, w3, false);
    }
    let mut out = spike_router_features_q20(s3, c3, h3, w3, true);
    if target_dim <= out.len() {
        out.truncate(target_dim);
        return out;
    }

    let push_ch_rates = |dst: &mut Vec<i64>, spk: &[Vec<u8>], ch: usize, h: usize, w: usize| {
        let hw = h.saturating_mul(w);
        if ch == 0 || hw == 0 {
            dst.resize(dst.len() + ch, 0);
            return;
        }
        let steps = spk.len().min(4).max(1) as u64;
        let denom = steps * (hw as u64);
        let mut sums = vec![0u64; ch];
        for frame in spk.iter().take(4) {
            for (c, slice_c) in frame.chunks_exact(hw).take(ch).enumerate() {
                sums[c] += slice_c.iter().map(|&v| v as u64).sum::<u64>();
            }
        }
        for s in sums {
            dst.push((((s << 20) + (denom >> 1)) / denom) as i64);
        }
    };

    push_ch_rates(&mut out, s1, c1, h1, w1);
    push_ch_rates(&mut out, s2, c2, h2, w2);

    // 8개 순수 정수 기하·명암 분포 특징 (`Q20`)
    let area = in_h.saturating_mul(in_w).max(1) as u64;
    let norm_w_q20 = (((in_w.min(1024) as u64) << 20) / 1024) as i64;
    let mut sum_all = 0u64;
    let mut sum_top = 0u64;
    let mut sum_mid = 0u64;
    let mut sum_bot = 0u64;
    let mut strong_cnt = 0u64;
    let mut soft_cnt = 0u64;
    let mut col_max = vec![0u8; in_w];

    let y_q1 = in_h / 4;
    let y_q3 = in_h - (in_h / 4);
    for y in 0..in_h {
        let row = &ink_u8[y * in_w..(y + 1) * in_w];
        let mut row_sum = 0u64;
        for (x, &px) in row.iter().enumerate() {
            row_sum += px as u64;
            if px >= 160 {
                strong_cnt += 1;
            } else if px >= 40 {
                soft_cnt += 1;
            }
            if px > col_max[x] {
                col_max[x] = px;
            }
        }
        sum_all += row_sum;
        if y < y_q1 {
            sum_top += row_sum;
        } else if y < y_q3 {
            sum_mid += row_sum;
        } else {
            sum_bot += row_sum;
        }
    }
    let blank_cols = col_max.iter().filter(|&&m| m < 24).count() as u64;
    let denom_px = area * 255;
    let top_px = (y_q1.max(1) * in_w.max(1)) as u64 * 255;
    let mid_px = ((y_q3.saturating_sub(y_q1)).max(1) * in_w.max(1)) as u64 * 255;
    let bot_px = ((in_h.saturating_sub(y_q3)).max(1) * in_w.max(1)) as u64 * 255;

    out.push(norm_w_q20);
    out.push((((sum_all << 20) + denom_px / 2) / denom_px) as i64);
    out.push((((sum_top << 20) + top_px / 2) / top_px) as i64);
    out.push((((sum_mid << 20) + mid_px / 2) / mid_px) as i64);
    out.push((((sum_bot << 20) + bot_px / 2) / bot_px) as i64);
    out.push((((strong_cnt << 20) + area / 2) / area) as i64);
    out.push((((soft_cnt << 20) + area / 2) / area) as i64);
    out.push((((blank_cols << 20) + (in_w.max(1) as u64) / 2) / (in_w.max(1) as u64)) as i64);

    if target_dim <= out.len() {
        out.truncate(target_dim);
        return out;
    }

    // 1024D 확장 특징: (A) s3 상·하단 수직 구역별 발화율 512D + (B) 16구간 수직 잉크 투영 + (C) 16획 경계 리듬 + (D) 16시간차 발화율
    let y_mid_s3 = (h3 / 2).max(1);
    let top_area_s3 = (y_mid_s3 * w3.max(1)).max(1) as u64;
    let bot_area_s3 = ((h3.saturating_sub(y_mid_s3)).max(1) * w3.max(1)).max(1) as u64;
    let steps_s3 = s3.len().min(4).max(1) as u64;
    let denom_top_s3 = steps_s3 * top_area_s3;
    let denom_bot_s3 = steps_s3 * bot_area_s3;
    let hw3 = h3.saturating_mul(w3);

    let mut s3_top_sums = vec![0u64; c3];
    let mut s3_bot_sums = vec![0u64; c3];
    if hw3 > 0 {
        let split_px = (y_mid_s3 * w3).min(hw3);
        for frame in s3.iter().take(4) {
            for (c, slice_c) in frame.chunks_exact(hw3).take(c3).enumerate() {
                s3_top_sums[c] += slice_c[..split_px].iter().map(|&v| v as u64).sum::<u64>();
                s3_bot_sums[c] += slice_c[split_px..].iter().map(|&v| v as u64).sum::<u64>();
            }
        }
    }
    for s in s3_top_sums {
        out.push((((s << 20) + denom_top_s3 / 2) / denom_top_s3) as i64);
    }
    for s in s3_bot_sums {
        out.push((((s << 20) + denom_bot_s3 / 2) / denom_bot_s3) as i64);
    }

    // (B) 16구간 수직 행 투영 히스토그램 (`in_h = 32` -> 2행 단위 16빈)
    let bins_y = 16usize;
    for b in 0..bins_y {
        let y0 = (b * in_h) / bins_y;
        let y1 = (((b + 1) * in_h) / bins_y).max(y0 + 1).min(in_h);
        let mut b_sum = 0u64;
        for yy in y0..y1 {
            let row = &ink_u8[yy * in_w..(yy + 1) * in_w];
            for &px in row {
                b_sum += px as u64;
            }
        }
        let b_denom = ((y1 - y0).max(1) * in_w.max(1)) as u64 * 255;
        out.push((((b_sum << 20) + b_denom / 2) / b_denom) as i64);
    }

    // (C) 16개 수평·수직 획 경계 전이 주파수 및 연속 획 길이 특징
    let mut h_edges_band = [0u64; 4];
    let mut v_edges_band = [0u64; 4];
    let mut max_run = 0u64;
    let mut run_sum = 0u64;
    let mut run_cnt = 0u64;
    for y in 0..in_h {
        let band = ((y * 4) / in_h.max(1)).min(3);
        let row = &ink_u8[y * in_w..(y + 1) * in_w];
        let mut cur_run = 0u64;
        for x in 0..in_w {
            let px = row[x];
            if x > 0 && px.abs_diff(row[x - 1]) >= 42 {
                h_edges_band[band] += 1;
            }
            if y > 0 && px.abs_diff(ink_u8[(y - 1) * in_w + x]) >= 42 {
                v_edges_band[band] += 1;
            }
            if px >= 80 {
                cur_run += 1;
                if cur_run > max_run {
                    max_run = cur_run;
                }
            } else if cur_run > 0 {
                run_sum += cur_run;
                run_cnt += 1;
                cur_run = 0;
            }
        }
        if cur_run > 0 {
            run_sum += cur_run;
            run_cnt += 1;
        }
    }
    let band_area = ((in_h.max(4) / 4) * in_w.max(1)).max(1) as u64;
    for b in 0..4 {
        out.push((((h_edges_band[b] << 20) + band_area / 2) / band_area) as i64);
    }
    for b in 0..4 {
        out.push((((v_edges_band[b] << 20) + band_area / 2) / band_area) as i64);
    }

    // 열 점유 전이 횟수(문자/어절 분절 빈도) 및 상·하단 비대칭성
    let mut col_transitions = 0u64;
    let mut active_cols = 0u64;
    for x in 0..in_w {
        let act = col_max[x] >= 48;
        if act {
            active_cols += 1;
        }
        if x > 0 && act != (col_max[x - 1] >= 48) {
            col_transitions += 1;
        }
    }
    let w_safe = in_w.max(1) as u64;
    let mean_run_q20 = if run_cnt > 0 {
        (((run_sum << 20) / run_cnt) / 32).min(1 << 20) as i64
    } else {
        0
    };
    out.push((((active_cols << 20) + w_safe / 2) / w_safe) as i64);
    out.push((((col_transitions << 20) + w_safe / 2) / w_safe) as i64);
    out.push(((max_run.min(64) << 20) / 64) as i64);
    out.push(mean_run_q20);
    out.push(((sum_top.abs_diff(sum_bot) << 20) / denom_px.max(1)) as i64);
    out.push(((h_edges_band.iter().sum::<u64>() << 20) / area) as i64);
    out.push(((v_edges_band.iter().sum::<u64>() << 20) / area) as i64);
    out.push(((strong_cnt << 20) / (strong_cnt + soft_cnt + 1).max(1)) as i64);

    // (D) 16개 시간축 초기(`t=0`) 대 후기(`t=last`) 스파이크 상승 동역학 특징
    let push_temporal_pair = |dst: &mut Vec<i64>, spk: &[Vec<u8>]| {
        if spk.is_empty() {
            dst.extend_from_slice(&[0, 0, 0, 0]);
            return;
        }
        let n_el = spk[0].len().max(1) as u64;
        let t0_cnt = spk[0].iter().map(|&v| v as u64).sum::<u64>();
        let tl_cnt = spk[spk.len() - 1].iter().map(|&v| v as u64).sum::<u64>();
        let r0 = (((t0_cnt << 20) + n_el / 2) / n_el) as i64;
        let rl = (((tl_cnt << 20) + n_el / 2) / n_el) as i64;
        dst.push(r0);
        dst.push(rl);
        dst.push((rl - r0).clamp(-(1 << 20), 1 << 20));
        dst.push((r0 + rl) >> 1);
    };
    push_temporal_pair(&mut out, s1);
    push_temporal_pair(&mut out, s2);
    push_temporal_pair(&mut out, s3);
    // 나머지 4슬롯: 종횡비 역수 및 여백 밀도 상호작용
    let inv_w_q20 = ((64u64 << 20) / w_safe.max(16)).min(1 << 20) as i64;
    out.push(inv_w_q20);
    out.push((((col_transitions * 16) << 20) / area).min(1 << 20) as i64);
    out.push(((sum_mid << 20) / (sum_all + 1).max(1)).min(1 << 20) as i64);
    out.push((((blank_cols * active_cols) << 20) / (w_safe * w_safe)).min(1 << 20) as i64);

    out.resize(target_dim, 0);
    out
}

/// 순수 정수 내적 Top-2 전문가 및 점수 격차(`Q20` 로짓 스케일) 산출
pub fn route_top_two_q36(
    weights_q16: &[Vec<i32>; SNI8_EXPERT_COUNT],
    bias_q36: &[i64; SNI8_EXPERT_COUNT],
    feats_q20: &[i64],
) -> (usize, usize, i64) {
    let mut best_idx = 0usize;
    let mut best_score: i128 = i128::MIN;
    let mut second_idx = 1usize;
    let mut second_score: i128 = i128::MIN;

    for exp_id in 0..SNI8_EXPERT_COUNT {
        let w_row = &weights_q16[exp_id];
        let n = w_row.len().min(feats_q20.len());
        let mut acc: i128 = bias_q36[exp_id] as i128;
        for j in 0..n {
            acc += (w_row[j] as i128) * (feats_q20[j] as i128);
        }
        if acc > best_score {
            second_score = best_score;
            second_idx = best_idx;
            best_score = acc;
            best_idx = exp_id;
        } else if acc > second_score {
            second_score = acc;
            second_idx = exp_id;
        }
    }

    let diff_q36 = (best_score - second_score).max(0);
    let diff_q20 = (diff_q36 >> 16).min(i64::MAX as i128) as i64;
    (best_idx, second_idx, diff_q20)
}

/// 순수 `i64` 정수 내적 Top-1 전문가 선택
pub fn route_top_one_q36(
    weights_q16: &[Vec<i32>; SNI8_EXPERT_COUNT],
    bias_q36: &[i64; SNI8_EXPERT_COUNT],
    feats_q20: &[i64],
) -> usize {
    route_top_two_q36(weights_q16, bias_q36, feats_q20).0
}

impl ZeroFp32SnnModel {
    /// `.snni8` / `.snnbin` (`SNI8` 매직) 파일에서 Zero-FP32 모델 로드
    pub fn load_from_file(path: &str) -> Result<Self, String> {
        let file = File::open(path).map_err(|e| format!("SNI8 가중치 열기 실패({path}): {e}"))?;
        let file_len = file
            .metadata()
            .map_err(|e| format!("SNI8 파일 크기 확인 실패: {e}"))?
            .len();
        if file_len < 48 || file_len > MAX_SNI8_FILE_BYTES {
            return Err(format!("유효하지 않은 SNI8 파일 크기입니다: {file_len}"));
        }
        let mut reader = BufReader::new(file);
        let mut model = Self::from_reader(&mut reader, Some(file_len))?;
        if model.format_version == SNI8_VERSION_V6
            && std::env::var("SYNAPSE_SNN_DISABLE_PARVO_PEER").ok().as_deref() != Some("1")
        {
            if let Some(parent) = std::path::Path::new(path).parent() {
                let peer_path = parent.join(SNI8_V6_PARVO_PEER_FILENAME);
                if peer_path.exists() && peer_path != std::path::Path::new(path) {
                    if let Some(peer_str) = peer_path.to_str() {
                        if let Ok(peer_model) = Self::load_from_file(peer_str) {
                            if peer_model.format_version == SNI8_VERSION_V4 {
                                model.parvo_h32_peer = Some(Box::new(peer_model));
                            }
                        }
                    }
                }
            }
        }
        Ok(model)
    }

    pub fn from_reader(reader: &mut impl Read, exact_file_len: Option<u64>) -> Result<Self, String> {
        let mut magic = [0u8; 4];
        reader
            .read_exact(&mut magic)
            .map_err(|e| format!("SNI8 매직 읽기 실패: {e}"))?;
        if &magic != SNI8_MAGIC {
            return Err("유효한 SNI8 매직 헤더가 아닙니다.".to_string());
        }

        let version = read_u32(reader)?;
        if !matches!(version, SNI8_VERSION_V3 | SNI8_VERSION_V4 | SNI8_VERSION_V6) {
            return Err(format!("지원하지 않는 SNI8 버전입니다: {version}"));
        }

        let vocab_size = read_u32(reader)? as usize;
        let time_steps = read_u32(reader)? as usize;
        let c1 = read_u32(reader)? as usize;
        let c2 = read_u32(reader)? as usize;
        let c3 = read_u32(reader)? as usize;
        let d_model = read_u32(reader)? as usize;
        let num_heads = read_u32(reader)? as usize;
        let num_blocks = read_u32(reader)? as usize;
        let stem_leak_q12_u32 = read_u32(reader)?;
        let attn_scale_q14 = read_u32(reader)?;

        if !(1..=4096).contains(&vocab_size)
            || !(1..=16).contains(&time_steps)
            || !(1..=1024).contains(&c1)
            || !(1..=1024).contains(&c2)
            || !(1..=1024).contains(&c3)
            || !(1..=1024).contains(&d_model)
            || num_heads == 0
            || d_model % num_heads != 0
            || !(1..=12).contains(&num_blocks)
            || stem_leak_q12_u32 > 4096
            || attn_scale_q14 == 0
        {
            return Err("유효하지 않은 SNI8 모델 헤더 차원/스케일입니다.".to_string());
        }
        if matches!(version, SNI8_VERSION_V4 | SNI8_VERSION_V6) && time_steps != 4 {
            return Err("SNI8 MoE 모델은 T=4 타임스텝이어야 합니다.".to_string());
        }
        if version == SNI8_VERSION_V3 {
            if let Some(actual_len) = exact_file_len {
                let expected = expected_sni8_bytes(
                    version,
                    vocab_size as u64,
                    c1 as u64,
                    c2 as u64,
                    c3 as u64,
                    d_model as u64,
                    num_blocks as u64,
                    0,
                );
                if actual_len != expected {
                    return Err(format!(
                        "SNI8 v3 파일 길이가 유효하지 않습니다: {actual_len} (기대값 {expected})"
                    ));
                }
            }
        }

        let stem_leak_q12 = stem_leak_q12_u32 as u16;
        let conv1 = read_dense_conv(reader, c1, 1, 2, 2)?;
        let conv2 = read_spike_conv(reader, c2, c1, 2, 1)?;
        let conv3 = read_spike_conv(reader, c3, c2, 2, 1)?;

        let (primary, moe) = if matches!(version, SNI8_VERSION_V4 | SNI8_VERSION_V6) {
            let shared_gate_q8 = if version == SNI8_VERSION_V6 {
                let sg = read_u32(reader)?;
                if sg > 256 {
                    return Err(format!("유효하지 않은 SNI8 v6 shared_gate_q8입니다: {sg}"));
                }
                sg as u16
            } else {
                0u16
            };
            let router_feat_dim = read_u32(reader)? as usize;
            let allowed_chan = ROUTER_BASE_FEATURES + c3;
            let allowed_multi = ROUTER_BASE_FEATURES + c3 + c1 + c2 + ROUTER_GEOM_FEATURES;
            if router_feat_dim != ROUTER_BASE_FEATURES
                && router_feat_dim != allowed_chan
                && router_feat_dim != allowed_multi
            {
                return Err(format!(
                    "지원하지 않는 SNI8 MoE 라우터 차원입니다: {router_feat_dim}"
                ));
            }
            if let Some(actual_len) = exact_file_len {
                let expected = expected_sni8_bytes(
                    version,
                    vocab_size as u64,
                    c1 as u64,
                    c2 as u64,
                    c3 as u64,
                    d_model as u64,
                    num_blocks as u64,
                    router_feat_dim as u64,
                );
                if actual_len != expected {
                    return Err(format!(
                        "SNI8 v{version} 파일 길이가 유효하지 않습니다: {actual_len} (기대값 {expected})"
                    ));
                }
            }

            let mut router_weights_q16: [Vec<i32>; SNI8_EXPERT_COUNT] =
                std::array::from_fn(|_| Vec::new());
            let mut router_bias_q36 = [0i64; SNI8_EXPERT_COUNT];
            for exp_id in 0..SNI8_EXPERT_COUNT {
                router_weights_q16[exp_id] = read_i32_vec(reader, router_feat_dim)?;
                router_bias_q36[exp_id] = read_i64(reader)?;
            }

            let is_v6 = version == SNI8_VERSION_V6;
            let mut read_one_expert = || -> Result<IntSnnExpert, String> {
                let exp_leak = read_u32(reader)?;
                if exp_leak > 4096 {
                    return Err("잘못된 SNI8 MoE 전문가 leak_q12입니다.".to_string());
                }
                Self::read_expert(
                    reader,
                    c3,
                    d_model,
                    num_blocks,
                    vocab_size,
                    exp_leak as u16,
                    is_v6,
                )
            };
            let shared_expert = if is_v6 {
                Some(Box::new(read_one_expert()?))
            } else {
                None
            };
            let print_exp = read_one_expert()?;
            let others = [read_one_expert()?, read_one_expert()?, read_one_expert()?];
            (
                print_exp,
                Some(IntSnnMoe {
                    router_feat_dim,
                    router_weights_q16,
                    router_bias_q36,
                    others,
                    shared_expert,
                    shared_gate_q8,
                }),
            )
        } else {
            let exp = Self::read_expert(
                reader,
                c3,
                d_model,
                num_blocks,
                vocab_size,
                stem_leak_q12,
                false,
            )?;
            (exp, None)
        };

        Ok(Self {
            vocab_size,
            time_steps,
            c1,
            c2,
            c3,
            d_model,
            num_heads,
            num_blocks,
            format_version: version,
            stem_leak_q12,
            attn_scale_q14,
            conv1,
            conv2,
            conv3,
            primary,
            moe,
            parvo_h32_peer: None,
        })
    }

    fn read_expert(
        reader: &mut impl Read,
        c3: usize,
        d_model: usize,
        num_blocks: usize,
        vocab_size: usize,
        leak_q12: u16,
        has_vband_proj: bool,
    ) -> Result<IntSnnExpert, String> {
        let conv4_out_c = if has_vband_proj { d_model.min(320) } else { d_model };
        let conv4 = read_spike_conv(reader, conv4_out_c, c3, 2, 1)?;
        let vband_proj = if has_vband_proj {
            Some(read_residual_linear(
                reader,
                d_model,
                SNI8_V6_VERTICAL_BANDS * conv4_out_c,
            )?)
        } else {
            None
        };
        let ffn_dim = d_model * 2;
        let mut blocks = Vec::with_capacity(num_blocks);

        for _ in 0..num_blocks {
            let pos_in_theta_q12 = read_i32_vec(reader, d_model)?;
            if pos_in_theta_q12.iter().any(|&t| t <= 0) {
                return Err("SNI8 pos_in_theta_q12는 양수여야 합니다.".to_string());
            }
            let pos_w_i8 = read_i8_vec(reader, 5 * d_model)?;
            let pos_unit_q20 = read_u32_vec(reader, d_model)?;
            let pos_bias_q12 = read_i32_vec(reader, d_model)?;
            let pos_dwconv = IntPosDwConv1d {
                d_model,
                in_theta_q12: pos_in_theta_q12,
                weight_k_major_i8: pos_w_i8,
                unit_q20: pos_unit_q20,
                bias_q12: pos_bias_q12,
            };

            let in_theta_q12 = read_i32_vec(reader, d_model)?;
            if in_theta_q12.iter().any(|&t| t <= 0) {
                return Err("SNI8 in_theta_q12는 양수여야 합니다.".to_string());
            }
            let q_proj = read_spike_linear(reader, d_model, d_model)?;
            let k_proj = read_spike_linear(reader, d_model, d_model)?;
            let v_proj = read_spike_linear(reader, d_model, d_model)?;
            let attn_theta_q14 = read_i32_vec(reader, d_model)?;
            if attn_theta_q14.iter().any(|&t| t <= 0) {
                return Err("SNI8 attn_theta_q14는 양수여야 합니다.".to_string());
            }
            let out_proj = read_residual_linear(reader, d_model, d_model)?;
            let ff_in_theta_q12 = read_i32_vec(reader, d_model)?;
            if ff_in_theta_q12.iter().any(|&t| t <= 0) {
                return Err("SNI8 ff_in_theta_q12는 양수여야 합니다.".to_string());
            }
            let ff1 = read_spike_linear(reader, ffn_dim, d_model)?;
            let ff2 = read_residual_linear(reader, d_model, ffn_dim)?;

            blocks.push(IntSdsaBlock {
                pos_dwconv,
                in_theta_q12,
                q_proj,
                k_proj,
                v_proj,
                attn_theta_q14,
                out_proj,
                ff_in_theta_q12,
                ff1,
                ff2,
            });
        }

        let head_theta_q12 = read_i32_vec(reader, d_model)?;
        if head_theta_q12.iter().any(|&t| t <= 0) {
            return Err("SNI8 head_theta_q12는 양수여야 합니다.".to_string());
        }
        let ctc_w_len = vocab_size
            .checked_mul(d_model)
            .ok_or_else(|| "SNI8 CTC 크기 오버플로".to_string())?;
        let ctc_weight_i8 = read_i8_vec(reader, ctc_w_len)?;
        let ctc_unit_q20 = read_u32_vec(reader, vocab_size)?;
        let ctc_bias_q12 = read_i32_vec(reader, vocab_size)?;

        Ok(IntSnnExpert {
            leak_q12,
            conv4,
            vband_proj,
            blocks,
            head_theta_q12,
            ctc_head: IntCtcHead {
                out_d: vocab_size,
                in_d: d_model,
                weight_i8: ctc_weight_i8,
                unit_q20: ctc_unit_q20,
                bias_q12: ctc_bias_q12,
            },
        })
    }

    #[inline]
    pub fn input_height(&self) -> usize {
        if self.format_version == SNI8_VERSION_V6 {
            MODEL_INPUT_HEIGHT_V6
        } else {
            MODEL_INPUT_HEIGHT
        }
    }

    #[inline]
    pub fn max_input_width(&self) -> usize {
        if self.format_version == SNI8_VERSION_V6 {
            MAX_INPUT_WIDTH_V6
        } else {
            MAX_INPUT_WIDTH
        }
    }

    #[inline]
    pub fn wide_split_threshold_px(&self) -> usize {
        if self.format_version == SNI8_VERSION_V6 {
            WIDE_LINE_SPLIT_THRESHOLD_V6_PX
        } else {
            WIDE_LINE_SPLIT_THRESHOLD_PX
        }
    }

    #[inline]
    pub fn wide_target_chunk_px(&self) -> usize {
        if self.format_version == SNI8_VERSION_V6 {
            WIDE_LINE_TARGET_CHUNK_V6_PX
        } else {
            WIDE_LINE_TARGET_CHUNK_PX
        }
    }

    #[inline]
    pub fn preprocess_for_model(
        &self,
        pixels: &[u8],
        src_w: usize,
        src_h: usize,
    ) -> (Vec<u8>, usize, usize) {
        Self::preprocess_line_u8_with_dims(
            pixels,
            src_w,
            src_h,
            self.input_height(),
            self.max_input_width(),
        )
    }

    pub fn expert_count(&self) -> usize {
        if self.moe.is_some() {
            SNI8_EXPERT_COUNT
        } else {
            1
        }
    }

    pub fn expert(&self, id: usize) -> &IntSnnExpert {
        if id == 0 {
            &self.primary
        } else {
            &self.moe.as_ref().expect("유효한 MoE 전문가").others[id - 1]
        }
    }

    /// 상주 가중치 텐서들의 실제 물리 RAM 바이트 수 (`f32` 가중치 = 0 바이트)
    pub fn memory_footprint_bytes(&self) -> usize {
        let dense_conv_b = |c: &IntDenseConv2d| -> usize {
            c.weight_i8.len() + (c.bias_i32.len() + c.theta_i32.len()) * 4
        };
        let spike_conv_b = |c: &IntSpikeConv2d| -> usize {
            c.weight_scatter_i8.len() + (c.bias_i32.len() + c.theta_i32.len()) * 4
        };
        let spike_lin_b = |l: &IntSpikeLinear| -> usize {
            l.weight_t_i8.len() + (l.bias_i32.len() + l.theta_i32.len()) * 4
        };
        let res_lin_b = |l: &IntResidualLinear| -> usize {
            l.weight_t_i8.len() + (l.unit_q20.len() + l.bias_q12.len()) * 4
        };
        let tail_b = |exp: &IntSnnExpert| -> usize {
            let vband_b = exp.vband_proj.as_ref().map_or(0, res_lin_b);
            let mut sum = spike_conv_b(&exp.conv4)
                + vband_b
                + exp.head_theta_q12.len() * 4
                + exp.ctc_head.weight_i8.len()
                + (exp.ctc_head.unit_q20.len() + exp.ctc_head.bias_q12.len()) * 4;
            for blk in &exp.blocks {
                sum += blk.pos_dwconv.in_theta_q12.len() * 4
                    + blk.pos_dwconv.weight_k_major_i8.len()
                    + (blk.pos_dwconv.unit_q20.len() + blk.pos_dwconv.bias_q12.len()) * 4;
                sum += (blk.in_theta_q12.len()
                    + blk.attn_theta_q14.len()
                    + blk.ff_in_theta_q12.len())
                    * 4;
                sum += spike_lin_b(&blk.q_proj)
                    + spike_lin_b(&blk.k_proj)
                    + spike_lin_b(&blk.v_proj)
                    + res_lin_b(&blk.out_proj)
                    + spike_lin_b(&blk.ff1)
                    + res_lin_b(&blk.ff2);
            }
            sum
        };

        let mut total = dense_conv_b(&self.conv1)
            + spike_conv_b(&self.conv2)
            + spike_conv_b(&self.conv3)
            + tail_b(&self.primary);
        if let Some(ref moe) = self.moe {
            total += moe
                .router_weights_q16
                .iter()
                .map(|r| r.len() * 4 + 8)
                .sum::<usize>();
            if let Some(ref sh) = moe.shared_expert {
                total += tail_b(sh);
            }
            total += moe.others.iter().map(tail_b).sum::<usize>();
        }
        if let Some(ref peer) = self.parvo_h32_peer {
            total += peer.memory_footprint_bytes();
        }
        total
    }

    /// 100% 순수 정수(`Q16`/`Q8`) 고정소수점 기하·조명 정규화 및 빌리니어 리사이즈 (`0=여백 .. 255=잉크`, `f32` 연산 0회)
    /// - 정상 백색 배경 수평 인쇄 줄은 기존 `255 - gray` 출력과 100% 비트 일치 유지
    /// - 카메라 불균일 그림자·회색 음영 배경 및 기울어진 손글씨/실사 기준선을 단일 패스 순수 정수로 평탄화
    pub fn preprocess_line_u8(
        pixels: &[u8],
        src_w: usize,
        src_h: usize,
    ) -> (Vec<u8>, usize, usize) {
        Self::preprocess_line_u8_with_dims(pixels, src_w, src_h, MODEL_INPUT_HEIGHT, MAX_INPUT_WIDTH)
    }

    pub fn preprocess_line_u8_with_dims(
        pixels: &[u8],
        src_w: usize,
        src_h: usize,
        dst_h: usize,
        max_w: usize,
    ) -> (Vec<u8>, usize, usize) {
        let dst_h = dst_h.clamp(16, 128);
        let max_w = max_w.max(MIN_INPUT_WIDTH);
        let denom_h = src_h.max(1);
        let raw_w_unclamped = (src_w * dst_h * 2 + denom_h) / (2 * denom_h);
        let raw_w = raw_w_unclamped.clamp(MIN_INPUT_WIDTH, max_w);
        let pad_w = raw_w.div_ceil(WIDTH_ALIGN_MULTIPLE) * WIDTH_ALIGN_MULTIPLE;
        let mut out = vec![0u8; dst_h * pad_w];

        if src_w == 0 || src_h == 0 || pixels.len() < src_w.saturating_mul(src_h) {
            return (out, dst_h, pad_w);
        }

        // 1) 가로 스트립별 국소 배경 밝기 및 전체 전경 최솟값 측정 (순수 정수)
        let num_strips = (src_w / 24).clamp(1, 8);
        let mut strip_bg = [255u8; 8];
        let mut global_fg_min = 255u8;
        let mut min_strip_bg = 255u8;
        let mut max_strip_bg = 0u8;

        for s in 0..num_strips {
            let sx0 = (s * src_w) / num_strips;
            let sx1 = (((s + 1) * src_w) / num_strips).max(sx0 + 1).min(src_w);
            let mut m1 = 0u8;
            let mut m2 = 0u8;
            // 상·하단 가장자리 행 및 2픽셀 간격 샘플로 국소 용지 배경 추정
            for y in 0..src_h {
                let row = &pixels[y * src_w..y * src_w + src_w];
                let is_border_y = y <= 1 || y + 2 >= src_h;
                let step_x = if is_border_y { 1 } else { 2 };
                let mut x = sx0;
                while x < sx1 {
                    let v = row[x];
                    if v < global_fg_min {
                        global_fg_min = v;
                    }
                    if v >= m1 {
                        m2 = m1;
                        m1 = v;
                    } else if v > m2 {
                        m2 = v;
                    }
                    x += step_x;
                }
            }
            let bg_est = m2.max(m1.saturating_sub(4)).clamp(RETINA_LOCAL_BG_MIN, 255);
            strip_bg[s] = bg_est;
            if bg_est < min_strip_bg {
                min_strip_bg = bg_est;
            }
            if bg_est > max_strip_bg {
                max_strip_bg = bg_est;
            }
        }

        // 정상 백색 고대비 크롭(min_strip_bg >= 246 && global_fg_min <= 145) 또는 단색 더미 패치는 원본 분포 100% 보존
        let raw_span = max_strip_bg.saturating_sub(global_fg_min);
        let need_local_illum = raw_span >= 14 && (min_strip_bg < 246 || raw_span < 110);

        // 2) 순수 정수 구간별 기준선 기울기 추정 (Integer STN Baseline Rectification)
        let mut use_baseline_rectify = false;
        let mut band_dy_q16 = [0i64; 4];
        if src_w >= src_h.saturating_mul(3) && src_h >= 20 {
            let mut cy_q8 = [0i64; 4];
            let mut valid_bands = true;
            let mut top_touch = false;
            let mut bot_touch = false;

            for b in 0..4usize {
                let bx0 = (b * src_w) / 4;
                let bx1 = (((b + 1) * src_w) / 4).max(bx0 + 1);
                let s_idx = (b * num_strips) / 4;
                let thr = strip_bg[s_idx].saturating_sub(28);
                let mut sum_wy: u64 = 0;
                let mut sum_w: u64 = 0;
                for y in 0..src_h {
                    let row = &pixels[y * src_w..y * src_w + src_w];
                    for x in bx0..bx1 {
                        let px = row[x];
                        if px < thr {
                            let w_ink = (thr - px) as u64;
                            sum_wy += (y as u64) * w_ink;
                            sum_w += w_ink;
                            if y <= 1 {
                                top_touch = true;
                            }
                            if y + 2 >= src_h {
                                bot_touch = true;
                            }
                        }
                    }
                }
                if sum_w < (src_h as u64) * 12 {
                    valid_bands = false;
                    break;
                }
                cy_q8[b] = (((sum_wy << 8) + (sum_w >> 1)) / sum_w) as i64;
            }

            if valid_bands && !(top_touch && bot_touch) {
                let monotonic_up =
                    cy_q8[0] <= cy_q8[1] + 128 && cy_q8[1] <= cy_q8[2] + 128 && cy_q8[2] <= cy_q8[3] + 128;
                let monotonic_dn =
                    cy_q8[0] + 128 >= cy_q8[1] && cy_q8[1] + 128 >= cy_q8[2] && cy_q8[2] + 128 >= cy_q8[3];
                let total_tilt_q8 = (cy_q8[3] - cy_q8[0]).abs();
                // 4등분 중심 간 거리는 전체 폭의 3/4이므로 11%(실제 양끝 ~14.5% 기울기) 이상부터 수평 보정 가동
                if (monotonic_up || monotonic_dn) && total_tilt_q8 * 100 >= ((src_h as i64) << 8) * 11 {
                    let mean_cy_q8 = (cy_q8[0] + cy_q8[1] + cy_q8[2] + cy_q8[3]) / 4;
                    let max_shift_q16 = (((src_h as i64) * 32) / 100) << 16;
                    for b in 0..4usize {
                        band_dy_q16[b] =
                            ((cy_q8[b] - mean_cy_q8) << 8).clamp(-max_shift_q16, max_shift_q16);
                    }
                    use_baseline_rectify = true;
                }
            }
        }

        // 3) x축 고정소수점 좌표·가중치·국소 배경·기준선 오프셋을 1회 사전 계산
        let mut x_coords: Vec<(usize, usize, u32, u32, u8, i64)> = Vec::with_capacity(raw_w);
        let max_sx_q16 = ((src_w - 1) as i64) << 16;
        for dx in 0..raw_w {
            let num_x = ((2 * dx + 1) as i64) * (src_w as i64) * 32768 - (raw_w as i64) * 32768;
            let sx_q16 = (num_x / (raw_w as i64)).clamp(0, max_sx_q16);
            let x0 = (sx_q16 >> 16) as usize;
            let x1 = (x0 + 1).min(src_w - 1);
            let wx = ((sx_q16 & 0xFFFF) >> 8) as u32;
            let wx0 = 256 - wx;

            let local_bg = if need_local_illum {
                if num_strips == 1 {
                    strip_bg[0]
                } else {
                    let pos_q8 = ((dx * (num_strips - 1)) << 8) / raw_w.max(1);
                    let si = (pos_q8 >> 8).min(num_strips - 1);
                    let si_next = (si + 1).min(num_strips - 1);
                    let frac = (pos_q8 & 0xFF) as u32;
                    (((strip_bg[si] as u32) * (256 - frac) + (strip_bg[si_next] as u32) * frac + 128) >> 8)
                        as u8
                }
            } else {
                255u8
            };

            let dy_shift_q16 = if use_baseline_rectify {
                // 각 밴드의 중심은 raw_w의 (1/8, 3/8, 5/8, 7/8)에 위치하므로 중심 기준 구간 선형 보간·외삽 수행
                let u_q8 = (((dx as i64) * 4 * 256) / (raw_w.max(1) as i64)) - 128;
                if u_q8 <= 0 {
                    band_dy_q16[0] + (((band_dy_q16[1] - band_dy_q16[0]) * u_q8) >> 8)
                } else if u_q8 >= 3 * 256 {
                    let tail_q8 = u_q8 - 3 * 256;
                    band_dy_q16[3] + (((band_dy_q16[3] - band_dy_q16[2]) * tail_q8) >> 8)
                } else {
                    let bi = (u_q8 >> 8) as usize;
                    let frac = u_q8 & 0xFF;
                    (band_dy_q16[bi] * (256 - frac) + band_dy_q16[bi + 1] * frac) >> 8
                }
            } else {
                0
            };

            x_coords.push((x0, x1, wx0, wx, local_bg, dy_shift_q16));
        }

        let max_sy_q16 = ((src_h - 1) as i64) << 16;
        let contrast_span = max_strip_bg.saturating_sub(global_fg_min).max(24) as u32;
        let boost_low_contrast = max_strip_bg.saturating_sub(global_fg_min) < 110;

        for dy in 0..dst_h {
            let num_y = ((2 * dy + 1) as i64) * (src_h as i64) * 32768 - (dst_h as i64) * 32768;
            let base_sy_q16 = num_y / (dst_h as i64);

            if !use_baseline_rectify && !need_local_illum {
                let sy_q16 = base_sy_q16.clamp(0, max_sy_q16);
                let y0 = (sy_q16 >> 16) as usize;
                let y1 = (y0 + 1).min(src_h - 1);
                let wy = ((sy_q16 & 0xFFFF) >> 8) as u32;
                let wy0 = 256 - wy;

                let row0 = &pixels[y0 * src_w..(y0 + 1) * src_w];
                let row1 = &pixels[y1 * src_w..(y1 + 1) * src_w];
                let dst_row = &mut out[dy * pad_w..dy * pad_w + raw_w];

                for (dx, &(x0, x1, wx0, wx, _, _)) in x_coords.iter().enumerate() {
                    let top = (row0[x0] as u32) * wx0 + (row0[x1] as u32) * wx;
                    let bot = (row1[x0] as u32) * wx0 + (row1[x1] as u32) * wx;
                    let gray = (top * wy0 + bot * wy + 32768) >> 16;
                    dst_row[dx] = 255u8.saturating_sub(gray.min(255) as u8);
                }
            } else {
                let dst_row = &mut out[dy * pad_w..dy * pad_w + raw_w];
                for (dx, &(x0, x1, wx0, wx, local_bg, dy_shift_q16)) in x_coords.iter().enumerate() {
                    let sy_raw = base_sy_q16 + dy_shift_q16;
                    if sy_raw < 0 || sy_raw > max_sy_q16 {
                        dst_row[dx] = 0;
                        continue;
                    }
                    let y0 = (sy_raw >> 16) as usize;
                    let y1 = (y0 + 1).min(src_h - 1);
                    let wy = ((sy_raw & 0xFFFF) >> 8) as u32;
                    let wy0 = 256 - wy;

                    let top = (pixels[y0 * src_w + x0] as u32) * wx0
                        + (pixels[y0 * src_w + x1] as u32) * wx;
                    let bot = (pixels[y1 * src_w + x0] as u32) * wx0
                        + (pixels[y1 * src_w + x1] as u32) * wx;
                    let gray = ((top * wy0 + bot * wy + 32768) >> 16).min(255);

                    let bg_u32 = (local_bg as u32).max(1);
                    let noise_cut = bg_u32.saturating_sub(12);
                    if gray >= noise_cut {
                        dst_row[dx] = 0;
                    } else if boost_low_contrast {
                        let diff = bg_u32 - gray;
                        let stretched = ((diff * 235) / contrast_span).min(255);
                        dst_row[dx] = stretched as u8;
                    } else {
                        let norm_ink = ((bg_u32 - gray) * 255 + (bg_u32 >> 1)) / bg_u32;
                        dst_row[dx] = norm_ink.min(255) as u8;
                    }
                }
            }
        }

        (out, dst_h, pad_w)
    }

    /// 양자화 인지 비트 일치 라우터 보정용: 실제 정수 스템(`Conv1..3`) 통과 후 `Q20` 다중층 라우터 특징(`464D`) 추출
    pub fn extract_router_features_q20(
        &self,
        pixels: &[u8],
        width: usize,
        height: usize,
    ) -> Vec<i64> {
        let (ink_u8, in_h, in_w) = self.preprocess_for_model(pixels, width, height);
        let active_steps = self.time_steps.max(1);
        let (c1_cur, h1, w1) = int_conv2d_dense(&self.conv1, &ink_u8, in_h, in_w);
        let s1 = apply_int_lif_repeated_channelwise(
            &c1_cur,
            self.conv1.out_c,
            h1 * w1,
            active_steps,
            self.stem_leak_q12,
            &self.conv1.theta_i32,
        );
        let (s2, h2, w2) =
            int_conv2d_spiking_sequence(&self.conv2, &s1, h1, w1, active_steps, self.stem_leak_q12);
        let (s3, h3, w3) =
            int_conv2d_spiking_sequence(&self.conv3, &s2, h2, w2, active_steps, self.stem_leak_q12);
        let full_dim = ROUTER_BASE_FEATURES + self.c3 + self.c1 + self.c2 + ROUTER_GEOM_FEATURES;
        spike_multiscale_router_features_q20(
            &ink_u8, in_h, in_w, &s1, self.c1, h1, w1, &s2, self.c2, h2, w2, &s3, self.c3, h3, w3,
            full_dim,
        )
    }

    /// 공유 `s3` 특징 위에서 특정 전문가(`expert_id`) 테일만 실행하여 시간 합산 스파이크 카운트를 반환
    fn run_expert_tail_int(
        &self,
        expert_id: usize,
        s3: &[Vec<u8>],
        h3: usize,
        w3: usize,
        active_steps: usize,
    ) -> (Vec<u8>, usize, u64, u64) {
        self.run_expert_ref_tail_int(self.expert(expert_id), s3, h3, w3, active_steps)
    }

    fn run_expert_ref_tail_int(
        &self,
        expert: &IntSnnExpert,
        s3: &[Vec<u8>],
        h3: usize,
        w3: usize,
        active_steps: usize,
    ) -> (Vec<u8>, usize, u64, u64) {
        let mut tail_spikes: u64 = 0;
        let mut tail_neurons: u64 = 0;

        let (s4, h4, w4) =
            int_conv2d_spiking_sequence(&expert.conv4, s3, h3, w3, active_steps, expert.leak_q12);
        track_spikes_u64(&s4, &mut tail_spikes, &mut tail_neurons);

        let seq_len = w4;
        let d = self.d_model;
        let mut x_q12 = project_s4_to_x_q12(expert, &s4, h4, w4, d, active_steps);

        let head_dim = d / self.num_heads;
        let seq_i32 = seq_len.max(1) as i32;
        let mut acc_c = vec![0i32; d];
        let mut scaled_theta = vec![0i32; d];
        let mut kv = vec![0u32; head_dim * head_dim];
        let mut acc = vec![0u32; head_dim];
        let mut attn_mem = vec![0i32; seq_len * d];

        for blk in &expert.blocks {
            let s_pos_in = apply_int_lif_sequence_tokenwise(
                &x_q12,
                seq_len,
                d,
                expert.leak_q12,
                &blk.pos_dwconv.in_theta_q12,
            );
            track_spikes_u64(&s_pos_in, &mut tail_spikes, &mut tail_neurons);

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
                            round_shr_i64(
                                (acc_c[c] as i64) * (blk.pos_dwconv.unit_q20[c] as i64),
                                8,
                            )
                        } else {
                            0
                        };
                        dst_l[c] += blk.pos_dwconv.bias_q12[c] + delta;
                    }
                }
            }

            let s_in = apply_int_lif_sequence_tokenwise(
                &x_q12,
                seq_len,
                d,
                expert.leak_q12,
                &blk.in_theta_q12,
            );
            track_spikes_u64(&s_in, &mut tail_spikes, &mut tail_neurons);

            let q_s = int_spike_linear_lif(&blk.q_proj, &s_in, seq_len, expert.leak_q12);
            let k_s = int_spike_linear_lif(&blk.k_proj, &s_in, seq_len, expert.leak_q12);
            let v_s = int_spike_linear_lif(&blk.v_proj, &s_in, seq_len, expert.leak_q12);
            track_spikes_u64(&q_s, &mut tail_spikes, &mut tail_neurons);
            track_spikes_u64(&k_s, &mut tail_spikes, &mut tail_neurons);
            track_spikes_u64(&v_s, &mut tail_spikes, &mut tail_neurons);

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

                for h_idx in 0..self.num_heads {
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
                            let cur = (acc[d2] as i64 * self.attn_scale_q14 as i64)
                                .min(i32::MAX as i64 / 2) as i32;
                            let v = mul_leak_q12(attn_mem[idx], expert.leak_q12).saturating_add(cur);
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
            track_spikes_u64(&attn_s, &mut tail_spikes, &mut tail_neurons);

            int_residual_linear_add_inplace(&blk.out_proj, &attn_s, seq_len, &mut x_q12);

            let s_ff_in = apply_int_lif_sequence_tokenwise(
                &x_q12,
                seq_len,
                d,
                expert.leak_q12,
                &blk.ff_in_theta_q12,
            );
            track_spikes_u64(&s_ff_in, &mut tail_spikes, &mut tail_neurons);

            let ff1_s = int_spike_linear_lif(&blk.ff1, &s_ff_in, seq_len, expert.leak_q12);
            track_spikes_u64(&ff1_s, &mut tail_spikes, &mut tail_neurons);

            int_residual_linear_add_inplace(&blk.ff2, &ff1_s, seq_len, &mut x_q12);
        }

        let s_out = apply_int_lif_sequence_tokenwise(
            &x_q12,
            seq_len,
            d,
            expert.leak_q12,
            &expert.head_theta_q12,
        );
        track_spikes_u64(&s_out, &mut tail_spikes, &mut tail_neurons);

        let mut spike_counts = vec![0u8; seq_len * d];
        for t in 0..active_steps {
            let st = &s_out[t];
            for idx in 0..(seq_len * d) {
                spike_counts[idx] += st[idx];
            }
        }

        (spike_counts, seq_len, tail_spikes, tail_neurons)
    }

    /// 공유 스템 + 라우팅된 전문가로 CTC 직전 시간축 합산 정수 스파이크 피처 추출 (`f32` 0회)
    pub fn forward_routed_features_with_steps_int(
        &self,
        ink_u8: &[u8],
        in_h: usize,
        in_w: usize,
        steps: usize,
        route: bool,
    ) -> RoutedIntLineFeatures {
        let active_steps = steps.clamp(1, self.time_steps.max(1));
        let mut total_spikes: u64 = 0;
        let mut total_neurons: u64 = 0;

        // 1. Conv1 (`u8` 잉크 -> `i32` 정적 전류 -> `T`스텝 정수 LIF)
        let (c1_cur, h1, w1) = int_conv2d_dense(&self.conv1, ink_u8, in_h, in_w);
        let s1 = apply_int_lif_repeated_channelwise(
            &c1_cur,
            self.conv1.out_c,
            h1 * w1,
            active_steps,
            self.stem_leak_q12,
            &self.conv1.theta_i32,
        );
        track_spikes_u64(&s1, &mut total_spikes, &mut total_neurons);

        // 2. Conv2..3 (곱셈 없는 `i8 -> i32` SIMD 스캐터 + 정수 LIF)
        let (s2, h2, w2) =
            int_conv2d_spiking_sequence(&self.conv2, &s1, h1, w1, active_steps, self.stem_leak_q12);
        track_spikes_u64(&s2, &mut total_spikes, &mut total_neurons);

        let (s3, h3, w3) =
            int_conv2d_spiking_sequence(&self.conv3, &s2, h2, w2, active_steps, self.stem_leak_q12);
        track_spikes_u64(&s3, &mut total_spikes, &mut total_neurons);

        // 3. MoE 다중층 순수 정수 라우터 (8D / 264D / 464D 자동 호환)
        let expert_id = if route {
            self.moe.as_ref().map_or(0, |moe| {
                let feats_q20 = spike_multiscale_router_features_q20(
                    ink_u8,
                    in_h,
                    in_w,
                    &s1,
                    self.c1,
                    h1,
                    w1,
                    &s2,
                    self.c2,
                    h2,
                    w2,
                    &s3,
                    self.c3,
                    h3,
                    w3,
                    moe.router_feat_dim,
                );
                route_top_one_q36(&moe.router_weights_q16, &moe.router_bias_q36, &feats_q20)
            })
        } else {
            0
        };

        let (spike_counts, seq_len, tail_spikes, tail_neurons) =
            self.run_expert_tail_int(expert_id, &s3, h3, w3, active_steps);
        total_spikes += tail_spikes;
        total_neurons += tail_neurons;

        RoutedIntLineFeatures {
            expert_id,
            spike_counts,
            active_steps,
            seq_len,
            total_spikes,
            total_neurons,
        }
    }

    /// AVX2 `_mm256_maddubs_epi16` + 여백 타임스텝 고속 스킵 기반 순수 정수 Q12 CTC Readout
    pub fn linear_expert_ctc_head_q12(
        &self,
        expert_id: usize,
        spike_counts: &[u8],
        active_steps: usize,
        seq_len: usize,
    ) -> Vec<i32> {
        Self::linear_ctc_head_ref_q12(&self.expert(expert_id).ctc_head, spike_counts, active_steps, seq_len)
    }

    pub fn linear_ctc_head_ref_q12(
        ctc: &IntCtcHead,
        spike_counts: &[u8],
        active_steps: usize,
        seq_len: usize,
    ) -> Vec<i32> {
        let in_d = ctc.in_d;
        let out_d = ctc.out_d;
        let mut logits_q12 = vec![0i32; seq_len * out_d];
        let steps_safe = active_steps.max(1);

        for l in 0..seq_len {
            let x_l = &spike_counts[l * in_d..(l + 1) * in_d];
            let y_l = &mut logits_q12[l * out_d..(l + 1) * out_d];

            // 무발화 여백 프레임 즉시 스킵 (271x256 내적 전체 생략)
            if x_l.iter().all(|&v| v == 0) {
                y_l.copy_from_slice(&ctc.bias_q12);
                continue;
            }

            for v in 0..out_d {
                let w_row = &ctc.weight_i8[v * in_d..(v + 1) * in_d];
                let dot = simd_dot_u8_small_i8(x_l, w_row);
                let prod = (dot as i64) * (ctc.unit_q20[v] as i64);
                let delta_q12 = match steps_safe {
                    4 => round_shr_i64(prod, 10), // 4 * 256 == 1024 == 1 << 10
                    2 => round_shr_i64(prod, 9),  // 2 * 256 == 512 == 1 << 9
                    1 => round_shr_i64(prod, 8),
                    s => {
                        let denom = (s as i64) << 8;
                        if prod >= 0 {
                            ((prod + denom / 2) / denom) as i32
                        } else {
                            (-((-prod + denom / 2) / denom)) as i32
                        }
                    }
                };
                y_l[v] = ctc.bias_q12[v].saturating_add(delta_q12);
            }
        }

        logits_q12
    }

    pub fn forward_logits_q12_with_steps(
        &self,
        ink_u8: &[u8],
        in_h: usize,
        in_w: usize,
        steps: usize,
    ) -> (Vec<i32>, RoutedIntLineFeatures) {
        let feat = self.forward_routed_features_with_steps_int(ink_u8, in_h, in_w, steps, true);
        let logits_q12 = self.linear_expert_ctc_head_q12(
            feat.expert_id,
            &feat.spike_counts,
            feat.active_steps,
            feat.seq_len,
        );
        (logits_q12, feat)
    }

    /// 공유 스템(`Conv1..3`) 실행 후 `s3` 이진 스파이크와 Q20 멀티스케일 라우터 특징을 반환합니다.
    pub fn extract_stem_s3_and_router(
        &self,
        pixels: &[u8],
        width: usize,
        height: usize,
    ) -> StemS3Output {
        let (ink_u8, in_h, in_w) = self.preprocess_for_model(pixels, width, height);
        let active_steps = self.time_steps;
        let mut stem_spikes: u64 = 0;
        let mut stem_neurons: u64 = 0;

        let (c1_cur, h1, w1) = int_conv2d_dense(&self.conv1, &ink_u8, in_h, in_w);
        let s1 = apply_int_lif_repeated_channelwise(
            &c1_cur,
            self.conv1.out_c,
            h1 * w1,
            active_steps,
            self.stem_leak_q12,
            &self.conv1.theta_i32,
        );
        track_spikes_u64(&s1, &mut stem_spikes, &mut stem_neurons);

        let (s2, h2, w2) =
            int_conv2d_spiking_sequence(&self.conv2, &s1, h1, w1, active_steps, self.stem_leak_q12);
        track_spikes_u64(&s2, &mut stem_spikes, &mut stem_neurons);

        let (s3, h3, w3) =
            int_conv2d_spiking_sequence(&self.conv3, &s2, h2, w2, active_steps, self.stem_leak_q12);
        track_spikes_u64(&s3, &mut stem_spikes, &mut stem_neurons);

        let feat_dim = self
            .moe
            .as_ref()
            .map_or(self.c3 + ROUTER_BASE_FEATURES, |m| m.router_feat_dim);
        let router_feats_q20 = spike_multiscale_router_features_q20(
            &ink_u8,
            in_h,
            in_w,
            &s1,
            self.c1,
            h1,
            w1,
            &s2,
            self.c2,
            h2,
            w2,
            &s3,
            self.c3,
            h3,
            w3,
            feat_dim,
        );

        StemS3Output {
            s3,
            h3,
            w3,
            router_feats_q20,
            stem_spikes,
            stem_neurons,
        }
    }

    /// 사전 추출된 공유 스템(`s3` + `router_feats_q20`) 위에서 순수 정수 MoE 라우팅·테일·디코딩을 수행합니다.
    /// - `recognize_line_q12`와 100% 비트 일치하는 단일 경로입니다.
    pub fn recognize_from_stem_q12(
        &self,
        s3: &[Vec<u8>],
        h3: usize,
        w3: usize,
        router_feats_q20: &[i64],
        stem_spikes: u64,
        stem_neurons: u64,
    ) -> LineRecognitionOutputQ12 {
        let active_steps = self.time_steps;
        let Some(ref moe) = self.moe else {
            let (sc, seq_len, ts, tn) = self.run_expert_tail_int(0, s3, h3, w3, active_steps);
            let logits_q12 = self.linear_expert_ctc_head_q12(0, &sc, active_steps, seq_len);
            let decode = decode_ctc_syllable_rescored_q12(&logits_q12, seq_len, self.vocab_size);
            let tot_s = stem_spikes + ts;
            let tot_n = (stem_neurons + tn).max(1);
            return LineRecognitionOutputQ12 {
                decode,
                firing_rate_q16: (((tot_s << 16) + (tot_n >> 1)) / tot_n) as u32,
                total_spikes: tot_s,
                total_neurons: tot_n,
                seq_len,
                expert_id: 0,
            };
        };

        let (top1_id, top2_id, diff_q20) =
            route_top_two_q36(&moe.router_weights_q16, &moe.router_bias_q36, router_feats_q20);

        let shared_out = if let Some(ref sh_exp) = moe.shared_expert {
            if moe.shared_gate_q8 > 0 {
                let (sh_sc, sh_seq, sh_ts, sh_tn) =
                    self.run_expert_ref_tail_int(sh_exp, s3, h3, w3, active_steps);
                let sh_logits =
                    Self::linear_ctc_head_ref_q12(&sh_exp.ctc_head, &sh_sc, active_steps, sh_seq);
                Some((sh_logits, sh_ts, sh_tn))
            } else {
                None
            }
        } else {
            None
        };

        let blend_shared = |spec_logits: &mut [i32]| {
            if let Some((ref sh_logits, _, _)) = shared_out {
                if sh_logits.len() == spec_logits.len() {
                    let ws = moe.shared_gate_q8 as i64;
                    let wr = (256u16.saturating_sub(moe.shared_gate_q8)) as i64;
                    for i in 0..spec_logits.len() {
                        spec_logits[i] =
                            (((sh_logits[i] as i64) * ws + (spec_logits[i] as i64) * wr + 128) >> 8)
                                as i32;
                    }
                }
            }
        };
        let (sh_ts_extra, sh_tn_extra) = shared_out
            .as_ref()
            .map_or((0u64, 0u64), |&(_, ts, tn)| (ts, tn));

        let (sc1, seq_len1, ts1, tn1) =
            self.run_expert_tail_int(top1_id, s3, h3, w3, active_steps);
        let mut logits1 = self.linear_expert_ctc_head_q12(top1_id, &sc1, active_steps, seq_len1);
        blend_shared(&mut logits1);

        if diff_q20 >= SNI8_MOE_TOP2_GATE_Q20 || top1_id == top2_id {
            let decode = decode_ctc_syllable_rescored_q12(&logits1, seq_len1, self.vocab_size);
            let tot_s = stem_spikes + ts1 + sh_ts_extra;
            let tot_n = (stem_neurons + tn1 + sh_tn_extra).max(1);
            return LineRecognitionOutputQ12 {
                decode,
                firing_rate_q16: (((tot_s << 16) + (tot_n >> 1)) / tot_n) as u32,
                total_spikes: tot_s,
                total_neurons: tot_n,
                seq_len: seq_len1,
                expert_id: top1_id,
            };
        }

        let (sc2, seq_len2, ts2, tn2) =
            self.run_expert_tail_int(top2_id, s3, h3, w3, active_steps);
        let mut logits2 = self.linear_expert_ctc_head_q12(top2_id, &sc2, active_steps, seq_len2);
        blend_shared(&mut logits2);

        if top1_id != HANDWRITING_EXPERT_ID
            && top2_id != HANDWRITING_EXPERT_ID
            && logits1.len() == logits2.len()
        {
            let (w1, w2): (i32, i32) = if diff_q20 < 400_000 {
                (4, 4)
            } else if diff_q20 < 1_000_000 {
                (5, 3)
            } else {
                (6, 2)
            };
            let mut fused = vec![0i32; logits1.len()];
            for i in 0..logits1.len() {
                fused[i] = (w1 * logits1[i] + w2 * logits2[i] + 4) >> 3;
            }
            let decode = decode_ctc_syllable_rescored_q12(&fused, seq_len1, self.vocab_size);
            let tot_s = stem_spikes + ts1;
            let tot_n = (stem_neurons + tn1).max(1);
            return LineRecognitionOutputQ12 {
                decode,
                firing_rate_q16: (((tot_s << 16) + (tot_n >> 1)) / tot_n) as u32,
                total_spikes: tot_s,
                total_neurons: tot_n,
                seq_len: seq_len1,
                expert_id: top1_id,
            };
        }

        // 손글씨 vs 인쇄/표/시험지 경합: 전문가별 광학 마진 스케일 보정 + 자모 누락 방어 + 소프트 블렌딩 3자 중재
        let dec1 = decode_ctc_syllable_rescored_q12(&logits1, seq_len1, self.vocab_size);
        let dec2 = decode_ctc_syllable_rescored_q12(&logits2, seq_len2, self.vocab_size);
        let prior_bonus_q12 = (((diff_q20.min(2_400_000)) * 2) >> 10) as i32;

        let m1_cal = dec1.confidence_margin_q12
            + if top1_id == HANDWRITING_EXPERT_ID {
                SNI8_HW_MARGIN_CALIB_Q12
            } else {
                0
            };
        let m2_cal = dec2.confidence_margin_q12
            + if top2_id == HANDWRITING_EXPERT_ID {
                SNI8_HW_MARGIN_CALIB_Q12
            } else {
                0
            };

        let max_toks = dec1.decoded_tokens.max(dec2.decoded_tokens);
        let drop_pen1 = if max_toks >= 6 && dec1.decoded_tokens * 5 < max_toks * 4 {
            1800
        } else {
            0
        };
        let drop_pen2 = if max_toks >= 6 && dec2.decoded_tokens * 5 < max_toks * 4 {
            1800
        } else {
            0
        };

        let s1_plaus = score_decoded_line_plausibility_q12(&dec1.text, m1_cal - drop_pen1)
            .saturating_add(prior_bonus_q12);
        let s2_plaus = score_decoded_line_plausibility_q12(&dec2.text, m2_cal - drop_pen2);

        let mut best_decode = dec1;
        let mut best_score = if best_decode.decoded_tokens > 0 {
            s1_plaus
        } else {
            i32::MIN / 2
        };
        let mut best_exp = top1_id;
        let mut best_seq = seq_len1;
        let mut best_ts = ts1;
        let mut best_tn = tn1;

        if dec2.decoded_tokens > 0 && s2_plaus > best_score {
            best_decode = dec2;
            best_score = s2_plaus;
            best_exp = top2_id;
            best_seq = seq_len2;
            best_ts = ts2;
            best_tn = tn2;
        }

        if logits1.len() == logits2.len() {
            let (w1, w2): (i32, i32) = if diff_q20 < 800_000 { (5, 3) } else { (6, 2) };
            let mut fused = vec![0i32; logits1.len()];
            for i in 0..logits1.len() {
                fused[i] = (w1 * logits1[i] + w2 * logits2[i] + 4) >> 3;
            }
            let dec_fused = decode_ctc_syllable_rescored_q12(&fused, seq_len1, self.vocab_size);
            if dec_fused.decoded_tokens > 0 {
                let mf_cal = dec_fused.confidence_margin_q12
                    + (((if top1_id == HANDWRITING_EXPERT_ID {
                        SNI8_HW_MARGIN_CALIB_Q12
                    } else {
                        0
                    }) * w1
                        + (if top2_id == HANDWRITING_EXPERT_ID {
                            SNI8_HW_MARGIN_CALIB_Q12
                        } else {
                            0
                        }) * w2)
                        >> 3);
                let drop_pen_f = if max_toks >= 6 && dec_fused.decoded_tokens * 5 < max_toks * 4 {
                    1800
                } else {
                    0
                };
                let sf = score_decoded_line_plausibility_q12(&dec_fused.text, mf_cal - drop_pen_f)
                    .saturating_add(prior_bonus_q12 >> 1);
                if sf > best_score {
                    best_decode = dec_fused;
                    best_exp = top1_id;
                    best_seq = seq_len1;
                    best_ts = ts1;
                    best_tn = tn1;
                }
            }
        }

        let tot_s = stem_spikes + best_ts;
        let tot_n = (stem_neurons + best_tn).max(1);
        LineRecognitionOutputQ12 {
            decode: best_decode,
            firing_rate_q16: (((tot_s << 16) + (tot_n >> 1)) / tot_n) as u32,
            total_spikes: tot_s,
            total_neurons: tot_n,
            seq_len: best_seq,
            expert_id: best_exp,
        }
    }

    /// 특정 도메인 전문가(`expert_id`)를 강제 지정하여 단일 테일 디코딩 수행 (검증·오라클 진단용)
    pub fn recognize_from_stem_forced_expert_q12(
        &self,
        expert_id: usize,
        s3: &[Vec<u8>],
        h3: usize,
        w3: usize,
        stem_spikes: u64,
        stem_neurons: u64,
    ) -> LineRecognitionOutputQ12 {
        let eid = expert_id.min(self.expert_count().saturating_sub(1));
        let active_steps = self.time_steps;
        let (sc, seq_len, ts, tn) = self.run_expert_tail_int(eid, s3, h3, w3, active_steps);
        let logits_q12 = self.linear_expert_ctc_head_q12(eid, &sc, active_steps, seq_len);
        let decode = decode_ctc_syllable_rescored_q12(&logits_q12, seq_len, self.vocab_size);
        let tot_s = stem_spikes + ts;
        let tot_n = (stem_neurons + tn).max(1);
        LineRecognitionOutputQ12 {
            decode,
            firing_rate_q16: (((tot_s << 16) + (tot_n >> 1)) / tot_n) as u32,
            total_spikes: tot_s,
            total_neurons: tot_n,
            seq_len,
            expert_id: eid,
        }
    }

    /// 고속 테일 순수정수 학습용: 지정 전문가의 최종 블록 `ff2` 직전 `x_q12`와 `ff1_s`를 비트 일치 상태로 추출합니다.
    pub fn extract_pre_last_ff2_state(
        &self,
        expert_id: usize,
        s3: &[Vec<u8>],
        h3: usize,
        w3: usize,
    ) -> (Vec<Vec<i32>>, Vec<Vec<u8>>, usize) {
        let active_steps = self.time_steps;
        let expert = self.expert(expert_id);
        let (s4, h4, w4) =
            int_conv2d_spiking_sequence(&expert.conv4, s3, h3, w3, active_steps, expert.leak_q12);

        let seq_len = w4;
        let d = self.d_model;
        let mut x_q12 = project_s4_to_x_q12(expert, &s4, h4, w4, d, active_steps);

        let head_dim = d / self.num_heads;
        let seq_i32 = seq_len.max(1) as i32;
        let mut acc_c = vec![0i32; d];
        let mut scaled_theta = vec![0i32; d];
        let mut kv = vec![0u32; head_dim * head_dim];
        let mut acc = vec![0u32; head_dim];
        let mut attn_mem = vec![0i32; seq_len * d];
        let n_blk = expert.blocks.len();
        let mut last_ff1_s = Vec::new();

        for (bi, blk) in expert.blocks.iter().enumerate() {
            let s_pos_in = apply_int_lif_sequence_tokenwise(
                &x_q12,
                seq_len,
                d,
                expert.leak_q12,
                &blk.pos_dwconv.in_theta_q12,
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
                            round_shr_i64(
                                (acc_c[c] as i64) * (blk.pos_dwconv.unit_q20[c] as i64),
                                8,
                            )
                        } else {
                            0
                        };
                        dst_l[c] += blk.pos_dwconv.bias_q12[c] + delta;
                    }
                }
            }

            let s_in = apply_int_lif_sequence_tokenwise(
                &x_q12,
                seq_len,
                d,
                expert.leak_q12,
                &blk.in_theta_q12,
            );
            let q_s = int_spike_linear_lif(&blk.q_proj, &s_in, seq_len, expert.leak_q12);
            let k_s = int_spike_linear_lif(&blk.k_proj, &s_in, seq_len, expert.leak_q12);
            let v_s = int_spike_linear_lif(&blk.v_proj, &s_in, seq_len, expert.leak_q12);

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
                for h_idx in 0..self.num_heads {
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
                            let cur = (acc[d2] as i64 * self.attn_scale_q14 as i64)
                                .min(i32::MAX as i64 / 2) as i32;
                            let v = mul_leak_q12(attn_mem[idx], expert.leak_q12).saturating_add(cur);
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

            int_residual_linear_add_inplace(&blk.out_proj, &attn_s, seq_len, &mut x_q12);

            let s_ff_in = apply_int_lif_sequence_tokenwise(
                &x_q12,
                seq_len,
                d,
                expert.leak_q12,
                &blk.ff_in_theta_q12,
            );
            let ff1_s = int_spike_linear_lif(&blk.ff1, &s_ff_in, seq_len, expert.leak_q12);

            if bi + 1 == n_blk {
                last_ff1_s = ff1_s;
            } else {
                int_residual_linear_add_inplace(&blk.ff2, &ff1_s, seq_len, &mut x_q12);
            }
        }

        (x_q12, last_ff1_s, seq_len)
    }

    /// 100% 무부동소수점 단일 라인 추론 (불확실 라우팅 구간 순수 정수 Top-2 전문가 로짓 융합·경합 내장)
    pub fn recognize_line_q12(
        &self,
        pixels: &[u8],
        width: usize,
        height: usize,
    ) -> LineRecognitionOutputQ12 {
        if self.moe.is_none() {
            let (ink_u8, in_h, in_w) = self.preprocess_for_model(pixels, width, height);
            let (logits_q12, feat) =
                self.forward_logits_q12_with_steps(&ink_u8, in_h, in_w, self.time_steps);
            let decode =
                decode_ctc_syllable_rescored_q12(&logits_q12, feat.seq_len, self.vocab_size);
            return LineRecognitionOutputQ12 {
                decode,
                firing_rate_q16: feat.firing_rate_q16(),
                total_spikes: feat.total_spikes,
                total_neurons: feat.total_neurons,
                seq_len: feat.seq_len,
                expert_id: feat.expert_id,
            };
        }
        let stem = self.extract_stem_s3_and_router(pixels, width, height);
        self.recognize_from_stem_q12(
            &stem.s3,
            stem.h3,
            stem.w3,
            &stem.router_feats_q20,
            stem.stem_spikes,
            stem.stem_neurons,
        )
    }

    /// RPi 3B+ `T=2` 동적 조기 종료 순수 정수 추론 (`f32` 0회)
    pub fn recognize_line_rpi_fast_q12(
        &self,
        pixels: &[u8],
        width: usize,
        height: usize,
    ) -> LineRecognitionOutputQ12 {
        if self.moe.is_some() {
            return self.recognize_line_q12(pixels, width, height);
        }
        let (ink_u8, in_h, in_w) = self.preprocess_for_model(pixels, width, height);
        if self.time_steps > RPI_EARLY_EXIT_STEPS {
            let (logits_t2, feat_t2) =
                self.forward_logits_q12_with_steps(&ink_u8, in_h, in_w, RPI_EARLY_EXIT_STEPS);
            let dec_t2 =
                decode_ctc_syllable_rescored_q12(&logits_t2, feat_t2.seq_len, self.vocab_size);
            if dec_t2.decoded_tokens == 0
                || (dec_t2.confidence_margin_q12 >= SNI8_EARLY_EXIT_CONF_Q12
                    && dec_t2.min_margin_q12 >= SNI8_EARLY_EXIT_MIN_Q12)
            {
                return LineRecognitionOutputQ12 {
                    decode: dec_t2,
                    firing_rate_q16: feat_t2.firing_rate_q16(),
                    total_spikes: feat_t2.total_spikes,
                    total_neurons: feat_t2.total_neurons,
                    seq_len: feat_t2.seq_len,
                    expert_id: feat_t2.expert_id,
                };
            }
        }

        let (logits_q12, feat) =
            self.forward_logits_q12_with_steps(&ink_u8, in_h, in_w, self.time_steps);
        let decode = decode_ctc_syllable_rescored_q12(&logits_q12, feat.seq_len, self.vocab_size);
        LineRecognitionOutputQ12 {
            decode,
            firing_rate_q16: feat.firing_rate_q16(),
            total_spikes: feat.total_spikes,
            total_neurons: feat.total_neurons,
            seq_len: feat.seq_len,
            expert_id: feat.expert_id,
        }
    }

    /// 다중해상도(H=32 소세포 고속 경로 + H=48 2D 3밴드 피질 경로) 및 장문 공백 분할을 100% 정수 연산으로 수행하는 적응형 라인 인식기 (`f32` 0회)
    pub fn recognize_line_adaptive_mode_q12(
        &self,
        pixels: &[u8],
        width: usize,
        height: usize,
        early_exit: bool,
    ) -> LineRecognitionOutputQ12 {
        if let Some(ref peer) = self.parvo_h32_peer {
            let out32 = peer.recognize_line_single_scale_adaptive_q12(pixels, width, height, early_exit);
            if out32.expert_id != HANDWRITING_EXPERT_ID
                && out32.decode.decoded_tokens > 0
                && out32.decode.confidence_margin_q12 >= SNI8_V6_PARVO_FAST_CONF_Q12
                && out32.decode.min_margin_q12 >= SNI8_V6_PARVO_FAST_MIN_Q12
            {
                return out32;
            }
            let out48 = self.recognize_line_single_scale_adaptive_q12(pixels, width, height, early_exit);
            if out48.decode.decoded_tokens == 0 {
                return out32;
            }
            if out32.decode.decoded_tokens == 0 {
                return out48;
            }
            if out48.expert_id == HANDWRITING_EXPERT_ID && out32.expert_id == HANDWRITING_EXPERT_ID {
                if out32.decode.decoded_tokens >= 6
                    && out48.decode.decoded_tokens * 2 < out32.decode.decoded_tokens
                {
                    return out32;
                }
                return out48;
            }
            let bonus48 = if out48.expert_id == HANDWRITING_EXPERT_ID {
                1228
            } else if out32.expert_id == HANDWRITING_EXPERT_ID {
                819
            } else {
                -410
            };
            let s48 = score_decoded_line_plausibility_q12(
                &out48.decode.text,
                out48.decode.confidence_margin_q12 + bonus48,
            );
            let s32 = score_decoded_line_plausibility_q12(
                &out32.decode.text,
                out32.decode.confidence_margin_q12,
            );
            return if s48 >= s32 { out48 } else { out32 };
        }
        self.recognize_line_single_scale_adaptive_q12(pixels, width, height, early_exit)
    }

    fn recognize_line_single_scale_adaptive_q12(
        &self,
        pixels: &[u8],
        width: usize,
        height: usize,
        early_exit: bool,
    ) -> LineRecognitionOutputQ12 {
        let h_safe = height.max(1);
        let in_h_model = self.input_height();
        let split_thr_px = self.wide_split_threshold_px();
        let target_chunk_px = self.wide_target_chunk_px();
        let est_w = (width * in_h_model + h_safe / 2) / h_safe;
        if est_w <= split_thr_px
            || width < 32
            || height == 0
            || pixels.len() < width.saturating_mul(height)
        {
            return if early_exit {
                self.recognize_line_rpi_fast_q12(pixels, width, height)
            } else {
                self.recognize_line_q12(pixels, width, height)
            };
        }

        let corners = [
            pixels[0],
            pixels[width - 1],
            pixels[(height - 1) * width],
            pixels[(height - 1) * width + (width - 1)],
        ];
        let bg_val = (*corners.iter().max().unwrap_or(&255)).clamp(RETINA_LOCAL_BG_MIN, 255);
        let ink_thr = bg_val.saturating_sub(30);

        let mut col_ink = vec![0usize; width];
        for y in 0..height {
            let row = &pixels[y * width..(y + 1) * width];
            for x in 0..width {
                if row[x] < ink_thr {
                    col_ink[x] += 1;
                }
            }
        }

        let mut gap_centers: Vec<usize> = Vec::new();
        let mut x = 0usize;
        while x < width {
            if col_ink[x] == 0 {
                let s = x;
                while x < width && col_ink[x] == 0 {
                    x += 1;
                }
                if x - s >= 3 && s > 0 && x < width {
                    gap_centers.push((s + x) / 2);
                }
            } else {
                x += 1;
            }
        }

        let target_src_w =
            ((target_chunk_px * h_safe) + in_h_model / 2) / in_h_model;
        let max_unspaced_src_w = (((self.max_input_width() * 78 / 100) * h_safe) + in_h_model / 2) / in_h_model;

        let mut splits: Vec<(usize, usize)> = Vec::new();
        let mut cur_start = 0usize;
        while cur_start < width {
            let rem_est_w = ((width - cur_start) * in_h_model + h_safe / 2) / h_safe;
            if rem_est_w <= split_thr_px {
                splits.push((cur_start, width));
                break;
            }
            let target_x = (cur_start + target_src_w).min(width);
            let candidate = gap_centers
                .iter()
                .copied()
                .filter(|&gx| gx > cur_start + 24 && gx <= target_x + 40)
                .last();

            let cut_x = if let Some(gx) = candidate {
                gx
            } else if width - cur_start > max_unspaced_src_w && target_x < width {
                let lo = (cur_start + (target_src_w * 2 / 3)).min(width - 1);
                let hi = (cur_start + target_src_w + 30).min(width - 1);
                let mut best_x = hi;
                let mut best_ink = usize::MAX;
                for xx in lo..=hi {
                    if col_ink[xx] < best_ink {
                        best_ink = col_ink[xx];
                        best_x = xx;
                    }
                }
                best_x
            } else {
                width
            };

            if cut_x <= cur_start || cut_x >= width {
                splits.push((cur_start, width));
                break;
            }
            splits.push((cur_start, cut_x));
            cur_start = cut_x;
        }

        let mut texts: Vec<String> = Vec::new();
        let mut total_tokens = 0usize;
        let mut conf_weighted_q12: i64 = 0;
        let mut min_margin_q12: i32 = i32::MAX;
        let mut total_spikes_sum: u64 = 0;
        let mut total_neurons_sum: u64 = 0;
        let mut seq_sum = 0usize;
        let mut chosen_expert = 0usize;

        for (sx0, sx1) in splits {
            let cw = sx1.saturating_sub(sx0);
            if cw < 4 || !col_ink[sx0..sx1].iter().any(|&v| v > 0) {
                continue;
            }
            let pad = 6usize;
            let pw = cw + pad * 2;
            let mut patch = vec![bg_val; pw * height];
            for y in 0..height {
                let src = &pixels[y * width + sx0..y * width + sx1];
                let dst = &mut patch[y * pw + pad..y * pw + pad + cw];
                dst.copy_from_slice(src);
            }
            let out = if early_exit {
                self.recognize_line_rpi_fast_q12(&patch, pw, height)
            } else {
                self.recognize_line_q12(&patch, pw, height)
            };
            chosen_expert = out.expert_id;
            let trimmed = out.decode.text.trim().to_string();
            if !trimmed.is_empty() {
                texts.push(trimmed);
                let w_tok = out.decode.decoded_tokens.max(1);
                conf_weighted_q12 += (out.decode.confidence_margin_q12 as i64) * (w_tok as i64);
                if out.decode.min_margin_q12 < min_margin_q12 {
                    min_margin_q12 = out.decode.min_margin_q12;
                }
                total_tokens += w_tok;
            }
            total_spikes_sum += out.total_spikes;
            total_neurons_sum += out.total_neurons;
            seq_sum += out.seq_len;
        }

        let firing_rate_q16 = if total_neurons_sum == 0 {
            0
        } else {
            (((total_spikes_sum << 16) + (total_neurons_sum >> 1)) / total_neurons_sum) as u32
        };

        LineRecognitionOutputQ12 {
            decode: CtcDecodeResultQ12 {
                text: texts.join(" "),
                confidence_margin_q12: if total_tokens > 0 {
                    ((conf_weighted_q12 + (total_tokens as i64 / 2)) / (total_tokens as i64)) as i32
                } else {
                    0
                },
                min_margin_q12: if total_tokens > 0 && min_margin_q12 < i32::MAX {
                    min_margin_q12
                } else {
                    0
                },
                decoded_tokens: total_tokens,
            },
            firing_rate_q16,
            total_spikes: total_spikes_sum,
            total_neurons: total_neurons_sum,
            seq_len: seq_sum,
            expert_id: chosen_expert,
        }
    }
}

/// `Conv4` 출력 `[T][c4 * h4 * w4]`를 `v3/v4` 평균 풀링 또는 `v6` 상·중·하 수직 위상 보존 투영으로 `[T][w4 * d]`(`Q12`) 변환
pub fn project_s4_to_x_q12(
    expert: &IntSnnExpert,
    s4: &[Vec<u8>],
    h4: usize,
    w4: usize,
    d: usize,
    active_steps: usize,
) -> Vec<Vec<i32>> {
    let seq_len = w4;
    let mut x_q12 = vec![vec![0i32; seq_len * d]; active_steps];
    if let Some(ref vband) = expert.vband_proj {
        let c4 = expert.conv4.out_c;
        let band_cnt = h4.min(SNI8_V6_VERTICAL_BANDS);
        let in_dim = vband.in_d;
        let mut s4_flat: Vec<Vec<u8>> = Vec::with_capacity(active_steps);
        for t in 0..active_steps {
            let feat = &s4[t];
            let mut flat_t = vec![0u8; seq_len * in_dim];
            for c in 0..c4 {
                let ch_off = c * h4 * w4;
                for yy in 0..band_cnt {
                    let row_off = ch_off + yy * w4;
                    let dst_band_c = yy * c4 + c;
                    if dst_band_c < in_dim {
                        for l in 0..seq_len {
                            flat_t[l * in_dim + dst_band_c] = feat[row_off + l];
                        }
                    }
                }
            }
            s4_flat.push(flat_t);
        }
        int_residual_linear_add_inplace(vband, &s4_flat, seq_len, &mut x_q12);
        return x_q12;
    }

    let h4_safe = h4.max(1) as u32;
    for t in 0..active_steps {
        let feat = &s4[t];
        let dst_t = &mut x_q12[t];
        for c in 0..d {
            let ch_off = c * h4 * w4;
            for l in 0..seq_len {
                let mut sum_h = 0u32;
                for yy in 0..h4 {
                    sum_h += feat[ch_off + yy * w4 + l] as u32;
                }
                dst_t[l * d + c] = (((sum_h << 12) + (h4_safe >> 1)) / h4_safe) as i32;
            }
        }
    }
    x_q12
}

fn track_spikes_u64(seq: &[Vec<u8>], total_spikes: &mut u64, total_neurons: &mut u64) {
    for step in seq {
        *total_neurons += step.len() as u64;
        for &v in step {
            *total_spikes += v as u64;
        }
    }
}

fn int_conv2d_dense(
    conv: &IntDenseConv2d,
    ink_u8: &[u8],
    in_h: usize,
    in_w: usize,
) -> (Vec<i32>, usize, usize) {
    let out_h = (in_h + 2 * conv.pad - 3) / conv.stride_h + 1;
    let out_w = (in_w + 2 * conv.pad - 3) / conv.stride_w + 1;
    let mut out = vec![0i32; conv.out_c * out_h * out_w];

    for oc in 0..conv.out_c {
        let b = conv.bias_i32[oc];
        let oc_w_off = oc * conv.in_c * 9;
        let oc_out_off = oc * out_h * out_w;

        for oy in 0..out_h {
            let iy_base = (oy * conv.stride_h) as isize - conv.pad as isize;
            for ox in 0..out_w {
                let ix_base = (ox * conv.stride_w) as isize - conv.pad as isize;
                let mut acc = b;

                for ic in 0..conv.in_c {
                    let w_base = oc_w_off + ic * 9;
                    let in_base = ic * in_h * in_w;
                    for ky in 0..3isize {
                        let iy = iy_base + ky;
                        if iy < 0 || iy >= in_h as isize {
                            continue;
                        }
                        let row_in = in_base + (iy as usize) * in_w;
                        let w_row = w_base + (ky as usize) * 3;
                        for kx in 0..3isize {
                            let ix = ix_base + kx;
                            if ix >= 0 && ix < in_w as isize {
                                let px = ink_u8[row_in + ix as usize];
                                if px != 0 {
                                    acc += (px as i32) * (conv.weight_i8[w_row + kx as usize] as i32);
                                }
                            }
                        }
                    }
                }
                out[oc_out_off + oy * out_w + ox] = acc;
            }
        }
    }

    (out, out_h, out_w)
}

fn apply_int_lif_repeated_channelwise(
    static_cur: &[i32],
    channels: usize,
    spatial_hw: usize,
    time_steps: usize,
    leak_q12: u16,
    theta_per_ch: &[i32],
) -> Vec<Vec<u8>> {
    let total = channels * spatial_hw;
    let mut mem = vec![0i32; total];
    let mut out = Vec::with_capacity(time_steps);

    for _ in 0..time_steps {
        let mut step_spikes = vec![0u8; total];
        for c in 0..channels {
            let th = theta_per_ch[c];
            let off = c * spatial_hw;
            for s in 0..spatial_hw {
                let idx = off + s;
                let v = mul_leak_q12(mem[idx], leak_q12).saturating_add(static_cur[idx]);
                if v >= th {
                    step_spikes[idx] = 1;
                    mem[idx] = v - th;
                } else {
                    mem[idx] = v;
                }
            }
        }
        out.push(step_spikes);
    }
    out
}

struct ConvScratch {
    mem: Vec<i32>,
    cur_hwc: Vec<i32>,
}

thread_local! {
    static CONV_SCRATCH: std::cell::RefCell<ConvScratch> = std::cell::RefCell::new(ConvScratch {
        mem: Vec::new(),
        cur_hwc: Vec::new(),
    });
}

/// 3x3 스파이킹 Conv2d 순전파 (Thread-local Scratchpad 재사용 + stride=1/2 정수 나눗셈 제거)
fn int_conv2d_spiking_sequence(
    conv: &IntSpikeConv2d,
    seq_in: &[Vec<u8>],
    in_h: usize,
    in_w: usize,
    time_steps: usize,
    leak_q12: u16,
) -> (Vec<Vec<u8>>, usize, usize) {
    let out_h = (in_h + 2 * conv.pad - 3) / conv.stride_h + 1;
    let out_w = (in_w + 2 * conv.pad - 3) / conv.stride_w + 1;
    let out_hw = out_h * out_w;
    let out_c = conv.out_c;
    let out_len = out_c * out_hw;
    let mut seq_out = Vec::with_capacity(time_steps);
    let sh = conv.stride_h;
    let sw = conv.stride_w;
    let pad = conv.pad;

    CONV_SCRATCH.with(|cell| {
        let mut sc = cell.borrow_mut();
        sc.mem.clear();
        sc.mem.resize(out_len, 0);
        sc.cur_hwc.resize(out_hw * out_c, 0);
        let ConvScratch { mem, cur_hwc } = &mut *sc;

        for t in 0..time_steps {
            let inp = &seq_in[t];
            for cell_buf in cur_hwc.chunks_exact_mut(out_c) {
                cell_buf.copy_from_slice(&conv.bias_i32);
            }

            for ic in 0..conv.in_c {
                let in_c_off = ic * in_h * in_w;
                let w_ic_off = ic * 9;
                for iy in 0..in_h {
                    let row_off = in_c_off + iy * in_w;
                    let iy_pad = iy + pad;
                    for ix in 0..in_w {
                        if inp[row_off + ix] == 0 {
                            continue;
                        }
                        let ix_pad = ix + pad;
                        for ky in 0..3usize {
                            let Some(sy) = iy_pad.checked_sub(ky) else {
                                continue;
                            };
                            let oy = if sh == 1 {
                                sy
                            } else if sh == 2 {
                                if (sy & 1) != 0 {
                                    continue;
                                }
                                sy >> 1
                            } else {
                                if sy % sh != 0 {
                                    continue;
                                }
                                sy / sh
                            };
                            if oy >= out_h {
                                continue;
                            }
                            let w_ky_off = (w_ic_off + ky * 3) * out_c;
                            let out_y_off = oy * out_w;
                            for kx in 0..3usize {
                                let Some(sx) = ix_pad.checked_sub(kx) else {
                                    continue;
                                };
                                let ox = if sw == 1 {
                                    sx
                                } else if sw == 2 {
                                    if (sx & 1) != 0 {
                                        continue;
                                    }
                                    sx >> 1
                                } else {
                                    if sx % sw != 0 {
                                        continue;
                                    }
                                    sx / sw
                                };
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
            for oy in 0..out_h {
                for ox in 0..out_w {
                    let spatial_idx = oy * out_w + ox;
                    let cell_cur = &cur_hwc[spatial_idx * out_c..(spatial_idx + 1) * out_c];
                    for oc in 0..out_c {
                        let idx = oc * out_hw + spatial_idx;
                        let v = mul_leak_q12(mem[idx], leak_q12).saturating_add(cell_cur[oc]);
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
        }
    });

    (seq_out, out_h, out_w)
}

fn apply_int_lif_sequence_tokenwise(
    currents: &[Vec<i32>],
    seq_len: usize,
    dim: usize,
    leak_q12: u16,
    theta_per_ch: &[i32],
) -> Vec<Vec<u8>> {
    if currents.is_empty() {
        return Vec::new();
    }
    let total = seq_len * dim;
    let mut mem = vec![0i32; total];
    let mut out = Vec::with_capacity(currents.len());

    for cur in currents {
        let mut step_spikes = vec![0u8; total];
        for l in 0..seq_len {
            let base = l * dim;
            for c in 0..dim {
                let idx = base + c;
                let v = mul_leak_q12(mem[idx], leak_q12).saturating_add(cur[idx]);
                let th = theta_per_ch[c];
                if v >= th {
                    step_spikes[idx] = 1;
                    mem[idx] = v - th;
                } else {
                    mem[idx] = v;
                }
            }
        }
        out.push(step_spikes);
    }
    out
}

fn int_spike_linear_lif(
    lin: &IntSpikeLinear,
    seq_in: &[Vec<u8>],
    seq_len: usize,
    leak_q12: u16,
) -> Vec<Vec<u8>> {
    let out_d = lin.out_d;
    let in_d = lin.in_d;
    let total = seq_len * out_d;
    let mut mem = vec![0i32; total];
    let mut cur_l = vec![0i32; out_d];
    let mut seq_out = Vec::with_capacity(seq_in.len());

    for inp in seq_in {
        let mut step_spikes = vec![0u8; total];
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
    }

    seq_out
}

fn int_residual_linear_add_inplace(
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

#[cfg(test)]
mod tests {
    use super::*;

    fn push_u32(dst: &mut Vec<u8>, v: u32) {
        dst.extend_from_slice(&v.to_le_bytes());
    }

    fn push_i32_n(dst: &mut Vec<u8>, val: i32, count: usize) {
        for _ in 0..count {
            dst.extend_from_slice(&val.to_le_bytes());
        }
    }

    fn build_minimal_sni8(version: u32, force_expert: usize) -> Vec<u8> {
        let mut b = SNI8_MAGIC.to_vec();
        // version, vocab=4, steps=4, c1=2, c2=2, c3=2, d=2, heads=1, blocks=1, leak=3072(0.75), attn=8192(0.5)
        for v in [version, 4, 4, 2, 2, 2, 2, 1, 1, 3072, 8192] {
            push_u32(&mut b, v);
        }
        // stem: conv1(2x1), conv2(2x2), conv3(2x2)
        for (oc, ic) in [(2usize, 1usize), (2, 2), (2, 2)] {
            b.resize(b.len() + 9 * oc * ic, 0);
            push_i32_n(&mut b, 0, oc);
            push_i32_n(&mut b, 4096, oc);
        }
        let write_tail = |dst: &mut Vec<u8>, token_id: usize| {
            // conv4(2x2)
            dst.resize(dst.len() + 9 * 2 * 2, 0);
            push_i32_n(dst, 0, 2);
            push_i32_n(dst, 4096, 2);
            // 1 block: d=2, ffn=4
            // pos_dwconv
            push_i32_n(dst, 4096, 2);
            dst.resize(dst.len() + 5 * 2, 0);
            push_i32_n(dst, 0, 2); // unit_q20
            push_i32_n(dst, 0, 2); // bias_q12
            // in_theta_q12
            push_i32_n(dst, 4096, 2);
            // q, k, v (2x2)
            for _ in 0..3 {
                dst.resize(dst.len() + 4, 0);
                push_i32_n(dst, 0, 2);
                push_i32_n(dst, 4096, 2);
            }
            // attn_theta_q14
            push_i32_n(dst, 8192, 2);
            // out_proj (2x2)
            dst.resize(dst.len() + 4, 0);
            push_i32_n(dst, 0, 2);
            push_i32_n(dst, 0, 2);
            // ff_in_theta_q12
            push_i32_n(dst, 4096, 2);
            // ff1 (4x2)
            dst.resize(dst.len() + 8, 0);
            push_i32_n(dst, 0, 4);
            push_i32_n(dst, 4096, 4);
            // ff2 (2x4)
            dst.resize(dst.len() + 8, 0);
            push_i32_n(dst, 0, 2);
            push_i32_n(dst, 0, 2);
            // head_theta_q12
            push_i32_n(dst, 4096, 2);
            // ctc_head (vocab=4, d=2)
            dst.resize(dst.len() + 8, 0);
            push_i32_n(dst, 0, 4); // unit_q20
            for v in 0..4 {
                let bias = if v == token_id { 16384i32 } else { 0i32 };
                dst.extend_from_slice(&bias.to_le_bytes());
            }
        };

        if version == SNI8_VERSION_V6 {
            let feat_dim = ROUTER_BASE_FEATURES + 2;
            push_u32(&mut b, 96); // shared_gate_q8 = 96 (37.5%)
            push_u32(&mut b, feat_dim as u32);
            for exp_id in 0..SNI8_EXPERT_COUNT {
                push_i32_n(&mut b, 0, feat_dim);
                let bias_q36: i64 = if exp_id == force_expert { 1i64 << 36 } else { 0 };
                b.extend_from_slice(&bias_q36.to_le_bytes());
            }
            let write_v6_tail = |dst: &mut Vec<u8>, token_id: usize| {
                // conv4(c3=2 -> c3=2)
                dst.resize(dst.len() + 9 * 2 * 2, 0);
                push_i32_n(dst, 0, 2);
                push_i32_n(dst, 4096, 2);
                // vband_proj(out_d=2, in_d=3*2=6)
                dst.resize(dst.len() + 2 * 6, 0);
                push_i32_n(dst, 0, 2); // unit_q20
                push_i32_n(dst, 0, 2); // bias_q12
                // 1 block + head + ctc (same after conv4)
                let mut tmp = Vec::new();
                write_tail(&mut tmp, token_id);
                // skip conv4 bytes (9*2*2 + 8*2 = 52 bytes) from write_tail
                dst.extend_from_slice(&tmp[52..]);
            };
            push_u32(&mut b, 3072);
            write_v6_tail(&mut b, force_expert.max(1));
            for exp_id in 0..SNI8_EXPERT_COUNT {
                push_u32(&mut b, 3072);
                write_v6_tail(&mut b, exp_id);
            }
        } else if version == SNI8_VERSION_V4 {
            let feat_dim = ROUTER_BASE_FEATURES + 2; // 10D channel router
            push_u32(&mut b, feat_dim as u32);
            for exp_id in 0..SNI8_EXPERT_COUNT {
                push_i32_n(&mut b, 0, feat_dim);
                let bias_q36: i64 = if exp_id == force_expert { 1i64 << 36 } else { 0 };
                b.extend_from_slice(&bias_q36.to_le_bytes());
            }
            for exp_id in 0..SNI8_EXPERT_COUNT {
                push_u32(&mut b, 3072);
                write_tail(&mut b, exp_id);
            }
        } else {
            write_tail(&mut b, 1);
        }
        b
    }

    #[test]
    fn test_simd_i8_add_and_dot_exact_parity() {
        let src: Vec<i8> = (-64..64).collect();
        let mut dst_simd = vec![100i32; src.len()];
        let mut dst_ref = dst_simd.clone();
        simd_add_i8_to_i32(&mut dst_simd, &src);
        for i in 0..src.len() {
            dst_ref[i] += src[i] as i32;
        }
        assert_eq!(dst_simd, dst_ref);

        let x_u8: Vec<u8> = (0..256).map(|i| (i % 5) as u8).collect();
        let w_i8: Vec<i8> = (0..256).map(|i| ((i as isize * 7) % 251 - 125) as i8).collect();
        let dot_simd = simd_dot_u8_small_i8(&x_u8, &w_i8);
        let dot_ref: i32 = x_u8
            .iter()
            .zip(w_i8.iter())
            .map(|(&x, &w)| (x as i32) * (w as i32))
            .sum();
        assert_eq!(dot_simd, dot_ref);
    }

    #[test]
    fn test_sni8_v3_and_v4_moe_zero_fp32_end_to_end() {
        let v3_bytes = build_minimal_sni8(SNI8_VERSION_V3, 0);
        let v3 = ZeroFp32SnnModel::from_reader(&mut &v3_bytes[..], Some(v3_bytes.len() as u64))
            .expect("SNI8 v3 로드 성공");
        assert_eq!(v3.expert_count(), 1);

        let pixels = vec![240u8; 32 * 48];
        let out_v3 = v3.recognize_line_adaptive_mode_q12(&pixels, 48, 32, true);
        assert_eq!(out_v3.decode.text, "ㄱ");
        assert!(out_v3.decode.confidence_margin_q12 > 12000);

        for target_exp in 0..SNI8_EXPERT_COUNT {
            let v4_bytes = build_minimal_sni8(SNI8_VERSION_V4, target_exp);
            let v4 = ZeroFp32SnnModel::from_reader(&mut &v4_bytes[..], Some(v4_bytes.len() as u64))
                .expect("SNI8 v4 로드 성공");
            assert_eq!(v4.expert_count(), 4);
            let out_v4 = v4.recognize_line_q12(&pixels, 48, 32);
            assert_eq!(out_v4.expert_id, target_exp);
        }
    }

    #[test]
    fn test_pure_int_stn_deskews_slanted_shaded_line() {
        let w = 160usize;
        let h = 40usize;
        let mut img = vec![255u8; w * h];
        // 좌->우 조명 그라데이션(245 -> 185) 위에 우하향으로 10px 기운 글줄(y: 10 -> 20) 배치
        for y in 0..h {
            for x in 0..w {
                let bg = 245 - ((x * 60) / w) as u8;
                img[y * w + x] = bg;
            }
        }
        for x in 12..(w - 12) {
            let cy = 12 + (x * 10) / w;
            for dy in 0..6usize {
                img[(cy + dy) * w + x] = 35;
            }
        }
        let (ink, out_h, out_w) = ZeroFp32SnnModel::preprocess_line_u8(&img, w, h);
        assert_eq!(out_h, 32);
        // 우측 어두운 배경 여백(y=2)이 그림자 때문에 잉크로 오인되지 않고 0이어야 함
        assert_eq!(ink[2 * out_w + (out_w - 8)], 0);
        // 좌측과 우측의 수직 잉크 무게중심이 STN 보정 후 수평 정렬(차이 <= 3px)되어야 함
        let centroid_y = |x_col: usize| -> i32 {
            let mut sw = 0i32;
            let mut sy = 0i32;
            for yy in 0..out_h {
                let v = ink[yy * out_w + x_col] as i32;
                sy += (yy as i32) * v;
                sw += v;
            }
            sy / sw.max(1)
        };
        let left_cy = centroid_y(20);
        let right_cy = centroid_y(out_w - 24);
        assert!(
            (left_cy - right_cy).abs() <= 3,
            "기울어진 줄이 수평 정렬되어야 함: left={left_cy}, right={right_cy}"
        );
    }

    #[test]
    fn test_sni8_v6_h48_vband_shared_routed_moe_zero_fp32() {
        let v6_bytes = build_minimal_sni8(SNI8_VERSION_V6, 2);
        let v6 = ZeroFp32SnnModel::from_reader(&mut &v6_bytes[..], Some(v6_bytes.len() as u64))
            .expect("SNI8 v6 로드 성공");
        assert_eq!(v6.format_version, SNI8_VERSION_V6);
        assert_eq!(v6.input_height(), 48);
        assert!(v6.moe.as_ref().unwrap().shared_expert.is_some());

        let pixels = vec![245u8; 48 * 96];
        let out_v6 = v6.recognize_line_adaptive_mode_q12(&pixels, 96, 48, false);
        assert_eq!(out_v6.expert_id, 2);
        assert_eq!(out_v6.decode.text, "ㄲ");
    }
}
