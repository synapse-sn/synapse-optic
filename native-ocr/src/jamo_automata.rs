//! 한글 초·중·종성 자모 분해 CTC 디코딩 및 막전위 엔트로피 마진 계산기
use crate::config::{
    BLANK_ID, CHOSEONG_COUNT, CHOSEONG_OFFSET, JONGSEONG_COUNT, JONGSEONG_OFFSET, JUNGSEONG_COUNT,
    JUNGSEONG_OFFSET, OTHER_CHARS, OTHER_OFFSET,
};
use crate::snn_q12_cortex::{
    rescore_repaired_tokens_with_cortex, JamoAltEntry, PureIntQ12Cortex,
};

const COMPAT_CHOSEONG: [char; CHOSEONG_COUNT] = [
    'ㄱ', 'ㄲ', 'ㄴ', 'ㄷ', 'ㄸ', 'ㄹ', 'ㅁ', 'ㅂ', 'ㅃ', 'ㅅ', 'ㅆ', 'ㅇ', 'ㅈ', 'ㅉ', 'ㅊ',
    'ㅋ', 'ㅌ', 'ㅍ', 'ㅎ',
];

const COMPAT_JUNGSEONG: [char; JUNGSEONG_COUNT] = [
    'ㅏ', 'ㅐ', 'ㅑ', 'ㅒ', 'ㅓ', 'ㅔ', 'ㅕ', 'ㅖ', 'ㅗ', 'ㅘ', 'ㅙ', 'ㅚ', 'ㅛ', 'ㅜ', 'ㅝ',
    'ㅞ', 'ㅟ', 'ㅠ', 'ㅡ', 'ㅢ', 'ㅣ',
];

const COMPAT_JONGSEONG: [char; JONGSEONG_COUNT] = [
    'ㄱ', 'ㄲ', 'ㄳ', 'ㄴ', 'ㄵ', 'ㄶ', 'ㄷ', 'ㄹ', 'ㄺ', 'ㄻ', 'ㄼ', 'ㄽ', 'ㄾ', 'ㄿ', 'ㅀ',
    'ㅁ', 'ㅂ', 'ㅄ', 'ㅅ', 'ㅆ', 'ㅇ', 'ㅈ', 'ㅊ', 'ㅋ', 'ㅌ', 'ㅍ', 'ㅎ',
];

/// 자모 CTC 디코딩 및 불확실성 마진 결과
#[derive(Debug, Clone)]
pub struct CtcDecodeResult {
    pub text: String,
    pub confidence_margin: f32,
    pub min_margin: f32,
    pub decoded_tokens: usize,
}

/// 100% 무부동소수점(Zero-FP32) Q12 고정소수점 자모 CTC 디코딩 결과 (`1.0 == 4096`)
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CtcDecodeResultQ12 {
    pub text: String,
    pub confidence_margin_q12: i32,
    pub min_margin_q12: i32,
    pub decoded_tokens: usize,
}

impl CtcDecodeResultQ12 {
    /// 호환성이 필요한 상위 API 경계에서만 기존 구조체로 변환
    #[inline]
    pub fn into_compat(self) -> CtcDecodeResult {
        CtcDecodeResult {
            text: self.text,
            confidence_margin: (self.confidence_margin_q12 as f32) * (1.0 / 4096.0),
            min_margin: (self.min_margin_q12 as f32) * (1.0 / 4096.0),
            decoded_tokens: self.decoded_tokens,
        }
    }
}

/// 분리된 초성/중성/종성/기호 토큰 ID 열을 완성형 유니코드 문자열로 조립합니다.
pub fn compose_jamo_tokens(token_ids: &[usize]) -> String {
    let other_vec: Vec<char> = OTHER_CHARS.chars().collect();
    let mut out = String::new();
    let mut cur_cho: Option<usize> = None;
    let mut cur_jung: Option<usize> = None;
    let mut cur_jong: Option<usize> = None;

    let flush = |out: &mut String,
                 cho: &mut Option<usize>,
                 jung: &mut Option<usize>,
                 jong: &mut Option<usize>| {
        match (*cho, *jung, *jong) {
            (Some(c), Some(v), Some(f)) => {
                // f는 0..26 (유니코드 종성 오프셋은 f + 1)
                let code = 0xAC00 + ((c * 21 + v) * 28) + (f + 1);
                if let Some(ch) = char::from_u32(code as u32) {
                    out.push(ch);
                }
            }
            (Some(c), Some(v), None) => {
                let code = 0xAC00 + ((c * 21 + v) * 28);
                if let Some(ch) = char::from_u32(code as u32) {
                    out.push(ch);
                }
            }
            (Some(c), None, _) => {
                if let Some(&ch) = COMPAT_CHOSEONG.get(c) {
                    out.push(ch);
                }
            }
            (None, Some(v), _) => {
                if let Some(&ch) = COMPAT_JUNGSEONG.get(v) {
                    out.push(ch);
                }
            }
            (None, None, Some(f)) => {
                if let Some(&ch) = COMPAT_JONGSEONG.get(f) {
                    out.push(ch);
                }
            }
            (None, None, None) => {}
        }
        *cho = None;
        *jung = None;
        *jong = None;
    };

    for &tid in token_ids {
        if tid == BLANK_ID {
            continue;
        }
        if tid >= CHOSEONG_OFFSET && tid < CHOSEONG_OFFSET + CHOSEONG_COUNT {
            let c = tid - CHOSEONG_OFFSET;
            flush(&mut out, &mut cur_cho, &mut cur_jung, &mut cur_jong);
            cur_cho = Some(c);
        } else if tid >= JUNGSEONG_OFFSET && tid < JUNGSEONG_OFFSET + JUNGSEONG_COUNT {
            let v = tid - JUNGSEONG_OFFSET;
            if cur_cho.is_some() && cur_jung.is_none() && cur_jong.is_none() {
                cur_jung = Some(v);
            } else {
                flush(&mut out, &mut cur_cho, &mut cur_jung, &mut cur_jong);
                cur_jung = Some(v);
            }
        } else if tid >= JONGSEONG_OFFSET && tid < JONGSEONG_OFFSET + JONGSEONG_COUNT {
            let f = tid - JONGSEONG_OFFSET;
            if cur_cho.is_some() && cur_jung.is_some() && cur_jong.is_none() {
                cur_jong = Some(f);
            } else {
                flush(&mut out, &mut cur_cho, &mut cur_jung, &mut cur_jong);
                cur_jong = Some(f);
            }
        } else if tid >= OTHER_OFFSET {
            flush(&mut out, &mut cur_cho, &mut cur_jung, &mut cur_jong);
            let oi = tid - OTHER_OFFSET;
            if let Some(&ch) = other_vec.get(oi) {
                out.push(ch);
            }
        }
    }

    flush(&mut out, &mut cur_cho, &mut cur_jung, &mut cur_jong);
    out
}

/// CTC 로짓 행렬([seq_len * vocab_size])을 탐욕(Greedy) 디코딩하고 V_top1 - V_top2 마진을 산출합니다.
pub fn decode_ctc_greedy(logits: &[f32], seq_len: usize, vocab_size: usize) -> CtcDecodeResult {
    if seq_len == 0 || vocab_size == 0 || logits.len() < seq_len * vocab_size {
        return CtcDecodeResult {
            text: String::new(),
            confidence_margin: 0.0,
            min_margin: 0.0,
            decoded_tokens: 0,
        };
    }

    let mut collapsed = Vec::new();
    let mut prev_id = usize::MAX;
    let mut sum_margin = 0.0f32;
    let mut min_margin = f32::MAX;
    let mut margin_count = 0usize;

    for t in 0..seq_len {
        let row = &logits[t * vocab_size..(t + 1) * vocab_size];
        let mut best_id = 0usize;
        let mut best_val = f32::NEG_INFINITY;
        let mut second_val = f32::NEG_INFINITY;

        for (i, &val) in row.iter().enumerate() {
            if val > best_val {
                second_val = best_val;
                best_val = val;
                best_id = i;
            } else if val > second_val {
                second_val = val;
            }
        }

        if best_id != BLANK_ID && best_id != prev_id {
            collapsed.push(best_id);
            let margin = if second_val.is_finite() {
                (best_val - second_val).max(0.0)
            } else {
                best_val.max(0.0)
            };
            sum_margin += margin;
            if margin < min_margin {
                min_margin = margin;
            }
            margin_count += 1;
        }
        prev_id = best_id;
    }

    let text = compose_jamo_tokens(&collapsed);
    let (confidence_margin, final_min) = if margin_count > 0 {
        let mean_m = sum_margin / margin_count as f32;
        (mean_m * 0.7 + min_margin * 0.3, min_margin)
    } else {
        (0.0, 0.0)
    };

    CtcDecodeResult {
        text,
        confidence_margin,
        min_margin: final_min,
        decoded_tokens: collapsed.len(),
    }
}

/// 어휘집 ID 순서와 1:1 일치하는 토큰 문자열 배열 생성 (`snn_v2_quant_loader::decode_ctc_topk_slots` 호환)
pub fn build_ctc_vocab_strings(vocab_size: usize) -> Vec<String> {
    let other_vec: Vec<char> = OTHER_CHARS.chars().collect();
    let mut out = Vec::with_capacity(vocab_size);
    for tid in 0..vocab_size {
        if tid == BLANK_ID {
            out.push("<blank>".to_string());
        } else if tid >= CHOSEONG_OFFSET && tid < CHOSEONG_OFFSET + CHOSEONG_COUNT {
            out.push(COMPAT_CHOSEONG[tid - CHOSEONG_OFFSET].to_string());
        } else if tid >= JUNGSEONG_OFFSET && tid < JUNGSEONG_OFFSET + JUNGSEONG_COUNT {
            out.push(COMPAT_JUNGSEONG[tid - JUNGSEONG_OFFSET].to_string());
        } else if tid >= JONGSEONG_OFFSET && tid < JONGSEONG_OFFSET + JONGSEONG_COUNT {
            out.push(COMPAT_JONGSEONG[tid - JONGSEONG_OFFSET].to_string());
        } else if tid >= OTHER_OFFSET {
            let oi = tid - OTHER_OFFSET;
            out.push(other_vec.get(oi).copied().unwrap_or(' ').to_string());
        } else {
            out.push(String::new());
        }
    }
    out
}

#[inline]
fn is_choseong_id(tid: usize) -> bool {
    tid >= CHOSEONG_OFFSET && tid < CHOSEONG_OFFSET + CHOSEONG_COUNT
}

#[inline]
fn is_jungseong_id(tid: usize) -> bool {
    tid >= JUNGSEONG_OFFSET && tid < JUNGSEONG_OFFSET + JUNGSEONG_COUNT
}

#[inline]
fn is_jongseong_id(tid: usize) -> bool {
    tid >= JONGSEONG_OFFSET && tid < JONGSEONG_OFFSET + JONGSEONG_COUNT
}

/// 한글 음절 오토마타 유효성 기반 Top-2 CTC 리스코어 디코더
/// - 프레임 마진이 좁을 때(`<= 1.65`) 고립 중성(`ㅏ..ㅣ`)이나 고립 종성이 발생하면 Top-2 정상 음절 후보로 즉시 복구
pub fn decode_ctc_syllable_rescored(
    logits: &[f32],
    seq_len: usize,
    vocab_size: usize,
) -> CtcDecodeResult {
    if seq_len == 0 || vocab_size == 0 || logits.len() < seq_len * vocab_size {
        return CtcDecodeResult {
            text: String::new(),
            confidence_margin: 0.0,
            min_margin: 0.0,
            decoded_tokens: 0,
        };
    }

    let mut collapsed: Vec<usize> = Vec::new();
    let mut alt_tokens: Vec<(usize, f32)> = Vec::new();
    let mut prev_id = usize::MAX;
    let mut sum_margin = 0.0f32;
    let mut min_margin = f32::MAX;
    let mut margin_count = 0usize;

    for t in 0..seq_len {
        let row = &logits[t * vocab_size..(t + 1) * vocab_size];
        let mut best_id = 0usize;
        let mut best_val = f32::NEG_INFINITY;
        let mut second_id = 0usize;
        let mut second_val = f32::NEG_INFINITY;

        for (i, &val) in row.iter().enumerate() {
            if val > best_val {
                second_val = best_val;
                second_id = best_id;
                best_val = val;
                best_id = i;
            } else if val > second_val {
                second_val = val;
                second_id = i;
            }
        }

        if best_id != BLANK_ID && best_id != prev_id {
            let margin = if second_val.is_finite() {
                (best_val - second_val).max(0.0)
            } else {
                best_val.max(0.0)
            };
            collapsed.push(best_id);
            alt_tokens.push((second_id, margin));
            sum_margin += margin;
            if margin < min_margin {
                min_margin = margin;
            }
            margin_count += 1;
        }
        prev_id = best_id;
    }

    // 오토마타 상태 추적: 고립 중성/종성 오타가 좁은 마진에서 발생했을 때 Top-2 후보로 교정
    let mut repaired: Vec<usize> = Vec::with_capacity(collapsed.len());
    let mut has_cho = false;
    let mut has_jung = false;

    for (idx, &tid) in collapsed.iter().enumerate() {
        let (alt_id, margin) = alt_tokens[idx];
        let mut chosen = tid;

        if is_jungseong_id(tid) && !has_cho && margin <= 1.65 {
            if alt_id == BLANK_ID {
                continue;
            }
            if is_choseong_id(alt_id) || alt_id >= OTHER_OFFSET {
                chosen = alt_id;
            }
        } else if is_jongseong_id(tid) && !(has_cho && has_jung) && margin <= 1.65 {
            if alt_id == BLANK_ID {
                continue;
            }
            if is_choseong_id(alt_id) || (has_cho && is_jungseong_id(alt_id)) || alt_id >= OTHER_OFFSET {
                chosen = alt_id;
            }
        }

        if is_choseong_id(chosen) {
            has_cho = true;
            has_jung = false;
        } else if is_jungseong_id(chosen) {
            if has_cho && !has_jung {
                has_jung = true;
            } else {
                has_cho = false;
                has_jung = false;
            }
        } else {
            has_cho = false;
            has_jung = false;
        }
        repaired.push(chosen);
    }

    let text = compose_jamo_tokens(&repaired);
    let (confidence_margin, final_min) = if margin_count > 0 {
        let mean_m = sum_margin / margin_count as f32;
        (mean_m * 0.7 + min_margin * 0.3, min_margin)
    } else {
        (0.0, 0.0)
    };

    CtcDecodeResult {
        text,
        confidence_margin,
        min_margin: final_min,
        decoded_tokens: repaired.len(),
    }
}

/// 순수 정수(`i32` Q12 고정소수점, `1.0 == 4096`) 음절 오토마타 유효성 기반 Top-2 CTC 리스코어 디코더
/// - 부동소수점 연산 0회로 Top-1/Top-2 추출, 고립 중성/종성 복구(`<= SNI8_CTC_REPAIR_MARGIN_Q12`), 정수 마진 산출을 수행합니다.
const BEAM_NEG_INF_Q12: i32 = -1_000_000_000;
const BEAM_WIDTH: usize = 6;
const BEAM_TOP_CANDIDATES: usize = 4;
const BEAM_BOUNDARY_CP: u32 = 0x23;

/// `round(4096 * ln(1 + exp(-k / 16)))` (`k = 0..=96`, `0.0 .. 6.0` 구간 무부동소수점 정밀 LUT)
const LOG1P_EXP_NEG_LUT: [i16; 97] = [
    2839, 2713, 2591, 2473, 2359, 2249, 2143, 2040, 1942, 1847, 1756, 1669, 1585, 1504, 1427, 1354,
    1283, 1216, 1151, 1090, 1032, 976, 923, 873, 825, 779, 736, 695, 656, 619, 584, 551, 520, 490,
    462, 436, 411, 387, 365, 344, 324, 305, 287, 270, 254, 239, 225, 212, 199, 187, 176, 166, 156,
    147, 138, 130, 122, 115, 108, 101, 95, 89, 84, 79, 74, 70, 66, 62, 58, 54, 51, 48, 45, 42, 40,
    37, 35, 33, 31, 29, 27, 26, 24, 23, 21, 20, 19, 18, 17, 16, 15, 14, 13, 12, 11, 11, 10,
];

#[inline(always)]
fn log_add_q12(a: i32, b: i32) -> i32 {
    if a <= BEAM_NEG_INF_Q12 {
        return b;
    }
    if b <= BEAM_NEG_INF_Q12 {
        return a;
    }
    let (hi, lo) = if a >= b { (a, b) } else { (b, a) };
    let diff = (hi as i64 - lo as i64) as usize;
    if diff >= 96 * 256 {
        return hi;
    }
    let idx = diff >> 8;
    let rem = (diff & 255) as i32;
    let v0 = LOG1P_EXP_NEG_LUT[idx] as i32;
    let v1 = LOG1P_EXP_NEG_LUT[idx + 1] as i32;
    hi + v0 + (((v1 - v0) * rem) >> 8)
}

#[derive(Clone, Copy)]
struct HangulBeamState {
    cur_cho: u8,
    cur_jung: u8,
    cur_jong: u8,
    prev2_cp: u32,
    prev1_cp: u32,
}

impl HangulBeamState {
    #[inline]
    fn initial() -> Self {
        Self {
            cur_cho: 0,
            cur_jung: 0,
            cur_jong: 0,
            prev2_cp: 0,
            prev1_cp: BEAM_BOUNDARY_CP,
        }
    }

    #[inline]
    fn flush_syllable(&mut self, cortex: Option<&PureIntQ12Cortex>) -> i32 {
        if self.cur_cho > 0 && self.cur_jung > 0 {
            let c = (self.cur_cho - 1) as u32;
            let v = (self.cur_jung - 1) as u32;
            let f = self.cur_jong as u32;
            let cp = 0xAC00 + ((c * 21 + v) * 28) + f;
            let mut bonus = 180i32;
            if let Some(cx) = cortex {
                let bi = cx.lookup_bigram_q8(self.prev1_cp, cp) as i32;
                let tri = if self.prev2_cp != 0 {
                    cx.lookup_trigram_q8(self.prev2_cp, self.prev1_cp, cp) as i32
                } else {
                    0
                };
                bonus += (((bi + tri * 2) * 3) >> 4).min(720);
            }
            self.prev2_cp = self.prev1_cp;
            self.prev1_cp = cp;
            self.cur_cho = 0;
            self.cur_jung = 0;
            self.cur_jong = 0;
            bonus
        } else if self.cur_cho > 0 || self.cur_jung > 0 || self.cur_jong > 0 {
            self.prev2_cp = self.prev1_cp;
            self.prev1_cp = BEAM_BOUNDARY_CP;
            self.cur_cho = 0;
            self.cur_jung = 0;
            self.cur_jong = 0;
            -3600
        } else {
            0
        }
    }

    #[inline]
    fn advance(&self, tok: usize, cortex: Option<&PureIntQ12Cortex>, enabled: bool) -> (Self, i32) {
        if !enabled {
            return (*self, 0);
        }
        let mut next = *self;
        if is_choseong_id(tok) {
            let d = next.flush_syllable(cortex);
            next.cur_cho = (tok - CHOSEONG_OFFSET + 1) as u8;
            (next, d)
        } else if is_jungseong_id(tok) {
            if next.cur_cho > 0 && next.cur_jung == 0 && next.cur_jong == 0 {
                next.cur_jung = (tok - JUNGSEONG_OFFSET + 1) as u8;
                (next, 0)
            } else {
                let d = next.flush_syllable(cortex);
                (next, d - 3600)
            }
        } else if is_jongseong_id(tok) {
            if next.cur_cho > 0 && next.cur_jung > 0 && next.cur_jong == 0 {
                next.cur_jong = (tok - JONGSEONG_OFFSET + 1) as u8;
                (next, 0)
            } else {
                let d = next.flush_syllable(cortex);
                (next, d - 3600)
            }
        } else {
            let mut d = next.flush_syllable(cortex);
            if tok == OTHER_OFFSET && next.prev1_cp != BEAM_BOUNDARY_CP {
                if let Some(cx) = cortex {
                    if (0xAC00..=0xD7A3).contains(&next.prev1_cp) {
                        let end_bi = cx.lookup_bigram_q8(next.prev1_cp, BEAM_BOUNDARY_CP) as i32;
                        d += (end_bi >> 3).min(240);
                    }
                }
                next.prev2_cp = next.prev1_cp;
                next.prev1_cp = BEAM_BOUNDARY_CP;
            }
            (next, d)
        }
    }
}

#[derive(Clone)]
struct BeamHyp {
    tokens: Vec<usize>,
    alts: Vec<JamoAltEntry>,
    p_b: i32,
    p_nb: i32,
    prior_q12: i32,
    h_state: HangulBeamState,
}

impl BeamHyp {
    #[inline]
    fn total_optical_q12(&self) -> i32 {
        log_add_q12(self.p_b, self.p_nb)
    }

    #[inline]
    fn rank_score_q12(&self) -> i32 {
        self.total_optical_q12().saturating_add(self.prior_q12)
    }
}

fn upsert_beam_candidate(
    pool: &mut Vec<BeamHyp>,
    tokens: &[usize],
    alts: &[JamoAltEntry],
    add_pb: i32,
    add_pnb: i32,
    prior_q12: i32,
    h_state: HangulBeamState,
) {
    for existing in pool.iter_mut() {
        if existing.tokens.len() == tokens.len() && existing.tokens == tokens {
            existing.p_b = log_add_q12(existing.p_b, add_pb);
            existing.p_nb = log_add_q12(existing.p_nb, add_pnb);
            if prior_q12 > existing.prior_q12 {
                existing.prior_q12 = prior_q12;
                existing.h_state = h_state;
            }
            return;
        }
    }
    pool.push(BeamHyp {
        tokens: tokens.to_vec(),
        alts: alts.to_vec(),
        p_b: add_pb,
        p_nb: add_pnb,
        prior_q12,
        h_state,
    });
}

/// 100% 무부동소수점 Q12 CTC 프리픽스 빔 서치(`K = 6`) + 인-빔 자모 문법 + SNNLM001 문맥 디코더
pub fn decode_ctc_syllable_rescored_q12(
    logits_q12: &[i32],
    seq_len: usize,
    vocab_size: usize,
) -> CtcDecodeResultQ12 {
    if seq_len == 0 || vocab_size == 0 || logits_q12.len() < seq_len.saturating_mul(vocab_size) {
        return CtcDecodeResultQ12 {
            text: String::new(),
            confidence_margin_q12: 0,
            min_margin_q12: 0,
            decoded_tokens: 0,
        };
    }

    let enable_hangul = vocab_size >= OTHER_OFFSET;
    let cortex_opt = if enable_hangul {
        PureIntQ12Cortex::load_default_cached()
    } else {
        None
    };

    let mut beams: Vec<BeamHyp> = Vec::with_capacity(BEAM_WIDTH);
    beams.push(BeamHyp {
        tokens: Vec::new(),
        alts: Vec::new(),
        p_b: 0,
        p_nb: BEAM_NEG_INF_Q12,
        prior_q12: 0,
        h_state: HangulBeamState::initial(),
    });
    let mut next_pool: Vec<BeamHyp> = Vec::with_capacity(BEAM_WIDTH * (BEAM_TOP_CANDIDATES + 2));

    let mut prev_greedy_id = usize::MAX;
    let mut sum_margin_q12: i64 = 0;
    let mut min_margin_q12: i32 = i32::MAX;
    let mut margin_count: usize = 0;

    for t in 0..seq_len {
        let row = &logits_q12[t * vocab_size..(t + 1) * vocab_size];

        let mut log_z = BEAM_NEG_INF_Q12;
        let mut best_all_id = 0usize;
        let mut best_all_val = i32::MIN;
        let mut second_all_val = i32::MIN;
        let mut top_nb_ids = [0usize; BEAM_TOP_CANDIDATES];
        let mut top_nb_vals = [i32::MIN; BEAM_TOP_CANDIDATES];

        for (i, &val) in row.iter().enumerate() {
            log_z = log_add_q12(log_z, val);
            if val > best_all_val {
                second_all_val = best_all_val;
                best_all_val = val;
                best_all_id = i;
            } else if val > second_all_val {
                second_all_val = val;
            }

            if i != BLANK_ID && val > top_nb_vals[BEAM_TOP_CANDIDATES - 1] {
                let mut pos = BEAM_TOP_CANDIDATES - 1;
                while pos > 0 && val > top_nb_vals[pos - 1] {
                    top_nb_vals[pos] = top_nb_vals[pos - 1];
                    top_nb_ids[pos] = top_nb_ids[pos - 1];
                    pos -= 1;
                }
                top_nb_vals[pos] = val;
                top_nb_ids[pos] = i;
            }
        }

        if best_all_id != BLANK_ID && best_all_id != prev_greedy_id {
            let m_q12 = if second_all_val > i32::MIN {
                best_all_val.saturating_sub(second_all_val).max(0)
            } else {
                best_all_val.max(0)
            };
            sum_margin_q12 += m_q12 as i64;
            if m_q12 < min_margin_q12 {
                min_margin_q12 = m_q12;
            }
            margin_count += 1;
        }
        prev_greedy_id = best_all_id;

        let lp_blank = row[BLANK_ID].saturating_sub(log_z);

        if best_all_id == BLANK_ID && lp_blank >= -64 {
            for b in beams.iter_mut() {
                let pt = b.total_optical_q12();
                b.p_b = pt.saturating_add(lp_blank);
                b.p_nb = BEAM_NEG_INF_Q12;
            }
            continue;
        }

        let active_nb_cnt = if best_all_id != BLANK_ID
            && best_all_val.saturating_sub(second_all_val) >= 12288
        {
            1
        } else {
            BEAM_TOP_CANDIDATES.min(vocab_size.saturating_sub(1))
        };

        next_pool.clear();
        let mut ext_tokens_buf = Vec::new();
        let mut ext_alts_buf = Vec::new();

        for b in &beams {
            let p_tot = b.total_optical_q12();
            let last_tok = b.tokens.last().copied().unwrap_or(BLANK_ID);

            upsert_beam_candidate(
                &mut next_pool,
                &b.tokens,
                &b.alts,
                p_tot.saturating_add(lp_blank),
                BEAM_NEG_INF_Q12,
                b.prior_q12,
                b.h_state,
            );

            for k in 0..active_nb_cnt {
                let c_id = top_nb_ids[k];
                let c_val = top_nb_vals[k];
                if c_id == BLANK_ID || c_val == i32::MIN {
                    continue;
                }
                let lp_c = c_val.saturating_sub(log_z);
                if lp_c < -24576 {
                    continue;
                }

                let (alt1_id, alt1_val, alt2_id, alt2_val) = if k == 0 {
                    (
                        top_nb_ids.get(1).copied().unwrap_or(0),
                        top_nb_vals.get(1).copied().unwrap_or(c_val),
                        top_nb_ids.get(2).copied().unwrap_or(0),
                        top_nb_vals.get(2).copied().unwrap_or(c_val),
                    )
                } else if k == 1 {
                    (
                        top_nb_ids[0],
                        top_nb_vals[0],
                        top_nb_ids.get(2).copied().unwrap_or(0),
                        top_nb_vals.get(2).copied().unwrap_or(c_val),
                    )
                } else {
                    (
                        top_nb_ids[0],
                        top_nb_vals[0],
                        top_nb_ids[1],
                        top_nb_vals[1],
                    )
                };
                let alt_entry: JamoAltEntry = (
                    alt1_id,
                    c_val.saturating_sub(alt1_val).max(0),
                    alt2_id,
                    c_val.saturating_sub(alt2_val).max(0),
                );

                if c_id == last_tok {
                    if b.p_nb > BEAM_NEG_INF_Q12 {
                        upsert_beam_candidate(
                            &mut next_pool,
                            &b.tokens,
                            &b.alts,
                            BEAM_NEG_INF_Q12,
                            b.p_nb.saturating_add(lp_c),
                            b.prior_q12,
                            b.h_state,
                        );
                    }
                    if b.p_b > BEAM_NEG_INF_Q12 {
                        let (next_h, d_prior) = b.h_state.advance(c_id, cortex_opt, enable_hangul);
                        ext_tokens_buf.clear();
                        ext_tokens_buf.extend_from_slice(&b.tokens);
                        ext_tokens_buf.push(c_id);
                        ext_alts_buf.clear();
                        ext_alts_buf.extend_from_slice(&b.alts);
                        ext_alts_buf.push(alt_entry);
                        upsert_beam_candidate(
                            &mut next_pool,
                            &ext_tokens_buf,
                            &ext_alts_buf,
                            BEAM_NEG_INF_Q12,
                            b.p_b.saturating_add(lp_c),
                            b.prior_q12.saturating_add(d_prior),
                            next_h,
                        );
                    }
                } else {
                    let (next_h, d_prior) = b.h_state.advance(c_id, cortex_opt, enable_hangul);
                    ext_tokens_buf.clear();
                    ext_tokens_buf.extend_from_slice(&b.tokens);
                    ext_tokens_buf.push(c_id);
                    ext_alts_buf.clear();
                    ext_alts_buf.extend_from_slice(&b.alts);
                    ext_alts_buf.push(alt_entry);
                    upsert_beam_candidate(
                        &mut next_pool,
                        &ext_tokens_buf,
                        &ext_alts_buf,
                        BEAM_NEG_INF_Q12,
                        p_tot.saturating_add(lp_c),
                        b.prior_q12.saturating_add(d_prior),
                        next_h,
                    );
                }
            }
        }

        next_pool.sort_unstable_by(|a, b| b.rank_score_q12().cmp(&a.rank_score_q12()));
        next_pool.truncate(BEAM_WIDTH);
        std::mem::swap(&mut beams, &mut next_pool);
    }

    for b in beams.iter_mut() {
        if enable_hangul {
            let mut tail_h = b.h_state;
            let flush_d = tail_h.flush_syllable(cortex_opt);
            if (0xAC00..=0xD7A3).contains(&tail_h.prev1_cp) {
                if let Some(cx) = cortex_opt {
                    let end_bi = cx.lookup_bigram_q8(tail_h.prev1_cp, BEAM_BOUNDARY_CP) as i32;
                    b.prior_q12 = b.prior_q12.saturating_add((end_bi >> 3).min(240));
                }
            }
            b.prior_q12 = b.prior_q12.saturating_add(flush_d);
        }
    }
    beams.sort_unstable_by(|a, b| b.rank_score_q12().cmp(&a.rank_score_q12()));

    let (mut best_tokens, best_alts) = if let Some(top) = beams.into_iter().next() {
        (top.tokens, top.alts)
    } else {
        (Vec::new(), Vec::new())
    };

    if enable_hangul {
        rescore_repaired_tokens_with_cortex(&mut best_tokens, &best_alts);
    }

    let text = compose_jamo_tokens(&best_tokens);
    let (confidence_margin_q12, final_min_q12) = if margin_count > 0 {
        let mean_q12 = (sum_margin_q12 + (margin_count as i64 / 2)) / (margin_count as i64);
        let blended = ((mean_q12 * 7 + (min_margin_q12 as i64) * 3 + 5) / 10) as i32;
        (blended, min_margin_q12)
    } else {
        (0, 0)
    };

    CtcDecodeResultQ12 {
        text,
        confidence_margin_q12,
        min_margin_q12: final_min_q12,
        decoded_tokens: best_tokens.len(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_compose_korean_syllables_without_ambiguous_batchim() {
        // "각아" = 초(ㄱ:1) 중(ㅏ:20) 종(ㄱ:41) + 초(ㅇ:12) 중(ㅏ:20)
        // "가가" = 초(ㄱ:1) 중(ㅏ:20) + 초(ㄱ:1) 중(ㅏ:20)
        let gak_a = compose_jamo_tokens(&[1, 20, 41, 12, 20]);
        assert_eq!(gak_a, "각아");

        // "한글 100%" = ㅎ(19)+ㅏ(20)+ㄴ(44) + ㄱ(1)+ㅡ(38)+ㄹ(48) + " "(68) + 1(70) + 0(69) + 0(69) + %(100?)
        let space_idx = OTHER_OFFSET;
        let one_idx = OTHER_OFFSET + 2;
        let zero_idx = OTHER_OFFSET + 1;
        let pct_pos = OTHER_CHARS.chars().position(|c| c == '%').unwrap();
        let han_geul = compose_jamo_tokens(&[
            19,
            20,
            44,
            1,
            38,
            48,
            space_idx,
            one_idx,
            zero_idx,
            zero_idx,
            OTHER_OFFSET + pct_pos,
        ]);
        assert_eq!(han_geul, "한글 100%");
    }

    #[test]
    fn test_ctc_greedy_collapses_repeats_and_computes_margin() {
        let vocab = 157;
        // t=0: ㄱ(1), t=1: ㄱ(1), t=2: blank(0), t=3: ㅏ(20)
        let mut logits = vec![-2.0f32; 4 * vocab];
        logits[0 * vocab + 1] = 4.0;
        logits[1 * vocab + 1] = 3.5;
        logits[2 * vocab + 0] = 5.0;
        logits[3 * vocab + 20] = 6.0;

        let res = decode_ctc_greedy(&logits, 4, vocab);
        assert_eq!(res.text, "가");
        assert_eq!(res.decoded_tokens, 2);
        assert!(res.confidence_margin >= 5.5);
    }

    #[test]
    fn test_q12_prefix_beam_recovers_split_frame_faint_jamo() {
        // Greedy argmax가 두 프레임 모두 Blank(0)로 삭제해버리는 미세 획 분할 상황을
        // 순수 정수 Q12 프리픽스 빔 서치가 다중 경로 합산으로 정확히 복원하는지 검증합니다.
        let vocab = 271;
        let mut logits_q12 = vec![-24576i32; 5 * vocab];
        // t=0, 1: Blank = 4096 (P ~ 0.54), 초성 'ㄱ'(1) = 3450 (P ~ 0.46) -> 2프레임 합산 시 'ㄱ'이 우세!
        logits_q12[0 * vocab + BLANK_ID] = 4096;
        logits_q12[0 * vocab + 1] = 3450;
        logits_q12[1 * vocab + BLANK_ID] = 4096;
        logits_q12[1 * vocab + 1] = 3450;
        // t=2: 명확한 여백 Blank
        logits_q12[2 * vocab + BLANK_ID] = 16384;
        // t=3, 4: Blank = 4096, 중성 'ㅏ'(20) = 3450 -> 2프레임 합산 시 'ㅏ'가 우세!
        logits_q12[3 * vocab + BLANK_ID] = 4096;
        logits_q12[3 * vocab + 20] = 3450;
        logits_q12[4 * vocab + BLANK_ID] = 4096;
        logits_q12[4 * vocab + 20] = 3450;

        let out = decode_ctc_syllable_rescored_q12(&logits_q12, 5, vocab);
        assert_eq!(out.text, "가");
        assert_eq!(out.decoded_tokens, 2);
    }
}
