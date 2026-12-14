//! 순수 정수(`SNNLM001` 오픈 어드레싱 해시 테이블, `f32`/`f64` 0 바이트) 한국어 음절 문맥 리랭커
//! - 광학 인식기(`jamo_automata.rs`)가 마진이 좁은 자모 위치(`<= 2.0`)에서 내놓은 Top-2 시각 대안 자모만을 대상으로,
//!   기존 음절이 위키백과 코퍼스 Trigram에 전혀 없고(`orig_tri == 0`) 대안 음절이 검증된 고빈도 연어를 형성할 때만
//!   오타 음절을 외과적으로 복원합니다 (환각·고유명사 훼손 원천 차단).

use std::env;
use std::fs::File;
use std::io::Read;
use std::path::Path;
use std::sync::OnceLock;

use crate::config::{
    CHOSEONG_COUNT, CHOSEONG_OFFSET, JONGSEONG_COUNT, JONGSEONG_OFFSET, JUNGSEONG_COUNT,
    JUNGSEONG_OFFSET,
};

const SNNLM_MAGIC: &[u8; 8] = b"SNNLM001";
const BOUNDARY_CODE: u32 = 0x23; // '#'
const MAX_CORTEX_RESCORE_MARGIN_Q12: i32 = 9011; // Q12 2.2 이하 불확실 자모 후보 검토
const MAX_CORTEX_DUAL_MARGIN_Q12: i32 = 7373; // Q12 1.8 이하 동시 2자모 교정 후보 검토

/// 위치별 `(Top-2 토큰 ID, Top-1 대비 마진 Q12, Top-3 토큰 ID, Top-1 대비 마진 Q12)`
pub type JamoAltEntry = (usize, i32, usize, i32);

#[derive(Debug)]
pub struct PureIntQ12Cortex {
    bi_mask: u32,
    bi_keys: Vec<u32>,
    bi_counts_q8: Vec<u16>,
    tri_mask: u32,
    tri_keys: Vec<u32>,
    tri_counts_q8: Vec<u16>,
}

#[inline(always)]
fn fnv1a_pair(a: u32, b: u32) -> u32 {
    let mut h: u32 = 0x811C_9DC5;
    h = (h ^ a).wrapping_mul(0x0100_0193);
    h = (h ^ b).wrapping_mul(0x0100_0193);
    if h == 0 { 1 } else { h }
}

#[inline(always)]
fn fnv1a_triple(a: u32, b: u32, c: u32) -> u32 {
    let mut h: u32 = 0x811C_9DC5;
    h = (h ^ a).wrapping_mul(0x0100_0193);
    h = (h ^ b).wrapping_mul(0x0100_0193);
    h = (h ^ c).wrapping_mul(0x0100_0193);
    if h == 0 { 1 } else { h }
}

#[inline]
fn is_hangul_syllable_cp(cp: u32) -> bool {
    (0xAC00..=0xD7A3).contains(&cp)
}

impl PureIntQ12Cortex {
    pub fn from_bytes(buf: &[u8]) -> Result<Self, String> {
        if buf.len() < 16 || &buf[0..8] != SNNLM_MAGIC {
            return Err("유효한 SNNLM001 매직 헤더가 아닙니다.".to_string());
        }
        let bi_cap = u32::from_le_bytes([buf[8], buf[9], buf[10], buf[11]]) as usize;
        let tri_cap = u32::from_le_bytes([buf[12], buf[13], buf[14], buf[15]]) as usize;
        if !bi_cap.is_power_of_two() || !tri_cap.is_power_of_two() {
            return Err("SNNLM001 해시 용량은 2의 거듭제곱이어야 합니다.".to_string());
        }
        let expected = 16usize
            .saturating_add(bi_cap.saturating_mul(6))
            .saturating_add(tri_cap.saturating_mul(6));
        if buf.len() < expected {
            return Err("SNNLM001 바이트 길이가 부족합니다.".to_string());
        }

        let mut off = 16usize;
        let mut bi_keys = Vec::with_capacity(bi_cap);
        for _ in 0..bi_cap {
            bi_keys.push(u32::from_le_bytes([
                buf[off],
                buf[off + 1],
                buf[off + 2],
                buf[off + 3],
            ]));
            off += 4;
        }
        let mut bi_counts_q8 = Vec::with_capacity(bi_cap);
        for _ in 0..bi_cap {
            bi_counts_q8.push(u16::from_le_bytes([buf[off], buf[off + 1]]));
            off += 2;
        }

        let mut tri_keys = Vec::with_capacity(tri_cap);
        for _ in 0..tri_cap {
            tri_keys.push(u32::from_le_bytes([
                buf[off],
                buf[off + 1],
                buf[off + 2],
                buf[off + 3],
            ]));
            off += 4;
        }
        let mut tri_counts_q8 = Vec::with_capacity(tri_cap);
        for _ in 0..tri_cap {
            tri_counts_q8.push(u16::from_le_bytes([buf[off], buf[off + 1]]));
            off += 2;
        }

        Ok(Self {
            bi_mask: (bi_cap - 1) as u32,
            bi_keys,
            bi_counts_q8,
            tri_mask: (tri_cap - 1) as u32,
            tri_keys,
            tri_counts_q8,
        })
    }

    pub fn load_default_cached() -> Option<&'static Self> {
        static CACHE: OnceLock<Option<PureIntQ12Cortex>> = OnceLock::new();
        CACHE
            .get_or_init(|| {
                let mut candidates = Vec::new();
                if let Ok(env_p) = env::var("SYNAPSE_SNN_CORTEX_PATH") {
                    if !env_p.trim().is_empty() {
                        candidates.push(env_p);
                    }
                }
                for p in [
                    "native-ocr/weights/synapse_kr_q12_cortex.snnlm",
                    "weights/synapse_kr_q12_cortex.snnlm",
                    "../native-ocr/weights/synapse_kr_q12_cortex.snnlm",
                    "D:/synapse/optic/native-ocr/weights/synapse_kr_q12_cortex.snnlm",
                ] {
                    candidates.push(p.to_string());
                }
                for cand in candidates {
                    if Path::new(&cand).exists() {
                        if let Ok(mut f) = File::open(&cand) {
                            let mut buf = Vec::new();
                            if f.read_to_end(&mut buf).is_ok() {
                                if let Ok(cortex) = Self::from_bytes(&buf) {
                                    return Some(cortex);
                                }
                            }
                        }
                    }
                }
                None
            })
            .as_ref()
    }

    #[inline]
    pub fn lookup_bigram_q8(&self, a: u32, b: u32) -> i32 {
        if a == BOUNDARY_CODE && b == BOUNDARY_CODE {
            return 0;
        }
        let key = fnv1a_pair(a, b);
        let mut slot = key & self.bi_mask;
        for _ in 0..32 {
            let k = self.bi_keys[slot as usize];
            if k == key {
                return self.bi_counts_q8[slot as usize] as i32;
            }
            if k == 0 {
                return 0;
            }
            slot = (slot + 1) & self.bi_mask;
        }
        0
    }

    #[inline]
    pub fn lookup_trigram_q8(&self, a: u32, b: u32, c: u32) -> i32 {
        let key = fnv1a_triple(a, b, c);
        let mut slot = key & self.tri_mask;
        for _ in 0..32 {
            let k = self.tri_keys[slot as usize];
            if k == key {
                return self.tri_counts_q8[slot as usize] as i32;
            }
            if k == 0 {
                return 0;
            }
            slot = (slot + 1) & self.tri_mask;
        }
        0
    }
}

#[derive(Clone, Copy)]
struct ComposedUnit {
    cp: u32, // 한글 음절이면 0xAC00..=0xD7A3, 공백/기호이면 BOUNDARY_CODE
    tok_start: usize,
    tok_end: usize, // exclusive
}

fn try_compose_single_syllable(slice: &[usize]) -> Option<u32> {
    match slice.len() {
        2 => {
            let t0 = slice[0];
            let t1 = slice[1];
            if (CHOSEONG_OFFSET..CHOSEONG_OFFSET + CHOSEONG_COUNT).contains(&t0)
                && (JUNGSEONG_OFFSET..JUNGSEONG_OFFSET + JUNGSEONG_COUNT).contains(&t1)
            {
                let c = (t0 - CHOSEONG_OFFSET) as u32;
                let v = (t1 - JUNGSEONG_OFFSET) as u32;
                Some(0xAC00 + (c * 21 + v) * 28)
            } else {
                None
            }
        }
        3 => {
            let t0 = slice[0];
            let t1 = slice[1];
            let t2 = slice[2];
            if (CHOSEONG_OFFSET..CHOSEONG_OFFSET + CHOSEONG_COUNT).contains(&t0)
                && (JUNGSEONG_OFFSET..JUNGSEONG_OFFSET + JUNGSEONG_COUNT).contains(&t1)
                && (JONGSEONG_OFFSET..JONGSEONG_OFFSET + JONGSEONG_COUNT).contains(&t2)
            {
                let c = (t0 - CHOSEONG_OFFSET) as u32;
                let v = (t1 - JUNGSEONG_OFFSET) as u32;
                let f = (t2 - JONGSEONG_OFFSET + 1) as u32;
                Some(0xAC00 + (c * 21 + v) * 28 + f)
            } else {
                None
            }
        }
        _ => None,
    }
}

fn segment_units(tokens: &[usize]) -> Vec<ComposedUnit> {
    let mut units = Vec::new();
    let n = tokens.len();
    let mut i = 0usize;
    while i < n {
        let t0 = tokens[i];
        if (CHOSEONG_OFFSET..CHOSEONG_OFFSET + CHOSEONG_COUNT).contains(&t0)
            && i + 1 < n
            && (JUNGSEONG_OFFSET..JUNGSEONG_OFFSET + JUNGSEONG_COUNT).contains(&tokens[i + 1])
        {
            if i + 2 < n
                && (JONGSEONG_OFFSET..JONGSEONG_OFFSET + JONGSEONG_COUNT).contains(&tokens[i + 2])
            {
                if let Some(cp) = try_compose_single_syllable(&tokens[i..i + 3]) {
                    units.push(ComposedUnit {
                        cp,
                        tok_start: i,
                        tok_end: i + 3,
                    });
                    i += 3;
                    continue;
                }
            }
            if let Some(cp) = try_compose_single_syllable(&tokens[i..i + 2]) {
                units.push(ComposedUnit {
                    cp,
                    tok_start: i,
                    tok_end: i + 2,
                });
                i += 2;
                continue;
            }
        }
        units.push(ComposedUnit {
            cp: BOUNDARY_CODE,
            tok_start: i,
            tok_end: i + 1,
        });
        i += 1;
    }
    units
}

/// 자모 토큰 배열과 각 위치의 `(alt1, m1_q12, alt2, m2_q12)`를 받아 순수 정수 Q12 코텍스 문맥 교정을 수행합니다.
pub fn rescore_repaired_tokens_with_cortex(
    tokens: &mut [usize],
    alt_for_token: &[JamoAltEntry],
) {
    if tokens.len() < 2 || tokens.len() != alt_for_token.len() {
        return;
    }
    let Some(cortex) = PureIntQ12Cortex::load_default_cached() else {
        return;
    };

    let mut units = segment_units(tokens);
    if units.len() < 2 {
        return;
    }

    for u_idx in 0..units.len() {
        let unit = units[u_idx];
        if !is_hangul_syllable_cp(unit.cp) {
            continue;
        }
        let prev_cp = if u_idx > 0 {
            units[u_idx - 1].cp
        } else {
            BOUNDARY_CODE
        };
        let next_cp = if u_idx + 1 < units.len() {
            units[u_idx + 1].cp
        } else {
            BOUNDARY_CODE
        };
        if prev_cp == BOUNDARY_CODE && next_cp == BOUNDARY_CODE {
            continue;
        }

        let orig_tri = cortex.lookup_trigram_q8(prev_cp, unit.cp, next_cp);
        // 원본 음절이 이미 충분히 높은 빈도(>= 520, 약 7회 이상)의 검증된 연어이면 절대 건드리지 않음
        if orig_tri >= 520 {
            continue;
        }
        let orig_l_bi = cortex.lookup_bigram_q8(prev_cp, unit.cp);
        let orig_r_bi = cortex.lookup_bigram_q8(unit.cp, next_cp);
        if orig_l_bi >= 760 && orig_r_bi >= 760 && orig_tri > 0 {
            continue;
        }
        let orig_ctx_score = orig_tri * 2 + orig_l_bi + orig_r_bi;

        // 1) 단일 자모(Top-2 / Top-3) 치환 후보 평가 (로그우도비 격자 비교 + 어절 경계 2음절 복원 지원)
        let mut best_edit: Option<(usize, usize, Option<(usize, usize)>, u32, i32)> = None;
        let span_len = unit.tok_end - unit.tok_start;
        for pos in unit.tok_start..unit.tok_end {
            let (alt1_tid, m1_q12, alt2_tid, m2_q12) = alt_for_token[pos];
            for &(alt_tid, margin_q12) in &[(alt1_tid, m1_q12), (alt2_tid, m2_q12)] {
                let max_allowed_margin = if orig_tri == 0 {
                    MAX_CORTEX_RESCORE_MARGIN_Q12
                } else {
                    4505 // 원본 희귀 연어가 존재할 때는 시각 마진 <= 1.10 인 초불확실 자모만 허용
                };
                if margin_q12 > max_allowed_margin {
                    continue;
                }
                let mut trial = tokens[unit.tok_start..unit.tok_end].to_vec();
                trial[pos - unit.tok_start] = alt_tid;
                let Some(cand_cp) = try_compose_single_syllable(&trial) else {
                    continue;
                };
                if cand_cp == unit.cp {
                    continue;
                }

                let cand_tri = cortex.lookup_trigram_q8(prev_cp, cand_cp, next_cp);
                let cand_l_bi = cortex.lookup_bigram_q8(prev_cp, cand_cp);
                let cand_r_bi = cortex.lookup_bigram_q8(cand_cp, next_cp);

                let strong_evidence = if orig_tri == 0 {
                    cand_tri >= 660
                        || (cand_l_bi >= 750 && cand_r_bi >= 750 && orig_l_bi == 0 && orig_r_bi == 0)
                        || (prev_cp == BOUNDARY_CODE
                            && next_cp != BOUNDARY_CODE
                            && orig_r_bi == 0
                            && cand_r_bi >= 960
                            && margin_q12 <= 4096)
                        || (next_cp == BOUNDARY_CODE
                            && prev_cp != BOUNDARY_CODE
                            && orig_l_bi == 0
                            && cand_l_bi >= 960
                            && margin_q12 <= 4096)
                } else {
                    cand_tri >= 920 && cand_tri >= orig_tri + 700
                };
                if !strong_evidence {
                    continue;
                }

                let cand_ctx_score = cand_tri * 2 + cand_l_bi + cand_r_bi;
                let optical_penalty = (margin_q12.max(0)) >> 2;
                let net_gain = cand_ctx_score - orig_ctx_score - optical_penalty;
                let req_gain = if orig_tri == 0 { 600 } else { 950 };
                if net_gain >= req_gain
                    && best_edit
                        .as_ref()
                        .map_or(true, |&(_, _, _, _, prev_gain)| net_gain > prev_gain)
                {
                    best_edit = Some((pos, alt_tid, None, cand_cp, net_gain));
                }
            }
        }

        // 2) 단일 음절 내 2개 자모 동시 불확실 구간(`<= 1.8`) 교차 복원 (강력한 검증 Trigram 전용)
        if span_len >= 2 {
            for p1 in unit.tok_start..unit.tok_end {
                let (a1, m1, _, _) = alt_for_token[p1];
                if m1 > MAX_CORTEX_DUAL_MARGIN_Q12 {
                    continue;
                }
                for p2 in (p1 + 1)..unit.tok_end {
                    let (a2, m2, _, _) = alt_for_token[p2];
                    if m2 > MAX_CORTEX_DUAL_MARGIN_Q12 {
                        continue;
                    }
                    let mut trial = tokens[unit.tok_start..unit.tok_end].to_vec();
                    trial[p1 - unit.tok_start] = a1;
                    trial[p2 - unit.tok_start] = a2;
                    let Some(cand_cp) = try_compose_single_syllable(&trial) else {
                        continue;
                    };
                    if cand_cp == unit.cp {
                        continue;
                    }
                    let cand_tri = cortex.lookup_trigram_q8(prev_cp, cand_cp, next_cp);
                    if cand_tri < 740 {
                        continue;
                    }
                    let cand_l_bi = cortex.lookup_bigram_q8(prev_cp, cand_cp);
                    let cand_r_bi = cortex.lookup_bigram_q8(cand_cp, next_cp);
                    let cand_ctx_score = cand_tri * 2 + cand_l_bi + cand_r_bi;
                    let optical_penalty = (m1.max(0) + m2.max(0)) >> 2;
                    let net_gain = cand_ctx_score - orig_ctx_score - optical_penalty;
                    if net_gain >= 780
                        && best_edit
                            .as_ref()
                            .map_or(true, |&(_, _, _, _, prev_gain)| net_gain > prev_gain)
                    {
                        best_edit = Some((p1, a1, Some((p2, a2)), cand_cp, net_gain));
                    }
                }
            }
        }

        if let Some((p1, a1, second_opt, cand_cp, _)) = best_edit {
            tokens[p1] = a1;
            if let Some((p2, a2)) = second_opt {
                tokens[p2] = a2;
            }
            units[u_idx].cp = cand_cp;
        }
    }
}

/// Top-2 전문가 경합(`handwriting` vs `print/table/exam`) 시 디코딩 후보의 순수 정수 Q12 어휘·음절 정합성 점수 산출
/// - 부동소수점 0회: 광학 확신 마진 + 완성형 음절 정합 보너스 - 고립 자모 깨짐 페널티 + SNNLM001 문맥 연어 점수
pub fn score_decoded_line_plausibility_q12(text: &str, conf_margin_q12: i32) -> i32 {
    if text.is_empty() {
        return i32::MIN / 4;
    }
    let mut cps: Vec<u32> = Vec::with_capacity(text.len());
    let mut broken_jamo_cnt: i32 = 0;
    let mut valid_char_cnt: i32 = 0;

    for ch in text.chars() {
        let cp = ch as u32;
        if (0x3131..=0x318E).contains(&cp) {
            broken_jamo_cnt += 1;
            cps.push(BOUNDARY_CODE);
        } else if is_hangul_syllable_cp(cp) {
            valid_char_cnt += 1;
            cps.push(cp);
        } else if ch.is_ascii_alphanumeric() {
            valid_char_cnt += 1;
            cps.push(BOUNDARY_CODE);
        } else {
            cps.push(BOUNDARY_CODE);
        }
    }

    let total_chars = (valid_char_cnt + broken_jamo_cnt).max(1);
    let broken_penalty_q12 = (broken_jamo_cnt * 4096) / total_chars + broken_jamo_cnt * 900;

    let mut lm_bonus_q12: i32 = 0;
    if let Some(cortex) = PureIntQ12Cortex::load_default_cached() {
        let mut lm_sum: i64 = 0;
        let mut lm_cnt: i64 = 0;
        for i in 0..cps.len() {
            let cur = cps[i];
            if !is_hangul_syllable_cp(cur) {
                continue;
            }
            let prev = if i > 0 { cps[i - 1] } else { BOUNDARY_CODE };
            let next = if i + 1 < cps.len() { cps[i + 1] } else { BOUNDARY_CODE };
            let tri = cortex.lookup_trigram_q8(prev, cur, next) as i64;
            let bi_l = cortex.lookup_bigram_q8(prev, cur) as i64;
            let bi_r = cortex.lookup_bigram_q8(cur, next) as i64;
            lm_sum += tri * 2 + bi_l + bi_r;
            lm_cnt += 1;
        }
        if lm_cnt > 0 {
            // 평균 연어 점수(0..~3200)를 Q12 보너스(최대 ~3600)로 반영
            lm_bonus_q12 = (((lm_sum * 9) / (lm_cnt * 8)).min(3800)) as i32;
        }
    }

    conf_margin_q12
        .saturating_add(lm_bonus_q12)
        .saturating_sub(broken_penalty_q12)
}
