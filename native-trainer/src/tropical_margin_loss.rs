//! 무-Softmax (`exp` / `log` / 부동소수점 0회) 순수 정수 대마진 힌지 손실 & Tropical Viterbi 강제 정렬기
//! - 모든 시퀀스 정렬은 Max-Sum Tropical Semiring (`+`, `max`, `i64` 정수 비교)만으로 수행됩니다.
//! - 이미 목표 마진을 확보한 샘플/프레임은 오차 신호 0으로 즉시 스킵되어 연산량을 대폭 절감합니다.

use synapse_snn_ocr::config::BLANK_ID;

/// 단일 타임스텝 다중클래스 순수 정수 대마진 힌지 오차 신호 생성
/// - 반환: `(정수 힌지 손실, 정답 일치 여부)`
/// - `signal_out`에는 강화할 정답 클래스에 `+strength`, 억제할 최고 침범 오답 클래스에 `-strength`가 기록됩니다.
#[inline]
pub fn integer_multiclass_margin_signal(
    logits_q12: &[i32],
    target_id: usize,
    margin_q12: i32,
    strength: i32,
    signal_out: &mut [i32],
) -> (i64, bool) {
    let vocab = logits_q12.len();
    if vocab < 2 || target_id >= vocab || signal_out.len() < vocab {
        return (0, false);
    }

    let target_val = logits_q12[target_id];
    let mut best_rival_id = if target_id == 0 { 1 } else { 0 };
    let mut best_rival_val = i32::MIN;
    let mut overall_best_id = 0usize;
    let mut overall_best_val = i32::MIN;

    for (i, &v) in logits_q12.iter().enumerate() {
        if v > overall_best_val {
            overall_best_val = v;
            overall_best_id = i;
        }
        if i != target_id && v > best_rival_val {
            best_rival_val = v;
            best_rival_id = i;
        }
    }

    let is_correct = overall_best_id == target_id;
    let gap = (target_val as i64) - (best_rival_val as i64);
    let m64 = margin_q12 as i64;
    if gap >= m64 {
        return (0, is_correct);
    }

    let deficit = m64 - gap;
    // 마진 부족분에 비례해 1..=4배 정수 자극 강도 부여 (부동소수점 0회)
    let scale = if deficit >= m64 * 2 {
        3
    } else if deficit >= m64 {
        2
    } else {
        1
    };
    let impulse = strength.saturating_mul(scale);
    signal_out[target_id] = signal_out[target_id].saturating_add(impulse);
    signal_out[best_rival_id] = signal_out[best_rival_id].saturating_sub(impulse);

    (deficit, is_correct)
}

/// 순수 정수 Tropical Viterbi (`Max-Sum`) CTC 강제 정렬기
/// - `logits_q12`: `[seq_len * vocab_size]`
/// - `target_tokens`: 비-Blank 정답 토큰 시퀀스 `[U]`
/// - 반환: 길이 `seq_len`의 프레임별 최적 목표 토큰 ID 시퀀스 (`None`이면 시퀀스 길이 부족으로 정렬 불가)
pub fn tropical_viterbi_ctc_align(
    logits_q12: &[i32],
    seq_len: usize,
    vocab_size: usize,
    target_tokens: &[usize],
) -> Option<Vec<usize>> {
    if seq_len == 0 || vocab_size == 0 || logits_q12.len() < seq_len.saturating_mul(vocab_size) {
        return None;
    }
    if target_tokens.is_empty() {
        return Some(vec![BLANK_ID; seq_len]);
    }
    if target_tokens.iter().any(|&tid| tid >= vocab_size || tid == BLANK_ID) {
        return None;
    }

    // 최소 필요 프레임 수 검사 (연속 동일 토큰 사이에는 반드시 Blank 1개 필요)
    let mut repeats = 0usize;
    for i in 1..target_tokens.len() {
        if target_tokens[i] == target_tokens[i - 1] {
            repeats += 1;
        }
    }
    if seq_len < target_tokens.len() + repeats {
        return None;
    }

    // 확장 상태열 S = [blank, t_0, blank, t_1, ..., t_{U-1}, blank], 길이 S_len = 2 * U + 1
    let u_len = target_tokens.len();
    let s_len = 2 * u_len + 1;
    let mut ext_tokens = Vec::with_capacity(s_len);
    ext_tokens.push(BLANK_ID);
    for &tok in target_tokens {
        ext_tokens.push(tok);
        ext_tokens.push(BLANK_ID);
    }

    const NEG_INF: i64 = i64::MIN / 4;
    let mut dp = vec![NEG_INF; seq_len * s_len];
    let mut backptr = vec![0usize; seq_len * s_len];

    // t = 0 초기화: s = 0 (첫 Blank) 또는 s = 1 (첫 토큰)만 진입 가능
    dp[0] = logits_q12[ext_tokens[0]] as i64;
    if s_len > 1 {
        dp[1] = logits_q12[ext_tokens[1]] as i64;
    }

    for t in 1..seq_len {
        let row_logits = &logits_q12[t * vocab_size..(t + 1) * vocab_size];
        let prev_base = (t - 1) * s_len;
        let curr_base = t * s_len;

        for s in 0..s_len {
            let mut best_prev = s;
            let mut best_score = dp[prev_base + s];

            if s >= 1 && dp[prev_base + s - 1] > best_score {
                best_score = dp[prev_base + s - 1];
                best_prev = s - 1;
            }
            // s가 비-Blank이고 직전 비-Blank(s-2)와 다른 토큰일 때만 Blank 건너뛰기(s-2 -> s) 허용
            if s >= 2 && ext_tokens[s] != BLANK_ID && ext_tokens[s] != ext_tokens[s - 2] {
                if dp[prev_base + s - 2] > best_score {
                    best_score = dp[prev_base + s - 2];
                    best_prev = s - 2;
                }
            }

            if best_score > NEG_INF / 2 {
                dp[curr_base + s] = best_score + (row_logits[ext_tokens[s]] as i64);
                backptr[curr_base + s] = best_prev;
            }
        }
    }

    // 마지막 타임스텝은 s_len - 1 (마지막 Blank) 또는 s_len - 2 (마지막 토큰)에서 종료
    let last_base = (seq_len - 1) * s_len;
    let end_s = if s_len >= 2 && dp[last_base + s_len - 2] > dp[last_base + s_len - 1] {
        s_len - 2
    } else {
        s_len - 1
    };
    if dp[last_base + end_s] <= NEG_INF / 2 {
        return None;
    }

    let mut aligned = vec![BLANK_ID; seq_len];
    let mut cur_s = end_s;
    for t in (0..seq_len).rev() {
        aligned[t] = ext_tokens[cur_s];
        cur_s = backptr[t * s_len + cur_s];
    }
    Some(aligned)
}

/// 시퀀스 전체에 대한 Tropical Viterbi 정렬 + 프레임별 정수 대마진 신호 생성
/// - Blank 과다 지배를 막기 위해 Blank 정답 프레임은 가중치 `1`, 비-Blank 자모 프레임은 가중치 `3`을 부여합니다.
pub fn sequence_tropical_margin_signal(
    logits_q12: &[i32],
    seq_len: usize,
    vocab_size: usize,
    target_tokens: &[usize],
    margin_q12: i32,
    signal_out: &mut [i32],
) -> Option<(i64, usize)> {
    let aligned = tropical_viterbi_ctc_align(logits_q12, seq_len, vocab_size, target_tokens)?;
    signal_out[..seq_len * vocab_size].fill(0);

    let mut total_loss: i64 = 0;
    let mut active_error_frames = 0usize;

    for t in 0..seq_len {
        let tgt = aligned[t];
        let strength = if tgt == BLANK_ID { 1 } else { 3 };
        let eff_margin = if tgt == BLANK_ID {
            margin_q12 / 2
        } else {
            margin_q12
        };
        let l_slice = &logits_q12[t * vocab_size..(t + 1) * vocab_size];
        let s_slice = &mut signal_out[t * vocab_size..(t + 1) * vocab_size];
        let (loss_t, _) =
            integer_multiclass_margin_signal(l_slice, tgt, eff_margin, strength, s_slice);
        if loss_t > 0 {
            total_loss += loss_t;
            active_error_frames += 1;
        }
    }

    Some((total_loss, active_error_frames))
}

/// 단일 프레임의 희소 대마진 오차 이벤트 (`0` 바이트 힙 할당 없이 2개 클래스만 기록)
#[derive(Debug, Clone, Copy)]
pub struct FrameMarginEvent {
    pub frame: u16,
    pub pos_id: u16,
    pub pos_impulse: i16,
    pub neg_id: u16,
    pub neg_impulse: i16,
}

/// CTC 반복 축약 불변성(Repeat-Collapse Invariance)을 보존하는 경계 인지형 Tropical Viterbi 대마진 이벤트 추출기
/// - 비-Blank 목표 프레임: 정답 자모를 강하게 상승시키고 오답 자모(치환 오류)를 강하게 억제합니다.
/// - 필수 분리자 Blank 프레임(`t_k == t_{k+1}` 사이): 동일 자모 병합을 막기 위해 Blank 마진을 엄격히 유지합니다.
/// - 일반 여백 Blank 프레임: 인접 프레임의 유효 정답 자모가 번진 경우(`[a, a] -> a`)에는 CTC 불변성을 존중해 억제하지 않고,
///   무관한 환각 자모가 침범(삽입 오류)할 때만 외과적으로 억제합니다.
pub fn sequence_tropical_margin_events_ctc_aware(
    logits_q12: &[i32],
    seq_len: usize,
    vocab_size: usize,
    target_tokens: &[usize],
    margin_q12: i32,
    events_out: &mut Vec<FrameMarginEvent>,
) -> Option<i64> {
    events_out.clear();
    if seq_len == 0 || vocab_size < 2 || logits_q12.len() < seq_len.saturating_mul(vocab_size) {
        return None;
    }
    if target_tokens.is_empty() {
        return Some(0);
    }
    if target_tokens.iter().any(|&tid| tid >= vocab_size || tid == BLANK_ID) {
        return None;
    }

    let mut repeats = 0usize;
    for i in 1..target_tokens.len() {
        if target_tokens[i] == target_tokens[i - 1] {
            repeats += 1;
        }
    }
    if seq_len < target_tokens.len() + repeats {
        return None;
    }

    let u_len = target_tokens.len();
    let s_len = 2 * u_len + 1;
    let mut ext_tokens = Vec::with_capacity(s_len);
    ext_tokens.push(BLANK_ID);
    for &tok in target_tokens {
        ext_tokens.push(tok);
        ext_tokens.push(BLANK_ID);
    }

    const NEG_INF: i64 = i64::MIN / 4;
    let mut dp = vec![NEG_INF; seq_len * s_len];
    let mut backptr = vec![0usize; seq_len * s_len];

    dp[0] = logits_q12[ext_tokens[0]] as i64;
    if s_len > 1 {
        dp[1] = logits_q12[ext_tokens[1]] as i64;
    }

    for t in 1..seq_len {
        let row_logits = &logits_q12[t * vocab_size..(t + 1) * vocab_size];
        let prev_base = (t - 1) * s_len;
        let curr_base = t * s_len;

        for s in 0..s_len {
            let mut best_prev = s;
            let mut best_score = dp[prev_base + s];

            if s >= 1 && dp[prev_base + s - 1] > best_score {
                best_score = dp[prev_base + s - 1];
                best_prev = s - 1;
            }
            if s >= 2 && ext_tokens[s] != BLANK_ID && ext_tokens[s] != ext_tokens[s - 2] {
                if dp[prev_base + s - 2] > best_score {
                    best_score = dp[prev_base + s - 2];
                    best_prev = s - 2;
                }
            }

            if best_score > NEG_INF / 2 {
                dp[curr_base + s] = best_score + (row_logits[ext_tokens[s]] as i64);
                backptr[curr_base + s] = best_prev;
            }
        }
    }

    let last_base = (seq_len - 1) * s_len;
    let end_s = if s_len >= 2 && dp[last_base + s_len - 2] > dp[last_base + s_len - 1] {
        s_len - 2
    } else {
        s_len - 1
    };
    if dp[last_base + end_s] <= NEG_INF / 2 {
        return None;
    }

    let mut aligned_state = vec![0usize; seq_len];
    let mut cur_s = end_s;
    for t in (0..seq_len).rev() {
        aligned_state[t] = cur_s;
        cur_s = backptr[t * s_len + cur_s];
    }

    let mut total_loss: i64 = 0;

    for t in 0..seq_len {
        let st = aligned_state[t];
        let tgt = ext_tokens[st];
        let row = &logits_q12[t * vocab_size..(t + 1) * vocab_size];
        let tgt_val = row[tgt];

        let mut best_nonblank_id = if tgt == 1 { 2 } else { 1 };
        let mut best_nonblank_val = i32::MIN;
        for i in 1..vocab_size {
            if i != tgt && row[i] > best_nonblank_val {
                best_nonblank_val = row[i];
                best_nonblank_id = i;
            }
        }
        let blank_val = row[BLANK_ID];

        if tgt != BLANK_ID {
            // 1-A. 자모 대 자모(Jamo-vs-Jamo) 치환 오류 대마진 강화 (BLANK_ID 게이지 불변)
            let gap_jamo = (tgt_val as i64) - (best_nonblank_val as i64);
            let m64 = margin_q12 as i64;
            if gap_jamo < m64 {
                let deficit = m64 - gap_jamo;
                total_loss += deficit;
                let scale: i16 = if gap_jamo < 0 {
                    3
                } else if deficit >= (m64 >> 1) {
                    2
                } else {
                    1
                };
                events_out.push(FrameMarginEvent {
                    frame: t as u16,
                    pos_id: tgt as u16,
                    pos_impulse: 3 * scale,
                    neg_id: best_nonblank_id as u16,
                    neg_impulse: -(3 * scale),
                });
            }

            // 1-B. 실제 Blank 삭제 위험 구간(blank_val >= tgt_val - margin/4)에서 목표 자모만 상승 (BLANK_ID 고정)
            let gap_blank = (tgt_val as i64) - (blank_val as i64);
            let del_m = (margin_q12 / 4) as i64;
            if gap_blank < del_m {
                let deficit = del_m - gap_blank;
                total_loss += deficit;
                let scale: i16 = if gap_blank < 0 { 2 } else { 1 };
                events_out.push(FrameMarginEvent {
                    frame: t as u16,
                    pos_id: tgt as u16,
                    pos_impulse: 3 * scale,
                    neg_id: BLANK_ID as u16,
                    neg_impulse: 0,
                });
            }
        } else {
            // Blank 프레임: 동일 연속 자모 분리용 필수 Blank인지 판별 (BLANK_ID 게이지 고정, 침범 오답 자모만 하향)
            let is_mandatory_sep = (st % 2 == 0)
                && st >= 2
                && st + 1 < s_len
                && ext_tokens[st - 1] == ext_tokens[st + 1];

            if is_mandatory_sep {
                let eff_m = (margin_q12 / 2) as i64;
                let gap = (blank_val as i64) - (best_nonblank_val as i64);
                if gap < eff_m {
                    let deficit = eff_m - gap;
                    total_loss += deficit;
                    let scale: i16 = if gap < 0 { 2 } else { 1 };
                    events_out.push(FrameMarginEvent {
                        frame: t as u16,
                        pos_id: BLANK_ID as u16,
                        pos_impulse: 0,
                        neg_id: best_nonblank_id as u16,
                        neg_impulse: -(3 * scale),
                    });
                }
            } else {
                let left_tok = if t > 0 {
                    ext_tokens[aligned_state[t - 1]]
                } else {
                    BLANK_ID
                };
                let right_tok = if t + 1 < seq_len {
                    ext_tokens[aligned_state[t + 1]]
                } else {
                    BLANK_ID
                };
                if best_nonblank_id == left_tok || best_nonblank_id == right_tok {
                    continue;
                }
                let gap = (blank_val as i64) - (best_nonblank_val as i64);
                let ins_m = (margin_q12 / 6) as i64;
                if gap < ins_m {
                    let deficit = ins_m - gap;
                    total_loss += deficit;
                    let scale: i16 = if gap < 0 { 2 } else { 1 };
                    events_out.push(FrameMarginEvent {
                        frame: t as u16,
                        pos_id: BLANK_ID as u16,
                        pos_impulse: 0,
                        neg_id: best_nonblank_id as u16,
                        neg_impulse: -(3 * scale),
                    });
                }
            }
        }
    }

    Some(total_loss)
}

/// 2D 검출기용 4채널 이진 마스크 순수 정수 비대칭 대마진 신호 (`Softmax`/`Sigmoid` 0회)
/// - `logits`: `[num_cells * channels]`, 양수(`> 0`)이면 전경 활성, 음수(`<= 0`)이면 배경으로 판정
/// - `targets_u8`: `[num_cells * channels]`, `0` = 배경, `>= 1` = 전경
#[inline]
pub fn binary_2d_mask_margin_signal(
    logits: &[i32],
    targets_u8: &[u8],
    margin: i32,
    pos_weight: i32,
    signal_out: &mut [i32],
) -> (i64, u64, u64, u64) {
    let n = logits.len().min(targets_u8.len()).min(signal_out.len());
    signal_out[..n].fill(0);

    let mut total_loss: i64 = 0;
    let mut tp: u64 = 0;
    let mut fp: u64 = 0;
    let mut fn_cnt: u64 = 0;

    for i in 0..n {
        let val = logits[i];
        let is_pos = targets_u8[i] != 0;
        let pred_pos = val > 0;

        if is_pos && pred_pos {
            tp += 1;
        } else if !is_pos && pred_pos {
            fp += 1;
        } else if is_pos && !pred_pos {
            fn_cnt += 1;
        }

        if is_pos {
            if val < margin {
                total_loss += (margin - val) as i64 * (pos_weight as i64);
                signal_out[i] = pos_weight;
            }
        } else if val > -margin {
            total_loss += (val + margin) as i64;
            signal_out[i] = -1;
        }
    }

    (total_loss, tp, fp, fn_cnt)
}
