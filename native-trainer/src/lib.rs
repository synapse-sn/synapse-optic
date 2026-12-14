//! Synapse 순수 이산 정수 학습 엔진 C ABI 브리지 (Bun / TypeScript Zero-Copy FFI 직결)
//! - 추론뿐만 아니라 학습 전 과정에서 `FP32 / BF16 / I16` 마스터 가중치 = 0 바이트 보장

pub mod config;
pub mod det2d_trainer;
pub mod discrete_synapse;
pub mod snni8_continual_trainer;
pub mod tropical_margin_loss;

use std::ffi::{CStr, CString};
use std::os::raw::c_char;
use std::slice;

use config::{DET2D_GRID_STRIDE, DET2D_OUT_CHANNELS, TRAINER_MAX_DIM, TRAINER_MAX_TOKENS};
use det2d_trainer::PureIntDet2dTrainer;
use snni8_continual_trainer::PureIntSni8ContinualTrainer;

fn json_escape(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len() + 4);
    out.push('"');
    for ch in raw.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn to_c_ptr(s: String) -> *mut c_char {
    CString::new(s)
        .unwrap_or_else(|_| CString::new("{\"ok\":false,\"error\":\"CString 변환 실패\"}").unwrap())
        .into_raw()
}

fn err_json(msg: &str) -> *mut c_char {
    to_c_ptr(format!("{{\"ok\":false,\"error\":{}}}", json_escape(msg)))
}

// ============================================================================
// 1. SNDet v2 순수 정수 2D 스파이킹 검출기 학습 C ABI
// ============================================================================

#[no_mangle]
pub extern "C" fn snn_trainer_det2d_create(seed: u64) -> *mut PureIntDet2dTrainer {
    Box::into_raw(Box::new(PureIntDet2dTrainer::new(seed)))
}

/// # Safety
/// `handle`은 유효한 `PureIntDet2dTrainer` 포인터이거나 null이어야 합니다.
#[no_mangle]
pub unsafe extern "C" fn snn_trainer_det2d_free(handle: *mut PureIntDet2dTrainer) {
    if !handle.is_null() {
        unsafe {
            let _ = Box::from_raw(handle);
        }
    }
}

/// # Safety
/// 모든 포인터가 유효해야 합니다.
#[no_mangle]
pub unsafe extern "C" fn snn_trainer_det2d_inspect(handle: *const PureIntDet2dTrainer) -> *mut c_char {
    if handle.is_null() {
        return err_json("det2d 핸들이 null입니다.");
    }
    let tr = unsafe { &*handle };
    to_c_ptr(format!(
        "{{\"ok\":true,\"totalSynapses\":{},\"learningMemoryBytes\":{},\"fp32MasterBytes\":0,\"bf16MasterBytes\":0,\"i16MasterBytes\":0,\"totalSteps\":{}}}",
        tr.total_synapses(),
        tr.total_learning_memory_bytes(),
        tr.total_steps
    ))
}

/// # Safety
/// `pixels`는 `width * height`, `target_masks`는 `(height/4) * (width/4) * 4` 바이트 이상이어야 합니다.
#[no_mangle]
pub unsafe extern "C" fn snn_trainer_det2d_step(
    handle: *mut PureIntDet2dTrainer,
    pixels: *const u8,
    width: u32,
    height: u32,
    target_masks: *const u8,
    step_shift: u32,
) -> *mut c_char {
    if handle.is_null() || pixels.is_null() || target_masks.is_null() {
        return err_json("det2d_step 입력 포인터가 null입니다.");
    }
    let w = width as usize;
    let h = height as usize;
    if w < 8 || h < 8 || w > TRAINER_MAX_DIM || h > TRAINER_MAX_DIM {
        return err_json("유효하지 않은 이미지 해상도입니다.");
    }
    let gh = h / DET2D_GRID_STRIDE;
    let gw = w / DET2D_GRID_STRIDE;
    let pix_slice = unsafe { slice::from_raw_parts(pixels, w * h) };
    let mask_slice = unsafe { slice::from_raw_parts(target_masks, gh * gw * DET2D_OUT_CHANNELS) };
    let tr = unsafe { &mut *handle };

    match tr.train_step(pix_slice, w, h, mask_slice, step_shift) {
        Ok(m) => to_c_ptr(format!(
            "{{\"ok\":true,\"loss\":{},\"f1Q12\":{},\"tp\":{},\"fp\":{},\"fn\":{},\"flippedSynapses\":{},\"totalSteps\":{}}}",
            m.loss, m.f1_q12, m.tp, m.fp, m.fn_cnt, m.flipped_synapses, tr.total_steps
        )),
        Err(e) => err_json(&e),
    }
}

/// # Safety
/// `pixels`와 `target_masks`가 유효해야 합니다.
#[no_mangle]
pub unsafe extern "C" fn snn_trainer_det2d_eval(
    handle: *const PureIntDet2dTrainer,
    pixels: *const u8,
    width: u32,
    height: u32,
    target_masks: *const u8,
) -> *mut c_char {
    if handle.is_null() || pixels.is_null() || target_masks.is_null() {
        return err_json("det2d_eval 입력 포인터가 null입니다.");
    }
    let w = width as usize;
    let h = height as usize;
    if w < 8 || h < 8 || w > TRAINER_MAX_DIM || h > TRAINER_MAX_DIM {
        return err_json("유효하지 않은 이미지 해상도입니다.");
    }
    let gh = h / DET2D_GRID_STRIDE;
    let gw = w / DET2D_GRID_STRIDE;
    let pix_slice = unsafe { slice::from_raw_parts(pixels, w * h) };
    let mask_slice = unsafe { slice::from_raw_parts(target_masks, gh * gw * DET2D_OUT_CHANNELS) };
    let tr = unsafe { &*handle };

    match tr.evaluate(pix_slice, w, h, mask_slice) {
        Ok(m) => to_c_ptr(format!(
            "{{\"ok\":true,\"loss\":{},\"f1Q12\":{},\"tp\":{},\"fp\":{},\"fn\":{}}}",
            m.loss, m.f1_q12, m.tp, m.fp, m.fn_cnt
        )),
        Err(e) => err_json(&e),
    }
}

/// # Safety
/// `out_masks` 버퍼는 `(height/4) * (width/4) * 4` 바이트 이상이어야 합니다.
#[no_mangle]
pub unsafe extern "C" fn snn_trainer_det2d_infer(
    handle: *const PureIntDet2dTrainer,
    pixels: *const u8,
    width: u32,
    height: u32,
    out_masks: *mut u8,
    max_len: u32,
) -> i32 {
    if handle.is_null() || pixels.is_null() || out_masks.is_null() {
        return -1;
    }
    let w = width as usize;
    let h = height as usize;
    if w < 8 || h < 8 || w > TRAINER_MAX_DIM || h > TRAINER_MAX_DIM {
        return -2;
    }
    let pix_slice = unsafe { slice::from_raw_parts(pixels, w * h) };
    let tr = unsafe { &*handle };
    let (masks, _gh, _gw) = tr.infer_masks(pix_slice, w, h);
    let n = masks.len().min(max_len as usize);
    let dst = unsafe { slice::from_raw_parts_mut(out_masks, n) };
    dst.copy_from_slice(&masks[..n]);
    n as i32
}

/// # Safety
/// `handle`과 `out_path`가 유효해야 합니다.
#[no_mangle]
pub unsafe extern "C" fn snn_trainer_det2d_save(
    handle: *const PureIntDet2dTrainer,
    out_path: *const c_char,
) -> *mut c_char {
    if handle.is_null() || out_path.is_null() {
        return err_json("det2d_save 포인터가 null입니다.");
    }
    let Ok(path_str) = (unsafe { CStr::from_ptr(out_path) }).to_str() else {
        return err_json("경로 UTF-8 오류");
    };
    let tr = unsafe { &*handle };
    match tr.save_to_file(path_str) {
        Ok(bytes) => to_c_ptr(format!("{{\"ok\":true,\"bytesWritten\":{bytes}}}")),
        Err(e) => err_json(&e),
    }
}

// ============================================================================
// 2. SNI8 (v3 / v4 MoE) 연속 순수 이산 정수 학습 C ABI
// ============================================================================

/// # Safety
/// `sni8_path`는 유효한 UTF-8 C 문자열이어야 합니다.
#[no_mangle]
pub unsafe extern "C" fn snn_trainer_sni8_load(
    sni8_path: *const c_char,
    seed: u64,
) -> *mut PureIntSni8ContinualTrainer {
    if sni8_path.is_null() {
        return std::ptr::null_mut();
    }
    let Ok(path_str) = (unsafe { CStr::from_ptr(sni8_path) }).to_str() else {
        return std::ptr::null_mut();
    };
    match PureIntSni8ContinualTrainer::load_from_sni8(path_str, seed) {
        Ok(tr) => Box::into_raw(Box::new(tr)),
        Err(_) => std::ptr::null_mut(),
    }
}

/// # Safety
/// `handle`은 유효한 포인터이거나 null이어야 합니다.
#[no_mangle]
pub unsafe extern "C" fn snn_trainer_sni8_free(handle: *mut PureIntSni8ContinualTrainer) {
    if !handle.is_null() {
        unsafe {
            let _ = Box::from_raw(handle);
        }
    }
}

/// # Safety
/// `handle`이 유효해야 합니다.
#[no_mangle]
pub unsafe extern "C" fn snn_trainer_sni8_inspect(
    handle: *const PureIntSni8ContinualTrainer,
) -> *mut c_char {
    if handle.is_null() {
        return err_json("sni8 학습기 핸들이 null입니다.");
    }
    let tr = unsafe { &*handle };
    to_c_ptr(format!(
        "{{\"ok\":true,\"modelMemoryBytes\":{},\"counterBytes\":{},\"fp32MasterBytes\":0,\"bf16MasterBytes\":0,\"i16MasterBytes\":0,\"expertCount\":{},\"totalSteps\":{}}}",
        tr.model.memory_footprint_bytes(),
        tr.extra_counter_bytes(),
        tr.model.expert_count(),
        tr.total_steps
    ))
}

/// # Safety
/// `pixels`는 `width * height`, `target_tokens`는 `token_len`개의 `u32` 배열이어야 합니다.
#[no_mangle]
pub unsafe extern "C" fn snn_trainer_sni8_step_line(
    handle: *mut PureIntSni8ContinualTrainer,
    pixels: *const u8,
    width: u32,
    height: u32,
    target_tokens: *const u32,
    token_len: u32,
    forced_expert: i32,
    step_shift: u32,
) -> *mut c_char {
    if handle.is_null() || pixels.is_null() || (token_len > 0 && target_tokens.is_null()) {
        return err_json("sni8_step_line 입력 포인터가 null입니다.");
    }
    let w = width as usize;
    let h = height as usize;
    let t_len = token_len as usize;
    if w < 4 || h < 4 || w > TRAINER_MAX_DIM || h > TRAINER_MAX_DIM || t_len > TRAINER_MAX_TOKENS {
        return err_json("유효하지 않은 입력 이미지 또는 토큰 길이입니다.");
    }
    let pix_slice = unsafe { slice::from_raw_parts(pixels, w * h) };
    let tok_vec: Vec<usize> = if t_len == 0 {
        Vec::new()
    } else {
        let raw_t = unsafe { slice::from_raw_parts(target_tokens, t_len) };
        raw_t.iter().map(|&v| v as usize).collect()
    };
    let tr = unsafe { &mut *handle };

    match tr.train_line_step(pix_slice, w, h, &tok_vec, forced_expert, step_shift) {
        Ok(m) => to_c_ptr(format!(
            "{{\"ok\":true,\"lossQ12\":{},\"activeErrorFrames\":{},\"flippedSynapses\":{},\"expertId\":{},\"seqLen\":{},\"decodedText\":{},\"totalSteps\":{}}}",
            m.loss_q12,
            m.active_error_frames,
            m.flipped_synapses,
            m.expert_id,
            m.seq_len,
            json_escape(&m.decoded_text),
            tr.total_steps
        )),
        Err(e) => err_json(&e),
    }
}

/// # Safety
/// `handle`과 `out_path`가 유효해야 합니다.
#[no_mangle]
pub unsafe extern "C" fn snn_trainer_sni8_save(
    handle: *const PureIntSni8ContinualTrainer,
    out_path: *const c_char,
) -> *mut c_char {
    if handle.is_null() || out_path.is_null() {
        return err_json("sni8_save 포인터가 null입니다.");
    }
    let Ok(path_str) = (unsafe { CStr::from_ptr(out_path) }).to_str() else {
        return err_json("경로 UTF-8 오류");
    };
    let tr = unsafe { &*handle };
    match tr.save_sni8_to_file(path_str) {
        Ok(bytes) => to_c_ptr(format!("{{\"ok\":true,\"bytesWritten\":{bytes}}}")),
        Err(e) => err_json(&e),
    }
}

/// # Safety
/// `blob`은 `blob_len` 바이트의 유효한 패킹 배치 포인터여야 합니다.
#[no_mangle]
pub unsafe extern "C" fn snn_trainer_sni8_ingest_batch(
    handle: *mut PureIntSni8ContinualTrainer,
    is_val: u32,
    blob: *const u8,
    blob_len: usize,
) -> *mut c_char {
    if handle.is_null() || blob.is_null() || blob_len < 4 {
        return err_json("sni8_ingest_batch 입력 포인터가 유효하지 않습니다.");
    }
    let slice = unsafe { slice::from_raw_parts(blob, blob_len) };
    let tr = unsafe { &mut *handle };
    match tr.ingest_packed_batch_parallel(is_val != 0, slice) {
        Ok(added) => to_c_ptr(format!(
            "{{\"ok\":true,\"added\":{},\"trainCached\":{},\"valCached\":{},\"routerFeatsCached\":{}}}",
            added,
            tr.train_samples.len(),
            tr.val_samples.len(),
            tr.router_train_feats.len()
        )),
        Err(e) => err_json(&e),
    }
}

/// # Safety
/// `handle`이 유효해야 합니다.
#[no_mangle]
pub unsafe extern "C" fn snn_trainer_sni8_clear_train_cache(
    handle: *mut PureIntSni8ContinualTrainer,
    keep_router_feats: u32,
) -> *mut c_char {
    if handle.is_null() {
        return err_json("핸들이 null입니다.");
    }
    let tr = unsafe { &mut *handle };
    tr.clear_train_samples(keep_router_feats != 0);
    to_c_ptr("{\"ok\":true}".to_string())
}

/// # Safety
/// `handle`이 유효해야 합니다. `mode == 0`이면 최고 체크포인트 백업, `mode == 1`이면 복원합니다.
#[no_mangle]
pub unsafe extern "C" fn snn_trainer_sni8_checkpoint(
    handle: *mut PureIntSni8ContinualTrainer,
    mode: u32,
) -> *mut c_char {
    if handle.is_null() {
        return err_json("핸들이 null입니다.");
    }
    let tr = unsafe { &mut *handle };
    if mode == 0 {
        tr.save_best_checkpoint_in_ram();
        to_c_ptr("{\"ok\":true,\"action\":\"saved\"}".to_string())
    } else {
        let restored = tr.restore_best_checkpoint_from_ram();
        to_c_ptr(format!("{{\"ok\":true,\"restored\":{restored}}}"))
    }
}

/// # Safety
/// `handle`이 유효해야 합니다.
#[no_mangle]
pub unsafe extern "C" fn snn_trainer_sni8_train_router(
    handle: *mut PureIntSni8ContinualTrainer,
    epochs: u32,
    hw_prior_offset_q20: i64,
) -> *mut c_char {
    if handle.is_null() {
        return err_json("핸들이 null입니다.");
    }
    let tr = unsafe { &mut *handle };
    match tr.train_router_pure_int(epochs as usize, hw_prior_offset_q20) {
        Ok((correct, total)) => to_c_ptr(format!(
            "{{\"ok\":true,\"correct\":{},\"total\":{}}}",
            correct, total
        )),
        Err(e) => err_json(&e),
    }
}

/// # Safety
/// `handle`이 유효해야 합니다.
#[no_mangle]
pub unsafe extern "C" fn snn_trainer_sni8_train_epoch(
    handle: *mut PureIntSni8ContinualTrainer,
    expert_id: u32,
    batch_size: u32,
    lr_shift: u32,
    margin_q12: i32,
    layer_mask: u32,
) -> *mut c_char {
    if handle.is_null() {
        return err_json("핸들이 null입니다.");
    }
    let tr = unsafe { &mut *handle };
    match tr.train_cached_expert_epoch_parallel(
        expert_id as usize,
        batch_size as usize,
        lr_shift,
        margin_q12,
        layer_mask,
    ) {
        Ok(m) => to_c_ptr(format!(
            "{{\"ok\":true,\"samples\":{},\"totalLossQ12\":{},\"activeErrorFrames\":{},\"totalFlips\":{},\"flippedCtc\":{},\"flippedFf2\":{},\"flippedOut\":{},\"flippedPos\":{},\"flippedFf1\":{},\"flippedConv4\":{}}}",
            m.samples,
            m.total_loss_q12,
            m.active_error_frames,
            m.total_flips(),
            m.flipped_ctc,
            m.flipped_ff2,
            m.flipped_out,
            m.flipped_pos,
            m.flipped_ff1,
            m.flipped_conv4
        )),
        Err(e) => err_json(&e),
    }
}

/// # Safety
/// `handle`이 유효해야 합니다.
#[no_mangle]
pub unsafe extern "C" fn snn_trainer_sni8_eval_val(
    handle: *const PureIntSni8ContinualTrainer,
    routed: u32,
) -> *mut c_char {
    if handle.is_null() {
        return err_json("핸들이 null입니다.");
    }
    let tr = unsafe { &*handle };
    match tr.evaluate_cached_val_parallel(routed != 0) {
        Ok(v) => to_c_ptr(format!(
            "{{\"ok\":true,\"valLines\":{},\"totalChars\":{},\"totalEdits\":{},\"routerCorrect\":{},\"domainChars\":[{},{},{},{}],\"domainEdits\":[{},{},{},{}],\"expertHistogram\":[{},{},{},{}]}}",
            v.val_lines,
            v.total_chars,
            v.total_edits,
            v.router_correct,
            v.domain_chars[0], v.domain_chars[1], v.domain_chars[2], v.domain_chars[3],
            v.domain_edits[0], v.domain_edits[1], v.domain_edits[2], v.domain_edits[3],
            v.expert_histogram[0], v.expert_histogram[1], v.expert_histogram[2], v.expert_histogram[3]
        )),
        Err(e) => err_json(&e),
    }
}

/// # Safety
/// `handle`이 유효해야 합니다.
#[no_mangle]
pub unsafe extern "C" fn snn_trainer_sni8_prepare_tail_cache(
    handle: *mut PureIntSni8ContinualTrainer,
    expert_id: u32,
) -> *mut c_char {
    if handle.is_null() {
        return err_json("핸들이 null입니다.");
    }
    let tr = unsafe { &mut *handle };
    match tr.prepare_tail_fast_cache_parallel(expert_id as usize) {
        Ok(cnt) => to_c_ptr(format!("{{\"ok\":true,\"cached\":{cnt}}}")),
        Err(e) => err_json(&e),
    }
}

/// # Safety
/// `handle`이 유효해야 합니다.
#[no_mangle]
pub unsafe extern "C" fn snn_trainer_sni8_train_tail_epoch(
    handle: *mut PureIntSni8ContinualTrainer,
    expert_id: u32,
    batch_size: u32,
    denom_mult: u32,
    margin_q12: i32,
    update_ff2: u32,
) -> *mut c_char {
    if handle.is_null() {
        return err_json("핸들이 null입니다.");
    }
    let tr = unsafe { &mut *handle };
    match tr.train_tail_fast_epoch_parallel(
        expert_id as usize,
        batch_size as usize,
        denom_mult,
        margin_q12,
        update_ff2 != 0,
    ) {
        Ok(m) => to_c_ptr(format!(
            "{{\"ok\":true,\"samples\":{},\"totalLossQ12\":{},\"activeErrorFrames\":{},\"totalFlips\":{},\"flippedCtc\":{},\"flippedFf2\":{}}}",
            m.samples,
            m.total_loss_q12,
            m.active_error_frames,
            m.total_flips(),
            m.flipped_ctc,
            m.flipped_ff2
        )),
        Err(e) => err_json(&e),
    }
}

/// # Safety
/// 본 라이브러리가 반환한 문자열 포인터만 해제해야 합니다.
#[no_mangle]
pub unsafe extern "C" fn snn_trainer_free_string(ptr: *mut c_char) {
    if !ptr.is_null() {
        unsafe {
            let _ = CString::from_raw(ptr);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::discrete_synapse::{PackedNibbleCounters, SplitMix64Rng};
    use crate::tropical_margin_loss::tropical_viterbi_ctc_align;

    #[test]
    fn test_packed_nibble_counters_signed_roundtrip_and_half_byte_density() {
        let mut nibs = PackedNibbleCounters::new_zeroed(17);
        assert_eq!(nibs.memory_bytes(), 9); // 17 * 0.5B = 9B
        for idx in 0..17 {
            let val = ((idx as i8) % 15) - 7; // -7..=+7
            nibs.set(idx, val);
            assert_eq!(nibs.get(idx), val);
        }
    }

    #[test]
    fn test_tropical_viterbi_ctc_aligns_without_float_or_softmax() {
        // seq_len = 5, vocab = 4 (0=blank, 1='ㄱ', 2='ㅏ', 3='ㄴ'), target = [1, 2] ("가")
        let mut logits = vec![0i32; 5 * 4];
        logits[0 * 4 + 1] = 5000;
        logits[1 * 4 + 1] = 4800;
        logits[2 * 4 + 0] = 4500;
        logits[3 * 4 + 2] = 6000;
        logits[4 * 4 + 0] = 5200;

        let aligned = tropical_viterbi_ctc_align(&logits, 5, 4, &[1, 2]).expect("정렬 성공");
        assert_eq!(aligned[0], 1);
        assert_eq!(aligned[3], 2);
        assert_eq!(aligned[4], 0);
    }

    #[test]
    fn test_pure_int_det2d_converges_without_fp32_or_i16_master() {
        let mut trainer = PureIntDet2dTrainer::new(20261204);
        assert_eq!(trainer.conv1.master_float_or_i16_bytes(), 0);

        // 64x64 합성 페이지: 상단 텍스트 줄 1개 + 하단 가로 표 실선 1개
        let w = 64usize;
        let h = 64usize;
        let mut pixels = vec![245u8; w * h];
        // 텍스트 줄 (y = 16..24, x = 8..56, 격자 무늬 획)
        for y in 16..24 {
            for x in 8..56 {
                if (x + y) % 2 == 0 {
                    pixels[y * w + x] = 25;
                }
            }
        }
        // 표 가로 실선 (y = 44..47, x = 4..60, 연속 흑색 실선)
        for y in 44..47 {
            for x in 4..60 {
                pixels[y * w + x] = 15;
            }
        }

        let gh = h / 4;
        let gw = w / 4;
        let mut target = vec![0u8; gh * gw * 4];
        for gy in 4..6 {
            for gx in 2..14 {
                target[(gy * gw + gx) * 4 + 0] = 1; // ch0: 글줄 핵
            }
        }
        for gx in 1..15 {
            target[(11 * gw + gx) * 4 + 1] = 1; // ch1: 표 가로선
        }

        let init_eval = trainer.evaluate(&pixels, w, h, &target).unwrap();
        for _ in 0..45 {
            trainer.train_step(&pixels, w, h, &target, 6).unwrap();
        }
        let final_eval = trainer.evaluate(&pixels, w, h, &target).unwrap();

        assert!(
            final_eval.loss < init_eval.loss,
            "손실이 감소해야 합니다: 초기 {} -> 최종 {}",
            init_eval.loss,
            final_eval.loss
        );
        assert!(
            final_eval.f1_q12 > init_eval.f1_q12 && final_eval.f1_q12 >= 2800,
            "F1(Q12)이 수렴해야 합니다: 초기 {} -> 최종 {}",
            init_eval.f1_q12,
            final_eval.f1_q12
        );
        let _rng_check = SplitMix64Rng::new(1);
    }
}
