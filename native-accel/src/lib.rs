//! Synapse Optic 분리형 GPU 자동 인식 가속기 C ABI (`synapse_snn_accel.dll` / `.so`)
//! - NVIDIA GPU -> CUDA 자동 인식, AMD Radeon -> ROCm/HIP 자동 인식, 미설치/RPi -> CPU SIMD 자동 폴백
//! - 단일 FFI 호출 메가배치(`snn_accel_recognize_lines_batch`) 및 페이지 일괄 배치(`snn_accel_recognize_page`) 제공

pub mod config;
pub mod dynlib;
pub mod gpu_probe;
pub mod simd_batch;

use std::ffi::{CStr, CString};
use std::os::raw::c_char;
use std::slice;
use std::time::Instant;

use synapse_snn_ocr::config::{MAX_IMAGE_DIM, MAX_IMAGE_PIXELS, OTHER_CHARS, OTHER_OFFSET};
use synapse_snn_ocr::sdsa_recognizer::SnnOcrModel;
use synapse_snn_ocr::{
    analyze_page_layout_with_snd2, extract_block_line_crops, extract_cell_line_crops,
    is_plausible_free_block_line,
};

use crate::gpu_probe::probe_accelerator;
use crate::simd_batch::{recognize_lines_mega_batch, LineCropInput};

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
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
    let sanitized = s.replace('\0', "");
    match CString::new(sanitized) {
        Ok(cs) => cs.into_raw(),
        Err(_) => CString::new("{\"ok\":false,\"error\":\"CString 직렬화 실패\"}")
            .unwrap()
            .into_raw(),
    }
}

fn err_json(msg: &str) -> *mut c_char {
    to_c_ptr(format!("{{\"ok\":false,\"error\":{}}}", json_escape(msg)))
}

fn read_opt_cstr(ptr: *const c_char, default_val: &str) -> String {
    if ptr.is_null() {
        return default_val.to_string();
    }
    unsafe { CStr::from_ptr(ptr) }
        .to_str()
        .map(|s| s.to_string())
        .unwrap_or_else(|_| default_val.to_string())
}



/// GPU/SIMD 하드웨어 자동 탐지 C ABI (`auto` / `cuda` / `rocm` / `cpu`)
///
/// # Safety
/// `preferred_backend`는 null 또는 유효한 UTF-8 C 문자열이어야 합니다.
#[no_mangle]
pub unsafe extern "C" fn snn_accel_probe(preferred_backend: *const c_char) -> *mut c_char {
    let pref = read_opt_cstr(preferred_backend, "auto");
    let info = probe_accelerator(&pref);
    let fallback_json = match &info.fallback_reason {
        Some(r) => json_escape(r),
        None => "null".to_string(),
    };
    let json = format!(
        "{{\"ok\":true,\"selectedBackend\":{},\"deviceName\":{},\"vendor\":{},\"simdIsa\":{},\"cudaAvailable\":{},\"cudaDeviceName\":{},\"cudaRtcReady\":{},\"rocmAvailable\":{},\"rocmDeviceName\":{},\"rocmRtcReady\":{},\"vramTotalMb\":{},\"runtimeLibPath\":{},\"fallbackReason\":{}}}",
        json_escape(info.selected_backend.as_str()),
        json_escape(&info.device_name),
        json_escape(&info.vendor),
        json_escape(&info.simd_isa),
        info.cuda_available,
        json_escape(&info.cuda_device_name),
        info.cuda_rtc_ready,
        info.rocm_available,
        json_escape(&info.rocm_device_name),
        info.rocm_rtc_ready,
        info.vram_total_mb,
        json_escape(&info.runtime_lib_path),
        fallback_json
    );
    to_c_ptr(json)
}

/// N개 텍스트 라인 크롭을 단일 FFI 호출로 일괄 메가배치 추론하는 C ABI
///
/// # Safety
/// `packed_pixels`, `widths`, `heights`, `offsets`는 `batch_count` 길이에 맞는 유효한 읽기 버퍼여야 합니다.
#[no_mangle]
pub unsafe extern "C" fn snn_accel_recognize_lines_batch(
    weights_path: *const c_char,
    preferred_backend: *const c_char,
    early_exit: u32,
    batch_count: u32,
    packed_pixels: *const u8,
    total_packed_bytes: u32,
    widths: *const u32,
    heights: *const u32,
    offsets: *const u32,
) -> *mut c_char {
    let t0 = Instant::now();
    if weights_path.is_null() {
        return err_json("가중치 파일 경로 포인터가 null입니다.");
    }
    let path_str = match unsafe { CStr::from_ptr(weights_path) }.to_str() {
        Ok(s) => s,
        Err(_) => return err_json("가중치 경로가 유효한 UTF-8이 아닙니다."),
    };
    let n = batch_count as usize;
    if n == 0 {
        return to_c_ptr(
            "{\"ok\":true,\"backend\":\"cpu_simd\",\"gpuDispatched\":false,\"count\":0,\"results\":[],\"durationMs\":0.0}".to_string(),
        );
    }
    if packed_pixels.is_null() || widths.is_null() || heights.is_null() || offsets.is_null() {
        return err_json("메가배치 버퍼 포인터 중 null이 포함되어 있습니다.");
    }

    let model = match SnnOcrModel::load_cached(path_str) {
        Ok(m) => m,
        Err(e) => return err_json(&e),
    };
    let pref = read_opt_cstr(preferred_backend, "auto");
    let info = probe_accelerator(&pref);

    let packed = unsafe { slice::from_raw_parts(packed_pixels, total_packed_bytes as usize) };
    let ws = unsafe { slice::from_raw_parts(widths, n) };
    let hs = unsafe { slice::from_raw_parts(heights, n) };
    let offs = unsafe { slice::from_raw_parts(offsets, n) };

    let mut items = Vec::with_capacity(n);
    for i in 0..n {
        let w = ws[i] as usize;
        let h = hs[i] as usize;
        let off = offs[i] as usize;
        let len = w.saturating_mul(h);
        if off.saturating_add(len) > packed.len() {
            return err_json(&format!("배치 인덱스 {i}의 픽셀 오프셋이 버퍼 범위를 초과했습니다."));
        }
        items.push(LineCropInput {
            pixels: &packed[off..off + len],
            width: w,
            height: h,
        });
    }

    let (results, gpu_dispatched) =
        recognize_lines_mega_batch(&model, &items, early_exit != 0, info.selected_backend);
    let ms = t0.elapsed().as_secs_f64() * 1000.0;

    let mut json = format!(
        "{{\"ok\":true,\"backend\":{},\"deviceName\":{},\"gpuDispatched\":{},\"count\":{},\"results\":[",
        json_escape(info.selected_backend.as_str()),
        json_escape(&info.device_name),
        gpu_dispatched,
        results.len()
    );
    for (i, r) in results.iter().enumerate() {
        if i > 0 {
            json.push(',');
        }
        json.push_str(&format!(
            "{{\"text\":{},\"confidenceMargin\":{:.4},\"minMargin\":{:.4},\"firingRate\":{:.4},\"seqLen\":{}}}",
            json_escape(&r.decode.text),
            r.decode.confidence_margin,
            r.decode.min_margin,
            r.firing_rate,
            r.seq_len
        ));
    }
    json.push_str(&format!("],\"durationMs\":{:.3}}}", ms));
    to_c_ptr(json)
}

/// 페이지 전체의 표 셀 + 본문 라인을 단일 메가배치로 묶어 일괄 추론하는 C ABI
///
/// # Safety
/// `weights_path`와 `pixels`가 유효한 포인터여야 합니다.
#[no_mangle]
pub unsafe extern "C" fn snn_accel_recognize_page(
    weights_path: *const c_char,
    preferred_backend: *const c_char,
    early_exit: u32,
    pixels: *const u8,
    width: u32,
    height: u32,
) -> *mut c_char {
    let t0 = Instant::now();
    if weights_path.is_null() || pixels.is_null() {
        return err_json("가중치 경로 또는 이미지 포인터가 null입니다.");
    }
    let path_str = match unsafe { CStr::from_ptr(weights_path) }.to_str() {
        Ok(s) => s,
        Err(_) => return err_json("가중치 경로가 유효한 UTF-8이 아닙니다."),
    };
    let w = width as usize;
    let h = height as usize;
    if w == 0 || h == 0 || w > MAX_IMAGE_DIM || h > MAX_IMAGE_DIM || w.saturating_mul(h) > MAX_IMAGE_PIXELS {
        return err_json(&format!("유효하지 않은 이미지 크기입니다: {w}x{h}"));
    }
    let buf = unsafe { slice::from_raw_parts(pixels, w * h) };
    let model = match SnnOcrModel::load_cached(path_str) {
        Ok(m) => m,
        Err(e) => return err_json(&e),
    };
    let pref = read_opt_cstr(preferred_backend, "auto");
    let info = probe_accelerator(&pref);

    let (retina, tables, layout) = analyze_page_layout_with_snd2(buf, w, h, model.time_steps);

    // 페이지 내 모든 표 셀(점선 소거 + 다줄 분리) + 비-표 본문 블록(다줄 뭉침 자동 분리)을 단일 메가배치로 수집
    let mut owned_crops: Vec<(Vec<u8>, usize, usize)> = Vec::new();
    let mut cell_crop_ranges: Vec<(usize, usize)> = Vec::new();
    for tbl in &tables {
        for cell in &tbl.cells {
            let start_idx = owned_crops.len();
            let sub_crops = extract_cell_line_crops(buf, w, h, cell.bbox, model.time_steps);
            owned_crops.extend(sub_crops);
            let end_idx = owned_crops.len();
            cell_crop_ranges.push((start_idx, end_idx));
        }
    }

    let mut non_tbl_heights: Vec<usize> = layout
        .blocks
        .iter()
        .filter(|b| b.table_index.is_none() && b.bbox.height >= 6)
        .map(|b| b.bbox.height)
        .collect();
    non_tbl_heights.sort_unstable();
    let median_blk_h = if non_tbl_heights.is_empty() {
        22.0f32
    } else {
        non_tbl_heights[non_tbl_heights.len() / 2] as f32
    };

    let mut block_crop_ranges: Vec<(usize, usize)> = Vec::new();
    for blk in &layout.blocks {
        if blk.table_index.is_none() {
            let s_idx = owned_crops.len();
            let sub_crops =
                extract_block_line_crops(buf, w, h, blk.bbox, median_blk_h, model.time_steps);
            owned_crops.extend(sub_crops);
            let e_idx = owned_crops.len();
            block_crop_ranges.push((s_idx, e_idx));
        } else {
            block_crop_ranges.push((0, 0));
        }
    }

    let batch_inputs: Vec<LineCropInput<'_>> = owned_crops
        .iter()
        .map(|(pix, cw, ch)| LineCropInput {
            pixels: pix.as_slice(),
            width: *cw,
            height: *ch,
        })
        .collect();

    let (batch_outputs, gpu_dispatched) =
        recognize_lines_mega_batch(&model, &batch_inputs, early_exit != 0, info.selected_backend);

    let mut s = String::with_capacity(8192);
    s.push_str("{\"ok\":true");
    s.push_str(&format!(
        ",\"backend\":{},\"deviceName\":{},\"gpuDispatched\":{},\"batchedLineCount\":{}",
        json_escape(info.selected_backend.as_str()),
        json_escape(&info.device_name),
        gpu_dispatched,
        batch_outputs.len()
    ));
    s.push_str(&format!(
        ",\"retina\":{{\"totalTiles\":{},\"activeTiles\":{},\"skippedTiles\":{},\"tileSparsity\":{:.4},\"pixelSparsity\":{:.4}}}",
        retina.total_tiles, retina.active_tiles, retina.skipped_tiles, retina.tile_sparsity, retina.pixel_sparsity
    ));

    let mut cell_cursor = 0usize;
    s.push_str(",\"tables\":[");
    for (ti, tbl) in tables.iter().enumerate() {
        if ti > 0 {
            s.push(',');
        }
        s.push_str(&format!(
            "{{\"rows\":{},\"cols\":{},\"bbox\":{{\"x\":{},\"y\":{},\"width\":{},\"height\":{}}},\"cells\":[",
            tbl.rows, tbl.cols, tbl.bbox.x, tbl.bbox.y, tbl.bbox.width, tbl.bbox.height
        ));
        for (ci, cell) in tbl.cells.iter().enumerate() {
            if ci > 0 {
                s.push(',');
            }
            let (s_idx, e_idx) = cell_crop_ranges[cell_cursor];
            cell_cursor += 1;
            let (text, conf, fr) = if s_idx >= e_idx {
                (String::new(), 1.0, 0.0)
            } else if e_idx - s_idx == 1 {
                let r = &batch_outputs[s_idx];
                (
                    r.decode.text.trim().to_string(),
                    r.decode.confidence_margin,
                    r.firing_rate,
                )
            } else {
                let mut parts = Vec::new();
                let mut c_sum = 0.0f32;
                let mut f_sum = 0.0f32;
                for r in &batch_outputs[s_idx..e_idx] {
                    let t_trim = r.decode.text.trim();
                    if !t_trim.is_empty() {
                        parts.push(t_trim.to_string());
                    }
                    c_sum += r.decode.confidence_margin;
                    f_sum += r.firing_rate;
                }
                let cnt = (e_idx - s_idx).max(1) as f32;
                (parts.join(" "), c_sum / cnt, f_sum / cnt)
            };
            s.push_str(&format!(
                "{{\"row\":{},\"col\":{},\"rowspan\":{},\"colspan\":{},\"isHeader\":{},\"text\":{},\"confidenceMargin\":{:.4},\"firingRate\":{:.4},\"bbox\":{{\"x\":{},\"y\":{},\"width\":{},\"height\":{}}}}}",
                cell.row, cell.col, cell.rowspan, cell.colspan, cell.is_header,
                json_escape(&text), conf, fr,
                cell.bbox.x, cell.bbox.y, cell.bbox.width, cell.bbox.height
            ));
        }
        s.push_str("]}");
    }
    s.push(']');

    s.push_str(",\"blocks\":[");
    for (bi, blk) in layout.blocks.iter().enumerate() {
        if bi > 0 {
            s.push(',');
        }
        let (s_idx, e_idx) = block_crop_ranges[bi];
        let (text, conf, fr) = if blk.table_index.is_some() || s_idx >= e_idx {
            (String::new(), 1.0, 0.0)
        } else if e_idx - s_idx == 1 {
            let r = &batch_outputs[s_idx];
            let (_, cw, ch) = owned_crops[s_idx];
            if is_plausible_free_block_line(&r.decode.text, r.decode.confidence_margin, cw, ch) {
                (r.decode.text.clone(), r.decode.confidence_margin, r.firing_rate)
            } else {
                (String::new(), r.decode.confidence_margin, r.firing_rate)
            }
        } else {
            let mut parts = Vec::with_capacity(e_idx - s_idx);
            let mut c_sum = 0.0f32;
            let mut f_sum = 0.0f32;
            for k in s_idx..e_idx {
                let r = &batch_outputs[k];
                let (_, cw, ch) = owned_crops[k];
                let t_trim = r.decode.text.trim();
                if is_plausible_free_block_line(t_trim, r.decode.confidence_margin, cw, ch) {
                    parts.push(t_trim.to_string());
                }
                c_sum += r.decode.confidence_margin;
                f_sum += r.firing_rate;
            }
            let cnt = (e_idx - s_idx).max(1) as f32;
            (parts.join("\n"), c_sum / cnt, f_sum / cnt)
        };
        let tbl_idx_str = match blk.table_index {
            Some(idx) => idx.to_string(),
            None => "null".to_string(),
        };
        s.push_str(&format!(
            "{{\"order\":{},\"kind\":{},\"tableIndex\":{},\"text\":{},\"confidenceMargin\":{:.4},\"firingRate\":{:.4},\"bbox\":{{\"x\":{},\"y\":{},\"width\":{},\"height\":{}}}}}",
            blk.order, json_escape(blk.kind.as_str()), tbl_idx_str,
            json_escape(&text), conf, fr,
            blk.bbox.x, blk.bbox.y, blk.bbox.width, blk.bbox.height
        ));
    }
    s.push(']');

    let ms = t0.elapsed().as_secs_f64() * 1000.0;
    s.push_str(&format!(
        ",\"vocabCheckSize\":{},\"durationMs\":{:.3}}}",
        OTHER_OFFSET + OTHER_CHARS.chars().count(),
        ms
    ));
    to_c_ptr(s)
}

/// C ABI가 할당한 JSON 문자열 포인터를 안전하게 해제
///
/// # Safety
/// `ptr`은 본 라이브러리가 반환한 `*mut c_char`이거나 null이어야 합니다.
#[no_mangle]
pub unsafe extern "C" fn snn_accel_free_string(ptr: *mut c_char) {
    if !ptr.is_null() {
        let _ = CString::from_raw(ptr);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::simd_batch::simd_add_inplace_f32;

    #[test]
    fn test_probe_auto_and_cpu_fallback_never_panic() {
        let auto_info = probe_accelerator("auto");
        assert!(!auto_info.device_name.is_empty());
        assert!(!auto_info.simd_isa.is_empty());

        let cpu_info = probe_accelerator("cpu");
        assert_eq!(cpu_info.selected_backend, crate::gpu_probe::AccelBackendKind::CpuSimd);

        let unknown_info = probe_accelerator("nonexistent_backend");
        assert!(!unknown_info.device_name.is_empty());
    }

    #[test]
    fn test_simd_add_inplace_exact_parity() {
        let mut dst: Vec<f32> = (0..37).map(|i| i as f32 * 0.25).collect();
        let src: Vec<f32> = (0..37).map(|i| (37 - i) as f32 * 0.5).collect();
        let expected: Vec<f32> = dst.iter().zip(src.iter()).map(|(a, b)| a + b).collect();
        simd_add_inplace_f32(&mut dst, &src);
        for (a, b) in dst.iter().zip(expected.iter()) {
            assert!((a - b).abs() < 1e-6);
        }
    }

    #[test]
    fn test_mega_batch_matches_single_line_recognition() {
        let weights_path = "../native-ocr/weights/synapse_ko_snn_v1.snnbin";
        if !std::path::Path::new(weights_path).exists() {
            return;
        }
        let model = SnnOcrModel::load_cached(weights_path).expect("모델 로드");
        let w = 96usize;
        let h = 28usize;
        let mut line_a = vec![255u8; w * h];
        for y in 6..20 {
            for x in 10..80 {
                if (x + y) % 3 == 0 {
                    line_a[y * w + x] = 20;
                }
            }
        }
        let single = model.recognize_line_adaptive_mode(&line_a, w, h, true);
        let inputs: Vec<LineCropInput<'_>> = (0..12)
            .map(|_| LineCropInput {
                pixels: &line_a,
                width: w,
                height: h,
            })
            .collect();
        let info = probe_accelerator("auto");
        let (batched, gpu_used) =
            recognize_lines_mega_batch(&model, &inputs, true, info.selected_backend);
        assert_eq!(batched.len(), 12);
        if info.rocm_rtc_ready || info.cuda_rtc_ready {
            assert!(gpu_used, "GPU RTC가 준비된 상태에서 12라인(>=128 steps) 배치는 GPU 커널을 디스패치해야 합니다.");
        }
        for r in &batched {
            assert_eq!(r.decode.text, single.decode.text);
        }
    }

    #[test]
    fn test_gpu_ctc_kernel_exact_parity_if_available() {
        let weights_path = "../native-ocr/weights/synapse_ko_snn_v1.snnbin";
        if !std::path::Path::new(weights_path).exists() {
            return;
        }
        let model = SnnOcrModel::load_cached(weights_path).expect("모델 로드");
        let info = probe_accelerator("auto");
        if info.selected_backend == crate::gpu_probe::AccelBackendKind::CpuSimd {
            return;
        }
        let steps = 160usize;
        let mut pooled = vec![0.0f32; steps * model.d_model];
        for (i, v) in pooled.iter_mut().enumerate() {
            if i % 4 == 0 {
                *v = ((i % 7) as f32) * 0.25;
            }
        }
        let cpu_logits = model.linear_ctc_head(&pooled, steps);
        if let Some(gpu_logits) = crate::simd_batch::try_gpu_batched_ctc_readout(
            info.selected_backend,
            &model,
            &pooled,
            steps,
        ) {
            let (ok, max_diff) = crate::simd_batch::verify_gpu_ctc_parity_helper(
                &gpu_logits,
                &cpu_logits,
                steps,
                model.vocab_size,
            );
            assert!(ok, "GPU-CPU CTC 패리티 불일치: max_diff={max_diff}");
        }
    }
}
