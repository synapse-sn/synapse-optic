//! AVX2/NEON SIMD 가속 + 멀티라인 메가배치(Mega-Batch) 추론 엔진
//! - 여러 페이지/블록에서 수거한 N개 라인을 단일 FFI 호출로 폭 버킷화 + 병렬 SIMD/GPU 배치 추론

use synapse_snn_ocr::config::{
    MODEL_INPUT_HEIGHT, RPI_EARLY_EXIT_CONF_MARGIN, RPI_EARLY_EXIT_MIN_MARGIN,
    RPI_EARLY_EXIT_STEPS, WIDE_LINE_SPLIT_THRESHOLD_PX,
};
use synapse_snn_ocr::jamo_automata::{decode_ctc_syllable_rescored, CtcDecodeResult};
use synapse_snn_ocr::sdsa_recognizer::{
    LineRecognitionOutput, RoutedLineFeatures, SnnExpert, SnnOcrModel, SNOC_EXPERT_COUNT,
};

use crate::config::{ACCEL_MAX_CPU_WORKERS, GPU_CTC_MIN_TOTAL_STEPS};
use crate::gpu_probe::{get_gpu_registry, AccelBackendKind};

/// 단일 라인 크롭 입력 슬라이스
pub struct LineCropInput<'a> {
    pub pixels: &'a [u8],
    pub width: usize,
    pub height: usize,
}

/// x86_64 AVX2 / aarch64 NEON 벡터 누산 헬퍼 (`dst[i] += src[i]`)
#[inline]
pub fn simd_add_inplace_f32(dst: &mut [f32], src: &[f32]) {
    let n = dst.len().min(src.len());
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if std::is_x86_feature_detected!("avx2") {
            unsafe {
                simd_add_avx2(dst.as_mut_ptr(), src.as_ptr(), n);
            }
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        unsafe {
            simd_add_neon(dst.as_mut_ptr(), src.as_ptr(), n);
            return;
        }
    }
    for i in 0..n {
        dst[i] += src[i];
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn simd_add_avx2(dst: *mut f32, src: *const f32, n: usize) {
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::{_mm256_add_ps, _mm256_loadu_ps, _mm256_storeu_ps};
    #[cfg(target_arch = "x86")]
    use std::arch::x86::{_mm256_add_ps, _mm256_loadu_ps, _mm256_storeu_ps};

    let mut i = 0usize;
    while i + 8 <= n {
        let a = _mm256_loadu_ps(dst.add(i));
        let b = _mm256_loadu_ps(src.add(i));
        _mm256_storeu_ps(dst.add(i), _mm256_add_ps(a, b));
        i += 8;
    }
    while i < n {
        *dst.add(i) += *src.add(i);
        i += 1;
    }
}

#[cfg(target_arch = "aarch64")]
unsafe fn simd_add_neon(dst: *mut f32, src: *const f32, n: usize) {
    use std::arch::aarch64::{vaddq_f32, vld1q_f32, vst1q_f32};
    let mut i = 0usize;
    while i + 4 <= n {
        let a = vld1q_f32(dst.add(i));
        let b = vld1q_f32(src.add(i));
        vst1q_f32(dst.add(i), vaddq_f32(a, b));
        i += 4;
    }
    while i < n {
        *dst.add(i) += *src.add(i);
        i += 1;
    }
}

/// GPU 커널(CUDA/ROCm HIP)을 사용해 메가배치 CTC Readout을 가속 실행 (조건 미충족 또는 미지원 시 None 반환 -> CPU SIMD 폴백)
pub fn try_gpu_batched_ctc_readout(
    backend: AccelBackendKind,
    model: &SnnOcrModel,
    pooled_features: &[f32],
    total_steps: usize,
) -> Option<Vec<f32>> {
    try_gpu_expert_ctc_readout(backend, model.expert(0), pooled_features, total_steps)
}

fn try_gpu_expert_ctc_readout(
    backend: AccelBackendKind,
    expert: &SnnExpert,
    pooled_features: &[f32],
    total_steps: usize,
) -> Option<Vec<f32>> {
    if backend == AccelBackendKind::CpuSimd || total_steps < GPU_CTC_MIN_TOTAL_STEPS {
        return None;
    }
    let guard = get_gpu_registry().lock().ok()?;
    match backend {
        AccelBackendKind::Cuda => guard.cuda.as_ref()?.run_batched_linear_ctc(
            pooled_features,
            &expert.ctc_head.weight,
            &expert.ctc_head.bias,
            total_steps,
            expert.ctc_head.in_d,
            expert.ctc_head.out_d,
        ),
        AccelBackendKind::RocmHip => guard.hip.as_ref()?.run_batched_linear_ctc(
            pooled_features,
            &expert.ctc_head.weight,
            &expert.ctc_head.bias,
            total_steps,
            expert.ctc_head.in_d,
            expert.ctc_head.out_d,
        ),
        AccelBackendKind::CpuSimd => None,
    }
}

fn empty_line_output() -> LineRecognitionOutput {
    LineRecognitionOutput {
        decode: CtcDecodeResult {
            text: String::new(),
            confidence_margin: 0.0,
            min_margin: 0.0,
            decoded_tokens: 0,
        },
        firing_rate: 0.0,
        seq_len: 0,
    }
}

enum PreparedItem {
    Empty,
    Direct(LineRecognitionOutput),
    Pooled {
        norm_input: Vec<f32>,
        in_h: usize,
        in_w: usize,
        pooled: Vec<f32>,
        seq_len: usize,
        firing_rate: f32,
        used_early_steps: bool,
    },
}

enum MoePreparedItem {
    Direct(LineRecognitionOutput),
    Routed(RoutedLineFeatures),
}

fn recognize_moe_lines(
    model: &SnnOcrModel,
    lines: &[LineCropInput<'_>],
    backend: AccelBackendKind,
    workers: usize,
) -> (Vec<LineRecognitionOutput>, bool) {
    let prepare = |line: &LineCropInput<'_>| -> MoePreparedItem {
        if line.width < 2 || line.height < 4 || line.pixels.len() < line.width.saturating_mul(line.height) {
            return MoePreparedItem::Direct(empty_line_output());
        }
        let scale = MODEL_INPUT_HEIGHT as f32 / line.height as f32;
        let estimated_width = (line.width as f32 * scale).round() as usize;
        if estimated_width > WIDE_LINE_SPLIT_THRESHOLD_PX && line.width >= 32 {
            // Keep adaptive line joining; each fragment runs its own Top-1 route.
            return MoePreparedItem::Direct(model.recognize_line_adaptive(line.pixels, line.width, line.height));
        }
        let (input, h, w) = SnnOcrModel::preprocess_line(line.pixels, line.width, line.height);
        MoePreparedItem::Routed(model.forward_routed_features_with_steps(&input, h, w, model.time_steps))
    };
    let prepared: Vec<MoePreparedItem> = if workers <= 1 || lines.len() < 4 {
        lines.iter().map(prepare).collect()
    } else {
        let chunk_size = (lines.len() - 1) / workers + 1;
        std::thread::scope(|scope| {
            let prepare = &prepare;
            let handles: Vec<_> = lines.chunks(chunk_size)
                .map(|chunk| scope.spawn(move || chunk.iter().map(prepare).collect::<Vec<_>>()))
                .collect();
            let mut result = Vec::with_capacity(lines.len());
            for (i, handle) in handles.into_iter().enumerate() {
                match handle.join() {
                    Ok(items) => result.extend(items),
                    Err(_) => {
                        // Preserve positions and retry as on the serial path.
                        let start = i * chunk_size;
                        let end = (start + chunk_size).min(lines.len());
                        result.extend(lines[start..end].iter().map(prepare));
                    }
                }
            }
            result
        })
    };
    let mut outputs: Vec<Option<LineRecognitionOutput>> = vec![None; lines.len()];
    let mut buckets: [Vec<(usize, RoutedLineFeatures)>; SNOC_EXPERT_COUNT] = std::array::from_fn(|_| Vec::new());
    for (i, item) in prepared.into_iter().enumerate() {
        match item {
            MoePreparedItem::Direct(v) => outputs[i] = Some(v),
            MoePreparedItem::Routed(v) => buckets[v.expert_id].push((i, v)),
        }
    }
    let mut gpu_dispatched = false;
    for (expert_id, bucket) in buckets.into_iter().enumerate() {
        if bucket.is_empty() { continue; }
        let total_steps: usize = bucket.iter().map(|(_, v)| v.seq_len).sum();
        let gpu_logits = if backend != AccelBackendKind::CpuSimd && total_steps >= GPU_CTC_MIN_TOTAL_STEPS {
            let mut pooled = Vec::with_capacity(total_steps * model.d_model);
            for (_, v) in &bucket { pooled.extend_from_slice(&v.pooled); }
            try_gpu_expert_ctc_readout(backend, model.expert(expert_id), &pooled, total_steps)
                .filter(|values| values.len() == total_steps * model.vocab_size)
        } else { None };
        gpu_dispatched |= gpu_logits.is_some();
        let mut cursor = 0;
        for (i, v) in bucket {
            let end = cursor + v.seq_len * model.vocab_size;
            let decode = if let Some(ref logits) = gpu_logits {
                decode_ctc_syllable_rescored(&logits[cursor..end], v.seq_len, model.vocab_size)
            } else {
                let logits = model.linear_expert_ctc_head(expert_id, &v.pooled, v.seq_len);
                decode_ctc_syllable_rescored(&logits, v.seq_len, model.vocab_size)
            };
            cursor = end;
            outputs[i] = Some(LineRecognitionOutput { decode, seq_len: v.seq_len, firing_rate: v.firing_rate });
        }
    }
    (outputs.into_iter().map(|v| v.unwrap_or_else(empty_line_output)).collect(), gpu_dispatched)
}

/// N개 텍스트 라인 크롭을 단일 메가배치로 병렬 추론 (단건 추론과 1:1 텍스트 정합성 유지)
pub fn recognize_lines_mega_batch(
    model: &SnnOcrModel,
    lines: &[LineCropInput<'_>],
    early_exit: bool,
    backend: AccelBackendKind,
) -> (Vec<LineRecognitionOutput>, bool) {
    if lines.is_empty() {
        return (Vec::new(), false);
    }

    let workers = std::thread::available_parallelism()
        .map(|n| n.get().clamp(1, ACCEL_MAX_CPU_WORKERS))
        .unwrap_or(4);

    // Zero-FP32 (SNI8 단일 및 4-Expert MoE) 전용 멀티코어 순수 정수 AVX2/NEON 메가배치 경로 (FP32 버퍼 할당 0)
    if model.is_zero_fp32() {
        let run_one = |item: &LineCropInput<'_>| -> LineRecognitionOutput {
            if item.width < 2
                || item.height < 4
                || item.pixels.len() < item.width.saturating_mul(item.height)
            {
                return empty_line_output();
            }
            model.recognize_line_adaptive_mode(item.pixels, item.width, item.height, early_exit)
        };
        if workers <= 1 || lines.len() < 4 {
            return (lines.iter().map(run_one).collect(), false);
        }
        let actual_workers = workers.min(lines.len());
        let mut indexed: Vec<(usize, LineRecognitionOutput)> = Vec::with_capacity(lines.len());
        std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(actual_workers);
            for w_id in 0..actual_workers {
                handles.push(scope.spawn(move || {
                    let mut local = Vec::new();
                    let mut idx = w_id;
                    while idx < lines.len() {
                        local.push((idx, run_one(&lines[idx])));
                        idx += actual_workers;
                    }
                    local
                }));
            }
            for h in handles {
                if let Ok(part) = h.join() {
                    indexed.extend(part);
                }
            }
        });
        indexed.sort_by_key(|(idx, _)| *idx);
        return (indexed.into_iter().map(|(_, res)| res).collect(), false);
    }

    if model.expert_count() > 1 {
        return recognize_moe_lines(model, lines, backend, workers);
    }

    // GPU 백엔드(CUDA / ROCm HIP)가 선택된 경우: 스파이크 백본 피처를 병렬 추출 후 단일 GPU 커널로 CTC Readout 일괄 수행
    if backend != AccelBackendKind::CpuSimd {
        let init_steps = if early_exit && model.time_steps > RPI_EARLY_EXIT_STEPS {
            RPI_EARLY_EXIT_STEPS
        } else {
            model.time_steps
        };
        let used_early = init_steps < model.time_steps;

        let prepare_one = |item: &LineCropInput<'_>| -> PreparedItem {
            if item.width < 2 || item.height < 4 || item.pixels.len() < item.width * item.height {
                return PreparedItem::Empty;
            }
            let scale = MODEL_INPUT_HEIGHT as f32 / item.height.max(1) as f32;
            let est_w = (item.width as f32 * scale).round() as usize;
            if est_w > WIDE_LINE_SPLIT_THRESHOLD_PX && item.width >= 32 {
                return PreparedItem::Direct(model.recognize_line_adaptive_mode(
                    item.pixels,
                    item.width,
                    item.height,
                    early_exit,
                ));
            }
            let (norm_input, in_h, in_w) =
                SnnOcrModel::preprocess_line(item.pixels, item.width, item.height);
            let (pooled, seq_len, firing_rate) =
                model.forward_pooled_features_with_steps(&norm_input, in_h, in_w, init_steps);
            PreparedItem::Pooled {
                norm_input,
                in_h,
                in_w,
                pooled,
                seq_len,
                firing_rate,
                used_early_steps: used_early,
            }
        };

        let prepared: Vec<PreparedItem> = if workers <= 1 || lines.len() < 4 {
            lines.iter().map(prepare_one).collect()
        } else {
            let actual_workers = workers.min(lines.len());
            let mut indexed: Vec<(usize, PreparedItem)> = Vec::with_capacity(lines.len());
            std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(actual_workers);
                for w_id in 0..actual_workers {
                    handles.push(scope.spawn(move || {
                        let mut local = Vec::new();
                        let mut idx = w_id;
                        while idx < lines.len() {
                            local.push((idx, prepare_one(&lines[idx])));
                            idx += actual_workers;
                        }
                        local
                    }));
                }
                for h in handles {
                    if let Ok(part) = h.join() {
                        indexed.extend(part);
                    }
                }
            });
            indexed.sort_by_key(|(idx, _)| *idx);
            indexed.into_iter().map(|(_, p)| p).collect()
        };

        let mut total_steps = 0usize;
        for p in &prepared {
            if let PreparedItem::Pooled { seq_len, .. } = p {
                total_steps += *seq_len;
            }
        }

        let mut gpu_dispatched = false;
        let d = model.d_model;
        let vocab = model.vocab_size;
        let batched_logits: Option<Vec<f32>> = if total_steps >= GPU_CTC_MIN_TOTAL_STEPS {
            let mut flat_pooled = Vec::with_capacity(total_steps * d);
            for p in &prepared {
                if let PreparedItem::Pooled { pooled, .. } = p {
                    flat_pooled.extend_from_slice(pooled);
                }
            }
            let gpu_out = try_gpu_batched_ctc_readout(backend, model, &flat_pooled, total_steps);
            if gpu_out.is_some() {
                gpu_dispatched = true;
            }
            gpu_out
        } else {
            None
        };

        let mut final_outputs: Vec<Option<LineRecognitionOutput>> = vec![None; prepared.len()];
        let mut retry_t4: Vec<(usize, Vec<f32>, usize, usize)> = Vec::new();
        let mut step_cursor = 0usize;

        for (idx, p) in prepared.into_iter().enumerate() {
            match p {
                PreparedItem::Empty => {
                    final_outputs[idx] = Some(empty_line_output());
                }
                PreparedItem::Direct(out) => {
                    final_outputs[idx] = Some(out);
                }
                PreparedItem::Pooled {
                    norm_input,
                    in_h,
                    in_w,
                    pooled,
                    seq_len,
                    firing_rate,
                    used_early_steps,
                } => {
                    let dec = if let Some(ref all_logits) = batched_logits {
                        let start = step_cursor * vocab;
                        let end = (step_cursor + seq_len) * vocab;
                        decode_ctc_syllable_rescored(&all_logits[start..end], seq_len, vocab)
                    } else {
                        let cpu_logits = model.linear_ctc_head(&pooled, seq_len);
                        decode_ctc_syllable_rescored(&cpu_logits, seq_len, vocab)
                    };
                    step_cursor += seq_len;

                    let accepted = !used_early_steps
                        || dec.decoded_tokens == 0
                        || (dec.confidence_margin >= RPI_EARLY_EXIT_CONF_MARGIN
                            && dec.min_margin >= RPI_EARLY_EXIT_MIN_MARGIN);
                    if accepted {
                        final_outputs[idx] = Some(LineRecognitionOutput {
                            decode: dec,
                            firing_rate,
                            seq_len,
                        });
                    } else {
                        retry_t4.push((idx, norm_input, in_h, in_w));
                    }
                }
            }
        }

        if !retry_t4.is_empty() {
            let run_t4 = |entry: &(usize, Vec<f32>, usize, usize)| -> (usize, LineRecognitionOutput) {
                let (idx, ref norm_input, in_h, in_w) = *entry;
                let (logits, seq_len, firing_rate) = model.forward_logits(norm_input, in_h, in_w);
                let decode = decode_ctc_syllable_rescored(&logits, seq_len, vocab);
                (
                    idx,
                    LineRecognitionOutput {
                        decode,
                        firing_rate,
                        seq_len,
                    },
                )
            };
            if workers <= 1 || retry_t4.len() < 2 {
                for entry in &retry_t4 {
                    let (idx, out) = run_t4(entry);
                    final_outputs[idx] = Some(out);
                }
            } else {
                let rw = workers.min(retry_t4.len());
                let mut retried = Vec::with_capacity(retry_t4.len());
                std::thread::scope(|scope| {
                    let mut handles = Vec::with_capacity(rw);
                    for w_id in 0..rw {
                        let slice_ref = &retry_t4;
                        handles.push(scope.spawn(move || {
                            let mut local = Vec::new();
                            let mut k = w_id;
                            while k < slice_ref.len() {
                                local.push(run_t4(&slice_ref[k]));
                                k += rw;
                            }
                            local
                        }));
                    }
                    for h in handles {
                        if let Ok(part) = h.join() {
                            retried.extend(part);
                        }
                    }
                });
                for (idx, out) in retried {
                    final_outputs[idx] = Some(out);
                }
            }
        }

        let ordered = final_outputs
            .into_iter()
            .map(|opt| opt.unwrap_or_else(empty_line_output))
            .collect();
        return (ordered, gpu_dispatched);
    }

    // CPU SIMD 전용 경로: 멀티코어 라운드로빈 분산 추론
    let run_one = |item: &LineCropInput<'_>| -> LineRecognitionOutput {
        if item.width < 2 || item.height < 4 || item.pixels.len() < item.width * item.height {
            return empty_line_output();
        }
        model.recognize_line_adaptive_mode(item.pixels, item.width, item.height, early_exit)
    };

    if workers <= 1 || lines.len() < 4 {
        let out = lines.iter().map(run_one).collect();
        return (out, false);
    }

    let actual_workers = workers.min(lines.len());
    let mut indexed_results: Vec<(usize, LineRecognitionOutput)> = Vec::with_capacity(lines.len());
    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(actual_workers);
        for w_id in 0..actual_workers {
            handles.push(scope.spawn(move || {
                let mut local = Vec::new();
                let mut idx = w_id;
                while idx < lines.len() {
                    local.push((idx, run_one(&lines[idx])));
                    idx += actual_workers;
                }
                local
            }));
        }
        for h in handles {
            if let Ok(part) = h.join() {
                indexed_results.extend(part);
            }
        }
    });

    indexed_results.sort_by_key(|(idx, _)| *idx);
    let ordered = indexed_results.into_iter().map(|(_, res)| res).collect();
    (ordered, false)
}

/// GPU 커널 출력과 CPU `decode_ctc_syllable_rescored` 패리티 검증용 헬퍼
pub fn verify_gpu_ctc_parity_helper(
    logits_gpu: &[f32],
    logits_cpu: &[f32],
    seq_len: usize,
    vocab_size: usize,
) -> (bool, f32) {
    if logits_gpu.len() != logits_cpu.len() {
        return (false, f32::INFINITY);
    }
    let mut max_diff = 0.0f32;
    for (&g, &c) in logits_gpu.iter().zip(logits_cpu.iter()) {
        let d = (g - c).abs();
        if d > max_diff {
            max_diff = d;
        }
    }
    let dec_g = decode_ctc_syllable_rescored(logits_gpu, seq_len, vocab_size);
    let dec_c = decode_ctc_syllable_rescored(logits_cpu, seq_len, vocab_size);
    (dec_g.text == dec_c.text && max_diff < 1e-3, max_diff)
}
