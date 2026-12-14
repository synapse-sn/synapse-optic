//! 라즈베리파이 3B+ (ARM Cortex-A53 / 1GB RAM) 전용 무의존성 순수 Rust 단독 SNN-OCR 실행기
//! - Bun / Node / sharp / ONNX 의존성 0개 (순수 표준 라이브러리만 사용)
//! - 지원 서브커맨드:
//!   1) `ocr <input.pgm> [--weights path] [--threads N] [--early-exit]`
//!   2) `export-8state <input.snnbin> <output.snni8s>`
//!   3) `bench-rpi [--weights path]`

use std::env;
use std::fs;
use std::process;
use std::time::Instant;

use synapse_snn_ocr::recognize_page_json_internal;
use synapse_snn_ocr::sdsa_recognizer::SnnOcrModel;
use synapse_snn_ocr::snn_integer_alif::{
    run_integer_alif_layer_sequence, Packed8StateMxMatrix,
};

fn default_weights_path() -> String {
    if let Ok(p) = env::var("SYNAPSE_SNN_WEIGHTS") {
        if !p.is_empty() {
            return p;
        }
    }
    let candidates = [
        "weights/synapse_ko_snn_v1.snnbin",
        "native-ocr/weights/synapse_ko_snn_v1.snnbin",
        "weights/snn_ocr_korean.snnbin",
        "native-ocr/weights/snn_ocr_korean.snnbin",
    ];
    for c in candidates {
        if fs::metadata(c).is_ok() {
            return c.to_string();
        }
    }
    candidates[0].to_string()
}

/// 외부 크레이트 없는 PGM(P5 바이너리 / P2 아스키) 그레이스케일 디코더
fn load_pgm_grayscale(path: &str) -> Result<(Vec<u8>, usize, usize), String> {
    let bytes = fs::read(path).map_err(|e| format!("이미지 파일 읽기 실패({path}): {e}"))?;
    if bytes.len() < 11 || bytes[0] != b'P' || (bytes[1] != b'5' && bytes[1] != b'2') {
        return Err(
            "순수 Rust 무의존성 바이너리는 PGM(P5/P2) 그레이스케일 포맷을 입력받습니다.".to_string(),
        );
    }
    let is_binary = bytes[1] == b'5';
    let mut idx = 2usize;

    let next_token = |pos: &mut usize| -> Result<String, String> {
        while *pos < bytes.len() {
            let b = bytes[*pos];
            if b == b'#' {
                while *pos < bytes.len() && bytes[*pos] != b'\n' {
                    *pos += 1;
                }
            } else if b.is_ascii_whitespace() {
                *pos += 1;
            } else {
                break;
            }
        }
        if *pos >= bytes.len() {
            return Err("PGM 헤더가 조기 종료되었습니다.".to_string());
        }
        let start = *pos;
        while *pos < bytes.len() && !bytes[*pos].is_ascii_whitespace() && bytes[*pos] != b'#' {
            *pos += 1;
        }
        String::from_utf8(bytes[start..*pos].to_vec()).map_err(|_| "PGM 헤더 인코딩 오류".to_string())
    };

    let width: usize = next_token(&mut idx)?
        .parse()
        .map_err(|_| "PGM 너비 파싱 실패".to_string())?;
    let height: usize = next_token(&mut idx)?
        .parse()
        .map_err(|_| "PGM 높이 파싱 실패".to_string())?;
    let max_val: usize = next_token(&mut idx)?
        .parse()
        .map_err(|_| "PGM 최대 밝기 파싱 실패".to_string())?;
    if width == 0 || height == 0 || max_val == 0 {
        return Err("유효하지 않은 PGM 치수입니다.".to_string());
    }

    let total = width
        .checked_mul(height)
        .ok_or_else(|| "PGM 픽셀 크기 오버플로".to_string())?;

    if is_binary {
        if idx < bytes.len() && bytes[idx].is_ascii_whitespace() {
            idx += 1;
        }
        if idx + total > bytes.len() {
            return Err("PGM P5 픽셀 데이터가 부족합니다.".to_string());
        }
        Ok((bytes[idx..idx + total].to_vec(), width, height))
    } else {
        let mut pixels = Vec::with_capacity(total);
        for _ in 0..total {
            let v: usize = next_token(&mut idx)?
                .parse()
                .map_err(|_| "PGM P2 픽셀 파싱 실패".to_string())?;
            pixels.push(((v * 255) / max_val).min(255) as u8);
        }
        Ok((pixels, width, height))
    }
}

fn run() -> Result<(), String> {
    let args: Vec<String> = env::args().skip(1).collect();
    let cmd = args.first().map(|s| s.as_str()).unwrap_or("bench-rpi");

    match cmd {
        "export-8state" => {
            if args.len() < 3 {
                return Err(
                    "사용법: optic_snn_rpi export-8state <input.snnbin> <output.snni8s>".to_string(),
                );
            }
            let src_path = &args[1];
            let dst_path = &args[2];
            let model = SnnOcrModel::load_from_file(src_path)?;
            let packed = Packed8StateMxMatrix::from_fp32_row_major(
                &model.ctc_head.weight,
                &model.ctc_head.bias,
                model.ctc_head.out_d,
                model.ctc_head.in_d,
                model.head_lif_theta,
            )?;
            packed.save_to_file(dst_path)?;
            println!(
                "{{\"ok\":true,\"source\":{:?},\"output\":{:?},\"packedBytes\":{},\"compressionRatio\":{:.2}}}",
                src_path,
                dst_path,
                packed.memory_bytes(),
                packed.compression_ratio_vs_fp32()
            );
            Ok(())
        }
        "ocr" => {
            if args.len() < 2 {
                return Err(
                    "사용법: optic_snn_rpi ocr <input.pgm> [--weights path] [--threads N] [--early-exit]"
                        .to_string(),
                );
            }
            let img_path = &args[1];
            let mut weights_path = default_weights_path();
            let mut threads = 0usize;
            let mut early_exit = false;
            let mut i = 2usize;
            while i < args.len() {
                match args[i].as_str() {
                    "--weights" if i + 1 < args.len() => {
                        weights_path = args[i + 1].clone();
                        i += 2;
                    }
                    "--threads" if i + 1 < args.len() => {
                        threads = args[i + 1].parse().unwrap_or(2);
                        i += 2;
                    }
                    "--early-exit" => {
                        early_exit = true;
                        i += 1;
                    }
                    _ => i += 1,
                }
            }
            let (pixels, w, h) = load_pgm_grayscale(img_path)?;
            let model = SnnOcrModel::load_cached(&weights_path)?;
            let json = recognize_page_json_internal(
                &model,
                &pixels,
                w,
                h,
                early_exit,
                threads,
                Instant::now(),
            );
            println!("{json}");
            Ok(())
        }
        "bench-rpi" => {
            let mut weights_path = default_weights_path();
            let mut i = 1usize;
            while i + 1 < args.len() {
                if args[i] == "--weights" {
                    weights_path = args[i + 1].clone();
                    break;
                }
                i += 1;
            }
            let t_load = Instant::now();
            let model = SnnOcrModel::load_from_file(&weights_path)?;
            let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;
            let footprint_mb = model.memory_footprint_bytes() as f64 / (1024.0 * 1024.0);

            // 전체 트랜스포머 선형층 + CTC 헤드를 8-State + OCP MX로 패킹했을 때의 RPi L2 캐시 점유 계측
            let mut packed_total_bytes = 0usize;
            let mut fp32_equiv_bytes = 0usize;
            for blk in &model.blocks {
                for lin in [&blk.q_proj, &blk.k_proj, &blk.v_proj, &blk.out_proj, &blk.ff1, &blk.ff2] {
                    // weight_t는 [in_d * out_d]이므로 동일 크기로 패킹 크기 산출
                    let p = Packed8StateMxMatrix::from_fp32_row_major(
                        &lin.weight_t,
                        &lin.bias,
                        lin.out_d,
                        lin.in_d,
                        lin.lif_theta.unwrap_or(0.5),
                    )?;
                    packed_total_bytes += p.memory_bytes();
                    fp32_equiv_bytes += (lin.in_d * lin.out_d + lin.out_d) * 4;
                }
            }
            let ctc_p = Packed8StateMxMatrix::from_fp32_row_major(
                &model.ctc_head.weight,
                &model.ctc_head.bias,
                model.ctc_head.out_d,
                model.ctc_head.in_d,
                model.head_lif_theta,
            )?;
            packed_total_bytes += ctc_p.memory_bytes();
            fp32_equiv_bytes += (model.ctc_head.in_d * model.ctc_head.out_d + model.ctc_head.out_d) * 4;

            // Zero-FLOPs 정수 ALIF 벤치마크 (10% 스파이크 희소 입력 64스텝)
            let mut sparse_seq = vec![vec![0u8; ctc_p.in_dim]; 64];
            for (step_idx, step) in sparse_seq.iter_mut().enumerate() {
                for k in (step_idx % 10..ctc_p.in_dim).step_by(10) {
                    step[k] = 1;
                }
            }
            let t_alif = Instant::now();
            let (_, alif_metrics) = run_integer_alif_layer_sequence(&ctc_p, &sparse_seq);
            let alif_us = t_alif.elapsed().as_secs_f64() * 1_000_000.0;

            println!(
                "{{\"ok\":true,\"loadMs\":{:.2},\"dedupedModelRamMb\":{:.2},\"packed8StateLinearMb\":{:.3},\"compressionRatioVsSingleFp32\":{:.2},\"compressionRatioVsLegacyDupFp32\":{:.2},\"zeroFlopsAlif64StepsUs\":{:.1},\"floatingPointOps\":{}}}",
                load_ms,
                footprint_mb,
                packed_total_bytes as f64 / (1024.0 * 1024.0),
                fp32_equiv_bytes as f64 / (packed_total_bytes.max(1) as f64),
                (fp32_equiv_bytes * 2) as f64 / (packed_total_bytes.max(1) as f64),
                alif_us,
                alif_metrics.floating_point_ops
            );
            Ok(())
        }
        other => Err(format!("알 수 없는 명령입니다: {other}")),
    }
}

fn main() {
    if let Err(e) = run() {
        eprintln!("[optic_snn_rpi 오류] {e}");
        process::exit(1);
    }
}
