//! Phase 3: INT8 대칭 양자화 SNN v2 가중치 로더 (`SNN2` 포맷) 및 Top-K CTC 문자 슬롯 추출기
//! - 기존 FP32 `.snnbin`(20.18 MiB)을 채널별 INT8 양자화로 ~5.2 MiB(약 74% 절감)로 축소
//! - 외부 크레이트 없이 순수 표준 Rust로 로드하며, BioPhysSequenceRescorer 호환 Top-K 문자 후보 반환

use std::fs::File;
use std::io::Read;

pub const SNN2_MAGIC: &[u8; 4] = b"SNN2";
pub const SNN2_VERSION: u32 = 1;

#[derive(Debug, Clone)]
pub struct QuantizedTensorI8 {
    pub name: String,
    pub rows: usize,
    pub cols: usize,
    /// 행(출력 채널)별 대칭 양자화 스케일: f32_val = q_i8 * row_scales[row]
    pub row_scales: Vec<f32>,
    /// INT8 양자화 가중치 [rows * cols]
    pub data: Vec<i8>,
}

impl QuantizedTensorI8 {
    /// 행렬-벡터 곱 (y = W * x)을 INT8 가중치에서 즉시 역양자화하며 계산 (FP32 복사본 미할당)
    pub fn matvec(&self, x: &[f32], out: &mut [f32]) {
        debug_assert_eq!(x.len(), self.cols);
        debug_assert_eq!(out.len(), self.rows);
        for r in 0..self.rows {
            let scale = self.row_scales[r];
            let base = r * self.cols;
            let mut acc = 0.0f32;
            for c in 0..self.cols {
                acc += (self.data[base + c] as f32) * x[c];
            }
            out[r] = acc * scale;
        }
    }
}

#[derive(Debug, Clone)]
pub struct SnnV2QuantizedModel {
    pub vocab: Vec<String>,
    pub tensors: Vec<QuantizedTensorI8>,
}

#[derive(Debug, Clone)]
pub struct TopKCtcCandidate {
    pub token: String,
    pub prob: f32,
}

#[derive(Debug, Clone)]
pub struct TopKCtcSlot {
    pub text: String,
    pub confidence: f32,
    pub alternatives: Vec<TopKCtcCandidate>,
}

impl SnnV2QuantizedModel {
    pub fn load_from_file(path: &str) -> Result<Self, String> {
        let mut f = File::open(path).map_err(|e| format!("SNN2 가중치 열기 실패: {e}"))?;
        let mut buf = Vec::new();
        f.read_to_end(&mut buf)
            .map_err(|e| format!("SNN2 가중치 읽기 실패: {e}"))?;
        Self::from_bytes(&buf)
    }

    pub fn from_bytes(buf: &[u8]) -> Result<Self, String> {
        if buf.len() < 16 || &buf[0..4] != SNN2_MAGIC {
            return Err("유효한 SNN2 양자화 헤더가 아닙니다.".to_string());
        }
        let mut pos = 4usize;
        let read_u32 = |p: &mut usize| -> Result<u32, String> {
            if *p + 4 > buf.len() {
                return Err("SNN2 헤더 바이트 부족".to_string());
            }
            let v = u32::from_le_bytes([buf[*p], buf[*p + 1], buf[*p + 2], buf[*p + 3]]);
            *p += 4;
            Ok(v)
        };
        let read_f32 = |p: &mut usize| -> Result<f32, String> { Ok(f32::from_bits(read_u32(p)?)) };

        let version = read_u32(&mut pos)?;
        if version != SNN2_VERSION {
            return Err(format!("지원하지 않는 SNN2 버전: {version}"));
        }
        let vocab_len = read_u32(&mut pos)? as usize;
        let tensor_count = read_u32(&mut pos)? as usize;

        let mut vocab = Vec::with_capacity(vocab_len);
        for _ in 0..vocab_len {
            let slen = read_u32(&mut pos)? as usize;
            if pos + slen > buf.len() {
                return Err("SNN2 vocab 바이트 부족".to_string());
            }
            let s = String::from_utf8(buf[pos..pos + slen].to_vec())
                .map_err(|e| format!("SNN2 vocab UTF-8 오류: {e}"))?;
            pos += slen;
            vocab.push(s);
        }

        let mut tensors = Vec::with_capacity(tensor_count);
        for _ in 0..tensor_count {
            let nlen = read_u32(&mut pos)? as usize;
            if pos + nlen > buf.len() {
                return Err("SNN2 텐서 이름 바이트 부족".to_string());
            }
            let name = String::from_utf8(buf[pos..pos + nlen].to_vec())
                .map_err(|e| format!("SNN2 텐서 이름 UTF-8 오류: {e}"))?;
            pos += nlen;

            let rows = read_u32(&mut pos)? as usize;
            let cols = read_u32(&mut pos)? as usize;
            let mut row_scales = Vec::with_capacity(rows);
            for _ in 0..rows {
                row_scales.push(read_f32(&mut pos)?);
            }
            let elem_count = rows
                .checked_mul(cols)
                .ok_or_else(|| "SNN2 텐서 크기 오버플로".to_string())?;
            if pos + elem_count > buf.len() {
                return Err("SNN2 INT8 데이터 바이트 부족".to_string());
            }
            let data: Vec<i8> = buf[pos..pos + elem_count]
                .iter()
                .map(|&b| b as i8)
                .collect();
            pos += elem_count;

            tensors.push(QuantizedTensorI8 {
                name,
                rows,
                cols,
                row_scales,
                data,
            });
        }

        Ok(Self { vocab, tensors })
    }
}

/// CTC 타임스텝 로짓에서 BioPhysSequenceRescorer 호환 Top-K 문자 슬롯 추출
pub fn decode_ctc_topk_slots(
    logits_per_step: &[Vec<f32>],
    vocab: &[String],
    blank_idx: usize,
    top_k: usize,
) -> Vec<TopKCtcSlot> {
    let mut slots = Vec::new();
    let mut prev_idx: Option<usize> = None;

    for step in logits_per_step {
        if step.is_empty() {
            continue;
        }
        let max_v = step.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let mut exps: Vec<(usize, f32)> = step
            .iter()
            .enumerate()
            .map(|(i, &v)| (i, (v - max_v).exp()))
            .collect();
        let sum_e: f32 = exps.iter().map(|(_, e)| *e).sum();
        if sum_e <= 0.0 {
            continue;
        }
        for (_, e) in &mut exps {
            *e /= sum_e;
        }
        exps.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

        let (best_idx, best_prob) = exps[0];
        if best_idx == blank_idx {
            prev_idx = Some(blank_idx);
            continue;
        }
        if prev_idx == Some(best_idx) {
            continue;
        }
        prev_idx = Some(best_idx);

        let Some(best_tok) = vocab.get(best_idx) else {
            continue;
        };
        let alts = exps
            .iter()
            .skip(1)
            .filter(|(idx, _)| *idx != blank_idx)
            .take(top_k.saturating_sub(1))
            .filter_map(|&(idx, prob)| {
                vocab.get(idx).map(|tok| TopKCtcCandidate {
                    token: tok.clone(),
                    prob,
                })
            })
            .collect();

        slots.push(TopKCtcSlot {
            text: best_tok.clone(),
            confidence: best_prob,
            alternatives: alts,
        });
    }

    slots
}
