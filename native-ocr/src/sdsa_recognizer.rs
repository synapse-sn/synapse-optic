//! T=4 Spike-Driven Transformer + Conv 백본 기반 한국어 자모 CTC 추론 엔진 (.snnbin 로더)
use std::collections::HashMap;
use std::fs::File;
use std::io::{BufReader, Read};
use std::sync::{Arc, Mutex, OnceLock};

use crate::config::{
    MAX_INPUT_WIDTH, MIN_INPUT_WIDTH, MODEL_INPUT_HEIGHT, RETINA_LOCAL_BG_MIN,
    RPI_EARLY_EXIT_CONF_MARGIN, RPI_EARLY_EXIT_MIN_MARGIN, RPI_EARLY_EXIT_STEPS, SNI8_MAGIC,
    SNOC_MAGIC, SNOC_VERSION, SNOC_VERSION_V1, SNOC_VERSION_V3, SNOC_VERSION_V4,
    WIDE_LINE_SPLIT_THRESHOLD_PX, WIDE_LINE_TARGET_CHUNK_PX, WIDTH_ALIGN_MULTIPLE,
};
use crate::jamo_automata::{decode_ctc_syllable_rescored, CtcDecodeResult};
use crate::snn_zero_fp32::{LineRecognitionOutputQ12, ZeroFp32SnnModel};

/// Conv2d (BatchNorm 폴딩 완료) 파라미터
#[derive(Debug, Clone)]
pub struct FoldedConv2d {
    pub out_c: usize,
    pub in_c: usize,
    pub kh: usize,
    pub kw: usize,
    pub stride_h: usize,
    pub stride_w: usize,
    pub pad: usize,
    pub weight: Vec<f32>,
    /// 이벤트 구동 희소 스캐터 가속용 가중치 [((ic * 9 + ky * 3 + kx) * out_c) + oc]
    pub weight_scatter: Vec<f32>,
    pub bias: Vec<f32>,
    pub lif_theta: f32,
}

/// Linear (BatchNorm 폴딩 완료) 파라미터
#[derive(Debug, Clone)]
pub struct FoldedLinear {
    pub out_d: usize,
    pub in_d: usize,
    pub weight: Vec<f32>,
    /// 이벤트 구동 희소 누적용 전치 가중치 [id * out_d + od]
    pub weight_t: Vec<f32>,
    pub bias: Vec<f32>,
    pub lif_theta: Option<f32>,
}

/// 조건부 스파이크 위치 컨볼루션 (1D Depthwise Conv, k=5, pad=2, SNOC v2)
#[derive(Debug, Clone)]
pub struct FoldedPosDwConv1d {
    pub d_model: usize,
    pub in_lif_theta: f32,
    pub weight: Vec<f32>,
    pub bias: Vec<f32>,
}

/// Spike-Driven Self-Attention + FFN 트랜스포머 블록
#[derive(Debug, Clone)]
pub struct SdsaBlockWeights {
    pub pos_dwconv: Option<FoldedPosDwConv1d>,
    pub in_lif_theta: f32,
    pub q_proj: FoldedLinear,
    pub k_proj: FoldedLinear,
    pub v_proj: FoldedLinear,
    pub attn_lif_theta: f32,
    pub out_proj: FoldedLinear,
    pub ff_in_lif_theta: f32,
    pub ff1: FoldedLinear,
    pub ff2: FoldedLinear,
}

/// .snnbin 모델 전체 가중치
#[derive(Debug, Clone)]
pub struct SnnOcrModel {
    pub vocab_size: usize,
    pub time_steps: usize,
    pub d_model: usize,
    pub num_heads: usize,
    pub num_blocks: usize,
    pub format_version: u32,
    stem_leak: f32,
    pub attn_scale: f32,
    pub conv1: FoldedConv2d,
    pub conv2: FoldedConv2d,
    pub conv3: FoldedConv2d,
    primary: SnnExpert,
    moe: Option<SnnMoe>,
    zero_fp32: Option<ZeroFp32SnnModel>,
}

pub const SNOC_EXPERT_COUNT: usize = 4;
const ROUTER_FEATURES: usize = 8;
const ROUTER_WIDTH: usize = ROUTER_FEATURES + 1;

#[derive(Debug, Clone)]
pub struct SnnExpert {
    pub leak: f32,
    pub conv4: FoldedConv2d,
    pub blocks: Vec<SdsaBlockWeights>,
    pub head_lif_theta: f32,
    pub ctc_head: FoldedLinear,
}

#[derive(Debug, Clone)]
struct SnnMoe {
    router: Vec<Vec<f32>>,
    others: [SnnExpert; SNOC_EXPERT_COUNT - 1],
}

// Preserve the original print/legacy inspection fields for existing consumers.
impl std::ops::Deref for SnnOcrModel {
    type Target = SnnExpert;

    fn deref(&self) -> &Self::Target {
        &self.primary
    }
}

fn spike_router_features(spikes: &[Vec<u8>], h: usize, w: usize) -> [f32; ROUTER_FEATURES] {
    let mut features = [0.0; ROUTER_FEATURES];
    if h == 0 || w == 0 { return features; }
    let mut quadrants = [0u64; 4];
    let mut counts = [0u64; 4];
    for (t, frame) in spikes.iter().take(4).enumerate() {
        let mut frame_spikes = 0u64;
        for channel in frame.chunks_exact(h * w) {
            for (y, row) in channel.chunks_exact(w).enumerate() {
                let left = row[..w / 2].iter().map(|&x| u64::from(x)).sum::<u64>();
                let right = row[w / 2..].iter().map(|&x| u64::from(x)).sum::<u64>();
                let q = if y < h / 2 { 0 } else { 2 };
                quadrants[q] += left;
                quadrants[q + 1] += right;
                counts[q] += (w / 2) as u64;
                counts[q + 1] += (w - w / 2) as u64;
                frame_spikes += left + right;
            }
        }
        if !frame.is_empty() { features[t] = (frame_spikes as f64 / frame.len() as f64) as f32; }
    }
    for q in 0..4 {
        if counts[q] != 0 { features[4 + q] = (quadrants[q] as f64 / counts[q] as f64) as f32; }
    }
    features
}

fn spike_channel_router_features(spikes: &[Vec<u8>], c3: usize, h: usize, w: usize) -> Vec<f32> {
    let base = spike_router_features(spikes, h, w);
    let mut out = Vec::with_capacity(ROUTER_FEATURES + c3);
    out.extend_from_slice(&base);
    let hw = h * w;
    if c3 == 0 || hw == 0 {
        out.resize(ROUTER_FEATURES + c3, 0.0);
        return out;
    }
    let steps = spikes.len().min(4);
    let denom = (steps.max(1) * hw) as f64;
    let mut ch_sums = vec![0u64; c3];
    for frame in spikes.iter().take(4) {
        for (c, channel) in frame.chunks_exact(hw).take(c3).enumerate() {
            ch_sums[c] += channel.iter().map(|&x| u64::from(x)).sum::<u64>();
        }
    }
    for sum_c in ch_sums {
        out.push((sum_c as f64 / denom) as f32);
    }
    out
}

fn route_top_one_slice(router: &[Vec<f32>], features: &[f32]) -> usize {
    let feat_len = features.len();
    let score = |row: &[f32]| -> f64 {
        f64::from(row[feat_len]) + row[..feat_len].iter().zip(features.iter())
            .map(|(&w, &f)| f64::from(w) * f64::from(f)).sum::<f64>()
    };
    let mut best = 0;
    let mut best_score = score(&router[0]);
    for (idx, row) in router.iter().enumerate().skip(1) {
        let s = score(row);
        if s > best_score { best = idx; best_score = s; }
    }
    best
}

#[cfg(test)]
fn route_top_one(router: &[[f32; ROUTER_WIDTH]; SNOC_EXPERT_COUNT], features: [f32; ROUTER_FEATURES]) -> usize {
    let vec_rows: Vec<Vec<f32>> = router.iter().map(|r| r.to_vec()).collect();
    route_top_one_slice(&vec_rows, &features)
}

/// 공유 스템과 한 개의 전문가로 계산한 CTC 직전 특징.
pub struct RoutedLineFeatures {
    pub expert_id: usize,
    pub pooled: Vec<f32>,
    pub seq_len: usize,
    pub firing_rate: f32,
}

/// 단일 라인 추론 결과
#[derive(Debug, Clone)]
pub struct LineRecognitionOutput {
    pub decode: CtcDecodeResult,
    pub firing_rate: f32,
    pub seq_len: usize,
}

static MODEL_CACHE: OnceLock<Mutex<HashMap<String, Arc<SnnOcrModel>>>> = OnceLock::new();

fn read_u32(r: &mut impl Read) -> Result<u32, String> {
    let mut buf = [0u8; 4];
    r.read_exact(&mut buf).map_err(|e| format!("u32 읽기 실패: {e}"))?;
    Ok(u32::from_le_bytes(buf))
}

fn read_f32(r: &mut impl Read) -> Result<f32, String> {
    let mut buf = [0u8; 4];
    r.read_exact(&mut buf).map_err(|e| format!("f32 읽기 실패: {e}"))?;
    Ok(f32::from_le_bytes(buf))
}

fn read_f32_vec(r: &mut impl Read, len: usize) -> Result<Vec<f32>, String> {
    let mut bytes = vec![0u8; len * 4];
    r.read_exact(&mut bytes)
        .map_err(|e| format!("텐서 데이터({len}개) 읽기 실패: {e}"))?;
    let mut out = Vec::with_capacity(len);
    for chunk in bytes.chunks_exact(4) {
        out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }
    Ok(out)
}

fn read_conv(
    r: &mut impl Read,
    out_c: usize,
    in_c: usize,
    stride_h: usize,
    stride_w: usize,
    keep_dense: bool,
) -> Result<FoldedConv2d, String> {
    let w_len = out_c * in_c * 3 * 3;
    let raw_weight = read_f32_vec(r, w_len)?;
    let bias = read_f32_vec(r, out_c)?;
    let lif_theta = read_f32(r)?;

    // RPi 3B+ RAM 절감: 연속 입력용 Conv1만 원본 weight를 유지하고, 스파이크 전용 Conv2..4는 weight_scatter만 단독 보관
    let (weight, weight_scatter) = if keep_dense {
        (raw_weight, Vec::new())
    } else {
        let mut ws = vec![0.0f32; w_len];
        for oc in 0..out_c {
            let src_oc_off = oc * in_c * 9;
            for ik in 0..(in_c * 9) {
                ws[ik * out_c + oc] = raw_weight[src_oc_off + ik];
            }
        }
        (Vec::new(), ws)
    };

    Ok(FoldedConv2d {
        out_c,
        in_c,
        kh: 3,
        kw: 3,
        stride_h,
        stride_w,
        pad: 1,
        weight,
        weight_scatter,
        bias,
        lif_theta,
    })
}

fn read_linear(
    r: &mut impl Read,
    out_d: usize,
    in_d: usize,
    has_lif: bool,
    transposed_for_spikes: bool,
) -> Result<FoldedLinear, String> {
    let raw_weight = read_f32_vec(r, out_d * in_d)?;
    let bias = read_f32_vec(r, out_d)?;
    let lif_theta = if has_lif { Some(read_f32(r)?) } else { None };

    // RPi 3B+ RAM 50% 즉시 절감: 스파이크 선형층은 전치 가중치(weight_t)만, 연속 출력 헤드는 원본(weight)만 단일 유지
    let (weight, weight_t) = if transposed_for_spikes {
        let mut wt = vec![0.0f32; in_d * out_d];
        for od in 0..out_d {
            let src_off = od * in_d;
            for id in 0..in_d {
                wt[id * out_d + od] = raw_weight[src_off + id];
            }
        }
        (Vec::new(), wt)
    } else {
        (raw_weight, Vec::new())
    };

    Ok(FoldedLinear {
        out_d,
        in_d,
        weight,
        weight_t,
        bias,
        lif_theta,
    })
}

impl SnnOcrModel {
    /// .snnbin (SNOC v1) 바이너리 파일로부터 모델 가중치 로드
    pub fn load_from_file(path: &str) -> Result<Self, String> {
        let file = File::open(path).map_err(|e| format!("가중치 파일 열기 실패({path}): {e}"))?;
        let file_len = file.metadata().map_err(|e| format!("가중치 파일 크기 확인 실패: {e}"))?.len();
        let mut reader = BufReader::new(file);

        let mut magic = [0u8; 4];
        reader
            .read_exact(&mut magic)
            .map_err(|e| format!("매직 헤더 읽기 실패: {e}"))?;
        if &magic == SNI8_MAGIC {
            drop(reader);
            let z = ZeroFp32SnnModel::load_from_file(path)?;
            let empty_conv = |out_c: usize, in_c: usize, sh: usize, sw: usize| FoldedConv2d {
                out_c,
                in_c,
                kh: 3,
                kw: 3,
                stride_h: sh,
                stride_w: sw,
                pad: 1,
                weight: Vec::new(),
                weight_scatter: Vec::new(),
                bias: Vec::new(),
                lif_theta: 0.0,
            };
            let empty_expert = SnnExpert {
                leak: 0.0,
                conv4: empty_conv(z.d_model, z.c3, 2, 1),
                blocks: Vec::new(),
                head_lif_theta: 0.0,
                ctc_head: FoldedLinear {
                    out_d: z.vocab_size,
                    in_d: z.d_model,
                    weight: Vec::new(),
                    weight_t: Vec::new(),
                    bias: Vec::new(),
                    lif_theta: None,
                },
            };
            return Ok(Self {
                vocab_size: z.vocab_size,
                time_steps: z.time_steps,
                d_model: z.d_model,
                num_heads: z.num_heads,
                num_blocks: z.num_blocks,
                format_version: z.format_version,
                stem_leak: 0.0,
                attn_scale: 0.0,
                conv1: empty_conv(z.c1, 1, 2, 2),
                conv2: empty_conv(z.c2, z.c1, 2, 1),
                conv3: empty_conv(z.c3, z.c2, 2, 1),
                primary: empty_expert,
                moe: None,
                zero_fp32: Some(z),
            });
        }
        if &magic != SNOC_MAGIC {
            return Err("유효하지 않은 .snnbin 파일입니다 (SNOC/SNI8 매직 불일치).".to_string());
        }

        let version = read_u32(&mut reader)?;
        if !matches!(version, SNOC_VERSION_V1 | SNOC_VERSION | SNOC_VERSION_V3 | SNOC_VERSION_V4) {
            return Err(format!("지원하지 않는 .snnbin 버전입니다: {version}"));
        }

        let vocab_size = read_u32(&mut reader)? as usize;
        let time_steps = read_u32(&mut reader)? as usize;
        let (c1, c2, c3, d_model) = if version >= SNOC_VERSION {
            let c1 = read_u32(&mut reader)? as usize;
            let c2 = read_u32(&mut reader)? as usize;
            let c3 = read_u32(&mut reader)? as usize;
            let dm = read_u32(&mut reader)? as usize;
            (c1, c2, c3, dm)
        } else {
            let dm = read_u32(&mut reader)? as usize;
            (32usize, 64usize, dm, dm)
        };
        let num_heads = read_u32(&mut reader)? as usize;
        let num_blocks = read_u32(&mut reader)? as usize;
        let leak = read_f32(&mut reader)?;
        let attn_scale = read_f32(&mut reader)?;

        if d_model == 0 || num_heads == 0 || d_model % num_heads != 0 {
            return Err("잘못된 모델 차원/헤드 설정입니다.".to_string());
        }

        let mut v4_router_width = ROUTER_WIDTH;
        if version == SNOC_VERSION_V4 {
            // Bound allocation before parsing any tensor; supports 8D base router or (8 + c3)D semantic channel router.
            if time_steps != 4 || !(1..=1024).contains(&c1) || !(1..=1024).contains(&c2)
                || !(1..=1024).contains(&c3) || d_model > 1024 || !(1..=12).contains(&num_blocks)
                || !(1..=4096).contains(&vocab_size) || !(0.0..=1.0).contains(&leak)
                || !attn_scale.is_finite() || attn_scale <= 0.0
            {
                return Err("유효하지 않은 SNOC v4 모델 헤더입니다.".into());
            }
            let (c1u, c2u, c3u, d, vocab, blocks) = (c1 as u64, c2 as u64, c3 as u64, d_model as u64, vocab_size as u64, num_blocks as u64);
            let conv = |out: u64, input: u64| 9 * out * input + out + 1;
            let stem = conv(c1u, 1) + conv(c2u, c1u) + conv(c3u, c2u);
            let tail = conv(d, c3u) + blocks * (8 * d * d + 13 * d + 8) + 1 + vocab * (d + 1);
            let expected_8 = 48 + 4 * (stem + (SNOC_EXPERT_COUNT * ROUTER_WIDTH) as u64 + SNOC_EXPERT_COUNT as u64 * (1 + tail));
            let chan_width = ROUTER_FEATURES + c3 + 1;
            let expected_chan = 48 + 4 * (stem + (SNOC_EXPERT_COUNT * chan_width) as u64 + SNOC_EXPERT_COUNT as u64 * (1 + tail));
            if file_len == expected_8 && expected_8 <= 256 * 1024 * 1024 {
                v4_router_width = ROUTER_WIDTH;
            } else if file_len == expected_chan && expected_chan <= 256 * 1024 * 1024 {
                v4_router_width = chan_width;
            } else {
                return Err(format!("SNOC v4 파일 길이가 유효하지 않습니다: {file_len} (기대값 {expected_8} 또는 {expected_chan})"));
            }
        }
        let conv2_stride_w = if version >= SNOC_VERSION_V3 { 1 } else { 2 };
        let conv1 = read_conv(&mut reader, c1, 1, 2, 2, true)?;
        let conv2 = read_conv(&mut reader, c2, c1, 2, conv2_stride_w, false)?;
        let conv3 = read_conv(&mut reader, c3, c2, 2, 1, false)?;
        let (primary, moe) = if version == SNOC_VERSION_V4 {
            let mut router = vec![vec![0.0f32; v4_router_width]; SNOC_EXPERT_COUNT];
            for row in &mut router {
                for weight in row {
                    *weight = read_f32(&mut reader)?;
                    if !weight.is_finite() { return Err("SNOC v4 게이트에 유한하지 않은 값이 있습니다.".into()); }
                }
            }
            let mut next_expert = || -> Result<SnnExpert, String> {
                let expert_leak = read_f32(&mut reader)?;
                if !(0.0..=1.0).contains(&expert_leak) { return Err("잘못된 SNOC v4 전문가 leak입니다.".into()); }
                Self::read_expert(&mut reader, version, c3, d_model, num_blocks, vocab_size, expert_leak)
            };
            let print = next_expert()?;
            let others = [next_expert()?, next_expert()?, next_expert()?];
            (print, Some(SnnMoe { router, others }))
        } else {
            (Self::read_expert(&mut reader, version, c3, d_model, num_blocks, vocab_size, leak)?, None)
        };
        Ok(Self {
            vocab_size, time_steps, d_model, num_heads, num_blocks,
            format_version: version, stem_leak: leak, attn_scale, conv1, conv2, conv3, primary, moe,
            zero_fp32: None,
        })
    }

    fn read_expert(
        reader: &mut impl Read, version: u32, c3: usize, d_model: usize,
        num_blocks: usize, vocab_size: usize, leak: f32,
    ) -> Result<SnnExpert, String> {
        let conv4 = read_conv(reader, d_model, c3, 2, 1, false)?;

        let ffn_dim = d_model * 2;
        let mut blocks = Vec::with_capacity(num_blocks);
        for _ in 0..num_blocks {
            let pos_dwconv = if version >= SNOC_VERSION {
                let pos_in_theta = read_f32(reader)?;
                let pos_w = read_f32_vec(reader, d_model * 5)?;
                let pos_b = read_f32_vec(reader, d_model)?;
                Some(FoldedPosDwConv1d {
                    d_model,
                    in_lif_theta: pos_in_theta,
                    weight: pos_w,
                    bias: pos_b,
                })
            } else {
                None
            };
            let in_lif_theta = read_f32(reader)?;
            let q_proj = read_linear(reader, d_model, d_model, true, true)?;
            let k_proj = read_linear(reader, d_model, d_model, true, true)?;
            let v_proj = read_linear(reader, d_model, d_model, true, true)?;
            let attn_lif_theta = read_f32(reader)?;
            let out_proj = read_linear(reader, d_model, d_model, false, true)?;
            let ff_in_lif_theta = read_f32(reader)?;
            let ff1 = read_linear(reader, ffn_dim, d_model, true, true)?;
            let ff2 = read_linear(reader, d_model, ffn_dim, false, true)?;

            blocks.push(SdsaBlockWeights {
                pos_dwconv,
                in_lif_theta,
                q_proj,
                k_proj,
                v_proj,
                attn_lif_theta,
                out_proj,
                ff_in_lif_theta,
                ff1,
                ff2,
            });
        }

        let head_lif_theta = read_f32(reader)?;
        let ctc_head = read_linear(reader, vocab_size, d_model, false, false)?;

        Ok(SnnExpert { leak, conv4, blocks, head_lif_theta, ctc_head })
    }

    /// 전역 캐시를 통해 동일 경로 가중치를 재로드 없이 재사용
    pub fn load_cached(path: &str) -> Result<Arc<Self>, String> {
        let cache = MODEL_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
        {
            let guard = cache
                .lock()
                .map_err(|_| "모델 캐시 락 획득 실패".to_string())?;
            if let Some(m) = guard.get(path) {
                return Ok(Arc::clone(m));
            }
        }
        let loaded = Arc::new(Self::load_from_file(path)?);
        let mut guard = cache
            .lock()
            .map_err(|_| "모델 캐시 락 획득 실패".to_string())?;
        guard.insert(path.to_string(), Arc::clone(&loaded));
        Ok(loaded)
    }

    /// 그레이스케일 라인 이미지를 모델 입력 규격(높이 32, 4배수 폭, 0=여백..1=잉크)으로 전처리
    pub fn preprocess_line(pixels: &[u8], src_w: usize, src_h: usize) -> (Vec<f32>, usize, usize) {
        let dst_h = MODEL_INPUT_HEIGHT;
        let scale = dst_h as f32 / src_h.max(1) as f32;
        let raw_w = ((src_w as f32 * scale).round() as usize).clamp(MIN_INPUT_WIDTH, MAX_INPUT_WIDTH);
        let pad_w = raw_w.div_ceil(WIDTH_ALIGN_MULTIPLE) * WIDTH_ALIGN_MULTIPLE;
        let mut out = vec![0.0f32; dst_h * pad_w];

        if src_w == 0 || src_h == 0 || pixels.len() < src_w * src_h {
            return (out, dst_h, pad_w);
        }

        // PyTorch align_corners=False 와 정확히 일치하는 빌리니어 리사이즈
        for dy in 0..dst_h {
            let sy = (((dy as f32 + 0.5) * src_h as f32 / dst_h as f32) - 0.5)
                .clamp(0.0, (src_h - 1) as f32);
            let y0 = sy.floor() as usize;
            let y1 = (y0 + 1).min(src_h - 1);
            let wy = sy - y0 as f32;
            let wy0 = 1.0 - wy;

            for dx in 0..raw_w {
                let sx = (((dx as f32 + 0.5) * src_w as f32 / raw_w as f32) - 0.5)
                    .clamp(0.0, (src_w - 1) as f32);
                let x0 = sx.floor() as usize;
                let x1 = (x0 + 1).min(src_w - 1);
                let wx = sx - x0 as f32;
                let wx0 = 1.0 - wx;

                let p00 = pixels[y0 * src_w + x0] as f32;
                let p01 = pixels[y0 * src_w + x1] as f32;
                let p10 = pixels[y1 * src_w + x0] as f32;
                let p11 = pixels[y1 * src_w + x1] as f32;

                let val = (p00 * wx0 + p01 * wx) * wy0 + (p10 * wx0 + p11 * wx) * wy;
                out[dy * pad_w + dx] = (1.0 - val / 255.0).clamp(0.0, 1.0);
            }
        }

        (out, dst_h, pad_w)
    }

    /// 상주 가중치 텐서들의 실제 물리 RAM 점유 바이트 수 계산 (중복 사본 제거 검증용)
    pub fn memory_footprint_bytes(&self) -> usize {
        if let Some(ref z) = self.zero_fp32 {
            return z.memory_footprint_bytes();
        }
        let conv_bytes = |c: &FoldedConv2d| -> usize {
            (c.weight.len() + c.weight_scatter.len() + c.bias.len()) * 4
        };
        let lin_bytes = |l: &FoldedLinear| -> usize {
            (l.weight.len() + l.weight_t.len() + l.bias.len()) * 4
        };
        let tail_bytes = |expert: &SnnExpert| -> usize {
            let mut total = conv_bytes(&expert.conv4) + lin_bytes(&expert.ctc_head);
            for blk in &expert.blocks {
                if let Some(ref p) = blk.pos_dwconv {
                    total += (p.weight.len() + p.bias.len()) * 4;
                }
                total += lin_bytes(&blk.q_proj) + lin_bytes(&blk.k_proj) + lin_bytes(&blk.v_proj)
                    + lin_bytes(&blk.out_proj) + lin_bytes(&blk.ff1) + lin_bytes(&blk.ff2);
            }
            total
        };
        let mut total = conv_bytes(&self.conv1) + conv_bytes(&self.conv2)
            + conv_bytes(&self.conv3) + tail_bytes(&self.primary);
        if let Some(moe) = &self.moe {
            total += moe.router.iter().map(|r| r.len() * 4).sum::<usize>();
            total += moe.others.iter().map(tail_bytes).sum::<usize>();
        }
        total
    }

    pub fn is_zero_fp32(&self) -> bool {
        self.zero_fp32.is_some()
    }

    pub fn zero_fp32_model(&self) -> Option<&ZeroFp32SnnModel> {
        self.zero_fp32.as_ref()
    }

    pub fn fp32_weight_bytes(&self) -> usize {
        if self.zero_fp32.is_some() {
            0
        } else {
            self.memory_footprint_bytes()
        }
    }

    pub fn expert_count(&self) -> usize {
        if let Some(ref z) = self.zero_fp32 {
            return z.expert_count();
        }
        if self.moe.is_some() { SNOC_EXPERT_COUNT } else { 1 }
    }

    pub fn expert(&self, id: usize) -> &SnnExpert {
        if id == 0 { &self.primary } else { &self.moe.as_ref().expect("routed expert").others[id - 1] }
    }

    /// raw CTC 로짓 벡터 [seq_len * vocab_size] 및 평균 스파이크 발화율 계산 (Parity Verification 겸용)
    pub fn forward_logits(&self, norm_input: &[f32], in_h: usize, in_w: usize) -> (Vec<f32>, usize, f32) {
        self.forward_logits_with_steps(norm_input, in_h, in_w, self.time_steps)
    }

    /// GPU/SIMD 메가배치 가속기 연동을 위해 CTC Head 직전 평균 풀링 스파이크 피처 `[seq_len * d_model]` 반환
    pub fn forward_pooled_features_with_steps(
        &self,
        norm_input: &[f32],
        in_h: usize,
        in_w: usize,
        steps: usize,
    ) -> (Vec<f32>, usize, f32) {
        let out = self.forward_features_with_steps(norm_input, in_h, in_w, steps, false);
        (out.pooled, out.seq_len, out.firing_rate)
    }

    pub fn forward_routed_features_with_steps(
        &self, norm_input: &[f32], in_h: usize, in_w: usize, steps: usize,
    ) -> RoutedLineFeatures {
        self.forward_features_with_steps(norm_input, in_h, in_w, steps, true)
    }

    fn forward_features_with_steps(
        &self, norm_input: &[f32], in_h: usize, in_w: usize, steps: usize, route: bool,
    ) -> RoutedLineFeatures {
        // The v4 router was calibrated at T=4. Never route from a partial stem.
        let active_steps = if self.moe.is_some() { self.time_steps } else { steps.clamp(1, self.time_steps.max(1)) };
        let mut total_spikes = 0usize;
        let mut total_neurons = 0usize;

        // 1. Conv1 (정적 입력은 1회 Conv 후 T스텝 LIF에 동일 전류 주입)
        let (c1, h1, w1) = conv2d_continuous(&self.conv1, norm_input, in_h, in_w);
        let s1 = apply_lif_repeated_input(&c1, active_steps, self.stem_leak, self.conv1.lif_theta);
        track_spikes(&s1, &mut total_spikes, &mut total_neurons);

        // 2. Conv2..4 (`u8` 이진 스파이크 입력 기반 이벤트 구동 Conv + LIF)
        let (s2, h2, w2) = conv2d_spiking_sequence(
            &self.conv2,
            &s1,
            h1,
            w1,
            active_steps,
            self.stem_leak,
        );
        track_spikes(&s2, &mut total_spikes, &mut total_neurons);

        let (s3, h3, w3) = conv2d_spiking_sequence(
            &self.conv3,
            &s2,
            h2,
            w2,
            active_steps,
            self.stem_leak,
        );
        track_spikes(&s3, &mut total_spikes, &mut total_neurons);

        let expert_id = if route {
            self.moe.as_ref().map_or(0, |moe| {
                if moe.router[0].len() == ROUTER_WIDTH {
                    let f8 = spike_router_features(&s3, h3, w3);
                    route_top_one_slice(&moe.router, &f8)
                } else {
                    let fc = spike_channel_router_features(&s3, self.conv3.out_c, h3, w3);
                    route_top_one_slice(&moe.router, &fc)
                }
            })
        } else { 0 };
        let expert = self.expert(expert_id);

        let (s4, h4, w4) = conv2d_spiking_sequence(
            &expert.conv4,
            &s3,
            h3,
            w3,
            active_steps,
            expert.leak,
        );
        track_spikes(&s4, &mut total_spikes, &mut total_neurons);

        // 3. 높이 축 평균 풀링 -> [T][L * D] (layout: t -> l -> d)
        let seq_len = w4;
        let d = self.d_model;
        let inv_h4 = 1.0f32 / (h4.max(1) as f32);
        let mut x = vec![vec![0.0f32; seq_len * d]; active_steps];
        for t in 0..active_steps {
            let feat = &s4[t];
            for c in 0..d {
                let ch_off = c * h4 * w4;
                for l in 0..seq_len {
                    let mut sum_h = 0u32;
                    for yy in 0..h4 {
                        sum_h += feat[ch_off + yy * w4 + l] as u32;
                    }
                    x[t][l * d + c] = (sum_h as f32) * inv_h4;
                }
            }
        }

        // 4. Spike-Driven Self-Attention (SSA) 블록 순회
        let head_dim = d / self.num_heads;
        for blk in &expert.blocks {
            if let Some(ref pos) = blk.pos_dwconv {
                let s_pos_in = apply_lif_sequence(&x, expert.leak, pos.in_lif_theta);
                track_spikes(&s_pos_in, &mut total_spikes, &mut total_neurons);

                for t in 0..active_steps {
                    let inp_t = &s_pos_in[t];
                    let x_t = &mut x[t];
                    for l in 0..seq_len {
                        let dst_l = &mut x_t[l * d..(l + 1) * d];
                        for c in 0..d {
                            dst_l[c] += pos.bias[c];
                        }
                        for k in 0..5usize {
                            let il_i = l as isize + k as isize - 2;
                            if il_i >= 0 && (il_i as usize) < seq_len {
                                let src_l = &inp_t[(il_i as usize) * d..((il_i as usize) + 1) * d];
                                for c in 0..d {
                                    if src_l[c] != 0 {
                                        dst_l[c] += pos.weight[c * 5 + k];
                                    }
                                }
                            }
                        }
                    }
                }
            }

            let s_in = apply_lif_sequence(&x, expert.leak, blk.in_lif_theta);
            track_spikes(&s_in, &mut total_spikes, &mut total_neurons);

            let q_cur = linear_spiking_sequence(&blk.q_proj, &s_in, seq_len);
            let k_cur = linear_spiking_sequence(&blk.k_proj, &s_in, seq_len);
            let v_cur = linear_spiking_sequence(&blk.v_proj, &s_in, seq_len);

            let q_s = apply_lif_sequence(&q_cur, expert.leak, blk.q_proj.lif_theta.unwrap_or(0.5));
            let k_s = apply_lif_sequence(&k_cur, expert.leak, blk.k_proj.lif_theta.unwrap_or(0.5));
            let v_s = apply_lif_sequence(&v_cur, expert.leak, blk.v_proj.lif_theta.unwrap_or(0.5));
            track_spikes(&q_s, &mut total_spikes, &mut total_neurons);
            track_spikes(&k_s, &mut total_spikes, &mut total_neurons);
            track_spikes(&v_s, &mut total_spikes, &mut total_neurons);

            // Softmax-Free, Multiplication-Free Spiking Self-Attention (O(L * d^2) 결합법칙 무손실 정수 가속)
            let scale = self.attn_scale / (seq_len.max(1) as f32);
            let mut ssa_ctx = vec![vec![0.0f32; seq_len * d]; active_steps];

            for t in 0..active_steps {
                let qt = &q_s[t];
                let kt = &k_s[t];
                let vt = &v_s[t];
                let out_t = &mut ssa_ctx[t];

                for h in 0..self.num_heads {
                    let h_off = h * head_dim;
                    let mut kv = vec![0u32; head_dim * head_dim];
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
                    let mut acc = vec![0u32; head_dim];
                    for i in 0..seq_len {
                        let qi = &qt[i * d + h_off..i * d + h_off + head_dim];
                        let dst = &mut out_t[i * d + h_off..i * d + h_off + head_dim];
                        acc.fill(0);
                        for d1 in 0..head_dim {
                            if qi[d1] != 0 {
                                let row = &kv[d1 * head_dim..(d1 + 1) * head_dim];
                                for d2 in 0..head_dim {
                                    acc[d2] += row[d2];
                                }
                            }
                        }
                        for d2 in 0..head_dim {
                            if acc[d2] != 0 {
                                dst[d2] = (acc[d2] as f32) * scale;
                            }
                        }
                    }
                }
            }

            let attn_s = apply_lif_sequence(&ssa_ctx, expert.leak, blk.attn_lif_theta);
            track_spikes(&attn_s, &mut total_spikes, &mut total_neurons);

            let proj = linear_spiking_sequence(&blk.out_proj, &attn_s, seq_len);
            for t in 0..active_steps {
                for idx in 0..(seq_len * d) {
                    x[t][idx] += proj[t][idx];
                }
            }

            // Spiking FFN
            let s_ff_in = apply_lif_sequence(&x, expert.leak, blk.ff_in_lif_theta);
            track_spikes(&s_ff_in, &mut total_spikes, &mut total_neurons);

            let ff1_cur = linear_spiking_sequence(&blk.ff1, &s_ff_in, seq_len);
            let ff1_s = apply_lif_sequence(&ff1_cur, expert.leak, blk.ff1.lif_theta.unwrap_or(0.5));
            track_spikes(&ff1_s, &mut total_spikes, &mut total_neurons);

            let ff2 = linear_spiking_sequence(&blk.ff2, &ff1_s, seq_len);
            for t in 0..active_steps {
                for idx in 0..(seq_len * d) {
                    x[t][idx] += ff2[t][idx];
                }
            }
        }

        // 5. 출력 Head LIF -> 시간축 평균 -> CTC Linear Head
        let s_out = apply_lif_sequence(&x, expert.leak, expert.head_lif_theta);
        track_spikes(&s_out, &mut total_spikes, &mut total_neurons);

        let mut pooled_t = vec![0.0f32; seq_len * d];
        let inv_t = 1.0 / active_steps as f32;
        for t in 0..active_steps {
            for idx in 0..(seq_len * d) {
                if s_out[t][idx] != 0 {
                    pooled_t[idx] += inv_t;
                }
            }
        }

        let firing_rate = if total_neurons > 0 {
            total_spikes as f32 / total_neurons as f32
        } else {
            0.0
        };

        RoutedLineFeatures { expert_id, pooled: pooled_t, seq_len, firing_rate }
    }

    /// CPU 연속 선형 CTC Head 연산 (`[seq_len * d_model] -> [seq_len * vocab_size]`)
    pub fn linear_ctc_head(&self, pooled_t: &[f32], seq_len: usize) -> Vec<f32> {
        self.linear_expert_ctc_head(0, pooled_t, seq_len)
    }

    pub fn linear_expert_ctc_head(&self, expert_id: usize, pooled_t: &[f32], seq_len: usize) -> Vec<f32> {
        linear_continuous(&self.expert(expert_id).ctc_head, pooled_t, seq_len)
    }

    /// 지정된 타임스텝 수(`steps`: 예 RPi T=2 조기 종료 또는 기본 T=4)로 추론 실행 (`u8` 스파이크로 L2 캐시 4배 절약)
    pub fn forward_logits_with_steps(
        &self,
        norm_input: &[f32],
        in_h: usize,
        in_w: usize,
        steps: usize,
    ) -> (Vec<f32>, usize, f32) {
        let out = self.forward_routed_features_with_steps(norm_input, in_h, in_w, steps);
        let logits = self.linear_expert_ctc_head(out.expert_id, &out.pooled, out.seq_len);
        (logits, out.seq_len, out.firing_rate)
    }

    /// 그레이스케일 라인 이미지를 인식해 문자열 및 막전위 마진을 반환
    pub fn recognize_line(&self, pixels: &[u8], width: usize, height: usize) -> LineRecognitionOutput {
        if let Some(ref z) = self.zero_fp32 {
            return Self::wrap_q12_output(z.recognize_line_q12(pixels, width, height));
        }
        let (norm_input, in_h, in_w) = Self::preprocess_line(pixels, width, height);
        let (logits, seq_len, firing_rate) = self.forward_logits(&norm_input, in_h, in_w);
        let decode = decode_ctc_syllable_rescored(&logits, seq_len, self.vocab_size);
        LineRecognitionOutput {
            decode,
            firing_rate,
            seq_len,
        }
    }

    #[inline]
    fn wrap_q12_output(out: LineRecognitionOutputQ12) -> LineRecognitionOutput {
        let fr = (out.firing_rate_q16 as f32) * (1.0 / 65536.0);
        LineRecognitionOutput {
            decode: out.decode.into_compat(),
            firing_rate: fr,
            seq_len: out.seq_len,
        }
    }

    /// RPi 3B+ 전용 동적 타임스텝 조기 종료(T=2 Early-Exit) 라인 인식기
    /// - T=2 스텝에서 최소 마진과 평균 마진이 충분하면 T=3..4를 생략해 ~1.8배 가속하고, 불확실한 줄만 T=4 재추론
    pub fn recognize_line_rpi_fast(
        &self,
        pixels: &[u8],
        width: usize,
        height: usize,
    ) -> LineRecognitionOutput {
        if let Some(ref z) = self.zero_fp32 {
            return Self::wrap_q12_output(z.recognize_line_rpi_fast_q12(pixels, width, height));
        }
        if self.moe.is_some() { return self.recognize_line(pixels, width, height); }
        let (norm_input, in_h, in_w) = Self::preprocess_line(pixels, width, height);
        if self.time_steps > RPI_EARLY_EXIT_STEPS {
            let (logits_t2, seq_len_t2, fr_t2) =
                self.forward_logits_with_steps(&norm_input, in_h, in_w, RPI_EARLY_EXIT_STEPS);
            let dec_t2 = decode_ctc_syllable_rescored(&logits_t2, seq_len_t2, self.vocab_size);
            if dec_t2.decoded_tokens == 0
                || (dec_t2.confidence_margin >= RPI_EARLY_EXIT_CONF_MARGIN
                    && dec_t2.min_margin >= RPI_EARLY_EXIT_MIN_MARGIN)
            {
                return LineRecognitionOutput {
                    decode: dec_t2,
                    firing_rate: fr_t2,
                    seq_len: seq_len_t2,
                };
            }
        }

        let (logits, seq_len, firing_rate) = self.forward_logits(&norm_input, in_h, in_w);
        let decode = decode_ctc_syllable_rescored(&logits, seq_len, self.vocab_size);
        LineRecognitionOutput {
            decode,
            firing_rate,
            seq_len,
        }
    }

    /// 폭이 긴 문장(표준 460px 이상)을 어절 공백 기준으로 안전 분할해 글자 찌그러짐 없이 인식
    pub fn recognize_line_adaptive(
        &self,
        pixels: &[u8],
        width: usize,
        height: usize,
    ) -> LineRecognitionOutput {
        self.recognize_line_adaptive_mode(pixels, width, height, false)
    }

    /// RPi 3B+ 조기 종료(`T=2` Early-Exit) 옵션이 결합된 장문 안전 분할 인식기
    pub fn recognize_line_adaptive_mode(
        &self,
        pixels: &[u8],
        width: usize,
        height: usize,
        early_exit: bool,
    ) -> LineRecognitionOutput {
        if let Some(ref z) = self.zero_fp32 {
            return Self::wrap_q12_output(
                z.recognize_line_adaptive_mode_q12(pixels, width, height, early_exit),
            );
        }
        let scale = MODEL_INPUT_HEIGHT as f32 / height.max(1) as f32;
        let est_w = (width as f32 * scale).round() as usize;
        if est_w <= WIDE_LINE_SPLIT_THRESHOLD_PX || width < 32 || height == 0 || pixels.len() < width * height {
            return if early_exit {
                self.recognize_line_rpi_fast(pixels, width, height)
            } else {
                self.recognize_line(pixels, width, height)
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

        // 연속 공백(>= 3px) 구간의 중심 좌표 목록 수집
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

        let target_src_w = ((WIDE_LINE_TARGET_CHUNK_PX as f32) / scale.max(0.05)).round() as usize;
        let max_unspaced_src_w = ((800.0f32) / scale.max(0.05)).round() as usize;

        let mut splits: Vec<(usize, usize)> = Vec::new();
        let mut cur_start = 0usize;
        while cur_start < width {
            if ((width - cur_start) as f32 * scale).round() as usize <= WIDE_LINE_SPLIT_THRESHOLD_PX {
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
                // 공백이 전혀 없는 초대형 토큰은 목표 폭 부근 최소 잉크 열에서 안전 분할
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
        let mut conf_sum = 0.0f32;
        let mut min_margin = f32::MAX;
        let mut fr_sum = 0.0f32;
        let mut seq_sum = 0usize;

        for (sx0, sx1) in splits {
            let cw = sx1.saturating_sub(sx0);
            if cw < 4 {
                continue;
            }
            if !col_ink[sx0..sx1].iter().any(|&v| v > 0) {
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
                self.recognize_line_rpi_fast(&patch, pw, height)
            } else {
                self.recognize_line(&patch, pw, height)
            };
            let trimmed = out.decode.text.trim().to_string();
            if !trimmed.is_empty() {
                texts.push(trimmed);
                let w_tok = out.decode.decoded_tokens.max(1);
                conf_sum += out.decode.confidence_margin * w_tok as f32;
                if out.decode.min_margin < min_margin {
                    min_margin = out.decode.min_margin;
                }
                total_tokens += w_tok;
            }
            fr_sum += out.firing_rate * out.seq_len as f32;
            seq_sum += out.seq_len;
        }

        LineRecognitionOutput {
            decode: CtcDecodeResult {
                text: texts.join(" "),
                confidence_margin: if total_tokens > 0 {
                    conf_sum / total_tokens as f32
                } else {
                    0.0
                },
                min_margin: if total_tokens > 0 && min_margin.is_finite() {
                    min_margin
                } else {
                    0.0
                },
                decoded_tokens: total_tokens,
            },
            firing_rate: if seq_sum > 0 {
                fr_sum / seq_sum as f32
            } else {
                0.0
            },
            seq_len: seq_sum,
        }
    }
}

fn track_spikes(seq: &[Vec<u8>], total_spikes: &mut usize, total_neurons: &mut usize) {
    for step in seq {
        *total_neurons += step.len();
        for &v in step {
            *total_spikes += v as usize;
        }
    }
}

fn apply_lif_repeated_input(
    static_current: &[f32],
    time_steps: usize,
    leak: f32,
    theta: f32,
) -> Vec<Vec<u8>> {
    let n = static_current.len();
    let mut mem = vec![0.0f32; n];
    let mut out = Vec::with_capacity(time_steps);

    for _ in 0..time_steps {
        let mut step_spikes = vec![0u8; n];
        for i in 0..n {
            let v = mem[i] * leak + static_current[i];
            if v >= theta {
                step_spikes[i] = 1;
                mem[i] = v - theta;
            } else {
                mem[i] = v;
            }
        }
        out.push(step_spikes);
    }
    out
}

fn apply_lif_sequence(currents: &[Vec<f32>], leak: f32, theta: f32) -> Vec<Vec<u8>> {
    if currents.is_empty() {
        return Vec::new();
    }
    let n = currents[0].len();
    let mut mem = vec![0.0f32; n];
    let mut out = Vec::with_capacity(currents.len());

    for cur in currents {
        let mut step_spikes = vec![0u8; n];
        for i in 0..n {
            let v = mem[i] * leak + cur[i];
            if v >= theta {
                step_spikes[i] = 1;
                mem[i] = v - theta;
            } else {
                mem[i] = v;
            }
        }
        out.push(step_spikes);
    }
    out
}

fn conv2d_continuous(conv: &FoldedConv2d, input: &[f32], in_h: usize, in_w: usize) -> (Vec<f32>, usize, usize) {
    let out_h = (in_h + 2 * conv.pad - conv.kh) / conv.stride_h + 1;
    let out_w = (in_w + 2 * conv.pad - conv.kw) / conv.stride_w + 1;
    let mut out = vec![0.0f32; conv.out_c * out_h * out_w];

    for oc in 0..conv.out_c {
        let b = conv.bias[oc];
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
                                let px = input[row_in + ix as usize];
                                if px != 0.0 {
                                    acc += px * conv.weight[w_row + kx as usize];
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

/// 이벤트 구동 스파이크 컨볼루션: 활성 시냅스(inp != 0)만 스캐터 가산 (곱셈 0회, `u8` 캐시 친화) + LIF 적용
fn conv2d_spiking_sequence(
    conv: &FoldedConv2d,
    seq_in: &[Vec<u8>],
    in_h: usize,
    in_w: usize,
    time_steps: usize,
    leak: f32,
) -> (Vec<Vec<u8>>, usize, usize) {
    let out_h = (in_h + 2 * conv.pad - conv.kh) / conv.stride_h + 1;
    let out_w = (in_w + 2 * conv.pad - conv.kw) / conv.stride_w + 1;
    let out_hw = out_h * out_w;
    let out_c = conv.out_c;
    let out_len = out_c * out_hw;
    let mut mem = vec![0.0f32; out_len];
    let mut seq_out = Vec::with_capacity(time_steps);

    for t in 0..time_steps {
        let inp = &seq_in[t];
        let mut cur_hwc = vec![0.0f32; out_hw * out_c];
        for cell in cur_hwc.chunks_exact_mut(out_c) {
            cell.copy_from_slice(&conv.bias);
        }

        // 활성 입력 스파이크(inp != 0)에 대해서만 연속 out_c 슬라이스에 가중치 가산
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
                            };
                            let ox = sx / conv.stride_w;
                            if ox >= out_w {
                                continue;
                            }
                            let w_off = w_ky_off + kx * out_c;
                            let w_slice = &conv.weight_scatter[w_off..w_off + out_c];
                            let dst_off = (out_y_off + ox) * out_c;
                            let dst = &mut cur_hwc[dst_off..dst_off + out_c];
                            for oc in 0..out_c {
                                dst[oc] += w_slice[oc];
                            }
                        }
                    }
                }
            }
        }

        let mut step_spikes = vec![0u8; out_len];
        for oy in 0..out_h {
            for ox in 0..out_w {
                let c_off = (oy * out_w + ox) * out_c;
                let cell = &cur_hwc[c_off..c_off + out_c];
                let spatial_idx = oy * out_w + ox;
                for oc in 0..out_c {
                    let idx = oc * out_hw + spatial_idx;
                    let v = mem[idx] * leak + cell[oc];
                    if v >= conv.lif_theta {
                        step_spikes[idx] = 1;
                        mem[idx] = v - conv.lif_theta;
                    } else {
                        mem[idx] = v;
                    }
                }
            }
        }
        seq_out.push(step_spikes);
    }

    (seq_out, out_h, out_w)
}

/// 이진 스파이크 입력에 대한 곱셈 없는 이벤트 구동 Linear 전류 계산 (제로 스파이크 즉시 스킵)
fn linear_spiking_sequence(lin: &FoldedLinear, seq_in: &[Vec<u8>], seq_len: usize) -> Vec<Vec<f32>> {
    let mut seq_out = Vec::with_capacity(seq_in.len());
    let out_d = lin.out_d;
    let in_d = lin.in_d;
    for inp in seq_in {
        let mut out = vec![0.0f32; seq_len * out_d];
        for l in 0..seq_len {
            let x_l = &inp[l * in_d..(l + 1) * in_d];
            let y_l = &mut out[l * out_d..(l + 1) * out_d];
            y_l.copy_from_slice(&lin.bias);
            for id in 0..in_d {
                if x_l[id] != 0 {
                    let w_row = &lin.weight_t[id * out_d..(id + 1) * out_d];
                    for od in 0..out_d {
                        y_l[od] += w_row[od];
                    }
                }
            }
        }
        seq_out.push(out);
    }
    seq_out
}

fn linear_continuous(lin: &FoldedLinear, inp: &[f32], seq_len: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; seq_len * lin.out_d];
    for l in 0..seq_len {
        let x_l = &inp[l * lin.in_d..(l + 1) * lin.in_d];
        let y_l = &mut out[l * lin.out_d..(l + 1) * lin.out_d];
        for od in 0..lin.out_d {
            let w_row = &lin.weight[od * lin.in_d..(od + 1) * lin.in_d];
            let mut acc = lin.bias[od];
            for id in 0..lin.in_d {
                let xv = x_l[id];
                if xv != 0.0 {
                    acc += xv * w_row[id];
                }
            }
            y_l[od] = acc;
        }
    }
    out
}

#[cfg(test)]
mod moe_tests {
    use super::*;

    fn header(version: u32) -> Vec<u8> {
        let mut bytes = b"SNOC".to_vec();
        for value in [version, 3u32, 4, 1, 1, 1, 2, 1, 1] {
            bytes.extend(value.to_le_bytes());
        }
        bytes.extend(0.75f32.to_le_bytes());
        bytes.extend(2.0f32.to_le_bytes());
        bytes
    }

    fn zeros(dst: &mut Vec<u8>, count: usize) {
        dst.resize(dst.len() + count * 4, 0);
    }

    fn stem(dst: &mut Vec<u8>) {
        // Each 1-channel 3x3 convolution: 9 weights + bias + threshold.
        zeros(dst, 3 * 11);
    }

    fn tail(dst: &mut Vec<u8>, output_bias: f32) {
        zeros(dst, 21 + (8 * 2 * 2 + 13 * 2 + 8) + 1 + 6);
        for bias in [0.0f32, output_bias, 0.0f32] { dst.extend(bias.to_le_bytes()); }
    }

    fn load(bytes: &[u8], label: &str) -> Result<SnnOcrModel, String> {
        let at = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        let path = std::env::temp_dir().join(format!("synapse-snoc-{label}-{}-{at}.snnbin", std::process::id()));
        std::fs::write(&path, bytes).unwrap();
        let result = SnnOcrModel::load_from_file(path.to_str().unwrap());
        std::fs::remove_file(path).unwrap();
        result
    }

    fn packed(expert: usize) -> Vec<u8> {
        let mut bytes = header(SNOC_VERSION_V4);
        stem(&mut bytes);
        for i in 0..SNOC_EXPERT_COUNT {
            zeros(&mut bytes, ROUTER_FEATURES);
            bytes.extend((if i == expert { 1.0f32 } else { 0.0 }).to_le_bytes());
        }
        for i in 0..SNOC_EXPERT_COUNT {
            bytes.extend(0.75f32.to_le_bytes());
            tail(&mut bytes, (i + 1) as f32);
        }
        bytes
    }

    #[test]
    fn features_are_temporal_then_quadrants_and_ties_choose_print() {
        let spikes = vec![vec![1, 0, 0, 0], vec![1, 1, 0, 0], vec![0, 0, 1, 1], vec![0, 0, 0, 0]];
        let features = spike_router_features(&spikes, 2, 2);
        assert_eq!(features, [0.25, 0.5, 0.5, 0.0, 0.5, 0.25, 0.25, 0.25]);
        let mut router = [[0.0; ROUTER_WIDTH]; SNOC_EXPERT_COUNT];
        assert_eq!(route_top_one(&router, features), 0);
        router[2][4] = 1.0;
        assert_eq!(route_top_one(&router, features), 2);
    }

    #[test]
    fn v4_uses_selected_ctc_head_and_matches_v3_for_print() {
        let mut bytes = header(SNOC_VERSION_V3);
        stem(&mut bytes);
        tail(&mut bytes, 1.0);
        let v3 = load(&bytes, "legacy-test").unwrap();
        assert_eq!(v3.expert_count(), 1);
        let input = vec![0.0; 32 * 8];
        let v4 = load(&packed(0), "print-test").unwrap();
        assert_eq!(v4.expert_count(), 4);
        assert_eq!(v4.forward_logits(&input, 32, 8), v3.forward_logits(&input, 32, 8));
        for id in 1..SNOC_EXPERT_COUNT {
            let model = load(&packed(id), "route-test").unwrap();
            let route = model.forward_routed_features_with_steps(&input, 32, 8, 2);
            assert_eq!(route.expert_id, id);
            let (logits, _, _) = model.forward_logits_with_steps(&input, 32, 8, 2);
            assert!(!logits.is_empty());
            assert_eq!(logits[1], (id + 1) as f32);
        }
    }

    #[test]
    fn v4_rejects_truncated_files_and_nonfinite_router_weights() {
        let mut bytes = packed(1);
        bytes.pop();
        assert!(load(&bytes, "bad-size-test").unwrap_err().contains("파일 길이"));
        let mut bytes = packed(1);
        let offset = 48 + 3 * 11 * 4;
        bytes[offset..offset + 4].copy_from_slice(&f32::NAN.to_le_bytes());
        assert!(load(&bytes, "bad-router-test").unwrap_err().contains("게이트"));
    }
}
