//! Phase 2: 순수 Rust CPU 2D Spiking 텍스트 라인 검출기 (snn_2d_detector.rs / .snndet)
//! - ONNX DBNet (`det.onnx` 4.8MB / `det_server.onnx` 88.1MB)을 대체하기 위한 경량 V1-LIF 2D 검출 모듈
//! - `.snndet` 학습 가중치가 있으면 학습된 LIF 커널로 추론하고, 가중치 없이도 결정론적 V1 에지+LIF 적분으로
//!   기울어지거나 배경 노이즈가 있는 페이지에서 텍스트 바운딩 박스를 직접 검출합니다.

use std::env;
use std::fs::File;
use std::io::Read;
use std::path::Path;
use std::sync::OnceLock;

pub const SNDET_MAGIC: &[u8; 4] = b"SNDT";
pub const SNDET_VERSION: u32 = 1;

#[derive(Debug, Clone, Copy)]
pub struct DetectedLineBox {
    pub x: usize,
    pub y: usize,
    pub width: usize,
    pub height: usize,
    pub spike_density: f32,
}

#[derive(Debug, Clone)]
pub struct Snn2DDetectorWeights {
    pub grid_stride: usize,
    pub lif_steps: usize,
    pub leak: f32,
    pub theta: f32,
    pub filter_weights: Vec<f32>, // [num_filters * 9]
    pub readout_weights: Vec<f32>, // [num_filters]
    pub readout_bias: f32,
}

impl Snn2DDetectorWeights {
    pub fn load_from_file(path: &str) -> Result<Self, String> {
        let mut f = File::open(path).map_err(|e| format!(".snndet 열기 실패: {e}"))?;
        let mut buf = Vec::new();
        f.read_to_end(&mut buf)
            .map_err(|e| format!(".snndet 읽기 실패: {e}"))?;
        Self::from_bytes(&buf)
    }

    pub fn from_bytes(buf: &[u8]) -> Result<Self, String> {
        if buf.len() < 32 || &buf[0..4] != SNDET_MAGIC {
            return Err("유효한 .snndet(SNDT) 헤더가 아닙니다.".to_string());
        }
        let rd_u32 = |off: usize| -> u32 {
            u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
        };
        let rd_f32 = |off: usize| -> f32 { f32::from_bits(rd_u32(off)) };

        let version = rd_u32(4);
        if version != SNDET_VERSION {
            return Err(format!("지원하지 않는 .snndet 버전: {version}"));
        }
        let grid_stride = (rd_u32(8) as usize).max(2);
        let lif_steps = (rd_u32(12) as usize).clamp(1, 8);
        let num_filters = rd_u32(16) as usize;
        let leak = rd_f32(20);
        let theta = rd_f32(24);
        let readout_bias = rd_f32(28);

        let expected = 32 + (num_filters * 9 + num_filters) * 4;
        if buf.len() < expected {
            return Err(format!(".snndet 바이트 부족: 필요 {expected}B, 실제 {}B", buf.len()));
        }

        let mut pos = 32;
        let mut filter_weights = Vec::with_capacity(num_filters * 9);
        for _ in 0..(num_filters * 9) {
            filter_weights.push(rd_f32(pos));
            pos += 4;
        }
        let mut readout_weights = Vec::with_capacity(num_filters);
        for _ in 0..num_filters {
            readout_weights.push(rd_f32(pos));
            pos += 4;
        }

        Ok(Self {
            grid_stride,
            lif_steps,
            leak,
            theta,
            filter_weights,
            readout_weights,
            readout_bias,
        })
    }

    /// 학습 전에도 바로 사용할 수 있는 결정론적 V1 수평/수직/대각 에지 LIF 프리셋
    pub fn default_v1_preset() -> Self {
        let filters: Vec<f32> = vec![
            // 수평 획
            -1.0, -1.0, -1.0, 2.0, 2.0, 2.0, -1.0, -1.0, -1.0,
            // 수직 획
            -1.0, 2.0, -1.0, -1.0, 2.0, -1.0, -1.0, 2.0, -1.0,
            // 중심-주변(DoG) 고대비 잉크 검출
            -0.5, -1.0, -0.5, -1.0, 6.0, -1.0, -0.5, -1.0, -0.5,
            // 대각 획
            2.0, -1.0, -1.0, -1.0, 2.0, -1.0, -1.0, -1.0, 2.0,
        ];
        Self {
            grid_stride: 4,
            lif_steps: 4,
            leak: 0.72,
            theta: 0.85,
            filter_weights: filters,
            readout_weights: vec![0.30, 0.35, 0.45, 0.25],
            readout_bias: -0.15,
        }
    }

    /// 학습된 `synapse_v1_det.snndet` 가중치가 있으면 캐시 로드하고, 없으면 기본 V1 프리셋을 반환
    pub fn load_default_cached() -> &'static Self {
        static DET_CACHE: OnceLock<Snn2DDetectorWeights> = OnceLock::new();
        DET_CACHE.get_or_init(|| {
            if let Ok(env_p) = env::var("SYNAPSE_SNN_DET_WEIGHTS") {
                if Path::new(&env_p).exists() {
                    if let Ok(w) = Self::load_from_file(&env_p) {
                        return w;
                    }
                }
            }
            for cand in [
                "native-ocr/weights/synapse_v1_det.snndet",
                "weights/synapse_v1_det.snndet",
                "../native-ocr/weights/synapse_v1_det.snndet",
                "D:/synapse/optic/native-ocr/weights/synapse_v1_det.snndet",
            ] {
                if Path::new(cand).exists() {
                    if let Ok(w) = Self::load_from_file(cand) {
                        return w;
                    }
                }
            }
            Self::default_v1_preset()
        })
    }
}

/// 그레이스케일 페이지 이미지에서 V1-LIF 2D 스파이크 맵을 생성하고 연결 영역(행/블록)을 추출합니다.
pub fn detect_text_lines_snn_2d(
    pixels: &[u8],
    width: usize,
    height: usize,
    weights: Option<&Snn2DDetectorWeights>,
) -> Vec<DetectedLineBox> {
    if width < 8 || height < 8 || pixels.len() < width * height {
        return Vec::new();
    }
    let default_w;
    let w = match weights {
        Some(custom) => custom,
        None => {
            default_w = Snn2DDetectorWeights::default_v1_preset();
            &default_w
        }
    };

    let stride = w.grid_stride.max(2);
    let gw = (width + stride - 1) / stride;
    let gh = (height + stride - 1) / stride;
    let num_filters = w.readout_weights.len();
    let mut spike_grid = vec![0.0f32; gw * gh];

    // 1) 다운샘플 그리드 상에서 3x3 V1 필터 + T-step LIF 막전위 적분
    for gy in 0..gh {
        let cy = (gy * stride + stride / 2).clamp(1, height - 2);
        for gx in 0..gw {
            let cx = (gx * stride + stride / 2).clamp(1, width - 2);
            let mut patch = [0.0f32; 9];
            let mut p_idx = 0;
            for dy in [-1isize, 0, 1] {
                let row = ((cy as isize + dy) as usize) * width;
                for dx in [-1isize, 0, 1] {
                    let col = (cx as isize + dx) as usize;
                    patch[p_idx] = (255.0 - pixels[row + col] as f32) / 255.0;
                    p_idx += 1;
                }
            }

            let mut drive = w.readout_bias;
            for f in 0..num_filters {
                let base = f * 9;
                let mut conv = 0.0f32;
                for k in 0..9 {
                    conv += patch[k] * w.filter_weights[base + k];
                }
                drive += conv.abs() * w.readout_weights[f];
            }

            let mut v = 0.0f32;
            let mut spikes = 0.0f32;
            for _ in 0..w.lif_steps {
                v = v * w.leak + drive;
                if v >= w.theta {
                    spikes += 1.0;
                    v -= w.theta;
                }
            }
            spike_grid[gy * gw + gx] = spikes / (w.lif_steps as f32);
        }
    }

    // 2) 수평 팽창(글자 간 공백 연결) 후 행 투영 기반 텍스트 라인 바운딩 박스 추출
    let mut active_mask = vec![false; gw * gh];
    for gy in 0..gh {
        for gx in 0..gw {
            if spike_grid[gy * gw + gx] >= 0.25 {
                let x0 = gx.saturating_sub(2);
                let x1 = (gx + 2).min(gw - 1);
                for x in x0..=x1 {
                    active_mask[gy * gw + x] = true;
                }
            }
        }
    }

    let mut boxes = Vec::new();
    let mut gy = 0;
    while gy < gh {
        let mut row_active = 0usize;
        for gx in 0..gw {
            if active_mask[gy * gw + gx] {
                row_active += 1;
            }
        }
        if row_active < 2 {
            gy += 1;
            continue;
        }
        let y_start = gy;
        while gy < gh {
            let mut cnt = 0usize;
            for gx in 0..gw {
                if active_mask[gy * gw + gx] {
                    cnt += 1;
                }
            }
            if cnt < 2 {
                break;
            }
            gy += 1;
        }
        let y_end = gy;

        let mut min_x = gw;
        let mut max_x = 0usize;
        let mut spike_sum = 0.0f32;
        let mut cells = 0usize;
        for ry in y_start..y_end {
            for rx in 0..gw {
                if active_mask[ry * gw + rx] {
                    min_x = min_x.min(rx);
                    max_x = max_x.max(rx);
                    spike_sum += spike_grid[ry * gw + rx];
                    cells += 1;
                }
            }
        }
        if max_x >= min_x && cells > 0 {
            let px = min_x * stride;
            let py = y_start * stride;
            let pw = ((max_x - min_x + 1) * stride).min(width - px);
            let ph = ((y_end - y_start) * stride).min(height - py);
            if pw >= 8 && ph >= 6 {
                boxes.push(DetectedLineBox {
                    x: px,
                    y: py,
                    width: pw,
                    height: ph,
                    spike_density: spike_sum / (cells as f32),
                });
            }
        }
    }

    boxes
}

// ============================================================================
// SNDet v2 (`SND2`) — 100% Zero-FP32 순수 정수 4채널 2D 스파이킹 문서 검출기
// - 채널 0: 텍스트 글줄 핵 (line core)
// - 채널 1: 표 격자/경계 (table grid)
// - 채널 2: 머리글·바닥글 크롬 (header/footer chrome)
// - 채널 3: 제목·섹션 헤더 (heading)
// ============================================================================

pub const SND2_MAGIC: &[u8; 4] = b"SND2";
pub const SND2_VERSION: u32 = 1;
const SND2_MAX_DIRECT_DIM: usize = 1400;

#[derive(Debug, Clone)]
struct PureIntLayer {
    w_i8: Vec<i8>,
    bias_i32: Vec<i32>,
    theta_i32: Vec<i32>,
}

/// 100% 순수 정수(FP32 = 0B) 4채널 2D 스파이킹 검출기 (`synapse_det_v2_int8.snndet2`)
#[derive(Debug, Clone)]
pub struct PureIntSnd2Detector {
    pub stride: usize,
    pub stem_c: usize,
    pub h1: usize,
    pub h2: usize,
    pub out_c: usize,
    pub steps: usize,
    conv1: PureIntLayer,
    conv2_dilated: PureIntLayer,
    readout: PureIntLayer,
}

#[derive(Debug, Clone)]
pub struct Snd2MaskGrid {
    pub gh: usize,
    pub gw: usize,
    pub eff_stride: usize,
    /// `[gh * gw * 4]`, 0 또는 1 이진 마스크 (`[line, table, chrome, heading]`)
    pub masks: Vec<u8>,
}

#[derive(Debug, Clone, Copy)]
pub struct Snd2LineBox {
    pub x: usize,
    pub y: usize,
    pub width: usize,
    pub height: usize,
    pub spike_density_q12: u16,
    pub is_heading: bool,
    pub is_chrome: bool,
    pub is_table: bool,
}

/// 비트 시프트 다중 시정수 누설: 짝수 채널은 빠른 감쇠(`v >> 1`), 홀수 채널은 느린 감쇠(`v - (v >> 3)`)
#[inline(always)]
fn snd2_multi_leak_shift(v: i32, ch: usize) -> i32 {
    if (ch & 1) == 0 {
        v >> 1
    } else {
        v - (v >> 3)
    }
}

impl PureIntSnd2Detector {
    pub fn load_from_file(path: &str) -> Result<Self, String> {
        let mut f = File::open(path).map_err(|e| format!("SND2 가중치 열기 실패({path}): {e}"))?;
        let mut buf = Vec::new();
        f.read_to_end(&mut buf)
            .map_err(|e| format!("SND2 가중치 읽기 실패({path}): {e}"))?;
        Self::from_bytes(&buf)
    }

    pub fn from_bytes(buf: &[u8]) -> Result<Self, String> {
        if buf.len() < 32 || &buf[0..4] != SND2_MAGIC {
            return Err("유효한 SND2 매직 헤더가 아닙니다.".to_string());
        }
        let rd_u32 = |off: usize| -> u32 {
            u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
        };
        let version = rd_u32(4);
        if version != SND2_VERSION {
            return Err(format!("지원하지 않는 SND2 버전입니다: {version}"));
        }
        let stride = (rd_u32(8) as usize).max(2);
        let stem_c = rd_u32(12) as usize;
        let h1 = rd_u32(16) as usize;
        let h2 = rd_u32(20) as usize;
        let out_c = rd_u32(24) as usize;
        let steps = (rd_u32(28) as usize).clamp(1, 8);
        if stem_c != 8 || out_c != 4 {
            return Err(format!("지원하지 않는 SND2 채널 구성: stem={stem_c}, out={out_c}"));
        }

        let mut pos = 32usize;
        let read_layer = |p: &mut usize, rows: usize, cols: usize| -> Result<PureIntLayer, String> {
            let w_len = rows.saturating_mul(cols);
            let need = w_len.saturating_add(rows.saturating_mul(8));
            if *p + need > buf.len() {
                return Err("SND2 바이너리 크기가 레이어 사양보다 작습니다.".to_string());
            }
            let w_i8: Vec<i8> = buf[*p..*p + w_len].iter().map(|&b| b as i8).collect();
            *p += w_len;
            let mut bias_i32 = Vec::with_capacity(rows);
            for _ in 0..rows {
                bias_i32.push(i32::from_le_bytes([
                    buf[*p],
                    buf[*p + 1],
                    buf[*p + 2],
                    buf[*p + 3],
                ]));
                *p += 4;
            }
            let mut theta_i32 = Vec::with_capacity(rows);
            for _ in 0..rows {
                theta_i32.push(i32::from_le_bytes([
                    buf[*p],
                    buf[*p + 1],
                    buf[*p + 2],
                    buf[*p + 3],
                ]));
                *p += 4;
            }
            Ok(PureIntLayer {
                w_i8,
                bias_i32,
                theta_i32,
            })
        };

        let conv1 = read_layer(&mut pos, h1, stem_c * 9)?;
        let conv2_dilated = read_layer(&mut pos, h2, h1 * 9)?;
        let readout = read_layer(&mut pos, out_c, stem_c + h1 + h2)?;

        Ok(Self {
            stride,
            stem_c,
            h1,
            h2,
            out_c,
            steps,
            conv1,
            conv2_dilated,
            readout,
        })
    }

    /// 학습된 `synapse_det_v2_int8.snndet2`를 프로세스 전역 캐시로 로드
    pub fn load_default_cached() -> Option<&'static Self> {
        static SND2_CACHE: OnceLock<Option<PureIntSnd2Detector>> = OnceLock::new();
        SND2_CACHE
            .get_or_init(|| {
                if let Ok(env_p) = env::var("SYNAPSE_SNN_DET2_WEIGHTS") {
                    if Path::new(&env_p).exists() {
                        if let Ok(m) = Self::load_from_file(&env_p) {
                            return Some(m);
                        }
                    }
                }
                for cand in [
                    "native-ocr/weights/synapse_det_v2_int8.snndet2",
                    "weights/synapse_det_v2_int8.snndet2",
                    "../native-ocr/weights/synapse_det_v2_int8.snndet2",
                    "D:/synapse/optic/native-ocr/weights/synapse_det_v2_int8.snndet2",
                ] {
                    if Path::new(cand).exists() {
                        if let Ok(m) = Self::load_from_file(cand) {
                            return Some(m);
                        }
                    }
                }
                None
            })
            .as_ref()
    }

    /// 정수 2x 다운샘플링 (초고해상도 페이지에서 추론 속도 4배 향상, FP32 0회)
    fn downsample_2x_int(pixels: &[u8], width: usize, height: usize) -> (Vec<u8>, usize, usize) {
        let nw = width >> 1;
        let nh = height >> 1;
        let mut out = vec![255u8; nw * nh];
        for y in 0..nh {
            let r0 = (y << 1) * width;
            let r1 = r0 + width;
            for x in 0..nw {
                let x0 = x << 1;
                // 최소 밝기(어두운 획 보존) + 평균 혼합으로 얇은 글씨 손실 방지
                let p00 = pixels[r0 + x0] as u16;
                let p01 = pixels[r0 + x0 + 1] as u16;
                let p10 = pixels[r1 + x0] as u16;
                let p11 = pixels[r1 + x0 + 1] as u16;
                let min_p = p00.min(p01).min(p10).min(p11);
                let avg_p = (p00 + p01 + p10 + p11) >> 2;
                out[y * nw + x] = ((min_p + avg_p) >> 1) as u8;
            }
        }
        (out, nw, nh)
    }

    /// `det2d_trainer.rs`와 비트 동일하게 8채널 V1 순수 정수 스템 특징 추출
    fn extract_v1_stem_grid(&self, pixels: &[u8], width: usize, height: usize) -> (Vec<u8>, usize, usize) {
        let stride = self.stride;
        let gh = height / stride;
        let gw = width / stride;
        if gh == 0 || gw == 0 || pixels.len() < width.saturating_mul(height) {
            return (Vec::new(), 0, 0);
        }

        let c_vals = [
            pixels[0],
            pixels[width - 1],
            pixels[(height - 1) * width],
            pixels[(height - 1) * width + width - 1],
        ];
        let bg = (*c_vals.iter().max().unwrap_or(&245)).max(120) as i32;

        let mut stem = vec![0u8; gh * gw * self.stem_c];
        let gh_denom = gh.max(1);

        for gy in 0..gh {
            let y0 = gy * stride;
            let top_cue = if gy * 100 < gh_denom * 12 {
                (((gh_denom * 12 - gy * 100) * 32) / (gh_denom * 12).max(1)) as u8
            } else {
                0
            };
            let inv_gy = gh - 1 - gy;
            let bot_cue = if inv_gy * 100 < gh_denom * 12 {
                (((gh_denom * 12 - inv_gy * 100) * 32) / (gh_denom * 12).max(1)) as u8
            } else {
                0
            };

            for gx in 0..gw {
                let x0 = gx * stride;
                let mut sum_ink = 0i32;
                let mut max_ink = 0i32;
                let mut h_grad = 0i32;
                let mut v_grad = 0i32;
                let mut full_row_hits = 0i32;
                let mut full_col_hits = 0i32;

                let mut patch = [[0i32; 4]; 4];
                for dy in 0..4 {
                    let py = (y0 + dy).min(height - 1);
                    let row = &pixels[py * width + x0..py * width + (x0 + 4).min(width)];
                    let mut row_dark = 0;
                    for dx in 0..row.len() {
                        let ink = (bg - (row[dx] as i32)).clamp(0, 255);
                        patch[dy][dx] = ink;
                        sum_ink += ink;
                        if ink > max_ink {
                            max_ink = ink;
                        }
                        if ink >= 40 {
                            row_dark += 1;
                        }
                    }
                    if row_dark == 4 {
                        full_row_hits += 16;
                    }
                }

                for dx in 0..4 {
                    let mut col_dark = 0;
                    for dy in 0..4 {
                        if patch[dy][dx] >= 40 {
                            col_dark += 1;
                        }
                        if dy + 1 < 4 {
                            h_grad += (patch[dy + 1][dx] - patch[dy][dx]).abs();
                        }
                        if dx + 1 < 4 {
                            v_grad += (patch[dy][dx + 1] - patch[dy][dx]).abs();
                        }
                    }
                    if col_dark == 4 {
                        full_col_hits += 16;
                    }
                }

                let dst = &mut stem[(gy * gw + gx) * self.stem_c..(gy * gw + gx + 1) * self.stem_c];
                dst[0] = ((sum_ink >> 6).clamp(0, 64)) as u8;
                dst[1] = ((max_ink >> 2).clamp(0, 64)) as u8;
                dst[2] = ((h_grad >> 5).clamp(0, 64)) as u8;
                dst[3] = ((v_grad >> 5).clamp(0, 64)) as u8;
                dst[4] = full_row_hits.clamp(0, 64) as u8;
                dst[5] = full_col_hits.clamp(0, 64) as u8;
                dst[6] = top_cue;
                dst[7] = bot_cue;
            }
        }
        (stem, gh, gw)
    }

    /// 100% 순수 정수 4채널 2D 스파이킹 마스크 추론 (`FP32 = 0회`)
    pub fn infer_masks(&self, pixels: &[u8], width: usize, height: usize) -> Snd2MaskGrid {
        if width < 16 || height < 16 || pixels.len() < width.saturating_mul(height) {
            return Snd2MaskGrid {
                gh: 0,
                gw: 0,
                eff_stride: self.stride,
                masks: Vec::new(),
            };
        }

        let ds_buf;
        let (work_px, work_w, work_h, scale) = if width > SND2_MAX_DIRECT_DIM || height > SND2_MAX_DIRECT_DIM {
            let (b, nw, nh) = Self::downsample_2x_int(pixels, width, height);
            ds_buf = b;
            (ds_buf.as_slice(), nw, nh, 2usize)
        } else {
            (pixels, width, height, 1usize)
        };

        let (stem_u8, gh, gw) = self.extract_v1_stem_grid(work_px, work_w, work_h);
        let cells = gh * gw;
        if cells == 0 {
            return Snd2MaskGrid {
                gh: 0,
                gw: 0,
                eff_stride: self.stride * scale,
                masks: Vec::new(),
            };
        }

        let stem_c = self.stem_c;
        let h1 = self.h1;
        let h2 = self.h2;
        let out_c = self.out_c;
        let skip_dim = stem_c + h1 + h2;

        // 1) Conv1 정적 전류 계산
        let mut cur1 = vec![0i32; cells * h1];
        for gy in 0..gh {
            for gx in 0..gw {
                let dst = &mut cur1[(gy * gw + gx) * h1..(gy * gw + gx + 1) * h1];
                dst.copy_from_slice(&self.conv1.bias_i32);
                for ky in 0..3isize {
                    let iy = gy as isize + ky - 1;
                    if iy < 0 || iy >= gh as isize {
                        continue;
                    }
                    for kx in 0..3isize {
                        let ix = gx as isize + kx - 1;
                        if ix < 0 || ix >= gw as isize {
                            continue;
                        }
                        let s_cell = &stem_u8[((iy as usize) * gw + (ix as usize)) * stem_c
                            ..((iy as usize) * gw + (ix as usize) + 1) * stem_c];
                        let k_idx = ((ky as usize) * 3 + (kx as usize)) * stem_c;
                        for ic in 0..stem_c {
                            let xv = s_cell[ic] as i32;
                            if xv == 0 {
                                continue;
                            }
                            let col = k_idx + ic;
                            for oc in 0..h1 {
                                dst[oc] += xv * (self.conv1.w_i8[oc * (stem_c * 9) + col] as i32);
                            }
                        }
                    }
                }
            }
        }

        // Layer 1 LIF 적분 + Layer 2 Dilated(d=2) Conv-LIF 적분
        let mut mem1 = vec![0i32; cells * h1];
        let mut mem2 = vec![0i32; cells * h2];
        let mut s1_sum = vec![0u8; cells * h1];
        let mut s2_sum = vec![0u8; cells * h2];
        let mut spk1 = vec![0u8; cells * h1];
        let mut cur2 = vec![0i32; cells * h2];

        for _ in 0..self.steps {
            spk1.fill(0);
            for idx_cell in 0..cells {
                let base = idx_cell * h1;
                for oc in 0..h1 {
                    let i = base + oc;
                    let v = snd2_multi_leak_shift(mem1[i], oc).saturating_add(cur1[i]);
                    let th = self.conv1.theta_i32[oc];
                    if v >= th {
                        spk1[i] = 1;
                        s1_sum[i] = s1_sum[i].saturating_add(4);
                        mem1[i] = v - th;
                    } else {
                        mem1[i] = v;
                    }
                }
            }

            for cell in cur2.chunks_exact_mut(h2) {
                cell.copy_from_slice(&self.conv2_dilated.bias_i32);
            }
            for gy in 0..gh {
                for gx in 0..gw {
                    let src_cell = &spk1[(gy * gw + gx) * h1..(gy * gw + gx + 1) * h1];
                    if src_cell.iter().all(|&b| b == 0) {
                        continue;
                    }
                    for ky in 0..3isize {
                        let oy_i = gy as isize - (ky - 1) * 2;
                        if oy_i < 0 || oy_i >= gh as isize {
                            continue;
                        }
                        for kx in 0..3isize {
                            let ox_i = gx as isize - (kx - 1) * 2;
                            if ox_i < 0 || ox_i >= gw as isize {
                                continue;
                            }
                            let dst = &mut cur2[((oy_i as usize) * gw + (ox_i as usize)) * h2
                                ..((oy_i as usize) * gw + (ox_i as usize) + 1) * h2];
                            let k_base = ((ky as usize) * 3 + (kx as usize)) * h1;
                            for ic in 0..h1 {
                                if src_cell[ic] != 0 {
                                    let col = k_base + ic;
                                    for oc in 0..h2 {
                                        dst[oc] += self.conv2_dilated.w_i8[oc * (h1 * 9) + col] as i32;
                                    }
                                }
                            }
                        }
                    }
                }
            }

            for idx_cell in 0..cells {
                let base = idx_cell * h2;
                for oc in 0..h2 {
                    let i = base + oc;
                    let v = snd2_multi_leak_shift(mem2[i], oc).saturating_add(cur2[i]);
                    let th = self.conv2_dilated.theta_i32[oc];
                    if v >= th {
                        s2_sum[i] = s2_sum[i].saturating_add(4);
                        mem2[i] = v - th;
                    } else {
                        mem2[i] = v;
                    }
                }
            }
        }

        // 3) Skip Concat (`[stem>>2, s1_sum, s2_sum]`) -> Readout 4ch 이진 마스크
        let mut masks = vec![0u8; cells * out_c];
        let mut feat = vec![0u8; skip_dim];
        for idx_cell in 0..cells {
            let st_src = &stem_u8[idx_cell * stem_c..(idx_cell + 1) * stem_c];
            for c in 0..stem_c {
                feat[c] = st_src[c] >> 2;
            }
            feat[stem_c..stem_c + h1].copy_from_slice(&s1_sum[idx_cell * h1..(idx_cell + 1) * h1]);
            feat[stem_c + h1..skip_dim]
                .copy_from_slice(&s2_sum[idx_cell * h2..(idx_cell + 1) * h2]);

            let out = &mut masks[idx_cell * out_c..(idx_cell + 1) * out_c];
            for od in 0..out_c {
                let w_row = &self.readout.w_i8[od * skip_dim..(od + 1) * skip_dim];
                let mut acc = self.readout.bias_i32[od];
                for id in 0..skip_dim {
                    acc = acc.saturating_add((feat[id] as i32) * (w_row[id] as i32));
                }
                out[od] = u8::from(acc > 0);
            }
        }

        Snd2MaskGrid {
            gh,
            gw,
            eff_stride: self.stride * scale,
            masks,
        }
    }

    /// 4채널 마스크에서 수평 팽창 + 4-연결 컴포넌트(BFS)로 개별 텍스트 라인 박스(제목/크롬/표 속성 포함) 추출
    pub fn extract_line_boxes_from_grid(
        grid: &Snd2MaskGrid,
        width: usize,
        height: usize,
    ) -> Vec<Snd2LineBox> {
        let gh = grid.gh;
        let gw = grid.gw;
        if gh == 0 || gw == 0 {
            return Vec::new();
        }
        let stride = grid.eff_stride;

        // 채널 0(글줄 핵) 수평 2셀 팽창으로 단어 간 공백 연결 (수직 팽창 금지 -> 줄 붙음 방지)
        let mut dilated = vec![false; gh * gw];
        for gy in 0..gh {
            for gx in 0..gw {
                let idx = (gy * gw + gx) * 4;
                if grid.masks[idx] != 0 || grid.masks[idx + 3] != 0 {
                    let x0 = gx.saturating_sub(2);
                    let x1 = (gx + 2).min(gw - 1);
                    for x in x0..=x1 {
                        dilated[gy * gw + x] = true;
                    }
                }
            }
        }

        let mut visited = vec![false; gh * gw];
        let mut queue = Vec::with_capacity(256);
        let mut boxes = Vec::new();

        for sy in 0..gh {
            for sx in 0..gw {
                let start = sy * gw + sx;
                if !dilated[start] || visited[start] {
                    continue;
                }
                visited[start] = true;
                queue.clear();
                queue.push((sy, sx));
                let mut q_head = 0usize;

                let mut min_x = sx;
                let mut max_x = sx;
                let mut min_y = sy;
                let mut max_y = sy;
                let mut core_cnt = 0usize;
                let mut table_cnt = 0usize;
                let mut chrome_cnt = 0usize;
                let mut heading_cnt = 0usize;
                let mut comp_cells = 0usize;

                while q_head < queue.len() {
                    let (cy, cx) = queue[q_head];
                    q_head += 1;
                    comp_cells += 1;
                    min_x = min_x.min(cx);
                    max_x = max_x.max(cx);
                    min_y = min_y.min(cy);
                    max_y = max_y.max(cy);

                    let mbase = (cy * gw + cx) * 4;
                    if grid.masks[mbase] != 0 {
                        core_cnt += 1;
                    }
                    if grid.masks[mbase + 1] != 0 {
                        table_cnt += 1;
                    }
                    if grid.masks[mbase + 2] != 0 {
                        chrome_cnt += 1;
                    }
                    if grid.masks[mbase + 3] != 0 {
                        heading_cnt += 1;
                    }

                    // 4-연결 이웃 탐색
                    const DIRS: [(isize, isize); 4] = [(-1, 0), (1, 0), (0, -1), (0, 1)];
                    for (dy, dx) in DIRS {
                        let ny = cy as isize + dy;
                        let nx = cx as isize + dx;
                        if ny >= 0 && ny < gh as isize && nx >= 0 && nx < gw as isize {
                            let ni = (ny as usize) * gw + (nx as usize);
                            if dilated[ni] && !visited[ni] {
                                visited[ni] = true;
                                queue.push((ny as usize, nx as usize));
                            }
                        }
                    }
                }

                if core_cnt + heading_cnt < 2 {
                    continue;
                }
                let px = min_x * stride;
                let py = min_y * stride;
                let pw = ((max_x - min_x + 1) * stride).min(width.saturating_sub(px));
                let ph = ((max_y - min_y + 1) * stride).min(height.saturating_sub(py));
                if pw < 10 || ph < 6 {
                    continue;
                }

                let density_q12 = (((core_cnt + heading_cnt) * 4096) / comp_cells.max(1)).min(4096) as u16;
                let top_or_bot = (py * 100 < height * 10) || ((py + ph) * 100 > height * 90);
                let is_chrome = top_or_bot && (chrome_cnt * 10 >= comp_cells * 4);
                let is_heading = heading_cnt * 100 >= (core_cnt + heading_cnt).max(1) * 35;
                let is_table = table_cnt * 10 >= comp_cells * 5;

                boxes.push(Snd2LineBox {
                    x: px,
                    y: py,
                    width: pw,
                    height: ph,
                    spike_density_q12: density_q12,
                    is_heading,
                    is_chrome,
                    is_table,
                });
            }
        }

        // 읽기 순서 정렬 (Y행 우선, 같은 행 밴드 내에서는 X좌->우)
        boxes.sort_by(|a, b| {
            let band_a = a.y / 12;
            let band_b = b.y / 12;
            band_a.cmp(&band_b).then_with(|| a.x.cmp(&b.x))
        });
        boxes
    }

    pub fn detect_lines(&self, pixels: &[u8], width: usize, height: usize) -> Vec<Snd2LineBox> {
        let grid = self.infer_masks(pixels, width, height);
        Self::extract_line_boxes_from_grid(&grid, width, height)
    }

    /// 기존 XY-Cut 블록 영역에 대해 SND2 마스크 기반 제목/크롬 비율 조회 (정수 Q12)
    pub fn classify_bbox_on_grid(
        grid: &Snd2MaskGrid,
        x: usize,
        y: usize,
        w: usize,
        h: usize,
        page_h: usize,
    ) -> (bool, bool) {
        if grid.gh == 0 || grid.gw == 0 || w == 0 || h == 0 {
            return (false, false);
        }
        let s = grid.eff_stride.max(1);
        let gx0 = (x / s).min(grid.gw - 1);
        let gx1 = ((x + w) / s).min(grid.gw - 1);
        let gy0 = (y / s).min(grid.gh - 1);
        let gy1 = ((y + h) / s).min(grid.gh - 1);
        let mut total = 0usize;
        let mut chrome = 0usize;
        let mut heading = 0usize;
        for gy in gy0..=gy1 {
            for gx in gx0..=gx1 {
                let m = (gy * grid.gw + gx) * 4;
                total += 1;
                if grid.masks[m + 2] != 0 {
                    chrome += 1;
                }
                if grid.masks[m + 3] != 0 {
                    heading += 1;
                }
            }
        }
        if total == 0 {
            return (false, false);
        }
        let is_heading = heading * 10 >= total * 4;
        let in_edge = (y * 100 < page_h * 9) || ((y + h) * 100 > page_h * 91);
        let is_chrome = in_edge && (chrome * 10 >= total * 4);
        (is_heading, is_chrome)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_snd2_pure_int_detector_loads_and_detects_synthetic_page() {
        let det = PureIntSnd2Detector::load_default_cached()
            .expect("synapse_det_v2_int8.snndet2 가중치가 로드되어야 합니다.");
        assert_eq!(det.stride, 4);
        assert_eq!(det.out_c, 4);

        // 흰 배경(255)에 어두운 텍스트 줄 2개 합성
        let w = 256usize;
        let h = 160usize;
        let mut img = vec![255u8; w * h];
        for y in 40..56 {
            for x in 24..200 {
                if (x / 4 + y / 3) % 2 == 0 {
                    img[y * w + x] = 20;
                }
            }
        }
        for y in 88..104 {
            for x in 24..180 {
                if (x / 3 + y / 2) % 2 == 0 {
                    img[y * w + x] = 25;
                }
            }
        }

        let boxes = det.detect_lines(&img, w, h);
        assert!(
            !boxes.is_empty(),
            "SND2 순수 정수 디텍터가 합성 텍스트 줄을 최소 1개 이상 검출해야 합니다."
        );
    }
}
