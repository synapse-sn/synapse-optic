//! Retina InkCoder: Coarse-to-Fine 대조도 + LIF 적분 기반 u64 비트팩 스파이크 인코더
use crate::config::{
    DEFAULT_LEAK, DEFAULT_THRESHOLD, RETINA_GRAD_WEIGHT, RETINA_INK_WEIGHT, RETINA_LOCAL_BG_MIN,
    RETINA_MIN_CONTRAST_DIFF, TILE_SIZE, TILE_U64_WORDS,
};

/// 망막 스파이크 인코딩 및 16x16 타일 희소화 통계 결과
#[derive(Debug, Clone)]
pub struct RetinaSpikeResult {
    pub width: usize,
    pub height: usize,
    pub time_steps: usize,
    /// 픽셀별 누적 발화 횟수 (0..=time_steps)
    pub spike_map: Vec<u8>,
    /// 타일별 u64 비트팩 마스크 (타일당 TILE_U64_WORDS개)
    pub tile_masks: Vec<u64>,
    pub tiles_x: usize,
    pub tiles_y: usize,
    pub total_tiles: usize,
    pub active_tiles: usize,
    pub skipped_tiles: usize,
    pub tile_sparsity: f32,
    pub pixel_sparsity: f32,
}

impl RetinaSpikeResult {
    /// 특정 타일 좌표(tx, ty)가 스파이크 1건 이상을 포함하는지 O(1) 조회
    #[inline]
    pub fn is_tile_active(&self, tx: usize, ty: usize) -> bool {
        if tx >= self.tiles_x || ty >= self.tiles_y {
            return false;
        }
        let base = (ty * self.tiles_x + tx) * TILE_U64_WORDS;
        let slice = &self.tile_masks[base..base + TILE_U64_WORDS];
        slice.iter().any(|&w| w != 0)
    }
}

/// 그레이스케일 문서 이미지를 다중 스텝 LIF 망막 모델로 인코딩하고 여백 타일을 프루닝합니다.
pub fn encode_retina_spikes(
    pixels: &[u8],
    width: usize,
    height: usize,
    time_steps: usize,
) -> RetinaSpikeResult {
    let steps = time_steps.max(1);
    let tiles_x = width.div_ceil(TILE_SIZE);
    let tiles_y = height.div_ceil(TILE_SIZE);
    let total_tiles = tiles_x * tiles_y;
    let total_pixels = width * height;

    if width == 0 || height == 0 || pixels.len() < total_pixels {
        return RetinaSpikeResult {
            width: 0,
            height: 0,
            time_steps: steps,
            spike_map: Vec::new(),
            tile_masks: Vec::new(),
            tiles_x: 0,
            tiles_y: 0,
            total_tiles: 0,
            active_tiles: 0,
            skipped_tiles: 0,
            tile_sparsity: 1.0,
            pixel_sparsity: 1.0,
        };
    }

    let mut spike_map = vec![0u8; total_pixels];
    let mut tile_masks = vec![0u64; total_tiles * TILE_U64_WORDS];
    let mut active_pixels = 0usize;

    // 1. 타일별 최대 밝기 및 3x3 인접 타일 기반 국소 배경 밝기 추정 (그림자/회색 스캔 용지 적응)
    let mut tile_max = vec![0u8; total_tiles];
    for ty in 0..tiles_y {
        let y0 = ty * TILE_SIZE;
        let y1 = (y0 + TILE_SIZE).min(height);
        for tx in 0..tiles_x {
            let x0 = tx * TILE_SIZE;
            let x1 = (x0 + TILE_SIZE).min(width);
            let mut tmax = 0u8;
            for y in y0..y1 {
                for &v in &pixels[y * width + x0..y * width + x1] {
                    if v > tmax {
                        tmax = v;
                    }
                }
            }
            tile_max[ty * tiles_x + tx] = tmax;
        }
    }

    let mut tile_bg = vec![RETINA_LOCAL_BG_MIN; total_tiles];
    for ty in 0..tiles_y {
        let ny0 = ty.saturating_sub(1);
        let ny1 = (ty + 1).min(tiles_y - 1);
        for tx in 0..tiles_x {
            let nx0 = tx.saturating_sub(1);
            let nx1 = (tx + 1).min(tiles_x - 1);
            let mut nmax = RETINA_LOCAL_BG_MIN;
            for ny in ny0..=ny1 {
                for nx in nx0..=nx1 {
                    let v = tile_max[ny * tiles_x + nx];
                    if v > nmax {
                        nmax = v;
                    }
                }
            }
            tile_bg[ty * tiles_x + tx] = nmax;
        }
    }

    // 2. Coarse-to-Fine 대조도 + 적응형 상대 잉크 전류를 픽셀 단위 LIF 적분기에 주입
    for y in 0..height {
        let row_off = y * width;
        let y_prev = y.saturating_sub(1);
        let y_next = (y + 1).min(height - 1);
        let ty = y / TILE_SIZE;
        let local_y = y % TILE_SIZE;

        for x in 0..width {
            let idx = row_off + x;
            let val = pixels[idx];
            let tx = x / TILE_SIZE;
            let bg = tile_bg[ty * tiles_x + tx] as f32;
            let diff = (bg - val as f32).max(0.0);
            let ink = if diff >= RETINA_MIN_CONTRAST_DIFF {
                (diff / bg).clamp(0.0, 1.0)
            } else {
                0.0
            };

            let left = pixels[row_off + x.saturating_sub(1)] as i32;
            let right = pixels[row_off + (x + 1).min(width - 1)] as i32;
            let up = pixels[y_prev * width + x] as i32;
            let down = pixels[y_next * width + x] as i32;
            let grad_raw = (right - left).abs() + (down - up).abs();
            let grad = if diff >= RETINA_MIN_CONTRAST_DIFF || grad_raw >= 56 {
                grad_raw as f32 / 510.0
            } else {
                0.0
            };

            let base_current = RETINA_INK_WEIGHT * ink + RETINA_GRAD_WEIGHT * grad;
            if base_current <= 0.02 {
                continue;
            }

            let mut potential = 0.0f32;
            let mut count = 0u8;
            for t in 0..steps {
                // 초기 스텝은 거친 획, 후기 스텝은 세밀한 경계를 강조하는 Coarse-to-Fine 가중
                let scale = 0.85 + 0.15 * ((t + 1) as f32 / steps as f32);
                potential = potential * DEFAULT_LEAK + base_current * scale;
                if potential >= DEFAULT_THRESHOLD {
                    count = count.saturating_add(1);
                    potential -= DEFAULT_THRESHOLD;
                }
            }

            if count > 0 {
                spike_map[idx] = count;
                active_pixels += 1;

                let local_x = x % TILE_SIZE;
                let bit_idx = local_y * TILE_SIZE + local_x;
                let word_idx = (ty * tiles_x + tx) * TILE_U64_WORDS + (bit_idx >> 6);
                tile_masks[word_idx] |= 1u64 << (bit_idx & 63);
            }
        }
    }

    let mut active_tiles = 0usize;
    let mut interior_active_tiles = 0usize;
    let mut interior_total_tiles = 0usize;
    let ix0 = tiles_x / 10;
    let ix1 = tiles_x.saturating_sub(ix0).max(ix0 + 1);
    let iy0 = tiles_y / 10;
    let iy1 = tiles_y.saturating_sub(iy0).max(iy0 + 1);
    for ty in 0..tiles_y {
        for tx in 0..tiles_x {
            let t_idx = ty * tiles_x + tx;
            let base = t_idx * TILE_U64_WORDS;
            let is_act = tile_masks[base..base + TILE_U64_WORDS].iter().any(|&w| w != 0);
            if is_act {
                active_tiles += 1;
            }
            if tx >= ix0 && tx < ix1 && ty >= iy0 && ty < iy1 {
                interior_total_tiles += 1;
                if is_act {
                    interior_active_tiles += 1;
                }
            }
        }
    }

    // 3. 저대비 연필·흐린 볼펜 촬영본 적응형 구제 패스 (외곽 책상 그림자 때문에 전체 active_tiles>=3%여도 본문 내부가 <6%면 구제 가동,
    //    완만 그림자 여백은 grad_raw < 18 조건으로 억제하여 여백 희소성 보존)
    let needs_faint_rescue = total_tiles >= 64
        && (active_tiles * 100 < total_tiles * 3
            || (interior_total_tiles >= 36 && interior_active_tiles * 100 < interior_total_tiles * 6));
    if needs_faint_rescue && width >= 3 && height >= 3 {
        let mut rescued_any = false;
        for y in 1..(height - 1) {
            let row_off = y * width;
            let ty = y / TILE_SIZE;
            let local_y = y % TILE_SIZE;
            for x in 1..(width - 1) {
                let idx = row_off + x;
                if spike_map[idx] > 0 {
                    continue;
                }
                let tx = x / TILE_SIZE;
                let bg = tile_bg[ty * tiles_x + tx] as f32;
                let diff = bg - (pixels[idx] as f32);
                if diff < 9.5 {
                    continue;
                }
                let grad_raw = (pixels[row_off + x + 1] as i32 - pixels[row_off + x - 1] as i32).abs()
                    + (pixels[(y + 1) * width + x] as i32 - pixels[(y - 1) * width + x] as i32).abs();
                if grad_raw < 18 {
                    continue;
                }
                let ink = ((diff * 2.1) / bg.max(95.0)).clamp(0.0, 1.0);
                let grad = (grad_raw as f32 / 255.0).clamp(0.0, 1.0);
                let cur = RETINA_INK_WEIGHT * ink + RETINA_GRAD_WEIGHT * grad;
                let mut pot = 0.0f32;
                let mut cnt = 0u8;
                for t in 0..steps {
                    let scale = 0.85 + 0.15 * ((t + 1) as f32 / steps as f32);
                    pot = pot * DEFAULT_LEAK + cur * scale;
                    if pot >= DEFAULT_THRESHOLD {
                        cnt = cnt.saturating_add(1);
                        pot -= DEFAULT_THRESHOLD;
                    }
                }
                if cnt > 0 {
                    spike_map[idx] = cnt;
                    active_pixels += 1;
                    rescued_any = true;
                    let local_x = x % TILE_SIZE;
                    let bit_idx = local_y * TILE_SIZE + local_x;
                    let word_idx = (ty * tiles_x + tx) * TILE_U64_WORDS + (bit_idx >> 6);
                    tile_masks[word_idx] |= 1u64 << (bit_idx & 63);
                }
            }
        }
        if rescued_any {
            active_tiles = 0;
            for t_idx in 0..total_tiles {
                let base = t_idx * TILE_U64_WORDS;
                if tile_masks[base..base + TILE_U64_WORDS].iter().any(|&w| w != 0) {
                    active_tiles += 1;
                }
            }
        }
    }

    let skipped_tiles = total_tiles.saturating_sub(active_tiles);
    let tile_sparsity = if total_tiles > 0 {
        skipped_tiles as f32 / total_tiles as f32
    } else {
        1.0
    };
    let pixel_sparsity = if total_pixels > 0 {
        1.0 - (active_pixels as f32 / total_pixels as f32)
    } else {
        1.0
    };

    RetinaSpikeResult {
        width,
        height,
        time_steps: steps,
        spike_map,
        tile_masks,
        tiles_x,
        tiles_y,
        total_tiles,
        active_tiles,
        skipped_tiles,
        tile_sparsity,
        pixel_sparsity,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_retina_prunes_white_margin_tiles() {
        let w = 160usize;
        let h = 160usize;
        let mut pixels = vec![255u8; w * h];
        // 좌상단 16x16 타일 내부에만 검은 잉크 사각형 배치
        for y in 2..10 {
            for x in 2..12 {
                pixels[y * w + x] = 0;
            }
        }
        let res = encode_retina_spikes(&pixels, w, h, 4);
        assert_eq!(res.total_tiles, 100);
        assert!(res.is_tile_active(0, 0));
        assert!(!res.is_tile_active(5, 5));
        assert!(res.tile_sparsity >= 0.90);
    }

    #[test]
    fn test_retina_adapts_to_shadowed_scan_background() {
        let w = 160usize;
        let h = 160usize;
        // 회색 그림자 그라디언트 배경 (185..235)
        let mut pixels = vec![200u8; w * h];
        for y in 0..h {
            for x in 0..w {
                let bg = 185 + ((x * 50) / w) as u8;
                pixels[y * w + x] = bg;
            }
        }
        // 좌상단(타일 0,0)과 중앙부(타일 2,2)에 진한 잉크 배치 (fg=40)
        for y in 2..12 {
            for x in 2..14 {
                pixels[y * w + x] = 40;
            }
        }
        for y in 34..42 {
            for x in 34..46 {
                pixels[y * w + x] = 40;
            }
        }
        let res = encode_retina_spikes(&pixels, w, h, 4);
        assert!(res.active_tiles > 0);
        assert!(res.is_tile_active(0, 0));
        assert!(res.is_tile_active(2, 2));
        // 배경 그림자가 있는 나머지 여백 타일은 스파이크 억제
        assert!(!res.is_tile_active(7, 7));
        assert!(res.tile_sparsity >= 0.75);
    }

    #[test]
    fn test_retina_rescues_faint_pencil_strokes_without_shadow_false_positives() {
        let w = 256usize;
        let h = 160usize;
        let mut pixels = vec![210u8; w * h];
        // 완만한 조명 그라디언트 배경 (200..220)
        for y in 0..h {
            for x in 0..w {
                pixels[y * w + x] = (200 + (x * 20) / w) as u8;
            }
        }
        // 명암차 14(기존 임계치 18 미만)의 흐린 연필 획 배치
        for x in 30..180 {
            if x % 6 != 0 {
                pixels[48 * w + x] = pixels[48 * w + x] - 15;
                pixels[49 * w + x] = pixels[49 * w + x] - 15;
            }
        }
        let res = encode_retina_spikes(&pixels, w, h, 4);
        assert!(res.active_tiles >= 3, "흐린 연필 글씨 타일이 구제되어야 함");
        assert!(!res.is_tile_active(14, 8), "여백 그라디언트 타일은 무발화 유지");
    }
}
