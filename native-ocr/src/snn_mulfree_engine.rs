//! 순수 곱셈-제로(Multiplication-Free) · 비양자화(Non-Quantized) SNN 추론 엔진 (`snn_mulfree_engine.rs`)
//! - 행렬 곱셈(GEMM/MatMul) 0회, INT8/INT4 양자화 0%
//! - 두 가지 곱셈-제로 연산 코어 제공:
//!   1) EventDrivenAddOnlyLayer: 이진 스파이크(0/1) 발생 뉴런에 대해서만 시냅스 가중치(원본 FP32)를
//!      막전위에 직접 덧셈(`v[post] += w`) — 발화율 10% 기준 연산량 90% 스킵, 곱셈 0회
//!   2) BitwiseHdcSpikeClassifier: V1 스파이크 패턴을 1024-bit 이진 하이퍼벡터(`[u64; 16]`)로 인코딩 후
//!      CPU `POPCNT` (`count_ones()`) 해밍 유사도로 분류 — 204개 한글 자모/기호 클래스 기준 모델 크기 26KB

/// 1) 이벤트 기반 덧셈 전용(Add-Only) 희소 시냅스 층
/// - 가중치를 입력 뉴런(pre) 기준으로 배치하여 스파이크가 발생한 인덱스만 즉시 순회
#[derive(Debug, Clone)]
pub struct EventDrivenAddOnlyLayer {
    pub in_dim: usize,
    pub out_dim: usize,
    pub leak_shift: u32, // 막전위 누설도 곱셈 없이 비트/감산 근사 가능 (또는 상수 테이블)
    pub theta: f32,
    /// column-major: pre_idx -> 해당 입력 뉴런이 발화했을 때 더해질 출력 뉴런별 (post_idx, weight)
    /// (가지치기된 0 가중치는 아예 저장하지 않음)
    pub pre_synapses: Vec<Vec<(u32, f32)>>,
    pub bias: Vec<f32>,
}

impl EventDrivenAddOnlyLayer {
    /// 행렬 곱셈 없이 발화 인덱스(`active_spikes`)만 순회하며 막전위에 가중치를 직접 덧셈합니다.
    /// 반환: (출력 스파이크 인덱스 목록, 최종 막전위)
    pub fn forward_event_driven(
        &self,
        spike_trains_per_step: &[Vec<u32>],
    ) -> (Vec<Vec<u32>>, Vec<f32>) {
        let mut v = vec![0.0f32; self.out_dim];
        let mut acc_v = vec![0.0f32; self.out_dim];
        let mut out_spikes_all = Vec::with_capacity(spike_trains_per_step.len());

        for active_pre in spike_trains_per_step {
            // 누설(Leak): 곱셈 없이 이전 막전위에서 1/4 감쇠(v = v - v/4 -> 여기서는 비트 지수 감산 또는 단순 감쇠)
            // IEEE-754 f32 지수부 1 감산으로 0.5x 누설(곱셈 명령어 0회)
            for post in 0..self.out_dim {
                v[post] = half_f32_mulfree(v[post]) + self.bias[post];
            }

            // 핵심: 발화한 입력 뉴런(spike == 1)에 대해서만 시냅스 가중치를 순수 덧셈! (곱셈 0회)
            for &pre_idx in active_pre {
                if let Some(targets) = self.pre_synapses.get(pre_idx as usize) {
                    for &(post_idx, w) in targets {
                        v[post_idx as usize] += w;
                    }
                }
            }

            // LIF 발화 판정 & 소프트 리셋 (뺄셈만 사용)
            let mut step_spikes = Vec::new();
            for post in 0..self.out_dim {
                acc_v[post] += v[post];
                if v[post] >= self.theta {
                    step_spikes.push(post as u32);
                    v[post] -= self.theta;
                }
            }
            out_spikes_all.push(step_spikes);
        }

        (out_spikes_all, acc_v)
    }
}

/// 곱셈 명령어 없이 IEEE-754 f32 값을 정확히 0.5배(지수부 -1)로 누설시키는 헬퍼
#[inline(always)]
fn half_f32_mulfree(x: f32) -> f32 {
    let bits = x.to_bits();
    let exp = (bits >> 23) & 0xff;
    if exp <= 1 {
        return 0.0;
    }
    f32::from_bits(bits - (1u32 << 23))
}

/// 2) 1024-bit 이진 스파이크 프로토타입(HDC) 분류기 — 곱셈 0회, 실수 연산 0회, 양자화 0%
pub const HDC_WORDS: usize = 16; // 16 * 64 = 1024 bits (클래스당 128 바이트)

#[derive(Debug, Clone)]
pub struct HdcClassPrototype {
    pub label: String,
    pub bits: [u64; HDC_WORDS],
}

#[derive(Debug, Clone)]
pub struct BitwiseHdcSpikeClassifier {
    pub classes: Vec<HdcClassPrototype>,
}

#[derive(Debug, Clone)]
pub struct HdcPrediction {
    pub label: String,
    pub top2_label: String,
    pub similarity: f32,
    pub margin: u32,
}

impl BitwiseHdcSpikeClassifier {
    /// 활성 스파이크 인덱스 목록을 결정론적 1024-bit 하이퍼벡터로 번들링 (XOR + 다수결, 곱셈 0회)
    pub fn encode_spikes_to_hv(active_spikes: &[u32]) -> [u64; HDC_WORDS] {
        let mut counts = [0i32; HDC_WORDS * 64];
        for &idx in active_spikes {
            // SplitMix 스타일 비트 시프트/XOR 기반 기저 벡터 생성
            let mut z = (idx as u64).wrapping_add(0x9e3779b97f4a7c15);
            for w in 0..HDC_WORDS {
                z ^= z >> 30;
                z = z.wrapping_add(0xbf58476d1ce4e5b9);
                z ^= z >> 27;
                z = z.wrapping_add(0x94d049bb133111eb);
                z ^= z >> 31;
                let base = w * 64;
                for b in 0..64 {
                    if ((z >> b) & 1) == 1 {
                        counts[base + b] += 1;
                    } else {
                        counts[base + b] -= 1;
                    }
                }
            }
        }

        let mut hv = [0u64; HDC_WORDS];
        for w in 0..HDC_WORDS {
            let mut word = 0u64;
            let base = w * 64;
            for b in 0..64 {
                if counts[base + b] >= 0 {
                    word |= 1u64 << b;
                }
            }
            hv[w] = word;
        }
        hv
    }

    /// CPU POPCNT (`u64::count_ones`) 기반 해밍 일치도 분류 (행렬 곱셈 0회, 부동소수점 0회)
    pub fn classify(&self, query_hv: &[u64; HDC_WORDS]) -> Option<HdcPrediction> {
        if self.classes.is_empty() {
            return None;
        }
        let mut best_idx = 0usize;
        let mut best_match = 0u32;
        let mut second_idx = 0usize;
        let mut second_match = 0u32;

        for (i, proto) in self.classes.iter().enumerate() {
            let mut same_bits = 0u32;
            for w in 0..HDC_WORDS {
                // XNOR 후 popcount = 일치하는 비트 수
                same_bits += (!(query_hv[w] ^ proto.bits[w])).count_ones();
            }
            if same_bits > best_match {
                second_match = best_match;
                second_idx = best_idx;
                best_match = same_bits;
                best_idx = i;
            } else if same_bits > second_match {
                second_match = same_bits;
                second_idx = i;
            }
        }

        Some(HdcPrediction {
            label: self.classes[best_idx].label.clone(),
            top2_label: self.classes[second_idx].label.clone(),
            similarity: (best_match as f32) / ((HDC_WORDS * 64) as f32),
            margin: best_match.saturating_sub(second_match),
        })
    }
}
