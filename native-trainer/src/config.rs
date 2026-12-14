//! 순수 이산 정수 학습기(`native-trainer`) 전역 하이퍼파라미터 및 포맷 상수
//! - 하드코딩 지양 원칙에 따라 모든 임계치·시프트·채널 규격을 단일 설정 모듈에서 관리합니다.

/// SNDet v2 순수 정수 4채널 2D 스파이킹 검출기 바이너리 매직 및 버전
pub const SND2_MAGIC: &[u8; 4] = b"SND2";
pub const SND2_VERSION: u32 = 1;

/// 4비트 부호 있는 히스테리시스 전도도 카운터 전이 임계치 (`[-7..+7]`)
pub const HYSTERESIS_FLIP_POS: i8 = 7;
pub const HYSTERESIS_FLIP_NEG: i8 = -7;

/// 기본 정수 확률 전이 분모 시프트 (`1 << 10 = 1024`)
pub const DEFAULT_STEP_SHIFT: u32 = 10;

/// 뉴런 발화율 자가 항상성 목표 대역 (Q12 기준: `4096 == 100%` 발화)
/// - 하한 `280` (~6.8%): 미만 시 죽은 뉴런 방지를 위해 역치 하향
/// - 상한 `1228` (~30.0%): 초과 시 폭주 발화 방지를 위해 역치 상향
pub const HOMEOSTATIC_MIN_RATE_Q12: u32 = 280;
pub const HOMEOSTATIC_MAX_RATE_Q12: u32 = 1228;
pub const HOMEOSTATIC_MIN_THETA: i32 = 64;
pub const HOMEOSTATIC_MAX_THETA: i32 = 1 << 24;

/// 무-Softmax 순수 정수 대마진 힌지 기본 마진 (Q12 기준: `6144 == 1.5`)
pub const DEFAULT_HINGE_MARGIN_Q12: i32 = 6144;

/// SNDet v2 2D 스파이킹 검출기 아키텍처 규격 (`1/4` 다운샘플 그리드)
pub const DET2D_GRID_STRIDE: usize = 4;
pub const DET2D_STEM_CHANNELS: usize = 8;
pub const DET2D_H1_CHANNELS: usize = 24;
pub const DET2D_H2_CHANNELS: usize = 32;
pub const DET2D_SKIP_CONCAT_DIM: usize = DET2D_STEM_CHANNELS + DET2D_H1_CHANNELS + DET2D_H2_CHANNELS;
/// 4개 출력 채널: `[0: 글줄 중심핵, 1: 표 격자선, 2: 머리글·바닥글 크롬, 3: 제목(Heading) 영역]`
pub const DET2D_OUT_CHANNELS: usize = 4;
pub const DET2D_TIME_STEPS: usize = 4;

/// 2D 마스크 전경(양성 픽셀) 불균형 보상 정수 배율
pub const DET2D_POS_CLASS_WEIGHT: i32 = 4;
pub const DET2D_MARGIN_INT: i32 = 512;

/// 이미지 입력 안전 상한
pub const TRAINER_MAX_DIM: usize = 8192;
pub const TRAINER_MAX_TOKENS: usize = 512;
