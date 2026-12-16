//! Synapse SNN-OCR 네이티브 코어 전역 상수 및 모델 하이퍼파라미터

/// 공간 타일링 크기 (16x16 픽셀 = 256비트 = u64 x 4개)
pub const TILE_SIZE: usize = 16;
/// 16x16 타일 1개를 표현하는 u64 워드 수
pub const TILE_U64_WORDS: usize = (TILE_SIZE * TILE_SIZE) / 64;

/// 기본 LIF 시뮬레이션 타임스텝 수
pub const DEFAULT_TIME_STEPS: usize = 4;
/// 기본 LIF 막전위 누설 계수
pub const DEFAULT_LEAK: f32 = 0.75;
/// 기본 Retina LIF 발화 임계치
pub const DEFAULT_THRESHOLD: f32 = 0.35;
/// 잉크 강도 가중치 및 중심-주변 경계 대비 가중치
pub const RETINA_INK_WEIGHT: f32 = 0.65;
pub const RETINA_GRAD_WEIGHT: f32 = 0.35;
/// 적응형 배경 추정 시 최소 배경 밝기 하한 (고문서 한지·저조도 촬영 대응)
pub const RETINA_LOCAL_BG_MIN: u8 = 95;
/// 용지 질감 노이즈 억제를 위한 최소 전경-배경 명암 차 하한
pub const RETINA_MIN_CONTRAST_DIFF: f32 = 18.0;

/// 이미지 안전 상한 (픽셀)
pub const MAX_IMAGE_DIM: usize = 16_384;
/// 총 픽셀 안전 상한 (64M 픽셀)
pub const MAX_IMAGE_PIXELS: usize = 64 * 1024 * 1024;

/// 모델 라인 입력 고정 높이 (px) 및 v6 H=48 고해상도 확장 상수
pub const MODEL_INPUT_HEIGHT: usize = 32;
pub const MODEL_INPUT_HEIGHT_V6: usize = 48;
/// 모델 라인 입력 최소/최대 폭 (px) 및 장문 분할 임계치
pub const MIN_INPUT_WIDTH: usize = 16;
pub const MAX_INPUT_WIDTH: usize = 1024;
pub const MAX_INPUT_WIDTH_V6: usize = 1280;
pub const WIDE_LINE_SPLIT_THRESHOLD_PX: usize = 460;
pub const WIDE_LINE_TARGET_CHUNK_PX: usize = 420;
pub const WIDE_LINE_SPLIT_THRESHOLD_V6_PX: usize = 720;
pub const WIDE_LINE_TARGET_CHUNK_V6_PX: usize = 640;
pub const SNI8_V6_VERTICAL_BANDS: usize = 3;
/// 폭 정렬 단위 (stride=2 2회 적용에 맞춰 4의 배수)
pub const WIDTH_ALIGN_MULTIPLE: usize = 4;

/// .snnbin 바이너리 매직 및 버전 (v1/v2 하위호환 + v3 고해상도 stride_w=2 271어휘 + v4 MoE 지원)
pub const SNOC_MAGIC: &[u8; 4] = b"SNOC";
pub const SNOC_VERSION_V1: u32 = 1;
pub const SNOC_VERSION: u32 = 2;
pub const SNOC_VERSION_V3: u32 = 3;
pub const SNOC_VERSION_V4: u32 = 4;

/// 100% FP32-Free 순수 정수 SNN / SNN-MoE 바이너리 규격 (`SNI8` v3 단일 / v4 4-Expert MoE / v6 H=48 2D 1+4 Shared-MoE)
pub const SNI8_MAGIC: &[u8; 4] = b"SNI8";
pub const SNI8_VERSION_V3: u32 = 3;
pub const SNI8_VERSION_V4: u32 = 4;
pub const SNI8_VERSION_V6: u32 = 6;
pub const SNI8_RESIDUAL_SHIFT: u32 = 12; // Q12 잔차 스트림 및 CTC 로짓 스케일 (1.0 == 4096)
pub const SNI8_LEAK_SHIFT: u32 = 12; // Q12 막전위 누설 시프트 (4096)
pub const SNI8_ATTN_SHIFT: u32 = 14; // Q14 어텐션 스케일 시프트 (16384)
pub const SNI8_UNIT_SHIFT: u32 = 20; // Q20 잔차/CTC 단위 스케일 (>> 8 시 Q12 복원)
pub const SNI8_ROUTER_FEAT_SHIFT: u32 = 20; // Q20 라우터 발화율 고정소수점 스케일
pub const SNI8_ROUTER_WEIGHT_SHIFT: u32 = 16; // Q16 라우터 가중치 고정소수점 스케일
pub const SNI8_CTC_REPAIR_MARGIN_Q12: i32 = 6758; // round(1.65 * 4096) 음절 오토마타 복구 임계치
pub const SNI8_EARLY_EXIT_CONF_Q12: i32 = 10854; // round(2.65 * 4096) T=2 조기 종료 평균 마진
pub const SNI8_EARLY_EXIT_MIN_Q12: i32 = 4710; // round(1.15 * 4096) T=2 조기 종료 최소 마진
pub const SNI8_MOE_TOP2_GATE_Q20: i64 = 2_400_000; // 라우터 로짓 격차 ~2.29 미만일 때 Top-2 전문가 경합/융합 가동
pub const SNI8_HW_MARGIN_CALIB_Q12: i32 = 0; // 필기체 전문가 자연 마진 스케일 오프셋 (Q12)
pub const SNI8_V6_PARVO_PEER_FILENAME: &str = "synapse_ko_snn_v5_moe_int8.snnbin"; // v6(68.18MiB)+v5(19.67MiB)=87.85MiB<=100MiB 다중해상도 소세포 피어
pub const SNI8_V6_PARVO_FAST_CONF_Q12: i32 = 11264; // round(2.75 * 4096) H=32 소세포 경로 즉시 확정 평균 마진
pub const SNI8_V6_PARVO_FAST_MIN_Q12: i32 = 4300; // round(1.05 * 4096) H=32 소세포 경로 즉시 확정 최소 마진

/// 어휘집 규격 상수 (optic/training/vocab.json 과 1:1 일치, 하위 204 토큰 순서 100% 보존)
pub const BLANK_ID: usize = 0;
pub const CHOSEONG_OFFSET: usize = 1;
pub const CHOSEONG_COUNT: usize = 19;
pub const JUNGSEONG_OFFSET: usize = 20;
pub const JUNGSEONG_COUNT: usize = 21;
pub const JONGSEONG_OFFSET: usize = 41;
pub const JONGSEONG_COUNT: usize = 27;
pub const OTHER_OFFSET: usize = 68;
pub const OTHER_CHARS: &str =
    " 0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz.,:%()[]-+*/=·~?!'\"<>@#&;_㉠㉡㉢㉣㉤ⓐⓑⓒⓓⓔ①②③④⑤⑥⑦⑧⑨⑩±×÷≤≥℃㎡㎎㎏‰§※「」『』【】〔〕〈〉《》—…ㆍ□■○●△▲▼◇◆★☆→←↑↓↔⇒∈⊂∪∩√∞≠≈°′″ℓ㎠㎢㎥㎍㎖㎗㎉㉥㉦㉧㉨㉩㉪㉫㉬㉭⑪⑫⑬⑭⑮ⅠⅡⅢⅣⅤⅥⅦⅧⅨⅩ{}|\\^$₩";

/// V1 표 선분 검출기 임계치
pub const V1_MIN_HLINE_PX: usize = 48;
pub const V1_MIN_VLINE_PX: usize = 24;
pub const V1_LINE_MERGE_TOL_PX: usize = 3;
pub const V1_GAP_TOLERANCE_PX: usize = 1;
pub const V1_BOUNDARY_HIT_RATIO: f32 = 0.55;
pub const V1_CELL_CROP_INSET_PX: usize = 2;

/// XY-Cut++ 레이아웃 및 제목 계층 임계치
pub const XY_BAND_GAP_MIN_PX: usize = 14;
pub const XY_COLUMN_GAP_MIN_PX: usize = 18;
pub const XY_LINE_GAP_MIN_PX: usize = 2;
pub const XY_MIN_LINE_HEIGHT_PX: usize = 6;
pub const XY_LINE_PADDING_PX: usize = 2;
pub const HEADING_H1_RATIO: f32 = 1.35;
pub const HEADING_H2_RATIO: f32 = 1.18;
pub const XY_BAND_GAP_HEIGHT_RATIO: f32 = 1.85;

/// 라인 크롭 여백 정규화 상수 (학습 데이터 render_line_image_u8 규격과 동일)
pub const LINE_CROP_INK_THRESHOLD: u8 = 232;
pub const LINE_CROP_PAD_Y_RATIO: f32 = 0.28;
pub const LINE_CROP_PAD_X_RATIO: f32 = 0.42;
pub const LINE_CROP_MIN_PAD_Y: usize = 4;
pub const LINE_CROP_MIN_PAD_X: usize = 6;

/// 곡면 문서 메쉬 평탄화(dewarp_grid.rs) 상수 (100% 순수 CPU/Rust)
pub const DEWARP_NUM_STRIPS: usize = 16;
pub const DEWARP_MIN_IMAGE_WIDTH: usize = 420;
pub const DEWARP_MIN_IMAGE_HEIGHT: usize = 420;
pub const DEWARP_MAX_LOCAL_SHIFT_PX: isize = 14;
pub const DEWARP_MIN_STRIP_CORR: f32 = 0.68;
pub const DEWARP_MIN_VALID_PAIRS: usize = 10;
pub const DEWARP_MIN_R2_FIT: f64 = 0.80;
pub const DEWARP_MIN_PEAK_SAG_PX: f64 = 4.5;
pub const DEWARP_MAX_PEAK_SAG_PX: f64 = 48.0;

/// 2D 수식·기호 스파이킹 인식기(.snnmath / SNMT v1) 상수 (100% 순수 CPU/Rust 학습·추론)
pub const SNMT_MAGIC: &[u8; 4] = b"SNMT";
pub const SNMT_VERSION: u32 = 1;
pub const MATH_PATCH_SIZE: usize = 32;
pub const MATH_V1_CHANNELS: usize = 24;
pub const MATH_POOL_GRID: usize = 4;
pub const MATH_STRUCT_FEATS: usize = 16;
pub const MATH_FEAT_DIM: usize = MATH_V1_CHANNELS * MATH_POOL_GRID * MATH_POOL_GRID + MATH_STRUCT_FEATS;
pub const MATH_HIDDEN_DIM: usize = 192;
pub const MATH_LIF_STEPS: usize = 4;
pub const MATH_LIF_LEAK: f32 = 0.80;
pub const MATH_LIF_THETA: f32 = 0.90;

/// RPi 3B+ & BioPhys 순수 정수 ALIF · 가변소수점(MX) · 8-State 위상 패킹 상수
pub const BP8S_MAGIC: &[u8; 4] = b"BP8S";
pub const BP8S_VERSION: u32 = 1;
pub const MX_MICRO_BLOCK_SIZE: usize = 16;
pub const PURE_8STATE_LEVELS: [i8; 8] = [-7, -5, -3, -1, 1, 3, 5, 7];
pub const ALIF_FIXED_POINT_SHIFT: u32 = 10; // Q10 고정소수점 스케일 (1024)
pub const ALIF_DEFAULT_LEAK_NUM: i32 = 6; // (V * 6) >> 3 = 0.75 감쇠
pub const ALIF_TRACE_ADAPT_STEP: i32 = 192; // 발화 시 적응 흔적 증가치 (Q10 기준 ~0.1875)
pub const STDP_CONDUCTANCE_MIN: i8 = -6;
pub const STDP_CONDUCTANCE_MAX: i8 = 6;
pub const STDP_FLIP_THRESHOLD: i8 = 3;

/// RPi 3B+ 조기 종료(Early-Exit) 및 멀티스레드/해상도 보호 상수
pub const RPI_EARLY_EXIT_STEPS: usize = 2;
pub const RPI_EARLY_EXIT_CONF_MARGIN: f32 = 2.65;
pub const RPI_EARLY_EXIT_MIN_MARGIN: f32 = 1.15;
pub const RPI_DEFAULT_MAX_THREADS: usize = 3;
pub const DESKTOP_DEFAULT_MAX_THREADS: usize = 8;
pub const RPI_MAX_PAGE_LONG_EDGE_PX: usize = 1680;

/// 3선 표(가로선 전용 무세로선 표) 여백 열 추론 상수
pub const V1_THREE_LINE_MIN_HLINES: usize = 3;
pub const V1_THREE_LINE_MIN_COLS: usize = 2;
pub const V1_THREE_LINE_GUTTER_MIN_PX: usize = 10;

/// 순수 정수(`Q4`: `1pt = 16`) PDF 벡터·글리프 위상 표 복원 엔진(`pdf_vector_table.rs`) 상수 (`f32`/`f64` 0B)
pub const PDFV_MAGIC: &[u8; 4] = b"PDFV";
pub const PDFV_VERSION: u32 = 1;
pub const PDFV_Q4_ONE_PT: i32 = 16;
pub const PDFV_LINE_SNAP_TOL_Q4: i32 = 32; // 2.0pt 동일선 스냅 허용 오차
pub const PDFV_ENDPOINT_GAP_Q4: i32 = 56; // 3.5pt 선분 끝점 연결 유격
pub const PDFV_THIN_RECT_MAX_Q4: i32 = 44; // 2.75pt 이하 채움 사각형은 실선으로 승격
pub const PDFV_MIN_SEG_LEN_Q4: i32 = 192; // 12.0pt 최소 유효 선분 길이
pub const PDFV_MIN_TABLE_WIDTH_Q4: i32 = 1440; // 90.0pt 최소 표 전체 너비
pub const PDFV_MIN_TABLE_HEIGHT_Q4: i32 = 384; // 24.0pt 최소 표 전체 높이
pub const PDFV_WALL_COVERAGE_PCT: i64 = 45; // 셀 경계 실선 인정 최소 커버리지 (%)
pub const PDFV_UNRULED_COL_MIN_WIDTH_Q4: i32 = 1040; // 65.0pt 무선 열 세분화 최소 폭
pub const PDFV_UNRULED_COL_GUTTER_Q4: i32 = 88; // 5.5pt 무선 열 최소 수직 여백 폭
pub const PDFV_MAX_PACKET_ITEMS: usize = 65_536; // 신뢰 경계 패킷 아이템 안전 상한

// =========================================================================
// 순수 정수 전처리 비전 필터 (`image_filters.rs`) 설정 상수
// =========================================================================
pub const FILTER_BIT_SHADOW: u32 = 1 << 0; // 그림자·불균일 조명 제거
pub const FILTER_BIT_UNRULE: u32 = 1 << 1; // 공책 가로줄·얇은 수평선 선택 제거
pub const FILTER_BIT_SHARPEN: u32 = 1 << 2; // 3x3 정수 언샤프 마스킹 (획 선명화)
pub const FILTER_BIT_SAUVOLA: u32 = 1 << 3; // 순수 정수 Sauvola 적응형 이진화
pub const SHADOW_RADIUS_PX: usize = 24; // 국소 배경 추정 윈도우 반경 (49x49)
pub const UNRULE_DARK_DELTA: u8 = 22; // 공책 가로줄 어두움 판정 편차
pub const UNRULE_MIN_COVERAGE_PCT: usize = 55; // 가로줄 행 최소 점유율 (%)
pub const UNRULE_MAX_THICKNESS_PX: usize = 4; // 공책 가로줄 최대 두께 (px)
pub const SHARPEN_GAIN_Q4: i32 = 12; // 언샤프 마스킹 강도 (Q4: 12/16 = 0.75)
pub const SAUVOLA_RADIUS_PX: usize = 15; // Sauvola 적응형 이진화 반경 (31x31)
pub const SAUVOLA_K_Q8: i64 = 56; // Sauvola k 파라미터 (Q8: 56/256 ≈ 0.22)
