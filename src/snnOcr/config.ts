/**
 * Synapse SNN-OCR (Spiking Neural Network Optical Character Recognition) 전역 설정 상수
 */
import { homedir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const MODULE_DIR = dirname(fileURLToPath(import.meta.url));
const OPTIC_ROOT = resolve(MODULE_DIR, "..", "..");
const EXE_DIR = dirname(process.execPath);
const NATIVE_OCR_LIB_NAME =
  process.platform === "win32" ? "synapse_snn_ocr.dll" : "libsynapse_snn_ocr.so";

export const SNN_OCR_CONFIG = {
  /** 네이티브 Rust SNN-OCR 동적 라이브러리 탐색 후보 (실행 파일 위치·워크스페이스 자동 탐색) */
  NATIVE_LIB_CANDIDATES: [
    ...(process.env.SYNAPSE_SNN_OCR_LIB ? [process.env.SYNAPSE_SNN_OCR_LIB] : []),
    join(EXE_DIR, "native-ocr", "target", "release", NATIVE_OCR_LIB_NAME),
    join(EXE_DIR, NATIVE_OCR_LIB_NAME),
    join(OPTIC_ROOT, "native-ocr", "target", "release", NATIVE_OCR_LIB_NAME),
    join(OPTIC_ROOT, "native-ocr", "target", "debug", NATIVE_OCR_LIB_NAME),
    resolve(process.cwd(), "optic", "native-ocr", "target", "release", NATIVE_OCR_LIB_NAME),
    resolve(process.cwd(), "native-ocr", "target", "release", NATIVE_OCR_LIB_NAME),
    resolve(process.cwd(), NATIVE_OCR_LIB_NAME),
  ] as readonly string[],

  /** 학습 완료된 .snnbin 가중치 파일 탐색 후보 (고해상도 SNOC v3 최우선, 미존재 시 v1/v2 폴백) */
  WEIGHTS_CANDIDATES: [
    ...(process.env.SYNAPSE_SNN_OCR_WEIGHTS ? [process.env.SYNAPSE_SNN_OCR_WEIGHTS] : []),
    join(EXE_DIR, "native-ocr", "weights", "synapse_ko_snn_v3.snnbin"),
    join(OPTIC_ROOT, "native-ocr", "weights", "synapse_ko_snn_v3.snnbin"),
    resolve(process.cwd(), "optic", "native-ocr", "weights", "synapse_ko_snn_v3.snnbin"),
    resolve(process.cwd(), "native-ocr", "weights", "synapse_ko_snn_v3.snnbin"),
    join(OPTIC_ROOT, "native-ocr", "weights", "synapse_ko_snn_v1.snnbin"),
    resolve(process.cwd(), "optic", "native-ocr", "weights", "synapse_ko_snn_v1.snnbin"),
    resolve(process.cwd(), "native-ocr", "weights", "synapse_ko_snn_v1.snnbin"),
  ] as readonly string[],

  /** 100% 무부동소수점(Zero-FP32, SNI8) 순수 정수 가중치 탐색 후보 (v6 H=48 1+4 Shared-MoE 최우선 -> v5 -> v4 -> v3 폴백) */
  ZERO_FP32_WEIGHTS_CANDIDATES: [
    ...(process.env.SYNAPSE_SNN_ZERO_FP32_WEIGHTS
      ? [process.env.SYNAPSE_SNN_ZERO_FP32_WEIGHTS]
      : []),
    join(EXE_DIR, "native-ocr", "weights", "synapse_ko_snn_v6_moe_int8.snnbin"),
    join(OPTIC_ROOT, "native-ocr", "weights", "synapse_ko_snn_v6_moe_int8.snnbin"),
    resolve(process.cwd(), "optic", "native-ocr", "weights", "synapse_ko_snn_v6_moe_int8.snnbin"),
    resolve(process.cwd(), "native-ocr", "weights", "synapse_ko_snn_v6_moe_int8.snnbin"),
    join(EXE_DIR, "native-ocr", "weights", "synapse_ko_snn_v5_moe_int8.snnbin"),
    join(OPTIC_ROOT, "native-ocr", "weights", "synapse_ko_snn_v5_moe_int8.snnbin"),
    resolve(process.cwd(), "optic", "native-ocr", "weights", "synapse_ko_snn_v5_moe_int8.snnbin"),
    resolve(process.cwd(), "native-ocr", "weights", "synapse_ko_snn_v5_moe_int8.snnbin"),
    join(OPTIC_ROOT, "native-ocr", "weights", "synapse_ko_snn_v4_moe_int8.snnbin"),
    resolve(process.cwd(), "optic", "native-ocr", "weights", "synapse_ko_snn_v4_moe_int8.snnbin"),
    resolve(process.cwd(), "native-ocr", "weights", "synapse_ko_snn_v4_moe_int8.snnbin"),
    join(OPTIC_ROOT, "native-ocr", "weights", "synapse_ko_snn_v3_int8.snnbin"),
    resolve(process.cwd(), "optic", "native-ocr", "weights", "synapse_ko_snn_v3_int8.snnbin"),
    resolve(process.cwd(), "native-ocr", "weights", "synapse_ko_snn_v3_int8.snnbin"),
  ] as readonly string[],

  /** 순수 이미지 업스케일 및 스캔 가장자리 크롬 필터 상수 */
  IMAGE_ENHANCE: {
    MIN_UPSCALE_PIXELS: 1_300_000,
    TARGET_UPSCALE_PIXELS: 1_560_000,
    MAX_UPSCALE_ASPECT: 2.35,
    SCAN_HEADER_EDGE_RATIO: 0.068,
    SCAN_FOOTER_EDGE_RATIO: 0.072,
  },

  /** 순수 CPU 학습 2D 수식·기호 스파이킹 인식기(.snnmath) 가중치 탐색 후보 (ROCm 불필요) */
  MATH_WEIGHTS_CANDIDATES: [
    ...(process.env.SYNAPSE_SNN_MATH_WEIGHTS ? [process.env.SYNAPSE_SNN_MATH_WEIGHTS] : []),
    join(EXE_DIR, "native-ocr", "weights", "synapse_math_symbol_v1.snnmath"),
    join(OPTIC_ROOT, "native-ocr", "weights", "synapse_math_symbol_v1.snnmath"),
    resolve(process.cwd(), "optic", "native-ocr", "weights", "synapse_math_symbol_v1.snnmath"),
    resolve(process.cwd(), "native-ocr", "weights", "synapse_math_symbol_v1.snnmath"),
  ] as readonly string[],

  /** 막전위 마진(V_top1 - V_top2) 기반 불확실성 에스컬레이션 임계치 */
  DEFAULT_CONFIDENCE_MARGIN_THRESHOLD: 1.5,

  /** 페이지당 외부 VLM 에스컬레이션 최대 비율 상한 (과도한 비용 방어) */
  DEFAULT_MAX_ESCALATION_RATIO: 0.3,

  /** STDP 온라인 패턴 캐시 최대 크기 */
  MAX_STDP_CACHE_SIZE: 2048,

  /** HTML <table> 기본 테두리 속성 */
  DEFAULT_HTML_TABLE_BORDER: 1,
} as const;

/**
 * 분리형 Zero-ONNX 네이티브 하드웨어 가속기 (CUDA / ROCm HIP / WebGPU / CPU SIMD) 설정 상수
 */
const ACCEL_LIB_FILENAME =
  process.platform === "win32"
    ? "synapse_snn_accel.dll"
    : process.platform === "darwin"
      ? "libsynapse_snn_accel.dylib"
      : "libsynapse_snn_accel.so";

export const SNN_ACCEL_CONFIG = {
  /** 분리형 Rust SNN 가속기 동적 라이브러리 탐색 후보 */
  ACCEL_LIB_CANDIDATES: [
    ...(process.env.SYNAPSE_SNN_ACCEL_LIB ? [process.env.SYNAPSE_SNN_ACCEL_LIB] : []),
    join(EXE_DIR, "native-accel", "target", "release", ACCEL_LIB_FILENAME),
    join(EXE_DIR, ACCEL_LIB_FILENAME),
    join(OPTIC_ROOT, "native-accel", "target", "release", ACCEL_LIB_FILENAME),
    join(OPTIC_ROOT, "native-accel", "target", "debug", ACCEL_LIB_FILENAME),
    resolve(process.cwd(), "optic", "native-accel", "target", "release", ACCEL_LIB_FILENAME),
    resolve(process.cwd(), "native-accel", "target", "release", ACCEL_LIB_FILENAME),
    resolve(process.cwd(), ACCEL_LIB_FILENAME),
  ] as readonly string[],

  /** 기본 선호 가속 백엔드 ("auto": CUDA -> ROCm/HIP -> CPU SIMD 자동 판별) */
  DEFAULT_PREFERRED_BACKEND: (process.env.SYNAPSE_SNN_ACCEL ?? "auto") as
    | "auto"
    | "cuda"
    | "rocm"
    | "wgpu"
    | "cpu",

  /** 단일 FFI 메가배치 호출 시 최대 라인 청크 크기 */
  DEFAULT_MEGA_BATCH_CHUNK_SIZE: Number(process.env.SYNAPSE_SNN_MEGA_BATCH_SIZE ?? 256),
} as const;

/**
 * BioPhys x Synapse v3 초학제적 진실 합의 및 능동 추론(FEP) 설정 상수
 * (원본: biophys_engine/src/synapse_v3/control_and_wal.rs & vcg_truthful_consensus.rs)
 */
export const BIOPHYS_CONSENSUS_CONFIG = {
  /** 항상성 PID 제어 계수 */
  PID_KP: Number(process.env.SYNAPSE_BIOPHYS_PID_KP ?? 0.6),
  PID_KI: Number(process.env.SYNAPSE_BIOPHYS_PID_KI ?? 0.15),
  PID_KD: Number(process.env.SYNAPSE_BIOPHYS_PID_KD ?? 0.1),
  PID_SETPOINT_MARGIN: Number(process.env.SYNAPSE_BIOPHYS_PID_SETPOINT ?? 2.35),
  PID_INTEGRAL_CLAMP: 10.0,

  /** 능동 추론 (Active Inference / Expected Free Energy) 가중치 */
  FEP_EPISTEMIC_WEIGHT: 0.6,
  FEP_RELEVANCE_WEIGHT: 0.4,
  FEP_COMPUTE_PENALTY: 0.002,
  /** 순수 SNN 단독 즉시 확정 최소 평균 마진 (이상이면서 함정 0개일 때만 스페셜리스트 생략) */
  PURE_SNN_FASTPATH_MARGIN: Number(process.env.SYNAPSE_PURE_SNN_FASTPATH_MARGIN ?? 4.35),
  PURE_SNN_FASTPATH_MIN_LINE_MARGIN: 2.8,

  /** VCG (Vickrey-Clarke-Groves) 듀얼 뇌 진실성 경매 파라미터 */
  VCG_TRUTH_REWARD_FACTOR: 1.2,
  VCG_PENALTY_MULTIPLIER: 2.5,
  VCG_PERFECT_SIMILARITY: 0.95,
  VCG_PARTIAL_SIMILARITY: 0.68,

  /** SNN 좌뇌 원문자(㉠~㉤, ⓐ~ⓔ) 및 천단위 수치 외과적 이식(Graft) 임계치 */
  SNN_SYMBOL_GRAFT_MIN_MARGIN: Number(process.env.SYNAPSE_SNN_GRAFT_MARGIN ?? 1.25),
  SNN_NUMERIC_RESCUE_MIN_MARGIN: Number(process.env.SYNAPSE_SNN_NUMERIC_MARGIN ?? 2.1),
  SNN_LINE_OVERRIDE_MIN_MARGIN: Number(process.env.SYNAPSE_SNN_LINE_OVERRIDE_MARGIN ?? 3.1),

  /** Causal-WAL 순환 링버퍼 기본 슬롯 용량 (2의 거듭제곱) */
  WAL_RING_CAPACITY: 4096,
} as const;

/**
 * 로컬 오프라인 2D 스페셜리스트 (DBNet + PP-OCRv5 + AIHub 한국어 손글씨 ONNX) 설정 상수
 */
export const LOCAL_SPECIALIST_CONFIG = {
  /** 로컬 번들 가중치 디렉터리 후보 */
  WEIGHTS_DIR_CANDIDATES: [
    ...(process.env.SYNAPSE_SPECIALIST_WEIGHTS_DIR
      ? [process.env.SYNAPSE_SPECIALIST_WEIGHTS_DIR]
      : []),
    join(OPTIC_ROOT, "native-ocr", "weights", "specialists"),
    resolve(process.cwd(), "optic", "native-ocr", "weights", "specialists"),
    resolve(process.cwd(), "native-ocr", "weights", "specialists"),
    join(homedir(), ".cache", "kordoc", "models", "ppocr"),
  ] as readonly string[],

  /** 로컬 모듈 해석 후보 */
  MODULE_SPECIFIER: process.env.SYNAPSE_LOCAL_SPECIALIST_MODULE ?? "kordoc",

  /** 고정밀 글줄 검출기 기본값 ("server": 88MB PP-OCRv5 server det, "mobile": 5MB 경량) */
  DEFAULT_DETECTOR_VARIANT: (process.env.SYNAPSE_SPECIALIST_DET ?? "server") as
    | "server"
    | "mobile"
    | "medium",

  /** 문자별 CTC 상위 대안 추출 개수 (BioPhys 시퀀스 공명 리랭킹용) */
  DEFAULT_OCR_CHAR_ALTERNATIVES: 4,

  /** 전면 문서 저해상도 Lanczos3 업스케일 임계 픽셀 수 및 목표 픽셀 수 */
  LOW_DPI_FULLPAGE_MAX_ASPECT: 2.2,
  LOW_DPI_MIN_PIXELS: 1_300_000,
  LOW_DPI_TARGET_PIXELS: 1_550_000,

  /** SNN 좌뇌 라인 재검증 크롭 여백(px) 및 최대 검증 라인 수 */
  LINE_CROP_PADDING_PX: 3,
  MAX_SNN_LINE_PROBES_PER_PAGE: 40,

  /** Server Det 사용 시 손글씨 v1.0 모델 능동 재검증 문턱 및 고정 SHA-256 */
  HANDWRITING_V10_FILENAME: "rec_korean_hw.onnx",
  HANDWRITING_V10_SHA256: "1655d6abd17989f1922855dd77922e532e74275fe237e5f07174b623993fef81",
  HANDWRITING_RESCUE_MAX_BASE_CONF: 0.935,
  HANDWRITING_RESCUE_MIN_ALT_CONF: 0.935,
  HANDWRITING_RESCUE_MIN_GAIN: 0.045,
} as const;

/** 착탈식 전처리·레이아웃 필터 이름 */
export type ImageFilterName = "shadow" | "unrule" | "sharpen" | "sauvola" | "no-table";

/** 문서 유형별 필터 프리셋 이름 */
export type OcrFilterPresetName = "photo" | "hand" | "scan" | "exam" | "table";

/** Rust `snn_ocr_apply_image_filters` 비트마스크 상수 */
export const IMAGE_FILTER_BITS = {
  shadow: 1 << 0,
  unrule: 1 << 1,
  sharpen: 1 << 2,
  sauvola: 1 << 3,
} as const;

/** 문서 유형별 추천 필터 프리셋 */
export const OCR_FILTER_PRESETS: Readonly<
  Record<
    OcrFilterPresetName,
    {
      readonly filters: readonly ImageFilterName[];
      readonly removeHeaderFooter: boolean;
      readonly description: string;
    }
  >
> = {
  photo: {
    filters: ["shadow", "no-table"],
    removeHeaderFooter: false,
    description: "스마트폰 실사 촬영본 (그림자·조명 균일화 + 거짓 표 차단)",
  },
  hand: {
    filters: ["shadow", "unrule", "no-table"],
    removeHeaderFooter: false,
    description: "노트·메모 손글씨 (그림자·공책 가로줄 제거 + 거짓 표 차단)",
  },
  scan: {
    filters: ["sauvola"],
    removeHeaderFooter: true,
    description: "스캔본·팩스·영수증 (적응형 이진화 + 머리글·바닥글 제거)",
  },
  exam: {
    filters: ["sharpen"],
    removeHeaderFooter: true,
    description: "수능·시험지 (획 선명화 + 머리글·바닥글 제거)",
  },
  table: {
    filters: ["sharpen"],
    removeHeaderFooter: false,
    description: "통계·회계 복합 표 문서 (획 선명화 + 표 격자 보존)",
  },
} as const;

/** 필터 이름 배열을 Rust 비트마스크로 변환 */
export function resolveImageFilterMask(filters?: readonly ImageFilterName[]): number {
  if (!filters || filters.length === 0) return 0;
  let mask = 0;
  for (const name of filters) {
    if (name === "shadow") mask |= IMAGE_FILTER_BITS.shadow;
    else if (name === "unrule") mask |= IMAGE_FILTER_BITS.unrule;
    else if (name === "sharpen") mask |= IMAGE_FILTER_BITS.sharpen;
    else if (name === "sauvola") mask |= IMAGE_FILTER_BITS.sauvola;
  }
  return mask;
}
