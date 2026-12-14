/**
 * 순수 이산 정수 학습기 (Zero-FP32 / Zero-BF16 / Zero-I16-Master) 전역 설정 상수
 */
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const MODULE_DIR = dirname(fileURLToPath(import.meta.url));
const OPTIC_ROOT = resolve(MODULE_DIR, "..", "..");

const TRAINER_LIB_FILENAME =
  process.platform === "win32"
    ? "synapse_snn_trainer.dll"
    : process.platform === "darwin"
      ? "libsynapse_snn_trainer.dylib"
      : "libsynapse_snn_trainer.so";

export const SNN_TRAINER_CONFIG = {
  /** Rust 순수 이산 정수 학습기 동적 라이브러리 탐색 후보 */
  TRAINER_LIB_CANDIDATES: [
    ...(process.env.SYNAPSE_SNN_TRAINER_LIB ? [process.env.SYNAPSE_SNN_TRAINER_LIB] : []),
    join(OPTIC_ROOT, "native-trainer", "target", "release", TRAINER_LIB_FILENAME),
    join(OPTIC_ROOT, "native-trainer", "target", "debug", TRAINER_LIB_FILENAME),
    resolve(process.cwd(), "optic", "native-trainer", "target", "release", TRAINER_LIB_FILENAME),
    resolve(process.cwd(), "native-trainer", "target", "release", TRAINER_LIB_FILENAME),
  ] as readonly string[],

  /** 기본 SNDet v2 순수 정수 가중치 출력 경로 */
  DEFAULT_DET2D_OUT_PATH: join(OPTIC_ROOT, "native-ocr", "weights", "synapse_det_v2_int8.snndet2"),

  /** 2D 검출기 그리드 축소 배율 및 출력 채널 수 */
  DET2D_GRID_STRIDE: 4,
  DET2D_OUT_CHANNELS: 4,

  /** 기본 정수 확률 전이 분모 시프트 스케줄 (초반 빠른 탐색 -> 후반 정밀 수렴) */
  DET2D_STEP_SHIFTS: [5, 6, 7] as readonly number[],
  SNI8_CONTINUAL_STEP_SHIFT: 4,

  /** 심층 순수 정수 학습 계층 비트마스크 (native-trainer/src/snni8_continual_trainer.rs 와 1:1 일치) */
  LAYER_MASKS: {
    CTC_HEAD: 1 << 0,
    FF2: 1 << 1,
    OUT_PROJ: 1 << 2,
    POS_DWCONV: 1 << 3,
    FF1: 1 << 4,
    CONV4: 1 << 5,
    RESIDUAL_AND_HEAD: (1 << 0) | (1 << 1) | (1 << 2) | (1 << 3),
    ALL_DEEP: (1 << 0) | (1 << 1) | (1 << 2) | (1 << 3) | (1 << 4) | (1 << 5),
  },

  /** 인메모리 합성 문서 기본 패치 크기 (4의 배수) */
  SYNTH_PAGE_WIDTH: 192,
  SYNTH_PAGE_HEIGHT: 160,

  /** 한글 자모 어휘집 규격 (native-ocr/src/config.rs 와 1:1 일치) */
  VOCAB: {
    BLANK_ID: 0,
    CHOSEONG_OFFSET: 1,
    CHOSEONG: "ㄱㄲㄴㄷㄸㄹㅁㅂㅃㅅㅆㅇㅈㅉㅊㅋㅌㅍㅎ",
    JUNGSEONG_OFFSET: 20,
    JUNGSEONG: "ㅏㅐㅑㅒㅓㅔㅕㅖㅗㅘㅙㅚㅛㅜㅝㅞㅟㅠㅡㅢㅣ",
    JONGSEONG_OFFSET: 41,
    JONGSEONG: "ㄱㄲㄳㄴㄵㄶㄷㄹㄺㄻㄼㄽㄾㄿㅀㅁㅂㅄㅅㅆㅇㅈㅊㅋㅌㅍㅎ",
    OTHER_OFFSET: 68,
    OTHER_CHARS:
      " 0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz.,:%()[]-+*/=·~?!'\"<>@#&;_㉠㉡㉢㉣㉤ⓐⓑⓒⓓⓔ①②③④⑤⑥⑦⑧⑨⑩±×÷≤≥℃㎡㎎㎏‰§※「」『』【】〔〕〈〉《》—…ㆍ□■○●△▲▼◇◆★☆→←↑↓↔⇒∈⊂∪∩√∞≠≈°′″ℓ㎠㎢㎥㎍㎖㎗㎉㉥㉦㉧㉨㉩㉪㉫㉬㉭⑪⑫⑬⑭⑮ⅠⅡⅢⅣⅤⅥⅦⅧⅨⅩ{}|\\^$₩",
  },
} as const;
