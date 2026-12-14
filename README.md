# Synapse Optic (`Synapse SNN-OCR v6.1`)

**89.35 MiB · `0B` FP32 · `Zero-ONNX` · 순수 CPU 정수 스파이킹 신경망(SNN) 한국어 문서 OCR 엔진**

Synapse Optic은 외부 클라우드 API나 GPU VLM, ONNX 런타임 없이 **순수 Rust 정수 추론기(`INT8` / `Q12` / `Q20`)**만으로 한국어 인쇄체·복합 표·수능 시험지·실사 손글씨 문서를 오프라인 로컬 CPU에서 인식하는 초경량 SNN-OCR 엔진입니다.

---

## 핵심 아키텍처 (`v6.1 Multi-Scale`)

- **무부동소수점·무ONNX 런타임**: 추론 경로 `fp32WeightBytes = 0`, `onnxLoaded = false`
- **멀티스케일 이원 피질 구조 (총 `89.35 MiB <= 100 MiB`)**:
  - **Parvo 고속 경로 (`H=32`, `19.67 MiB`)**: 고신뢰 인쇄·표 라인을 초고속 1차 처리
  - **Cortical 정밀 경로 (`H=48` 2D 3-Band Shared+Routed 4-Expert SNN-MoE, `68.18 MiB`)**: `print`, `table`, `handwriting`, `exam` 4대 도메인 전문가 + `464D` Q20 정수 라우터
  - **한국어 자모 언어 모델 (`1.50 MiB`)**: `synapse_kr_q12_cortex.snnlm` 기반 Q12 빔 디코딩
- **네이티브 Rust 문서 레이아웃 엔진**: Retina 저대비 연필 복구, V1 표 격자/병합(`rowspan`/`colspan`) 복원, XY-Cut++ 다단 읽기 순서 정렬, 2D 수식·원문자 스파이킹 인식기

---

## 공식 벤치마크 검증 결과 (`v0.0.1` / `v6.1`)

| 벤치마크 | 지표 | 결과 | 비고 |
| :--- | :--- | :---: | :--- |
| **`KoOCR-Bench v2.0c`** *(공개 877p)* | **v3 Total** | **`0.690`** | `google/gemma-4-26B` (`0.689`) 추월 |
| └ 세부 항목 | `tables` / `text` / `hand` / `order` | `0.797` / `0.672` / `0.335` / `0.899` | `hand` `v5(0.178)` 대비 `+88.2%` 향상 |
| **`KDoc-OCRBench-V2`** *(849 PDFs / 57,046 테스트)* | **Overall** | **`70.0% ± 0.7%`** | `GLM OCR (61.7%)` 대비 `+8.3%p` |
| └ 세부 항목 | `baseline` / `absent` / `present` / `table` | `100.0%` / `82.1%` / `66.6%` / `31.4%` | `Long Text(66.6%)` PaddleOCR-VL(`66.2%`) 상회 |
| **AI-Hub 실사 손글씨 홀드아웃** *(424문장, Zero-Leakage)* | `1 - CER` / 라우터 정확도 | **`0.62935`** / **`99.06%`** | `v6(0.18958)` 대비 `3.32배` 향상 |
| **4도메인 순수 Rust 홀드아웃** *(1,890라인)* | `1 - CER` | **`0.92157`** | `print 0.9858` · `table 0.9936` · `exam 0.9776` |

---

## 빠른 시작 (`v0.0.1` 릴리즈 에셋 사용)

GitHub Releases에서 아래 2개 패키지를 내려받아 같은 작업 폴더에 압축 해제합니다.

1. `synapse-optic-v0.0.1-win-x64.zip`: Windows x64 실행 파일(`optic-ocr.exe`) 및 Rust 네이티브 DLL(`synapse_snn_ocr.dll`, `synapse_snn_accel.dll`)
2. `synapse-snn-ocr-v6.1-weights-int8.zip`: 순수 정수 가중치 팩(`native-ocr/weights/` 하위에 배치)

### 소스에서 빌드 및 테스트 (Bun + Rust)

```powershell
# 1. Rust 네이티브 라이브러리 빌드 및 테스트
cargo test --manifest-path native-ocr/Cargo.toml
cargo build --release --manifest-path native-ocr/Cargo.toml
cargo build --release --manifest-path native-accel/Cargo.toml

# 2. 의존성 설치 · 테스트 · 빌드 (Bun 필수)
bun install
bun test
bun run build
bun run build:cli
```

---

## 라이선스

MIT License ([LICENSE](./LICENSE))
