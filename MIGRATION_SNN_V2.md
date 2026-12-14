# Synapse Optic: Zero-ONNX · 곱셈-제로 SNN v2 전체 적용 번들 (원본 무수정)

기존 `synapseSnnOcr.ts`, `localSpecialistAdapter.ts`, `weights/specialists/*.onnx` 원본 파일은 전혀 건드리지 않고 `D:\synapse\optic\`에 그대로 압축 해제해 적용하는 통합 패키지입니다.

## 포함 파일 목록 (`D:\synapse\optic\` 기준 경로)

| 경로 | 역할 |
| --- | --- |
| `optic-ocr.exe` | Windows x64 실행 파일 (내장 Bun 런처, 별도 Bun 설치 없이 `cli.ts` 네이티브 실행) |
| `cli.ts` | v0.8.0 통합 CLI (`-m snn_v2` Zero-ONNX 모드, `-m biophys_hybrid` 원본 유지, 메모리·토큰·원인 진단, `--md-weights`) |
| `src/snnOcr/snnV2Engine.ts` | HWP/HWPX/DOCX/XLSX/PPTX/PDF `ocr: false` 순수 파싱 + 이미지 Rust SNN v2 엔진 |
| `src/snnOcr/mdWeightPack.ts` | `.weights.md` 마크다운 가중치 파서·다중 팩 병합기·HTML `<table>` 보호 교정 엔진 |
| `native-ocr/weights/packs/korean_default.weights.md` | 한국어 공문서·시험지 기본 마크다운 가중치 팩 (자동 로드) |
| `native-ocr/src/snn_mulfree_engine.rs` | **비양자화 · 곱셈-제로** Event-Driven Add-Only SNN + 1024-bit POPCNT HDC 분류기 |
| `native-ocr/src/snn_2d_detector.rs` | ONNX DBNet(`det.onnx`/`det_server.onnx`) 대체용 Rust 2D Spiking 텍스트 라인 검출기 |

## 바로 적용 및 실행 방법

1. 이 ZIP을 `D:\synapse\optic\`에 그대로 압축 해제합니다.
2. 환경 진단 및 Zero-ONNX 실행:
   ```powershell
   optic-ocr.exe doctor
   optic-ocr.exe "C:\Users\minse\Downloads\(붙임3) 레이저 가공기 사용 신청서.hwp" -m snn_v2 -o out.md
   optic-ocr.exe ./문서폴더 -r -m snn_v2 -o ./out_md
   ```
3. Rust 네이티브 모듈(`snn_mulfree_engine.rs`, `snn_2d_detector.rs`) 빌드 연결:
   `D:\synapse\optic\native-ocr\src\lib.rs` 상단에 아래 두 줄을 추가하고 `cargo build --release`를 실행하세요.
   ```rust
   pub mod snn_2d_detector;
   pub mod snn_mulfree_engine;
   ```
