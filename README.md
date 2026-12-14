# Synapse Optic (`Synapse SNN-OCR v6.1`)

**89.35 MiB · `0B` FP32 · `Zero-ONNX` · 순수 CPU 정수 스파이킹 신경망(SNN) 한국어 문서 OCR 엔진**

Synapse Optic은 외부 클라우드 API·GPU VLM·ONNX 런타임 없이 **순수 Rust 정수 추론기(`INT8` / `Q12` / `Q20`)**만으로 한국어 인쇄체·복합 표·수능 시험지·실사 손글씨·한글(HWP/HWPX)·PDF·오피스 문서를 오프라인 로컬 환경에서 인식·변환하는 초경량 엔진입니다.

- **단독 실행 파일(`optic-ocr.exe`) 완전체 지원**: `kordoc` + `cfb` + `hayro-pdf.wasm` 및 Rust 네이티브 범용 이미지 디코더(`PNG/JPG/WEBP/BMP/GIF/TIFF`)가 내장되어 `node_modules`·`sharp` 없이 모든 문서 형식을 1줄 명령어로 처리합니다.
- **무부동소수점·무ONNX 런타임**: `fp32WeightBytes = 0`, `onnxLoaded = false`, 멀티스케일 전체 가중치 `89.35 MiB <= 100 MiB`

---

## 빠른 설치 (Windows x64)

[GitHub Releases (`v0.0.1`)](https://github.com/synapse-sn/synapse-optic/releases/tag/v0.0.1)에서 아래 두 파일을 내려받아 **같은 폴더에 압축 해제**합니다.

1. `synapse-optic-v0.0.1-win-x64.zip`: `optic-ocr.exe`, `synapse_snn_ocr.dll`, `synapse_snn_accel.dll`
2. `synapse-snn-ocr-v6.1-weights-int8.zip`: `v6.1` 멀티스케일 순수 정수 가중치 팩 (`native-ocr/weights/`)

```powershell
# 설치 및 가중치 자동 인식 점검
.\optic-ocr.exe doctor
```

---

## 전체 명령어 가이드

### 1. 한눈에 보는 자주 쓰는 명령어

> 옵션 없이 파일만 넘기면 **`v6.1` 순수 정수 모드**로 자동 실행되어 원본과 같은 폴더에 `.md` 파일로 저장됩니다.

| 원하는 작업 | 명령어 |
| :--- | :--- |
| **이미지 → `.md` 자동 저장** *(PNG/JPG/WEBP/TIFF 등)* | `optic-ocr 문서.png` / `optic-ocr 사진.jpg` |
| **한글 문서 → `.md` 자동 저장** *(HWP/HWPX/HWPML)* | `optic-ocr 공문서.hwp` / `optic-ocr 신청서.hwpx` |
| **PDF → `.md` 자동 저장** *(텍스트·스캔 자동 분기)* | `optic-ocr 보고서.pdf` |
| **머리글·바닥글·쪽번호 제거 후 저장** | `optic-ocr 보고서.pdf -c` |
| **오피스 문서 여러 개 한 번에 변환** | `optic-ocr 기획서.docx 실적.xlsx 발표.pptx` |
| **파일 저장 없이 터미널에 바로 출력** | `optic-ocr 사진.jpg -p` |
| **로그 없이 순수 결과 텍스트만 출력** *(파이프·복사용)* | `optic-ocr 사진.jpg -p -q` |
| **JSON 형식으로 저장** | `optic-ocr 표.png -j` |
| **순수 텍스트(`.txt`)로 저장** | `optic-ocr 공문서.hwp -t` |
| **저장 위치·파일명 직접 지정** | `optic-ocr 보고서.pdf -o 결과.md` |
| **폴더 전체(하위 폴더 포함) 일괄 변환** | `optic-ocr 문서폴더 -r -o 결과폴더` |
| **노트 손글씨 (그림자·공책줄 제거 프리셋)** | `optic-ocr 노트.jpg -P hand` |
| **스마트폰 실사 문서 (그림자 제거·거짓 표 차단)** | `optic-ocr 사진.jpg -P photo` |
| **개별 전처리 필터 직접 조합** | `optic-ocr 사진.jpg -F shadow,unrule` |
| **표준입력(`stdin`) 파이프 처리** | `Get-Content -Raw -Encoding Byte 문서.png \| optic-ocr - -p` |

---

### 2. 서브커맨드 목록

| 명령어 | 설명 | 예시 |
| :--- | :--- | :--- |
| `ocr <파일\|폴더...>` *(기본, 생략 가능)* | 문서·이미지 OCR 및 마크다운/텍스트/JSON 변환 | `optic-ocr 문서.pdf` |
| `line <이미지>` | 단일 텍스트 라인(크롭 PNG) 초고속 SNN 인식 | `optic-ocr line 한줄.png` |
| `layout <이미지>` | Retina 여백·표 격자·다단 읽기 순서 레이아웃만 JSON 분석 | `optic-ocr layout 문서.png` |
| `doctor` | 네이티브 DLL, `v6.1` 가중치, `kordoc`, 이미지 디코더, 가속기 점검 | `optic-ocr doctor` |

---

### 3. 단축 옵션 (자주 쓰는 옵션)

| 옵션 | 단축키 | 설명 |
| :--- | :---: | :--- |
| `--print`, `--stdout` | `-p` | 파일로 저장하지 않고 터미널(표준출력)로 바로 출력 |
| `--output <경로>` | `-o` | 출력 파일 경로 또는 배치 저장 폴더 지정 (생략 시 원본 옆 자동 저장) |
| `--clean`, `--remove-header-footer` | `-c` | 페이지 머리글·바닥글·쪽번호 자동 제거 |
| `--json` | `-j` | 출력 형식을 JSON으로 지정 (`-f json`과 동일) |
| `--txt`, `--text` | `-t` | 출력 형식을 순수 텍스트로 지정 (`-f txt`와 동일) |
| `--md` | `-md` | 출력 형식을 마크다운으로 지정 (`-f md`, 기본값) |
| `--format <md\|txt\|json>` | `-f` | 출력 형식 직접 지정 (`markdown`, `text`, `json`도 허용) |
| `--recursive` | `-r` | 폴더 입력 시 하위 디렉터리까지 재귀 탐색해 일괄 변환 |
| `--preset <이름>` | `-P` | 문서 유형별 최적 필터 프리셋 (`photo` \| `hand` \| `scan` \| `exam` \| `table`) |
| `--filter <목록>` | `-F` | 착탈식 순수 정수 필터 조합 (`shadow`, `unrule`, `sharpen`, `sauvola`, `no-table`) |
| `--quiet` | `-q` | 진행률·메모리·토큰 로그(`stderr`) 숨김 (스크립트/파이프용) |
| `--version` | `-v` | CLI 버전 출력 |
| `--help` | `-h` | 명령어 도움말 출력 |

---

### 4. 고급 옵션

| 옵션 | 기본값 | 설명 |
| :--- | :---: | :--- |
| `-m, --mode <모드>` | `snn_v2` | 추론 모드: `snn_v2` (Zero-ONNX 기본) \| `biophys_hybrid` \| `snn_only` |
| `--weights <경로>` | `v6.1` 자동 | `.snnbin` 가중치 파일 경로 직접 지정 |
| `--zero-fp32` | 자동 활성 | 100% 무부동소수점(`SNI8` 순수 정수) 가중치 강제 선택 |
| `--md-weights <경로>` | 자동 탐색 | 도메인별 Markdown 가중치 팩(`.weights.md`) 적용 (복수 지정 가능) |
| `--html-headings` | `false` | 제목을 Markdown `#` 대신 HTML `<h1>`/`<h2>`로 출력 |
| `--no-html-tables` | `false` | 표를 HTML `<table>` 대신 일반 마크다운 표로 출력 |
| `--no-korean` | `false` | 한국어 문서 특화 자모·기호 복원 및 외국어 가드 비활성화 |
| `--borderless-tables` | `false` | 디지털 PDF 무선 수치표 복원 활성화 (`snn_v2`) |
| `--rpi` | `false` | Raspberry Pi / 저전력 엣지 프로파일 (`CPU`, `2`스레드, 장변 `1680px` 제한) |
| `--threads <수>` | 자동 | Rust 병렬 추론 스레드 수 상한 지정 |
| `--no-early-exit` | `false` | 동적 타임스텝 조기 종료(`T=2`) 비활성화 (`T=4` 고정) |
| `--accel <백엔드>` | `auto` | Zero-ONNX 가속 백엔드: `auto` \| `cuda` \| `rocm` \| `wgpu` \| `cpu` |
| `--lib <경로>` | 자동 탐색 | `synapse_snn_ocr.dll`/`.so` 경로 직접 지정 |
| `--accel-lib <경로>` | 자동 탐색 | `synapse_snn_accel.dll`/`.so` 경로 직접 지정 |

---

### 5. 지원 파일 형식

- **이미지**: `.png`, `.jpg`, `.jpeg`, `.webp`, `.tif`, `.tiff`, `.bmp`, `.gif`, `.avif`, `.heic`
- **한글 문서**: `.hwp`, `.hwpx`, `.hwpml`
- **PDF & 오피스**: `.pdf` *(텍스트층·스캔 이미지 자동 분기)*, `.docx`, `.xls`, `.xlsx`, `.pptx`

---

## 공식 벤치마크 검증 결과 (`v0.0.1` / `v6.1`)

| 벤치마크 | 지표 | 결과 | 비고 |
| :--- | :--- | :---: | :--- |
| **`KoOCR-Bench v2.0c`** *(공개 877p)* | **v3 Total** | **`0.690`** | `google/gemma-4-26B` (`0.689`) 추월 |
| └ 세부 항목 | `tables` / `text` / `hand` / `order` | `0.797` / `0.672` / `0.335` / `0.899` | `hand` `v5(0.178)` 대비 `+88.2%` 향상 |
| **`KDoc-OCRBench-V2`** *(849 PDFs / 57,046 테스트)* | **Overall** | **`70.0% ± 0.7%`** | `GLM OCR (61.7%)` 대비 `+8.3%p` |
| └ 세부 항목 | `baseline` / `absent` / `present` / `table` | `100.0%` / `82.1%` / `66.6%` / `31.4%` | `Long Text(66.6%)` PaddleOCR-VL(`66.2%`) 상회 |
| **AI-Hub 실사 손글씨 홀드아웃** *(424문장, 무누출)* | `1 - CER` / 라우터 정확도 | **`0.62935`** / **`99.06%`** | `v6(0.18958)` 대비 `3.32배` 향상 |
| **4도메인 순수 Rust 홀드아웃** *(1,890라인)* | `1 - CER` | **`0.92157`** | `print 0.9858` · `table 0.9936` · `exam 0.9776` |

---

## 소스에서 빌드 및 TypeScript API 사용

```powershell
git clone https://github.com/synapse-sn/synapse-optic.git
cd synapse-optic
bun install

# 1. Rust 네이티브 라이브러리 빌드 및 테스트
cargo test --manifest-path native-ocr/Cargo.toml
cargo build --release --manifest-path native-ocr/Cargo.toml
cargo build --release --manifest-path native-accel/Cargo.toml

# 2. 테스트 · 라이브러리 빌드 · 단독 실행 파일(optic-ocr.exe) 빌드
bun test
bun run build
bun run build:cli
```

```ts
import { readFileSync } from "node:fs";
import { SynapseSnnV2Engine } from "./src/snnOcr";

const engine = new SynapseSnnV2Engine({ zeroFp32: true });
const result = await engine.recognize(readFileSync("./문서.pdf"));
process.stdout.write(result.fullText);
```

---

## 라이선스

MIT License ([LICENSE](./LICENSE))
