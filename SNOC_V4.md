# SNOC v4: Zero-ONNX SNN-MoE 실험 경로

기본 `snn_v2` 모드는 기존 SNOC v3를 유지한다. v4는 `--weights <파일>`로 선택한다. 아래의 90%는 목표치이며, v4의 품질·성능 측정 결과가 아니다.

## 구현 범위

- Conv1~3 및 스템의 LIF leak을 공유한다. Conv3 스파이크의 시점별 밀도 4개와 사분면별 밀도 4개를 계산하고, 학습 가능한 4×9 선형 readout으로 각 줄의 Top-1 전문가를 고른다. 동점은 인쇄 전문가 우선이다.
- 인쇄, 표·숫자, 손글씨, 시험지 순으로 독립 Conv4/SDSA/CTC 가중치를 저장한다. 줄당 하나의 전문가만 실행하고, 폭이 긴 줄을 나누는 기존 경로는 조각별로 선택한다. v4 라우팅에는 T=4가 필요하므로 T=2 조기 종료를 쓰지 않는다.
- 가속기에서는 전문가별로 배치하고, 조건이 맞는 버킷만 기존 ROCm/CUDA CTC 커널로 넘긴다. 스템과 SDSA는 동일한 CPU/SIMD 경로에서 계산한다. 미지원·소형 버킷은 CPU로 돌아간다. 디스패치 수와 총 지연시간은 실측이 필요하다.
- 현재 v3 크기로 네 개의 후반부 전체를 복제하면 `80,541,804` bytes (`76.8 MiB`)다. 계산 활성화와 메모리 상주는 별개이며, 이 구현은 가중치를 선로딩한다. 45~65 MB 목표에는 더 작은 전문가, 추가 공유 또는 별도 압축이 필요하다.
- 무선 표 실험은 **텍스트층 PDF**에서 셀별 bbox가 있고, 헤더와 수치 열을 포함한 3행 이상이 정렬된 경우에만 동작한다. 기존 HTML 표와 코드 블록을 보호하고, 원본 셀이 동일한 순서로 한 번만 연속 등장할 때만 치환한다. 스캔의 무선·점선 표 픽셀 분할, 병합 셀 추론, 토큰 단위 MoE, dilated 손글씨 백본, mmap 적재는 이번 구현 범위 밖이다.

## 독립 도메인 데이터로 학습

`train_snn_moe_domains.py`는 학습 완료 v3의 PyTorch `state_dict`를 불러오고 Conv1~3의 Conv/BN/LIF를 고정한다. 나머지 네 갈래를 CTC로 따로 파인튜닝한다. `--fit-router`는 **train** 스템 특징에만 게이트를 맞춘다. 이 옵션이 없으면 라우터가 항상 인쇄 전문가를 고르므로 모델이나 패킹의 스모크 테스트에만 적합하다.

외부에서 준비한 라인 크롭과 정답으로 JSONL을 만든다. 기존 벤치마크는 학습 또는 튜닝 매니페스트에 넣지 않는다. 같은 원본 문서에서 나온 모든 줄에는 같은 `source_id`를 주고 같은 split에 넣는다. `print`, `table`, `handwriting`, `exam` 각각의 독립 `train` 및 `val` 원본이 필요하다. 학습에는 PyTorch와 Pillow가 필요하며, 로컬 학습 환경을 사용한다. 아래는 JSONL 한 줄의 예시다.

```json
{"image":"crops/doc001-line071.png","text":"합계 1,234.50","domain":"table","split":"train","source_id":"doc001"}
```

```powershell
python training/train_snn_moe_domains.py `
  --checkpoint training/stage_b_snn_v3_20mb.pt `
  --manifest data/domains.jsonl --out-dir runs/snoc-v4 --fit-router
```

독립적으로 준비한 v3 전문가 파일을 합칠 수도 있다. 모두 같은 텐서 치수와 **바이트 단위로 동일한 공유 스템**을 가져야 한다. 기존 v3 단일 가중치는 덮어쓰지 않는다.

```powershell
python training/pack_snoc_v4.py --print print.snnbin --table table.snnbin `
  --handwriting handwriting.snnbin --exam exam.snnbin --router router.json --out moe.snnbin
```

포맷은 little endian이다. 순서는 `SNOC`, `u32 version=4`, v3 치수 및 스템 leak/attention scale 헤더, v3 Conv1~3 바이트, `4 × (8 가중치 + 1 bias)` f32, 그리고 `[expert leak f32, Conv4~CTC]`를 네 번이다. 헤더와 전문가 레이아웃은 동일 크기의 v3에서 파생했다.

## 빌드와 v3/v4 비교

```powershell
cargo test --manifest-path native-ocr/Cargo.toml
cargo test --manifest-path native-accel/Cargo.toml
cargo build --release --manifest-path native-ocr/Cargo.toml
cargo build --release --manifest-path native-accel/Cargo.toml
node tests/borderless-table-refiner.test.mjs
python -m unittest discover -s training -p 'test_pack_snoc_v4.py'
bun run build:cli
bun cli.ts image.png -m snn_v2 --weights runs/snoc-v4/moe.snnbin
bun cli.ts digital.pdf -m snn_v2 --borderless-tables
```

두 Rust 라이브러리를 같은 소스에서 빌드해 사용한다. 비교군은 (1) v3 단독 (2) v4 단독 (3) v3 + 무선 표 복원 (4) v4 + 무선 표 복원이다. `SYNAPSE_SNN_BENCH_WEIGHTS`에는 가중치 절대 경로를 준다. 기존 v3 평가 파일과 섞이지 않게 v4와 표 복원에 별도 이름을 붙인다.

```powershell
$env:SYNAPSE_SNN_BENCH_WEIGHTS = (Resolve-Path runs/snoc-v4/moe.snnbin).Path
bun benchmarks/run_kdoc_ocrbench_v2.ts --mode snn-v2 --candidate synapse-snn-v4
$env:SYNAPSE_KDOC_BORDERLESS_TABLES = '1'
bun benchmarks/run_kdoc_ocrbench_v2.ts --mode snn-v2 --candidate synapse-snn-v4-borderless
Remove-Item Env:SYNAPSE_KDOC_BORDERLESS_TABLES
$env:SYNAPSE_KOOCR_MODE = 'snn_v2'
bun benchmarks/run_official_koocr_hybrid.ts
```

KDoc 요약의 `textLayerDocuments`/`rasterOcrDocuments`를 반드시 함께 본다. 텍스트층에서 끝난 PDF에는 SNN 전문가가 실행되지 않는다. KDoc의 전체 첫 페이지를 이미지 OCR로 비교하려면 무선 표 복원 플래그와 별도로 `SYNAPSE_KDOC_FORCE_RASTER=1`을 설정한다. KoOCR은 독립 이미지 데이터에서 도메인별 CER과 표 지표를, 라우터는 도메인별 혼동과 실제 OCR 정답 기준의 전문가 상한(oracle)을 평가한다. 성능은 동일 장비에서 GPU/CPU별 콜드 시작·웜업 후 p50/p95 지연과 최고 RAM을 비교한다. 아키텍처만으로 90%나 간섭 0%를 가정하지 않는다.
