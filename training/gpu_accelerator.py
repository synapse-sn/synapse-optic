"""
Synapse SNN-OCR Zero-ONNX 학습 하드웨어 자동 인식 및 VRAM 메가배치 가속 모듈
- NVIDIA GPU 감지 시: CUDA + TF32 + bfloat16 AMP 자동 활성화
- AMD Radeon GPU 감지 시: ROCm / HIP + 외장 그래픽카드 우선 선택 + bfloat16 AMP 자동 활성화
- Apple Silicon 감지 시: MPS 자동 활성화
- GPU 미설치 환경: 멀티코어 CPU 자동 안전 폴백
"""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import os
import random
from typing import Callable, Dict, Iterator, List, Optional, Tuple

import numpy as np
import torch

# Windows ROCm WDDM 메모리 단편화 및 MIOpen 초기 탐색 지연 방지 기본값
os.environ.setdefault("MIOPEN_FIND_MODE", "FAST")
os.environ.setdefault("PYTORCH_ALLOC_CONF", "max_split_size_mb:256")

# 전역 상수 (하드코딩 방지를 위한 환경 변수 오버라이드 지원)
MIN_VRAM_MB_FOR_PRELOAD: int = int(os.environ.get("SYNAPSE_SNN_PRELOAD_MIN_VRAM_MB", "24576"))
MAX_DATASET_WORKERS: int = int(os.environ.get("SYNAPSE_SNN_DATA_WORKERS", "8"))
DISCRETE_GPU_KEYWORDS: Tuple[str, ...] = (
    "rx ",
    "rtx",
    "gtx",
    "radeon pro",
    "instinct",
    "tesla",
    "a100",
    "h100",
    "l40",
)


@dataclass(frozen=True)
class TrainingAcceleratorInfo:
    """자동 감지된 SNN 학습 하드웨어 가속기 메타데이터 (ONNX 미사용)"""

    onnx_loaded: bool
    selected_backend: str  # "cuda" | "rocm" | "mps" | "cpu"
    vendor: str
    device: torch.device
    device_name: str
    vram_total_mb: int
    bf16_amp_enabled: bool
    tf32_enabled: bool
    hip_version: Optional[str]
    cuda_version: Optional[str]
    fallback_reason: Optional[str]


def _score_torch_gpu(dev_idx: int) -> Tuple[int, str, int]:
    """내장 그래픽(iGPU)보다 외장 GPU(RX 9060 XT / RTX 등)를 우선 선택하기 위한 점수 산정"""
    try:
        props = torch.cuda.get_device_properties(dev_idx)
        name = str(props.name)
        vram_mb = int(props.total_memory // (1024 * 1024))
    except Exception:
        name = str(torch.cuda.get_device_name(dev_idx))
        vram_mb = 0

    lower = name.lower()
    bonus = 1_000_000 if any(k in lower for k in DISCRETE_GPU_KEYWORDS) else 0
    return bonus + vram_mb, name, vram_mb


def detect_training_accelerator(requested: str = "auto") -> TrainingAcceleratorInfo:
    """
    요청 백엔드('auto' | 'cuda' | 'rocm' | 'mps' | 'cpu')에 따라 최적 하드웨어를 자동 판별합니다.
    예외가 발생하더라도 중단 없이 한국어 사유와 함께 CPU로 안전하게 폴백합니다.
    """
    req = (requested or "auto").strip().lower()
    cpu_threads = max(1, os.cpu_count() or 4)
    hip_ver = getattr(torch.version, "hip", None)
    cuda_ver = getattr(torch.version, "cuda", None)

    if req == "cpu":
        torch.set_num_threads(cpu_threads)
        return TrainingAcceleratorInfo(
            onnx_loaded=False,
            selected_backend="cpu",
            vendor="CPU",
            device=torch.device("cpu"),
            device_name=f"Pure-CPU ({cpu_threads} threads)",
            vram_total_mb=0,
            bf16_amp_enabled=False,
            tf32_enabled=False,
            hip_version=hip_ver,
            cuda_version=cuda_ver,
            fallback_reason=None,
        )

    try:
        if req in ("auto", "cuda", "rocm") and torch.cuda.is_available():
            count = torch.cuda.device_count()
            best_idx = 0
            best_score = -1
            best_name = "GPU"
            best_vram = 0
            for idx in range(count):
                sc, nm, vm = _score_torch_gpu(idx)
                if sc > best_score:
                    best_score = sc
                    best_idx = idx
                    best_name = nm
                    best_vram = vm

            is_rocm = hip_ver is not None
            actual_backend = "rocm" if is_rocm else "cuda"
            vendor = "AMD" if is_rocm else "NVIDIA"

            if req == "cuda" and is_rocm:
                fallback_note = "CUDA가 요청되었으나 현재 시스템은 AMD ROCm 환경이므로 ROCm 백엔드로 자동 연결했습니다."
            elif req == "rocm" and not is_rocm:
                fallback_note = "ROCm이 요청되었으나 현재 시스템은 NVIDIA CUDA 환경이므로 CUDA 백엔드로 자동 연결했습니다."
            else:
                fallback_note = None

            dev = torch.device(f"cuda:{best_idx}")
            torch.cuda.set_device(dev)

            tf32_ok = False
            if not is_rocm:
                try:
                    torch.backends.cuda.matmul.allow_tf32 = True
                    torch.backends.cudnn.allow_tf32 = True
                    tf32_ok = True
                except Exception:
                    tf32_ok = False

            bf16_ok = False
            if os.environ.get("SYNAPSE_SNN_DISABLE_AMP", "0") != "1":
                try:
                    bf16_ok = bool(torch.cuda.is_bf16_supported())
                except Exception:
                    bf16_ok = False

            return TrainingAcceleratorInfo(
                onnx_loaded=False,
                selected_backend=actual_backend,
                vendor=vendor,
                device=dev,
                device_name=best_name,
                vram_total_mb=best_vram,
                bf16_amp_enabled=bf16_ok,
                tf32_enabled=tf32_ok,
                hip_version=hip_ver,
                cuda_version=cuda_ver,
                fallback_reason=fallback_note,
            )

        mps_backend = getattr(torch.backends, "mps", None)
        if req in ("auto", "mps") and mps_backend is not None and mps_backend.is_available():
            return TrainingAcceleratorInfo(
                onnx_loaded=False,
                selected_backend="mps",
                vendor="Apple",
                device=torch.device("mps"),
                device_name="Apple Silicon MPS",
                vram_total_mb=0,
                bf16_amp_enabled=False,
                tf32_enabled=False,
                hip_version=hip_ver,
                cuda_version=cuda_ver,
                fallback_reason=None,
            )

        reason = (
            f"요청한 GPU 백엔드('{req}')를 사용할 수 없어 멀티코어 CPU로 자동 전환했습니다."
            if req in ("cuda", "rocm", "mps")
            else None
        )
    except Exception as exc:
        reason = f"GPU 백엔드 초기화 중 예외가 발생하여 CPU로 안전 전환했습니다: {exc}"

    torch.set_num_threads(cpu_threads)
    return TrainingAcceleratorInfo(
        onnx_loaded=False,
        selected_backend="cpu",
        vendor="CPU",
        device=torch.device("cpu"),
        device_name=f"Pure-CPU ({cpu_threads} threads)",
        vram_total_mb=0,
        bf16_amp_enabled=False,
        tf32_enabled=False,
        hip_version=hip_ver,
        cuda_version=cuda_ver,
        fallback_reason=reason,
    )


def generate_dataset_parallel(
    chunk_generator_fn: Callable[[int, int], Dict[int, List[Tuple[np.ndarray, List[int], str]]]],
    total_count: int,
    base_seed: int,
    width_buckets: List[int],
) -> Dict[int, List[Tuple[np.ndarray, List[int], str]]]:
    """
    합성 한국어 라인 렌더링을 멀티워커 청크로 병렬 생성하여 데이터 준비 시간을 단축합니다.
    """
    if total_count <= 256:
        return chunk_generator_fn(total_count, base_seed)

    workers = min(MAX_DATASET_WORKERS, max(1, (os.cpu_count() or 4) // 2))
    if workers <= 1:
        return chunk_generator_fn(total_count, base_seed)

    per_worker = total_count // workers
    remainder = total_count % workers
    tasks: List[Tuple[int, int]] = []
    for w_id in range(workers):
        cnt = per_worker + (1 if w_id < remainder else 0)
        if cnt > 0:
            tasks.append((cnt, base_seed + w_id * 100_003))

    merged: Dict[int, List[Tuple[np.ndarray, List[int], str]]] = {bw: [] for bw in width_buckets}
    try:
        with ThreadPoolExecutor(max_workers=len(tasks)) as pool:
            futures = [pool.submit(chunk_generator_fn, cnt, sd) for cnt, sd in tasks]
            for fut in futures:
                part = fut.result()
                for bw, items in part.items():
                    merged.setdefault(bw, []).extend(items)
    except Exception as exc:
        raise RuntimeError(f"병렬 합성 데이터셋 생성 중 오류가 발생했습니다: {exc}") from exc

    return {bw: items for bw, items in merged.items() if len(items) > 0}


class VramBucketCache:
    """
    버킷별 uint8 [N, 32, W] 이미지를 사전 병합된 연속 텐서로 캐싱하여
    매 배치 파이썬 리스트/np.stack 오버헤드를 제거하고 WDDM 단편화 없이 고속 공급하는 배치 로더
    """

    def __init__(
        self,
        buckets: Dict[int, List[Tuple[np.ndarray, List[int], str]]],
        accel: TrainingAcceleratorInfo,
    ) -> None:
        self.buckets = buckets
        self.device = accel.device
        self.vram_resident = False
        self._gpu_imgs: Dict[int, torch.Tensor] = {}
        self._cpu_imgs: Dict[int, torch.Tensor] = {}
        self._targets: Dict[int, List[List[int]]] = {}
        self._texts: Dict[int, List[str]] = {}

        is_rocm_win = os.name == "nt" and accel.selected_backend == "rocm"
        allow_vram_preload = (
            accel.device.type == "cuda"
            and not is_rocm_win
            and accel.vram_total_mb >= MIN_VRAM_MB_FOR_PRELOAD
        )

        for bw, items in buckets.items():
            if not items:
                continue
            arr = np.stack([x[0] for x in items], axis=0)
            cpu_t = torch.from_numpy(arr).contiguous()
            self._targets[bw] = [x[1] for x in items]
            self._texts[bw] = [x[2] for x in items]
            if allow_vram_preload:
                try:
                    self._gpu_imgs[bw] = cpu_t.to(device=accel.device, dtype=torch.uint8)
                    self.vram_resident = True
                except Exception:
                    self._cpu_imgs[bw] = cpu_t
                    self.vram_resident = False
            else:
                self._cpu_imgs[bw] = cpu_t

    def iter_batches(
        self,
        batch_size: int,
        shuffle: bool,
        rng: random.Random,
        seq_stride: int = 4,
    ) -> Iterator[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, List[str]]]:
        """(x_device [B,1,32,W], tgts_device [B,T], in_lens_cpu, tgt_lens_cpu, texts) 반환"""
        plan: List[Tuple[int, List[int]]] = []
        for bw, items in self.buckets.items():
            idxs = list(range(len(items)))
            if shuffle:
                rng.shuffle(idxs)
            for s in range(0, len(idxs), batch_size):
                plan.append((bw, idxs[s : s + batch_size]))

        if shuffle:
            rng.shuffle(plan)

        stride_div = max(1, int(seq_stride))
        for bw, batch_indices in plan:
            b = len(batch_indices)
            seq_len = bw // stride_div
            in_lens_cpu = torch.full((b,), seq_len, dtype=torch.long)

            if self.vram_resident and bw in self._gpu_imgs:
                idx_gpu = torch.tensor(batch_indices, device=self.device, dtype=torch.long)
                u8_slice = self._gpu_imgs[bw].index_select(0, idx_gpu)
            else:
                idx_cpu = torch.tensor(batch_indices, dtype=torch.long)
                u8_slice = self._cpu_imgs[bw].index_select(0, idx_cpu).to(self.device)

            x_dev = (1.0 - u8_slice.to(torch.float32) * (1.0 / 255.0)).unsqueeze(1)
            all_tgts = self._targets[bw]
            all_txts = self._texts[bw]
            sub_ids = [all_tgts[i] for i in batch_indices]
            texts = [all_txts[i] for x_i in batch_indices for i in (x_i,)]

            tgt_lens_list = [len(ids) for ids in sub_ids]
            max_t = max(1, max(tgt_lens_list))
            tgts_2d = torch.ones((b, max_t), dtype=torch.long)
            for row_i, ids in enumerate(sub_ids):
                tgts_2d[row_i, : len(ids)] = torch.tensor(ids, dtype=torch.long)

            tgts_dev = tgts_2d.to(self.device)
            tgt_lens_cpu = torch.tensor(tgt_lens_list, dtype=torch.long)
            yield x_dev, tgts_dev, in_lens_cpu, tgt_lens_cpu, texts
