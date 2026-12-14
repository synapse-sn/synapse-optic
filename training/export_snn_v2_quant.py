#!/usr/bin/env python3
"""
Phase 2/3 학습 가중치 양자화 익스포터 (export_snn_v2_quant.py)
- FP32 NumPy 딕셔너리(.npz) 또는 PyTorch state_dict를 Rust `snn_v2_quant_loader.rs`의 `SNN2` INT8 포맷과
  `snn_2d_detector.rs`의 `SNDT`(.snndet) 바이너리 포맷으로 내보냅니다.
"""
from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path
import numpy as np

SNN2_MAGIC = b"SNN2"
SNN2_VERSION = 1
SNDET_MAGIC = b"SNDT"
SNDET_VERSION = 1


def export_snn2_int8(
    tensors: dict[str, np.ndarray],
    vocab: list[str],
    out_path: Path,
) -> dict[str, float]:
    """2D 가중치 행렬들을 행별 대칭 INT8 양자화하여 SNN2 바이너리로 저장."""
    fp32_bytes = 0
    buf = bytearray()
    buf.extend(SNN2_MAGIC)
    buf.extend(struct.pack("<III", SNN2_VERSION, len(vocab), len(tensors)))

    for tok in vocab:
        tb = tok.encode("utf-8")
        buf.extend(struct.pack("<I", len(tb)))
        buf.extend(tb)

    for name, arr in tensors.items():
        w = np.asarray(arr, dtype=np.float32)
        if w.ndim == 1:
            w = w.reshape(1, -1)
        elif w.ndim > 2:
            w = w.reshape(w.shape[0], -1)
        rows, cols = w.shape
        fp32_bytes += rows * cols * 4

        max_abs = np.max(np.abs(w), axis=1)
        scales = np.where(max_abs > 1e-12, max_abs / 127.0, 1.0).astype(np.float32)
        q = np.clip(np.round(w / scales[:, None]), -127, 127).astype(np.int8)

        nb = name.encode("utf-8")
        buf.extend(struct.pack("<III", len(nb), rows, cols))
        buf.extend(nb)
        buf.extend(scales.tobytes())
        buf.extend(q.tobytes())

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(buf)
    quant_bytes = len(buf)
    return {
        "fp32_mb": round(fp32_bytes / (1024 * 1024), 3),
        "snn2_mb": round(quant_bytes / (1024 * 1024), 3),
        "compression_ratio": round(fp32_bytes / max(1, quant_bytes), 2),
    }


def export_snndet_v1(
    filter_weights: np.ndarray,
    readout_weights: np.ndarray,
    readout_bias: float,
    out_path: Path,
    grid_stride: int = 4,
    lif_steps: int = 4,
    leak: float = 0.72,
    theta: float = 0.85,
) -> int:
    """3x3 V1-LIF 필터 뱅크와 Readout 가중치를 `.snndet` 바이너리로 저장."""
    fw = np.asarray(filter_weights, dtype=np.float32)
    rw = np.asarray(readout_weights, dtype=np.float32).reshape(-1)
    assert fw.size == rw.size * 9, "filter_weights 크기는 num_filters * 9 이어야 합니다."

    buf = bytearray()
    buf.extend(SNDET_MAGIC)
    buf.extend(
        struct.pack(
            "<IIIIfff",
            SNDET_VERSION,
            grid_stride,
            lif_steps,
            rw.size,
            float(leak),
            float(theta),
            float(readout_bias),
        )
    )
    buf.extend(fw.reshape(-1).tobytes())
    buf.extend(rw.tobytes())

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(buf)
    return len(buf)


def main() -> None:
    parser = argparse.ArgumentParser(description="Synapse SNN v2 INT8 / SNDet 익스포터")
    parser.add_argument("--npz", required=True, help="입력 NumPy .npz 가중치 파일")
    parser.add_argument("--vocab", required=True, help="JSON 문자열 배열 vocab 파일")
    parser.add_argument("--out", required=True, help="출력 .snnbin (SNN2) 경로")
    args = parser.parse_args()

    npz = np.load(args.npz)
    tensors = {k: npz[k] for k in npz.files}
    vocab = json.loads(Path(args.vocab).read_text(encoding="utf-8"))
    stats = export_snn2_int8(tensors, vocab, Path(args.out))
    print("SNN2 INT8 익스포트 완료:", json.dumps(stats, ensure_ascii=False))


if __name__ == "__main__":
    main()
