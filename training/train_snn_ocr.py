"""
Synapse SNN-OCR 하드웨어 독립형(ROCm-Free 순수 CPU / MPS / CUDA / ROCm 겸용) 학습 엔트리포인트
- ROCm이 전혀 없는 일반 PC·노트북·CI 서버에서도 `--device cpu` 또는 기본값(`--device auto`)으로 즉시 동작합니다.
"""

from train_rocm_snn_ocr import main

if __name__ == "__main__":
    main()
