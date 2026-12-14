//! 분리형 네이티브 가속기(`synapse_snn_accel`) 전역 상수 및 탐색 경로 설정

/// 메가배치 폭 정렬 버킷 (픽셀)
pub const ACCEL_WIDTH_BUCKETS: [usize; 9] = [64, 128, 192, 256, 320, 384, 464, 640, 1024];
/// GPU 단일 디스패치 최대 라인 수
pub const MAX_GPU_BATCH_LINES: usize = 256;
/// GPU 커널 오프로드 최소 행렬 토큰 수 (소배치는 CPU SIMD가 오버헤드 없이 더 빠름)
pub const GPU_CTC_MIN_TOTAL_STEPS: usize = 128;
/// 멀티라인 배치 CPU 병렬 워커 상한
pub const ACCEL_MAX_CPU_WORKERS: usize = 16;

/// NVIDIA CUDA 동적 라이브러리 후보 이름
#[cfg(windows)]
pub const CUDA_DRIVER_CANDIDATES: &[&str] = &["nvcuda.dll"];
#[cfg(not(windows))]
pub const CUDA_DRIVER_CANDIDATES: &[&str] = &["libcuda.so.1", "libcuda.so"];

#[cfg(windows)]
pub const NVRTC_CANDIDATES: &[&str] = &[
    "nvrtc64_120_0.dll",
    "nvrtc64_121_0.dll",
    "nvrtc64_122_0.dll",
    "nvrtc64_124_0.dll",
    "nvrtc64_126_0.dll",
    "nvrtc64_118_0.dll",
    "nvrtc64.dll",
];
#[cfg(not(windows))]
pub const NVRTC_CANDIDATES: &[&str] = &["libnvrtc.so.12", "libnvrtc.so.11.2", "libnvrtc.so"];

/// AMD ROCm/HIP 동적 라이브러리 후보 이름 (최신 ROCm 7.x 우선)
#[cfg(windows)]
pub const HIP_DRIVER_CANDIDATES: &[&str] = &[
    "amdhip64_7.dll",
    "amdhip64_6.dll",
    "amdhip64.dll",
];
#[cfg(not(windows))]
pub const HIP_DRIVER_CANDIDATES: &[&str] = &["libamdhip64.so.7", "libamdhip64.so.6", "libamdhip64.so"];

#[cfg(windows)]
pub const HIPRTC_CANDIDATES: &[&str] = &[
    "hiprtc0702.dll",
    "hiprtc0701.dll",
    "hiprtc0700.dll",
    "hiprtc0605.dll",
    "hiprtc0604.dll",
    "hiprtc0602.dll",
    "hiprtc.dll",
];
#[cfg(not(windows))]
pub const HIPRTC_CANDIDATES: &[&str] = &["libhiprtc.so.7", "libhiprtc.so.6", "libhiprtc.so"];
