//! 런타임 동적 GPU 자동 탐지(`CUDA` -> `ROCm/HIP` -> `CPU SIMD`) 및 GPU 커널 JIT/실행기
//! - 컴파일 타임 GPU SDK 하드 링크 0개 (드라이버 미설치/RPi 3B+ 환경에서도 안전 폴백)

use std::env;
use std::ffi::{c_char, c_int, c_uint, c_void, CStr, CString};
use std::path::PathBuf;
use std::sync::{Mutex, OnceLock};

use crate::config::{
    CUDA_DRIVER_CANDIDATES, HIPRTC_CANDIDATES, HIP_DRIVER_CANDIDATES, NVRTC_CANDIDATES,
};
use crate::dynlib::DynamicLibrary;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AccelBackendKind {
    Cuda,
    RocmHip,
    CpuSimd,
}

impl AccelBackendKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            AccelBackendKind::Cuda => "cuda",
            AccelBackendKind::RocmHip => "rocm",
            AccelBackendKind::CpuSimd => "cpu_simd",
        }
    }
}

#[derive(Debug, Clone)]
pub struct AccelDeviceInfo {
    pub selected_backend: AccelBackendKind,
    pub device_name: String,
    pub vendor: String,
    pub simd_isa: String,
    pub cuda_available: bool,
    pub cuda_device_name: String,
    pub rocm_available: bool,
    pub rocm_device_name: String,
    pub rocm_rtc_ready: bool,
    pub cuda_rtc_ready: bool,
    pub vram_total_mb: u64,
    pub runtime_lib_path: String,
    pub fallback_reason: Option<String>,
}

pub fn detect_cpu_simd_isa() -> String {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if std::is_x86_feature_detected!("avx512f") {
            return "x86_64-avx512".to_string();
        }
        if std::is_x86_feature_detected!("avx2") {
            return "x86_64-avx2+fma".to_string();
        }
        return "x86_64-sse2".to_string();
    }
    #[cfg(target_arch = "aarch64")]
    {
        return "aarch64-neon".to_string();
    }
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64")))]
    {
        return "scalar".to_string();
    }
}

/// CUDA / HIP 공용 배치 선형 CTC Readout 커널 소스 (NVRTC & HIPRTC 호환 C++)
const SHARED_GPU_CTC_KERNEL_SRC: &str = r#"
extern "C" __global__ void synapse_batched_linear_ctc(
    const float* __restrict__ x_in,
    const float* __restrict__ w_row_major,
    const float* __restrict__ bias,
    float* __restrict__ out_logits,
    int total_steps,
    int in_d,
    int out_d
) {
    int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int total = total_steps * out_d;
    if (idx >= total) return;
    int step = idx / out_d;
    int od = idx - step * out_d;
    const float* x_row = x_in + step * in_d;
    const float* w_row = w_row_major + od * in_d;
    float acc = bias[od];
    for (int id = 0; id < in_d; ++id) {
        float xv = x_row[id];
        if (xv != 0.0f) {
            acc += xv * w_row[id];
        }
    }
    out_logits[idx] = acc;
}
"#;

/// 외장 GPU(RX/PRO/GeForce/RTX/A100/H100 등) 우선 선별 점수
fn score_gpu_name(name: &str, vram_bytes: u64) -> u64 {
    let lower = name.to_lowercase();
    let discrete_bonus: u64 = if lower.contains("rx ")
        || lower.contains("rtx")
        || lower.contains("gtx")
        || lower.contains("radeon pro")
        || lower.contains("instinct")
        || lower.contains("tesla")
        || lower.contains("a100")
        || lower.contains("h100")
        || lower.contains("l40")
    {
        1_000_000_000_000
    } else {
        0
    };
    discrete_bonus.saturating_add(vram_bytes)
}

fn collect_rocm_search_dirs() -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    if let Ok(hp) = env::var("HIP_PATH") {
        if !hp.trim().is_empty() {
            dirs.push(PathBuf::from(hp).join("bin"));
        }
    }
    #[cfg(windows)]
    {
        if let Ok(local_app) = env::var("LOCALAPPDATA") {
            for py_ver in ["Python312", "Python313", "Python311", "Python310"] {
                let p = PathBuf::from(&local_app)
                    .join("Programs")
                    .join("Python")
                    .join(py_ver)
                    .join("Lib")
                    .join("site-packages")
                    .join("_rocm_sdk_core")
                    .join("bin");
                if p.exists() {
                    dirs.push(p);
                }
            }
        }
        for ver in ["7.2", "7.1", "7.0", "6.4", "6.3", "6.2"] {
            let p = PathBuf::from(r"C:\Program Files\AMD\ROCm").join(ver).join("bin");
            if p.exists() {
                dirs.push(p);
            }
        }
    }
    #[cfg(not(windows))]
    {
        for p in ["/opt/rocm/lib", "/opt/rocm/lib64", "/usr/lib/x86_64-linux-gnu"] {
            let pb = PathBuf::from(p);
            if pb.exists() {
                dirs.push(pb);
            }
        }
    }
    dirs
}

fn collect_cuda_search_dirs() -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    if let Ok(cp) = env::var("CUDA_PATH") {
        if !cp.trim().is_empty() {
            #[cfg(windows)]
            dirs.push(PathBuf::from(&cp).join("bin"));
            #[cfg(not(windows))]
            dirs.push(PathBuf::from(&cp).join("lib64"));
        }
    }
    #[cfg(not(windows))]
    {
        for p in ["/usr/local/cuda/lib64", "/usr/lib/x86_64-linux-gnu"] {
            let pb = PathBuf::from(p);
            if pb.exists() {
                dirs.push(pb);
            }
        }
    }
    dirs
}

fn open_first_library(dirs: &[PathBuf], names: &[&str]) -> Option<DynamicLibrary> {
    for dir in dirs {
        for name in names {
            let full = dir.join(name);
            if full.exists() {
                if let Ok(lib) = DynamicLibrary::open(&full.to_string_lossy()) {
                    return Some(lib);
                }
            }
        }
    }
    for name in names {
        if let Ok(lib) = DynamicLibrary::open(name) {
            return Some(lib);
        }
    }
    None
}

// === 동적 HIP 런타임 컨텍스트 ===
type HipInitFn = unsafe extern "C" fn(c_uint) -> c_int;
type HipGetDeviceCountFn = unsafe extern "C" fn(*mut c_int) -> c_int;
type HipDeviceGetNameFn = unsafe extern "C" fn(*mut c_char, c_int, c_int) -> c_int;
type HipDeviceTotalMemFn = unsafe extern "C" fn(*mut usize, c_int) -> c_int;
type HipSetDeviceFn = unsafe extern "C" fn(c_int) -> c_int;
type HipMallocFn = unsafe extern "C" fn(*mut *mut c_void, usize) -> c_int;
type HipFreeFn = unsafe extern "C" fn(*mut c_void) -> c_int;
type HipMemcpyHtoDFn = unsafe extern "C" fn(*mut c_void, *const c_void, usize) -> c_int;
type HipMemcpyDtoHFn = unsafe extern "C" fn(*mut c_void, *const c_void, usize) -> c_int;
type HipModuleLoadDataFn = unsafe extern "C" fn(*mut *mut c_void, *const c_void) -> c_int;
type HipModuleGetFunctionFn =
    unsafe extern "C" fn(*mut *mut c_void, *mut c_void, *const c_char) -> c_int;
type HipModuleLaunchKernelFn = unsafe extern "C" fn(
    *mut c_void,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    *mut c_void,
    *mut *mut c_void,
    *mut *mut c_void,
) -> c_int;
type HipDeviceSynchronizeFn = unsafe extern "C" fn() -> c_int;

type HiprtcCreateProgramFn = unsafe extern "C" fn(
    *mut *mut c_void,
    *const c_char,
    *const c_char,
    c_int,
    *const *const c_char,
    *const *const c_char,
) -> c_int;
type HiprtcCompileProgramFn =
    unsafe extern "C" fn(*mut c_void, c_int, *const *const c_char) -> c_int;
type HiprtcGetCodeSizeFn = unsafe extern "C" fn(*mut c_void, *mut usize) -> c_int;
type HiprtcGetCodeFn = unsafe extern "C" fn(*mut c_void, *mut c_char) -> c_int;
type HiprtcDestroyProgramFn = unsafe extern "C" fn(*mut *mut c_void) -> c_int;

struct HipCachedLinear {
    weight_ptr: usize,
    in_d: usize,
    out_d: usize,
    d_w: *mut c_void,
    d_b: *mut c_void,
}

unsafe impl Send for HipCachedLinear {}

pub struct HipRuntimeContext {
    _hip_lib: DynamicLibrary,
    _hiprtc_lib: Option<DynamicLibrary>,
    pub device_id: i32,
    pub device_name: String,
    pub vram_total_mb: u64,
    pub runtime_path: String,
    pub rtc_ready: bool,
    pub rtc_error: Option<String>,
    hip_set_device: HipSetDeviceFn,
    hip_malloc: HipMallocFn,
    hip_free: HipFreeFn,
    hip_memcpy_htod: HipMemcpyHtoDFn,
    hip_memcpy_dtoh: HipMemcpyDtoHFn,
    hip_launch: Option<HipModuleLaunchKernelFn>,
    hip_sync: Option<HipDeviceSynchronizeFn>,
    ctc_func: Option<*mut c_void>,
    cached_ctc: Mutex<Option<HipCachedLinear>>,
}

unsafe impl Send for HipRuntimeContext {}
unsafe impl Sync for HipRuntimeContext {}

impl Drop for HipRuntimeContext {
    fn drop(&mut self) {
        if let Ok(mut guard) = self.cached_ctc.lock() {
            if let Some(cached) = guard.take() {
                unsafe {
                    let _ = (self.hip_set_device)(self.device_id);
                    if !cached.d_w.is_null() {
                        let _ = (self.hip_free)(cached.d_w);
                    }
                    if !cached.d_b.is_null() {
                        let _ = (self.hip_free)(cached.d_b);
                    }
                }
            }
        }
    }
}

impl HipRuntimeContext {
    pub fn try_init() -> Option<Self> {
        let dirs = collect_rocm_search_dirs();
        let hip_lib = open_first_library(&dirs, HIP_DRIVER_CANDIDATES)?;

        let hip_init: HipInitFn = unsafe { hip_lib.symbol("hipInit").ok()? };
        let hip_get_count: HipGetDeviceCountFn =
            unsafe { hip_lib.symbol("hipGetDeviceCount").ok()? };
        let hip_get_name: HipDeviceGetNameFn = unsafe { hip_lib.symbol("hipDeviceGetName").ok()? };
        let hip_total_mem: Option<HipDeviceTotalMemFn> =
            unsafe { hip_lib.symbol("hipDeviceTotalMem").ok() };
        let hip_set_device: HipSetDeviceFn = unsafe { hip_lib.symbol("hipSetDevice").ok()? };
        let hip_malloc: HipMallocFn = unsafe { hip_lib.symbol("hipMalloc").ok()? };
        let hip_free: HipFreeFn = unsafe { hip_lib.symbol("hipFree").ok()? };
        let hip_memcpy_htod: HipMemcpyHtoDFn = unsafe {
            hip_lib
                .symbol("hipMemcpyHtoD")
                .ok()?
        };
        let hip_memcpy_dtoh: HipMemcpyDtoHFn = unsafe {
            hip_lib
                .symbol("hipMemcpyDtoH")
                .ok()?
        };

        if unsafe { hip_init(0) } != 0 {
            return None;
        }
        let mut count: c_int = 0;
        if unsafe { hip_get_count(&mut count) } != 0 || count <= 0 {
            return None;
        }

        let mut best_dev = 0i32;
        let mut best_name = String::from("AMD Radeon GPU");
        let mut best_mem = 0u64;
        let mut best_score = 0u64;

        for dev in 0..count {
            let mut buf = [0u8; 256];
            let name = if unsafe { hip_get_name(buf.as_mut_ptr() as *mut c_char, 256, dev) } == 0 {
                unsafe { CStr::from_ptr(buf.as_ptr() as *const c_char) }
                    .to_string_lossy()
                    .trim()
                    .to_string()
            } else {
                format!("AMD HIP Device #{dev}")
            };
            let mut mem_bytes: usize = 0;
            if let Some(f) = hip_total_mem {
                let _ = unsafe { f(&mut mem_bytes, dev) };
            }
            let sc = score_gpu_name(&name, mem_bytes as u64);
            if sc >= best_score {
                best_score = sc;
                best_dev = dev;
                best_name = name;
                best_mem = mem_bytes as u64;
            }
        }

        let _ = unsafe { hip_set_device(best_dev) };

        // HIPRTC 커널 JIT 컴파일 시도 (실패해도 디바이스 탐지 및 폴백은 안전 유지)
        let hiprtc_lib = open_first_library(&dirs, HIPRTC_CANDIDATES);
        let mut rtc_ready = false;
        let mut rtc_error = None;
        let mut ctc_func: Option<*mut c_void> = None;
        let hip_launch: Option<HipModuleLaunchKernelFn> =
            unsafe { hip_lib.symbol("hipModuleLaunchKernel").ok() };
        let hip_sync: Option<HipDeviceSynchronizeFn> =
            unsafe { hip_lib.symbol("hipDeviceSynchronize").ok() };

        if let Some(ref rtc) = hiprtc_lib {
            let mod_load: Option<HipModuleLoadDataFn> =
                unsafe { hip_lib.symbol("hipModuleLoadData").ok() };
            let mod_get_fn: Option<HipModuleGetFunctionFn> =
                unsafe { hip_lib.symbol("hipModuleGetFunction").ok() };
            if let (Some(f_load), Some(f_getfn)) = (mod_load, mod_get_fn) {
                match Self::compile_ctc_kernel_hiprtc(rtc, f_load, f_getfn) {
                    Ok(func_ptr) => {
                        ctc_func = Some(func_ptr);
                        rtc_ready = true;
                    }
                    Err(err_msg) => {
                        rtc_error = Some(err_msg);
                    }
                }
            }
        }

        let runtime_path = hip_lib.loaded_path.clone();
        Some(Self {
            _hip_lib: hip_lib,
            _hiprtc_lib: hiprtc_lib,
            device_id: best_dev,
            device_name: best_name,
            vram_total_mb: best_mem / (1024 * 1024),
            runtime_path,
            rtc_ready,
            rtc_error,
            hip_set_device,
            hip_malloc,
            hip_free,
            hip_memcpy_htod,
            hip_memcpy_dtoh,
            hip_launch,
            hip_sync,
            ctc_func,
            cached_ctc: Mutex::new(None),
        })
    }

    fn compile_ctc_kernel_hiprtc(
        rtc: &DynamicLibrary,
        mod_load: HipModuleLoadDataFn,
        mod_get_fn: HipModuleGetFunctionFn,
    ) -> Result<*mut c_void, String> {
        let create_prog: HiprtcCreateProgramFn = unsafe { rtc.symbol("hiprtcCreateProgram")? };
        let compile_prog: HiprtcCompileProgramFn = unsafe { rtc.symbol("hiprtcCompileProgram")? };
        let get_code_sz: HiprtcGetCodeSizeFn = unsafe { rtc.symbol("hiprtcGetCodeSize")? };
        let get_code: HiprtcGetCodeFn = unsafe { rtc.symbol("hiprtcGetCode")? };
        let destroy_prog: HiprtcDestroyProgramFn = unsafe { rtc.symbol("hiprtcDestroyProgram")? };

        let src_c = CString::new(SHARED_GPU_CTC_KERNEL_SRC).map_err(|_| "커널 소스 CString 변환 실패")?;
        let name_c = CString::new("synapse_ctc.hip").unwrap();
        let mut prog: *mut c_void = std::ptr::null_mut();
        let rc = unsafe {
            create_prog(
                &mut prog,
                src_c.as_ptr(),
                name_c.as_ptr(),
                0,
                std::ptr::null(),
                std::ptr::null(),
            )
        };
        if rc != 0 || prog.is_null() {
            return Err(format!("hiprtcCreateProgram 실패 (code={rc})"));
        }

        let opt_fast = CString::new("-O3").unwrap();
        let opts = [opt_fast.as_ptr()];
        let c_rc = unsafe { compile_prog(prog, opts.len() as c_int, opts.as_ptr()) };
        if c_rc != 0 {
            let _ = unsafe { destroy_prog(&mut prog) };
            return Err(format!("hiprtcCompileProgram 실패 (code={c_rc})"));
        }

        let mut code_sz: usize = 0;
        if unsafe { get_code_sz(prog, &mut code_sz) } != 0 || code_sz == 0 {
            let _ = unsafe { destroy_prog(&mut prog) };
            return Err("hiprtcGetCodeSize 실패".to_string());
        }
        let mut code_buf = vec![0u8; code_sz];
        if unsafe { get_code(prog, code_buf.as_mut_ptr() as *mut c_char) } != 0 {
            let _ = unsafe { destroy_prog(&mut prog) };
            return Err("hiprtcGetCode 실패".to_string());
        }
        let _ = unsafe { destroy_prog(&mut prog) };

        let mut module: *mut c_void = std::ptr::null_mut();
        let l_rc = unsafe { mod_load(&mut module, code_buf.as_ptr() as *const c_void) };
        if l_rc != 0 || module.is_null() {
            return Err(format!("hipModuleLoadData 실패 (code={l_rc})"));
        }

        let fn_name = CString::new("synapse_batched_linear_ctc").unwrap();
        let mut func: *mut c_void = std::ptr::null_mut();
        let g_rc = unsafe { mod_get_fn(&mut func, module, fn_name.as_ptr()) };
        if g_rc != 0 || func.is_null() {
            return Err(format!("hipModuleGetFunction 실패 (code={g_rc})"));
        }
        Ok(func)
    }

    /// 배치 CTC Readout 행렬 연산을 Radeon HIP GPU에서 직접 실행 (가중치 VRAM 영구 캐싱)
    pub fn run_batched_linear_ctc(
        &self,
        x_in: &[f32],
        weight: &[f32],
        bias: &[f32],
        total_steps: usize,
        in_d: usize,
        out_d: usize,
    ) -> Option<Vec<f32>> {
        let func = self.ctc_func?;
        let launch = self.hip_launch?;
        let sync = self.hip_sync?;
        if total_steps == 0 || in_d == 0 || out_d == 0 {
            return Some(Vec::new());
        }

        unsafe {
            let _ = (self.hip_set_device)(self.device_id);
            let w_ptr_key = weight.as_ptr() as usize;
            let mut cache_guard = self.cached_ctc.lock().ok()?;

            let need_upload = match cache_guard.as_ref() {
                Some(c) => c.weight_ptr != w_ptr_key || c.in_d != in_d || c.out_d != out_d,
                None => true,
            };
            if need_upload {
                if let Some(old) = cache_guard.take() {
                    if !old.d_w.is_null() {
                        let _ = (self.hip_free)(old.d_w);
                    }
                    if !old.d_b.is_null() {
                        let _ = (self.hip_free)(old.d_b);
                    }
                }
                let mut new_dw: *mut c_void = std::ptr::null_mut();
                let mut new_db: *mut c_void = std::ptr::null_mut();
                let w_bytes = weight.len() * 4;
                let b_bytes = bias.len() * 4;
                let ok_w = (self.hip_malloc)(&mut new_dw, w_bytes) == 0
                    && (self.hip_malloc)(&mut new_db, b_bytes) == 0
                    && (self.hip_memcpy_htod)(new_dw, weight.as_ptr() as *const c_void, w_bytes) == 0
                    && (self.hip_memcpy_htod)(new_db, bias.as_ptr() as *const c_void, b_bytes) == 0;
                if !ok_w {
                    if !new_dw.is_null() {
                        let _ = (self.hip_free)(new_dw);
                    }
                    if !new_db.is_null() {
                        let _ = (self.hip_free)(new_db);
                    }
                    return None;
                }
                *cache_guard = Some(HipCachedLinear {
                    weight_ptr: w_ptr_key,
                    in_d,
                    out_d,
                    d_w: new_dw,
                    d_b: new_db,
                });
            }

            let cached = cache_guard.as_ref()?;
            let mut d_w = cached.d_w;
            let mut d_b = cached.d_b;
            let mut d_x: *mut c_void = std::ptr::null_mut();
            let mut d_out: *mut c_void = std::ptr::null_mut();

            let x_bytes = x_in.len() * 4;
            let out_len = total_steps * out_d;
            let out_bytes = out_len * 4;

            let ok_alloc = (self.hip_malloc)(&mut d_x, x_bytes) == 0
                && (self.hip_malloc)(&mut d_out, out_bytes) == 0;

            let mut result: Option<Vec<f32>> = None;
            if ok_alloc && (self.hip_memcpy_htod)(d_x, x_in.as_ptr() as *const c_void, x_bytes) == 0 {
                let mut p_steps = total_steps as c_int;
                let mut p_ind = in_d as c_int;
                let mut p_outd = out_d as c_int;
                let mut params: [*mut c_void; 7] = [
                    (&mut d_x as *mut *mut c_void) as *mut c_void,
                    (&mut d_w as *mut *mut c_void) as *mut c_void,
                    (&mut d_b as *mut *mut c_void) as *mut c_void,
                    (&mut d_out as *mut *mut c_void) as *mut c_void,
                    (&mut p_steps as *mut c_int) as *mut c_void,
                    (&mut p_ind as *mut c_int) as *mut c_void,
                    (&mut p_outd as *mut c_int) as *mut c_void,
                ];

                let threads = 256u32;
                let grid = ((out_len as u32) + threads - 1) / threads;
                let l_rc = launch(
                    func,
                    grid,
                    1,
                    1,
                    threads,
                    1,
                    1,
                    0,
                    std::ptr::null_mut(),
                    params.as_mut_ptr(),
                    std::ptr::null_mut(),
                );
                if l_rc == 0 && sync() == 0 {
                    let mut host_out = vec![0.0f32; out_len];
                    if (self.hip_memcpy_dtoh)(
                        host_out.as_mut_ptr() as *mut c_void,
                        d_out,
                        out_bytes,
                    ) == 0
                    {
                        result = Some(host_out);
                    }
                }
            }

            if !d_x.is_null() {
                let _ = (self.hip_free)(d_x);
            }
            if !d_out.is_null() {
                let _ = (self.hip_free)(d_out);
            }
            result
        }
    }
}

// === 동적 CUDA 드라이버 컨텍스트 ===
type CuInitFn = unsafe extern "C" fn(c_uint) -> c_int;
type CuDeviceGetCountFn = unsafe extern "C" fn(*mut c_int) -> c_int;
type CuDeviceGetNameFn = unsafe extern "C" fn(*mut c_char, c_int, c_int) -> c_int;
type CuDeviceTotalMemFn = unsafe extern "C" fn(*mut usize, c_int) -> c_int;
type CuCtxCreateFn = unsafe extern "C" fn(*mut *mut c_void, c_uint, c_int) -> c_int;
type CuMemAllocFn = unsafe extern "C" fn(*mut u64, usize) -> c_int;
type CuMemFreeFn = unsafe extern "C" fn(u64) -> c_int;
type CuMemcpyHtoDFn = unsafe extern "C" fn(u64, *const c_void, usize) -> c_int;
type CuMemcpyDtoHFn = unsafe extern "C" fn(*mut c_void, u64, usize) -> c_int;
type CuModuleLoadDataFn = unsafe extern "C" fn(*mut *mut c_void, *const c_void) -> c_int;
type CuModuleGetFunctionFn =
    unsafe extern "C" fn(*mut *mut c_void, *mut c_void, *const c_char) -> c_int;
type CuLaunchKernelFn = unsafe extern "C" fn(
    *mut c_void,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    *mut c_void,
    *mut *mut c_void,
    *mut *mut c_void,
) -> c_int;
type CuCtxSynchronizeFn = unsafe extern "C" fn() -> c_int;

struct CudaCachedLinear {
    weight_ptr: usize,
    in_d: usize,
    out_d: usize,
    d_w: u64,
    d_b: u64,
}

pub struct CudaRuntimeContext {
    _cuda_lib: DynamicLibrary,
    _nvrtc_lib: Option<DynamicLibrary>,
    pub device_name: String,
    pub vram_total_mb: u64,
    pub runtime_path: String,
    pub rtc_ready: bool,
    cu_alloc: CuMemAllocFn,
    cu_free: CuMemFreeFn,
    cu_htod: CuMemcpyHtoDFn,
    cu_dtoh: CuMemcpyDtoHFn,
    cu_launch: Option<CuLaunchKernelFn>,
    cu_sync: Option<CuCtxSynchronizeFn>,
    ctc_func: Option<*mut c_void>,
    cached_ctc: Mutex<Option<CudaCachedLinear>>,
}

unsafe impl Send for CudaRuntimeContext {}
unsafe impl Sync for CudaRuntimeContext {}

impl Drop for CudaRuntimeContext {
    fn drop(&mut self) {
        if let Ok(mut guard) = self.cached_ctc.lock() {
            if let Some(cached) = guard.take() {
                unsafe {
                    if cached.d_w != 0 {
                        let _ = (self.cu_free)(cached.d_w);
                    }
                    if cached.d_b != 0 {
                        let _ = (self.cu_free)(cached.d_b);
                    }
                }
            }
        }
    }
}

impl CudaRuntimeContext {
    pub fn try_init() -> Option<Self> {
        let dirs = collect_cuda_search_dirs();
        let cuda_lib = open_first_library(&dirs, CUDA_DRIVER_CANDIDATES)?;

        let cu_init: CuInitFn = unsafe { cuda_lib.symbol("cuInit").ok()? };
        let cu_count: CuDeviceGetCountFn = unsafe { cuda_lib.symbol("cuDeviceGetCount").ok()? };
        let cu_name: CuDeviceGetNameFn = unsafe { cuda_lib.symbol("cuDeviceGetName").ok()? };
        let cu_mem: Option<CuDeviceTotalMemFn> = unsafe {
            cuda_lib
                .symbol("cuDeviceTotalMem_v2")
                .or_else(|_| cuda_lib.symbol("cuDeviceTotalMem"))
                .ok()
        };
        let cu_ctx_create: CuCtxCreateFn = unsafe {
            cuda_lib
                .symbol("cuCtxCreate_v2")
                .or_else(|_| cuda_lib.symbol("cuCtxCreate"))
                .ok()?
        };
        let cu_alloc: CuMemAllocFn = unsafe {
            cuda_lib
                .symbol("cuMemAlloc_v2")
                .or_else(|_| cuda_lib.symbol("cuMemAlloc"))
                .ok()?
        };
        let cu_free: CuMemFreeFn = unsafe {
            cuda_lib
                .symbol("cuMemFree_v2")
                .or_else(|_| cuda_lib.symbol("cuMemFree"))
                .ok()?
        };
        let cu_htod: CuMemcpyHtoDFn = unsafe {
            cuda_lib
                .symbol("cuMemcpyHtoD_v2")
                .or_else(|_| cuda_lib.symbol("cuMemcpyHtoD"))
                .ok()?
        };
        let cu_dtoh: CuMemcpyDtoHFn = unsafe {
            cuda_lib
                .symbol("cuMemcpyDtoH_v2")
                .or_else(|_| cuda_lib.symbol("cuMemcpyDtoH"))
                .ok()?
        };

        if unsafe { cu_init(0) } != 0 {
            return None;
        }
        let mut count: c_int = 0;
        if unsafe { cu_count(&mut count) } != 0 || count <= 0 {
            return None;
        }

        let mut best_dev = 0i32;
        let mut best_name = String::from("NVIDIA CUDA GPU");
        let mut best_mem = 0u64;
        let mut best_score = 0u64;
        for dev in 0..count {
            let mut buf = [0u8; 256];
            let name = if unsafe { cu_name(buf.as_mut_ptr() as *mut c_char, 256, dev) } == 0 {
                unsafe { CStr::from_ptr(buf.as_ptr() as *const c_char) }
                    .to_string_lossy()
                    .trim()
                    .to_string()
            } else {
                format!("NVIDIA CUDA Device #{dev}")
            };
            let mut mem_bytes: usize = 0;
            if let Some(f) = cu_mem {
                let _ = unsafe { f(&mut mem_bytes, dev) };
            }
            let sc = score_gpu_name(&name, mem_bytes as u64);
            if sc >= best_score {
                best_score = sc;
                best_dev = dev;
                best_name = name;
                best_mem = mem_bytes as u64;
            }
        }

        let mut ctx: *mut c_void = std::ptr::null_mut();
        if unsafe { cu_ctx_create(&mut ctx, 0, best_dev) } != 0 {
            return None;
        }

        let nvrtc_lib = open_first_library(&dirs, NVRTC_CANDIDATES);
        let mut rtc_ready = false;
        let mut ctc_func = None;
        let cu_launch: Option<CuLaunchKernelFn> = unsafe { cuda_lib.symbol("cuLaunchKernel").ok() };
        let cu_sync: Option<CuCtxSynchronizeFn> =
            unsafe { cuda_lib.symbol("cuCtxSynchronize").ok() };

        if let Some(ref rtc) = nvrtc_lib {
            if let (Ok(f_load), Ok(f_getfn)) = unsafe {
                (
                    cuda_lib.symbol::<CuModuleLoadDataFn>("cuModuleLoadData"),
                    cuda_lib.symbol::<CuModuleGetFunctionFn>("cuModuleGetFunction"),
                )
            } {
                if let Ok(fp) = Self::compile_ctc_kernel_nvrtc(rtc, f_load, f_getfn) {
                    ctc_func = Some(fp);
                    rtc_ready = true;
                }
            }
        }

        let runtime_path = cuda_lib.loaded_path.clone();
        Some(Self {
            _cuda_lib: cuda_lib,
            _nvrtc_lib: nvrtc_lib,
            device_name: best_name,
            vram_total_mb: best_mem / (1024 * 1024),
            runtime_path,
            rtc_ready,
            cu_alloc,
            cu_free,
            cu_htod,
            cu_dtoh,
            cu_launch,
            cu_sync,
            ctc_func,
            cached_ctc: Mutex::new(None),
        })
    }

    fn compile_ctc_kernel_nvrtc(
        rtc: &DynamicLibrary,
        mod_load: CuModuleLoadDataFn,
        mod_get_fn: CuModuleGetFunctionFn,
    ) -> Result<*mut c_void, String> {
        let create_prog: HiprtcCreateProgramFn = unsafe { rtc.symbol("nvrtcCreateProgram")? };
        let compile_prog: HiprtcCompileProgramFn = unsafe { rtc.symbol("nvrtcCompileProgram")? };
        let get_ptx_sz: HiprtcGetCodeSizeFn = unsafe { rtc.symbol("nvrtcGetPTXSize")? };
        let get_ptx: HiprtcGetCodeFn = unsafe { rtc.symbol("nvrtcGetPTX")? };
        let destroy_prog: HiprtcDestroyProgramFn = unsafe { rtc.symbol("nvrtcDestroyProgram")? };

        let src_c = CString::new(SHARED_GPU_CTC_KERNEL_SRC).map_err(|_| "CUDA 소스 변환 실패")?;
        let name_c = CString::new("synapse_ctc.cu").unwrap();
        let mut prog: *mut c_void = std::ptr::null_mut();
        if unsafe {
            create_prog(
                &mut prog,
                src_c.as_ptr(),
                name_c.as_ptr(),
                0,
                std::ptr::null(),
                std::ptr::null(),
            )
        } != 0
        {
            return Err("nvrtcCreateProgram 실패".to_string());
        }
        if unsafe { compile_prog(prog, 0, std::ptr::null()) } != 0 {
            let _ = unsafe { destroy_prog(&mut prog) };
            return Err("nvrtcCompileProgram 실패".to_string());
        }
        let mut ptx_sz: usize = 0;
        if unsafe { get_ptx_sz(prog, &mut ptx_sz) } != 0 || ptx_sz == 0 {
            let _ = unsafe { destroy_prog(&mut prog) };
            return Err("nvrtcGetPTXSize 실패".to_string());
        }
        let mut ptx = vec![0u8; ptx_sz];
        if unsafe { get_ptx(prog, ptx.as_mut_ptr() as *mut c_char) } != 0 {
            let _ = unsafe { destroy_prog(&mut prog) };
            return Err("nvrtcGetPTX 실패".to_string());
        }
        let _ = unsafe { destroy_prog(&mut prog) };

        let mut module: *mut c_void = std::ptr::null_mut();
        if unsafe { mod_load(&mut module, ptx.as_ptr() as *const c_void) } != 0 {
            return Err("cuModuleLoadData 실패".to_string());
        }
        let fn_name = CString::new("synapse_batched_linear_ctc").unwrap();
        let mut func: *mut c_void = std::ptr::null_mut();
        if unsafe { mod_get_fn(&mut func, module, fn_name.as_ptr()) } != 0 {
            return Err("cuModuleGetFunction 실패".to_string());
        }
        Ok(func)
    }

    pub fn run_batched_linear_ctc(
        &self,
        x_in: &[f32],
        weight: &[f32],
        bias: &[f32],
        total_steps: usize,
        in_d: usize,
        out_d: usize,
    ) -> Option<Vec<f32>> {
        let func = self.ctc_func?;
        let launch = self.cu_launch?;
        let sync = self.cu_sync?;
        if total_steps == 0 || in_d == 0 || out_d == 0 {
            return Some(Vec::new());
        }

        unsafe {
            let w_ptr_key = weight.as_ptr() as usize;
            let mut cache_guard = self.cached_ctc.lock().ok()?;
            let need_upload = match cache_guard.as_ref() {
                Some(c) => c.weight_ptr != w_ptr_key || c.in_d != in_d || c.out_d != out_d,
                None => true,
            };
            if need_upload {
                if let Some(old) = cache_guard.take() {
                    if old.d_w != 0 {
                        let _ = (self.cu_free)(old.d_w);
                    }
                    if old.d_b != 0 {
                        let _ = (self.cu_free)(old.d_b);
                    }
                }
                let mut new_dw: u64 = 0;
                let mut new_db: u64 = 0;
                let w_bytes = weight.len() * 4;
                let b_bytes = bias.len() * 4;
                let ok_w = (self.cu_alloc)(&mut new_dw, w_bytes) == 0
                    && (self.cu_alloc)(&mut new_db, b_bytes) == 0
                    && (self.cu_htod)(new_dw, weight.as_ptr() as *const c_void, w_bytes) == 0
                    && (self.cu_htod)(new_db, bias.as_ptr() as *const c_void, b_bytes) == 0;
                if !ok_w {
                    if new_dw != 0 {
                        let _ = (self.cu_free)(new_dw);
                    }
                    if new_db != 0 {
                        let _ = (self.cu_free)(new_db);
                    }
                    return None;
                }
                *cache_guard = Some(CudaCachedLinear {
                    weight_ptr: w_ptr_key,
                    in_d,
                    out_d,
                    d_w: new_dw,
                    d_b: new_db,
                });
            }

            let cached = cache_guard.as_ref()?;
            let mut d_w: u64 = cached.d_w;
            let mut d_b: u64 = cached.d_b;
            let mut d_x: u64 = 0;
            let mut d_out: u64 = 0;
            let x_bytes = x_in.len() * 4;
            let out_len = total_steps * out_d;
            let out_bytes = out_len * 4;

            let ok_alloc = (self.cu_alloc)(&mut d_x, x_bytes) == 0
                && (self.cu_alloc)(&mut d_out, out_bytes) == 0;
            let mut result = None;
            if ok_alloc && (self.cu_htod)(d_x, x_in.as_ptr() as *const c_void, x_bytes) == 0 {
                let mut p_steps = total_steps as c_int;
                let mut p_ind = in_d as c_int;
                let mut p_outd = out_d as c_int;
                let mut params: [*mut c_void; 7] = [
                    (&mut d_x as *mut u64) as *mut c_void,
                    (&mut d_w as *mut u64) as *mut c_void,
                    (&mut d_b as *mut u64) as *mut c_void,
                    (&mut d_out as *mut u64) as *mut c_void,
                    (&mut p_steps as *mut c_int) as *mut c_void,
                    (&mut p_ind as *mut c_int) as *mut c_void,
                    (&mut p_outd as *mut c_int) as *mut c_void,
                ];
                let threads = 256u32;
                let grid = ((out_len as u32) + threads - 1) / threads;
                if launch(
                    func,
                    grid,
                    1,
                    1,
                    threads,
                    1,
                    1,
                    0,
                    std::ptr::null_mut(),
                    params.as_mut_ptr(),
                    std::ptr::null_mut(),
                ) == 0
                    && sync() == 0
                {
                    let mut host_out = vec![0.0f32; out_len];
                    if (self.cu_dtoh)(host_out.as_mut_ptr() as *mut c_void, d_out, out_bytes) == 0 {
                        result = Some(host_out);
                    }
                }
            }
            if d_x != 0 {
                let _ = (self.cu_free)(d_x);
            }
            if d_out != 0 {
                let _ = (self.cu_free)(d_out);
            }
            result
        }
    }
}

pub struct GlobalGpuRegistry {
    pub cuda: Option<CudaRuntimeContext>,
    pub hip: Option<HipRuntimeContext>,
}

static GPU_REGISTRY: OnceLock<Mutex<GlobalGpuRegistry>> = OnceLock::new();

pub fn get_gpu_registry() -> &'static Mutex<GlobalGpuRegistry> {
    GPU_REGISTRY.get_or_init(|| {
        let cuda = CudaRuntimeContext::try_init();
        let hip = HipRuntimeContext::try_init();
        Mutex::new(GlobalGpuRegistry { cuda, hip })
    })
}

pub fn probe_accelerator(preferred: &str) -> AccelDeviceInfo {
    let pref = preferred.trim().to_lowercase();
    let simd_isa = detect_cpu_simd_isa();
    let guard = get_gpu_registry().lock().unwrap_or_else(|e| e.into_inner());

    let cuda_avail = guard.cuda.is_some();
    let rocm_avail = guard.hip.is_some();
    let cuda_name = guard
        .cuda
        .as_ref()
        .map(|c| c.device_name.clone())
        .unwrap_or_default();
    let rocm_name = guard
        .hip
        .as_ref()
        .map(|h| h.device_name.clone())
        .unwrap_or_default();
    let cuda_rtc = guard.cuda.as_ref().map(|c| c.rtc_ready).unwrap_or(false);
    let rocm_rtc = guard.hip.as_ref().map(|h| h.rtc_ready).unwrap_or(false);

    let (selected, dev_name, vendor, vram_mb, rt_path, fallback_reason) = match pref.as_str() {
        "cpu" | "cpu_simd" => (
            AccelBackendKind::CpuSimd,
            format!("CPU SIMD ({simd_isa})"),
            "CPU".to_string(),
            0,
            String::new(),
            None,
        ),
        "cuda" => {
            if let Some(ref c) = guard.cuda {
                (
                    AccelBackendKind::Cuda,
                    c.device_name.clone(),
                    "NVIDIA".to_string(),
                    c.vram_total_mb,
                    c.runtime_path.clone(),
                    None,
                )
            } else {
                (
                    AccelBackendKind::CpuSimd,
                    format!("CPU SIMD ({simd_isa})"),
                    "CPU".to_string(),
                    0,
                    String::new(),
                    Some("CUDA 드라이버(nvcuda)를 찾지 못해 CPU SIMD로 폴백했습니다.".to_string()),
                )
            }
        }
        "rocm" | "hip" => {
            if let Some(ref h) = guard.hip {
                (
                    AccelBackendKind::RocmHip,
                    h.device_name.clone(),
                    "AMD".to_string(),
                    h.vram_total_mb,
                    h.runtime_path.clone(),
                    h.rtc_error.clone(),
                )
            } else {
                (
                    AccelBackendKind::CpuSimd,
                    format!("CPU SIMD ({simd_isa})"),
                    "CPU".to_string(),
                    0,
                    String::new(),
                    Some("ROCm/HIP 런타임(amdhip64)을 찾지 못해 CPU SIMD로 폴백했습니다.".to_string()),
                )
            }
        }
        _ => {
            // auto 우선순위: CUDA (NVIDIA) -> ROCm/HIP (AMD) -> CPU SIMD
            if let Some(ref c) = guard.cuda {
                (
                    AccelBackendKind::Cuda,
                    c.device_name.clone(),
                    "NVIDIA".to_string(),
                    c.vram_total_mb,
                    c.runtime_path.clone(),
                    None,
                )
            } else if let Some(ref h) = guard.hip {
                (
                    AccelBackendKind::RocmHip,
                    h.device_name.clone(),
                    "AMD".to_string(),
                    h.vram_total_mb,
                    h.runtime_path.clone(),
                    h.rtc_error.clone(),
                )
            } else {
                (
                    AccelBackendKind::CpuSimd,
                    format!("CPU SIMD ({simd_isa})"),
                    "CPU".to_string(),
                    0,
                    String::new(),
                    None,
                )
            }
        }
    };

    AccelDeviceInfo {
        selected_backend: selected,
        device_name: dev_name,
        vendor,
        simd_isa,
        cuda_available: cuda_avail,
        cuda_device_name: cuda_name,
        rocm_available: rocm_avail,
        rocm_device_name: rocm_name,
        rocm_rtc_ready: rocm_rtc,
        cuda_rtc_ready: cuda_rtc,
        vram_total_mb: vram_mb,
        runtime_lib_path: rt_path,
        fallback_reason,
    }
}
