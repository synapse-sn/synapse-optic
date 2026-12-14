//! 외부 크레이트 없는 OS 네이티브 동적 라이브러리 로더 (`LoadLibraryExW` / `dlopen`)

use std::ffi::{c_void, CString};

#[cfg(windows)]
mod imp {
    use std::ffi::c_void;
    use std::os::windows::ffi::OsStrExt;
    use std::path::Path;

    const LOAD_WITH_ALTERED_SEARCH_PATH: u32 = 0x0000_0008;

    #[link(name = "kernel32")]
    extern "system" {
        fn LoadLibraryExW(lp_lib_file_name: *const u16, h_file: *mut c_void, dw_flags: u32) -> *mut c_void;
        fn LoadLibraryW(lp_lib_file_name: *const u16) -> *mut c_void;
        fn GetProcAddress(h_module: *mut c_void, lp_proc_name: *const i8) -> *mut c_void;
        fn FreeLibrary(h_lib_module: *mut c_void) -> i32;
    }

    pub fn load_library(path_or_name: &str) -> Result<*mut c_void, String> {
        let wide: Vec<u16> = std::ffi::OsStr::new(path_or_name)
            .encode_wide()
            .chain(std::iter::once(0))
            .collect();
        let is_abs = Path::new(path_or_name).is_absolute();
        let handle = unsafe {
            if is_abs {
                let h = LoadLibraryExW(wide.as_ptr(), std::ptr::null_mut(), LOAD_WITH_ALTERED_SEARCH_PATH);
                if h.is_null() {
                    LoadLibraryW(wide.as_ptr())
                } else {
                    h
                }
            } else {
                LoadLibraryW(wide.as_ptr())
            }
        };
        if handle.is_null() {
            Err(format!("동적 라이브러리 로드 실패: {path_or_name}"))
        } else {
            Ok(handle)
        }
    }

    pub unsafe fn get_symbol(handle: *mut c_void, name: *const i8) -> *mut c_void {
        GetProcAddress(handle, name)
    }

    pub unsafe fn close_library(handle: *mut c_void) {
        if !handle.is_null() {
            let _ = FreeLibrary(handle);
        }
    }
}

#[cfg(not(windows))]
mod imp {
    use std::ffi::{c_void, CString};

    const RTLD_LAZY: i32 = 1;
    const RTLD_LOCAL: i32 = 0;

    extern "C" {
        fn dlopen(filename: *const i8, flag: i32) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const i8) -> *mut c_void;
        fn dlclose(handle: *mut c_void) -> i32;
    }

    pub fn load_library(path_or_name: &str) -> Result<*mut c_void, String> {
        let cstr = CString::new(path_or_name).map_err(|_| "라이브러리 경로에 널 문자가 포함됨".to_string())?;
        let handle = unsafe { dlopen(cstr.as_ptr(), RTLD_LAZY | RTLD_LOCAL) };
        if handle.is_null() {
            Err(format!("동적 라이브러리 로드 실패: {path_or_name}"))
        } else {
            Ok(handle)
        }
    }

    pub unsafe fn get_symbol(handle: *mut c_void, name: *const i8) -> *mut c_void {
        dlsym(handle, name)
    }

    pub unsafe fn close_library(handle: *mut c_void) {
        if !handle.is_null() {
            let _ = dlclose(handle);
        }
    }
}

/// 런타임 동적 라이브러리 핸들 (Drop 시 자동 해제)
pub struct DynamicLibrary {
    handle: *mut c_void,
    pub loaded_path: String,
}

// OS 동적 라이브러리 핸들은 프로세스 전역 모듈 주소이므로 스레드 간 공유 안전
unsafe impl Send for DynamicLibrary {}
unsafe impl Sync for DynamicLibrary {}

impl DynamicLibrary {
    pub fn open(path_or_name: &str) -> Result<Self, String> {
        let handle = imp::load_library(path_or_name)?;
        Ok(Self {
            handle,
            loaded_path: path_or_name.to_string(),
        })
    }

    /// 지정된 심볼 이름의 함수 포인터 조회
    pub unsafe fn symbol<T: Copy>(&self, name: &str) -> Result<T, String> {
        let cstr = CString::new(name).map_err(|_| format!("잘못된 심볼 이름: {name}"))?;
        let ptr = imp::get_symbol(self.handle, cstr.as_ptr());
        if ptr.is_null() {
            return Err(format!("심볼 미발견({}): {name}", self.loaded_path));
        }
        Ok(std::mem::transmute_copy(&ptr))
    }
}

impl Drop for DynamicLibrary {
    fn drop(&mut self) {
        unsafe { imp::close_library(self.handle) };
        self.handle = std::ptr::null_mut();
    }
}
