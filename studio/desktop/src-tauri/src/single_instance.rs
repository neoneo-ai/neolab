//! 单实例：命名互斥体 `Local\Neo.Studio.Desktop.SingleInstance`。
//!
//! 不占端口 —— 占端口在 netstat 里像第二路服务（原版踩过的坑）。
//! 拿不到锁就退出：第二个实例不建窗口、不拉引擎、不写握手文件。
//! 句柄以 `isize` 存：`*mut c_void` 不满足 `AppState` 的 `Send + Sync`。

#[cfg(windows)]
pub struct SingleInstanceGuard {
    handle: isize,
}

#[cfg(windows)]
impl Drop for SingleInstanceGuard {
    fn drop(&mut self) {
        unsafe {
            use windows_sys::Win32::Foundation::{CloseHandle, HANDLE};
            let _ = CloseHandle(self.handle as HANDLE);
        }
    }
}

/// 取到锁返回 Some，已有实例在跑返回 None。
#[cfg(windows)]
pub fn acquire() -> Option<SingleInstanceGuard> {
    use windows_sys::Win32::Foundation::{
        CloseHandle, GetLastError, ERROR_ALREADY_EXISTS, INVALID_HANDLE_VALUE,
    };

    use windows_sys::Win32::System::Threading::CreateMutexW;

    let name: Vec<u16> = "Local\\Neo.Studio.Desktop.SingleInstance\0"
        .encode_utf16()
        .collect();
    unsafe {
        let handle = CreateMutexW(std::ptr::null(), 1, name.as_ptr());
        // 建不了互斥体就当「已有实例」处理：宁可拒，不在无锁状态下多开。
        if handle == 0 || handle == INVALID_HANDLE_VALUE {
            return None;
        }

        if GetLastError() == ERROR_ALREADY_EXISTS {
            CloseHandle(handle);
            return None;
        }
        Some(SingleInstanceGuard {
            handle: handle as isize,
        })
    }
}

#[cfg(not(windows))]
pub struct SingleInstanceGuard;

#[cfg(not(windows))]
pub fn acquire() -> Option<SingleInstanceGuard> {
    Some(SingleInstanceGuard)
}
