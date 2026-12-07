//! Job Object：sidecar 一出生挂进作业对象，`KILL_ON_JOB_CLOSE` 兜底。
//!
//! 壳崩了引擎不留孤儿 —— 句柄随进程关闭，内核负责收掉挂在上面的所有进程。
//! 句柄以 `isize` 存进结构体：windows-sys 0.52 的 `HANDLE` 是 `*mut c_void`，
//! 裸指针不能跨线程，而 `AppState` 要被 Tauri 的 `manage` 要求 `Send + Sync`。

#[cfg(windows)]
mod imp {
    use core::ffi::c_void;
    use windows_sys::Win32::Foundation::{CloseHandle, HANDLE};
    use windows_sys::Win32::System::JobObjects::{
        AssignProcessToJobObject, CreateJobObjectW, SetInformationJobObject,
        JobObjectExtendedLimitInformation, JOBOBJECT_EXTENDED_LIMIT_INFORMATION,
        JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
    };
    use windows_sys::Win32::System::Threading::{OpenProcess, PROCESS_SET_QUOTA, PROCESS_TERMINATE};

    pub struct Job {
        handle: isize,
    }

    impl Job {
        pub fn create() -> Option<Self> {
            unsafe {
                let handle = CreateJobObjectW(std::ptr::null(), std::ptr::null());
                if handle == 0 {
                    return None;
                }

                let mut info: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = std::mem::zeroed();
                info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
                let ok = SetInformationJobObject(
                    handle,
                    JobObjectExtendedLimitInformation,
                    &info as *const _ as *const c_void,
                    std::mem::size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
                );
                if ok == 0 {
                    CloseHandle(handle);
                    return None;
                }
                Some(Self { handle: handle as isize })
            }
        }

        /// 把已拉起的子进程挂进作业对象。挂不上不致命：关窗时的显式 stop 仍在。
        pub fn assign(&self, pid: u32) -> bool {
            unsafe {
                let proc = OpenProcess(PROCESS_SET_QUOTA | PROCESS_TERMINATE, 0, pid);
                if proc == 0 {
                    return false;
                }

                let ok = AssignProcessToJobObject(self.handle as HANDLE, proc);
                CloseHandle(proc);
                ok != 0
            }
        }
    }

    impl Drop for Job {
        fn drop(&mut self) {
            // 关句柄 = 作业关闭 = 挂在上面的进程全收掉。
            unsafe {
                let _ = CloseHandle(self.handle as HANDLE);
            }
        }
    }
}

#[cfg(windows)]
pub use imp::Job;

#[cfg(not(windows))]
pub struct Job;

#[cfg(not(windows))]
impl Job {
    pub fn create() -> Option<Self> {
        Some(Job)
    }
    pub fn assign(&self, _pid: u32) -> bool {
        false
    }
}
