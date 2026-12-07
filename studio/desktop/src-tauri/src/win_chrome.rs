//! 自绘标题栏的窗口层（无边框）：拖动 / 最小化 / 最大化 / 全屏 / 无边框开关 / 主题底色。
//!
//! 口径逐条照源桌面端 `app/studio_app.py` 的 `win_*` 一族（pywebview 版实测过的行为），落到 Tauri 上：
//! · 最大化自己铺工作区矩形 —— 无边框窗口走系统 maximize 给的是整屏矩形，任务栏会被盖住。这块矩形系统
//!   不认（`is_maximized` 恒 false），状态与还原矩形由这里记，关窗存几何也认这里这份。
//! · 拖动走窗口线程自循环 —— 按下交回系统那条路在 WebView2 里不稳（源项目实测过），这里按「光标 - 抓取
//!   偏移」搬窗口：跨 SM_CXDRAG 阈值那一刻先退全屏 / 还原最大化，再按新矩形重算抓取偏移；左键一松就停。
//!   同步命令跑在窗口所属线程上，循环期间事件循环让给拖动，JS 侧的 promise 在松手后落地（源项目同形态）。
//! · 标题栏与那圈缩放边框钉成页面底色（DWM）—— 换配色跟着换。Win10 不认这两个属性，只回非零 HRESULT，
//!   没有分支要走。
//! · 无边框开关写进 `<数据根>/configs/studio_config.json` 的 `frameless` 键：与 Python 侧设置同一份文件。

use std::path::{Path, PathBuf};
use std::time::Duration;

use serde::Serialize;
use tauri::window::Color;
use tauri::{AppHandle, Manager, PhysicalPosition, PhysicalSize, Theme, WebviewWindow};

use crate::win_frameless;
use crate::AppState;

#[cfg(windows)]
use windows_sys::Win32::Foundation::POINT;
#[cfg(windows)]
use windows_sys::Win32::Graphics::Dwm::{
    DwmSetWindowAttribute, DWMWA_BORDER_COLOR, DWMWA_CAPTION_COLOR,
};
// Tauri 的 hwnd() 给的是 `windows`  crate 的 HWND（`.0` 是 isize）；windows-sys 的 HWND 就是 isize。
#[cfg(windows)]
use windows_sys::Win32::UI::Input::KeyboardAndMouse::{
    GetAsyncKeyState, ReleaseCapture, SetCapture, VK_LBUTTON,
};
#[cfg(windows)]
use windows_sys::Win32::UI::WindowsAndMessaging::{
    GetCursorPos, GetSystemMetrics, SetWindowPos, SM_CXDRAG, SWP_NOACTIVATE, SWP_NOZORDER,
};

/// 窗口矩形（物理像素）：`SetWindowPos` 直接吃这一套。
#[derive(Debug, Clone, Copy)]
pub struct Rect {
    pub x: i32,
    pub y: i32,
    pub w: i32,
    pub h: i32,
}

/// 顶栏要的状态。`frameless` 决定自绘控件出不出，`maximized` / `fullscreen` 决定图标。
/// 最大化是自己铺的工作区矩形，系统不认 —— 状态由这里记（源项目同口径）。
#[derive(Debug)]
pub struct Chrome {
    pub frameless: bool,
    pub maximized: bool,
    pub fullscreen: bool,
    pub theme: String,
    pub restore: Option<Rect>,
}

impl Default for Chrome {
    fn default() -> Self {
        Self {
            frameless: true,
            maximized: false,
            fullscreen: false,
            theme: "dark".to_string(),
            restore: None,
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize)]
pub struct WinState {
    pub frameless: bool,
    pub maximized: bool,
    pub fullscreen: bool,
}

/// 窗口底色 = 页面 `--ns-bg` 那枚 token（`web/src/styles.css` 同源）。认不出的值落回深色。
pub const DARK_BG: (u8, u8, u8) = (0x17, 0x17, 0x1b);
pub const LIGHT_BG: (u8, u8, u8) = (0xff, 0xff, 0xff);

pub fn theme_bg(theme: &str) -> (u8, u8, u8) {
    if theme == "light" {
        LIGHT_BG
    } else {
        DARK_BG
    }
}

pub fn theme_color(theme: &str) -> Color {
    let (r, g, b) = theme_bg(theme);
    Color(r, g, b, 0)
}

/// COLORREF 是 `0x00bbggrr`：照网页那串顺序传进去，颜色是反的。
#[cfg(windows)]
fn dwm_color(theme: &str) -> i32 {
    let (r, g, b) = theme_bg(theme);
    ((b as i32) << 16) | ((g as i32) << 8) | r as i32
}

fn lock_err(e: impl std::fmt::Debug) -> String {
    format!("窗口状态锁失败：{e:?}")
}

fn with_chrome<T>(app: &AppHandle, f: impl FnOnce(&mut Chrome) -> T) -> Result<T, String> {
    let state = app.state::<AppState>();
    let mut guard = state.chrome.lock().map_err(lock_err)?;
    Ok(f(&mut guard))
}

pub fn snapshot(app: &AppHandle) -> WinState {
    with_chrome(app, |c| WinState {
        frameless: c.frameless,
        maximized: c.maximized,
        fullscreen: c.fullscreen,
    })
    .unwrap_or(WinState {
        frameless: true,
        maximized: false,
        fullscreen: false,
    })
}


/* ---------- 启动配置（与 Python 侧同一份文件，各写各的键） ---------- */

fn config_path(root: &Path) -> PathBuf {
    root.join("configs").join("studio_config.json")
}

fn read_config(root: &Path) -> serde_json::Map<String, serde_json::Value> {
    std::fs::read_to_string(config_path(root))
        .ok()
        .and_then(|t| serde_json::from_str::<serde_json::Value>(&t).ok())
        .and_then(|v| v.as_object().cloned())
        .unwrap_or_default()
}

/// 合并写一个键：不整份覆盖 —— 设置页那边随时在写同一份文件。
pub fn merge_config(root: &Path, key: &str, value: serde_json::Value) -> Result<(), String> {
    let mut cfg = read_config(root);
    cfg.insert(key.to_string(), value);
    let path = config_path(root);
    if let Some(dir) = path.parent() {
        let _ = std::fs::create_dir_all(dir);
    }
    let text = serde_json::to_string_pretty(&serde_json::Value::Object(cfg)).map_err(|e| e.to_string())?;
    std::fs::write(&path, text).map_err(|e| format!("写启动配置失败 {}：{e}", path.display()))
}

/// 缺键 = 无边框：老配置文件的窗口一直是无边框，建窗口径不变。
pub fn load_frameless(root: &Path) -> bool {
    read_config(root)
        .get("frameless")
        .and_then(|v| v.as_bool())
        .unwrap_or(true)
}

/// 系统那一套深浅：`HKCU\Software\Microsoft\Windows\CurrentVersion\Themes\Personalize` 的
/// `AppsUseLightTheme`（组策略没这一枚、注册表被挡、非 Windows 都读不到 —— 落回深色，与页面基准同一口径）。
#[cfg(windows)]
pub fn system_theme() -> &'static str {
    use std::ffi::OsStr;
    use std::os::windows::ffi::OsStrExt;
    use windows_sys::Win32::System::Registry::{
        RegCloseKey, RegOpenKeyExW, RegQueryValueExW, HKEY, HKEY_CURRENT_USER, KEY_READ, REG_DWORD,
    };
    // windows-sys 0.52 里 PCWSTR 就是 *const u16（类型别名，不是包装结构）：宽字符自己铺，末尾补 0。
    let wide = |s: &str| -> Vec<u16> {
        OsStr::new(s).encode_wide().chain(std::iter::once(0)).collect()
    };
    let sub = wide("Software\\Microsoft\\Windows\\CurrentVersion\\Themes\\Personalize");
    let name = wide("AppsUseLightTheme");
    let mut hkey: HKEY = 0;
    let mut buf: u32 = 0;
    let mut kind: u32 = 0;
    let mut size = std::mem::size_of::<u32>() as u32;
    unsafe {
        if RegOpenKeyExW(HKEY_CURRENT_USER, sub.as_ptr(), 0, KEY_READ, &mut hkey) != 0 {
            return "dark";
        }
        let code = RegQueryValueExW(
            hkey,
            name.as_ptr(),
            std::ptr::null_mut(),
            &mut kind,
            &mut buf as *mut u32 as *mut u8,
            &mut size,
        );
        RegCloseKey(hkey);
        if code != 0 || kind != REG_DWORD {
            return "dark";
        }
    }
    if buf == 0 { "dark" } else { "light" }
}

#[cfg(not(windows))]
pub fn system_theme() -> &'static str {
    "dark"
}

/// 选择 → 生效深浅：auto 交给系统，浅色/深色照选，认不出的一律落回深色。
/// 页面（`web/src/lib/theme.ts` 的 resolveTheme）与这里同一口径：配置里存的是选择，落值由读的一方算。
pub fn resolve_theme(value: &str, system: &str) -> &'static str {
    match value {
        "light" => "light",
        "auto" => {
            if system == "light" {
                "light"
            } else {
                "dark"
            }
        }
        _ => "dark",
    }
}

/// 开机底色：配置里那档选择落成真深浅（auto 交给系统）。缺键 = 深色。
pub fn load_theme(root: &Path) -> String {
    let choice = read_config(root)
        .get("theme")
        .and_then(|v| v.as_str())
        .unwrap_or("dark")
        .to_string();
    resolve_theme(&choice, system_theme()).to_string()
}

/// 壳自己的日志：`<数据根>/logs/tauri.log`。窗口层出问题只有这里能看到过程。
pub fn log_line(text: &str) {
    use std::io::Write;
    let path = win_frameless::data_root().join("logs").join("tauri.log");
    if let Some(dir) = path.parent() {
        let _ = std::fs::create_dir_all(dir);
    }
    let Ok(mut file) = std::fs::OpenOptions::new().create(true).append(true).open(&path) else {
        return;
    };
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let _ = writeln!(file, "[{secs}] {text}");
}

/* ---------- 窗口几何与底色 ---------- */

/// 原生窗口句柄（windows-sys 口径）。Tauri 的 `hwnd()` 给的是 `windows` crate 的 `HWND`，`.0` 才是句柄值。
#[cfg(windows)]
fn native_hwnd(window: &WebviewWindow) -> Result<isize, String> {
    window
        .hwnd()
        .map(|h| h.0 as isize)
        .map_err(|e| format!("拿不到窗口句柄：{e}"))
}

fn current_rect(window: &WebviewWindow) -> Option<Rect> {
    let pos = window.outer_position().ok()?;
    let size = window.outer_size().ok()?;
    Some(Rect {
        x: pos.x,
        y: pos.y,
        w: size.width as i32,
        h: size.height as i32,
    })
}

/// 还原用的矩形：外位置 + **内尺寸**（物理像素）—— 与 `win_frameless::capture` 同一套口径，
/// 存进 window.json 与读出来建窗都是同一份，不掺边框厚度的估算。
fn current_restore(window: &WebviewWindow) -> Option<Rect> {
    let pos = window.outer_position().ok()?;
    let size = window.inner_size().ok()?;
    Some(Rect {
        x: pos.x,
        y: pos.y,
        w: size.width as i32,
        h: size.height as i32,
    })
}

/// 还原：内尺寸 + 外位置（Tauri 的 set_size / set_position 就是这个口径，跨平台一致）。
fn set_restore(window: &WebviewWindow, r: Rect) -> Result<(), String> {
    window
        .set_size(PhysicalSize::new(r.w.max(1) as u32, r.h.max(1) as u32))
        .map_err(|e| e.to_string())?;
    window
        .set_position(PhysicalPosition::new(r.x, r.y))
        .map_err(|e| e.to_string())
}

/// 摆窗口矩形。走 `SetWindowPos` 而不是 `set_size`：后者吃的是客户区，无边框那圈缩放边框的宽度会被
/// 算进去，工作区矩形对不齐（任务栏边缘差出一条可见的缝）。
fn set_rect(window: &WebviewWindow, r: Rect) -> Result<(), String> {
    #[cfg(windows)]
    {
        let hwnd = native_hwnd(window)?;
        unsafe {
            SetWindowPos(
                hwnd,
                0,
                r.x,
                r.y,
                r.w.max(1),
                r.h.max(1),
                SWP_NOZORDER | SWP_NOACTIVATE,
            );
        }
        Ok(())
    }
    #[cfg(not(windows))]
    {
        window
            .set_size(PhysicalSize::new(r.w.max(1) as u32, r.h.max(1) as u32))
            .map_err(|e| e.to_string())?;
        window
            .set_position(PhysicalPosition::new(r.x, r.y))
            .map_err(|e| e.to_string())
    }
}

fn move_window(window: &WebviewWindow, x: i32, y: i32) {
    let _ = window.set_position(PhysicalPosition::new(x, y));
}

/// 当前显示器去掉任务栏的那块：无边框窗口走系统 maximize 给的是整屏矩形，任务栏会被盖住。
fn work_area(window: &WebviewWindow) -> Result<Rect, String> {
    let monitor = window
        .current_monitor()
        .map_err(|e| e.to_string())?
        .ok_or_else(|| "拿不到当前显示器，铺不了工作区".to_string())?;
    let area = monitor.work_area();
    Ok(Rect {
        x: area.position.x,
        y: area.position.y,
        w: area.size.width as i32,
        h: area.size.height as i32,
    })
}

/// 窗口底色 + 标题栏/边框色 + 系统深浅，一次贴齐。
pub fn apply_theme(window: &WebviewWindow, theme: &str) {
    let _ = window.set_background_color(Some(theme_color(theme)));
    let _ = window.set_theme(if theme == "light" {
        Some(Theme::Light)
    } else {
        Some(Theme::Dark)
    });
    #[cfg(windows)]
    {
        let Ok(hwnd) = native_hwnd(window) else { return };
        let color = dwm_color(theme);
        unsafe {
            // Win10 不认这两个属性：只回非零 HRESULT，没有分支要走。
            DwmSetWindowAttribute(
                hwnd,
                DWMWA_BORDER_COLOR as u32,
                &color as *const _ as *const _,
                4,
            );
            DwmSetWindowAttribute(
                hwnd,
                DWMWA_CAPTION_COLOR as u32,
                &color as *const _ as *const _,
                4,
            );
        }
    }
}

/// 关窗存几何：自铺的工作区矩形不能当普通尺寸存（下次开机铺满工作区 —— 原版踩过的坑），
/// 存还原矩形才是下次开机该用的那副。不在最大化状态返回 None，交给 `win_frameless::capture`。
pub fn restore_geometry(app: &AppHandle, window: &tauri::Window) -> Option<win_frameless::Geometry> {
    let (maximized, restore) = with_chrome(app, |c| (c.maximized, c.restore)).ok()?;
    if !maximized {
        return None;
    }
    let r = restore?;
    let scale = window.scale_factor().ok()?.max(0.5);
    Some(win_frameless::Geometry {
        x: r.x as f64 / scale,
        y: r.y as f64 / scale,
        w: r.w as f64 / scale,
        h: r.h as f64 / scale,
        maximized: true,
    })
}



/* ---------- 窗口动作 ---------- */

pub fn minimize(window: &WebviewWindow) -> Result<(), String> {
    window.minimize().map_err(|e| e.to_string())
}

pub fn maximize(app: &AppHandle, window: &WebviewWindow) -> Result<WinState, String> {
    let frameless = with_chrome(app, |c| c.frameless)?;
    let was_max = with_chrome(app, |c| c.maximized)?;
    if was_max {
        let restore = with_chrome(app, |c| {
            c.maximized = false;
            c.restore.take()
        })?;
        match restore {
            Some(r) => set_restore(window, r)?,
            None => {
                let _ = window.unmaximize();
            }
        }
    } else if frameless {
        let rect = current_restore(window);
        let area = work_area(window)?;
        with_chrome(app, |c| {
            c.maximized = true;
            c.restore = rect;
        })?;
        set_rect(window, area)?;
    } else {
        window.maximize().map_err(|e| e.to_string())?;
        with_chrome(app, |c| {
            c.maximized = true;
            c.restore = None;
        })?;
    }
    let state = snapshot(app);
    log_line(&format!("maximize → maximized {}", state.maximized));
    Ok(state)
}

pub fn toggle_fullscreen(app: &AppHandle, window: &WebviewWindow) -> Result<WinState, String> {
    let now = with_chrome(app, |c| {
        c.fullscreen = !c.fullscreen;
        c.fullscreen
    })?;
    window.set_fullscreen(now).map_err(|e| e.to_string())?;
    // 退出全屏系统会把窗口样式写回建窗时的值：无边框与底色重贴一遍（源项目同口径）。
    let (frameless, theme) = with_chrome(app, |c| (c.frameless, c.theme.clone()))?;
    let _ = window.set_decorations(!frameless);
    apply_theme(window, &theme);
    log_line(&format!("fullscreen → {now}"));
    Ok(snapshot(app))
}

#[cfg(windows)]
fn cursor_pos() -> (i32, i32) {
    let mut pt = POINT { x: 0, y: 0 };
    unsafe {
        GetCursorPos(&mut pt as *mut POINT);
    }
    (pt.x, pt.y)
}

/// 左键还按着没有：拖动循环靠它收尾 —— 光标可能已经在窗口外面，只有全局键态靠得住。
#[cfg(windows)]
fn left_button_down() -> bool {
    unsafe { (GetAsyncKeyState(VK_LBUTTON as i32) as u16) & 0x8000 != 0 }
}

/// 无边框拖动：自己跟住光标搬窗口（源项目逐条实测过的循环）。
/// 必须跑在窗口所属线程上：`SetCapture` 只认窗口的所属线程，捕获不过来的话 WebView2 继续吃鼠标消息
/// （拖动时选中文本之类），松手也传不到这边。
#[cfg(windows)]
fn drag_loop(app: &AppHandle, window: &WebviewWindow) -> Result<(), String> {
    let hwnd = native_hwnd(window)?;
    let start = current_rect(window).ok_or_else(|| "拿不到窗口矩形，拖不动".to_string())?;
    let (x0, y0) = cursor_pos();
    // 抓取偏移：光标在窗口里的位置，拖动中不许变。
    let mut dx = x0 - start.x;
    let mut dy = y0 - start.y;
    let threshold = unsafe { GetSystemMetrics(SM_CXDRAG) }.max(2);
    unsafe {
        SetCapture(hwnd);
    }
    let mut steps = 0usize;
    while left_button_down() {
        let (x, y) = cursor_pos();
        if steps == 0 {
            if (x - x0).abs() < threshold && (y - y0).abs() < threshold {
                std::thread::sleep(Duration::from_millis(8));
                continue;
            }
            // 跨阈值那一刻：整屏 / 整块工作区大小的窗口不能跟着光标跑，先退回去。
            let state = snapshot(app);
            if state.fullscreen {
                toggle_fullscreen(app, window)?;
            } else if state.maximized {
                maximize(app, window)?;
            }
            if state.fullscreen || state.maximized {
                // 还原换了窗口矩形：抓取偏移按光标在新矩形里的位置重算。
                if let Some(now) = current_rect(window) {
                    dx = x - now.x;
                    dy = y - now.y;
                }
            }
        }
        move_window(window, x - dx, y - dy);
        steps += 1;
        std::thread::sleep(Duration::from_millis(8));
    }
    unsafe {
        ReleaseCapture();
    }
    // 0 = 按下没走出阈值（那就是单击），或左键已经不在了。
    log_line(&format!("drag {steps} steps"));
    Ok(())
}

pub fn start_drag(app: &AppHandle, window: &WebviewWindow) -> Result<WinState, String> {
    #[cfg(windows)]
    let dragged = drag_loop(app, window);
    #[cfg(not(windows))]
    let dragged = window.start_dragging().map_err(|e| e.to_string());
    dragged?;
    Ok(snapshot(app))
}


/* ---------- 无边框开关与主题 ---------- */

pub fn apply_frameless(app: &AppHandle, window: &WebviewWindow, on: bool) -> Result<serde_json::Value, String> {
    let frameless = on;
    let theme = with_chrome(app, |c| {
        c.frameless = frameless;
        // 装回系统标题栏时最大化交给系统：自铺的工作区矩形不再成立。
        if !frameless {
            c.maximized = false;
            c.restore = None;
        }
        c.theme.clone()
    })?;
    window
        .set_decorations(!frameless)
        .map_err(|e| format!("切换窗口边框失败：{e}"))?;
    apply_theme(window, &theme);
    merge_config(&win_frameless::data_root(), "frameless", serde_json::json!(frameless))?;
    log_line(&format!("frameless {frameless}"));
    Ok(serde_json::json!({
        "ok": true,
        "frameless": frameless,
        "msg": if frameless { "无边框窗口已开启" } else { "已恢复系统标题栏" },
    }))
}

pub fn report_theme(app: &AppHandle, scheme: &str) -> Result<serde_json::Value, String> {
    let theme = if scheme == "light" { "light" } else { "dark" };
    let changed = with_chrome(app, |c| {
        if c.theme == theme {
            false
        } else {
            c.theme = theme.to_string();
            true
        }
    })?;
    // 页面每装载回报一次：同一套深浅不必重画窗口，也不必再落盘。
    if !changed {
        return Ok(serde_json::json!({ "ok": true, "theme": theme, "changed": false }));
    }
    if let Some(window) = app.get_webview_window("main") {
        apply_theme(&window, theme);
    }
    merge_config(&win_frameless::data_root(), "theme", serde_json::json!(theme))?;
    log_line(&format!("theme {theme}"));
    Ok(serde_json::json!({ "ok": true, "theme": theme, "changed": true }))
}

/* ---------- 前端入口 ---------- */

#[tauri::command]
pub fn win_state(app: AppHandle) -> WinState {
    snapshot(&app)
}

#[tauri::command]
pub fn win_minimize(window: WebviewWindow) -> Result<(), String> {
    minimize(&window)
}

#[tauri::command]
pub fn win_maximize(app: AppHandle, window: WebviewWindow) -> Result<WinState, String> {
    maximize(&app, &window)
}

#[tauri::command]
pub fn win_fullscreen(app: AppHandle, window: WebviewWindow) -> Result<WinState, String> {
    toggle_fullscreen(&app, &window)
}

/// 顶栏按下就调这里：命令在窗口线程里跟完整个拖动循环才返回，前端的 promise 在松手时落地。
#[tauri::command]
pub fn win_start_drag(app: AppHandle, window: WebviewWindow) -> Result<WinState, String> {
    start_drag(&app, &window)
}

#[tauri::command]
pub fn set_frameless(app: AppHandle, window: WebviewWindow, on: bool) -> Result<serde_json::Value, String> {
    apply_frameless(&app, &window, on)
}

#[tauri::command]
pub fn set_theme(app: AppHandle, scheme: String) -> Result<serde_json::Value, String> {
    report_theme(&app, &scheme)
}

#[cfg(test)]
mod tests {
    use super::resolve_theme;

    #[test]
    fn 选择落值_浅色深色照选() {
        assert_eq!(resolve_theme("light", "dark"), "light");
        assert_eq!(resolve_theme("dark", "light"), "dark");
    }

    #[test]
    fn 选择落值_auto_交给系统那一读() {
        assert_eq!(resolve_theme("auto", "light"), "light");
        assert_eq!(resolve_theme("auto", "dark"), "dark");
    }

    #[test]
    fn 选择落值_认不出的一律深色() {
        // 手写过的脏值、缺键、auto 之外的一切：与 theme_bg 同一口径落回深色，不闪白。
        assert_eq!(resolve_theme("", "light"), "dark");
        assert_eq!(resolve_theme("neon", "light"), "dark");
    }
}
