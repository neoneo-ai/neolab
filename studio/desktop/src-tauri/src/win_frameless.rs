//! 数据目录与窗口几何记忆（逻辑像素，跨 DPI 稳定）。
//!
//! 目录口径与 Python 侧一致：`环境变量 > 锚点指针 > 安装目录/data > 锚点/data`。
//! 输入 / 输出 / 日志 / 配置 / 握手 / 窗口几何都在数据目录里 —— 迁移就是挪一个目录。
//! 全屏时不存几何：存的是整屏矩形，下次开机铺满屏幕（原版踩过的坑）。

use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use tauri::Window;

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct Geometry {
    /// -1 = 未保存过位置（交给系统居中）。
    pub x: f64,
    pub y: f64,
    pub w: f64,
    pub h: f64,
    pub maximized: bool,
}

pub const DEFAULT_W: f64 = 1280.0;
pub const DEFAULT_H: f64 = 820.0;

/// 迁移锚点：%APPDATA%\Neo-Studio-Desktop。只存 data_dir 指针与旧版遗留数据，永不迁。
pub fn anchor_dir() -> PathBuf {
    let base = std::env::var("APPDATA")
        .map(PathBuf::from)
        .unwrap_or_else(|_| {
            std::env::var("USERPROFILE")
                .map(PathBuf::from)
                .unwrap_or_else(|_| PathBuf::from("."))
        });
    base.join("Neo-Studio-Desktop")
}

fn pointer_path() -> PathBuf {
    anchor_dir().join("configs").join("studio_config.json")
}

fn pinned_data_dir() -> Option<String> {
    let text = std::fs::read_to_string(pointer_path()).ok()?;
    let value: serde_json::Value = serde_json::from_str(&text).ok()?;
    let s = value.get("data_dir")?.as_str()?.trim().to_string();
    (!s.is_empty()).then_some(s)
}

/// 能建能写才算可写（只读位置、不存在的盘一次判掉）。
pub fn writable(dir: &Path) -> bool {
    if std::fs::create_dir_all(dir).is_err() {
        return false;
    }
    let probe = dir.join(".neo-write-test");
    match std::fs::write(&probe, b"ok") {
        Ok(_) => {
            let _ = std::fs::remove_file(&probe);
            true
        }
        Err(_) => false,
    }
}

fn resolve_data_root() -> (PathBuf, String) {
    if let Ok(v) = std::env::var("NEO_STUDIO_DATA") {
        if !v.trim().is_empty() {
            return (PathBuf::from(v.trim()), String::new());
        }
    }
    if let Some(pinned) = pinned_data_dir() {
        return (PathBuf::from(pinned), String::new());
    }
    let default = install_dir().join("data");
    if writable(&default) {
        return (default, String::new());
    }
    let fallback = anchor_dir().join("data");
    writable(&fallback);
    (
        fallback,
        format!(
            "安装目录不可写，数据目录已回落：{} → {}",
            default.display(),
            anchor_dir().join("data").display()
        ),
    )
}

/// 数据目录：一切可迁移的东西都在这一个目录里。
pub fn data_root() -> PathBuf {
    resolve_data_root().0
}

/// 非空就是「发生了回落」，界面原样显示，不粉饰。
pub fn data_root_note() -> String {
    resolve_data_root().1
}

/// 安装目录：exe 所在目录（便携 exe 放哪个盘，数据就跟哪个盘）。
pub fn install_dir() -> PathBuf {
    if let Ok(v) = std::env::var("NEO_STUDIO_INSTALL_DIR") {
        if !v.trim().is_empty() {
            return PathBuf::from(v.trim());
        }
    }
    std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(|p| p.to_path_buf()))
        .unwrap_or_else(|| anchor_dir())
}

pub fn geometry_path(root: &Path) -> PathBuf {
    root.join("window.json")
}

fn fallback_geometry() -> Geometry {
    Geometry {
        x: -1.0,
        y: -1.0,
        w: DEFAULT_W,
        h: DEFAULT_H,
        maximized: false,
    }
}

/// 先读数据目录，读不到再读旧位置 —— 迁移后窗口位置不丢。
pub fn load_geometry(root: &Path) -> Geometry {
    for path in [root.to_path_buf(), anchor_dir()] {
        let Ok(text) = std::fs::read_to_string(geometry_path(&path)) else {
            continue;
        };
        let Ok(g) = serde_json::from_str::<Geometry>(&text) else {
            continue;
        };
        if g.w < 200.0 || g.h < 200.0 {
            return fallback_geometry(); // 坏文件不端出来当窗口尺寸
        }
        return g;
    }
    fallback_geometry()
}

pub fn save_geometry(root: &Path, geo: &Geometry) {
    let _ = std::fs::create_dir_all(root);
    if let Ok(text) = serde_json::to_string_pretty(geo) {
        let _ = std::fs::write(geometry_path(root), text);
    }
}

/// 从窗口现状取几何（逻辑像素）。全屏状态返回 None —— 不存整屏矩形。
pub fn capture(window: &Window) -> Option<Geometry> {
    if window.is_fullscreen().unwrap_or(false) {
        return None;
    }
    let scale = window.scale_factor().ok()?.max(0.5);
    let size = window.inner_size().ok()?;
    let pos = window.outer_position().ok()?;
    Some(Geometry {
        x: pos.x as f64 / scale,
        y: pos.y as f64 / scale,
        w: size.width as f64 / scale,
        h: size.height as f64 / scale,
        maximized: window.is_maximized().unwrap_or(false),
    })
}
