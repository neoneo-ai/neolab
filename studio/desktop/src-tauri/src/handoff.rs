//! 握手文件读取：认 `generation` 递增 + 端口就绪 + token 对得上，不认旧文件。

use serde::Deserialize;
use std::path::Path;
use std::time::{Duration, Instant};

#[derive(Debug, Clone, Deserialize, Default)]
pub struct Handoff {
    // schema_version / kind / backend_pid / requested_port 是握手文件的完整形状，
    // 壳侧只读 port / token / generation，其余保留给日志与排障。
    #[allow(dead_code)]
    #[serde(default)]
    pub schema_version: u32,
    #[allow(dead_code)]
    #[serde(default)]
    pub kind: String,
    #[serde(default)]
    pub token: String,
    #[allow(dead_code)]
    #[serde(default)]
    pub backend_pid: u32,
    #[serde(default)]
    pub generation: u64,
    #[allow(dead_code)]
    #[serde(default)]
    pub requested_port: u16,
    #[serde(default)]
    pub port: u16,
}


pub fn read(path: &Path) -> Option<Handoff> {
    let text = std::fs::read_to_string(path).ok()?;
    serde_json::from_str(&text).ok()
}

/// 轮询握手文件。`min_generation` 用来拒绝上一轮留下的旧文件。
pub fn wait_for(path: &Path, min_generation: u64, token: &str, timeout: Duration) -> Option<Handoff> {
    let deadline = Instant::now() + timeout;
    while Instant::now() < deadline {
        if let Some(h) = read(path) {
            let token_ok = token.is_empty() || h.token == token;
            if h.generation >= min_generation && h.port > 0 && token_ok {
                return Some(h);
            }
        }
        std::thread::sleep(Duration::from_millis(250));
    }
    None
}
