//! 桌面壳命令的 ACL 回归测试。
//!
//! 背景（踩过的坑）：打包形态下页面由引擎 sidecar 从 `http://127.0.0.1:<port>/` 提供，
//! tauri 的 `Webview::is_local_url` 只把 `tauri://`、`devUrl`/`frontendDist`、自注册协议算 local，
//! 于是这条页面是 **remote 来源**；而 remote 来源会对**所有**命令强制走 ACL
//! （`tauri-2.12.7/src/webview/mod.rs`：`plugin_command.is_some() || has_app_acl_manifest || !is_local`）。
//! 应用命令此前没有任何 app 层 manifest，`resolve_access` 恒为 `None`，
//! 前端点 × 就收到「Command quit not allowed by ACL」。dev 跑 devUrl（local）会跳过检查，
//! 所以这条只在便携版/安装包上暴露。
//!
//! 这里直接复用构建产物 `gen/schemas/`（build.rs 生成）离线复算 ACL，
//! 不依赖窗口和 WebView2，判据是确定的。

use std::collections::BTreeMap;
use std::path::Path;

use tauri::ipc::{Origin, RuntimeAuthority};
use tauri::utils::acl::capability::Capability;
use tauri::utils::acl::manifest::Manifest;
use tauri::utils::acl::resolved::Resolved;
use tauri::utils::acl::APP_ACL_KEY;
use tauri::utils::platform::Target;
use tauri::Url;

/// 必须与 `lib.rs` 的 `generate_handler!` 一一对应，且与 `permissions/shell.toml` 同步。
const SHELL_COMMANDS: &[&str] = &[
    "quit",
    "studio_status",
    "open_dir",
    "open_url",
    "ping",
    "spawn_update_wrapper",
    "win_state",
    "win_minimize",
    "win_maximize",
    "win_fullscreen",
    "win_start_drag",
    "set_frameless",
    "set_theme",
];

fn schema(name: &str) -> String {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("gen")
        .join("schemas")
        .join(name);
    std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("读 {} 失败：{e}", path.display()))
}

fn acl() -> BTreeMap<String, Manifest> {
    serde_json::from_str(&schema("acl-manifests.json")).expect("acl-manifests.json 应可解析")
}

fn capabilities() -> BTreeMap<String, Capability> {
    serde_json::from_str(&schema("capabilities.json")).expect("capabilities.json 应可解析")
}

fn authority() -> RuntimeAuthority {
    let acl = acl();
    let resolved = Resolved::resolve(&acl, capabilities(), Target::current()).expect("ACL 解析失败");
    RuntimeAuthority::new(acl, resolved)
}

/// 生产页面（sidecar 直连）与 dev 页面都要覆盖。
fn origins() -> Vec<(String, Origin)> {
    [
        ("local（devUrl / tauri://）".to_string(), Origin::Local),
        (
            "http://127.0.0.1:8765/（便携版直连）".to_string(),
            Origin::Remote {
                url: "http://127.0.0.1:8765/".parse::<Url>().unwrap(),
            },
        ),
        (
            "http://localhost:8765/".to_string(),
            Origin::Remote {
                url: "http://localhost:8765/".parse::<Url>().unwrap(),
            },
        ),
    ]
    .into_iter()
    .collect()
}

#[test]
fn app_acl_manifest_is_generated() {
    // permissions/shell.toml 没进 manifest 的话，remote 来源必然全拒。
    assert!(
        acl().contains_key(APP_ACL_KEY),
        "gen/schemas/acl-manifests.json 缺少 app manifest（{APP_ACL_KEY}）"
    );
}

#[test]
fn shell_commands_allowed_on_every_origin() {
    let authority = authority();
    for (label, origin) in origins() {
        for cmd in SHELL_COMMANDS {
            let access = authority.resolve_access(cmd, "main", "main", &origin);
            assert!(
                access.is_some(),
                "命令 {cmd} 在来源 {label} 下被 ACL 拒绝 —— 检查 permissions/shell.toml 与 capabilities/default.json"
            );
        }
    }
}

#[test]
fn core_window_commands_still_allowed_from_sidecar_origin() {
    // 顶栏那套走的是 core:window 插件命令。resolved.rs 会把 "core:" 前缀剥掉，
    // 所以运行时键名是 plugin:window|<cmd>，不是 plugin:core:window|<cmd>。
    let authority = authority();
    let remote = Origin::Remote {
        url: "http://127.0.0.1:8765/".parse::<Url>().unwrap(),
    };
    for cmd in [
        "plugin:window|minimize",
        "plugin:window|toggle_maximize",
        "plugin:window|set_fullscreen",
        "plugin:window|start_dragging",
    ] {
        assert!(
            authority.resolve_access(cmd, "main", "main", &remote).is_some(),
            "{cmd} 在 sidecar 直连来源下被 ACL 拒绝"
        );
    }
}

#[test]
fn ungranted_command_is_denied() {
    // ACL 不能是「全放行」：未授予的命令在 remote 来源下必须仍然被拒。
    let authority = authority();
    let remote = Origin::Remote {
        url: "http://127.0.0.1:8765/".parse::<Url>().unwrap(),
    };
    assert!(
        authority
            .resolve_access("not_a_shell_command", "main", "main", &remote)
            .is_none(),
        "未授予的命令不应通过 ACL"
    );
}

/// 首页自建卡「外部链接」的 scheme 门（`lib.rs` 的 `url_gate`）：只认 http / https，
/// 大小写不敏感；`js:` / `data:` / `file:` 一律拒——这条门与前端 `safeUrl`、后端
/// `home_layout._url` 是同一口径，三处任一处松了，一条坏地址就能被交进系统打开器。
#[test]
fn open_url_scheme_gate() {
    assert!(crate::url_gate("https://example.com/a?b=1&c=2").is_ok());
    assert!(crate::url_gate("http://127.0.0.1:8765/").is_ok());
    assert!(crate::url_gate("HTTPS://EXAMPLE.COM").is_ok());
    assert!(crate::url_gate("  https://ok.example  ").is_ok());
    assert!(crate::url_gate("javascript:alert(1)").is_err());
    assert!(crate::url_gate("data:text/html,<script>alert(1)</script>").is_err());
    assert!(crate::url_gate("file:///C:/Windows/system32").is_err());
    assert!(crate::url_gate("about:blank").is_err());
    assert!(crate::url_gate("").is_err());
}

