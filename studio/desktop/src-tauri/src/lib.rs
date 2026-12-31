//! Neo Studio 桌面壳：Tauri 2 + WebView2。
//!
//! 职责：单实例 → 建窗（启动页）→ 拉起引擎 sidecar（挂进 Job Object）→
//! 读握手文件拿 {port, token} → 就绪后原地导航接上 → 关窗只收自己拉起的那一路。

mod handoff;
mod job_object;
mod sidecar;
mod single_instance;
mod win_chrome;
mod win_frameless;

#[cfg(all(test, debug_assertions))]
mod shell_acl_tests;

use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::Duration;

use serde_json::{json, Value};
use tauri::{AppHandle, Emitter, Manager, Url, WebviewUrl, WebviewWindowBuilder};

const DEFAULT_PORT: u16 = 8765;
const STARTUP_EVENT: &str = "neo://startup-status";

pub struct AppState {
    sidecar: Mutex<Option<sidecar::Sidecar>>,
    job: Mutex<Option<job_object::Job>>,
    port: Mutex<u16>,
    token: String,
    /// 互斥体句柄随进程存活；Drop 即释放锁。
    _single: Mutex<Option<single_instance::SingleInstanceGuard>>,
    /// 自绘标题栏的状态：无边框 / 最大化 / 全屏 / 主题 / 还原矩形。最大化是自己铺的工作区矩形，
    /// 系统不认（is_maximized 恒 false），状态只有这里这份。
    pub chrome: Mutex<win_chrome::Chrome>,
}

fn gen_token() -> String {
    let mut bytes = [0u8; 32];
    if getrandom::getrandom(&mut bytes).is_err() {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        for (i, b) in bytes.iter_mut().enumerate() {
            *b = ((nanos >> (i % 16 * 4)) as u8) ^ (i as u8).wrapping_mul(37) ^ (std::process::id() as u8);
        }
    }
    bytes.iter().map(|b| format!("{:02x}", b)).collect()
}

/// Node 运行时定位：环境变量 → 设置里的「Node 运行时」→ 随包 `runtime/node.exe` → PATH 里的 node。
///
/// 不写死任何机器上的绝对路径：换机器就改设置那一格（`studio_config.json` 的 `node`），壳跟着走。
/// 引擎的 Python 解释器不由壳经手 —— Node 宿主按设置键 `python` 自行解析。
fn resolve_node(root: &Path, cfg: &Value) -> PathBuf {
    if let Ok(v) = std::env::var("NEO_STUDIO_NODE") {
        if !v.is_empty() {
            return PathBuf::from(v);
        }
    }
    if let Some(p) = config_str(cfg, "node") {
        return PathBuf::from(p);
    }
    let packaged = root.join("runtime").join("node.exe");
    if packaged.is_file() {
        return packaged;
    }
    PathBuf::from("node")
}

/// 宿主包目录（studio/host）：环境变量 → exe 旁 host/（打包形态）→ 仓库 host/（开发形态）。
fn resolve_host_dir() -> PathBuf {
    if let Ok(v) = std::env::var("NEO_STUDIO_NODE_APP_DIR") {
        if !v.is_empty() {
            return PathBuf::from(v);
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        let candidate = exe
            .parent()
            .unwrap_or(Path::new("."))
            .join("host");
        if candidate.join("dist").join("host.js").is_file() {
            return candidate;
        }
    }
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../host")
}

/// 设置文件那一份：`<数据目录>/configs/studio_config.json`。
///
/// 数据目录与 Node 宿主侧 `paths.ts` 同源（`win_frameless::resolve_data_root`：环境变量 → 锚点指针 →
/// 安装目录默认 → 回落 `%APPDATA%`）。壳只读这一份定「用哪个运行时、指哪个根」，
/// 生效值由宿主侧在拉起引擎之前落进环境变量 —— 两边同源，壳不猜第二套。
/// 配置文本 → JSON：BOM 容错（外部工具如 PowerShell 5.1 Set-Content -Encoding UTF8 写的配置
/// 带 BOM，serde_json 会炸 —— 与宿主侧 paths.readJson 同口径手工剥，不静默丢整份配置）。
fn parse_config_text(text: &str) -> Value {
    serde_json::from_str::<Value>(&text.trim_start_matches('\u{FEFF}'))
        .unwrap_or_else(|_| Value::Object(serde_json::Map::new()))
}

fn studio_config() -> Value {
    let path = win_frameless::data_root().join("configs").join("studio_config.json");
    std::fs::read_to_string(path)
        .ok()
        .map(|text| parse_config_text(&text))
        .unwrap_or_else(|| Value::Object(serde_json::Map::new()))
}

/// 设置里的一个字符串值：空串 / 全空白都算「没填」。
fn config_str(cfg: &Value, key: &str) -> Option<String> {
    cfg.get(key)
        .and_then(|x| x.as_str())
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

/// 根的解析：环境变量 → 设置键 → 探测（随包 `engine/` → 安装目录同级 `engine`，即 monorepo 开发形态）→ 本机默认。
/// 与 Node 宿主侧 `paths.resolveRoot` 同一条链，两边指同一个根。
fn resolve_root(env_key: &str, cfg: &Value, cfg_key: &str, candidates: &[PathBuf], default: &str) -> PathBuf {
    if let Some(v) = std::env::var(env_key).ok().filter(|s| !s.trim().is_empty()) {
        return PathBuf::from(v.trim());
    }
    if let Some(v) = config_str(cfg, cfg_key) {
        return PathBuf::from(v);
    }
    for cand in candidates {
        if cand.is_dir() {
            return cand.clone();
        }
    }
    PathBuf::from(default)
}

#[tauri::command]
fn ping() -> String {
    "pong".to_string()
}

#[tauri::command]
fn quit(app: AppHandle) {
    app.exit(0);
}

/// 更新安装编排（host 驱动更新机制，2026-12-31）：host 是 sidecar、挂进 KILL_ON_JOB_CLOSE 的作业 ——
/// 应用退出时 host 与引擎全收；host 拉起的安装壳会随 job 被杀、等不到应用退出。所以安装壳由
/// **壳**自己拉起（NeoStudio.exe 不在 job 里，它拉起的壳也不在）：等本应用进程退出 → 静装（/S）
/// → 重启新 exe。调用方（web）先 POST /studio/update/install 下载、再发这一发、再 quit ——
/// 「等进程退出」保证先后，不靠时序碰运气。
#[tauri::command]
fn spawn_update_wrapper(installer: String) -> Result<String, String> {
    let path = installer.trim();
    if path.is_empty() {
        return Err("安装包路径为空".to_string());
    }
    // 等的是本程序（NeoStudio.exe）退出：std::process::id() 就是它 —— AppHandle 这版没有 .pid()。
    let pid = std::process::id();
    let exe = std::env::current_exe().map_err(|e| format!("读本程序路径失败：{e}"))?;
    let exe_s = exe.to_string_lossy().to_string();
    // 单引号字面包裹；内嵌单引号双写逃逸（PowerShell 的 '' 约定）。
    let quote = |s: &str| format!("'{}'", s.replace('\'', "''"));
    let script = format!(
        "$p = {pid}; while (Get-Process -Id $p -ErrorAction SilentlyContinue) {{ Start-Sleep -Milliseconds 300 }}; Start-Process -FilePath {inst} -ArgumentList '/S' -Wait; if (Test-Path {exe}) {{ Start-Process {exe} }}",
        pid = pid,
        inst = quote(path),
        exe = quote(&exe_s),
    );
    let mut cmd = std::process::Command::new("powershell.exe");
    cmd.args(["-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", &script]);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW：不闪控制台黑窗
    }
    cmd.spawn().map_err(|e| format!("拉起安装壳失败：{e}"))?;
    Ok(path.to_string())
}

/// 打开目录：资源管理器打开数据目录 / 输入 / 输出 / 日志（目录不存在就先建）。
#[tauri::command]
fn open_dir(kind: String) -> Result<String, String> {
    let root = win_frameless::data_root();
    let dir = match kind.as_str() {
        "data" => root,
        "input" => root.join("input"),
        "output" => root.join("output"),
        "logs" => root.join("logs"),
        other => return Err(format!("未知目录类型：{other}")),
    };
    std::fs::create_dir_all(&dir).map_err(|e| format!("建目录失败：{e}"))?;
    // explorer.exe 退出码不讲究，spawn 成功就算成
    std::process::Command::new("explorer.exe")
        .arg(&dir)
        .spawn()
        .map_err(|e| format!("打开目录失败：{e}"))?;
    Ok(dir.to_string_lossy().to_string())
}

/// 桌面端独有：系统文件对话框挑一枚本地文件 —— 回绝对路径；关窗取消回 None（不当错误）。
/// 异步命令里跑 blocking 口是插件文档给的那条路（主线程不冻事件循环）。
#[tauri::command]
async fn pick_file(app: AppHandle) -> Option<String> {
    use tauri_plugin_dialog::DialogExt;
    match app.dialog().file().blocking_pick_file() {
        Some(file) => file.into_path().ok().map(|p| p.to_string_lossy().to_string()),
        None => None,
    }
}

/// scheme 门：只认 http / https（大小写不敏感，与前端 `safeUrl`、后端 `home_layout._url` 同一条门）。
/// `js:` / `data:` / `file:` 这类 scheme 不落进版式文件，也不能被交出去当系统打开器。
fn url_gate(text: &str) -> Result<(), String> {
    let lower = text.trim().to_ascii_lowercase();
    if lower.starts_with("http://") || lower.starts_with("https://") {
        Ok(())
    } else {
        Err("只允许 http:// 或 https:// 链接".to_string())
    }
}

/// 首页自建卡「外部链接」的落点：交系统默认浏览器。
///
/// 走 `explorer.exe` 而不是 `cmd /C start "" <url>` —— 后者要把地址拼进命令行，一条带 `&` 的 URL
/// 就能在 shell 里拆出新命令；explorer 只吃一个参数，没有解析面。
#[tauri::command]
fn open_url(url: String) -> Result<String, String> {
    let text = url.trim().to_string();
    url_gate(&text)?;
    // explorer.exe 退出码不讲究，spawn 成功就算成（与 open_dir 同一口径）
    std::process::Command::new("explorer.exe")
        .arg(&text)
        .spawn()
        .map_err(|e| format!("打开链接失败：{e}"))?;
    Ok(text)
}

#[tauri::command]
fn studio_status(app: AppHandle) -> serde_json::Value {
    let state = app.state::<AppState>();
    let pid = state
        .sidecar
        .lock()
        .map(|g| g.as_ref().map(|s| s.pid))
        .unwrap_or(None);
    let port = state.port.lock().map(|p| *p).unwrap_or(0);
    let root = win_frameless::data_root();
    json!({
        "backend_pid": pid,
        "port": port,
        "install_dir": win_frameless::install_dir().to_string_lossy(),
        "data_root": root.to_string_lossy(),
        "input_dir": root.join("input").to_string_lossy(),
        "output_dir": root.join("output").to_string_lossy(),
        "logs_dir": root.join("logs").to_string_lossy(),
        "data_root_note": win_frameless::data_root_note(),
    })
}

fn fixed_ready_path() -> PathBuf {
    win_frameless::data_root().join("run").join("desktop_handoff.json")
}

/// 服务侧 JSON 口（回环直连；本机这一发免 token）：启动页要读的就是 /studio/startup/status。
fn http_get_json(port: u16, path: &str, timeout: Duration) -> Option<Value> {
    use std::io::{Read, Write};
    use std::net::TcpStream;
    let mut stream = TcpStream::connect(("127.0.0.1", port)).ok()?;
    stream.set_read_timeout(Some(timeout)).ok()?;
    stream.set_write_timeout(Some(timeout)).ok()?;
    let request = format!(
        "GET {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\nAccept: application/json\r\n\r\n"
    );
    stream.write_all(request.as_bytes()).ok()?;
    let mut buf = Vec::new();
    stream.read_to_end(&mut buf).ok()?;
    let text = String::from_utf8_lossy(&buf).to_string();
    let body = text.rsplit("\r\n\r\n").next()?;
    serde_json::from_str::<Value>(body).ok()
}

/// 服务接上没：/studio/version 答得出「neo-studio」就算接上（这条口不等引擎）。
fn version_ready(port: u16) -> bool {
    http_get_json(port, "/studio/version", Duration::from_secs(2))
        .map(|v| {
            v.get("app")
                .and_then(|x| x.as_str())
                .unwrap_or("")
                .contains("neo-studio")
        })
        .unwrap_or(false)
}

/// 启动页进度：握手文件（端口 + generation）+ /version（服务接上没）
/// + /studio/startup/status（引擎装到哪一段）。
///
/// 关键口径：「就绪」只看端口 —— 握手文件里有 generation 且 /version 答得出来。引擎装配是
/// sidecar 里那条后台线程的事，把它算进就绪等于把窗口卡到装完为止（旧口径就是如此：引擎装得慢
/// 的时候窗口半小时不出现）。现在把阶段原样报出去，启动页摆「引擎启动中 · 装载引擎模块」，
/// 主界面接上后自己接着轮询到就绪。
fn startup_progress(ready_file: &Path, fallback_port: u16) -> Value {
    let handoff = std::fs::read_to_string(ready_file)
        .ok()
        .and_then(|t| serde_json::from_str::<Value>(&t).ok())
        .unwrap_or(Value::Null);
    let port = handoff
        .get("port")
        .and_then(|v| v.as_u64())
        .map(|v| v as u16)
        .filter(|p| *p > 0)
        .unwrap_or(fallback_port);
    // 一个都没有的极端情况（握手未落 + 配置端口 0）也要给个可探的端口：
    // 启动页拿着 0 只能永远显示「端口 —」，什么也接不上。
    let port = if port > 0 { port } else { DEFAULT_PORT };
    let generation = handoff
        .get("generation")
        .and_then(|v| v.as_u64())
        .unwrap_or(0);
    let handoff_ready = generation >= 1 && port > 0;
    let version_ok = handoff_ready && version_ready(port);
    let mut engine_ready = false;
    let mut engine_state = "unknown".to_string();
    let mut engine_stage = String::new();
    let mut engine_message = String::new();
    let mut stages: Value = Value::Array(Vec::new());
    if version_ok {
        if let Some(v) = http_get_json(port, "/studio/startup/status", Duration::from_secs(2)) {
            engine_ready = v.get("engine_ready").and_then(|x| x.as_bool()).unwrap_or(false);
            engine_state = v
                .get("state")
                .and_then(|x| x.as_str())
                .unwrap_or("unknown")
                .to_string();
            engine_stage = v
                .get("stage")
                .and_then(|x| x.as_str())
                .unwrap_or("")
                .to_string();
            engine_message = v
                .get("engine_unavailable")
                .and_then(|x| x.get("message"))
                .and_then(|x| x.as_str())
                .unwrap_or("")
                .to_string();
            // 逐段清单原样转给启动页：装配走到哪一段、各段花了多久，页面自己排
            stages = v
                .get("stages")
                .cloned()
                .unwrap_or(Value::Array(Vec::new()));
        }
    }
    json!({
        "port": port,
        "generation": generation,
        "handoff_ready": handoff_ready,
        "version_ok": version_ok,
        "engine_ready": engine_ready,
        "engine_state": engine_state,
        "engine_stage": engine_stage,
        "engine_message": engine_message,
        "engine_starting": engine_state == "starting",
        "engine_failed": engine_state == "failed",
        "stages": stages,
        // 就绪 = 端口接上（导航的落点由壳决定：dev 走 vite 的 5173，prod 直接打服务端口）。
        "ready": version_ok,
    })
}

/// 进度一句话：启动页与后台线程共用同一句口径，两处不各写一套「就绪 / 未就绪」。
fn startup_phrase(progress: &Value) -> String {
    let text = |key: &str| progress.get(key).and_then(|v| v.as_str()).unwrap_or("").to_string();
    let flag = |key: &str| progress.get(key).and_then(|v| v.as_bool()).unwrap_or(false);
    if flag("engine_ready") {
        return "引擎就绪，正在接上…".to_string();
    }
    if flag("engine_starting") {
        let stage = text("engine_stage");
        return if stage.is_empty() {
            "引擎启动中".to_string()
        } else {
            format!("引擎启动中 · {stage}")
        };
    }
    if flag("engine_failed") {
        let message = text("engine_message");
        return if message.is_empty() {
            "引擎装配失败".to_string()
        } else {
            format!("引擎装配失败：{message}")
        };
    }
    if flag("version_ok") {
        return "服务已接上，正在读引擎状态…".to_string();
    }
    if flag("handoff_ready") {
        let port = progress.get("port").and_then(|v| v.as_u64()).unwrap_or(0);
        return format!("正在连接服务（端口 {port}）…");
    }
    "正在拉起宿主服务…".to_string()
}

/// 启动页进度口：握手文件 + 服务接没接上 + 引擎装到哪一段（页面每 200ms 读一次）。
#[tauri::command]
fn startup_status(app: AppHandle) -> serde_json::Value {
    let port = app
        .state::<AppState>()
        .port
        .lock()
        .map(|p| *p)
        .unwrap_or(0);
    startup_progress(&fixed_ready_path(), if port > 0 { port } else { DEFAULT_PORT })
}

fn navigate(app: &AppHandle, url: &str) {
    if let Some(win) = app.get_webview_window("main") {
        if let Ok(parsed) = Url::parse(url) {
            let _ = win.navigate(parsed);
        }
    }
}

/// 后台拉起引擎：窗口先出，自检与拉起全在后台，就绪后原地导航接上。
fn start_engine(app: AppHandle) {
    std::thread::spawn(move || {
        let root = win_frameless::data_root();
        for sub in ["logs", "run", "input", "output"] {
            let _ = std::fs::create_dir_all(root.join(sub));
        }
        let status = |text: &str| {
            let _ = app.emit(STARTUP_EVENT, json!({ "text": text }));
        };

        let token = app.state::<AppState>().token.clone();
        let host_dir = resolve_host_dir();
        let install_dir = host_dir
            .parent()
            .unwrap_or(Path::new("."))
            .to_path_buf();
        // Node 运行时与两个根都从设置那一份读（顺序与宿主侧一致：环境变量 → 设置键 → 探测 → 缺省）。
        // 两个根的缺省都留空串：空 = 壳不钉，宿主侧派生缺省接住（模型根 = 安装目录同级 models，
        // 自动建；引擎根 = 探测链）。不再钉死盘符——新机器开箱即用，与全仓可移植口径一致。
        let cfg = studio_config();
        status("正在定位 Node 运行时…");
        let node = resolve_node(&install_dir, &cfg);
        let engine_lab = resolve_root(
            "NEO_ENGINE_LAB",
            &cfg,
            "engine_repo",
            &[
                install_dir.join("engine"),                                    // 随包形态
                install_dir.parent().unwrap_or(Path::new(".")).join("engine"), // 开发形态：monorepo 根同级（neolab/engine）
            ],
            "",
        );
        let model_root = resolve_root("NEO_MODEL_ROOT", &cfg, "model_root", &[], "");
        let spec = sidecar::LaunchSpec {
            node,
            host_dir,
            data_root: root.clone(),
            install_dir: install_dir.clone(),
            web_dist: install_dir.join("web").join("dist"),
            engine_lab,
            model_root,
            port: DEFAULT_PORT,
            token: token.clone(),
        };

        status("正在拉起宿主服务…");
        let sidecar = match sidecar::Sidecar::launch(&spec) {
            Ok(s) => s,
            Err(e) => {
                status(&format!(
                    "{e} · 日志：{}",
                    root.join("logs").join("service.log").display()
                ));
                return;
            }
        };
        let pid = sidecar.pid;
        let assigned = app
            .state::<AppState>()
            .job
            .lock()
            .map(|j| j.as_ref().map(|job| job.assign(pid)).unwrap_or(false))
            .unwrap_or(false);
        if let Ok(mut g) = app.state::<AppState>().sidecar.lock() {
            *g = Some(sidecar);
        }
        status(&format!(
            "宿主服务已拉起（pid {pid}）{}",
            if assigned { " · 已挂进 Job Object" } else { "" }
        ));

        let handoff_path = root.join("run").join("desktop_handoff.json");
        match handoff::wait_for(&handoff_path, 1, &token, Duration::from_secs(120)) {
            Some(h) => {
                if let Ok(mut p) = app.state::<AppState>().port.lock() {
                    *p = h.port;
                }
                // 握手文件出现 = 端口已 bind、服务能答话（服务侧把握手挪到 bind 之后写，
                // 窗口不会抢在端口之前出现）。引擎此刻多半还在 sidecar 里那条后台线程上装配 ——
                // 不等它：主界面自己会摆「引擎启动中 · 装载引擎模块」，把窗口卡在这里只会让人觉得软件起不来。
                let progress = startup_progress(&handoff_path, h.port);
                let _ = app.emit(
                    STARTUP_EVENT,
                    json!({ "text": startup_phrase(&progress), "progress": progress }),
                );
                // dev 走 vite devUrl（/engine 由 vite 代理到引擎端口）；prod 直接打服务端口。
                let url = if cfg!(debug_assertions) {
                    "http://127.0.0.1:5173/".to_string()
                } else {
                    format!("http://127.0.0.1:{}/", h.port)
                };
                status("正在接上…");
                navigate(&app, &url);
            }
            None => status("宿主服务未就绪：握手文件超时（120s）。查看数据根 logs/service.log"),
        }
    });
}

pub fn run() {
    // 安装目录先定下来：数据目录 = <安装目录>/data，Node 宿主与桌面壳必须同一个口径。
    // dev 形态 host_dir 落在仓库 studio/host/ → 安装目录 = studio/；打包形态 = exe 所在目录。
    let host_dir = resolve_host_dir();
    let install_dir = host_dir.parent().unwrap_or(Path::new(".")).to_path_buf();
    std::env::set_var("NEO_STUDIO_INSTALL_DIR", &install_dir);

    let guard = match single_instance::acquire() {
        Some(g) => g,
        None => {
            eprintln!("Neo Studio 已在运行");
            std::process::exit(0);
        }
    };
    let token = gen_token();

    let app = tauri::Builder::default()
        .manage(AppState {
            sidecar: Mutex::new(None),
            job: Mutex::new(job_object::Job::create()),
            port: Mutex::new(0),
            token: token.clone(),
            _single: Mutex::new(Some(guard)),
            chrome: Mutex::new(win_chrome::Chrome::default()),
        })
        .plugin(tauri_plugin_dialog::init())
        .plugin(tauri_plugin_notification::init())
        .setup(move |app| {
            let root = win_frameless::data_root();
            for sub in ["logs", "run", "input", "output"] {
                let _ = std::fs::create_dir_all(root.join(sub));
            }
            let geo = win_frameless::load_geometry(&root);
            // 无边框与底色从启动配置读：浅色开机第一帧不闪白，标题栏/边框色与页面同一套。
            let frameless = win_chrome::load_frameless(&root);
            let theme = win_chrome::load_theme(&root);
            // 建窗显式喂图标：不给就落 Tauri 默认图标，运行时一句 "The window icon is not set" ——
            // 打包出去的 exe 图标对、窗口标题栏却是默认的。图标从 exe 资源里取：tauri-build 把
            // bundle.icon（icons/icon.ico）嵌进 id=32512 的 RT_GROUP_ICON，dev 与 release 都嵌；
            // 取不到就不喂，不影响建窗。嵌进去的条目必须是 32bpp BI_RGB —— 条目头 biBitCount=0
            // （BI_BITFIELDS 那派）文件合法，`CreateIconFromResourceEx` 不认，这边连 Tauri 默认图标
            // 一起丢（那句 "failed to load the default window icon…" 就是它）。见 scripts/gen_icon.py。
            let icon = tauri::image::Image::from_app_icon_resource(32).ok();
            let mut builder = WebviewWindowBuilder::new(app, "main", WebviewUrl::App("/startup.html".into()))
                .title("Neo Studio")
                .decorations(!frameless)
                .resizable(true)
                // 文件拖放交回 HTML5：Tauri 默认开着它自己那套 drag-drop 处理，Windows 上它换掉了 WebView2
                // 的拖放回调 —— 原生文件拖放只发 tauri://drag-drop（带的是路径，前端读不到字节），
                // 画布与编辑页的 dragover / drop 收不到 dataTransfer.files，从资源管理器拖一张图进画布就没反应。
                // 关掉之后 WebView2 自己发 HTML5 那三发，dataTransfer.files 就是真文件（源端浏览器里也是这一套）。
                // Tauri 自己的话：「Disabling it is required to use HTML5 drag and drop on the frontend on Windows」
                // （tauri-utils WindowConfig.drag_drop_enabled 那一段注释）。
                .disable_drag_drop_handler()
                .background_color(win_chrome::theme_color(&theme));
            if let Some(icon) = icon {
                builder = builder.icon(icon)?;
            }
            builder = builder
                .inner_size(geo.w, geo.h)

                .min_inner_size(900.0, 620.0)
                // token 在建窗时注入：WebView2 的 init script 跨导航留存。
                // 深浅一起注入：启动页与主页面第一帧就吃窗口那一套，不闪白。
                .initialization_script(&format!(
                    "window.__NEO_TOKEN__ = \"{token}\"; window.__NEO_THEME__ = \"{theme}\";"
                ));
            if geo.x >= 0.0 && geo.y >= 0.0 {
                builder = builder.position(geo.x, geo.y);
            }
            let win = builder.build().map_err(|e| format!("建窗失败：{e}"))?;
            win_chrome::apply_theme(&win, &theme);
            {
                let state = app.state::<AppState>();
                let mut chrome = state.chrome.lock().map_err(|e| format!("建窗状态锁失败：{e}"))?;
                chrome.frameless = frameless;
                chrome.theme = theme.clone();
            }
            win_chrome::log_line(&format!(
                "window built · frameless {frameless} · theme {theme} · geo {}x{}@{},{} maximized {}",
                geo.w, geo.h, geo.x, geo.y, geo.maximized
            ));
            if geo.maximized {
                // 开机恢复也走工作区那套：无边框下系统 maximize 是整屏矩形，任务栏会被盖住。
                let _ = win_chrome::maximize(app.handle(), &win);
            }
            start_engine(app.handle().clone());
            Ok(())
        })
        .on_window_event(|window, event| {
            if let tauri::WindowEvent::CloseRequested { .. } = event {
                // 全屏时不存几何（capture 自己拒）；最大化存的是还原矩形，不是那块工作区矩形。
                // 关窗只存几何，收引擎交给 RunEvent::Exit。
                let app = window.app_handle();
                if let Some(geo) = win_chrome::restore_geometry(app, window).or_else(|| win_frameless::capture(window)) {
                    win_frameless::save_geometry(&win_frameless::data_root(), &geo);
                }
            }
        })
        // tauri 2.12：handler 走 invoke_handler，run/build 收的是 generate_context!()。
        .invoke_handler(tauri::generate_handler![
            quit,
            studio_status,
            startup_status,
            open_dir,
            open_url,
            pick_file,
            spawn_update_wrapper,
            ping,
            win_chrome::win_state,
            win_chrome::win_minimize,
            win_chrome::win_maximize,
            win_chrome::win_fullscreen,
            win_chrome::win_start_drag,
            win_chrome::set_frameless,
            win_chrome::set_theme
        ])
        .build(tauri::generate_context!())
        .expect("Neo Studio 启动失败");

    app.run(|app_handle, event| {
        if let tauri::RunEvent::Exit = event {
            // 只带走自己拉起的那一路；Job Object 句柄随进程关闭兜底。
            // 先把 Sidecar 取成owned 值再 stop：State 借用与 MutexGuard 的寿命不能跨出这段。
            let owned = {
                let state = app_handle.state::<AppState>();
                let mut guard = match state.sidecar.lock() {
                    Ok(g) => g,
                    Err(_) => return,
                };
                guard.take()
            };
            if let Some(mut sidecar) = owned {
                sidecar.stop();
            }
        }
    });

}



#[cfg(test)]
mod startup_progress_tests {
    use super::{startup_progress, DEFAULT_PORT};
    use std::path::PathBuf;

    fn tmp_handoff(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("neo-startup-{name}"));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir.join("desktop_handoff.json")
    }

    #[test]
    fn handoff_gates_the_window_on_service_not_engine() {
        // 握手落了（端口 + 代际）：启动页要立刻拿到端口与「引擎装配中」，
        // 就绪只能由 /version 决定 —— 这端口上没人听，就绪必须为假。
        let file = tmp_handoff("gated");
        std::fs::write(&file, "{\"port\": 43567, \"generation\": 3, \"token\": \"t\"}").unwrap();
        let progress = startup_progress(&file, 8765);
        assert_eq!(progress["port"].as_u64(), Some(43567));
        assert_eq!(progress["generation"].as_u64(), Some(3));
        assert_eq!(progress["handoff_ready"].as_bool(), Some(true));
        // 服务还没答 /version：引擎这一段读不到真值，只能报「不知道」—— 绝不假报装配中/失败
        assert_eq!(progress["engine_state"].as_str(), Some("unknown"));
        assert_eq!(progress["engine_starting"].as_bool(), Some(false));
        assert_eq!(progress["engine_failed"].as_bool(), Some(false));
        assert_eq!(progress["version_ok"].as_bool(), Some(false));
        assert_eq!(progress["ready"].as_bool(), Some(false));
        let _ = std::fs::remove_dir_all(file.parent().unwrap());
    }

    /// 假服务：按顺序对每个请求回一条 JSON（壳的探测每发一条新连接，读完即断）。
    fn spawn_fake_service(bodies: Vec<String>) -> u16 {
        use std::io::{Read, Write};
        let listener = std::net::TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let port = listener.local_addr().unwrap().port();
        std::thread::spawn(move || {
            for body in bodies {
                let Ok((mut stream, _)) = listener.accept() else {
                    return;
                };
                let mut buf = [0u8; 1024];
                let _ = stream.read(&mut buf);
                let _ = stream.write_all(
                    format!("HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nConnection: close\r\n\r\n{body}")
                        .as_bytes(),
                );
                let _ = stream.flush();
                let _ = stream.shutdown(std::net::Shutdown::Write);
            }
        });
        port
    }

    #[test]
    fn window_navigates_on_service_readiness_while_engine_is_building() {
        // 这一发是这个特性的全部口径：服务答得出 /version、引擎还在后台装 —— 窗口就该导航，
        // 同时把「装到哪一段」原样端给启动页。
        let dir = std::env::temp_dir().join("neo-startup-live");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("desktop_handoff.json");
        let port = spawn_fake_service(vec![
            "{\"app\":\"neo-studio\",\"version\":\"0.1.0\"}".to_string(),
            "{\"state\":\"starting\",\"engine_ready\":false,\"elapsed_ms\":120,\"stage\":\"装载引擎依赖（torch）\",\"stages\":[{\"phase\":\"deps\",\"text\":\"装载引擎依赖（torch）\",\"ms\":120}],\"engine_unavailable\":null}"
                .to_string(),
        ]);
        std::fs::write(
            &file,
            format!("{{\"port\": {port}, \"generation\": 2, \"token\": \"t\"}}"),
        )
        .unwrap();

        let progress = startup_progress(&file, 8765);
        assert_eq!(progress["port"].as_u64(), Some(port as u64));
        assert_eq!(progress["version_ok"].as_bool(), Some(true));
        assert_eq!(
            progress["ready"].as_bool(),
            Some(true),
            "服务接上就该导航，不等引擎装完"
        );
        assert_eq!(progress["engine_ready"].as_bool(), Some(false));
        assert_eq!(progress["engine_starting"].as_bool(), Some(true));
        assert_eq!(progress["engine_stage"].as_str(), Some("装载引擎依赖（torch）"));
        assert_eq!(progress["stages"].as_array().map(|v| v.len()), Some(1));
        assert_eq!(
            super::startup_phrase(&progress),
            "引擎启动中 · 装载引擎依赖（torch）"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn missing_handoff_falls_back_to_the_configured_port() {
        // 服务还没写握手：窗口得有个可探的端口可读，且绝不报「已就绪」。
        let file = tmp_handoff("absent");
        let progress = startup_progress(&file, 0);
        assert_eq!(progress["port"].as_u64(), Some(DEFAULT_PORT as u64));
        assert_eq!(progress["handoff_ready"].as_bool(), Some(false));
        assert_eq!(progress["ready"].as_bool(), Some(false));
        let _ = std::fs::remove_dir_all(file.parent().unwrap());
    }
}

/// 根设置生效链（与 Node 宿主侧 `paths.resolveRoot` 同一条链）离线单测：
/// Node 运行时与两个根的优先级必须是 环境变量 > 设置键 > 探测 > 默认，且默认那一条不许写死本机路径。
#[cfg(test)]
mod root_resolution_tests {
    use super::{config_str, parse_config_text, resolve_node, resolve_root};
    use serde_json::json;
    use std::path::PathBuf;

    fn tmp(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("neo-root-{tag}"));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn config_text_bom_is_stripped() {
        // 外部工具（PowerShell 5.1 Set-Content -Encoding UTF8 一类）写的配置带 BOM：
        // 与宿主侧 paths.readJson 同口径剥掉，不静默丢整份配置。
        let v = parse_config_text("\u{FEFF}{\"model_root\": \"D:\\\\models\", \"python\": \"\"}");
        assert_eq!(config_str(&v, "model_root").as_deref(), Some("D:\\models"),
                   "BOM 应被剥掉，配置不静默丢");
        assert!(config_str(&v, "python").is_none());
        // 坏 JSON 照旧回落空对象（不炸）。
        let bad = parse_config_text("{not json");
        assert!(bad.is_object());
        assert!(bad.as_object().unwrap().is_empty());
    }

    #[test]
    fn config_str_treats_blank_as_unset() {
        let cfg = json!({ "engine_repo": "   ", "model_root": "D:\\models", "python": "" });
        assert!(config_str(&cfg, "engine_repo").is_none(), "全空白 = 没填");
        assert!(config_str(&cfg, "python").is_none(), "空串 = 没填");
        assert_eq!(config_str(&cfg, "model_root").as_deref(), Some("D:\\models"));
        assert!(config_str(&cfg, "absent").is_none());
    }

    #[test]
    fn root_order_is_env_then_config_then_probe_then_default() {
        let dir = tmp("order");
        let probe = dir.join("engine");
        let pinned = dir.join("pinned-lab");
        std::fs::create_dir_all(&probe).unwrap();
        // 这一发只用自己的环境变量名，测试线程并行也不会互相踩
        let key = "NEO_TEST_ROOT_ORDER";
        std::env::remove_var(key);
        let cfg = json!({ "engine_repo": pinned.to_string_lossy() });
        let cands = [probe.clone()];
        assert_eq!(resolve_root(key, &cfg, "engine_repo", &cands, "DEFAULT"), pinned,
                   "设置键压过探测");
        std::env::set_var(key, dir.join("env-lab").to_string_lossy().as_ref());
        assert_eq!(resolve_root(key, &cfg, "engine_repo", &cands, "DEFAULT"), dir.join("env-lab"),
                   "环境变量压过设置键");
        std::env::remove_var(key);
        let empty = json!({});
        assert_eq!(resolve_root(key, &empty, "engine_repo", &cands, "DEFAULT"), probe,
                   "没填才吃探测（随包 engine/ 就在这一步）");
        assert_eq!(resolve_root(key, &empty, "engine_repo", &[], "DEFAULT"), PathBuf::from("DEFAULT"),
                   "探测不到才吃默认");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn node_follows_env_then_config_then_runtime() {
        let dir = tmp("node");
        let runtime_node = dir.join("runtime").join("node.exe");
        std::fs::create_dir_all(runtime_node.parent().unwrap()).unwrap();
        std::fs::write(&runtime_node, b"fake").unwrap();
        std::env::remove_var("NEO_STUDIO_NODE");
        let cfg = json!({ "node": "C:\\other\\node.exe" });
        assert_eq!(resolve_node(&dir, &cfg), PathBuf::from("C:\\other\\node.exe"),
                   "设置里填的运行时要生效");
        assert_eq!(resolve_node(&dir, &json!({})), runtime_node,
                   "没填就落随包 runtime/node.exe，不再写死任何机器上的绝对路径");
        std::env::set_var("NEO_STUDIO_NODE", "C:\\env\\node.exe");
        assert_eq!(resolve_node(&dir, &cfg), PathBuf::from("C:\\env\\node.exe"));
        std::env::remove_var("NEO_STUDIO_NODE");
        let _ = std::fs::remove_dir_all(&dir);
    }
}


