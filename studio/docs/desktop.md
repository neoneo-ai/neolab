> **中文**（本文，主档）· **English**: [desktop.en.md](desktop.en.md)

# 桌面壳（Tauri 2）

范本是本机已装的 Unsloth Studio：`%USERPROFILE%\.unsloth\studio\`。逐条对照取证：

| 范本证据 | 本项目采纳 |
| --- | --- |
| `site-packages/studio/src-tauri/`（`icons/icon.ico`、`tray-icon-*.png`） | Tauri 2 工程，钉 2.x 稳定线（crates.io latest 是 3.0.0-alpha.6，不用） |
| `tauri.log`：`Unsloth desktop app starting` | 壳自己落 `<数据根>/logs/tauri.log` |
| `tauri.log`：`Windows app job object initialized for crash-safe child cleanup` | `job_object.rs`：sidecar 一出生挂进 Job Object（`KILL_ON_JOB_CLOSE`），壳崩了引擎不留孤儿 |
| `run/desktop_backend.json`（`kind:"tauri"` + `token` + `port` + `generation`） | `run/desktop_handoff.json`，schema 见 [architecture.md](architecture.md) |
| `desktop_capability_cache.json` | 前端读 `/engine/manifest` 当唯一真值，壳不缓存能力 |
| `bin/unsloth.cmd` + 46KB `unsloth.exe` + 托管 venv | 便携版：exe 旁 `python/` 或读「设置」里指定的解释器 |

## 启动序列

1. 单实例锁：命名互斥体 `Local\Neo.Studio.Desktop.SingleInstance`（**不占端口** —— 占端口在 netstat 里像第二路服务）。
2. 建窗 + 启动页（窗口先出，自检与拉起全在后台）。
3. 读设置那一份（`<数据根>/configs/studio_config.json`，数据根解析与 Node 宿主侧 `paths.ts` 同源）
   定 Node 运行时与两个根 → 拉起 `node host/dist/host.js`，挂进 Job Object。
   运行时链 = 环境变量 `NEO_STUDIO_NODE` → 设置 `node` → `<安装目录>/runtime/node.exe` → PATH 的 `node`
   （代码里不写死任何机器上的绝对路径）；引擎的 Python 解释器由宿主自己解析（设置 `python` → 仓库 `.venv` → PATH）。
   根链 = 环境变量 → 设置键 → 探测 → 默认，
   逐条口径见 [engine_gaps.md](engine_gaps.md) 第 4b 项。
4. 轮询 `run/desktop_handoff.json`：认 `generation` 递增 + `port` 就绪（超时进引导页，不白屏）。
5. 导航到 `http://127.0.0.1:<port>/`，注入 token 给前端。
6. 关窗：只收**自己拉起的**那一路（按 `backend_pid` + 端口复验），用户自己起的引擎不碰。

## 无边框窗口（`win_chrome.rs`，口径逐条照源桌面端 `app/studio_app.py` 的 `win_*`）

源桌面端是 pywebview 版，这一层是它的 Tauri 移植；踩过的坑原样继承，Win32 调用换成 `windows-sys`。

| 项 | 口径 | 落点 |
| --- | --- | --- |
| 拖动 | 顶栏空白处按下 → 交回壳里的自循环：`SetCapture` + `GetCursorPos` + `SetWindowPos`，按「光标 − 抓取偏移」搬窗口，`GetAsyncKeyState(VK_LBUTTON)` 收尾 | `win_chrome::drag_loop`；同步命令跑在窗口线程上，松手才返回，前端的 promise 在松手时落地 |
| 拖动阈值 | 按下没走出 `SM_CXDRAG` 不算拖动：窗口一动不动，最大化 / 全屏留到走出阈值那一刻才退，退完按新矩形重算抓取偏移 | 同上（`steps == 0` 分支） |
| 最大化 | 无边框下系统 maximize 给的是**整屏**矩形，任务栏会被盖住 → 自己铺 `Monitor::work_area()` 那块矩形（`SetWindowPos` 摆窗口矩形，不是客户区） | `win_chrome::maximize` + `work_area` |
| 状态 | 这块矩形系统不认（`is_maximized` 恒 false）：`frameless` / `maximized` / `fullscreen` / 还原矩形由壳记，前端 `win_state` 读同一份 | `AppState::chrome` |
| 还原 | 还原矩形按**外位置 + 内尺寸**存（与 `win_frameless::capture` 同一套口径），关窗存的是还原矩形而不是那块工作区矩形 | `current_restore` / `set_restore` / `restore_geometry` |
| 最小化 | `window.minimize()`（原来这颗是空转的） | `win_minimize` |
| 全屏 | `set_fullscreen` 切换；退出全屏系统会把窗口样式写回建窗时的值 → 无边框与底色重贴一遍 | `win_fullscreen` |
| 无边框开关 | 设置页 `frameless`（布尔）→ 壳 `set_decorations(!on)` + 写 `configs/studio_config.json`；装回系统标题栏时自绘控件整条收起 | `set_frameless` / 宿主 `settings.ts` / 设置页「窗口边框」 |
| 底色与主题 | 建窗时 `background_color` = 页面 `--ns-bg`（浅色开机第一帧不闪白）；DWM 把标题栏与那圈缩放边框钉成同一枚底色；深浅写回配置并注入 `window.__NEO_THEME__` | `apply_theme` / `theme_color` / `set_theme` |
| 启动页 | 启动页同样有四个钮 + 整页拖动手势（无边框窗口没有别的出口） | `web/public/startup.html` |
| 失败可见 | 前端每一次 `invoke` 的失败都上 toast —— 静默失败就是「点了没反应」，最难查 | `web/src/main.ts` `shellInvoke` |
| 几何 | 存 `<数据根>/window.json`（逻辑像素，跨 DPI 稳定）；全屏不存几何 | `win_frameless.rs` |

`easy_drag` 类全局 mousedown 拖动**必须关** —— 无边框时点任何卡片都会拖着窗口跑：拖动只由顶栏空白处发起，
控件、输入框、链接一律排除（`closest("button, input, select, textarea, a, .nav-btn")`）。

壳命令一览（`capabilities/default.json` 给齐窗口权限，`allow-shell` 授予应用自身命令）：
`win_state` · `win_minimize` · `win_maximize` · `win_fullscreen` · `win_start_drag` · `set_frameless` · `set_theme` · `quit` · `studio_status` · `open_dir` · `ping`。

浏览器直连（没有壳）：自绘控件没有落点，`body.shell-none` 整条收起；`set_frameless` 在那边明说「只在桌面壳里生效」。

## 壳命令的 ACL（`Command quit not allowed by ACL` 的根因）

不是「忘了给权限」，是**页面来源被判成 remote**，而 remote 来源对**所有**命令强制走 ACL：

| 环节 | 事实 |
| --- | --- |
| `tauri-2.12.7/src/webview/mod.rs::is_local_url` | local 只认 `tauri://localhost`、`devUrl`/`frontendDist`、自注册协议 |
| 生产形态 | 页面由引擎 sidecar 从 `http://127.0.0.1:<port>/` 提供 → **remote** |
| ACL 强制条件 | `plugin_command.is_some() \|\| has_app_acl_manifest \|\| !is_local` |
| 出问题时 | 应用命令没有任何 app 层 manifest（`gen/schemas/acl-manifests.json` 里只有 `core*` 九枚）→ `resolve_access("quit", …)` 恒 `None` → 前端收到「Command quit not allowed by ACL」 |
| dev 形态 | `devUrl = http://127.0.0.1:5173` 属 local，整条检查跳过 → 所以只有便携版/安装包上炸，dev 永远看不到 |

正解：`desktop/src-tauri/permissions/shell.toml` 声明 app 层权限 `allow-shell`（11 条应用命令全列），
`capabilities/default.json` 里授予它。capability 本来就带 `remote.urls = ["http://127.0.0.1:*", "http://localhost:*"]`
与 `local: true`，解析后每条命令拿到 Local + 两枚 Remote context，dev 与打包形态同时通。

- ⚠ **新增 `#[tauri::command]` 必须同步进 `permissions/shell.toml`**：一旦存在 app manifest，
  `tauri build/dev` 会把 capability 没授予的应用命令**在编译期直接摘掉**
  （`tauri-macros` 按 gen 的 `allowed_commands` 过滤 `generate_handler!`），表现为「命令凭空消失」，比运行期拒绝更难查。
- `build.rs` 补了 `cargo:rerun-if-changed=permissions`：`tauri-build` 只在 `permissions/` 已存在时才自己报这条，
  首次创建时 cargo 看不见它，ACL 不会重算。
- 判据（2026-11-25）：`cargo test` 里 `src/shell_acl_tests.rs` 直接读 `gen/schemas/`（build.rs 产物）离线复算 ACL，
  不依赖窗口与 WebView2 —— `__app-acl__` 存在；11 条应用命令在 local / `http://127.0.0.1:8765/` / `http://localhost:8765/`
  三种来源下全放行；`plugin:window|minimize` 等 core 命令在 sidecar 直连来源下仍放行；未授予命令仍被拒。**4 passed**。
- 真机判据（`scripts\smoke_desktop_quit.ps1`，便携 exe + sidecar 直连页面 = remote 来源）：
  修前点 × 进程不退出（前端 toast「Command quit not allowed by ACL」）；修后 `PASS` ——
  `□` → `rect 0,0,3840,2088`（工作区，任务栏那 72px 空着）、`⛶` → `0,0,3840,2160` 再 `⛶` 退回工作区、
   `—` → `-32000,-32000 offscreen=True`、`×` → 进程退出且残留 0（判据进程：当时是 Python launcher，
   阶段 2 起是 Node 宿主 `host.js`）。

真机判据（2026-11-25，`target/debug/neo-studio-desktop.exe` + vite dev）：
`data/logs/tauri.log` 落 `window built · frameless true · theme dark …` / `drag 59 steps` / `maximize → maximized true`；
最大化后窗口矩形 `(0,0,3840,2088)` = 工作区矩形（屏幕 3840×2160，任务栏那 72px 空着）；
关窗后 `window.json` 原样存回还原矩形 `(300,200,1100,700, maximized=true)`。


## 窗口图标（那条警告的根因，别再踩）

启动那句 `failed to load the default window icon from the application icon resource: … (0x00000000)`
不是「没图标」，是**图标资源读不出来**：

- `tauri-build` 把 `bundle.icon`（`icons/icon.ico`）嵌进 exe 的 `RT_GROUP_ICON`，id = **32512**
  （`WINDOWS_APP_ICON_RESOURCE_ID`，Tauri 自己注释里都承认这个 id 是当年理解错了 `IDI_APPLICATION`）；dev 与 release 都嵌。
- Tauri 建窗时 `Image::from_app_icon_resource(SM_CXICON)` 走 `LoadImageW(32512, IMAGE_ICON, 32, 32)`
  → 内部 `CreateIconFromResourceEx`。
- `CreateIconFromResourceEx` 只认 `biBitCount ∈ {1,4,8,24,32}`。自产 `icon.ico` 的条目头是
  **`biBitCount = 0` + `biCompression = 32`（BI_BITFIELDS）** —— `.ico` 文件本身合法（Explorer 取图标正常、
  `ExtractAssociatedIcon` 也正常），这条路径直接返回 NULL 且**不带错误码**，于是日志里是「操作成功完成 (0x00000000)」。
  源头是 `scripts/gen_icon.py` 里 `struct.pack` 把 `biPlanes` 按 `I` 打包，把 `biBitCount` 挤进高 2 字节成了 0。
- 正解：条目头 `<IIIHHIIIIII`（`biPlanes`/`biBitCount` 是 WORD，其余 LONG）+ `BI_RGB` + 全 0 的 AND 掩码（吃 BGRA 的 alpha）。

重生成与判据：

```
python scripts\gen_icon.py            # 产出 icon.ico（16/24/32/48/64/128/256，32bpp BI_RGB）+ icon.png + 32x32.png
npx tauri icon desktop/src-tauri/icons/icon.png -o desktop/src-tauri/icons   # 官方生成器（PNG 条目），二选一
```

- **换图标要强制重编资源**：`tauri-build` 只把 `tauri.conf.json` 与 `capabilities` 报进 `cargo:rerun-if-changed`，
  `icons/icon.ico` 变了 build.rs 不重跑 —— 新图标静默不进 exe，警告原样留着。已在 `build.rs` 里补
  `cargo:rerun-if-changed=icons/icon.ico`。
- 判据（2026-11-25，debug 与便携产物各一遍）：exe 里 `RT_GROUP_ICON` id=32512，7 条条目 `bits=32`、
  `RT_ICON` 条目头 `biSize=40 bpp=32 comp=0`；`LoadImageW(32512, 16/24/32/48/64/256/0)` 与 `LoadIconW` 全 OK；
  起 `neo-studio-desktop.exe` 与 `dist/portable/NeoStudio.exe`，stdout/stderr 零输出、`default window icon` 命中 0 次。



冷启动窗口停在启动页，服务就绪后**原地导航**：不换地址、不刷新、不整页跳转
（整页跳转会把设置页里没保存的表单清掉 —— 原版同一条经验）。

## 关窗与进程回收

- 只带走桌面端自己拉起的那一路；`backend_pid` 复验端口监听者仍是它才杀。
- `terminate` 之后必须 `reap`（等子进程真正退出）—— 不回收的话按 PID 判活永远报「还活着」，
  关窗固定睡满等待上限。
- 判活按 PID 问 `OpenProcess`，不用「子进程句柄还在不在」这类会谎报的判据。

## 数据目录（一个目录装下一切）

**默认 = `<安装目录>/data`**：dev 形态安装目录 = `studio/`（宿主包 `host/` 的上一级），打包形态 = exe 所在目录
（便携 exe 放哪个盘，数据就跟哪个盘）。解析顺序 **环境变量 `NEO_STUDIO_DATA` > 锚点指针 >
安装目录默认 > 回落**；安装目录不可写（Program Files 这类只读位置）才回落
`%APPDATA%\Neo-Studio-Desktop\data`，回落原因由桌面壳 `studio_status` 与 `/studio/info` 原样上屏。

```
<安装目录>/
  NeoStudio.exe
  host/                    Node 宿主（dist/host.js + 生产 node_modules + package.json；
                           桌面壳按 exe 旁 host/dist/host.js 找服务）
  runtime/node.exe         Node 运行时（壳的 resolve_node 探测链认这一份）
  web/dist/…               前端产物（宿主按 <安装目录>/web/dist 提供页面）
  data/                    ← 数据目录，迁移就是挪这一个目录
    input/                 输入素材：上传落点 + 素材方块「目录」入口
    output/                生成产物：产物文件服务只允许这一根内
    logs/                  service.log / tauri.log
    configs/               studio_config.json
    run/                   desktop_handoff.json
    window.json            窗口几何
```

- 锚点 = `%APPDATA%\Neo-Studio-Desktop\configs\studio_config.json`：只存 `data_dir` 指针与旧版遗留数据，
  永不迁。设置页改数据目录 = 先落指针再写配置，重启后认新目录；留空 = 回到安装目录默认。
- 旧版遗留：`%APPDATA%\Neo-Studio-Desktop\outputs` / `uploads` 只在设置页告知（含条目数），
  **不自动搬** —— 不替用户挪文件。窗口几何先读数据目录、读不到再读旧位置，迁移后窗口位置不丢。
- 打开目录：桌面壳命令 `open_dir(kind)`（`data` / `input` / `output` / `logs`）用 `explorer.exe`
  打开并先建目录；浏览器直连没有这个能力，前端明说 `shell_only`。
- 与原版 `%APPDATA%\Neo Studio` 完全分开。
