# Desktop shell (Tauri 2)

> **English** (this document) · **中文**: [desktop.md](desktop.md)

> **Mirror convention**: this file is the English mirror of [`desktop.md`](desktop.md) (Chinese, the
> source of truth). When the Chinese document changes, update this mirror in the same commit.

The reference is the Unsloth Studio installed locally: `%USERPROFILE%\.unsloth\studio\`. Evidence compared item by item:

| Reference evidence | Adopted by this project |
| --- | --- |
| `site-packages/studio/src-tauri/` (`icons/icon.ico`, `tray-icon-*.png`) | Tauri 2 project, pinned to the 2.x stable line (crates.io latest is 3.0.0-alpha.6, not used) |
| `tauri.log`: `Unsloth desktop app starting` | The shell writes its own `<data root>/logs/tauri.log` |
| `tauri.log`: `Windows app job object initialized for crash-safe child cleanup` | `job_object.rs`: sidecar is attached to a Job Object at birth (`KILL_ON_JOB_CLOSE`); if the shell crashes, the engine leaves no orphans |
| `run/desktop_backend.json` (`kind:"tauri"` + `token` + `port` + `generation`) | `run/desktop_handoff.json`, schema in [architecture.md](architecture.md) |
| `desktop_capability_cache.json` | The frontend reads `/engine/manifest` as the single source of truth; the shell does not cache capabilities |
| `bin/unsloth.cmd` + 46KB `unsloth.exe` + managed venv | Portable build: `python/` next to the exe, or read the interpreter specified in "Settings" |

## Startup sequence

1. Single-instance lock: named mutex `Local\Neo.Studio.Desktop.SingleInstance` (**no port is taken** — taking a port looks like a second service in netstat).
2. Create window + startup page (the window appears first; self-check and spawn all happen in the background).
3. Read the config (`<data root>/configs/studio_config.json`, data-root resolution shares a source with the Node host side `paths.ts`)
   to settle the Node runtime and the two roots → spawn `node host/dist/host.js`, attach it to the Job Object.
   Runtime chain = env var `NEO_STUDIO_NODE` → settings `node` → `<install dir>/runtime/node.exe` → PATH `node`
   (no absolute machine path is hardcoded in the code); the engine's Python interpreter is resolved by the host itself (settings `python` → repo `.venv` → PATH).
   Root chain = env var → settings key → probe → default;
   item-by-item rules in [engine_gaps.md](engine_gaps.md) item 4b.
4. Poll `run/desktop_handoff.json`: accept `generation` increment + `port` ready (on timeout, go to the onboarding page, not a white screen).
5. Navigate to `http://127.0.0.1:<port>/`, inject the token into the frontend.
6. Close window: only collect the one path **that the shell itself spawned** (re-verified by `backend_pid` + port); the engine started by the user is not touched.

## Frameless window (`win_chrome.rs`, rules copied item by item from the source desktop `app/studio_app.py` `win_*`)

The source desktop is the pywebview version; this layer is its Tauri port; the pitfalls stepped on are inherited as-is, Win32 calls replaced with `windows-sys`.

| Item | Rule | Location |
| --- | --- | --- |
| Drag | Press on blank top-bar area → hand back to the shell's own loop: `SetCapture` + `GetCursorPos` + `SetWindowPos`, move the window by "cursor − grab offset", `GetAsyncKeyState(VK_LBUTTON)` to finish | `win_chrome::drag_loop`; the sync command runs on the window thread and only returns on release; the frontend promise settles at release |
| Drag threshold | A press that does not travel past `SM_CXDRAG` does not count as a drag: the window stays put, maximize / fullscreen are only exited once the threshold is passed, and after exiting the grab offset is recomputed with the new rectangle | Same as above (`steps == 0` branch) |
| Maximize | Under frameless, the system maximize gives a **whole-screen** rectangle and the taskbar gets covered → lay it out with the `Monitor::work_area()` rectangle yourself (`SetWindowPos` sets the window rect, not the client rect) | `win_chrome::maximize` + `work_area` |
| State | The system does not know this rectangle (`is_maximized` is always false): `frameless` / `maximized` / `fullscreen` / restore rect are recorded by the shell; the frontend `win_state` reads the same record | `AppState::chrome` |
| Restore | The restore rect is stored by **outer position + inner size** (same rule as `win_frameless::capture`); on window close the stored rect is the restore rect, not the work-area rect | `current_restore` / `set_restore` / `restore_geometry` |
| Minimize | `window.minimize()` (this one used to spin with no effect) | `win_minimize` |
| Fullscreen | `set_fullscreen` toggles; on exiting fullscreen the system writes the window style back to its creation-time value → frameless and background color are re-applied | `win_fullscreen` |
| Frameless toggle | Settings page `frameless` (boolean) → shell `set_decorations(!on)` + write `configs/studio_config.json`; when the system title bar is restored, the drawn controls collapse entirely | `set_frameless` / host `settings.ts` / settings page "Window border" |
| Background color and theme | At window creation `background_color` = the page `--ns-bg` (no white flash on the first frame in light mode); DWM pins the title bar and that scaling border ring to the same background color; light/dark written back to config and injected as `window.__NEO_THEME__` | `apply_theme` / `theme_color` / `set_theme` |
| Startup page | The startup page also has the four buttons + a whole-page drag gesture (a frameless window has no other exit) | `web/public/startup.html` |
| Failure visibility | Every failed frontend `invoke` raises a toast — a silent failure is "clicked, nothing happened", the hardest to debug | `web/src/main.ts` `shellInvoke` |
| Geometry | Stored in `<data root>/window.json` (logical pixels, DPI-stable); fullscreen does not store geometry | `win_frameless.rs` |

`easy_drag`-style global mousedown dragging **must be off** — when frameless, clicking any card drags the window around: drag is only initiated from blank top-bar area,
controls, inputs, and links are all excluded (`closest("button, input, select, textarea, a, .nav-btn")`).

Shell commands at a glance (`capabilities/default.json` grants the full window permissions, `allow-shell` grants the app's own commands):
`win_state` · `win_minimize` · `win_maximize` · `win_fullscreen` · `win_start_drag` · `set_frameless` · `set_theme` · `quit` · `studio_status` · `open_dir` · `ping`.

Browser direct (no shell): the drawn controls have no landing point, `body.shell-none` collapses them entirely; `set_frameless` there states plainly "only effective in the desktop shell".

## Shell command ACL (root cause of `Command quit not allowed by ACL`)

It is not "forgot to grant permission", it is that **the page origin was judged remote**, and remote origins force **every** command through the ACL:

| Stage | Fact |
| --- | --- |
| `tauri-2.12.7/src/webview/mod.rs::is_local_url` | local only accepts `tauri://localhost`, `devUrl`/`frontendDist`, self-registered protocols |
| Production shape | The page is served by the engine sidecar from `http://127.0.0.1:<port>/` → **remote** |
| ACL enforcement condition | `plugin_command.is_some() \|\| has_app_acl_manifest \|\| !is_local` |
| When it broke | App commands had no app-level manifest at all (`gen/schemas/acl-manifests.json` only had the nine `core*` ones) → `resolve_access("quit", …)` is always `None` → the frontend gets "Command quit not allowed by ACL" |
| Dev shape | `devUrl = http://127.0.0.1:5173` is local, the whole check is skipped → so it only blew up on the portable build / installer, never visible in dev |

Fix: `desktop/src-tauri/permissions/shell.toml` declares the app-level permission `allow-shell` (all 11 app commands listed),
and `capabilities/default.json` grants it. The capability already carries `remote.urls = ["http://127.0.0.1:*", "http://localhost:*"]`
and `local: true`, so after resolution each command gets Local + two Remote contexts, and both dev and packaged shapes pass.

- ⚠ **Every new `#[tauri::command]` must be synced into `permissions/shell.toml`**: once an app manifest exists,
  `tauri build/dev` strips app commands not granted in the capability **at compile time**
  (`tauri-macros` filters `generate_handler!` by the gen `allowed_commands`), showing up as "the command vanished into thin air", harder to debug than a runtime rejection.
- `build.rs` adds `cargo:rerun-if-changed=permissions`: `tauri-build` only reports this by itself when `permissions/` already exists;
  on first creation cargo cannot see it, and the ACL is not recomputed.
- Acceptance (2026-11-25): `cargo test` with `src/shell_acl_tests.rs` reads `gen/schemas/` (build.rs output) directly and recomputes the ACL offline,
  without window or WebView2 — `__app-acl__` exists; the 11 app commands pass under three origins: local / `http://127.0.0.1:8765/` / `http://localhost:8765/`;
  core commands like `plugin:window|minimize` still pass under the sidecar direct origin; ungranted commands are still denied. **4 passed**.
- Real-machine acceptance (`scripts\smoke_desktop_quit.ps1`, portable exe + sidecar-direct page = remote origin):
  before the fix, clicking × left the process alive (frontend toast "Command quit not allowed by ACL"); after the fix `PASS` —
  `□` → `rect 0,0,3840,2088` (work area, the 72px taskbar left blank), `⛶` → `0,0,3840,2160` then `⛶` back to work area,
  `—` → `-32000,-32000 offscreen=True`, `×` → process exits with 0 residue (acceptance process: at the time the Python launcher,
  since phase 2 the Node host `host.js`).

Real-machine acceptance (2026-11-25, `target/debug/neo-studio-desktop.exe` + vite dev):
`data/logs/tauri.log` logs `window built · frameless true · theme dark …` / `drag 59 steps` / `maximize → maximized true`;
after maximize the window rect `(0,0,3840,2088)` = the work-area rect (screen 3840×2160, the 72px taskbar left blank);
after closing the window `window.json` stores the restore rect `(300,200,1100,700, maximized=true)` unchanged.


## Window icon (root cause of that warning, don't step on it again)

The startup line `failed to load the default window icon from the application icon resource: … (0x00000000)`
is not "no icon", it is **the icon resource cannot be read**:

- `tauri-build` embeds `bundle.icon` (`icons/icon.ico`) into the exe's `RT_GROUP_ICON`, id = **32512**
  (`WINDOWS_APP_ICON_RESOURCE_ID`; Tauri's own comment admits this id came from misunderstanding `IDI_APPLICATION` back then); embedded in both dev and release.
- When Tauri creates the window, `Image::from_app_icon_resource(SM_CXICON)` goes through `LoadImageW(32512, IMAGE_ICON, 32, 32)`
  → internally `CreateIconFromResourceEx`.
- `CreateIconFromResourceEx` only accepts `biBitCount ∈ {1,4,8,24,32}`. The entry header of the self-produced `icon.ico` is
  **`biBitCount = 0` + `biCompression = 32` (BI_BITFIELDS)** — the `.ico` file itself is valid (Explorer picks the icon fine,
  `ExtractAssociatedIcon` is also fine), this path just returns NULL with **no error code**, so the log says "The operation completed successfully (0x00000000)".
  The root cause was in `scripts/gen_icon.py` where `struct.pack` packed `biPlanes` as `I`, squeezing `biBitCount` into the high 2 bytes, making it 0.
- Fix: entry header `<IIIHHIIIIII` (`biPlanes`/`biBitCount` are WORD, the rest LONG) + `BI_RGB` + all-zero AND mask (consumes the BGRA alpha).

Regeneration and acceptance:

```
python scripts\gen_icon.py            # produces icon.ico (16/24/32/48/64/128/256, 32bpp BI_RGB) + icon.png + 32x32.png
npx tauri icon desktop/src-tauri/icons/icon.png -o desktop/src-tauri/icons   # official generator (PNG entries), pick one
```

- **Changing the icon requires forcing a resource recompile**: `tauri-build` only reports `tauri.conf.json` and `capabilities` into `cargo:rerun-if-changed`;
  when `icons/icon.ico` changes, build.rs does not re-run — the new icon silently stays out of the exe and the warning remains. `build.rs` now adds
  `cargo:rerun-if-changed=icons/icon.ico`.
- Acceptance (2026-11-25, debug and portable builds each once): exe `RT_GROUP_ICON` id=32512, 7 entries `bits=32`,
  `RT_ICON` entry headers `biSize=40 bpp=32 comp=0`; `LoadImageW(32512, 16/24/32/48/64/256/0)` and `LoadIconW` all OK;
  launching `neo-studio-desktop.exe` and `dist/portable/NeoStudio.exe`, zero stdout/stderr output, `default window icon` matched 0 times.



On cold start the window stays on the startup page and **navigates in place** once the service is ready: no address change, no refresh, no full-page jump
(a full-page jump would wipe unsaved forms on the settings page — the same lesson from the original).

## Window close and process reclamation

- Only take away the path the desktop itself spawned; re-verify via `backend_pid` that the port listener is still it before killing.
- After `terminate` you must `reap` (wait for the child process to actually exit) — without reclamation, PID-based liveness checks always report "still alive",
  and closing the window always sleeps the full wait cap.
- Liveness is checked by PID via `OpenProcess`; not via criteria like "the child process handle still exists", which lie.

## Data directory (one directory holds everything)

**Default = `<install dir>/data`**: in dev shape the install dir = `studio/` (the parent of the host package `host/`); in packaged shape = the directory containing the exe
(whichever drive the portable exe sits on, data follows that drive). Resolution order: **env var `NEO_STUDIO_DATA` > anchor pointer >
install-dir default > fallback**; fallback to `%APPDATA%\Neo-Studio-Desktop\data` only when the install dir is unwritable (a read-only location like Program Files);
the fallback reason is shown verbatim on screen by the desktop shell `studio_status` and `/studio/info`.

```
<install dir>/
  NeoStudio.exe
  host/                    Node host (dist/host.js + production node_modules + package.json;
                           the shell finds the service at host/dist/host.js next to the exe)
  runtime/node.exe         Node runtime (the shell's resolve_node probe chain recognizes this one)
  web/dist/…               frontend build (the host serves the page from <install dir>/web/dist)
  data/                    ← data directory; migration means moving this one directory
    input/                 input assets: upload landing point + asset card "directory" entry
    output/                generated output: the artifact file service only allows within this root
    logs/                  service.log / tauri.log
    configs/               studio_config.json
    run/                   desktop_handoff.json
    window.json            window geometry
```

- Anchor = `%APPDATA%\Neo-Studio-Desktop\configs\studio_config.json`: stores only the `data_dir` pointer and legacy data from the old version;
  never migrated. Changing the data directory on the settings page = write the pointer first, then write the config; after restart the new directory is accepted; blank = back to the install-dir default.
- Legacy leftovers: `%APPDATA%\Neo-Studio-Desktop\outputs` / `uploads` are only reported on the settings page (with entry counts),
  **not moved automatically** — the user's files are not moved for them. Window geometry first reads the data directory, then falls back to the old location, so the window position survives migration.
- Open directory: the desktop shell command `open_dir(kind)` (`data` / `input` / `output` / `logs`) opens with `explorer.exe`
  and creates the directory first; browser direct has no such capability, and the frontend says `shell_only` plainly.
- Completely separate from the original `%APPDATA%\Neo Studio`.