# 开发事实与跑测命令（共用）

工程共用的开发事实写这一份，两份规则文件（`neo-engine-lab/.clinerules/AGENTS.md` 与
`Neo-Studio/.clinerules/AGENTS.md`）都指这里。目标端 `CLAUDE.md` 是只读参考端，**永不执行它指向的脚本**。

## 跑测命令

| 跑什么 | 在哪跑 | 命令 |
|---|---|---|
| 引擎全量 | `neo-engine-lab` | `python -m pytest -q`（`tests/`，GPU 件由资源窗自守） |
| 引擎单件 | `neo-engine-lab` | `python -m pytest tests/<file>.py -q` |
| 后端全量 | `Neo-Studio/app` | `python -m pytest -q`（`testpaths=tests` + `asyncio_mode=auto`） |
| 后端根级 | `Neo-Studio` 根 | `python -m pytest -q`（`pyproject.toml`：`testpaths=["tests","app/tests"]`） |
| 前端类型 / 行为 / 构建 | `Neo-Studio/web` | `npm run typecheck` / `npm run test:js` / `npm run build` |
| 前端开发口 | `Neo-Studio/web` | `npm run dev`（5173，`/engine`、`/studio`、`/uploads`、`/pose-lib` 反代到 8787） |
| 打包自检 | `Neo-Studio` 根 | `.venv\Scripts\python.exe -m packaging.selfcheck import`（纯 import，不跑 PyInstaller） |
| 壳自检 | `Neo-Studio` 根 | `.venv\Scripts\python.exe desktop\neo_studio_desktop.py --import-selfcheck` |
| 装机 / 真机 smoke | `Neo-Studio` 根 | `powershell -NoProfile -ExecutionPolicy Bypass -File scripts\p0_smoke.ps1 -Stage install` / `-Stage smoke -Exe dist\NeoStudio\neo-studio.exe -NoPick` |

> `app/pytest.ini` 已不存在（文档旧账）：后端跑测配置在根 `pyproject.toml` 的
> `[tool.pytest.ini_options]`，`app/` 下裸跑靠的是 rootdir 往上找到它。

## 跑测纪律（本机环境，每条都有红过的现场）

- **跑测用装了引擎依赖的解释器**（torch / safetensors / comfy-kitchen），不是桌面壳的隐藏 venv；
  纯后端件用系统解释器即可（`app/tests` 不 require torch）。
- **解释器与 sys.path**：`app/tests` 直接 `from neostudio import xxx`（根 `conftest.py` 把 `app/` 进
  `sys.path`）；`neo-engine-lab/tests` 自己 `sys.path.insert(0, <repo>/src)`；`scripts/` 与打包期
  `desktop.py` 由 `packaging.build_app_env()` 注入 `app/`。
- **盘符不写死**：模型根走 `paths.model_root()` / 引擎 `MODEL_ROOT`；测试用 `tmp_path` + monkeypatch，
  真机文件件在文件级 `pytest.mark.skipif`。
- **GPU / RAM 资源窗**：跑 GPU 任务前先开窗（`neo-engine-lab/scripts/harness/gpu_window.py`，
  读显存用 NVML）；RAM 余量不够，GPU 件一律 skip 不许 OOM。本机常驻占用见 RUNTIME.md 第 11 条。
- **落位手势的 Node 判据**只测纯逻辑出口（`on*` 注入），不模拟 pointer 事件；真机验证走桌面 webview。
- **i18n 判据不许加白名单**：`m9d-i18n.test.mjs` 遍历所有源文件（新增 UI 件自动被扫）。
- **临时根**：根 `conftest.py` 的 `_pin_tmp_root()` 把 pytest 的 `tmp_path` 父目录钉到工程盘
  （`tmp/pytest-tmp/`，gitignored）；给了 `--basetemp` / `PYTEST_DEBUG_TEMPROOT` 不抢，同盘不钉。
- **打包**：只允许 `packaging/build.ps1` 产包（带 `--collect-all neolab`）；**严禁**在 `app/` 下裸跑
  `pyinstaller`，产物一样、运行时缺件。

## 模型库清单的缓存与耗时（2026-12-03 实测）

首页卡片弹窗那句「读取模型家族与 LoRA 清单中…」干等的根治。**实测口径** = 真机 `F:\models`
911 发权重、进程内直连引擎、只读 header（不载权重、不占 GPU），脚本 `scripts/tmp/perf_m18.py`
（gitignored，`python scripts\tmp\perf_m18.py` 可复跑）：

| 哪一发 | 耗时 | 说明 |
|---|---|---|
| 真冷档（签名缓存空：逐发判 911 发） | **6.0 s** | 桌面端第一次开机 / 全清签名缓存后第一次（949 条签名落盘） |
| 进程内首扫（签名缓存在，负签名重判） | 2.96 s | **旧口径里每一次清单都付这一笔**（负签名不粘读侧 = 必要的刀） |
| 引擎 `registry.list_models` memo 命中（同指纹） | **49 ms** | C 段：新权重落盘 / 清过缓存 / 注册新家族 → 指纹变立刻重判 |
| Studio `listing`（引擎 memo 命中后） | 110 ms（全量）/ 67 ms（lite） | lite 跳过目录树与家族汇总（payload 里行本体占 90% 字节） |
| Studio `listing_cached` 命中 | **1.1 ms** | B 段：TTL 30 s + 写侧点名作废 |

三层口径（破一条就是「刷新看不见」或「整屏陪卡」）：

- **引擎侧（`neo-engine-lab`）**：`list_models` 的进程内 memo，指纹 = 模型根 + 全库权重文件
  `(路径, mtime_ns, size)` + 签名缓存文件 `(mtime_ns, size)` + 已注册家族集 + `detect` 位；
  量化形态落进签名缓存（`qform:` 命名空间，含 `plain`；读不动的空串不落盘）。
  判据 = `tests/test_registry_list_models_memo.py`，口径见 `docs/engine_api.md` 的 memo 一节。
- **后端（`app/neostudio/model_families.py`）**：整发扫描跑在 `asyncio.to_thread` 里（挂在事件循环上
  会把同一时刻的 `/engine/manifest` 与其余 UI 请求全堵住 = 首屏一起卡）+ `listing_cached`
  （键 = 模型根 / 签名缓存文件指纹 / 引擎就绪位 / lite 位）+ `?lite=1` 紧凑形状；
  写侧（清签名重扫、取件补齐落位 `_finish`）点名作废。
  判据 = `app/tests/test_model_listing_cache.py`。
- **前端（`web/src/lib/model-cache.ts`）**：全工程唯一一份模型清单缓存（TTL 30 s 与后端同口气、
  在飞去重、lite 与全量各占一格、作废后在飞的那一发结果不落盘）；`composer.ts` 与首页卡片弹窗都吃它，
  引擎在线即预热。页面里不许写第二份清单缓存。判据 = `web/tests/js/m18-model-cache.test.mjs`
  （+ `m8-home.test.mjs` 的「面板先开、清单随后补」页面契约）。

## 已知卡点（都开着，逐条有现场）

| 症状 | 根因 |
|---|---|
| 「已验收」徽标抖 | 家族缓存的落点按进程 CWD 相对（三根坑）；清签名默认只清 `unsupported(...)`——口径见引擎 `docs/engine_api.md` 的「刷新口径的三条坑」 |
| 整屏一起卡 | 清单扫描跑在事件循环里（已挪进线程；新代码一律 `asyncio.to_thread`） |
| 首页卡片弹窗空下拉 | 面板等清单才铺（已改：面板只吃 manifest，候选随后补） |
| 出片「跑通了」被当验收 | 只有 `video.py` 出真视频算；`av` 没装 = 降级链，别当真机验收 |


首页卡片弹窗「读取模型家族与 LoRA 清单中…」干等的根治。**实测口径**（真机 `F:\models` 911 发权重，
进程内直连引擎，只读 header，脚本 = `scripts/tmp/perf_m18.py`，gitignored）：

| 哪一发 | 耗时 | 说明 |
|---|---|---|
| 真冷档（签名缓存空，911 发逐发判） | **6.0 s** | 桌面端第一次开机 / 全清签名缓存后第一次 |
| 进程内首扫（签名缓存在，负签名重判） | 2.96 s | 旧口径里**每一次**清单都要付这一笔 |
| 引擎 `list_models` memo 命中（同指纹） | **49 ms** | C 段：新权重落盘 / 清过缓存 / 注册新家族 → 指纹变就重判 |
| Studio `listing`（引擎 memo 命中后） | 110 ms（full） / 67 ms（lite） | lite 跳过目录树与家族汇总（payload 90% 是行本体） |
| Studio `listing_cached` 命中 | **1.1 ms** | B 段：TTL 30 s + 写侧点名作废 |

三条口径（破一条就是"刷新看不见"或"整屏陪卡"）：

- **引擎侧**：`registry.list_models` 的进程内 memo（指纹 = 模型根 + 全库文件 `(路径, mtime_ns, size)`
  + 签名缓存文件 `(mtime_ns, size)` + 已注册家族集 + `detect` 位）；量化形态落进签名缓存
  （`qform:` 命名空间，含 `plain`；读不动的空串不落盘）。判据 = `neo-engine-lab/tests/test_registry_list_models_memo.py`。
- **后端**：`/studio/models` 整发扫描跑在 `asyncio.to_thread` 里（挂在事件循环上会把同一时刻的
  `/engine/manifest` 与其余 UI 请求全堵住 = 首屏一起卡）+ `listing_cached`（键 = 模型根 /
  签名缓存文件指纹 / 引擎就绪位 / lite 位）+ `?lite=1` 紧凑形状；写侧（清签名重扫、
  补齐落位 `_finish`）点名作废。判据 = `app/tests/test_model_listing_cache.py`。
- **前端**：`web/src/lib/model-cache.ts` 是全工程唯一一份模型清单缓存（TTL 30 s 与后端同口气、
  在飞去重、lite 与全量各占一格、作废后在飞结果不落盘）；`composer.ts` 与首页卡片弹窗都吃它。
  **页面里不许写第二份清单缓存**；弹窗的参数面板只等 manifest 就铺（家族 / 尺寸 / 参数不吃清单），
  LoRA 与角色候选在飞随后补。判据 = `web/tests/js/m18-model-cache.test.mjs`（+ `m8-home.test.mjs` 的页面契约）。

## 已知卡点（都开着，逐条有现场）