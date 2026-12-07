# neolab 合并计划：neo-engine-lab + Neo-Studio → `D:\Work\projects\neolab`

> 状态：**执行中** · 基线实测日：2026-12-07 · 预估工作量：**4–5 人日** · 共 8 个阶段
> 本文件权威副本在 `neolab/MERGE_PLAN.md`（旧引擎仓库根那份已冻结）；P7 完成后移入 `docs/merge-plan.md` 归档。

---

## 0. 一页纸

- **做什么**：两仓库合并为一个 `neolab` monorepo，**一仓两包**——
  `engine/` = 旧 neo-engine-lab 仓库根原样（Python 包 `neolab`，零核心依赖），
  `studio/` = 旧 Neo-Studio 仓库根原样（Python 包 `neo-studio` + Tauri 2 壳 + web 前端）。
- **不做什么**：不改产品名 / 包名 / CLI（`neolab` 命令、`ai.neoneo.neostudio` identifier 照旧）；
  不合 git 历史（两仓库的 GitHub remote 已是归档）；不动引擎架构（只新增 R8 隔离守卫）；
  不动 Studio 功能（只改跨仓库路径引用）；不统一双解释器口径。
- **为什么可行**：两子树各自保持旧仓库根原样 → 各仓库内部相对路径**零改动**
  （`install_root()=parents[2]`、tauri `frontendDist`、`build.ps1` 的 `$root`、pytest `testpaths` 全不动），
  只改 §1.1 清点的 ~15 处跨仓库引用。
- **回滚**：P7 之前旧仓库一字不动；新仓库纯增量，任何阶段失败直接弃用重来。

---

## 1. 现状基线（2026-12-07 实测）

### 1.1 两仓库状态

| 项 | neo-engine-lab | Neo-Studio |
| --- | --- | --- |
| HEAD / 分支 | `072ac08` / `master` | `e85a54f` / `main` |
| 远端 | `niexuping/neo-engine-lab`（与本地同步） | `niexuping/Neo-Studio`（与本地同步） |
| 工作区 | 干净 | 干净 |
| 测试基线 | fast lane **547 passed / 144 skipped / 51s**（2026-12-04） | **314 passed**（2026-12-02）+ `cargo test --lib root_resolution` 3 passed + `tsc --noEmit` 零错 |
| 测试解释器 | unsloth venv（`C:\Users\tony\.unsloth\studio\unsloth_studio\Scripts\python.exe`，torch 2.10+cu130） | 系统 py3.13（`test_media_preview` 要 `imageio-ffmpeg`，unsloth venv 没装） |
| CI | 无（本机 Tier A/B/C lane 纪律） | `.github/workflows/build.yml`（service-tests / web-build / desktop-windows） |
| 必须随迁的跟踪资产 | `reports/` 182 件（验收证据）、`data/` 5 件、`skills/neolab/` | `pose/` 14 件（含 dist 资产与 MANIFEST）、`skills/presets/` 15 件、`tools/` 3 件 |

### 1.2 跨仓库耦合清点（P3 的切换清单）

**代码 —— Studio 侧（必改）**

1. `app/neostudio/paths.py:18` —— `DEFAULT_ENGINE_LAB = D:\Work\projects\neo-engine-lab`（兜底默认，来源上报 `default`）
2. `app/neostudio/paths.py:327-330` —— `_engine_lab_candidates()`：随包 `<安装目录>/engine` → 安装目录同级 `neo-engine-lab`；合并后同级探测目标改为 `engine`（dev 形态 `install_root()=neolab/studio`，同级即 `neolab/engine`，恰好命中）
3. `app/neostudio/engine_link.py:1,87` —— docstring 与 remedy 文案里的「neo-engine-lab 仓库」口径；sys.path 注入机制本身不变
4. `app/neostudio/engine_link.py:161-172` —— `engine_version()` 对引擎仓库根跑 `git rev-parse`；合并后拿到的是 monorepo HEAD，建议改 `git log -1 --format=%h -- .`（子树限定）保持「引擎版本」语义
5. `app/neostudio/model_families.py:220-231` —— 签名缓存候选含 `<engine_lab>/reports/engine_model_families.json`；机制随 `engine_lab_root()` 走，改文案与验证
6. `desktop/src-tauri/src/lib.rs:392-400` —— Rust 侧同一条解析链：同级探测 `join("neo-engine-lab")` → `join("engine")`；默认路径 `D:\Work\projects\neo-engine-lab` → 新路径（沿用「字面默认 + 来源上报」既有口径）
7. `desktop/src-tauri/src/sidecar.rs:48` —— `NEO_ENGINE_LAB` 透传，机制不变，验证即可
8. `scripts/p0_smoke.ps1:29` —— `NEO_ENGINE_LAB` 默认值 → `D:\Work\projects\neolab\engine`
9. `pyproject.toml:17` —— 「引擎本体在 D:\Work\projects\neo-engine-lab」注释
10. `README.md:132-133` —— 「事实」节的引擎路径与契约文档路径

**代码 —— 引擎侧（必改，仅 1 处）**

11. `scripts/harness/startup_account.py:32` —— `STUDIO_APP = ROOT.parent / "Neo-Studio" / "app"` → `ROOT.parent / "studio" / "app"`（合并后 `ROOT = neolab/engine`，`ROOT.parent = neolab`）

**测试判据（跟随 1–6 更新）**

12. `tests/test_paths_roots.py:70-109` —— 同级探测判据（目录名 `neo-engine-lab` → `engine`；「packaged 优先于同级」「同级探测」「config/env 优先」三条语义不变）
13. `tests/test_paths.py:12-43` —— 默认兜底路径断言
14. `app/tests/test_service.py:382,499` —— `NEO_ENGINE_LAB` 桩路径（机制不变，核对）
15. `tests/test_model_families.py:394` —— monkeypatch `engine_lab_root`（机制不变，核对）

**文档（改现行口径；历史记录不动）**

16. Studio：`README.md` · `RUNTIME.md:17,31,49,59` · `docs/architecture.md:96,169` · `docs/engine_gaps.md` · `docs/dev.md` · `docs/isolation.md:9`
17. 引擎：`docs/engine_api.md`（多处引 Neo-Studio 路径，含「刷新口径三条坑」节）· `reports/index.md:94` · `RUNTIME.md:15` 表头
18. **不动**：Studio `PROGRESS.md`、两边 `reports/` 历史记录、`docs/migration-plan.md`（历史档案）

**机制不变、只验证**

- `paths.apply_engine_env()`（import 引擎前落 `NEO_MODEL_ROOT` / `NEO_ENGINE_CACHE`）
- 引擎三枚环境变量 import 期读一次的口径（`NEO_MODEL_ROOT` / `NEO_ENGINE_CACHE` / `NEO_OUT_ROOT`）
- 随包形态 `<安装目录>/engine` 探测（`ENGINE_DIRNAME` 已叫 `engine`，天然兼容便携版）
- 端口约定：8765 引擎服务；8188/8191 不碰
- `.gitignore` 分层：git 原生支持子目录 `.gitignore`，两子树各留一份原样（`test_git_hygiene.py` 的 `check-ignore` 在 `studio/` 目录内跑，嵌套规则照样生效，`REPO=parents[1]` 仍成立）

---

## 2. 目标结构

```
D:\Work\projects\neolab\            # 新仓库，git init -b main
├── AGENTS.md                       # 合并版单一入口（旧引擎 AGENTS.md 读顺序 + Studio 导览 + R8）
├── README.md                       # 新写：neolab 定位 + 两子树导航 + CLI 入口
├── MERGE_PLAN.md                   # 本计划（P7 后归档到 docs/）
├── RUNTIME.md                      # 新写：双解释器口径映射表 + basetemp 约定 + 端口表 + GPU window 纪律
├── .gitignore                      # 合并级少量规则（.venv/ 等）；两子树 .gitignore 原样保留
├── constraints/
│   └── gpu-deps.txt                # GPU 依赖钉版唯一真源（diffusers==0.42.1 等）
├── scripts/
│   └── check_deps_sync.py          # 依赖同步守卫：engine[gpu] == studio[engine] == constraints
├── .github/workflows/build.yml     # 由 studio 原 CI 迁入，三个 job 加 working-directory: studio
├── engine/                         # = 旧 neo-engine-lab 仓库根，原样
│   ├── src/neolab/                 #   包 neolab（engine / quant / parts / media / metrics）
│   ├── tests/ scripts/ tools/ docs/ reports/ skills/ data/
│   └── pyproject.toml pytest.ini AGENTS.md RUNTIME.md README.md .gitignore
└── studio/                         # = 旧 Neo-Studio 仓库根，原样
    ├── app/neostudio/ web/ desktop/ packaging/ scripts/ tests/ docs/
    ├── skills/ pose/ tools/ reports/
    └── pyproject.toml package.json conftest.py PROGRESS.md RUNTIME.md README.md .gitignore
```

布局理由：子树 = 旧仓库根原样 → 内部一切相对定位（`paths.install_root()`、tauri `beforeDevCommand`、
`build.ps1` 的 `Split-Path $PSScriptRoot`、pytest `testpaths`、`web/vite.config.ts`）零改动；
跨仓库引用只剩 §1.2 那 ~15 处。

---

## 3. 分阶段执行

> 每阶段有独立验收与提交点；任何一步红 = 停下修复，不带病进下一阶段。

### P0 准备（0.5 小时）

- [x] 两仓库工作区干净、与远端同步（2026-12-07 已实测；remote 即历史归档，无需再推）
- [x] 记录 HEAD：engine `072ac08` / studio `e85a54f`（写进新仓库首个 commit message）
- [x] `New-Item D:\Work\projects\neolab`；`git init -b main`
- 验收：目录与 git 就绪；**旧仓库不动**（回滚锚点）

### P1 引擎子树迁入（0.5 天）

- [x] `robocopy D:\Work\projects\neo-engine-lab D:\Work\projects\neolab\engine /E /XD .git .venv __pycache__ .pytest_cache .ruff_cache tmp logs .kilo .clinerules /XF *.pyc`
      （保留 `data/`、`reports/`、`skills/`；`kilo.json` 按旧惯例不入库，需要时本地另放。实跑时另排除了 `*.egg-info`）
- [x] `git add -A` 前用 `git status` 核对：无大文件混入（`reports/*.png` 等应已被 `.gitignore` 挡住）、无凭证件
      —— 实测跟踪文件数 **415 = 旧仓库 414 + 本计划**（robocopy 把 `MERGE_PLAN.md` 带进了 engine/，已移到仓库根）
- [x] 提交 `638d0e4` `chore: 迁入引擎子树（源 neo-engine-lab@072ac08）`
- [x] **执行中发现（重要）**：引擎 fast lane 实际跑在**系统 py3.13**——neolab 的 editable 装在系统 python 上、指向旧仓库 src；unsloth venv 反而没装 neolab（studio/RUNTIME.md「引擎测试用 unsloth venv」与现实不符）。迁移时已 `pip install -e engine` 把 editable **重指向新树**（`import neolab` → `neolab/engine/src/neolab/`，实测确认）；P5 写根 RUNTIME.md 时按实测更正口径
- 验收（fast lane 用**系统 python**；Tier B 系统 python 与 unsloth venv 各验一次）：
  - [x] `python -m pytest` fast lane：**771 passed / 1 skipped / 6 deselected / 350s，零失败**
        （基线 547/144 是 RAM window NO-GO 口径；本次 window GO 把 heavy 全跑了。1 skip = `F:\models` 缺 MOSS_ae 权重件，环境性，与迁移无关）
  - [x] `python scripts/harness/import_smoke.py`（Tier B）：**PASS**（78 模块导入零失败 / 5 家族注册 / manifest 5 家 / 契约检查过）
  - [x] `tests/test_architecture.py` 四守卫绿（含在 771 passed 内）

### P2 Studio 子树迁入（0.5 天）

- [x] robocopy 迁入（实跑排除清单与计划略有出入：`data/run/tmp/logs/dist/web\dist` 用**全路径**排除——`pose/dist` 是跟踪资产不能按目录名 `dist` 排除；另排 `.tmp-m7`、`*.log`、`.i18n-strings.json`）
- [x] 跟踪文件数对账：**275 = 旧仓库 275** ✓
- [x] `npm install`；`npm --prefix web install`；`npm run build:web`（vite ✓ 1.49s）
- [x] 提交 `684622f` `chore: 迁入 Studio 子树（源 Neo-Studio@e85a54f）`
- [x] **执行中发现（两条命令口径坑，P6 要修 CI）**：
  1. 旧 CI 的 `npm --prefix web exec -- tsc --noEmit` 是**错调用**——npm exec 不改 CWD，tsc 在仓库根找不到 tsconfig，打 help 退出 1（旧 workflow 从未跑过发布构建，故未暴露）。正确命令 = `npm --prefix web run typecheck`
  2. **根** `package.json` 的 `test:js` 是坏捷径（直接 `node --test` 跑 .mjs，不先编 TS 到 `.tmp-m7`，必红）；正确命令 = `npm --prefix web run test:js`（先编译再逐文件跑）。根捷径原样保留不动（非本次范围）
- 验收（**系统 py3.13**，在 `neolab/studio` 下跑）：
  - [x] `python -m pytest -q --basetemp=D:\tmp\np-studio-basetemp`：**415 passed / 43s，零失败**
        （基线 314 是 2026-12-02 旧口径，HEAD 前进后新增 M24 向导等判据；只多不少）
  - [x] `npm --prefix web run typecheck`：零错；`npm --prefix web run test:js`：全绿（24 个判据文件，m24-wizard 16 passed 收尾）
  - [x] `cargo test --lib`（`desktop/src-tauri`）：**14 passed / 0 failed**（RUNTIME 基线写 `root_resolution` 3 passed，全量 lib 是 14 条；首次编译实测 ~4 分钟，比 10–20 分钟预估快）

### P3 跨仓库耦合切换（1–2 天，核心工作量）

按 §1.2 清单逐项改（实跑改动互相牵连——测试判据钉着新路径——P3 收口为**一个 commit**，38 个文件）：

- [x] a) `paths.py`：同级探测 `neo-engine-lab` → `engine`；`DEFAULT_ENGINE_LAB` → `D:\Work\projects\neolab\engine`
      （`_engine_lab_candidates()` 用 `DEFAULT_ENGINE_LAB.name` 拼同级候选，改常量即切链）
- [x] b) `engine_link.py`：文案改 monorepo 口径；`engine_version()` 改子树限定 `git log -1 --format=%h -- .`
      （实测：新树报 `638d0e4`，不再随无关子树的提交走）
- [x] c) `lib.rs`：Rust 侧同级探测 `join("engine")` + 默认 `D:\Work\projects\neolab\engine`；`cargo test --lib` 14 passed
- [x] d) `p0_smoke.ps1` 默认 `NEO_ENGINE_LAB` = `Join-Path (Split-Path -Parent $root) 'engine'`（随仓库位置走，不写死）
- [x] e) `model_families.py` / `model_catalog.py`：文案核对完毕（机制随 `engine_lab_root()`，无路径改动）
- [x] f) 引擎 `scripts/harness/startup_account.py:32` → `ROOT.parent / "studio" / "app"`
- [x] g) 测试判据更新：`test_paths_roots.py`（5 处，tmp 目录名同步）· `test_paths.py`（**顺手修 hermetic 洞**：
      `test_defaults_match_engine_status_quo` 原靠真机配置碰巧过，现钉 `NEO_STUDIO_INSTALL_DIR`/`APPDATA`/`NEO_STUDIO_DATA` 到 tmp）
      · `test_service.py` / `test_model_families.py` 核对无需改（桩路径机制不变）
- [x] h) Studio 现行文档引用：`pyproject.toml` · `README.md` · `RUNTIME.md`（含解释器口径更正，见 P1 发现）
      · `docs/{dev,engine_gaps,architecture,isolation}.md`；另 web 文案（`settings.ts`/`i18n-en.ts`「引擎仓库位置」）
      与 11 个文件的注释前缀 `neo-engine-lab/` → `engine/`；引擎子树身份文案（`README.md`/`AGENTS.md`/
      `docs/architecture.md`/`docs/index.md`/`skills/neolab/SKILL.md` 标题行）同步改 neolab 口径
- 验收：
  - [x] Studio pytest 全绿（含新判据）：`python -m pytest -q --basetemp=D:\tmp\np-studio-basetemp` **415 passed / 43s**；
        `cargo test --lib` **14 passed**
  - [x] `scripts/p0_smoke.ps1` 全链路过（默认路径即新仓库）：**PASS**——`engine_repo=D:\Work\projects\neolab\engine`、
        startup `ready`、路由全 200、400 拒绝判据与 `restart_required` 判据照旧
  - [x] `dev-web.ps1 -Smoke` 三条冒烟过（逐条实测）：`smoke_web.py` **exit=0 全绿**；`smoke_m9.py` **exit=0**
        （8 条 GPU 出图判据按闸跳过、不计失败）；`smoke_pair.py` **exit=0**（需服务 `--listen lan`，loopback 必红属预期）。
        `-Dev` 热更新链路通：build ✓ → 服务 8765 ✓ → vite 5173 ✓ → 代理 `/studio/info` ✓
  - [x] 引擎 `python -m pytest` 仍全绿：**exit=0**，进度 100% 仅 1 skip（MOSS_ae 权重件缺失，环境性）、
        GPU window NO-GO（显存余量 460MB）deselect 6 条 Tier C；最终计数行因 `*>` 重定向竞态没落进日志，以退出码为准
  - [x] 复扫：`git grep neo-engine-lab` 残留全部为历史记录类——`reports/**`、`PROGRESS.md`、`docs/migration-plan.md`、
        `reports/M0-M3.md`、spike 脚本默认路径、reference 工具散文、本计划自身；`engine_gaps.md` 两处带日期历史指称
        改写为「旧引擎仓库」口径。**零功能性残留**
- [x] **执行中发现（三条，均不阻塞，记录在案）**：
  1. **机器级持久化设置优先于探测**：锚点指向的旧数据目录里 `studio_config.json` persist 了
     `engine_repo=D:\Work\projects\neo-engine-lab`（config > probe > default），所以 data_dir 指旧数据目录的服务
     仍解析到旧仓库（`engine_version=072ac08` 属此类，非迁移 bug）。**P7 旧仓库改名后这条设置会悬空**，
     届时要清锚点与旧数据目录里的 `engine_repo`/`data_dir`/`python` 键（引擎会显式报 `engine_repo_missing`，不静默）
  2. **`dev-web.ps1 -Smoke` 的「挂起」假象**：脚本本身跑完即退，但 smoke 模式不收摊服务/vite，detached 子进程持有
     调用方管道句柄 → 调用侧 `*>` 重定向等 EOF 看起来像挂死。手动跑法：输出重定向到文件 + 事后 `-Stop`。本阶段不改脚本
  3. **`smoke_m9.py` 判据 8 是既有脚本缺陷**（新旧仓库字节一致）：要求产物根已有图片行，却不理会 GPU 跳过闸——
     干净数据目录 + 无 `--gpu` 时必红；旧仓库一直靠 `data/output` 里 55 件历史产物通过。验收时在干净目录种一张图通过；
     修脚本属功能改动，超出本次边界，留给后续

### P4 依赖统一 + R8 隔离守卫（0.5 天）

- [x] `constraints/gpu-deps.txt`：8 项与计划口径逐字一致（两处 pyproject extra 实查也逐项相同，零漂移）
- [x] `scripts/check_deps_sync.py`：tomllib 解析两处 extra 与 constraints 比对，差异逐条打出、退出码 0/1；
      Studio pytest 判据 `studio/tests/test_deps_sync.py` 以子进程挂上
- [x] 引擎 `tests/test_architecture.py` 新增隔离守卫 —— **编号改 R8**（计划写的 R6 已被「资产路径唯一真源」占用、
      R7 被「零件跨资产 import」占用；见下发现 2）：AST 守卫，`src/neolab/**` 不得 `import neostudio` /
      `from neostudio...` / 字符串常量含包名 `neostudio`（大小写敏感钉包名，不误伤 `NeoStudio-Minimal-1.6.0`
      那种第三方目录名——它在 R6 基线在册）；`scripts/`/`tools/` 不在扫描面；基线 = 零
- [x] `engine/docs/architecture.md` 规则表同步：补 **R6/R7 两行既有缺行**（守卫早已执法但表里没有）+ 新增 R8 行
- 验收：
  - [x] check_deps_sync 绿（8/8/8 项一致，exit=0）
  - [x] R8 守卫绿（`test_architecture.py` 全量 7 条 exit=0），且人为塞违规能红：
        临时 `src/neolab/_r8_probe.py`（`import neostudio` + `from neostudio.app import paths`）→ exit=1、
        明细打出；撤掉 → exit=0
  - [x] Studio 全量 pytest：**416 passed / 46s**（415 + 新判据 1 条）
- [ ] 安装口径写进根 RUNTIME.md：`pip install -c constraints/gpu-deps.txt -e engine[gpu]` —— **根 RUNTIME.md 是 P5 件，
      此行移交 P5**（已并入 P5 清单）
- [x] **执行中发现（两条）**：
  1. **GBK 控制台编码**：脚本 stdout 里的 `↔`（U+2194）在 GBK 代码页下 `UnicodeEncodeError`，把退出码语义都吞了。
     与 `p0_smoke.ps1` 的 ASCII-only 规矩同源——脚本输出只用 GBK 可编码字符，docstring 不受限
  2. **规则编号与文档滞后**：`test_architecture.py` 实际已执法 R6（盘符资产路径，棘轮基线在册）/ R7（零件跨资产
     import），但宪法文档规则表只写到 R5、计划又拿 R6 当新规则号——本次新守卫落 **R8**，并把 R6/R7 缺行补进文档

### P5 文档与 agent 上下文合并（0.5 天）

- [x] 仓库根 `README.md`：定位（一仓两包）、两子树导航表、CLI 入口（引擎 JSON 口径 + Studio 三发）、模型根口径、读顺序
- [x] 仓库根 `AGENTS.md`：合并版读顺序 8 条（engine 权威源 1–3 + 根 RUNTIME + engine RUNTIME + studio README + reports 索引 + skills）、
      硬口径 7 条（含 R8 与依赖同步）、测试口径 4 条；`engine/AGENTS.md` 保留为引擎内部权威（仅 P3 改过身份行）
- [x] 仓库根 `RUNTIME.md`：双解释器映射表（**按 P1 发现更正**：引擎 fast lane = 系统 py3.13、unsloth venv 没装 neolab）、
      安装口径（P4 移交，`pip install -c constraints/gpu-deps.txt -e engine[gpu]` + studio 侧）、`--basetemp` 约定、
      端口表（8765/5173/8188/8191）、GPU window 纪律（`mem_get_info` 判据 + `nvidia-smi` 仅附注）、构建耗时（首建 cargo 实测 ~4 分钟）
- [x] 根 `kilo.json`：`skills.paths → ["./engine/skills"]`，**不入库**（`git check-ignore` 确认被忽略）；
      补建仓库根 `.gitignore`（`.kilo/` + `kilo.json`，沿用旧引擎惯例——旧惯例住在 engine/.gitignore，管不到根层）
- [x] 引擎文档现行口径更新：`docs/engine_api.md` 12 处（路径改 `studio/…` 子树口径、称谓改 Studio；
      带日期的故障叙事保留）· `reports/index.md:94` · `RUNTIME.md:15` 表头；
      **顺带修** `engine/RUNTIME.md:75` 门禁口径旧账（原文写 `nvidia-smi` 当判据，与权威源 `gpu_window.py`
      「只认 `torch.cuda.mem_get_info`、nvidia-smi 仅附注」矛盾，按权威源更正）
- 验收：
  - [x] 全部文档链接可解析：脚本过一遍根 README/AGENTS/RUNTIME + 两子树 README —— markdown 链接与
        反引号内联路径 **零断裂**（首轮抓到 2 处子树相对路径歧义，已补 `studio/` 前缀）
  - [x] `skills/neolab` 可加载的文件级验证：`kilo.json` 是合法 JSON、`./engine/skills` 目录在、
        `SKILL.md` frontmatter `name: neolab` 齐 —— Kilo 实际加载在 P7 以新根打开工作区时见真章
- [x] 提交（见下条 commit）

### P6 CI 迁移（0.5 天）

- [x] `studio/.github/workflows/build.yml` → 仓库根 `.github/workflows/build.yml`（`git mv`，rename 跟踪保留）；
      顶层 `defaults.run.working-directory: studio`（三个 job 统一生效）；两处路径口径随迁修正：
      `upload-artifact` 的 `path` 与 rust-cache 的 `workspaces` 都**相对仓库根**解析（不吃 run 步骤的 defaults），
      改 `studio/web/dist` / `studio/dist` / `studio/desktop/src-tauri`
- [x] **顺带修 CI 暗病**（P2 发现）：typecheck 改 `npm --prefix web run typecheck`（exec 不改 CWD 必红的那发）；
      另删掉紧随 `npm ci` 的冗余 `npm --prefix web install` 一行
- [x] **引擎 lane：暂不加 CI**（决定维持，workflow 头部注释写明；本机 Tier A/B 纪律不变）
- 验收：
  - [x] workflow YAML 语法有效（pyyaml 解析：3 jobs + defaults 正确）
  - [x] 三个 job 的本机等价跑（cwd = `studio/`）：
    - service-tests → `python -m pytest -q`：**416 passed / 46s**（P4 实测；此后测试面无改动）
    - web-build → `npm --prefix web run typecheck` **exit=0** · `run build` **exit=0（731ms）** ·
      `run test:js` **exit=0（m24-wizard 16 passed 收尾）**
    - desktop-windows → `npx tauri build -c desktop/src-tauri/tauri.conf.json --bundles nsis`：**成功** ——
      beforeBuildCommand（vite build ✓ 998ms）→ release 编译 **1m43s** → NSIS 产物
      `Neo Studio_0.1.0_x64-setup.exe`（2.02 MiB，hash 校验过）。**本机第一次真跑 release 构建**
      （旧仓库 CI 从未跑过发布构建——typecheck 暗病就是这么一直没暴露的）
- [x] 提交（见 §6 时间线）

### P7 全量验证与切换（0.5 天）

- [x] 全量验证矩阵（数字落 §6 附录）：
  - 引擎：**Tier A fast `772 passed / 1 skipped / 6 deselected / exit=0`**（2026-12-07 P7 复跑；比 P1 的 771 多 1 = P4 新增 R8 守卫。1 skip = 缺 MOSS_ae 权重件；6 deselected = GPU window NO-GO 摘 Tier C）；**Tier B `import_smoke.py` PASS**（P7 复跑）。**Tier C deferred**：GPU window NO-GO（显存余量 558MB，常驻 LLM 占着）——`gpu-smoke: deferred`，window GO 后复跑口径 = `scripts/test.ps1 -Lane gpu` + `gpu_window.py` 包 `m6_engine_smoke.py`/`m6_bench.py`（见 `engine/RUNTIME.md` lane 表）
  - Studio：pytest **416 passed**（P4）· typecheck/build/test:js **全绿**（P6）· `smoke_web` **exit=0**（P3）· `p0_smoke` **PASS**（P3）· tauri NSIS release build **成功**（P6，本机第一次真跑）——P4–P6 未动对应代码路径，矩阵数字按各自实测时点记录
  - 守卫：check_deps_sync **exit=0** · test_architecture + test_no_comfy_import **exit=0** · studio deps 判据 **1 passed**（P7 终录复跑全绿）
- [ ] 旧仓库处理：重命名 `neo-engine-lab` → `neo-engine-lab.archive`、`Neo-Studio` → `Neo-Studio.archive` —— **用户定夺（2026-12-07）：先不改**，旧仓库保留原名；改名命令留档：
      `Rename-Item D:\Work\projects\neo-engine-lab neo-engine-lab.archive; Rename-Item D:\Work\projects\Neo-Studio Neo-Studio.archive`
- [ ] Kilo 以 `D:\Work\projects\neolab` 为新工作区打开；旧 `.kilo/agent-manager.json` 状态不带入（用户动作，随时可做——新仓库已收口）
- [ ] GitHub 远端：`git remote add origin https://github.com/niexuping/neolab.git && git push -u origin main --tags` —— **用户定夺（2026-12-07）：暂不推送**，只收口；命令留档，以后想推直接跑这两条
- [x] `MERGE_PLAN.md` 移至 `neolab/docs/merge-plan.md`；打 tag `v0.1.0-merge`；末次提交（本条即收口 commit，`gpu-smoke: deferred` 标记在它的 message 里）

---

## 4. 风险与缓解

| 风险 | 缓解 |
| --- | --- |
| 跨仓库引用漏改 | §1.2 清单逐项打勾 + P3 末复扫 grep + 三层冒烟兜底（pytest / p0_smoke / dev-web -Smoke） |
| 解释器用混（引擎 = unsloth venv，Studio 测试 = 系统 py3.13） | 根 RUNTIME.md 映射表；两子树 RUNTIME.md 原位保留；验收命令逐条标注解释器 |
| pytest basetemp 写 C: 把盘写满 | 全量固定 `--basetemp=D:\tmp\np-studio-basetemp`（RUNTIME 既有约定，根 RUNTIME 重申） |
| GPU 门禁 | Tier C 只在 `gpu_gate` GO 时跑；NO-GO 标 `gpu-smoke: deferred`，不硬跑 |
| 误拷大文件 / 凭证 | 只拷跟踪集（以 `git ls-files` 对账）+ 两侧 `.gitignore` 原样挡 + P1/P2 提交前 `git status` 人工核对 |
| `.gitignore` 嵌套行为误判 | git 原生支持子目录规则；`test_git_hygiene.py` 在新拓扑下应原样绿（P2 验收覆盖） |
| 首次 cargo build 10–20 分钟 | P2 与 P7 预留；CI 已有 rust-cache |
| 中途要回退 | P7 前旧仓库一字不动；新仓库删除即回滚，零迁移成本 |

## 5. 明确不做（本阶段边界）

- 不改产品名 / 包名 / CLI / Tauri identifier；不合 git 历史；不动引擎分层与 Studio 功能
- 不统一双解释器 / 不建 uv workspace（依赖统一先走 constraints + 同步守卫，workspace 化另议）
- 不碰 `projects/` 下的 `NeoStudio-Minimal-1.6.0`、两个 zip、原版 ComfyUI-Neo-Studio（范围外）
- 不给引擎加 CI lane（维持本机 lane 纪律；守卫 CI 另立阶段）

## 6. 工作量汇总与验证记录

| 阶段 | 预估 | 状态 |
| --- | --- | --- |
| P0 准备 | 0.5 h | ☑ 2026-12-07 |
| P1 引擎迁入 | 0.5 天 | ☑ `638d0e4` |
| P2 Studio 迁入 | 0.5 天 | ☑ `684622f` |
| P3 耦合切换 | 1–2 天 | ☑ `7f25043` |
| P4 依赖 + R8 | 0.5 天 | ☑ `6a183f5` |
| P5 文档合并 | 0.5 天 | ☑ `eb4b3eb` |
| P6 CI 迁移 | 0.5 天 | ☑ 2026-12-07 |
| P7 验证切换 | 0.5 天 | ☑ 收口（改名/推送按用户定夺留档待做） |
| **合计** | **4–5 人日** | |

### 附录：验证数字（执行时填写）

| 项 | 迁移前基线 | 迁移后实测 |
| --- | --- | --- |
| 引擎 fast lane | 547 passed / 144 skipped / 51s（RAM window NO-GO 口径） | P1：**771 passed / 1 skipped / 6 deselected / 350s**；P7 终录：**772 passed / 1 skipped / 6 deselected / exit=0**（+1 = R8 守卫；6 deselected = GPU window NO-GO 摘 Tier C，`gpu-smoke: deferred`） |
| 引擎 Tier B import_smoke | PASS | **PASS**（78 模块 / 5 家族，系统 python 与 unsloth venv 各验一次） |
| Studio pytest（tests + app/tests） | 314 passed（12-02 旧口径） | **415 passed / 43s，零失败**（P2 时点）；P4 后 **416 passed / 46s**（+deps 同步判据） |
| tsc --noEmit / test:js / vite build | 零错 / 全绿 / 成功 | **零错 / 24 判据文件全绿 / 1.49s** |
| cargo test --lib root_resolution | 3 passed | **全量 `cargo test --lib` 14 passed / 0 failed**（首编实测 ~4 分钟） |
| p0_smoke.ps1 | 全链路过 | **PASS**（`engine_repo=D:\Work\projects\neolab\engine`、startup `ready`、路由全 200、400 拒绝与 `restart_required` 判据照旧） |
| dev-web.ps1 -Smoke | 三条过 | **三条逐条过**：web exit=0 / m9 exit=0（GPU 8 条按闸跳过）/ pair exit=0（需 `-Listen lan`）；`-Dev` 链路通（build→服务→vite 5173→代理） |
| Tier C（GPU window GO 时） | 13.9GB / 10.9s 同量级 | |
| tauri build（NSIS release，P6 等价跑） | 从未跑过发布构建 | **成功**：release 编译 1m43s → `Neo Studio_0.1.0_x64-setup.exe` 2.02 MiB |