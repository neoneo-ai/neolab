> **中文**（本文，主档）· **English**: [extensions.en.md](extensions.en.md)

# 扩展机制（掉落式扩展，ComfyUI 同款）

扩展 = 一个目录，装进 `<数据根>/plugins/<id>/`（随包兜底 `<安装目录>/plugins/<id>/`），
热重载挂载，**不重启宿主**。第一个扩展是 3D 姿势（`neolab-pose-ext`，独立仓库）。

## 目录与 manifest

两级落点同预设技能一条规则：**数据根先命中者胜**，`/studio/ext/list` 报来源目录明账。
每个扩展根放一份 `manifest.json`：

```json
{
  "id": "pose",                       // ^[a-z][a-z0-9-]{1,31}$，与目录名一致
  "name": "3D 姿势", "version": "1.0.0",
  "api": "1",                          // __NEO_EXT__ 版本握手，不匹配显式拒（记错误账，不挂）
  "host": "host/index.js",             // 可选：ESM 模块，默认导出 { apply(api) }
  "tools": "host/tools.js",            // 可选：默认导出 AgentTool[]
  "page": { "module": "web/page.js", "title": "3D 姿势", "icon": "pose",
            "section": "create", "css": ["web/page.css"], "deep": "" },  // 可选
  "static": [{ "prefix": "/foo-static", "root": "assets" }]  // 可选；root 扩展相对，或 "data:<rel>" 指数据根
}
```

校验全显式：manifest 坏 / id 非法 / 与目录名不一致 / 入口文件缺 / `api` 不匹配 →
记一条 per-ext 错误（`/studio/ext/list` 与日志可见），该扩展不挂，**宿主照常起**。

## 宿主编写面 `apply(api)`

扩展不裸摸 Fastify —— 加载器持稳定分发路由，扩展只交 handler 表，重载 = 换表：

| 面 | 语义 |
| --- | --- |
| `api.http.get/post(path, handler)` | 分发位按 `method + path` 记账；listen 前挂真路由，listen 后挂兜底分发位（notFound 链里精确匹配，撞内置路由时内置优先） |
| `api.fallback(fn)` | 兜底链一环（SPA 之前问）；`fn(req, reply) => boolean`，true = 接走 |
| `api.paths` | `dataDir / galleryDir / pluginsDir / extDir(id) / installRoot / logsDir / configsDir / inputRoot / outRoot / cacheDir`（全函数，返回字符串）—— 扩展不 import studio 内部 |
| `api.config` | 当前设置快照（读侧） |
| `api.engine()` | 引擎缝（未就绪给 null） |
| `api.effect(fn)` | 清理函数登记：**收账时反序跑**；漏登记的清理随旧模块实例残留（ESM 缓存破不了引用） |
| `api.log` | `info / warn / error`，**一律英文**（仓库日志口径） |

表没了显式回 `ext_not_loaded`（503，挂了没挂上）/ `ext_removed`（410，卸了）；
in-flight 请求照旧表跑完（handler 引用在分发时已捕获）。

## 热重载（不重启）

- `POST /studio/ext/reload`，体 `{id?}`（空 = 全量重扫）：按 `id` + 内容指纹
  （manifest 与入口文件 mtime/size）diff → 新增挂载 / 变更换账（ESM 重 import 带
  `?gen=` 破缓存）/ 移除收账。per-ext 错误记账，不带崩别的扩展与宿主。
- 设置键 `ext_watch`（缺省 false）：开 = `fs.watch` 两级目录防抖（500ms）自动 reload。
- 设置键 `plugins_dir`：扩展根位置，**改了要重启**（进 RESTART_KEYS）。
- web 侧页热更新 = 浏览器刷新一发：模块 no-store 伺服 + `?gen=` 参数，重拉即新代码。

## Web 侧

- `window.__NEO_EXT__`（version "1"）：`el / toast / t / tf / engine / onPageLeave /
  icon / setIconLabel / createLibraryModal / handoff{set,take,peek,clear} / i18n{add}`。
  扩展仓库 vendored 一份 `ext-api.d.ts` 做类型。
- 动态页：开机拉 `/studio/ext/pages`（解析后的 module URL 与 css 列表），渲染器 =
  注入 css link → `import(url)` → 调默认导出 `{ render(host, ctx) }`；失败显式
  `ext_page_failed` errbox，不空白页。首页卡与页名门走注册表覆盖层（静态表不动）。
- i18n：中文原文作 key；扩展字符串缺译回落中文，EN 覆盖经 `i18n.add(enDict)` 供给
  （studio 字典不养扩展段）。
- 交接：命名槽总线（`handoff.set("pose", …)`，TTL 5 分钟，取一次就没）——
  扩展与 studio 页写读同一槽，互不 import。

## Agent 工具

`manifest.tools` 指向的模块默认导出 `AgentTool[]`；撞内置 / 撞别扩展的名字**拒那一条**
（显式 warn + 错误账），其余照挂。扩展工具走同一调用路径（`listAgentTools()`），
审计与 `agent_writes` / `agent_shell` 闸口径自动继承（工具内自调 `requireWrites`）。

## 信任模型（ComfyUI 同款，不静默）

扩展**进程内执行** = 装谁的代码谁负责；不做沙箱。agent 写闸与审计照旧（同一调用路径）。
随包副本 `<安装目录>/plugins/` 与数据根 `<数据根>/plugins/` 两级，装 = clone / 复制进目录。

## 画布节点（v1.1 加面）

manifest 可选一段 `"canvas": { "module": "canvas/nodes.js" }`：节点登记模块（ESM，默认导出登记数组），
描述符与页同一枚回包（`/studio/ext/pages` 的 `canvas` 字段）；模块文件走现成的 `/ext/<id>/*` 伺服。
**后端零改动** —— `canvas_store` 的 `_clean_node` 本来就不拦 type，认不出的 type 读盘原样保留。

登记条目形状（撞内置 / 撞别扩展的 type 拒那一条，同工具撞名口径）：

```js
export default [{
  type: "pose-ref",          // ^[a-z][a-z0-9-]{1,31}$
  title: "姿势参考", w: 340, h: 240,
  css: "fallback",
  body: "custom",            // 或复用 text/image/video/gen/edit…（静态面）
  bar: "media",              // 附加操作栏多一枚取素材
  menu: true, group: "image",// 进「加节点」菜单
  render(node, hooks) { … }, // body="custom" 必填：纯 DOM 卡面渲染
  run(node, hooks) { … },    // 可选运行腿：附加栏运行钮按下去走它
}]
```

web 侧覆盖层（与 registry / home 同一手法，静态表不动）：
- `lib/canvas-store.ts`：`EXT_NODE_TYPES` 覆盖表；`faceFor` / `menuRows()` / 建节点默认框读合成结果；
  卸载扩展后认不出的 type 回落正文面 + 一行说明（现成降级路，不空屏）。
- `views/canvas/nodes.ts`：`body === "custom"` 分派到登记的 `render`；带 `run` 的扩展节点
  附加栏多一枚运行钮（文案扩展自己给，缺省「运行」），按下去走页面的 `runCustom`。
- `views/canvas/page.ts`：菜单读 `menuRows()`（静态 + 覆盖合成）；`runCustom` 接运行腿，
  失败原样上屏。**v1 运行态由扩展自己管**（不进 GenRunState 那本账——那本是作业口径）。
- `main.ts` 开机拉 `canvas` 描述符 → `import(?gen=)` → 登记；登记落在画布页开着时重发一次当前页。

热更新与页同一口径：reload 换模块（`?gen=` 破缓存）+ 浏览器刷新生效。

## 路由面

| 路由 | 语义 |
| --- | --- |
| `GET /studio/ext/list` | 账目面：id / name / version / 来源目录 / 加载代 / 工具与页数 / 错误账 |
| `GET /studio/ext/pages` | 页描述符（web 开机拉） |
| `POST /studio/ext/reload` | 热重载（体 `{id?}`） |
| `GET /ext/<id>/*` | 扩展目录文件伺服（页模块与 css；no-store，越界 / 缺件显式错误） |