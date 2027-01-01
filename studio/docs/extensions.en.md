# Extension mechanism (drop-in extensions, same as ComfyUI)

> **English** (this document) · **中文**: [extensions.md](extensions.md)

> **Mirror convention**: this file is the English mirror of [`extensions.md`](extensions.md) (Chinese,
> the source of truth). When the Chinese document changes, update this mirror in the same commit.

An extension = a directory, installed into `<data root>/plugins/<id>/` (bundled fallback
`<install dir>/plugins/<id>/`), hot-reloaded and mounted, **no host restart**. The first extension is
3D pose (`neolab-pose-ext`, a separate repo).

## Directory and manifest

The two locations follow the same rule as preset skills: **whichever of the data root hits first
wins**; `/studio/ext/list` reports the source directory as an explicit ledger. Each extension root
carries one `manifest.json`:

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

Validation is all explicit: bad manifest / illegal id / mismatch with the directory name / missing
entry file / mismatched `api` → one per-ext error is recorded (visible in `/studio/ext/list` and the
logs), that extension is not mounted, and **the host starts as usual**.

## Host authoring surface `apply(api)`

Extensions do not touch Fastify directly — the loader holds the stable dispatch routes, extensions only
hand over a handler table, and a reload = swapping the table:

| Surface | Semantics |
| --- | --- |
| `api.http.get/post(path, handler)` | Dispatch slots are ledgered by `method + path`; before listen, real routes are mounted; after listen, fallback dispatch slots are mounted (exact match in the notFound chain; when colliding with a built-in route, the built-in wins) |
| `api.fallback(fn)` | A link in the fallback chain (asked before the SPA); `fn(req, reply) => boolean`, true = take it over |
| `api.paths` | `dataDir / galleryDir / pluginsDir / extDir(id) / installRoot / logsDir / configsDir / inputRoot / outRoot / cacheDir` (all functions, returning strings) — extensions do not import studio internals |
| `api.config` | Current settings snapshot (read side) |
| `api.engine()` | Engine seam (null when not ready) |
| `api.effect(fn)` | Cleanup-function registry: **run in reverse order at collection time**; an unregistered cleanup lingers with the old module instance (the ESM cache cannot break the reference) |
| `api.log` | `info / warn / error`, **all in English** (the repo's log criterion) |

When the table is gone, explicit `ext_not_loaded` (503, mounted but not loaded) / `ext_removed` (410,
removed); in-flight requests finish on the old table (handler references were already captured at
dispatch time).

## Hot reload (no restart)

- `POST /studio/ext/reload`, body `{id?}` (empty = full rescan): diff by `id` + content fingerprint
  (manifest and entry-file mtime/size) → newly added are mounted / changed ones swap their ledger
  (ESM re-import with `?gen=` to break the cache) / removed ones are collected. Per-ext errors are
  ledgered without crashing other extensions or the host.
- Setting key `ext_watch` (default false): on = `fs.watch` on both directory levels with debounce
  (500ms) auto-reloading.
- Setting key `plugins_dir`: the extension root location, **changing it requires a restart** (it is in
  RESTART_KEYS).
- Web-side page hot update = one browser refresh: modules served no-store + the `?gen=` parameter; a
  re-fetch is new code.

## Web side

- `window.__NEO_EXT__` (version "1"): `el / toast / t / tf / engine / onPageLeave / icon /
  setIconLabel / createLibraryModal / handoff{set,take,peek,clear} / i18n{add}`. The extension repo
  vendors a copy of `ext-api.d.ts` for types.
- Dynamic pages: at startup it fetches `/studio/ext/pages` (the parsed module URL and css list); the
  renderer = inject css link → `import(url)` → call the default export `{ render(host, ctx) }`; on
  failure an explicit `ext_page_failed` errbox, not a blank page. The home card and the page-name gate
  go through the registry overlay (the static table is untouched).
- i18n: the Chinese original text is the key; extension strings lacking a translation fall back to
  Chinese, and EN coverage is supplied via `i18n.add(enDict)` (the studio dictionary does not carry
  extension sections).
- Handoff: named-slot bus (`handoff.set("pose", …)`, TTL 5 minutes, gone after one take) — the
  extension and the studio page write and read the same slot without importing each other.

## Agent tools

The module pointed to by `manifest.tools` default-exports `AgentTool[]`; a name colliding with a
built-in or another extension's **rejects that one entry** (explicit warn + error ledger), the rest are
mounted as usual. Extension tools go through the same call path (`listAgentTools()`), and the audit and
`agent_writes` / `agent_shell` gate criteria are inherited automatically (tools call `requireWrites`
themselves internally).

## Trust model (same as ComfyUI, not silent)

Extensions **execute in-process** = whoever's code you install, you own; no sandbox. The agent write
gate and audit stay as before (same call path). The bundled copy `<install dir>/plugins/` and the data
root `<data root>/plugins/` are two levels; installing = clone / copy into the directory.

## Canvas nodes (v1.1 added surface)

The manifest may optionally carry a `"canvas": { "module": "canvas/nodes.js" }` section: the node
registration module (ESM, default-exports a registration array); the descriptor travels in the same
response as pages (the `canvas` field of `/studio/ext/pages`); the module file is served by the existing
`/ext/<id>/*` route. **Zero backend changes** — `canvas_store`'s `_clean_node` never filtered by type
to begin with; unrecognized types are preserved verbatim when read from disk.

Registration entry shape (a type colliding with a built-in or another extension rejects that one
entry, same criterion as tool name collisions):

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

Web-side overlay (same technique as registry / home; the static table is untouched):

- `lib/canvas-store.ts`: the `EXT_NODE_TYPES` override table; `faceFor` / `menuRows()` / node-creation
  default boxes read the merged result; after an extension is unloaded, an unrecognized type falls back
  to the body face + one explanatory line (an existing degradation path, not an empty screen).
- `views/canvas/nodes.ts`: `body === "custom"` dispatches to the registered `render`; extension nodes
  with `run` add a run button to the extra bar (the extension supplies its own text, default "Run");
  pressing it goes to the page's `runCustom`.
- `views/canvas/page.ts`: the menu reads `menuRows()` (static + override merged); `runCustom` takes the
  run leg, and failures display verbatim. **In v1 the run state is managed by the extension itself**
  (it does not enter the GenRunState ledger — that ledger is for job semantics).
- `main.ts` fetches the `canvas` descriptors at startup → `import(?gen=)` → registers; if the canvas
  page is open at registration time, the current page is re-sent once.

Hot updates follow the same criterion as pages: reload swaps the module (`?gen=` breaks the cache) +
a browser refresh takes effect.

## Route surface

| Route | Semantics |
| --- | --- |
| `GET /studio/ext/list` | Ledger surface: id / name / version / source directory / load generation / tool and page counts / error ledger |
| `GET /studio/ext/pages` | Page descriptors (fetched by web at startup) |
| `POST /studio/ext/reload` | Hot reload (body `{id?}`) |
| `GET /ext/<id>/*` | Extension-directory file serving (page modules and css; no-store, out-of-bounds / missing components are explicit errors) |