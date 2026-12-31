/**
 * asset-urls.ts — 素材/配方直链的纯逻辑层（与 prompt-urls.ts 同理由：判据要在 Node 里跑，
 * engine.ts 模块顶层吃 location，纯逻辑层一旦 import 它就是 `location is not defined`）。
 * token 由 engine 注入（setAssetUrlToken，与 setPromptUrlToken 同步改动）。
 *
 * 直链带 token 的口径：`<img src>` / EventSource 发不出请求头，token 只能走查询串。
 * 拼查询串只许一个 `?`：参数折进同一份 params（qWithToken），不得 `q(...)` 与 `qs()` 各带一个 `?`
 * —— 第二个 `?` 落进查询串会把末位参数与 neo_token 粘死（`mode=file?neo_token=…` →
 * 媒体路由 mode 校验不过 → 400 → 满屏破图，2026-12-31 桌面壳真机账）。
 */

let token: string | null = null;

/** 握手 token 由 engine 注入：浏览器直连时为空。 */
export function setAssetUrlToken(value: string | null): void {
  token = value;
}

type Params = Record<string, string | number | undefined>;

function q(params: Params): string {
  const sp = new URLSearchParams();
  for (const [k, v] of Object.entries(params)) {
    if (v !== undefined && v !== "") sp.set(k, String(v));
  }
  const s = sp.toString();
  return s ? `?${s}` : "";
}

/** token 折进参数：恒一个 `?`，参数不被粘死。 */
function qWithToken(params: Params): string {
  return q(token ? { ...params, neo_token: token } : params);
}

export type AssetMode = "thumb" | "file" | "text";

/** 素材直链：`mode` 必填（thumb / file / text），后端不给「默认是啥」留猜的机会。 */
export function assetUrl(id: string, mode: AssetMode, w = 0): string {
  return `/studio/media/asset${qWithToken({ id, mode, w: w || undefined })}`;
}

/** 配方素材直链（assets/ 里的那一份）。 */
export function recipeAssetUrl(name: string, file: string): string {
  return `/studio/recipes/asset${qWithToken({ name, file })}`;
}

/** 配方封面直链：thumbnail 认的是素材名（assets/ 优先，dir=samples 读示例结果）。 */
export function recipeCoverUrl(name: string, file: string, dir = ""): string {
  return `/studio/recipes/thumbnail${qWithToken({ name, file, dir, size: 320 })}`;
}