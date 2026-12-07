/**
 * prompt-urls.ts — 提示词封面直链（M9f）。
 *
 * 单独一层的原因：判据要在 Node 里跑（web/tests/js/*.mjs 直接 import 纯逻辑层），
 * 而 engine.ts 在模块顶层读 `location.search` —— 纯逻辑层一旦 import 它，Node 里就是
 * `location is not defined`。这一份只拼字符串，不吃 DOM，token 由 engine 注入。
 *
 * 缓存口径照源端 `prompt-service.js:promptCoverUrl`：`v=` 吃列表里那份封面 mtime，
 * 文件只在重新设封面时变，换封面就换这一位（服务端 max-age=0 must-revalidate）。
 */

let token: string | null = null;

/** 握手 token 由 engine 注入：`<img src>` 发不出请求头，只能带在查询串上。 */
export function setPromptUrlToken(value: string | null): void {
  token = value;
}

export function promptUrlTokenQs(): string {
  return token ? `&neo_token=${encodeURIComponent(token)}` : "";
}

/** 提示词封面直链：sidecar 图（`/studio/prompts/cover`）。 */
export function promptCoverUrl(name: string, coverV = 0): string {
  const q = new URLSearchParams({ name: String(name || "") });
  if (coverV) q.set("v", String(coverV));
  return `/studio/prompts/cover?${q.toString()}${promptUrlTokenQs()}`;
}
