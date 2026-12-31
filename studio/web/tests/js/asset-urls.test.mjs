/**
 * asset-urls 判据：直链查询串恒一个 `?` —— token 折进 params，末位参数不被粘死。
 * 2026-12-31 桌面壳真机账：`q(...)` 与 `qs()` 各带一个 `?`，第二个 `?` 落进查询串，
 * `mode=file?neo_token=…` 让媒体路由 mode 校验不过 → 400 → 满屏破图。这一份钉住修后的口径：
 *   1) 带 token：恒一个 `?`；mode / id 原样；neo_token 在查询串里；空参数（w=0）不带；
 *   2) 不带 token：查询串里没有 neo_token；
 *   3) 配方直链同口径（recipeCoverUrl 的 size 位不被粘死）。
 * 跑法：npm run test:js
 */
import assert from "node:assert/strict";
import {
  setAssetUrlToken, assetUrl, recipeAssetUrl, recipeCoverUrl,
} from "../../.tmp-m7/lib/asset-urls.js";

function paramsOf(url) {
  return new URLSearchParams(url.slice(url.indexOf("?") + 1));
}

setAssetUrlToken("tk n");
const withToken = assetUrl("output/a b.png", "file");
assert.equal(withToken.split("?").length - 1, 1, `exactly one ?: ${withToken}`);
assert.equal(paramsOf(withToken).get("mode"), "file", "mode not glued to token");
assert.equal(paramsOf(withToken).get("id"), "output/a b.png");
assert.equal(paramsOf(withToken).get("neo_token"), "tk n");
assert.equal(paramsOf(withToken).get("w"), null, "empty params not carried");

setAssetUrlToken(null);
const noToken = assetUrl("output/x.png", "thumb", 320);
assert.equal(noToken.split("?").length - 1, 1);
assert.equal(paramsOf(noToken).get("neo_token"), null);
assert.equal(paramsOf(noToken).get("w"), "320");

setAssetUrlToken("tk");
const recipe = recipeAssetUrl("preset", "a.png");
assert.equal(recipe.split("?").length - 1, 1);
assert.equal(paramsOf(recipe).get("name"), "preset");
const cover = recipeCoverUrl("preset", "a.png", "samples");
assert.equal(cover.split("?").length - 1, 1);
assert.equal(paramsOf(cover).get("size"), "320", "size slot not glued");
assert.equal(paramsOf(cover).get("neo_token"), "tk");

console.log("asset-urls: ok (single ?, token folded, params intact)");