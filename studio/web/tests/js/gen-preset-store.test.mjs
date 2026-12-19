/**
 * 生成预设库读侧判据（lib/preset-store.ts，注入 api，不碰 DOM）：
 *   1) 缓存口径照 home-preset：一次读取缓存一发，保存 / 删除后作废重读；
 *   2) 读失败不把人钉在空表上（撤掉这一发，下一次重读）；
 *   3) 行摘要 = 名字（关键信息自带）；页过滤与家族闸门各自判。
 * 跑法：npm run test:js
 */
import assert from "node:assert/strict";
import {
  clearGenPresetCache, deleteGenPreset, genPresetFits, presetRowOf,
  presetsOfPage, readGenPresets, saveGenPreset,
} from "../../.tmp-m7/lib/preset-store.js";

let n = 0;
const ok = async (label, fn) => { await fn(); n += 1; console.log(`  ok  ${label}`); };

const rows = [
  { id: "a_1", name: "夜间人像", page: "image", seed: { family: "qwen21", steps: 30, quant: "int8" }, prompt: "", created_ms: 1 },
  { id: "b_2", name: "出片段", page: "video", seed: { family: "moss", fps: 24 }, prompt: "", created_ms: 2 },
  { id: "c_3", name: "无家族", page: "image", seed: { steps: 8 }, prompt: "", created_ms: 3 },
];

function makeApi(over = {}) {
  const state = { calls: 0, saves: [], deletes: [] };
  const api = {
    genPresets: async () => {
      state.calls += 1;
      if (over.failRead) throw new Error("offline");
      return { presets: over.rows ?? rows };
    },
    genPresetSave: async (payload) => { state.saves.push(payload); return { success: true, preset: { id: "new_9", ...payload } }; },
    genPresetDelete: async (id) => { state.deletes.push(id); return { success: true, ok: true }; },
  };
  return { api, state };
}

async function main() {
  clearGenPresetCache();

  await ok("缓存：连读三发只打一发请求", async () => {
    clearGenPresetCache();
    const { api, state } = makeApi();
    await readGenPresets(api); await readGenPresets(api); await readGenPresets(api);
    assert.equal(state.calls, 1);
  });

  await ok("读失败：回空表且缓存撤掉，下一次重读", async () => {
    clearGenPresetCache();
    const { api, state } = makeApi({ failRead: true });
    assert.deepEqual(await readGenPresets(api), []);
    assert.equal(state.calls, 1);
    const good = makeApi();
    assert.equal((await readGenPresets(good.api)).length, 3);
    assert.equal(good.state.calls, 1);
  });

  await ok("保存 / 删除后作废缓存：下一次读重打请求", async () => {
    clearGenPresetCache();
    const { api, state } = makeApi();
    await readGenPresets(api);
    await saveGenPreset(api, { name: "新", page: "image", seed: { family: "qwen21" } });
    assert.equal(state.saves.length, 1);
    await readGenPresets(api);
    assert.equal(state.calls, 2);
    await deleteGenPreset(api, "a_1");
    assert.deepEqual(state.deletes, ["a_1"]);
    await readGenPresets(api);
    assert.equal(state.calls, 3);
  });

  await ok("页过滤与家族闸门：出图行只列出图；无家族的行吃得下", async () => {
    const image = presetsOfPage(rows, "image");
    assert.equal(image.length, 2);
    assert.ok(image.every((r) => r.page === "image"));
    assert.equal(genPresetFits(rows[0], ["qwen21"]), true);
    assert.equal(genPresetFits(rows[0], ["moss"]), false);
    assert.equal(genPresetFits(rows[2], ["moss"]), true);
  });

  await ok("行摘要：名字自带关键信息，不再拼 seedSummary（家族/码制不说两遍）", () => {
    const text = presetRowOf(rows[0]);
    assert.equal(text, "夜间人像");
    assert.equal(presetRowOf(rows[1]), "出片段");
  });

  console.log(`gen-preset-store: ${n} 项通过`);
}

main().catch((exc) => { console.error(exc); process.exit(1); });