/**
 * M17 取件 hub 判据（P1）：缺口补齐的取件动作与进度话术（纯逻辑 + 页面契约）。
 *
 * 钉的是 `web/src/lib/model-hub.ts`（判据层）+ `web/src/views/models.ts` 与 `web/src/engine.ts` 的接线：
 *   1) 轮询只跟活儿走：running / queued 才轮，落定就停表（挂在页面上空转是白打本机接口）；
 *   2) 进度话术：百分比 / 字节 / 速度 / 剩余 —— 速度算不出要说「估算中」，不给假 mm:ss；
 *   3) 行上的动作与后端状态逐一对得上：正在下载 / 已排队 / 已就位都不摆可点钮
 *      （摆出来就是骗人排第二发），暂停与中断给「续传」；
 *   4) 整仓浏览条目（清单 `path` 为空）给「挑文件」，不给会 404 的直链；
 *   5) 挑文件只让点「引擎认得的那个名字」（落名写歪 = 文件躺在盘上而引擎看不见）；
 *   6) 写侧全走 /studio/models/hub/*，前端不自己拼下载地址。
 * 跑法：npm run test:js
 */
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import {
  HUB_STATES,
  POLL_MS,
  browseRepoOf,
  bytesText,
  downloadOf,
  etaText,
  fetchPlan,
  hubSummary,
  isBrowseOnly,
  percentOf,
  pickSourceId,
  pickableFiles,
  progressLine,
  shouldPoll,
  speedText,
  stateText,
} from "../../.tmp-m7/lib/model-hub.js";

let n = 0;
const ok = (label, fn) => { fn(); n += 1; console.log(`  ok  ${label}`); };
const srcOf = (rel) => readFileSync(fileURLToPath(new URL(rel, import.meta.url)), "utf8");

const dl = (over) => ({
  item_id: "krea2/vae", source: "modelscope", repo: "Comfy-Org/Krea-2",
  path: "vae/qwen_image_vae.safetensors", filename: "qwen_image_vae.safetensors",
  category: "vae", dest_rel: "vae/qwen_image_vae.safetensors",
  total: 1000, done: 250, speed: 125, state: "running",
  error: "", code: "", note: "", started: 0, updated: 0, pct: 25, eta_s: 6,
  ...over,
});
const stateOf = (over) => ({
  success: true, model_root: "F:/models",
  settings: { source: "modelscope", hf_endpoint: "https://huggingface.co", hf_token: "",
              ms_token: "", timeout_total: 3600, sock_read: 180 },
  sources: ["modelscope", "huggingface"], active: null, queue: [], history: [],
  ...over,
});
const gapItem = (over) => ({
  id: "krea2/vae", family: "krea2", role: "vae", kind: "vae", group: "core", required: true,
  category: "vae", files: ["qwen_image_vae.safetensors"], alt_files: ["Krea2-HD-vae.safetensors"],
  size_gb: 0.25, vram_gb: 1, note: "", present: false, found: null, engine_family_ready: true,
  sources: [{ source: "modelscope", repo: "Comfy-Org/Krea-2", path: "vae/qwen_image_vae.safetensors" },
            { source: "huggingface", repo: "Comfy-Org/Krea-2", path: "vae/qwen_image_vae.safetensors" }],
  ...over,
});
const BROWSE_ITEM = gapItem({
  id: "qwen21/dit", role: "dit", kind: "main", category: "diffusion_models/QwenImage2.1",
  files: ["qwen_image_2.1_int8_convrot.safetensors"], alt_files: ["qwen_image_2.1_bf16.safetensors"],
  sources: [{ source: "modelscope", repo: "Comfy-Org/Qwen-Image_ComfyUI", path: "" },
            { source: "huggingface", repo: "Comfy-Org/Qwen-Image_ComfyUI", path: "" }],
});

console.log("m17-model-hub");

/* ---------- 1. 轮询节奏：只跟活儿走 ---------- */
ok("POLL_MS 是秒级（13 GB 的下载不需要 100ms 刷一次）", () => {
  assert.ok(POLL_MS >= 500 && POLL_MS <= 2000, `${POLL_MS}`);
});
ok("running / queued 才轮，落定与空快照停表", () => {
  assert.equal(shouldPoll(stateOf({ active: dl({ state: "running" }) })), true);
  assert.equal(shouldPoll(stateOf({ active: dl({ state: "queued" }) })), true);
  assert.equal(shouldPoll(stateOf({ active: dl({ state: "done" }) })), false);
  assert.equal(shouldPoll(stateOf({ active: dl({ state: "paused" }) })), false);
  assert.equal(shouldPoll(stateOf({ active: dl({ state: "error" }) })), false);
  assert.equal(shouldPoll(stateOf({ active: dl({ state: "done" }), queue: [dl({ state: "queued" })] })), true,
    "当前条落定、队列里还有活儿 → 继续轮（接力要看）");
  assert.equal(shouldPoll(null), false);
  assert.equal(shouldPoll(stateOf({})), false);
  assert.deepEqual(HUB_STATES, ["queued", "running", "verifying", "paused", "done", "error", "cancelled"]);
});

/* ---------- 2. 进度话术 ---------- */
ok("百分比吃 pct，缺了按字节算，总长 0 不装 100%", () => {
  assert.equal(percentOf(dl({ pct: 42 })), 42);
  assert.equal(percentOf(dl({ pct: 0, done: 500, total: 1000 })), 50);
  assert.equal(percentOf(dl({ state: "done", pct: 0, done: 7, total: 1000 })), 100);
  assert.equal(percentOf(dl({ pct: 0, total: 0, done: 0 })), 0);
  assert.equal(percentOf(null), 0);
});
ok("字节按 GB / MB 说人话，0 与负数给 '-'", () => {
  assert.equal(bytesText(0), "-");
  assert.equal(bytesText(-5), "-");
  assert.equal(bytesText(300 * 1024 * 1024), "300 MB");
  assert.equal(bytesText(13.5 * 1024 ** 3), "13.5 GB");
  assert.equal(bytesText(0.25 * 1024 ** 3), "256 MB");
  assert.equal(bytesText(640 * 1024 ** 2), "640 MB");
});
ok("速度算不出就明说算不出", () => {
  assert.equal(speedText(dl({ speed: 0 })), "-");
  assert.equal(speedText(null), "-");
  assert.match(speedText(dl({ speed: 1024 * 1024 })), /^1 MB\/秒$/);
});
ok("剩余时间是 mm:ss，速度没了落「估算中」", () => {
  assert.equal(etaText(dl({ eta_s: 65 })), "01:05");
  assert.match(etaText(dl({ eta_s: 7325 })), /小时/);
  assert.match(etaText(dl({ eta_s: null })), /估算中|estimating/);
  assert.match(etaText(dl({ eta_s: undefined })), /估算中|estimating/);
});
ok("状态话术：认得的说人话，认不出原样给（后端加状态时界面不瞎编）", () => {
  assert.match(stateText("running"), /下载中|Downloading/);
  assert.match(stateText("weird_new_state"), /weird_new_state/);
});

/* ---------- 3. 行上的动作与后端状态对齐 ---------- */
ok("downloadOf：当前条与队列里的那条都算「有它的活儿」", () => {
  const st = stateOf({ active: dl({ state: "running" }), queue: [dl({ item_id: "krea2/te", state: "queued" })] });
  assert.equal(downloadOf(st, "krea2/vae").state, "running");
  assert.equal(downloadOf(st, "krea2/te").state, "queued");
  assert.equal(downloadOf(st, "z_image/vae"), null);
  assert.equal(downloadOf(null, "krea2/vae"), null);
});
ok("没活儿：精确条目给「取件」，整仓浏览给「挑文件」", () => {
  const exact = fetchPlan(gapItem({}), stateOf({}));
  assert.deepEqual([exact.kind, exact.actionable], ["fetch", true], exact);
  const browse = fetchPlan(BROWSE_ITEM, stateOf({}));
  assert.deepEqual([browse.kind, browse.actionable], ["browse", true], browse);
});
ok("在跑 / 排队 / 已就位不摆可点钮（摆了就是骗人排第二发）", () => {
  for (const [state, want] of [["running", "running"], ["queued", "queued"], ["done", "installed"]]) {
    const plan = fetchPlan(gapItem({}), stateOf({ active: dl({ state }) }));
    assert.deepEqual([plan.kind, plan.actionable], [want, false], `${state}: ${plan}`);
  }
});
ok("暂停与中断给「续传」，取消后回到「取件」", () => {
  assert.equal(fetchPlan(gapItem({}), stateOf({ active: dl({ state: "paused" }) })).kind, "resume");
  assert.equal(fetchPlan(gapItem({}), stateOf({ active: dl({ state: "error" }) })).kind, "resume");
  assert.equal(fetchPlan(gapItem({}), stateOf({ active: dl({ state: "cancelled" }) })).kind, "fetch",
    "取消清断点：再按就是从头下");
  assert.equal(fetchPlan(BROWSE_ITEM, stateOf({ active: dl({ item_id: "qwen21/dit", state: "paused" }) })).kind,
    "resume", "整仓浏览条目的续传照给（断点在盘上）");
});

/* ---------- 4. 整仓浏览与源选择 ---------- */
ok("isBrowseOnly / browseRepoOf：清单只认到仓库的那几条", () => {
  assert.equal(isBrowseOnly(BROWSE_ITEM), true);
  assert.equal(isBrowseOnly(gapItem({})), false);
  assert.equal(browseRepoOf(BROWSE_ITEM).repo, "Comfy-Org/Qwen-Image_ComfyUI");
  assert.equal(browseRepoOf(gapItem({ sources: [] })), null);
});
ok("源选择与后端同口径：默认源优先，没有落清单第一条", () => {
  assert.equal(pickSourceId(gapItem({}), "modelscope"), "modelscope");
  assert.equal(pickSourceId(gapItem({}), "huggingface"), "huggingface");
  const onlyMs = gapItem({ sources: [{ source: "modelscope", repo: "Comfy-Org/Krea-2", path: "vae/a.safetensors" }] });
  assert.equal(pickSourceId(onlyMs, "huggingface"), "modelscope");
  assert.equal(pickSourceId(onlyMs, "civitai"), "modelscope");
  assert.equal(pickSourceId(gapItem({ sources: [] }), ""), "");
});
ok("挑文件只出「引擎认得的那个名字」，一个都不认时才回全表", () => {
  const files = [
    { path: "split_files/diffusion_models/qwen_image_2.1_int8_convrot.safetensors", size: 19e9, size_gb: 19,
      filename: "qwen_image_2.1_int8_convrot.safetensors", category: "diffusion_models", item_id: "" },
    { path: "split_files/diffusion_models/qwen_image_bf16.safetensors", size: 38e9, size_gb: 38,
      filename: "qwen_image_bf16.safetensors", category: "diffusion_models", item_id: "" },
  ];
  const hit = pickableFiles(BROWSE_ITEM, files);
  assert.equal(hit.length, 1, hit.map((f) => f.filename).join(" / "));
  assert.equal(hit[0].filename, "qwen_image_2.1_int8_convrot.safetensors");
  const none = pickableFiles(gapItem({ files: ["nope.safetensors"], alt_files: [] }), files);
  assert.equal(none.length, files.length, "名字全对不上时给全表（由后端逐条显式拒，不在这里静默丢）");
});

/* ---------- 5. 进度条与汇总 ---------- */
ok("进度一句话带文件名 / 状态 / 已下与总长 / 剩余", () => {
  const line = progressLine(dl({ state: "running", done: 250, total: 1000, speed: 125 }));
  assert.match(line, /qwen_image_vae\.safetensors/, line);
  assert.match(line, /下载中|Downloading/, line);
  assert.match(line, /剩|left/, line);
  assert.match(progressLine(dl({ state: "done" })), /落位|place/);
  assert.match(progressLine(dl({ state: "paused" })), /断点|resume/);
});
ok("汇总：队列条数 + 本次已补；快照读不到要明说", () => {
  assert.match(hubSummary(stateOf({ queue: [dl({ state: "queued" }), dl({ item_id: "x/y", state: "queued" })] })),
    /队列 2 条|2 in queue/);
  assert.match(hubSummary(stateOf({ history: [{ item_id: "krea2/vae", rel: "vae/a.safetensors", size: 1, at: 0 }] })),
    /已补 1 项|1 items filled/);
  assert.match(hubSummary(stateOf({})), /无排队|nothing queued/);
  assert.match(hubSummary(null), /取件状态读不到|unavailable/);
});

/* ---------- 6. 页面与接口契约 ---------- */
const VIEW = srcOf("../../src/views/models.ts");
const API = srcOf("../../src/engine.ts");
const LIB = srcOf("../../src/lib/model-hub.ts");

ok("补齐视图接上 hub 五条路由（读侧 GET，写侧 POST）", () => {
  for (const route of ["/studio/models/hub/state", "/studio/models/hub/start",
                       "/studio/models/hub/pause", "/studio/models/hub/cancel",
                       "/studio/models/hub/files"]) {
    assert.ok(API.includes(`"${route}"`), `engine.ts 缺 ${route}`);
  }
  assert.ok(VIEW.includes("engine.modelHubState()") && VIEW.includes("engine.modelHubStart("),
            "补齐视图没接进度读侧 / 写侧");
});
ok("轮询有停表口径：换页 / 列表视图 / 落定都清 timer", () => {
  assert.ok(VIEW.includes("function stopHubPoll"), "没有 stopHubPoll 就是把进度轮询挂在所有页上");
  const calls = VIEW.split("stopHubPoll()").length - 1;
  assert.ok(calls >= 3, `stopHubPoll 要出现在换页 / 列表视图 / 落定三处（现在 ${calls - 1} 处调用）`);
  assert.ok(VIEW.includes("shouldPoll(hubState)"), "轮询起点不看 shouldPoll 就会空转");
});
ok("整仓浏览条目不摆直链：空 path 落仓库页 + 挑文件口", () => {
  assert.ok(VIEW.includes("repoBrowseUrl(s)") && VIEW.includes("isRepoBrowse(s)"),
            "缺口行的双源链接仍按「空 path 落仓库页」口径");
  assert.ok(VIEW.includes("openFilePicker") && VIEW.includes("engine.modelHubFiles("),
            "整仓浏览条目没给挑文件口");
  assert.ok(VIEW.includes("itemPickable"), "挑文件要按「引擎认得的名字」挡（落名写歪引擎看不见）");
});
ok("起件只带条目 id，前端不自己拼下载地址", () => {
  const starts = VIEW.match(/engine\.modelHubStart\(\{[\s\S]*?\}\)/g) ?? [];
  assert.ok(starts.length >= 2, `缺口行与进度面板都要能起（现在 ${starts.length} 处）`);
  for (const call of starts) {
    assert.ok(/item_id/.test(call), `起件没带 item_id：${call}`);
    assert.ok(!/https?:\/\//.test(call), `起件里不许出现 URL（地址由后端按清单构造）：${call}`);
  }
});
ok("断点话术摆在判据层（暂停留断点 / 落位原子改名）", () => {
  assert.ok(LIB.includes("断点保留，可续传") && LIB.includes("已原子落位"),
            "落位与断点的话术要在判据层，不是散在视图里");
  assert.ok(VIEW.includes("取消这一条") && VIEW.includes("清队列"), "取消分「这一条」与「清队列」两发");
});
ok("取件设置一行：默认源 + HF 镜像端点，写侧走 hub/settings", () => {
  assert.ok(VIEW.includes("function hubSettings") && VIEW.includes("engine.modelHubSettings("),
            "没有设置行就是逼用户去改环境变量");
  assert.ok(VIEW.includes("if (!shouldPoll(hubState)) rows.push(hubSettings())"),
            "有活儿时不收设置行：轮询重画会清掉正在敲的端点");
});
ok("Token 格是只写口：密码型、不回显、只发敲了的那一发", () => {
  const row = (VIEW.split("function hubSettings(")[1] ?? "").split("function ")[0];
  assert.ok(/type: "password"/.test(row), "Token 格不是密码型：屏幕录制与肩上看一眼就走了");
  assert.ok(/autocomplete: "off"/.test(row), "Token 格要关自动填充（别让浏览器替我记凭证）");
  assert.ok(!/textInput\(settings\?\.(hf_token|ms_token)/.test(row),
            "格子不灌回显值：面板每 ~1s 重画，明文进 DOM 就是进 devtools");
  assert.ok(/if \(hfCell\[1\]\.value\.trim\(\)\) patch\.hf_token/.test(row)
            && /if \(msCell\[1\]\.value\.trim\(\)\) patch\.ms_token/.test(row),
            "只发敲了的那一发：留空保存不许连带清凭证（清除走显式空串）");
  assert.ok(/hf_token: "", ms_token: ""/.test(row), "清除那一发显式发空串");
  assert.ok((row.match(/tokenCell\("/g) ?? []).length === 2,
            "Token 格只建一次：重建的话保存就读到空值（上一轮踩过这坑）");
  assert.ok(/hf_token_set: boolean; ms_token_set: boolean;/.test(API),
            "读侧形状是 *_set —— 后端 public_settings 抹了值，面板只看填过没有");
});

console.log(`m17-model-hub: ${n} passed`);