/**
 * 模型库判据（纯逻辑 + 页面契约）：默认视图 / 标签过滤 / 家族匹配 / 分组顺序 / 深链。
 *
 * 钉的是 lib/models-view.ts 那一层（取数与 DOM 在 views/models.ts，不进 Node）：
 *   1) 默认视图 = 主模型 = 全部 DiT 权重：`main` 由后端按引擎角色算，前端只认这一枚字段；
 *   2) 标签条一枚顶一个筛选维度（家族 / 角色 / 量化），计数照后端汇总；
 *   3) 家族匹配**只吃引擎签名**（2026-12-03 手动规则整层删除：目录 / 名称 / 单文件规则、
 *      「自动认家族」开关、`data/configs/model_families.json` 全退场）——
 *      签名认不出（含 `n/a`）一律落「未分类」，卡上给失败码；TAE / 放大器没有签名，
 *      从此不认家族，生成面板走家族出厂默认；
 *   4) 深链认不出落主模型，不空屏。
 *   5) LoRA 走同口径：只吃引擎 header 键签名（认不出不进候选，徽标钉判不出）。
 *   6) TE / VAE 走同口径：只吃引擎 header 形状签名（认不出不进候选），视频 / 音频由
 *      `vae_kind` 形状 kind 定分 —— 不靠文件名。
 *   7) 胶囊条与家族卡默认只摆相关的：未分类的家 / 码制形态 / #标签收进「更多标签」，
 *      引擎没验收过的大坨收起成一行（计数照旧进摘要），搜索词一写就自动展开。
 *   8) 缺口清单（引擎侧 catalog × 本机清单）：家族卡与模型行的缺口徽标、补齐视图（view=fill）
 *      的排序与双源 URL —— 必需缺才算阻塞，清单读不到要显式说，不装成没缺口。
 * 跑法：npm run test:js
 */
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import {
  ALL_TAG, CHIP_LIMIT, CORE_ROLES, FOLD_GROUP_LIMIT, MAIN_TAG, UNCLASSIFIED, buildTags, chipSplit, componentCandidates, componentFamilyOf, defaultQuantOf, engineVerified, familyMatch, failCodeLabel, foldGroups, groupOrder, inLoraScope,
  loraCandidates, loraFamilyOf, loraFamilySet, pickTag, quantOf, quantStageOfRow, QUANT_FORM_STAGE, relevantTag, rowsFor, sizeText, splitTags, summaryOf, tagId, vaeKindOf,
} from "../../.tmp-m7/lib/models-view.js";
import {
  autoFillGaps, familyGap, gapBadge, gapItemsOf, gapRowIndexes, gapUrl, isRepoBrowse, missingItems,
  presentItems, repoBrowseUrl, rowGapId, usable,
} from "../../.tmp-m7/lib/model-gaps.js";

let n = 0;
const ok = (label, fn) => { fn(); n += 1; console.log(`  ok  ${label}`); };
const srcOf = (rel) => readFileSync(fileURLToPath(new URL(rel, import.meta.url)), "utf8");

const row = (over) => ({
  name: "a.safetensors", path: "F:/models/a.safetensors", rel: "a.safetensors",
  dir: "", role: "dit", quant: "plain", size_gb: 1,
  engine_family: "unsupported(family_unsupported)",
  family: UNCLASSIFIED, display: UNCLASSIFIED, family_source: "none",
  fail_code: "family_unsupported",
  tags: [],
  // 主模型口径 = 引擎角色（role == dit）：目录规则里那个排除开关随规则层一起删了
  main: (over.role ?? "dit") === "dit",
  supported: false, ...over,
});

const MODELS = [
  row({ name: "krea2_turbo_nvfp4.safetensors", dir: "diffusion_models/Krea2",
        rel: "diffusion_models/Krea2/krea2_turbo_nvfp4.safetensors",
        quant: "nvfp4", size_gb: 6.5, engine_family: "krea2", family: "krea2",
        display: "krea2", family_source: "engine", fail_code: "", supported: true }),
  // 签名认不出 = 未分类：没有目录规则能把它归进「Ultra 家族」，也没有名称规则能给它安家
  row({ name: "ultra_v15_nvfp4.safetensors", dir: "diffusion_models/Krea2/NVFP4",
        rel: "diffusion_models/Krea2/NVFP4/ultra_v15_nvfp4.safetensors",
        quant: "nvfp4", size_gb: 12.4 }),
  row({ name: "wan22_i2v.safetensors", dir: "diffusion_models/WAN2.2",
        rel: "diffusion_models/WAN2.2/wan22_i2v.safetensors",
        quant: "int8", size_gb: 9.1 }),
  row({ name: "krea2_clip_l.safetensors", dir: "text_encoders", role: "te",
        rel: "text_encoders/krea2_clip_l.safetensors", quant: "fp8", size_gb: 4.2,
        engine_family: "krea2", family: "krea2", display: "krea2",
        family_source: "engine", fail_code: "", supported: true }),
  row({ name: "my_lora.safetensors", dir: "loras/krea2", role: "lora",
        rel: "loras/krea2/my_lora.safetensors", quant: "fp16", size_gb: 0.6,
        engine_family: "krea2", family: "krea2", display: "krea2",
        family_source: "engine", fail_code: "", supported: true }),
  row({ name: "vae.pt", dir: "vae", role: "vae", rel: "vae/vae.pt", size_gb: 0.25,
        engine_family: "n/a", fail_code: "" }),
];

const LIB = {
  success: true, model_root: "F:/models", engine_ready: true,
  models: MODELS,
  families: [
    { family: "krea2", display: "krea2", count: 3, main_count: 1, size_gb: 11.3,
      supported: true, verified_count: 3, sources: { engine: 3 }, fail_codes: {} },
    { family: UNCLASSIFIED, display: UNCLASSIFIED, count: 3, main_count: 2, size_gb: 21.75,
      supported: false, verified_count: 0, sources: { none: 3 },
      fail_codes: { family_unsupported: 2 } },
  ],
  roles: { dit: 3, te: 1, lora: 1, vae: 1 },
  quants: { nvfp4: 2, int8: 1, fp8: 1, fp16: 1, plain: 1 },
  quant_forms: { nvfp4: 2, int8_convrot: 0 },
  sources: { engine: 3, none: 3 },
  fail_codes: { family_unsupported: 2 },
  identified: 3,
  unrecognized: 3,
  engine_families: ["krea2", "minimax_h3"],
  main_count: 3,
  total: 6,
};

const tags = buildTags(LIB);
const tagOf = (id) => tags.find((x) => x.id === id);


/* ---------- 1. 默认视图：主模型 = 全部 DiT（TE / VAE / LoRA 不出现） ---------- */

ok("默认标签就是主模型", () => {
  assert.equal(tags[0].id, MAIN_TAG);
  assert.equal(pickTag(tags, undefined).id, MAIN_TAG);
  assert.equal(pickTag(tags, "没这一枚").id, MAIN_TAG, "深链认不出落主模型，不空屏");
  assert.equal(pickTag(tags, "").id, MAIN_TAG);
});

ok("默认视图只出主模型（全部 DiT）", () => {
  const shown = rowsFor(LIB, tagOf(MAIN_TAG));
  assert.deepEqual(shown.map((r) => r.name).sort(),
    ["krea2_turbo_nvfp4.safetensors", "ultra_v15_nvfp4.safetensors", "wan22_i2v.safetensors"]);
  assert.ok(shown.every((r) => r.role === "dit" && r.main), "主模型就是 DiT");
  assert.ok(!shown.some((r) => ["te", "vae", "lora"].includes(r.role)),
    "TE / VAE / LoRA 默认不出现");
});

ok("主模型口径只剩引擎角色这一条：认不出的 DiT 也在主模型里", () => {
  const shown = rowsFor(LIB, tagOf(MAIN_TAG));
  assert.ok(shown.some((r) => r.family === UNCLASSIFIED),
    "目录规则的排除开关随规则层删了：主模型 = 全部 DiT，认不出的那几发靠行上徽标说真相");
  assert.ok(shown.every((r) => r.main), "main 由后端按引擎角色算，前端不自带白名单");
});

ok("全部标签出全部", () => {
  assert.equal(rowsFor(LIB, tagOf(ALL_TAG)).length, LIB.total);
});

/* ---------- 2. 标签条：一枚顶一个维度，计数照后端汇总 ---------- */

ok("标签条把家族 / 角色 / 量化铺出来，用户 #标签随规则退场", () => {
  assert.equal(tagOf(tagId("family", "krea2")).n, 3);
  assert.equal(tagOf(tagId("role", "te")).n, 1);
  assert.equal(tagOf(tagId("quant", "nvfp4")).n, 2);
  assert.equal(tagOf(tagId("family", UNCLASSIFIED)).n, 3);
  assert.ok(!tags.some((x) => x.kind === "tag"),
    "#标签是手动规则的产物：规则层删了，胶囊里不再有自取标签");
});

ok("家族标签出这一家的全部角色", () => {
  const shown = rowsFor(LIB, tagOf(tagId("family", "krea2")));
  assert.equal(shown.length, 3);
  assert.deepEqual(shown.map((r) => r.role).sort(), ["dit", "lora", "te"]);
});

ok("角色 / 量化各自收窄（没有自取标签这一维了）", () => {
  assert.deepEqual(rowsFor(LIB, tagOf(tagId("role", "te"))).map((r) => r.name),
    ["krea2_clip_l.safetensors"]);
  assert.equal(rowsFor(LIB, tagOf(tagId("quant", "nvfp4"))).length, 2);
});

ok("家族深链叠在标签上：两条都收", () => {
  assert.equal(rowsFor(LIB, tagOf(ALL_TAG), "krea2").length, 3);
  assert.equal(rowsFor(LIB, tagOf(MAIN_TAG), "krea2").length, 1);
  assert.equal(rowsFor(LIB, tagOf(MAIN_TAG), "没这一家").length, 0,
    "没有的家族 = 空，不假装有东西");
});

ok("搜索词吃名字 / 目录 / 家族 / 量化", () => {
  assert.equal(rowsFor(LIB, tagOf(ALL_TAG), "", "nvfp4").length, 2);
  assert.equal(rowsFor(LIB, tagOf(ALL_TAG), "", "text_encoders").length, 1);
  assert.equal(rowsFor(LIB, tagOf(ALL_TAG), "", "WAN").length, 1);
  assert.equal(rowsFor(LIB, tagOf(ALL_TAG), "", "不存在的东西").length, 0);
});



/* ---------- 3. 分组与汇总 ---------- */

ok("分组顺序照后端汇总那一份，落单的排后", () => {
  const order = groupOrder(LIB, rowsFor(LIB, tagOf(ALL_TAG)));
  assert.deepEqual(order, ["krea2", UNCLASSIFIED],
    "家族只剩签名一条腿：规则归出来的家不再存在");
});

ok("家族卡段头的汇总点得到", () => {
  assert.equal(summaryOf(LIB, "krea2").supported, true);
  assert.equal(summaryOf(LIB, "krea2").verified_count, 3, "签名家整家都算验收");
  assert.equal(summaryOf(LIB, UNCLASSIFIED).supported, false);
  assert.equal(summaryOf(LIB, UNCLASSIFIED).verified_count, 0);
  assert.deepEqual(summaryOf(LIB, UNCLASSIFIED).fail_codes, { family_unsupported: 2 },
    "未分类那一家的失败码是它的说明：徽标要能说清是哪一类认不出");
  assert.equal(summaryOf(LIB, "没这一家"), null);
});

ok("体积写法：1GB 以上一位、小于 1GB 用 MB、零给短横", () => {
  assert.equal(sizeText(6.54), "6.5 GB");
  assert.equal(sizeText(0.253), "259 MB");
  assert.equal(sizeText(0), "-");
});

/* ---------- 3b. 验收口径：签名 = 验收，认不出 = 用不了 ---------- */

ok("签名认出来的整家都算验收：未分类一条都不算", () => {
  const krea = rowsFor(LIB, tagOf(tagId("family", "krea2")));
  assert.equal(krea.length, 3);
  assert.equal(krea.filter(engineVerified).length, 3,
    "DiT / TE / LoRA 三条都是引擎签名认进来的：整家算验收");
  assert.equal(rowsFor(LIB, tagOf(tagId("family", UNCLASSIFIED))).filter(engineVerified).length, 0,
    "未分类里一条都不许钉「已验收」");
  assert.ok(!engineVerified(row({ family: "krea2", engine_family: "krea2", supported: false })),
    "签名名对上但 manifest 没这一家（supported=false）：不算验收");
  assert.ok(!engineVerified(row({ family: UNCLASSIFIED, engine_family: "n/a", fail_code: "" })),
    "未分类不是家族");
  assert.ok(engineVerified(row({ family: "KREA2", engine_family: "krea2", supported: true })),
    "家族名大小写不吃口径：与后端同一条 lower 归一");
});

ok("失败码口径：`unsupported(code)` 拆出 code，`n/a` 不是失败码", () => {
  assert.equal(failCodeLabel("lora_family_unsupported"), "LoRA 签名零命中");
  assert.equal(failCodeLabel("family_unsupported"), "基模签名零命中");
  assert.equal(failCodeLabel("container_unreadable"), "容器读不动（K-quant 等码制）");
  assert.equal(failCodeLabel("brand_new_code"), "brand_new_code", "没登记的码原样上屏，不编一个说法");
});

/* ---------- 4. 家族匹配（composer 的「只看本家族」） ---------- */

ok("家族匹配只剩引擎签名这一条腿", () => {
  const dit = row({ engine_family: "minimax_h3", family: "minimax_h3",
                         family_source: "engine", display: "minimax_h3" });
  assert.ok(familyMatch(dit, "minimax_h3"));
  const tae = row({ role: "tae", engine_family: "n/a", fail_code: "" });
  assert.ok(!familyMatch(tae, "minimax_h3"),
    "TAE / 放大器没有签名：从此不认家族，生成面板走家族出厂默认");
  assert.ok(!familyMatch(row({ role: "te", engine_family: "unsupported(family_unsupported)" }), "minimax_h3"),
    "签名认不出的 TE 不算这一家（规则归家那条路已删）");
  assert.ok(!familyMatch(row({}), "minimax_h3"), "未分类不算这一家");
  assert.ok(familyMatch(row({}), ""), "空家族 = 不收窄");
});

ok("composer 里既没有家族词表也没有规则那一条腿", () => {
  const composer = srcOf("../../src/composer.ts");
  assert.ok(!composer.includes("FAMILY_WORDS"), "词表的家随规则层一起没了，composer 不写一份");
  assert.ok(composer.includes("familyMatch(r, fam)"), "只看本家族吃引擎签名");
  assert.ok(composer.includes("libraryRows(true)"), "候选吃共用缓存（lib/model-cache）：并发开几颗面板只打一发后端");
  assert.ok(!composer.includes("engine.modelsLibrary()"), "composer 不自己打 /studio/models（第二份缓存不许有）");
  assert.ok(!composer.includes('t("本机无候选'), "生成面板不铺「本机无候选 · 去配规则」那条引导（规则层已删）");
  assert.ok(composer.includes("PANEL_HIDDEN_ROLES")
    && !composer.includes("这一格没有签名可认"),
    "TAE / 放大器选项从生成面板撤下（无签名候选纯干扰；引擎侧能力位与 CLI 入口保留）");
});

/* ---------- 5. 标签输入与页面契约 ---------- */

ok("标签输入：中英文逗号与空白都算分隔符，重复的去掉", () => {
  assert.deepEqual(splitTags("常用, 视频，常用  多余"), ["常用", "视频", "多余"]);
  assert.deepEqual(splitTags(""), []);
});

ok("页面契约：默认视图 / 摘要 / 家族卡 / 深链 / 家族识别窗都有落点", () => {
  const page = srcOf("../../src/views/models.ts");
  assert.ok(page.includes("rowsFor(data, tag, family, term)"), "过滤走 lib 那一份");
  assert.ok(page.includes("共 {0} 项 · 显示 {1} 项"), "摘要行报共几项、显示几项");
  assert.ok(page.includes("ns-modelhub-family"), "家族分组卡");
  assert.ok(page.includes("ns-queue-chip"), "筛子胶囊沿用队列面板那一套");
  assert.ok(page.includes("history.replaceState"), "深链写回不触发整页重渲染");
  assert.ok(page.includes("#/models"), "深链那一形 #/models?family=…&tag=…");
  assert.ok(page.includes("openSignature"), "家族识别窗（认出几条 / 认不出的码 / 重扫）");
  assert.ok(page.includes("scanModels"), "清家族缓存重扫");
  assert.ok(!page.includes("saveModelRules"), "手动规则写侧整层删除：页面不再打 /studio/models/rules");
  assert.ok(!page.includes("data.rules") && !page.includes("data.dirs"), "清单里没有规则表与目录树了");
  assert.ok(!page.includes("engine.models()"), "不再吃 GET /engine/models 的平铺全表");
});

ok("轮询里 done_count 变大：缺口清单重扫，落位的件翻成「本机有」", () => {
  const page = srcOf("../../src/views/models.ts");
  assert.ok(/done_count/.test(page), "done_count 是落位信号，轮询必须认它");
  assert.ok(page.includes("invalidateModelLibrary()"), "落位后共用模型库要作废");
  assert.ok(/engine\.modelGaps\(\)\.then\(\(g\) => \{ setGaps\(g\); onTick\(\)/.test(page),
    "缺口清单要重扫并重画，不许停在旧缺口");
});

ok("验收徽标说真话：签名家报条数，认不出的家报「生成用不了」+ 失败码", () => {
  const page = srcOf("../../src/views/models.ts");
  assert.ok(page.includes("rows.filter(engineVerified).length"),
    "徽标只数引擎签名认出来的那些条（照 lib 那一份口径）");
  assert.ok(page.includes("引擎已验收 {0} 条"), "签名家整家都认得出：报条数不报比值");
  assert.ok(page.includes("引擎认不出 · 生成用不了"), "未分类那一家的徽标直说用不了");
  assert.ok(page.includes("failCodeLabel(code)"), "徽标提示里把失败码逐条说出来");
  assert.ok(page.includes("ns-modelhub-vf") && page.includes("引擎认不出"),
    "每一行钉一枚「引擎认得出 / 认不出」：分组口径与这一发文件的真相分开");
});

ok("家族识别窗：只讲签名（认出几条 / 认不出的码 / 重扫两条），没有规则表单", () => {
  const page = srcOf("../../src/views/models.ts");
  assert.ok(page.includes("引擎认出 {0} 条") && page.includes("引擎认不出 {0} 条"),
    "一开窗先说引擎认得多少");
  assert.ok(page.includes("data.fail_codes"), "认不出的码逐条铺出来（lora / family / container 是三件事）");
  assert.ok(page.includes("重扫认不出的签名") && page.includes("全清签名重扫"),
    "重扫两条都在这一窗：默认只清认不出的，全清按两下");
  assert.ok(page.includes("armedFull = false"), "重画即 disarm：armed 那一发不挂到重画后的钮上");
  assert.ok(!page.includes("TAE 解码器与潜空间放大器没有签名"),
    "生成面板已不放出这两格：窗口不再解释「这两格走家族出厂默认」");
  assert.ok(!page.includes("ns-settings-tabs"), "没有三档档条了（目录 / 名称 / 高级随规则层删除）");
  assert.ok(!page.includes('kind: "names"') && !page.includes('kind: "files"')
    && !page.includes('op: "seed"'), "规则表单整层删除：名称 / 单文件 / seed 三条写侧都没了");
});

ok("接口回的不是 JSON：报成 bad_response，不让人对着 TypeError 猜", () => {
  const api = srcOf("../../src/engine.ts");
  const from = api.indexOf("async function call<T>");
  assert.ok(from >= 0, "call() 是前端唯一网络出口");
  const body = api.slice(from, api.indexOf("\n}", from));
  assert.ok(body.includes("JSON.parse(text)"), "call() 自己 parse 那份文本");
  assert.ok(!body.includes(".json().catch(() => ({}))"), "成功路上不许把解析失败兜成空对象——那就是 x.families is not iterable 的源头");
  assert.ok(body.includes('"bad_response"'), "200 非 JSON 有码可上屏（SPA 兜底把没注册的接口发回 index.html）");
});

/* ---------- 码制形态：header 判出来的事实优先，文件名那串只是 hint ---------- */

const FORM_ROWS = [
  row({ name: "name_says_fp8.safetensors", quant: "fp8", quant_form: "plain",
        family: "krea2", engine_family: "krea2", supported: true }),
  row({ name: "name_says_plain.safetensors", quant: "plain", quant_form: "nvfp4",
        family: "krea2", engine_family: "krea2", supported: true }),
  row({ name: "no_form_at_all.safetensors", quant: "int8", quant_form: "",
        family: "krea2", engine_family: "krea2", supported: true }),
];

ok("码制标签与筛子吃 header 形态：引擎没给形态才兜回文件名 hint", () => {
  assert.equal(quantOf(FORM_ROWS[0]), "plain", "文件名写着 fp8、header 无量化码 -> 说 plain");
  assert.equal(quantOf(FORM_ROWS[1]), "nvfp4", "文件名写着 plain、header 是 fp4 码 -> 说 nvfp4");
  assert.equal(quantOf(FORM_ROWS[2]), "int8", "引擎没给形态才兜回文件名那串");
  const lib = { ...LIB, models: FORM_ROWS, total: 3, main_count: 3 };
  const own = buildTags(lib);
  const tag = (id) => own.find((x) => x.id === id);
  assert.equal(tag(tagId("quant", "nvfp4")).n, 1, "按事实数：文件名 hint 不掺进计数");
  assert.deepEqual(rowsFor(lib, tag(tagId("quant", "nvfp4"))).map((r) => r.name),
    ["name_says_plain.safetensors"]);
  assert.equal(rowsFor(lib, tag(tagId("quant", "plain"))).length, 1);
  assert.equal(rowsFor(lib, tag(tagId("quant", "int8"))).length, 1);
});

ok("行徽标说 header 形态、文件名 hint 落进提示；认不出的提示说前缀不是理由", () => {
  const page = srcOf("../../src/views/models.ts");
  assert.ok(page.includes("quantOf(r)"), "徽标吃 header 形态那一份");
  assert.ok(page.includes("码制形态（header 判定）：{0}"), "提示里点名形态从哪来");
  assert.ok(page.includes("文件名标记 {0}（与 header 不吻合）"), "文件名与 header 不吻合时点名 hint 会骗人");
  assert.ok(page.includes("前缀归一后仍无匹配家族"), "认不出的提示说清：前缀归一已生效，不是文件名问题");
});

ok("DiT 档吃家族声明的 quant_formats：核心不写词表（共用件那一份）", () => {
  const chips = /export function genParamChips\([\s\S]*\n\}\n/.exec(srcOf("../../src/composer.ts").replace(/\r\n/g, "\n"))?.[0] ?? "";
  assert.ok(chips.includes('fam?.quant_formats ?? []'), "档的可选值 = manifest 里家族的声明");
  assert.ok(chips.includes("quantRow.hidden = quants.length <= 1"), "只有一档就不摆这一格");
  assert.ok(chips.includes("if (!rows.quant.hidden) out.quant = quant.value;"),
    "档随请求体下发（引擎按 quant_formats 验收）");
  // 出图页 / 出片页 / 画布生成节点都吃共用件，不再各写一份档位
  for (const rel of ["../../src/views/image.ts", "../../src/views/video.ts", "../../src/views/canvas/gen.ts"]) {
    assert.ok(srcOf(rel).includes("genParamChips({"), `${rel} 还在自己铺参数档`);
  }
});

ok("注意力档吃家族声明的 attn_modes：出图出片同一条口径（共用件那一份）", () => {
  const src = srcOf("../../src/composer.ts").replace(/\r\n/g, "\n");
  const chips = /export function genParamChips\([\s\S]*\n\}\n/.exec(src)?.[0] ?? "";
  assert.ok(chips.includes("fam?.attn_modes ??"), "档的可选值 = manifest 里家族的声明（环境探测过滤后的那一串）");
  assert.ok(chips.includes("attnRow.hidden = attnModes.length <= 1"), "只有一档就不摆注意力这一格");
  assert.ok(chips.includes("if (!rows.attn.hidden) out.attn = attn.value;"),
    "档随请求体下发（引擎按 attn_modes 验收；出片分支与出图分支同一条）");
  assert.ok(src.includes("if (!rows.attn.hidden && pinSelect(c.attn"),
    "存过的档只在这一格摆着时钉（收掉的格子不钉一个不发出去的键）");
  // 出片节点也读得回存过的注意力档（VideoRequest 有 attn 键）
  assert.ok(srcOf("../../src/lib/canvas-store.ts").includes('out.attn = str("attn", "flex")'),
    "画布节点还原时出图出片都认注意力档");
});

ok("出厂步数吃家族声明的 sampling.default_steps：共用件跟着走，用户手改的不顶", () => {
  const chips = /export function genParamChips\([\s\S]*\n\}\n/.exec(srcOf("../../src/composer.ts").replace(/\r\n/g, "\n"))?.[0] ?? "";
  assert.ok(chips.includes("Number(s.default_steps ?? 0)"), "出厂步数 = manifest 里家族的声明，不在页面写死");
  assert.ok(chips.includes("stepsTouched"), "共用件要保住用户手改过的步数（换家族不顶用户的值）");
  assert.ok(chips.includes('steps.title = tf("默认 {0} 步", defSteps)'), "共用件的格子要说清这一家的出厂档");
  // 编辑页那一套面板不铺共用 chip 行，家族档自己跟（同一判法）
  const edit = srcOf("../../src/views/edit.ts");
  assert.ok(edit.includes("Number(s.default_steps ?? 0)") && edit.includes("stepsTouched"),
    "编辑页的出厂步数也要跟着家族走");
  // 写死一份 25 步就是给少步蒸馏档（Krea2 Turbo 8 步）铺一个内核不会好好跑的默认
  const image = srcOf("../../src/views/image.ts");
  assert.ok(!/steps\.value = "25"/.test(image), "页面里不再写死 25 步");
});

ok("出厂默认 LoRA 预填吃家族声明的 sampling.default_lora：换家族/清单到手预填，用户动过或种子带着 LoRA 的不顶", () => {
  const src = srcOf("../../src/composer.ts").replace(/\r\n/g, "\n");
  assert.ok(src.includes("function syncDefaultLora"), "预填逻辑住在模型面板（LoRA 重铺的同步点）");
  assert.ok(src.includes('String(s.default_lora ?? "")'), "默认 LoRA = manifest 里家族的声明，不在页面写死");
  assert.ok(src.includes("loraTouched"), "用户手改/手删 LoRA 就不预填（尊重用户意图）");
  // 种子只在带着 LoRA 时才钉 loraTouched：没带 LoRA 的存稿（gen-memory 上一发 / 画布节点没钉 LoRA）
  // 不顶掉出厂默认预填 —— 与引擎侧自动挂同一口径（请求无 lora 引擎照 default_lora 挂）。
  assert.ok(src.includes(".loras?.length"), "种子带 LoRA 才钉 loraTouched；没带 LoRA 的存稿照预填");
  assert.ok(src.includes("syncDefaultLora();"), "重铺 LoRA 行（fillLoraRows）时同步出厂默认预填");
  assert.ok(src.includes('.endsWith("/" + want)'), "相对默认路径按后缀匹配绝对候选（default_lora 模型根相对、候选绝对）");
  // H3 出厂 8 步配 pika fl2va：引擎侧 default_lora 已落 manifest 且对无 lora 请求自动挂
  // （engine/tests/test_engine_api_schema.py + test_default_lora_autofill.py 执法），UI 预填与之同口径。
});

/* ---------- 6. LoRA 家族过滤（引擎 header 键签名那一发） ---------- */

const LORA_ROWS = [
  row({ name: "q21_face.safetensors", path: "F:/models/loras/QwenImage2.1/q21_face.safetensors",
        role: "lora", dir: "loras/QwenImage2.1", rel: "loras/QwenImage2.1/q21_face.safetensors",
        size_gb: 0.3, engine_family: "qwen21", family: "qwen21", display: "Qwen Image 2.1",
        family_source: "meta", supported: true }),
  row({ name: "krea2_style.safetensors", path: "F:/models/loras/krea2/krea2_style.safetensors",
        role: "lora", dir: "loras/krea2", rel: "loras/krea2/krea2_style.safetensors",
        size_gb: 0.4, engine_family: "krea2", family: "krea2", display: "Krea2",
        family_source: "meta", supported: true }),
  // 目录规则把 2511 那发归进 qwen21：引擎按 header 键判不出 —— 不能当 qwen21 的 LoRA 候选
  row({ name: "q21_2512_lora.safetensors", path: "F:/models/loras/QwenImage2512/q21_2512_lora.safetensors",
        role: "lora", dir: "loras/QwenImage2512", rel: "loras/QwenImage2512/q21_2512_lora.safetensors",
        size_gb: 0.5, engine_family: "unsupported(lora_family_unsupported)", family: "qwen21",
        display: "Qwen Image 2.1", family_source: "manual-dir", supported: false }),
  row({ name: "legacy_lora.safetensors", path: "F:/models/loras/legacy_lora.safetensors",
        role: "lora", dir: "loras", rel: "loras/legacy_lora.safetensors",
        size_gb: 0.2, engine_family: "n/a", family: "krea2", display: "Krea2", family_source: "name" }),
  row({ name: "h3_dit.safetensors", path: "F:/models/diffusion_models/H3/h3_dit.safetensors",
        engine_family: "minimax_h3", family: "minimax_h3", display: "MiniMax H3", supported: true }),
  row({ name: "q21_dit.safetensors", path: "F:/models/diffusion_models/QwenImage2.1/q21_dit.safetensors",
        engine_family: "qwen21", family: "qwen21", display: "Qwen Image 2.1", supported: true }),
];

ok("LoRA 的家族事实只吃引擎签名：n/a 与 unsupported(...) 落空串", () => {
  assert.equal(loraFamilyOf(LORA_ROWS[0]), "qwen21");
  assert.equal(loraFamilyOf(LORA_ROWS[1]), "krea2");
  assert.equal(loraFamilyOf(LORA_ROWS[2]), "", "unsupported(lora_family_unsupported) 不是家族名");
  assert.equal(loraFamilyOf(LORA_ROWS[3]), "", "n/a 不是家族名");
});

ok("LoRA 下拉只列引擎签名认进这一家的：目录 / 名称规则归进来的不算候选", () => {
  assert.deepEqual(loraCandidates(LORA_ROWS, "qwen21").map((r) => r.name), ["q21_face.safetensors"]);
  assert.deepEqual(loraCandidates(LORA_ROWS, "krea2").map((r) => r.name), ["krea2_style.safetensors"]);
  assert.equal(loraCandidates(LORA_ROWS, "minimax_h3").length, 0, "这一家没有 LoRA 就是空，不假装有");
  assert.equal(loraCandidates(LORA_ROWS, "").length, 4, "空家族 = 不收窄（与 familyMatch 同口径）");
});

ok("已选 LoRA 的家族限定：认不出的不掺进来，两家都有就是冲突", () => {
  const q21 = LORA_ROWS[0].path, krea = LORA_ROWS[1].path, legacy = LORA_ROWS[3].path;
  assert.deepEqual(loraFamilySet(LORA_ROWS, [q21]), ["qwen21"]);
  assert.deepEqual(loraFamilySet(LORA_ROWS, [q21, legacy]), ["qwen21"], "引擎认不出的那发不掺进家族");
  assert.deepEqual(loraFamilySet(LORA_ROWS, [q21, krea]).sort(), ["krea2", "qwen21"]);
  assert.deepEqual(loraFamilySet(LORA_ROWS, []), [], "没选 LoRA 就不限定");
});

ok("主模型候选吃已选 LoRA 的家族限定：没限定不收窄，两家都有谁都不给", () => {
  const dits = LORA_ROWS.filter((r) => r.role === "dit");
  assert.ok(dits.every((r) => inLoraScope(r, [])), "没选 LoRA 不收窄");
  assert.deepEqual(dits.filter((r) => inLoraScope(r, ["qwen21"])).map((r) => r.name),
    ["q21_dit.safetensors"]);
  assert.equal(dits.filter((r) => inLoraScope(r, ["qwen21", "krea2"])).length, 0,
    "两家的 LoRA 都选了：没有一发 DiT 能同时吃，要把冲突摆到脸上");
});

ok("composer 的 LoRA 下拉按家族过滤、换家族重铺、按 LoRA 切主模型家族", () => {
  const composer = srcOf("../../src/composer.ts");
  assert.ok(composer.includes("loraCandidates(rows, fam)"), "LoRA 候选走 lib 那一份家族过滤");
  assert.ok(composer.includes("fillLoraRows"), "换家族 / 切「显示全部」/ 数据回来都要重铺 LoRA 下拉");
  assert.ok(composer.includes("loraScope()"), "已选 LoRA 的家族限定要算进主模型候选");
  assert.ok(composer.includes("onLoraChange"), "换一发 LoRA 就重算限定");
  assert.ok(composer.includes("已选 LoRA 限定 {0} · 主模型已切到这一家"),
    "LoRA 只属于另一家时主模型跟着切过去（文件名不算理由）");
  assert.ok(composer.includes("本机无 {0} 的 LoRA"), "空候选要说清是引擎按 header 键判族判出来的");
  assert.ok(composer.includes("已选 LoRA 分属 {0}：内核会显式拒，去掉一发"), "两家都选了要说冲突");
});

ok("模型库的 LoRA 行钉引擎判出的家族徽标（与选择器同一份口径）", () => {
  const page = srcOf("../../src/views/models.ts");
  assert.ok(page.includes("loraFamilyOf(r)"), "LoRA 行的徽标吃引擎签名那一份");
  assert.ok(page.includes("LoRA · 引擎判不出"), "判不出的那发要说判不出，不钉「引擎认得出」");
});

/* ---------- 7. TE / VAE 家族过滤（引擎形状签名 + vae_kind 形状 kind 那一发） ---------- */

const TE_VAE_ROWS = [
  row({ name: "h3_te.safetensors", path: "F:/models/text_encoders/h3_te.safetensors",
        role: "te", dir: "text_encoders", rel: "text_encoders/h3_te.safetensors",
        size_gb: 4, engine_family: "minimax_h3", family: "krea2", display: "Krea2",
        family_source: "name", supported: true }),
  row({ name: "h3_video_vae.safetensors", path: "F:/models/vae/h3_video_vae.safetensors",
        role: "vae", dir: "vae", rel: "vae/h3_video_vae.safetensors",
        size_gb: 1, engine_family: "minimax_h3", family: "minimax_h3", display: "MiniMax H3",
        family_source: "meta", supported: true, vae_kind: "video" }),
  row({ name: "h3_audio_vae.safetensors", path: "F:/models/vae/h3_audio_vae.safetensors",
        role: "audio_vae", dir: "vae", rel: "vae/h3_audio_vae.safetensors",
        size_gb: 1, engine_family: "minimax_h3", family: "minimax_h3", display: "MiniMax H3",
        family_source: "meta", supported: true, vae_kind: "audio" }),
  row({ name: "h3_misnamed_audio_vae.safetensors", path: "F:/models/vae/h3_misnamed_audio_vae.safetensors",
        role: "vae", dir: "vae", rel: "vae/h3_misnamed_audio_vae.safetensors",
        size_gb: 1, engine_family: "minimax_h3", family: "minimax_h3", display: "MiniMax H3",
        family_source: "meta", supported: false, vae_kind: "audio" }),
  row({ name: "krea2_vae.safetensors", path: "F:/models/vae/krea2_vae.safetensors",
        role: "vae", dir: "vae", rel: "vae/krea2_vae.safetensors",
        size_gb: 1, engine_family: "krea2", family: "krea2", display: "Krea2",
        family_source: "meta", supported: true, vae_kind: "image" }),
];

ok("TE / VAE 的家族事实只吃引擎签名：占位值与带括号的失败串一律空串", () => {
  assert.equal(componentFamilyOf(TE_VAE_ROWS[0]), "minimax_h3", "签名认出的落家族名");
  assert.equal(componentFamilyOf(TE_VAE_ROWS[1]), "minimax_h3");
  assert.equal(componentFamilyOf(TE_VAE_ROWS[4]), "krea2");
  assert.equal(componentFamilyOf(row({ engine_family: "unsupported(te_family_unsupported)" })), "",
    "unsupported(...) 不是家族名");
  assert.equal(componentFamilyOf(row({ engine_family: "n/a" })), "", "n/a 不是家族名");
  assert.equal(componentFamilyOf(row({ engine_family: "  MINIMAX_H3  " })), "minimax_h3", "strip / lower");
  assert.equal(componentFamilyOf(row({ engine_family: "unknown (te_family_unsupported)" })), "",
    "带括号的显式失败串一律空串");
  assert.equal(componentFamilyOf(row({ engine_family: "" })), "", "空 = 不认出");
});

ok("VAE kind 归一：trim / lower，认不出给空串", () => {
  assert.equal(vaeKindOf(TE_VAE_ROWS[1]), "video");
  assert.equal(vaeKindOf(TE_VAE_ROWS[2]), "audio");
  assert.equal(vaeKindOf(row({ vae_kind: " AUDIO " })), "audio");
  assert.equal(vaeKindOf(row({})), "", "没有 kind = 空串，不靠文件名猜");
});

ok("TE 候选只列引擎签名认进这一家的：目录 / 名称规则归进来的不算候选", () => {
  assert.deepEqual(componentCandidates(TE_VAE_ROWS, "te", "minimax_h3").map((r) => r.name), ["h3_te.safetensors"],
    "引擎签名认出的 TE 进候选");
  assert.deepEqual(componentCandidates(TE_VAE_ROWS, "te", "krea2").map((r) => r.name), [],
    "TE 按名称规则归进 krea2，内核按签名闸门照样拒——不当候选");
  assert.equal(componentCandidates(TE_VAE_ROWS, "te", "").length, 1, "空家族 = 不收窄");
});

ok("图像 VAE 槽只收 kind=image：视频 / 音频那几发不进", () => {
  assert.deepEqual(componentCandidates(TE_VAE_ROWS, "vae", "krea2").map((r) => r.name), ["krea2_vae.safetensors"]);
  assert.deepEqual(componentCandidates(TE_VAE_ROWS, "vae", "minimax_h3").map((r) => r.name), [],
    "minimax_h3 的 VAE 是视频 / 音频，不是图像");
});

ok("视频 / 音频 VAE 槽按 kind 定：index 角色是 vae 的 audio-shaped 文件照样进来", () => {
  assert.deepEqual(componentCandidates(TE_VAE_ROWS, "video_vae", "minimax_h3").map((r) => r.name), ["h3_video_vae.safetensors"]);
  assert.deepEqual(componentCandidates(TE_VAE_ROWS, "audio_vae", "minimax_h3").map((r) => r.name),
    ["h3_audio_vae.safetensors", "h3_misnamed_audio_vae.safetensors"],
    "音频槽吃 kind=audio：index 角色是 vae（文件名不含 audio）仍是对的那一发");
  assert.deepEqual(componentCandidates(TE_VAE_ROWS, "video_vae", "krea2").map((r) => r.name), [],
    "krea2 的 VAE 是 image，不进视频槽");
  assert.deepEqual(componentCandidates(TE_VAE_ROWS, "audio_vae", "krea2").map((r) => r.name), [],
    "krea2 的 VAE 是 image，不进音频槽");
});

ok("composer 的 TE / VAE 候选走 componentCandidates，不再靠文件名正则", () => {
  const composer = srcOf("../../src/composer.ts");
  assert.ok(composer.includes("componentCandidates(rows, role, fam)"),
    "TE / VAE 候选走 lib 那一份家族过滤");
  assert.ok(!composer.includes("/video/i.test"), "视频 VAE 不再按文件名猜");
  assert.ok(!composer.includes("/audio/i.test"), "音频 VAE 不再按文件名猜");
  assert.ok(composer.includes("familyMatch(r, fam)"), "TAE / 放大器仍吃后端家族（没有签名）");
});

ok("模型库的 TE / VAE 行钉引擎判出的家族徽标（与选择器同一份口径）", () => {
  const page = srcOf("../../src/views/models.ts");
  assert.ok(page.includes("componentFamilyOf(r)"), "TE / VAE 行的徽标吃引擎签名那一份");
  assert.ok(page.includes("引擎条件件签名（header 形状判族）"), "提示里点名签名形态");
  assert.ok(page.includes("TE · 引擎判不出"), "TE 判不出的那发要说判不出");
  assert.ok(page.includes("视频 VAE · 引擎判不出"), "视频 VAE 判不出的那发要说判不出");
  assert.ok(page.includes("音频 VAE · 引擎判不出"), "音频 VAE 判不出的那发要说判不出");
  assert.ok(page.includes("VAE · 引擎判不出"), "图像 VAE 判不出的那发要说判不出");
});

ok("模型面板：「自动」那栏要点名出厂那一发，候选里给它打「家族默认」标记", () => {
  const composer = srcOf("../../src/composer.ts");
  assert.ok(composer.includes("autoLabel("), "「自动」那栏走 autoLabel（吃 manifest 的 RoleSpec.default，不在前端写死文件名）");
  assert.ok(composer.includes('find((r) => r.role === role)?.default'), "出厂那一发读 manifest，不嗅文件名");
  assert.ok(composer.includes('t("默认")'), "候选列表里出厂那一发要认得出来（核对「自动」吃的就是它）");
});

ok("模型面板：「显示全部模型」整条撤掉（家族候选对别家恒空，开关纯干扰）", () => {
  const composer = srcOf("../../src/composer.ts");
  const css = srcOf("../../src/styles.css");
  assert.ok(!composer.includes("scopeBtn") && !composer.includes("showAll"),
    "开关与它的状态整条没了：候选只吃引擎签名那一条腿");
  assert.ok(!composer.includes("显示全部模型") && !composer.includes("只看本家族"), "字样整条没了");
  assert.ok(!css.includes(".ns-model-scope-row") && !css.includes(".ns-model-scope {"), "样式跟着整条撤掉");
});

ok("模型面板：格子没候选时空着（hint 空壳收起，不占位）", () => {
  const composer = srcOf("../../src/composer.ts");
  const css = srcOf("../../src/styles.css");
  assert.ok(css.includes(".ns-model-hint:empty"), "空 hint 收起");
  assert.ok(composer.includes('hint.textContent = !loaded ? scanNote'), "扫描中那一句照旧铺到每一格");
});

ok("生图页 = 纯文生图：不摆参考图槽，家族闸门只吃 t2i（图生图那条腿在编辑页）", () => {
  const image = srcOf("../../src/views/image.ts");
  assert.ok(!image.includes("mediaSlot"), "这一页不摆参考图槽（槽是编辑页 / 出片页的控件）");
  assert.ok(!image.includes("refs:"), "生图请求体里没有 refs 这一格");
  assert.ok(!image.includes("uploadReference"), "上传参考图那条链从这一页撤走");
  assert.ok(image.includes('manifest.capabilities[id]?.t2i === true'), "家族清单只吃能力位 t2i（页面不写家族名）");
  assert.ok(!image.includes("edit_multi_ref"), "生图页不吃 edit_multi_ref —— 那是编辑页的位，拿它挑家族就会把文生图钉去多图编辑家族");
  const edit = srcOf("../../src/views/edit.ts");
  assert.ok(edit.includes("mediaSlot"), "参考图那条腿留在编辑页");
});

/* ---------------- M16 续：结果板只吃媒体产物 + 结果卡的两枚动作 + 页落点 ---------------- */

import { mediaArtifacts } from "../../.tmp-m7/lib/media-kind.js";

ok("sidecar `.json` 不是成片：计数、结果板、上画布都只吃媒体那几条", () => {
  assert.deepEqual(mediaArtifacts(["cat_0001.png", "cat_0001.json"]), ["cat_0001.png"]);
  assert.deepEqual(mediaArtifacts(["clip_0001.mp4", "clip_0001.json", "cover.jpg"]),
    ["clip_0001.mp4", "cover.jpg"]);
  assert.deepEqual(mediaArtifacts([]), []);
  assert.deepEqual(mediaArtifacts(undefined), [], "引擎没交回产物就是空，不炸");
  assert.deepEqual(mediaArtifacts(["a", "b.txt"]), [], "认不出类型的一律不收");
});

ok("结果卡：删掉给了才铺（三页共用一条动作本体；「打开」/「目录」2026-12-15 撤下——按钮摆不下）", () => {
  const cardSrc = srcOf("../../src/composer.ts");
  assert.ok(cardSrc.includes("onDelete"), "结果卡没有「删掉这张」这一位");
  assert.ok(cardSrc.includes("ns-gen-del") && cardSrc.includes("ns-gen-clip-actions"),
    "类名照参考端，不改名；动作组接管右端布局");
  assert.ok(!cardSrc.includes("onOpenDir"), "「打开所在目录」已从结果卡撤下，不该回流");
  assert.ok(cardSrc.includes("ns-gen-clip-sep"), "删除没跟主操作隔一根细线");
  assert.ok(cardSrc.indexOf('class: "ns-gen-place"') < cardSrc.indexOf('class: "ns-gen-del"'),
    "删除应隔在最右（不夹在主操作中间）");
  const act = srcOf("../../src/lib/result-actions.ts");
  assert.ok(act.includes("studio.mediaDelete(artifactMediaId(name))"),
    "删除走素材库那一条真删（root/rel 坐标，连画布引用一起摘）");
  for (const rel of ["../../src/views/image.ts", "../../src/views/video.ts", "../../src/views/edit.ts"]) {
    const page = srcOf(rel);
    // 出图 / 出片页吃 lib/job-stream 的 mediaNamesOf（内层就是 mediaArtifacts）；编辑页直接吃那条
    assert.ok(page.includes("mediaArtifacts(") || page.includes("mediaNamesOf("),
      `${rel} 的结果板还在吃整份 artifacts（sidecar 会摆成一张碎卡）`);
    assert.ok(page.includes("deleteOutputFile"), `${rel} 没接「删掉这张」`);
  }
  for (const rel of ["../../src/views/image.ts", "../../src/views/video.ts"]) {
    assert.ok(srcOf(rel).includes('from "../lib/job-stream"'),
      `${rel} 的收口口径没走 lib/job-stream（事件收口与滚动档只在这一处判）`);
  }
});

ok("CSS：结果卡小钮有落点，动作组带 auto 推右端，删除常态压暗、hover 才吃红", () => {
  const cardCss = srcOf("../../src/styles.css");
  // 基础规则是分组选择器（钮会加：reuse / req / share 跟着排），判「同组有基础规则」而不是钉死组里有哪几枚
  const groups = [...cardCss.matchAll(/((?:\.ns-gen-[\w-]+,\s*)*\.ns-gen-[\w-]+\s*\{[^}]*\})/g)].map((m) => m[1]);
  assert.ok(groups.some((g) => g.includes(".ns-gen-del") && g.includes(".ns-gen-reuse")),
    "图标小钮没有基础规则");
  assert.ok(/\.ns-gen-clip-actions \{[^}]*margin-left: auto/.test(cardCss),
    "动作组没接管右端布局（「打开」撤下后 auto 在它身上）");
  assert.ok(!cardCss.includes(".ns-gen-open "), "「打开」直链的样式撤干净了");
  assert.ok(/\.ns-gen-clip-meta \{[^}]*flex-wrap: wrap/.test(cardCss),
    "meta 行没开换行：按钮装不下会被卡片右缘裁掉半枚");
  assert.ok(/\.ns-gen-clip-sep \{/.test(cardCss), "删除分隔线没有落点");
  assert.ok(cardCss.includes(".ns-gen-del:hover"), "删除没有 hover 档（危险动作要看得出来）");
});

ok("产物名归一：引擎交回的是绝对路径，素材坐标只吃根内相对名", () => {
  const eng = srcOf("../../src/engine.ts");
  assert.ok(/export function artifactName\(name: string\)/.test(eng),
    "归一没有收口在 engine.ts 这一处");
  assert.ok(eng.includes('const parts = String(name).split(/[\\\\/]+/).filter(Boolean);'),
    "取末段时盘符与反斜杠都算分隔符（Windows 绝对路径是 `D:\\...`）");
  assert.ok(eng.includes('return assetUrl(artifactMediaId(name), "file");'),
    "产物直链吃归一后的坐标");
  const panel = srcOf("../../src/lib/queue-panel.ts");
  assert.ok(panel.includes('assetUrl(artifactMediaId(first), "thumb", THUMB_W)'),
    "队列缩略图吃归一后的坐标：整条绝对路径进坐标后端一句 path_forbidden，格子就是破图");
  assert.ok(panel.includes("title: artifactName(name)"), "灯箱标题说的是文件名，不是整条盘符路径");
  assert.ok(srcOf("../../src/views/image.ts").includes("path: artifactMediaId(name)"),
    "上画布的坐标也归一（画布里存的就是素材坐标，写绝对路径进项目就是换台机器的破图）");
  assert.ok(srcOf("../../src/views/video.ts").includes("path: artifactMediaId(name)"),
    "出片那一批发到画布同样归一");
});

ok("成片已被删掉的历史行：收起缩略图与看图，明说「产物已不在」", () => {
  const panel = srcOf("../../src/lib/queue-panel.ts");
  assert.ok(panel.includes("missingArtifacts.has(job.id)"),
    "行渲染没吃「成片已不在磁盘上」这一位（后端 /studio/tasks 逐行报了 missing）");
  assert.ok(panel.includes('t("产物已不在")'), "那颗钮没改口说明白，还留着看目录的落点");
  assert.ok(panel.includes('ns-queue-thumb-gone'), "缩略格没有明说的占位（摆碎图比空着更糟）");
  assert.ok(panel.includes("missingArtifacts.delete(job.id)"),
    "实时那一发覆盖历史：引擎说这一发现在有哪些产物，就是现值");
  assert.ok(/\.ns-queue-thumb-gone\s*\{/.test(srcOf("../../src/styles.css")),
    "占位格没有基础规则");
});
/* ---------------- 产物计数与出厂种子（2026-12-04：队列「2 张」是 sidecar 数出来的） ---------------- */

import { rollSeed } from "../../.tmp-m7/lib/gen-params.js";

ok("产物计数只吃媒体那几条：引擎交回的 `[png, sidecar.json]` 不数成两张", () => {
  // 面板实时那条（/engine/jobs 原样回快照，service.py:270）与进度流补丁都要过 mediaArtifacts
  const panel = srcOf("../../src/lib/queue-panel.ts");
  assert.ok(/jobs\.set\(job\.id, \{ \.\.\.job, artifacts: mediaArtifacts\(job\.artifacts\) \}\)/.test(panel),
    "实时合并没滤 sidecar：同 id 覆盖历史行后「1 张」就变「2 张」（那颗钮还会去开 .json）");
  assert.ok(/artifacts: patch\.artifacts \? mediaArtifacts\(patch\.artifacts\) : hit\.artifacts/.test(panel),
    "进度流补丁没滤 sidecar：终态那一发把计数顶回 2");
  // 历史那条（后端 task_center.py:83 已滤）在前端落点上同样过一遍，两条腿说同一个数
  const view = srcOf("../../src/lib/tasks-view.ts");
  assert.ok(view.includes("mediaArtifacts(row.artifacts)"),
    "历史行落进面板时没滤：后端换口径（多交一份 sidecar）面板就跟着多报一张");
});

ok("出厂种子 0 = 不固定：发请求前掷一颗真种子，> 0 的数原样发", () => {
  assert.equal(rollSeed(42), 42, "人钉过的种子不能被壳动掉（复现那一条路）");
  assert.equal(rollSeed("7"), 7, "字符串档也要认（输入框交回的是 string）");
  for (const v of [0, -1, undefined, null, NaN, ""]) {
    const got = rollSeed(v);
    assert.ok(Number.isInteger(got) && got > 0, `出厂档 ${String(v)} 要掷出正整数种子，收到 ${got}`);
    assert.ok(got <= 2_147_483_647, `掷出的种子越界：${got}`);
  }
  const rolled = new Set(Array.from({ length: 8 }, () => rollSeed(0)));
  assert.ok(rolled.size >= 2, "连掷 8 颗全同：产物名带 seed，掷不出差异就是还在撞名");
  assert.equal(rollSeed(0, () => 0), 1, "rand=0 落 1（不落 0：0 就是那颗撞名的种子）");
  assert.equal(rollSeed(0, () => 0.5), 1 + Math.floor(0.5 * 2_147_483_646), "掷的尺度要贴着 int32 上界");
});

ok("四个出图入口的种子都走同一处口径（共用件 payload + 编辑页请求组装）", () => {
  const composer = srcOf("../../src/composer.ts").replace(/\r\n/g, "\n");
  const body = /function payload\(\): Record<string, unknown> \{[\s\S]*?\n  \}/.exec(composer)?.[0] ?? "";
  assert.ok(body, "composer 里找不到 payload（共用件的请求体）");
  assert.ok(body.includes("rollSeed(seed.value)"), "共用件请求体还直发 Number(seed.value)：出厂 0 必撞名");
  assert.ok(composer.includes("rollSeed,") || /import \{[^}]*rollSeed/.test(composer),
    "composer 没引 rollSeed：口径写第二份就是两处不同数");
  // values()（节点参数存档）保持原样：0 = 不固定是 UI 语义，不该被掷掉存进画布
  const valuesBody = /function values\(\): GenParamSeed \{[\s\S]*?\n  \}/.exec(composer)?.[0] ?? "";
  assert.ok(valuesBody.includes("seed: Number(seed.value),"), "values() 不该跟着掷种子（存档位要留住「不固定」这一格）");
  const edit = srcOf("../../src/lib/edit-modes.ts");
  assert.ok(edit.includes("rollSeed(i.params?.seed)"), "编辑页请求组装还在直发 0");
  // 壳上的话要说清「不固定」= 随机，不能让人以为发的是 0
  for (const rel of ["../../src/views/image.ts", "../../src/views/video.ts"]) {
    assert.ok(srcOf(rel).includes('t("随机（不固定）")'), `${rel} 的状态行还说「种子 0」`);
  }
});



ok("页落点走查询参数，不进引擎请求体（schema.py:63 未知字段直接拒）", () => {
  const apiSrc = srcOf("../../src/engine.ts");
  assert.ok(apiSrc.includes('submitImage: (payload: Record<string, unknown>, page = "")'),
    "submitImage 没接页落点");
  assert.ok(apiSrc.includes("`/engine/image/generate${q({ page })}`"), "页落点要进查询串");
  assert.ok(apiSrc.includes("`/engine/video/generate${q({ page })}`"), "出片那条也一样");
  assert.ok(srcOf("../../src/views/image.ts").includes('submitImage(payload, "image")'),
    "生图页没把页落点交出去");
  assert.ok(srcOf("../../src/views/video.ts").includes('submitVideo(payload, "video")'),
    "出片页没把页落点交出去");
  assert.ok(srcOf("../../src/views/edit.ts").includes('submitImage(payload, "edit")'),
    "改图页没把页落点交出去");
});

ok("出厂档 = 引擎说的 default_quant（不是词表第一项）", () => {
  assert.equal(defaultQuantOf({ quant_formats: ["int8", "fp8", "bf16"], default_quant: "bf16" }), "bf16",
    "Z-Image 出厂件是 plain bf16：档格子落 bf16，首发不撞 quant_file_mismatch");
  assert.equal(defaultQuantOf({ quant_formats: ["int8", "bf16"], default_quant: "int8" }), "int8",
    "MOSS 出厂件是 int8_convrot：出厂档 = int8（与旧行为逐位一致）");
  assert.equal(defaultQuantOf({ quant_formats: ["int8", "bf16"] }), "int8",
    "老引擎没这枚字段：落词表第一项，行为逐位不变");
  assert.equal(defaultQuantOf({ quant_formats: ["int8", "bf16"], default_quant: "nvfp4" }), "int8",
    "出厂档不在词表里 = 不认它，落第一项");
  assert.equal(defaultQuantOf(undefined), "", "家族没词表 = 没有档");
  assert.equal(defaultQuantOf({ quant_formats: [], default_quant: "bf16" }), "");
  const composer = srcOf("../../src/composer.ts");
  assert.ok(composer.includes("const dq = defaultQuantOf(fam);") && composer.includes("quant.value = dq;"),
    "composer 的档格子出厂值没走引擎契约");
  assert.ok(!/quant\.value\s*=\s*quants\[0\]/.test(composer),
    "composer 还在拿词表第一项当出厂值（Z-Image 首发必撞红卡）");
  assert.ok(srcOf("../../src/engine.ts").includes("default_quant?: string"),
    "Manifest 类型没接住引擎的出厂档");
});

ok("DiT 档自动匹配：镜像表与引擎 FORM_QUANT 逐条一致（哪边漂了立刻红）", () => {
  const eng = srcOf("../../../../engine/src/neolab/quant/header.py");
  const m = /FORM_QUANT = \{([\s\S]*?)\}/.exec(eng);
  assert.ok(m, "引擎源码没有 FORM_QUANT：镜像表失去真值出处");
  const engPairs = new Map([...m[1].matchAll(/"([a-z0-9_]+)":\s*"([a-z0-9_]*)"/g)].map((x) => [x[1], x[2]]));
  assert.ok(engPairs.size >= 8, `引擎 FORM_QUANT 只解析出 ${engPairs.size} 条，扫描口径可能失效`);
  for (const [form, stage] of engPairs) {
    if (!stage) {
      assert.equal(QUANT_FORM_STAGE[form], undefined, `${form} 没有直挂档，镜像表不许自作主张造一枚`);
    } else {
      assert.equal(QUANT_FORM_STAGE[form], stage, `码制形态 ${form} 漂了：引擎档=${stage} 镜像表=${QUANT_FORM_STAGE[form]}`);
    }
  }
  for (const form of Object.keys(QUANT_FORM_STAGE)) {
    assert.ok(engPairs.get(form), `镜像表的 ${form} 不在引擎 FORM_QUANT 里`);
  }
  // 行级口径：只认 header 形态事实；形态判不出 = 空串（调用方落 bf16 / 出厂档兜底）
  assert.equal(quantStageOfRow(row({ quant: "int8", quant_form: "int8_convrot" })), "int8");
  assert.equal(quantStageOfRow(row({ quant: "int8", quant_form: "fp8_scaled" })), "fp8", "形态与 hint 不吻合时跟 header 事实");
  assert.equal(quantStageOfRow(row({ quant: "int8", quant_form: "" })), "", "形态缺失不拿文件名 hint 猜档");
  assert.equal(quantStageOfRow(row({ quant: "plain", quant_form: "plain" })), "", "plain 没有直挂档：空串，调用方落 bf16");
});

/* ---------------- M16 续：胶囊与家族卡收起（无关的不摆） ---------------- */

const chipIds = (s) => s.chips.map((x) => x.id);

/* 真机那一屏的缩影：未分类 443 项 + 一堆码制 + 一家签名认不出名字的大坨 */
const BIG_FAMS = [
  { family: UNCLASSIFIED, display: UNCLASSIFIED, count: 443, main_count: 300, size_gb: 900,
    supported: false, verified_count: 0, sources: { none: 443 },
    fail_codes: { lora_family_unsupported: 254, family_unsupported: 45, container_unreadable: 6 } },
  { family: "krea2", display: "krea2", count: 360, main_count: 26, size_gb: 1200,
    supported: true, verified_count: 360, sources: { engine: 360 }, fail_codes: {} },
  { family: "legacy", display: "legacy", count: 210, main_count: 12, size_gb: 800,
    supported: false, verified_count: 0, sources: { engine: 210 }, fail_codes: {} },
];
const BIG_ROWS = [
  ...LIB.models,
  // 签名认出一个名字、manifest 里却没这一家（supported=false）：整家不算验收，默认收起
  row({ name: "legacy_a.safetensors", dir: "diffusion_models/Legacy", rel: "diffusion_models/Legacy/legacy_a.safetensors",
        engine_family: "legacy", family: "legacy", display: "legacy", family_source: "engine" }),
  row({ name: "legacy_vae.pt", dir: "vae", role: "vae", rel: "vae/legacy_vae.pt",
        engine_family: "legacy", family: "legacy", display: "legacy", family_source: "engine",
        supported: false }),
];
const BIG = { ...LIB, models: BIG_ROWS, families: BIG_FAMS, total: 1015, main_count: 338 };

ok("默认胶囊不摆未分类的家与码制形态", () => {
  const s = chipSplit(LIB, false);
  const ids = chipIds(s);
  assert.ok(ids.includes(MAIN_TAG) && ids.includes(ALL_TAG), "主模型与全部永远在");
  assert.ok(ids.includes(tagId("family", "krea2")), "引擎认得出的家族常驻");
  assert.ok(ids.includes(tagId("role", "dit")), "天天动的角色常驻");
  assert.ok(!ids.includes(tagId("family", UNCLASSIFIED)), "未分类默认不摆");
  assert.ok(!ids.some((id) => id.startsWith("quant:")), "码制形态是筛子不是入口");
  assert.ok(!ids.some((id) => id.startsWith("tag:")), "规则层的 #标签胶囊没了");
  assert.ok(s.folded.some((x) => x.id === tagId("family", UNCLASSIFIED)), "收起的那叠有计数（计数照旧算进摘要）");
});

ok("收起的判据只吃引擎事实：家族认得出就常驻，认不出才收", () => {
  assert.equal(relevantTag(LIB, { id: "x", label: "x", kind: "family", value: UNCLASSIFIED, n: 1 }), false);
  assert.equal(relevantTag(LIB, { id: "x", label: "x", kind: "family", value: "krea2", n: 3 }), true,
    "引擎家族表里有这一家");
  assert.equal(relevantTag(BIG, { id: "x", label: "x", kind: "family", value: "legacy", n: 210 }), false,
    "签名名字不在 manifest 家族表里（验收数 0）：落更多");
  assert.equal(relevantTag(LIB, { id: "x", label: "x", kind: "family", value: "没这一家", n: 0 }), false);
  assert.equal(relevantTag(LIB, { id: "x", label: "x", kind: "role", value: "tae", n: 1 }), false,
    "附属位（TAE / 放大器 / LLM）落更多");
  assert.deepEqual(CORE_ROLES, ["dit", "te", "vae", "lora"]);
});

ok("胶囊有上限，多家族不再铺成两大行", () => {
  const many = {
    ...LIB,
    families: Array.from({ length: 14 }, (_, i) => ({
      family: `fam${i}`, display: `Fam ${i}`, count: 20 - i, main_count: 5, size_gb: 20,
      supported: true, verified_count: 3, sources: { meta: 3 },
    })),
  };
  const s = chipSplit(many, false);
  assert.equal(s.chips.length, CHIP_LIMIT, "常驻胶囊截到上限（主模型 + 全部 + 前 8 家）");
  assert.ok(chipIds(s).includes(MAIN_TAG) && chipIds(s).includes(ALL_TAG), "上限里保住主模型与全部");
  assert.ok(s.folded.length > 0, "超出的落更多标签");
});

ok("「更多标签」展开 = 同一份全铺，收起那叠清空", () => {
  const open = chipSplit(LIB, true);
  assert.equal(open.chips.length, buildTags(LIB).length, "展开就是全量，不是第二套数据");
  assert.equal(open.folded.length, 0);
  const hidden = tagId("family", UNCLASSIFIED);
  assert.ok(chipSplit(LIB, false).folded.some((x) => x.id === hidden), "收起那一叠带着 id");
  assert.equal(pickTag(open.chips, hidden).id, hidden, "展开后深链那一枚落得下去（id 是同一份）");
});

ok("家族卡收起：未分类与未验收的大坨不铺行", () => {
  const rows = rowsFor(BIG, { id: ALL_TAG, label: "", kind: "all", value: "", n: BIG.total });
  const fold = foldGroups(BIG, groupOrder(BIG, rows), {});
  assert.ok(!fold.open.includes(UNCLASSIFIED), "未分类默认收起");
  assert.ok(!fold.open.includes("legacy"), "未验收的 210 项大坨默认收起");
  assert.ok(fold.open.includes("krea2"), "引擎验收过的家照铺（360 项也不收）");
  assert.ok(fold.folded.some((f) => f.family === UNCLASSIFIED), "未分类在收起那一叠");
  assert.ok(fold.folded.some((f) => f.family === "legacy"), "未验收的 210 项大坨在收起那一叠");
  assert.equal(fold.folded.length, 2);
  assert.equal(fold.folded.find((f) => f.family === UNCLASSIFIED).count, 443, "汇总行要说清收起了几项");
});

ok("家族卡收起吃整家真值，不吃过滤后的条数", () => {
  const fold = foldGroups(LIB, [UNCLASSIFIED], {});
  assert.deepEqual(fold.folded.map((f) => f.family), [UNCLASSIFIED],
    "过滤后只剩 1 行也照样收（判据是整家 443 项那一发）");
  assert.equal(foldGroups(BIG, groupOrder(BIG, []), {}).open.length, 0, "没行就没有卡");
  const verifiedBig = {
    ...LIB,
    families: [{ family: "big", display: "Big", count: FOLD_GROUP_LIMIT + 1, main_count: 2,
      size_gb: 400, supported: true, verified_count: 2, sources: { meta: 2 } }],
  };
  assert.deepEqual(foldGroups(verifiedBig, ["big"], {}).open, ["big"],
    "验收过的家再大也不收：收的是引擎认不出的大坨");
});

ok("搜索词与手动展开自动展开收起的卡（不让人对着「没有匹配项」猜）", () => {
  const order = groupOrder(BIG, [row({ family: UNCLASSIFIED })]);
  assert.ok(foldGroups(BIG, order, { term: "vae" }).open.includes(UNCLASSIFIED), "有搜索词就全展开");
  assert.ok(foldGroups(BIG, order, { showAll: true }).open.includes(UNCLASSIFIED), "「展开全部」全展开");
  assert.ok(foldGroups(BIG, order, { opened: [UNCLASSIFIED] }).open.includes(UNCLASSIFIED), "逐家展开记在页里");
  assert.deepEqual(foldGroups(BIG, order, { opened: [] }).folded.map((f) => f.family), [UNCLASSIFIED],
    "没展开过就照收");
});

ok("模型库页接上两把收起：默认不铺未分类卡、计数进摘要行", () => {
  const page = srcOf("../../src/views/models.ts");
  assert.ok(page.includes("chipSplit(data, showMore)"), "胶囊条吃收起后的那一叠");
  assert.ok(page.includes("foldGroups(data, groupOrder(data, rows)"), "家族卡吃分组收起");
  assert.ok(page.includes("for (const fam of fold.open)"), "只铺展开的那几家");
  assert.ok(page.includes("foldBar(fold.folded"), "收起的那几家铺成一行汇总");
  assert.ok(page.includes("更多标签 · {0}") && page.includes('t("收起标签")'), "展开位是一枚胶囊，不是弹窗");
  assert.ok(page.includes("neo_studio_modelhub_more"), "展开态记住（隐私模式落本次会话）");
  assert.ok(page.includes("已收起 {0} 家 · {1} 项"), "摘要行说清显示了几项、收起了几家几项");
  assert.ok(page.includes("new Set(chipSplit(data, false).folded.map((x) => x.id))")
    && page.includes("foldedIds.has(pickedTag.id)"),
    "深链直达收起那一枚时自动展开（比 id，不比两回 buildTags 的引用）");
  const css = srcOf("../../src/styles.css");
  assert.ok(/\.ns-modelhub-fold\s*\{/.test(css) && css.includes(".ns-modelhub-more-chip"), "汇总行与展开位有样式落点");
});

/* ---------------- M16 续：缺口清单（引擎侧 catalog × 本机清单）与补齐视图 ---------------- */

const gapItem = (over) => ({
  id: "krea2/dit", family: "krea2", role: "dit", kind: "main", group: "core",
  required: true, category: "diffusion_models/Krea2",
  files: ["krea2_turbo_int8_convrot.safetensors"], alt_files: ["krea2_turbo_nvfp4.safetensors"],
  size_gb: 12.6, vram_gb: 12, note: "", sources: [
    { source: "modelscope", repo: "Comfy-Org/Krea-2", path: "" },
    { source: "huggingface", repo: "Comfy-Org/Krea-2", path: "" }],
  present: true,
  found: { rel: "diffusion_models/Krea2/krea2_turbo_nvfp4.safetensors", path: "F:/models/x",
           name: "krea2_turbo_nvfp4.safetensors", size_gb: 7.15, matched: "alt",
           quant_form: "nvfp4", family_source: "meta" },
  engine_family_ready: true, ...over,
});

const GAPS = {
  success: true, code: "", path: "catalog/models.json", version: 1, warnings: [],
  model_root: "F:/models",
  items: [
    gapItem({}),
    gapItem({ id: "krea2/te", role: "te", kind: "te", category: "text_encoders",
              files: ["qwen3vl_4b_fp8_scaled.safetensors"], alt_files: [], size_gb: 4.9,
              present: false, found: null }),
    gapItem({ id: "krea2/tae", role: "tae", kind: "aux", group: "extra", required: false,
              category: "vae_approx", files: ["taeh3.safetensors"], alt_files: [], size_gb: 0.02,
              present: false, found: null }),
  ],
  families: [{ family: "krea2", total: 3, missing: 2, required_missing: 1,
               missing_ids: ["krea2/te", "krea2/tae"], missing_gb: 4.92, max_vram_gb: 12,
               blocking: true, engine_family_ready: true }],
  missing_total: 2, required_missing: 1, missing_gb: 4.92,
  family_of_item: { "krea2/dit": "krea2", "krea2/te": "krea2", "krea2/tae": "krea2" },
};

ok("缺口清单读不到就是「不可用」，不装成没缺口", () => {
  assert.equal(usable(null), null);
  assert.equal(usable({ ...GAPS, success: false, code: "catalog_missing" }), null);
  assert.equal(usable(GAPS), GAPS);
  assert.equal(gapBadge({ ...GAPS, families: [] }, "krea2"), null);
  assert.equal(familyGap(null, "krea2"), null);
});

ok("家族卡的缺口徽标只数缺的那几条，必需缺才算阻塞", () => {
  const badge = gapBadge(GAPS, "krea2");
  assert.equal(badge.n, 2);
  assert.equal(badge.gb, 4.92);
  assert.equal(badge.blocking, true);
  assert.equal(gapBadge(GAPS, "没有这一家"), null, "清单里没有的家族不摆徽标");
  const onlyExtra = { ...GAPS, families: [{ ...GAPS.families[0], required_missing: 0, blocking: false }] };
  assert.equal(gapBadge(onlyExtra, "krea2").blocking, false, "只缺可选件 = 催办不阻塞");
});

ok("补齐面板排序：缺的排前面、必需的排最前、角色照出厂顺序", () => {
  const items = gapItemsOf(GAPS, "krea2");
  assert.deepEqual(items.map((i) => i.id), ["krea2/dit", "krea2/te", "krea2/tae"]);
  assert.deepEqual(missingItems(items).map((i) => i.id), ["krea2/te", "krea2/tae"]);
  assert.deepEqual(presentItems(items).map((i) => i.id), ["krea2/dit"]);
  assert.equal(gapItemsOf(GAPS, "").length, 3, "空家族 = 全部");
});

ok("双源 URL 照参考端形状：MS resolve/master、HF resolve/main，只认到仓库时给整仓浏览", () => {
  const ms = { source: "modelscope", repo: "Comfy-Org/Krea-2", path: "diffusion_models/a.safetensors" };
  const hf = { source: "huggingface", repo: "Comfy-Org/Krea-2", path: "diffusion_models/a.safetensors" };
  assert.equal(gapUrl(ms),
    "https://modelscope.cn/models/Comfy-Org/Krea-2/resolve/master/diffusion_models/a.safetensors");
  assert.equal(gapUrl(hf),
    "https://huggingface.co/models/Comfy-Org/Krea-2/resolve/main/diffusion_models/a.safetensors");
  assert.equal(gapUrl(hf, "https://hf-mirror.com/"),
    "https://hf-mirror.com/models/Comfy-Org/Krea-2/resolve/main/diffusion_models/a.safetensors",
    "HF 端点可换镜像站（参考端同一发）");
  const repoOnly = { source: "modelscope", repo: "Comfy-Org/MiniMax-H3", path: "" };
  assert.equal(isRepoBrowse(repoOnly), true);
  assert.equal(gapUrl(repoOnly), "https://modelscope.cn/models/Comfy-Org/MiniMax-H3/resolve/master",
    "path 为空不编造文件名 URL");
  assert.equal(repoBrowseUrl(repoOnly), "https://modelscope.cn/models/Comfy-Org/MiniMax-H3");
});

ok("行徽标吃缺口清单：目录对 + 文件名对（备选档也算），本机齐的那条不摆", () => {
  const indexes = gapRowIndexes(GAPS);
  assert.equal(rowGapId(GAPS, indexes, { family: "krea2", dir: "text_encoders",
    name: "qwen3vl_4b_fp8_scaled.safetensors" }), "krea2/te");
  assert.equal(rowGapId(GAPS, indexes, { family: "krea2", dir: "diffusion_models/Krea2",
    name: "krea2_turbo_nvfp4.safetensors" }), "", "本机已有（备选档顶的）不摆徽标");
  assert.equal(rowGapId(GAPS, indexes, { family: "krea2", dir: "other",
    name: "qwen3vl_4b_fp8_scaled.safetensors" }), "", "目录不对不算这一条");
  assert.equal(rowGapId(null, indexes, { family: "krea2", dir: "text_encoders",
    name: "qwen3vl_4b_fp8_scaled.safetensors" }), "", "清单不可用就不摆");
});

ok("首启自动进入只看必需项：只缺可选件不弹窗", () => {
  assert.equal(autoFillGaps(GAPS), true);
  assert.equal(autoFillGaps({ ...GAPS, required_missing: 0 }), false);
  assert.equal(autoFillGaps(null), false);
});

ok("补齐视图落在模型页里：view=fill 深链 + 家族卡徽标 + 读侧一条 GET", () => {
  const page = srcOf("../../src/views/models.ts");
  assert.ok(page.includes('ctx.query.view ?? ""') && page.includes('=== "fill"'), "view=fill 是模型页的第二视图");
  assert.ok(page.includes("drawFill()"), "补齐视图有自己的绘制分支");
  assert.ok(page.includes("gapFamilyCard(f)"), "逐家铺缺的那几条");
  assert.ok(page.includes("gapChip(fam)"), "家族卡带缺口徽标");
  assert.ok(page.includes("gapRowChip(r)"), "模型行带缺口徽标");
  assert.ok(page.includes("#/models?view=fill"), "徽标深链进补齐视图");
  assert.ok(page.includes("engine.modelGaps()"), "读侧走 GET /studio/models/gaps");
  assert.ok(page.includes("search.hidden = fillView") && page.includes("chips.hidden = fillView"),
    "补齐视图收起列表用的搜索格与胶囊条");
  const api = srcOf("../../src/engine.ts");
  assert.ok(api.includes('call<ModelGaps>("/studio/models/gaps")'), "接口注册在 engine.ts");
  assert.ok(api.includes("required_missing: number") && api.includes("engine_family_ready: boolean"),
    "类型接住阻塞位与内核认家位");
  const css = srcOf("../../src/styles.css");
  assert.ok(/\.ns-modelhub-gap\s*\{/.test(css) && css.includes(".ns-modelhub-src-link"),
    "缺口徽标与双源下载口有样式落点");
});

ok("「扫描中…」是占位符：清单到手就摘掉，不留在盘上装一直在扫描", () => {
  const page = srcOf("../../src/views/models.ts");
  assert.ok(page.includes('const scanning = el("p"'), "占位符有名字（不是匿名节点）");
  assert.ok(page.includes("scanning.remove()"), "成功路径上摘掉它（draw() 只清 groups，占位符不自清）");
  assert.ok(page.indexOf("scanning.remove()") > page.indexOf("await modelLibrary(false)"),
    "摘在清单到手之后，且与铺列表同一轮（不是一句挂在九百行之上的「扫描中」）");
  assert.ok(page.includes("clear(list.body)") && page.includes("errorBox("),
    "读失败那一条走整块清掉再摆错误码，同样不留残句");
});

/* ---- M16 续：出图结果直接上结果区（SSE 收口口径 + 结果区滚动档 + 打开页面恢复）----
 * 根因两层：壳的 `progress` 载荷剥掉 artifacts，页面一看见 "succeeded"
 * 就关流（views/image.ts / views/video.ts）—— 于是「已完成 · 0 张」+ 空舞台，图在库与队列面板里躺着。
 * 判据住在 lib/job-stream.ts：事件收口、产物出处、结果区滚动档、历史恢复。 */
const J = await import("../../.tmp-m7/lib/job-stream.js");

ok("事件收口只认带产物的那一份：progress 报成功没带产物就等 final，final 与 timeout 一律收口", () => {
  assert.equal(J.runOutcome("progress", "queued", []), "run");
  assert.equal(J.runOutcome("progress", "running", []), "run");
  assert.equal(J.runOutcome("progress", "succeeded", []), "await-final");
  assert.equal(J.runOutcome("progress", "succeeded", ["a.png"]), "close");
  assert.equal(J.runOutcome("final", "succeeded", []), "close");
  assert.equal(J.runOutcome("final", "succeeded", ["a.png"]), "close");
  assert.equal(J.runOutcome("progress", "failed", []), "close");
  assert.equal(J.runOutcome("progress", "cancelled", []), "close");
  assert.equal(J.runOutcome("timeout", "running", []), "close");
});

ok("产物出处：sidecar 的 .json 不算一张，事件空了吃作业快照那一份（老壳与丢事件不空手）", () => {
  assert.deepEqual(J.mediaNamesOf(["a.png", "a.json"]), ["a.png"]);
  assert.deepEqual(J.pickMediaNames(["a.png", "a.json"], ["b.png"]), ["a.png"]);
  assert.deepEqual(J.pickMediaNames(["a.json"], ["b.mp4", "b.json"]), ["b.mp4"]);
  assert.deepEqual(J.mediaNamesOf(null), []);
});

ok("结果区滚动档：留最近 7 发，新的一发进来摘掉最旧那一发整批，空的一发不进档", () => {
  let batches = [];
  const dropped = [];
  for (let i = 1; i <= 8; i++) {
    const res = J.pushBatch(batches, { meta: "m" + i, names: ["f" + i + ".png"] });
    batches = res.batches;
    dropped.push(...res.dropped);
  }
  assert.equal(batches.length, J.RESULT_BATCH_LIMIT);
  assert.deepEqual(J.flattenBatches(batches), ["f8.png", "f7.png", "f6.png", "f5.png", "f4.png", "f3.png", "f2.png"]);
  assert.deepEqual(dropped, ["f1.png"], "只有第 8 发摘掉最旧那一发");
  const empty = J.pushBatch(batches, { meta: "m9", names: [] });
  assert.deepEqual(empty.batches, batches, "空的一发不进档");
  assert.deepEqual(empty.dropped, []);
});

ok("删掉一张：那一发空了就整发从档里收掉（留一堆空壳会让「最近 N 发」说谎）", () => {
  const b = [{ meta: "x", names: ["a.png", "b.png"] }, { meta: "y", names: ["c.png"] }];
  const one = J.dropFromBatches(b, "b.png");
  assert.equal(one.length, 2);
  assert.deepEqual(J.flattenBatches(one), ["a.png", "c.png"]);
  const all = J.dropFromBatches(one, "c.png");
  assert.equal(all.length, 1);
  assert.deepEqual(all[0].names, ["a.png"]);
});

ok("打开页面恢复最近几发：只吃本页成功的、成片还在盘上的，细注吃历史行里的参数", () => {
  const rows = [
    { job_id: "j5", page: "image", status: "succeeded", family: "z_image",
      request: { width: 1024, height: 1024, seed: 5 }, artifacts: ["a.png", "a.json"] },
    { job_id: "j4", page: "image", status: "succeeded", family: "flux2", missing: true,
      request: {}, artifacts: ["b.png"] },
    { job_id: "j3", page: "image", status: "failed", request: {}, artifacts: [] },
    { job_id: "j2", page: "video", status: "succeeded", family: "wan2",
      request: { width: 1280, height: 720 }, artifacts: ["c.mp4", "c.json"] },
    { job_id: "j1", page: "image", status: "succeeded", family: "z_image",
      request: {}, artifacts: ["d.png"] },
  ];
  const got = J.restoreBatches(rows, "image");
  assert.equal(got.length, 2, "失败的、成片不在的、别的页的都不铺");
  assert.deepEqual(got[0].names, ["a.png"]);
  assert.deepEqual(got[1].names, ["d.png"]);
  assert.ok(got[0].meta.includes("1024×1024") && got[0].meta.includes("种子 5"), "细注吃历史行里的参数");
  assert.ok(got[1].meta.includes("z_image") && !got[1].meta.includes("种子"), "没参数的行只说家族");
  assert.equal(J.restoreBatches(rows, "image", 1).length, 1, "恢复也 capped 在几发之内");
  assert.deepEqual(J.restoreBatches(rows, "video")[0].names, ["c.mp4"]);
});

ok("出图页吃这一套：判据收口 + 产物兜底 + 打开页面恢复，不再吃没有产物的 progress 就关流", () => {
  const page = srcOf("../../src/views/image.ts");
  assert.ok(page.includes("runOutcome("), "收口口径走 lib/job-stream");
  assert.ok(!page.includes("(_kind, snap)"), "事件名要吃到（不再一看见终态就闭流）");
  assert.ok(page.includes("engine.job("), "事件没带产物时补一发全快照兜底");
  assert.ok(page.includes("void restoreResults()"), "打开页面先铺最近几发");
  assert.ok(page.includes("pushBatch(") && page.includes("dropFromBatches("), "滚动档与删卡收口");
});

ok("出片页同一套（「已完成 · 0 段」与出图页同一条根因）", () => {
  const page = srcOf("../../src/views/video.ts");
  assert.ok(page.includes("runOutcome("), "收口口径走 lib/job-stream");
  assert.ok(!page.includes("(_kind, snap)"), "事件名要吃到");
  assert.ok(page.includes("engine.job("), "产物兜底同一发");
  assert.ok(page.includes("void restoreResults()"), "打开页面先铺最近几发");
  assert.ok(page.includes("pushBatch(") && page.includes("dropFromBatches("), "滚动档与删卡收口");
});


console.log(`models: ok（${n} 条）`);

