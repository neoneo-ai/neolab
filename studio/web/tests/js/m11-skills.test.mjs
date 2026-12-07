/**
 * M11 技能页判据（纯逻辑 + 页面契约）：两池闸门 / 筛子 / 上限计数 / 默认参数白名单 / 空态 / 删除两段。
 *
 * 钉的是 lib/skills-view.ts 那一层（请求与 DOM 在 views/skills.ts，不进 Node）。与后端
 * app/neostudio/skills.py 逐字对齐的三处：
 *   1) 两池：presets 预设只读、custom 用户可写 —— 界面照抄后端的 read_only，不自己判池名；
 *      后端同一处挡（save/delete 预设池给 403），界面先把那颗钮收掉；
 *   2) 上限：正文 20000 字、标题 60 字、说明 200 字 —— 夹取在后端，这一层只负责写之前说清；
 *   3) 默认参数白名单九项（DEFAULT_KEYS）：白名单外的键后端整份忽略，界面不铺（铺了就是填了也丢）。
 * 技能读写要真服务，由后端判据 tests/test_skills.py 与 tests/test_llm.py 跑（133 条全通）；本文件只钉纯逻辑与页面契约。
 * 跑法：npm run test:js
 */
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import {
  SKILL_BODY_MAX, SKILL_CATEGORIES, SKILL_CATEGORY_FALLBACK, SKILL_DEFAULT_FIELDS, SKILL_DESC_MAX,
  SKILL_GEN_CATEGORIES, SKILL_POOLS, SKILL_TITLE_MAX, filterSkillRows, groupSkillRows,
  skillCategoryChips, skillCategoryKeys, skillCategoryLabel, skillCategoryOf, skillCategoryOptions,
  skillCharsOver, skillCharsText, skillCountText, skillDefaultKeys, skillDefaultsForm,
  skillDefaultsPatch, skillDefaultsSummary, skillDeleteFirstLabel, skillDeleteFirstTitle, skillEmptyText,
  skillMetaText, skillPoolLabel, skillSourceLabel, skillTitle, skillWritable,
} from "../../.tmp-m7/lib/skills-view.js";
import { EN } from "../../.tmp-m7/lib/i18n-en.js";

let n = 0;
const ok = (label, fn) => { fn(); n += 1; console.log(`  ok  ${label}`); };
const srcOf = (rel) => readFileSync(fileURLToPath(new URL(rel, import.meta.url)), "utf8");
const backendSrc = srcOf("../../../app/neostudio/skills.py");

const row = (over = {}) => ({
  id: "skill-a", title: "写实", desc: "皮肤质感", source: "custom", defaults: {},
  size: 120, chars: 120, modified: 1, read_only: false,
  category: "custom", tags: [], inputs: [], max_tokens: 0, result_key: "", ...over,
});

/* ---------------- 上限与白名单：与后端逐字对齐 ---------------- */

ok("三条上限与后端同值：正文 20000 / 标题 60 / 说明 200", () => {
  assert.equal(SKILL_BODY_MAX, 20000);
  assert.equal(SKILL_TITLE_MAX, 60);
  assert.equal(SKILL_DESC_MAX, 200);
  assert.ok(backendSrc.includes("BODY_MAX = 20000"), "后端正文上限改了，前端没跟上");
  assert.ok(backendSrc.includes("TITLE_MAX = 60"), "后端标题上限改了，前端没跟上");
  assert.ok(backendSrc.includes("DESC_MAX = 200"), "后端说明上限改了，前端没跟上");
});

ok("默认参数行就是后端 DEFAULT_KEYS 那九项，一项不多一项不少", () => {
  const declared = backendSrc.match(/DEFAULT_KEYS = \(([^)]*)\)/);
  assert.ok(declared, "后端 DEFAULT_KEYS 读不到");
  const backendKeys = declared[1].split(",").map((s) => s.trim().replace(/^"|"$/g, "")).filter(Boolean);
  assert.deepEqual(SKILL_DEFAULT_FIELDS.map((f) => f.key), backendKeys);
  assert.deepEqual(skillDefaultKeys(), backendKeys);
});

/* ---------------- 两池闸门 ---------------- */

ok("只读闸门抄后端的 read_only：预设池不铺写钮，自定义池照写", () => {
  assert.equal(skillWritable(row()), true);
  assert.equal(skillWritable(row({ source: "presets", read_only: true })), false);
  assert.equal(skillWritable(row({ read_only: true })), false, "后端说只读就只读，不自己判池名");
  assert.equal(skillSourceLabel("presets"), "预设");
  assert.equal(skillSourceLabel("custom"), "自定义");
  assert.equal(skillPoolLabel("all"), "全部");
  assert.deepEqual(SKILL_POOLS, ["all", "custom", "presets"]);
});

/* ---------------- 筛子与计数 ---------------- */

ok("筛子吃 id / 标题 / 说明，池子筛子认 source", () => {
  const rows = [
    row(),
    row({ id: "skill-b", title: "胶片", desc: "颗粒", source: "presets", read_only: true }),
    row({ id: "skill-c", title: "赛博", desc: "霓虹夜景", source: "custom" }),
  ];
  assert.deepEqual(filterSkillRows(rows, { query: "", pool: "all" }).map((r) => r.id),
    ["skill-a", "skill-b", "skill-c"]);
  assert.deepEqual(filterSkillRows(rows, { query: "", pool: "presets" }).map((r) => r.id), ["skill-b"]);
  assert.deepEqual(filterSkillRows(rows, { query: "霓虹", pool: "all" }).map((r) => r.id), ["skill-c"]);
  assert.deepEqual(filterSkillRows(rows, { query: "SKILL-B", pool: "all" }).map((r) => r.id), ["skill-b"],
    "搜索词大小写不敏感");
  assert.deepEqual(filterSkillRows(rows, { query: "没有这个词", pool: "all" }), []);
  assert.deepEqual(filterSkillRows(rows, { query: "胶片", pool: "custom" }), [],
    "池子筛子先于搜索词：预设池的词在自定义筛子下不该出现");
});

ok("计数行把两池分开报，正文计数在超上限时改口", () => {
  const rows = [row(), row({ id: "b", source: "presets", read_only: true })];
  const count = skillCountText(rows);
  assert.ok(count.includes("2 条") && count.includes("自定义 1") && count.includes("预设 1"));
  assert.ok(skillCharsText(120).includes("120 / 20000"));
  assert.equal(skillCharsOver(120), false);
  assert.equal(skillCharsOver(SKILL_BODY_MAX), false, "正好压线不算超");
  assert.equal(skillCharsOver(SKILL_BODY_MAX + 1), true);
  assert.ok(skillCharsText(SKILL_BODY_MAX + 1).includes("超上限"));
});

ok("卡面标题：标题与 id 同名只写一次，空标题回落 id", () => {
  assert.equal(skillTitle(row()), "写实");
  assert.equal(skillTitle(row({ title: "skill-a" })), "skill-a");
  assert.equal(skillTitle(row({ title: "" })), "skill-a");
});

/* ---------------- 默认参数：摘要 / 初值 / 请求体 ---------------- */

ok("默认参数摘要只报写了的那几项，一项没写就是「不带默认参数」", () => {
  assert.equal(skillDefaultsSummary({}), "不带默认参数");
  assert.equal(skillDefaultsSummary(null), "不带默认参数");
  const line = skillDefaultsSummary({
    family: "sd3", width: 1024, height: 576, steps: 30, cfg: 3.5, count: 2, duration: 6, fps: 24, seed: 7,
  });
  for (const piece of ["sd3", "1024×576", "30 步", "CFG 3.5", "2 张", "6 秒", "24 fps", "种子 7"]) {
    assert.ok(line.includes(piece), `摘要缺 ${piece}：${line}`);
  }
  assert.ok(!skillDefaultsSummary({ seed: -1 }).includes("种子"), "seed=-1 是随机，不报「种子 -1」");
  assert.ok(skillDefaultsSummary({ cfg: 0 }).includes("CFG 0"), "cfg=0 是写了的值，不能当没写");
});

ok("默认参数初值：没写的格留空，不铺 0（0 会被读成「用户写了 0」）", () => {
  const form = skillDefaultsForm({ width: 1024, seed: -1 });
  assert.equal(form.width, "1024");
  assert.equal(form.seed, "-1");
  assert.equal(form.height, "");
  assert.equal(form.family, "");
  assert.equal(Object.keys(form).length, SKILL_DEFAULT_FIELDS.length, "每一格都要有初值位");
  assert.deepEqual(skillDefaultsForm({}), skillDefaultsForm(null));
});

ok("默认参数请求体：空串不发、非数字不发、0 照发", () => {
  assert.deepEqual(skillDefaultsPatch({}), {});
  assert.deepEqual(skillDefaultsPatch({ family: "  ", width: "", steps: "" }), {});
  const patch = skillDefaultsPatch({ family: "sd3", width: "1024", cfg: "0", count: "abc", seed: "-1" });
  assert.deepEqual(patch, { family: "sd3", width: 1024, cfg: 0, seed: -1 });
  assert.equal(Object.prototype.hasOwnProperty.call(patch, "count"), false, "非数字不进请求体");
  const form = skillDefaultsPatch(skillDefaultsForm({ family: "sd3", width: 1024 }));
  assert.deepEqual(form, { family: "sd3", width: 1024 }, "初值 → 请求体要原样回来");
});

/* ---------------- 空态与删除两段 ---------------- */

ok("空态分两件事：池子空的与筛子筛空的，一句「暂无」盖不住", () => {
  const empty = skillEmptyText({ total: 0, query: "" });
  assert.ok(empty.includes("还没有技能"));
  const filtered = skillEmptyText({ total: 12, query: "没有这个词" });
  assert.ok(filtered.includes("筛子"), "筛空了要说清是筛子的事");
  assert.notEqual(empty, filtered);
});

ok("删除按两次：第一发只换文案，第二发才落 delete", () => {
  assert.equal(skillDeleteFirstLabel(), "确认删除");
  assert.ok(skillDeleteFirstTitle().includes("再按一次"));
  const page = srcOf("../../src/views/skills.ts");
  assert.ok(page.includes("skillDeleteFirstLabel()"), "技能页删除钮要走两段确认");
  assert.ok(page.includes("skillsDelete("), "技能页要有 delete 那一发");
});

/* ---------------- 分类表（键名与顺序逐字照源端 CATEGORY_LABELS / 后端 CATEGORIES） ---------------- */

const quoted = (raw) => raw.split(",").map((s) => s.trim().replace(/^"|"$/g, "")).filter(Boolean);

ok("分类键名与顺序与后端 CATEGORIES 逐字一致，隐藏的三类与 GEN_CATEGORIES 一致", () => {
  const declared = backendSrc.match(/CATEGORIES = \(\s*([\s\S]*?)\)/);
  assert.ok(declared, "后端 CATEGORIES 读不到");
  assert.deepEqual(skillCategoryKeys(), quoted(declared[1]));
  assert.deepEqual(SKILL_CATEGORIES.map((s) => s.order), [0, 1, 2, 3, 4, 5, 6, 7]);
  const gen = backendSrc.match(/GEN_CATEGORIES = \(([^)]*)\)/);
  assert.ok(gen, "后端 GEN_CATEGORIES 读不到");
  assert.deepEqual(SKILL_GEN_CATEGORIES, quoted(gen[1]));
  assert.deepEqual(SKILL_CATEGORIES.filter((s) => s.hidden).map((s) => s.key), SKILL_GEN_CATEGORIES);
});

ok("分类标签全在英文字典里：切英文不露中文", () => {
  for (const spec of SKILL_CATEGORIES) {
    assert.ok(EN[spec.label()], `英文字典缺「${spec.label()}」`);
  }
  assert.ok(EN["未分类"], "英文字典缺「未分类」");
  assert.ok(EN["全部分类"], "英文字典缺「全部分类」");
});

ok("分类标签是中文原文（i18n 的 key 就是中文原文）", () => {
  assert.equal(skillCategoryLabel("image_enhance"), "图像提示词增强");
  assert.equal(skillCategoryLabel("video_enhance"), "视频提示词增强");
  assert.equal(skillCategoryLabel("task"), "任务");
  assert.equal(skillCategoryLabel("nope"), "未分类");
});

ok("认不出的分类落 image_enhance：不给一条技能在分组里消失", () => {
  assert.equal(skillCategoryOf(row({ category: "vision" })), "vision");
  assert.equal(skillCategoryOf(row({ category: " VISION " })), "vision", "键名两侧夹空白与大写");
  assert.equal(skillCategoryOf(row({ category: "" })), SKILL_CATEGORY_FALLBACK);
  assert.equal(skillCategoryOf(row({ category: "made_up" })), SKILL_CATEGORY_FALLBACK);
});

ok("分组按表里的顺序铺，空档不出标题", () => {
  const rows = [
    row({ id: "v2", category: "video_enhance" }),
    row({ id: "i1", category: "image_enhance" }),
    row({ id: "i2", category: "image_enhance" }),
    row({ id: "c", category: "custom" }),
    row({ id: "u", category: "made_up" }),
  ];
  const groups = groupSkillRows(rows);
  assert.deepEqual(groups.map((g) => g.key), ["image_enhance", "video_enhance", "custom"],
    "顺序照表（image_enhance 在 video_enhance 前），不是按数据来的");
  assert.deepEqual(groups[0].rows.map((r) => r.id), ["i1", "i2", "u"], "认不出的那条落进 fallback 那一组");
  assert.equal(groups[0].label, "图像提示词增强");
  assert.deepEqual(groupSkillRows([]), [], "空档不出标题");
});

ok("分类筛子与池子筛子叠在一起，不传 category 照旧全给", () => {
  const rows = [
    row({ id: "a", title: "写实", category: "image_enhance" }),
    row({ id: "b", title: "胶片", category: "video_enhance", source: "presets", read_only: true }),
    row({ id: "c", title: "赛博", category: "custom" }),
  ];
  assert.deepEqual(filterSkillRows(rows, { query: "", pool: "all", category: "video_enhance" }).map((r) => r.id),
    ["b"]);
  assert.deepEqual(filterSkillRows(rows, { query: "", pool: "custom", category: "image_enhance" }).map((r) => r.id),
    ["a"]);
  assert.deepEqual(filterSkillRows(rows, { query: "", pool: "presets", category: "image_enhance" }), [],
    "两个筛子叠在一起就是交集");
  assert.deepEqual(filterSkillRows(rows, { query: "赛博", pool: "all", category: "custom" }).map((r) => r.id),
    ["c"]);
  assert.deepEqual(filterSkillRows(rows, { query: "", pool: "all" }).map((r) => r.id), ["a", "b", "c"],
    "不传 category 就是全部：老调用点不改也对");
});

ok("分类档只铺当前筛得出来的那些，一条都不藏（含隐藏的三类真有用时）", () => {
  const rows = [
    row({ id: "a", category: "image_enhance" }),
    row({ id: "b", category: "video_enhance" }),
    row({ id: "g", category: "video_gen" }),
  ];
  assert.deepEqual(skillCategoryChips(rows), ["all", "image_enhance", "video_enhance", "video_gen"],
    "顺序照表；隐藏的三类真随包带出来也要铺出来，不给一条摸不到的技能");
  assert.deepEqual(skillCategoryChips([]), ["all"]);
});

ok("编辑面板的分类档：隐藏的三类不进下拉，编辑本来就在那一档时补进来", () => {
  const opts = skillCategoryOptions();
  assert.deepEqual(opts.map((o) => o.value), ["image_enhance", "video_enhance", "vision", "custom", "task"]);
  assert.ok(!opts.some((o) => o.value === "image_gen"), "本引擎没有模板执行层，生图那一档不进下拉");
  const withHidden = skillCategoryOptions("video_gen");
  assert.ok(withHidden.some((o) => o.value === "video_gen"), "这条技能现在的档要在下拉里看得见");
  assert.equal(skillCategoryOptions("nope").length, opts.length, "自造的档不补进下拉");
});

ok("卡面第二行只报 frontmatter 真写了的那几项，全空就不占行", () => {
  assert.equal(skillMetaText(row()), "");
  const line = skillMetaText(row({
    tags: ["增强", "普通", "国风", "第四项", "第五项"], inputs: ["image", "text"], max_tokens: 16384,
  }));
  assert.ok(line.includes("增强 / 普通 / 国风 / 第四项"), `tags 最多铺四项：${line}`);
  assert.ok(!line.includes("第五项"), "第五项不铺");
  assert.ok(line.includes("输入 image + text") && line.includes("声明 16384 tokens"), line);
  assert.equal(skillMetaText(row({ tags: null, inputs: undefined })), "", "坏形状不炸");
});

/* ---------------- 页面契约 ---------------- */

ok("技能页把分类铺齐：分组、筛子档、编辑面板下拉、只读时锁住、保存带 category", () => {
  const page = srcOf("../../src/views/skills.ts");
  assert.ok(page.includes("groupSkillRows("), "列表要按分类分组（源端技能管理器同一形态）");
  assert.ok(page.includes("skillCategoryChips("), "筛子要有分类档");
  assert.ok(page.includes("skillCategoryOptions("), "编辑面板要有分类下拉");
  assert.ok(page.includes("category: categoryIn.value"), "保存请求体要带 category");
  assert.ok(page.includes("categoryIn.disabled = true"), "预设技能那一格要锁住（只读口径一处出处）");
  assert.ok(page.includes("ns-sk-group") && page.includes("ns-sk-cat"), "类名照源端，不改名");
  assert.ok(page.includes("skillCategoryLabel("), "卡面与分组标题都走纯逻辑那一位的标签");
});

ok("技能页四发齐（list/load/save/delete），编辑前先 load 正文", () => {
  const page = srcOf("../../src/views/skills.ts");
  for (const call of ["studio.skillsList(", "studio.skillsLoad(", "studio.skillsSave(", "studio.skillsDelete("]) {
    assert.ok(page.includes(call), `技能页缺 ${call}`);
  }
  assert.ok(page.includes("skillCharsOver("), "正文计数要走纯逻辑那一位");
  assert.ok(page.includes("skillWritable("), "只读闸门要走纯逻辑那一位");
  assert.ok(!page.includes("confirm("), "不用原生 confirm：删除的确认在钮上两段落");
});

ok("预设池在界面上不铺写钮：只读口径只有一处出处（lib 那一层）", () => {
  const page = srcOf("../../src/views/skills.ts");
  const view = srcOf("../../src/lib/skills-view.ts");
  const gate = page.match(/skillWritable\(/g) || [];
  assert.ok(gate.length >= 2, "卡面与编辑窗都要认只读闸门");
  assert.ok(!page.includes("read_only"), "页面不自己判只读位：口径在 skills-view 那一层，铺两处就是两处会跑偏");
  assert.ok(view.includes("row.read_only"), "只读位由 skills-view 抄后端交回的 read_only");
  assert.ok(backendSrc.includes('source == "presets"'), "后端只读位认的是预设池");
});

ok("技能页进了路由与注册表：页签派生与渲染表都认这一页", () => {
  const registry = srcOf("../../src/lib/registry.ts");
  const main = srcOf("../../src/main.ts");
  const skillsApp = registry.match(/\{\s*id:\s*"skills"[\s\S]*?\}/);
  assert.ok(skillsApp, "注册表里没有技能页");
  assert.ok(skillsApp[0].includes("ready: true"), "技能页要标 ready 才出页签");
  assert.ok(main.includes("skills: renderSkills"), "路由渲染表里没有技能页");
  assert.ok(main.includes('import { renderSkills } from "./views/skills"'), "main.ts 没接技能页");
});

ok("技能页样式齐：卡片墙 / 池子筛子 / 默认参数格 / 计数 / 分类分组都在 styles.css 里", () => {
  const styles = srcOf("../../src/styles.css");
  for (const cls of [
    ".ns-sk", ".ns-sk-grid", ".ns-sk-card", ".ns-sk-chip", ".ns-sk-search", ".ns-sk-badge",
    ".ns-sk-defaults-grid", ".ns-sk-chars", ".ns-sk-readonly", ".ns-sk-empty",
    ".ns-sk-groups", ".ns-sk-group", ".ns-sk-group-title", ".ns-sk-group-name", ".ns-sk-cat",
    ".ns-sk-meta", ".ns-sk-cats",
  ]) {
    assert.ok(styles.includes(cls), `styles.css 缺 ${cls}`);
  }
  assert.ok(styles.includes(".ns-sk-chip.is-on"), "选中档的样式要认界面写的那一位（is-on）");
});

console.log(`\nM11 技能判据：${n} 条全绿`);
