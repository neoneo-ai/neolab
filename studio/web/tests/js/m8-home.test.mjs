/**
 * M8 首页壳判据：版式形状门 / 卡表派生 / 落位算法 / 深链解析。
 * 判据口径与 docs/migration-plan.md 的 M8 一节对齐：
 *   1) 一份坏版式不能让首页空屏——形状门给的是完整形状，不是空对象；
 *   2) 卡表只有注册表那一份，旧版式里的 recipe / skill / page 卡照读照跳，一条不丢；
 *   3) 落位算法（同板块换序、跨板块搬卡、移出后加回原位）在纯逻辑层判死——这三条在界面上
 *      表现为「拖到 A 落到 B」「加回来的卡换了位置」，是最难查的一类；
 *   4) 外链只认 http / https（前端 safeUrl、后端 _url、桌面壳 open_url 三处同口径）；
 *   5) 未落地的页不出卡、深链落回首页（M9–M12 的页在后端已有路由，前端还没有页）。
 * 跑法：npm run test:js（tsc --rootDir src --outDir .tmp-m7 编译 registry / home-layout / drag-reorder，
 *       再跑本目录的判据；不连后端——版式读写走注入的假 api）
 */
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { appById, homeCards, pageId, parseHash, SECTIONS, STUDIO_APPS } from "../../.tmp-m7/lib/registry.js";
import { EDIT_MODES } from "../../.tmp-m7/lib/edit-modes.js";
import {
  HOME_SECTIONS, HOME_CARDS, HERO_DEFAULT, HOME_TARGETS, FORM_TARGETS, LEGACY_TARGET,
  HOME_COLS, MAX_CUSTOM, MAX_CARDS, EDIT_MODE_CARDS, EDIT_MODE_HIDDEN, homePlacedCards, CARD_ICONS,
  PRESET_PAGES, PRESET_PROMPT_MAX, PRESET_LORA_MAX, PRESET_SUB_MAX, PRESET_TITLE_MAX,
  oneLine, safeUrl, urlHost, uniq, cardShapeForTarget, cardLanding, modelBaseName,
  isAutoCardLabel, isAutoCardSub, presetCardTags, presetCardSub, presetCardDetail, presetFamilyName,
  sectionOrder, layoutSections, homePlaced, sectionCards, visibleCards, presetCards,
  heroText, normalizeLayout, blankLayout,
  isCustomCard, moveCard, moveCardToSection, removeFromHome, deleteCustomCard,
  addPresetCard, newCard, cardFormIssue, commitCustomCard, updateCustomCard,
  loadHomeLayout, saveHomeLayout, resetHomeLayout,
} from "../../.tmp-m7/lib/home-layout.js";
import { clearPresetCache, familyDisplay, presetSeedFits, readPreset, setFamilyNames } from "../../.tmp-m7/lib/home-preset.js";
import { seedSummary, isEmptySeed, familyShortName } from "../../.tmp-m7/lib/gen-params.js";
import { slotIndexAt } from "../../.tmp-m7/lib/drag-reorder.js";

let n = 0;
const ok = async (label, fn) => { await fn(); n += 1; console.log(`  ok  ${label}`); };

/** 编辑模式卡的合法落点 = 模式表那一发（判据不照抄卡表，照抄等于自己判自己）。 */
const EDIT_MODE_IDS = EDIT_MODES.map((m) => m.id);

/** 一张合法自建卡：判据里反复用，字段与后端 custom 项同形状。 */
const card = (over = {}) => ({
  id: "custom_1", section: "create", title: "我的链接", sub: "打开外部链接",
  icon: "plug", target: "url", value: "", url: "https://example.com/x", ...over,
});
const ids = (list) => list.map((c) => c.id);

/* ---------- 卡表派生 ---------- */
await ok("首页卡就是注册表 homeCards 那一份（不多一张不少一张）", () => {
  const fromRegistry = homeCards();
  assert.deepEqual(HOME_CARDS.map((c) => c.id).sort(), Object.keys(fromRegistry).sort());
  for (const c of HOME_CARDS) {
    assert.deepEqual(c, fromRegistry[c.id], `卡 ${c.id} 与注册表派生不一致`);
    assert.ok(c.target === "page" || c.target === "edit", `卡 ${c.id} 的跳转类型不在注册表会派生的两种里`);
    assert.ok(SECTIONS.some((s) => s.id === c.section), `卡 ${c.id} 板块不在板块表里`);
    if (c.target === "edit") {
      // 编辑模式卡吃的是 lib/edit-modes.ts 的模式 id，不是一页：落点由编辑页自己认（认不出落默认档）
      assert.ok(EDIT_MODE_IDS.includes(c.value), `编辑模式卡 ${c.id} 指的模式不在模式表里`);
      continue;
    }
    const app = appById(c.value);
    assert.ok(app && app.ready, `卡 ${c.id} 指向未落地的页 ${c.value}`);
  }
});

await ok("未落地的页（M9–M12）不出卡，板块表与注册表同源", () => {
  for (const app of STUDIO_APPS) {
    if (app.section && !app.ready) {
      assert.ok(!HOME_CARDS.some((c) => c.id === (app.cardId || app.id)), `${app.id} 未落地却出了卡`);
    }
  }
  assert.deepEqual(HOME_SECTIONS.map((s) => s.id), SECTIONS.map((s) => s.id));
});

await ok("读门全收、写门三种：旧版式的 recipe/skill/app/edit 照读，弹窗只给落得了地的三发（外链 / 参数预设 / 编辑模式）", () => {
  assert.deepEqual(HOME_TARGETS, ["page", "url", "recipe", "skill", "app", "preset", "edit"]);
  assert.deepEqual(FORM_TARGETS, ["url", "preset", "edit"]);
  assert.equal(LEGACY_TARGET, "page");
  assert.equal(HOME_COLS.includes(0), true, "0 = 跟随窗口档位");
  // 配方与技能不在写门里：目标端没有导演页、技能页没有「选中这一发」的链，
  // 弹窗产出它们就是造一张点了落回首页的死卡（旧版式里存的照读，一条不丢）
  assert.ok(!FORM_TARGETS.includes("recipe") && !FORM_TARGETS.includes("skill"));
  // app 不在写门里：M18 那一版的 A 档应用清单已经拆掉（没有第二处真值要养），
  // 旧版式里那张应用卡照存照读——从读门里删掉等于一次保存把用户排好的卡丢掉
  assert.ok(!FORM_TARGETS.includes("app"), "界面不再产出应用卡");
  assert.deepEqual(PRESET_PAGES, ["image", "video"], "参数预设只落那两副参数面板所在的页");
});

/* ---------- 形状门：坏文件不空屏 ---------- */
await ok("垃圾版式回落的是一份完整形状（不是空对象）", () => {
  const junk = [null, undefined, "x", 42, [], { order: "nope", custom: "nope", hidden: 3, cols: 99, hero: "x", sections: {} }];
  for (const raw of junk) {
    const lay = normalizeLayout(raw);
    assert.deepEqual(lay.sections, []);
    assert.deepEqual(Object.keys(lay.order).sort(), SECTIONS.map((s) => s.id).sort(), "order 必须每个板块都有键");
    assert.deepEqual(lay.hidden, []);
    assert.deepEqual(lay.custom, []);
    assert.equal(lay.cols, 0, "认不出的列数落回 0（跟随窗口）");
    assert.deepEqual(lay.hero, {});
    assert.deepEqual(heroText(lay), HERO_DEFAULT, "坏文件也要有默认文案，首页不空屏");
    assert.deepEqual(layoutSections(lay).map((s) => s.id), SECTIONS.map((s) => s.id), "板块一张不少");
    // 默认版式铺的就是注册表那一叠：注册表里没有落地页的板块（编辑板块要等 M9）默认就是空的
    for (const s of SECTIONS) {
      assert.deepEqual(visibleCards(s.id, lay), HOME_CARDS.filter((c) => c.section === s.id && !c.defaultHidden),
        `板块 ${s.id} 落回默认就是注册表那一叠（默认不上首页的卡不铺）`);
    }
    assert.ok(SECTIONS.reduce((sum, s) => sum + visibleCards(s.id, lay).length, 0) > 0, "落回默认版式首页不能空屏");
  }
  assert.deepEqual(blankLayout(), normalizeLayout({}));
});

await ok("旧版式里的卡照读照跳：page/recipe/skill/edit 留，歪 target 与歪 id 丢", () => {
  const raw = { custom: [
    { id: "c_page", title: "旧直连", target: "page", value: "image" },
    { id: "c_recipe", title: "配方", target: "recipe", value: "r1" },
    { id: "c_skill", title: "技能", target: "skill", value: "s1" },
    { id: "c_edit", title: "编辑", target: "edit", value: "e1" },
    { id: "c_url", title: "链接", target: "url", url: "javascript:alert(1)" },
    { id: "bad id!", title: "歪 id", target: "url", url: "https://ok.test" },
    { id: "c_notitle", title: "   ", target: "url", url: "https://ok.test" },
  ] };
  const lay = normalizeLayout(raw);
  assert.deepEqual(ids(lay.custom), ["c_page", "c_recipe", "c_skill", "c_edit", "c_url"],
    "写门收了三种不等于读门丢旧卡：一次保存不能把用户排好的配方卡与技能卡清掉");
  assert.equal(lay.custom.find((c) => c.id === "c_url").url, "", "js: 不落进文件");
  // 旧卡落在它自己的格子上，不因为「界面上不再产出这一类」被排到末尾
  // （M10 起 create 板块的内置卡多一张画布，M13 多一张 3D 姿势，M15 多两张反推：注册表派生排在 video 之后）
  assert.deepEqual(lay.order.create, ["image", "video", "canvas", "reverse", "reverse-video", "pose", "c_page", "c_recipe", "c_skill", "c_edit", "c_url"]);
});

await ok("hidden 只装内置卡：藏一张自建卡的入口不存在，藏着的照出", () => {
  const lay = normalizeLayout({
    custom: [card()],
    hidden: ["image", "custom_1", "ghost"],
    order: { create: ["image", "custom_1", "video"] },
  });
  assert.deepEqual(lay.hidden, ["image"], "自建卡与认不出的 id 不进 hidden");
  assert.deepEqual(ids(lay.custom), ["custom_1"]);
  assert.deepEqual(lay.order.create, ["image", "custom_1", "video", "canvas", "reverse", "reverse-video", "pose"]);
  assert.ok(visibleCards("create", lay).some((c) => c.id === "custom_1"), "自建卡照上首页");
});

await ok("规模上限：自建卡截到顶，重复与认不出的格子清干净", () => {
  const many = Array.from({ length: MAX_CUSTOM + 7 }, (_, i) => card({ id: `custom_${i + 1}` }));
  assert.equal(normalizeLayout({ custom: many }).custom.length, MAX_CUSTOM);
  // order 里重复排同一张卡只算一格（同一张卡排两次 = 首页上两张一样的卡）
  const dup = normalizeLayout({ order: { create: ["image", "image", "video", "video", "image"] } });
  assert.deepEqual(dup.order.create, ["image", "video", "canvas", "reverse", "reverse-video", "pose"]);
  // 认不出的格子丢掉，板块键补齐
  const ghost = normalizeLayout({ order: { create: ["image", "ghost", "video"], nope: ["image"] } });
  assert.deepEqual(ghost.order.create, ["image", "video", "canvas", "reverse", "reverse-video", "pose"]);
  assert.ok(!("nope" in ghost.order), "认不出的板块不建键");
  assert.equal(Object.keys(ghost.order).length, SECTIONS.length);
});

await ok("id 形态门与一行字门（歪 id 进 order 就是后续所有查表的坑）", () => {
  assert.deepEqual(uniq(["ok_1", "ok_1", "bad id", "-lead", "1num", "x".repeat(50), null]), ["ok_1", "1num"]);
  assert.equal(uniq("nope").length, 0);
  assert.equal(oneLine("  a\n b  ", 10), "a b", "折行压成空格");
  assert.equal(oneLine("一二三四五六七八九十", 4), "一二三四");
  assert.equal(safeUrl("HTTPS://A.CO/x"), "HTTPS://A.CO/x");
  assert.equal(safeUrl("javascript:alert(1)"), "");
  assert.equal(safeUrl("a.co"), "");
  assert.equal(safeUrl("ftp://a.co"), "");
  assert.equal(urlHost("https://www.example.com/a"), "example.com");
  assert.equal(urlHost("nope"), "");
});

await ok("卡形状按跳转类型填，外链标题取主机名，参数预设的主标题就是钉的那一家、副标题就是钉的那一发参数", () => {
  assert.deepEqual(cardShapeForTarget("url", "https://example.com/x"), { title: "example.com", sub: "打开外部链接", icon: "plug" });
  assert.equal(cardShapeForTarget("url", "").title, "外部链接", "认不出主机名留标签，保存门去说");
  assert.deepEqual(cardShapeForTarget("recipe", "r1"), cardShapeForTarget("url", ""),
    "配方与技能不在写门里：形状门只认三发，走到这一发就是调用方的 bug，兜底给外链那一发的形状");
  assert.deepEqual(cardShapeForTarget("skill", "s1"), cardShapeForTarget("url", ""));
  assert.equal(cardShapeForTarget("edit", "no-such-mode").title, "编辑模式", "认不出模式 id 落标签，保存门去说");
  assert.equal(cardShapeForTarget("edit", "no-such-mode").sub, "编辑模式表里没有这一发",
    "落点认不出就说认不出，不装成一句正常的副标题");
  // 参数预设：主标题 = 钉的那一家（卡面这一格用起来——同一页配几张预设卡全靠它分脸），
  // 副标题 = 钉的那一发参数；家族上了标题就不在副标题里重复一遍
  const preset = { page: "video", seed: { family: "flux2-32b-krea-k2", quant: "fp8", steps: 30, loras: [{ path: "a.safetensors", strength: 1 }] } };
  assert.deepEqual(cardShapeForTarget("preset", "video", "", preset),
    { title: "flux2-32b-krea-k2", sub: "fp8 · 30 步 · 1 颗 LoRA", icon: "film" });
  assert.deepEqual(cardShapeForTarget("preset", "image", "", preset),
    { title: "flux2-32b-krea-k2", sub: "fp8 · 30 步 · 1 颗 LoRA", icon: "image" },
    "图标跟着落点页走，卡面两行字说的都是这一发钉的东西");
  assert.equal(cardShapeForTarget("preset", "image", "", preset, (f) => (f === "flux2-32b-krea-k2" ? "Flux2 32B Krea" : f)).title,
    "Flux2 32B Krea", "主标题吃家族名片（manifest 的 display），不吃内核签名");
  assert.equal(cardShapeForTarget("preset", "video", "写实人像", preset).title, "写实人像",
    "人写过的标题不覆盖：形状门只填没人碰过的那几格");
  assert.equal(cardShapeForTarget("preset", "video", "写实人像", preset).sub,
    "flux2-32b-krea-k2 · fp8 · 30 步 · 1 颗 LoRA",
    "标题被人写过、家族就不在标题上说了——副标题接手，家族那一格回来");
  assert.equal(cardShapeForTarget("preset", "no-page", "", { page: "image", seed: { quant: "fp8" } }).title, "出图预设",
    "没钉家族与落点页认不出都落「出图预设 / 出片预设」——主标题不许空着");
  assert.equal(cardShapeForTarget("preset", "image", "", null).sub, "还没挑参数",
    "没挑参数就说没挑，不装成一句正常的副标题——保存门紧接着就要说这一发钉不出参数");
  assert.equal(cardShapeForTarget("preset", "image", "", { page: "image", seed: {} }).sub, "还没挑参数",
    "空 seed 与没挑参数同一发：卡面不许写一句参数却什么都钉不上");
});

/* ---------- 编辑模式卡：与注册表那一张页派生同一份形状 ---------- */
await ok("编辑模式卡由模式表派生（除 normal 之外的每一发），不养第二叠硬卡表", () => {
  const rest = EDIT_MODE_IDS.filter((id) => id !== "normal");
  assert.deepEqual(EDIT_MODE_CARDS.map((c) => c.id), rest.map((id) => `edit-${id}`));
  assert.deepEqual(EDIT_MODE_CARDS.map((c) => c.value), rest,
    "卡 id 与卡的值就是模式表那一发：模式改名只有一处要改");
  for (const c of EDIT_MODE_CARDS) {
    const spec = EDIT_MODES.find((m) => m.id === c.value);
    assert.equal(c.section, "edit", "编辑模式卡都在编辑板块");
    assert.equal(c.target, "edit");
    assert.equal(c.title, spec.label, "卡名就是这一发的名字，不另起一名");
    assert.equal(c.sub, spec.sub, "卡上一行说这一发要干什么、要什么料");
    assert.ok(CARD_ICONS.includes(c.icon), `卡 ${c.id} 的图标不在图标白名单里：图标格与卡片图标位会是空的`);
    assert.equal(Boolean(c.defaultHidden), EDIT_MODE_HIDDEN.includes(c.value),
      "要涂遮罩 / 要 LoRA 的那几发默认不上首页，在「添加卡片」的预设里等着点");
  }
  // 派生进注册表那张页的卡表：首页卡表 = 注册表 homeCards() 那一份，不养第二套
  const fromRegistry = homeCards();
  for (const c of EDIT_MODE_CARDS) {
    assert.deepEqual(fromRegistry[c.id], c, `编辑模式卡 ${c.id} 不在注册表派生的那一份卡表里`);
  }
  assert.deepEqual(HOME_CARDS.filter((c) => c.target === "edit").map((c) => c.id),
    EDIT_MODE_CARDS.map((c) => c.id), "首页卡表里那一叠编辑模式卡就是注册表派生的这一叠");
  assert.equal(HOME_CARDS.filter((c) => c.target === "edit" && !c.defaultHidden).length, 3,
    "默认首页多三张要用的卡（融合 / 机位 / 姿势）——少点一次「进编辑页再挑一发」");
});

await ok("首页那一叠（去重读它）：默认不上首页的卡不算已排，「应用」「编辑模式」两发才进得了下拉", () => {
  const blank = homePlacedCards(blankLayout());
  assert.ok(blank.every((c) => !c.defaultHidden), "没排过的默认不上首页的卡不在首页那一叠里");
  assert.ok(blank.some((c) => c.target === "page" && c.value === "image"), "内置直连卡排着，算已排");
  assert.ok(!blank.some((c) => c.target === "url"), "外链卡是自建卡，不在注册表派生的那一叠里");
  assert.ok(!blank.some((c) => c.target === "edit" && c.value === "local"),
    "局部重绘默认没排：去重不吃这一发，「编辑模式」下拉里它要在");
  const lay = blankLayout();
  addPresetCard(lay, EDIT_MODE_CARDS.find((c) => c.value === "local"));
  assert.ok(visibleCards("edit", lay).some((c) => c.id === "edit-local"), "点过一次就上首页");
  assert.ok(homePlacedCards(lay).some((c) => c.id === "edit-local"),
    "点过一次就算排过：这一发从下拉里消失，首页上多一张卡");
});


/* ---------- 板块顺序与收起 ---------- */
await ok("板块顺序：版式排的在前，注册表剩下的补后；收起的板块整块不出", () => {
  assert.deepEqual(SECTIONS.map((s) => s.id), ["create", "edit", "material"],
    "板块顺序 = 创作 → 编辑 → 资源（首页从上到下）");
  assert.equal(HOME_SECTIONS.find((s) => s.id === "material").label, "资源",
    "「素材」板块的屏上名是「资源」：版式里存的 id 锁死，改名只动 label");
  const modelsCard = HOME_CARDS.find((c) => c.id === "models");
  assert.ok(modelsCard && modelsCard.section === "material" && modelsCard.title === "模型库",
    "模型库在首页资源板块有一张直连卡（页签那一排只留短名「模型」）");
  assert.deepEqual(sectionOrder({ sections: [] }), SECTIONS.map((s) => s.id));
  assert.deepEqual(sectionOrder({ sections: ["material", "nope", "create"] }), ["material", "create", "edit"]);
  const lay = normalizeLayout({ sections: ["material"], hidden_sections: ["create"] });
  assert.deepEqual(layoutSections(lay).map((s) => s.id), ["material", "edit"]);
  assert.deepEqual(sectionOrder(lay), ["material", "create", "edit"], "收起不影响顺序表（编辑态要连卡铺回来）");
});

/* ---------- 默认不上首页的卡与移出 / 加回 ---------- */
await ok("defaultHidden：没排过不上首页也不占格，排过才上", () => {
  const lay = blankLayout();
  const lab = card({ id: "custom_lab", defaultHidden: true });
  lay.custom.push(lab);
  assert.equal(homePlaced(lab, lay), false, "没排过不算在首页上");
  assert.ok(!ids(visibleCards("create", lay)).includes("custom_lab"), "没排过不上网格");
  assert.ok(!ids(sectionCards("create", lay)).includes("custom_lab"), "没排过不占格——补末尾不能把它推上首页");
  assert.ok(!presetCards("create", lay).some((c) => c.id === "custom_lab"), "预设只铺内置卡，自建卡走表单");
  addPresetCard(lay, lab);
  assert.deepEqual(lay.order.create, ["image", "video", "canvas", "reverse", "reverse-video", "pose", "custom_lab"], "排一次就是排过，落进板块末尾");
  assert.equal(homePlaced(lab, lay), true);
  assert.equal(ids(visibleCards("create", lay)).at(-1), "custom_lab");
});

await ok("移出首页的内置卡：不在网格上留位置，在添加卡片弹窗里，加回来落回原位", () => {
  const lay = blankLayout();
  const image = HOME_CARDS.find((c) => c.id === "image");
  removeFromHome(lay, image);
  assert.deepEqual(lay.hidden, ["image"]);
  assert.ok(lay.order.create.includes("image"), "order 里那一格要保住，加回来才落回原位");
  assert.ok(!ids(visibleCards("create", lay)).includes("image"));
  assert.ok(ids(sectionCards("create", lay)).includes("image"));
  assert.deepEqual(presetCards("create", lay).map((c) => c.id), ["image"]);
  addPresetCard(lay, image);
  assert.deepEqual(lay.hidden, []);
  assert.deepEqual(ids(visibleCards("create", lay)), ["image", "video", "canvas", "reverse", "reverse-video", "pose"], "加回来落回原来那一格");
});

/* ---------- 落位算法 ---------- */
await ok("同板块换序：可见卡重排，移出首页的卡留在原槽位", () => {
  const lay = blankLayout();
  commitCustomCard(lay, card());
  assert.deepEqual(lay.order.create, ["image", "video", "canvas", "reverse", "reverse-video", "pose", "custom_1"]);
  removeFromHome(lay, HOME_CARDS.find((c) => c.id === "image"));
  assert.deepEqual(ids(visibleCards("create", lay)), ["video", "canvas", "reverse", "reverse-video", "pose", "custom_1"]);
  moveCard(lay, "create", 1, 0);
  assert.deepEqual(lay.order.create, ["image", "canvas", "video", "reverse", "reverse-video", "pose", "custom_1"], "hidden 的格子不动，可见卡按拖的结果排");
  assert.deepEqual(ids(visibleCards("create", lay)), ["canvas", "video", "reverse", "reverse-video", "pose", "custom_1"]);
  // 越界下标不改版式（拖出网格外松手就是这一发）
  moveCard(lay, "create", 0, 9);
  moveCard(lay, "create", -1, 0);
  assert.deepEqual(ids(visibleCards("create", lay)), ["canvas", "video", "reverse", "reverse-video", "pose", "custom_1"]);
});

await ok("跨板块搬卡：只有自建卡走得通，两边 order 都改", () => {
  const lay = blankLayout();
  commitCustomCard(lay, card());
  moveCardToSection(lay, "custom_1", "material", 0);
  assert.equal(lay.custom[0].section, "material");
  assert.ok(!lay.order.create.includes("custom_1"), "来源板块要摘干净");
  assert.deepEqual(lay.order.material, ["custom_1", "assets", "prompts", "skills", "models", "settings"]);
  moveCardToSection(lay, "custom_1", "material", 1);
  assert.deepEqual(lay.order.material, ["assets", "custom_1", "prompts", "skills", "models", "settings"], "落到第 1 格");
  moveCardToSection(lay, "image", "material", 0);
  assert.deepEqual(lay.order.material, ["assets", "custom_1", "prompts", "skills", "models", "settings"], "内置卡的板块是注册表定死的，搬不动");
  moveCardToSection(lay, "custom_1", "no-such-section", 0);
  assert.equal(lay.custom[0].section, "material", "认不出的板块不改卡");
});

await ok("自建卡真删：卡本体、hidden 残留、每一条 order 一起清干净", () => {
  const lay = blankLayout();
  commitCustomCard(lay, card());
  commitCustomCard(lay, card({ id: "custom_2", section: "material" }));
  lay.hidden.push("custom_1");           // 旧版式里藏着的自建卡
  lay.order.edit.push("custom_1");      // 残留格子
  assert.equal(isCustomCard(lay, "custom_1"), true);
  deleteCustomCard(lay, "custom_1");
  assert.deepEqual(ids(lay.custom), ["custom_2"]);
  assert.deepEqual(lay.hidden, []);
  assert.ok(!lay.order.create.includes("custom_1"));
  assert.ok(!lay.order.edit.includes("custom_1"));
  // 内置卡走「移出」，不是真删
  removeFromHome(lay, HOME_CARDS.find((c) => c.id === "settings"));
  assert.ok(lay.custom.some((c) => c.id === "custom_2"), "移内置卡不能连自建卡一起清");
  assert.deepEqual(lay.hidden, ["settings"]);
});

await ok("自建卡表单门与落盘：id 取空号，板块认不出落创作，缺什么就说什么", () => {
  assert.equal(newCard([{ id: "custom_1" }, { id: "custom_2" }], "create").id, "custom_3");
  assert.equal(newCard([], "material").target, FORM_TARGETS[0]);
  const lay = blankLayout();
  commitCustomCard(lay, card({ section: "no-such-section" }));
  assert.equal(lay.custom[0].section, "create", "认不出的板块落创作，不留一张没家的卡");
  assert.equal(lay.order.create.at(-1), "custom_1");
  assert.equal(cardFormIssue(card({ title: "" })), "先填标题");
  assert.equal(cardFormIssue(card({ title: "  ", url: "https://a.test" })), "先填标题");
  assert.equal(cardFormIssue(card({ title: "t", url: "a.co" })), "链接要 http:// 或 https:// 开头");
  assert.equal(cardFormIssue(card({ title: "t", url: "https://a.test" })), "");
  assert.equal(cardFormIssue(card({ title: "t", target: "recipe", url: "" })), "", "配方空目标是合法保存态");
  assert.equal(cardFormIssue(card({ title: "t", target: "preset", value: "image" })), "挑一发参数，这张卡才有预设可钉",
    "预设没有「不指定」这一行：一张不落任何参数的卡是个点了什么都不会变的入口");
  assert.equal(cardFormIssue(card({ title: "t", target: "preset", value: "no-page",
    preset: { page: "image", seed: { family: "f" } } })), "挑一个落点页，这张卡才有落点");
  assert.equal(cardFormIssue(card({ title: "t", target: "preset", value: "image",
    preset: { page: "image", seed: { family: "flux2-32b-krea-k2" } } })), "");
  assert.equal(cardFormIssue(card({ title: "t", target: "edit", value: "" })), "挑一发编辑模式，这张卡才有落点");
  assert.equal(cardFormIssue(card({ title: "t", target: "edit", value: "local" })), "");
});

/* ---------- 深链解析 ---------- */
await ok("parseHash：页名走 pageId 那道门，查询串原样交回", () => {
  assert.deepEqual(parseHash("#/image"), { page: "image", query: {} });
  assert.deepEqual(parseHash("/image"), { page: "image", query: {} });
  assert.deepEqual(parseHash("#/settings?tab=mcp"), { page: "settings", query: { tab: "mcp" } });
  assert.deepEqual(parseHash("#/image?a=1&b=2"), { page: "image", query: { a: "1", b: "2" } });
  assert.deepEqual(parseHash("#/image%3Ftab%3Dx"), { page: "image", query: { tab: "x" } }, "编码过的 ? 要认得出");
  assert.deepEqual(parseHash("#/director?recipe=abc"), { page: "home", query: { recipe: "abc" } }, "导演页 M10 才落地，深链落回首页不空白");
  assert.deepEqual(parseHash("#/no-such-page?x=1"), { page: "home", query: { x: "1" } });
  assert.deepEqual(parseHash(""), { page: "home", query: {} });
  assert.deepEqual(parseHash(null), { page: "home", query: {} });
  assert.equal(pageId("assets"), "assets", "素材库页 M9b 已落地，深链直达这一页");
});

/* ---------- 落点判定（纯矩形，判据用假矩形跑） ---------- */
await ok("slotIndexAt：单行的左右与末尾", () => {
  const row = [0, 110, 220].map((left) => ({ top: 0, left, width: 100, height: 50 }));
  assert.equal(slotIndexAt([], 0, 0), 0);
  assert.equal(slotIndexAt(row, 10, 10), 0, "第一张左沿之前 = 插到最前");
  assert.equal(slotIndexAt(row, 60, 10), 1, "第一张中线以右 = 插到第二张之前");
  assert.equal(slotIndexAt(row, 160, 10), 2, "第二张中线以右 = 插到第三张之前");
  assert.equal(slotIndexAt(row, 400, 10), 3, "最后一张右沿以右 = 排到末尾");
  assert.equal(slotIndexAt(row, 10, -100), 0, "网格之上按最近那一行算");
});

await ok("slotIndexAt：多行按 y 认行，行末与最后一行之下有分别", () => {
  const rects = [
    ...[0, 110, 220].map((left) => ({ top: 0, left, width: 100, height: 50 })),
    ...[0, 110, 220].map((left) => ({ top: 60, left, width: 100, height: 50 })),
  ];
  assert.equal(slotIndexAt(rects, 250, 85), 5, "第二行第三张之前");
  assert.equal(slotIndexAt(rects, 300, 85), 6, "最后一行最右以右 = 排到最后");
  assert.equal(slotIndexAt(rects, 300, 10), 3, "第一行最右以右 = 插到这一行末尾，不能跳到全局末尾");
  assert.equal(slotIndexAt(rects, 10, 85), 3, "第二行左沿之前");
  assert.equal(slotIndexAt(rects, 10, 200), 3, "最后一行之下按最近那一行的左沿算");
  // 同一行的 top 允许差几像素（字体与换行带来的亚像素）
  const skewed = [{ top: 0, left: 0, width: 100, height: 50 }, { top: 2, left: 110, width: 100, height: 50 }];
  assert.equal(slotIndexAt(skewed, 160, 10), 2, "top 差 2px 仍算同一行");
});

/* ---------- 版式读写（注入假 api，不连后端） ---------- */
await ok("版式读写：读崩给 null，交回的形状再过一次门", async () => {
  const seen = [];
  const api = {
    async homeLayout() { return { cols: 3, hero: { title: "今天想", accent: "试" }, custom: [card()], hidden: ["video"] }; },
    async saveHomeLayout(patch) { seen.push(patch); return { layout: { ...patch, cols: 99, hero: "x" } }; },
    async resetHomeLayout() { return { layout: {} }; },
  };
  const got = await loadHomeLayout(api);
  assert.equal(got.cols, 3);
  assert.deepEqual(heroText(got), { ...HERO_DEFAULT, accent: "试" }, "版式给几行换几行，没给的行落默认文案");
  assert.deepEqual(ids(visibleCards("create", got)), ["image", "canvas", "reverse", "reverse-video", "pose", "custom_1"], "移出首页的卡不在网格上");

  const draft = blankLayout();
  commitCustomCard(draft, card());
  const saved = await saveHomeLayout(api, draft);
  assert.ok(seen[0].custom.some((c) => c.id === "custom_1"), true, "交出去的是这一份草稿");
  assert.equal(saved.cols, 0, "后端交回的 cols 认不出也过门（两边同一口径）");
  assert.deepEqual(saved.hero, {}, "坏 hero 不落进首页状态");

  const reset = await resetHomeLayout(api);
  assert.deepEqual(reset, blankLayout(), "恢复默认 = 注册表的默认版式");

  const dead = {
    async homeLayout() { throw new Error("404"); },
    async saveHomeLayout() { throw new Error("404"); },
    async resetHomeLayout() { throw new Error("404"); },
  };
  assert.equal(await loadHomeLayout(dead), null, "路由不存在（比这版后端老的构建）首页按默认版式渲染");
});

await ok("编辑卡往返：建一张局部重绘卡，落盘读回来形状与值原样，格子还在编辑板块", async () => {
  const api = {
    async homeLayout() { return normalizeLayout({}); },
    async saveHomeLayout(patch) { return { layout: normalizeLayout(patch) }; },
    async resetHomeLayout() { return { layout: normalizeLayout({}) }; },
  };
  const draft = blankLayout();
  const built = newCard(draft.custom, "edit");
  assert.equal(built.target, FORM_TARGETS[0], "开局落在外链那一发");
  const shape = cardShapeForTarget("edit", "local", "");
  assert.deepEqual(shape, { title: "局部重绘", sub: "涂抹要重绘的区域，遮罩当第二张参考图", icon: "pencil" });
  const built2 = { ...built, target: "edit", value: "local", title: shape.title, sub: shape.sub, icon: shape.icon };
  assert.equal(cardFormIssue(built2), "");
  commitCustomCard(draft, built2);
  const saved = await saveHomeLayout(api, draft);
  const back = saved.custom.find((c) => c.id === built2.id);
  assert.equal(back.target, "edit", "读门收了 edit（后端 CUSTOM_TARGETS 同一条门）");
  assert.equal(back.value, "local");
  assert.ok(visibleCards("edit", saved).some((c) => c.id === built2.id), "读回来的首页上有这一张");
});

await ok("编辑卡钉一枚 DiT：副标题说开这一发用哪一家，落点带 preset；旧版式里的「剪辑台」认得落点", () => {
  const disp = (f) => (f === "z_image" ? "Z-Image Turbo" : f);
  const pinned = { page: "image", seed: { family: "z_image" } };
  assert.equal(cardShapeForTarget("edit", "local", "", null, disp).sub,
    "涂抹要重绘的区域，遮罩当第二张参考图", "没钉 DiT 就照模式自带的那句：卡面不许编出一家没钉的");
  assert.equal(cardShapeForTarget("edit", "local", "", pinned, disp).sub, "Z-Image Turbo",
    "钉了 DiT，副标题就说开这一发用的是哪一家——首页上一排台卡全靠这一格分脸");
  assert.equal(cardShapeForTarget("edit", "local", "", { page: "image", seed: { family: "z_image", quant: "fp8" } }, disp).sub,
    "Z-Image Turbo · fp8", "钉的 DiT 档跟着说（口径 presetCardSub）");
  assert.equal(cardShapeForTarget("edit", "local", "我的台", pinned, disp).title, "我的台", "人写的标题在最前");
  assert.equal(cardShapeForTarget("edit", "clip", "").title, "多图编辑",
    "旧版式（参考端）那张「剪辑台」= 这台的多图编辑：卡面认这一发，不指着不存在的模式");
  assert.deepEqual(cardLanding(card({ target: "edit", value: "clip" })), { kind: "page", hash: "/edit?mode=normal" },
    "旧值落点换成这台认得的那一发；没钉 DiT 就不带 preset（地址栏不抄一发没用的）");
  assert.deepEqual(cardLanding(card({ target: "edit", value: "clip", preset: pinned })),
    { kind: "page", hash: "/edit?mode=normal&preset=custom_1" },
    "钉了 DiT 把卡 id 带下去，参数本体在版式里现读（同预设卡那条路）");
  const round = normalizeLayout({ custom: [card({ id: "e_pin", target: "edit", value: "local", title: "局部重绘", preset: pinned })] })
    .custom.find((c) => c.id === "e_pin");
  assert.deepEqual(round.preset, pinned, "读门收了编辑卡上的那一发（后端 _custom_cards 的 edit 照过 _preset）");
  const loose = normalizeLayout({ custom: [card({ id: "e_url", target: "url", url: "https://a.test", preset: pinned })] })
    .custom.find((c) => c.id === "e_url");
  assert.ok(!("preset" in loose), "预设只吃 preset / edit 这两发落点：外链卡上不留一格没人吃的参数");
});

await ok("家族名片：解剖学括号统一去掉（引擎 display 带一整串结构，界面各处要同一张短脸）", () => {
  assert.equal(familyShortName("Krea2 Turbo（自研 DiT + 4B 12-tap TE + q1 VAE）"), "Krea2 Turbo");
  assert.equal(familyShortName("Qwen-Image 2.1 (diffusers 模板 DiT + Qwen3VL-8B TE + q21 VAE)"), "Qwen-Image 2.1");
  assert.equal(familyShortName("MiniMaxH3（双流 t2va + 首尾帧锚点，Qwen3-VL-32B TE + 视频/音频 VAE）"), "MiniMaxH3");
  assert.equal(familyShortName("Z-Image (Turbo)"), "Z-Image Turbo", "单词的括号脱括号把词留下：名字不丢词");
  assert.equal(familyShortName("MOSS-Image"), "MOSS-Image", "没有括号就不动");
  assert.equal(familyShortName("(全在括号里)"), "(全在括号里)", "整名都在括号里不猜");
  assert.equal(familyShortName("Foo (a) (b)"), "Foo a b", "一层层脱，脱到没有");
  assert.equal(familyShortName("Foo (bar"), "Foo (bar", "括号没闭合不猜");
  assert.equal(familyShortName(""), "");
  setFamilyNames({ families: { z_image: { id: "z_image", display: "Z-Image (Turbo)" } } });
  assert.equal(familyDisplay("z_image"), "Z-Image Turbo", "卡面的名片也吃这一条：与生成页下拉同一张脸");
});

/* ---------- 参数预设：首页卡的一份配置（不是一枚应用） ---------- */
await ok("预设卡的落点：#/<页>?preset=<卡 id>；旧版应用卡认不出落点就说出来", () => {
  const presetCard = card({
    target: "preset", value: "image", title: "写实半身人像", icon: "image",
    preset: { page: "image", seed: { family: "flux2-32b-krea-k2", steps: 30 } },
  });
  assert.deepEqual(cardLanding(presetCard), { kind: "page", hash: "/image?preset=custom_1" },
    "深链只带卡 id：一发参数不抄进地址栏");
  assert.deepEqual(cardLanding(card({ target: "preset", value: "video",
    preset: { page: "video", seed: { family: "h3" } } })),
    { kind: "page", hash: "/video?preset=custom_1" });
  assert.deepEqual(cardLanding(card({ target: "preset", value: "canvas" })),
    { kind: "missing", reason: "gone" }, "落点页认不出的预设卡就说没有落点，不静默开一页");
  assert.deepEqual(cardLanding(card({ target: "app", value: "image" })),
    { kind: "page", hash: "/image" }, "旧版应用卡的值是页名时照落那一页");
  assert.deepEqual(cardLanding(card({ target: "app", value: "gone-app" })),
    { kind: "missing", reason: "gone" }, "认不出落点的旧卡落回首页并说明，不是点了没反应");
});

await ok("预设的形状门：卡照留、预设照丢；LoRA 与提示词截到顶", () => {
  const lay = normalizeLayout({ custom: [
    card({ id: "p_ok", target: "preset", value: "image", title: "好预设",
      preset: { page: "image", seed: { family: "flux2-32b-krea-k2", steps: 30,
        loras: [{ path: "a.safetensors", strength: 3 }, { path: "", strength: 1 }] },
        prompt: "  一段提示词  " } }),
    card({ id: "p_emptseed", target: "preset", value: "image", title: "空预设",
      preset: { page: "image", seed: {} } }),
    card({ id: "p_badpage", target: "preset", value: "image", title: "歪页",
      preset: { page: "canvas", seed: { family: "f" } } }),
    card({ id: "p_notobj", target: "preset", value: "image", title: "预设不是对象",
      preset: "nope" }),
    card({ id: "p_extra", title: "外链卡带着预设", target: "url", url: "https://a.test",
      preset: { page: "image", seed: { family: "f" } } }),
  ] });
  const byId = Object.fromEntries(lay.custom.map((c) => [c.id, c]));
  assert.deepEqual(ids(lay.custom), ["p_ok", "p_emptseed", "p_badpage", "p_notobj", "p_extra"],
    "预设收不下不能把卡一起收掉——静默删用户排好的格子是最难查的一类坑");
  assert.deepEqual(byId.p_ok.preset, { page: "image",
    seed: { family: "flux2-32b-krea-k2", steps: 30, loras: [{ path: "a.safetensors", strength: 2 }] },
    prompt: "一段提示词" }, "强度夹进区间、空 path 的 LoRA 丢掉、提示词剥首尾空白");
  assert.ok(!("preset" in byId.p_emptseed), "空预设不收");
  assert.ok(!("preset" in byId.p_badpage), "落点页认不出不收");
  assert.ok(!("preset" in byId.p_notobj), "预设不是对象不收");
  assert.ok(!("preset" in byId.p_extra), "非预设卡不存预设");
  const loras = Array.from({ length: PRESET_LORA_MAX + 5 },
    (_, i) => ({ path: `l${i}.safetensors`, strength: 1 }));
  const many = normalizeLayout({ custom: [card({
    id: "p_loras", target: "preset", value: "image", title: "一堆 LoRA",
    preset: { page: "image", seed: { family: "f", loras } },
  })] });
  assert.equal(many.custom[0].preset.seed.loras.length, PRESET_LORA_MAX);
  const long = normalizeLayout({ custom: [card({ id: "p_long", target: "preset", value: "image",
    title: "长提示词", preset: { page: "image", seed: { family: "f" },
      prompt: "x".repeat(PRESET_PROMPT_MAX + 40) } })] });
  assert.equal(long.custom[0].preset.prompt.length, PRESET_PROMPT_MAX);
});

await ok("参数摘要与空预设判定（卡面副标题与保存门共用这一份）", () => {
  assert.equal(seedSummary({ family: "flux2-32b-krea-k2", quant: "fp8", steps: 30,
    loras: [{ path: "a.safetensors", strength: 1 }, { path: "b.safetensors", strength: 1 }] }),
  "flux2-32b-krea-k2 · fp8 · 30 步 · 2 颗 LoRA");
  assert.equal(seedSummary({ steps: 8 }), "8 步");
  assert.equal(seedSummary({}), "", "空预设没有摘要可说");
  assert.equal(seedSummary(null), "");
  assert.equal(isEmptySeed({}), true);
  assert.equal(isEmptySeed(undefined), true);
  assert.equal(isEmptySeed({ family: "f" }), false);
  assert.equal(presetSeedFits({ family: "a" }, ["a", "b"]), true);
  assert.equal(presetSeedFits({ family: "c" }, ["a", "b"]), false,
    "拿 A 家的签名去喂 B 家是内核显式拒的：不在这一页吃得下的那一叠里就不铺");
  assert.equal(presetSeedFits({ loras: [{ path: "a", strength: 1 }] }, ["a"]), true,
    "只有权重 / LoRA 的预设在这一页吃得下");
});

await ok("预设卡的副标题（钉的那一发参数就是卡面那一行字）：seed 里真存着的才说，挤不下先收名字最长的那格", () => {
  const img = { family: "flux2-32b-krea-k2", quant: "fp8", steps: 30, width: 1024, height: 1024,
    loras: [{ path: "loras/a.safetensors", strength: 1 }, { path: "loras/b.safetensors", strength: 0.8 }] };
  assert.deepEqual(presetCardTags(img),
    ["flux2-32b-krea-k2", "fp8", "30 步", "1024×1024", "2 颗 LoRA"],
    "家族 / DiT 档 / 步数 / 尺寸 / LoRA 颗数：一行装得下就全说");
  assert.equal(presetCardSub(img), "flux2-32b-krea-k2 · fp8 · 30 步 · 1024×1024 · 2 颗 LoRA",
    "副标题就是这一行字（ · 连着），卡面不再多一行标签");
  assert.deepEqual(presetCardTags(img, undefined, false), ["fp8", "30 步", "1024×1024", "2 颗 LoRA"],
    "家族已经上了主标题：副标题不重复一遍");
  const vid = { family: "h3", quant: "nvfp16", steps: 20, duration: 5, width: 1280, height: 768,
    loras: [{ path: "loras/lor.safetensors", strength: 1 }] };
  assert.equal(presetCardSub(vid), "h3 · nvfp16 · 20 步 · 5 秒 · 1280×768 · 1 颗 LoRA",
    "六格也装得下就全说（46 字 < 80）");
  const wide = (f) => (f === "h3" ? "F".repeat(45) : f);
  const tight = presetCardSub(vid, wide);
  assert.ok(tight.length <= PRESET_SUB_MAX, `副标题收进后端那 ${PRESET_SUB_MAX} 字以内：落盘不被剪尾`);
  assert.ok(!tight.includes("1280×768"), "挤不下先收尺寸那一格 —— 家族与 LoRA 才是分得开两张预设卡的这两发");
  assert.ok(tight.startsWith("F".repeat(45) + " · "), "家族在最前，收的是后面的格");
  assert.ok(tight.includes("5 秒") && tight.endsWith("1 颗 LoRA"), "LoRA 颗数收在最后（家族那一发之后才轮到它）");
  const huge = (f) => (f === "h3" ? "F".repeat(60) : f);
  const tighter = presetCardSub(vid, huge);
  assert.ok(!tighter.includes("nvfp16") && !tighter.includes("5 秒") && !tighter.includes("1280×768")
    && tighter.includes("20 步") && tighter.endsWith("1 颗 LoRA"),
    "还挤不下就依次收 DiT 档、时长、步数：LoRA 颗数留到最后一格");
  const tightest = presetCardSub(vid, (f) => (f === "h3" ? "F".repeat(75) : f));
  assert.ok(!tightest.includes("1 颗 LoRA") && tightest.startsWith("F".repeat(75)),
    "名字长到连 LoRA 都装不下就先收 LoRA 颗数——家族那一发不收到看不见");
  const den = { family: "krea2", models: { dit: "RedCraft2-Krea2RedMix2.1-Int8-Convrot.safetensors" } };
  assert.ok(presetCardSub(den).includes("RedCraft2-Krea2RedMix2.1-Int8-Convrot"),
    "钉住的 DiT 模型名上卡面：卡面要说得出钉的是哪一颗权重");
  assert.deepEqual(presetCardTags(den, undefined, false),
    ["RedCraft2-Krea2RedMix2.1-Int8-Convrot"], "模型名去扩展名（.safetensors 是纯噪音）");
  assert.ok(presetCardDetail(den).includes("RedCraft2-Krea2RedMix2.1-Int8-Convrot.safetensors"),
    "悬浮那一句点名到文件（带扩展名，与模型库里那一发对得上）");
  assert.deepEqual(presetCardTags({}), [], "空预设一行都不铺（卡面不空一格）");
  assert.deepEqual(presetCardTags(null), []);
  assert.deepEqual(presetCardTags({ width: 1024, height: 1024 }), ["1024×1024"],
    "只钉了尺寸的预设也说尺寸");
  assert.deepEqual(presetCardTags({ family: "a", loras: [{ path: "  ", strength: 1 }] }), ["a"],
    "空路径的 LoRA 不算一颗（后端的形状门同一条：path 空白不收）");
  assert.deepEqual(presetCardTags({ steps: 0, duration: 0, quant: "" }), [],
    "出厂档不编数：0 与空串不铺一格");
  assert.deepEqual(presetCardTags({ family: "h3" }, (f) => (f === "h3" ? "Hunyuan 3" : f)), ["Hunyuan 3"],
    "家族名片由调用方给：卡面要说人读得动的那一名");
  assert.equal(presetCardDetail(img),
    "flux2-32b-krea-k2 · fp8 · 30 步 · 1024×1024 · LoRA：a.safetensors + b.safetensors",
    "悬浮那一句不收字数、LoRA 点名到文件（只认路径最后一发）——副标题为了一行收掉的在 tooltip 里看得见");
  assert.equal(presetCardDetail({}), "", "空预设连详情都不说");
});

await ok("卡面要说得出钉住的那一发：DiT 模型文件名上卡面，旧口径那行标签认得是机器写的（后端副标题上限同值）", () => {
  const py = readFileSync(fileURLToPath(new URL("../../../app/neostudio/home_layout.py", import.meta.url)), "utf8").replace(/\r\n/g, "\n");
  assert.match(py, new RegExp(`_MAX_SUB = ${PRESET_SUB_MAX}\\b`),
    `后端 _MAX_SUB 与前端 PRESET_SUB_MAX 同值（${PRESET_SUB_MAX}）：60 字收不下一枚模型名，钉住的东西就写不上卡面`);
  assert.ok(/seed\["models"\] = models/.test(py),
    "后端收 models（DiT 文件名那一发）：钉住的模型要在卡面上说得出");
  assert.ok(isAutoCardSub("int8 · 8 步 · 1024×1024"), "旧口径的那行标签认得是机器写的（口径换版才敢重铺）");
  assert.ok(isAutoCardSub("fp8_scaled · 30 steps · 1280×736 · 2 LoRA"), "英文界面写的标签行照认");
  assert.ok(!isAutoCardSub("涂抹要重绘的区域，遮罩当第二张参考图"), "人写的一句话不在这张表里，一个字都不动");
  assert.ok(!isAutoCardSub("int8"), "只有一格不算标签行——不拿一句人写的字当机器写的");
  // 用户版式里那张 Krea2 卡（参考端带来的那一份形状）：主标题人写的字不动，副标题按现口径重铺
  const card = { id: "custom_1", section: "create", title: "Krea2 Turbo", sub: "int8 · 8 步 · 1024×1024",
    icon: "image", target: "preset", value: "image", url: "",
    preset: { page: "image", seed: { family: "krea2", quant: "int8", steps: 8, width: 1024, height: 1024,
      models: { dit: "RedCraft2-Krea2RedMix2.1-Int8-Convrot.safetensors" } } } };
  const back = normalizeLayout({ custom: [card], order: { create: ["custom_1"] } }).custom.find((c) => c.id === "custom_1");
  assert.equal(back.preset.seed.models.dit, "RedCraft2-Krea2RedMix2.1-Int8-Convrot.safetensors",
    "读门不收掉钉住的模型（前端这一道只管 LoRA 形状与预设落点页）");
  const sub = presetCardSub(back.preset.seed, familyDisplay, true);
  assert.ok(sub.includes("RedCraft2-Krea2RedMix2.1-Int8-Convrot"), "卡面副标题说得出钉住的那一颗 DiT");
  assert.ok(sub.length <= PRESET_SUB_MAX, "重铺出来的那一句收进后端上限内：落盘不被剪尾");
  assert.equal(modelBaseName("models/dits/RedCraft2-Krea2RedMix2.1-Int8-Convrot.safetensors"),
    "RedCraft2-Krea2RedMix2.1-Int8-Convrot", "带目录的路径只认最后一发文件名，卡面去扩展名");
});

await ok("预设卡的主标题（卡面这一格用起来：钉的哪一家写哪一家）与副标题现值", () => {
  const disp = (f) => (f === "h3" ? "Hunyuan 3" : f);
  assert.equal(presetFamilyName({ family: "h3" }, disp), "Hunyuan 3");
  assert.equal(presetFamilyName({ family: "h3" }), "h3", "没名片就落内核签名，主标题不许空着");
  assert.equal(presetFamilyName({}), "", "没钉家族交空串：调用方落「出图预设 / 出片预设」");
  assert.equal(presetFamilyName({ family: "x".repeat(60) }).length, PRESET_TITLE_MAX,
    "主标题按后端那 40 字收，落盘不被剪尾");
  const onTitle = { id: "c1", section: "create", title: "Hunyuan 3", sub: "", icon: "film",
    target: "preset", value: "video", url: "", preset: { page: "video", seed: { family: "h3", steps: 20 } } };
  assert.equal(presetCardSub({ family: "h3", steps: 20 }, disp, false), "20 步",
    "家族已经上了主标题：副标题只说剩下的参数");
  assert.equal(presetCardSub({ family: "h3", steps: 20 }, disp, true), "Hunyuan 3 · 20 步",
    "主标题是人写的：家族回到副标题这一行，卡面不缺这一发");
  assert.ok(isAutoCardLabel("出图预设") && isAutoCardLabel("出片预设") && isAutoCardLabel("点开钉这套参数")
    && isAutoCardLabel("还没挑参数"), "机器写过的这几句要认得出来（换版时只换它们）");
  assert.ok(!isAutoCardLabel("写实人像") && !isAutoCardLabel(""), "人点字写的字不在这一列：一个字都不动");
  assert.ok(isAutoCardLabel(onTitle.title) === false, "一家之名写在标题上就不是机器写的字");
});

await ok("家族名片（卡面标签要说「钉的是哪一家」，不是内核签名）：读到 manifest 就灌，读不到落 id", () => {
  assert.equal(familyDisplay("h3"), "h3", "没灌名片之前落 id —— 卡面那一格不许空着");
  setFamilyNames({ families: { h3: { id: "h3", display: " Hunyuan 3 " }, nox: { id: "nox", display: "" } } });
  assert.equal(familyDisplay("h3"), "Hunyuan 3", "display 两头空白压掉：卡面那一格不吃空格");
  assert.equal(familyDisplay("nox"), "nox", "没有 display 的家族落 id");
  assert.equal(familyDisplay("ghost"), "ghost", "名片表里没有的家族落 id（家族换批不空屏）");
  assert.equal(familyDisplay(""), "");
  setFamilyNames(null);   // 读不到引擎那一发：旧名片不清空（首页重画不因为一次失败读空卡面）
  assert.equal(familyDisplay("h3"), "Hunyuan 3");
});

await ok("预设的读侧：按卡 id 现读一份，落点页对不上与读不到都落 null", async () => {
  const api = {
    async homeLayout() {
      return { custom: [
        card({ id: "p1", target: "preset", value: "image", title: "写实人像",
          preset: { page: "image", seed: { family: "flux2-32b-krea-k2", steps: 30 }, prompt: "cinematic portrait" } }),
        card({ id: "p2", target: "preset", value: "video", title: "一段成片",
          preset: { page: "video", seed: { family: "h3" } } }),
        card({ id: "p3", target: "url", value: "", url: "https://a.test" }),
      ] };
    },
  };
  clearPresetCache();
  const got = await readPreset(api, "p1", "image");
  assert.deepEqual(got, { id: "p1", title: "写实人像", page: "image",
    seed: { family: "flux2-32b-krea-k2", steps: 30 }, prompt: "cinematic portrait" });
  assert.equal(await readPreset(api, "p2", "image"), null, "出图页的预设不吃出片页的深链");
  assert.equal(await readPreset(api, "p3", "image"), null, "非预设卡读不出预设");
  assert.equal(await readPreset(api, "", "image"), null);
  assert.equal(await readPreset(api, "ghost", "image"), null, "卡被删了就落出厂档，不空屏");
  clearPresetCache();   // 缓存作废之后才看得见「读不到」这一发
  const dead = { async homeLayout() { throw new Error("404"); } };
  assert.equal(await readPreset(dead, "p1", "image"), null, "读不到版式（服务没起）页面照出厂档铺");
  const alive = { async homeLayout() { return { custom: [] }; } };
  assert.equal(await readPreset(alive, "p1", "image"), null, "读不到那一次不缓存成空表：重读一遍");
  clearPresetCache();
});

await ok("编辑卡：改内容不换 id，格子保住；板块换了两边 order 都跟上", () => {
  const lay = blankLayout();
  commitCustomCard(lay, card({ id: "c1", target: "url", url: "https://a.test" }));
  commitCustomCard(lay, card({ id: "c2", section: "material", title: "另一张" }));
  updateCustomCard(lay, { id: "c1", section: "create", title: "改了名", sub: "改了副标题",
    icon: "plug", target: "preset", value: "image", url: "",
    preset: { page: "image", seed: { family: "flux2-32b-krea-k2" } } });
  assert.equal(lay.custom.length, 2, "编辑是换内容，不是加一张");
  assert.equal(lay.custom[0].title, "改了名");
  assert.deepEqual(lay.custom[0].preset, { page: "image", seed: { family: "flux2-32b-krea-k2" } });
  assert.deepEqual(lay.order.create,
    ["image", "video", "canvas", "reverse", "reverse-video", "pose", "c1"],
    "id 不动 = 原来那一格保住");
  updateCustomCard(lay, { ...lay.custom[0], section: "edit" });
  assert.ok(!lay.order.create.includes("c1"), "搬走的板块要摘干净");
  assert.equal(lay.order.edit.slice(-1)[0], "c1");
  updateCustomCard(lay, { id: "ghost", section: "create", title: "x", target: "url" });
  assert.equal(lay.custom.length, 2, "版式里没有的卡不凭空冒出来");
});

await ok("首页卡片弹窗的参数面板：面板先开（只吃 manifest），清单在飞随后补（M18）", () => {
  const srcOf = (rel) => readFileSync(fileURLToPath(new URL(rel, import.meta.url)), "utf8").replace(/\r\n/g, "\n");
  const editor = srcOf("../../src/lib/home-editor.ts");
  assert.ok(!/Promise\.all\(\[manifestOnce\(\), libraryOnce\(\)\]\)/.test(editor),
    "面板不许等模型清单到手才铺：家族 / 尺寸 / 参数只吃 manifest —— 清单在真机是几十秒那一发，"
    + "等它到手才铺面板就是对着「读取模型家族与 LoRA 清单中…」干等");
  assert.ok(editor.includes("libraryRows(true)") && !editor.includes("engine.modelsLibrary()"),
    "清单吃共用缓存（lib/model-cache）：弹窗里不写第二份缓存、不自己打接口");
  assert.ok(/modelRows: rows === null \? undefined/.test(editor),
    "在飞的那一发清单交进共用胶囊（genParamChips → modelPanel），面板开了就铺得出");
  assert.ok(editor.includes("warmModelLibrary()"),
    "点开卡片弹窗就预热：多数时候清单已经在手，开局就有 LoRA 候选");
  assert.ok(!/每开一次重扫|libraryFetch/.test(editor),
    "不写「每开一次弹窗重扫一发」那一刀：共用缓存 + 写侧作废管刷新");
  const comp = srcOf("../../src/composer.ts");
  assert.ok(comp.includes("modelRows?: ModelLibraryRow[] | Promise<ModelLibraryRow[]>"),
    "modelPanel 吃得下在飞的清单（行一到就重铺角色行与 LoRA 行）；生成页与画布不传，时序不动");
  assert.ok(comp.includes("libraryRows(true)"),
    "生成页与画布那两处也吃共用缓存（并发开几颗面板只打一发后端）");
  assert.ok(/onPanelOpen: \(\) => \{[\s\S]*?fillLoraRows\(\);/.test(comp),
    "每次点开家族那一面都按现值重铺候选：扫之前点开的空下拉不能一直空着");
  const layout = srcOf("../../src/lib/home-layout.ts");
  assert.ok(layout.includes('t("出图预设")') && layout.includes('t("出片预设")'),
    "没钉家族时的那两个标题住在形状门（cardShapeForTarget），弹窗不写第二份");
  assert.ok(/export async function saveHomeLayout\([\s\S]{0,240}onDropped\?:/.test(layout),
    "落盘要把「交出去的卡被后端收了」逐张点名交出去——静默少一格是最难查的一类坑");
  assert.ok(/saveHomeLayout\(host\.api,[\s\S]{0,240}后端没收下这些卡/.test(editor),
    "「完成」落盘真的接了这一句：点了完成卡就没了不许静默");
  const home = srcOf("../../src/views/home.ts");
  assert.ok(/function cardFace\(card: HomeCard, displayOf: \(fam: string\) => string\)/.test(home),
    "卡的脸（主标题 / 副标题 / 悬浮那一句）在首页一处派生，口径住在 lib/home-layout.ts");
  assert.ok((home.match(/cardFace\(card, familyDisplay\)/g) || []).length === 2,
    "首页那张卡与悬浮快速入口共用同一份 cardFace：两处必须是同一张脸");
  assert.ok(home.includes("isAutoCardLabel(card.title)"),
    "旧版式里机器写的那句标题在卡面上换成钉的那一家——版式里存着的字不动，人写的字照原样");
  assert.ok(home.includes("presetCardDetail(seed, displayOf)"),
    "卡上的悬浮那一句是完整版（含 LoRA 文件名）：副标题为了一行收掉的在那里看得见");
  assert.ok(home.includes("homeEditor.decorateCard(node, { card })") && /if \(homeEditing && homeEditor\)/.test(home),
    "编辑态在每一张卡上长出铅笔与删除：控件只在这一处交，不交就是「首页卡不能删除和编辑」");
  assert.ok(/card\.target === "edit" && seed && !isEmptySeed\(seed\)/.test(home),
    "钉了 DiT 的编辑卡在首页说出那一家（与预设卡同一处派生，浮窗跟着同一份）");
  assert.ok(!home.includes("ns-home-card-tags"),
    "卡面不多那一行标签：副标题就是参数，同一件事在卡面上说两遍就是显两个数");
  assert.ok(!editor.includes("ns-home-card-tags") && !editor.includes("fillTagsSlot"),
    "弹窗预览同理（预览就是这张卡落上首页的样子，两处必须是同一张脸）");
  assert.ok(!srcOf("../../src/styles.css").includes(".ns-home-card-tag"),
    "标签行那一套样式整件出局：留着就是一份没人用的死码");
  assert.ok(/t\("预填提示词（可选）"\)/.test(editor) && /body\.hidden = true/.test(editor),
    "预填提示词默认收起（这一张卡的本意是钉参数，这一发是可选的）");
  assert.ok(editor.includes("currentPreset()") && /promptBox = promptEl/.test(editor),
    "收起时框本体照样挂着：落盘取值读的就是这一格，收起不许吞掉写过的字");
});

console.log(`M8 首页壳判据 ${n} 条全通`);



