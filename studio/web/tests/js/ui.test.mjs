/**
 * 改版判据：任务中心（收进顶栏「队列」浮层）+ 设置页（档表 / 深链 / 主题 / 语言 / 关于）。
 *
 * 钉的是 lib/tasks-view.ts 与 lib/settings-view.ts 那一层纯逻辑，外加页面契约
 * （DOM 与请求不进 Node，只钉源码里必须存在与必须不存在的写法）：
 *   1) 契约串不裸奔：status / kind / family 上屏都要过中文标签，认不出的原样交回（引擎加新状态要看得见）；
 *      家族显示名吃 caps 的 display，前端不写死第二份家族表；
 *   2) 进度只吃 step/steps：成功铺满、排队压着不动、失败与取消停在它停下的那一步——抹成 0 与抹成 100 都是谎；
 *   3) 耗时不吃 created：排队中的作业没有「开始」，就是 0；运行中吃当下，终态吃 finished；
 *   4) 空态三句分开：服务不在 / 队列真空 / 筛完没有，共用一句就是把三件事说成一件；
 *   5) 任务中心只有一处形态：顶栏一颗钮 + 弹出面板（参考端从来没有第二张任务页），
 *      整页版 views/tasks.ts 删干净，注册表 / 页签 / CSS 都不留它的痕迹；
 *   6) 设置页的档表只有一份：页签、深链 #/settings?tab=xxx、每档渲染哪几块面板同源；
 *      认不出的 tab 落第一档（注册表注释里 ?tab=mcp 那种历史链接不能空屏）；
 *      主题 / 语言 / 关于各成一档（参考端就是三块独立面板，不塞在「常规」表单里）。
 *   7) 编辑页机位是输入卡之上的行块（参考端 .neo-gallery-edit-angle：球 + 转角 / 俯仰 / 镜头三条滑杆），
 *      不是 chip 浮层——机位档把提示词框一并收起，句子由球当前档位现写。

 * 跑法：npm run test:js
 */
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import {
  EMPTY_JOB_FILTER, JOB_POLL_MS, MEM_CRIT_RATIO, MEM_WARN_RATIO, TERMINAL_STATUSES,
  filterJobs, fmtMib, formatElapsed, isJobFilterEmpty,
  isTerminal, jobCardTitle, jobElapsedMs, jobEmptyText, jobFamilyLabel, jobKindChips, jobKindLabel,
  jobPollMs, jobProgress, jobPromptOf, jobStatusChips, jobStatusLabel, jobSummaryText, memFreedText,
  memItemText, memLevelClass, queueEntryVisible, seedJobs, sortJobsNewest, taskRowToJob, vramFreeText,
} from "../../.tmp-m7/lib/tasks-view.js";
import {
  SETTINGS_PANELS, SETTINGS_TABS, resolveSettingsTab, settingsAllPanelIds, settingsTabHash,
  settingsTabHint, settingsTabLabel, settingsTabPanels, settingsTabRows,
} from "../../.tmp-m7/lib/settings-view.js";
import { STUDIO_APPS, appById, parseHash, tabAppIds } from "../../.tmp-m7/lib/registry.js";
import { THEMES, resolveTheme, systemTheme } from "../../.tmp-m7/lib/theme.js";
import {
  SECOND_CHOICES, defaultDurationSec, frameGrid, frameGridOf, framesForSeconds, secondsOfFrames,
} from "../../.tmp-m7/lib/gen-params.js";

let n = 0;
const ok = (label, fn) => { fn(); n += 1; console.log(`  ok  ${label}`); };
const srcOf = (rel) => readFileSync(fileURLToPath(new URL(rel, import.meta.url)), "utf8");

const CAPS = {
  image_families: { sd35: { id: "sd35", display: "SD 3.5", media: "image", caps: {} } },
  video_families: { wan22: { id: "wan22", display: "Wan 2.2", media: "video", caps: {} } },
};
const job = (over = {}) => ({
  id: "j-1", request: { prompt: "一只在雨里的柴犬" }, status: "running", stage: "denoise",
  step: 4, steps: 20, family: "sd35", kind: "image", created: 100, started: 100, finished: null,
  artifacts: [], metrics: {}, code: null, error: null, ...over,
});

/* ---------------- 任务中心 · 标签 ---------------- */

ok("状态徽标走中文标签，认不出的状态原样上屏（引擎加新状态不能显示成空白）", () => {
  assert.equal(jobStatusLabel("running"), "运行中");
  assert.equal(jobStatusLabel("succeeded"), "成功");
  assert.equal(jobStatusLabel("cancelled"), "已取消");
  assert.equal(jobStatusLabel("paused"), "paused", "契约里没见过的状态要看得见");
  assert.equal(jobStatusLabel(""), "");
});

ok("类型标签认 image/video/audio/text，家族显示名吃 caps 不吃写死表", () => {
  assert.equal(jobKindLabel("image"), "图片");
  assert.equal(jobKindLabel("VIDEO"), "视频", "大小写都要认");
  assert.equal(jobKindLabel("llm"), "llm", "没见过的类型原样交回");
  assert.equal(jobFamilyLabel("sd35", CAPS), "SD 3.5");
  assert.equal(jobFamilyLabel("wan22", CAPS), "Wan 2.2", "视频家族同样认");
  assert.equal(jobFamilyLabel("sd35", null), "sd35", "caps 没到就原样交回 id");
  assert.equal(jobFamilyLabel("", CAPS), "");
  assert.equal(jobCardTitle(job({}), CAPS), "图片 · SD 3.5");
  assert.equal(jobCardTitle(job({ family: "" }), CAPS), "图片", "没有家族就不带那一截");
});

/* ---------------- 任务中心 · 进度与耗时 ---------------- */

ok("进度只吃 step/steps：成功铺满、排队压着、失败与取消停在它停下的那一步", () => {
  assert.equal(jobProgress(job({ status: "succeeded", step: 20, steps: 20 })).pct, 100);
  assert.equal(jobProgress(job({ status: "queued", step: 0, steps: 20 })).pct, 0);
  assert.equal(jobProgress(job({ status: "running", step: 5, steps: 20 })).pct, 25);
  assert.equal(jobProgress(job({ status: "running", step: 5, steps: 20 })).live, true);
  assert.equal(jobProgress(job({ status: "queued" })).live, false);
  const failed = jobProgress(job({ status: "failed", step: 7, steps: 20 }));
  assert.equal(failed.pct, 35, "失败停在第 7 步，抹成 0 是谎");
  assert.ok(failed.text.includes("7"), "进度文字要带出停在哪一步");
  assert.equal(jobProgress(job({ status: "running", step: 3, steps: 0 })).pct, 0, "steps=0 不除零");
  assert.equal(jobProgress(job({ status: "running", step: 99, steps: 20 })).pct, 100, "越窗钳回 100");
});

ok("耗时不吃 created：排队中就是 0，运行中吃当下，终态吃 finished", () => {
  assert.equal(jobElapsedMs(job({ status: "queued", started: null })), 0);
  assert.equal(jobElapsedMs(job({ status: "running", started: 100, finished: null }), 106.5), 6500);
  assert.equal(jobElapsedMs(job({ status: "succeeded", started: 100, finished: 103 })), 3000);
  assert.equal(jobElapsedMs(job({ status: "running", started: 100 }), 90), 0, "时钟倒走不报负数");
  // 终态缺 finished（stale_task 收标等异常腿）：拿 updated（收标时刻）冻结，不随 now 涨
  assert.equal(jobElapsedMs(job({ status: "failed", started: 100, finished: null, updated: 130 }), 999), 30000);
  // 终态 finished / updated 都没有（老账本行）：兜底 now，不编
  assert.equal(jobElapsedMs(job({ status: "failed", started: 100, finished: null }), 999), 899000);
});

ok("耗时说人话：毫秒 / 秒 / 分秒 / 时分四档", () => {
  assert.equal(formatElapsed(0), "0 毫秒");
  assert.equal(formatElapsed(820), "820 毫秒");
  assert.equal(formatElapsed(1234), "1.2 秒");
  assert.equal(formatElapsed(45000), "45 秒");
  assert.equal(formatElapsed(185000), "3 分 05 秒");
  assert.equal(formatElapsed(3725000), "1 小时 02 分");
});

ok("提示词从 request 里取：卡片摘要与搜索同一份来源", () => {
  assert.equal(jobPromptOf(job({})), "一只在雨里的柴犬");
  assert.equal(jobPromptOf(job({ request: {} })), "");
  assert.equal(jobPromptOf(job({ request: null })), "");
});


/* ---------------- 任务中心 · 筛选与汇总 ---------------- */

const MIX = [
  job({ id: "a", kind: "image", status: "succeeded", created: 1, artifacts: ["out/a.png"], step: 20, steps: 20 }),
  job({ id: "b", kind: "video", status: "running", created: 3, family: "wan22", request: { prompt: "雪落下来" }, step: 2, steps: 22 }),
  job({ id: "c", kind: "image", status: "failed", created: 2, request: { prompt: "海边灯塔" }, code: "cuda_oom", error: "显存不够" }),
];

ok("筛选三维各自独立：状态 / 类型 / 搜索，空值就是全部", () => {
  assert.equal(filterJobs(MIX, EMPTY_JOB_FILTER).length, 3);
  assert.deepEqual(filterJobs(MIX, { status: "running", kind: "", q: "" }).map((j) => j.id), ["b"]);
  assert.deepEqual(filterJobs(MIX, { status: "", kind: "image", q: "" }).map((j) => j.id), ["c", "a"]);
  assert.deepEqual(filterJobs(MIX, { status: "", kind: "", q: "灯塔" }).map((j) => j.id), ["c"]);
  assert.deepEqual(filterJobs(MIX, { status: "", kind: "", q: "wan22" }).map((j) => j.id), ["b"], "搜索吃家族");
  assert.deepEqual(filterJobs(MIX, { status: "", kind: "", q: "out/a.png" }).map((j) => j.id), ["a"], "搜索吃产物名");
  assert.deepEqual(filterJobs(MIX, { status: "succeeded", kind: "video", q: "" }), [], "三维一起收");
  assert.deepEqual(filterJobs(MIX, { status: "", kind: "", q: "   " }).map((j) => j.id), ["b", "c", "a"], "空白搜索不筛");
});

ok("列表新的在前：刚提交的那一发第一眼看见", () => {
  assert.deepEqual(sortJobsNewest(MIX).map((j) => j.id), ["b", "c", "a"]);
  assert.deepEqual(sortJobsNewest([]).map((j) => j.id), []);
});

ok("筛子只列出真出现过的：计数与队列同一次算出来", () => {
  const chips = jobStatusChips(MIX);
  assert.deepEqual(chips.map((c) => c.id), ["", "running", "succeeded", "failed"]);
  assert.equal(chips[0].label, "全部");
  assert.equal(chips[0].count, 3);
  assert.equal(chips.find((c) => c.id === "running").count, 1);
  assert.ok(!chips.some((c) => c.id === "cancelled"), "没有已取消的作业就不占一格");
  const kinds = jobKindChips(MIX);
  assert.deepEqual(kinds.map((c) => c.id), ["", "image", "video"]);
  assert.equal(kinds.find((c) => c.id === "image").count, 2);
  assert.equal(kinds.find((c) => c.id === "image").label, "图片");
});

ok("汇总那一行：总数与各类计数，筛过之后补「显示 N 条」", () => {
  const all = jobSummaryText(MIX, 3);
  assert.ok(all.includes("共 3 条"), all);
  assert.ok(all.includes("运行中 1") && all.includes("成功 1") && all.includes("失败 1"), all);
  assert.ok(!all.includes("显示"), "没筛过就不报显示几条");
  assert.ok(jobSummaryText(MIX, 1).includes("显示 1 条"));
});

ok("空态三句分开：服务不在 / 队列真空 / 筛完没有", () => {
  const offline = jobEmptyText({ offline: true, total: 0, shown: 0 });
  const empty = jobEmptyText({ offline: false, total: 0, shown: 0 });
  const filtered = jobEmptyText({ offline: false, total: 5, shown: 0 });
  assert.ok(offline.includes("引擎服务不在"), offline);
  assert.ok(empty.includes("队列为空") && empty.includes("生图"), empty);
  assert.ok(filtered.includes("筛完"), filtered);
  assert.notEqual(offline, empty, "三件事不能共用一句话");
  assert.notEqual(empty, filtered);
});

ok("终态三条与轮询间隔：关掉自动刷新就不排这一发", () => {
  assert.deepEqual(TERMINAL_STATUSES.slice().sort(), ["cancelled", "failed", "succeeded"]);
  assert.equal(isTerminal("running"), false);
  assert.equal(isTerminal("succeeded"), true);
  assert.equal(jobPollMs(true), JOB_POLL_MS);
  assert.equal(jobPollMs(false), 0);
  assert.ok(JOB_POLL_MS >= 1000, "轮询别快过 1 秒，队列不是打字机");
  assert.equal(isJobFilterEmpty(EMPTY_JOB_FILTER), true);
  assert.equal(isJobFilterEmpty({ status: "running", kind: "", q: "" }), false);
});


/* ---------------- 设置页 · 档表与深链 ---------------- */

ok("设置页十档五段：id 唯一、每档都有说明与至少一块面板", () => {
  assert.deepEqual(SETTINGS_TABS.map((tab) => tab.id),
    ["startup", "pair", "llm", "providers", "caps", "dirs", "agent", "theme", "lang", "about"]);
  assert.deepEqual([...new Set(SETTINGS_TABS.map((tab) => tab.group))],
    ["启动与连接", "生成", "本机", "Agent", "界面"], "段的划分照参考端那四段 + Agent 一档");
  assert.equal(new Set(SETTINGS_TABS.map((tab) => tab.id)).size, SETTINGS_TABS.length, "档 id 不能重复");
  for (const tab of SETTINGS_TABS) {
    assert.ok(tab.label, `${tab.id} 缺页签名`);
    assert.ok(tab.hint.length >= 8, `${tab.id} 缺这一档的说明`);
    assert.ok(tab.panels.length >= 1, `${tab.id} 连一块面板都没有`);
  }
  const panels = settingsAllPanelIds();
  assert.equal(new Set(panels).size, panels.length, "一块面板挂在两档里，切档就会两块一起亮");
});

ok("主题 / 语言 / 关于各占一块面板：不与表单共用", () => {
  assert.deepEqual(settingsTabPanels("theme"), [SETTINGS_PANELS.theme]);
  assert.deepEqual(settingsTabPanels("lang"), [SETTINGS_PANELS.lang]);
  assert.deepEqual(settingsTabPanels("about"), [SETTINGS_PANELS.about]);
  assert.equal(SETTINGS_PANELS.theme, "settings-theme");
  assert.equal(SETTINGS_PANELS.lang, "settings-language");
  assert.equal(SETTINGS_PANELS.about, "settings-about");
});

ok("深链认 tab：认不出（含注册表注释里那个 ?tab=mcp）落第一档，不空屏", () => {
  assert.equal(resolveSettingsTab("llm"), "llm");
  assert.equal(resolveSettingsTab("caps"), "caps");
  assert.equal(resolveSettingsTab("agent"), "agent");
  assert.equal(resolveSettingsTab("theme"), "theme");
  assert.equal(resolveSettingsTab("about"), "about");
  assert.equal(resolveSettingsTab("mcp"), "startup");
  assert.equal(resolveSettingsTab(""), "startup");
  assert.equal(resolveSettingsTab(undefined), "startup");
  assert.equal(resolveSettingsTab(null), "startup");
});

ok("档表就是唯一来源：页签名 / 说明 / 面板 id 都点得到", () => {
  assert.equal(settingsTabLabel("llm"), "模型（LLM）");
  assert.equal(settingsTabLabel("nope"), "nope", "认不出的档名原样交回，不显示成空白");
  assert.ok(settingsTabHint("pair").includes("手机"), "手机连接那一档要说明白它是干什么的");
  assert.ok(settingsTabHint("caps").includes("能力"), "本机能力那一档要说明白它是干什么的");
  assert.deepEqual(settingsTabPanels("llm"), [SETTINGS_PANELS.llm]);
  assert.deepEqual(settingsTabPanels("nope"), settingsTabPanels("startup"), "认不出的档也给得出面板");
});

ok("深链那一形 parseHash 认：页名落 settings，tab 留给页自己认", () => {
  const route = parseHash(settingsTabHash("llm"));
  assert.equal(route.page, "settings");
  assert.equal(route.query.tab, "llm");
  assert.equal(resolveSettingsTab(route.query.tab), "llm");
  assert.equal(parseHash("#/settings").query.tab, undefined, "顶栏点进来的链接没有 tab，落第一档");
});

/* ---------------- 页面契约（DOM 与请求不进 Node，只钉写法） ---------------- */

const queueSrc = srcOf("../../src/lib/queue-panel.ts");
const settingsSrc = srcOf("../../src/views/settings.ts");
const mainSrc = srcOf("../../src/main.ts");
const css = srcOf("../../src/styles.css");

/** 基础规则的定义处数：@media 里的窄窗口档不算——那一档是同一份规则的换档，不是第二处定义。
 *  分组写法（`.a,\n.b { ... }`）里一枚类名只占一行选择器，同样算一处定义。 */
const baseRule = (cls) => {
  let inMedia = false;
  let hits = 0;
  for (const raw of css.split("\n")) {
    const line = raw.trim();
    if (line.startsWith("@media")) { inMedia = true; continue; }
    if (inMedia) {
      if (raw.startsWith("}")) inMedia = false;
      continue;
    }
    if (line.startsWith(cls + " {") || line.startsWith(cls + ",")) hits += 1;
  }
  return hits;
};

ok("任务中心只有一处形态：整页版删干净，注册表 / 页签 / CSS 都不留痕迹", () => {
  assert.ok(!STUDIO_APPS.some((a) => a.id === "tasks"), "注册表里不该再有任务页");
  assert.ok(!tabAppIds().includes("tasks"), "页签里不该再有任务中心");
  assert.ok(!mainSrc.includes("renderTasks"), "main.ts 不该再引任务页");
  assert.ok(!css.includes(".ns-tk-"), "整页版那套类名要跟着删干净");
});

ok("队列浮层补齐：筛选 / 搜索 / 摘要 / 进度条 / 耗时 / 空态 / 内存都有落点", () => {
  for (const needle of ["filterJobs(", "jobStatusChips(", "jobSummaryText(", "jobEmptyText(",
    "jobProgress(", "jobElapsedMs(", "formatElapsed(", "jobPollMs("]) {
    assert.ok(queueSrc.includes(needle), `缺 ${needle}`);
  }
  for (const cls of ["ns-queue-search", "ns-queue-chips", "ns-queue-chip", "ns-queue-summary",
    "ns-queue-bar", "ns-queue-empty", "ns-queue-mem-ram"]) {
    assert.ok(queueSrc.includes(cls), `缺 ${cls}`);
  }
});

ok("队列浮层收资源：收起把任务轮询、显存计时与进度流一起收，展开才排表", () => {
  assert.ok(/clearInterval\(pollTimer\)/.test(queueSrc), "任务轮询没有收口");
  assert.ok(/clearInterval\(memTimer\)/.test(queueSrc), "显存 / 内存计时没有收口");
  assert.ok(queueSrc.includes("armTimers(false)"), "收起要有那一条收口");
  assert.ok(queueSrc.includes("closeStreams()"), "进度流要跟着收");
  assert.ok(queueSrc.includes("streams.has(jobId)"), "同一发作业不重复订阅");
});

ok("「到该页」有落点：提交时登记来源页，认不出的按类型落回生图 / 生视频", () => {
  assert.ok(queueSrc.includes("export function queueTrack"), "面板要导出登记入口");
  assert.ok(/const PAGE_BY_KIND: Record<string, string> = \{ image: "image", video: "video" \}/.test(queueSrc),
    "兜底落点没有落点");
  assert.ok(queueSrc.includes("pages.get(job.id)"), "「到该页」不吃提交时登记的落点");
  for (const view of ["image", "video", "edit", "canvas/gen"]) {
    const src = srcOf(`../../src/views/${view}.ts`);
    assert.ok(src.includes("queueTrack("), `views/${view}.ts 提交时没登记来源页`);
  }
});

ok("设置页页签 + 深链落点：档表是唯一来源，写链接不自循环重绘", () => {
  assert.ok(settingsSrc.includes("ctx?.query?.tab"), "页要吃到路由递下来的 query");
  assert.ok(settingsSrc.includes("resolveSettingsTab("), "深链没有落点");
  // 形态照参考端：一张卡 + 左栏 tab（类名不改名，.ns-settings* 是参考端那一份）
  assert.ok(settingsSrc.includes("ns-settings") && settingsSrc.includes("ns-settings-tabs"), "左栏 tab 没有落点");
  assert.ok(settingsSrc.includes("ns-settings-tab") && settingsSrc.includes("ns-settings-content"), "tab 与内容栏没有落点");
  assert.ok(settingsSrc.includes("ns-settings-sep") && settingsSrc.includes("settingsTabRows("), "段间线没有落点");
  assert.ok(settingsSrc.includes("replaceState"), "写深链不能触发 hashchange 把这一页重绘一遍");
  assert.ok(!/getElementById\("settings-/.test(settingsSrc), "面板 id 走档表，不在页里散着写字符串");
  assert.ok(!settingsSrc.includes('t("POST /studio/settings'), "接口串不当界面文案（注释里留档不算）");
  assert.ok(!settingsSrc.includes('t("GET/POST /studio/llm'), "接口串不当界面文案（注释里留档不算）");
  // 密钥输入框住共用件（设置页与引导页同一份）：password 型跟着表单走，页里落的是共用件入口
  assert.ok(settingsSrc.includes("llmSettingsForm()"), "设置页 LLM 档要落共用件");
  assert.ok(srcOf("../../src/lib/llm-settings.ts").includes('type: "password"'), "M11 那几发密钥输入框照旧是 password 型");
});

ok("外部提供方按家拆 tab：每档只摆那家的格，初始落第一档（不两家叠着摆）", () => {
  assert.ok(settingsSrc.includes("ns-guide-tabs") && settingsSrc.includes("ns-guide-tab"),
    "页签条要预设引导页步内 tab 同一形态");
  assert.ok(settingsSrc.includes("data-provider"), "页签要按 data-provider 认档");
  assert.ok(settingsSrc.includes("providerSettingsForm(cur, id)"),
    "每档吃共用件拆格档（那家的格 + 那家的保存 + 那家的状态行）");
  // 初始落点（2026-12-31 用户报的反面判据）：建完两家 body 必须先收一次 select ——
  // 不收的话 hidden 只在点 tab 时才设，初始两家设置叠着摆，「拆 tab」变「一摊平铺」。
  assert.ok(/select\(PROVIDER_TABS\[0\]\)/.test(settingsSrc),
    "建完要先收第一档（否则初始两家都摆着）");
  const providerSrc = srcOf("../../src/lib/provider-settings.ts");
  assert.ok(providerSrc.includes("res.providers.filter((p) => p.id === only)"),
    "拆格档的状态行只说自己那家（别家状态不在这档噪声）");
});

ok("Agent 档（3.4 设置卡）：独占一块面板，写闸 / 终端子闸 / 审计入口都有落点", () => {
  assert.deepEqual(settingsTabPanels("agent"), [SETTINGS_PANELS.agent]);
  assert.equal(SETTINGS_PANELS.agent, "settings-agent");
  assert.ok(settingsTabHint("agent").includes("审计"), "Agent 档要说明白它管审计");
  assert.ok(settingsSrc.includes("buildAgent("), "设置页要挂 Agent 档");
  assert.ok(settingsSrc.includes("agent_writes"), "写闸开关要落 agent_writes 键");
  assert.ok(settingsSrc.includes("agent_shell"), "终端子闸开关要落 agent_shell 键");
  assert.ok(settingsSrc.includes("agent.audit("), "审计入口要走读侧路由");
});

ok("左栏 tab 的段间线由档表派生：换段才插线，线里不写字", () => {
  const rows = settingsTabRows();
  assert.equal(rows.length, SETTINGS_TABS.length, "tab 数目就是档表数目，线不占一格");
  assert.equal(rows[0].sepBefore, false, "第一格前面不排线：条首悬一条线就是半截空栏（参考端 tabs.children.length 同口径）");
  const seps = rows.filter((r) => r.sepBefore).length;
  const groups = new Set(SETTINGS_TABS.map((tab) => tab.group));
  assert.equal(seps, groups.size - 1, "段间线条数 = 段数 - 1");
  assert.ok(SETTINGS_TABS.every((tab) => tab.group), "每一档都要有段名，线才知道切在哪");
});

ok("路由把深链的 query 递给页：注册表声明的 deep 从此有落点", () => {
  assert.ok(mainSrc.includes("ctxFromHash"), "路由没有解析 query 这一发");
  assert.ok(/render\(target,\s*ctx\)/.test(mainSrc), "query 没有交到页里");
  assert.ok(mainSrc.includes("parseHash(location.hash).query"), "query 的解析只有一份");
});

ok("注册表：设置页卡片副标题说全这一页，页签顺序逐位钉死", () => {
  const sub = appById("settings")?.sub ?? "";
  assert.ok(sub.includes("手机连接") && sub.includes("本机能力") && sub.includes("模型（LLM）"), `副标题没覆盖这一页：${sub}`);
  assert.notEqual(sub, "生成默认值与界面深浅", "这一页早就不止这些");
  assert.equal(STUDIO_APPS.find((a) => a.id === "settings")?.deep, "tab", "深链键还在注册表点一次名");
  assert.deepEqual(tabAppIds(),
    ["home", "image", "edit", "video", "canvas", "monitor", "preset-guide", "agent"]);
});

ok("CSS：队列筛子与设置页（含主题 / 语言 / 关于）每一类只定义一次", () => {
  for (const cls of [".ns-queue-filter", ".ns-queue-search", ".ns-queue-chips", ".ns-queue-chip",
    ".ns-queue-chip-n", ".ns-queue-summary",
    ".ns-settings", ".ns-settings-tabs", ".ns-settings-tab", ".ns-settings-sep",
    ".ns-settings-content", ".ns-settings-hint",
    ".ns-theme", ".ns-theme-row", ".ns-theme-status", ".ns-theme-hint",
    ".ns-lang", ".ns-lang-row", ".ns-lang-hint",
    ".ns-about-version", ".ns-about-rows", ".ns-about-row", ".ns-about-label", ".ns-about-value",
    ".ns-about-copy", ".ns-about-open"]) {
    assert.equal(baseRule(cls), 1, `${cls} 的基础规则定义了 ${baseRule(cls)} 处`);
  }
  assert.ok(css.includes(".ns-queue-chip.is-on"), "选中档要有落点");
  assert.ok(css.includes(".ns-settings-tab.active"), "tab 选中态没有落点");
  assert.ok(css.includes(".ns-settings-content .panel > .panel-head > .panel-title { display: none; }"),
    "档名就是面板名：右侧那一份重复标题要藏掉");
  // 设置页 tab 的选中态照参考端：半透明蓝底 + inset 描边，竖栏贴左缘、横滚条贴底缘
  assert.ok(css.includes("inset 2px 0 0 var(--ns-primary)"), "竖栏选中描边贴左缘");
  assert.ok(css.includes("inset 0 -2px 0 var(--ns-primary)"), "横滚条选中描边贴底缘");
  assert.ok(css.includes("@media (max-width: 720px)"), "窄窗口要有那一档");
});

ok("CSS：顶栏「队列」每一类只定义一次，浮层钉在顶栏下方", () => {
  for (const cls of [".ns-queue-toggle", ".ns-queue-badge", ".ns-queue", ".ns-queue-head",
    ".ns-queue-title", ".ns-queue-note", ".ns-queue-mem", ".ns-queue-mem-clear", ".ns-queue-list",
    ".ns-queue-empty", ".ns-queue-day", ".ns-queue-row", ".ns-queue-thumb", ".ns-queue-main",
    ".ns-queue-top", ".ns-queue-kind", ".ns-queue-label", ".ns-queue-prompt", ".ns-queue-meta",
    ".ns-queue-bar", ".ns-queue-side", ".ns-queue-status", ".ns-queue-actions", ".ns-queue-act",
    ".ns-queue-drop"]) {
    assert.equal(baseRule(cls), 1, `${cls} 的基础规则定义了 ${baseRule(cls)} 处`);
  }
  assert.ok(css.includes(".ns-queue[hidden] { display: none; }"), "收起的面板必须真收起来（author 规则压过 UA）");
  assert.ok(css.includes(".ns-queue-toggle[hidden] { display: none; }"), "离线收掉的入口必须真消失");
  assert.ok(/#topbar\s*\{[^}]*position:\s*relative/.test(css), "浮层要有定位根");
});

ok("CSS：输入框 chip 行与家族弹窗只三档字号 —— 控件 12px、说明 11px、徽标 10px", () => {
  const sizeOf = (cls) => {
    /* 一个类名可以铺在多条规则里（`.ns-gen-run,` 的字号在合并那条、`.ns-gen-run {` 只管配色）：
       注释先剥掉（注释里写着的旧写法不算生效），再挨个规则头扫过去，取第一条带字号的 */
    const plain = css.replace(/\/\*[\s\S]*?\*\//g, "");
    const heads = [`\n${cls} {`, `\n${cls},`];
    for (let from = 0; ; ) {
      const idxs = heads.map((h) => plain.indexOf(h, from)).filter((i) => i >= 0);
      if (!idxs.length) break;
      const at = Math.min(...idxs);
      const block = plain.slice(at, plain.indexOf("}", at));
      const hit = /font(?:-size)?\s*:\s*([^;]+);/.exec(block);
      if (hit) return hit[1].trim();
      from = at + 1;
    }
    assert.fail(`styles.css 里 ${cls} 没有带字号的规则`);
  };
  const pxOf = (cls) => {
    const m = /(\d+)px/.exec(sizeOf(cls));
    return m ? Number(m[1]) : 0;
  };
  /* 控件档钉 **12px** 且标签与值同色 —— 字号漂不是浏览器抬的：探针实测（Edge headless 量 select 字宽
     与 canvas 真字宽）12px→13px 两处都差 8.3px，控件老老实实认 CSS 的字号。字号让人觉得「不一致」，
     一半来自一档一类各写各的（标签 11 / 值 12 / 尖角 9 / 弹窗里的 select 干脆没规则、跟着 body 14px），
     另一半来自颜色：标签走 --ns-dim 灰、值走 --ns-fg 亮，暗底上亮字发胀，同字号也读成大小不齐。
     所以这一档逐类钉字号 + 钉标签与值同色 + 钉弹窗容器字号（弹窗里的通用 .input 是 font: inherit） */
  const control = new Map([
    [".ns-chip", "12px"],
    [".ns-chip-label", "12px"],
    [".ns-chip-value", "12px"],
    [".ns-param-panel", "12px"], // 弹窗容器：不写这一句，里面的 .input.select 跟着 body 14px
    [".ns-panel-title", "12px"], // 家族弹窗标题 / LoRA 标题
    [".ns-model-row > .ns-model-label", "12px"], // 角色标签
    [".ns-model-row > select", "12px"], // 角色下拉 + LoRA 下拉
    [".ns-param-row > .ns-param-label", "12px"], // 自定参数标签
    [".ns-param-row > .input", "12px"], // 参数数值框（含负向提示 textarea）
    [".ns-param-select", "12px"], // 参数面板里的家族下拉（此前一条规则都没有，跟着 body 14px）
    [".ns-model-check", "12px"], // 「显示全部模型」勾选行（同上）
    [".ns-lora-add", "12px"], // 「+ 添加 LoRA」
    [".ns-lora-strength", "12px"], // LoRA 强度框
    [".ns-lora-del", "12px"], // LoRA 删除钮
    [".ns-model-adv-toggle", "12px"], // 「扩展（加速 Adapter）」那一行入口
    [".ns-gen-prompt", "12px"], // 提示词框（改前吃 UA 的 13.33px）
    [".ns-gen-run", "12px"], // 生成 / 取消钮
    [".ns-chip-group", "12px"], // 提示词一体胶囊的壳（文字入口 + 图标小钮共用一副壳）
    [".ns-chip-part", "12px"], // 壳里的件：文字入口与图标小钮同一档
    [".ns-chip-part-icon", "12px"], // 壳里的图标件（字号同档，图标本身 13px）
  ]);
  for (const [cls, want] of control) assert.equal(sizeOf(cls), want, `${cls} 对不上控件档 ${want}`);
  assert.equal(sizeOf(".nav-btn"), "13px", "顶栏页签是顶栏那一档，不跟 composer 控件档");
  /* 弹窗里所有原生控件吃容器字号：通用 `.input` 写的是 `font: inherit`，弹窗不写字号时它跟着 body
     14px ——「生成家族」顶上那枚家族选择比下面角色行大一号就是这么来的 */
  const panelCtl = /\.ns-param-panel \.input,[\s\S]*?\n\}/.exec(css.replace(/\/\*[\s\S]*?\*\//g, ""));
  assert.ok(panelCtl, "弹窗里没有「原生控件吃容器字号」那条规则（.ns-param-panel .input/select/textarea/button）");
  assert.ok(/font:\s*inherit/.test(panelCtl[0]), "弹窗里的原生控件要 font: inherit（吃容器 12px，不自定一档）");
  /* 字号要真生效：`font: 12px/1 inherit` 这种简写是无效 CSS —— inherit 不能当简写的一个分量，
     整条声明被浏览器丢掉，于是壳 / 提示词框 / LoRA 钮一直吃 body 14px 或 UA 的 13.33px，
     而标签那条 font-size 认账 → 同一排胶囊里标签 12px、值 14px（上一版就是这样的）。
     字号一律长手写；带 px 的 font 简写里出现 inherit 就红 */
  const badShorthand = [...css.replace(/\/\*[\s\S]*?\*\//g, "").matchAll(/font\s*:\s*[^;]*;/g)]
    .filter((m) => /\d+px/.test(m[0]) && /\binherit\b/.test(m[0]))
    .map((m) => m[0].trim());
  assert.ok(!badShorthand.length, `无效 font 简写（inherit 当分量，整条被丢）：${badShorthand.join(" / ")}`);
  assert.equal(sizeOf(".ns-chip-select"), "inherit", "chip 里的原生 select 吃壳的字号，不自定一档");
  assert.equal(sizeOf(".ns-chip-caret"), "11px", "尖角比正文小一号（箭头档）");
  assert.equal(sizeOf(".ns-chip-badge"), "10px", "角标是徽标，不与正文同档");
  // 控件档只许 12px（一档一类各写各的 —— 11 / 13 / 14 混铺 —— 就是「字号不一致」的来源）
  const strays = [...control.keys()].filter((cls) => pxOf(cls) !== 12);
  assert.ok(!strays.length, `控件档只许 12px：${strays.map((c) => `${c}=${sizeOf(c)}`).join(" ")}`);
  // 同字号还不够：标签走 --ns-dim 灰、值走 --ns-fg 亮、原生 select 吃 UA 纯白时，
  // 暗底上亮字发胀，同字号也读成大小不齐 —— 这一档全走壳的颜色
  const colorOf = (cls) => {
    const plain = css.replace(/\/\*[\s\S]*?\*\//g, "");
    const heads = [`\n${cls} {`, `\n${cls},`];
    for (let from = 0; ; ) {
      const idxs = heads.map((h) => plain.indexOf(h, from)).filter((i) => i >= 0);
      if (!idxs.length) break;
      const at = Math.min(...idxs);
      const hit = /(^|\n)\s*color:\s*([^;]+);/.exec(plain.slice(at, plain.indexOf("}", at)));
      if (hit) return hit[2].trim();
      from = at + 1;
    }
    assert.fail(`styles.css 里 ${cls} 没有带颜色的规则`);
  };
  const colors = new Map([
    [".ns-chip-label", "var(--ns-fg)"],
    [".ns-chip-value", "var(--ns-fg)"],
    [".ns-model-row > .ns-model-label", "var(--ns-fg)"],
    [".ns-param-row > .ns-param-label", "var(--ns-fg)"],
    [".ns-panel-title", "var(--ns-fg)"],
    [".ns-chip-select", "inherit"], // 原生控件跟壳同色（UA 给的是纯白）
    [".ns-model-row > select", "inherit"],
    [".ns-param-select", "inherit"],
    [".ns-chip-part", "var(--ns-fg)"],   // 一体胶囊里的文字入口与标签同色
    [".ns-chip-part-icon", "var(--ns-dim)"], // 图标件平时弱一档，悬浮才亮
  ]);
  for (const [cls, want] of colors) {
    assert.equal(colorOf(cls), want, `${cls} 要与同排的控件同色（灰字/纯白在同字号下读起来大小不齐）`);
  }
  // 说明档：家族弹窗 hint / 参数面板 hint 与尾注 / 字数计数 / 示例注同档
  for (const cls of [".ns-model-hint", ".ns-panel-hint", ".ns-lora-hint", ".ns-param-hint",
    ".ns-param-foot", ".ns-gen-count", ".ns-param-samples"]) {
    assert.equal(sizeOf(cls), "11px", `${cls} 是说明档，不该跟控件同档`);
  }
  // 结果条（批量「摆到画布」的落点）只定义一次，且 hidden 要真收起来
  assert.equal(baseRule(".ns-gen-results-bar"), 1,
    `.ns-gen-results-bar 的基础规则定义了 ${baseRule(".ns-gen-results-bar")} 处`);
  assert.ok(css.includes(".ns-gen-results-bar[hidden]"), "结果条的 hidden 要真收起来");
  // 结果条住在滚动层外（.ns-gen 顶上一行）：进网格的 sticky 会被钉在自己那一行里永远钉不住，
  // 滚起来浮在内容中间（2026-12-23 小屏实测「显示乱了」那副样子）——这副形态不许再回去；
  // 输入卡浮在滚动舞台上方，底色必须不透明：半透底会把滚到下面的卡与注字透上来，字叠字
  const barRule = (css.match(/\.ns-gen-results-bar \{[^}]*\}/) ?? [""])[0];
  assert.ok(!/position: sticky/.test(barRule), "结果条又回网格里的 sticky 了：grid item 钉不住，滚起来浮在内容中间");
  const dockCardRule = (css.match(/\.ns-gen-dock \.ns-gen-card \{[^}]*\}/) ?? [""])[0];
  assert.match(dockCardRule, /background: var\(--ns-panel\)/,
    "输入卡底色不透明：滚到下面的卡与注字会透上来，字叠字比不铺玻璃还乱");
  assert.match(css, /\.ns-gen \{[^}]*display: flex;[^}]*flex-direction: column/,
    ".ns-gen 不是竖排：结果条没占住顶上一行");
  // overflow: hidden 把结果卡变成 scroll container：网格自动行的固有尺寸贡献塌成边框宽
  // （实测 2px），四张卡叠成一摞（用户实测「还是重叠」）；clip 一样裁圆角、不踩这坑
  const clipRule = (css.match(/\.ns-gen-clip \{[^}]*\}/) ?? [""])[0];
  assert.match(clipRule, /overflow: clip/,
    "结果卡的 overflow 不是 clip：hidden 会把网格自动行塌成 2px，卡叠卡");
  // 媒体盒贴自己的比例、居中：width:100% + max-height 那一档会把竖屏成片压成黑边细条
  const mediaRule = (css.match(/\.ns-gen-artifact,\s*\.ns-gen-player \{[^}]*\}/) ?? [""])[0];
  assert.match(mediaRule, /width: auto/, "媒体盒又回全宽了：竖屏成片被压成黑边细条，不按比例");
  assert.match(mediaRule, /max-width: 100%/, "媒体盒没有 max-width 收口：宽片会撑出卡片");
});

ok("生图页的提示词入口是一副一体胶囊：三颗并排收成一颗，存提示词弱化成一枚图标小钮", () => {
  const imagePage = srcOf("../../src/views/image.ts");
  assert.ok(/chipGroup\(\{[\s\S]{0,4000}?icon: "dice"[\s\S]{0,1200}?icon: "save"/.test(imagePage),
    "「提示词 / 抽一条 / 存为提示词」没收成一体胶囊（一副壳里一个文字入口 + 两枚图标件）");
  assert.ok(!imagePage.includes("ns-chip-dice"), "chip 行里还铺着独立的骰子胶囊");
  assert.ok(!imagePage.includes("llmChip("), "生图页不该吃 LLM 胶囊（存提示词是本地动作，不吃闸门）");
  const plain = css.replace(/\/\*[\s\S]*?\*\//g, "");
  const ruleOf = (sel) => {
    const at = plain.indexOf(`\n${sel} {`);
    assert.ok(at >= 0, `样式里没有 ${sel} 规则`);
    return plain.slice(at, plain.indexOf("}", at));
  };
  // 壳里的件不带自己的底色：底色与描边只有壳一副，件之间靠一条分隔线
  for (const sel of [".ns-chip-part", ".ns-chip-part-icon"]) {
    const rule = ruleOf(sel);
    assert.ok(/background: transparent/.test(rule), `${sel} 自带底色（壳只该有一副底色）`);
    assert.ok(/font-family: inherit/.test(rule), `${sel} 没跟 UI 字体走`);
  }
  const shell = ruleOf(".ns-chip-group");
  assert.ok(/height: 26px/.test(shell) && /padding: 0;/.test(shell),
    "一体胶囊的壳要把盒压平（内距交给壳里的件，壳只描一副边）");
  assert.ok(/\.ns-chip-part:first-child\s*\{[^}]*border-left:\s*none/.test(plain),
    "壳里第一个件不该带左分隔线");
  // 紧凑三条（探针实测出来的坑）：不吃通用壳的 max-width 250px、不许被 flex 挤扁、入口那件定宽 + 省略号
  assert.ok(/max-width:\s*none/.test(shell), "一体胶囊还吃通用壳的 max-width 250px（一颗顶开半行）");
  assert.ok(/flex:\s*none/.test(shell), "一体胶囊没锁住收缩：flex 会把壳挤扁、件被裁掉（探针实测壳 48px 而件要 120px）");
  assert.ok(/\.ns-chip-part-label\s*>\s*\.ns-chip-label\s*\{[^}]*text-overflow:\s*ellipsis/.test(plain),
    "入口那件的长名字没有省略号（池里 60 字的提示词会把整颗顶开）");
});

ok("chip 壳上不铺名称档：壳上是关键值，名字进 title 与 aria-label，参数 chip 的值跟着面板动", () => {
  const composer = srcOf("../../src/composer.ts").replace(/\r\n/g, "\n").replace(/\/\*[\s\S]*?\*\//g, "");
  const chipSelectBody = /export function chipSelect\([\s\S]*?\n\}\n/.exec(composer)?.[0] ?? "";
  const chipPanelBody = /export function chipPanel\([\s\S]*?\n\}\n/.exec(composer)?.[0] ?? "";
  assert.ok(chipSelectBody && chipPanelBody, "composer 里找不到 chipSelect / chipPanel");
  for (const [name, block] of [["chipSelect", chipSelectBody], ["chipPanel", chipPanelBody]]) {
    assert.ok(!block.includes("ns-chip-label"), `${name} 还在壳上铺名称档（壳上只该是关键值）`);
    assert.ok(block.includes('"aria-label"'), `${name} 的壳没有 aria-label（名字要有去处）`);
    assert.ok(block.includes("title:"), `${name} 的壳没有 title（悬浮要说清这颗是什么）`);
  }
  assert.ok(chipPanelBody.includes("setValue"), "chipPanel 要把关键值开放给页面更新");
  // 家族预设那类是代码写的 `.value`，不吃 input 事件 → 打开面板那一下要按现值重算
  assert.ok(chipPanelBody.includes("onPanelOpen?.()"), "chipPanel 打开时不重算壳上的关键值");
  assert.ok(chipPanelBody.includes("dispose"), "chipPanel 要能被收掉（画布节点重画 / 卸节点）");
  /* 参数面板与壳上的关键值只有一处出处（composer.genParamChips）：出图页 / 出片页 / 画布生成节点
     共用这一件 —— 页面各自铺一份面板就是三处口径各说各话 */
  const chipsBody = /export function genParamChips\([\s\S]*\n\}\n/.exec(composer)?.[0] ?? "";
  assert.ok(chipsBody, "composer 里找不到共用参数胶囊 genParamChips");
  assert.ok(/const paramChip = chipPanel\(\{[^}]*value: paramChipText\(\)/.test(chipsBody),
    "共用参数 chip 起手没有关键值");
  assert.ok(/onPanelOpen: \(\) => paramChip\.setValue\(paramChipText\(\)\)/.test(chipsBody),
    "共用参数 chip 打开面板不重算关键值（家族预设写完值，壳还停在旧值上）");
  assert.ok(chipsBody.includes('paramBody.querySelectorAll("input, select, textarea")'),
    "参数面板里的输入不回填壳上的关键值");
  // 宽高不在参数面板里铺行：尺寸那一档（含「自定义」弹窗）全在「尺寸」chip 里
  assert.ok(!/paramRow\(t\("宽"\)/.test(chipsBody), "参数面板里还铺着「宽」行（尺寸 chip 里已经管了）");
  assert.ok(!/paramRow\(t\("高"\)/.test(chipsBody), "参数面板里还铺着「高」行");
  assert.ok(/promptCustomSize\(\{/.test(chipsBody), "「自定义」尺寸没有弹窗可填（宽高行撤了总得有个入口）");
  for (const view of ["image", "video"]) {
    const src = srcOf(`../../src/views/${view}.ts`);
    assert.ok(src.includes("genParamChips({"), `${view} 页没用共用的参数胶囊（画布节点吃的是同一件）`);
    // 模式 chip 是页本地的一枚（档表由 applyMode 按家族能力位派生，不进共用件）：
    // chipPanel 不在禁单里；禁的是把共用面板那几件在页面里再铺一份
    for (const moved of ["modelPanel(", "paramRow(", "promptCustomSize(", "paramChip.setValue("]) {
      assert.ok(!src.includes(moved), `${view} 页还在自己铺 ${moved}（共用件里那一份没人吃）`);
    }
  }
  // 画布生成节点吃的也是同一件（见 m10-canvas 的画布控件判据）
  assert.ok(srcOf("../../src/views/canvas/gen.ts").includes("genParamChips({"),
    "画布生成节点没用共用的参数胶囊");
  // 关键值清成空串时不占位（空壳不留一段空隙）
  assert.ok(/\.ns-chip-value\[hidden\]\s*\{[^}]*display:\s*none/.test(css.replace(/\/\*[\s\S]*?\*\//g, "")),
    "空的关键值要真收起");
});

/* ---------------- 顶栏「队列」：按钮 + 弹出面板（形态照参考端 queue-panel.js） ---------------- */

ok("顶栏「队列」：一颗钮 + 弹出面板，展开才轮询、收起全停表", () => {
  const html = srcOf("../../index.html");
  const q = srcOf("../../src/lib/queue-panel.ts");
  assert.ok(html.includes('id="ns-queue-toggle"'), "顶栏入口没有落点");
  assert.ok(mainSrc.includes("initQueuePanel("), "面板没有接进壳里");
  assert.ok(mainSrc.includes("queue?.setOnline(true)") && mainSrc.includes("queue?.setOnline(false)"), "入口要跟着引擎进出");
  assert.ok(q.includes('getElementById("ns-queue-toggle")'), "入口没有接线");
  assert.ok(/panelEl\.hidden = !on/.test(q), "钮点下去要翻面板");
  assert.ok(/clearInterval\(pollTimer\)/.test(q) && /clearInterval\(memTimer\)/.test(q), "收起要把轮询全停");
  assert.ok(q.includes("armTimers(false)"), "收起要有那一条收口");
  assert.ok(q.includes("closeStreams()"), "收起要把进度流关掉");
  assert.ok(q.includes("streams.has(jobId)"), "同一发作业不重复订阅");
  assert.ok(q.includes("jobPollMs(true)"), "轮询节拍走同一份口径");
  assert.ok(q.includes("ns-queue-day"), "列表要按提交日分组");
  assert.ok(q.includes("Lightbox.open("), "产物点开走灯箱");
  assert.ok(q.includes("engine.cancel(") && q.includes("engine.unload()"), "取消与清理要有落点");
});

ok("顶栏「设置」是右端那枚图标位，不是页签：注册表不给 tab，字形在启动这一轮注入", () => {
  const html = srcOf("../../index.html");
  const reg = srcOf("../../src/lib/registry.ts");
  const app = appById("settings");
  assert.ok(app, "注册表里要有设置页");
  // 参考端 app-registry.js:49 就没有 tab：顶栏那一格是图标位，页签条不吃这一格宽度
  assert.equal(app.tab, undefined, "设置不给页签文字（入口 = 顶栏图标位 + 首页直连卡）");
  assert.equal(app.section, "material", "首页那张直连卡还在素材板块");
  assert.equal(app.icon, "gear", "首页卡与顶栏图标位同一枚 gear");
  assert.ok(/id:\s*"settings"[\s\S]{0,240}ready:\s*true/.test(reg), "registry.ts 里设置没置 ready");
  // 入口是锚点：路由由 hashchange 接管，不等页模块图
  assert.ok(/<a class="ns-head-btn" id="ns-settings-btn" href="#\/settings"/.test(html),
    "顶栏图标位没有落点（参考端 index.html 的 #ns-settings-btn，不改名）");
  assert.ok(mainSrc.includes("initSettingsEntry()"),
    "字形要在启动这一轮注入（顶栏先空一格、过几秒才长出齿轮就是少一个入口）");
  assert.ok(/setIcon\(settingsBtn, "gear", 15\)/.test(mainSrc), "字形走中央图标层（参考端 setIcon(btn, \"gear\", 15)）");
  assert.ok(mainSrc.includes('toggle("ns-head-btn-on", id === "settings")'),
    "落在设置页要点亮图标位（参考端 studio-app.js:128）");
  assert.ok(mainSrc.includes('settingsBtn.title = t("设置")'),
    "title 吃语言：index.html 那枚中文只是 JS 跑不动时的落点");
});

ok("CSS：图标位只定义一次、触摸档给到 44px；首页卡一行不折", () => {
  assert.equal(baseRule(".ns-head-btn"), 1, `.ns-head-btn 的基础规则定义了 ${baseRule(".ns-head-btn")} 处`);
  assert.ok(css.includes(".ns-head-btn-on"), "点亮态没有落点（参考端 .ns-head-btn-on）");
  assert.ok(/\.nav-btn,\s*\n\s*\.ns-head-btn,/.test(css), "触摸档要给到 44px 触摸目标（参考端 style.css:1111）");
  // 首页卡一行不折：留 flex-wrap 的话副标题一长就换行 —— 图标孤零零一行、文字第二行、
  // 箭头被 margin-left:auto 顶在第一行右端（四张卡里最长那句「设置」就是那副散架样）
  const at = css.indexOf(".ns-home-card {");
  assert.ok(at >= 0, "首页卡的基础规则没有落点");
  assert.ok(!/flex-wrap/.test(css.slice(at, at + 320)), "首页卡不许折行（参考端 .ns-home-card 没有 flex-wrap）");
});

ok("主题 / 语言 / 关于三档在页里有落点：选完即生效，没有保存按钮", () => {
  assert.ok(settingsSrc.includes("ns-theme") && settingsSrc.includes("ns-theme-row"), "主题单选行没有落点");
  assert.ok(settingsSrc.includes("ns-theme-status"), "当前生效那一行没有落点");
  assert.ok(settingsSrc.includes("ns-lang") && settingsSrc.includes("ns-lang-row"), "语言单选行没有落点");
  assert.ok(settingsSrc.includes("ns-about-version") && settingsSrc.includes("ns-about-rows"), "关于没有落点");
  assert.ok(settingsSrc.includes("ns-about-copy") && settingsSrc.includes("ns-about-open"), "路径行的复制 / 打开没有落点");
  assert.ok(settingsSrc.includes("studio.info("), "关于的数据没有落点");
  // 主题与语言不在「启动与连接」那张表单里：参考端各成一档，选完即落盘
  assert.ok(!/const theme = select\(/.test(settingsSrc), "主题不该再是表单里的一枚下拉");
  assert.ok(!/const language = select\(/.test(settingsSrc), "语言不该再是表单里的一枚下拉");
  assert.ok(settingsSrc.includes("applyThemeChoice("), "主题档要把选择交给统一的落值口");
  assert.ok(settingsSrc.includes("setLang("), "切语言要有落点");
});

ok("「跟随系统」打通三层：设置里存的是选择，页面 / 桌面壳 / 桌面启动各自落值", () => {
  const themeSrc = srcOf("../../src/lib/theme.ts");
  const main = srcOf("../../src/main.ts");
  const html = srcOf("../../index.html");
  // 三档选择：跟随系统 / 浅色 / 深色（参考端 THEMES 同序）
  assert.deepEqual(THEMES.map((o) => o.value), ["auto", "light", "dark"], "主题档要三档且跟随系统打头");
  assert.ok(settingsSrc.includes("THEMES.map("), "主题单选行要吃同一份档表，不在页面里写死第二份");
  assert.ok(settingsSrc.includes('t("（跟随系统）")'), "生效状态要说清是跟着系统走的");
  // 落值口径：auto 吃系统那一读，light/dark 照选，脏值落深色（不闪白）
  const sys = { dark: false };
  globalThis.window = { matchMedia: () => ({ matches: sys.dark, addEventListener: () => {} }) };
  try {
    assert.equal(resolveTheme("light"), "light");
    assert.equal(resolveTheme("dark"), "dark");
    sys.dark = false;
    assert.equal(resolveTheme("auto"), "light", "系统浅色时 auto 落浅色");
    sys.dark = true;
    assert.equal(resolveTheme("auto"), "dark", "系统深色时 auto 落深色");
    assert.equal(systemTheme(), "dark", "systemTheme 吃 prefers-color-scheme 那一读");
    assert.equal(resolveTheme("neon"), "dark", "认不出的一律落深色");
    assert.equal(resolveTheme(undefined), "dark");
  } finally {
    delete globalThis.window;
  }
  // 第一帧不吃浅色闪：index.html 内联脚本先定 data-neo-theme（参考端同口径）
  assert.ok(html.includes("neo_studio_theme") && html.includes("prefers-color-scheme"),
    "index.html 的第一帧脚本没有落点");
  assert.ok(html.includes("data-neo-theme-resolved") || html.includes("neoThemeResolved"),
    "第一帧也要把生效深浅钉上");
  // 系统翻面要跟着翻；深浅要回报桌面壳（标题栏与边框色）
  assert.ok(themeSrc.includes("watchSystemTheme") && /addEventListener\?\.\("change"/.test(themeSrc),
    "系统换深浅时页面要跟上");
  assert.ok(themeSrc.includes('new CustomEvent("neo:theme"'), "深浅要回报给桌面壳（标题栏与边框色跟着换）");
  assert.ok(main.includes("watchSystemTheme()") && main.includes("applyThemeChoice("),
    "main.ts 要把开机那一帧与系统监听接上");
  assert.ok(main.includes("mirrorThemeChoice("), "选择要镜像给浏览器直连的下一发开机");
});

ok("顶栏「队列」不裸奔：状态与类型过中文标签，接口串不当界面文案", () => {
  const q = srcOf("../../src/lib/queue-panel.ts");
  assert.ok(q.includes("jobStatusLabel(") && q.includes("jobKindLabel(") && q.includes("jobFamilyLabel("), "标签没有落点");
  assert.ok(!/text:\s*job\.status\s*,/.test(q), "状态不能直接吃契约串（三元里比较可以，上屏那一句必须过标签）");
  assert.ok(!/text:\s*job\.kind\s*,/.test(q), "类型不能直接吃契约串");
  assert.ok(/text:[\s\S]{0,120}jobStatusLabel\(job\.status\)/.test(q), "状态上屏走中文标签");
  assert.ok(!q.includes('t("GET /engine/jobs'), "接口串不当界面文案（注释里留档不算）");
  assert.ok(q.includes("jobProgress(job)"), "进度只吃 step/steps");
  assert.ok(q.includes("jobElapsedMs(job)"), "耗时走同一份口径");
});

/* ---------------- 编辑页 · 机位（参考端是行块，不是 chip 浮层） ---------------- */

const editSrc = srcOf("../../src/views/edit.ts");

ok("机位是输入卡之上的行块：chip 浮层那一形不许回来（参考端 image-edit-panel.js:679-696）", () => {
  assert.ok(!editSrc.includes("angleChip"), "机位又变回 chip 了");
  assert.ok(!/chipPanel\(\{[^}]*label:\s*t\("机位"\)/.test(editSrc), "机位被塞进浮层面板了");
  assert.ok(editSrc.includes("neo-gallery-edit-angle"), "行块类名没落点（参考端 .neo-gallery-edit-angle，不改名）");
  assert.ok(/const angleBox = el\("div", \{ class: "neo-gallery-edit-angle"[\s\S]{0,160}angle\.el/.test(editSrc),
    "机位球本体要在这块行块里");
  assert.ok(editSrc.includes("insertBefore(angleBox, page.head)"),
    "行块要排在状态行与输入卡之上（参考端 rows → statusBox → composer）");
  assert.ok(editSrc.includes('angleBox.hidden = mode !== "angle"'), "行块要随模式显隐");
  assert.ok(editSrc.includes('promptRow.hidden = mode === "angle"'), "机位档要收起提示词框（参考端 :1037-1040）");
});

ok("CSS：机位行块只定义一次，球不再吃弹窗那副 400px 网格", () => {
  assert.equal(baseRule(".neo-gallery-edit-angle"), 1, `行块基础规则定义了 ${baseRule(".neo-gallery-edit-angle")} 处`);
  assert.equal(baseRule(".neo-angle"), 1, `球的基础规则定义了 ${baseRule(".neo-angle")} 处`);
  assert.ok(css.includes(".neo-gallery-edit-angle[hidden] { display: none; }"), "收起的行块必须真收起来（author 规则压过 UA）");
  assert.ok(css.includes(".neo-gallery-edit-angle .neo-angle-readout { display: none; }"), "行内读数收起（参考端 angle-orb.css:106）");
  assert.ok(css.includes(".ns-gen-input[hidden] { display: none; }"), "机位档收起的提示词行要真收起来");
  assert.ok(!/^\.neo-angle \{[^}]*min-width: 400px/m.test(css), "球那副弹窗尺寸要跟着 chip 一起删掉");
});


/* ---------------- M16：任务中心的持久历史 + 读数条（显存 / 内存） ---------------- */

const histRow = (over) => ({
  job_id: "a1", kind: "image", family: "sd15", status: "succeeded", stage: "done",
  step: 28, steps: 28, label: "一只在雨里的猫", page: "image",
  request: { prompt: "一只在雨里的猫" }, artifacts: ["out_0001.png"], count: 1,
  code: "", error: "", created: 1000, updated: 1060, started: 1010, finished: 1060, ...over,
});

ok("历史行 → 面板行：形状对齐 JobSnapshot，耗时吃 started/finished", () => {
  const job = taskRowToJob(histRow({}));
  assert.equal(job.id, "a1");
  assert.equal(job.status, "succeeded");
  assert.deepEqual(job.artifacts, ["out_0001.png"]);
  assert.deepEqual(job.metrics, {}, "历史不落 metrics，给空对象");
  assert.ok(jobElapsedMs(job) > 0, "历史行带着 started/finished：耗时不能一律 0");
  assert.equal(jobPromptOf(job), "一只在雨里的猫", "行注与搜索都吃整份请求");
  const queued = taskRowToJob(histRow({ status: "queued", started: null, finished: null }));
  assert.equal(jobElapsedMs(queued), 0, "排队中的作业不拿提交时间冒充耗时");
  // stale 行（finished 没落账）：耗时拿 updated（收标时刻）冻结，不随 now 涨
  const stale = taskRowToJob(histRow({ status: "failed", code: "stale_task", finished: null }));
  assert.equal(stale.updated, 1060, "updated 原样带出");
  assert.equal(jobElapsedMs(stale, 99999), 50000);
});

ok("播种：历史先铺、实时覆盖同 id、新的在前", () => {
  const liveJob = {
    id: "live", status: "running", stage: "denoise", step: 5, steps: 28, kind: "image",
    family: "sd15", created: 200, started: 210, finished: null, artifacts: [],
    request: { prompt: "雨里的猫" }, metrics: {}, code: null, error: null,
  };
  const seeded = seedJobs([
    histRow({ job_id: "old", created: 100 }),
    histRow({ job_id: "live", created: 200, status: "succeeded" }),
  ], [liveJob]);
  assert.deepEqual(seeded.map((j) => j.id), ["live", "old"], "新的在前");
  assert.equal(seeded[0].status, "running", "同一条作业实时赢历史，面板不能显示两行");
  assert.equal(seeded[1].status, "succeeded");
});

ok("离线只要还有历史可读，顶栏那颗钮就留着入口", () => {
  assert.equal(queueEntryVisible(true, 0), true);
  assert.equal(queueEntryVisible(false, 0), false, "在线没有、历史也没有 —— 收掉");
  assert.equal(queueEntryVisible(false, 3), true, "引擎停了，历史仍然读得到（参考端 show = on || history）");
});

ok("读数条：已用/总量 + 60% / 85% 两档，清完不降不编数", () => {
  assert.equal(MEM_WARN_RATIO, 0.6);
  assert.equal(MEM_CRIT_RATIO, 0.85);
  assert.equal(fmtMib(512), "512M");
  assert.equal(fmtMib(12 * 1024 + 300), "12.3G");
  assert.equal(memItemText("显存", 12288, 24576), "显存 12.0G / 24.0G");
  assert.equal(vramFreeText(1024), "显存 空闲 1.0G");
  assert.equal(memLevelClass(100, 1000), "");
  assert.equal(memLevelClass(600, 1000), "warn");
  assert.equal(memLevelClass(850, 1000), "crit");
  assert.equal(memLevelClass(500, 0), "", "总量无效不拿 0 除");
  assert.equal(memFreedText(20000, 18000), "释放 2.0G");
  assert.equal(memFreedText(18000, 18000), "", "清完不降就退回「卸载未生效」，不编一个释放量");
});

const m16QueueSrc = srcOf("../../src/lib/queue-panel.ts");

ok("队列面板：历史这条腿接上了，阈值口径不在 DOM 层写第二份", () => {
  assert.ok(m16QueueSrc.includes("studio.tasks("), "没读 /studio/tasks 就是只有实时队列，重启即空");
  assert.ok(m16QueueSrc.includes("seedJobs("), "历史与实时不在一处对齐，同一条作业会显示两行");
  assert.ok(m16QueueSrc.includes("task_history"), "历史这条腿吃能力位，不是硬开");
  assert.ok(m16QueueSrc.includes("queueEntryVisible("), "离线收不收入口由 tasks-view 定");
  assert.ok(m16QueueSrc.includes("memLevelClass("), "读数阈值同上：DOM 层不算第二份占比");
  assert.ok(m16QueueSrc.includes("memFreedText("), "「清理」要报具体的释放量（参考端 setClearResult）");
  assert.ok(!/used \/ total > 0\.\d/.test(m16QueueSrc), "阈值不许在面板里写死");
  assert.ok(m16QueueSrc.includes("pullLive()"), "轮询只跑实时那条：历史每 2s 重读没有意义");
  assert.ok(m16QueueSrc.includes("loadHistoryRows()"), "开机先读一次历史：离线时那颗钮留不留要看它");
});

ok("内核自定义：六行角色下拉不铺成一堵墙 —— VAE 两格并一行、可选扩展默认收起", () => {
  const composer = srcOf("../../src/composer.ts");
  // 分档吃的是家族声明（RoleSpec.required=false = 可选扩展），不在页面里写死角色名单
  assert.ok(/if \(!r\.required\) ext\.push\(r\)/.test(composer), "可选角色没照家族 RoleSpec.required 分档");
  assert.ok(/r\.role\.includes\("vae"\)/.test(composer), "VAE 一族没收进附属那一档");
  assert.ok(/class: "ns-model-pair"/.test(composer), "VAE 两格没并成一行");
  assert.ok(/class: "ns-model-adv", attrs: \{ hidden: "" \}/.test(composer), "扩展区默认没收起来");
  assert.ok(/ns-model-adv-toggle/.test(composer) && /aria-expanded/.test(composer),
    "扩展区没有那一行入口，或没报展开状态");
  // 收起只是不铺这一屏：下拉照旧进 roleSelect，「只发你改过的那几格」的语义不变
  assert.ok(/roleSelect\[r\.role\] = sel/.test(composer), "收起那一档把下拉从状态里摘掉了");
  const plain = css.replace(/\/\*[\s\S]*?\*\//g, "");
  assert.ok(/\.ns-model-pair \{[^}]*grid-template-columns: 1fr 1fr/.test(plain), "VAE 那一行不是两格");
  assert.ok(/\.ns-model-adv\[hidden\] \{[^}]*display: none/.test(plain), "扩展区 hidden 没真收起来");
  // 作者层 display 盖得过 UA 层 [hidden]：预设显隐走的 hidden 属性在这三类上要有显式规则
  assert.ok(/\.ns-model-row\[hidden\][^,{]*,/.test(plain), "角色行 hidden 没真收起来（display 盖过 [hidden]）");
  assert.ok(/\.ns-lora-block\[hidden\]/.test(plain), "LoRA 块 hidden 没真收起来");
  assert.ok(/\.ns-model-adv-toggle\[hidden\]/.test(plain), "扩展入口 hidden 没真收起来");
});

ok("时长档只列秒数：帧数按家族网格算出来，档位就是 5 / 8 / 10 / 12 / 15 秒", () => {
  // 家族声明的口径（minimax_h3：17n+5，min 22 / max 362）—— 网格与秒数档由共用那一层算
  const grid = frameGrid("17n+5", 5, 17, 22, 362);
  assert.equal(grid[0], 22, "网格下限要落 22 帧");
  assert.deepEqual(SECOND_CHOICES, [5, 8, 10, 12, 15], "时长档就是这五个秒数");
  const pick = (sec, fps) => framesForSeconds(sec, fps, grid);
  assert.deepEqual(SECOND_CHOICES.map((s) => pick(s, 24)), [124, 192, 243, 294, 362]);
  assert.ok(SECOND_CHOICES.map((s) => pick(s, 24)).every((f) => grid.includes(f)),
    "秒数档算出的帧数不在家族网格上（引擎要吃 frames_invalid）");
  assert.equal(pick(8, 24), 192, "8 秒 × 24fps 在 17n+5 上正好落 192 帧");
  assert.equal(pick(5, 16), 73, "接近时取小的那一档（80 帧的目标落 73 不落 90）");
  assert.equal(pick(0.1, 24), grid[0], "够不到网格下限也要落回最小合法格");
  // 出厂口径与默认时长（画布出片节点靠这一发落默认，页面不各写一份）
  assert.deepEqual(frameGridOf().values, grid, "manifest 读不到时落的出厂网格不是 17n+5");
  assert.deepEqual(frameGridOf({ frames_rule: "8n+1", frames_base: 9, frames_chunk: 8, frames_min: 9, frames_max: 100 })
    .values.slice(0, 3), [9, 17, 25], "帧网格要照家族声明的 rule 走");
  assert.equal(defaultDurationSec(), 5, "出厂时长档取第一个够得上家族出厂帧数的秒数档");
  assert.equal(secondsOfFrames(124, 24), "5.2", "壳上的秒数由帧数算回来");
  /* 共用件（composer.genParamChips + lib/gen-params）：出片页、出图页与画布出片节点吃同一份档位 */
  const composer = srcOf("../../src/composer.ts");
  const gp = srcOf("../../src/lib/gen-params.ts");
  assert.ok(/SECOND_CHOICES\s*=\s*\[5,\s*8,\s*10,\s*12,\s*15\]/.test(gp), "时长档不是这五个秒数");
  assert.ok(/framesForSeconds\(sec, Number\(fps\.value\), grid\)/.test(composer), "时长档没有按家族网格算帧数");
  assert.ok(composer.includes('label: tf("{0} 秒", sec)'), "时长壳上铺的不是只有秒数");
  assert.ok(!composer.includes('tf("{0} 秒 · {1} 帧"'), "时长壳上还铺着帧数（帧数是算出来的，进悬浮就够）");
  assert.ok(composer.includes('tf("{0} 秒 × {1} fps → 网格取 {2} 帧（{3}s）"'), "帧数没有去处（要写在悬浮里看得见）");
  assert.ok(!composer.includes('paramRow(t("帧数")'), "参数面板还让人填帧数（帧数是算出来的，不给填错的机会）");
  // 尺寸 chip：壳上只铺像素（关键值），比例名进悬浮；档位值出图出片都参照 TT 分辨率选择器
  assert.ok(/value: `\$\{w\},\$\{h\}`, label: `\$\{w\}×\$\{h\}`/.test(composer), "尺寸 chip 壳上没有只铺像素");
  assert.ok(composer.includes('tf("{0} · 比例 {1} · 短边 {2}"'), "出片的比例与短边没有落到悬浮上");
  assert.ok(composer.includes('tf("{0} · 比例 {1} · 长边 {2}"'), "出图的比例与长边没有落到悬浮上");
  assert.ok(!composer.includes("· ${label}"), "尺寸 chip 壳上还铺着比例名");
  // 出片档与出图同源（用户定夺：都参照 TT 分辨率选择器）：单源别名 + 共用件按 kind 取同一份
  assert.ok(/VIDEO_SIZE_CHOICES[^=]*=\s*IMAGE_SIZE_CHOICES/.test(gp),
    "出片尺寸档没有与出图同源（各铺一份表就会显两个数）");
  assert.ok(/isVideo \? VIDEO_SIZE_CHOICES : IMAGE_SIZE_CHOICES/.test(composer),
    "共用件没有按 kind 取尺寸档");
  // 旧 H3 canvas 规则档与 480P 低显存档不许回来：16:9@768 = 1344×768、864×480、1024×768、480×480
  assert.ok(!/\[1344, 768, "16:9"\]/.test(gp) && !/\[864, 480/.test(gp)
    && !/\[1024, 768/.test(gp) && !/\[480, 480/.test(gp),
    "尺寸档还铺着旧 H3 canvas 规则 / 480P 低显存档");
  // 出图档 = ComfyUI「TT 分辨率选择器」（TTResolutionSelector.RESOLUTIONS）的可选分辨率：
  // 只铺引擎跑得动的（两轴 32 对齐 + 落 64~2048 窗口），档位与顺序照源选择器走
  assert.ok(/\[640, 960, "2:3"\]/.test(gp) && /\[832, 1216, "13:19"\]/.test(gp)
    && /\[1344, 768, "7:4"\]/.test(gp) && /\[480, 832, "3:5.2"\]/.test(gp)
    && /\[1024, 1024, "1:1"\]/.test(gp) && /\[896, 512, "7:4"\]/.test(gp),
    "出图尺寸档不是 ComfyUI TT 分辨率选择器的可选分辨率");
  // 越不了界的档不许铺回来：一轴非 32 倍数（引擎 size_not_aligned 必拒）、超 64~2048 窗口、
  // 以及旧参照口径（长边 1024/1280 档推出来的 1280×736 / 1280×544）
  assert.ok(!/\[1280, 720/.test(gp) && !/\[1920, 1080/.test(gp) && !/\[480, 854/.test(gp)
    && !/\[3072, 2048/.test(gp) && !/\[1280, 736/.test(gp) && !/\[1280, 544/.test(gp),
    "出图尺寸档还铺着引擎跑不动（非 32 对齐 / 超窗）或旧参照口径的分辨率");
  // 出片默认 480×832 低显竖档（用户口径 2026-12-20，原 768×768 方档；档表里本就有
  // [480, 832, "3:5.2"]，选中档落在「更多」里会被提出来排常用区头一位）、出图落 1024 方档：
  // 出厂档只有 lib/gen-params 那一份（画布卡面共用同一份）
  assert.ok(/video:\s*\{\s*width:\s*480,\s*height:\s*832/.test(gp),
    "共用件的出厂尺寸没按档分（出片 480×832 低显竖档）");
  assert.ok(composer.includes("GEN_KIND_DEFAULTS") && gp.includes("export const GEN_KIND_DEFAULTS"),
    "出厂档没收成一份 —— 共用件与画布卡面各写一份就会显两个数");
  assert.ok(gp.includes('"17n+5"'), "共用件的帧网格出厂口径丢了（17n+5）");
  // 旧口径不许回来：两个生成页里不再各铺一份档位与控件
  const views = ["image", "video"].map((v) => srcOf(`../../src/views/${v}.ts`)).join("\n");
  assert.ok(!views.includes("SIZE_CHOICES"), "两个生成页还各铺一份尺寸档");
  assert.ok(!views.includes("SECOND_CHOICES"), "出片页还自己铺一份秒数档");
  assert.ok(!views.includes("frameGrid"), "出片页还自己算帧网格");
  assert.ok(!views.includes("promptCustomSize("), "两个生成页还各自开一份自定义尺寸弹窗");
});

ok("chip 行要紧凑且不许裁：壳上限 158px，整行装不下就换行（横向 overflow 会把最后一颗切掉）", () => {
  const plain = css.replace(/\/\*[\s\S]*?\*\//g, "");
  assert.ok(/\.ns-chip,\s*\.ns-chip-btn\s*\{[^}]*max-width:\s*158px/.test(plain),
    "chip 壳没有收到 158px 上限（家族名带副标题，自然宽度顶开整行）");
  assert.ok(/\.ns-gen-chips\s*\{[^}]*flex-wrap:\s*wrap/.test(plain),
    "chip 行没有换行兜底：窄窗口下 overflow-x 把最后一颗裁一半，又没有滚动条可指");
  assert.ok(/\.ns-chip-select\s*\{[^}]*max-width:\s*152px/.test(plain),
    "chip 里的 select 没有宽度上限");
  // 一体胶囊三件：入口 + 两枚图标钮，件上只留左分隔线（顶 / 右 / 下必须清干净）
  assert.ok(/\.ns-chip-part\s*\{[^}]*border:\s*0[^}]*border-left:\s*1px/.test(plain),
    "一体胶囊的件又画起四边（UA 那套外观没关掉）");
  assert.ok(/\.ns-chip-part-label\s*>\s*\.ns-chip-label\s*\{[^}]*max-width:\s*72px/.test(plain),
    "入口那件的宽度上限没收紧（长名字顶开整颗）");
});

ok("参数壳不铺家族默认值：种子 0 不铺、CFG 被家族钉死时也不铺（铺它是白占最贵的一格）", () => {
  // 共用件（composer.genParamChips）：出图页、出片页与画布生成节点的壳值算法只有这一份
  const chipsBody = /export function genParamChips\([\s\S]*\n\}\n/.exec(srcOf("../../src/composer.ts").replace(/\r\n/g, "\n"))?.[0] ?? "";
  const chipText = /const paramChipText\s*=\s*\(\)\s*:\s*string\s*=>\s*\{([\s\S]{0,300}?)\n\s*\};/.exec(chipsBody)?.[1] ?? "";
  const video = chipText;
  const image = chipText;
  assert.ok(chipText.includes("cfgFixed"), "CFG 被家族钉死时参数壳还铺着 CFG");
  assert.ok(chipsBody.includes("applyFamily();\n  paramChip.setValue(paramChipText());"),
    "建完没铺家族出厂档（初始显的是代码里的 25 步，点开面板才见 8 步）");
  assert.ok(video.includes('tf("{0} 步", steps.value)'), "出片页：种子为 0 时参数壳上还铺着「· 种子 0」");
  assert.ok(video.includes("Number(seed.value)"), "出片页：参数壳没有按「种子设没设过」决定铺法");
  assert.ok(video.includes('tf("{0} 步 · 种子 {1}"'), "出片页：设过种子之后壳上看不到种子");
  // 出图页：CFG 被家族钉死（Krea2 Turbo 恒 1.0）时这一格不可调，壳上铺它就是纯噪音
  assert.ok(chipText.includes('tf("{0} 步 · CFG {1}"'), "CFG 可调时壳上看不到 CFG");
  assert.ok(chipText.includes('tf("{0} 步", steps.value)'), "CFG 钉死时的壳值不是光秃秃的步数");
  assert.ok(chipsBody.includes("cfgFixed = cfgMax <= cfgMin"), "没有按 CFG 区间判「钉死」");
  assert.ok(chipsBody.includes("applyFamily(); paramChip.setValue(paramChipText());"),
    "换家族之后参数壳的关键值没有回填（家族默认步数要点开面板才看得见）");
});

ok("手机档：顶栏折两行、页签条独占整幅，点击面抬到手指档", () => {
  // 探针实测（Edge headless，390×844 + pointer:coarse）：
  //   折行前 #nav 只剩 102px（8 枚页签要 419px），看得见两枚还得横滚；
  //   折行后 #nav 拿到 370px，只剩最后一枚露出来一截（那一截就是「还能滚」的提示）。
  //   点击面：结果卡上那排小钮 18px、搜索框 24–29px、设置里的 select 38px —— 隔着玻璃按不准。
  const plain = css.replace(/\/\*[\s\S]*?\*\//g, "");
  assert.ok(/:root\s*\{\s*--ns-topbar-h:\s*44px/.test(plain),
    "顶栏高度没有收成一枚变量：窄屏折两行之后页壳扣的还是那个死数");
  assert.ok(/#topbar\s*\{[^}]*height:\s*var\(--ns-topbar-h\)/.test(plain),
    "顶栏没有吃那一枚变量");
  // 页壳一律按变量扣顶栏：写回死数的页壳在手机上会被顶栏压掉一截
  const shells = [".ns-gen-page", ".ns-g\\.ns-g-page", ".ns-canvas-page"];
  for (const sel of shells) {
    assert.ok(new RegExp(`${sel}\\s*\\{[^}]*height:\\s*calc\\(100d?vh - var\\(--ns-topbar-h\\)\\)`).test(plain),
      `${sel} 的页壳没有按 --ns-topbar-h 扣顶栏`);
  }
  // 窄屏顶栏折两行：页签条独占第二行，顶栏总高跟着抬
  assert.ok(/#topbar\s*\{[^}]*flex-wrap:\s*wrap/.test(plain),
    "窄屏顶栏没有折行：页签条还被品牌与状态挤在一行里");
  assert.ok(/#nav\s*\{[^}]*order:\s*10[^}]*flex:\s*1 1 100%/.test(plain),
    "页签条没有被挪到第二行独占整幅");
  assert.ok(/--ns-topbar-h:\s*88px/.test(plain),
    "窄屏顶栏折成两行之后 --ns-topbar-h 没有跟着抬：页壳会比顶栏矮一截");
  // 手指档点击面：主行动 44px，其余可点的一律 40px 起
  assert.ok(/\.ns-gen-run,\s*\.ns-gen-cancel\s*\{[^}]*min-height:\s*44px/.test(plain),
    "生成 / 取消没有抬到 44px");
  assert.ok(/button,\s*select,\s*textarea,\s*input:not\(\[type="checkbox"\]\)[^}]*\{[^}]*min-height:\s*40px/.test(plain),
    "其余按钮与表单控件没有抬到 40px 起");
  // 复选 / 单选 / 滑杆不吃这一档：壳由外观决定，抬成方块反而失真
  assert.ok(/input:not\(\[type="checkbox"\]\):not\(\[type="radio"\]\):not\(\[type="range"\]/.test(plain),
    "点击面那一档没有把复选 / 单选 / 滑杆排除在外");
});

ok("手机档：输入卡的行动行独占一行（芯片折行之后主行动不钉在芯片堆正中）", () => {
  // align-items:center 的 .ns-gen-bar 在芯片折成两三行时被撑高，「生成视频」于是落在芯片堆正中 ——
  // 拇指够不着也认不出。换行之后芯片一行、行动自己一行靠右。
  // 基线那一条 .ns-gen-bar 不换行，全档只有窄屏那一处换 —— 全局断言即可，不必切块。
  const plain = css.replace(/\/\*[\s\S]*?\*\//g, "");
  assert.ok(/\.ns-gen-bar\s*\{[^}]*flex-wrap:\s*wrap/.test(plain),
    "窄屏输入卡的行动行没有换行：主行动混在一排参数里");
  assert.ok(/\.ns-gen-actions\s*\{[^}]*justify-content:\s*flex-end/.test(plain),
    "行动行换行之后没有靠右");
  assert.ok(/\.ns-gen-gap\s*\{[^}]*display:\s*none/.test(plain),
    "行动行换行之后那一格撑隙没有收掉：留下一条空白把行动顶偏");
});

console.log(`ui: ${n} 条判据全过`);
