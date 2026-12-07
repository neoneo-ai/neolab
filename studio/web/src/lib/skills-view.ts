/**
 * 技能页的纯逻辑（M11）—— 池子筛子、只读闸门、默认参数摘要、正文计数都在这一层。
 *
 * 与后端 `app/neostudio/skills.py` 逐字对齐的四处：
 * 1. 两池：`presets` 预设只读、`custom` 用户可写。界面上不铺那颗只会 403 的钮，
 *    并把「为什么没有」写在卡上（与提示词库同一口径）。
 * 2. 上限：正文 20000 字、标题 60 字、说明 200 字 —— 计数与夹取都在后端，
 *    这一层只负责在写之前把「超了」说出来，省得一发 413。
 * 3. 默认参数白名单：`family / width / height / steps / cfg / count / duration / fps / seed`，
 *    白名单外的键后端整份忽略，界面不铺（铺了就是填了也丢）。
 * 4. 分类表：键名与顺序逐字照源端 `studio/web/skill/skill-core.js: CATEGORY_LABELS`
 *    （后端 `CATEGORIES` 同一张表）。标签在这一层走 i18n —— 源端把中文写在 JS 里，
 *    目标端要过英文字典，字典的 key 就是中文原文。
 */
import { t, tf } from "./i18n";
import type { SkillRow } from "../engine";

export const SKILL_BODY_MAX = 20000;
export const SKILL_TITLE_MAX = 60;
export const SKILL_DESC_MAX = 200;

export type SkillPool = "all" | "custom" | "presets";
export const SKILL_POOLS: SkillPool[] = ["all", "custom", "presets"];

export function skillPoolLabel(pool: SkillPool): string {
  return pool === "all" ? t("全部") : pool === "custom" ? t("自定义") : t("预设");
}

export function skillSourceLabel(source: SkillRow["source"]): string {
  return source === "presets" ? t("预设") : t("自定义");
}

/* ---------------- 分类（键名与顺序逐字照源端 CATEGORY_LABELS / 后端 CATEGORIES） ---------------- */

export type SkillCategory =
  | "image_enhance" | "video_enhance" | "vision" | "image_gen"
  | "custom" | "video_gen" | "task" | "audio_gen";

export interface SkillCategorySpec {
  key: SkillCategory;
  /** 中文标签（i18n 字典的 key 就是这一串）。写成函数是调用时才翻译：
   *  模块级 `t()` 在 import 那一刻就把语言钉死了（`initLang()` 要晚于 import），
   *  英文档下会留下一排中文 —— 语言切换走整页刷新救不了这一位。 */
  label: () => string;
  /** 分组与下拉里的顺序。 */
  order: number;
  /** 不进技能下拉：本引擎零 ComfyUI、没有模板执行层，这三类跑不动，预设池一条都没有。 */
  hidden?: boolean;
}

export const SKILL_CATEGORIES: SkillCategorySpec[] = [
  { key: "image_enhance", label: () => t("图像提示词增强"), order: 0 },
  { key: "video_enhance", label: () => t("视频提示词增强"), order: 1 },
  { key: "vision", label: () => t("图像 / 反推"), order: 2 },
  { key: "image_gen", label: () => t("直接生图或编辑"), order: 3, hidden: true },
  { key: "custom", label: () => t("自定义"), order: 4 },
  { key: "video_gen", label: () => t("生视频 (H3)"), order: 5, hidden: true },
  { key: "task", label: () => t("任务"), order: 6 },
  { key: "audio_gen", label: () => t("语音生成"), order: 7, hidden: true },
];

/** 源端把 task 藏起来藏的是 ComfyUI 内部任务；目标端随包带的就是增强与翻译类，task 要露。 */
export const SKILL_GEN_CATEGORIES: SkillCategory[] = ["image_gen", "video_gen", "audio_gen"];
/** 分类认不出时的落点（源端下拉同一口径：认不出的档当 image_enhance，不给一条消失的技能）。 */
export const SKILL_CATEGORY_FALLBACK: SkillCategory = "image_enhance";
export const SKILL_CATEGORY_ALL = "all";

export type SkillCategoryFilter = "all" | SkillCategory;

/** 键名表（判据用）：与后端 CATEGORIES 逐字对齐，改了那边这一发就红。 */
export function skillCategoryKeys(): string[] {
  return SKILL_CATEGORIES.map((spec) => spec.key);
}

export function skillCategoryLabel(category: string): string {
  const spec = SKILL_CATEGORIES.find((item) => item.key === category);
  return spec ? spec.label() : t("未分类");
}

/** 一条技能落哪一档：认不出的键名落 fallback，不让一条技能在分组里消失。 */
export function skillCategoryOf(row: SkillRow): SkillCategory {
  const declared = String(row.category || "").trim().toLowerCase();
  return SKILL_CATEGORIES.some((spec) => spec.key === declared)
    ? declared as SkillCategory
    : SKILL_CATEGORY_FALLBACK;
}

/** 编辑面板与筛子给的分类档：隐藏的档只在「这条技能本来就在那一档」时补进来，
 *  补进来是为了编辑一条预设技能时下拉里看得见它现在的档，不让人挑出自造的值。 */
export function skillCategoryOptions(current = ""): { value: string; label: string }[] {
  const out = SKILL_CATEGORIES
    .filter((spec) => !spec.hidden)
    .map((spec) => ({ value: spec.key, label: spec.label() }));
  const currentSpec = SKILL_CATEGORIES.find((spec) => spec.key === current && spec.hidden);
  if (currentSpec) out.push({ value: currentSpec.key, label: currentSpec.label() });
  return out;
}

/** 分组：按表里的顺序铺，空档不出标题（一屏「什么都没有」的分组没有意义）。 */
export function groupSkillRows(rows: SkillRow[]): { key: SkillCategory; label: string; rows: SkillRow[] }[] {
  const buckets = new Map<SkillCategory, SkillRow[]>();
  for (const row of rows) {
    const key = skillCategoryOf(row);
    const list = buckets.get(key);
    if (list) list.push(row);
    else buckets.set(key, [row]);
  }
  const groups: { key: SkillCategory; label: string; rows: SkillRow[] }[] = [];
  for (const spec of SKILL_CATEGORIES) {
    const list = buckets.get(spec.key);
    if (list && list.length) groups.push({ key: spec.key, label: spec.label(), rows: list });
  }
  return groups;
}

/** 筛子上的分类档：只铺当前筛得出来的那些（顺序照表），一条都不藏。 */
export function skillCategoryChips(rows: SkillRow[]): SkillCategoryFilter[] {
  const present = new Set<SkillCategory>(rows.map((row) => skillCategoryOf(row)));
  const out: SkillCategoryFilter[] = [SKILL_CATEGORY_ALL];
  for (const spec of SKILL_CATEGORIES) {
    if (present.has(spec.key)) out.push(spec.key);
  }
  return out;
}

/** 这条能不能写：后端认的是池子（`read_only`），界面照抄这一位，不自己判池名。 */
export function skillWritable(row: SkillRow): boolean {
  return row.read_only !== true && row.source !== "presets";
}

/** 池子 + 分类 + 搜索词的筛子：id、标题、说明都进搜索（列表不带正文本体，正文要 load 那一发才有）。 */
export function filterSkillRows(
  rows: SkillRow[],
  opts: { query: string; pool: SkillPool; category?: SkillCategoryFilter },
): SkillRow[] {
  const query = String(opts.query || "").trim().toLowerCase();
  const category = opts.category || SKILL_CATEGORY_ALL;
  return rows.filter((row) => {
    if (opts.pool !== "all" && row.source !== opts.pool) return false;
    if (category !== SKILL_CATEGORY_ALL && skillCategoryOf(row) !== category) return false;
    if (!query) return true;
    return [row.id, row.title, row.desc].join("\n").toLowerCase().includes(query);
  });
}

/** 卡面标题：标题与 id 同名时只写一次，不铺「skill-x（skill-x）」那种重复。 */
export function skillTitle(row: SkillRow): string {
  const title = String(row.title || row.id);
  return title === row.id ? row.id : `${title}`;
}

export function skillCountText(rows: SkillRow[]): string {
  const custom = rows.filter((row) => row.source === "custom").length;
  const presets = rows.length - custom;
  return tf("{0} 条 · 自定义 {1} · 预设 {2}", rows.length, custom, presets);
}

/** 正文计数：上限之内报「n / 20000 字」，超了把这一位标出来（后端会给 413，界面先说）。 */
export function skillCharsText(chars: number): string {
  return chars > SKILL_BODY_MAX
    ? tf("{0} 字 · 超上限 {1} 字", chars, SKILL_BODY_MAX)
    : tf("{0} / {1} 字", chars, SKILL_BODY_MAX);
}

export function skillCharsOver(chars: number): boolean {
  return chars > SKILL_BODY_MAX;
}

/** 卡面第二行：frontmatter 里真写了的那几项（tags / 输入契约 / 声明的 max_tokens）。
 *  自定义池通常全空 —— 空串就是不占行。 */
export function skillMetaText(row: SkillRow): string {
  const parts: string[] = [];
  const tags = Array.isArray(row.tags) ? row.tags.filter(Boolean) : [];
  if (tags.length) parts.push(tags.slice(0, 4).join(" / "));
  const inputs = Array.isArray(row.inputs) ? row.inputs.filter(Boolean) : [];
  if (inputs.length) parts.push(tf("输入 {0}", inputs.join(" + ")));
  if (Number(row.max_tokens) > 0) parts.push(tf("声明 {0} tokens", Number(row.max_tokens)));
  return parts.join(" · ");
}

/** 默认参数摘要（卡上一行）：只报写了的那几项，一项没写就是「不带默认参数」。 */
export function skillDefaultsSummary(defaults: Record<string, unknown>): string {
  const d = defaults || {};
  const parts: string[] = [];
  if (d.family) parts.push(String(d.family));
  if (d.width && d.height) parts.push(tf("{0}×{1}", Number(d.width), Number(d.height)));
  if (d.steps) parts.push(tf("{0} 步", Number(d.steps)));
  if (d.cfg !== undefined && d.cfg !== null) parts.push(`CFG ${String(d.cfg)}`);
  if (d.count) parts.push(tf("{0} 张", Number(d.count)));
  if (d.duration) parts.push(tf("{0} 秒", Number(d.duration)));
  if (d.fps) parts.push(tf("{0} fps", Number(d.fps)));
  if (d.seed !== undefined && d.seed !== null && Number(d.seed) >= 0) {
    parts.push(tf("种子 {0}", Number(d.seed)));
  }
  return parts.length ? parts.join(" · ") : t("不带默认参数");
}

/** 编辑面板里的默认参数行：白名单外的键不铺（后端整份忽略，铺了就是填了也丢）。 */
export const SKILL_DEFAULT_FIELDS: {
  key: string; label: string; min?: number; max?: number; step?: number; hint: string;
}[] = [
  { key: "family", label: t("家族"), hint: t("留空 = 用生成页当前选的家族") },
  { key: "width", label: t("宽"), min: 64, max: 4096, step: 8, hint: "px" },
  { key: "height", label: t("高"), min: 64, max: 4096, step: 8, hint: "px" },
  { key: "steps", label: t("步数"), min: 1, max: 100, step: 1, hint: "" },
  { key: "cfg", label: "CFG", min: 0, max: 20, step: 0.1, hint: "" },
  { key: "count", label: t("张数"), min: 1, max: 12, step: 1, hint: "" },
  { key: "duration", label: t("时长"), min: 1, max: 60, step: 1, hint: t("秒（视频）") },
  { key: "fps", label: "FPS", min: 1, max: 60, step: 1, hint: t("视频") },
  { key: "seed", label: t("种子"), min: -1, max: 2147483647, step: 1, hint: t("-1 = 随机") },
];

/** 白名单键的名单（判据用）：与后端 DEFAULT_KEYS 逐字对齐，改了那边这一发就红。 */
export function skillDefaultKeys(): string[] {
  return SKILL_DEFAULT_FIELDS.map((field) => field.key);
}

/** 表单 → 请求体的默认参数：空串不发（后端认「写了才存」）。 */
export function skillDefaultsPatch(form: Record<string, string>): Record<string, unknown> {
  const out: Record<string, unknown> = {};
  for (const field of SKILL_DEFAULT_FIELDS) {
    const raw = String(form[field.key] ?? "").trim();
    if (!raw) continue;
    if (field.key === "family") { out.family = raw; continue; }
    const number = Number(raw);
    if (!Number.isFinite(number)) continue;
    out[field.key] = number;
  }
  return out;
}

/** 默认参数 → 编辑面板的初值：没写的格留空，不铺 0（0 会被读成「用户写了 0」）。 */
export function skillDefaultsForm(defaults: Record<string, unknown>): Record<string, string> {
  const out: Record<string, string> = {};
  for (const field of SKILL_DEFAULT_FIELDS) {
    const value = (defaults || {})[field.key];
    out[field.key] = value === undefined || value === null ? "" : String(value);
  }
  return out;
}

/** 空池 / 筛子筛空了那两句：与提示词库同一口径，「没有」与「筛没了」是两件事。 */
export function skillEmptyText(opts: { total: number; query: string }): string {
  if (opts.total === 0) return t("还没有技能：技能是一段系统提示词 + 一套默认生成参数");
  return t("筛子筛不出技能：换个词或切到「全部」");
}

/** 删除要按两次：第一发把钮上的字换成「确认删除」，第二发才落 delete。 */
export function skillDeleteFirstLabel(): string {
  return t("确认删除");
}

export function skillDeleteFirstTitle(): string {
  return t("再按一次删除这条技能与它的目录");
}
