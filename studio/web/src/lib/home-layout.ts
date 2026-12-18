/**
 * home-layout.ts — 首页版式：卡表派生、形状门、读写与落位算法（纯逻辑，不碰 DOM）。
 *
 * 版式落在后端（app/neostudio/home_layout.py 写 data/configs/home_layout.json），不落
 * localStorage：桌面窗口、手机页与浏览器是三份互看不见的本机存储，偏好存本机等于每台各排一套首页。
 *
 * 卡表只有两份：注册表派生的那一叠（直连本页的卡 + 编辑板块的模式卡）与版式里的自建卡。
 * 「跳到哪一屏」是数据（target + value）；自建卡可以**自带一枚参数预设**（preset 那一份），
 * 点开就是 `#/<页>?preset=<卡 id>` —— 配置就是配置，不是一枚应用：没有第二处真值、不占页签与路由。
 * 后端只存 id 与形状，认不出一张已删的卡 —— 前端认不出来就落回首页。
 *
 * 源端 studio/home-layout.js 移植，四处改动：
 *   1) 特效卡出局（落点 skill 要等技能页的选中链，M12）；七发编辑模式卡 M18 回归：编辑页（M9a/M14）
 *      落地了九发模式，落点 edit 就是真的了 —— 卡片由 lib/edit-modes.ts 那张表派生，不两处点名；
 *   2) 「添加卡片」能配的跳转：M8 那一期只给外部链接一种，这一期给三种：外部链接 / 参数预设 / 编辑模式。
 *      **源端的「导演配方」这一发不出**：目标端没有导演页（registry 里 director.ready=false），
 *      配方卡点下去只会落回首页 = 一张必然失败的入口卡；技能卡同一发（技能页没有选中链）。
 *      读门（HOME_TARGETS）照旧全收：旧版式里存的配方卡、技能卡与 M18 旧版的应用卡照读照存，一条不丢；
 *   3) 落位手势不引 vendored Sortable，换 lib/drag-reorder.ts；
 *   4) 拆成「纯逻辑（这里）+ DOM 控件（lib/home-editor.ts）」两份：形状门与落位算法要能在 Node 里
 *      跑判据，不引 jsdom。
 */
import { SECTIONS, appById, homeCards, isExtPage, pageId } from "./registry";
import type { PageSection, StudioCard } from "./registry";
import { EDIT_MODES } from "./edit-modes";
import type { HomeHero, HomeLayout } from "../engine";
import { isEmptySeed } from "./gen-params";
import type { GenParamSeed, GenPreset } from "./gen-params";
import { t, tf } from "./i18n";

/** 一张首页卡：内置卡来自注册表，自建卡来自版式文件，同一种形状。 */
export type HomeCard = StudioCard;

/** 标题区那一块：五行文案 + 两个开关（后端 _hero 同字段）。 */
export type HeroState = HomeHero;

/** 首页按这一份画：编辑期间是草稿，平时是已落盘的版式（后端 normalize_layout 同形状）。 */
export interface LayoutState {
  sections: string[];
  hidden_sections: string[];
  order: Record<string, string[]>;
  hidden: string[];
  custom: HomeCard[];
  cols: number;
  hero: HeroState;
}

/** 板块表就是注册表那一份：加一页只在注册表点一次名。 */
export const HOME_SECTIONS = SECTIONS;
/** 一个首页板块（注册表 SECTIONS 的一项）：版式里存的是 id，显示名跟着注册表走。 */
export type HomeSection = { id: PageSection; label: string };

/** 编辑模式卡（注册表派生，见 lib/registry.ts 的 EDIT_MODE_CARDS）与默认不上首页的那几发：
 *  这一层只转发 —— 卡表在注册表里派生一次，版式与判据都读同一份。 */
export { EDIT_MODE_CARDS, EDIT_MODE_HIDDEN } from "./registry";

/** 内置卡表（静态快照，判据逐字比对用）：直连本页的卡与编辑板块那一叠模式卡都由注册表派生
 *  （板块、图标、两行字与 defaultHidden 都跟着描述符走）。自建卡不在这一份里——它是版式里
 *  的那一份（layout.custom）。扩展页的卡也**不进这份快照**：渲染时由 builtinCards() 合成
 *  「静态 + 覆盖层」（lib/registry.ts 的 EXT_CARDS），快照只认静态那一份。 */
export const HOME_CARDS: HomeCard[] = Object.values(homeCards());

/** 活卡表：静态派生 + 扩展覆盖层的合成结果，渲染路径每次调用现读（扩展登记晚于模块求值）。 */
function builtinCards(): HomeCard[] {
  return Object.values(homeCards());
}

/** 标题区默认文案：版式没给的行落这里，坏文件也一样（首页不空屏）。 */
export const HERO_DEFAULT = {
  title: t("今天想"),
  accent: t("创作"),
  suffix: t("什么？"),
  sub: t("一句话到一段成片，全部在你自己的电脑上完成"),
  cta: t("一句话出图"),
};

/** 读门：旧版式里的卡照读照存，一条都不丢（page = 内置卡与旧直连卡；preset = 自带参数预设的自建卡；
 *  edit = 编辑模式卡；app = M18 旧版的应用卡，界面不再产出，读回来照存，点开落回首页并说一句；
 *  recipe / skill 是源端那两类落点 —— 弹窗不再产出，读回来不能丢）。 */
export const HOME_TARGETS: HomeCard["target"][] = ["page", "url", "recipe", "skill", "app", "preset", "edit"];
/** 添加卡片弹窗能配的跳转：外部链接、参数预设（钉进生成页参数面板的那一发）、编辑模式（九发那一表）。
 *  源端的「导演配方」不在这一张表里：目标端没有导演页，技能页没有选中链 —— 配得出、点了落回首页的
 *  卡不出（源端 FORM_TARGETS 是 ["skill","recipe","url"]，那两发在它那边有落点，在这边没有）。
 *  开局落在第一颗。 */
export const FORM_TARGETS: HomeCard["target"][] = ["url", "preset", "edit"];
export const LEGACY_TARGET = "page";

/** 网格列数档位：0 = 跟随窗口档位；窄档与手机自己收到 2 / 1 列。 */
export const HOME_COLS = [0, 2, 3, 4, 5];

/** 自建卡挑图标的候选：全部取自 lib/icons.ts 那张表，弹窗里铺的是图标本身，图标名只当标识。
 *  编辑模式卡（注册表派生）的图标也在这一份里：形状门、图标字形与「添加卡片」的图标格读同一张表，
 *  少一枚就是编辑卡的图标位在界面上是空的（`circle-x` = 删除那一发）。 */
export const CARD_ICONS = [
  "sparkles", "wand", "image", "pencil", "film", "play", "camera", "pose",
  "target", "copy", "user", "folder", "gear", "plug", "maximize", "cross",
  "list", "clock", "send", "history", "eye", "volume", "plus", "ratio", "trash",
  "circle-x",
  // cube = 注册表里「模型库」那张直连卡的图标（自建卡要挑同一枚立方也从这里点得出）
  "cube",
];

/** 规模上限与后端 home_layout.py 同值：界面上先把到顶的门槛说清楚，不让人存一张被丢掉的卡。 */
export const MAX_CUSTOM = 20;
export const MAX_CARDS = 60;
export const MAX_SECTIONS = 20;

export const TARGET_LABELS: Record<string, string> = {
  edit: t("编辑模式"),
  preset: t("参数预设"),
  recipe: t("导演配方"),   // 读门里的旧落点：弹窗不产出，旧版式那张卡的提示语要认
  skill: t("技能"),
  app: t("旧版应用卡"),     // 读门里的旧落点：界面不产出，旧版式那张卡的提示语要认
  url: t("外部链接"),
};

/** 参数预设的形状门常量（与后端 home_layout.py 的 GEN_PAGES / GEN_PROMPT_MAX / GEN_LORA_MAX 同值；
 *  m8-home 判据逐字比对后端常量表）。数值的范围门在**后端**那道（_preset() 逐键夹范围、超界显式报错），
 *  这一层只管「读回来不崩、写出去不畸」：界面挑参数铺的是参数面板自己的档位，产不出超界的数。 */
export const PRESET_PAGES = ["image", "video"];
export const PRESET_PROMPT_MAX = 2000;
export const PRESET_LORA_MAX = 8;
export const PRESET_LORA_STRENGTH: [number, number] = [0, 2];

const HERO_KEYS = ["title", "accent", "suffix", "sub", "cta"] as const;
const ID_OK = /^[A-Za-z0-9_][A-Za-z0-9_-]{0,39}$/;

/** 一行字：折行压成空格、钳进长度。落进版式的永远是清洗后的那一行——不让人打完 60 字才发现只留 40 个。 */
export function oneLine(value: unknown, limit: number): string {
  return String(value == null ? "" : value).replace(/\s+/g, " ").trim().slice(0, limit);
}

/** 外链只认 http / https：js: 与 data: 这类 scheme 不落进文件（后端 _url 与桌面壳 open_url 同一条门）。 */
export function safeUrl(value: unknown): string {
  const text = String(value == null ? "" : value).trim().slice(0, 500);
  return /^https?:\/\//i.test(text) ? text : "";
}

/** 链接的主机名：自动填标题时给这一发外部链接起的名，认不出的地址留空让保存门去说。 */
export function urlHost(value: unknown): string {
  const hit = /^https?:\/\/([^/]+)/i.exec(String(value == null ? "" : value).trim());
  return hit ? hit[1].replace(/^www\./i, "") : "";
}

/** 卡 id 去重：认不出形态的 id 直接丢——order/hidden 里存着的是用户版式，形态歪了就是后续所有查表的坑。
 *  与后端 fsutil.ids 同一条门：那边是 `str(raw or "").strip()`，空值与空白过不了形态门；
 *  这里 `value ? String(value).trim() : ""` 是同一发语义——不能让 null 变成一个看着合法的 id。 */
export function uniq(list: unknown): string[] {
  const out: string[] = [];
  for (const value of (Array.isArray(list) ? list : [])) {
    const item = value ? String(value).trim() : "";
    if (ID_OK.test(item) && !out.includes(item)) out.push(item);
  }
  return out;
}

/* ---------- 参数预设卡的卡面文字（主标题 / 副标题 / 悬浮那一句共用这一份） ----------
 *  预设卡配得多就是一模一样的那几张：图标同一枚、落点页同一页。卡面要说清「点开钉的是哪一套」——
 *  主标题用起来（钉的哪一家就写哪一家，Flux2 32B Krea），副标题就是钉的那一发参数（家族 / DiT 档 /
 *  步数 / 时长 / 尺寸 / LoRA 颗数），全是 seed 里真存着的键，没存的就不说
 *  （出厂档不编数：seed 里没时长就不许冒出一句「5 秒」）。
 *  家族名片由调用方给（manifest 的 display）：家族 id 是内核签名（flux2-32b-krea-k2），
 *  人在卡面上读不动。 */
export const PRESET_TITLE_MAX = 40;   // 与后端 _MAX_TITLE / 前端 oneLine(title, 40) 同值
// 副标题要装得下一枚模型名（`RedCraft2-Krea2RedMix2.1-Int8-Convrot · int8 · 8 步 · 1024×1024` 就 62 字）：
// 60 字收不下模型名，钉住的东西就写不上卡面。与后端 _MAX_SUB 同值（卡面两行显示，收不下的那截在悬浮那一句里）
export const PRESET_SUB_MAX = 80;

const SUB_SEP = " · ";

/** LoRA 的文件名（详情那一句里要点名）：路径带目录，卡面只认最后一发。 */
function loraNames(seed: GenParamSeed | null | undefined): string[] {
  const s = (seed || {}) as GenParamSeed;
  return (Array.isArray(s.loras) ? s.loras : [])
    .map((l) => String(l && l.path || "").trim().split(/[\\/]/).pop() || "")
    .filter(Boolean);
}

/** 参数标签的本体：只铺 seed 里真存着的键，一颗一格，收与不收都按 kind 认。
 *  卡面读的顺序 = 这一份的顺序：家族 → 钉住的 DiT 模型 → DiT 档 → 步数 → 时长 → 尺寸 → LoRA 颗数。
 *  口径是「钉住了什么就说什么」：钉了一枚 LoRA、钉了一颗 DiT 模型，卡面就要认得出来——
 *  不写进卡面的修改等于没显示出来，用户在首页上认不出自己钉的是哪一张。
 *  `full` 给悬浮那一句：模型名带扩展名、其余钉住的角色权重一起点名（卡面那一格放不下）。 */
type TagKind = "family" | "model" | "quant" | "steps" | "duration" | "size" | "lora";

const MODEL_EXT = /\.(safetensors|sft\.pth|pt|pth|ckpt|bin|gguf|onnx)$/i;

/** 模型库给的是相对路径（`RedCraft2-...-Int8-Convrot.safetensors` 或带目录）：界面只认最后一发文件名。
 *  `full = false` 去掉扩展名——卡面那一格宽 220px，后缀是纯噪音。 */
export function modelBaseName(raw: unknown, full = false): string {
  const name = String(raw == null ? "" : raw).trim().split(/[\\/]/).pop() || "";
  return full ? name : name.replace(MODEL_EXT, "");
}

/** 钉住的角色权重（DiT 之外的那些）：悬浮那一句点名用，卡面只说 DiT。 */
function otherModels(seed: GenParamSeed | null | undefined): string[] {
  const s = (seed || {}) as GenParamSeed;
  const models = s.models || {};
  return Object.entries(models)
    // 主模型角色两个名字都排除：dit 是现行，denoiser 是改名前的旧预设
    .filter(([role, raw]) => role !== "dit" && role !== "denoiser" && String(raw || "").trim())
    .map(([role, raw]) => `${role} ${modelBaseName(raw, true)}`);
}

function tagEntries(seed: GenParamSeed | null | undefined, displayOf?: (fam: string) => string, full = false) {
  const s = (seed || {}) as GenParamSeed;
  const fam = String(s.family || "");
  const out: { kind: TagKind; text: string }[] = [];
  if (fam) out.push({ kind: "family", text: displayOf ? displayOf(fam) : fam });
  // 旧预设钉的还是 denoiser：新名优先、旧名兜底
  const ditModel = String((s.models || {}).dit || (s.models || {}).denoiser || "").trim();
  if (ditModel) out.push({ kind: "model", text: modelBaseName(ditModel, full) });
  if (s.quant) out.push({ kind: "quant", text: String(s.quant) });
  if (Number(s.steps) > 0) out.push({ kind: "steps", text: tf("{0} 步", Number(s.steps)) });
  if (Number(s.duration) > 0) out.push({ kind: "duration", text: tf("{0} 秒", Number(s.duration)) });
  if (Number(s.width) > 0 && Number(s.height) > 0) out.push({ kind: "size", text: `${Number(s.width)}×${Number(s.height)}` });
  const loraN = loraNames(seed).length;
  if (loraN) out.push({ kind: "lora", text: tf("{0} 颗 LoRA", loraN) });
  return out;
}

/** 钉的那一家的名片（主标题用它）：没有家族交空串，调用方落「出图预设 / 出片预设」。 */
export function presetFamilyName(seed: GenParamSeed | null | undefined, displayOf?: (fam: string) => string): string {
  const fam = String(((seed || {}) as GenParamSeed).family || "");
  if (!fam) return "";
  return oneLine(displayOf ? displayOf(fam) : fam, PRESET_TITLE_MAX);
}

/** 副标题一行装不下时先收谁：名字最长的先去（DiT 模型 → 尺寸 → 时长 → DiT 档 → 步数），
 *  LoRA 颗数与家族收最后——这一发与 LoRA 才是分得开两张预设卡的这两发。
 *  （副标题超过 PRESET_SUB_MAX 后端会剪尾，宁少一格不被剪；收了的那几格在悬浮那一句都看得见。） */
const TAG_DROP_ORDER: TagKind[] = ["model", "size", "duration", "quant", "steps", "lora", "family"];

/** 卡面副标题那一行参数：`withFamily = false` 就不铺家族 —— 它已经在主标题上说了。 */
export function presetCardTags(seed: GenParamSeed | null | undefined, displayOf?: (fam: string) => string, withFamily = true): string[] {
  let items = tagEntries(seed, displayOf).filter((item) => item.kind !== "family" || withFamily);
  const tags = () => items.map((item) => item.text);
  for (const kind of TAG_DROP_ORDER) {
    if (tags().join(SUB_SEP).length <= PRESET_SUB_MAX) break;
    items = items.filter((item) => item.kind !== kind);
  }
  return tags();
}

/** 卡面副标题那一行字。 */
export function presetCardSub(seed: GenParamSeed | null | undefined, displayOf?: (fam: string) => string, withFamily = true): string {
  return presetCardTags(seed, displayOf, withFamily).join(SUB_SEP);
}

/** 那一行参数的完整版（浮在卡上那一句 tooltip）：不收字数、家族照说、模型与 LoRA 点名到文件 ——
 *  副标题为了一行收掉的（DiT 模型 / 尺寸 / 时长 / DiT 档）在这里都看得见。 */
export function presetCardDetail(seed: GenParamSeed | null | undefined, displayOf?: (fam: string) => string): string {
  const s = (seed || {}) as GenParamSeed;
  const out = tagEntries(seed, displayOf, true).filter((item) => item.kind !== "lora").map((item) => item.text);
  const roles = otherModels(s);
  if (roles.length) out.push(roles.join(", "));
  const names = loraNames(s);
  if (names.length) out.push(tf("LoRA：{0}", names.join(" + ")));
  return out.join(SUB_SEP);
}

/** 形状门自己写出去的这几句（不是人写的字）：卡面口径换版时用它认「这一行是机器写的」——
 *  机器写的就换成现行的说法，人点字写过的标题与副标题一个字都不动。
 *  中文界面里 t() 落回原字（英文界面里旧版式那几句照旧显示，不硬翻人写的字）。 */
export function isAutoCardLabel(text: string): boolean {
  return [t("出图预设"), t("出片预设"), t("点开钉这套参数"), t("还没挑参数")].includes(text)
    // 编辑模式卡那一句是模式表自带的说明（形状门写出去的），钉上 DiT 后要在界面上换成那一发
    || EDIT_MODES.some((m) => m.sub === text);
}

/** 机器写出去的副标题 = 参数标签那一行（每一格都认得是标签：DiT 档 / 步数 / 时长 / 尺寸 / LoRA 颗数，
 *  中英两版写法都收）。口径换版前旧版式里存的就是这一行——认得它是机器写的，界面上才敢按现口径重铺
 *  （把钉住的 DiT 模型名写上去）；至少两格，人自己写的一句话不在这张表里，一个字都不动。 */
const TAG_TEXT_OK = [
  /^[A-Za-z][A-Za-z0-9._+-]*$/,     // DiT 档：int8 / fp8 / fp8_scaled / nf4
  /^\d+ (步|steps)$/,
  /^\d+ (秒|s)$/,
  /^\d+×\d+$/,
  /^\d+ (颗 LoRA|LoRA)$/,
];

export function isAutoCardSub(text: unknown): boolean {
  const tokens = String(text || "").split(SUB_SEP).map((line) => line.trim()).filter(Boolean);
  return tokens.length >= 2 && tokens.every((token) => TAG_TEXT_OK.some((re) => re.test(token)));
}

/** 旧版式（参考端那一份）里的「剪辑台」这一发 = 编辑页默认那一发（多图编辑）：这一发在这台的
 *  模式表里没有名字，落点与卡面都按这一条认——不能让一张排好的旧卡永远指着不存在的模式。
 *  只认这一发有据可查的改名，别的旧值照落「认不出」那一句（不猜）。 */
const LEGACY_EDIT_MODES: Record<string, string> = { clip: "normal" };

export function editModeId(value: unknown): string {
  const raw = String(value || "");
  return LEGACY_EDIT_MODES[raw] || raw;
}

/** 跳转类型 + 跳转目标定了这张卡要去哪，形状就按那一发填。板块不在这一份里——卡落在点开的那张占位卡的板块。
 *  副标题按落点生成：编辑模式吃 lib/edit-modes.ts 那一发的说法，参数预设就是钉的那一发参数
 *  （presetCardSub，家族上了主标题就不在副标题里重复一遍）。
 *  `preset` 是表单里当前挑的那一发（没挑就给 null，副标题就说「还没挑参数」）；`displayOf` 是家族名片表。 */
export function cardShapeForTarget(target: string, value: string, label = "", preset: GenPreset | null = null, displayOf?: (fam: string) => string): {
  title: string; sub: string; icon: string;
} {
  if (target === "edit") {
    const spec = EDIT_MODES.find((m) => m.id === editModeId(value));
    if (!spec) {
      // 模式表里没有的这一发就说「落点认不出」——副标题不许装成一句正常的说法，保存门紧接着就要说这句
      return { title: label || TARGET_LABELS.edit, sub: t("编辑模式表里没有这一发"), icon: "pencil" };
    }
    // 卡上钉了 DiT（编辑卡的 preset 只吃家族那一格）：副标题就说钉的那一发，
    // 不写模式自带的说明——人要在首页上认出「这一张台是用哪一家开的」
    const seed = preset?.seed;
    return {
      title: label || spec.label,
      sub: seed && Object.keys(seed).length ? presetCardSub(seed, displayOf, true) : spec.sub,
      icon: spec.icon,
    };
  }
  if (target === "preset") {
    const page = PRESET_PAGES.includes(String(value || "")) ? String(value) : "image";
    // 主标题用起来：钉的哪一家就写哪一家——同一页配几张预设卡，卡面全靠这一格分脸；
    // 没有家族才落「出图预设 / 出片预设」，人点字写过的标题永远在最前
    const famName = presetFamilyName(preset?.seed, displayOf);
    return {
      title: label || famName || (page === "video" ? t("出片预设") : t("出图预设")),
      // 副标题就是钉的那一发参数；没挑参数就说「还没挑参数」：保存门紧接着就要说这一发钉不出任何参数
      sub: isEmptySeed(preset?.seed) ? t("还没挑参数")
        : presetCardSub(preset?.seed, displayOf, Boolean(label) || !famName),
      icon: page === "video" ? "film" : "image",
    };
  }
  return { title: urlHost(value) || TARGET_LABELS.url, sub: t("打开外部链接"), icon: "plug" };
}

/** 首页卡点下去的那一发（纯逻辑：判据跑这一发，toast 与切页由宿主 views/home.ts 落地）。
 *  `url` = 开外部链接；`page` = 切到那一屏（hash 带着深链）；`missing` = 落点没了/没落地，
 *  宿主落回首页并把这一发说出来——静默落回首页是「点了没反应」那一类最难查的 bug。
 *
 *  参数预设卡（`target: "preset"`）落的是卡里声明的那一生成页 + `?preset=<卡 id>`：预设吃的是那副
 *  生成参数面板（composer.genParamChips），出图页与出片页同一件；参数本体在版式里，页上现读
 *  （lib/home-preset.ts）——深链只带 id，不把一发参数抄进地址栏。
 *  旧版式里的 recipe / skill / app 卡认不出落点，一并落回首页并说明。 */
export type CardLanding =
  | { kind: "url"; url: string }
  | { kind: "page"; hash: string }
  | { kind: "missing"; reason: "gone" | "unready" };

export function cardLanding(card: HomeCard): CardLanding {
  if (card.target === "url") {
    const url = safeUrl(card.url);
    return url ? { kind: "url", url } : { kind: "missing", reason: "gone" };
  }
  if (card.target === "edit") {
    // 编辑模式卡：编辑页自己认这一发（认不出就落默认档并说一句），路由只负责把 mode 带下去。
    // 卡上钉了 DiT（preset）就把卡 id 一起带下去——编辑页现读版式里那一份（同预设卡那条路），
    // 不把这发参数抄进地址栏
    const mode = editModeId(card.value);
    const link = mode ? `/edit?mode=${encodeURIComponent(mode)}` : "/edit";
    return {
      kind: "page",
      hash: card.preset?.seed ? `${link}&preset=${encodeURIComponent(card.id)}` : link,
    };
  }
  if (card.target === "preset") {
    const page = PRESET_PAGES.includes(String(card.value || "")) ? String(card.value) : "";
    // 落点页认不出（手改过的版式）就说没有落点：预设只吃得下那两副参数面板
    if (!page) return { kind: "missing", reason: "gone" };
    return { kind: "page", hash: `/${page}?preset=${encodeURIComponent(card.id)}` };
  }
  const value = String(card.value || "");
  const app = appById(value);
  if (app) {
    if (!app.ready) return { kind: "missing", reason: "unready" };
    return { kind: "page", hash: `/${pageId(app.id)}` };
  }
  // 扩展页：覆盖层认的那一份（registerExtPage 登记过 = 宿主账上挂着，ready 天然成立）
  if (isExtPage(value)) return { kind: "page", hash: `/${value}` };
  return { kind: "missing", reason: "gone" };
}

/** 参数预设那一份的形状门（前端这一道；数值范围门在后端 `_preset()`，超界那边显式报错）。
 *  落点页认不出、预设是空的 → 交回 undefined：**卡照留，预设照丢**——
 *  静默删掉用户排好的格子是最难查的一类坑（后端的读门同一条）。
 *  LoRA 这里只收 `{path, strength}` 形状、颗数截到上限、强度夹进区间：界面挑参数那副面板产的就是这一形。 */
function cleanPreset(raw: unknown): GenPreset | undefined {
  if (!raw || typeof raw !== "object") return undefined;
  const src = raw as Record<string, unknown>;
  const page = String(src.page || "");
  const seed = src.seed && typeof src.seed === "object" ? src.seed as GenParamSeed : null;
  if (!PRESET_PAGES.includes(page) || !seed || !Object.keys(seed).length) return undefined;
  const preset: GenPreset = { page: page as GenPreset["page"], seed };
  const prompt = String(src.prompt ?? "").trim().slice(0, PRESET_PROMPT_MAX);
  if (prompt) preset.prompt = prompt;
  const kept = (Array.isArray(seed.loras) ? seed.loras : [])
    .slice(0, PRESET_LORA_MAX)
    .filter((item) => item && typeof item === "object" && String(item.path || "").trim())
    .map((item) => ({
      path: String(item.path).trim().slice(0, 300),
      strength: Math.min(Math.max(Number(item.strength) || 0, PRESET_LORA_STRENGTH[0]), PRESET_LORA_STRENGTH[1]),
    }));
  if (kept.length) seed.loras = kept;
  else delete seed.loras;
  return preset;
}

/** 自建卡过形状门：与后端同一条门（id 形态合格 + 标题非空 + 跳转类型在清单内 + 预设过自己的门）。
 *  旧版式里存的直连卡（page）与配方 / 技能 / 旧应用卡照读照存——界面上不再产出这一类，读回来不能丢。 */
function cleanCustom(item: unknown): HomeCard | null {
  if (!item || typeof item !== "object") return null;
  const raw = item as Record<string, unknown>;
  const id = String(raw.id || "");
  const title = oneLine(raw.title, 40);
  const target = String(raw.target || "");
  if (!ID_OK.test(id) || !title) return null;
  if (target !== LEGACY_TARGET && !HOME_TARGETS.includes(target as HomeCard["target"])) return null;
  // 预设只吃这两发落点：参数预设卡钉整副参数（家族 / 权重 / LoRA / 尺寸…），编辑模式卡只钉 DiT
  // （家族那一格——编辑页的模型面板吃得下它，别的那些格编辑页没有）
  const preset = (target === "preset" || target === "edit") ? cleanPreset(raw.preset) : undefined;
  return {
    id,
    section: HOME_SECTIONS.some((s) => s.id === raw.section) ? String(raw.section) : "",
    title,
    sub: oneLine(raw.sub, PRESET_SUB_MAX),
    icon: CARD_ICONS.includes(String(raw.icon)) ? String(raw.icon) : "",
    target: target as HomeCard["target"],
    value: oneLine(raw.value, 120),
    url: safeUrl(raw.url),
    ...(preset ? { preset } : {}),
  };
}

/** 板块顺序：版式给的在前，注册表剩下的按默认序补后。板块位置移动这一版不给，这份序只服务旧版式里排过的顺序。 */
export function sectionOrder(layout: Pick<LayoutState, "sections">): string[] {
  const known: string[] = HOME_SECTIONS.map((s) => s.id);
  const saved = uniq(layout.sections).filter((id) => known.includes(id)).slice(0, MAX_SECTIONS);
  return [...saved, ...known.filter((id) => !saved.includes(id))];
}

/** 首页的板块：顺序表里收起来的整块不出。板块收起只剩读的一面——编辑态把它连卡一起铺回来（见 views/home.ts）。 */
export function layoutSections(layout: LayoutState): HomeSection[] {
  return sectionOrder(layout)
    .filter((id) => !layout.hidden_sections.includes(id))
    .map((id) => HOME_SECTIONS.find((s) => s.id === id))
    .filter((s): s is HomeSection => Boolean(s));
}

/** 这张卡在这份版式里在不在首页上：hidden 里的（移出首页的内置卡）永远不在；带 defaultHidden 的
 *  内置卡只有版式的 order 显式排过它才在——新能力默认不上首页，用户在「添加卡片」里点过一次就算排过。 */
export function homePlaced(card: HomeCard, layout: Partial<Pick<LayoutState, "hidden" | "order">>): boolean {
  if ((layout.hidden || []).includes(card.id)) return false;
  if (!card.defaultHidden) return true;
  return (layout.order?.[card.section] || []).includes(card.id);
}

/** 卡在这份版式里占不占一格：移出首页的内置卡留着原来那一格（加回来才落回原位），
 *  默认不上首页又没排过的卡不占格——补末尾与排格那两步不能把它推上首页。 */
function homeSlot(card: HomeCard, layout: Partial<Pick<LayoutState, "hidden" | "order">>): boolean {
  return (layout.hidden || []).includes(card.id) || homePlaced(card, layout);
}

/** 首页上真出现的那一叠卡（全板块，按板块序与板块内序）：编辑态铺的也是这一叠——移出首页的卡不在网格上
 *  留位置，它在添加卡片弹窗里。下拉去重读的也是这一叠（见 homePlacedValues）。 */
export function homePlacedCards(layout: LayoutState): HomeCard[] {
  const out: HomeCard[] = [];
  for (const section of layoutSections(layout)) out.push(...visibleCards(section.id, layout));
  return out;
}

/** 一个板块的全部卡片（含移出首页的：order 里那张卡的位要保住）；认不出的 id 丢掉，新卡补在末尾。 */
export function sectionCards(
  sectionId: string,
  layout: Partial<Pick<LayoutState, "order" | "custom" | "hidden">>,
): HomeCard[] {
  const custom = (Array.isArray(layout.custom) ? layout.custom : []) as HomeCard[];
  const pool = [
    ...builtinCards().filter((c) => c.section === sectionId),
    ...custom.filter((c) => (c.section || "create") === sectionId),
  ];
  const byId = new Map(pool.map((c) => [c.id, c]));
  const saved: HomeCard[] = [];
  const taken = new Set<HomeCard>();
  const orderRaw = layout.order && Array.isArray(layout.order[sectionId]) ? layout.order[sectionId] : [];
  for (const raw of orderRaw.slice(0, MAX_CARDS)) {
    const card = byId.get(String(raw));
    // 按卡片对象去重：同一张卡排两次只算一格
    if (card && !taken.has(card)) { saved.push(card); taken.add(card); }
  }
  return [...saved, ...pool.filter((c) => !taken.has(c) && homeSlot(c, layout))];
}

/** 首页上真出现的那一叠卡：编辑态铺的也是这一叠——移出首页的卡不在网格上留位置，它在添加卡片弹窗里。 */
export function visibleCards(
  sectionId: string,
  layout: Partial<Pick<LayoutState, "order" | "custom" | "hidden">>,
): HomeCard[] {
  return sectionCards(sectionId, layout).filter((c) => homePlaced(c, layout));
}

/** 首页上已经排过的落点：添加卡片的下拉拿它去重（纯逻辑层判得动，DOM 那层只负责铺）。
 *  参数预设卡不去重——同一页排十张预设卡正是这一发的本意（值是落点页，不是唯一落点）。 */
export function placedTargetValues(cards: HomeCard[], target: string): Set<string> {
  const out = new Set<string>();
  if (target === "preset") return out;
  for (const card of (Array.isArray(cards) ? cards : [])) {
    if (card.target === target) out.add(String(card.value || ""));
  }
  return out;
}

/** 添加卡片弹窗里的预设：这一板块还没在首页上的内置卡（被移出首页的、与默认就不上首页的）。
 *  已在首页的一张不出——预设不跟首页上的卡重复；自建卡不在其上（表单建的卡没有预设可挑）。 */
export function presetCards(
  sectionId: string,
  layout: Partial<Pick<LayoutState, "order" | "custom" | "hidden">>,
): HomeCard[] {
  return builtinCards().filter((c) => c.section === sectionId && !homePlaced(c, layout));
}

/** 标题区的文案：版式给几行换几行，没给的行落默认文案。 */
export function heroText(layout: Pick<LayoutState, "hero">): typeof HERO_DEFAULT {
  return { ...HERO_DEFAULT, ...(layout.hero as Partial<typeof HERO_DEFAULT>) };
}

/** 读回来的版式过一次形状门：认不出的键与卡一律丢掉，首页不因为一份坏版式空屏。 */
export function normalizeLayout(raw: unknown): LayoutState {
  const data = (raw && typeof raw === "object" ? raw : {}) as Record<string, unknown>;
  const heroRaw = (data.hero && typeof data.hero === "object" ? data.hero : {}) as Record<string, unknown>;
  const custom = (Array.isArray(data.custom) ? data.custom : [])
    .map(cleanCustom)
    .filter((c): c is HomeCard => Boolean(c))
    .slice(0, MAX_CUSTOM);
  // hidden 只装注册表派生的那叠内置卡：界面上没有「藏一张自建卡」的入口，
  // 旧版式里藏着的自建卡在首页照出，位置由 order 保住——不能让一次保存把用户已有的卡静默清掉
  const builtin = new Set(builtinCards().map((c) => c.id));
  const sections = uniq(data.sections).filter((id) => HOME_SECTIONS.some((s) => s.id === id))
    .slice(0, MAX_SECTIONS);
  const orderRaw = (data.order && typeof data.order === "object" ? data.order : {}) as Record<string, string[]>;
  const order: Record<string, string[]> = {};
  for (const id of sectionOrder({ sections })) {
    order[id] = sectionCards(id, { order: orderRaw, custom }).map((c) => c.id);
  }
  const hero: HeroState = {};
  for (const key of HERO_KEYS) {
    const text = oneLine(heroRaw[key], key === "sub" ? 60 : 40);
    if (text) hero[key] = text;
  }
  for (const key of ["off", "cta_off"] as const) {
    if (heroRaw[key] != null) hero[key] = Boolean(heroRaw[key]);
  }
  const cols = Number(data.cols);
  return {
    sections,
    hidden_sections: uniq(data.hidden_sections)
      .filter((id) => HOME_SECTIONS.some((s) => s.id === id))
      .slice(0, MAX_SECTIONS),
    order,
    hidden: uniq(data.hidden).filter((id) => builtin.has(id)).slice(0, MAX_CARDS),
    custom,
    cols: HOME_COLS.includes(cols) ? cols : 0,
    hero,
  };
}

/** 空版式 = 首页按注册表的默认卡片与默认文案渲染：后端 _blank() 的同一份形状。 */
export function blankLayout(): LayoutState {
  return normalizeLayout({});
}

/* ==================== 草稿上的改动（编辑态的每一次点击都落在这里） ====================
 * 全部就地改草稿、不碰 DOM：重画由宿主按 onDraft 做，落盘收口在细栏右端那枚「完成」。
 * 这一层是纯函数，判据（m8-home.test.mjs）跑的就是它——落位算法错了在界面上最难查。 */

/** 这张卡是不是自建卡：内置卡来自注册表，板块定死，搬不出板块。 */
export function isCustomCard(draft: LayoutState, id: string): boolean {
  return !!id && draft.custom.some((c) => c.id === id);
}

/** 可见顺序写回整条 order：移出首页的卡留在它原来的槽位上，加回来才落回原来那一格。
 *  网格里的格子只数得着首页上那些卡，order 里还留着移出首页的卡——排完可见的那一叠，再按原槽位插回去。 */
export function orderWithHidden(draft: LayoutState, sectionId: string, visibleIds: string[]): string[] {
  const hidden = new Set(draft.hidden);
  const out: string[] = [];
  let at = 0;
  for (const id of sectionCards(sectionId, draft).map((c) => c.id)) {
    if (hidden.has(id)) out.push(id);
    else if (at < visibleIds.length) out.push(visibleIds[at++]);
  }
  return uniq([...out, ...visibleIds.slice(at)]);
}

/** 同板块的落位：from / to 是可见卡里的下标。 */
export function moveCard(draft: LayoutState, sectionId: string, from: number, to: number): void {
  const ids = visibleCards(sectionId, draft).map((c) => c.id);
  if (from < 0 || from >= ids.length || to < 0 || to >= ids.length) return;
  const [item] = ids.splice(from, 1);
  ids.splice(to, 0, item);
  draft.order[sectionId] = orderWithHidden(draft, sectionId, ids);
}

/** 跨板块的落位（只有自建卡走得通，调用方守住这一条）：改 section 字段，再落进目标板块的第 index 格。 */
export function moveCardToSection(
  draft: LayoutState,
  cardId: string,
  toSection: string,
  index: number,
): void {
  const card = draft.custom.find((c) => c.id === cardId);
  if (!card || !HOME_SECTIONS.some((s) => s.id === toSection)) return;
  const from = card.section || "create";
  card.section = toSection;
  draft.order[from] = (draft.order[from] || []).filter((x) => x !== cardId);
  const ids = visibleCards(toSection, draft).map((c) => c.id).filter((x) => x !== cardId);
  const at = Math.min(Math.max(0, index), ids.length);
  ids.splice(at, 0, cardId);
  draft.order[toSection] = orderWithHidden(draft, toSection, ids);
}

/** 内置卡从首页移除：进 hidden，order 里那一格留着，加回来就落在原来的位置。自建卡没有「移出」这一说，走真删。 */
export function removeFromHome(draft: LayoutState, card: HomeCard): void {
  if (isCustomCard(draft, card.id)) {
    deleteCustomCard(draft, card.id);
    return;
  }
  draft.hidden = uniq([...draft.hidden, card.id]);
}

/** 自建卡真删：卡本体、hidden 里的残留、每一条 order 里的格子一起清干净——留一处就是首页上一张点不开的卡。 */
export function deleteCustomCard(draft: LayoutState, id: string): void {
  draft.custom = draft.custom.filter((c) => c.id !== id);
  draft.hidden = draft.hidden.filter((i) => i !== id);
  for (const key of Object.keys(draft.order)) {
    draft.order[key] = (draft.order[key] || []).filter((i) => i !== id);
  }
}

/** 预设加进首页：摘掉 hidden 这一项，卡回到 order 里它原来那一格；默认不上首页的那几张本来没有格子，
 *  排进板块末尾就是「排过」，这一次保存才把它带上首页。 */
export function addPresetCard(draft: LayoutState, card: HomeCard): void {
  draft.hidden = draft.hidden.filter((id) => id !== card.id);
  if (card.defaultHidden) {
    const section = card.section || "create";
    draft.order[section] = uniq([...(draft.order[section] || []), card.id]);
  }
}

/** 自建卡开局的形状：id 取第一个空号，跳转类型落弹窗能配的第一颗。标题 / 副标题 / 图标留空给自动填。 */
export function newCard(custom: HomeCard[], sectionId: string): HomeCard {
  let n = custom.length + 1;
  while (custom.some((c) => c.id === `custom_${n}`)) n += 1;
  return {
    id: `custom_${n}`,
    section: sectionId,
    title: "",
    sub: "",
    icon: "wand",
    target: FORM_TARGETS[0],
    value: "",
    url: "",
  };
}

/** 自建卡的保存门：与后端同一条门，缺什么就说什么，不让人存下一张上不了首页的卡。
 *  参数预设与编辑模式都没有「不指定」这一行：一张不指向任何落点的卡点了只会落回首页，那是只会失败的入口
 *  （源端的配方卡与技能卡给了空值就是只进那一页，目标端那两页的深链没落地，这一发不给）。 */
export function cardFormIssue(card: HomeCard): string {
  if (!oneLine(card.title, 40)) return t("先填标题");
  if (card.target === "url" && !safeUrl(card.url)) return t("链接要 http:// 或 https:// 开头");
  if (card.target === "preset") {
    if (!PRESET_PAGES.includes(String(card.value || ""))) return t("挑一个落点页，这张卡才有落点");
    if (isEmptySeed(card.preset?.seed)) return t("挑一发参数，这张卡才有预设可钉");
  }
  if (card.target === "edit" && !oneLine(card.value, 120)) return t("挑一发编辑模式，这张卡才有落点");
  return "";
}

/** 自建卡落进草稿：卡进 custom，格子排进它所在板块的末尾。 */
export function commitCustomCard(draft: LayoutState, card: HomeCard): void {
  const section = HOME_SECTIONS.some((s) => s.id === card.section) ? card.section : "create";
  card.section = section;
  draft.custom.push(card);
  draft.order[section] = uniq([...(draft.order[section] || []), card.id]);
}

/** 自建卡改内容：整张卡换掉，**id 不动**——order 与 hidden 里存的全是 id，改 id 等于换一张卡
 *  （旧 id 的格子留在版式里变成幽灵）。板块换了就把格子从旧板块摘掉、补进新板块末尾。 */
export function updateCustomCard(draft: LayoutState, card: HomeCard): void {
  const at = draft.custom.findIndex((c) => c.id === card.id);
  if (at < 0) return;
  const from = draft.custom[at].section || "create";
  const to = HOME_SECTIONS.some((s) => s.id === card.section) ? card.section : "create";
  card.section = to;
  draft.custom[at] = card;
  if (from !== to) {
    draft.order[from] = (draft.order[from] || []).filter((x) => x !== card.id);
    draft.order[to] = uniq([...(draft.order[to] || []).filter((x) => x !== card.id), card.id]);
  }
}

/* ==================== 版式读写 ====================
 * 请求走注入的 api（views/home.ts 交 engine.ts 的 studio 那一份）：这一层不引网络出口，
 * 判据才能在 Node 里跑；后端的错误码原样抛到宿主去说。 */

export interface HomeLayoutApi {
  homeLayout(): Promise<HomeLayout>;
  saveHomeLayout(patch: Partial<HomeLayout>): Promise<{ layout: HomeLayout }>;
  resetHomeLayout(): Promise<{ layout: HomeLayout }>;
}

/** 读版式：请求崩了、路由不存在（比这版后端老的构建）都回 null，首页按默认版式渲染，不空屏。 */
export async function loadHomeLayout(api: HomeLayoutApi): Promise<LayoutState | null> {
  try {
    return normalizeLayout(await api.homeLayout());
  } catch {
    return null;
  }
}

/** 落盘这一份草稿：交回后端存下来的那一份（形状门在后端也过一遍，两边同一口径）。
 *  交出去的自建卡没在回包里 = 被后端那道门收了（旧版后端认不出新的 target 是最常见的一发）：
 *  静默少一格是最难查的一类坑，这里逐张点名交给调用方说在界面上（onDropped）。 */
export async function saveHomeLayout(api: HomeLayoutApi, layout: LayoutState, onDropped?: (titles: string[]) => void): Promise<LayoutState> {
  const resp = await api.saveHomeLayout(layout as Partial<HomeLayout>);
  const saved = normalizeLayout(resp?.layout);
  const kept = new Set(saved.custom.map((c) => c.id));
  const gone = layout.custom.filter((c) => !kept.has(c.id)).map((c) => c.title || c.id);
  if (gone.length) onDropped?.(gone);
  return saved;
}

/** 恢复默认 = 后端删掉版式文件：首页回到注册表的默认版式。 */
export async function resetHomeLayout(api: HomeLayoutApi): Promise<LayoutState> {
  const resp = await api.resetHomeLayout();
  return normalizeLayout(resp?.layout);
}
