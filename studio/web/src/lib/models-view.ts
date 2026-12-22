/**
 * 模型库纯逻辑（M16）：家族标签模型 / 过滤 / 分组 / 家族匹配。
 *
 * 只吃 `GET /studio/models` 交回的那一份，不碰 DOM —— 判据在 `tests/js/m16-models.test.mjs` 里跑 Node。
 * 2026-12-03 起 `family` 与 `engine_family` **同源**：手动规则（目录 / 名称 / 单文件）整层删除后，
 * 家族就是引擎 header 签名认出来的那一家，签名认不出（含 `n/a`）一律落「未分类」。
 * 家族过滤三类同口径：DiT / LoRA / TE / VAE 都只吃引擎的形状签名（`engine_family`）；
 * 附属权重（TAE / 放大器 / LLM）没有签名，从此**不认家族** —— 它们在生成面板走家族出厂默认。
 * VAE 再叠一枚 `vae_kind` 的形状 kind（image / video / audio）—— 视频 / 音频按 kind 区分，
 * 文件名不算理由。
 */
import { t } from "./i18n";
import { familyShortName } from "./gen-params";
import type { ModelFamilySummary, ModelLibrary, ModelLibraryRow, ModelRow } from "../engine";

export const MAIN_TAG = "main";
export const ALL_TAG = "all";
export const UNCLASSIFIED = t("未分类");

export const ROLE_LABEL: Record<string, string> = {
  dit: t("DiT"),
  te: t("文本编码器"),
  vae: "VAE",
  tae: "TAE",
  lora: "LoRA",
  adapter: t("加速 Adapter"),
  video_vae: t("视频 VAE"),
  audio_vae: t("音频 VAE"),
  upscaler: t("放大器"),
  llm: "LLM",
};

/** family_source 徽标：这一行是凭什么落进这一家的（手动规则删除后只剩签名这一条腿） */
export const SOURCE_LABEL: Record<string, string> = {
  engine: t("引擎签名"),
  none: t("未分类"),
};

/** 引擎签名失败码的中文口径：认不出的那一堆要能说清是哪一类认不出 */
export const FAIL_CODE_LABEL: Record<string, string> = {
  lora_family_unsupported: t("LoRA 签名零命中"),
  family_unsupported: t("基模签名零命中"),
  container_unreadable: t("容器读不动（K-quant 等码制）"),
  lora_family_ambiguous: t("LoRA 签名多命中"),
};

export function failCodeLabel(code: string): string {
  return FAIL_CODE_LABEL[code] ?? code;
}

export interface Tag {
  id: string;
  label: string;
  kind: "main" | "all" | "family" | "role" | "quant" | "tag";
  value: string;
  n: number;
}

export function tagId(kind: Tag["kind"], value: string): string {
  return kind === "main" || kind === "all" ? kind : `${kind}:${value}`;
}

/** 这一发的码制事实：header 判出来的形态优先，文件名那串 hint 只在形态缺失时顶上 */
export function quantOf(r: ModelLibraryRow): string {
  return r.quant_form || r.quant || "";
}

/** 家族在档这件事上说的两句话：可选词表 + 出厂值（引擎 manifest 的两枚字段） */
export interface QuantStageInfo {
  quant_formats?: string[];
  default_quant?: string;
}

/** 出厂档：引擎按出厂 DiT 文件的 header 码制事实说的那一档（`manifest.families[].default_quant`）。
 *
 *  为什么不由前端挑：`quant_formats` 是**合法词表**，不表意出厂值 —— 各家词表第一项都写 int8，
 *  而 Z-Image 的出厂件是 plain bf16（真机 `zimage/z_image_turbo_bf16.safetensors`）。前端拿
 *  `quant_formats[0]` 当出厂值 = 首发一份与文件码制不吻合的档，引擎显式 `quant_file_mismatch`
 *  （`registry.check_role_quant` 吃 header 形态，拒得对）。出厂值的事实来源在引擎侧，
 *  这里只做"词表里没有就落第一项"的兜底（老引擎没这枚字段时行为逐位不变）。 */
export function defaultQuantOf(fam: QuantStageInfo | undefined): string {
  const quants = fam?.quant_formats ?? [];
  const dq = fam?.default_quant ?? "";
  return dq && quants.includes(dq) ? dq : (quants[0] ?? "");
}

/** header 形态 -> 请求档：逐字镜像引擎 `neolab/quant/header.py:FORM_QUANT` 的非空条目
 *  （plain / gguf_fp / quantfunc 没有直挂码制档，表里不出现，调用方自己兜底）。
 *  DiT 档自动匹配吃这一枚：选中的 DiT 文件是哪一码，档就跟到哪一码（与引擎
 *  `registry.check_role_quant` 的执法同源）。m16 判据读引擎源码逐条钉这张表，
 *  哪边漂了立刻红 —— 码制事实的唯一真值在引擎侧。 */
export const QUANT_FORM_STAGE: Record<string, string> = {
  nvfp4: "nvfp4", int8_convrot: "int8", int8_tensorwise: "int8",
  fp8_scaled: "fp8", fp8: "fp8", gguf_q8: "int8",
  convrot_w4a4: "int4", w4a8_int8: "int4", w6a8_int8: "int4",
};

/** 一行清单直挂得了的请求档（空串 = 没有直挂码制档：plain / gguf_fp / quantfunc / header 判不出） */
export function quantStageOfRow(r: ModelLibraryRow): string {
  // 只认 header 形态事实（quant_form）：形态缺失时文件名 hint 只是 hint，不拿它猜档 ——
  // 落空串交调用方兜底（bf16 反量化档 / 家族出厂档），引擎的文件名执法兜最后一条线
  return QUANT_FORM_STAGE[r.quant_form || ""] ?? "";
}

/** 标签条：主模型 + 全部 + 家族 + 角色 + 量化（家族/角色计数来自后端汇总，量化按码制事实现数）。
 *  用户 #标签随手动规则一起退了 —— 标签这一格现在只有引擎认得出的这几堆。 */
export function buildTags(data: ModelLibrary): Tag[] {
  const tags: Tag[] = [
    { id: MAIN_TAG, label: t("主模型"), kind: "main", value: "", n: data.main_count },
    { id: ALL_TAG, label: t("全部"), kind: "all", value: "", n: data.total },
  ];
  for (const f of data.families) {
    tags.push({ id: tagId("family", f.family), label: familyShortName(f.display) || f.family,
                kind: "family", value: f.family, n: f.count });
  }
  for (const [role, n] of Object.entries(data.roles)) {
    tags.push({ id: tagId("role", role), label: ROLE_LABEL[role] ?? role,
                kind: "role", value: role, n });
  }
  const forms: Record<string, number> = {};
  for (const r of data.models) {
    const form = quantOf(r);
    if (form) forms[form] = (forms[form] || 0) + 1;
  }
  for (const [quant, n] of Object.entries(forms)) {
    tags.push({ id: tagId("quant", quant), label: quant, kind: "quant", value: quant, n });
  }
  return tags;
}

/** 深链那一发认不出（含手敲的乱码）落主模型：默认视图就是主模型，不空屏 */
export function pickTag(tags: Tag[], raw: string | undefined): Tag {
  return tags.find((x) => x.id === String(raw ?? "").trim()) ?? tags[0];
}

/** 标签 + 家族深链 + 搜索词三道过滤叠在一起 */
export function rowsFor(data: ModelLibrary, tag: Tag, family = "", term = ""): ModelLibraryRow[] {
  let out = data.models;
  if (tag.kind === "main") out = out.filter((r) => r.main);
  else if (tag.kind === "family") out = out.filter((r) => r.family === tag.value);
  else if (tag.kind === "role") out = out.filter((r) => r.role === tag.value);
  else if (tag.kind === "quant") out = out.filter((r) => quantOf(r) === tag.value);
  else if (tag.kind === "tag") out = out.filter((r) => r.tags.includes(tag.value));
  if (family) out = out.filter((r) => r.family === family);
  const needle = term.trim().toLowerCase();
  if (needle) {
    out = out.filter((r) =>
      `${r.name} ${r.dir} ${r.family} ${r.quant} ${r.quant_form}`.toLowerCase().includes(needle));
  }
  return out;
}

/** 家族分组顺序：照后端汇总那一份（主模型多的在前）；汇总里没有的落单排后 */
export function groupOrder(data: ModelLibrary, rows: ModelLibraryRow[]): string[] {
  const known = data.families.map((f) => f.family);
  const present: string[] = [];
  for (const r of rows) if (!present.includes(r.family)) present.push(r.family);
  return present.sort((a, b) => {
    const ia = known.indexOf(a), ib = known.indexOf(b);
    return (ia < 0 ? 1e6 : ia) - (ib < 0 ? 1e6 : ib);
  });
}

export function summaryOf(data: ModelLibrary, family: string): ModelFamilySummary | null {
  return data.families.find((f) => f.family === family) ?? null;
}

/* ---------- 胶囊收起与家族卡收起（M16 续：无关的不摆） ----------
 *
 * 真机那一屏（914 项、未分类 443）把二十多枚胶囊铺成一大坨：未分类的家、码制形态、用户 #标签
 * 天天占位，日常要动的「主模型 / 引擎认得出的家族 / DiT·TE·VAE·LoRA」埋在这一堆里。
 * 默认只摆与引擎相关的那几枚，其余收进「更多标签」——**计数照旧算进摘要行**，收起是把入口收起来，
 * 不是把数据藏起来（深链直达收起那一枚时自动展开，不空屏）。
 * 家族分组卡同一口径：未分类那 443 项默认铺成一堵墙，收起成一行；有搜索词时自动展开
 * （人在找东西，收起会显得「没有匹配项」骗人）。
 */

/** 常驻胶囊的上限：主模型 + 全部永远在，其余按相关性排到这一位，超了落「更多标签」 */
export const CHIP_LIMIT = 10;
/** 引擎没验收过、家当量又超过这一数的家族，默认收起整张家族卡（名称 / 目录规则归进来的大坨） */
export const FOLD_GROUP_LIMIT = 60;
/** 角色胶囊的常驻档 = 天天要动的那四格；附属位（TAE / 放大器 / 音频 VAE / LLM）落「更多标签」 */
export const CORE_ROLES = ["dit", "te", "vae", "lora"];

export interface TagSplit {
  chips: Tag[];
  folded: Tag[];
}

/** 这一枚胶囊相不相关：家族只认引擎认得出的家（未分类与纯规则家落更多）；角色只认天天动的那四格；
 *  码制形态与 #标签是筛子不是入口 —— 全落更多。 */
export function relevantTag(data: ModelLibrary, x: Tag): boolean {
  if (x.kind === "main" || x.kind === "all") return true;
  if (x.kind === "family") {
    if (x.value === UNCLASSIFIED) return false;
    if (data.engine_families.includes(x.value)) return true;
    return (summaryOf(data, x.value)?.verified_count ?? 0) > 0;
  }
  if (x.kind === "role") return CORE_ROLES.includes(x.value);
  return false;
}

/** 胶囊拆成常驻 / 收起两叠（顺序照 `buildTags` 那一份：家族 → 角色 → 码制 → #标签）。
 *  「更多标签」展开时全量回铺，收起那叠清空 —— 展开不是第二套数据，是同一份不截。 */
export function chipSplit(data: ModelLibrary, showAll = false): TagSplit {
  const all = buildTags(data);
  if (showAll) return { chips: all, folded: [] };
  const chips: Tag[] = [];
  const folded: Tag[] = [];
  for (const x of all) {
    const pinned = x.kind === "main" || x.kind === "all";
    if (pinned || (chips.length < CHIP_LIMIT && relevantTag(data, x))) chips.push(x);
    else folded.push(x);
  }
  return { chips, folded };
}

export interface FoldedGroup { family: string; display: string; count: number }
export interface GroupFold { open: string[]; folded: FoldedGroup[] }

/** 家族分组卡拆成展开 / 收起两叠（入参顺序照 `groupOrder` 那一份，收起的不铺行只出一行汇总）。
 *  `term` 非空或 `showAll` 为真 = 全展开；`opened` 是本页里被用户手动展开过的那几家。
 *  判据吃**整家的真值**（`families[].count / verified_count`），不吃过滤后的条数 ——
 *  过滤一下就把 443 项的大坨铺出来，等于没收。 */
export function foldGroups(
  data: ModelLibrary,
  order: string[],
  opts: { showAll?: boolean; term?: string; opened?: string[] } = {},
): GroupFold {
  const open: string[] = [];
  const folded: FoldedGroup[] = [];
  const expandAll = opts.showAll === true || String(opts.term ?? "").trim() !== "";
  const opened = opts.opened ?? [];
  for (const fam of order) {
    const sum = summaryOf(data, fam);
    if (expandAll || opened.includes(fam)) { open.push(fam); continue; }
    const count = sum?.count ?? 0;
    if (fam === UNCLASSIFIED || ((sum?.verified_count ?? 0) === 0 && count > FOLD_GROUP_LIMIT)) {
      folded.push({ family: fam, display: familyShortName(sum?.display) || fam, count });
      continue;
    }
    open.push(fam);
  }

  return { open, folded };
}


/**
 * 这一发文件是引擎签名认进这一家的：家族卡上的「已验收」只数这种条。
 * 与后端 `model_families._engine_member` 同口径 —— 手动规则删除后两者恒等，
 * 「未分类」那一堆永远是 false（签名没认出来，卡上就不许钉「已验收」）。
 */
export function engineVerified(r: ModelLibraryRow): boolean {
  const fam = (r.family ?? "").trim().toLowerCase();
  const engine = (r.engine_family ?? "").trim().toLowerCase();
  return !!fam && fam === engine && r.supported === true;
}

/** 体积写法（单一源，模型库 / 生成面板 / 向导共用）：1GB 以上一位小数；小于 1GB 用 MB
 *  （用户拍「小于 1G 用 M 表示更友好」—— 0.21GB 这种读着别扭，215MB 一眼是体积）；
 *  零 / 读不出给短横。 */
export function sizeText(gb: number): string {
  if (!(Number.isFinite(gb) && gb > 0)) return "-";
  return gb >= 1 ? `${gb.toFixed(1)} GB` : `${Math.round(gb * 1024)} MB`;
}

/** 标签输入：逗号（中英文）与空白都算分隔符；重复的去掉（与后端 `_tags` 同口径） */
export function splitTags(raw: string): string[] {
  const out: string[] = [];
  for (const item of String(raw ?? "").split(/[,，\s]+/)) {
    const tag = item.trim();
    if (tag && !out.includes(tag)) out.push(tag);
  }
  return out;
}

/**
 * 家族匹配（composer 的「只看本家族」）：只吃引擎签名。
 *
 * 手动规则删除后 `r.family` 就是签名的那份，第三条腿与第一条同真 —— 保留它是为了
 * 「没有签名的附属位（TAE / 放大器 / LLM）」这一格从此**不认家族**：它们的 `family`
 * 落「未分类」，`familyMatch` 对家族名一律给 false，生成面板靠家族出厂默认那发。
 */
export function familyMatch(r: ModelRow, fam: string): boolean {
  if (!fam) return true;
  if ((r.engine_family ?? "") === fam) return true;
  return ((r as Partial<ModelLibraryRow>).family ?? "") === fam;
}

/* ---------- LoRA 的家族过滤（引擎 LoRA 签名那一发，M16 续） ----------
 *
 * 引擎对 LoRA 文件跑的是 header 键签名（`registry.lora_family`）：认出来的落家族名，
 * 认不出落 `unsupported(lora_family_unsupported)`。LoRA 选错家族 = 内核显式拒，
 * 所以 LoRA 的筛子**只吃引擎签名**，不吃目录 / 名称规则认出的展示分组 ——
 * 那一条腿是「用户说的家」，把 `loras/QwenImage2512/` 按目录归进 qwen21，内核照旧拒。
 * DiT 那两条腿（`familyMatch`）不动：附属权重没有签名，只能靠规则。 */

/** 引擎 `engine_family` 里的占位值：这一发压根没有家族（TE / VAE / 图片索引 / 旧版 LoRA）。
 *  与后端 `model_families.META_PLACEHOLDERS` 同口径。 */
const FAMILY_PLACEHOLDERS = ["", "n/a", "na", "none", "null", "unknown", "-"];

/** 这一发 LoRA 的家族事实：引擎签名认出来的那一家；认不出（含 `unsupported(...)`）给空串。 */
export function loraFamilyOf(r: ModelRow): string {
  const value = (r.engine_family ?? "").trim().toLowerCase();
  if (!value || FAMILY_PLACEHOLDERS.includes(value) || value.includes("(")) return "";
  return value;
}

/** LoRA 下拉候选：只出引擎签名认进这一家的那几发；引擎判不出的那几发不进候选。
 *  空家族 = 不收窄（与 `familyMatch` 同口径）。 */
export function loraCandidates(rows: ModelLibraryRow[], fam: string): ModelLibraryRow[] {
  const list = rows.filter((r) => (r.role ?? "") === "lora");
  if (!fam) return list;
  const want = fam.trim().toLowerCase();
  return list.filter((r) => loraFamilyOf(r) === want);
}

/** 已选 LoRA 限定的家族集合（按 path 挑）：引擎认不出的那几发不掺进来，
 *  两家都有 = 这一发发不出去，要把冲突摆到脸上。 */
export function loraFamilySet(rows: ModelLibraryRow[], paths: string[]): string[] {
  const picked = new Set(paths);
  const out: string[] = [];
  for (const r of rows) {
    if ((r.role ?? "") !== "lora" || !picked.has(r.path)) continue;
    const fam = loraFamilyOf(r);
    if (fam && !out.includes(fam)) out.push(fam);
  }
  return out;
}

/** 主模型候选吃不吃已选 LoRA 的家族限定：没选定家族（空集）就不收窄。
 *  口径是「每一发 LoRA 都要能吃这一发 DiT」—— LoRA 只能注入同家族的 DiT，
 *  两家的 LoRA 都选了就没有一发 DiT 同时吃得下（谁都不给，把冲突摆到提示里）。
 *  DiT 只认引擎签名 —— 附属权重那两条腿在这里不能用。 */
export function inLoraScope(r: ModelRow, fams: string[]): boolean {
  if (!fams.length) return true;
  const engine = (r.engine_family ?? "").trim().toLowerCase();
  return fams.every((f) => f === engine);
}

/* ---------- TE / VAE 的家族过滤（引擎形状签名那一发，M16 续） ----------
 *
 * TE / VAE 也有 header 形状签名（`registry.te_family` / `registry.vae_family` 那一支），
 *  引擎 `registry.list_models` 把它落进 `engine_family` —— 认出来的落家族名，
 *  认不出落 `unsupported(...)`。所以 TE / VAE 的筛子**只吃引擎签名**，不吃目录 / 名称
 *  规则认出的展示分组 —— 那一条腿是「用户说的家」，内核按签名闸门，把 `text_encoders/`
 *  按目录归进一家，内核照旧显式 family_unsupported。
 *  视频 / 音频 VAE 再叠一枚 `vae_kind`（形状 kind：image / video / audio）——
 *  文件名区分视频 / 音频 = hint 不是事实，两格的候选只认 kind 这一枚。 */

/** TE / VAE 的家族事实：引擎签名认出来的那一家；认不出（含 `unsupported(...)`）给空串。
 *  与 `loraFamilyOf` 口径相同：strip / lower，占位值与带括号的显式失败串一律空串。 */
export function componentFamilyOf(r: ModelRow): string {
  const value = (r.engine_family ?? "").trim().toLowerCase();
  if (!value || FAMILY_PLACEHOLDERS.includes(value) || value.includes("(")) return "";
  return value;
}

/** VAE 的形状 kind（引擎 `list_models` 带的 `vae_kind`）：image / video / audio；
 *  认不出或非 VAE 行 = 空串。 */
export function vaeKindOf(r: ModelRow): string {
  return (r.vae_kind ?? "").trim().toLowerCase();
}

/** manifest 角色 -> 模型索引里的角色。TE 只有一档（`te`）；图像 / 视频 / 音频 VAE 全挂 `vae`
 *  目录（引擎 `ROLE_DIRS` 里 vae / video_vae / audio_vae 都指 vae 目录），所以三个 VAE 槽都认
 *  `vae` 与 `audio_vae` —— index role 是文件名 hint，分家由 `vae_kind` 定，不由它定。 */
export const COMPONENT_INDEX_ROLES: Record<string, string[]> = {
  te: ["te"],
  vae: ["vae", "audio_vae"],
  video_vae: ["vae", "audio_vae"],
  audio_vae: ["vae", "audio_vae"],
};

/** TE / VAE 下拉候选：只认引擎签名（家族）+ 形状 kind（VAE 的图像 / 视频 / 音频分），不吃
 *  目录 / 名称规则。空家族 = 不收窄（与 `loraCandidates` 同口径）。
 *  - te：`role === "te"`，家族由签名定
 *  - vae：`role` ∈ {`vae`, `audio_vae`} 且 `vae_kind === "image"`
 *  - video_vae：`role` ∈ {`vae`, `audio_vae`} 且 `vae_kind === "video"`
 *  - audio_vae：`role` ∈ {`vae`, `audio_vae`} 且 `vae_kind === "audio"` */
export function componentCandidates(rows: ModelLibraryRow[], role: string, fam: string): ModelLibraryRow[] {
  const indexRoles = COMPONENT_INDEX_ROLES[role] ?? [role];
  let list = rows.filter((r) => indexRoles.includes((r.role ?? "")));
  const kind = role === "video_vae" ? "video"
    : role === "audio_vae" ? "audio"
    : role === "vae" ? "image"
    : "";
  if (kind) list = list.filter((r) => vaeKindOf(r) === kind);
  if (!fam) return list;
  const want = fam.trim().toLowerCase();
  return list.filter((r) => componentFamilyOf(r) === want);
}
