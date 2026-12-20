/**
 * gen-params.ts — 生成参数的共用档位（出图页 / 出片页 / 画布生成节点共用一件的出处）。
 *
 * 尺寸档、DiT 档、时长帧网格、节点自定参数的形状全从这一层出：画布节点里的参数胶囊与
 * 两个生成页吃同一份，不各写一遍 —— 改一处档位，三处一起跟上。
 *
 * 纯逻辑：不碰 DOM、不读 location，判据能在 Node 里跑（test:js 的编译清单里就有这一件）。
 * 档位的来源照旧是引擎：尺寸是引擎 32 对齐口径下的常用档，帧网格是 manifest 的 frames_rule，
 * DiT 档是家族的 quant_formats —— 这一层只存「常用档 + 换算」，不猜引擎能吃什么。
 */
import { t, tf } from "./i18n";
/** 家族名片（引擎 manifest 的 `families[].display`）在界面上的写法：引擎把解剖学写在名字后面
 *  （`Krea2 Turbo（自研 DiT + 4B 12-tap TE + q1 VAE）`、`MiniMaxH3（双流 t2va + 首尾帧锚点，…）`），
 *  家族名要在下拉、卡面、模型库里到处并排出现，带这一串就是长短不齐、认不出谁是谁。
 *  口径：**括号里的内容统一去掉**——解剖学那一串（认 DiT / TE / VAE / 模板 / 自研 / 双流 / 锚点这些字）整段收掉；
 *  单词的括号（`Z-Image (Turbo)`）脱括号把词留下（`Z-Image Turbo`），名字不丢词；
 *  认不出的括号与整名都在括号里的不动它（不猜）。家族 id 一个字符都不改，请求体发的仍是 id。 */
const FAMILY_ANATOMY = /(DiT|UNet|\bTE\b|VAE|transformer|模板|自研|双流|锚点|t2va|heads?\b)/i;

export function familyShortName(name: unknown): string {
  let out = String(name ?? "").trim();
  const tail: string[] = [];   // 脱掉括号留下的词（按原顺序拼回名字末尾）
  for (let guard = 0; guard < 4; guard += 1) {
    const hit = /[（(]([^（()]*)[)）]\s*$/.exec(out);
    if (!hit) break;
    const head = out.slice(0, hit.index).trim();
    const inner = String(hit[1] || "").trim();
    // 整名都在括号里：这一发不猜
    if (!head) break;
    // 解剖学那一串：整段去掉
    if (FAMILY_ANATOMY.test(inner)) { out = head; continue; }
    // 单词括号：脱括号把词留下
    if (inner && !/\s/.test(inner)) { tail.unshift(inner); out = head; continue; }
    // 认不出的括号：原样留着
    break;
  }
  return [out, ...tail].filter(Boolean).join(" ").trim();
}


/** 出图尺寸档参照 ComfyUI 的「TT 分辨率选择器」（ComfyUI-TT-Resolution_selector-Node 的
 *  RESOLUTIONS，27 档）：用户 ComfyUI 工作流里那颗分辨率选择器就是本仓档位的参照源，
 *  档位与顺序照源选择器走（出片档同源共用这一份，见 VIDEO_SIZE_CHOICES）。
 *  只铺引擎真跑得动的 —— 两轴须 32 对齐（家族最严口径 align=32，
 *  越格 `size_not_aligned` 显式拒；UI 只铺合法值，不改数冒充支持），且落在本仓自定义尺寸
 *  窗口 64~2048 内（自定义弹窗的上限同一道）：
 *  - 不铺 1280×720 / 720×1280 / 1920×1080 / 1080×1920 / 480×854 / 854×480 —— 一轴不是
 *    32 的倍数（1080 连 16 都不是），引擎必拒；
 *  - 不铺 3072×2048 / 2048×3072 —— 超 64~2048 窗口。
 *  第三项是源选择器的比例名，进悬浮。 */
export const IMAGE_SIZE_CHOICES: [number, number, string][] = [
  [640, 960, "2:3"],
  [960, 640, "3:2"],
  [832, 1216, "13:19"],
  [1216, 832, "19:13"],
  [1024, 1536, "2:3"],
  [1536, 1024, "3:2"],
  [1344, 768, "7:4"],
  [768, 1344, "4:7"],
  [1152, 896, "9:7"],
  [896, 1152, "7:9"],
  [480, 832, "3:5.2"],
  [832, 480, "5.2:3"],
  [512, 512, "1:1"],
  [768, 768, "1:1"],
  [1024, 1024, "1:1"],
  [512, 768, "2:3"],
  [768, 512, "3:2"],
  [512, 896, "4:7"],
  [896, 512, "7:4"],
];

/** 出片尺寸档与出图同源（用户定夺 2026-12-14：支持分辨率都参照 ComfyUI「TT 分辨率选择器」
 *  的可选分辨率）：单源别名，不另铺一份表 —— 各写一份就会显两个数。
 *  既往出片独立按引擎 media/refs.py 的官方 H3 canvas 规则推档（短边 768、面积上限
 *  768×1344）另备 480P 低显存档；canvas 规则此后只是参考图归一的官方口径（image_prep），
 *  引擎不拿它验视频请求尺寸（尺寸只执法 32 对齐）。出片档要再独立（回加 480P 低显存档
 *  等）从 IMAGE_SIZE_CHOICES 拆回一份即可。 */
export const VIDEO_SIZE_CHOICES: [number, number, string][] = IMAGE_SIZE_CHOICES;

/** 画布生成节点的比例档（源 canvas/gen-params.js 的 GEN_SIZES）：画布上一张卡只铺三档比例，
 *  长边落 1024 那一档 —— 生成节点的框比页面窄，档铺多了按不中。 */
export const CANVAS_SIZE_CHOICES: [number, number, string][] = [
  [1024, 1024, "1:1"],
  [1024, 576, "16:9"],
  [576, 1024, "9:16"],
];

/** 画布生成节点的出厂那一发（源 DEFAULT_GEN_PARAMS）：1024² / 25 步 / CFG 4 / 24fps / 5 秒 */
export const GEN_PARAM_DEFAULTS = { width: 1024, height: 1024, steps: 25, cfg: 4, fps: 24, duration: 5 };

/* 共用参数胶囊的出厂档（出图 / 出片各一份）：家族声明没覆盖到的格才落这一位。
   出片缺省档 480×832 低显竖（用户口径 2026-12-20，原 768×768 方档）；步数 20 是部署口径
   （8 步只对 turbo 权重或加 LoRA 成立，turbo 家族如 krea2 用自己的声明档 8）。
   画布卡面摘要与胶囊共用同一份 —— 两处各写一份，卡面就会与胶囊显两个数。 */
export const GEN_KIND_DEFAULTS = {
  image: { width: 1024, height: 1024, steps: 25 },
  video: { width: 480, height: 832, steps: 20 },
} as const;

/** DiT 档的观感名：值就是引擎契约里的 quant 字面量，标签只说这一档换来什么 */
export const QUANT_LABEL: Record<string, string> = {
  int8: t("int8（省显存）"),
  fp8: "fp8",
  nvfp4: t("nvfp4（Blackwell fp4 直算）"),
  bf16: t("bf16（反量化后前向）"),
};

/** 注意力档的观感名：值就是引擎契约里的 attn 字面量（词表住家族声明 attn_modes，
 *  这一份只是档名 → 观感名的映射，认不出的档名原样上） */
export const ATTN_LABEL: Record<string, string> = {
  flex: t("flex（全分辨率防注意力矩阵爆显存）"),
  segmented: "segmented",
  sage: t("sage（INT8 稠密注意力）"),
  sol: t("sol（块稀疏注意力）"),
};

/** 步间缓存档的观感名：值就是引擎契约里的 step_cache 字面量（词表住家族声明
 *  step_cache_modes，这一份只是档名 → 观感名的映射，认不出的档名原样上） */
export const STEP_CACHE_LABEL: Record<string, string> = {
  off: t("关（跑满步）"),
  tea: t("tea（跳步复用上一速度场）"),
};

/** 时长档只列秒数：帧数是算出来的（谁都不该在这一行算 17n+5）。 */
export const SECOND_CHOICES = [5, 8, 10, 12, 15];

/** 自定参数的一份（节点 metadata.params 与生成页胶囊共用这一形状）：
 *  空 = 跟家族出厂；存进节点 metadata 的整数份随画布落盘。
 *  键名沿用引擎契约（cfg / sampler / quant / keyframe_noise），LoRA 那份是 `{path, strength}`。 */
export interface GenParamSeed {
  family?: string;
  models?: Record<string, string>;
  loras?: { path: string; strength: number }[];
  width?: number;
  height?: number;
  steps?: number;
  cfg?: number;
  seed?: number;
  shift?: number;
  sampler?: string;
  scheduler?: string;
  attn?: string;
  quant?: string;
  negative?: string;
  /** 出片专属：帧率 / 帧数 / 时长（秒，胶囊上是秒数、落请求是帧数） */
  fps?: number;
  frames?: number;
  duration?: number;
  tae?: boolean;
  upscale?: number;
  audio?: boolean;
  keyframe_noise?: number;
  /** 出片专属：two-pass 精修（能力位 = capabilities.two_pass，H3 唯一）；v1 路线细则引擎执法 */
  two_pass?: boolean;
  /** 出片专属：Plato Keys donor 投影 key（空 = 生产目标塔；key 名或路径，解析口径见
   *  engine/docs/engine_api.md「Plato Keys donor 投影」；能力位 = capabilities.plato_keys） */
  plato_key?: string;
  /** TeaCache 步间缓存（出图出片请求都带）：档 = 家族 step_cache_modes 词表（off/tea）；
   *  阈值 0 = 落家族 step_cache_default_threshold（阈值是家族知识，需开窗标定） */
  step_cache?: string;
  step_cache_threshold?: number;
  /** 引擎提供方选择（neolab / tela / comfyui）：随 gen-memory / 节点存档落盘，重开不重选；
   *  空 = 缺省 neolab。只有铺了 provider 档的面板才落这一格（出图页不占档）。 */
  provider?: string;
  /** 加速预设（一键设置）：空 / 缺省 = 默认档（不挂加速权重，基座直跑）；
   *  词表住 lib/gen-presets.ts（可用性由 manifest 角色 / steps_by_scheduler 判），这一格只存 id。 */
  preset?: string;
}

/** 首页自建卡里的一枚**参数预设**（版式 data/configs/home_layout.json 的 `custom[].preset`，
 *  后端形状门 app/neostudio/home_layout.py 的 `_preset()`）：
 *  `page` 是要落的那一页（出图 / 出片——只这两页带一副吃得下它的参数面板），`seed` 是点开要钉进
 *  面板的那一发，`prompt` 是预填的提示词（可空）。
 *  seed 的键名逐字照 GenParamSeed：多收一键就是往请求体里塞一颗内核不认的键。
 *  这是一份配置，不是一枚应用——它不进注册表、不占页签与路由的槽位。 */
export interface GenPreset {
  page: "image" | "video";
  seed: GenParamSeed;
  prompt?: string;
}

/** 这一发预设是不是空的：空预设没有存在的意义——出图页的出厂档就是它的样子，
 *  占一张首页卡不如不加（后端 _preset() 同一条门）。 */
export function isEmptySeed(seed: GenParamSeed | null | undefined): boolean {
  return !seed || Object.keys(seed).length === 0;
}

/** 出厂种子 0 = 「不固定」：发请求前掷一颗真种子（口径只在这一处定一次，四个出图入口共用）。
 *
 *  产物名带 seed（引擎 `api.py:108` 的 `{prefix}_{family}_{w}x{h}_{seed}.png`）：0 直发就是每一发
 *  都写同名文件，后一发把前一发的成片原地盖掉——队列里两张卡缩略图一模一样就是这么来的。
 *  人钉过的数（> 0）原样发：复现那一条路的种子不能被壳动掉。 */
export function rollSeed(seed: unknown, rand: () => number = Math.random): number {
  const n = Math.floor(Number(seed));
  if (Number.isFinite(n) && n > 0) return n;
  return 1 + Math.floor(rand() * 2_147_483_646);
}

/** 预设的一行摘要：自建卡的副标题、卡片表单里那行实时预览、编辑卡时的「已挑参数」全用这一份
 *  （两处各写一套，卡面就会与表单显两个数）。只说人一眼要认的四件：家族、DiT 档、步数、LoRA 颗数。 */
/** 关键参数摘要（不带家族 id）：码制 / 步数 / LoRA 颗数 —— 默认名与家族名片拼的时候用，
 *  免得「Krea2 Turbo · krea2 · …」里家族说两遍。 */
export function seedKeySummary(seed: GenParamSeed | null | undefined): string {
  const s = seed || {};
  const bits: string[] = [];
  if (s.quant) bits.push(String(s.quant));
  if (s.width && s.height) bits.push(`${s.width}×${s.height}`);
  // 出片的时长才是尺寸那一格的决定因素：帧数回秒摆出来（5s 比 121 帧好读）
  if (s.frames && s.fps) bits.push(`${secondsOfFrames(Number(s.frames), Number(s.fps))}s`);
  if (s.steps) bits.push(tf("{0} 步", s.steps));
  const loras = (s.loras || []).filter((l) => l && l.path).length;
  if (loras) bits.push(tf("{0} 颗 LoRA", loras));
  return bits.join(" · ");
}

export function seedSummary(seed: GenParamSeed | null | undefined): string {
  const s = seed || {};
  const key = seedKeySummary(s);
  return [s.family ? s.family : "", key].filter(Boolean).join(" · ");
}

/** 帧网格（manifest 的 frames_rule = "17n+5"）上列出的合法帧数：UI 只列合法值，不让人填错的。 */
export function frameGrid(rule: string, base: number, chunk: number, min: number, max: number): number[] {
  const hit = /(\d+)n\+(\d+)/.exec(rule || "");
  const step = hit ? Number(hit[1]) : chunk;
  const start = hit ? Number(hit[2]) : base;
  const out: number[] = [];
  for (let n = 1; n <= 40; n += 1) {
    const frames = start + step * n;
    if (frames > max) break;
    if (frames >= min) out.push(frames);
  }
  return out.length ? out : [min];
}

/** manifest 的 `families[].video_sampling` → 帧网格那一组数（读不到的格落出厂值 17n+5 / 22~362）。
 *  这一层认的是引擎 manifest 的形状，不认家族名 —— 家族换多少批，这里不跟着改。 */
export function frameGridOf(v: unknown = undefined): {
  rule: string; base: number; chunk: number; min: number; max: number; values: number[];
} {
  const s = (v && typeof v === "object" ? v : {}) as Record<string, unknown>;
  const base = Number(s.frames_base ?? 5);
  const chunk = Number(s.frames_chunk ?? 17);
  const min = Number(s.frames_min ?? 22);
  const max = Number(s.frames_max ?? 362);
  const rule = String(s.frames_rule ?? "17n+5");
  return { rule, base, chunk, min, max, values: frameGrid(rule, base, chunk, min, max) };
}

/** 秒数 → 家族帧网格上最接近的那一格（并列取小的：宁可短一档也不越过家族上限）。 */
export function framesForSeconds(sec: number, fps: number, grid: number[]): number {
  const target = sec * (fps > 0 ? fps : 24);
  return grid.reduce((best, f) => {
    const d = Math.abs(f - target);
    const bd = Math.abs(best - target);
    return d < bd || (d === bd && f < best) ? f : best;
  }, grid[0]);
}

/** 帧数 → 秒数（壳上铺秒数、悬浮里要写回这一发到底几秒）：一位小数，5.0 这种整档不铺零。 */
export function secondsOfFrames(frames: number, fps: number): string {
  const sec = Number(frames) / Math.max(1, Number(fps) || 24);
  return String(Math.round(sec * 10) / 10);
}

/** 家族声明 → 出片的默认时长档（源 canvas/gen-params.js 同一判法）：
 *  出厂帧数（frames_base）只说「家族从几帧起」，不是一句时长 —— 取秒数档里第一个
 *  算出来的帧数够得上出厂帧数的那一档，全部够不到就落最长的秒数档。 */
export function defaultDurationSec(v: unknown = {}, fps = 24): number {
  const grid = frameGridOf(v);
  const list = SECOND_CHOICES;
  const hit = list.find((sec) => framesForSeconds(sec, fps, grid.values) >= grid.base);
  return hit ?? list[list.length - 1];
}