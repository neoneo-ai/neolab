/**
 * gen-memory.ts — 生成页「最近用过的家族与参数」（出图页 / 出片页各一份，本机存储）。
 *
 * 形状就是 `GenParamSeed`（画布节点 metadata.params、首页参数预设、这一份三处同一形状）：
 * 只收白名单里的键 —— 多收一键就是往请求体里塞一颗内核不认的键（`schema.py` 未知字段直接拒）。
 *
 * 存的是**上一发用过的参数**，不是草稿：家族 / DiT 档 / 采样核这些一格要挑好几秒，
 * 重开页面落回出厂档 = 每次都要重挑一遍。首页预设深链（`?preset=`）是显式意图，优先于这一份。
 *
 * 存储口可注入（页面吃 localStorage，判据吃一份内存表）：隐私模式下 localStorage 直接抛，
 * 读不到就当没有 —— 参数照出厂档铺，比编一发假的强。
 */
import type { GenParamSeed } from "./gen-params";
import { presetSeedFits } from "./home-preset";

export type GenMemoryKind = "image" | "video";

/** 落点页各占一格：出图页这一发不能顶掉出片页那一发（两页的档不是一回事） */
export const GEN_MEMORY_KEY = "neo_studio_gen";

/** 攒一攒再写：参数面板里每一格 input 都回灌一次（composer.onChanged），
 *  逐键直写 localStorage 就是在负向提示框里打字也落盘。提交那一发走 flushGenMemory 立刻写。 */
export const GEN_MEMORY_COALESCE_MS = 400;

/** 白名单 = `GenParamSeed` 的键集（键名逐字照引擎请求契约） */
const SEED_KEYS = [
  "family", "models", "loras", "width", "height", "steps", "cfg", "seed", "shift",
  "sampler", "scheduler", "attn", "quant", "negative",
  "fps", "frames", "duration", "tae", "upscale", "audio", "keyframe_noise", "two_pass", "plato_key",
  "step_cache", "step_cache_threshold", "provider", "preset",
] as const;

export interface GenStore {
  getItem(key: string): string | null;
  setItem(key: string, value: string): void;
  removeItem(key: string): void;
}

let injected: GenStore | null = null;

/** 存储口（判据注入内存表；页面不接就是 localStorage）。 */
export function setGenStore(store: GenStore | null): void {
  injected = store;
}

function currentStore(): GenStore | null {
  if (injected) return injected;
  // 只认浏览器 / jsdom 那一侧的存储：Node 里不摸 globalThis.localStorage（Node 22+ 那是一枚会报警的 getter）
  if (typeof window === "undefined") return null;
  try {
    return window.localStorage || null;
  } catch {
    return null;   // 隐私模式下摸 localStorage 直接抛
  }
}

export function genMemoryKey(kind: GenMemoryKind): string {
  return `${GEN_MEMORY_KEY}.${kind === "video" ? "video" : "image"}`;
}

function num(v: unknown): number | undefined {
  const n = Number(v);
  return Number.isFinite(n) ? n : undefined;
}

/** 白名单收干净：认不出的键整颗丢，数值认不出就丢这一格（脏档落出厂比落 NaN 强） */
export function sanitizeGenSeed(raw: unknown): GenParamSeed {
  const src = (raw && typeof raw === "object" ? raw : {}) as Record<string, unknown>;
  const out: GenParamSeed = {};
  for (const key of SEED_KEYS) {
    const v = src[key];
    if (v === undefined || v === null) continue;
    if (key === "family" || key === "sampler" || key === "scheduler" || key === "attn" || key === "quant" || key === "step_cache" || key === "provider" || key === "preset") {
      const s = String(v);
      if (s) (out as Record<string, unknown>)[key] = s;
      continue;
    }
    if (key === "negative") { out.negative = String(v); continue; }
    if (key === "plato_key") { out.plato_key = String(v); continue; }
    if (key === "tae" || key === "audio") {
      if (typeof v === "boolean") (out as Record<string, unknown>)[key] = v;
      continue;
    }
    if (key === "models") {
      const m = (v && typeof v === "object" ? v : {}) as Record<string, unknown>;
      const clean: Record<string, string> = {};
      for (const [role, path] of Object.entries(m)) if (String(path ?? "")) clean[role] = String(path);
      if (Object.keys(clean).length) out.models = clean;
      continue;
    }
    if (key === "loras") {
      const rows = Array.isArray(v) ? v : [];
      const clean = rows
        .map((r) => {
          const o = (r && typeof r === "object" ? r : {}) as Record<string, unknown>;
          const path = String(o.path ?? "");
          const strength = num(o.strength);
          return path ? { path, strength: strength === undefined ? 1 : strength } : null;
        })
        .filter((r): r is { path: string; strength: number } => r !== null);
      if (clean.length) out.loras = clean;
      continue;
    }
    const n = num(v);
    if (n !== undefined) (out as Record<string, unknown>)[key] = n;
  }
  return out;
}

/** 引擎请求契约（出处信封里的 `request`）→ 这一侧的参数表：白名单过一遍 `sanitizeGenSeed`
 *  （认不出的键整颗丢 —— refs/first_frame 这些素材位与 residency/out_prefix 这些政策位
 *  本来就不在 `GenParamSeed` 里，钉不进面板，落家族出厂档），再补两处口径差：
 *  契约的 LoRA 键叫 `lora`（这一侧叫 `loras`）；`family="auto"` = 生成时那发的真实家族
 *  由引擎解析，种子不钉（页面保持当前家族，认不出的家族名钉进去也是内核显式拒）。 */
export function requestToSeed(request: unknown): GenParamSeed {
  const raw = (request && typeof request === "object" ? request : {}) as Record<string, unknown>;
  const seed = sanitizeGenSeed(raw);
  const lora = Array.isArray(raw.lora) ? raw.lora : null;
  if (lora && !seed.loras) {
    seed.loras = sanitizeGenSeed({ loras: lora }).loras;
  }
  if (seed.family === "auto") delete seed.family;
  return seed;
}

/** 这一页最近用过的家族与参数：读不到（没存过 / 存坏了 / 没有存储口）给 null，页面照出厂档铺。
 *  家族不在这一页吃得下的那一叠里（引擎换了家族表、这家没验收 t2i）就整发不铺 ——
 *  拿 A 家的档去喂 B 家是内核显式拒的（family_not_for_page），宁落出厂档。 */
export function readGenMemory(kind: GenMemoryKind, families?: string[]): GenParamSeed | null {
  const store = currentStore();
  if (!store) return null;
  let raw: unknown = null;
  try {
    raw = JSON.parse(store.getItem(genMemoryKey(kind)) || "null");
  } catch {
    return null;   // 存坏了当没存过
  }
  const seed = sanitizeGenSeed(raw);
  if (!Object.keys(seed).length) return null;
  if (families && !presetSeedFits(seed, families)) return null;
  return seed;
}

/** 在飞的攒档计时（每一页一格）：提交那一发要撤掉它，否则旧计时会把提交的那一份顶掉 */
const pendingTimers = new Map<GenMemoryKind, number>();

/** 交一份现值进档（参数面板任何一格动了都算）：攒 GEN_MEMORY_COALESCE_MS 再落盘。
 *  空的一发不覆盖旧档 —— 面板刚铺出厂档就把「出厂档」写进档里，等于把上一发抹了。 */
export function rememberGenMemory(kind: GenMemoryKind, seed: GenParamSeed | null | undefined): void {
  const clean = sanitizeGenSeed(seed);
  if (!Object.keys(clean).length) return;
  const hit = pendingTimers.get(kind);
  if (hit !== undefined) clearTimeout(hit);
  pendingTimers.set(kind, setTimeout(() => {
    pendingTimers.delete(kind);
    writeGenMemory(kind, clean);
  }, GEN_MEMORY_COALESCE_MS) as unknown as number);
}

/** 立刻落盘（提交那一发用的就是这一份参数，不能等攒档）：顺手撤掉在飞的那一发计时。 */
export function flushGenMemory(kind: GenMemoryKind, seed?: GenParamSeed | null): boolean {
  const hit = pendingTimers.get(kind);
  if (hit !== undefined) {
    clearTimeout(hit);
    pendingTimers.delete(kind);
  }
  const clean = sanitizeGenSeed(seed);
  if (!Object.keys(clean).length) return false;
  return writeGenMemory(kind, clean);
}

function writeGenMemory(kind: GenMemoryKind, clean: GenParamSeed): boolean {
  const store = currentStore();
  if (!store) return false;
  try {
    store.setItem(genMemoryKey(kind), JSON.stringify(clean));
  } catch {
    return false;   // 写不进（隐私模式 / 配额满）不影响用
  }
  return true;
}

/** 清掉这一页的档（设置页 / 调试用；页面自己不清 —— 档就是「上次那一发」） */
export function clearGenMemory(kind: GenMemoryKind): void {
  const store = currentStore();
  if (!store) return;
  try {
    store.removeItem(genMemoryKey(kind));
  } catch {
    /* 写不进也清不掉，无所谓 */
  }
}
