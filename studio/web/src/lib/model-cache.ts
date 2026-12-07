/**
 * model-cache.ts — 模型库清单与 manifest 的**共用**缓存（M18）。
 *
 * 为什么要有这一份：`/studio/models` 一发 = 扫盘 + 逐发 header 家族判定 + 逐行规则合并
 * + 911 行 JSON（真机 `F:\models` 首扫三十多秒，见引擎 `docs/engine_api.md` 的 memo 一节）。
 * 原来吃它的人各扫各的：首页卡片弹窗每开一次扫一发、生成页/画布各扫一发、模型页再扫一发，
 * 而弹窗那一边还要等它到手才铺参数面板（家族格与步数格明明只吃 manifest）。
 *
 * 口径：
 * - 同一条请求在 TTL 内共用一发（in-flight 去重：并发开三颗弹窗只打一次后端）；
 * - `lite`（参数面板要的那一叠）与全量（模型页那一份）各占一格，互不顶掉；
 * - **写侧点名作废**：规则写入、清签名重扫、补齐落位、模型页手动刷新都调 `invalidateModelLibrary`，
 *   作废后连在飞的那一发结果也不落盘（`generation` 位）—— 不许"扫完把旧的写回来"；
 * - 读失败不缓存（引擎没起、目录没配 = 下一次重读，不缓存死）。
 *
 * 本件不 import `engine.ts` 的实现（只吃它的类型）：取数口默认走动态 import，
 * 注入过 `setModelCacheTransport` 就用注入的那一份（判据与不碰网络的测试都靠这一位）。
 */
import type { Manifest, ModelLibrary, ModelLibraryRow } from "../engine";

/** 与后端 `model_families.LISTING_TTL` 同一口气（30 秒）：两端各自到点就重扫。 */
export const MODEL_CACHE_TTL_MS = 30_000;

export type LibraryFetcher = (lite: boolean) => Promise<ModelLibrary>;
export type ManifestFetcher = () => Promise<Manifest>;

type Slot = { at: number; data: ModelLibrary };
type SlotKey = "lite" | "full";

const slots: Record<SlotKey, Slot | null> = { lite: null, full: null };
const inflight: Record<SlotKey, Promise<ModelLibrary> | null> = { lite: null, full: null };
let manifestInflight: Promise<Manifest | null> | null = null;
/** 作废代数：命中判定只认**同一代**写进来的结果（作废后在飞的那一发不许落盘）。 */
let generation = 0;

async function defaultLibrary(lite: boolean): Promise<ModelLibrary> {
  const { engine } = await import("../engine");
  return engine.modelsLibrary(lite);
}

async function defaultManifest(): Promise<Manifest> {
  const { engine } = await import("../engine");
  return engine.manifest();
}

let fetchLibrary: LibraryFetcher = defaultLibrary;
let fetchManifest: ManifestFetcher = defaultManifest;

/** 注入取数口（判据用）：给一半就只换一半，另一半照走 `engine.ts`。 */
export function setModelCacheTransport(o: { library?: LibraryFetcher; manifest?: ManifestFetcher }): void {
  if (o.library) fetchLibrary = o.library;
  if (o.manifest) fetchManifest = o.manifest;
  invalidateModelLibrary();
}

/** 写侧点名作废：规则落盘 / 清签名重扫 / 补齐落位 / 手动刷新都调这一发。 */
export function invalidateModelLibrary(): void {
  generation += 1;
  slots.lite = null;
  slots.full = null;
  inflight.lite = null;
  inflight.full = null;
  manifestInflight = null;
}

function keyOf(lite: boolean): SlotKey {
  return lite ? "lite" : "full";
}

/** 模型库清单（默认 lite）：TTL 内共用一发，并发共用同一发在飞的请求。 */
export function modelLibrary(lite = true): Promise<ModelLibrary> {
  const key = keyOf(lite);
  const slot = slots[key];
  if (slot && Date.now() - slot.at < MODEL_CACHE_TTL_MS) return Promise.resolve(slot.data);
  const pending = inflight[key];
  if (pending) return pending;
  const gen = generation;
  const job = fetchLibrary(lite).then((data) => {
    if (gen === generation) slots[key] = { at: Date.now(), data };
    return data;
  }).finally(() => {
    if (inflight[key] === job) inflight[key] = null;
  });
  inflight[key] = job;
  return job;
}

/** 参数面板与首页卡片弹窗要的那一叠行（读不到就给空表，不拿 null 去铺候选）。 */
export function libraryRows(lite = true): Promise<ModelLibraryRow[]> {
  return modelLibrary(lite).then((data) => data.models ?? []);
}

/** manifest 的一份在飞去重：引擎没起来的 null 不缓存死。 */
export function manifestOnce(): Promise<Manifest | null> {
  if (manifestInflight) return manifestInflight;
  const gen = generation;
  const job: Promise<Manifest | null> = Promise.resolve()
    .then(() => fetchManifest())
    .catch(() => null);
  manifestInflight = job;
  void job.then((m) => {
    if (m === null) {
      if (manifestInflight === job) manifestInflight = null;
      return;
    }
    if (gen !== generation && manifestInflight === job) manifestInflight = null;
  });
  return job;
}

/** 预热：引擎就绪后先把 manifest 与 lite 清单揽到手（首页卡片弹窗开局就有，不等那一发扫描）。 */
export function warmModelLibrary(): void {
  void manifestOnce();
  void libraryRows(true).catch(() => []);
}

/** 判据用的现况：格子里有没有货、多老（不暴露缓存本体）。 */
export function modelCacheStats(now = Date.now()): {
  lite: boolean; full: boolean; lite_age_ms: number | null; full_age_ms: number | null;
  inflight: { lite: boolean; full: boolean };
} {
  const one = (key: SlotKey) => (slots[key] ? Math.max(0, now - slots[key]!.at) : null);
  return {
    lite: slots.lite !== null,
    full: slots.full !== null,
    lite_age_ms: one("lite"),
    full_age_ms: one("full"),
    inflight: { lite: inflight.lite !== null, full: inflight.full !== null },
  };
}
