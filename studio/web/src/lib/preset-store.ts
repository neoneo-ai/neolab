/**
 * preset-store.ts — 生成页「我的预设」库（data/configs/gen_presets.json）的读侧与缓存。
 *
 * 与首页自建卡的预设（lib/home-preset.ts 读版式里那份）是两库：形状同（GenParamSeed 同形），
 * 存储与路由完全独立，UI 文案不混称。缓存口径照 home-preset：一次读取缓存一发
 * （chip 浮层每次打开重读也只打一发请求），保存 / 删除后本地广播 "neo:gen-presets" 作废；
 * 读不到（服务没起 / 老构建没这条路由）不缓存空表 —— 下一次开面板重读一遍。
 *
 * DOM-free：请求走注入的 api（views 交 engine.ts 的 studio 那一份），判据能在 Node 里跑。
 */
import type { GenPresetRow, GenPresetVerify } from "../engine";
import type { GenParamSeed } from "./gen-params";
import { presetSeedFits } from "./home-preset";

export interface GenPresetApi {
  genPresets(): Promise<{ presets: GenPresetRow[] }>;
  genPresetSave(payload: {
    name: string; page: "image" | "video"; seed: GenParamSeed;
    prompt?: string; verify?: GenPresetVerify;
  }): Promise<{ success: boolean; preset: GenPresetRow }>;
  genPresetDelete(id: string): Promise<{ success: boolean; ok: boolean }>;
}

let cache: Promise<GenPresetRow[]> | null = null;

/** 读整库（缓存一发）：坏条目 host 已整条丢；这一发读失败不把人钉在空表上。 */
export function readGenPresets(api: GenPresetApi): Promise<GenPresetRow[]> {
  if (!cache) {
    const inflight = api.genPresets()
      .then((res) => (Array.isArray(res?.presets) ? res.presets : []))
      .catch(() => {
        if (cache === inflight) cache = null;
        return [] as GenPresetRow[];
      });
    cache = inflight;
  }
  return cache;
}

/** 作废这一发缓存（保存 / 删除之后，或外部广播 "neo:gen-presets" 时）。 */
export function clearGenPresetCache(): void {
  cache = null;
}

/** 本页吃得下的那些行（page 对得上；家族闸另走 presetSeedFits，行级禁用页面自己判）。 */
export function presetsOfPage(rows: GenPresetRow[], page: "image" | "video"): GenPresetRow[] {
  return rows.filter((row) => row?.page === page);
}

/** 这一发钉的家族在不在这一页吃得下的那一叠里（与首页卡同一判据，lib/home-preset）。 */
export function genPresetFits(row: GenPresetRow, families: string[]): boolean {
  return presetSeedFits(row.seed, families);
}

/** 行摘要：名字自带关键信息（默认名 = 名片 + 码制 + 尺寸 + 步数 + 加速），不再拼 seedSummary ——
 *  拼了就是「Krea2 Turbo · krea2 · int8 · 8 步」里家族与码制说两遍。 */
export function presetRowOf(row: GenPresetRow): string {
  return row?.name ?? "";
}

/** 存一条：落盘 + 作废缓存 + 广播（同页 chip 浮层下一次打开就重读）。 */
export async function saveGenPreset(api: GenPresetApi, payload: Parameters<GenPresetApi["genPresetSave"]>[0]): Promise<GenPresetRow> {
  const res = await api.genPresetSave(payload);
  clearGenPresetCache();
  broadcastGenPresets();
  return res.preset;
}

/** 删一条：同上作废 + 广播；host 404 原样上屏（EngineError 由调用方 catch）。 */
export async function deleteGenPreset(api: GenPresetApi, id: string): Promise<void> {
  await api.genPresetDelete(id);
  clearGenPresetCache();
  broadcastGenPresets();
}

function broadcastGenPresets(): void {
  if (typeof window !== "undefined") window.dispatchEvent(new Event("neo:gen-presets"));
}

if (typeof window !== "undefined") {
  window.addEventListener("neo:gen-presets", () => clearGenPresetCache());
}