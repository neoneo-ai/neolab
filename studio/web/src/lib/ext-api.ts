/**
 * ext-api.ts — `window.__NEO_EXT__`：扩展页能摸到的宿主 API 面。
 *
 * 扩展不 import studio 内部 —— 只摸这一份 window 对象（version "1" 握手，
 * 宿主侧 manifest.api 不匹配的扩展在加载层就显式拒，页这边不再二验）。
 * 类型声明在扩展仓库 vendored 一份（ext-api.d.ts），两边按同一份契约走。
 */
import { assetUrl, engine } from "../engine";
import { el, toast } from "../ui";
import { addI18n, t, tf } from "./i18n";
import { icon, setIconLabel } from "./icons";
import { createLibraryModal } from "./lib-modal";
import { onPageLeave } from "../composer";
import { handoffClear, handoffPeek, handoffSet, handoffTake } from "./handoff-bus";

export const EXT_API_VERSION = "1";

export interface NeoExtApi {
  version: string;
  el: typeof el;
  toast: typeof toast;
  t: typeof t;
  tf: typeof tf;
  engine: typeof engine;
  /** 素材直链（与内置图位同一口径）：坐标先归一成媒体 id 再走这一口。 */
  assetUrl: typeof assetUrl;
  onPageLeave: typeof onPageLeave;
  icon: typeof icon;
  setIconLabel: typeof setIconLabel;
  createLibraryModal: typeof createLibraryModal;
  /** 命名槽交接总线：扩展写槽 "pose" 与 studio 薄壳同形载荷（edit.ts 消费不动）。 */
  handoff: {
    set(slot: string, payload: unknown): unknown;
    take(slot: string): unknown;
    peek(slot: string): unknown;
    clear(slot: string): void;
  };
  /** EN 覆盖登记：中文 key → English；缺译回落中文的口径不变。 */
  i18n: { add(dict: Record<string, string>): void };
}

export function installExtApi(): NeoExtApi {
  const api: NeoExtApi = {
    version: EXT_API_VERSION,
    el,
    toast,
    t,
    tf,
    engine,
    assetUrl,
    onPageLeave,
    icon,
    setIconLabel,
    createLibraryModal,
    handoff: { set: handoffSet, take: handoffTake, peek: handoffPeek, clear: handoffClear },
    i18n: { add: addI18n },
  };
  (window as unknown as { __NEO_EXT__?: NeoExtApi }).__NEO_EXT__ = api;
  return api;
}