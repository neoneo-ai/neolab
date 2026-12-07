/**
 * home-preset.ts — 首页自建卡的参数预设：按卡 id 从版式里读那一发（纯逻辑 + 注入的 api）。
 *
 * 预设**不是一枚应用**，它是首页卡片的一份配置：本体只存在 data/configs/home_layout.json 的
 * `custom[].preset`（形状门在 app/neostudio/home_layout.py 的 `_preset()`）。首页卡点开就是
 * `#/<页>?preset=<卡 id>`——深链只带 id，一发参数不抄进地址栏，生成页现读这一份钉进参数面板。
 *
 * 一次读取缓存一发（首页点多张卡、两页各读一次版式是白跑）；版式落盘广播 "neo:home-layout" 就作废。
 * 读不到（服务没起、老构建没这条路由）不缓存空表：下一次开页重读一遍。
 *
 * DOM-free：请求走注入的 api（views 交 engine.ts 的 studio 那一份），判据能在 Node 里跑。
 */
import { normalizeLayout } from "./home-layout";
import type { HomeLayoutApi } from "./home-layout";
import type { GenParamSeed } from "./gen-params";
import { familyShortName } from "./gen-params";
import type { Manifest } from "../engine";

/** 一张自建卡里的预设（生成页要的那几件都在这一份里）。 */
export interface CardPreset {
  id: string;
  title: string;
  page: "image" | "video";
  seed: GenParamSeed;
  prompt: string;
}

let cache: Promise<CardPreset[]> | null = null;

function toRows(raw: unknown): CardPreset[] {
  return normalizeLayout(raw).custom
    .filter((card) => card.target === "preset" && card.preset)
    .map((card) => ({
      id: card.id,
      title: card.title,
      page: (card.preset?.page === "video" ? "video" : "image") as CardPreset["page"],
      seed: card.preset?.seed ?? {},
      prompt: card.preset?.prompt ?? "",
    }));
}

function readPresets(api: HomeLayoutApi): Promise<CardPreset[]> {
  if (!cache) {
    const inflight = api.homeLayout()
      .then(toRows)
      .catch(() => {
        // 读不到不把人永久钉在空表上：撤掉这一发，下一次开页重读
        if (cache === inflight) cache = null;
        return [] as CardPreset[];
      });
    cache = inflight;
  }
  return cache;
}

/** 按卡 id 读那一发：落点页对不上就当没有（出图页的预设不吃出片页的深链）。
 *  卡被删了、被移出首页了、预设被后端那道门丢下了——全落回 null，页面按出厂档铺，不空屏。 */
export async function readPreset(
  api: HomeLayoutApi,
  id: string,
  page: "image" | "video",
): Promise<CardPreset | null> {
  const want = String(id || "").trim();
  if (!want) return null;
  const rows = await readPresets(api);
  const hit = rows.find((row) => row.id === want);
  return hit && hit.page === page ? hit : null;
}

/** 这一发预设钉的家族在不在这一页吃得下的那一叠里：不在就不铺——拿 A 家的签名去喂 B 家
 *  是内核显式拒的（family_not_for_page），宁落出厂档。没有 family 的预设（只有权重 / LoRA）吃得下。 */
export function presetSeedFits(seed: GenParamSeed | null | undefined, families: string[]): boolean {
  const fam = String(seed?.family ?? "");
  return !fam || families.includes(fam);
}

/** 版式落盘之后作废这一发缓存（首页广播 "neo:home-layout" 时自动跑，宿主不用接）。 */
export function clearPresetCache(): void {
  cache = null;
}

/* ---------- 家族名片（卡面要说「钉的是哪一家」，不是内核签名） ----------
 *  预设卡上钉的是家族 id（flux2-32b-krea-k2 —— 落进请求体的就是这一发，卡面不能改它），
 *  人在卡面上要读的是 manifest 的 display（Flux2 32B Krea）。读不到（引擎没起 / 装配没完）
 *  就落 id：卡面不能因为读不到名片就空一格，id 也比空白强。 */
let familyNames: Record<string, string> = {};
let namesInflight: Promise<void> | null = null;

/** 拿到家族表就灌一次名片（首页卡片弹窗里的 manifestOnce 已经读到的那一份，交这里一份不请求第二次）。 */
export function setFamilyNames(manifest: Manifest | null | undefined): void {
  const map: Record<string, string> = {};
  for (const [id, spec] of Object.entries(manifest?.families || {})) {
    // 名片吃家族名（解剖学括号统一去掉，见 lib/gen-params.ts 的 familyShortName）：
    // 卡面那一格要与生成页下拉、模型库同一张脸，两处一名就是「家族名不统一」
    const display = familyShortName(spec?.display) || familyShortName(id) || id;
    if (display) map[id] = display;
  }
  if (Object.keys(map).length) familyNames = map;
}

/** 一枚家族 id 的名片（认不出就落 id —— 空字符串不许，卡面那一格就没了）。 */
export function familyDisplay(fam: string): string {
  const id = String(fam || "");
  return familyNames[id] || id;
}

/** 读一次家族表铺名片（首页渲染时就发，不挡首页出画）：读到了重画一次卡面，读不到不缓存死。 */
export function loadFamilyNames(api: { manifest(): Promise<Manifest> }): Promise<void> {
  if (Object.keys(familyNames).length) return Promise.resolve();
  if (!namesInflight) {
    const inflight = api.manifest()
      .then((m) => { setFamilyNames(m); namesInflight = null; })
      .catch(() => { if (namesInflight === inflight) namesInflight = null; });
    namesInflight = inflight;
  }
  return namesInflight;
}

if (typeof window !== "undefined") {
  window.addEventListener("neo:home-layout", () => clearPresetCache());
}