/**
 * preload-gate.ts — 出图 / 出片页的静默预热门控（B5，ref: FreeVideo web/studio_warm.js +
 * image_view_warm.js，Apache-2.0）：用户意图（选家族 / DiT 文件 / DiT 档）即触发引擎预装载，
 * 把「首发生成要装载几十 GB 权重、空窗全由用户干等」那段挪到挑参数的时候。
 *
 * 纪律（与引擎 `submit_preload` 同源，api.py:338）：
 * - 预热走引擎作业通道（`kind="preload"`，与生成同一条串行队列、同一个 GPU session），
 *   不另开通道、不绕过 sharedManager；作业行在队列 / 监控页可见（/engine/jobs 认这个 kind）。
 * - **容量预判在预热这一头发**（2026-12-19 用户口径）：引擎侧 `budget_advisory` 只预估不拦
 *   （执法 = 运行期 `vram_oom`），门闸在发预热前先问宿主「本机跑得动吗」——
 *   `/studio/models/fit` = family_ram 预估 × sysinfo 读数 → 四态。判据是**池化**的
 *   （显存空闲 + 内存空闲 ≥ 文件总量 W）：有些家族可以部分 offload 到内存
 *   （`may_run_slower` 照发），池化不够才真装不下（`won't_fit` 不发）——发了只会撞
 *   运行期 OOM、挤占别的显存持有者（strata 一类 LLM）占着的卡。`unknown`（引擎没起 /
 *   读数读不出）= 不拦：机会性纪律，宁可多发一发，引擎串行队列与 vram_oom 还在兜底。
 * - 2s 节流 + 同参数不重发：键 = 家族 + DiT 档 + 点名角色权重 —— 决定「装载什么」的就这三样；
 *   尺寸 / 步数 / 种子不进键（PreloadRequest 明确不吃尺寸步数，schema.py:226，改它们不改权重，
 *   重发是纯噪音 —— 每发都是一个作业行）。
 * - 引擎没这条路由（404 / request_field_unknown 这类契约位）→ 本会话停发不再问。
 * - 预热失败静默：预热是机会性的（缺件 / 显存不够 / 家族不验收 = 这一发没预热上），
 *   不弹错不挡正事；失败分类在 `noteFailure`（路由缺失才停发，其余等下一次参数变化）。
 * - 日志：门闸这一侧记 devtools console 的 `[preload]` 行（发 / 容量跳过 / 失败三种，
 *   例行跳过不记）；宿主那一侧记诊断环（session/load 路由的 `preload submitted/rejected`，
 *   监控页日志面板可见）。两本账各记各的层，排查时对着看。
 */

import { errText } from "./engine-error";

/** 两发预热之间的最小间隔（毫秒）：挑参数连点几格不糊一队列。 */
export const PRELOAD_THROTTLE_MS = 2000;

/** 引擎没这条路由 / 不吃这套预装载契约：回这些码就本会话停发（重发也一样拒）。
 *  家族不验收（family_unsupported / quant_unsupported 那一族）不在此列 —— 那是这一发的失败，
 *  换个家族就该再试，停发的是「路由」不是「某一家」。 */
const STOP_CODES = new Set([
  "http_404", "route_not_found", "not_found", "request_field_unknown",
]);

/** 瞬态失败（引擎没起 / 装配中 / 转发不上）：解钉键位，下一次触发重试同一发 ——
 *  开机那几发预热撞上引擎装配是常事，解钉了才有「引擎就绪后第一次改参数就预热上」的机会。 */
const TRANSIENT_CODES = new Set([
  "engine_starting", "service_unreachable", "engine_unavailable",
]);

/** 门闸状态（页面 / 会话各一枚）：上一发的键 + 时刻 + 是否已停发。 */
export interface PreloadGate {
  /** 这一次参数变化发不发预热（发就把这一发记为已发）。 */
  take(key: string, now: number): boolean;
  /** 解钉键位（不消费）：显存预判跳过 / 瞬态失败后，同一参数下一次触发可再试。
   *  只清键不清时刻 —— 2s 节流照旧，跳过的触发不会变成读数风暴。 */
  release(key: string): void;
  /** 失败分类：路由缺失 → 本会话停发不再问；其余静默（机会性失败，等下一次参数变化）。 */
  noteFailure(exc: unknown): void;
  stopped(): boolean;
}

export function makePreloadGate(): PreloadGate {
  let lastKey = "";
  let lastAt = Number.NEGATIVE_INFINITY;
  let stoppedFlag = false;
  return {
    take(key: string, now: number): boolean {
      if (stoppedFlag) return false;
      const k = String(key ?? "");
      if (!k) return false;
      if (k === lastKey) return false;                      // 同参数不重发（本页会话内）
      if (now - lastAt < PRELOAD_THROTTLE_MS) return false; // 2s 节流
      lastKey = k;
      lastAt = now;
      return true;
    },
    release(key: string): void {
      if (String(key ?? "") === lastKey) lastKey = "";
    },
    noteFailure(exc: unknown): void {
      const e = (exc ?? {}) as { code?: unknown; httpStatus?: unknown };
      const code = String(e.code ?? "");
      const status = Number(e.httpStatus ?? 0);
      if (status === 404 || STOP_CODES.has(code)) {
        stoppedFlag = true;
        return;
      }
      if (status === 503 || TRANSIENT_CODES.has(code)) lastKey = "";
    },
    stopped(): boolean {
      return stoppedFlag;
    },
  };
}

/** 门闸键：家族 + DiT 档 + 点名角色权重三样（models 条目排序后拼接：同一份选择不同序 = 同一键）。 */
export function preloadKeyOf(payload: Record<string, unknown>): string {
  const family = String(payload?.family ?? "");
  if (!family) return "";
  const quant = String(payload?.quant ?? "");
  const models = (payload?.models ?? {}) as Record<string, unknown>;
  const pairs = Object.keys(models).sort()
    .map((k) => `${k}=${String(models[k] ?? "")}`);
  return `${family}|${quant}|${pairs.join(",")}`;
}

/** 预装载请求体：只吃引擎契约的三键（family / models / quant）—— PreloadRequest 对未知字段
 *  显式拒（request_field_unknown，schema.py:253），把生成请求体整包塞进去就是自找停发。
 *  回 null = 发不了（没家族；auto 家族要靠 models 反解，这里不猜）。 */
export function preloadPayloadOf(
  payload: Record<string, unknown>,
): { family: string; models: Record<string, unknown>; quant?: string } | null {
  const family = String(payload?.family ?? "");
  if (!family || family === "auto") return null;
  const models = (payload?.models ?? {}) as Record<string, unknown>;
  const out: { family: string; models: Record<string, unknown>; quant?: string } = { family, models };
  const quant = String(payload?.quant ?? "");
  if (quant) out.quant = quant;
  return out;
}

/** 容量预判放不放行（纯判据，Node 直测）：`/studio/models/fit` 四态里**只 `won't_fit` 拦**。
 *  - `fits`：池化进得下且显存也进得下 —— 发；
 *  - `may_run_slower`：显存进不下但池化进得下（部分 offload 到内存）—— 发（用户口径：有些可以部分 offload）；
 *  - `unknown`：引擎没起 / 家族认不出 / 读数读不出 —— 发（机会性纪律：明账不猜，也不拿猜拦预热）；
 *  - `won't_fit`：显存 + 内存池化都不够文件总量 W —— 不发（发了只会撞运行期 vram_oom）。 */
export function preloadVerdictAllows(verdict: string): boolean {
  return String(verdict ?? "") !== "won't_fit";
}

/** 预载账行（devtools console）：英文 ASCII 一条（控制台代码页纪律），`[preload]` 前缀好筛。
 *  只记三种：发、容量跳过、失败 —— 节流 / 去重 / 停发这类例行跳过不记（挑参数会刷屏）。
 *  宿主那半本账在诊断环（session/load 路由的 `preload submitted/rejected` 行，监控页可见）。 */
function logPreload(text: string): void {
  console.log(`[preload] ${text}`);
}

/** 发预热前问一发宿主「本机跑得动吗」：读数 / 引擎不在 = 不拦（回 true，机会性照发）。
 *  studio 走动态 import：纯判据（上面那枚）在 Node 里直测得起，这条桥不进静态导入图。 */
async function fitsForPreload(body: { family: string; models: Record<string, unknown>; quant?: string }): Promise<boolean> {
  try {
    const { studio } = await import("../engine");
    const dit = String(body.models?.dit ?? "");
    const fit = await studio.modelsFit({
      family: body.family, quant: body.quant || undefined, dit: dit || undefined,
    });
    const allow = preloadVerdictAllows(fit.verdict);
    if (!allow) {
      // 明账：预估量 × 两路读数 × 口径 —— 排查「这发怎么没预热」时这一行就够
      logPreload(`skip (won't_fit): family=${body.family} quant=${body.quant || ""} dit=${dit || ""} `
        + `need=${fit.need_mib ?? "n/a"}MiB vram_free=${fit.vram_free_mib ?? "n/a"}MiB `
        + `host_free=${fit.host_free_mib ?? "n/a"}MiB basis=${fit.basis}`);
    }
    return allow;
  } catch (exc) {
    logPreload(`fit check failed: ${errText(exc)} — not blocking (opportunistic)`);
    return true;   // 读数失败 = 不拦预热（宁多发一发，引擎 vram_oom 兜底还在）
  }
}

/** 出一发预热：门闸说了算；容量预判 `won't_fit` 不发（不消费键：显存 / 内存松出来后的
 *  下一次触发再查再发）；失败静默（noteFailure 分类，路由缺失才停发）。
 *  engine 走动态 import：本文件的纯判据在 Node 里直测得起（preload-gate.test.mjs 不碰 location）。 */
export async function warmPreload(
  gate: PreloadGate, chips: { payload: () => Record<string, unknown> },
): Promise<void> {
  if (gate.stopped()) return;
  const payload = chips.payload();
  const body = preloadPayloadOf(payload);
  if (!body) return;
  const key = preloadKeyOf(payload);
  if (!key || !gate.take(key, Date.now())) return;
  // 容量预判（2026-12-19 用户口径）：池化 (显存空闲 + 内存空闲) 不够 W = 不发 ——
  // 别拿预热去挤 strata 一类显存持有者占着的卡；跳过不消费键，下一次触发重查。
  if (!(await fitsForPreload(body))) {
    gate.release(key);
    return;
  }
  logPreload(`fire: family=${body.family} quant=${body.quant ?? ""} dit=${String(body.models?.dit ?? "")}`);
  try {
    const { engine } = await import("../engine");
    await engine.sessionLoad(body);
  } catch (exc) {
    // 静默是口径不是疏忽：预热本来就是机会性的（缺件 / 显存不够 / 引擎没起都不挡正事）。
    // 这里只分类不报错：路由缺失（404 / 契约位）折进停发，其余等下一次参数变化。
    logPreload(`fail: ${errText(exc)}`);
    gate.noteFailure(exc);
  }
}

/* ---------------- 会话级共用的那一枚 ----------------
 * 「本会话停发不再问」的口径落在应用会话上：出图页与出片页共用一枚门闸 ——
 * 同一个家族在一页预过，另一页不再问；路由缺失停发也停整个会话的预热。 */
let sharedGate: PreloadGate | null = null;

export function getPreloadGate(): PreloadGate {
  if (!sharedGate) sharedGate = makePreloadGate();
  return sharedGate;
}