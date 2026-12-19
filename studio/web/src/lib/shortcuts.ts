/**
 * shortcuts.ts — 全局快捷键 / 命令注册表（B2，ref: FreeVideo web/shortcuts.js，Apache-2.0）。
 *
 * 一张表喂两个消费者：命令面板（lib/palette.ts，Ctrl+K）与快捷键表（?）。页面登记自己的动作
 * （生成 / 取消 / 停止全部），壳登记全局动作（打开队列、g 前缀跳页）——「能做什么」一处定，
 * 不在面板与快捷键表里各列一份。
 *
 * 键位词表：单键（"?"）、修饰组合（"ctrl+k"；"mod" = win/linux 的 ctrl / mac 的 cmd）、
 * 序列（"g h" = 先 g 后 h，窗口内）。裸键落进输入框不触发（打字 g 不开面板），修饰组合照触发。
 *
 * 纯逻辑（注册 / 替换、组合匹配、序列状态机）全在文件前半，Node 可直测
 * （tests/js/shortcuts.test.mjs）；DOM 接线在文件尾（installGlobalShortcuts）。
 */

export interface CommandDef {
  /** 唯一 id：重复登记即替换（页面重渲染不叠两条）。 */
  id: string;
  /** 显示文案（面板行 / 快捷键表行）。 */
  title: string;
  /** 归属页："" = 全局（面板里常驻）；页 id = 只在那一页的面板里出。 */
  page?: string;
  /** 快捷键组合（可空）："ctrl+k" / "?" / "g h"（空格 = 序列）。 */
  keys?: string;
  /** 只供键落与快捷键表、不进命令面板（g 前缀跳页这类：面板里的页面跳转由
   *  STUDIO_APPS 派生，同一目的地不再摆两行）。 */
  noPalette?: boolean;
  run: () => void;
}

export interface ShortcutRegistry {
  /** 登记（同 id 替换）：畸形条目（没 id / 没 run）直接丢，不炸表。 */
  register(defs: CommandDef[]): void;
  list(): CommandDef[];
  get(id: string): CommandDef | undefined;
  clear(): void;
}

export function makeShortcutRegistry(): ShortcutRegistry {
  const byId = new Map<string, CommandDef>();
  return {
    register(defs: CommandDef[]): void {
      for (const def of Array.isArray(defs) ? defs : []) {
        if (!def || !def.id || typeof def.run !== "function") continue;
        byId.set(def.id, { ...def, page: String(def.page ?? "") });
      }
    },
    list(): CommandDef[] {
      return [...byId.values()];
    },
    get(id: string): CommandDef | undefined {
      return byId.get(id);
    },
    clear(): void {
      byId.clear();
    },
  };
}

/** 模块级单例：页面与壳登记进同一份（页面重渲染同 id 替换，不叠）。 */
export const shortcuts = makeShortcutRegistry();

/* ---------------- 纯逻辑：组合匹配 + 序列状态机 ---------------- */

export interface KeyEventLike {
  key: string;
  ctrlKey?: boolean;
  metaKey?: boolean;
  altKey?: boolean;
  shiftKey?: boolean;
}

/** 单键组合匹配："ctrl+k" 要 ctrl（或 cmd）+ k；"ctrl+shift+p" 要两枚修饰。
 *  ctrl / alt 严格对账（没声明的修饰按下了就不算命中 —— 裸 "k" 不吃 ctrl+k）；
 *  shift 只要求「声明了就得按」，不拦「多按了」（"?" 物理上就是 shift+/，
 *  要求 shift 精确对账反而把字面键堵死）。序列（含空格）不走这里 —— 状态机管。 */
export function matchesCombo(combo: string, evt: KeyEventLike): boolean {
  const parts = String(combo ?? "").toLowerCase().split("+").filter(Boolean);
  if (!parts.length) return false;
  const key = parts[parts.length - 1];
  if (key.includes(" ")) return false;
  const mods = new Set(parts.slice(0, -1));
  if (String(evt.key ?? "").toLowerCase() !== key) return false;
  const wantCtrl = mods.has("ctrl") || mods.has("mod");
  if (wantCtrl !== !!(evt.ctrlKey || evt.metaKey)) return false;
  if (mods.has("alt") !== !!evt.altKey) return false;
  if (mods.has("shift") && !evt.shiftKey) return false;
  return true;
}

export interface SeqState {
  /** 已经吃下的键（首键在前）：多条序列共享首键（"g h" / "g i"）时，
   *  状态不绑死某一条 —— 每一发拿它对所有序列做前缀对账。 */
  keys: string[];
  at: number;
}

export type SeqResult =
  | { action: "idle" }
  | { action: "start"; combo: string; state: SeqState }
  | { action: "continue"; state: SeqState }
  | { action: "hit"; combo: string };

/** 序列键状态机（纯函数：无 DOM 无定时器，时刻由调用方给）：逐键喂。
 *  某序列的首键 = start；后续键对所有序列做前缀对账 —— 对到末位 = hit 那一串，
 *  还有得长的 = continue；全对不上或超窗（windowMs）= idle（调用方把状态清掉）。
 *  hit 优先于 continue：短序列恰好是长序列的前缀时，先收短的那条（词表里别这么摆）。 */
export function seqStep(
  state: SeqState | null, key: string, combos: string[], now: number, windowMs: number,
): SeqResult {
  const k = String(key ?? "").toLowerCase();
  if (state && now - state.at > windowMs) state = null;
  const tables = (Array.isArray(combos) ? combos : [])
    .map((c) => String(c ?? "").split(" ").filter(Boolean))
    .filter((steps) => steps.length >= 2);
  if (!state) {
    for (const steps of tables) {
      if (steps[0] === k) {
        return { action: "start", combo: steps.join(" "), state: { keys: [k], at: now } };
      }
    }
    return { action: "idle" };
  }
  const keys = [...state.keys, k];
  let viable: string[] | null = null;
  for (const steps of tables) {
    let ok = true;
    for (let i = 0; i < keys.length; i += 1) {
      if (steps[i] !== keys[i]) { ok = false; break; }
    }
    if (!ok) continue;
    if (keys.length === steps.length) return { action: "hit", combo: steps.join(" ") };
    if (!viable) viable = steps;
  }
  if (viable) return { action: "continue", state: { keys, at: now } };
  return { action: "idle" };
}

/* ---------------- DOM 接线：全局键落 ---------------- */

/** 序列键的窗口（毫秒）：g 落了 1.2s 内没接第二键就作废。 */
export const SEQ_WINDOW_MS = 1200;

/** 全局键落（壳里装一次）：注册表里带 keys 的命令逐条对账 —— 修饰组合在输入框里也触发，
 *  裸键与序列只在输入框外触发（打字 g 不开面板、不打断提示词）。回卸载函数。 */
export function installGlobalShortcuts(reg: ShortcutRegistry): () => void {
  let state: SeqState | null = null;
  const onKey = (e: KeyboardEvent) => {
    const target = e.target as HTMLElement | null;
    const typing = !!target && (target.tagName === "INPUT" || target.tagName === "TEXTAREA"
      || target.tagName === "SELECT" || target.isContentEditable === true);
    const modded = !!(e.ctrlKey || e.metaKey || e.altKey);
    // 1) 单键组合：声明了修饰的照触发；裸键只在输入框外
    for (const def of reg.list()) {
      const keys = String(def.keys ?? "");
      if (!keys || keys.includes(" ")) continue;
      if (!matchesCombo(keys, e)) continue;
      if (!keys.includes("+") && typing) continue;
      e.preventDefault();
      def.run();
      return;
    }
    // 2) 序列键：裸键专属（输入框内与带修饰的都不吃）
    if (typing || modded) { state = null; return; }
    const seqs = reg.list()
      .map((d) => String(d.keys ?? ""))
      .filter((k) => k.includes(" "));
    const r = seqStep(state, e.key, seqs, Date.now(), SEQ_WINDOW_MS);
    state = r.action === "start" || r.action === "continue" ? r.state : null;
    if (r.action === "hit") {
      const def = reg.list().find((d) => String(d.keys ?? "") === r.combo);
      if (def) {
        e.preventDefault();
        def.run();
      }
    }
  };
  window.addEventListener("keydown", onKey);
  return () => window.removeEventListener("keydown", onKey);
}