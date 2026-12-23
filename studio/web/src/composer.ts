/** 生成页共用骨架：整页舞台 + 钉在页底的浮动胶囊输入卡。
 *
 *  版式照原桌面端出视频页 / 绘画页那副聊天框（.ns-video-dock + .neo-gallery-gm-composer 那一套）：
 *  结果在舞台里滚，输入卡居中贴页底（980px 上限），状态行空着整条收起，
 *  起手提示盖在舞台正中、出第一发之后淡出。类名沿用参考端 ns-* 族，两端并排看是同一副骨架。
 *  只吃 styles.css 的 --ns-* token，不写死色值。
 */
import { EngineError, studio, type Caps, type Manifest, type ModelLibraryRow, type ModelRow, type RoleSpecInfo } from "./engine";
import { libraryRows } from "./lib/model-cache";
import { defaultQuantOf, familyMatch, inLoraScope, loraCandidates, loraFamilySet, componentCandidates, quantStageOfRow, sizeText } from "./lib/models-view";
import { GEN_PRESETS, presetPanelShows, resolveRoleModel, presetOptionOf, presetSteps, platoCandidate, type PresetFamilyInfo } from "./lib/gen-presets";
import { button, buildListBody, clear, el, enhanceSelectPopover, fitSelectWidth, modal, numberInput, select, textarea, toast } from "./ui";
import {
  GEN_KIND_DEFAULTS, IMAGE_SIZE_CHOICES, QUANT_LABEL, ATTN_LABEL, STEP_CACHE_LABEL, SECOND_CHOICES, VIDEO_SIZE_CHOICES, defaultDurationSec,
  frameGridOf, framesForSeconds, rollSeed, secondsOfFrames, type GenParamSeed,
} from "./lib/gen-params";
import { t, tf } from "./lib/i18n";
import { errText } from "./lib/engine-error";
import { icon, setIcon } from "./lib/icons";
import { llmEnabled } from "./lib/llm-view";

/** 页面离场时摘 document 级监听：路由重建页面不会把监听一次次堆在 document 上。 */
export function onPageLeave(fn: () => void): void {
  window.addEventListener("neo:page-leave", fn, { once: true });
}

/** 引擎错误码原样上屏：码与文案同框，不翻译成「生成失败」。 */
/* errText 的真身在 lib/engine-error.ts（鸭舌折 EngineError 形状，纯判据 lib 也吃得上）——
   这里转出去：出图 / 出片 / 改图 / 队列各页的 `from "../composer"` 导入不动。 */
export { errText };

export function errToast(exc: unknown): void {
  toast(errText(exc));
}

/** LLM 链的入口胶囊（M11）：闸门只认 `/studio/caps` 的 `features.llm` —— 没密钥时这颗钮根本不出现，
 *  比「按下去吃一个 409」诚实。后端同一处挡（`llm_key_missing`），两端挡的是同一件事。
 *  `run` 里自己决定把结果写去哪（提示词框 / 别的槽位）；忙时胶囊改名并禁用，失败原样上屏。 */
export function llmChip(o: {
  label: string;
  title: string;
  run: () => Promise<void>;
}): HTMLElement {
  const label = el("span", { class: "ns-chip-label", text: o.label });
  const btn = el("button", {
    class: "ns-chip ns-chip-btn ns-chip-llm",
    attrs: { type: "button", title: o.title, hidden: "true" },
  }, [label]) as HTMLButtonElement;
  btn.addEventListener("click", () => void go());
  studio.caps()
    .then((caps: Caps) => { btn.hidden = !llmEnabled(caps); })
    .catch(() => { btn.hidden = true; });

  async function go(): Promise<void> {
    btn.disabled = true;
    label.textContent = t("处理中…");
    try {
      await o.run();
    } catch (exc) {
      toast(errText(exc));
    } finally {
      btn.disabled = false;
      label.textContent = o.label;
    }
  }
  return btn;
}

/** chip 行的一枚图标小钮：一个动作的入口该是这么一枚小钮（图标 + 悬浮说明），不该占一颗胶囊。
 *  忙时禁用，失败原样上屏。`llmGate` 打开时吃 `/studio/caps` 闸门（闸门关着收起）——
 *  只有真要调模型的动作用它，「存为提示词」这类本地动作不该被 LLM 闸门收起。 */
export function chipIconBtn(o: {
  icon: string;
  title: string;
  run: () => Promise<void> | void;
  llmGate?: boolean;
}): HTMLButtonElement {
  const btn = el("button", {
    class: "ns-chip-part ns-chip-part-icon",
    attrs: { type: "button", title: o.title },
  }) as HTMLButtonElement;
  setIcon(btn, o.icon, 12);
  btn.addEventListener("click", () => void go());
  if (o.llmGate) {
    studio.caps()
      .then((caps: Caps) => { btn.hidden = !llmEnabled(caps); })
      .catch(() => { btn.hidden = true; });
  }

  async function go(): Promise<void> {
    btn.disabled = true;
    try {
      await o.run();
    } catch (exc) {
      toast(errText(exc));
    } finally {
      btn.disabled = false;
    }
  }
  return btn;
}

export type ChipGroupPart = {
  icon: string;
  title: string;
  run: () => Promise<void> | void;
  llmGate?: boolean;
};

/** 一体胶囊：一颗文字入口 + 若干枚图标小钮共用一副胶囊壳（`chipIconBtn` 造的件）。
 *  「提示词 / 骰子抽一条 / 存为提示词」原本三颗胶囊并排 —— 三个入口在 chip 行里抢位置，
 *  看着像三件事，其实是一件事（这一发的提示词从哪来、往哪去）。收成一副壳里的一体件。 */
export function chipGroup(o: {
  label: string;
  title: string;
  onLabel: () => void;
  parts: ChipGroupPart[];
}): HTMLElement {
  const head = el("button", {
    class: "ns-chip-part ns-chip-part-label",
    attrs: { type: "button", title: o.title },
  }, [el("span", { class: "ns-chip-label", text: o.label })]) as HTMLButtonElement;
  head.addEventListener("click", () => void o.onLabel());
  return el("div", { class: "ns-chip ns-chip-group" }, [head, ...o.parts.map(chipIconBtn)]);
}

export type SlotItem = {
  path: string; name: string; url: string; kind: "image" | "video" | "audio";
  /** 后端坐标（`input/x.png` / `output/…` / `d-…/…` 这一族）：素材库取用来的行带着，
   *  本机挑进来的文件没有。`path` 是磁盘绝对路径 —— 要把素材写进文件页面的（画布）
   *  认这一条 `id`，落 `path` 等于把这台机器的目录写进文件，换机器就是破图。 */
  id?: string;
  /** 后端探测到的像素：素材库取用的行带着，本地挑进来的文件为 0。 */
  w?: number; h?: number;
};

/** 素材库取用器：由 views/assets 在启动时注册一次（挑素材浮层与 take 那一串都在那边）。
 *  注册不上就是「素材库」入口按下去没反应 —— 不静默吞，直接上屏。 */
export type MaterialPicker = (o: {
  accept: "image" | "video" | "audio";
  label: string;
  max: number;
  multiple: boolean;
}) => Promise<SlotItem[]>;

let materialPicker: MaterialPicker | null = null;

export function setMaterialPicker(fn: MaterialPicker): void {
  materialPicker = fn;
}

/** 输入卡上的「素材库」入口：开挑素材浮层，选中的文件由后端 take 进输入根后交回。 */
export async function pickFromLibrary(o: {
  kind: "image" | "video" | "audio";
  label: string;
  max?: number;
  multiple?: boolean;
}): Promise<SlotItem[]> {
  if (!materialPicker) {
    toast(t("素材库还没就位：这一发挑不了现成素材"));
    return [];
  }
  return materialPicker({
    accept: o.kind,
    label: o.label,
    max: o.max ?? 1,
    multiple: !!o.multiple,
  });
}

export interface GenPage {
  root: HTMLElement;
  stage: HTMLElement;
  deck: HTMLElement;
  chips: HTMLElement;
  head: HTMLElement;
  /** 结果条：出图 / 出片之后钉在结果最上沿。结果动作（批量「摆到画布」）钉在这里，
   *  不塞进输入框的 chip 行 —— 输入框那一行是写提示词与选模型的地方。 */
  resultsBar: HTMLElement;
  prompt: HTMLTextAreaElement;
  run: HTMLButtonElement;
  cancel: HTMLButtonElement;
  setStatus(text: string): void;
  setProgress(ratio: number | null): void;
  beginRun(label: string): void;
  endRun(): void;
  addResult(node: Node): void;
  showErr(code: string, message: string): void;
}

export function genPage(o: {
  title: string;
  sub: string;
  placeholder: string;
  runLabel?: string;
}): GenPage {
  const status = el("div", { class: "ns-gen-status" });
  const bar = el("div", { class: "ns-gen-progress" }, [el("div")]);
  const head = el("div", { class: "ns-gen-head" }, [status, bar]);

  const deck = el("div", { class: "ns-gen-deck" });
  const prompt = el("textarea", {
    class: "ns-gen-prompt",
    attrs: { rows: "2", spellcheck: "false", placeholder: o.placeholder },
  }) as HTMLTextAreaElement;
  const count = el("span", { class: "ns-gen-count", text: "0 / ∞" });
  prompt.addEventListener("input", () => { count.textContent = `${prompt.value.length} / ∞`; });
  const top = el("div", { class: "ns-gen-top" }, [
    deck,
    el("div", { class: "ns-gen-input" }, [prompt, count]),
  ]);

  const chips = el("div", { class: "ns-gen-chips" });
  const cancel = el("button", {
    class: "ns-gen-cancel", text: t("取消"), attrs: { type: "button", hidden: "true" },
  }) as HTMLButtonElement;
  const run = el("button", {
    class: "ns-gen-run", text: o.runLabel ?? t("生成"), attrs: { type: "button" },
  }) as HTMLButtonElement;
  const bar2 = el("div", { class: "ns-gen-bar" }, [
    chips,
    el("div", { class: "ns-gen-gap" }),
    el("div", { class: "ns-gen-actions" }, [cancel, run]),
  ]);

  const card = el("div", { class: "ns-gen-card" }, [head, top, bar2]);
  const dock = el("div", { class: "ns-gen-dock" }, [card]);
  const hero = el("section", { class: "ns-gen-hero" }, [
    el("div", { class: "ns-gen-hero-card" }, [
      el("div", { class: "ns-gen-hero-title", text: o.title }),
      el("div", { class: "ns-gen-hero-sub", text: o.sub }),
      el("i", { class: "ns-gen-corner c-tl" }),
      el("i", { class: "ns-gen-corner c-tr" }),
      el("i", { class: "ns-gen-corner c-bl" }),
      el("i", { class: "ns-gen-corner c-br" }),
    ]),
  ]);
  const resultsBar = el("div", { class: "ns-gen-results-bar", attrs: { hidden: "true" } });
  // 结果条不进舞台：进网格的 sticky 会被钉在自己那一行里（grid item 的包含块是网格区），
  // 永远钉不住顶沿，滚起来反而浮在内容中间。拆出来当 .ns-gen 顶上一行：常驻最上沿，
  // 卡片在舞台里纯滚。
  const stage = el("div", { class: "ns-gen-stage" });
  const root = el("div", { class: "ns-gen" }, [resultsBar, stage, hero, dock]);

  const page: GenPage = {
    root, stage, deck, chips, head, resultsBar, prompt, run, cancel,
    setStatus: (text) => { status.textContent = text; },
    setProgress: (ratio) => {
      if (ratio === null) { bar.style.display = "none"; return; }
      bar.style.display = "block";
      const fill = bar.firstElementChild as HTMLElement;
      fill.style.width = `${Math.round(Math.max(0, Math.min(1, ratio)) * 100)}%`;
    },
    beginRun: (label) => {
      run.disabled = true;
      cancel.hidden = false;
      page.setStatus(label);
    },
    endRun: () => {
      run.disabled = false;
      cancel.hidden = true;
      page.setProgress(null);
    },
    addResult: (node) => {
      // 卡按时间序落舞台尾部（结果条在滚动层外，不再是尾部哨兵）
      stage.appendChild(node);
      resultsBar.hidden = false;
      hero.classList.add("ns-gen-hero-off");
    },
    showErr: (code, message) => {
      // 状态行空着时整条 head 由 :has 收起，错误框会被一起藏掉：先给这一行落一个字
      if (!status.textContent) status.textContent = t("引擎拒绝这一发");
      head.appendChild(el("div", { class: "errbox ns-gen-err" }, [
        el("code", { class: "errbox-code", text: code }),
        el("span", { class: "errbox-msg", text: message }),
      ]));
    },
  };
  return page;
}


/** 素材方块：一枚虚线方块 = 一个素材落点（首帧 / 尾帧 / 参考素材共用，与参考端 media-slot 同一副）。
 *  空格时点它是「挑一张」，填满后方块面就是缩略图，✕ 在方块内右上角。
 *  本地挑的文件走 object URL；`library: true` 时多一个「目录」入口，从输入目录里挑现成文件
 *  （已在磁盘上，不再上传，缩略图走 /engine/inputs 直链）。 */
export function mediaSlot(o: {
  label: string;
  multiple?: boolean;
  max?: number;
  accept?: string;
  kind?: "image" | "video" | "audio";
  library?: boolean;
  onPick: (file: File) => Promise<SlotItem>;
}): { el: HTMLElement; items: SlotItem[]; clear: () => void; pick: () => void; set: (next: SlotItem[]) => void } {
  const multiple = !!o.multiple;
  const max = o.max ?? 1;
  const items: SlotItem[] = [];

  const fileInput = el("input", {
    class: "ns-slot-file",
    attrs: {
      type: "file",
      accept: o.accept ?? "image/*",
      ...(multiple ? { multiple: "true" } : {}),
    },
  }) as HTMLInputElement;

  const kindOf = (file: File): "image" | "video" | "audio" => {
    if (o.kind) return o.kind;
    if (file.type.startsWith("video/")) return "video";
    if (file.type.startsWith("audio/")) return "audio";
    return "image";
  };

  /** 素材库开在哪一类：`kind` 没给就从 `accept` 认。参考视频 / 参考音频那两格只写了 accept，
   *  不认这一条就是拿图片选择器去挑视频 —— 开窗铺的是全库图片，视频卡连勾选都被取用闸挡在门外。 */
  const libKind = (): "image" | "video" | "audio" => {
    if (o.kind) return o.kind;
    if (o.accept?.startsWith("video")) return "video";
    if (o.accept?.startsWith("audio")) return "audio";
    return "image";
  };

  const face = (it: SlotItem): Node => {
    if (it.kind === "video") {
      const node = el("video", {
        class: "ns-slot-media",
        attrs: { src: it.url, preload: "metadata", playsinline: "true" },
      }) as HTMLVideoElement;
      node.muted = true;
      return node;
    }
    if (it.kind === "audio") return el("span", { class: "ns-slot-audio", text: "♪" });
    return el("img", { class: "ns-slot-img", attrs: { src: it.url, alt: it.name } });
  };

  const del = (it: SlotItem): Node => el("button", {
    class: "ns-slot-x",
    text: "✕",
    attrs: { type: "button", title: t("移除") },
    on: {
      click: () => {
        URL.revokeObjectURL(it.url);
        items.splice(items.indexOf(it), 1);
        render();
      },
    },
  });

  const cap = el("span", { class: "ns-slot-cap" });
  const add = el("button", { class: "ns-slot-add", attrs: { type: "button" } },
    [el("span", { class: "ns-slot-plus", text: "＋" })]);
  // 空方块那一发点谁：开了素材库就开素材库那扇窗（默认那条路 —— 库里挑现成的不用先落盘），
  // 没开素材库才落原生选文件框。本机选文件那条口在方块左下角那颗「本地」上。
  add.addEventListener("click", () => { if (o.library) void pickLibrary(); else fileInput.click(); });

  /** 从素材库挑现成素材：不上传，选中的文件由后端 take 进输入根，落点是那条磁盘路径。 */
  async function pickLibrary(): Promise<void> {
    const rows = await pickFromLibrary({
      kind: libKind(),
      label: o.label,
      max,
      multiple,
    });
    if (!rows.length) return;
    const room = Math.max(0, max - items.length);
    if (rows.length > room) toast(tf("{0}最多 {1} 个，多出来的没进", o.label, max));
    const taken = rows.slice(0, room);
    if (!taken.length) return;
    if (multiple) {
      items.push(...taken);
    } else {
      for (const old of items) URL.revokeObjectURL(old.url);
      items.length = 0;
      items.push(taken[0]);
    }
    render();
  }

  // 方块默认那一点开的就是素材库，不再多摆一颗「素材库」；本机那条口单独留在右下角
  const local = el("button", {
    class: "ns-slot-local",
    text: t("本地"),
    attrs: { type: "button", title: tf("从本机选{0}文件", o.label) },
  });
  local.addEventListener("click", () => fileInput.click());

  const root = el("div", { class: "ns-slot" });

  function render(): void {
    if (!multiple) {
      const thumbs = el("div", { class: "ns-slot-thumbs" });
      for (const it of items) {
        thumbs.appendChild(el("span", { class: "ns-slot-thumb" }, [face(it), del(it)]));
      }
      root.className = `ns-slot ns-slot-single${items.length ? " has-img" : ""}`;
      root.replaceChildren(thumbs, add, ...(o.library ? [local] : []), cap, fileInput);
      cap.textContent = items.length ? t("换图") : o.label;
      add.title = o.library
        ? (items.length ? tf("换一张{0}（素材库）", o.label) : tf("从素材库挑{0}", o.label))
        : (items.length ? tf("换一张{0}", o.label) : tf("挑一张{0}", o.label));
      return;
    }
    const kids: Node[] = items.map((it) => el("div", {
      class: "ns-slot-tile has-img",
      attrs: { title: `${o.label} · ${it.name}` },
    }, [face(it), del(it)]));
    if (items.length < max) {
      kids.push(el("div", { class: "ns-slot-tile" }, [add, ...(o.library ? [local] : []), cap]));
    }
    kids.push(fileInput);
    root.className = "ns-slot ns-slot-row";
    root.replaceChildren(...kids);
    cap.textContent = items.length ? `${items.length}/${max}` : o.label;
    add.title = o.library
      ? `${tf("从素材库挑{0}", o.label)} · ${items.length}/${max}`
      : `${o.label} ${items.length}/${max}`;
    root.scrollLeft = root.scrollWidth;
  }

  fileInput.addEventListener("change", async () => {
    for (const file of Array.from(fileInput.files ?? [])) {
      if (items.length >= max) {
        toast(tf("{0}最多 {1} 个，多出来的没进", o.label, max));
        break;
      }
      try {
        const item = await o.onPick(file);
        const kind = kindOf(file);
        if (multiple) {
          items.push({ ...item, kind });
        } else {
          for (const old of items) URL.revokeObjectURL(old.url);
          items.length = 0;
          items.push({ ...item, kind });
        }
      } catch (exc) {
        errToast(exc);
      }
    }
    fileInput.value = "";
    render();
  });

  render();
  return {
    el: root,
    items,
    /** 从页外点开这一格的取料口：`library: true` 开素材库浮层，否则开本机选文件框
     *  （与方块里那颗「＋」同一发 —— 反推页的「换视频」「从素材库选视频」走的就是这一条）。 */
    pick: () => { if (o.library) void pickLibrary(); else fileInput.click(); },
    clear: () => {
      for (const it of items) URL.revokeObjectURL(it.url);
      items.length = 0;
      render();
    },
    /** 程序化整份放入（「复用参数」把出处素材回填的那一发）：先收掉名下的 object URL，
     *  再整份换上重画；超出容量只收前 max 枚 —— 这一发不劝，计数由调用方说破。 */
    set: (next: SlotItem[]): void => {
      for (const it of items) URL.revokeObjectURL(it.url);
      items.length = 0;
      items.push(...next.slice(0, max));
      render();
    },
  };
}

/** chip：胶囊壳 + 从上方浮出的选项（输入卡钉在页底，菜单只能朝上开）。
 *  壳里的原生 select 就是状态容器，外观交给胶囊壳，选项走系统下拉。
 *  壳上不写名称档 —— 这颗胶囊显示的就是它的值（1024×1024、文生视频），名字进 title 与 aria-label：
 *  同一排胶囊并排时把「尺寸 / 模式」这类名字全铺出来，占的是同一行最贵的位置，读的还是同一件事。 */
export function chipSelect(o: {
  label: string;
  options: { value: string; label: string }[];
  value?: string;
  title?: string;
  onChange?: (v: string, sel: HTMLSelectElement) => void;
}): { el: HTMLElement; select: HTMLSelectElement } {
  const select = el("select", {
    class: "ns-chip-select",
    attrs: { title: o.title ?? o.label },
  }, o.options.map((op) => el("option", { text: op.label, attrs: { value: op.value } }))) as HTMLSelectElement;
  if (o.value) select.value = o.value;
  // 宽度跟选中值走：原生 select 吃最宽选项的固有宽度不认选中值（画布量回写）。
  fitSelectWidth(select);
  // 胶囊里的原生弹出也换可滚列表层（模式 / 时长那几枚同样吃行距与高度上限）
  enhanceSelectPopover(select);
  select.addEventListener("change", () => {
    fitSelectWidth(select);
    o.onChange?.(select.value, select);
  });
  const node = el("label", {
    class: "ns-chip",
    attrs: { title: o.title ?? o.label, "aria-label": o.label },
  }, [
    select,
    el("span", { class: "ns-chip-caret", text: "▾" }),
  ]);
  return { el: node, select };
}

/** 参数 chip：点开从输入卡上方浮出的面板（自定参数那一档：标签定宽 + 控件吃余宽）。
 *  菜单开着的 chip 点外面才收；换页会重建页面，离场时把 document 监听摘掉。
 *  壳上只铺关键值（`value`，随面板里的输入由 `setValue` 更新），名称走 title 与 aria-label；
 *  面板里那一栏标题就是名字，点开看得见。 */
/** Kilo 式菜单栏手感：点一下任何 chip 开一个面板（菜单会话开始），之后悬浮到别的 chip
 *  上直接浮出切换（先收当前再浮新的）；点外收 / 点合 = 会话结束，悬浮不再浮 */
let activeChipPanelClose: (() => void) | null = null;
let chipMenuActive = false;

export function chipPanel(o: {
  label: string;
  value?: string;
  title?: string;
  body: HTMLElement;
  /** 浮层追加类：尺寸列表层靠它把宽度从参数面板的 380px 收窄（壳与开合行为仍走这一件） */
  panelClass?: string;
  onPanelOpen?: () => void;
}): {
  el: HTMLElement;
  panel: HTMLElement;
  open: () => void;
  close: () => void;
  setValue: (text: string) => void;
  /** 只挪层不过 onPanelOpen：过滤收窄后重锚回壳用（chipList 的过滤回调走这一条） */
  reposition: () => void;
  /** 收掉这颗 chip：摘 document 监听 + 把挂在 body 上的浮层摘干净（画布节点重画时用，
   *  节点没了不能把浮层留在新页面上） */
  dispose: () => void;
} {
  const panel = el("div", {
    class: o.panelClass ? `ns-param-panel ${o.panelClass}` : "ns-param-panel",
    attrs: { hidden: "true" },
  }, [o.body]);
  const value = el("span", { class: "ns-chip-value", text: o.value ?? "" });
  const caret = el("span", { class: "ns-chip-caret", text: "▾" });
  value.hidden = !o.value;
  const btn = el("button", {
    class: "ns-chip ns-chip-btn",
    attrs: { type: "button", title: o.title ?? o.label, "aria-label": o.label },
  }, [value, caret]);
  const setValue = (text: string): void => {
    value.textContent = text;
    value.hidden = !text;
  };
  const wrap = el("div", { class: "ns-chip-wrap" }, [btn]);

  /** 面板挂在 body 上走 fixed：chip 行是 overflow-x:auto 的滚动容器，浮层放在行内会被这道
   *  overflow 裁掉（参考端的运行时菜单同样是 body 上的 fixed 层）。输入卡钉在页底，菜单朝上开，
   *  上方放不下才落到 chip 下沿。 */
  const place = () => {
    // 浮出前先收别的 chip 面板（一颗只浮一个，移动切换不叠层）
    if (activeChipPanelClose && activeChipPanelClose !== close) activeChipPanelClose();
    activeChipPanelClose = close;
    chipMenuActive = true;
    if (!document.body.contains(panel)) document.body.appendChild(panel);
    panel.hidden = false;
    // 打开面板那一下按输入框现值重算壳上的关键值：家族预设那一类是代码直接写的 `.value`，
    // 不吃 input 事件 —— 光靠监听，壳会停在旧值上（探针实测「25 步」配着面板里的「8 步」）
    o.onPanelOpen?.();
    reposition();
  };
  /** 只挪层、不过 onPanelOpen（过滤收窄后重锚用；开的那一发走 place —— onPanelOpen 会收过滤框） */
  const reposition = (): void => {
    const r = btn.getBoundingClientRect();
    const w = panel.offsetWidth;
    const h = panel.offsetHeight;
    const left = Math.max(8, Math.min(r.left, window.innerWidth - w - 8));
    const above = r.top - h - 6;
    panel.style.left = `${left}px`;
    panel.style.top = `${above > 8 ? above : Math.min(r.bottom + 6, window.innerHeight - h - 8)}px`;
    btn.classList.add("ns-chip-open");
  };

  const close = () => {
    if (activeChipPanelClose === close) activeChipPanelClose = null;
    panel.hidden = true;
    btn.classList.remove("ns-chip-open");
  };
  // Kilo 式：菜单会话开着（点过一个）才悬浮浮出切换；点按照旧开合，点合 = 会话结束
  btn.addEventListener("mouseenter", () => { if (chipMenuActive && panel.hidden) place(); });
  btn.addEventListener("click", (e) => {
    e.stopPropagation();
    if (panel.hidden) place();
    else { close(); chipMenuActive = false; }
  });

  const onDocPress = (e: Event) => {
    const target = e.target as Node;
    if (wrap.contains(target) || panel.contains(target)) return;
    // 点进别的浮层（select 换层那类叠在这层上的列表层）不拽层：家族面板与 LoRA 下拉
    // 同开时点下拉里的过滤框，这层不能跟着收 —— 收了浮层就悬空没锚
    if (target instanceof Element && target.closest(".ns-param-panel")) return;
    close();
    chipMenuActive = false;
  };
  document.addEventListener("pointerdown", onDocPress, true);
  // 浮层挂在 body 上：节点/页面没了就得自己收（画布每改一格参数就整层重画，收不干净就会
  // 满屏飘着没人认的菜单）。换页会重建页面，离场时同样走这一条。
  let disposed = false;
  const dispose = (): void => {
    if (disposed) return;
    disposed = true;
    close();
    document.removeEventListener("pointerdown", onDocPress, true);
    panel.remove();
  };
  onPageLeave(dispose);

  return { el: wrap, panel, open: place, close, setValue, reposition, dispose };
}

/** 尺寸 chip：胶囊壳 + 上方浮出的**可滚列表层**（chipPanel 同形：body 上 fixed、朝上开、
 *  点外收、离场 dispose）。二十档尺寸塞不进原生下拉 —— 系统下拉一次铺满整档、占半屏还
 *  没有行距可言；列表层钉住高度内部滚，行有行距与悬浮/选中档，比例名进每行悬浮。
 *  壳上只铺当前档的像素对（认不出的自由尺寸落「自定义」那一行）。 */
export function chipList(o: {
  label: string;
  items: { value: string; label: string; title?: string; icon?: string }[];
  value?: string;
  title?: string;
  onChange?: (v: string) => void;
}): { el: HTMLElement; setValue: (v: string) => void; dispose: () => void } {
  let cur = o.value ?? "";
  const markOf = (name: string | undefined): SVGElement | null => {
    if (!name) return null;
    const mk = icon(name, 12);
    mk.classList.add("ns-size-orient");
    return mk;
  };
  // 行渲染 / 过滤框 / 选中标记 / 滚进视野与 select 换层同一件（ui.buildListBody）
  const listBody = buildListBody({
    items: o.items,
    onPick: (v) => { chip.close(); o.onChange?.(v); },
    // 过滤收窄后层会缩：重锚回壳，别缩成一小块飘在半空（与 select 换层同一条规矩）
    onFilter: () => chip.reposition(),
  });
  const labelOf = (v: string): string => o.items.find((it) => it.value === v)?.label ?? "";
  const chip = chipPanel({
    label: o.label,
    value: labelOf(cur),
    title: o.title,
    panelClass: "ns-chip-list-panel",
    body: listBody.body,
    onPanelOpen: () => { listBody.resetFilter(); listBody.mark(cur); listBody.landFirst(); listBody.focusFilter(); },
  });
  /* 胶囊壳上关键值前面同一枚朝向记号（与列表行同源；当前档换了跟着换） */
  const valNode = chip.el.querySelector(".ns-chip-value");
  let shellMark: SVGElement | null = null;
  const syncMark = (): void => {
    shellMark?.remove();
    shellMark = markOf(o.items.find((it) => it.value === cur)?.icon) ?? null;
    if (shellMark && valNode) valNode.before(shellMark);
  };
  syncMark();
  return {
    el: chip.el,
    setValue: (v: string): void => { cur = v; chip.setValue(labelOf(v)); listBody.mark(cur); syncMark(); },
    dispose: chip.dispose,
  };
}

/** 参数面板里的一行：标签定宽 84px，控件吃余宽（参考端紧凑档那一版式）。 */
export function paramRow(label: string, control: HTMLElement, hint = ""): HTMLElement {
  return el("div", { class: "ns-param-row" }, [
    el("span", { class: "ns-param-label", text: label }),
    control,
    hint ? el("span", { class: "ns-param-hint", text: hint }) : null,
  ]);
}

/** 「自定义尺寸」那一档的弹窗：宽高两个数 + 实时 32 对齐检查，Esc / 遮罩 / × 三条退路都算「不改了」。
 *  尺寸 chip 挑「自定义」走的就是这一位 —— 宽高不在参数面板里铺行，总要有个入口填。 */
export function promptCustomSize(o: {
  title: string;
  width: number;
  height: number;
}): Promise<{ w: number; h: number } | null> {
  return new Promise((resolve) => {
    let box: { w: number; h: number } | null = null;
    const width = numberInput(o.width, { min: "64", max: "2048", step: "1" });
    const height = numberInput(o.height, { min: "64", max: "2048", step: "1" });
    const note = el("span", { class: "ns-param-hint", text: t("需 32 对齐") });
    const okBtn = button(t("好"), () => {
      box = { w: Number(width.value), h: Number(height.value) };
      close();
    }, "primary") as HTMLButtonElement;
    const check = () => {
      const w = Number(width.value);
      const h = Number(height.value);
      const okSize = Number.isInteger(w) && Number.isInteger(h)
        && w >= 64 && w <= 2048 && h >= 64 && h <= 2048 && w % 32 === 0 && h % 32 === 0;
      note.textContent = okSize ? t("对齐通过") : t("需 32 对齐");
      okBtn.disabled = !okSize;
    };
    const rows = el("div", { class: "ns-param-body" }, [
      el("div", { class: "ns-param-pair" }, [paramRow(t("宽"), width), paramRow(t("高"), height)]),
      el("div", { class: "ns-param-foot" }, [note]),
      el("div", { class: "ns-param-actions" }, [okBtn]),
    ]);
    const { root, open, close } = modal({
      title: o.title,
      body: rows,
      width: 300,
      storageKey: "neo_studio_custom_size",
      onOpen: () => width.focus(),
    });
    width.addEventListener("input", check);
    height.addEventListener("input", check);
    check();
    (document.querySelector(".ns-gen-dock") ?? document.body).appendChild(root);
    open();
    // 轻量弹窗关闭只加 `.ns-hidden`（不摘节点）：认这一条 class 变化当「窗收了」，把结果交回页面
    const seen = new MutationObserver(() => {
      if (!root.classList.contains("ns-hidden")) return;
      seen.disconnect();
      root.remove();
      resolve(box);
    });
    seen.observe(root, { attributes: true, attributeFilter: ["class"] });
  });
}

/** 成片 / 成图卡：画面 + 一行细注（文件名 · 生效参数 · 打开 · 目录 · 删掉）。 */
export function resultCard(o: {
  kind: "image" | "video";
  name: string;
  url: string;
  meta?: string;
  /** 「摆到画布」：给了这一位才铺那枚钮（结果板在出图 / 出片页，画布页自己没有结果板） */
  onPlace?: () => void;
  /** 「复用参数」：给了才铺 —— 读产物内嵌的 request 回生成面板（动作本体在 lib/result-actions.ts） */
  onReuse?: () => void;
  /** 「查看 request」：给了才铺 —— 弹内嵌 request 的完整 JSON（产物就是契约） */
  onViewRequest?: () => void;
  /** 「加入对比」：给了才铺 —— A/B 对比的第一选（动作本体在 lib/compare-view.ts 的 pickForCompare，
   *  再点第二张即开并排 viewer + 参数差异表） */
  onCompare?: () => void;
  /** 「分享打包」：给了才铺 —— 产物 + 参考素材 + 清单一个 zip（动作本体在 lib/result-actions.ts） */
  onShare?: () => void;
  /** 「续接此段」：给了才铺 —— 把这一段的 continuation 记录 id 自动带进出片页「续接自」，
   *  链式生成下一段（动作本体在 views/video.ts 的 fillContFrom） */
  onContinue?: () => void;
  /** 「删掉这张」：给了才铺 —— 删的是产物根里那张文件，卡随文件一起收 */
  onDelete?: () => void;
  /** 「点开大图」：给了才让画面可点（出图页吃通用灯箱那一套：滚轮缩放 + 平移 + F 全屏）。
   *  出片页不吃这一发 —— 播放器自带控件与全屏，那一发点下去是要播、要拖进度条。 */
  onOpenDetail?: () => void;
}): HTMLElement {
  const media = o.kind === "video"
    ? el("video", {
      class: "ns-gen-player",
      // 进页面不自动播放、默认不摆控制条：首帧当封面（preload=metadata），点一下才出控件并起播
      attrs: { src: o.url, preload: "metadata", playsinline: "true" },
      on: {
        click: (ev) => {
          const v = ev.currentTarget as HTMLVideoElement;
          // 控件摆出来之后原生控制条的点击也会冒泡上来，认控件在场就不再抢播放
          if (v.hasAttribute("controls")) return;
          v.setAttribute("controls", "");
          void v.play().catch(() => {});
        },
      },
    })
    : el("img", {
      class: o.onOpenDetail ? "ns-gen-artifact ns-gen-artifact-open" : "ns-gen-artifact",
      attrs: {
        src: o.url, alt: o.name,
        // 光标与 title 先说出这一发点下去是什么（zoom-in = 点开看大图）
        ...(o.onOpenDetail ? { title: t("点开大图预览 · 滚轮缩放") } : {}),
      },
      on: o.onOpenDetail ? { click: () => o.onOpenDetail?.() } : {},
    });
  return el("div", { class: "ns-gen-clip" }, [
    media,
    el("div", { class: "ns-gen-clip-meta" }, [
      el("span", { class: "ns-gen-clip-name", text: o.name }),
      o.meta ? el("span", { class: "ns-gen-clip-tags", text: o.meta }) : null,
      // 动作组：margin-left:auto 把整组推到右端（早先「打开」直链带这枚 auto，撤了它由组接管）。
      el("div", { class: "ns-gen-clip-actions" }, [
        // 复用参数：出处那两枚之一 —— 这一发怎么出的，钉回面板接着改
        o.onReuse
          ? el("button", {
            class: "ns-gen-reuse",
            attrs: { type: "button", title: t("复用参数（读产物内嵌的 request）") },
            on: { click: () => o.onReuse?.() },
          }, [icon("sliders", 12)])
          : null,
        // 查看 request：出处那两枚之二 —— 内嵌的完整请求摊开看
        o.onViewRequest
          ? el("button", {
            class: "ns-gen-req",
            attrs: { type: "button", title: t("查看内嵌 request") },
            on: { click: () => o.onViewRequest?.() },
          }, [icon("eye", 12)])
          : null,
        // 加入对比：A/B 对比的第一选 —— 再点第二张开并排 viewer + 参数差异表
        o.onCompare
          ? el("button", {
            class: "ns-gen-compare",
            attrs: { type: "button", title: t("加入对比（选两张开 A/B 并排）") },
            on: { click: () => o.onCompare?.() },
          }, [icon("compare", 12)])
          : null,
        // 分享打包：产物 + 参考素材 + 清单一个 zip —— 对面机器解包后「复用参数」连素材一起回来
        o.onShare
          ? el("button", {
            class: "ns-gen-share",
            attrs: { type: "button", title: t("分享打包（产物 + 参考素材 + 清单）") },
            on: { click: () => o.onShare?.() },
          }, [icon("send", 12)])
          : null,
        // 续接此段：记录 id 自动带进「续接自」（id 不上屏，chip 摆人话标签），接着生成下一段
        o.onContinue
          ? el("button", {
            class: "ns-gen-cont",
            attrs: { type: "button", title: t("续接此段：带着这一段的记录接着生成下一段") },
            text: t("续接此段"),
            on: { click: () => o.onContinue?.() },
          })
          : null,
        // 摆到画布：这一张落进画布（一次几十张的那一发在页脚的批量钮上）
        o.onPlace
          ? el("button", {
            class: "ns-gen-place",
            attrs: { type: "button", title: t("把这一张摆进画布") },
            text: t("摆到画布"),
            on: { click: () => o.onPlace?.() },
          })
          : null,
        // 危险动作隔到最右：细线与主操作分开（删除不跟主操作挤一串）
        o.onDelete ? el("span", { class: "ns-gen-clip-sep" }) : null,
        // 删掉这张成片：文件真出根（后端连画布引用一起摘），删成了调用方收卡
        o.onDelete
          ? el("button", {
            class: "ns-gen-del",
            attrs: { type: "button", title: t("删掉这张成片") },
            on: { click: () => o.onDelete?.() },
          }, [icon("trash", 12)])
          : null,
      ]),
    ]),
  ]);
}


/* ---------------- 模型家族弹窗（内核自定义：家族 + 各角色权重 + LoRA） ---------------- */

const ROLE_LABEL: Record<string, string> = {
  dit: t("DiT 权重"),
  te: t("文本编码器"),
  vae: "VAE",
  video_vae: t("视频 VAE"),
  audio_vae: t("音频 VAE"),
  adapter: t("加速 Adapter"),
  llm: "LLM",
  vdn_stage: t("VDN 档"),
};

/** 家族 RoleSpec 角色 -> 模型索引里的角色（TE / VAE / 视频 / 音频 VAE 走 `componentCandidates`，
 *  自己带一份 `COMPONENT_INDEX_ROLES`；这里只为 DiT 兜底） */
const INDEX_ROLE: Record<string, string> = {
  dit: "dit",
};

/** 家族匹配（`familyMatch`）在 lib/models-view.ts：**只吃引擎签名**。
 *  手动规则（目录 / 名称）整层删除后没有第二条腿 —— 家族过滤只认引擎签名这一条。 */

/** DiT 变体（引擎口径：文件名含 fl2va / ref2va，两者都有 = hybrid） */
export function variantOf(name: string): "fl2va" | "ref2va" | "hybrid" | "unknown" {
  const n = (name || "").toLowerCase();
  const fl = n.includes("fl2va");
  const ref = n.includes("ref2va");
  if (fl && ref) return "hybrid";
  if (fl) return "fl2va";
  if (ref) return "ref2va";
  return "unknown";
}

/** turbo 档提示（文件名口径，与 variantOf / pruned 同层 —— 是 hint 不是 header 事实）：
 *  名字带 turbo 或少步标记（8step / 4step …）= 少步蒸馏 / 合并档。header 里没有引擎
 *  读得到的 turbo 签名；家族层面 turbo 才是事实（krea2 出厂档 8 步）。 */
export function turboOf(name: string): boolean {
  const n = (name || "").toLowerCase();
  return n.includes("turbo") || /\d+\s*step/.test(n);
}

function sizeTag(gb: number): string {
  // 体积写法跟 models-view.sizeText 单一源（小于 1GB 用 MB）；弹层标签不取那个空格
  return Number.isFinite(gb) && gb > 0 ? sizeText(gb).replace(/\s/g, "") : "";
}

/** 某一角色的候选权重：只出引擎签名认进这一家的那几发（别家的权重 = 内核显式报错，
 *  不静默换家族）。TE / VAE（图像 / 视频 / 音频）走 `componentCandidates`：只吃引擎形状
 *  签名（家族）+ VAE 的形状 kind（视频 / 音频分），不吃目录 / 名称规则；视频 / 音频按
 *  kind 区分，不靠文件名猜。其余角色（DiT）走 `familyMatch`。 */
/** 路径的子目录（列表层目录过滤芯片吃这一枚）：反斜杠归一后取最后一段斜杠之前的部分 */
function dirOf(p: string): string {
  const s = String(p ?? "").replace(/\\/g, "/");
  const i = s.lastIndexOf("/");
  return i < 0 ? "" : s.slice(0, i);
}

function roleCandidates(rows: ModelLibraryRow[], role: string, fam: string): ModelLibraryRow[] {
  if (role === "te" || role === "vae" || role === "video_vae" || role === "audio_vae")
    return componentCandidates(rows, role, fam);
  // 目录角色（vdn_stage）没有 header 签名，候选是 stage 目录行（引擎 list_models 按
  // vdn/ 直挂目录铺）；家族闸由 manifest 角色表保证（只有声明这角色的家族铺这行），
  // 不过 familyMatch 签名闸——目录行的 engine_family 恒 n/a，过闸就全被滤光。
  if (role === "vdn_stage")
    return rows.filter((r) => (r.role ?? "") === "vdn_stage");
  const indexRole = INDEX_ROLE[role] ?? role;
  return rows.filter((r) => (r.role ?? "") === indexRole).filter((r) => familyMatch(r, fam));
}

export interface ModelPanelHandle {
  el: HTMLElement;
  panel: HTMLElement;
  family: () => string;
  /** 只发用户真改过的那几格（空 = 用家族出厂权重，内核自己定） */
  models: () => Record<string, string>;
  /** 引擎要绝对路径：lora = [{path, strength}] */
  loras: () => { path: string; strength: number }[];
  /** 当前生效的 DiT 文件名（「自动」= 家族默认） */
  dit: () => string;
  /** 加速 adapter 配对提示位（弹窗里那格）：syncAdapterPairing 重收 ——
      弹窗开着的时候外头状态行看不见，这格是开着的唯一提示面 */
  pairingNote: HTMLElement;
  /** 当前选中的蒸馏 adapter 的形态档（引擎清单行的 `adapter_variant`：phase1 / dwd 一类）；
   *  没选 adapter / 清单没扫到那一发 / 老引擎没给 = 空串。D7 预收显隐吃这一枚 */
  adapterVariant: () => string;
  /** 程序侧换家族（编辑页 LoRA 三发钉死那一家）：照参考端 `skillSel.value = …; skillChip.sync()`
   *  那条线 —— 不触发 change 事件，自己把角色行与 chip 标签重铺，并回灌一次 onFamily */
  setFamily: (fam: string) => void;
  setRoleFilter: (role: string, fn: ((r: ModelRow) => boolean) | null) => void;
  refresh: () => void;
  /** 这一格候选文件名（过滤后；不含「自动」空项）：模式默认挑档用（ref2va 默认 pruned） */
  roleNames: (role: string) => string[];
  /** 当前选中的 donor 投影 key（空 = 完整条件塔）：请求体 / 存档都读这一位；
   *  这一家没能力位（capabilities.plato_keys）或出图家族时格不存在，恒空 */
  platoKey: () => string;
  /** 存过的投影 key 钉回面板（画布节点 / 预设）：候选里没有补「已存 · 不在候选」一格
   *  并展开扩展档；格不存在（出图家族 / 家族没能力位）或值为空返 false */
  setPlatoKey: (v: unknown) => boolean;
  /** 节点存过的那一份钉回面板（画布节点重铺时用） */
  applySeed: (seed: { models?: Record<string, string>; loras?: { path: string; strength: number }[]; platoKey?: string }) => void;
  /** 引擎提供方现值（neolab / tela / comfyui）：面板没铺 provider 档时恒空串 */
  provider: () => string;
  /** 程序侧换 provider（预设 / 记忆钉回）：认 option 表里的值，认不到不动 */
  setProvider: (v: string) => void;
  /** 程序侧钉一格角色（加速预设方案那一发）："" = 自动；候选认不出补「已存」一格；
   *  加速角色（adapter / vdn_stage）钉上时扩展档自动展开。格不存在返 false */
  setRole: (role: string, name: string) => boolean;
  /** 清掉全部 LoRA 行并标记手接过（VDN 与 LoRA 互斥是引擎显式拒的；
   *  标记后出厂默认 LoRA 预填不再把行补回来） */
  clearLoras: () => void;
  /** 把家族出厂默认 LoRA（sampling.default_lora，H3 = pika fl2va）钉一行：
   *  家族没声明 / 本机没候选返 false；已有那一行返 true 不重复加 */
  ensureDefaultLora: () => boolean;
  /** 单行角色格的显隐（预设显隐：选了预设只摆它拥有的行，其余不显示） */
  setRowHidden: (role: string, hidden: boolean) => void;
  /** donor 投影行的显隐（同上一条：预设不拥有它 = 选了预设就不显示） */
  setPlatoHidden: (hidden: boolean) => void;
  /** 扩展档显隐：extVisible = 有扩展行要摆；chrome = 摆折叠入口（预设拥有某几扩展行时
   *  直接摆开 —— 只剩一行可折什么）；extVisible=false 时入口与盒一起收 */
  setAdvVisibility: (extVisible: boolean, chrome: boolean) => void;
  /** LoRA 块显隐（能力位门控叠加在上面）：拥有 LoRA 的预设（清 LoRA / 出厂默认 LoRA）
   *  选中时整块不显示 */
  setLoraHidden: (hidden: boolean) => void;
  /** 收掉这颗 chip 的浮层与 document 监听（画布节点重画 / 卸节点时用） */
  dispose: () => void;
}



/**
 * 第一个 chip = 模型家族弹窗：家族 + 各角色权重 + LoRA（版式照原桌面端的模型区）。
 * 角色行按 manifest 的 roles 铺（图像家族三行、视频家族六行），LoRA 行只在家族验收过注入能力时出现。
 */
export function modelPanel(o: {
  label: string;
  families: string[];
  manifest: Manifest;
  value: string;
  title?: string;
  onFamily?: (fam: string) => void;
  onLoaded?: () => void;
  /** 画布节点存过的那一份（内核自定义 + LoRA）：面板铺完家族出厂档之后把它钉回去，
   *  认不出签名的那发也照样列在栏里 —— 节点存的主模型不能因为模型清单没扫到就悄悄丢 */
  seed?: { models?: Record<string, string>; loras?: { path: string; strength: number }[]; platoKey?: string };
  /** donor 投影（Plato Keys）行：出片页给 true —— 它是模型侧资产（key 落模型根 plato_keys/，
   *  donor 塔由 key 元数据记录），住本面板「扩展」档而不是参数面板的每发旋钮；
   *  家族能力位 capabilities.plato_keys 门控，没验收就不摆这一行 */
  platoKeys?: boolean;
  /** 面板里任何一格改动都通知一次（换家族 / 换角色 / LoRA 进出）：画布靠这一位把参数写回节点 */
  onChanged?: () => void;
  /** 角色格改动（加速角色手选的反向切换对账用：清了在场预设钉的角色 ⇒ 预设落回默认档） */
  onRoleChange?: (role: string, value: string) => void;
  /** 引擎提供方档（出片页 P2 双家）：给了就在面板底部铺「引擎提供方」一格
   *  （显式选、永不自动路由；chip 壳上带非缺省后缀）。不给 = 面板没有这一档 */
  provider?: {
    options: { value: string; label: string }[];
    value?: string;
    /** 缺省值（chip 后缀判据：等于它就不带后缀）；不给 = options[0].value */
    defaultValue?: string;
    title?: string;
    /** 可用性提示位（调用方填探测结果；面板只负责摆位） */
    note?: HTMLElement;
    onChange?: (v: string) => void;
  };
  /** 已读到手（或**在飞**）的模型清单：给了就不另扫一发 —— 首页卡片弹窗开局就要铺面板，
   *  不该等清单到手才铺家族与参数那几格。给数组是已经在手；给 Promise 是"面板先开、候选随后到"
   *  （行一到就重铺角色行与 LoRA 行，并回一次 `onLoaded`）。
   *  不给照旧自己扫（走 `lib/model-cache` 的共用缓存）—— 生成页与画布那两处的时序一点不动。 */
  modelRows?: ModelLibraryRow[] | Promise<ModelLibraryRow[]>;
}): ModelPanelHandle {
  /** 面板走 chipPanel 那副 fixed 浮层（chip 行是滚动容器，行内浮层会被裁掉），
   *  chip 壳上多挂两枚 span：当前家族名 + 自定义条数角标。 */
  const body = el("div", { class: "ns-model-body" });
  const host = chipPanel({
    label: o.label,
    title: o.title ?? t("生成家族 + 各角色权重 + LoRA（内核自定义）"),
    body,
    // 每次点开都按现值重铺候选：模型清单是扫出来的（一发几秒），扫之前点开的那一格不能一直
    // 停在空下拉上 —— LoRA 那一格在首页卡片弹窗里最先撞上这一发
    onPanelOpen: () => {
      for (const role of Object.keys(roleSelect)) fillRole(role);
      fillLoraRows();
      if (platoSel) fillPlatoKeys(platoSel, rows);
    },
  });
  host.panel.classList.add("ns-model-panel");
  const btn = host.el.querySelector(".ns-chip-btn") as HTMLElement;
  const caret = btn.querySelector(".ns-chip-caret") as HTMLElement;
  const chipValue = el("span", { class: "ns-chip-value", text: o.manifest.families[o.value]?.display ?? o.value });
  const chipBadge = el("span", { class: "ns-chip-badge", text: "" });
  btn.insertBefore(chipValue, caret);
  btn.insertBefore(chipBadge, caret);
  const panel = body;

  let fam = o.value;
  // 预载好的清单（首页卡片弹窗）从第一眼就是「已加载」：LoRA 候选开局就在，不等那一发扫描。
  // 给的是 Promise 时第一眼是「未加载」，面板照铺（家族 / 尺寸 / 参数只吃 manifest），行一到就重铺
  const rowsSeed = Array.isArray(o.modelRows) ? o.modelRows : [];
  let rows: ModelLibraryRow[] = rowsSeed;
  let loaded = Array.isArray(o.modelRows);
  let disposed = false;
  let scanNote = t("模型列表扫描中…");
  const roleSelect: Record<string, HTMLSelectElement> = {};
  const roleHint: Record<string, HTMLElement> = {};
  const roleRowEl: Record<string, HTMLElement> = {};
  const roleFilter: Record<string, ((r: ModelRow) => boolean) | null> = {};
  let advBox: HTMLElement | null = null;   // 扩展档收起体（加速 adapter / donor 投影那几发住里面）
  let advToggle: HTMLButtonElement | null = null;
  let loraCap = false;   // 这一家有没有 LoRA 能力位（块显隐 = 能力位 ∩ 预设所有）
  let auxBox: HTMLElement | null = null;   // VAE 档收起体（两格并一行住里面）
  let auxToggle: HTMLButtonElement | null = null;
  let auxRoleNames: string[] = [];
  let platoSel: HTMLSelectElement | null = null;   // donor 投影下拉（platoKeys 开且家族有能力位才有）
  let platoRowEl: HTMLElement | null = null;       // donor 投影那一行（预设显隐用：选了加速预设它不拥有 = 不显示）
  let platoHint: HTMLElement | null = null;        // donor 投影的 hint 位（扫描状态随清单到手摘掉）
  let loraTouched = false;   // 用户动过 LoRA（手改 / 手删 / 节点存过）= 不再预填家族出厂默认那一发

  /** 家族显示名（家族卡的 display，认不到落家族 id） */
  const displayOf = (f: string): string => o.manifest.families[f]?.display ?? f;

  const famSel = select(o.families.map((f) => ({ value: f, label: o.manifest.families[f].display })));
  famSel.value = fam;
  /* 引擎提供方（P2 双家，出片页给）：它跟家族 / 权重不是一个维度（决定「这一发谁来跑」），
     不占整行 —— 摆顶行右端一枚窄下拉， tooltip 说破三家口径；不给 = 面板没这一档。 */
  let providerSel: HTMLSelectElement | null = null;
  const providerDefault = o.provider?.defaultValue ?? o.provider?.options[0]?.value ?? "";
  if (o.provider) {
    providerSel = select(o.provider.options.map((op) => ({ value: op.value, label: op.label })));
    providerSel.value = o.provider.value && o.provider.options.some((op) => op.value === o.provider!.value)
      ? o.provider.value : providerDefault;
    providerSel.title = o.provider.title ?? t("neolab = 自研引擎（缺省）；tela / ComfyUI = 用户自装的外部引擎，只作客户端连接");
    providerSel.classList.add("ns-provider");
    providerSel.addEventListener("change", () => {
      updateBadge();
      o.provider?.onChange?.(providerSel!.value);
    });
  }
  // 只有一族时不摆下拉（单选项的下拉纯干扰），摆一行名字；select 本体隐藏
  // 留给程序侧读写值（setFamily / 种子钉回走同一条线）。以后有多个再说。
  const head = el("div", { class: "ns-model-row" });
  if (o.families.length <= 1) {
    famSel.hidden = true;
    head.appendChild(el("span", { class: "ns-model-static", text: displayOf(fam) }));
  }
  head.appendChild(famSel);
  if (providerSel) head.appendChild(providerSel);
  panel.appendChild(head);
  if (o.provider?.note) panel.appendChild(o.provider.note);
  const rolesHost = el("div", { class: "ns-model-rows" });
  panel.appendChild(rolesHost);

  /* 加速 adapter 的配对提示位：模型面板是弹窗，开着的时候外头状态行看不见 ——
     「DiT 下拉为甚变少」与未验档警告得摆弹窗里面；syncAdapterPairing 在
     adapter 改动 / 家族落定 / 清单到手那几拍重收这一格。 */
  const pairingNote = el("p", { class: "ns-panel-hint", text: "", attrs: { hidden: "" } });
  panel.appendChild(pairingNote);

  const loraList = el("div", { class: "ns-lora-list" });
  const loraHint = el("p", { class: "ns-lora-hint", text: "" });
  // 添加 LoRA 的入口简化成标题后面一枚「+」（标题行就是入口，不单占一行按钮）
  const loraAdd = el("button", { class: "ns-lora-add", text: "+", attrs: { type: "button", title: t("添加 LoRA") } });
  const loraBlock = el("div", { class: "ns-lora-block" }, [
    el("div", { class: "ns-lora-head" }, [
      el("span", { class: "ns-panel-title", text: t("LoRA") }),
      loraAdd,
    ]),
    loraList,
    loraHint,
  ]);
  panel.appendChild(loraBlock);

  /** 家族出厂那一发（manifest 的 RoleSpec.default）：「自动」到底吃哪一发，要在脸上说清 */
  function defaultOf(role: string): string {
    return (o.manifest.families[fam]?.roles ?? []).find((r) => r.role === role)?.default ?? "";
  }

  /** 「默认」那一栏带上具体模型名：只写「默认」三个字时，用户没法确认默认是哪一发。
   *  adapter 那一格的家族默认是「无」：写「默认」像内核会自己挑一发 adapter，
   *  直说「无」（空 = 不带 adapter，基座直跑）。 */
  function autoLabel(role: string): string {
    // adapter / vdn_stage 没有家族默认：空 = 不挂那一发（基座直跑），叫「无」不叫「默认」
    if (role === "adapter" || role === "vdn_stage") return t("无");
    const def = defaultOf(role);
    if (!def) return role === "dit" ? t("默认模型") : t("默认");
    return role === "dit" ? tf("默认模型 · {0}", def) : tf("默认 · {0}", def);
  }

  function updateBadge(): void {
    const famLabel = o.manifest.families[fam]?.display ?? fam;
    // 非缺省 provider 上壳：不点开面板也看得见这一发选的是哪家（neolab 缺省不带后缀）
    const prov = providerSel?.value ?? "";
    chipValue.textContent = o.provider && prov && prov !== providerDefault ? `${famLabel} · ${prov}` : famLabel;
    const overrides = Object.values(roleSelect).filter((s) => s.value).length;
    const loraN = loraList.querySelectorAll(".ns-lora-row").length;
    chipBadge.textContent = overrides || loraN ? `+${overrides + loraN}` : "";
  }

  function fillRole(role: string): void {
    const sel = roleSelect[role];
    const hint = roleHint[role];
    if (!sel) return;
    const base = roleCandidates(rows, role, fam);
    const flt = roleFilter[role];
    let shown = flt ? base.filter(flt) : base;
    // 已选 LoRA 限定那一发的那一家：主模型跟着收窄（LoRA 选错家族 = 内核显式 lora_family_unsupported）
    const scope = role === "dit" ? loraScope() : [];
    if (scope.length) shown = shown.filter((r) => inLoraScope(r, scope));
    const keep = sel.value;
    const def = defaultOf(role);
    clear(sel);
    sel.appendChild(el("option", { text: autoLabel(role), attrs: { value: "" } }));
    for (const r of shown) {
      const tags = [
        r.quant && r.quant !== "plain" ? r.quant : "",
        sizeTag(Number(r.size_gb)),
        // turbo 档在候选里点名：与加速 adapter 叠是更没验过的组合
        role === "dit" && turboOf(r.name) ? "turbo" : "",
      ].filter(Boolean);
      // 出厂那一发在候选里也要认得出来：靠它核对「自动」吃的就是这一发
      if (def && r.name === def) tags.push(role === "dit" ? t("默认模型") : t("默认"));
      sel.appendChild(el("option", {
        text: `${r.name}${tags.length ? ` · ${tags.join(" · ")}` : ""}`,
        // 子目录进 option（data-dir）：列表层输入框上面那排目录过滤芯片吃这一枚
        attrs: { value: r.name, "data-dir": r.dir || "", "data-mtime": String(r.mtime_ms ?? 0) },
      }));
    }
    sel.value = shown.some((r) => r.name === keep) ? keep
      // 「自动」且出厂那一发还吃得下收窄（adapter 只收 pruned，出厂默认已是 pruned）：
      // 不动它，别替用户做主
      : keep === "" && shown.some((r) => r.name === def) ? ""
        // 收窄后当前那发不在候选里：优先落还能吃的出厂那一发，再落第一发能吃的
        : (flt && shown.length ? (shown.find((r) => r.name === def)?.name ?? shown[0].name) : "");
    if (hint) {
      // 没候选不铺引导 —— 规则层已删、TAE / 放大器那两格也已撤下面板；
      // 剩下几格空候选是事实（这一家本机就没有那一发），hint 空壳收起不占位。
      hint.textContent = !loaded ? scanNote
        // 已选 LoRA 把家族钉死了，这一家却没有能吃的 DiT：说清是谁限定的
        : scope.length && !shown.length
          ? tf("已选 LoRA 限定 {0} · 这一家没有能吃的 DiT", scope.map(displayOf).join(" · "))
            : !shown.length && role === "adapter"
              ? t("本机没有这一家的加速 adapter（loras/ 目录 · 引擎按 header 键判族）· 空着 = 基座直跑")
              : role === "dit" && sel.value ? variantOf(sel.value) : "";
    }
    // 程序侧重铺（模式过滤 / 清单到手 / 家族重铺）也走变体换配对：出厂预填态的
    // LoRA 行跟到当前 DiT 变体（手接过不动）
    if (role === "dit") syncVariantLora();
    updateBadge();
  }

  /** 扩展档自动展开：选了加速 adapter 它那一格就得看得见 —— 默认收起只是
   *  「没选的时候不占这一屏」，选上了还藏着就像凭空没了。 */
  function expandAdv(): void {
    if (!advBox) return;
    advBox.hidden = false;
    advToggle?.setAttribute("aria-expanded", "true");
  }

  /** VAE 档自动展开：种子 / 记忆带着非出厂那发 VAE 时，两格默认就得看得见 */
  function expandAux(): void {
    if (!auxBox) return;
    auxBox.hidden = false;
    auxToggle?.setAttribute("aria-expanded", "true");
  }

  /** donor 投影的 hint 位：扫描期间说扫描状态，清单到手（含读取失败）就摘掉 ——
   *  角色行那枚 hint 走 roleHint/fillRole 重铺，这行不在角色表里，自己跟一拍。 */
  function syncPlatoHint(): void {
    if (platoHint) platoHint.textContent = !loaded ? scanNote : "";
  }

  /** 角色一格（标签 + 下拉 + hint）：三档共用同一件，`fillRole` 的候选/「自动」点名逻辑不分支 */
  function roleRow(r: RoleSpecInfo, cls = ""): HTMLElement {
    const row = el("div", { class: cls ? `ns-model-row ${cls}` : "ns-model-row" });
    // 每行都摆标签列（定宽 84px）：DiT 那行不摆的话 select 列跟别行错开一截（值列对不齐）
    row.appendChild(el("label", { class: "ns-model-label", text: ROLE_LABEL[r.role] ?? r.role }));
    const sel = select([{ value: "", label: autoLabel(r.role) }]);
    sel.value = "";
    sel.title = r.role === "adapter"
      ? t("不带 adapter = 基座直跑")
      : (r.role === "vdn_stage"
        ? t("VDN 档 = 8 步蒸馏补丁：stage 权重 + er_sde + beta + 8 步（与 adapter / LoRA 互斥）")
        : (r.default
          ? (r.role === "dit" ? tf("默认模型：{0}", r.default) : tf("默认：{0}", r.default))
          : t("家族出厂权重")));
    roleSelect[r.role] = sel;
    roleRowEl[r.role] = row;
    const hint = el("span", { class: "ns-model-hint", text: loaded ? "" : t("扫描中…") });
    roleHint[r.role] = hint;
    sel.addEventListener("change", () => {
      // 加速角色手选：住着的扩展档自动展开（收起行里藏着像凭空没了）
      if ((r.role === "adapter" || r.role === "vdn_stage") && sel.value) expandAdv();
      if (r.role === "dit") syncVariantLora();
      o.onRoleChange?.(r.role, sel.value);
      o.onChanged?.();
    });
    row.append(sel, hint);
    fillRole(r.role);
    return row;
  }

  /* TAE / 潜空间放大器不在生成面板放出：没有签名 → 家族候选恒空，格子纯干扰；
     引擎侧能力位 / CLI 入口 / 出厂默认兜底都还在（要跑得走命令行）。 */
  const PANEL_HIDDEN_ROLES = new Set(["tae", "upscaler"]);

  /* 角色分三档 —— 视频家族六行下拉铺成一堵墙是这一屏的由来：
      核心 = 每一发都要认的（DiT）；
      更多参数 = 文本编码器 + VAE 一族，极少换（家族出厂那发就够）→ 默认收起，
            一行入口点开才摆（VAE 两格并一行，文本编码器整行）；
      扩展 = 家族 RoleSpec.required=false 的那几发（加速 adapter 等）→ 默认收起，
            一行入口点开才摆。收起只是不铺这一屏，值与「只发你改过的那几格」的语义不变。 */
  function roleBuckets(spec: Manifest["families"][string] | undefined): {
    core: RoleSpecInfo[]; aux: RoleSpecInfo[]; ext: RoleSpecInfo[];
  } {
    const core: RoleSpecInfo[] = [];
    const aux: RoleSpecInfo[] = [];
    const ext: RoleSpecInfo[] = [];
    for (const r of spec?.roles ?? []) {
      if (r.role === "lora") continue;   // LoRA 是多行列表，不做单选格
      if (PANEL_HIDDEN_ROLES.has(r.role)) continue;   // TAE / 放大器：生成面板不放出
      if (!r.required) ext.push(r);
      else if (r.role.includes("vae") || r.role === "te") aux.push(r);
      else core.push(r);
    }
    return { core, aux, ext };
  }

  function buildRoles(): void {
    clear(rolesHost);
    for (const k of Object.keys(roleSelect)) { delete roleSelect[k]; delete roleHint[k]; delete roleRowEl[k]; }
    advBox = null;
    advToggle = null;
    platoSel = null;
    platoRowEl = null;
    platoHint = null;
    auxBox = null;
    auxToggle = null;
    auxRoleNames = [];
    const spec = o.manifest.families[fam];
    const { core, aux, ext } = roleBuckets(spec);
    for (const r of core) rolesHost.appendChild(roleRow(r));
    if (aux.length) {
      // 更多参数（文本编码器 + VAE）默认收起：极少换、不占这一屏；点入口展开才点名换
      const box = el("div", { class: "ns-model-adv", attrs: { hidden: "" } });
      const teRole = aux.find((r) => r.role === "te");
      if (teRole) box.appendChild(roleRow(teRole));
      const vaes = aux.filter((r) => r.role !== "te");
      if (vaes.length) {
        const pair = el("div", { class: "ns-model-pair" });
        for (const r of vaes) pair.appendChild(roleRow(r, "ns-model-row-aux"));
        box.appendChild(pair);
      }
      const vaeToggle = el("button", {
        class: "ns-model-adv-toggle",
        attrs: {
          type: "button",
          "aria-expanded": "false",
          title: t("文本编码器与 VAE 极少换：这一档摆在这里是为了能点名换，日常落「自动」"),
        },
      }, [
        el("span", {
          class: "ns-model-adv-label",
          text: t("更多参数（文本编码器 / VAE）"),
        }),
        el("span", { class: "ns-chip-caret", text: "▾" }),
      ]) as HTMLButtonElement;
      vaeToggle.addEventListener("click", () => {
        box.hidden = !box.hidden;
        vaeToggle.setAttribute("aria-expanded", box.hidden ? "false" : "true");
      });
      rolesHost.append(vaeToggle, box);
      auxBox = box;
      auxToggle = vaeToggle;
      auxRoleNames = aux.map((r) => r.role);
    }
    /* donor 投影（Plato Keys）行：模型侧资产（key 落模型根 plato_keys/，donor 塔由 key 元数据
       记录），与加速 adapter 同住扩展档 —— 不是每发采样旋钮，不占参数面板。候选 = 清单里角色
       `plato_keys`、模型根直挂的 `*.safetensors` 行（选项值 = 裸名，与家族侧 `_resolve_plato_key`
       路径解析同一口径）；清单到手那一下 adoptRows / onPanelOpen 重铺（fillPlatoKeys）。
       存过的值不在候选里照留「已存」一格（pinPlatoKey），不静默丢。纯文本 key 遇锚点/参考
       视觉块由引擎显式拒（plato_key_invalid），前端不预 gate —— 键的模态前端读不到，错了让它明着错。 */
    const platoOn = !!o.platoKeys && !!spec?.capabilities?.plato_keys;
    if (ext.length || platoOn) {
      const adv = el("div", { class: "ns-model-adv", attrs: { hidden: "" } });
      for (const r of ext) adv.appendChild(roleRow(r));
      if (platoOn) {
        const row = el("div", { class: "ns-model-row" });
        row.appendChild(el("label", { class: "ns-model-label", text: t("donor 投影") }));
        const sel = select([{ value: "", label: t("自动（完整塔）") }]);
        sel.title = t("空 = 完整条件塔编码（最准，装载慢吃显存）；选 key = 小号 donor 塔 + 投影冒充完整塔（省显存提速，画质轻微漂移）；donor 塔由 key 元数据记录、自动装载，文本编码器格不用动");
        sel.addEventListener("change", () => { expandAdv(); o.onChanged?.(); });
        platoSel = sel;
        platoRowEl = row;
        const hint = el("span", { class: "ns-model-hint", text: "" });
        platoHint = hint;
        row.append(sel, hint);
        adv.appendChild(row);
        syncPlatoHint();
      }
      // 扩展档的标签跟着这一家真有的东西走（加速 adapter / donor 投影在不在，标签就不一样）
      const hasAdapter = ext.some((r) => r.role === "adapter");
      const toggle = el("button", {
        class: "ns-model-adv-toggle",
        attrs: {
          type: "button",
          "aria-expanded": "false",
          title: hasAdapter
            ? t("加速 adapter 是可选扩展：默认不占这一屏；空着 = 基座直跑")
            : (platoOn
              ? t("donor 投影是可选扩展：默认不占这一屏；空着 = 完整条件塔")
              : t("可选扩展默认不占这一屏，点开才摆")),
        },
      }, [
        el("span", {
          class: "ns-model-adv-label",
          text: hasAdapter ? t("扩展（加速 Adapter）") : (platoOn ? t("扩展（donor 投影）") : t("扩展（可选档）")),
        }),
        el("span", { class: "ns-chip-caret", text: "▾" }),
      ]) as HTMLButtonElement;
      toggle.addEventListener("click", () => {
        adv.hidden = !adv.hidden;
        toggle.setAttribute("aria-expanded", adv.hidden ? "false" : "true");
      });
      rolesHost.append(toggle, adv);
      advBox = adv;
      advToggle = toggle;
    }
    loraCap = !!(spec?.capabilities ?? {}).lora;
    loraBlock.hidden = !loraCap;
    fillLoraRows();
    updateBadge();
  }

  /* ---------- LoRA 下拉：按家族自动过滤（引擎 header 键签名那一发） ----------
   *  LoRA 选错家族 = 内核显式 `lora_family_unsupported`，所以候选只吃引擎签名认出来的那一家，
   *  不吃目录 / 名称规则认出的展示分组；引擎判不出的那几发压根不进候选。 */

  function loraPaths(): string[] {
    return Array.from(loraList.querySelectorAll(".ns-lora-row"))
      .map((line) => (line as HTMLElement).querySelector("select")?.value ?? "")
      .filter(Boolean);
  }

  /** 已选 LoRA 钉死的家族集合（空 = 没限定；两发分属两家 = 冲突） */
  function loraScope(): string[] {
    return loraFamilySet(rows, loraPaths());
  }

  function loraOption(r: ModelLibraryRow): { value: string; label: string } {
    const tag = sizeTag(Number(r.size_gb));
    // turbo 档在候选里点名：与少步 DiT 叠是同一类没验过的组合
    const turbo = turboOf(r.name) ? "turbo" : "";
    return { value: r.path, label: [r.name, tag, turbo].filter(Boolean).join(" · ") };
  }

  function loraHintText(): string {
    if (loraBlock.hidden) return "";
    if (!loaded) return scanNote;
    const scope = loraScope();
    if (scope.length > 1) {
      return tf("已选 LoRA 分属 {0}：内核会显式拒，去掉一发", scope.map(displayOf).join(" · "));
    }
    if (!rows.some((r) => r.role === "lora")) return t("本机没有 LoRA 文件（放进模型根的 loras 里）");
    const list = loraCandidates(rows, fam);
    if (!list.length) {
      return tf("本机无 {0} 的 LoRA · 引擎按 header 键判族（LoRA 目录里那几发不是这一家）", displayOf(fam));
    }
    if (scope.length === 1 && scope[0] !== fam) {
      return tf("已选 LoRA 限定 {0} · 主模型只列这一家", displayOf(scope[0]));
    }
    // 正常态不说废话（「只列哪一家 · 共几发」这类是噪音）：冲突 / 空候选才说破
    return "";
  }

  function fillLoraRow(line: HTMLElement): void {
    const sel = line.querySelector("select") as HTMLSelectElement | null;
    if (!sel) return;
    const keep = sel.value;
    const list = loraCandidates(rows, fam);
    clear(sel);
    for (const r of list) {
      sel.appendChild(el("option", {
        text: loraOption(r).label,
        // 目录芯片吃相对 dir（引擎清单那一枚）；path 是绝对路径，dirOf 兜底；mtime 吃清单 stat 那一枚
        attrs: { value: r.path, "data-dir": r.dir || dirOf(r.path), "data-mtime": String(r.mtime_ms ?? 0) },
      }));
    }
    if (keep) {
      // 存过的那一发不在候选里（模型清单没扫到、文件挪了家）：把存的这一个也列出来 ——
      // 胶囊上不能看着是空的，请求照发，内核认不出显式报错（源端画布控件同一口径）
      if (!list.some((r) => r.path === keep)) {
        sel.appendChild(el("option", {
          text: `${t("已存 · 不在候选")} · ${keep.replace(/\\/g, "/").split("/").pop() || keep}`,
          // 存的那一发是绝对路径、认不出相对目录：目录过滤开着时列不出是事实，不编；mtime 同理 = 0
          attrs: { value: keep, "data-dir": "", "data-mtime": "0" },
        }));
      }
      sel.value = keep;
    } else {
      sel.value = list.length ? list[0].path : "";
    }
    // 壳上长名字截断读不全：当前选中项的全名进悬浮 title（换一档跟着换）
    const syncTitle = (): void => { sel.title = sel.selectedOptions[0]?.label ?? ""; };
    syncTitle();
    if (!sel.dataset.titleBound) {
      sel.dataset.titleBound = "1";
      sel.addEventListener("change", syncTitle);
    }
  }

  function fillLoraRows(): void {
    for (const line of Array.from(loraList.querySelectorAll(".ns-lora-row"))) fillLoraRow(line as HTMLElement);
    loraHint.textContent = loraHintText();
    // LoRA 下拉重铺后选中项可能换了家族（换家族 / 切「显示全部」）：主模型候选跟着重算一次
    fillRole("dit");
    updateBadge();
    syncDefaultLora();
  }

  /* 出厂默认 LoRA 预填（manifest.families[].sampling.default_lora，模型根相对路径，2026-12-17）：
     换家族 / 清单到手 / 开面板重铺 LoRA 行时，家族声明了默认 LoRA、用户没动过 LoRA、当前一行
     都没有 → 预填一发（相对路径按后缀匹配绝对候选，命中才填）。引擎侧对无 lora 请求照同一条
     default_lora 自动挂（core/schema.py 的 _apply_default_lora），UI 预填只把这一发摆到脸上、
     用户可删可换（删掉引擎也照挂）。H3 出厂 8 步配 pika fl2va 即走这条；turbo 档家族
     default_lora 空串 = 不预填。 */
  /* 出厂默认 LoRA 的配对跟 DiT 变体走：切到全参考（ref2va）LoRA 也要换配对的（fl2va 的
     pika 不配 ref2va）。推导 = 文件名里的变体词替换（pika_h3_flex_<变体>_v1_bf16）；
     推导出的候选没命中就回落家族声明那一发。 */
  function pickDefaultLora(): { path: string } | null {
    const s = (o.manifest.families[fam]?.sampling ?? {}) as Record<string, unknown>;
    const dl0 = String(s.default_lora ?? "").trim();
    if (!dl0) return null;
    const cands = loraCandidates(rows, fam);
    const norm = (w: string) => w.replace(/\\/g, "/").toLowerCase();
    const hitOf = (want: string) => cands.find((r) => norm(String(r.path ?? "")).endsWith("/" + want));
    const v = variantOf(String(roleSelect["dit"]?.value ?? ""));
    const dlV = v === "ref2va" ? dl0.replace(/fl2va/i, "ref2va") : dl0;
    return hitOf(norm(dlV)) ?? hitOf(norm(dl0)) ?? null;
  }

  function syncDefaultLora(): void {
    if (loraTouched || loraBlock.hidden || !loaded) return;
    if (loraList.querySelector(".ns-lora-row")) return;
    const hit = pickDefaultLora();
    if (hit) addLoraRow(hit.path, 1, true);
  }

  /* DiT 变体与出厂 pika 配对跟随（双向）：只动**自动钉扎标记**的行（出厂预填 / 预设
     ensure / 换配对自己钉的），pika 变体词与当前 DiT 变体不一致就换成配对那一发
     （强度保留）。用户手改/手删/手加（onLoraChange 摘标记）= 手接过，不动。 */
  function syncVariantLora(): void {
    if (loraBlock.hidden || !loaded) return;
    const v = variantOf(String(roleSelect["dit"]?.value ?? ""));
    if (v !== "ref2va" && v !== "fl2va") return;
    for (const row of Array.from(loraList.querySelectorAll(".ns-lora-row"))) {
      if ((row as HTMLElement).dataset.auto !== "1") continue;
      const sel = row.querySelector("select") as HTMLSelectElement | null;
      if (!sel) continue;
      const rv = variantOf(String(sel.value ?? ""));
      if (rv === "unknown" || rv === "hybrid" || rv === v) continue;
      const strength = Number((row.querySelector("input")?.value) || 1);
      const hit = pickDefaultLora();
      if (!hit) return;
      clear(loraList);
      addLoraRow(hit.path, strength, true);
      loraHint.textContent = loraHintText();
      return;
    }
  }

  function applyFamily(next: string): void {
    fam = next;
    famSel.value = next;
    buildRoles();   // 内部重铺角色行 + LoRA 下拉
    o.onFamily?.(fam);
  }

  /** 换了一发 LoRA：它只属于另一家时主模型跟着切过去（文件名不算理由，引擎签名才算）。
   *  切家族走的是 famSel 同一条线（buildRoles + onFamily），不额外铺第二套状态。 */
  function onLoraChange(): void {
    loraTouched = true;   // 用户改/删 LoRA = 手接过，不再预填出厂默认
    // 手接过 = 摘掉自动钉扎标记：变体换配对只动带标记的行，用户的选择不碰
    for (const row of Array.from(loraList.querySelectorAll(".ns-lora-row"))) {
      delete (row as HTMLElement).dataset.auto;
    }
    const scope = loraScope();
    if (scope.length === 1 && scope[0] !== fam && o.families.includes(scope[0])) {
      applyFamily(scope[0]);
      o.onChanged?.();
      toast(tf("已选 LoRA 限定 {0} · 主模型已切到这一家", displayOf(scope[0])));
      return;
    }
    fillLoraRows();   // 内部重算主模型候选（已选 LoRA 的家族限定）
    o.onChanged?.();
  }

  function addLoraRow(seedPath = "", strength = 1, auto = false): void {
    const line = el("div", { class: "ns-lora-row" });
    if (auto) line.dataset.auto = "1";
    const sel = select(loraCandidates(rows, fam).map(loraOption));
    if (seedPath) {
      // 候选里没有（刚落位、清单还是旧份）：补「已存」一格再钉 —— 与 setRole 同一处理，
      // 否则 sel.value 认不到选项会落空（加速预设落位自动钉出厂 LoRA 这一路）。
      if (!Array.from(sel.options).some((op) => op.value === seedPath)) {
        sel.appendChild(el("option", {
          text: `${t("已存 · 不在候选")} · ${seedPath.split(/[\\/]/).pop() ?? seedPath}`,
          attrs: { value: seedPath },
        }));
      }
      sel.value = seedPath;
    }
    const strengthInput = numberInput(strength, { min: "-10", max: "10", step: "0.05" });
    strengthInput.className = "input ns-lora-strength";
    const del = el("button", {
      class: "ns-lora-del", text: "✕",
      attrs: { type: "button", title: t("移除此 LoRA") },
    });
    sel.addEventListener("change", () => onLoraChange());
    del.addEventListener("click", () => { line.remove(); onLoraChange(); });
    line.append(sel, strengthInput, del);
    loraList.appendChild(line);
    updateBadge();
  }

  /** 节点存过的那一份钉回面板（画布生成节点）：主模型认不到候选也要列在栏里，LoRA 逐条补行。
   *  家族出厂档已经铺完，这一发只改用户真改过的那几格 —— 没存过的格保持「自动」。 */
  function applySeed(seed: { models?: Record<string, string>; loras?: { path: string; strength: number }[]; platoKey?: string }): void {
    // 种子带着 LoRA = 用户存过的那几发，尊重不预填；没带 LoRA 的存稿（gen-memory 上一发、
    // 画布节点没钉 LoRA）不顶掉出厂默认预填 —— 与引擎侧自动挂同一口径（请求无 lora 引擎照
    // default_lora 挂），UI 预填只把这一发摆到脸上。种子 LoRA 行下面照补，已有行时预填自让。
    if ((seed.loras?.length ?? 0) > 0) loraTouched = true;
    for (const [role, name] of Object.entries(seed.models || {})) {
      const sel = roleSelect[role];
      if (!sel || !name) continue;
      if (!Array.from(sel.options).some((op) => op.value === name)) {
        sel.appendChild(el("option", { text: `${t("已存 · 不在候选")} · ${name}`, attrs: { value: name } }));
      }
      sel.value = name;
    }
    if (roleSelect.adapter?.value) expandAdv();   // 种子带着加速 adapter：扩展档默认展开
    if (auxRoleNames.some((k) => roleSelect[k]?.value)) expandAux();   // 种子带着非出厂 VAE：同样展开看得见
    // 种子带着 donor 投影：钉回模型面板扩展档（候选里没有照留「已存」一格）并展开看得见
    if (seed.platoKey && platoSel && pinPlatoKey(platoSel, seed.platoKey)) expandAdv();
    updateBadge();
    for (const row of seed.loras ?? []) addLoraRow(row.path, Number(row.strength) || 1);
    fillLoraRows();
  }

  loraAdd.addEventListener("click", () => { addLoraRow(); onLoraChange(); });
  famSel.addEventListener("change", () => { applyFamily(famSel.value); o.onChanged?.(); });

  // 带 LoRA 的存稿才在 buildRoles 之前就钉住 loraTouched（home 卡预载清单时 buildRoles 即触预填，
  // 晚一步就顶不掉）；没带 LoRA 的存稿不钉，出厂默认预填照走。
  if (o.seed && (o.seed.loras?.length ?? 0) > 0) loraTouched = true;
  buildRoles();
  if (o.seed) applySeed(o.seed);
  /** 清单到手就重铺角色行与 LoRA 行（面板不等它才铺：家族 / 尺寸 / 参数只吃 manifest）。 */
  function adoptRows(list: ModelLibraryRow[]): void {
    if (disposed) return;
    rows = list ?? [];
    loaded = true;
    for (const role of Object.keys(roleSelect)) fillRole(role);
    fillLoraRows();
    if (platoSel) fillPlatoKeys(platoSel, rows);
    syncPlatoHint();
    o.onLoaded?.();
  }
  function adoptRowsFailure(exc: unknown): void {
    if (disposed) return;
    loaded = true;
    scanNote = exc instanceof EngineError ? tf("模型列表读取失败：{0}", exc.code) : t("模型列表读取失败");
    for (const role of Object.keys(roleSelect)) fillRole(role);
    fillLoraRows();
    syncPlatoHint();
  }
  if (Array.isArray(o.modelRows)) {
    // 清单已经在手（首页卡片弹窗开局铺好了 LoRA 候选）：回调照发一次，页面按「已加载」重铺自己的显隐
    adoptRows(o.modelRows);
  } else if (o.modelRows) {
    // 在飞的那一发（首页卡片弹窗开局就发了，不等它）：行一到就重铺，扫描期间面板照铺照用
    o.modelRows.then(adoptRows).catch(adoptRowsFailure);
  } else {
    // 生成页 / 画布节点：吃共用缓存那一发（并发开多颗面板只打一次后端）
    libraryRows(true).then(adoptRows).catch(adoptRowsFailure);
  }

  return {
    el: host.el,
    panel,
    family: () => fam,
    models: () => {
      const out: Record<string, string> = {};
      for (const [role, sel] of Object.entries(roleSelect)) {
        if (sel.value) out[role] = sel.value;
      }
      return out;
    },
    loras: () => {
      const out: { path: string; strength: number }[] = [];
      for (const line of Array.from(loraList.querySelectorAll(".ns-lora-row"))) {
        const path = line.querySelector("select")?.value ?? "";
        const st = line.querySelector(".ns-lora-strength") as HTMLInputElement | null;
        if (!path) continue;
        out.push({ path, strength: Number(st?.value ?? "1") || 1 });
      }
      return out;
    },
    dit: () => roleSelect.dit?.value
      ?? (o.manifest.families[fam]?.roles ?? []).find((r) => r.role === "dit")?.default ?? "",
    pairingNote,
    adapterVariant: () => {
      const sel = roleSelect.adapter?.value ?? "";
      if (!sel) return "";
      // 选项值是文件名（fillRole 的口径）；存过的那一格可能是路径 —— 两条都认
      const row = rows.find((r) => r.name === sel || r.path === sel);
      return String(row?.adapter_variant ?? "");
    },
    platoKey: () => platoSel?.value ?? "",
    setPlatoKey: (v) => {
      if (!platoSel || !pinPlatoKey(platoSel, v)) return false;
      expandAdv();
      return true;
    },
    setFamily: (next: string) => {
      // 程序侧换家族：认家族表里的名字，认不到就当没这回事（不铺一个内核不认的家族进请求体）
      if (!next || next === fam || !o.families.includes(next)) return;
      applyFamily(next);
    },
    setRoleFilter: (role, fn) => {
      if (fn) roleFilter[role] = fn; else delete roleFilter[role];
      fillRole(role);
    },
    refresh: () => { for (const role of Object.keys(roleSelect)) fillRole(role); },
    roleNames: (role: string) => {
      const sel = roleSelect[role];
      if (!sel) return [];
      return Array.from(sel.options).map((op) => op.value).filter((v) => v !== "");
    },
    applySeed,
    provider: () => providerSel?.value ?? "",
    setProvider: (v: string) => {
      if (!providerSel || !o.provider) return;
      if (!o.provider.options.some((op) => op.value === v)) return;
      providerSel.value = v;
      updateBadge();
    },
    setRole: (role: string, name: string) => {
      const sel = roleSelect[role];
      if (!sel) return false;
      if (name && !Array.from(sel.options).some((op) => op.value === name)) {
        sel.appendChild(el("option", { text: `${t("已存 · 不在候选")} · ${name}`, attrs: { value: name } }));
      }
      sel.value = name;
      // 程序侧钉 DiT（模式切换 / 预设那一发）也走变体换配对：出厂预填态的 LoRA 行
      // 跟到 ref2va 配对（手接过不动）；change 事件只覆盖手选那一拍
      if (role === "dit") syncVariantLora();
      // 程序侧钉（加速预设那一发）不自动展开扩展档：预设 chip 上已经写着选了哪套，
      // 钉住的行收在「扩展」里才不占这一屏；用户手选那一格才展开（见 roleRow 的 change）
      updateBadge();
      return true;
    },
    setRowHidden: (role: string, hidden: boolean) => {
      const row = roleRowEl[role];
      if (row) row.hidden = hidden;
    },
    setPlatoHidden: (hidden: boolean) => {
      if (platoRowEl) platoRowEl.hidden = hidden;
    },
    setAdvVisibility: (extVisible: boolean, chrome: boolean) => {
      if (!advToggle || !advBox) return;
      advToggle.hidden = !(extVisible && chrome);
      // 预设拥有扩展行（chrome=false）：盒直接摆开；基线（chrome=true）：盒回默认收起；
      // 没扩展行可摆：一起收
      advBox.hidden = !extVisible || chrome;
    },
    setLoraHidden: (hidden: boolean) => {
      loraBlock.hidden = hidden || !loraCap;
    },
    clearLoras: () => {
      loraTouched = true;   // 手接过：出厂默认 LoRA 预填不再把行补回来（VDN 互斥那一面）
      clear(loraList);
      loraHint.textContent = loraHintText();
      fillRole("dit");
      updateBadge();
    },
    ensureDefaultLora: () => {
      const hit = pickDefaultLora();
      if (!hit) return false;
      if (loraPaths().includes(hit.path)) return true;
      addLoraRow(hit.path, 1, true);
      return true;
    },
    dispose: () => { disposed = true; host.dispose(); },
  };
}

/* ---------------- 生成参数胶囊组：出图页 / 出片页 / 画布生成节点共用这一件 ----------------
 *
 * 三枚胶囊（模型家族 + 尺寸 + 参数，出片多一枚时长）与参数面板全部从这一处出：
 * 绘画页 / 出视频页 / 画布上的生成节点吃的是同一副控件，档位、家族出厂档与请求体键一份实现。
 * 页面只交这一发的上下文（家族表、manifest、存过的参数、换家族之后要重铺的东西）。
 */

export type GenChipKind = "image" | "video";

/** 胶囊组里的行（出片页按生成模式控显隐：锚点噪声 / TAE / 放大 / 音轨；
 *  donor 投影住模型面板扩展档，不在这一份） */
export interface GenParamRows {
  quant: HTMLElement;
  attn: HTMLElement;
  negative: HTMLElement;
  keyframeNoise: HTMLElement;
  audio: HTMLElement;
  /** TeaCache 步间缓存：档位行按家族词表 step_cache_modes 显隐（只有一档收掉）。
   *  阈值不给用户选（引擎先落家族 step_cache_default_threshold） */
  stepCache: HTMLElement;
  /** two-pass 精修（出片专属）：按家族能力位 capabilities.two_pass 显隐（H3 唯一） */
  twoPass: HTMLElement;
}

/** 面板里的控件本体（页面的 metaText 与显隐逻辑都读这一份现值） */
export interface GenParamControls {
  width: HTMLInputElement;
  height: HTMLInputElement;
  steps: HTMLInputElement;
  cfg: HTMLInputElement;
  seed: HTMLInputElement;
  shift: HTMLInputElement;
  sampler: HTMLSelectElement;
  scheduler: HTMLSelectElement;
  attn: HTMLSelectElement;
  quant: HTMLSelectElement;
  negative: HTMLTextAreaElement;
  fps: HTMLInputElement;
  audio: HTMLSelectElement;
  keyframeNoise: HTMLInputElement;
  /** TeaCache 步间缓存档位（出图出片共用）：词表住家族声明 step_cache_modes（H3 = off/tea），
   *  applyFamily 重铺；阈值不发（引擎落家族 step_cache_default_threshold） */
  stepCache: HTMLSelectElement;
  /** 时长 chip 的现值就是帧数（秒数只上壳，帧数进请求） */
  duration: HTMLSelectElement;
  /** two-pass 精修档（出片专属，能力位门控显隐） */
  twoPass: HTMLSelectElement;
}

/** 递给页面 onFamily 的那一份（工厂还在建，页面拿不到返回值 —— 显隐重铺要的东西由这里交） */
export interface GenParamHost {
  rows: GenParamRows;
  controls: GenParamControls;
  family: () => string;
  frames: () => number;
  seconds: () => number;
  /** 分组标题的显隐联动：一组里的行全收掉时组标题跟着收（出片页 applyMode 按模式收行，尾上调） */
  syncGroups: () => void;
  /** 声明 DiT 档格被手动改过 / 存过的档钉回：自动匹配从这一刻起不再跟（用户选的算数） */
  markQuantManual: () => void;
}

export interface GenParamChips extends GenParamHost {
  /** chip 行的三枚（出片的时长 chip 排在尺寸之后）：画布按两行铺，页面按序 append */
  chips: { model: HTMLElement; size: HTMLElement; duration: HTMLElement | null; param: HTMLElement; preset: HTMLElement };
  model: ModelPanelHandle;
  /** 这一发的权威值：写进画布节点 metadata.params 的就是这一份 */
  values: () => GenParamSeed;
  /** 引擎请求体的那几键（不含 prompt / refs / 素材）：页面与画布运行链都吃这一份 */
  payload: () => Record<string, unknown>;
  /** 家族出厂档写进面板之后回填壳上的关键值（壳不能停在代码里那一格） */
  sync: () => void;
  /** 换家族 = 把面板铺成这一家能吃的那一套（页面建完就发一次） */
  applyFamily: () => void;
  /** 步间缓存行的摆处联动：tea 档选中时从「更多参数」提出来摆进采样组（回 off 放回收起档） */
  syncStepCachePlacement: () => void;
  /** 步间缓存整档联动：摆处 + 预设 chip 双向同步（手选 tea / 回 off 都跟 chip 对账） */
  syncStepCacheRow: () => void;
  /** Two Pass 行摆处联动：开档选中时从「更多参数」提出来摆进采样组（关档放回收起档） */
  syncTwoPassPlacement: () => void;
  /** 应用一套加速预设（一键设置）：id = "" / 缺省 = 默认档（清掉加速权重、
   *  采样档回家族出厂）；预设不适用（没声明 / 没候选 / 还在扫描）返 false 并静默回退 */
  applyPreset: (id: string, silent?: boolean) => boolean;
  /** 当前预设 id（"" = 默认） */
  preset: () => string;
  dispose: () => void;
}

/** 一档数字钉回面板：认不出数就不动这一格；有界（面板attrs / 引擎契约）的夹进界内，
 *  比发一个引擎要拒的值好（`size_not_aligned` / `steps_invalid` 那几条是引擎显式拒的）。 */
function pinNumber(input: HTMLInputElement, raw: unknown, min?: number, max?: number): boolean {
  const n = Number(raw);
  if (!Number.isFinite(n)) return false;
  const bound = (v: string): number | undefined => {
    const s = String(v ?? "").trim();
    if (!s) return undefined;
    const b = Number(s);
    return Number.isFinite(b) ? b : undefined;
  };
  const lo = min ?? bound(input.min);
  const hi = max ?? bound(input.max);
  let val = n;
  if (lo !== undefined && val < lo) val = lo;
  if (hi !== undefined && val > hi) val = hi;
  input.value = String(val);
  return true;
}

/** 一档选择钉回面板：**只认这一家此刻列得出来的那一格**（家族出厂档在 applyFamily 里重铺过
 *  采样核 / 调度器 / DiT 档的可选值），存过的档不在表里（换家族了、词表变了）就不动 ——
 *  落出厂档比发一个 `sampler_not_allowed` 强。 */
function pinSelect(sel: HTMLSelectElement, raw: unknown): boolean {
  const v = String(raw ?? "");
  if (!v) return false;
  if (!Array.from(sel.options).some((op) => op.value === v)) return false;
  sel.value = v;
  return true;
}

/** 把存过的投影 key 值钉进下拉：候选里没有就补一格「已存 · 不在候选」（LoRA 行同一口径）——
 *  用户存过的显式选择不因为清单没扫到 / 文件挪了家就悄悄丢；请求照发，引擎认不出显式报
 *  （`plato_key_missing` / `plato_key_invalid`）。 */
function pinPlatoKey(sel: HTMLSelectElement, raw: unknown): boolean {
  const v = String(raw ?? "").trim();
  if (!v) return false;
  if (!Array.from(sel.options).some((op) => op.value === v)) {
    sel.appendChild(el("option", {
      text: `${t("已存 · 不在候选")} · ${v.replace(/\\/g, "/").split("/").pop() || v}`,
      attrs: { value: v },
    }));
  }
  sel.value = v;
  return true;
}

/** 重铺投影 key 下拉的候选：候选 = 模型清单里角色 `plato_keys`、模型根 `plato_keys/` 直挂的
 *  `*.safetensors` 行（`.hiddens.pt` 快照是重解料不是 key，不进下拉；嵌套目录的裸名解析不到，
 *  也不进）。选项值 = 裸名 —— 家族侧 `_resolve_plato_key` 的裸名解析落的正是模型根那一层。
 *  现值保留：在候选里就直选，不在就照留「已存」一格（fillPlatoKeys 在清单到手那一下跑）。 */
function fillPlatoKeys(sel: HTMLSelectElement, list: ModelLibraryRow[]): void {
  const keep = sel.value;
  const names: string[] = [];
  for (const r of list ?? []) {
    const name = String(r.name ?? "");
    if ((r.role ?? "") !== "plato_keys") continue;
    if (String(r.dir ?? "") !== "plato_keys") continue;
    if (!/\.safetensors$/i.test(name) || names.includes(name)) continue;
    names.push(name);
  }
  clear(sel);
  sel.appendChild(el("option", { text: t("自动（完整塔）"), attrs: { value: "" } }));
  for (const name of names) sel.appendChild(el("option", { text: name, attrs: { value: name } }));
  pinPlatoKey(sel, keep);
}

/** 把存过的这一发钉回面板（家族出厂档铺完**之后**跑）：
 *  `genParamChips({seed})` 在构造里按 seed 铺宽高 / 步数 / 种子 / 帧数 / LoRA，末尾那一发
 *  `applyFamily()` 会把 shift、采样核、调度器、DiT 档、fps、锚点噪声按家族声明**重铺**掉，
 *  负向提示与 TAE / 放大 / 音轨也不从 seed 走 —— 少这一发，「记住最近用的参数」就只剩一半
 *  （画布节点存过的那一份同样吃这一发，三处一起补齐）。
 *  交回钉上了哪几格（调用方要说「接上次的参数」钉到哪一步）。 */
export function applyStoredValues(o: { chips: GenParamChips; seed?: GenParamSeed }): string[] {
  const s = o.seed || {};
  const c = o.chips.controls;
  const rows = o.chips.rows;
  const pinned: string[] = [];
  if (pinNumber(c.width, s.width, 64, 2048)) pinned.push("width");
  if (pinNumber(c.height, s.height, 64, 2048)) pinned.push("height");
  if (pinNumber(c.steps, s.steps, 1, 150)) pinned.push("steps");
  if (pinNumber(c.cfg, s.cfg)) pinned.push("cfg");
  if (pinNumber(c.seed, s.seed, 0)) pinned.push("seed");
  if (pinNumber(c.shift, s.shift, 0)) pinned.push("shift");
  if (pinSelect(c.sampler, s.sampler)) pinned.push("sampler");
  if (pinSelect(c.scheduler, s.scheduler)) pinned.push("scheduler");
  if (!rows.attn.hidden && pinSelect(c.attn, s.attn)) pinned.push("attn");
  if (!rows.quant.hidden && pinSelect(c.quant, s.quant)) {
    // 存过的档 = 用户钉过的显式选择：声明手动，自动匹配之后不再顶掉它
    o.chips.markQuantManual();
    pinned.push("quant");
  }
  // 提供方档钉回：记忆 / 节点存档里的显式选择压过缺省（setProvider 认 option 表，认不到不动）
  if (s.provider && o.chips.model.provider() !== s.provider) {
    o.chips.model.setProvider(s.provider);
    if (o.chips.model.provider() === s.provider) pinned.push("provider");
  }
  if (!rows.negative.hidden && typeof s.negative === "string") {
    c.negative.value = s.negative;
    pinned.push("negative");
  }
  if (pinNumber(c.fps, s.fps, 1, 240)) pinned.push("fps");
  // 时长 chip（出片）：选项值就是帧数（网格对齐过）；存过的帧数不在表里就不动（pinSelect 同口径）
  if (o.chips.chips.duration && typeof s.frames === "number"
    && pinSelect(o.chips.controls.duration, s.frames)) {
    pinned.push("frames");
  }
  if (!rows.audio.hidden && pinSelect(c.audio, s.audio === undefined ? "" : s.audio ? "true" : "false")) pinned.push("audio");
  if (!rows.twoPass.hidden && s.two_pass !== undefined) {
    c.twoPass.value = s.two_pass ? "true" : "false";
    o.chips.syncTwoPassPlacement();
    pinned.push("two_pass");
  }
  if (!rows.keyframeNoise.hidden && pinNumber(c.keyframeNoise, s.keyframe_noise, 0.001, 1)) {
    pinned.push("keyframe_noise");
  }
  // donor 投影住模型面板的扩展档：存过的 key 从那里钉回（出图家族 / 能力位没验收钉不上，不算钉过）
  if (o.chips.model.setPlatoKey(s.plato_key)) pinned.push("plato_key");
  /* 步间缓存：钉档（tea 那档把行提出来摆进采样组，否则收着看不到）+ chip 同步 */
  if (!rows.stepCache.hidden && pinSelect(c.stepCache, s.step_cache)) o.chips.syncStepCacheRow();
  /* 加速预设最后钉：它会顶掉采样核 / 调度器 / 步数 / shift，先钉这几格再被顶是白钉。
     清单没到手（角色候选判不出）就静默跳过 —— 页面侧 onLoaded 到手后补钉一发。 */
  if (typeof s.preset === "string" && s.preset && o.chips.applyPreset(s.preset, true)) pinned.push("preset");
  // 壳上的关键值（步数 / CFG / 种子 / 尺寸 / 时长）跟着钉回去的那几格重铺一遍
  o.chips.sync();
  return pinned;
}

/** 预设落到生成页的那一发（首页卡 → `#/<page>?preset=<id>` → 页面起手）：
 *  家族 / 角色权重 / LoRA / 尺寸 / 步数 / 种子由 `genParamChips({seed})` 铺好（画布生成节点同一件），
 *  这里补三件事——存过的那几格钉回面板（DiT 档 / 采样核 / 调度器 / shift / 注意力，家族声明
 *  铺完才钉得对）、预填提示词落进框里、说一句「已应用」。
 *  档位认不出（家族换了 quant_formats、老预设写了个别档）就不动这一格：落出厂档比发一个引擎要拒的值好。 */
export function applyGenPreset(o: {
  chips: GenParamChips;
  seed?: GenParamSeed;
  prompt?: string;
  promptField: HTMLTextAreaElement;
  label: string;
  /** 哪一面的预设（出图 / 出片）：首页卡的标题就叫「出图预设 / 出片预设」，这一句别重复一遍 */
  kindLabel: string;
}): void {
  applyStoredValues({ chips: o.chips, seed: o.seed });
  if (String(o.prompt ?? "").trim()) o.promptField.value = o.prompt as string;
  toast(tf("已应用{0}预设「{1}」", o.kindLabel, o.label));
}

export function genParamChips(o: {
  kind: GenChipKind;
  families: string[];
  manifest: Manifest;
  /** 存过的这一发（画布节点从 metadata 还原）：空 = 落家族出厂与引擎契约默认 */
  seed?: GenParamSeed;
  /** 家族胶囊的悬浮（出片页要说清「DiT 按模式的变体在下方提示」） */
  title?: string;
  /** 换家族之后页面还要重铺的东西（出片页的生成模式档） */
  onFamily?: (host: GenParamHost) => void;
  /** 模型清单到手（出片页要按模式重收窄 DiT 候选） */
  onLoaded?: () => void;
  /** 加速预设应用成功之后回一次（出片页按 t2vaOnly 切模式 / 清锚点与参考素材） */
  onPreset?: (id: string) => void;
  /** 任何一格参数动了都通知一次（画布把这一发写回节点 metadata.params） */
  onChanged?: () => void;
  /** 已读到手（或在飞）的模型清单：家族面板开局就铺得出 LoRA 候选（首页卡片弹窗） */
  modelRows?: ModelLibraryRow[] | Promise<ModelLibraryRow[]>;
  /** 引擎提供方档（出片页 P2 双家）：透传 modelPanel —— 面板底部铺「引擎提供方」一格 */
  provider?: Parameters<typeof modelPanel>[0]["provider"];
}): GenParamChips {
  const isVideo = o.kind === "video";
  const sizeChoices = isVideo ? VIDEO_SIZE_CHOICES : IMAGE_SIZE_CHOICES;
  const seedIn: GenParamSeed = o.seed || {};
  /* 出厂档（宽高 / 步数）只有 kind 级的一份（lib/gen-params）：家族声明随后会覆盖步数与 shift，
     画布卡面摘要读的也是同一份 —— 这里写死一份，卡面与胶囊就会显两个数。 */
  const def = isVideo ? GEN_KIND_DEFAULTS.video : GEN_KIND_DEFAULTS.image;

  const width = numberInput(seedIn.width && seedIn.width > 0 ? seedIn.width : def.width, { min: "64", step: "32" });
  const height = numberInput(seedIn.height && seedIn.height > 0 ? seedIn.height : def.height, { min: "64", step: "32" });
  /* 步数的出厂档住在家族声明里（sampling.default_steps，Krea2 Turbo 8 步 / Q21 25 步）：
     少步蒸馏档与常规家族的出厂档不是一回事，写死在这一件里就是每个家族一张卡。
     手改过、或节点里存过这一格就不再跟随换家族 —— 换家族不该把用户调好的步数顶掉。 */
  const steps = numberInput(seedIn.steps && seedIn.steps >= 1 ? seedIn.steps : def.steps, { min: "1", max: "150" });
  let stepsTouched = Number(seedIn.steps ?? 0) >= 1;
  steps.addEventListener("input", () => { stepsTouched = true; });
  /* 家族把 CFG 钉死一个值（Krea2 Turbo 恒 1.0）时这一格不可调 —— 壳上铺「CFG 1」没有信息量，
     铺它占的是这一行最贵的一格（seed 同理：0 = 不固定，铺它也是白铺）。 */
  let cfgFixed = false;
  const cfg = numberInput(seedIn.cfg && seedIn.cfg > 0 ? seedIn.cfg : 1, { min: "1", step: "0.1" });
  const seed = numberInput(seedIn.seed && seedIn.seed > 0 ? seedIn.seed : 0);
  const shift = numberInput(seedIn.shift && seedIn.shift > 0 ? seedIn.shift : (isVideo ? 12 : 1),
    { step: isVideo ? "0.5" : "0.1" });
  const sampler = select([{ value: "euler", label: "euler" }]);
  const scheduler = select([{ value: "simple", label: "simple" }]);
  const attn = select([
    { value: "flex", label: ATTN_LABEL.flex },
    { value: "segmented", label: ATTN_LABEL.segmented },
  ]);
  /* DiT 档：词表住在家族 quant_formats 里（核心不写词表），一档 = 一条装载路：
     int8/fp8/nvfp4 = 对应码制直挂 GEMM（要对应码制的文件），bf16 = 反量化后前向。
     档默认自动匹配（syncQuantFromDit）：跟当前选中 DiT 文件的 header 码制事实走，
     选了文件就不用再手挑档；用户真改了档（quantManual）才停跟。 */
  const quant = select([
    { value: "int8", label: QUANT_LABEL.int8 },
    { value: "bf16", label: "bf16" },
  ]);
  let quantManual = false;
  let ditRows: ModelLibraryRow[] = [];
  /** 模型清单到手了没有：加速预设方案的角色候选要它才判得了（没到手先禁用说「扫描中」） */
  let libLoaded = false;
  quant.addEventListener("change", () => { quantManual = true; });
  const quantRow = paramRow(t("DiT 档"), quant);
  const attnRow = paramRow(t("注意力"), attn);
  const negative = textarea(seedIn.negative ?? "", 2);
  const negativeRow = paramRow(t("负向提示"), negative);
  /* 出片专属的格：锚点噪声与音轨按家族能力位给。TAE / 潜空间放大不在面板放出
     （无签名候选纯干扰；引擎侧能力位与 CLI 入口保留），请求恒落出厂档。 */
  const fps = numberInput(seedIn.fps && seedIn.fps > 0 ? seedIn.fps : 24);
  const audio = select([
    { value: "true", label: t("出音轨") },
    { value: "false", label: t("静音") },
  ]);
  audio.value = seedIn.audio === false ? "false" : "true";
  const audioRow = paramRow(t("音轨"), audio);
  const keyframeNoise = numberInput(seedIn.keyframe_noise ?? 0.999, { step: "0.001" });
  const keyframeNoiseRow = paramRow(t("锚点噪声"), keyframeNoise);
  /* two-pass 精修（出片专属）：能力位 capabilities.two_pass 门控显隐（applyFamily 里收），
     选项关/开；v1 路线细则（simple / 8 步 / %64 画布）引擎侧执法，UI 只发意图。 */
  const twoPass = select([
    { value: "false", label: t("关") },
    { value: "true", label: "Two Pass" },
  ]);
  twoPass.value = seedIn.two_pass ? "true" : "false";
  twoPass.title = t("首遍半画布 -> 2x latent 上采样 -> 重噪 -> N 步精修 @目标画布");
  const twoPassRow = paramRow("Two Pass", twoPass);
  /* 家族声明的默认锚点噪声（manifest.families[].video_sampling.keyframe_noise，H3 = 0.999）：
     这一发要留的就是「锚点那一帧的加噪强度」，默认值不该由前端猜 —— 清空了这一格就落回出厂那发。 */
  keyframeNoise.addEventListener("input", () => { if (!(Number(keyframeNoise.value) > 0)) keyframeNoise.value = "0.999"; });
  /* donor 投影（Plato Keys）不在参数面板铺行：它是模型侧资产（key 落模型根 plato_keys/，
     donor 塔由 key 元数据记录），住模型面板的「扩展」档（modelPanel platoKeys，家族能力位
     capabilities.plato_keys 门控）。values()/payload() 读 model.platoKey()，
     存档钉回走 model.setPlatoKey（applyStoredValues）。 */
  /* TeaCache 步间缓存（出图出片共用）：档位词表住家族声明 step_cache_modes（核心不写词表，
     applyFamily 重铺），这里先落 off 出厂。阈值不给用户选：不发阈值键，引擎先落家族
     step_cache_default_threshold（需开窗标定，UI 摆一格只会摆错）。 */
  const stepCache = select([{ value: "off", label: STEP_CACHE_LABEL.off }]);
  stepCache.title = t("off = 跑满步（数值逐位同既往）；tea = 输入侧漂移累积过阈值就跳步、复用上一速度场（提速，画质轻微漂移）");
  const stepCacheRow = paramRow(t("步间缓存"), stepCache);
  /* 加速预设（一键设置）：VDN 8 步 / pi-Flow 少步 / TeaCache 步间缓存这一组加速组合 ——
     点一套就把角色权重 + 采样核 / 调度器 / 步数 / shift 一次钉好。词表住 lib/gen-presets
     （可用性由 manifest 的 roles / steps_by_scheduler / step_cache_modes 与本机候选判，
     这一层不写家族名也不写文件名）。默认 = 不挂加速权重，基座直跑。
     住胶囊行（跟模式 / 尺寸同一排：不打开面板就换得到），不进模型面板。 */
  /* 加速预设 chip 走 chipPanel 那副浮层（不是原生 select）：Kilo 式菜单会话里悬浮到这颗
     也要浮出 —— 原生下拉程序化开不了，列表行自己铺（可用性同 fillPresets 那一套判）。 */
  const presetListBody = el("div", { class: "ns-chip-list-wrap" }, [el("div", { class: "ns-chip-list" })]);
  const presetChip = chipPanel({
    label: t("加速预设"),
    title: t("一键加速预设：VDN 8 步蒸馏 / pi-Flow 少步蒸馏 / TeaCache 步间缓存等；可用性由家族声明与本机候选判"),
    // 档名都是短词：宽度随内容收（max-content），不铺到参数面板那一档宽
    panelClass: "ns-chip-list-panel-auto",
    body: presetListBody,
    onPanelOpen: () => fillPresetList(),
  });
  const rows: GenParamRows = { quant: quantRow, attn: attnRow, negative: negativeRow, keyframeNoise: keyframeNoiseRow, audio: audioRow, stepCache: stepCacheRow, twoPass: twoPassRow };
  const controls: GenParamControls = {
    width, height, steps, cfg, seed, shift, sampler, scheduler, attn, quant, negative, fps, audio, keyframeNoise,
    stepCache, twoPass,
    duration: null as unknown as HTMLSelectElement,
  };
  /* 步间缓存档位行显隐只跟家族词表走（applyFamily）；阈值不给用户选，无联动可收 */

  const host: GenParamHost = {
    rows,
    controls,
    family: () => model.family(),
    frames: () => Number(controls.duration.value) || 0,
    seconds: () => Number(secondsOfFrames(Number(controls.duration.value), Number(fps.value))) || 0,
    syncGroups,
    markQuantManual: () => { quantManual = true; },
  };

  const fams = o.families.length ? o.families : [""];
  const startFam = seedIn.family && fams.includes(seedIn.family) && o.manifest.families[seedIn.family]
    ? seedIn.family : fams[0];
  /* 模型面板的回调会比 `model` 落位早一拍：`modelRows` 给数组时 `adoptRows` 在 modelPanel
     构造里同步跑，`onLoaded` 那时就发 —— syncAdapterPairing 读 `model`，直着调会撞 TDZ。
     落位后开闸；构造里那一拍由构造末尾的 applyFamily() 补铺（它自己调 sync）。 */
  let pairingReady = false;
  /* 构造末尾那一发 applyFamily 里的自动匹配不通知 onChanged（页面还没接完回调）；
     开闸之后的自动匹配才写回画布节点存档。 */
  let ready = false;
  const model = modelPanel({
    label: t("模型家族"),
    families: fams,
    manifest: o.manifest,
    value: startFam,
    title: o.title ?? (isVideo
      ? t("内核自定义：生成家族 + 各角色权重 + LoRA（只发你改过的那几格；DiT 按模式的变体在下方提示）")
      : t("内核自定义：生成家族 + 各角色权重 + LoRA（只发你改过的那几格）")),
    seed: { models: seedIn.models, loras: seedIn.loras, platoKey: seedIn.plato_key },
    // donor 投影行住模型面板「扩展」档（出片专属；家族能力位门控在 modelPanel 里）
    platoKeys: isVideo,
    provider: o.provider,
    modelRows: o.modelRows,
    // adapter 那一格动了 = 配对档重收（调度器选项 / 步数窗口 / D7 的 TAE·放大显隐）
    onChanged: () => { if (pairingReady) syncAdapterPairing(true); checkPresetConflict(); o.onChanged?.(); },
    // 加速角色手选那一拍就对账（反向切换：手选无 ⇒ 在场预设落回默认档 + 采样回家族出厂）
    onRoleChange: (role) => { if (role === "adapter" || role === "vdn_stage") checkPresetConflict(); },
    // 清单到手才有 `adapter_variant` 可认（dwd 显隐）：重收一次配对
    onLoaded: () => { if (pairingReady) syncAdapterPairing(); o.onLoaded?.(); },
    // 出厂档（家族步数 / CFG 区间 / 采样档 / DiT 档）要在壳上同步可见：applyFamily 写的是
    // .value（不吃事件），壳上的关键值必须自己回填，否则初始显代码里的 25 步、点开面板才见 8 步
    onFamily: () => { applyFamily(); paramChip.setValue(paramChipText()); },
  });
  pairingReady = true;

  /* 比例名进每行悬浮（列表层的行直接吃 title；壳上只铺像素对 —— 「1024×1024 · 方 1:1」
     「480×256 · 横 16:9」这种长标签顶开整行） */
  const sizeTitle = new Map(sizeChoices.map(([w, h, label]) =>
    [`${w},${h}`, isVideo
      ? tf("{0} · 比例 {1} · 短边 {2}", `${w}×${h}`, label, String(Math.min(w, h)))
      : tf("{0} · 比例 {1} · 长边 {2}", `${w}×${h}`, label, String(Math.max(w, h)))]));
  /* 二十档尺寸塞不进原生下拉（系统下拉一次铺满整档、占半屏还没有行距可言）—— 走 chipList：
     可滚列表层，行有行距与悬浮/选中档，钉住高度内部滚 */
  const sizeChip = chipList({
    label: t("尺寸"),
    items: [
      ...sizeChoices.map(([w, h]) => ({
        value: `${w},${h}`, label: `${w}×${h}`, title: sizeTitle.get(`${w},${h}`),
        // 朝向记号：横 / 竖 / 方，列表行与胶囊壳上各打一枚，比比例名先认出来
        icon: w > h ? "orient-land" : w < h ? "orient-port" : "orient-sq",
      })),
      { value: "custom", label: t("自定义") },
    ],
    value: `${width.value},${height.value}`,
    title: isVideo
      ? t("出片尺寸：全部 32 对齐 · 选「自定义」弹窗填宽高")
      : t("出图尺寸：全部 32 对齐 · 选「自定义」弹窗填宽高"),
    onChange: (v) => {
      // 「自定义」走弹窗（宽高不在参数面板里铺行了）：填完写回权威值，chip 落回「自定义」
      if (v === "custom") {
        void promptCustomSize({
          title: t("自定义尺寸（64~2048，全部 32 对齐）"),
          width: Number(width.value),
          height: Number(height.value),
        }).then((box) => {
          if (!box) return;
          width.value = String(box.w);
          height.value = String(box.h);
          syncSizeChip();
          o.onChanged?.();
        });
        return;
      }
      const [w, h] = v.split(",").map(Number);
      width.value = String(w);
      height.value = String(h);
      // 壳跟权威值同步：程序化赋值不吃 change 事件，不在这里补一句壳就停在旧档上
      // （看着像「选了不管用」）—— 鼠标点行与键盘回车选行同走这一条
      syncSizeChip();
      o.onChanged?.();
    },
  });
  /** 宽高是权威值：手改之后 chip 落回「自定义」，chip 与参数面板不打架。 */
  function syncSizeChip(): void {
    const hit = sizeChoices.find(([w, h]) => w === Number(width.value) && h === Number(height.value));
    sizeChip.setValue(hit ? `${hit[0]},${hit[1]}` : "custom");
  }
  width.addEventListener("change", () => { syncSizeChip(); o.onChanged?.(); });
  height.addEventListener("change", () => { syncSizeChip(); o.onChanged?.(); });

  /* 时长档 = 秒数（5/8/10/12/15）：帧数不在这一行填 —— 家族声明的 frames_rule 网格上算出
     最接近 秒数 × fps 的合法值，壳上只显秒数，帧数进悬浮，越界由引擎 frames_invalid 显式拒。 */
  const gridOf = (): number[] => frameGridOf(o.manifest.families[model.family()]?.video_sampling).values;
  const durItems = (): { value: string; label: string; title: string }[] => {
    const grid = gridOf();
    return SECOND_CHOICES.map((sec) => {
      const frames = framesForSeconds(sec, Number(fps.value), grid);
      return {
        value: String(frames),
        label: tf("{0} 秒", sec),
        title: tf("{0} 秒 × {1} fps → 网格取 {2} 帧（{3}s）", String(sec), fps.value, String(frames),
          secondsOfFrames(frames, Number(fps.value))),
      };
    });
  };
  /* 时长 chip 也走 chipPanel 浮层（Kilo 式悬浮切换要整行都是浮层；原生 select 程序化
     开不了）。档表由 fillDuration 按家族网格铺；controls.duration 仍是 pinSelect / 存参
     读写的那一位「值 + options + change」（shim，不是真 select）。 */
  const durListBody = el("div", { class: "ns-chip-list-wrap" }, [el("div", { class: "ns-chip-list" })]);
  let durItemsCur: { value: string; label: string; title: string }[] = [];
  let durCur = "0";
  const durChip = chipPanel({
    label: t("时长"),
    title: t("时长只列秒数：帧数按家族的 frames_rule 网格取最近合法值，越界由引擎 frames_invalid 显式拒绝"),
    panelClass: "ns-chip-list-panel-auto",
    body: durListBody,
    onPanelOpen: () => fillDurationList(),
  });
  const durChangeCbs: (() => void)[] = [];
  const durShim = {
    get value(): string { return durCur; },
    set value(v: string) {
      durCur = v;
      durChip.setValue(durItemsCur.find((it) => it.value === v)?.label ?? "");
    },
    get options(): { value: string }[] { return durItemsCur.map((it) => ({ value: it.value })); },
    addEventListener(_type: string, cb: () => void): void { durChangeCbs.push(cb); },
  } as unknown as HTMLSelectElement;
  controls.duration = durShim;   // 面板与时长档都读这一位，先接上再铺档
  /** 浮层铺行：当前档 is-on；点击落档并走 change 回调（攒档 / 壳值同一发） */
  function fillDurationList(): void {
    const list = durListBody.querySelector(".ns-chip-list") as HTMLElement;
    list.replaceChildren(...durItemsCur.map((it) => {
      const row = el("button", {
        class: `ns-chip-list-row${it.value === durCur ? " is-on" : ""}`,
        attrs: { type: "button", title: it.title },
        text: it.label,
      }) as HTMLButtonElement;
      row.addEventListener("click", () => {
        durChip.close();
        durCur = it.value;
        durChip.setValue(it.label);
        for (const cb of durChangeCbs) cb();
      });
      return row;
    }));
  }
  /** 网格与帧率重铺一遍时长档：存过的帧数还在格上就留着，认不出格才落第一档 */
  function fillDuration(): void {
    const items = durItems();
    const keep = Number(durCur) || 0;
    durItemsCur = items;
    const hit = items.find((it) => Number(it.value) === keep);
    durCur = hit ? hit.value : items[0].value;
    durChip.setValue(durItemsCur.find((it) => it.value === durCur)?.label ?? "");
  }
  controls.duration.value = String(seedIn.frames && seedIn.frames > 0
    ? seedIn.frames
    : framesForSeconds(seedIn.duration && seedIn.duration > 0 ? seedIn.duration
      : defaultDurationSec(o.manifest.families[startFam]?.video_sampling), Number(fps.value), gridOf()));
  fillDuration();
  durChip.el.hidden = !isVideo;
  controls.duration.addEventListener("change", () => o.onChanged?.());
  fps.addEventListener("change", () => { fillDuration(); o.onChanged?.(); });

  /* 面板按「这一格管什么」分组铺：采样（画质与步数）/ 显存与加速（模型档、TeaCache）/
     出片（成片形态）/ 提示词。一组里的行全收掉（能力位 / 家族词表 / 生成模式）时组标题跟着收
     （syncGroups）—— 空组标题只是噪声。donor 投影不住这里：它是模型侧资产，在模型面板扩展档。 */
  const groupOf = (title: string, tip: string, children: HTMLElement[]): HTMLElement =>
    el("div", { class: "ns-param-group" }, [
      el("div", { class: "ns-param-group-title", text: title, attrs: { title: tip } }),
      ...children,
    ]);
  /* 面板只留「采样 = 步数 + 种子」两组关键值摆在外面；其余（CFG / shift / 采样核 / 调度器 /
     注意力 / DiT 档 / 步间缓存 / fps / 音轨 / 锚点噪声 / 负向提示）收进「更多参数」默认收起 ——
     2026-12-17 用户口径「采样默认仅显示采样步数和种子，其他是更多参数」。
     行的显隐联动（能力位 / 家族词表 / 生成模式）照旧写在行上，收着不摆不影响钉值与发请求。 */
  const moreBox = el("div", { class: "ns-model-adv", attrs: { hidden: "" } }, [
    el("div", { class: "ns-param-pair" }, [paramRow("CFG", cfg), paramRow("shift", shift)]),
    attnRow,
    quantRow,
    ...(isVideo ? [
      el("div", { class: "ns-param-pair" }, [paramRow("fps", fps), audioRow]),
      keyframeNoiseRow,
      twoPassRow,
    ] : []),
    negativeRow,
  ]);
  const moreToggle = el("button", {
    class: "ns-model-adv-toggle",
    attrs: {
      type: "button",
      "aria-expanded": "false",
      title: t("CFG / shift / 采样核 / 调度器 / 注意力 / DiT 档 / 步间缓存 / fps / 音轨 / 锚点噪声 / Two Pass / 负向提示：默认收起，点开才摆"),
    },
  }, [
    el("span", { class: "ns-model-adv-label", text: t("更多参数") }),
    el("span", { class: "ns-chip-caret", text: "▾" }),
  ]);
  moreToggle.addEventListener("click", () => {
    moreBox.hidden = !moreBox.hidden;
    moreToggle.setAttribute("aria-expanded", moreBox.hidden ? "false" : "true");
    // 展开 / 收起会改浮层高度：重锚（底边仍贴胶囊上方），展开的内容滚进视野
    paramChip.reposition();
    if (!moreBox.hidden) moreBox.scrollIntoView({ block: "nearest" });
  });
  const samplingGroup = groupOf(t("采样"), t("步数是线性的速度杆（少一步快一步）；种子是复现（0 = 不固定）；采样核 + 调度器是这一发的轨迹组合；其余收在「更多参数」"), [
    el("div", { class: "ns-param-pair" }, [paramRow(t("步数"), steps), paramRow(t("种子"), seed)]),
    el("div", { class: "ns-param-pair" }, [paramRow(t("采样核"), sampler), paramRow(t("调度器"), scheduler)]),
  ]);
  /* tea 档选中时把步间缓存行从「更多参数」里提出来摆进采样组（收着就看不到 tea 选没选）；
     回 off 放回收起档 */
  function syncStepCachePlacement(): void {
    const target = stepCache.value === "tea" ? samplingGroup : moreBox;
    if (stepCacheRow.parentElement !== target) target.appendChild(stepCacheRow);
  }
  /* Two Pass 行同 tea 口径：开档选中提出来摆进采样组（收着看不到），关档放回「更多参数」 */
  function syncTwoPassPlacement(): void {
    const target = twoPass.value === "true" ? samplingGroup : moreBox;
    if (twoPassRow.parentElement !== target) target.appendChild(twoPassRow);
  }
  /* Two Pass ↔ 预设 chip 双向同步（同 tea 口径）：手开 = 预设 chip 跟上 two_pass；
     手关 / 换档 = 取消回默认（chip 与行两边关闭互相同步）。 */
  function syncTwoPassPresetChip(): void {
    const want = twoPass.value === "true" ? "two_pass" : "";
    if (want === presetCur) return;
    presetCur = want;
    presetChip.setValue(presetLabel(want));
    syncPresetVisibility();
  }
  twoPass.addEventListener("change", () => {
    syncTwoPassPlacement();
    syncTwoPassPresetChip();
    o.onChanged?.();
  });
  /* 步间缓存 ↔ 预设 chip 双向同步：手选 tea = TeaCache 加速生效（chip 跟上）；回 off = 预设取消 */
  function syncTeaPresetChip(): void {
    const want = stepCache.value === "tea" ? "tea" : "";
    if (want === presetCur) return;
    presetCur = want;
    presetChip.setValue(presetLabel(want));
    syncPresetVisibility();
  }
  function syncStepCacheRow(): void { syncStepCachePlacement(); syncTeaPresetChip(); }
  stepCache.addEventListener("change", () => { syncStepCacheRow(); o.onChanged?.(); });
  const paramBody = el("div", { class: "ns-param-body" }, [
    // 宽高不在参数面板里铺行 —— 尺寸那一档（含「自定义」弹窗）全在「尺寸」chip 里，面板不重复一份
    samplingGroup,
    moreToggle,
    moreBox,
    el("div", {
      class: "ns-param-foot",
      text: isVideo
        ? t("时长在「时长」chip 里选秒数，帧数按 17n+5 网格自动取；锚点与参考素材按家族能力位给，越界由引擎显式报错")
        : t("尺寸需 32 对齐；CFG 区间与负向提示按家族能力位给"),
    }),
  ]);
  syncStepCachePlacement();
  /** 分组显隐联动：一组里的行全收掉时组标题跟着收。行的显隐写在 applyFamily /
   *  出片页 applyMode 两处，各自尾上调这一发（幂等，DOM 走查判定，不另记一份账）。 */
  function syncGroups(): void {
    for (const g of Array.from(paramBody.querySelectorAll<HTMLElement>(".ns-param-group"))) {
      g.hidden = !Array.from(g.querySelectorAll(".ns-param-row")).some((r) => !(r as HTMLElement).hidden);
    }
  }
  /* 壳上只铺关键值（步数 / CFG / 种子），名字在 title 与面板标题里 —— 同一排胶囊把「参数 / 尺寸」这类
   *  名字全铺出来，占的是这一行最宽的位置，读到的还是同一件事。面板里的输入一动，壳上的值跟着动。
   *  CFG 被家族钉死（恒 1.0）与种子 0（= 不固定）都不铺：铺它是白占这一行最贵的一格。 */
  const paramChipText = (): string => {
    if (isVideo && Number(seed.value) > 0) return tf("{0} 步 · 种子 {1}", steps.value, seed.value);
    return cfgFixed ? tf("{0} 步", steps.value) : tf("{0} 步 · CFG {1}", steps.value, cfg.value);
  };
  const paramChip = chipPanel({
    label: t("参数"),
    value: paramChipText(),
    title: isVideo
      ? t("宽 / 高 / fps / 步数 / CFG / 种子 / shift / 采样核 / 调度器 / 注意力 / DiT 档 / 步间缓存 / 锚点噪声 / TAE / 放大 / 音轨 / 负向提示")
      : t("宽 / 高 / 步数 / CFG / 种子 / shift / 采样核 / 调度器 / 注意力 / DiT 档 / 步间缓存 / 负向提示"),
    body: paramBody,
    onPanelOpen: () => paramChip.setValue(paramChipText()),
  });
  const onParamEdit = (): void => {
    paramChip.setValue(paramChipText());
    o.onChanged?.();
  };
  for (const ctl of Array.from(paramBody.querySelectorAll("input, select, textarea"))) {
    ctl.addEventListener("input", onParamEdit);
    ctl.addEventListener("change", onParamEdit);
  }

  /** 换家族 = 把参数面板铺成该家族能吃的那一套：CFG 区间、采样核/调度器档、shift 默认值、
   *  出厂步数、DiT 档的可选值、负向提示与音轨的显隐（能力位没有的控件不摆，摆了也是引擎显式拒）。
   *  出片还要重铺时长档（每一家的帧网格不一样长），页面那一侧的模式档由 onFamily 交回页面铺。 */
  function applyFamily(): void {
    const fam = o.manifest.families[model.family()];
    const s = (fam?.sampling || {}) as Record<string, unknown>;
    const caps = (fam?.capabilities || {}) as Record<string, unknown>;
    const cfgMin = Number(s.cfg_min ?? 1);
    const cfgMax = Number(s.cfg_max ?? 1);
    cfg.min = String(cfgMin);
    cfg.max = String(cfgMax);
    const cur = Number(cfg.value);
    cfg.value = String(Math.min(Math.max(Number.isFinite(cur) ? cur : cfgMax, cfgMin), cfgMax));
    // 家族把 CFG 钉死一个值（Krea2 Turbo 恒 1.0）：这一格收掉，不给用户填一个引擎要拒的值
    cfg.disabled = cfgMax <= cfgMin;
    cfgFixed = cfgMax <= cfgMin;

    sampler.replaceChildren(...((s.kernels as string[] | undefined) ?? ["euler"])
      .map((k) => el("option", { text: k, attrs: { value: k } })));
    scheduler.replaceChildren(...((s.schedulers as string[] | undefined) ?? ["simple"])
      .map((k) => el("option", { text: k, attrs: { value: k } })));
    shift.value = String(s.shift ?? 1);

    /* 出厂步数 = 家族声明（manifest.families[].sampling.default_steps）：家族没给（0）就不动
       这一格，落请求契约的默认。 */
    const defSteps = Number(s.default_steps ?? 0);
    if (defSteps >= 1) {
      steps.title = tf("默认 {0} 步", defSteps);
      if (!stepsTouched) steps.value = String(defSteps);
    }

    /* 档的可选值 = 家族声明（manifest.families[].quant_formats）：只有一档就不摆这一格。
       出厂值 = manifest.families[].default_quant（引擎按出厂 DiT 文件的 header 码制事实说的），
       不是 quant_formats[0] —— 各家词表第一档都写 int8，Z-Image 的出厂件是 plain bf16，
       拿词表第一项当出厂值就是首发一张 `quant_file_mismatch` 红卡（档与文件码制不吻合）。
       这一格默认就是自动的（预填出厂档），下拉只是改档入口：盘上有别号码制的文件时才换。 */
    const quants = fam?.quant_formats ?? [];
    const dq = defaultQuantOf(fam);
    quant.replaceChildren(...quants
      .map((q) => el("option", {
        text: q === dq ? `${QUANT_LABEL[q] ?? q} · ${t("默认")}` : (QUANT_LABEL[q] ?? q),
        attrs: { value: q },
      })));
    quantRow.hidden = quants.length <= 1;
    quant.value = dq;
    // 换家族 = 新上下文：自动匹配重新开跟（出厂档在这一发重铺，旧家族的手动档不跟过来）
    quantManual = false;
    quant.title = t("档自动跟当前选中 DiT 文件的 header 码制事实走（与引擎执法同源），不动这一格就跟着文件走；要换别的装载路（如 bf16 反量化档）才改它");

    /* 注意力档词表 = 家族声明（manifest.families[].attn_modes，核心不写词表）：manifest 按
       环境探测透出（attn_probe 过滤，缺 sageattention / sol_attn 的机器看不到那两档）。
       只有一档就不摆这一格；出厂值 = 词表第一项（引擎缺省口径 attn_modes[0]，各家都是 flex）。 */
    const attnModes = fam?.attn_modes ?? ["flex"];
    attn.replaceChildren(...attnModes
      .map((m) => el("option", { text: ATTN_LABEL[m] ?? m, attrs: { value: m } })));
    attnRow.hidden = attnModes.length <= 1;
    attn.value = attnModes[0] ?? "flex";

    /* 步间缓存词表 = 家族声明（manifest.families[].step_cache_modes，核心不写词表）：
       H3 = off/tea，不支持步间缓存的家族保持 ("off",) —— 只有一档就不摆这一格。
       出厂值 = off（引擎缺省口径）；阈值 title 说破家族默认档（阈值 0 = 落
       step_cache_default_threshold，需开窗标定；tea 档两边都给不出 >0 阈值时引擎显式拒
       step_cache_threshold_invalid，不静默跑满步）。 */
    const cacheModes = fam?.step_cache_modes ?? ["off"];
    stepCache.replaceChildren(...cacheModes
      .map((m) => el("option", { text: STEP_CACHE_LABEL[m] ?? m, attrs: { value: m } })));
    stepCacheRow.hidden = cacheModes.length <= 1;
    stepCache.value = cacheModes.includes("off") ? "off" : (cacheModes[0] ?? "off");
    syncStepCachePlacement();

    negativeRow.hidden = !caps.negative_cfg;
    if (isVideo) {
      /* 出片这一发另有家族声明：帧率、shift 与锚点噪声的出厂值都住在 video_sampling 里
         （H3 是 24fps / shift 12 / 0.999），落这一发的默认就按这一家的声明走。 */
      const v = (fam?.video_sampling || {}) as Record<string, unknown>;
      fps.value = String(v.fps ?? 24);
      shift.value = String(v.shift_video ?? s.shift ?? 1);
      keyframeNoise.value = String(v.keyframe_noise ?? 0.999);
      // 音轨档位只列这一家吃得下的：双流家族（H3）恒定出声，静音是内核显式拒的
      audio.value = caps.audio ? "true" : "false";
      // two-pass 精修格按能力位显隐（H3 唯一 True；他族收掉、请求恒不发）
      twoPassRow.hidden = !caps.two_pass;
      fillDuration();
    }
    syncAdapterPairing();
    // 换家族 = 加速权重被面板重铺清掉：预设落回默认档（不自动应用），可用性按这一家重铺
    presetCur = "";
    fillPresets();
    o.onFamily?.(host);
    // 出片页的模式收行走 onFamily 的微任务（applyMode），那边尾上自己再发一次；这一发先收家族面
    syncGroups();
  }

  /* DiT 档自动匹配：选了 DiT 文件之后档跟那一发文件的 header 码制事实走（镜像表住
     models-view.QUANT_FORM_STAGE，与引擎 registry.check_role_quant 的执法同源）—— 挑完
     权重不用再手挑档。派不出直挂档（plain / gguf_fp / quantfunc）落 bf16 反量化档；
     bf16 也不在词表里落家族出厂档。用户真改了档 / 存过的档钉回之后停跟（quantManual）。 */
  function syncQuantFromDit(): void {
    if (quantManual) return;
    const fam = o.manifest.families[model.family()];
    const quants = fam?.quant_formats ?? [];
    if (!quants.length) return;
    const dit = model.dit();
    const base = dit.split(/[\\/]/).pop() ?? "";
    const row = base ? ditRows.find((r) => r.role === "dit" && r.name === base) : undefined;
    const stage = row ? quantStageOfRow(row) || (quants.includes("bf16") ? "bf16" : "") : defaultQuantOf(fam);
    if (stage && quants.includes(stage) && stage !== quant.value) {
      quant.value = stage;
      // 程序侧写值不吃事件：壳上不铺 DiT 档，但画布节点存档要知道这一动
      if (ready) o.onChanged?.();
    }
  }

  /* 蒸馏 adapter / VDN stage 的配对预收（manifest 面）：家族声明 `sampling.steps_by_scheduler`
     （scheduler -> 步数白名单）。住在这张表里的调度器就是加速档：选了加速角色
     （adapter 或 vdn_stage）才摆它们、步数收进白名单；没选就不摆（引擎对基座的少步
     调度显式拒 —— pi_flow 只在蒸馏 adapter 下成立、er_sde/beta 只在 vdn_stage 下成立）。
     配对的执法权威在引擎 `validate_request`（装载前显式拒），这里只是不发引擎要拒的值。
     用户换 adapter 那一格时步数跟该发的原生步数档走（文件名编着 2step/4step），
     不然就是「2 步 adapter 配 4 步」的错配组合；只在用户真改了选择时动，
     首铺 / 清单到手那几拍不动（画布节点存过的步数不该被顶掉）。
     D7 不在此预收：TAE / 潜空间放大两格已随面板撤下，values()/payload() 恒
     不发 tae/upscale，D7 组合在 UI 面不可达（引擎 validate_request 仍执法兜底）。 */
  let lastAdapterSel = "";
  let lastDitSnap = "";
  let lastLoraSnap = "";
  function syncAdapterPairing(userDriven = false): void {
    const fam = o.manifest.families[model.family()];
    const s = (fam?.sampling || {}) as Record<string, unknown>;
    const win = (s.steps_by_scheduler || {}) as Record<string, number[]>;
    const adapterKeys = Object.keys(win);
    const adapterSel = model.models().adapter ?? "";
    /* turbo 档自动跟步（DiT 与 LoRA 同一条规则）：文件名编着步数（8step / 4step …），
       选中那一发步数跟着走 —— 蒸馏档跑出厂步数 = 轨迹外还浪费。候选优先级：
       用户真改的那发 > 其余已选的那几发 > DiT（取第一发带标记的；谁都不带就回调
       家族默认）。只在用户真改了权重时动（种子带进来的不顶掉存过的）；
       adapter 在场时白名单管步数（pi_flow 只收 2/4），不跟它抢。 */
    const ditSnap = model.dit();
    const loraSnap = model.loras().map((l) => l.path);
    const loraKey = loraSnap.join("\n");
    const ditChanged = ditSnap !== lastDitSnap;
    const loraChanged = loraKey !== lastLoraSnap;
    if (userDriven && (ditChanged || loraChanged) && !adapterSel) {
      const baseName = (p: string): string => p.split(/[\\/]/).pop() ?? "";
      const candidates: string[] = ditChanged ? [ditSnap, ...loraSnap] : [...loraSnap, ditSnap];
      let hit = "";
      let n = 0;
      for (const c of candidates) {
        const marked = /(\d+)\s*step/i.exec(baseName(c));
        if (marked) { hit = c; n = Number(marked[1]); break; }
      }
      if (hit) {
        n = Math.min(150, Math.max(1, n));
        steps.value = String(n);
        steps.title = hit !== "" && hit === ditSnap
          ? tf("turbo 档 DiT（文件名标记）出厂 {0} 步", n)
          : tf("turbo 档 LoRA（文件名标记）出厂 {0} 步", n);
      } else {
        // 换离全部 turbo 档（含切回「自动」/ 出厂那一发）：步数回调家族默认
        const defSteps = Number(s.default_steps ?? 0);
        if (defSteps >= 1) {
          steps.value = String(defSteps);
          steps.title = tf("默认 {0} 步", defSteps);
        } else {
          steps.title = "";
        }
      }
    }
    lastDitSnap = ditSnap;
    lastLoraSnap = loraKey;
    const all = (s.schedulers as string[] | undefined) ?? ["simple"];
    // 加速角色在场（adapter 或 vdn_stage）：只摆配对档；没选：配对档不摆。
    // 家族没声明窗口（别家有角色但没验过步数格）就不收窄 —— 引擎显式拒兜底。
    const accelSel = adapterSel || (model.models().vdn_stage ?? "");
    const narrowed = accelSel ? all.filter((k) => adapterKeys.includes(k))
      : all.filter((k) => !adapterKeys.includes(k));
    const opts = narrowed.length ? narrowed : all;
    const keep = scheduler.value;
    scheduler.replaceChildren(...opts.map((k) => el("option", { text: k, attrs: { value: k } })));
    if (opts.length) scheduler.value = opts.includes(keep) ? keep : opts[0];
    /* 步数：用户换 adapter 那一格时先跟该发的原生步数档（文件名编着 2step/4step）；
       再是加速角色在场且现值不在白名单就吸到最近一档（20 -> 4）。不标 touched ——
       换家族时出厂步数照常重铺，蒸馏档不该粘到下一家。 */
    if (accelSel && opts.length) {
      const w = win[scheduler.value] ?? [];
      if (w.length) {
        if (userDriven && adapterSel !== lastAdapterSel) {
          const base = adapterSel.split(/[\\/]/).pop() ?? "";
          const native = Number(/(\d+)\s*step/i.exec(base)?.[1] ?? 0);
          if (w.includes(native)) steps.value = String(native);
        }
        const cur = Number(steps.value);
        if (!w.includes(cur)) {
          steps.value = String(w.reduce((best, x) => (Math.abs(x - cur) < Math.abs(best - cur) ? x : best), w[0]));
        }
        steps.title = tf("加速 adapter 只收 {0} 步", w.join(" / "));
      }
    } else {
      const defSteps = Number(s.default_steps ?? 0);
      steps.title = defSteps >= 1 ? tf("默认 {0} 步", defSteps) : "";
    }
    lastAdapterSel = adapterSel;
    // DiT 档自动匹配：每一次重铺（家族 / 权重 / adapter / 清单到手）跟一遍选中文件的码制事实
    syncQuantFromDit();
    // 程序侧写值不吃事件：壳上的关键值胶囊要自己回填，否则胶囊步数落后于面板
    if (userDriven) paramChip.setValue(paramChipText());
    /* 弹窗里说破：DiT 下拉为甚变少（adapter 配对）+ 未验档警告 —— 弹窗开着的时候
       外头状态行看不见，model.pairingNote 这格是开着的唯一提示面。 */
    const ditNow = model.dit();
    const untested = !!adapterSel && !!ditNow && (variantOf(ditNow) !== "fl2va" || turboOf(ditNow));
    model.pairingNote.textContent = adapterSel
      ? t("已选加速 adapter：DiT 只摆 pruned 基座（ref2va / 非 pruned 档引擎显式拒，暂撤出下拉）")
        + (untested ? " · " + t("这一发 DiT 档与加速 adapter 的兼容性未验过；出问题换回出厂 pruned fl2va") : "")
      : "";
    model.pairingNote.hidden = model.pairingNote.textContent === "";
  }

  /* ---------- 加速预设（一键设置）：词表住 lib/gen-presets ----------
   *  可用性 = manifest 声明（角色 / 采样核 / 调度器 / 步数窗口 / 步间缓存词表）× 本机候选
   *  （清单到手才判得了）。换家族 / 清单到手重铺（fillPresets）：现值还选得住就留着，
   *  选不住落默认档 —— 应用预设是用户的显式意图，不替用户做主。 */
  let presetCur = "";
  /** 用户点过加速预设浮层没有（含「默认（不加速）」）：没点过 = 没显式意图，家族出厂加速可代选 */
  let presetTouched = false;
  /** 预设壳值文本：空 = 默认档（不加速），其余取词表 label */
  const presetLabel = (id: string): string =>
    id === "" ? t("默认（不加速）") : GEN_PRESETS.find((x) => x.id === id)?.label ?? "";
  /** 浮层列表铺行：可用性 = manifest 声明 × 本机候选（同 fillPresets 那一套判）；
   *  选中档 is-on；点击应用预设并收层（不开第二层菜单）。 */
  function fillPresetList(): void {
    const fam = o.manifest.families[model.family()] as PresetFamilyInfo | undefined;
    const list = presetListBody.querySelector(".ns-chip-list") as HTMLElement;
    const opts = [
      { value: "", label: t("默认（不加速）"), title: t("不挂加速权重：基座直跑，采样档跟家族出厂"), disabled: false },
      ...GEN_PRESETS.filter((def) => !def.videoOnly || isVideo).map((def) => {
        const av = presetOptionOf(def, fam, ditRows, libLoaded, model.family());
        return {
          value: def.id, label: def.label,
          title: av.disabled ? `${def.title} · ${av.reason}` : def.title,
          disabled: av.disabled,
        };
      }),
    ];
    list.replaceChildren(...opts.map((op) => {
      const row = el("button", {
        class: `ns-chip-list-row${op.value === presetCur ? " is-on" : ""}`,
        attrs: { type: "button", title: op.title },
        text: op.label,
      }) as HTMLButtonElement;
      row.disabled = op.disabled;
      row.addEventListener("click", () => { presetTouched = true; presetChip.close(); applyPreset(op.value, false); });
      return row;
    }));
    presetChip.setValue(presetLabel(presetCur));
  }
  function fillPresets(): void {
    const fam = o.manifest.families[model.family()] as PresetFamilyInfo | undefined;
    const keep = presetCur;
    const hit = ["" as string, ...GEN_PRESETS
      .filter((def) => !def.videoOnly || isVideo)
      .filter((def) => !presetOptionOf(def, fam, ditRows, libLoaded, model.family()).disabled)
      .map((def) => def.id)].includes(keep);
    /** 默认加速：用户口径 2026-12-21「默认就是 vdn」——出片家声明了 vdn_stage 就用 VDN；
     *  否则退回家族出厂（pika 那套 default_lora）。 */
    const factoryOf = (): string => {
      if (isVideo) {
        const vdn = GEN_PRESETS.find((x) => x.id === "vdn"
          && !presetOptionOf(x, fam, ditRows, libLoaded, model.family()).disabled);
        if (vdn) return vdn.id;
      }
      const dl = String(((fam?.sampling ?? {}) as Record<string, unknown>).default_lora ?? "");
      if (!dl) return "";
      const def = GEN_PRESETS.find((x) => x.defaultLora
        && !presetOptionOf(x, fam, ditRows, libLoaded, model.family()).disabled);
      return def?.id ?? "";
    };
    // 默认档选中默认加速（用户口径「默认就是 vdn」，VDN 不可用退回家族出厂 pika）：
    // 没显式点过浮层才代选；显式点过「默认（不加速）」则尊重，不再代选
    if (!hit || (keep === "" && !presetTouched)) {
      const factory = factoryOf();
      if (factory && applyPreset(factory, true)) return;
      presetCur = "";
    }
    fillPresetList();
    syncPresetVisibility();
  }

  /* 预设显隐（2026-12-17 用户口径「选对应方案的时候，才出现对应的选项，其他都不显示」
     —— 比如选了 VDN，adapter / LoRA 摆出来也是引擎显式拒的组合）：预设拥有哪几行
     （词表 lib/gen-presets.presetPanelShows）只摆哪几行，其余整块不显示；
     落回默认档照旧全摆。加速扩展（扩展档整块，含 donor 投影）不加速时干脆不显示 ——
     摆着是干扰；选了预设才按归属摆开。 */
  function syncPresetVisibility(): void {
    const def = GEN_PRESETS.find((x) => x.id === presetCur);
    const s = presetPanelShows(def);
    model.setRowHidden("adapter", !s.adapter);
    model.setRowHidden("vdn_stage", !s.vdn);
    model.setPlatoHidden(!s.plato);
    model.setLoraHidden(!s.lora);
    // 折叠入口不摆：预设拥有扩展行时盒子直接摆开（只有一行可折什么），没预设整块收
    model.setAdvVisibility(!!def && (s.adapter || s.vdn || s.plato), false);
  }

  /** 采样档回家族出厂：采样核第一档 / 调度器非配对档 / 出厂步数 / 出厂 shift / 步间缓存 off */
  function resetSamplingToFactory(): void {
    const s = (o.manifest.families[model.family()]?.sampling || {}) as Record<string, unknown>;
    const v = (o.manifest.families[model.family()]?.video_sampling || {}) as Record<string, unknown>;
    sampler.value = String(((s.kernels as string[] | undefined) ?? ["euler"])[0] ?? "euler");
    syncAdapterPairing(true);
    const defSteps = Number(s.default_steps ?? 0);
    if (defSteps >= 1) steps.value = String(defSteps);
    shift.value = String(isVideo ? (v.shift_video ?? s.shift ?? 1) : (s.shift ?? 1));
    stepCache.value = "off";
    syncStepCachePlacement();
    twoPass.value = "false";
    syncTwoPassPlacement();
  }

  /* 反向切换：手改加速角色跟在场预设打架（清了它钉的角色 / 加了它清的角色 / 加了它清的 LoRA）
     ⇒ 预设落回默认档、采样档回家族出厂 —— 不然留着预设钉的调度器档就是引擎显式拒的组合
     （vdn 档被手选成「无」而调度器还钉着 beta 就是这一类）。 */
  function checkPresetConflict(): void {
    const def = GEN_PRESETS.find((x) => x.id === presetCur);
    if (!def) return;
    const models = model.models();
    const clash = def.roles.some((role) => !models[role])
      || def.clears.some((role) => role === "lora"
        ? (!!def.defaultLora ? false : model.loras().length > 0)
        : !!models[role])
      || (def.donorKey && libLoaded && model.platoKey() !== platoCandidate(ditRows));
    if (!clash) return;
    presetCur = "";
    presetChip.setValue(presetLabel(""));
    syncPresetVisibility();
    resetSamplingToFactory();
  }

  /** 一键应用一套加速预设：互斥角色先清（vdn 与 adapter / LoRA 互斥是引擎显式拒的），
   *  再钉角色候选，最后采样核 / 调度器 / 步数 / shift 落预设档（shift 回家族出厂档 ——
   *  蒸馏轨迹只在这张格上校准）。不适用（没声明 / 没候选 / 还在扫描）静默回退上一档。 */
  function applyPreset(id: string, silent = false): boolean {
    const fam = o.manifest.families[model.family()];
    const def = GEN_PRESETS.find((x) => x.id === id);
    if (!def) {
      // 默认档：清掉加速权重，采样档回家族出厂
      for (const role of ["adapter", "vdn_stage"]) model.setRole(role, "");
      resetSamplingToFactory();
      presetCur = "";
      presetChip.setValue(presetLabel(""));
      syncPresetVisibility();
      o.onChanged?.();
      return true;
    }
    if (def.videoOnly && !isVideo) {
      if (!silent) toast(tf("加速预设不适用：{0}", t("出片专属")));
      presetChip.setValue(presetLabel(presetCur));
      return false;
    }
    const av = presetOptionOf(def, fam as PresetFamilyInfo | undefined, ditRows, libLoaded, model.family());
    if (av.disabled) {
      if (!silent) toast(tf("加速预设不适用：{0}", av.reason));
      presetChip.setValue(presetLabel(presetCur));
      return false;
    }
    for (const role of def.clears) {
      if (role === "lora") model.clearLoras();
      else model.setRole(role, "");
    }
    for (const role of def.roles) {
      const name = resolveRoleModel(role, model.family(), ditRows);
      // 候选不在盘上（等下载）：不挡预设选中 —— 角色留空，缺口流取来后再钉；
      // 权重落定时对选中预设再适用一发，自动把那一格钉上（VDN 默认加速这一路）。
      if (name) model.setRole(role, name);
    }
    // donor 投影：候选裸名钉进扩展档那一格；预设不拥有这格就清掉（不带着上一家的 key 走）
    if (def.donorKey) {
      const pk = platoCandidate(ditRows);
      if (!pk) {
        if (!silent) toast(tf("加速预设不适用：{0}", t("本机没有 donor 投影 key 候选")));
        presetChip.setValue(presetLabel(presetCur));
        return false;
      }
      model.setPlatoKey(pk);
    } else if (def.id !== "") {
      model.setPlatoKey("");
    }
    // 出厂默认 LoRA 那一套（pika）：清完互斥行再钉回来；候选不在盘上（等下载）不挡预设
    // 选中 —— LoRA 行留空，缺口流取来后再钉回（与角色权重同一口径，2026-12-21）。
    if (def.defaultLora) model.ensureDefaultLora();
    // t2va 风格预设：ref2va 变体是引擎显式拒的（vdn_pairing_violation）—— DiT 落回自动（家族出厂 pruned）
    if (def.t2vaOnly && variantOf(model.dit()) === "ref2va") model.setRole("dit", "");
    const s = (fam?.sampling || {}) as Record<string, unknown>;
    const v = (fam?.video_sampling || {}) as Record<string, unknown>;
    if (def.samplerFirst) sampler.value = String(((s.kernels as string[] | undefined) ?? ["euler"])[0] ?? "euler");
    if (def.sampler) pinSelect(sampler, def.sampler);
    // 加速角色在场：调度器选项收到配对档（syncAdapterPairing 重收），再钉预设那一档
    syncAdapterPairing(true);
    if (def.scheduler) pinSelect(scheduler, def.scheduler);
    const winSteps = presetSteps(def, fam as PresetFamilyInfo | undefined);
    if (winSteps !== undefined) {
      steps.value = String(winSteps);
      steps.title = tf("加速预设只收 {0} 步", String(winSteps));
    } else if (def.factorySteps) {
      const defSteps = Number(s.default_steps ?? 0);
      if (defSteps >= 1) steps.value = String(defSteps);
    }
    // 步间缓存归预设整套配置：tea 那套钉 tea 档；换别的预设时取消回 off
    if (def.stepCache) pinSelect(stepCache, def.stepCache);
    else stepCache.value = "off";
    syncStepCachePlacement();
    // two-pass 精修同归预设整套配置：two_pass 那套钉开；换别的预设取消回关
    if (def.twoPass) twoPass.value = "true";
    else twoPass.value = "false";
    syncTwoPassPlacement();
    shift.value = String(isVideo ? (v.shift_video ?? s.shift ?? 1) : (s.shift ?? 1));
    presetCur = def.id;
    presetChip.setValue(presetLabel(def.id));
    syncPresetVisibility();
    if (!silent) toast(tf("已应用加速预设「{0}」", def.label));
    o.onChanged?.();
    o.onPreset?.(def.id);
    return true;
  }

  function values(): GenParamSeed {
    const v: GenParamSeed = {
      family: model.family(),
      width: Number(width.value),
      height: Number(height.value),
      steps: Number(steps.value),
      cfg: Number(cfg.value),
      seed: Number(seed.value),
      shift: Number(shift.value),
      sampler: sampler.value,
      scheduler: scheduler.value,
      negative: rows.negative.hidden ? "" : negative.value,
    };
    if (!rows.quant.hidden) v.quant = quant.value;
    const models = model.models();
    if (Object.keys(models).length) v.models = models;
    const loras = model.loras();
    if (loras.length) v.loras = loras;
    if (isVideo) {
      v.fps = Number(fps.value);
      v.frames = host.frames();
      v.duration = host.seconds();
      v.audio = rows.audio.hidden ? false : audio.value === "true";
      v.keyframe_noise = rows.keyframeNoise.hidden ? 0.999 : Number(keyframeNoise.value);
      v.two_pass = !rows.twoPass.hidden && twoPass.value === "true";
      // 投影 key 读模型面板扩展档（能力位没验收那格不存在，恒空）：空 = 生产目标塔，
      // 不落盘（存一颗空键与「没存过」是同一回事，档里不占格）
      const pk = model.platoKey().trim();
      if (pk) v.plato_key = pk;
    }
    // 注意力档出图出片都随节点走（VideoRequest 也有 attn 键）：只有一档时这一格收掉，不落盘
    if (!rows.attn.hidden) v.attn = attn.value;
    // 引擎提供方档：面板铺了才有值（没铺恒空串，不占档）；存下来重开不重选（2026-12-14 用户追问）
    const prov = model.provider();
    if (prov) v.provider = prov;
    // 加速预设：非默认档才落（存一颗空档与「没存过」是同一回事，档里不占格）
    if (presetCur) v.preset = presetCur;
    // 步间缓存档位：收掉（家族词表只有一档）不落盘；阈值不发（引擎先落家族默认档）
    if (!rows.stepCache.hidden) {
      v.step_cache = stepCache.value;
    }
    return v;
  }

  /** 引擎请求体的参数键（键名与键集照引擎请求契约）：prompt / refs / 素材由调用方自己补 */
  function payload(): Record<string, unknown> {
    const caps = (o.manifest.families[model.family()]?.capabilities || {}) as Record<string, unknown>;
    const out: Record<string, unknown> = {
      family: model.family(),
      // 内核自定义：只发用户改过的角色（空 = 家族出厂权重）+ LoRA 列表（家族没验收注入能力时为空）
      models: model.models(),
      lora: model.loras(),
      negative: rows.negative.hidden ? "" : negative.value,
      width: Number(width.value),
      height: Number(height.value),
      steps: Number(steps.value),
      cfg: Number(cfg.value),
      // 种子 0 = 「不固定」：这一发掷一颗真种子（产物名带 seed，0 直发就是每一发覆盖同一张文件）
      seed: rollSeed(seed.value),
      sampler: sampler.value,
      scheduler: scheduler.value,
      shift: Number(shift.value),
    };
    // 步间缓存出图出片请求都带（引擎 ImageRequest / VideoRequest 同一条词表）：
    // 档位收掉（家族词表只有一档）不发这颗键；阈值不发（引擎先落 step_cache_default_threshold）
    if (!rows.stepCache.hidden) {
      out.step_cache = stepCache.value;
    }
    if (isVideo) {
      out.frames = host.frames();
      out.fps = Number(fps.value);
      out.quant = quant.value;
      out.audio = caps.audio ? true : audio.value === "true";
      out.keyframe_noise = rows.keyframeNoise.hidden ? 0.999 : Number(keyframeNoise.value);
      out.two_pass = !rows.twoPass.hidden && twoPass.value === "true";
      // Plato Keys：模型面板扩展档没那格（家族没验收能力位）或空着 = 不发这颗键，走生产目标塔
      const pk = model.platoKey().trim();
      if (pk) out.plato_key = pk;
      // 注意力档随请求体下发（引擎按家族 attn_modes 验收）：只有一档时这一格收掉，不发引擎没声明的值
      if (!rows.attn.hidden) out.attn = attn.value;
      return out;
    }
    // 注意力档同一条口径：出图也按这一格走（词表住家族声明，核心不写死）
    if (!rows.attn.hidden) out.attn = attn.value;
    // DiT 档由请求给（家族 quant_formats 验收）：只有一档时这一格收掉，不发引擎没声明的值
    if (!rows.quant.hidden) out.quant = quant.value;
    return out;
  }

  /* 模型清单与模型面板同源（libraryRows 有在飞去重，不会多扫一发）：行一到就让 DiT 档
     自动匹配跟一遍选中文件的码制事实；投影 key 候选的重铺在模型面板那一侧
     （adoptRows / onPanelOpen → fillPlatoKeys）。清单没到手 / 读不到时档停在家族出厂档，
     不挡面板其余格（模型面板自己有读取失败的提示位）。 */
  const rowsPromise: Promise<ModelLibraryRow[]> = Array.isArray(o.modelRows)
    ? Promise.resolve(o.modelRows)
    : (o.modelRows ?? libraryRows(true));
  rowsPromise
    .then((list) => {
      ditRows = list ?? [];
      libLoaded = true;
      syncQuantFromDit();
      fillPresets();
    })
    .catch(() => { /* 清单读不到：档停在出厂档 */ });

  // 建完就把家族出厂档铺进面板并回填壳上：初始那一格显的是家族出厂的 8 步，不是代码里的 25 步
  applyFamily();
  paramChip.setValue(paramChipText());
  syncSizeChip();
  ready = true;

  return {
    chips: { model: model.el, size: sizeChip.el, duration: isVideo ? durChip.el : null, param: paramChip.el, preset: presetChip.el },
    rows,
    controls,
    model,
    family: () => model.family(),
    frames: host.frames,
    seconds: host.seconds,
    syncGroups,
    markQuantManual: host.markQuantManual,
    values,
    payload,
    sync: () => {
      paramChip.setValue(paramChipText());
      syncSizeChip();
      if (isVideo) fillDuration();
    },
    applyFamily,
    syncStepCachePlacement,
    syncStepCacheRow,
    syncTwoPassPlacement,
    applyPreset,
    preset: () => presetCur,
    dispose: () => {
      model.dispose();
      paramChip.dispose();
      // 尺寸列表层的浮层挂在 body 上：画布节点重画 / 页面重建时不收就会飘着没人认
      sizeChip.dispose();
    },
  };
}
