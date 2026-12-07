/**
 * preset-picker.ts — 提示词选择浮层（源 js/core/preset-picker.js 移植）。
 * 只列提示词：预设、用户自存与 collections 条目，配方不入池（配方有各自的入口）。
 * kind 决定看哪一池："image" 图像提示词，"video" 视频提示词 —— 归属看扫描名首段（video/ 目录下的都归视频），
 * 与提示词管理页的「图像 / 视频」便签同一条规则，本模块是这条规则在前端的唯一出处。
 * 点一行 = 读该条全文交回调用方填框；× / 点浮层外 / Esc 三条退路都收口到 closePresetPicker。
 * 浮层是挂在按钮下方的下拉（placeUnder），不是居中弹窗。
 *
 * 写侧（把面板里那句存进池子）不在 M7：/studio/prompts/* 只有读侧，写侧 M12 迁。
 */
import { el } from "../ui";
import { promptCoverUrl, studio, type PromptEntry } from "../engine";
import { t } from "./i18n";
// 池子归属与行上那一名只有 prompts-view.ts 一处出处：浮层与提示词库页必须同一条规则，
// 两边各写一遍迟早分叉（一边把 `video/` 去干净、一边留着，行名与筛选就对不上）。
import { isVideoPromptName, promptDisplayName } from "./prompts-view";

export { isVideoPromptName, promptDisplayName };

const itemName = (item: PromptEntry | string): string =>
  (typeof item === "string" ? item : item?.name || "");

// 同时只开一扇：从别的页面再点一次是换作用域，先拆旧的那扇（含它的 Esc 与外关监听）
let opened: {
  overlay: HTMLElement;
  onKey: (e: KeyboardEvent) => void;
  onPress: (e: Event) => void;
  anchor: HTMLElement;
} | null = null;

/** 关掉提示词浮层；没开着就是空操作。 */
export function closePresetPicker(): void {
  if (!opened) return;
  document.removeEventListener("keydown", opened.onKey, true);
  document.removeEventListener("pointerdown", opened.onPress, true);
  opened.overlay.remove();
  opened = null;
}

/** 挂在按钮下方那一发：右端对齐按钮右端、上沿贴按钮下沿；下面放不下整块就翻到按钮上方，
 *  两侧各留 8px 不出屏。列表读完之后才量得到真实高度，所以渲染完还要再量一次。 */
function placeUnder(overlay: HTMLElement, anchor: HTMLElement): void {
  const r = anchor.getBoundingClientRect();
  const w = overlay.offsetWidth;
  const h = overlay.offsetHeight;
  overlay.style.left = `${Math.max(8, Math.min(r.right - w, window.innerWidth - 8 - w))}px`;
  let top = r.bottom + 6;
  if (top + h > window.innerHeight - 8) top = Math.max(8, r.top - h - 6);
  overlay.style.top = `${top}px`;
}

/**
 * 打开提示词选择浮层。kind: "image" | "video"；anchor 是打开它的那颗按钮，浮层挂在它正下方；
 * onPick(text, name) 在点中一条并读到全文后调用。浮层自挂在 document.body 上，不依赖任何页面结构。
 */
export async function openPresetPicker(opts: {
  kind?: "image" | "video";
  onPick?: (text: string, name: string) => void;
  anchor: HTMLElement;
}): Promise<void> {
  const { anchor, onPick } = opts;
  const kind = opts.kind ?? "image";
  // 再点同一颗按钮 = 收窗：按下那一发不在按钮上收（见 onPress），交到这里由 click 收口
  if (opened && opened.anchor === anchor) { closePresetPicker(); return; }
  closePresetPicker();

  const body = el("div", { class: "ns-preset-list-body" });
  const search = el("input", {
    class: "ns-preset-search-input",
    attrs: { type: "text", placeholder: t("搜索提示词…") },
  }) as HTMLInputElement;
  const overlay = el("div", { class: "ns-preset-list-overlay", attrs: { style: "display:flex;z-index:9900" } });
  const onKey = (e: KeyboardEvent) => {
    if (e.key !== "Escape") return;
    // capture + 掐断传播：面板自己的「Esc 关窗」不能跟着这一发把窗口一起关掉
    e.stopPropagation();
    e.preventDefault();
    closePresetPicker();
  };
  // 下拉挂在按钮下方，没有遮罩可点：浮层外任何按下都收窗（按下那一发收，比 click 早，
  // 不会把「点开素材库」这类同一次点击带着浮层一起跑）。按钮本身让开，那一发由 click 走收窗。
  const onPress = (e: Event) => {
    if (!opened) return;
    const t = e.target as HTMLElement;
    if (opened.overlay.contains(t) || anchor.contains(t)) return;
    closePresetPicker();
  };
  const choose = async (name: string) => {
    try {
      const data = await studio.promptsLoad(name);
      closePresetPicker();
      onPick?.(data.text || "", name);   // 扫描名一起交回：设封面那一发认的是名字，不是正文
    } catch (exc) {
      console.error(t("[Neo Studio] 预设读取失败:"), exc);
    }
  };
  const render = (items: PromptEntry[], query: string, note: string) => {
    body.textContent = "";
    const q = (query || "").trim().toLowerCase();
    const shown = items.filter((it) => !q || promptDisplayName(itemName(it)).toLowerCase().includes(q));
    if (!shown.length) {
      // 读取失败与词库真空是两件事：离线那一发必须点明「要服务在跑」，不能被一句「暂无可用提示词」盖过去
      body.appendChild(el("div", {
        class: "ns-preset-picker-empty",
        text: note || (q ? t("无匹配提示词") : t("暂无可用提示词")),
      }));
      return;
    }
    for (const it of shown) {
      const key = itemName(it);   // 扫描名是键：读正文、删除、标签索引都认它
      // 有封面才占一枚缩略位：没封面的行不留空槽，浮层的行高与密度照旧
      const cover = it.has_cover
        ? el("img", {
          class: "ns-preset-cover",
          attrs: { loading: "lazy", alt: "", src: promptCoverUrl(key, it.cover_v) },
        })
        : null;
      body.appendChild(el("div", {
        class: "ns-preset-item",
        attrs: { "data-name": key },
        on: { click: () => void choose(key) },
      }, [
        ...(cover ? [cover] : []),
        el("span", { class: "ns-preset-content", text: promptDisplayName(key) }),
        el("span", { class: "ns-source-badge", text: isVideoPromptName(key) ? t("视频") : t("图像") }),
      ]));
    }
  };

  let items: PromptEntry[] = [];
  let note = "";
  const closeBtn = el("button", {
    class: "ns-preset-close", attrs: { type: "button", title: t("关闭（Esc）") }, text: "×",
  });
  overlay.append(
    el("div", { class: "ns-preset-header" }, [
      search,
      el("span", { class: "ns-preset-picker-scope", text: kind === "video" ? t("视频提示词") : t("图像提示词") }),
      closeBtn,
    ]),
    body,
  );
  closeBtn.addEventListener("click", closePresetPicker);
  search.addEventListener("input", () => render(items, search.value, note));
  document.body.appendChild(overlay);
  opened = { overlay, onKey, onPress, anchor };
  document.addEventListener("keydown", onKey, true);
  document.addEventListener("pointerdown", onPress, true);
  placeUnder(overlay, anchor);
  body.textContent = t("加载中…");
  try {
    const res = await studio.promptsList();
    items = (res.prompts || []).filter(
      (it) => isVideoPromptName(itemName(it)) === (kind === "video"),
    );
  } catch (exc) {
    console.error(t("[Neo Studio] 提示词列表读取失败:"), exc);
    note = t("提示词列表读取失败（服务未启动）");
  }
  render(items, "", note);
  placeUnder(overlay, anchor);   // 列表落定才量得到真实高度：下面放得下就不动，放不下这一发翻到按钮上方
  search.focus();
}

/**
 * 随机取一条提示词：骰子那一发。池子为空返回空串，由调用方把「词库为空」说给用户；
 * 服务离线那一发由调用方把「需要服务在跑」说给用户（EngineError 原样上屏）。
 * kind 是浮层的池子口径，后端随机接口吃的是整份词库（prompts.py 的池子不分图像/视频）：
 * 抽到别的池子的词是既有行为，M12 写侧落地的同时把随机也按池子分。
 */
export async function randomPromptText(kind: "image" | "video" = "image"): Promise<string> {
  void kind;
  const res = await studio.promptsRandom(1);
  return (res.texts || [])[0] || "";
}

