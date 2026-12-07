/**
 * chrome.ts — 画布上的两条透明工具条与那一叠弹层（形态照参考端 pose.js 的宿主面板档）。
 *
 * 画布吃满整页，控件浮在画布上：左上三条（姿势库 / 角色与外观 / 道具）、右上三条（保存姿势 /
 * 导出图组 / 画布状态）。弹层一次只留一扇 —— 画布上不许叠两层控件。
 *
 * 关法三条，都不给画布添控件：Esc、点在弹层与工具条之外、再点同一条弹层钮。
 * Esc 走 document 的 capture，弹窗与灯箱开着时这一发归它们，弹层不抢着关。
 * iframe 里的点击不冒到宿主文档：在画布里拖动素体不会把弹层关掉，这一条要说明白。
 */
import { t } from "../../lib/i18n";
import { icon, setIconLabel } from "../../lib/icons";
import { createLibraryModal, type LibraryModal } from "../../lib/lib-modal";
import { el } from "../../ui";

export interface Chrome {
  dockL: HTMLElement;
  dockR: HTMLElement;
  /** 一扇弹层 = 工具条上一颗钮 + 挂在顶栏下方的一块面板 */
  popPanel(o: { key: string; label: string; iconKey: string; side: "left" | "right" }): HTMLElement;
  /** 工具条上直接干一件事的钮（姿势库与道具就是开那扇弹窗，没有中间那一层弹层） */
  dockAction(side: "left" | "right", o: { label: string; iconKey: string; action: () => void }): HTMLButtonElement;
  closePop(): void;
  openPop(key: string): void;
  /** 弹窗开着时那颗工具条钮亮着：「再点一次就是关」这件事要在钮上看得见 */
  paintDockModal(chip: HTMLButtonElement, modal: LibraryModal): void;
  /** 缺包与后端未就绪时两条工具条整条收起、弹层全关：那时每个控件都只会失败 */
  setChrome(on: boolean): void;
  /** 共用弹窗外壳（姿势库与道具两扇都用它）：由 page.ts 挂进版面 */
  makeModal(opts: { storageKey: string; scope: string }): LibraryModal;
  /** 卸页时摘掉两条全局监听 */
  detach(): void;
}

export function createChrome(host: HTMLElement): Chrome {
  const dockL = el("div", { class: "ns-pose-dock ns-pose-dock-left" });
  const dockR = el("div", { class: "ns-pose-dock ns-pose-dock-right" });
  const popBoxes: { key: string; box: HTMLElement; chip: HTMLButtonElement }[] = [];
  let openKey = "";

  function closePop(): void {
    openKey = "";
    for (const { box, chip } of popBoxes) {
      box.hidden = true;
      chip.classList.remove("ns-pose-dock-btn-on");
      chip.setAttribute("aria-expanded", "false");
    }
  }
  function openPop(key: string): void {
    if (openKey === key) { closePop(); return; }   // 同一条钮再点一次就是关
    closePop();   // 一次只留一扇弹层：画布上不许叠两层控件
    const hit = popBoxes.find((p) => p.key === key);
    if (!hit) return;
    openKey = key;
    hit.box.hidden = false;
    hit.chip.classList.add("ns-pose-dock-btn-on");
    hit.chip.setAttribute("aria-expanded", "true");
  }
  function popPanel(o: { key: string; label: string; iconKey: string; side: "left" | "right" }): HTMLElement {
    const chip = el("button", {
      class: "ns-pose-btn ns-pose-dock-btn",
      attrs: { type: "button", "aria-expanded": "false", "aria-label": o.label, title: o.label },
    }) as HTMLButtonElement;
    setIconLabel(chip, o.iconKey, o.label);
    const close = el("button", {
      class: "ns-pose-btn ns-pose-pop-close",
      attrs: { type: "button", title: t("关闭面板（Esc）") },
    }, [icon("cross", 14)]) as HTMLButtonElement;
    const box = el("div", {
      class: `ns-pose-pop ns-pose-pop-${o.side}`,
      attrs: { "data-pop": o.key, role: "dialog" },
    }, [
      el("div", { class: "ns-pose-pop-head" }, [
        el("span", { class: "ns-pose-pop-title", text: o.label }), close,
      ]),
    ]);
    box.hidden = true;   // 开局全关：这一页要的是画布，弹层是点开才有的
    popBoxes.push({ box, chip, key: o.key });
    chip.onclick = () => openPop(o.key);
    close.onclick = () => closePop();
    (o.side === "left" ? dockL : dockR).append(chip);
    return box;
  }
  function dockAction(side: "left" | "right",
                      o: { label: string; iconKey: string; action: () => void }): HTMLButtonElement {
    const chip = el("button", {
      class: "ns-pose-btn ns-pose-dock-btn",
      attrs: { type: "button", "aria-expanded": "false", "aria-label": o.label, title: o.label },
    }) as HTMLButtonElement;
    setIconLabel(chip, o.iconKey, o.label);
    chip.onclick = () => o.action();
    (side === "left" ? dockL : dockR).append(chip);
    return chip;
  }
  function paintDockModal(chip: HTMLButtonElement, modal: LibraryModal): void {
    chip.classList.toggle("ns-pose-dock-btn-on", modal.isOpen());
    chip.setAttribute("aria-expanded", String(modal.isOpen()));
  }
  function setChrome(on: boolean): void {
    dockL.hidden = !on;
    dockR.hidden = !on;
    if (!on) closePop();
  }

  const onKey = (e: KeyboardEvent): void => {
    if (e.key !== "Escape" || !openKey) return;
    if (document.querySelector(".ns-libmodal:not(.ns-hidden), .neo-lightbox")) return;
    closePop();
  };
  const onDocClick = (e: MouseEvent): void => {
    if (!openKey) return;
    if (e.target instanceof Element && e.target.closest(".ns-pose-pop, .ns-pose-dock")) return;
    closePop();
  };
  document.addEventListener("keydown", onKey, true);
  document.addEventListener("click", onDocClick);

  host.append(dockL, dockR);

  return {
    dockL, dockR, popPanel, dockAction, closePop, openPop, paintDockModal, setChrome,
    makeModal: (opts) => createLibraryModal({ storageKey: opts.storageKey, scope: opts.scope }),
    detach: () => {
      document.removeEventListener("keydown", onKey, true);
      document.removeEventListener("click", onDocClick);
    },
  };
}
