/**
 * outpaint-canvas.ts — 扩图拖框层（源端 `image-edit-panel.js:774-983` 那一条腿）。
 *
 * 源端把「四边留白量」交给后端，由 ComfyUI 的 `ImagePadForOutpaint` 补在「原图归一化到 1MP
 * 那一层」，再 `ImageScaleToTotalPixels(目标 MP, steps=32)`。引擎不感知扩图模式
 * （`neo-engine-lab/src/neolab/engine/image_prep.py:8-12`：补白后的底图当第 1 张参考图、
 * 目标画布走空潜变量、再挂扩图 LoRA）—— 所以补边这一发在目标端由前端画出来：拖框 → 算留白
 * → 把原图连灰边一起画成一张整图 → 上传 → 进 `refs[0]`，宽高给补边画布整幅缩到目标 MP 的那一份。
 * 触发词本来就是「把纯灰区域补成场景的延续」，句子与图对得上。
 *
 * 三条照搬的口径：
 * · 基准尺寸按「自然尺寸 + 舞台盒」算 contain 结果（`<img>` 带 object-fit:contain，量元素盒会把
 *   左右留黑算进画布）；
 * · 框必须包住原图（x≤0 且 x+w≥dw），只向外扩；边长封顶 4× 显示尺寸（换算随缩放指数增长）；
 * · 画布超出舞台时整幅等比缩小显示，手柄用 `--op-inv` 反向缩放保持可抓取大小。
 */
import { el } from "../ui";
import {
  dragResizeBox, fitContain, hasPads, outpaintOutputSize, outpaintPaddings, outpaintViewScale,
  OUTPAINT_PAD_RGB, OUTPAINT_REF_MP, scaleToMp, snapBoxToRatio,
  type OutpaintBox, type OutpaintPads,
} from "./edit-modes";

const HANDLES = ["nw", "n", "ne", "e", "se", "s", "sw", "w"] as const;

export interface OutpaintHandle {
  el: HTMLElement;
  box: () => OutpaintBox;
  paddings: () => OutpaintPads;
  /** 出图尺寸：补边画布整幅缩到目标 MP（32 对齐） */
  outputSize: (mp: number) => { w: number; h: number };
  /** 目标尺寸读数：没拖框就是原图尺寸（源端 updateSizeLabel） */
  sizeLabel: (mp: number) => string;
  /** 换比例档：按新比例重铺框（保住用户拖出来的留白分布） */
  setRatio: (ratio: number | null) => void;
  /** 舞台尺寸变了：基准重算、框按同一比例缩放（源端 onStageResize） */
  resize: () => void;
  /** 补好灰边的整图（导出尺寸 = 出图尺寸）：没拖框给 null，不发一发没补边的扩图 */
  exportBlob: (mp: number) => Promise<Blob | null>;
  destroy: () => void;
}

/**
 * 在原图上铺一层可拖框的补边画布。`img` 会被搬进画布（`destroy` 时归位并清掉内联样式），
 * `stage` 是量基准尺寸的那一只舞台盒。
 */
export function createOutpaintCanvas(o: {
  img: HTMLImageElement;
  stage: HTMLElement;
  ratio: () => number | null;
  onChange?: () => void;
}): OutpaintHandle {
  const { img, stage } = o;
  let base = fitContain(img.naturalWidth, img.naturalHeight, stage.clientWidth, stage.clientHeight);
  let box: OutpaintBox = { x: 0, y: 0, w: base.dw, h: base.dh };

  const canvasEl = el("div", { class: "neo-gallery-edit-outpaint-canvas" });
  const boxEl = el("div", { class: "neo-gallery-edit-outpaint-box" },
    HANDLES.map((pos) => el("div", {
      class: `neo-gallery-edit-outpaint-handle neo-gallery-edit-outpaint-handle-${pos}`,
      attrs: { "data-handle": pos },
    })));

  stage.classList.add("neo-gallery-edit-outpaint");
  canvasEl.append(img, boxEl);
  stage.append(canvasEl);

  const viewScale = () => outpaintViewScale(box, stage.clientWidth, stage.clientHeight);

  const sync = (): void => {
    canvasEl.style.width = `${box.w}px`;
    canvasEl.style.height = `${box.h}px`;
    img.style.position = "absolute";
    img.style.left = `${-box.x}px`;
    img.style.top = `${-box.y}px`;
    img.style.width = `${base.dw}px`;
    img.style.height = `${base.dh}px`;
    const s = viewScale();
    canvasEl.style.transform = `scale(${s})`;
    canvasEl.style.setProperty("--op-inv", s > 0 ? (1 / s).toFixed(4) : "1");
  };


  /* ---------- 拖框：八把手缩放 / 框体平移（位移按按下时的显示缩放换算，源端 :896-923） ---------- */
  let drag: { mode: string; sx: number; sy: number; b0: OutpaintBox; k: number } | null = null;

  const onMove = (ev: PointerEvent): void => {
    if (!drag) return;
    ev.preventDefault();
    box = dragResizeBox(drag.mode, (ev.clientX - drag.sx) * drag.k, (ev.clientY - drag.sy) * drag.k,
                        drag.b0, base.dw, base.dh, o.ratio());
    sync();
    o.onChange?.();
  };
  const onUp = (): void => {
    drag = null;
    window.removeEventListener("pointermove", onMove);
    window.removeEventListener("pointerup", onUp);
    window.removeEventListener("pointercancel", onUp);
  };
  const onDown = (ev: PointerEvent): void => {
    if (ev.button !== 0) return;
    ev.preventDefault();
    const handleEl = (ev.target as HTMLElement).closest?.(".neo-gallery-edit-outpaint-handle");
    const s = viewScale();
    drag = {
      mode: handleEl && handleEl instanceof HTMLElement ? (handleEl.dataset.handle || "move") : "move",
      sx: ev.clientX, sy: ev.clientY, b0: { ...box }, k: s > 0 ? 1 / s : 1,
    };
    window.addEventListener("pointermove", onMove);
    window.addEventListener("pointerup", onUp);
    window.addEventListener("pointercancel", onUp);
  };
  boxEl.addEventListener("pointerdown", onDown);

  const onStageResize = (): void => {
    const next = fitContain(img.naturalWidth, img.naturalHeight, stage.clientWidth, stage.clientHeight);
    if (next.dw > 0 && next.dw !== base.dw) {
      const k = next.dw / base.dw;
      box = { x: box.x * k, y: box.y * k, w: box.w * k, h: box.h * k };
      base = next;
    }
    sync();
  };
  window.addEventListener("resize", onStageResize);
  sync();

  const pads = (): OutpaintPads => outpaintPaddings(box, base.dw, base.dh, img.naturalWidth, img.naturalHeight);

  return {
    el: canvasEl,
    box: () => ({ ...box }),
    paddings: pads,
    outputSize: (mp) => outpaintOutputSize(img.naturalWidth, img.naturalHeight, pads(), mp),
    sizeLabel: (mp) => {
      const p = pads();
      const size = hasPads(p)
        ? outpaintOutputSize(img.naturalWidth, img.naturalHeight, p, mp)
        : { w: img.naturalWidth, h: img.naturalHeight };
      return `${size.w}×${size.h}`;
    },
    setRatio: (ratio) => {
      box = snapBoxToRatio(box, base.dw, base.dh, ratio);
      sync();
      o.onChange?.();
    },
    resize: onStageResize,
    exportBlob: (mp) => new Promise((resolve) => {
      const p = pads();
      const nw = img.naturalWidth, nh = img.naturalHeight;
      if (!hasPads(p) || !nw || !nh) { resolve(null); return; }   // 没拖框就不发一发没补边的扩图
      const ref = scaleToMp(nw, nh, OUTPAINT_REF_MP);
      const padW = ref.w + p.left + p.right, padH = ref.h + p.top + p.bottom;
      const out = outpaintOutputSize(nw, nh, p, mp);
      const node = document.createElement("canvas");
      node.width = out.w;
      node.height = out.h;
      const ctx = node.getContext("2d");
      if (!ctx) { resolve(null); return; }
      // 补边画布整幅缩到出图尺寸：灰底铺满，原图落在 (left, top) 那一格（与后端 pad→scale 同序）
      const gray = OUTPAINT_PAD_RGB;
      ctx.fillStyle = `rgb(${gray}, ${gray}, ${gray})`;
      ctx.fillRect(0, 0, out.w, out.h);
      const kx = out.w / padW, ky = out.h / padH;
      ctx.drawImage(img, p.left * kx, p.top * ky, ref.w * kx, ref.h * ky);
      node.toBlob((b) => resolve(b), "image/png");
    }),
    destroy: () => {
      window.removeEventListener("resize", onStageResize);
      window.removeEventListener("pointermove", onMove);
      window.removeEventListener("pointerup", onUp);
      window.removeEventListener("pointercancel", onUp);
      boxEl.remove();
      stage.classList.remove("neo-gallery-edit-outpaint");
      img.style.position = "";
      img.style.left = "";
      img.style.top = "";
      img.style.width = "";
      img.style.height = "";
      if (img.parentElement !== stage) stage.append(img);
      canvasEl.remove();
    },
  };
}
