/**
 * mask-canvas.ts — 局部重绘的涂抹遮罩层（源 image-edit-panel.js 的 maskCanvas 那条腿）。
 *
 * 语义逐位照源端读实：涂抹出来的那张图**当第二张参考图**喂给模型（源端
 * `refs.push({ kind: "data", data: maskCanvas.toDataURL("image/png") })`，:291），
 * 不是 VAE 局部去噪 —— 引擎的 mask_edit 能力位全家族 False（caps.py:28），这条腿是源端本来的做法。
 * 目标端没有 data 通道：遮罩导出成 PNG → 走已有 `POST /engine/uploads` 落盘 → 进 `refs[1]`。
 *
 * 导出格式：黑底 + 白色涂抹区（模型认亮度）。涂抹区在纯逻辑层用网格采样算覆盖率与包围盒 ——
 * 「涂了等于没涂」与「涂满整张」这两头发在界面上最难分辨，判据钉在纯函数上。
 */
import { el, numberInput, toast } from "../ui";
import { setIconLabel } from "./icons";
import { t } from "./i18n";

export interface MaskStroke { pts: { x: number; y: number }[]; r: number; erase: boolean; }

/** 一笔的落点沿段插值：笔刷半径一半一步，涂得快也连得断不了。 */
function strokeSamples(st: MaskStroke): { x: number; y: number }[] {
  const out: { x: number; y: number }[] = [];
  const stepN = Math.max(1, st.r / 2);
  for (let i = 0; i < st.pts.length; i++) {
    const p = st.pts[i];
    if (!p) continue;
    if (i === 0) { out.push(p); continue; }
    const q = st.pts[i - 1];
    if (!q) continue;
    const dx = p.x - q.x, dy = p.y - q.y;
    const n = Math.max(1, Math.ceil(Math.hypot(dx, dy) / stepN));
    for (let k = 1; k <= n; k++) out.push({ x: q.x + (dx * k) / n, y: q.y + (dy * k) / n });
  }
  return out;
}

/** 涂抹覆盖率（0..1）：网格采样，橡皮笔按序擦掉。空遮罩给 0，涂满给 1。 */
export function maskCoverage(strokes: MaskStroke[], w: number, h: number, grid = 48): number {
  if (!strokes.length || w <= 0 || h <= 0) return 0;
  const cells = new Array<boolean>(grid * grid).fill(false);
  const sx = grid / w, sy = grid / h;
  for (const st of strokes) {
    const r = Math.max(0.5, st.r);
    for (const p of strokeSamples(st)) {
      const gx = p.x * sx, gy = p.y * sy, gr = r * Math.max(sx, sy);
      const x0 = Math.max(0, Math.floor(gx - gr)), x1 = Math.min(grid - 1, Math.ceil(gx + gr));
      const y0 = Math.max(0, Math.floor(gy - gr)), y1 = Math.min(grid - 1, Math.ceil(gy + gr));
      for (let row = y0; row <= y1; row++) {
        for (let col = x0; col <= x1; col++) {
          if (Math.hypot(col + 0.5 - gx, row + 0.5 - gy) <= gr) cells[row * grid + col] = !st.erase;
        }
      }
    }
  }
  let hit = 0;
  for (const c of cells) if (c) hit += 1;
  return hit / (grid * grid);
}

/** 涂抹区包围盒（画布像素）：没涂过给 null。用来告诉用户「涂在哪、涂了多大」。 */
export function maskBounds(strokes: MaskStroke[]): { x0: number; y0: number; x1: number; y1: number } | null {
  let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
  for (const st of strokes) {
    for (const p of strokeSamples(st)) {
      x0 = Math.min(x0, p.x - st.r); x1 = Math.max(x1, p.x + st.r);
      y0 = Math.min(y0, p.y - st.r); y1 = Math.max(y1, p.y + st.r);
    }
  }
  if (!Number.isFinite(x0)) return null;
  return { x0, y0, x1, y1 };
}

/** 涂过就算有内容（橡皮擦光之后覆盖率为 0，这一发要跟着落下去，不然提交时才发现是空遮罩）。 */
export function hasPaint(strokes: MaskStroke[], w: number, h: number): boolean {
  return maskCoverage(strokes, w, h) > 0;
}

export interface MaskHandle {
  el: HTMLElement;
  canvas: HTMLCanvasElement;
  strokes: MaskStroke[];
  isEmpty: () => boolean;
  coverage: () => number;
  clear: () => void;
  /** 导出黑底白区的 PNG（画布自然尺寸）：空遮罩给 null，调用方别发一发空图。 */
  exportBlob: () => Promise<Blob | null>;
}

/**
 * 遮罩涂抹层。铺在原图之上（绝对定位铺满），画布内部分辨率 = 原图自然尺寸，
 * 导出就是自然分辨率的遮罩，不吃显示缩放。
 */
export function createMaskCanvas(o: { width: number; height: number; onPaint?: () => void }): MaskHandle {
  const w = Math.max(1, Math.round(o.width));
  const h = Math.max(1, Math.round(o.height));
  const strokes: MaskStroke[] = [];
  let brush = Math.max(10, Math.round(Math.min(w, h) / 22));
  let erase = false;

  const canvas = el("canvas", { class: "ns-mask-canvas", attrs: { width: String(w), height: String(h) } }) as HTMLCanvasElement;
  const ctx = canvas.getContext("2d");
  if (ctx) { ctx.lineCap = "round"; ctx.lineJoin = "round"; }

  const brushInput = numberInput(brush, { min: "2", max: String(Math.max(4, Math.round(Math.min(w, h) / 2))) });
  brushInput.className = "ns-mask-brush";
  const eraseBtn = el("button", { class: "ns-btn ns-mask-erase", attrs: { type: "button", title: t("画笔 / 橡皮切换") } });
  setIconLabel(eraseBtn, "pencil", t("橡皮"));
  const clearBtn = el("button", { class: "ns-btn ns-mask-clear", attrs: { type: "button", title: t("清空遮罩") } });
  setIconLabel(clearBtn, "trash", t("清空"));
  const note = el("span", { class: "ns-mask-note", text: t("在原图上涂抹要重绘的区域") });
  const bar = el("div", { class: "ns-mask-bar" }, [
    el("label", { class: "ns-mask-brush-row" }, [el("span", { text: t("笔刷") }), brushInput]),
    eraseBtn, clearBtn, note,
  ]);
  const root = el("div", { class: "ns-mask" }, [canvas, bar]);

  const paint = (st: MaskStroke): void => {
    if (!ctx) return;
    ctx.globalCompositeOperation = st.erase ? "destination-out" : "source-over";
    ctx.strokeStyle = "#ffffff";
    ctx.lineWidth = st.r * 2;
    ctx.beginPath();
    const pts = st.pts;
    for (let i = 0; i < pts.length; i++) {
      const p = pts[i];
      if (!p) continue;
      if (i === 0) ctx.moveTo(p.x, p.y); else ctx.lineTo(p.x, p.y);
    }
    const p0 = pts[0];
    if (pts.length === 1 && p0) ctx.lineTo(p0.x + 0.01, p0.y);   // 点一下也要出一个圆点：单点不成线
    ctx.stroke();
    ctx.globalCompositeOperation = "source-over";
  };

  const toCanvas = (e: PointerEvent): { x: number; y: number } => {
    const r = canvas.getBoundingClientRect();
    return { x: (e.clientX - r.left) * (r.width ? w / r.width : 1), y: (e.clientY - r.top) * (r.height ? h / r.height : 1) };
  };

  canvas.addEventListener("pointerdown", (e) => {
    e.preventDefault();
    const st: MaskStroke = { pts: [toCanvas(e)], r: Number(brushInput.value) || brush, erase };
    strokes.push(st);
    paint(st);
    try { canvas.setPointerCapture(e.pointerId); } catch { /* 捕获不上，window 上照收 */ }
    const move = (ev: PointerEvent) => {
      st.pts.push(toCanvas(ev));
      paint(st);   // 整笔重画：同一支笔的粗细与橡皮状态在这一笔里不会中途变
    };
    const up = () => {
      window.removeEventListener("pointermove", move);
      window.removeEventListener("pointerup", up);
      window.removeEventListener("pointercancel", up);
      o.onPaint?.();
    };
    window.addEventListener("pointermove", move);
    window.addEventListener("pointerup", up);
    window.addEventListener("pointercancel", up);
  });

  brushInput.addEventListener("change", () => {
    const v = Number(brushInput.value);
    if (!Number.isFinite(v) || v < 2) {
      brushInput.value = String(brush);
      toast(t("笔刷半径至少 2px"));
      return;
    }
    brush = Math.round(v);
  });
  eraseBtn.addEventListener("click", () => {
    erase = !erase;
    eraseBtn.classList.toggle("is-on", erase);
    eraseBtn.title = erase ? t("橡皮：涂抹区会被擦掉") : t("画笔：在原图上涂抹");
  });
  clearBtn.addEventListener("click", () => {
    strokes.length = 0;
    if (ctx) ctx.clearRect(0, 0, w, h);
    o.onPaint?.();
  });

  return {
    el: root,
    canvas,
    strokes,
    isEmpty: () => !hasPaint(strokes, w, h),
    coverage: () => maskCoverage(strokes, w, h),
    clear: () => {
      strokes.length = 0;
      if (ctx) ctx.clearRect(0, 0, w, h);
    },
    exportBlob: () => new Promise((resolve) => {
      if (!hasPaint(strokes, w, h)) { resolve(null); return; }   // 空遮罩不发空图
      const out = document.createElement("canvas");
      out.width = w;
      out.height = h;
      const c = out.getContext("2d");
      if (!c) { resolve(null); return; }
      c.fillStyle = "#000000";
      c.fillRect(0, 0, w, h);
      c.drawImage(canvas, 0, 0);   // 白色涂抹区落在黑底上：模型认亮度
      out.toBlob((b) => resolve(b), "image/png");
    }),
  };
}

