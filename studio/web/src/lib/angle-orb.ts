/**
 * angle-orb.ts — 机位球：编辑页「机位」模式的控件（源 angle/angle-orb.js 移植，i18n 剥掉）。
 *
 * 形状照 artcraft-research 的 OrbitSphere：12 条经线 + 5 条纬线的淡线框球（整张网随转角自转），
 * 机身 / 手柄 / 取景器 / 镜筒是填实暗面加白色边光，一条激光从镜口指到球心。拖球 = 绕主体转相机，
 * 松手吸附到离散档位；四条边中点上的四个方位键沿档位步进，右三条滑杆同步。
 *
 * 档位、吸附、读数、触发词全是纯函数（源端口径：Canvas 不进 Node 判据，判据只吃这些导出）。
 * 引擎的 request_fields 里没有 angle 这一项 —— 三档只改写 prompt（anglePrompt），档位本身留在
 * UI 里当「再来一发按同一机位重放」的状态，不发引擎不认的字段。
 */
import { el } from "../ui";
import { t } from "./i18n";

export const ROTATION_VALUES = [0, 45, 90, 135, 180, 225, 270, 315];   // fal 口径：0=正面 90=右侧 180=背面 270=左侧
export const TILT_VALUES = [-30, 0, 30, 60];                           // 并集：qwen 的 ±30 与 flux 的 0-60
export const ZOOM_VALUES = [0, 5, 10];
export const DEFAULT_ANGLE = { rotation: 0, tilt: 0, zoom: 5 };       // 镜头默认中景：0（远景）会让人以为机位没生效

const DRAG_SENSITIVITY = 0.8;   // 每像素度数，与参考实现同值
const DRAG_SLOP = 3;            // px：总位移不到这个数按点按算，方位键那一下仍走 click
const TILT_DRAG_MIN = -30, TILT_DRAG_MAX = 60;   // 拖拽中允许连续角，实时夹在这条带内

const ROTATION_LABELS: Record<string, string> = { 0: t("正面"), 45: t("右前"), 90: t("右侧"), 135: t("右后"), 180: t("背面"), 225: t("左后"), 270: t("左侧"), 315: t("左前") };
const TILT_LABELS: Record<string, string> = { "-30": t("仰拍"), 0: t("平视"), 30: t("俯拍"), 60: t("高俯") };
const ZOOM_LABELS: Record<string, string> = { 0: t("远景"), 5: t("中景"), 10: t("特写") };
const ROTATION_PHRASES: Record<string, string> = { 0: "front view", 45: "front-right three-quarter view", 90: "right side view", 135: "back-right three-quarter view", 180: "back view", 225: "back-left three-quarter view", 270: "left side view", 315: "front-left three-quarter view" };
const TILT_PHRASES: Record<string, string> = { "-30": "low-angle shot looking up", 0: "eye-level shot", 30: "high-angle shot looking down", 60: "top-down view" };
const ZOOM_PHRASES: Record<string, string> = { 0: "wide establishing shot", 5: "medium shot", 10: "close-up" };

export interface AngleState { rotation: number; tilt: number; zoom: number; }

/** 连续角吸附到离散档位（拖拽结束时调用）。转角在 0-360 环上取最短路：350 归 0 不归 315。 */
export function snapToNearest(value: number, allowed: number[]): number {
  const v = Number(value);
  if (!Number.isFinite(v)) return allowed[0];
  let best = allowed[0], bestDist = Infinity;
  for (const a of allowed) {
    // 档位环是闭合的：转角跨 0° 那侧也算距离（滑杆档 [-30..60] 之类非环表同样按环算不影响结果）
    const d = Math.min(Math.abs(v - a), 360 - Math.abs(v - a));
    if (d < bestDist) { bestDist = d; best = a; }
  }
  return best;
}

/** 后端 0-315 → 界面 -180..180：滑杆上「左侧」是 -90，不是 270。 */
export function rotationToDisplay(rotation: number): number {
  const r = ((Number(rotation) || 0) % 360 + 360) % 360;
  return r > 180 ? r - 360 : r;
}

/** 界面 -180..180 → 后端 0-315，顺手吸附到离散档位。 */
export function displayToRotation(deg: number): number {
  const r = ((Number(deg) || 0) % 360 + 360) % 360;
  return snapToNearest(r, ROTATION_VALUES);
}

export function rotationLabel(rotation: number): string { return ROTATION_LABELS[String(rotation)] ?? t("正面"); }
export function tiltLabel(tilt: number): string { return TILT_LABELS[String(tilt)] ?? t("平视"); }
export function zoomLabel(zoom: number): string { return ZOOM_LABELS[String(zoom)] ?? t("中景"); }

/** 读数：「右侧90° · 俯拍30° · 中景」。 */
export function angleLabel(angle: AngleState): string {
  const r = rotationToDisplay(angle.rotation), t = Number(angle.tilt) || 0;
  return `${rotationLabel(angle.rotation)}${r}° · ${tiltLabel(angle.tilt)}${t}° · ${zoomLabel(angle.zoom)}`;
}

/**
 * 触发词：模板里的三个方括号就是「转角 / 俯仰 / 镜头」，按当前档位填死。
 * 空模板直接给一句完整的；没有方括号的模板在句尾补一段，不碰用户写的句子。
 */
export function anglePrompt(angle: AngleState, template = ""): string {
  const p = [ROTATION_PHRASES[String(angle.rotation)] ?? ROTATION_PHRASES[0],
    TILT_PHRASES[String(angle.tilt)] ?? TILT_PHRASES[0],
    ZOOM_PHRASES[String(angle.zoom)] ?? ZOOM_PHRASES[5]];
  const tpl = String(template ?? "");
  if (!tpl) return `Camera: ${p.join(", ")}.`;
  let i = 0;
  const filled = tpl.replace(/\[[^\]]*\]/g, () => p[i++] ?? "");
  return i ? filled : `${tpl}, camera: ${p.join(", ")}`;
}


/* ---------------- 几何与绘制（逐段照参考实现 OrbitSphere.drawSphere：球半径取 1，透视 6/(6−z)） ---------------- */

const PERSP = 6.0;
const MERIDIANS = 12, PARALLELS = 5, SEGMENTS = 40;
const WIRE = "rgba(255, 255, 255, 0.06)";
const WIRE_DRAG = "rgba(255, 255, 255, 0.12)";
const EDGE = "rgba(236, 238, 241, 0.4)";
const EDGE_BRIGHT = "rgba(255, 255, 255, 0.62)";
const BODY_FILL = "rgba(30, 30, 33, 0.94)";
const GRIP_FILL = "rgba(24, 24, 27, 0.92)";
const VF_FILL = "rgba(36, 36, 40, 0.92)";
const LENS_FILL = "rgba(18, 18, 21, 0.96)";
const LASER = "rgba(235, 240, 250, 0.72)";

type Pt = { x: number; y: number; z: number };
const deg2rad = (d: number): number => (Number(d) || 0) * Math.PI / 180;

/** 机位在球面上的位置（球半径取 1）：y 朝屏幕下，所以俯仰取负（+30 = 相机在上方往下拍）。 */
export function cameraPoint(rotation: number, tilt: number): Pt {
  const r = deg2rad(rotation), t = deg2rad(tilt);
  return { x: Math.sin(r) * Math.cos(t), y: -Math.sin(t), z: Math.cos(r) * Math.cos(t) };
}

export interface Face { pts: Pt[]; fill: string; edge: string; w: number; avgDepth: number; isLensCap: boolean; }

/** 面是否对着观众：绕向决定法向，(a→b) × (b→c) 的 y 分量 >= 0 才留（参考实现同一条剔除规则）。 */
export function faceVisible(pts: Pt[]): boolean {
  const [a, b, c] = pts;
  if (!a || !b || !c) return false;
  const u = { x: b.x - a.x, y: b.y - a.y, z: b.z - a.z };
  const v = { x: c.x - b.x, y: c.y - b.y, z: c.z - b.z };
  // cross(u, v).y = v.z*u.x − u.z*v.x（右手系，y 朝屏幕下）
  return v.z * u.x - u.z * v.x >= 0;
}

/**
 * 机身 / 手柄 / 取景器 / 镜筒的全部面（参考的 makeBox + BOX_FACES + addCylinder），世界坐标，未投影。
 * 上轴取「屏幕竖直方向里垂直于镜头朝向」的那一段（对视线做 Gram-Schmidt），单位长。参考的
 * right × 镜头朝向 = 相机点的径向外：平视档整台机身的竖轴全压在视线方向上，投影压成球心上一条
 * 水平线，取景器 / 镜筒 / 录制点糊在同一行里；取 Gram-Schmidt 这段，平视看得见机身正面、俯拍看得见
 * 顶板，档位、payload、读数都不受影响。
 */
export function cameraFaces(rot: number, tilt: number): { faces: Face[]; lensTip: Pt; recDot: Pt } {
  const c = cameraPoint(rot, tilt);
  const dir = { x: -c.x, y: -c.y, z: -c.z };                                   // 镜头朝向主体
  let rightX = dir.z, rightZ = -dir.x;                                         // 相机右（y 恒为 0）
  const rl = Math.hypot(rightX, rightZ) || 1;
  rightX /= rl; rightZ /= rl;
  const t = deg2rad(tilt);
  const k = Math.sin(t);
  const gsx = -k * c.x, gsy = -1 - k * c.y, gsz = -k * c.z;
  const gsLen = Math.hypot(gsx, gsy, gsz) || 1;
  const up = { x: gsx / gsLen, y: gsy / gsLen, z: gsz / gsLen };

  const at = (bx: number, by: number, bz: number): Pt => ({
    x: c.x + dir.x * bz + rightX * bx + up.x * by,
    y: c.y + dir.y * bz + up.y * by,
    z: c.z + dir.z * bz + rightZ * bx + up.z * by,
  });
  // 参考 makeBox：基面 4 点 + 沿 dir 推进 hd 的 4 点，机身因此带楔形断面。前三个参数是相对相机点的
  // 局部偏移（bx 沿相机右、by 沿上轴、bz 沿镜头朝向），不是世界坐标 —— 机身基面因此正好落在相机点
  // 处球面的切平面上（相机贴在球面上），其余部件都以同一套偏移摆放。
  const box = (bx: number, by: number, bz: number, hw: number, hh: number, hd: number): Pt[] => [
    at(bx + hw, by + hh, bz), at(bx - hw, by + hh, bz), at(bx - hw, by - hh, bz), at(bx + hw, by - hh, bz),
    at(bx + hw, by + hh, bz + hd), at(bx - hw, by + hh, bz + hd), at(bx - hw, by - hh, bz + hd), at(bx + hw, by - hh, bz + hd),
  ];
  const FACES = [[0, 1, 2, 3], [4, 5, 6, 7], [0, 1, 5, 4], [3, 2, 6, 7], [1, 2, 6, 5], [0, 3, 7, 4]];
  const boxFaces = (corners: Pt[], fill: string, edge: string, w: number): Face[] =>
    FACES.map((idx) => {
      const pts = idx.map((kk) => corners[kk]);
      return {
        pts, fill, edge, w, isLensCap: false,
        avgDepth: pts.reduce((s, p) => s + p.z, 0) / pts.length,
      };
    });
  const BODY_W = 0.28, BODY_H = 0.19, BODY_D = 0.22, LENS_R = 0.1, LENS_LEN = 0.14;
  const VF_BACK = 0.13, VF_UP = BODY_H + 0.05;
  const lensC = at(0, 0, BODY_D);
  // 取景器往机身「后」（背离球心那侧）压 0.13、再抬到机身顶板上方：压在 −0.03 的话取景器的投影整个
  // 糊在机身矩形正中（球上只剩一坨重叠框）；压到 −0.13 它在屏幕上落在机身顶缘上方，跟真相机的取景口一致。
  const vf = box(0, VF_UP, -VF_BACK, 0.09, 0.05, 0.1);
  const grip = box(BODY_W + 0.03, 0, 0, 0.04, BODY_H * 0.85, BODY_D * 0.7);
  const ringPt = (a: number, len: number): Pt => ({
    x: lensC.x + rightX * Math.cos(a) * LENS_R + up.x * Math.sin(a) * LENS_R + dir.x * len,
    y: lensC.y + up.y * Math.sin(a) * LENS_R + dir.y * len,
    z: lensC.z + rightZ * Math.cos(a) * LENS_R + up.z * Math.sin(a) * LENS_R + dir.z * len,
  });
  const lens: Face[] = [];
  for (let i = 0; i < 20; i++) {
    const a1 = (i / 20) * Math.PI * 2, a2 = ((i + 1) / 20) * Math.PI * 2;
    const quad = [ringPt(a1, 0), ringPt(a2, 0), ringPt(a2, LENS_LEN), ringPt(a1, LENS_LEN)];
    lens.push({
      pts: quad, fill: LENS_FILL, edge: EDGE_BRIGHT, w: 0.8, isLensCap: false,
      avgDepth: quad.reduce((s, p) => s + p.z, 0) / 4,
    });
  }
  const cap = Array.from({ length: 20 }, (_u, i) => ringPt((i / 20) * Math.PI * 2, LENS_LEN));
  lens.push({
    pts: cap, fill: LENS_FILL, edge: EDGE_BRIGHT, w: 0.8, isLensCap: true,
    avgDepth: cap.reduce((s, p) => s + p.z, 0) / 4,
  });
  const faces = [
    ...boxFaces(box(0, 0, 0, BODY_W, BODY_H, BODY_D), BODY_FILL, EDGE, 1.0),
    ...boxFaces(grip, GRIP_FILL, EDGE, 0.7),
    ...boxFaces(vf, VF_FILL, EDGE, 0.8),
    ...lens,
  ];
  // 录制灯钉在机身顶板（参考的录制点在机身前断面上，而前断面在球近侧永远背对观众，点子会脱开剪影
  // 飘在相机上方）：顶板是凸体最朝上的一面，绘制层按背剔除的结果决定画不画。
  return { faces, lensTip: at(0, 0, BODY_D + LENS_LEN), recDot: at(BODY_W * 0.35, BODY_H, 0.05) };
}

/* ---------------- 控件本体 ---------------- */

export interface AngleOrbHandle {
  el: HTMLElement;
  canvas: HTMLCanvasElement;
  readout: HTMLElement;
  get: () => AngleState;
  set: (next: Partial<AngleState>) => void;
  setTemplate: (tpl: string) => void;
  prompt: () => string;
}

const rotY = (p: Pt, deg: number): Pt => {
  const r = deg2rad(deg), cs = Math.cos(r), sn = Math.sin(r);
  return { x: p.x * cs + p.z * sn, y: p.y, z: -p.x * sn + p.z * cs };
};

/** 经线圈：XY 平面那圈过两极的大圆绕 Y 轴转到 θ；纬线圈：纬度 lat 上那圈，随转角自转。 */
function ringPoint(kind: "meridian" | "parallel", a: number, th: number, lat: number): Pt {
  if (kind === "meridian") {
    return { x: Math.cos(a) * Math.cos(th), y: Math.sin(a), z: Math.cos(a) * Math.sin(th) };
  }
  return rotY({ x: Math.cos(lat) * Math.cos(a), y: -Math.sin(lat), z: Math.cos(lat) * Math.sin(a) }, th);
}

/**
 * 机位球控件。cfg = { rotation, tilt, zoom }（后端档位）。
 * 返回 { el, canvas, readout, get, set, setTemplate, prompt } —— 状态属于这块面板这一次调用，
 * 随面板销毁，不落模块级 store。
 */
export function createAngleOrb(o: {
  cfg?: Partial<AngleState>; onChange?: (a: AngleState) => void; size?: number;
} = {}): AngleOrbHandle {
  const size = o.size ?? 160;
  const angle: AngleState = {
    rotation: Number(o.cfg?.rotation) || 0,
    tilt: Number.isFinite(Number(o.cfg?.tilt)) ? Number(o.cfg?.tilt) : 0,
    zoom: Number.isFinite(Number(o.cfg?.zoom)) ? Number(o.cfg?.zoom) : DEFAULT_ANGLE.zoom,
  };
  let template = "";
  let dragging = false, lastX = 0, lastY = 0, dragMoved = 0;

  const canvas = el("canvas", {
    class: "neo-angle-canvas",
    attrs: { width: String(size), height: String(size), title: t("拖动 = 绕主体转相机，松手吸附到档位") },
  }) as HTMLCanvasElement;
  const readout = el("span", { class: "neo-angle-readout" });
  const dpr = Math.max(1, Math.min(3, (typeof window !== "undefined" ? window.devicePixelRatio : 1) || 1));
  canvas.width = size * dpr;
  canvas.height = size * dpr;
  canvas.style.width = canvas.style.height = `${size}px`;

  const R = size / 2 * 0.92;
  const proj = (p: Pt): [number, number] => {
    const s = PERSP / (PERSP - p.z);
    return [size / 2 + p.x * s * R, size / 2 + p.y * s * R];
  };

  function draw(): void {
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, size, size);
    ctx.lineJoin = "round";
    ctx.lineCap = "round";

    // 线框球：12 条经线 + 5 条纬线，整张网随转角自转
    ctx.strokeStyle = dragging ? WIRE_DRAG : WIRE;
    ctx.lineWidth = 0.7;
    const step = (Math.PI * 2) / SEGMENTS;
    for (let i = 0; i < MERIDIANS; i++) {
      const th = (Math.PI * i) / MERIDIANS + deg2rad(angle.rotation);
      ctx.beginPath();
      for (let a = 0; a <= SEGMENTS; a++) {
        const [px, py] = proj(ringPoint("meridian", a * step, th, 0));
        if (a === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
      }
      ctx.stroke();
    }
    const lats = [-60, -30, 0, 30, 60].slice(5 - PARALLELS);
    for (const lat of lats) {
      ctx.beginPath();
      for (let b = 0; b <= SEGMENTS; b++) {
        const [px, py] = proj(ringPoint("parallel", b * step, angle.rotation, deg2rad(lat)));
        if (b === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
      }
      ctx.stroke();
    }

    // 相机：面按平均深度升序铺（远的先画），背对观众的整面剔掉
    const { faces, lensTip, recDot } = cameraFaces(angle.rotation, angle.tilt);
    for (const f of [...faces].sort((a, b) => a.avgDepth - b.avgDepth)) {
      if (!faceVisible(f.pts)) continue;
      ctx.beginPath();
      f.pts.forEach((p, i) => {
        const [px, py] = proj(p);
        if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
      });
      ctx.closePath();
      ctx.fillStyle = f.fill;
      ctx.fill();
      ctx.strokeStyle = f.edge;
      ctx.lineWidth = f.w;
      ctx.stroke();
    }

    // 一条激光从镜口指到球心：这一发拍的是球心那个主体
    ctx.strokeStyle = LASER;
    ctx.lineWidth = 1;
    ctx.setLineDash([3, 3]);
    const [lx, ly] = proj(lensTip);
    ctx.beginPath();
    ctx.moveTo(lx, ly);
    ctx.lineTo(size / 2, size / 2);
    ctx.stroke();
    ctx.setLineDash([]);
    const [rx, ry] = proj(recDot);
    ctx.fillStyle = LASER;
    ctx.beginPath();
    ctx.arc(rx, ry, 1.8, 0, Math.PI * 2);
    ctx.fill();
  }


  const sliderRow = (label: string, min: number, max: number, stepv: number, value: number,
    onInput: (v: number) => void): HTMLElement => {
    const input = el("input", {
      class: "neo-angle-slider",
      attrs: { type: "range", min: String(min), max: String(max), step: String(stepv), value: String(value) },
    }) as HTMLInputElement;
    input.addEventListener("input", () => onInput(Number(input.value)));
    return el("label", { class: "neo-angle-row" }, [
      el("span", { class: "neo-angle-row-label", text: label }),
      input,
      el("span", { class: "neo-angle-row-value" }),
    ]);
  };

  const stepRot = (d: number): void => { angle.rotation = snapToNearest(angle.rotation + d, ROTATION_VALUES); };
  const stepTilt = (d: number): void => {
    const i = Math.max(0, Math.min(TILT_VALUES.length - 1, TILT_VALUES.indexOf(angle.tilt) + d));
    angle.tilt = TILT_VALUES[i];
  };
  const key = (glyph: string, title: string, cls: string, onStep: () => void): HTMLElement => el("div",
    { class: `neo-angle-key ${cls}` }, [el("button", {
      text: glyph, attrs: { type: "button", title },
      on: { click: () => { onStep(); sync(); } },
    })]);

  const rotRow = sliderRow(t("转角"), -180, 180, 45, rotationToDisplay(angle.rotation), (v) => {
    angle.rotation = displayToRotation(v);
    sync();
  });
  const tiltRow = sliderRow(t("俯仰"), 0, TILT_VALUES.length - 1, 1, Math.max(0, TILT_VALUES.indexOf(angle.tilt)), (v) => {
    angle.tilt = TILT_VALUES[Math.max(0, Math.min(TILT_VALUES.length - 1, v))];
    sync();
  });
  const zoomRow = sliderRow(t("镜头"), 0, ZOOM_VALUES.length - 1, 1, Math.max(0, ZOOM_VALUES.indexOf(angle.zoom)), (v) => {
    angle.zoom = ZOOM_VALUES[Math.max(0, Math.min(ZOOM_VALUES.length - 1, v))];
    sync();
  });

  function sync(): void {
    readout.textContent = angleLabel(angle);
    const rows: [HTMLElement, number, string][] = [
      [rotRow, rotationToDisplay(angle.rotation), `${rotationToDisplay(angle.rotation)}°`],
      [tiltRow, Math.max(0, TILT_VALUES.indexOf(angle.tilt)), tiltLabel(angle.tilt)],
      [zoomRow, Math.max(0, ZOOM_VALUES.indexOf(angle.zoom)), zoomLabel(angle.zoom)],
    ];
    for (const [row, val, text] of rows) {
      const input = row.querySelector("input") as HTMLInputElement | null;
      const tag = row.querySelector(".neo-angle-row-value") as HTMLElement | null;
      if (input) input.value = String(val);
      if (tag) tag.textContent = text;
    }
    draw();
    o.onChange?.(angle);
  }

  // 拖球 = 绕主体转相机：横向吃转角（每像素 DRAG_SENSITIVITY 度），纵向吃俯仰（连续角，实时夹在
  // TILT_DRAG_MIN..MAX）；松手吸附到离散档位。总位移不到 DRAG_SLOP 算点按，档位不动。
  canvas.addEventListener("pointerdown", (e) => {
    dragging = true;
    dragMoved = 0;
    lastX = e.clientX; lastY = e.clientY;
    try { canvas.setPointerCapture(e.pointerId); } catch { /* 捕获不上，window 上照收 */ }
    const move = (ev: PointerEvent) => {
      if (!dragging) return;
      const dx = ev.clientX - lastX, dy = ev.clientY - lastY;
      lastX = ev.clientX; lastY = ev.clientY;
      dragMoved += Math.abs(dx) + Math.abs(dy);
      angle.rotation += dx * DRAG_SENSITIVITY;
      angle.tilt = Math.max(TILT_DRAG_MIN, Math.min(TILT_DRAG_MAX, angle.tilt - dy * DRAG_SENSITIVITY));
      sync();
    };
    const up = () => {
      if (!dragging) return;
      dragging = false;
      window.removeEventListener("pointermove", move);
      window.removeEventListener("pointerup", up);
      window.removeEventListener("pointercancel", up);
      if (dragMoved >= DRAG_SLOP) {
        angle.rotation = snapToNearest(angle.rotation, ROTATION_VALUES);
        angle.tilt = snapToNearest(angle.tilt, TILT_VALUES);
      }
      sync();
    };
    window.addEventListener("pointermove", move);
    window.addEventListener("pointerup", up);
    window.addEventListener("pointercancel", up);
  });

  const root = el("div", { class: "neo-angle" }, [
    el("div", { class: "neo-angle-stage" }, [
      key("▲", t("俯仰升一档"), "k-up", () => stepTilt(1)),
      key("◀", t("转角向左一档"), "k-left", () => stepRot(-45)),
      key("▶", t("转角向右一档"), "k-right", () => stepRot(45)),
      key("▼", t("俯仰降一档"), "k-down", () => stepTilt(-1)),
      canvas,
    ]),
    el("div", { class: "neo-angle-side" }, [
      rotRow, tiltRow, zoomRow,
      el("div", { class: "neo-angle-readout-row" }, [readout]),
    ]),
  ]);
  sync();
  return {
    el: root,
    canvas,
    readout,
    get: () => ({ ...angle }),
    set: (next) => {
      if (next.rotation !== undefined) angle.rotation = snapToNearest(Number(next.rotation), ROTATION_VALUES);
      if (next.tilt !== undefined) angle.tilt = snapToNearest(Number(next.tilt), TILT_VALUES);
      if (next.zoom !== undefined) angle.zoom = snapToNearest(Number(next.zoom), ZOOM_VALUES);
      sync();
    },
    setTemplate: (tpl) => { template = String(tpl ?? ""); },
    prompt: () => anglePrompt(angle, template),
  };
}
