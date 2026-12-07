/**
 * pose-bridge.ts — 宿主 ↔ 姿势页（three.js SPA）那条桥（源 `studio/web/pose/pose.js` 移植）。
 *
 * 桥的名单与方向照参考端逐字同名（`studio/pose.py` 的 BRIDGE_MESSAGES 下发同一份）：
 *   页面 → 宿主  pose:ready        页面装配完，宿主立刻回一份 pose:theme
 *   页面 → 宿主  pose:state        画布状态快照（素体 / 人数 / 道具数）
 *   宿主 → 页面  pose:theme        能力位与语言：caps.hostUi 决定页面收不收自己的控件
 *   宿主 → 页面  pose:export-image 请求导出画布，页面从回复端口回 {data, name}
 *   宿主 → 页面  pose:save-scene   请求序列化场景，页面从回复端口回 {scene}
 *   宿主 → 页面  pose:open-scene   把已存场景装回页面
 *   宿主 → 页面  pose:call         一个动作，页面从回复端口回 {ok, data} 或 {ok:false, error}
 * 请求类消息带 MessageChannel 回复端口：回复只落在这条端口上，宿主页上另挂一个 iframe 也冒充不了回复。
 * 入站通知另外认两件事 —— 来源必须是本页这张 iframe，origin 必须与宿主同源（桌面壳与浏览器直连
 * 都是同源伺服，dev 走 vite 代理也是同源，两条模式同一句 event.origin === location.origin）。
 *
 * 这一版是**宿主面板档**（caps.hostUi=true，与参考端同档）：页面收起自己的 demo 控件，
 * 面板的控件挂在画布上的两条透明工具条（左上 姿势库 / 角色与外观 / 道具，右上 保存姿势 /
 * 导出图组 / 画布状态），每个动作都经 pose:call 落进页面。参考端的云端姿势库（pose_cloud）
 * 不在这一版范围内 —— 库来源只有本机那一条，道具表只有 meta/list 那一份。
 *
 * 这份文件是纯逻辑：不 import DOM 之外的东西，判据在 web/tests/js/m13-pose.test.mjs 里钉着。
 */
import { t, tf } from "./i18n";

/** 入口页地址：产物是 `base: './'` 的相对 import，必须有目录深度（理由见 app/neostudio/pose.py）。 */
export const POSE_DIST_URL = "/pose-dist/index.html";

export const BRIDGE = {
  ready: "pose:ready",
  state: "pose:state",
  theme: "pose:theme",
  call: "pose:call",
  exportImage: "pose:export-image",
  saveScene: "pose:save-scene",
  openScene: "pose:open-scene",
} as const;

export const BRIDGE_MESSAGES: string[] = Object.values(BRIDGE);

/** 页面不回包就解锁控件：一次点击不许把面板锁死（参考端同一数值）。 */
export const CALL_TIMEOUT_MS = 15000;
/** /studio/pose/export_set 一次落盘的上限，与后端常量同值。 */
export const MAX_SET_FILES = 12;

/** ControlNet 吃得下的导出口档（页面 6 档里的 5 档，shaded 是带光影的渲染图，不是控制图）。
 *  排在前面的优先当这一发的控制图：骨架锁姿势、深度锁空间、法线锁表面、线稿锁轮廓、剪影锁外形。 */
export const CONTROL_FORMAT_ORDER = ["skeleton", "depth", "normal", "lineart", "silhouette"];

/** 各口档的锁形句：骨架那档不写在这里 —— 它是编辑页姿势模式的默认触发词，面板自己认，两处不各存一份。 */
export const CONTROL_LOCK_PROMPT: Record<string, string> = {
  depth: "Adopt the spatial layout and depth structure of the ControlNet depth reference, keeping the subject, clothing, lighting and style of <image1>, high quality, sharp details, 4k",
  normal: "Adopt the surface orientation and geometry of the ControlNet normal reference, keeping the subject, clothing, lighting and style of <image1>, high quality, sharp details, 4k",
  lineart: "Adopt the contour lines and outline structure of the ControlNet lineart reference, keeping the subject, clothing, lighting and style of <image1>, high quality, sharp details, 4k",
  silhouette: "Adopt the outer shape and silhouette of the ControlNet silhouette reference, keeping the subject, clothing, lighting and style of <image1>, high quality, sharp details, 4k",
};

/** 照片 → 3D 的引擎偏好（姿势页 core/photo3d.js 写进 localStorage 的那条）：宿主模式钉在骨架档。
 *  网格档的本机估点服务只随姿势仓库 dev 挂载，探针必失败，页面每次进页冒一条蓝底提示。 */
export const PHOTO3D_ENGINE_KEY = "poseDemo.photo3dEngine.v2";
export const PHOTO3D_ENGINE_STATIC = "skeleton";

/** 姿势页 iframe 的 sandbox：只要脚本、同源存储与被拦截的下载（不给 popups / forms / top-navigation）。 */
export const POSE_SANDBOX = "allow-scripts allow-same-origin allow-downloads";

/** 这一发是不是桥上的消息：桥外的 postMessage（浏览器扩展、页面自己发的其它消息）一律不认。 */
export function isBridgeMessage(type: unknown): boolean {
  return BRIDGE_MESSAGES.includes(String(type ?? ""));
}

/** 入站闸：来源必须是本页这张 iframe 的窗口，origin 必须与宿主同源。两条任一不过就是别人的消息。 */
export function acceptBridgeMessage(ev: {
  source?: unknown; origin?: unknown; data?: { type?: unknown };
}, frameWindow: unknown, origin: string): boolean {
  if (!frameWindow || ev.source !== frameWindow) return false;
  if (ev.origin !== origin) return false;
  return isBridgeMessage(ev.data?.type);
}

/** 桥的能力位（后端 /studio/pose/status 下发）：键位与参考端 studio/pose.py 的 BRIDGE_CAPS 同名，
 *  缺项按 False 落（旧包少字段也不崩）。hostUi 决定页面收不收自己的 demo 控件。 */
export function parsePoseCaps(status: { caps?: Record<string, boolean> } | null): Record<string, boolean> {
  const raw = status?.caps || {};
  const out: Record<string, boolean> = {};
  for (const key of ["pose", "timeline", "export", "scene", "photo3d", "mesh",
                     "pano", "body_import", "lib_write", "hostUi"]) {
    out[key] = raw[key] === true;
  }
  return out;
}


/** 这一批里哪一口档当控制图：按 CONTROL_FORMAT_ORDER 的优先级挑第一张能用的，都没有给空串。 */
export function controlFormatFor(formats: string[]): string {
  return CONTROL_FORMAT_ORDER.find((f) => (formats || []).includes(f)) || "";
}

/** 那张控制图落盘后叫什么：导出请求与落盘同序（后端逐张写，重名才追加序号），控制图取同下标。 */
export function controlFileFor(formats: string[], saved: string[]): string {
  const fmt = controlFormatFor(formats);
  if (!fmt) return "";
  return (saved || [])[(formats || []).indexOf(fmt)] || "";
}

/** 这批只有带光影的渲染图（不是控制图）：「送进编辑页」在这条上灰着，送过去那一发必败。 */
export function isShadedOnly(formats: string[]): boolean {
  return controlFormatFor(formats) === "";
}

/** 落盘文件名的禁字符（Windows 那一套）：写成字符串表而不是正则字面量 ——
 *  正则里的引号会把 scripts/i18n_scan.py 的状态机带偏，扫出一堆不存在的 key。 */
const NAME_BAD_CHARS = "<>:\"/\\|?*";

function hasBadNameChar(item: string): boolean {
  for (const ch of item) {
    if (NAME_BAD_CHARS.includes(ch)) return true;
    const code = ch.charCodeAt(0);
    if (code < 32 || code === 127) return true;
  }
  return false;
}

/** 姿势名的形状闸（与后端 pose.py 的 _clean_scene_name 同一口径）：Windows 禁字符与点号收尾都不认。 */
export function sceneNameOk(raw: string): boolean {
  const item = String(raw ?? "").trim();
  if (!item || item.replace(/\.+$/, "") !== item) return false;
  return item.length <= 64 && !hasBadNameChar(item);
}

/** 导出标签 → 落盘名前缀：认不出给默认名 pose（与后端 _clean_export_label 同一口径）。 */
export function exportLabel(raw: string): string {
  const item = String(raw ?? "").trim().split("/").pop() || "";
  if (!item || item.replace(/\.+$/, "") !== item) return "pose";
  return item.length > 64 || hasBadNameChar(item) ? "pose" : item;
}

/** 桥的回复端口形状（MessagePort 的最小面，测试里用假端口喂）。
 *  事件参数收 any：结构类型要吃得下浏览器那份 MessageEvent，写窄了真的 MessagePort 反而塞不进来。 */
export interface ReplyPort {
  onmessage: ((ev: any) => void) | null;
  onmessageerror: ((ev: any) => void) | null;
}

/** 一次桥上的请求：发一条带回复端口的消息，等页面从端口回话，不回就超时。
 *  「页面不回」是常态（旧包没有命令层、页面正忙），超时是这条路的正常出口，不是异常。
 *  MessageChannel 由调用方交进来：这份文件要在 node 里跑判据，不在模块顶层碰浏览器对象。 */
export function requestViaChannel(opts: {
  post: (type: string, payload: Record<string, unknown>, port?: unknown) => void;
  channel: { port1: ReplyPort; port2: unknown };
  timeout: (fn: () => void, ms: number) => number;
  clear: (id: number) => void;
  type: string;
  payload?: Record<string, unknown>;
  timeoutMs?: number;
}): Promise<unknown> {
  return new Promise((resolve, reject) => {
    const port = opts.channel.port1;
    const timer = opts.timeout(() => reject(new Error("pose_timeout")), opts.timeoutMs ?? CALL_TIMEOUT_MS);
    port.onmessage = (ev) => { opts.clear(timer); resolve(ev.data); };
    port.onmessageerror = () => { opts.clear(timer); reject(new Error("pose_reply_unreadable")); };
    opts.post(opts.type, opts.payload ?? {}, opts.channel.port2);
  });
}

/** pose:call 的回复 → 动作结果：{ok:false, error} 在这变成异常，调用处只写成功路径。 */
export function unwrapCallReply(reply: unknown): Record<string, unknown> {
  const got = (reply ?? {}) as { ok?: boolean; error?: string; data?: Record<string, unknown> };
  if (got.ok !== true) throw new Error(got.error || "pose_call_rejected");
  return got.data || {};
}

/** /studio/pose/status 的回复形状闸：`installed` 必须是真布尔才算「后端答过这条」。
 *
 *  为什么要有这一道：旧版后端进程里没有这条路由，请求落进 SPA 兜底拿回首页 HTML，
 *  而 `engine.call` 把非 JSON 的 body 落成 `{}`（engine.ts 那句 `.catch(() => ({}))`）——
 *  200 + `{}` 一路走下去就是 `installed: undefined` → 页面报「3D 姿势未安装」。
 *  那一发真该说的是「后端进程是旧版，重启它」：缺包与旧进程两条药方不同，不许混成一句。 */
export function isPoseStatusShape(raw: unknown): boolean {
  return !!raw && typeof raw === "object" && typeof (raw as { installed?: unknown }).installed === "boolean";
}

/* ============ 宿主面板档（hostUi=true）的常量与纯判据（源 pose.js 同一段移植） ============ */

/** 随包姿势库（`<数据根>/pose/lib`，后端 pose.py 的 LIB_PREFIX 伺服）：一条是一整场（多人 + 道具 + 视角）。 */
export const LIB_PREFIX = "/pose-lib";
export const LIB_INDEX = `${LIB_PREFIX}/index.json`;
/** 一次渲染的卡片上限：库里 700+ 条全塞进 DOM，首屏与滚动都撑不住。 */
export const LIB_PAGE = 200;
/** 本机存档那一列的分页上限：列表比卡片窄，一屏塞的行数更少。 */
export const LIB_LIST_PAGE = 120;
/** 缩略图优先级，与姿势页 thumbOf 同一条（clay 是写实渲染那张，一眼看得出姿势）。 */
export const LIB_VARIANTS = ["clay", "skeleton", "silhouette", "depth"];

/** 合并库每条的出处：预设随仓库分发只读，本地是本机自己写的姿态（云端那档这一版没有）。 */
export const LIB_ORIGIN_CLASS: Record<string, string> = { lib: "ship", lab: "lab", cloud: "cloud" };
export const LIB_ORIGIN_LABEL: Record<string, string> = {
  lib: t("预设"), lab: t("本地"), cloud: t("云端"),
};
export const LIB_ORIGIN_TITLE: Record<string, string> = {
  lib: ` · ${t("预设库：随姿势仓库分发，只读")}`,
  lab: ` · ${t("本地库：本机自己写的姿态")}`,
  cloud: ` · ${t("云端库：OSS 上那棵树，取回的文件缓存在本机")}`,
};
export const LIB_ORIGIN_ORDER = [{ key: "lib", label: t("预设") }, { key: "lab", label: t("本地") }];

/** 库没同步时弹窗里那句话：一个空浏览器不是库的样子（口径与后端缺包指引同一类）。 */
export const LIB_SYNC_HINT = t("姿势库未同步：跑 tools\\sync_pose_lib.ps1 -Source <3d-pose-art 仓库根> 把库同步进")
  + t(" <数据根>/pose/lib") + t("，同步完刷新页面就生效。");

/** 道具卡片一页 120 件：整张道具表在弹窗里翻页，页码是布局偏好，重开停在同一页。 */
export const PROP_PAGE_KEY = "neo_studio_pose_prop_page";
export const PROP_PAGE_SIZE = 120;

/** 道具分类 chip 的档位：meta/list 每条道具项的 source 就是前两档（程序化 / 注册表 GLB）。 */
export const PROP_SOURCE_ROWS = [
  { key: "builtin", label: t("程序化") },
  { key: "glb", label: t("注册表") },
  { key: "cloud", label: t("云端") },
];

/** 产物里写死的道具那一级（pose.py 伺服 /models/props/）：卡片预览图按这一级拼地址。 */
export const MODELS_PREFIX = "/models";
export const PROPS_DIRNAME = "props";

/** 面板只发标准男 / 标准女两具基座（姿势仓库 CHARACTERS 表首两条）：Mixamo、SMPL 派生与用户自备
 *  GLB 的授权条款不在我们手里，一律不进面板。兜底名只是页面没报 label 时才用。 */
export const STANDARD_CHAR_KEYS = ["bodyMale", "bodyFemale"];
const STANDARD_CHAR_LABELS = [t("标准男性"), t("标准女性")];
/** 页面开局挂的就是标准男基座：素体下拉与库的基座筛选都以它起头 —— 下拉停在「选择素体…」时
 *  「加素体」会跟着页面当前素体走，用户看不见自己将拿到哪具身。 */
export const DEFAULT_CHAR_KEY = STANDARD_CHAR_KEYS[0];

/** 页面开局是摄影棚灰（姿势页 LOOKS.studio），面板按产品口径把外观定在暗色档。 */
export const DEFAULT_LOOK_KEY = "dark";
/** ControlNet 导出默认落在「当前视角」：面板不动用户调好的机位就能出图。 */
export const DEFAULT_VIEW_KEY = "current";


/** 道具显示名归一：页面 label 带全角括号后缀（细剑（Sting））时，括号前的名字也算同一个名字。 */
export function propChoiceName(text: unknown): string {
  return String(text ?? "").trim().toLowerCase()
    .replace(/[（(].*?[)）]\s*$/, "")
    .replace(/\s+/g, "");
}

/**
 * 自由填写的道具名 → 页面认的 propKey（内置 `builtin:chair`、注册表 `glb:arrow.glb`）。
 *
 * 面板上看见的是中文 label（椅子），页面 addProp 要的是带前缀的 propKey，中间这一层只能宿主做：
 * 内置道具表在姿势包里，宿主不许复刻它的定义，只做「名字 → 清单里那一项」的查找。
 * 认四种写法：全 key、裸 id（chair / arrow.glb）、中文 label（椅子 / 细剑）。
 */
export function resolvePropChoice(
  input: string,
  options: { key?: string; propKey?: string; label?: string }[],
): string | null {
  const full = propChoiceName(input);
  if (!full) return "";
  const q = full.replace(/\.glb$/, "");   // 带扩展名的写法（arrow.glb）与裸名（arrow）同一个落点
  const rows = Array.isArray(options) ? options : [];
  const keyOf = (r: { key?: string; propKey?: string }): string => String(r.key ?? r.propKey ?? "");
  const bareOf = (r: { key?: string; propKey?: string }): string =>
    propChoiceName(keyOf(r).replace(/^(builtin|glb):/, "")).replace(/\.glb$/, "");
  const hit = rows.find((r) => propChoiceName(keyOf(r)) === full)
    || rows.find((r) => propChoiceName(r.label) === full)
    || rows.find((r) => bareOf(r) === q);
  return hit ? keyOf(hit) : null;
}

/** meta/list 的素体清单 → 面板发得出的那几档（标准男 / 标准女）：白名单外的档一条不出，
 *  label 用页面那份，面板不复刻定义。 */
export function standardCharOptions(
  models: { key?: string; label?: string }[],
): { key: string; label: string }[] {
  return STANDARD_CHAR_KEYS.reduce<{ key: string; label: string }[]>((acc, key, i) => {
    const hit = (models || []).find((m) => String(m.key) === key);
    if (hit) acc.push({ key, label: hit.label || STANDARD_CHAR_LABELS[i] });
    return acc;
  }, []);
}

/** 卡片缩略图优先级：clay 是写实渲染那张；缺 clay 的条目落到 skeleton / silhouette / depth。 */
export function previewOf(entry: { preview?: Record<string, unknown> } | null): string {
  const p = entry?.preview || {};
  for (const key of LIB_VARIANTS) { if (p[key]) return String(p[key]); }
  return "";
}


/** 搜索口径与姿势仓库 poseLibrary.js 的 filterIndex 同一份字段表：label / 分类 / 标签 / id / source；
 *  origin 是合并库每条的出处（预设 lib / 本地 lab），旧版清单没这字段 = 本地库那份；
 *  charKey 是这条姿态挂的基座，旧版清单没这字段 = 没分派过基座，一筛基座就看不见它。 */
export function libFilter<T extends Record<string, unknown>>(
  entries: T[] | null | undefined,
  opts: { q?: string; group?: string; origin?: string; charKey?: string } = {},
): T[] {
  const { q = "", group = "", origin = "", charKey = "" } = opts;
  const text = String(q || "").trim().toLowerCase();
  return (entries || []).filter((e) => {
    if (group && !((e.groups as string[]) || []).includes(group)) return false;
    if (origin && String(e.origin || "lab") !== origin) return false;
    if (charKey && String(e.charKey || "") !== charKey) return false;
    if (!text) return true;
    const hay = [e.label, ...((e.categories as string[]) || []), ...((e.tags as string[]) || []), e.id, e.source]
      .join(" ").toLowerCase();
    return hay.includes(text);
  });
}

/** 按归并组分层：一条姿态可能挂多个组，只落在排最前的那个组里 —— 弹窗里出现两张同 id 的卡，点击会串。 */
export function libGroups<T extends Record<string, unknown>>(
  entries: T[] | null,
  groups: { key: string; label?: string }[] | null | undefined,
): { key: string; label: string; items: T[]; count: number }[] {
  const rank = new Map((groups || []).map((g, i) => [String(g.key), i]));
  const labelOf = new Map((groups || []).map((g) => [String(g.key), g.label || g.key]));
  const seen = new Set<string>();
  const buckets = new Map<string, T[]>();
  for (const e of entries || []) {
    const id = String(e?.id ?? "");
    if (seen.has(id)) continue;
    seen.add(id);
    const keys = ((e.groups as string[]) || []).map((k) => String(k));
    const key = keys.length
      ? keys.sort((a, b) => (rank.get(a) ?? 99) - (rank.get(b) ?? 99))[0]
      : "other";
    if (!buckets.has(key)) buckets.set(key, []);
    buckets.get(key)!.push(e);
  }
  return [...buckets.entries()]
    .sort((a, b) => (rank.get(a[0]) ?? 99) - (rank.get(b[0]) ?? 99))
    .map(([key, items]) => ({ key, label: labelOf.get(key) || key, items, count: items.length }));
}

/** 卡片副标题：人数与道具数写在最前 —— 多人场景要在卡片上分得出来；其后是分类头两条与来源。
 *  库里 preset / manual 这两种来源满库都是，标出来没意义，只有 photo3d / mixamo 这类真实来源值得看见。 */
export function libTagsOf(entry: Record<string, unknown> | null): string {
  const cats = [...new Set((entry?.categories as string[]) || [])].slice(0, 2).join(" / ");
  const source = String(entry?.source || "");
  const real = source && source !== "manual" && source !== "preset" ? ` · ${source}` : "";
  const people = tf("{0}人", Number(entry?.people) || 0);
  const props = tf(" · {0}道具", Number(entry?.props) || 0);
  return `${people}${props} · ${cats}${real}`;
}

/** 一件道具落在哪一档：本机那批看 meta/list 每条的 source。没有这字段的旧条目不落任何一档 ——
 *  它从不在弹窗里消失，只在「全部分类」里出现。 */
export function propSourceOf(choice: { source?: string; cloud?: boolean } | null): string {
  if (choice?.cloud) return "cloud";
  const source = String(choice?.source || "");
  return PROP_SOURCE_ROWS.some((r) => r.key === source) ? source : "";
}

/** 道具分类 chip 的条数从整张道具表数出来：点一颗 chip 之前，用户要看的是「这一档共几件」，
 *  不是搜索筛完剩几件。一件没有的档不出这一颗；整列只剩「全部」时连这颗也不出。 */
export function propSourceRows(
  choices: { source?: string; cloud?: boolean; label?: string }[],
): { key: string; label: string }[] {
  const counts = new Map<string, number>();
  for (const c of choices || []) {
    const key = propSourceOf(c);
    if (key) counts.set(key, (counts.get(key) || 0) + 1);
  }
  const hits = PROP_SOURCE_ROWS.filter((r) => counts.get(r.key));
  if (!hits.length) return [];
  return [{ key: "", label: tf("全部分类（{0}）", (choices || []).length) },
    ...hits.map((r) => ({ key: r.key, label: `${r.label}（${counts.get(r.key)}）` }))];
}



/* ============ 宿主面板档（hostUi=true）的界面档：导出 / 视角 / 挂点 / 状态行 ============
   库筛选与道具名解析的口径在上面（libFilter / libGroups / resolvePropChoice / standardCharOptions），
   这里只补参考端 pose.js 里那几张写死的档表 —— 界面顺序与默认勾选是产品口径，不在页面里各写一份。 */

/** 导出图组的格式档（参考端 EXPORT_FORMATS）：顺序就是界面顺序，def 是第一次出现时的勾选。 */
export const EXPORT_FORMATS: { key: string; label: string; def: boolean }[] = [
  { key: "shaded", label: t("渲染图"), def: true },
  { key: "depth", label: t("深度"), def: true },
  { key: "normal", label: t("法线"), def: true },
  { key: "skeleton", label: t("骨架"), def: false },
  { key: "lineart", label: t("线稿"), def: false },
  { key: "silhouette", label: t("剪影"), def: false },
];

/** 导出视角档（参考端 EXPORT_VIEW_OPTIONS）：current 是「当前视角」，其余走页面的 camera.presets。 */
export const EXPORT_VIEW_OPTIONS: { key: string; label: string }[] = [
  { key: "current", label: t("当前视角") },
  { key: "front", label: t("正面") },
  { key: "back", label: t("背面") },
  { key: "left", label: t("左侧") },
  { key: "right", label: t("右侧") },
  { key: "top", label: t("俯视") },
  { key: "bottom", label: t("仰视") },
  { key: "three_quarter", label: t("3/4 侧") },
];

/** 道具弹窗里「挂在谁身上」的挂点（参考端 PROP_ATTACH_OPTIONS）：空串 = 不挂（落地面）。 */
export const PROP_ATTACH_OPTIONS: { key: string; label: string }[] = [
  { key: "", label: t("不挂") },
  { key: "hand", label: t("手") },
  { key: "head", label: t("头") },
  { key: "chest", label: t("胸") },
  { key: "back", label: t("背") },
  { key: "waist", label: t("腰") },
];

/** 道具默认挂点：参考端默认「手」—— 拿在手里是最常见的用法。 */
export const DEFAULT_PROP_ATTACH = "hand";

/** 画布状态面板里要展示的键（参考端 STATE_ROWS）：其余键（poseCount / propCount 等）不进面板。 */
export const STATE_ROWS: { key: string; label: string }[] = [
  { key: "engine", label: t("引擎") },
  { key: "character", label: t("角色") },
  { key: "look", label: t("外观") },
  { key: "view", label: t("视角") },
  { key: "camera", label: t("相机") },
  { key: "scene", label: t("场景") },
  { key: "photo3dEngine", label: t("Photo3D 引擎") },
];

/** 出处角标的类名后缀（lib → ship / lab → lab）：认不出的出处落空串，卡片上不硬造一个角标。 */
export function originClass(origin?: string): string {
  return LIB_ORIGIN_CLASS[origin || ""] || "";
}

/** 出处角标的文字与底色：认不出落空标签 + 空色（行末角标与卡片角标共用这一份）。 */
export const LIB_ORIGIN_COLORS: Record<string, string> = {
  lib: "#6b7a90", lab: "#7fd6a0", cloud: "#7fb3d6",
};
export function originLabel(origin?: string): string {
  return LIB_ORIGIN_LABEL[origin || ""] || "";
}
export function originColor(origin?: string): string {
  return LIB_ORIGIN_COLORS[origin || ""] || "";
}

/** 库里的一页卡片（参考端 libPage）：越界页出空，不报错。 */
export function libPage<T>(entries: T[], page: number, pageSize = LIB_PAGE): T[] {
  const start = Math.max(0, (Math.max(1, page) - 1) * pageSize);
  return entries.slice(start, start + pageSize);
}

/** 道具的一页（参考端 propPage）：页码从 1 起。 */
export function propPage<T>(items: T[], page: number, pageSize = PROP_PAGE_SIZE): T[] {
  const start = Math.max(0, (Math.max(1, page) - 1) * pageSize);
  return items.slice(start, start + pageSize);
}

/** 道具弹窗里「挂在谁身上」的可选骨架（参考端 propMemberChoices）：只认带 index 的骨架。 */
export function propMemberChoices(state: { members?: { index?: number }[] }): { index: number; label: string }[] {
  return (state.members || [])
    .filter((m) => Number.isInteger(m?.index))
    .map((m) => ({ index: m.index as number, label: `#${(m.index as number) + 1}` }));
}

/** 导出图组的默认勾选（EXPORT_FORMATS 的 def 位）：面板第一次出现时勾这几档。 */
export function defaultExportFormats(): string[] {
  return EXPORT_FORMATS.filter((f) => f.def).map((f) => f.key);
}

/** 道具清单里的一条（页面 meta/list 的 props 行 + 宿主补齐的展示字段）：key 是页面认的那一条，
 *  label 是卡片上的名字，source 决定它落哪一颗分类 chip，preview 是道具目录里的相对路径。 */
export interface PropChoice {
  key: string;
  propKey?: string;
  label: string;
  source?: string;
  preview?: string;
  cloud?: boolean;
  path?: string;
}


