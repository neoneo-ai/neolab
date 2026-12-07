/**
 * context.ts — 姿势页的共享上下文（类型与常量）。
 *
 * 页面（page.ts）持有那一份 state 与一叠 DOM，工具条层 / 姿势库弹窗 / 道具弹窗 / 元数据层 /
 * 导出层五个模块都从这一份上下文读写。类型单独一件是为了避开循环 import：page 装五个模块，
 * 五个模块只认 context 的形状，不回头 import page（与画布页 context.ts 同一形态）。
 *
 * 跨模块的重画一律走上下文上的函数槽（paintPropGrid / paintLibGrid / closePropModal …），
 * 由 page.ts 装配时逐个填上：模块之间不直接伸手拿对方的函数，也就不会绕出循环依赖。
 */
import type { PoseExportSet, PoseLibIndex, PoseStatus } from "../../engine";
import type { PropChoice } from "../../lib/pose-bridge";

/** 缺包 / 后端未就绪 / 旧后端进程时自动重查的间隔：重启完自己接上，不靠人工点「重新检查」。 */
export const POSE_STATUS_POLL_MS = 4000;
/** 画布挂上后等 pose:ready 的封顶：与桥请求的超时同一档，超时重载画布一次。 */
export const POSE_BRIDGE_WATCHDOG_MS = 15000;
/** 导出尺寸的兜底档：页面 meta/list 没给 sizes 时面板出这几档。 */
export const FALLBACK_SIZES = [512, 768, 1024];

/** 门禁数组里收的控件：只有这三类吃 disabled（卡片是 button，页码条与 chip 也是 button）。 */
export type GateEl = HTMLButtonElement | HTMLSelectElement | HTMLInputElement;

/** meta/list 的一行（素体 / 外观 / 视角 / 导出格式共用这一张形状）。 */
export interface MetaRow { key: string; label: string; hint?: string }

/** 上一次导出的那一批：「送进图片编辑」按同下标取控制图，尺寸照导出的边长。 */
export interface LastExport { formats: string[]; saved: PoseExportSet; size: number }

/** 页面状态：一个稳定对象引用，模块改字段而不是换引用（换引用要把新引用发回上下文）。 */
export interface PoseState {
  /** 画布镜像回来的状态（pose:state 与动作结果都往这里并） */
  canvas: Record<string, unknown>;
  /** 后端 /studio/pose/status 下发的能力位（parsePoseCaps 归一过的） */
  caps: Record<string, boolean>;
  /** meta/list 的素体清单（标准素体白名单筛过的） */
  metaModels: MetaRow[];
  /** meta/list 的道具项：自由填写的名字只在这份清单里解析，不猜定义 */
  propChoices: PropChoice[];
  /** pose/scenes/ 的本机存档：姿势库弹窗下半那一列 */
  sceneNames: string[];
  /** 合并库索引（未同步 / 旧后端 = null，弹窗出同步指引） */
  libIndex: PoseLibIndex | null;
  libShown: number;        // 库卡片这一屏渲染到第几条
  libListShown: number;    // 本机存档这一列这一屏渲染到第几条
  propPageIdx: number;     // 道具卡片当前页（布局偏好，落 localStorage）
  libCharKey: string;      // 空串 = 全部基座
  libOriginKey: string;    // 空串 = 全部来源
  libGroupKey: string;     // 空串 = 全部分组
  propSourceKey: string;   // 道具分类 chip；空串 = 全部分类
  pickedProp: string;      // 场上道具里当前选中的那一件
  lastExport: LastExport | null;
  libOn: boolean;          // 门禁：读得到本机文件
  panelOn: boolean;        // 门禁：姿势动作打得进画布（caps.hostUi）
}

/** 页面装配时造好的共用 DOM：五个模块都从这一张表拿同一批节点。 */
export interface PoseDom {
  host: HTMLElement;
  /** 画布容器：iframe 住在这一层，状态提示也铺在这一层 */
  stage: HTMLElement;
  /** 旧姿势包没有宿主命令层时那条说明 */
  notice: HTMLElement;
  stateBox: HTMLElement;
  formatBox: HTMLElement;
  propList: HTMLElement;
  modelSel: HTMLSelectElement;
  lookSel: HTMLSelectElement;
  viewSel: HTMLSelectElement;
  sizeSel: HTMLSelectElement;
  poseName: HTMLInputElement;
  exportLabelInput: HTMLInputElement;
  propName: HTMLInputElement;
  btnSavePose: HTMLButtonElement;
  btnAddMember: HTMLButtonElement;
  btnDelMember: HTMLButtonElement;
  btnResetPose: HTMLButtonElement;
  btnGroundProp: HTMLButtonElement;
  btnDelProp: HTMLButtonElement;
  btnExportSet: HTMLButtonElement;
  btnShot: HTMLButtonElement;
  btnSendEdit: HTMLButtonElement;
}

/** 递给五个模块的上下文。函数槽由 page.ts 装配时填齐。 */
export interface PoseCtx {
  dom: PoseDom;
  state: PoseState;

  /* ---- 桥：发 / 请求 / 动作 ---- */
  request(type: string, payload?: Record<string, unknown>): Promise<unknown>;
  action(name: string, args?: Record<string, unknown>): Promise<Record<string, unknown>>;
  /** 一次动作期间锁控件：桥是异步的，连点会在页面里排成一队；跑完按能力位恢复 */
  run(fn: () => Promise<unknown>): Promise<void>;

  /* ---- 门禁：libGate 管「读得到本机文件」，panelGate 管「姿势动作打得进画布」 ---- */
  libGate: GateEl[];
  panelGate: GateEl[];
  setLib(on: boolean): void;
  setPanel(on: boolean): void;

  /* ---- 跨模块重画（page.ts 装配时填） ---- */
  paintPropGrid(): void;
  paintLibGrid(): void;
  paintPoseList(): void;
  paintState(s: Record<string, unknown>): void;
  paintSendEdit(): void;
  repaintLibChips(): void;
  libCharRows(): MetaRow[];
  refreshProps(): Promise<void>;
  refreshScenes(): Promise<void>;
  /** 两扇弹窗不叠：开一扇就把另一扇收起 */
  closeLibModal(): void;
  closePropModal(): void;
}

export type { PoseExportSet, PoseLibIndex, PoseStatus, PropChoice };
