/**
 * gen-presets.ts — 加速预设（一键设置）：出图页 / 出片页 / 画布生成节点共用这一份。
 *
 * 一套预设 = 一键钉好的一组加速配置：挂哪几格角色权重、用哪张采样核 / 调度器 / 步数、
 * shift 落回出厂档。可用性全部由引擎 manifest 与模型清单判（roles / sampling.kernels /
 * schedulers / steps_by_scheduler / step_cache_modes + 本机候选权重）—— 这一层不写家族名、
 * 不写文件名：manifest 没声明的档位就不铺，本机没候选的预设就禁用并说破原因。
 *
 * 配对执法的权威在引擎 `validate_request`（pi_flow 只收 adapter、er_sde/beta 只收
 * vdn_stage、两者都与对方的权重互斥），这里只保证「不摆引擎要拒的组合」：
 * 预设里写清互斥角色（clears），应用时先清再钉。
 */
import { t } from "./i18n";
import { familyMatch, loraCandidates } from "./models-view";
import type { ModelLibraryRow } from "../engine";

/** 一套加速预设（定义层：要什么角色、清什么互斥角色、钉哪张采样档） */
export interface GenPresetDef {
  id: string;
  /** 下拉里的名字（一键设置的那颗） */
  label: string;
  /** 悬浮说明：这一套换来什么、与谁互斥 */
  title: string;
  /** 必须挂上的角色权重（本机要有候选才可用）；空 = 不要权重（纯参数档） */
  roles: string[];
  /** 应用时先清掉的角色：角色格清回「自动」，"lora" = 清掉全部 LoRA 行 */
  clears: string[];
  /** 采样核（家族 kernels 里有才钉） */
  sampler?: string;
  /** 调度器（家族 schedulers 里有、且在 steps_by_scheduler 词表里才钉） */
  scheduler?: string;
  /** 步数取 steps_by_scheduler[scheduler] 窗口里最大的一档（VDN 只收 8；pi 收 2/4 取 4） */
  stepsFromWindow?: boolean;
  /** 步间缓存档（tea 那一套：钉 step_cache 档并露阈值行） */
  stepCache?: string;
  /** 出片专属：验收面 = t2va 风格（锚点 / 参考是引擎显式拒的，页面侧清素材切模式） */
  t2vaOnly?: boolean;
  /** 采样核落家族第一档（kernels[0]，缺省 euler 那一档） */
  samplerFirst?: boolean;
  /** 步数落家族出厂步数（default_steps，H3 = 8 步） */
  factorySteps?: boolean;
  /** 挂上家族出厂默认 LoRA（sampling.default_lora，H3 = pika fl2va）：本机要有候选才可用 */
  defaultLora?: boolean;
  /** Plato Keys donor 投影（条件塔换 donor 塔 = TE 侧加速）：出片专属 + 能力位门控 */
  donorKey?: boolean;
  /** 只吃得下出片（donor 投影住出片模型面板扩展档） */
  videoOnly?: boolean;
  /** two-pass 精修（首遍半画布 -> 2x 上采样 -> 重噪 -> N 步精修）：出片专属 + 能力位门控 */
  twoPass?: boolean;
}

/** 出厂预设表：可用性判不出来的一律不摆（见 presetOptionOf），这里只是定义层。 */
export const GEN_PRESETS: GenPresetDef[] = [
  {
    id: "vdn",
    label: t("VDN 加速"),
    title: t("VDN 8 步蒸馏：stage 权重 + er_sde + beta + 8 步（与 adapter / LoRA 互斥；仅文生视频）"),
    roles: ["vdn_stage"],
    clears: ["adapter", "lora"],
    sampler: "er_sde",
    scheduler: "beta",
    stepsFromWindow: true,
    t2vaOnly: true,
  },
  {
    id: "pi",
    label: t("Pi 加速"),
    title: t("pi-Flow 少步蒸馏：加速 adapter + pi_flow + 2/4 步（DiT 只配 pruned 基座）"),
    roles: ["adapter"],
    clears: ["vdn_stage", "lora"],
    scheduler: "pi_flow",
    stepsFromWindow: true,
  },
  {
    id: "pika",
    label: t("Pika 加速"),
    title: t("出厂配对：家族默认 LoRA（pika fl2va）+ 出厂步数 + euler；清掉 adapter / VDN（与蒸馏档互斥未验收）"),
    roles: [],
    clears: ["adapter", "vdn_stage", "lora"],
    samplerFirst: true,
    factorySteps: true,
    defaultLora: true,
  },
  {
    id: "tea",
    label: t("TeaCache 加速"),
    title: t("步间缓存：跳步复用上一速度场（提速，画质轻微漂移）"),
    roles: [],
    clears: [],
    stepCache: "tea",
  },
  {
    id: "plato",
    label: t("Plato donor 投影"),
    title: t("条件塔换 donor 投影塔（plato_key）：TE 侧加速；出片专属，家族要验收 capabilities.plato_keys"),
    roles: [],
    clears: [],
    donorKey: true,
    videoOnly: true,
  },
  {
    id: "two_pass",
    label: "Two Pass",
    title: t("Two Pass：首遍半画布 -> 2x latent 上采样 -> 重噪 -> N 步精修 @目标画布（提速 + 省显存；v1 路线 simple / 8 步 / %64 画布）；8 步配出厂 pika LoRA"),
    roles: [],
    clears: ["adapter", "vdn_stage", "lora"],
    samplerFirst: true,
    factorySteps: true,
    defaultLora: true,
    twoPass: true,
    videoOnly: true,
  },
];

/** donor 投影候选裸名（模型根 plato_keys/ 直挂 *.safetensors；与 fillPlatoKeys 同口径）。 */
export function platoCandidate(rows: ModelLibraryRow[]): string {
  for (const r of rows ?? []) {
    if ((r.role ?? "") !== "plato_keys") continue;
    if (String(r.dir ?? "") !== "plato_keys") continue;
    if (/\.safetensors$/i.test(String(r.name ?? ""))) return String(r.name);
  }
  return "";
}

/** 可用性判定要吃的家族声明形状（manifest.families[] 的子集，结构兼容直接传） */
export interface PresetFamilyInfo {
  roles?: Array<{ role: string }>;
  sampling?: Record<string, unknown>;
  step_cache_modes?: string[];
  capabilities?: Record<string, unknown>;
}

export interface PresetOption {
  id: string;
  disabled: boolean;
  /** 禁用原因（说破缺什么：没声明 / 还在扫描） */
  reason: string;
  /** 结构声明齐备、但角色权重还没落盘：预设照选（默认加速可以是 VDN），角色留空，
   *  缺口流取来后再钉（用户口径 2026-12-21「默认就是 vdn」）。 */
  pendingWeight?: boolean;
}

/** 模型面板里这套预设拥有哪几行（2026-12-17 用户口径「选对应方案的时候，才出现对应的
 *  选项，其他都不显示」）：没拥有的行整块不显示；没选预设 = 基线全摆。
 *  `chrome` = 「扩展」折叠入口摆不摆：预设拥有某几扩展行时直接摆开（只有一行可折什么）。 */
export function presetPanelShows(def: GenPresetDef | undefined): {
  adapter: boolean; vdn: boolean; plato: boolean; lora: boolean; chrome: boolean;
} {
  if (!def) return { adapter: true, vdn: true, plato: true, lora: true, chrome: true };
  return {
    adapter: def.roles.includes("adapter"),
    vdn: def.roles.includes("vdn_stage"),
    plato: !!def.donorKey,
    // LoRA 不只有加速 LoRA：只有「清了 LoRA 且不钉回来」的预设（VDN / Pi）才隐藏 LoRA 块；
    // 钉出厂默认 LoRA 的（Pika）要摆着那行，其余预设（Tea）LoRA 照旧可加
    lora: !def.clears.includes("lora") || !!def.defaultLora,
    chrome: false,
  };
}

/** 某一角色在本机清单里的候选（预设要钉的那一发）：
 *  adapter 走引擎签名闸（familyMatch，别家 adapter = 内核显式拒）；
 *  vdn_stage 是目录角色（无 header 签名，引擎按 vdn/ 直挂目录铺行），只认角色。
 *  取第一发当默认候选 —— 要换哪一发由用户在模型面板里点，预设只保证「有得钉」。 */
export function resolveRoleModel(role: string, fam: string, rows: ModelLibraryRow[]): string {
  if (role === "adapter") {
    return rows.find((r) => (r.role ?? "") === "adapter" && familyMatch(r, fam))?.name ?? "";
  }
  if (role === "vdn_stage") {
    return rows.find((r) => (r.role ?? "") === "vdn_stage")?.name ?? "";
  }
  return "";
}

/** 预设钉的步数：steps_by_scheduler[scheduler] 窗口里最大的一档（蒸馏档质量随步数走，
 *  窗口内取高档）；窗口没有就 undefined（调用方落家族出厂步数）。 */
export function presetSteps(def: GenPresetDef, fam: PresetFamilyInfo | undefined): number | undefined {
  if (!def.stepsFromWindow || !def.scheduler) return undefined;
  const win = ((fam?.sampling?.steps_by_scheduler ?? {}) as Record<string, unknown>)[def.scheduler];
  const steps = Array.isArray(win) ? win.map((x) => Number(x)).filter((x) => Number.isFinite(x) && x >= 1) : [];
  return steps.length ? Math.max(...steps) : undefined;
}

/** 一套预设摆不摆得出来：manifest 声明（角色 / 采样核 / 调度器 / 步数窗口 / 步间缓存词表）
 *  × 本机候选（清单到手才判得了；没到手先禁用说「扫描中」，行一到重铺）。
 *  `famId` 是家族 id（adapter 候选过引擎签名闸要它；目录角色不挑家）。 */
export function presetOptionOf(def: GenPresetDef, fam: PresetFamilyInfo | undefined, rows: ModelLibraryRow[], loaded: boolean, famId = ""): PresetOption {
  const s = (fam?.sampling ?? {}) as Record<string, unknown>;
  const schedulers = (s.schedulers as string[] | undefined) ?? [];
  const kernels = (s.kernels as string[] | undefined) ?? [];
  const win = ((s.steps_by_scheduler ?? {}) as Record<string, unknown>)[def.scheduler ?? ""];
  const winSteps = Array.isArray(win) ? win : [];
  for (const role of def.roles) {
    if (!(fam?.roles ?? []).some((r) => r.role === role)) {
      return { id: def.id, disabled: true, reason: t("这一家没有声明这个角色") };
    }
    // 角色候选权重没落盘不禁用预设（用户口径 2026-12-21「默认就是 vdn」）：角色留空，
    // 缺口流报「缺」并下载、落定后再钉 —— 预设行照选，能不能用由引擎 validate_request 执法。
  }
  if (def.scheduler && (!schedulers.includes(def.scheduler) || !winSteps.length)) {
    return { id: def.id, disabled: true, reason: t("这一家没有声明这个调度器档") };
  }
  if (def.sampler && !kernels.includes(def.sampler)) {
    return { id: def.id, disabled: true, reason: t("这一家没有声明这个采样核") };
  }
  let loraPending = false;
  if (def.defaultLora) {
    // 出厂默认 LoRA（sampling.default_lora，模型根相对路径）：家族没声明不摆；本机没候选
    // 也不禁用（与角色权重同一口径，用户口径 2026-12-21「其他加速方式也要提供下载方式」）——
    // LoRA 行留空，缺口流报「缺」并下载、落定后 ensureDefaultLora 钉回。
    const dl = String(fam?.sampling?.default_lora ?? "").trim();
    if (!dl) return { id: def.id, disabled: true, reason: t("这一家没有声明出厂默认 LoRA") };
    if (loaded) {
      const want = dl.replace(/\\/g, "/").toLowerCase();
      loraPending = !loraCandidates(rows, "").some((r) =>
        String(r.path ?? "").replace(/\\/g, "/").toLowerCase().endsWith("/" + want));
    }
  }
  if (def.id === "tea" && !(fam?.step_cache_modes ?? []).includes("tea")) {
    return { id: def.id, disabled: true, reason: t("这一家不支持步间缓存") };
  }
  if (def.donorKey) {
    const caps = (fam?.capabilities ?? {}) as Record<string, unknown>;
    if (!caps.plato_keys) return { id: def.id, disabled: true, reason: t("这一家没有验收 donor 投影能力位") };
    if (loaded && !platoCandidate(rows)) return { id: def.id, disabled: true, reason: t("本机没有 donor 投影 key 候选") };
  }
  if (def.twoPass) {
    const caps = (fam?.capabilities ?? {}) as Record<string, unknown>;
    if (!caps.two_pass) return { id: def.id, disabled: true, reason: t("这一家没有验收 Two Pass 能力位") };
  }
  if (!loaded && (def.roles.length || def.defaultLora)) {
    return { id: def.id, disabled: true, reason: t("模型列表扫描中…") };
  }
  // 结构声明齐备；角色 / 出厂 LoRA 权重没落盘只标 pendingWeight（不禁用）——缺口流取来后再钉。
  return {
    id: def.id, disabled: false, reason: "",
    pendingWeight: def.roles.some((role) => !resolveRoleModel(role, famId, rows)) || loraPending,
  };
}