/**
 * storyboard.ts — 画布故事板节点的纯逻辑：镜头表解析校验 + 行形状契约。
 *
 * host 侧对家是 core/llm.ts 的 parseStoryboardShots（路由 POST /studio/llm/storyboard 与工具
 * studio_storyboard_shots 吃它）——parity 判据：同一份 fixture 两份解析器出同一 items
 * （web 侧 tests/js/storyboard.test.mjs，host 侧 tests/llm.test.ts）。
 *
 * UI 腿（画布故事板节点按钮）走 /studio/llm/stream 散文档档收帧（applyLlmFrame 累计），
 * 收口把整份文本交这里解析；agent 腿走非流式路由直接吃解析好的 items。
 * 坏形状显式抛 StoryboardError（code 与 host 的 LlmError 同源），不静默回落散文。
 */

/** 镜头表一行（整份进节点 metadata.shots，随画布落盘） */
export interface StoryboardShot {
  /** 画面里发生什么（2-4 句，含镜头怎么走） */
  plot: string;
  /** 景别：特写|近景|中景|全景|远景；认不出落空串（卡面不摆 chip） */
  size: string;
  /** 运镜短语 */
  camera: string;
  /** 时长秒（1-3600，与配方 setSegmentDuration 同边界） */
  duration_sec: number;
  /** 分镜图素材 id（output/…；[图] 行按钮落它） */
  frame?: string;
  /** 成片镜头素材 id（output/…；[片] 行按钮落它） */
  video?: string;
  /** 尾帧链锚点（P3）：本行出片成功时抽的尾帧（gallery/.tailframes/…）。
   *  下一行 cont 行领它当 first_frame —— 续接记录缺失 / 被逐出时的兜底（真链优先）。 */
  tailFrame?: string;
  /** 续接标记：接上一行（出片时带上一行的续接记录） */
  cont?: boolean;
  /** 上一行的续接记录 id（上一行出片成功时写；内部账不上屏） */
  contRecord?: string;
  /** 钉住的模式（t2v/i2v/fl2v/r2v；空 = 由素材派生） */
  mode?: string;
  /** 行参考（caps 图 9 / 影 3 / 音 3） */
  refs?: { images?: string[]; videos?: string[]; audios?: string[] };
}

/** 景别词表（分镜单元格口径） */
export const SHOT_SIZES = ["特写", "近景", "中景", "全景", "远景"] as const;

/** 行数上限（分镜组 ≤25，这边给宽一点） */
export const SHOTS_MAX = 32;

export const SHOT_SEC_MIN = 1;
export const SHOT_SEC_MAX = 3600;

/** 解析失败：code 与 host 的 LlmError 同源（llm_storyboard_invalid） */
export class StoryboardError extends Error {
  readonly code: string;

  constructor(code: string, message: string) {
    super(message);
    this.code = code;
    this.name = "StoryboardError";
  }
}

/** 剥模型常包的围栏：```json … ``` 或裸 ``` … ```（与 host 同一条）。 */
function stripCodeFences(text: string): string {
  const fenced = /^```[a-zA-Z]*\s*\n?([\s\S]*?)\n?\s*```$/.exec(text);
  return fenced ? fenced[1].trim() : text;
}

/** 时长归一：null / undefined / 空串 / 非数 → 缺省 5（fsutil.num 同口径），再钳 1-3600 取整。 */
function durationOf(value: unknown): number {
  if (value === null || value === undefined || value === "") return 5;
  const num = Number(value);
  return Math.trunc(Math.min(Math.max(Number.isFinite(num) ? num : 5, SHOT_SEC_MIN), SHOT_SEC_MAX));
}

/**
 * 模型回文 → 镜头行：整份 JSON.parse → 失败取首 '[' 末 ']' 再试一次（容模型前面带一句人话）；
 * 非对象 / 缺 plot 的行跳过；一条不剩显式拒；size 认不出落空串；超 SHOTS_MAX 行截断。
 */
export function parseStoryboardShots(raw: string): StoryboardShot[] {
  const text = stripCodeFences(String(raw ?? "").trim());
  const bad = (): StoryboardError => new StoryboardError(
    "llm_storyboard_invalid",
    `镜头表不是合法 JSON：${text.slice(0, 120) || "(空)"}`,
  );
  let data: unknown;
  try {
    data = JSON.parse(text);
  } catch {
    const start = text.indexOf("[");
    const end = text.lastIndexOf("]");
    if (start < 0 || end <= start) throw bad();
    try {
      data = JSON.parse(text.slice(start, end + 1));
    } catch {
      throw bad();
    }
  }
  if (!Array.isArray(data)) {
    throw new StoryboardError(
      "llm_storyboard_invalid",
      `镜头表不是数组：${text.slice(0, 120) || "(空)"}`,
    );
  }
  const shots: StoryboardShot[] = [];
  for (const item of data.slice(0, SHOTS_MAX)) {
    if (item === null || typeof item !== "object" || Array.isArray(item)) continue;
    const row = item as Record<string, unknown>;
    const plot = String(row.plot ?? "").trim();
    if (!plot) continue;
    const size = String(row.size ?? "").trim();
    shots.push({
      plot,
      size: (SHOT_SIZES as readonly string[]).includes(size) ? size : "",
      camera: String(row.camera ?? "").trim(),
      duration_sec: durationOf(row.duration_sec),
    });
  }
  if (!shots.length) {
    throw new StoryboardError(
      "llm_storyboard_invalid",
      "镜头表里没有一条能用的镜头（数组为空或逐行都缺 plot）",
    );
  }
  return shots;
}

/** 行提示词：景别 / 运镜拼在 plot 前面（引擎提示词是自由文本，chip 摆着看、菜单里改）。
 *  host 侧 from-storyboard 落配方段同一口径。 */
export function shotPrompt(shot: StoryboardShot): string {
  const head = [shot.size, shot.camera].filter(Boolean).join(" · ");
  return head ? `${head}。${shot.plot}` : shot.plot;
}

/** 时长秒 → 帧网格 17n+5：n = ceil((sec·fps − 5)/17)，至少一段。
 *  与引擎帧网格同口径；越窗由引擎显式拒（frames_invalid），这里只算要发的值。 */
export function shotFrames(durationSec: number, fps = 24): number {
  const n = Math.max(1, Math.ceil((durationSec * fps - 5) / 17));
  return 17 * n + 5;
}