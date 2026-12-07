/** 反推两条页的判据（M15）：语言档、技能档、帧数档、时间窗、帧时间标签、结果文案 —— 全是纯函数。
 *
 *  页只管把 DOM 摆上，「这一发能不能跑、抽哪几个时刻、结果写进了哪个文件」全在这里判。
 *  口径与后端逐条对齐（app/neostudio/llm.py）：语言档认 normalize_reverse_lang、
 *  帧数上限认 REVERSE_MAX_FRAMES、「全片」认 video_frame_bytes 的每 6 秒一帧。
 *  时间标签是视频反推的命门 —— 没有时间标签的多张图在模型眼里互不相关，
 *  写不出运镜与先后，所以抽出来的每个时刻都要跟着帧一起上送。
 */
import { t, tf } from "./i18n";
import { skillOptions } from "./llm-view";
import type { SkillRow } from "../engine";

/** 反推产出语言档：与后端 normalize_reverse_lang 同一口径（认不出来的落中文）。 */
export const REVERSE_LANGS = ["zh", "en"] as const;
export type ReverseLang = (typeof REVERSE_LANGS)[number];

/** 一次最多送几帧：与后端 REVERSE_MAX_FRAMES 同一口径。 */
export const REVERSE_MAX_FRAMES = 12;
/** 「全片」那一发的口径：每 6 秒一帧（后端 video_frame_bytes 同口径），
 *  帧数上限就是后端收下的上限 —— 页上写 48 帧、模型只吃 12 帧是最难查的漂。 */
export const REVERSE_ALL_STEP_SEC = 6;
export const REVERSE_ALL_MAX_FRAMES = REVERSE_MAX_FRAMES;
/** 默认帧数：与后端 VIDEO_FRAMES_DEFAULT 同一口径。 */
export const REVERSE_FRAMES_DEFAULT = 8;
/** 帧数档的取值（参考端 REVERSE_FRAME_COUNTS）：chips 只铺这几档，12 是上限那一档。 */
export const REVERSE_FRAME_COUNTS = [1, 2, 4, 6, 8, 12];
/** 时间窗最短一截：零宽窗抽出来是一串同一时刻的重复帧，白烧一次调用。 */
export const REVERSE_MIN_SPAN_SEC = 0.5;
/** 技能那一档的「不选」：空串就是后端 system_for 的「不选技能」。 */
export const REVERSE_SKILL_ANY = "";

export function normalizeReverseLang(v: unknown): ReverseLang {
  return String(v ?? "").trim().toLowerCase() === "en" ? "en" : "zh";
}

export function reverseLangOptions(): { value: string; label: string }[] {
  return REVERSE_LANGS.map((v) => ({ value: v, label: v === "zh" ? t("中文") : "English" }));
}

/** 技能档：与生成页同一份技能表（llm-view.skillOptions 的分组形），头上多一枚「不选技能」。 */
export function reverseSkillOptions(rows: SkillRow[] = []): { value: string; label: string; disabled?: boolean }[] {
  return [{ value: REVERSE_SKILL_ANY, label: t("不选技能") }, ...skillOptions(rows)];
}

/** 帧数档：夹进 1..上限（后端也夹一次，两边同一口径就不会「页上写 12、送出 8」）。 */
export function clampFrameCount(v: unknown, max = REVERSE_MAX_FRAMES): number {
  const n = Math.round(Number(v));
  if (!Number.isFinite(n)) return REVERSE_FRAMES_DEFAULT;
  return Math.min(Math.max(n, 1), Math.max(1, Math.round(max)));
}

export function frameCountOptions(max = REVERSE_MAX_FRAMES): { value: string; label: string }[] {
  return Array.from({ length: Math.max(1, Math.round(max)) }, (_, i) => String(i + 1))
    .map((v) => ({ value: v, label: v }));
}

/** 把存着的帧数落进 chips 那几档：localStorage 里可能留着旧版下拉的 3 / 5 / 9，
 *  chips 只铺 1/2/4/6/8/12 —— 没有对应 chip 时取最近的一档，别让页上出现「没有一颗亮着」。 */
export function nearestFrameCount(v: unknown, steps: number[] = REVERSE_FRAME_COUNTS): number {
  const n = clampFrameCount(v);
  return steps.reduce((best, s) => (Math.abs(s - n) < Math.abs(best - n) ? s : best), steps[0]);
}

/** 帧时间标签：`00:07.350` —— 与后端 reverse_frame_stamp 同一口径（分两位、毫秒三位）。
 *  模型看到的时刻与用户在页面上看到的必须是同一个标签。 */
export function formatFrameTime(sec: number): string {
  const ms = Math.max(0, Math.round((Number(sec) || 0) * 1000));
  const s = Math.floor(ms / 1000);
  return `${String(Math.floor(s / 60)).padStart(2, "0")}:${String(s % 60).padStart(2, "0")}.${String(ms % 1000).padStart(3, "0")}`;
}

/** 时间窗上的均匀落点：首尾都取到（含尾端）。单帧取窗心，不给一扇窗抽同一时刻。 */
export function frameTimesForWindow(start: number, end: number, count: number): number[] {
  const n = clampFrameCount(count);
  const lo = Math.max(0, Number(start) || 0);
  const hi = Math.max(lo + REVERSE_MIN_SPAN_SEC, Number(end) || 0);
  if (n === 1) return [Number(((lo + hi) / 2).toFixed(3))];
  const step = (hi - lo) / (n - 1);
  return Array.from({ length: n }, (_, i) => Number((lo + step * i).toFixed(3)));
}

/** 「全片」那一发：每 6 秒一帧、上限就是后端收下的那一档；短片就少取几帧（后端也不探时长，同一口径）。 */
export function frameTimesAll(
  duration: number,
  step = REVERSE_ALL_STEP_SEC,
  max = REVERSE_ALL_MAX_FRAMES,
): number[] {
  const dur = Number(duration) || 0;
  if (dur <= 0) return [];
  const n = Math.max(1, Math.min(Math.floor(dur / step) + 1, Math.max(1, Math.round(max))));
  return frameTimesForWindow(0, dur, n);
}

/** 时间窗夹进片长里：窗宽不塌成零、右缘不越片尾；贴边时往内挪。 */
export function clampWindow(
  start: number,
  end: number,
  duration: number,
  minSpan = REVERSE_MIN_SPAN_SEC,
): { start: number; end: number } {
  const dur = Math.max(0, Number(duration) || 0);
  const floor = Math.max(minSpan, Math.min(minSpan, dur));
  const span = Math.min(Math.max(Number(end) - Number(start), floor), Math.max(floor, dur));
  const lo = Math.min(Math.max(Number(start) || 0, 0), Math.max(0, dur - span));
  return { start: Number(lo.toFixed(3)), end: Number((lo + span).toFixed(3)) };
}

/** 在轨道上点一处：以那一点为中心开一扇当前宽度的窗（参考端「点轨道挪窗」的口径）。 */
export function windowFromClick(ratio: number, duration: number, span: number): { start: number; end: number } {
  const dur = Math.max(0, Number(duration) || 0);
  const w = Math.min(Math.max(Number(span) || 0, REVERSE_MIN_SPAN_SEC), Math.max(REVERSE_MIN_SPAN_SEC, dur));
  const center = Math.min(Math.max(Number(ratio) || 0, 0), 1) * dur;
  return clampWindow(center - w / 2, center + w / 2, dur, w);
}

/** 窗宽（秒）：拖完手柄报「这一窗几秒」用。 */
export function windowSpan(start: number, end: number): number {
  return Number(Math.max(0, (Number(end) || 0) - (Number(start) || 0)).toFixed(3));
}

/** 拖轨落点 → 新窗口（参考端 grabOnTrack）：拖「离手最近」的那个柄，两柄不许交叉、
 *  最少留最短一截，端点钳进片长。终点等于片长就是「到片尾」（frameTimesForWindow 认这个约定）。 */
export function grabOnTrack(o: { pos: number; start: number; end: number; duration: number }): { start: number; end: number } {
  const dur = Math.max(0, Number(o.duration) || 0);
  const at = Math.max(0, Math.min(dur, Number(o.pos) || 0));
  const s = Math.max(0, Math.min(Number(o.start) || 0, dur));
  const e = Math.max(0, Math.min(Number(o.end) || 0, dur));
  let lo = s;
  let hi = e;
  if (at - s <= e - at) lo = Math.min(at, Math.max(0, e - REVERSE_MIN_SPAN_SEC));
  else hi = Math.max(at, Math.min(dur, s + REVERSE_MIN_SPAN_SEC));
  return { start: Number(lo.toFixed(3)), end: Number(hi.toFixed(3)) };
}

/** 窗宽文案：整秒不带小数（0:12 比 0:12.000 好读）。 */
export function spanLabel(span: number): string {
  const n = Number(span) || 0;
  return Number.isInteger(n) ? formatFrameTime(n).replace(/\.000$/, "") : formatFrameTime(n);
}

/** 时间窗文案：整片就说整片。 */
export function windowLabel(start: number, end: number, duration: number): string {
  const dur = Number(duration) || 0;
  if (dur <= 0) return t("未取到片长");
  if (start <= 0.001 && end >= dur - 0.001) return tf("全片 {0}", formatFrameTime(dur));
  return tf("{0} – {1}", formatFrameTime(start), formatFrameTime(end));
}

/** 已抽帧的文案：帧数 + 首尾时刻（「抽帧」那颗钮旁边那一行）。 */
export function framesLabel(times: number[]): string {
  if (!times.length) return t("未抽帧");
  return tf("{0} 帧 · {1} – {2}", times.length, formatFrameTime(times[0]), formatFrameTime(times[times.length - 1]));
}

/** 结果文案：把「哪一发模型写的、写进了哪个文件」说清楚 —— 用户要知道这段字在磁盘上叫什么。 */
export function reverseResultLabel(o: {
  cached?: boolean;
  txt_file?: string;
  model?: string;
  frames?: number;
}): string {
  const file = o.txt_file ? tf("已写进 {0}", o.txt_file) : t("未写入旁车");
  if (o.cached) return tf("已缓存 · {0}", file);
  const who = o.model ? tf("已用 {0}", o.model) : t("已完成");
  return o.frames ? tf("{0} · {1} 帧 · {2}", who, o.frames, file) : `${who} · ${file}`;
}

/** 抽帧失败的分档文案：没装 ffmpeg 与解不动是两件事，混着说会让人去找错地方。 */
export function frameExtractErrorLabel(o: { ffmpegMissing?: boolean; count?: number }): string {
  if (o.ffmpegMissing) return t("本机没有 ffmpeg：装一个才能抽帧（生视频页的预览也是它出的）");
  return tf("{0} 个时刻都解不出画面（片长太短、编码不支持，或视频还在解码）", o.count ?? 0);
}

export type VideoReverseHandoff = { text: string; name: string; at: number };

const HANDOFF_KEY = "neo.video-reverse-handoff";
/** 交接的有效期：与提示词库同一口径（两分钟，过期就当没这回事）。 */
export const HANDOFF_TTL_MS = 120000;

/** 「填到生视频页」：反推出来的正文交给生视频页的提示词框（与提示词库同一套交接位）。 */
export function setVideoReverseHandoff(text: string, name = ""): boolean {
  const body = String(text ?? "").trim();
  if (!body) return false;
  const item: VideoReverseHandoff = { text: body, name: String(name ?? ""), at: Date.now() };
  try {
    localStorage.setItem(HANDOFF_KEY, JSON.stringify(item));
  } catch {
    return false;
  }
  return true;
}

/** 取走交接（一次性）：过期或空正文给 null。 */
export function takeVideoReverseHandoff(now = Date.now()): { text: string; name: string } | null {
  let raw: string | null = null;
  try {
    raw = localStorage.getItem(HANDOFF_KEY);
  } catch {
    return null;
  }
  if (!raw) return null;
  try {
    localStorage.removeItem(HANDOFF_KEY);
    const item = JSON.parse(raw) as VideoReverseHandoff;
    if (!item || typeof item.text !== "string" || !item.text.trim()) return null;
    if (now - Number(item.at || 0) > HANDOFF_TTL_MS) return null;
    return { text: item.text.trim(), name: String(item.name ?? "") };
  } catch {
    return null;
  }
}

/** 取消判定：AbortController 抛的是 DOMException，与「这一发真的失败了」要分开说。 */
export function isAbortError(exc: unknown): boolean {
  return exc instanceof DOMException && exc.name === "AbortError";
}

