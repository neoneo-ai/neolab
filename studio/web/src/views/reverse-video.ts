/** 视频反推页（M15）：形态照参考端 `reverse-video/reverse-video.js` —— 一条视频、一扇时间窗、一批帧 → 一段提示词。
 *
 *  舞台里那一列就是参考端那副：播放器 → 时间窗滑轨（刻度 = 这一批帧会落在哪几秒）→ 帧数 chips +
 *  全片 + 抽帧 → 帧预览条；结果框「出正文才现身」，语言 chips 长在结果标题行里，状态句在框外
 *  （反推中 / 失败这一句得在结果框收着的时候也看得见）。类名沿用参考端 `.ns-revvid-*` 不改名。
 *  骨架仍吃生成页那一副（genPage）：技能档、补充要求、取消钮与逐 token 上屏的流都在它上面。
 *
 *  抽帧在浏览器里做（canvas 取帧），每个时刻跟着帧一起上送 —— 没有时间标签的多张图在模型眼里
 *  互不相关，写不出运镜与先后。没抽帧时把帧数交给后端，由本机 ffmpeg 均分取帧：参考端把「反推」
 *  禁成必须先抽帧，这一端后端有兜底，页上就不挡（只把 title 说清楚）。
 *  逐 token 上屏走 `/studio/llm/stream`（`task: "reverse_video"`），正文收完由后端写进视频同名的
 *  `.rp.txt`（同名 `.txt` 是「视频再来一发」读进去的生效参数旁车，反推结果落进去等于覆盖用户填好的参数）。
 */
import { EngineError, studio, uploadReference, type LlmFrame } from "../engine";
import { chipSelect, errText, genPage, mediaSlot, onPageLeave, type SlotItem } from "../composer";
import { clear, el, toast } from "../ui";
import { icon, setIconLabel } from "../lib/icons";
import { t, tf } from "../lib/i18n";
import { llmEnabled } from "../lib/llm-view";
import {
  frameExtractErrorLabel, frameTimesForWindow, formatFrameTime, framesLabel, grabOnTrack, isAbortError,
  nearestFrameCount, normalizeReverseLang, REVERSE_FRAME_COUNTS, REVERSE_MAX_FRAMES, reverseLangOptions,
  reverseResultLabel, reverseSkillOptions, setVideoReverseHandoff,
} from "../lib/reverse-view";

const LS_LANG = "neo.reverse-video.lang";
const LS_SKILL = "neo.reverse-video.skill";
const LS_FRAMES = "neo.reverse-video.frames";
/** 送进模型的帧长边：与后端 video_frame_bytes 的 VIDEO_FRAME_EDGE 同一口径。 */
const FRAME_EDGE = 512;
/** 一次 seek 的耐心：4 秒还没落点就当这一帧解不动（与后端「解不动跳过」同一口径）。 */
const SEEK_TIMEOUT_MS = 4000;
/** 拖轨与键盘的最短一截窗：与 reverse-view 的 REVERSE_MIN_SPAN_SEC 同一口径（零宽窗是一串重复帧）。 */
const MIN_WINDOW = 0.5;

function codeOf(exc: unknown): string {
  return exc instanceof EngineError ? exc.code : "unknown";
}

/** 把播放器停在某一秒并等到画面真的换了：抽帧要的是那一秒的画面，不是请求。 */
function seekTo(v: HTMLVideoElement, sec: number): Promise<void> {
  return new Promise((resolve) => {
    let done = false;
    const finish = (): void => {
      if (done) return;
      done = true;
      v.removeEventListener("seeked", onSeeked);
      window.clearTimeout(timer);
      resolve();
    };
    const onSeeked = (): void => finish();
    const timer = window.setTimeout(finish, SEEK_TIMEOUT_MS);
    v.addEventListener("seeked", onSeeked);
    try {
      v.currentTime = Math.max(0, Math.min(sec, v.duration || sec));
    } catch {
      finish();
    }
  });
}

export async function renderReverseVideo(host: HTMLElement): Promise<void> {
  clear(host);
  host.classList.add("ns-gen-page", "ns-revvid");
  const page = genPage({
    title: t("视频反推"),
    sub: t("在时间轴上开一扇窗，抽几帧，把这段视频写成一段能用的提示词"),
    placeholder: t("补充要求（可留空）：想重点看运镜、节奏，还是画面质感"),
    runLabel: t("反推"),
  });
  host.appendChild(page.root);
  // 起手卡由本页的 .ns-revvid-empty 顶替（参考端就是这一张卡），选上视频那一刻收掉
  const hero = page.root.querySelector(".ns-gen-hero");

  /* ---- 顶栏那一行的角色（参考端 .ns-revvid-bar）：视频名胶囊 + 换视频；「反推」在输入卡的跑钮上 ---- */
  const slot = mediaSlot({
    label: t("视频"),
    accept: "video/*",
    kind: "video",
    library: true,
    onPick: async (file) => {
      const saved = await uploadReference(file);
      return { path: saved.path, name: saved.name, kind: "video", url: URL.createObjectURL(file) };
    },
  });
  const sourcePill = el("span", { class: "ns-revvid-source ns-revvid-dim", text: t("没有视频") });
  const pickBtn = el("button", {
    class: "ns-revvid-btn", attrs: { type: "button", hidden: "true" }, text: t("换视频"),
  }) as HTMLButtonElement;
  page.deck.append(slot.el, sourcePill, pickBtn);

  const skill = chipSelect({
    label: t("技能"),
    options: reverseSkillOptions([]),
    value: localStorage.getItem(LS_SKILL) ?? "",
    title: t("把技能正文并进系统提示（写细口径、风格倾向）"),
    onChange: (v) => localStorage.setItem(LS_SKILL, v),
  });
  page.chips.append(skill.el);
  void studio.skillsList().then((res) => {
    const keep = skill.select.value;
    skill.select.replaceChildren(...reverseSkillOptions(res.skills)
      .map((o) => el("option", {
        text: o.label,
        attrs: { value: o.value, ...(o.disabled ? { disabled: "true" } : {}) },
      })));
    skill.select.value = keep;
  }).catch(() => { /* 技能读不到就只留「不选技能」 */ });

  void studio.caps().then((caps) => {
    if (llmEnabled(caps)) return;
    page.run.disabled = true;
    page.showErr("llm_key_missing", t("没有 LLM 密钥：设置 → 模型（LLM）填好密钥与模型名再来反推"));
  }).catch(() => { /* 闸门读不到就放开，后端同一处挡着 */ });

  /* ---- 工作台（参考端 .ns-revvid-main → .ns-revvid-video-box）：播放器 → 滑轨 → 帧数与动作 → 帧条 ---- */
  const player = el("video", {
    class: "ns-revvid-video",
    attrs: { controls: "true", preload: "metadata", playsinline: "true" },
  }) as HTMLVideoElement;
  player.muted = true;
  const trackWin = el("div", { class: "ns-revvid-window" });
  const handleStart = el("div", { class: "ns-revvid-handle", attrs: { "aria-hidden": "true" } });
  const handleEnd = el("div", { class: "ns-revvid-handle", attrs: { "aria-hidden": "true" } });
  const ticks = el("div", { class: "ns-revvid-ticks" });
  const track = el("div", {
    class: "ns-revvid-track",
    attrs: {
      tabindex: "0",
      "aria-label": t("时间窗滑轨"),
      title: t("按住轨道拖：拖离手最近的那根柄，区间跟着手走、播放器跳到那一帧；聚焦后 ←→ 微调近侧手柄，Shift 加档，Home 铺满全片"),
    },
  }, [trackWin, handleStart, handleEnd, ticks]);
  const rangeText = el("div", { class: "ns-revvid-range" });
  const counts = el("div", { class: "ns-revvid-counts" });
  const countChips = REVERSE_FRAME_COUNTS.map((n) => {
    const chip = el("button", {
      class: "ns-revvid-chip ns-revvid-count", attrs: { type: "button" }, text: tf("{0} 帧", n),
    }) as HTMLButtonElement;
    chip.addEventListener("click", () => {
      frameCount = n;
      localStorage.setItem(LS_FRAMES, String(n));
      paintCounts();
      paintTicks();
    });
    counts.appendChild(chip);
    return chip;
  });
  const fullBtn = el("button", { class: "ns-revvid-btn", attrs: { type: "button" }, text: t("全片") }) as HTMLButtonElement;
  const sampleBtn = el("button", { class: "ns-revvid-btn", attrs: { type: "button" }, text: t("抽帧") }) as HTMLButtonElement;
  const timeline = el("div", { class: "ns-revvid-timeline" }, [track, rangeText]);
  const controlRow = el("div", { class: "ns-revvid-range ns-revvid-controls" }, [counts, fullBtn, sampleBtn]);
  const frameStrip = el("div", { class: "ns-revvid-frames", attrs: { hidden: "true" } });
  const videoBox = el("div", { class: "ns-revvid-video-box" }, [player, timeline, controlRow, frameStrip]);
  const main = el("div", { class: "ns-revvid-main", attrs: { hidden: "true" } }, [videoBox]);

  let source = "";          // 当前那条视频的文件名：胶囊上屏 + 结果文案认它
  let start = 0;
  let end = 0;
  let duration = 0;
  let hasRange = false;     // 片长没落地之前没有窗：拖轨与抽帧都认这一条
  let frameCount = nearestFrameCount(localStorage.getItem(LS_FRAMES));
  let frames: { t: number; data: string }[] = [];
  let runSeq = 0;           // 在途那一发的编号：换视频、重抽帧、再点反推都要作废上一发

  const pctOf = (sec: number): string =>
    `${duration > 0 ? Math.max(0, Math.min(1, sec / duration)) * 100 : 0}%`;

  const paintCounts = (): void => {
    for (const [i, chip] of countChips.entries()) {
      const on = REVERSE_FRAME_COUNTS[i] === frameCount;
      chip.classList.toggle("is-on", on);
      chip.setAttribute("aria-pressed", on ? "true" : "false");
    }
  };

  /** 刻度只反映「这一批会抽在哪几秒」：帧数一换、窗一拖、画面一 seek 都要重画 */
  const paintTicks = (): void => {
    ticks.replaceChildren();
    if (!hasRange || !duration || frameCount <= 1) return;
    for (const ts of frameTimesForWindow(start, end, frameCount)) {
      const tick = el("div", { class: "ns-revvid-tick" });
      tick.style.left = pctOf(ts);
      ticks.appendChild(tick);
    }
  };

  const paintRange = (): void => {
    const dur = duration;
    rangeText.textContent = !hasRange || !dur
      ? "—"
      : tf("起点 {0} · 终点 {1} · 窗口 {2}s",
        formatFrameTime(start),
        end >= dur - 0.01 ? t("片尾") : formatFrameTime(end),
        Math.round((end - start) * 100) / 100);
    handleStart.style.left = hasRange ? pctOf(start) : "0%";
    handleEnd.style.left = hasRange ? pctOf(end) : "0%";
    trackWin.style.left = hasRange ? pctOf(start) : "0%";
    trackWin.style.width = hasRange ? pctOf(Math.max(0, end - start)) : "0%";
    paintTicks();
  };

  const paintFrames = (): void => {
    frameStrip.replaceChildren(...frames.map((f) => el("figure", { class: "ns-revvid-frame" }, [
      el("img", { attrs: { src: `data:image/jpeg;base64,${f.data}`, alt: "", loading: "lazy" } }),
      el("figcaption", { text: formatFrameTime(f.t) }),
    ])));
    frameStrip.hidden = !frames.length;
  };

  /** 控件的可用态永远跟着「选没选视频、抽没抽帧」走：用户不需要猜哪一颗钮现在能点 */
  const paintChrome = (): void => {
    const hasVideo = !!source;
    main.hidden = !hasVideo;
    empty.hidden = hasVideo;
    pickBtn.hidden = !hasVideo;
    if (hasVideo) hero?.classList.add("ns-gen-hero-off");
    sourcePill.textContent = hasVideo ? source : t("没有视频");
    sourcePill.title = hasVideo ? source : "";
    page.run.title = frames.length
      ? t("已抽帧，点一下把这一批写进 .rp.txt")
      : t("没抽帧：把帧数交给后端 ffmpeg 均分取帧");
  };

  /* ---- 结果框（参考端 .ns-revvid-out-box）：出正文才现身；语言 chips 长在标题行里，状态句在框外 ---- */
  const langRow = el("div", { class: "ns-revvid-langs" });
  const langChips = reverseLangOptions().map((opt) => {
    const chip = el("button", {
      class: "ns-revvid-chip", attrs: { type: "button" }, text: opt.label,
    }) as HTMLButtonElement;
    chip.addEventListener("click", () => {
      localStorage.setItem(LS_LANG, opt.value);
      paintLangs();
    });
    langRow.appendChild(chip);
    return chip;
  });
  const paintLangs = (): void => {
    for (const [i, chip] of langChips.entries()) {
      const on = reverseLangOptions()[i].value === normalizeReverseLang(localStorage.getItem(LS_LANG));
      chip.classList.toggle("is-on", on);
      chip.setAttribute("aria-pressed", on ? "true" : "false");
    }
  };
  const copyBtn = el("button", {
    class: "ns-revvid-btn ns-revvid-icon",
    attrs: { type: "button", title: t("复制提示词"), "aria-label": t("复制提示词") },
  }, [icon("copy", 15)]) as HTMLButtonElement;
  const toVideoBtn = el("button", {
    class: "ns-revvid-btn", attrs: { type: "button" }, text: t("填到生视频页"),
  }) as HTMLButtonElement;
  const outHead = el("div", { class: "ns-revvid-out-head" }, [
    el("b", { text: t("反推出的提示词") }),
    langRow,
    copyBtn,
    toVideoBtn,
  ]);
  const think = el("pre", { class: "ns-rev-think-text" }) as HTMLPreElement;
  const thinkBox = el("details", { class: "ns-rev-think", attrs: { hidden: "true" } }, [
    el("summary", { text: t("思考过程") }),
    think,
  ]);
  const outText = el("pre", { class: "ns-revvid-out" }) as HTMLPreElement;
  const outBox = el("div", { class: "ns-revvid-out-box", attrs: { hidden: "true" } }, [
    outHead, thinkBox, outText,
  ]);
  // 状态句在结果框外面：结果框出结果之前是收着的，反推中 / 失败的这一句得看得见
  const status = el("div", { class: "ns-revvid-status ns-revvid-dim" });
  const empty = el("div", { class: "ns-revvid-empty" }, [
    el("div", { class: "ns-revvid-empty-icon", text: "🎬", attrs: { "aria-hidden": "true" } }),
    el("p", { text: t("挑一条视频，在时间窗上拖出要看的段落，抽一批帧，一次请求把这段画面写成提示词，结果写进视频同名的 .rp.txt") }),
    el("button", { class: "ns-revvid-btn", attrs: { type: "button" }, text: t("从素材库选视频") }),
  ]);
  const emptyBtn = empty.querySelector(".ns-revvid-btn") as HTMLButtonElement | null;
  // 舞台里的顺序就是参考端那一列：工作台 → 结果框 → 状态句 → 起手卡片
  page.stage.append(main, outBox, status, empty);

  /* ---- 换视频：方块里那颗「＋」与起手卡片那颗钮走同一条取料口 ---- */
  const pick = (): void => { slot.pick(); };
  pickBtn.addEventListener("click", pick);
  emptyBtn?.addEventListener("click", pick);

  /* ---- 时间窗：拖的是离手最近的那根柄，拖到哪儿播放器跳到那一帧预览（grabOnTrack 钳位） ---- */
  const atTrack = (ev: PointerEvent): number | null => {
    const box = track.getBoundingClientRect();
    if (!box.width || !duration) return null;
    return Math.max(0, Math.min(1, (ev.clientX - box.left) / box.width)) * duration;
  };
  const dragId = (ev: PointerEvent): number => (ev.pointerId === undefined ? 1 : ev.pointerId);
  let dragging = 0;
  let grabKey: "start" | "end" = "start";
  const scrub = (ev: PointerEvent): void => {
    const at = atTrack(ev);
    if (at === null || !hasRange) return;
    const next = grabOnTrack({ pos: at, start, end, duration });
    start = next.start;
    end = next.end;
    paintRange();
    player.currentTime = grabKey === "start" ? next.start : Math.min(next.end, Math.max(0, duration - 0.05));
  };
  track.addEventListener("pointerdown", (ev) => {
    const pe = ev as PointerEvent;
    const at = atTrack(pe);
    if (at === null || !hasRange) return;
    grabKey = at - start <= end - at ? "start" : "end";
    dragging = dragId(pe);
    track.classList.add("dragging");
    track.setPointerCapture?.(pe.pointerId);
    scrub(pe);
  });
  track.addEventListener("pointermove", (ev) => {
    const pe = ev as PointerEvent;
    if (dragging === dragId(pe)) scrub(pe);
  });
  const dropTrack = (ev: Event): void => {
    const pe = ev as PointerEvent;
    if (dragging !== dragId(pe)) return;
    dragging = 0;
    track.releasePointerCapture?.(pe.pointerId);
    track.classList.remove("dragging");
  };
  track.addEventListener("pointerup", dropTrack);
  track.addEventListener("pointercancel", dropTrack);

  // 拖轨的键盘替代：聚焦滑轨后 ←→ 动离窗口中心近的那侧柄（平手动终点侧），Shift 五倍档，Home 铺满全片。
  // 不走 grabOnTrack —— 那套按「落点离哪端近」选柄，正对窗口中心时按键会拖到对面那端，方向反着走。
  track.addEventListener("keydown", (ev) => {
    const ke = ev as KeyboardEvent;
    if (!hasRange || !duration) return;
    if (ke.key === "Home") {
      ke.preventDefault();
      start = 0;
      end = duration;
      paintRange();
      return;
    }
    if (ke.key !== "ArrowLeft" && ke.key !== "ArrowRight") return;
    ke.preventDefault();
    const step = (ke.key === "ArrowLeft" ? -1 : 1) * (ke.shiftKey ? 5 : MIN_WINDOW);
    const center = (start + end) / 2;
    grabKey = center - start < end - center ? "start" : "end";
    const roundms = (x: number): number => Math.round(x * 1000) / 1000;
    if (grabKey === "start") {
      start = roundms(Math.max(0, Math.min(start + step, end - MIN_WINDOW)));
    } else {
      end = roundms(Math.min(duration, Math.max(end + step, start + MIN_WINDOW)));
    }
    paintRange();
    player.currentTime = grabKey === "start" ? start : Math.min(end, Math.max(0, duration - 0.05));
  });

  fullBtn.addEventListener("click", () => {
    if (!duration) return;
    start = 0;
    end = duration;
    paintRange();
  });

  /* ---- 抽帧在浏览器里做：区间均分 N 帧、缩到 FRAME_EDGE 边长，一次请求吃整批 ---- */
  async function extract(times: number[]): Promise<void> {
    if (!source) { toast(t("先挑一段视频")); return; }
    if (!duration || !Number.isFinite(duration)) { toast(t("还没取到片长：等视频元数据到位再抽帧")); return; }
    const canvas = document.createElement("canvas");
    const ctx = canvas.getContext("2d");
    if (!ctx) { toast(t("浏览器画不出帧（canvas 不可用）")); return; }
    sampleBtn.disabled = true;
    page.beginRun(t("抽帧中…"));
    const out: { t: number; data: string }[] = [];
    for (const sec of times) {
      await seekTo(player, sec);
      const w = player.videoWidth;
      const h = player.videoHeight;
      if (!w || !h) continue;
      const scale = Math.min(1, FRAME_EDGE / Math.max(w, h));
      canvas.width = Math.max(1, Math.round(w * scale));
      canvas.height = Math.max(1, Math.round(h * scale));
      ctx.drawImage(player, 0, 0, canvas.width, canvas.height);
      const url = canvas.toDataURL("image/jpeg", 0.85);
      const comma = url.indexOf(",");
      if (comma > 0) out.push({ t: sec, data: url.slice(comma + 1) });
      if (out.length >= REVERSE_MAX_FRAMES) break;
    }
    page.endRun();
    sampleBtn.disabled = false;
    if (!out.length) {
      const why = frameExtractErrorLabel({ count: times.length });
      status.textContent = why;
      toast(why);
      return;
    }
    frames = out;
    paintFrames();
    paintChrome();
    status.textContent = framesLabel(out.map((f) => f.t));
    toast(tf("抽了 {0} 帧，点反推就吃这一批", frames.length));
  }

  sampleBtn.addEventListener("click", () => {
    void extract(frameTimesForWindow(start, end, frameCount));
  });

  /* ---- 换视频：素材方块没有对外回调，看 DOM 变化同步播放器与片长（上一条的结果随片一起收走） ---- */
  let loadedUrl = "";
  function syncSlot(): void {
    const item: SlotItem | undefined = slot.items[0];
    const src = item?.url ?? "";
    if (src === loadedUrl) return;
    loadedUrl = src;
    frames = [];
    paintFrames();
    outText.textContent = "";
    think.textContent = "";
    thinkBox.hidden = true;
    outBox.hidden = true;
    status.textContent = "";
    runSeq++;   // 上一发在途的流到此为止：它的字不该落进这一条视频的结果框
    source = item?.name ?? "";
    duration = 0;
    start = 0;
    end = 0;
    hasRange = false;
    player.src = src;
    paintRange();
    paintChrome();
  }
  new MutationObserver(() => syncSlot()).observe(slot.el, { childList: true, subtree: true });

  // 片长一落地就把窗口铺满全片：不拖直接「抽帧」吃的就是整片均分（与旧「0 到片尾」同义）
  player.addEventListener("loadedmetadata", () => {
    duration = Number.isFinite(player.duration) ? player.duration : 0;
    start = 0;
    end = duration;
    hasRange = duration > 0;
    paintRange();
  });
  player.addEventListener("seeked", () => paintTicks());

  let ctrl: AbortController | null = null;

  /** 正文流回来时把舞台滚到结果框底沿：跟的是正文，框内的文字不许自己滚 */
  const followStream = (): void => { outBox.scrollIntoView({ behavior: "smooth", block: "end" }); };

  async function run(): Promise<void> {
    const item: SlotItem | undefined = slot.items[0];
    const id = item?.id ?? "";
    if (!id) {
      toast(t("反推要一段有坐标的视频：从素材库挑一段，本机文件会先收进素材库"));
      return;
    }
    const seq = ++runSeq;
    source = item.name;
    outText.textContent = "";
    think.textContent = "";
    thinkBox.hidden = true;
    outBox.hidden = true;     // 正文回来的一刻才现身：空结果框不占地方
    status.textContent = t("反推中…");
    page.beginRun("");
    ctrl = new AbortController();
    const payload: Record<string, unknown> = {
      task: "reverse_video",
      id,
      language: normalizeReverseLang(localStorage.getItem(LS_LANG)),
      skill: skill.select.value,
      prompt: page.prompt.value.trim(),
    };
    // 抽过帧就按抽好的时刻问模型（时间戳跟着帧一起上送）；没抽帧把帧数交给后端 ffmpeg 均分取帧
    if (frames.length) {
      payload.frames = frames;
      payload.range = { start, end, duration };
    } else {
      payload.frames = frameCount;
    }
    let model = "";
    let txtFile = "";
    const onFrame = (frame: LlmFrame): void => {
      if (frame.meta) {
        if (frame.meta.model) model = String(frame.meta.model);
        if (frame.meta.txt_file) txtFile = String(frame.meta.txt_file);
        return;
      }
      const text = frame.text ?? "";
      if (!text) return;
      if (frame.kind === "thinking") {
        thinkBox.hidden = false;
        think.textContent += text;
        return;
      }
      outText.textContent += text;
      if (outBox.hidden) {
        outBox.hidden = false;
        hero?.classList.add("ns-gen-hero-off");
      }
      followStream();
    };
    try {
      await studio.llmStream(payload, onFrame, ctrl.signal);
      if (seq !== runSeq) return;
      const label = reverseResultLabel({ model, txt_file: txtFile, frames: frames.length || undefined });
      status.textContent = outText.textContent.trim() ? label : t("(空提示词)");
      page.setStatus(label);
    } catch (exc) {
      if (seq !== runSeq) return;
      if (isAbortError(exc)) {
        status.textContent = t("已取消");
        page.setStatus(t("已取消"));
      } else {
        page.showErr(codeOf(exc), errText(exc));
        status.textContent = errText(exc);
      }
    } finally {
      if (seq === runSeq) {
        page.endRun();
        ctrl = null;
        paintChrome();
      }
    }
  }

  copyBtn.addEventListener("click", () => {
    const text = outText.textContent.trim();
    if (!text) { toast(t("还没有可复制的提示词")); return; }
    void navigator.clipboard.writeText(text).then(
      () => {
        setIconLabel(copyBtn, "check", t("已复制"), 15);
        window.setTimeout(() => setIconLabel(copyBtn, "copy", t("复制提示词"), 15), 1500);
      },
      () => toast(t("复制失败，选中结果框自己复制")),
    );
  });
  toVideoBtn.addEventListener("click", () => {
    const text = (outText.textContent ?? "").trim();
    if (!text) { toast(t("还没有正文可填")); return; }
    setVideoReverseHandoff(text, source);
    location.hash = "/video";
  });

  page.run.addEventListener("click", () => void run());
  page.cancel.addEventListener("click", () => { ctrl?.abort(); });
  page.prompt.addEventListener("keydown", (ev) => {
    const ke = ev as KeyboardEvent;
    if (ke.ctrlKey && ke.key === "Enter") void run();
  });
  // 换页离场：收流并作废在途那一发，别让迟到的正文落进下一张页面
  onPageLeave(() => { ctrl?.abort(); runSeq++; });

  paintLangs();
  paintCounts();
  paintRange();
  paintChrome();
}
