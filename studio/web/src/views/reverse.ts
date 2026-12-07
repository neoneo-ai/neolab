/** 图片反推页（M15）：与出图 / 出片同一副骨架（整页舞台 + 钉在页底的输入卡）。
 *
 *  逐 token 上屏走 `/studio/llm/stream`（`task: "reverse"`）：正文收完由后端写进图片同目录的
 *  `.txt` 旁车，收尾那条 meta 报出旁车名 —— 状态行因此写得出「已用 xxx 反推 · 已写进 yyy.txt」。
 *  语言档与技能档在输入卡上；本机选进来的文件先收进素材库（反推认的是后端坐标，不是浏览器里的文件）。
 */
import { EngineError, studio, uploadReference, type LlmFrame } from "../engine";
import { chipSelect, errText, genPage, mediaSlot, onPageLeave, type SlotItem } from "../composer";
import { button, clear, el, toast } from "../ui";
import { t, tf } from "../lib/i18n";
import { llmEnabled } from "../lib/llm-view";
import { setPromptHandoff } from "../lib/prompts-view";
import {
  isAbortError, normalizeReverseLang, reverseLangOptions, reverseResultLabel, reverseSkillOptions,
} from "../lib/reverse-view";

const LS_LANG = "neo.reverse.lang";
const LS_SKILL = "neo.reverse.skill";

function codeOf(exc: unknown): string {
  return exc instanceof EngineError ? exc.code : "unknown";
}

export async function renderReverse(host: HTMLElement): Promise<void> {
  clear(host);
  host.classList.add("ns-gen-page");
  const page = genPage({
    title: t("图片反推"),
    sub: t("挑一张图，把画面写成一段能用的提示词"),
    placeholder: t("补充要求（可留空）：想重点看什么、要哪种写法"),
    runLabel: t("反推"),
  });
  host.appendChild(page.root);

  const slot = mediaSlot({
    label: t("原图"),
    accept: "image/*",
    kind: "image",
    library: true,
    onPick: async (file) => {
      const saved = await uploadReference(file);
      return { path: saved.path, name: saved.name, kind: "image", url: URL.createObjectURL(file) };
    },
  });
  page.deck.appendChild(slot.el);

  const lang = chipSelect({
    label: t("语言"),
    options: reverseLangOptions(),
    value: normalizeReverseLang(localStorage.getItem(LS_LANG)),
    title: t("反推产出哪一档语言（与后端同一口径）"),
    onChange: (v) => localStorage.setItem(LS_LANG, v),
  });
  page.chips.append(lang.el);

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
  }).catch(() => { /* 技能读不到就只留「不选技能」：反推本身不依赖技能 */ });

  // 闸门在页面上先落一句人话：没密钥时按下去吃一个 409，不如不开这一发
  void studio.caps().then((caps) => {
    if (llmEnabled(caps)) return;
    page.run.disabled = true;
    page.showErr("llm_key_missing", t("没有 LLM 密钥：设置 → 模型（LLM）填好密钥与模型名再来反推"));
  }).catch(() => { /* 闸门读不到就放开，后端同一处挡着 */ });

  let ctrl: AbortController | null = null;
  let source = "";

  /** 结果卡：正文逐 token 长在里面，状态行说「哪一发写的、写进了哪个文件」。 */
  function openCard(): { pre: HTMLPreElement; note: HTMLElement; think: HTMLPreElement; thinkBox: HTMLElement } {
    const pre = el("pre", { class: "ns-rev-text" }) as HTMLPreElement;
    const note = el("span", { class: "ns-rev-note", text: t("反推中…") });
    const think = el("pre", { class: "ns-rev-think-text" }) as HTMLPreElement;
    const thinkBox = el("details", { class: "ns-rev-think", attrs: { hidden: "true" } }, [
      el("summary", { text: t("思考过程") }),
      think,
    ]);
    const copy = button(t("复制"), () => {
      void navigator.clipboard.writeText(pre.textContent ?? "").then(
        () => toast(t("已复制提示词")),
        () => toast(t("复制没成：选中正文再复制")),
      );
    });
    const toImage = button(t("填到生图页"), () => {
      const text = (pre.textContent ?? "").trim();
      if (!text) { toast(t("还没有正文可填")); return; }
      setPromptHandoff("image", text, source);
      location.hash = "/image";
    });
    const save = button(t("存为提示词"), () => {
      const text = (pre.textContent ?? "").trim();
      if (!text) { toast(t("还没有正文可存")); return; }
      void studio.promptsSave("", text, "custom").then((res) => {
        toast(res.renamed ? tf("已存为「{0}」（同名追加了序号）", res.name) : tf("已存为「{0}」", res.name));
      }).catch((exc) => toast(errText(exc)));
    });
    page.addResult(el("div", { class: "ns-rev-card" }, [
      el("div", { class: "ns-rev-head" }, [
        el("span", { class: "ns-rev-title", text: t("反推提示词") }),
        note,
        el("span", { class: "ns-rev-acts" }, [copy, toImage, save]),
      ]),
      thinkBox,
      pre,
    ]));
    return { pre, note, think, thinkBox };
  }

  async function run(): Promise<void> {
    const item: SlotItem | undefined = slot.items[0];
    const id = item?.id ?? "";
    if (!id) {
      toast(t("反推要一张有坐标的图：从素材库挑一张，本机文件会先收进素材库"));
      return;
    }
    const card = openCard();
    source = item.name;
    page.beginRun(t("反推中…"));
    ctrl = new AbortController();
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
        card.thinkBox.hidden = false;
        card.think.textContent += text;
      } else {
        card.pre.textContent += text;
      }
    };
    try {
      await studio.llmStream({
        task: "reverse",
        id,
        language: normalizeReverseLang(lang.select.value),
        skill: skill.select.value,
        prompt: page.prompt.value.trim(),
      }, onFrame, ctrl.signal);
      const label = reverseResultLabel({ model, txt_file: txtFile });
      card.note.textContent = label;
      page.setStatus(label);
    } catch (exc) {
      if (isAbortError(exc)) {
        card.note.textContent = t("已取消");
        page.setStatus(t("已取消"));
      } else {
        page.showErr(codeOf(exc), errText(exc));
        card.note.textContent = t("失败");
        page.setStatus(t("失败"));
      }
    } finally {
      page.endRun();
      ctrl = null;
    }
  }

  page.run.addEventListener("click", () => void run());
  page.cancel.addEventListener("click", () => { ctrl?.abort(); });
  page.prompt.addEventListener("keydown", (ev) => {
    const ke = ev as KeyboardEvent;
    if (ke.ctrlKey && ke.key === "Enter") void run();
  });
  onPageLeave(() => { ctrl?.abort(); });
}

