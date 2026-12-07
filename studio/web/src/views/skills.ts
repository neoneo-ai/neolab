/** 技能页（M11）：两池清单（按分类分组）+ 编辑面板 + 写侧两发（保存 / 删除）。
 *
 *  一条技能 = `skill.md` 的正文（进 LLM 系统位）+ `config.json` 的默认生成参数。
 *  预设池只读：界面上不铺那颗只会 403 的钮，并把「为什么没有」写在卡上（与提示词库同一口径）。
 *  分类分组照源端技能管理器：一档一段，档名在卡上方，空档不出标题。
 *  正文 20000 字封顶：计数在写之前就说，不让人吃一发 413。
 *  纯逻辑（筛子、分类表、只读闸门、默认参数白名单、计数）在 lib/skills-view.ts，这一份只管请求与 DOM。 */
import { studio, type SkillRow } from "../engine";
import { button, clear, el, field, modal, select, textarea, textInput, toast } from "../ui";
import { errText } from "../composer";
import { agoText } from "../lib/prompts-view";
import { t, tf } from "../lib/i18n";
import {
  SKILL_BODY_MAX, SKILL_CATEGORY_ALL, SKILL_DEFAULT_FIELDS, SKILL_DESC_MAX, SKILL_POOLS, SKILL_TITLE_MAX,
  filterSkillRows, groupSkillRows, skillCategoryChips, skillCategoryLabel, skillCategoryOf,
  skillCategoryOptions, skillCharsOver, skillCharsText, skillCountText, skillDefaultsForm,
  skillDefaultsPatch, skillDefaultsSummary, skillDeleteFirstLabel, skillDeleteFirstTitle,
  skillEmptyText, skillMetaText, skillPoolLabel, skillSourceLabel, skillTitle, skillWritable,
  type SkillCategoryFilter, type SkillPool,
} from "../lib/skills-view";

/** 卡上/面板里的删除钮：ui.button 的 onClick 不吃参数，这一发要拿到钮本身才换得了字。 */
function deleteButton(label: string, onClick: (btn: HTMLButtonElement) => void): HTMLButtonElement {
  const node = el("button", {
    class: "btn btn-danger", text: label, attrs: { type: "button" },
  }) as HTMLButtonElement;
  node.onclick = () => onClick(node);
  return node;
}

export async function renderSkills(host: HTMLElement): Promise<void> {
  let items: SkillRow[] = [];
  let note = "";
  let query = "";
  let armedDelete = "";

  const groupsEl = el("div", { class: "ns-sk-groups" });
  const noteEl = el("div", { class: "ns-sk-note" });
  const body = el("div", { class: "ns-sk-body" }, [groupsEl, noteEl]);
  const countEl = el("span", { class: "ns-sk-count" });

  const search = el("input", {
    class: "ns-sk-search",
    attrs: { type: "text", placeholder: t("搜索技能名与说明…"), spellcheck: "false" },
  }) as HTMLInputElement;
  search.addEventListener("input", () => { query = search.value; render(); });

  let pool: SkillPool = "all";
  let category: SkillCategoryFilter = SKILL_CATEGORY_ALL;
  const poolBox = el("div", { class: "ns-sk-chips" });
  for (const value of SKILL_POOLS) {
    const chip = el("button", {
      class: "ns-sk-chip" + (value === pool ? " is-on" : ""),
      text: skillPoolLabel(value),
      attrs: { type: "button", "aria-pressed": String(value === pool) },
    });
    chip.dataset.value = value;
    chip.onclick = () => {
      pool = value;
      for (const node of Array.from(poolBox.children) as HTMLElement[]) {
        const on = node.dataset.value === value;
        node.classList.toggle("is-on", on);
        node.setAttribute("aria-pressed", String(on));
      }
      render();
    };
    poolBox.appendChild(chip);
  }

  const catBox = el("div", { class: "ns-sk-chips ns-sk-cats" });

  /** 分类档只铺「当前池子 + 搜索词筛得出来的」那些：铺一排点了就空列表的档是骗人。
   *  选中的档被筛空了就把筛子放回「全部」，不让人对着一排不存在的档找列表。 */
  function renderCategoryChips(base: SkillRow[]): void {
    const chips = skillCategoryChips(base);
    if (category !== SKILL_CATEGORY_ALL && !chips.includes(category)) category = SKILL_CATEGORY_ALL;
    catBox.textContent = "";
    for (const value of chips) {
      const on = category === value;
      const chip = el("button", {
        class: "ns-sk-chip ns-sk-cat-chip" + (on ? " is-on" : ""),
        text: value === SKILL_CATEGORY_ALL ? t("全部分类") : skillCategoryLabel(value),
        attrs: { type: "button", "aria-pressed": String(on) },
      });
      chip.dataset.value = value;
      chip.onclick = () => { category = value; render(); };
      catBox.appendChild(chip);
    }
  }

  const page = el("div", { class: "ns-sk" }, [
    el("div", { class: "ns-sk-top" }, [
      el("h2", { class: "ns-sk-h1", text: t("技能") }),
      countEl,
      button(t("新建技能"), () => void openEditor(null), "primary"),
    ]),
    el("div", { class: "ns-sk-bar" }, [search, poolBox]),
    el("div", { class: "ns-sk-bar" }, [catBox]),
    body,
  ]);
  clear(host);
  host.appendChild(page);

  /** 编辑面板：新建与编辑同一条口（后端认 id：自定义池里就是覆盖）。
   *  预设池那条只读 —— 打开编辑时正文照读，保存那颗钮收掉，说明行把口径写在面板里。 */
  function openEditor(row: (SkillRow & { body?: string }) | null): void {
    const writable = row ? skillWritable(row) : true;
    const idIn = textInput(row?.id ?? "", row
      ? { readonly: "true" }
      : { placeholder: t("留空 = 按标题自动取一个") });
    const titleIn = textInput(row?.title ?? "", {
      placeholder: t("一句话名字（列表与下拉里显示这一条）"), maxlength: String(SKILL_TITLE_MAX),
    });
    const descIn = textInput(row?.desc ?? "", {
      placeholder: t("这条技能是干什么的（卡上一行）"), maxlength: String(SKILL_DESC_MAX),
    });
    // 分类：预设技能那一档写在 skill.md 的 frontmatter 里，只读时这一格锁住
    const categoryIn = select(
      skillCategoryOptions(row?.category ?? ""),
      row ? skillCategoryOf(row) : "custom",
    );
    if (!writable) categoryIn.disabled = true;
    const bodyIn = textarea(row?.body ?? "", 14);
    bodyIn.classList.add("ns-sk-body-in");
    const charsEl = el("span", { class: "ns-sk-chars" });
    const syncChars = (): void => {
      charsEl.textContent = skillCharsText(bodyIn.value.length);
      charsEl.classList.toggle("is-over", skillCharsOver(bodyIn.value.length));
    };
    bodyIn.addEventListener("input", syncChars);

    const initial = skillDefaultsForm(row?.defaults ?? {});
    const defaultsForm: Record<string, HTMLInputElement> = {};
    const defaultsBox = el("div", { class: "ns-sk-defaults-grid" });
    for (const spec of SKILL_DEFAULT_FIELDS) {
      const control = spec.key === "family"
        ? textInput(initial[spec.key] ?? "", { placeholder: t("留空 = 不指定家族") })
        : textInput(initial[spec.key] ?? "", {
          type: "number", min: String(spec.min ?? 0), max: String(spec.max ?? 0), step: String(spec.step ?? 1),
        });
      defaultsForm[spec.key] = control;
      defaultsBox.appendChild(field(spec.label, control, spec.hint));
    }

    const form = el("div", { class: "ns-sk-editor" }, [
      field(t("技能 id"), idIn, row
        ? t("编辑就写回这一条（id 不可改）")
        : t("落盘目录名：只认字母数字与 - _")),
      field(t("标题"), titleIn),
      field(t("说明"), descIn),
      field(t("分类"), categoryIn, t("决定这条技能落在哪一组；预设技能的那一档写在 skill.md 的 frontmatter 里")),
      field(t("正文（进 LLM 系统位）"), bodyIn),
      charsEl,
      el("div", { class: "ns-sk-section", text: t("默认生成参数（白名单键，留空 = 不写）") }),
      defaultsBox,
      el("p", {
        class: "ns-sk-hint",
        text: t("正文整份进系统位，与用户输入挤在同一条 max_tokens 预算里：长技能会把上下文吃满"),
      }),
    ]);
    if (!writable) {
      form.prepend(el("div", {
        class: "ns-sk-readonly",
        text: t("预设技能只读：正文照读，不能保存，也不能删除。要改就新建一条，换一个新的 id"),
      }));
    }

    const win = modal({
      title: row ? tf("编辑技能 · {0}", row.id) : t("新建技能"),
      body: form,
      width: 720,
      storageKey: "neo_studio_skill_editor",
    });
    /** 面板一次开一份、关一份就摘掉：只 close() 会把一份份隐藏层堆在 body 上。
     *  关闭的三条路（Esc / 右上角 × / 点遮罩）都落在 modal 内部的 close 上，这一发盯着 ns-hidden
     *  摘 DOM —— 自己挂一个 Esc 监听只堵得住一条路，另两条会把隐藏层与监听一起留在 body 上。 */
    const reaper = new MutationObserver(() => {
      if (!win.root.classList.contains("ns-hidden")) return;
      reaper.disconnect();
      win.root.remove();
    });
    const closeWin = (): void => win.close();
    const save = button(t("保存"), () => void doSave(), "primary") as HTMLButtonElement;
    const actions = el("div", { class: "ns-sk-editor-actions" }, [
      ...(writable ? [save] : []),
      ...(row && writable
        ? [deleteButton(t("删除这条技能"), (btn) => void doDelete(row.id, btn))]
        : []),
      button(t("关闭"), closeWin),
    ]);
    form.appendChild(actions);
    syncChars();
    document.body.appendChild(win.root);
    reaper.observe(win.root, { attributes: true, attributeFilter: ["class"] });
    win.open();

    async function doSave(): Promise<void> {
      const bodyText = bodyIn.value.trim();
      if (!bodyText) { toast(t("正文是空的：skill.md 要有内容")); return; }
      if (skillCharsOver(bodyText.length)) {
        toast(tf("正文超过 {0} 字上限（当前 {1} 字）", SKILL_BODY_MAX, bodyText.length));
        return;
      }
      save.disabled = true;
      try {
        const res = await studio.skillsSave({
          ...(idIn.value.trim() ? { id: idIn.value.trim() } : {}),
          title: titleIn.value.trim(),
          desc: descIn.value.trim(),
          category: categoryIn.value,
          body: bodyText,
          defaults: skillDefaultsPatch(
            Object.fromEntries(Object.entries(defaultsForm).map(([k, node]) => [k, node.value])),
          ),
        });
        toast(tf("已保存技能 {0}", res.skill.id));
        win.close();
        await loadList();
      } catch (exc) {
        toast(`${t("保存失败")}：${errText(exc)}`);
      } finally {
        save.disabled = false;
      }
    }
  }



  /** 删除按两次：第一发把钮上的字换成「确认删除」，第二发才落 delete（与提示词库同一口径）。 */
  async function doDelete(id: string, btn: HTMLElement): Promise<void> {
    if (armedDelete !== id) {
      armedDelete = id;
      btn.textContent = skillDeleteFirstLabel();
      btn.title = skillDeleteFirstTitle();
      return;
    }
    try {
      await studio.skillsDelete(id);
      armedDelete = "";
      toast(tf("已删除技能 {0}", id));
      await loadList();
    } catch (exc) {
      toast(`${t("删除失败")}：${errText(exc)}`);
    }
  }

  function card(row: SkillRow): HTMLElement {
    const writable = skillWritable(row);
    const del = writable
      ? deleteButton(t("删除"), (btn) => void doDelete(row.id, btn))
      : null;
    return el("div", { class: "ns-sk-card" }, [
      el("div", { class: "ns-sk-head" }, [
        el("span", { class: "ns-sk-name", text: skillTitle(row), attrs: { title: row.id } }),
        el("span", {
          class: "ns-sk-cat",
          text: skillCategoryLabel(skillCategoryOf(row)),
          attrs: { "data-cat": skillCategoryOf(row) },
        }),
        el("span", { class: "ns-sk-badge", text: skillSourceLabel(row.source) }),
      ]),
      row.desc ? el("div", { class: "ns-sk-desc", text: row.desc }) : null,
      // frontmatter 里真写了的那几项（tags / 输入契约 / 声明的 max_tokens）：自定义池全空就不占行
      skillMetaText(row) ? el("div", { class: "ns-sk-meta", text: skillMetaText(row) }) : null,
      el("div", { class: "ns-sk-defaults", text: skillDefaultsSummary(row.defaults) }),
      el("div", { class: "ns-sk-foot" }, [
        el("span", {
          class: "ns-sk-src",
          text: `${tf("{0} 字", row.chars)} · ${agoText(Number(row.modified))}`,
        }),
        el("div", { class: "ns-sk-actions" }, [
          button(writable ? t("编辑") : t("查看正文"), () => void openEditorWithBody(row)),
          del,
        ]),
      ]),
      // 预设卡没有那颗只会 403 的钮，把「为什么没有」写在同一行，不让人对着卡片猜
      ...(writable ? [] : [el("span", {
        class: "ns-sk-readonly",
        attrs: { title: t("预设技能随包出厂，正文进 LLM 系统位，界面上不能改也不能删") },
        text: t("预设只读"),
      })]),
    ]);
  }

  /** 卡上的编辑要先取正文：列表那一发不带正文本体（正文要 load 那一发才有）。 */
  async function openEditorWithBody(row: SkillRow): Promise<void> {
    try {
      const res = await studio.skillsLoad(row.id);
      openEditor({ ...row, ...res.skill });
    } catch (exc) {
      toast(`${t("读取正文失败")}：${errText(exc)}`);
    }
  }

  function render(): void {
    const base = filterSkillRows(items, { query, pool });
    renderCategoryChips(base);
    const rows = filterSkillRows(base, { query, pool, category });
    groupsEl.textContent = "";
    countEl.textContent = skillCountText(items);
    armedDelete = "";   // 重画即 disarm：armed 那一发不能挂到重画后的卡片上
    if (note) { noteEl.textContent = note; return; }
    noteEl.textContent = rows.length ? "" : skillEmptyText({ total: items.length, query });
    // 分组照源端技能管理器：一档一段，空档不出标题（一屏「什么都没有」的分组没有意义）
    for (const group of groupSkillRows(rows)) {
      groupsEl.appendChild(el("section", { class: "ns-sk-group", attrs: { "data-cat": group.key } }, [
        el("div", { class: "ns-sk-group-title" }, [
          el("span", { class: "ns-sk-group-name", text: group.label }),
          el("span", { class: "ns-sk-group-count", text: tf("{0} 条", group.rows.length) }),
        ]),
        el("div", { class: "ns-sk-grid" }, group.rows.map((item) => card(item))),
      ]));
    }
  }

  async function loadList(): Promise<void> {
    groupsEl.textContent = "";
    noteEl.textContent = "";
    countEl.textContent = t("读取中…");
    note = "";
    try {
      const res = await studio.skillsList();
      items = Array.isArray(res?.skills) ? res.skills : [];
    } catch (exc) {
      // 服务不在与技能池真空是两件事：这一发必须点明「要服务在跑」，不能被一句「没有技能」盖过去
      items = [];
      note = errText(exc);
    }
    render();
  }

  await loadList();
}
