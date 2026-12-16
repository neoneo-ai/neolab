/**
 * md.ts — 最小 Markdown → HTML 渲染器（只覆盖 LLM 真会写的那几种语法）。
 *
 * 安全口径：先整段 escape HTML（脚本与属性吃不掉），再按语法拼装 ——
 * 围栏代码块 / 行内代码 / 加粗斜体 / 链接 / 无序有序列表 / 标题 / 分隔线 / 段落。
 * 不引第三方库（web 依赖只 qrcode 一枚，不为渲染再加一枚）。
 * 判据钉在 tests/js/md.test.mjs。
 */

const ESCAPES: Record<string, string> = { "&": "&amp;", "<": "&lt;", ">": "&gt;" };

function escapeHtml(text: string): string {
  return text.replace(/[&<>]/g, (ch) => ESCAPES[ch]);
}

/** 行内语法：行内代码 → 加粗 → 斜体 → 链接（先代码，免得代码里的星号被吃掉）。
 *  行内代码的正则走 RegExp 构造（反引号不进正则字面量 —— i18n 扫描器会把正则里的
 *  反引号当模板串起点，把后面的中文注释误判成字符串内容）。 */
const BACKTICK = "\u0060";
const CODE_RE = new RegExp(`${BACKTICK}([^${BACKTICK}]+)${BACKTICK}`, "g");

function inline(text: string): string {
  let out = escapeHtml(text);
  out = out.replace(CODE_RE, (_m, code: string) => `<code>${code}</code>`);
  out = out.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
  out = out.replace(/(^|[^*])\*([^*]+)\*(?!\*)/g, "$1<em>$2</em>");
  out = out.replace(
    /\[([^\]]+)\]\(([^)\s]+)\)/g,
    (_m, label: string, url: string) => `<a href="${url}" rel="noopener noreferrer">${label}</a>`,
  );
  return out;
}

/** Markdown 源 → 安全 HTML。未闭合围栏照实收（流式半截文本不炸）。 */
export function mdToHtml(source: string): string {
  const lines = String(source ?? "").split(/\r?\n/);
  const out: string[] = [];
  let inCode = false;
  let listType: "ul" | "ol" | null = null;

  const closeList = (): void => {
    if (listType !== null) {
      out.push(`</${listType}>`);
      listType = null;
    }
  };
  const openList = (kind: "ul" | "ol"): void => {
    if (listType !== kind) {
      closeList();
      out.push(`<${kind}>`);
      listType = kind;
    }
  };

  for (const line of lines) {
    if (/^\s*```/.test(line)) {
      if (inCode) {
        out.push("</code></pre>");
        inCode = false;
      } else {
        closeList();
        out.push('<pre class="ns-md-code"><code>');
        inCode = true;
      }
      continue;
    }
    if (inCode) {
      out.push(escapeHtml(line));
      continue;
    }
    const trimmed = line.trim();
    if (!trimmed) {
      closeList();
      continue;
    }
    if (/^\s*(?:-{3,}|\*{3,})\s*$/.test(line)) {
      closeList();
      out.push("<hr>");
      continue;
    }
    const heading = /^(#{1,6})\s+(.*)$/.exec(line);
    if (heading) {
      closeList();
      const level = heading[1].length;
      out.push(`<h${level}>${inline(heading[2])}</h${level}>`);
      continue;
    }
    const bullet = /^\s*[-*+]\s+(.*)$/.exec(line);
    if (bullet) {
      openList("ul");
      out.push(`<li>${inline(bullet[1])}</li>`);
      continue;
    }
    const ordered = /^\s*\d+[.)]\s+(.*)$/.exec(line);
    if (ordered) {
      openList("ol");
      out.push(`<li>${inline(ordered[1])}</li>`);
      continue;
    }
    closeList();
    out.push(`<p>${inline(line)}</p>`);
  }
  if (inCode) out.push("</code></pre>");
  closeList();
  return out.join("\n");
}