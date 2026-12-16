/**
 * markdown 渲染判据：`lib/md.ts` 的安全与语法口径。
 *
 * 钉的事：
 *   1) 先 escape 再拼语法：脚本 / 尖括号吃不掉（XSS 面收口在一处）；
 *   2) 围栏代码块整段收（内部星号与尖括号不被语法吃），未闭合围栏照实收不炸；
 *   3) 行内代码 / 加粗 / 斜体 / 链接 / 列表 / 标题 / 分隔线 / 段落各归其位；
 *   4) 接线：agent 页时间线与历史行的决策位走 mdToHtml（前缀标签纯文本）。
 * 跑法：npm run test:js
 */
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { mdToHtml } from "../../.tmp-m7/lib/md.js";

let n = 0;
const ok = (label, fn) => { fn(); n += 1; console.log(`  ok  ${label}`); };
const srcOf = (rel) => readFileSync(fileURLToPath(new URL(rel, import.meta.url)), "utf8");

ok("脚本与尖括号吃不掉：先 escape 再拼语法", () => {
  const html = mdToHtml("<script>alert(1)</script> 与 a<b");
  assert.ok(!html.includes("<script>"), "script 原样进了 HTML");
  assert.ok(html.includes("&lt;script&gt;"));
  assert.ok(html.includes("a&lt;b"));
});

ok("围栏代码块：整段收，内部星号与尖括号不被语法吃", () => {
  const html = mdToHtml("```js\nconst a = <b> *x* **y** `z`\n```");
  assert.ok(html.includes("<pre"), "没有代码块壳");
  assert.ok(html.includes("</code></pre>"));
  assert.ok(html.includes("*x*"), "代码块内星号被吃成了斜体");
  assert.ok(html.includes("&lt;b&gt;"), "代码块内尖括号没 escape");
});

ok("未闭合围栏照实收，不炸", () => {
  const html = mdToHtml("前文\n```js\nconst a = 1");
  assert.ok(html.includes("<pre"));
  assert.ok(html.includes("</code></pre>"), "未闭合围栏没收尾");
  assert.ok(html.includes("前文"));
});

ok("行内语法：代码 / 加粗 / 斜体 / 链接各归其位", () => {
  const html = mdToHtml("用 `code` 与 **bold** 和 *it* 看 [文档](https://example.com/a)");
  assert.ok(html.includes("<code>code</code>"));
  assert.ok(html.includes("<strong>bold</strong>"));
  assert.ok(html.includes("<em>it</em>"));
  assert.ok(html.includes('<a href="https://example.com/a" rel="noopener noreferrer">文档</a>'));
});

ok("列表与标题与分隔线成块", () => {
  const html = mdToHtml("# 标题\n- a\n- b\n1. x\n2. y\n---\n段落");
  assert.ok(html.includes("<h1>标题</h1>"));
  assert.ok(html.includes("<ul>") && html.includes("<li>a</li>") && html.includes("<li>b</li>") && html.includes("</ul>"));
  assert.ok(html.includes("<ol>") && html.includes("<li>x</li>") && html.includes("<li>y</li>") && html.includes("</ol>"));
  assert.ok(html.includes("<hr>"));
  assert.ok(html.includes("<p>段落</p>"));
});

ok("空串与纯空白不炸", () => {
  assert.equal(mdToHtml(""), "");
  assert.equal(mdToHtml("   \n  \n"), "");
});

ok("接线：agent 页决策位走 mdToHtml，一步一小盒（card 分流），前缀标签纯文本", () => {
  const view = srcOf("../../src/views/agent.ts");
  assert.ok(view.includes("mdToHtml"), "views/agent.ts 没接 mdToHtml");
  assert.ok(view.includes("ns-agent-card"), "时间线没按一步一小盒分流");
  assert.ok(view.includes("historyLabelOf"), "历史行前缀没拆出来");
  const agentView = srcOf("../../src/lib/agent-view.ts");
  assert.ok(agentView.includes("MD_STEP_KINDS"), "agent-view 缺 MD_STEP_KINDS");
  assert.ok(agentView.includes("MD_HISTORY_KINDS"), "agent-view 缺 MD_HISTORY_KINDS");
});

console.log(`md: ${n} checks passed`);