/**
 * 闸测：i18n 覆盖率与 t/tf 行为。
 *
 * 覆盖率是这一版的命门：源码里每一处含中文的字符串字面量都必须在英文字典里有一项。
 * 漏包（没走 t()）与漏译（字典缺项）在这里同样红——语言切换后界面不能半中半英。
 * 扫描口径与 scripts/i18n_scan.py 一致：注释里的中文不算，模板串的 ${…} 归一成 {i}。
 */
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const SRC = path.resolve(HERE, "../../src");

const { EN } = await import("../../.tmp-m7/lib/i18n-en.js");
const { LANGS, dictSize, getLang, initLang, t, tf } = await import("../../.tmp-m7/lib/i18n.js");

const CJK = /[\u4e00-\u9fff]/;

/** 与 i18n_scan.py 同口径的字面量扫描：跳过注释，模板串插值归一为 {i}；带回字面量前那一段源码。
 *  插值 `${…}` 里的字符串字面量照收（递归）：`toast(`${t("填入失败")}：${err}`)` 整条模板串的
 *  静态段只剩一个「：」，不认插值里那一发就是「英文界面上钉着一句中文」，字典缺项扫不出来。
 *  from/to 只收窄扫描范围，head 照吃整份源码的前缀 —— 递归出来的 head 才认得出 t()/tf()。 */
function literals(text, from = 0, to = text.length) {
  const out = [];
  let i = from;
  const n = to;
  while (i < n) {
    const ch = text[i];
    const nxt = i + 1 < n ? text[i + 1] : "";
    if (ch === "/" && nxt === "/") {
      const nl = text.indexOf("\n", i);
      i = nl < 0 ? n : nl;
      continue;
    }
    if (ch === "/" && nxt === "*") {
      const end = text.indexOf("*/", i + 2);
      i = end < 0 ? n : end + 2;
      continue;
    }
    if (ch === "'" || ch === '"' || ch === "`") {
      const quote = ch;
      let j = i + 1;
      const statics = [];
      let buf = "";
      while (j < n) {
        const c = text[j];
        if (c === "\\") {
          const nxt2 = j + 1 < n ? text[j + 1] : "";
          buf += quote === "`" && nxt2 === "$" ? "${" : nxt2;
          j += 2;
          continue;
        }
        if (quote === "`" && c === "$" && j + 1 < n && text[j + 1] === "{") {
          statics.push(buf);
          buf = "";
          let depth = 1;
          let k = j + 2;
          while (k < n && depth > 0) {
            if (text[k] === "{") depth += 1;
            else if (text[k] === "}") {
              depth -= 1;
              if (depth === 0) break;
            }
            k += 1;
          }
          // 插值里那一发照扫：`t("填入失败")` 在模板串里是插值，整条模板串的静态段只剩「：」
          out.push(...literals(text, j + 2, k));
          j = k + 1;
          continue;
        }
        if (c === quote) {
          statics.push(buf);
          break;
        }
        buf += c;
        j += 1;
      }
      const key = statics.length > 1 && quote === "`"
        ? statics[0] + statics.slice(1).map((part, idx) => `{${idx}}${part}`).join("")
        : statics.join("");
      if (CJK.test(key)) out.push({ key, head: text.slice(0, i).trimEnd() });
      i = j + 1;
      continue;
    }
    i += 1;
  }
  return out;
}

function sourceFiles(dir) {
  const out = [];
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) out.push(...sourceFiles(full));
    else if (entry.name.endsWith(".ts")) out.push(full);
  }
  return out;
}

/* ---------- 1. 覆盖率：中文字面量必须被 t()/tf() 包住，且字典里有一项 ---------- */

const WRAPPED = /(?:^|[^\w$.])(?:tf|t)\($/;
// 字典本体就是中文 key 的清单；i18n.ts 里那一栏是语言名本身（中文 / English 各自自名，不翻译）。
// storyboard.ts 两样都不是界面文案：景别词表是数据契约（对模型回文做匹配，恒中文——系统提示词是
// 中文常量，与界面语言无关；包了 t() 反而在 EN 档被译成英文、匹配全断），错误消息是取证文案
// （与 host 的 LlmError 消息同族，原样上屏）。卡面真正的界面文案在 canvas-store / gen / nodes，照包。
const EXEMPT = new Set(["lib/i18n-en.ts", "lib/i18n.ts", "lib/storyboard.ts"]);
const missing = [];
const unwrapped = [];
const scanned = new Set();
for (const file of sourceFiles(SRC)) {
  const rel = path.relative(SRC, file).replace(/\\/g, "/");
  if (EXEMPT.has(rel)) continue;
  for (const { key, head } of literals(fs.readFileSync(file, "utf8"))) {
    scanned.add(key);
    if (!WRAPPED.test(head)) unwrapped.push(`${rel}: ${key}`);
    if (!Object.prototype.hasOwnProperty.call(EN, key)) missing.push(`${rel}: ${key}`);
  }
}
assert.equal(unwrapped.length, 0, `漏包（中文字面量没走 t()/tf()）${unwrapped.length} 处：\n${unwrapped.slice(0, 80).join("\n")}`);
assert.equal(missing.length, 0, `英文字典缺项 ${missing.length} 处：\n${missing.slice(0, 80).join("\n")}`);
assert.ok(scanned.size > 400, `扫描到的唯一中文字面量过少（${scanned.size}），扫描口径可能失效`);
assert.ok(dictSize() >= scanned.size, `字典条目数 ${dictSize()} 少于扫描到的唯一字面量 ${scanned.size}`);

/* ---------- 2. 语言解析：localStorage 优先，没存过按浏览器语言 ---------- */

const store = new Map();
globalThis.localStorage = {
  getItem: (k) => (store.has(k) ? store.get(k) : null),
  setItem: (k, v) => store.set(k, String(v)),
};
const setNavigatorLang = (value) =>
  Object.defineProperty(globalThis, "navigator", { value: { language: value }, configurable: true, writable: true });

setNavigatorLang("en-US");
assert.equal(initLang(), "en", "浏览器是英文且没存过语言时应落英文");
assert.equal(getLang(), "en");

setNavigatorLang("zh-CN");
assert.equal(initLang(), "zh", "浏览器是中文且没存过语言时应落中文");

store.set("neo_studio_lang", "en");
assert.equal(initLang(), "en", "localStorage 存过的语言要压过浏览器语言");

/* ---------- 3. t / tf：英文查字典、缺项回落中文、占位符按位替换 ---------- */

assert.equal(t("设置"), "Settings");
assert.equal(t("提示词库"), "Prompt Library");
assert.equal(tf("{0} 项", 5), "5 items");
assert.equal(tf("{0} / {1} 项{2}", 3, 12, ""), "3 / 12 items");
assert.equal(tf("{0} / {1} 项{2}", 3, 12, t(" · 有分页")), "3 / 12 items · more pages");
assert.equal(tf("已删除 {0}", "图/a.png"), "Deleted 图/a.png");
assert.equal(t("这一行没有英文译文"), "这一行没有英文译文", "字典缺项必须回落中文原文，不能露出 key 占位符");

store.set("neo_studio_lang", "zh");
assert.equal(initLang(), "zh");
assert.equal(t("设置"), "设置", "中文界面原样出中文");
assert.equal(tf("{0} 项", 5), "5 项");

/* ---------- 4. 语言表与设置页的 language 值域对得上 ---------- */

assert.deepEqual(LANGS.map((l) => l.value), ["zh", "en"]);

console.log(`i18n: ok（字典 ${dictSize()} 项 · 扫描 ${scanned.size} 处唯一中文字面量全覆盖）`);
