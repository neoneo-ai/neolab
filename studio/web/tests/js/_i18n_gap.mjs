/** 临时排查脚本（不进 test:js）：列出「没包 t()」与「英文字典缺项」的全部中文字面量。 */
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const SRC = path.resolve(HERE, "../../src");
const { EN } = await import("../../.tmp-m7/lib/i18n-en.js");
const CJK = /[\u4e00-\u9fff]/;

function literals(text, from = 0, to = text.length) {
  const out = [];
  let i = from;
  const n = to;
  while (i < n) {
    const ch = text[i];
    const nxt = i + 1 < n ? text[i + 1] : "";
    if (ch === "/" && nxt === "/") { const nl = text.indexOf("\n", i); i = nl < 0 ? n : nl; continue; }
    if (ch === "/" && nxt === "*") { const end = text.indexOf("*/", i + 2); i = end < 0 ? n : end + 2; continue; }
    if (ch === "'" || ch === '"' || ch === "`") {
      const quote = ch;
      let j = i + 1;
      const statics = [];
      let buf = "";
      while (j < n) {
        const c = text[j];
        if (c === "\\") { const n2 = j + 1 < n ? text[j + 1] : ""; buf += quote === "`" && n2 === "$" ? "${" : n2; j += 2; continue; }
        if (quote === "`" && c === "$" && j + 1 < n && text[j + 1] === "{") {
          statics.push(buf); buf = "";
          let depth = 1, k = j + 2;
          while (k < n && depth > 0) { if (text[k] === "{") depth += 1; else if (text[k] === "}") { depth -= 1; if (depth === 0) break; } k += 1; }
          out.push(...literals(text, j + 2, k));
          j = k + 1;
          continue;
        }
        if (c === quote) { statics.push(buf); break; }
        buf += c; j += 1;
      }
      const key = statics.length > 1 && quote === "`"
        ? statics[0] + statics.slice(1).map((p, idx) => `{${idx}}${p}`).join("")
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
  for (const e of fs.readdirSync(dir, { withFileTypes: true })) {
    const full = path.join(dir, e.name);
    if (e.isDirectory()) out.push(...sourceFiles(full));
    else if (e.name.endsWith(".ts")) out.push(full);
  }
  return out;
}
const WRAPPED = /(?:^|[^\w$.])(?:tf|t)\($/;
const EXEMPT = new Set(["lib/i18n-en.ts", "lib/i18n.ts"]);
const unwrapped = [], missing = [];
for (const file of sourceFiles(SRC)) {
  const rel = path.relative(SRC, file).replace(/\\/g, "/");
  if (EXEMPT.has(rel)) continue;
  for (const { key, head } of literals(fs.readFileSync(file, "utf8"))) {
    if (!WRAPPED.test(head)) unwrapped.push(`${rel}: ${key}`);
    if (!Object.prototype.hasOwnProperty.call(EN, key)) missing.push(`${rel}: ${key}`);
  }
}
console.log("UNWRAPPED " + unwrapped.length);
console.log([...new Set(unwrapped)].join("\n"));
console.log("MISSING " + missing.length);
console.log([...new Set(missing)].join("\n"));
