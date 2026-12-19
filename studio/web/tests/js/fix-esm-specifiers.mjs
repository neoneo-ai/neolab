/**
 * fix-esm-specifiers.mjs — 把判据用的那份临时编译产物里的相对 import 补上 .js。
 *
 * 为什么要有这一步：tsc 按 bundler 口径发的是 `from "./registry"`（Vite 认这个形状，src 里也这么写），
 * Node 的 ESM 解析只认带扩展名的路径。判据跑的是 .tmp-m7 里那份产物，不补扩展名就是
 * ERR_MODULE_NOT_FOUND——而 src 里那几行 import 不该为了判据改形状（Vite 与 tsc 都按无扩展名跑）。
 *
 * 只改传进来的那个临时目录，不碰 src。用法：node tests/js/fix-esm-specifiers.mjs .tmp-m7
 */
import { readdirSync, readFileSync, statSync, writeFileSync } from "node:fs";
import { join } from "node:path";

const dir = process.argv[2];
if (!dir) {
  console.error("用法：node tests/js/fix-esm-specifiers.mjs <编译产物目录>");
  process.exit(1);
}

const SPEC_RE = /(\bfrom\s*")(\.[^"]*)(")/g;
/** 动态 import（`await import("../engine")` 这类）同一口径补扩展名：Node 的 ESM 解析不认无扩展名。 */
const DYNAMIC_RE = /(\bimport\s*\(")(\.[^"]*)("\))/g;

function fixFile(file) {
  const src = readFileSync(file, "utf8");
  let out = src.replace(SPEC_RE, (_m, head, spec, tail) =>
    (spec.endsWith(".js") ? `${head}${spec}${tail}` : `${head}${spec}.js${tail}`));
  out = out.replace(DYNAMIC_RE, (_m, head, spec, tail) =>
    (spec.endsWith(".js") ? `${head}${spec}${tail}` : `${head}${spec}.js${tail}`));
  if (out !== src) writeFileSync(file, out);
}

function walk(d) {
  for (const entry of readdirSync(d)) {
    const node = join(d, entry);
    if (statSync(node).isDirectory()) walk(node);
    else if (node.endsWith(".js")) fixFile(node);
  }
}

walk(dir);
