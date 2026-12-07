// 临时工具：按 UTF-8 读取并按正则打印命中行号与内容（PowerShell 的中文匹配在管道里不可靠）
import { readFileSync } from "node:fs";
const [path, pattern] = process.argv.slice(2);
const re = new RegExp(pattern);
const lines = readFileSync(path, "utf8").split(/\r?\n/);
lines.forEach((line, i) => { if (re.test(line)) console.log(`L${i + 1}: ${line.trim()}`); });
