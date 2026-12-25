import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { defineConfig } from "vite";

const HOST = "http://127.0.0.1:8765";

type ProxyEntry = { target: string; changeOrigin: boolean };

// studio 自己的命名空间（非扩展）：恒代理到宿主。
const STUDIO_PROXY: Record<string, ProxyEntry> = {
  "/engine": { target: HOST, changeOrigin: true },
  "/studio": { target: HOST, changeOrigin: true },
  "/ext": { target: HOST, changeOrigin: true },
};

// 数据根 plugins 目录：NEO_STUDIO_DATA 优先，否则从 config 位置 / 进程 cwd 回落仓库内 studio/data。
function pluginsDir(): string {
  const env = (process.env.NEO_STUDIO_DATA ?? "").trim();
  if (env) return path.join(env, "plugins");
  const anchors: string[] = [];
  try {
    anchors.push(path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..", "data", "plugins"));
  } catch {
    /* import.meta.url 不可用：换下一个锚 */
  }
  anchors.push(path.resolve(process.cwd(), "..", "data", "plugins"));
  for (const a of anchors) {
    try {
      if (fs.existsSync(a)) return a;
    } catch {
      /* 读不动：试下一个锚 */
    }
  }
  return anchors[anchors.length - 1] ?? "";
}

// 扩展自报的 dev 代理前缀：扫 plugins/*/manifest.json 的 devProxy 字段收进代理。
// 加扩展不用再改这里——扩展在 manifest 声明自己的宿主路由前缀即可。
function extDevProxy(): Record<string, ProxyEntry> {
  const dir = pluginsDir();
  const out: Record<string, ProxyEntry> = {};
  let names: string[];
  try {
    names = fs.readdirSync(dir);
  } catch {
    return out; // 没数据根 / 没装扩展：只剩 studio 自己的代理
  }
  for (const name of names) {
    let prefixes: unknown;
    try {
      const raw: unknown = JSON.parse(fs.readFileSync(path.join(dir, name, "manifest.json"), "utf8"));
      prefixes = (raw as { devProxy?: unknown } | null)?.devProxy;
    } catch {
      continue; // 坏 manifest / 缺件：跳过这一家，不连累别的
    }
    if (!Array.isArray(prefixes)) continue;
    for (const p of prefixes) {
      if (typeof p !== "string" || !p.startsWith("/")) continue;
      if (Object.prototype.hasOwnProperty.call(STUDIO_PROXY, p)) continue; // 不盖 studio 命名空间
      out[p] = { target: HOST, changeOrigin: true };
    }
  }
  return out;
}

export default defineConfig({
  base: "/",
  build: {
    outDir: "dist",
    emptyOutDir: true,
    target: "chrome120",
  },
  server: {
    host: "127.0.0.1",
    port: 5173,
    strictPort: true,
    // dev 模式前端与生产同址：studio 命名空间恒代理；扩展宿主路由前缀由 manifest devProxy 自报、这里扫进来。
    proxy: { ...STUDIO_PROXY, ...extDevProxy() },
  },
});