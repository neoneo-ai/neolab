import { defineConfig } from "vite";

// 前端只有一份构建：桌面壳（WebView2）与浏览器直连都打同一份 dist，
// 由 app/neostudio 的 aiohttp 服务静态托管。基准路径 '/' —— 服务挂在根上。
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
    // dev 模式下 /engine 与 /studio 代理到引擎服务：前端与生产同址，代码零分支。
    // /ext 是扩展页模块与 css 的伺服位（加载器挂 /ext/<id>/*），同一条代理。
    proxy: {
      "/engine": { target: "http://127.0.0.1:8765", changeOrigin: true },
      "/studio": { target: "http://127.0.0.1:8765", changeOrigin: true },
      "/ext": { target: "http://127.0.0.1:8765", changeOrigin: true },
      "/director": { target: "http://127.0.0.1:8765", changeOrigin: true },
    },
  },

});
