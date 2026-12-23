import { readFileSync } from "node:fs";
import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

/** package.json 的 version 是版本号唯一真值：注入为构建期常量，
 *  界面里只需 import { APP_VERSION } from "./lib/version"。 */
const { version } = JSON.parse(
  readFileSync(new URL("./package.json", import.meta.url), "utf8"),
) as { version: string };

export default defineConfig({
  plugins: [react()],
  define: { __APP_VERSION__: JSON.stringify(version) },
  server: {
    port: 5173,
    proxy: {
      "/api": {
        target: "http://127.0.0.1:8000",
        changeOrigin: true,
        ws: true, // run progress WebSocket
      },
    },
  },
  build: { outDir: "dist", sourcemap: true },
  // ── vitest：整改前前端 0 个测试。环境用 jsdom（要渲染组件），
  //    覆盖率门槛先不设（等骨架铺开再收紧），门槛一设就容易变成"为指标写测试"。
  //    cacheDir 钉在工作区内：默认缓存写系统临时目录，在受限 fs 沙箱里
  //    会 EPERM 变成 unhandled error（2026-10-24 实测，与用例无关的噪声）。
  test: {
    environment: "jsdom",
    globals: true,
    setupFiles: ["./tests/setup.ts"],
    include: ["tests/**/*.test.{ts,tsx}"],
    cacheDir: "./node_modules/.vitest",
  },
});
