import React, { Suspense, lazy } from "react";
import ReactDOM from "react-dom/client";
import { Navigate, createBrowserRouter, RouterProvider } from "react-router-dom";
import App from "./App";
// 字体自托管（P0 整改）：index.css / tailwind 一直声明 Inter + JetBrains Mono，
// 但仓库里既没有 @font-face 也没有 CDN 引用 —— 排版身份实际落到 Segoe UI +
// Consolas 上。这里装回真字体：wght.css 只带 weight 轴的正体（13 个 woff2，
// unicode-range 门控，浏览器只拉 latin 那一个），中文继续走系统降级链。
import "@fontsource-variable/inter/wght.css";
import "@fontsource-variable/jetbrains-mono/wght.css";
import "./styles/index.css";
import { t } from "./lib/i18n";

// 路由级代码分割：Setur（2311 行）/ SliceViewport（704 行）不必进首屏 bundle。
// Home 与 App 是首屏必经，保持同步加载。
const Setup = lazy(() => import("./views/Setup").then((m) => ({ default: m.Setup })));
const Monitor = lazy(() => import("./views/Monitor").then((m) => ({ default: m.Monitor })));
const Workbench = lazy(() => import("./views/Workbench").then((m) => ({ default: m.Workbench })));
const Sampling = lazy(() => import("./views/Sampling").then((m) => ({ default: m.Sampling })));
const SamplingSetup = lazy(() => import("./views/SamplingSetup").then((m) => ({ default: m.SamplingSetup })));
const Docs = lazy(() => import("./views/Docs").then((m) => ({ default: m.Docs })));
import { Home } from "./views/Home";

/** 路由顺序 = 仿真工作流：首页总览 → 几何建模 → 采样配置 → 运行监控 → 后处理 → 采样曲线 → 文档。 */
const router = createBrowserRouter([
  {
    path: "/",
    element: <App />,
    children: [
      { index: true, element: <Navigate to="/home" replace /> },
      { path: "home", element: <Home /> },
      { path: "setup", element: <Setup /> },
      { path: "setup/:caseId", element: <Setup /> },
      { path: "sampling-setup", element: <SamplingSetup /> },
      { path: "monitor", element: <Monitor /> },
      { path: "monitor/:runId", element: <Monitor /> },
      { path: "workbench", element: <Workbench /> },
      { path: "sampling", element: <Sampling /> },
      { path: "docs", element: <Docs /> },
      { path: "docs/:docId/*", element: <Docs /> },
    ],
  },
]);

/** 分割块加载时的占位：与画布同色的呼吸块，避免白屏闪一下。 */
function RouteFallback() {
  return (
    <div className="flex h-full items-center justify-center">
      <div className="flex items-center gap-2.5 text-[12px] text-ink-dim">
        <span className="h-3.5 w-3.5 animate-spin rounded-full border border-divider border-t-primary" />
        {t("载入中…")}
      </div>
    </div>
  );
}

ReactDOM.createRoot(document.getElementById("root")!).render(
  <React.StrictMode>
    <Suspense fallback={<RouteFallback />}>
      <RouterProvider router={router} />
    </Suspense>
  </React.StrictMode>,
);
