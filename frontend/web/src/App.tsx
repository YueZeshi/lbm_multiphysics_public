/** App shell: TopBar (brand + case chip + run status) · SecNav (section tabs) · StatusBar. */
import { useEffect, useRef, useState } from "react";
import { NavLink, Outlet, useLocation, useNavigate } from "react-router-dom";
import { api } from "./lib/api";
import type { CaseSummary } from "./lib/types";
import { Button, Chip } from "./components/ui/primitives";
import { FeedbackProvider } from "./components/ui/feedback";
import { ErrorBoundary } from "./components/ui/ErrorBoundary";
import { CaseContext } from "./lib/caseContext";
import { LANGUAGES, setLang, t, useLang } from "./lib/i18n";
import { toggleTheme, useTheme } from "./lib/theme";
import { APP_VERSION } from "./lib/version";

/** 栏目顺序 = 仿真操作顺序：首页总览 → 几何 → 监控 → 后处理 → 采样曲线 → 文档。
 *  首页必须排在最前：它是六站的入口，六张卡的 01..06 标号与之一一对应。 */
const TABS = [
  { to: "/home", label: "首页" },
  { to: "/setup", label: "算例" },
  { to: "/sampling-setup", label: "采样" },
  { to: "/monitor", label: "监控" },
  { to: "/workbench", label: "后处理" },
  { to: "/sampling", label: "曲线" },
  { to: "/docs", label: "文档" },
];

export default function App() {
  useLang(); // 语言切换时触发整棵树重渲染
  useTheme(); // 主题切换时触发整棵树重渲染
  const [cases, setCases] = useState<CaseSummary[]>([]);
  const [activeCase, setActiveCaseRaw] = useState<CaseSummary | null>(null);
  const [solverOk, setSolverOk] = useState<boolean | null>(null);
  const location = useLocation();
  const navigate = useNavigate();

  // "新建算例"模式：新建后用户尚未选择算例期间，禁止自动补选把旧算例
  // 塞回表单/顶栏（真实事故：点＋新建后任何一次 refresh 都把表单覆盖回去）
  const newModeRef = useRef(false);
  const setActiveCase = (c: CaseSummary | null) => {
    newModeRef.current = false; // 任何显式选择都退出新建模式
    setActiveCaseRaw(c);
  };
  const startNewCase = () => {
    newModeRef.current = true;
    setActiveCaseRaw(null);
  };

  const refresh = () => {
    api.listCases().then((cs) => {
      setCases(cs);
      // activeCase 同步到最新状态（运行结束后状态会变），选中不丢；
      // 新建模式下不自动补选
      setActiveCaseRaw((cur) => {
        if (newModeRef.current) return null;
        return cur ? (cs.find((c) => c.id === cur.id) ?? cur) : (cs[0] ?? null);
      });
    });
    api
      .health()
      .then((h) => setSolverOk(h.solver.available))
      // 静默理由：顶栏 chip 已显示「探测中…」，与探测失败对用户界面等价
      .catch(() => setSolverOk(null));
  };

  useEffect(refresh, [location.pathname]);

  useEffect(() => {
    if (newModeRef.current) return;
    if (!activeCase && cases.length > 0) setActiveCaseRaw(cases[0]);
    if (activeCase && !cases.find((c) => c.id === activeCase.id)) {
      setActiveCaseRaw(cases[0] ?? null);
    }
  }, [cases]);

  const running = cases.find((c) => c.status === "running");

  return (
    <CaseContext.Provider value={{ cases, activeCase, setActiveCase, startNewCase, newModeRef, refresh }}>
      {/* 全局反馈层：toast 与确认对话框挂在路由之外，任何页面都能拿到 */}
      <FeedbackProvider>
      <div className="flex h-full flex-col bg-canvas">
        {/* ── TopBar ─────────────────────────────────────────── */}
        <header className="glass flex h-14 shrink-0 items-center justify-between border-b border-hairline px-5">
          <div className="flex items-center gap-3">
            <BrandMark />
            <span className="text-gradient text-[15px] font-bold tracking-tight">LBM Console</span>
            <div className="h-5 w-px bg-divider" />
            <select
              aria-label={t("选择算例")}
              className="h-8 rounded-chip border border-hairline bg-surface px-2 font-mono text-xs text-ink-mute outline-none focus-visible:ring-2 focus-visible:ring-primary/70 transition hover:border-primary/50"
              value={activeCase?.id ?? ""}
              onChange={(e) => setActiveCase(cases.find((c) => c.id === e.target.value) ?? null)}
            >
              <option value="">{t("新建算例")}</option>
              {cases.map((c) => (
                <option key={c.id} value={c.id}>
                  {c.name}
                </option>
              ))}
            </select>
          </div>
          <div className="flex items-center gap-2.5">
            <Chip tone={solverOk ? "success" : solverOk === false ? "warn" : "neutral"} dot>
              {solverOk ? t("求解器已连接") : solverOk === false ? t("求解器离线 · 降级模式") : t("探测中…")}
            </Chip>
            {running && (
              <Chip tone="success" dot>
                {t("运行中")} · {running.name}
              </Chip>
            )}
            {running ? (
              <Button kind="ghost" onClick={() => navigate("/monitor")}>
                {t("查看进度")}
              </Button>
            ) : (
              activeCase && (
                <Button kind="primary" onClick={() => navigate("/monitor")}>
                  {t("启动仿真")}
                </Button>
              )
            )}
            <ThemeToggle />
            <LangSelect />
          </div>
        </header>

        {/* ── SecNav ─────────────────────────────────────────── */}
        <nav className="flex h-11 shrink-0 items-end gap-0 bg-surface-2 px-5">
          {TABS.map((tab) => (
            <NavLink
              key={tab.to}
              to={tab.to}
              end={tab.to === "/"}
              className={({ isActive }) =>
                `flex h-full flex-col items-center justify-end gap-1 whitespace-nowrap px-4 pb-1.5 text-[13px] transition ${
                  isActive ? "font-semibold text-ink" : "text-ink-mute hover:text-ink"
                }`
              }
            >
              {({ isActive }) => (
                <>
                  {t(tab.label)}
                  <span
                    className={`h-[3px] w-8 rounded-chip transition-all ${
                      isActive ? "bg-primary shadow-glow" : "bg-transparent"
                    }`}
                  />
                </>
              )}
            </NavLink>
          ))}
        </nav>
        <div className="hairline shrink-0" />

        {/* ── Body ───────────────────────────────────────────── */}
        <main className="min-h-0 flex-1 overflow-hidden">
          {/* 单页渲染异常不再带崩整棵树：边界内降级，顶栏/栏目切换仍可用 */}
          <ErrorBoundary>
            <Outlet />
          </ErrorBoundary>
        </main>

        {/* ── StatusBar ──────────────────────────────────────── */}
        <footer className="flex h-7 shrink-0 items-center justify-between border-t border-hairline bg-statusbar px-5 font-mono text-[11px] text-ink-dim">
          <div className="flex items-center gap-5">
            {activeCase ? (
              <>
                <span>{activeCase.dimension}D</span>
                <span>{activeCase.streaming.toUpperCase()} / {activeCase.collision.toUpperCase()}</span>
                <span>{t("后端")} {activeCase.arch}</span>
                <span>{t("{n} 步", { n: activeCase.steps.toLocaleString() })}</span>
              </>
            ) : (
              <span>{t("未选择算例")}</span>
            )}
          </div>
          <div className="flex items-center gap-5">
            <span>{solverOk ? t("bridge：进程内 + 子进程") : t("bridge：离线")}</span>
            <span className="text-ink-mute">LBM Console v{APP_VERSION}</span>
          </div>
        </footer>
      </div>
      </FeedbackProvider>
    </CaseContext.Provider>
  );
}

/** 自定义品牌标识：晶格 + 粒子，呼应 LBM「格子玻尔兹曼」的晶格基因。 */
function BrandMark() {
  return (
    <div className="relative flex h-7 w-7 items-center justify-center">
      <svg width="28" height="28" viewBox="0 0 28 28" fill="none" className="drop-shadow-[0_0_8px_rgb(var(--primary)/0.5)]">
        <defs>
          <linearGradient id="brand-grad" x1="0" y1="0" x2="28" y2="28">
            <stop offset="0%" stopColor="rgb(var(--primary))" />
            <stop offset="100%" stopColor="rgb(var(--data-cyan))" />
          </linearGradient>
        </defs>
        {/* 晶格连线 */}
        <g stroke="url(#brand-grad)" strokeWidth="1" opacity="0.35">
          <line x1="6" y1="6" x2="14" y2="6" />
          <line x1="14" y1="6" x2="22" y2="6" />
          <line x1="6" y1="14" x2="14" y2="14" />
          <line x1="14" y1="14" x2="22" y2="14" />
          <line x1="6" y1="22" x2="14" y2="22" />
          <line x1="14" y1="22" x2="22" y2="22" />
          <line x1="6" y1="6" x2="6" y2="14" />
          <line x1="6" y1="14" x2="6" y2="22" />
          <line x1="14" y1="6" x2="14" y2="14" />
          <line x1="14" y1="14" x2="14" y2="22" />
          <line x1="22" y1="6" x2="22" y2="14" />
          <line x1="22" y1="14" x2="22" y2="22" />
        </g>
        {/* 晶格粒子 */}
        <g fill="url(#brand-grad)">
          <circle cx="6" cy="6" r="2" opacity="0.5" />
          <circle cx="22" cy="6" r="2" opacity="0.5" />
          <circle cx="6" cy="22" r="2" opacity="0.5" />
          <circle cx="22" cy="22" r="2" opacity="0.5" />
          <circle cx="14" cy="14" r="3.5" />
        </g>
      </svg>
    </div>
  );
}

/** 主题切换按钮：日 / 月图标平滑过渡。 */
function ThemeToggle() {
  const theme = useTheme();
  const isDark = theme === "dark";
  return (
    <button
      onClick={toggleTheme}
      title={isDark ? t("切换到浅色") : t("切换到深色")}
      aria-label={isDark ? t("切换到浅色") : t("切换到深色")}
      className="flex h-8 w-8 items-center justify-center rounded-chip border border-hairline bg-surface text-ink-mute transition hover:border-primary/50 hover:text-ink"
    >
      {/* 月亮（深色模式显示）→ 切换后变太阳 */}
      <svg width="16" height="16" viewBox="0 0 24 24" fill="none" className="transition-transform duration-500">
        {isDark ? (
          <path
            d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z"
            fill="currentColor"
            opacity="0.9"
          />
        ) : (
          <>
            <circle cx="12" cy="12" r="4.5" fill="currentColor" />
            <g stroke="currentColor" strokeWidth="2" strokeLinecap="round">
              <line x1="12" y1="2.5" x2="12" y2="5" />
              <line x1="12" y1="19" x2="12" y2="21.5" />
              <line x1="2.5" y1="12" x2="5" y2="12" />
              <line x1="19" y1="12" x2="21.5" y2="12" />
              <line x1="5.2" y1="5.2" x2="7" y2="7" />
              <line x1="17" y1="17" x2="18.8" y2="18.8" />
              <line x1="5.2" y1="18.8" x2="7" y2="17" />
              <line x1="17" y1="7" x2="18.8" y2="5.2" />
            </g>
          </>
        )}
      </svg>
    </button>
  );
}

/** 中/英切换：语言持久化在 localStorage。 */
function LangSelect() {
  const lang = useLang();
  return (
    <select
      aria-label={t("界面语言")}
      className="h-8 rounded-chip border border-hairline bg-surface px-2 text-xs text-ink-mute outline-none focus-visible:ring-2 focus-visible:ring-primary/70 transition hover:border-primary/50"
      value={lang}
      onChange={(e) => setLang(e.target.value as ReturnType<typeof useLang>)}
    >
      {LANGUAGES.map((l) => (
        <option key={l.code} value={l.code}>
          {l.native}
        </option>
      ))}
    </select>
  );
}
