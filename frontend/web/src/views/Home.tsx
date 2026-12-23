/** 首页（第 7 栏）：六站总览 + 入口。
 *
 *  设计稿：docs/design/console/console-home-v2-dark.png
 *  （Ardot: https://ardot.tencent.com/file/727989201412612，根节点 2:1）
 *
 *  信息架构铁律 —— 页面上每一块都必须能追到真实数据源，且不重复下游功能：
 *    · 算例列表 / 运行中计数 / 数值格式 → CaseContext（GET /cases）
 *    · 求解器在线状态                   → GET /health
 *    · 当前工作区                       → GET /system/workspaces
 *    · Taichi / 计算设备                → GET /system/info
 *  控制台没有时序数据，所以这里不画趋势或累计曲线（那属于「曲线」页）。
 */
import { useEffect, useState } from "react";
import { useNavigate } from "react-router-dom";
import { api } from "../lib/api";
import { t } from "../lib/i18n";
import { MONO_FONT } from "../lib/fonts";
import { useCases } from "../lib/caseContext";
import { Button, Card, Chip, Stat } from "../components/ui/primitives";
import { Icon } from "../components/ui/icons";
import type { RunStatus, SystemInfo } from "../lib/types";
import { APP_VERSION } from "../lib/version";

/** 六站 —— 标题必须与 App.tsx 的 TABS 逐字同名同序（与顶部栏目一一对应）。
 *  中文是 i18n 的键，只在渲染处 t()；声明处不得调用 t()（否则切语言不更新）。 */
const STATIONS = [
  {
    to: "/setup",
    label: "算例",
    keywords: ["维度 · 计算域 · 几何装配", "边界条件 · 物理模块", "2D / 3D / 轴对称 · STL 导入"],
  },
  {
    to: "/sampling-setup",
    label: "采样",
    keywords: ["采样项 · 全局设置", "场表达式 · 采样间隔", "运行前定义落盘量与间隔"],
  },
  {
    to: "/monitor",
    label: "监控",
    keywords: ["实时日志 · 资源占用", "控制 · 运行列表 · 诊断", "WebSocket 推送 · 步数 / MLUPS"],
  },
  {
    to: "/workbench",
    label: "后处理",
    keywords: ["切片 · 色标 · 统计", "稳定性诊断", "逐帧切片 · 导出图像与统计"],
  },
  {
    to: "/sampling",
    label: "曲线",
    keywords: ["采样曲线 · 多序列对比", "原始数据 CSV", "时序对比 · 原始数据下载"],
  },
  {
    to: "/docs",
    label: "文档",
    keywords: ["本页目录 · 全文检索", "与仓库 docs/ 同源", "内置用户指南 · 应用内阅读"],
  },
];

/** 运行状态 → 文案键 + chip 色调。文案键全部复用 i18n 既有条目，不新增。 */
const STATUS: Record<RunStatus, { label: string; tone: "neutral" | "active" | "success" | "warn" | "danger" }> = {
  idle: { label: "未启动", tone: "neutral" },
  starting: { label: "启动中", tone: "active" },
  running: { label: "运行中", tone: "success" },
  paused: { label: "已暂停", tone: "warn" },
  finished: { label: "已完成", tone: "success" },
  failed: { label: "运行失败", tone: "danger" },
  killed: { label: "已终止", tone: "warn" },
};

/** 快速开始 —— 与 Setup.tsx 的 CYLINDER_2D / CYLINDER_3D 一一对应（内置模板只有这两个）。 */
const TEMPLATES = [
  { label: "2D 圆柱", spec: "160×80 · Re≈80", hint: "160×80 · Re≈80 圆柱绕流（涡脱落区）" },
  { label: "3D 圆柱", spec: "120×40×40", hint: "120×40×40 展向圆柱" },
];

/* ── 主视觉：势流绕柱（矢量绘制，零图片资源，随主题换色）─────────────── */

const HERO_W = 462;
const HERO_H = 258;
const HERO_CX = 148;
const HERO_CY = 129;
/** 圆柱半径，同时是势流解里的 a —— 流线几何与画的圆严格同源。 */
const HERO_A = 30;
const HERO_OFFSETS = [-112, -84, -56, -28, 28, 56, 84, 112];

/** 流线：ψ = U·y·(1 − a²/r²) = U·y₀ ⇒ 每个 x 用牛顿迭代解 y。
 *  初值取首阶位移 y₀ + a²y₀/(x²+y₀²)，保证落在正确一侧、6 步内收敛。 */
function heroStreamline(y0: number) {
  const pts: string[] = [];
  let y = y0;
  for (let px = 0; px <= HERO_W; px += 5) {
    const x = px - HERO_CX;
    y = y0 + (HERO_A * HERO_A * y0) / Math.max(x * x + y0 * y0, 1);
    for (let k = 0; k < 6; k += 1) {
      const d = Math.max(x * x + y * y, 1);
      const f = y * (1 - (HERO_A * HERO_A) / d) - y0;
      const df = 1 - (HERO_A * HERO_A) / d + (2 * HERO_A * HERO_A * y * y) / (d * d);
      if (Math.abs(df) < 1e-9) break;
      y -= f / df;
    }
    pts.push(`${px} ${(HERO_CY + y).toFixed(2)}`);
  }
  const far = Math.abs(y0) / HERO_OFFSETS[HERO_OFFSETS.length - 1];
  return {
    d: `M${pts.join("L")}`,
    w: (1.9 - far * 1.0).toFixed(2),
    o: (0.76 - far * 0.44).toFixed(2),
  };
}

/** 模块作用域求值：几何是常量，不必每次渲染重算。 */
const HERO_LINES = HERO_OFFSETS.map(heroStreamline);
const HERO_DOTS = (() => {
  const out: { x: number; y: number }[] = [];
  for (let x = 11; x < HERO_W; x += 22) {
    for (let y = 11; y < HERO_H; y += 22) out.push({ x, y });
  }
  return out;
})();

function HeroFlow() {
  return (
    <svg viewBox={`0 0 ${HERO_W} ${HERO_H}`} className="h-auto w-full" aria-hidden="true" focusable="false">
      <defs>
        <linearGradient id="home-hero-flow" gradientUnits="userSpaceOnUse" x1="0" y1="0" x2={HERO_W} y2="0">
          <stop offset="0%" stopColor="rgb(var(--data-cyan))" />
          <stop offset="42%" stopColor="rgb(var(--primary))" />
          <stop offset="100%" stopColor="rgb(var(--data-magenta))" />
        </linearGradient>
        <radialGradient id="home-hero-glow">
          <stop offset="0%" stopColor="rgb(var(--primary))" stopOpacity="0.34" />
          <stop offset="100%" stopColor="rgb(var(--primary))" stopOpacity="0" />
        </radialGradient>
      </defs>

      <rect x="0" y="0" width={HERO_W} height={HERO_H} rx="12" fill="rgb(var(--surface-deep))" />
      <circle cx={HERO_CX} cy={HERO_CY} r="150" fill="url(#home-hero-glow)" />
      {/* 点阵底纹延迟 0.3s 淡入（审计 P2-9 #7）：先让流线立住，再补底纹，
          避免首屏一次性把所有图层拍在脸上。 */}
      <g className="animate-fade-in-late" fill="rgb(var(--lattice-dot) / 0.22)">
        {HERO_DOTS.map((p) => (
          <circle key={`${p.x}-${p.y}`} cx={p.x} cy={p.y} r="1" />
        ))}
      </g>
      <text
        x={HERO_W - 14}
        y={HERO_H - 14}
        textAnchor="end"
        fontFamily={MONO_FONT}
        fontSize="46"
        fontWeight="700"
        letterSpacing="2"
        fill="rgb(var(--ink) / 0.07)"
      >
        LBM
      </text>
      <g fill="none" stroke="url(#home-hero-flow)" strokeLinecap="round">
        {HERO_LINES.map((l, i) => (
          <path key={i} d={l.d} strokeWidth={l.w} opacity={l.o} />
        ))}
      </g>
      <circle cx={HERO_CX} cy={HERO_CY} r={HERO_A} fill="rgb(var(--surface-deep))" stroke="rgb(var(--ink) / 0.85)" strokeWidth="1.6" />
      <circle cx={HERO_CX} cy={HERO_CY} r={HERO_A - 7} fill="none" stroke="rgb(var(--ink) / 0.18)" strokeWidth="1" strokeDasharray="3 4" />
      <rect x="0.5" y="0.5" width={HERO_W - 1} height={HERO_H - 1} rx="12" fill="none" stroke="rgb(var(--hairline))" />
    </svg>
  );
}

/* ── 统计卡：左＝名称+数值竖排，右＝数据来源小字（对齐设计稿的横向版式）── */


/** 工作区路径取末段作为简称：`D:\YZS\lbm` → `lbm`。 */
function workspaceName(path: string | null): string | null {
  if (!path) return null;
  const parts = path.split(/[\\/]/).filter(Boolean);
  return parts.length ? parts[parts.length - 1] : path;
}

export function Home() {
  const navigate = useNavigate();
  const { cases, setActiveCase, startNewCase } = useCases();
  const [solverOk, setSolverOk] = useState<boolean | null>(null);
  const [sys, setSys] = useState<SystemInfo | null>(null);
  /** /system/info 要跑 GPU 探测，本机实测可能 >5s —— 分开记「探测中」与「没探到」，
   *  否则加载期间会误显示成「未检测到」。 */
  const [sysState, setSysState] = useState<"loading" | "ok" | "fail">("loading");
  const [workspace, setWorkspace] = useState<string | null>(null);

  useEffect(() => {
    // 静默理由：求解器状态卡自带「探测中…/未检测到」空态
    api.health().then((h) => setSolverOk(h.solver.available)).catch(() => setSolverOk(null));
    api
      .systemInfo()
      .then((s) => {
        setSys(s);
        setSysState("ok");
      })
      .catch(() => setSysState("fail"));
    // 静默理由：工作区只作副标题显示，取不到就显示默认值
    api.workspaces().then((w) => setWorkspace(w.active)).catch(() => setWorkspace(null));
  }, []);

  const running = cases.filter((c) => c.status === "running");
  const recent = [...cases]
    .sort((a, b) => (b.updated_at ?? "").localeCompare(a.updated_at ?? ""))
    .slice(0, 3);
  const active = cases.find((c) => c.status === "running") ?? null;

  return (
    <div className="h-full overflow-y-auto">
      <div className="mx-auto flex w-full max-w-[1440px] flex-col gap-5 px-5 py-5 sm:px-7 sm:py-6">
        {/* ── Hero ─────────────────────────────────────────── */}
        <section className="glass ring-glow relative overflow-hidden rounded-card border border-hairline px-6 py-6 lg:px-8 lg:py-7">
          <div className="flex flex-col gap-6 lg:flex-row lg:items-center">
            <div className="min-w-0 flex-1">
              <span className="inline-flex items-center gap-2 rounded-full border border-primary/40 bg-primary-soft px-3 py-1 text-[11px] text-ink">
                <span className="h-1.5 w-1.5 rounded-full bg-data-cyan" />
                <span className="font-mono font-medium">v{APP_VERSION}</span>
                <span className="text-ink-dim">·</span>
                <span className="font-medium">{t("Taichi 多物理场求解器")}</span>
              </span>
              <h1 className="mt-4 text-[26px] font-bold leading-tight tracking-tight text-ink lg:text-[34px]">
                {t("格子玻尔兹曼多物理场仿真控制台")}
              </h1>
              <p className="mt-3 max-w-[620px] text-[13px] leading-relaxed text-ink-mute">
                {t("一条流水线跑完 LBM 全流程：算例 → 采样 → 监控 → 后处理 → 曲线 → 文档，六个栏目依次对应。")}
              </p>
              <p className="mt-1.5 max-w-[620px] text-[13px] leading-relaxed text-ink-dim">
                {t("2D / 3D / 轴对称，Taichi JIT 加速，CPU 与 GPU 后端；BGK / MRT 碰撞、AB / AA / sLBM 流式可切换。")}
              </p>
              <div className="mt-5 flex flex-wrap items-center gap-2.5">
                <Button
                  kind="primary"
                  onClick={() => {
                    startNewCase();
                    navigate("/setup");
                  }}
                >
                  <Icon name="plus" size={13} strokeWidth={2.5} />
                  {t("新建算例")}
                </Button>
                <Button kind="ghost" className="border border-hairline" onClick={() => navigate("/monitor")}>
                  {t("查看运行监控")}
                </Button>
              </div>
              <div className="mt-4 flex flex-wrap items-center gap-x-4 gap-y-2 text-[11px] text-ink-dim">
                {[t("本机运行 · 数据不出机"), t("2D / 3D / 轴对称"), t("热化学 · 多孔介质 · 辐射")].map((cap) => (
                  <span key={cap} className="flex items-center gap-1.5">
                    <span className="h-1 w-1 rounded-full bg-primary" />
                    {cap}
                  </span>
                ))}
              </div>
            </div>
            <div className="w-full shrink-0 lg:w-[462px]">
              <HeroFlow />
            </div>
          </div>
        </section>

        {/* ── 工作流区头 ───────────────────────────────────── */}
        <div className="flex items-end justify-between gap-4">
          <h2 className="text-[13px] font-semibold text-ink">{t("工作流 · 六站闭环")}</h2>
          <span className="hidden text-[11px] text-ink-dim md:block">
            {t("与顶部栏目一一对应：算例 → 采样 → 监控 → 后处理 → 曲线 → 文档")}
          </span>
        </div>

        {/* ── 六站入口 ─────────────────────────────────────── */}
        <div className="grid grid-cols-2 gap-4 md:grid-cols-3 xl:grid-cols-6">
          {STATIONS.map((s, i) => (
            <button
              key={s.to}
              onClick={() => navigate(s.to)}
              className="flex min-h-[128px] flex-col justify-between rounded-card border border-hairline bg-surface-2 px-4 py-3.5 text-left shadow-card transition hover:border-primary hover:shadow-glow"
            >
              <div className="flex items-center justify-between gap-2">
                <span className="text-[15px] font-semibold text-ink">{t(s.label)}</span>
                <span className="font-mono text-[11px] font-bold text-primary">{String(i + 1).padStart(2, "0")}</span>
              </div>
              <div className="mt-2 flex flex-col gap-1">
                {s.keywords.map((k) => (
                  <span key={k} className="text-[11px] leading-[18px] text-ink-mute">
                    {t(k)}
                  </span>
                ))}
              </div>
            </button>
          ))}
        </div>

        {/* ── 统计条 ───────────────────────────────────────── */}
        <div className="grid grid-cols-2 gap-4 lg:grid-cols-4">
          <Stat layout="row"
            label={t("算例总数")}
            value={String(cases.length)}
            hint={workspaceName(workspace) ?? t("当前工作区")}
            title={workspace ?? undefined}
          />
          <Stat layout="row" label={t("运行中")} value={String(running.length)} hint={running[0]?.name ?? "—"} />
          <Stat layout="row"
            label={t("求解器")}
            value={solverOk ? t("已连接") : solverOk === false ? t("离线") : t("探测中…")}
            hint={
              sysState === "loading"
                ? t("检测中…")
                : sys
                  ? sys.taichi_installed
                    ? t("Taichi 已安装")
                    : t("Taichi 缺失")
                  : t("未检测到")
            }
            tone={solverOk === false ? "warn" : solverOk ? "cyan" : "default"}
          />
          <Stat layout="row"
            label={t("数值格式")}
            value={active ? `${active.streaming.toUpperCase()} / ${active.collision.toUpperCase()}` : "—"}
            hint={active ? t("{dim}D · 后端 {arch}", { dim: active.dimension, arch: active.arch }) : undefined}
            tone="magenta"
          />
        </div>

        {/* ── 最近算例 + 快速开始 ─────────────────────────── */}
        <div className="grid grid-cols-1 gap-4 lg:grid-cols-[minmax(0,1fr)_400px]">
          <Card
            title={t("最近算例")}
            right={<span className="text-[11px] text-ink-dim">{t("共 {n} 个", { n: cases.length })}</span>}
          >
            {recent.length === 0 ? (
              <p className="py-8 text-center text-xs text-ink-mute">{t("尚无算例 — 配置完成后点「创建并监控」。")}</p>
            ) : (
              <div className="flex flex-col">
                {recent.map((c) => {
                  const st = STATUS[c.status] ?? STATUS.idle;
                  return (
                    <button
                      key={c.id}
                      onClick={() => {
                        setActiveCase(c);
                        navigate("/setup");
                      }}
                      className="flex items-center justify-between gap-3 border-b border-hairline py-2.5 text-left transition last:border-0 hover:opacity-80"
                    >
                      <span className="truncate font-mono text-[13px] text-ink">{c.name}</span>
                      <span className="flex shrink-0 items-center gap-3">
                        <Chip tone={st.tone}>{t(st.label)}</Chip>
                        <span className="w-20 text-right font-mono text-[11px] text-ink-dim">
                          {t("{n} 步", { n: c.steps.toLocaleString() })}
                        </span>
                      </span>
                    </button>
                  );
                })}
              </div>
            )}
          </Card>

          <Card title={t("快速开始 · 内置模板")}>
            <div className="flex flex-col gap-2">
              {TEMPLATES.map((tp) => (
                <button
                  key={tp.label}
                  title={t(tp.hint)}
                  onClick={() => navigate("/setup")}
                  className="flex items-center justify-between gap-3 rounded-chip border border-hairline bg-surface px-3 py-2.5 text-left transition hover:border-primary"
                >
                  <span className="text-[13px] font-semibold text-ink">{t(tp.label)}</span>
                  <span className="font-mono text-[11px] text-ink-dim">{tp.spec}</span>
                </button>
              ))}
            </div>
            <p className="mt-3 text-[11px] leading-relaxed text-ink-dim">
              {t("模板在「算例」页一键载入，其余参数可继续调整")}
            </p>
          </Card>
        </div>
      </div>
    </div>
  );
}
