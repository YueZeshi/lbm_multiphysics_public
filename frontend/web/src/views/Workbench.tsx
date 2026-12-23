/** 后处理工作台: field tree · 3D viewport · color/slice/stats/diagnostics · timeline.
 *
 *  大文件拆分解 (P1-10 / R18, 2026-10-24)：本文件只保留状态、副作用与事件处理，
 *  三段展示 UI 抽到 workbench/ 子目录（FieldTree / Toolbar / Timeline / RightPanel）。
 *  纯机械拆分——没有任何行为变更，仅把 JSX 块搬进带 props 的子组件。 */
import { useEffect, useMemo, useRef, useState } from "react";
import { api } from "../lib/api";
import { t } from "../lib/i18n";
import { useCases } from "../lib/caseContext";
import type { FieldDescriptor, FrameInfo } from "../lib/types";
import { useToast } from "../components/ui/feedback";
import { SliceViewport, type SliceHandle } from "../viewer/SliceViewport";
import { fmt } from "../lib/fmt";
import { FieldTree } from "./workbench/FieldTree";
import { Toolbar } from "./workbench/Toolbar";
import { Timeline } from "./workbench/Timeline";
import { RightPanel } from "./workbench/RightPanel";

export function Workbench() {
  // 反馈统一走全局 toast（components/ui/feedback）
  const toast = useToast();
  const { activeCase } = useCases();
  const [fields, setFields] = useState<FieldDescriptor[]>([]);
  const [frames, setFrames] = useState<FrameInfo[]>([]);
  const [activeField, setActiveField] = useState<string>("umag");
  /** 相机视角（度）：初始斜上方 45/45——视图切面沿该视线法向构建 */
  const [cam, setCam] = useState({ theta: 45, phi: 45 });
  /** 布局：左右面板可折叠，场图获得全部宽度 */
  const [leftOpen, setLeftOpen] = useState(true);
  const [rightOpen, setRightOpen] = useState(true);
  const [fsOn, setFsOn] = useState(false);
  const fieldWrapRef = useRef<HTMLDivElement>(null);
  useEffect(() => {
    const onFs = () => setFsOn(!!document.fullscreenElement);
    document.addEventListener("fullscreenchange", onFs);
    return () => document.removeEventListener("fullscreenchange", onFs);
  }, []);
  const [mode, setMode] = useState<string>("slice");
  const [frameIdx, setFrameIdx] = useState(0);
  const [slicePos, setSlicePos] = useState(0.5);
  const [axis, setAxis] = useState<"x" | "y" | "z" | "view">("y");
  const [stats, setStats] = useState<Record<string, number | boolean | undefined>>({});
  const [cmap, setCmap] = useState<{ name: string; stops: string[] }>({ name: "inferno", stops: [] });
  const [iso, setIso] = useState(true);
  const [playing, setPlaying] = useState(false);
  const [exporting, setExporting] = useState(false);
  const [sliceMeta, setSliceMeta] = useState<{ range: [number, number]; unit: string } | null>(null);
  const [follow, setFollow] = useState(false);
  const [showGrid, setShowGrid] = useState(false);
  const viewportRef = useRef<SliceHandle>(null);
  const lastStepRef = useRef(-1);

  // 时间轴播放：循环推进帧号，无帧时自动停
  useEffect(() => {
    if (!playing || frames.length < 2) return;
    const t = setInterval(() => {
      if (document.hidden) return; // 标签页不可见时不推进动画
      setFrameIdx((i) => (i + 1) % frames.length);
    }, 400);
    return () => clearInterval(t);
  }, [playing, frames.length]);

  // 跟随最新帧：运行中每 2s 轮询帧索引，出现新帧即跳到最后。
  // 键盘帧切换：A/← 上一帧，D/→ 下一帧（输入框聚焦时不劫持）
  useEffect(() => {
    if (!frames.length) return;
    const onKey = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement)?.tagName;
      if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
      const k = e.key.toLowerCase();
      if (k === "a" || k === "arrowleft") {
        setFrameIdx((i) => Math.max(0, i - 1));
        e.preventDefault();
      } else if (k === "d" || k === "arrowright") {
        setFrameIdx((i) => Math.min(frames.length - 1, i + 1));
        e.preventDefault();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [frames.length]);

  // 标签页不可见时暂停轮询与播放（看不到就不渲染/请求），切回立即恢复。
  useEffect(() => {
    if (!follow || !activeCase) return;
    let paused = document.hidden;
    const tick = () => {
      if (document.hidden) {
        paused = true;
        return;
      }
      api
        .frames(activeCase.id)
        .then((r) => {
          if (paused) {
            paused = false;
            lastStepRef.current = -1; // 不可见期间积压的帧直接视为新帧
          }
          const last = r.frames.length ? r.frames[r.frames.length - 1].step : -1;
          if (last !== lastStepRef.current) {
            lastStepRef.current = last;
            setFrames(r.frames);
            setFrameIdx(Math.max(0, r.frames.length - 1));
          }
        })
        // 静默理由：2s 后自动重试，弹 toast 会每 2 秒刷一次屏
        .catch((e) => console.warn("[Workbench] 帧轮询失败，2s 后重试", e));
    };
    const t = setInterval(tick, 2000);
    const onVis = () => {
      if (!document.hidden) tick();
    };
    document.addEventListener("visibilitychange", onVis);
    return () => {
      clearInterval(t);
      document.removeEventListener("visibilitychange", onVis);
    };
  }, [follow, activeCase?.id]); // eslint-disable-line react-hooks/exhaustive-deps

  const download = (url: string, name: string) => {
    const a = document.createElement("a");
    a.href = url;
    a.download = name;
    // Safari（尤其 iOS）对不在文档流里的 <a> 不响应 click()：先插入、再点、完事移除
    document.body.appendChild(a);
    a.click();
    a.remove();
    // 立即 revoke 会让 Firefox 取消尚未开始的下载；延迟回收，给浏览器留出抓取时间
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  };

  const exportPng = (name: string) => {
    const url = viewportRef.current?.toDataURL();
    if (!url) {
      toast(t("画布尚未就绪，暂时无法导出 PNG。"), "warn");
      return;
    }
    download(url, name);
  };

  /** 当前切片导出 CSV（物理坐标 + 场值）。 */
  const exportSliceCsv = () => {
    const csv = viewportRef.current?.getCsv();
    if (!csv || !frame) {
      toast(t("暂无切片数据可导出：等待帧数据加载完成后再试。"), "warn");
      return;
    }
    const blob = new Blob([csv], { type: "text/csv;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    // revoke 交给 download() 延迟执行（立即回收会取消 Firefox 的下载）
    download(url, `${activeCase?.name ?? "case"}_${activeField}_${axis}${Math.round(slicePos * 100)}_step${frame.step}.csv`);
  };

  /** 逐帧推进并抓取画布 —— 序列导出。 */
  const exportSequence = async () => {
    if (!frames.length) return;
    setExporting(true);
    try {
      for (let i = 0; i < frames.length; i++) {
        setFrameIdx(i);
        // 等 React 提交并重绘后再抓帧（两帧 rAF + 一点余量）
        await new Promise<void>((r) => requestAnimationFrame(() => requestAnimationFrame(() => r())));
        const url = viewportRef.current?.toDataURL();
        if (url) download(url, `${activeCase?.name ?? "case"}_${activeField}_step${frames[i].step}.png`);
      }
    } finally {
      setExporting(false);
    }
  };

  const resetView = () => {
    if (activeCase?.dimension === 2) {
      setIso(false);
      setAxis("z");
    } else {
      setIso(true);
      setAxis("y");
    }
    setSlicePos(0.5);
    setMode("slice");
    viewportRef.current?.resetView();
  };

  const toggleFullscreen = () => {
    if (document.fullscreenElement) {
      document.exitFullscreen().catch((e) => console.warn("[Workbench] 退出全屏失败", e));
    } else {
      fieldWrapRef.current?.requestFullscreen().catch((e) => console.warn("[Workbench] 进入全屏失败", e));
    }
  };

  const handleExportPng = () =>
    exportPng(`${activeCase?.name ?? "case"}_${activeField}_step${frame?.step ?? 0}.png`);

  const onPickColormap = (name: string) =>
    api.colormap(name).then(setCmap).catch((e) => console.warn("[Workbench] 调色板切换失败", e));

  useEffect(() => {
    if (!activeCase) return;
    api
      .fieldCatalogue(activeCase.id)
      .then(setFields)
      .catch((e) => {
        setFields([]);
        toast(t("物理场目录加载失败：{msg}", { msg: String(e?.message ?? e) }), "error");
      });
    api
      .frames(activeCase.id)
      .then((r) => {
        lastStepRef.current = r.frames.length ? r.frames[r.frames.length - 1].step : -1;
        setFrames(r.frames);
        setFrameIdx(Math.max(0, r.frames.length - 1));
      })
      .catch((e) => {
        setFrames([]);
        toast(t("输出帧列表加载失败：{msg}", { msg: String(e?.message ?? e) }), "error");
      });
    // 静默理由：统计卡片自带「暂无运行数据」占位，失败与未运行对用户界面等价
    api.caseStats(activeCase.id).then(setStats).catch(() => setStats({}));
    // 静默理由：色标取不到时 buildLut 回落到内置蓝红渐变，画面仍可用
    api.colormap("inferno").then(setCmap).catch((e) => console.warn("[Workbench] 调色板预取失败", e));
    setSliceMeta(null);
    // 默认正视平铺（伪 2.5D 斜切只是可选开关）：投影贴图干净、拖拽跟手
    setIso(false);
    if (activeCase.dimension === 2) {
      setAxis("z");
    }
  }, [activeCase?.id]); // eslint-disable-line react-hooks/exhaustive-deps

  const groups = useMemo(() => {
    const g = new Map<string, FieldDescriptor[]>();
    for (const f of fields) {
      if (!f.enabled) continue; // 未启用的模块/帧里不存在的场：直接隐藏
      if (!g.has(f.group)) g.set(f.group, []);
      g.get(f.group)!.push(f);
    }
    return [...g.entries()].filter(([, items]) => items.length > 0);
  }, [fields]);

  // 当前选中字段被隐藏（如切换算例后）时，回退到第一个可用字段
  useEffect(() => {
    if (fields.length && !fields.some((f) => f.key === activeField && f.enabled)) {
      const first = fields.find((f) => f.enabled);
      if (first) setActiveField(first.key);
    }
  }, [fields, activeField]);

  const axisOptions = useMemo(
    () =>
      activeCase?.dimension === 2
        ? [{ value: "z", label: "Z" }]
        : [
            { value: "x", label: "X" },
            { value: "y", label: "Y" },
            { value: "z", label: "Z" },
            { value: "view", label: t("视图") },
          ],
    [activeCase?.dimension],
  );

  const frame = frames[frameIdx];

  if (!activeCase) {
    return (
      <div className="flex h-full items-center justify-center text-ink-dim">
        {t("先在「算例」页创建一个算例，然后回到这里查看结果。")}
      </div>
    );
  }

  return (
    <div className="flex h-full">
      {leftOpen && (
        <FieldTree activeCase={activeCase} groups={groups} activeField={activeField} onSelectField={setActiveField} />
      )}

      {/* ── center: toolbar + viewport + timeline ── */}
      <section className="flex min-w-0 flex-1 flex-col">
        <Toolbar
          leftOpen={leftOpen}
          onToggleLeft={() => setLeftOpen((v) => !v)}
          mode={mode}
          onModeChange={(v) => setMode(v)}
          showGrid={showGrid}
          onToggleGrid={() => setShowGrid((v) => !v)}
          iso={iso}
          onToggleIso={() => setIso((v) => !v)}
          onResetView={resetView}
          fsOn={fsOn}
          onToggleFullscreen={toggleFullscreen}
          frame={frame}
          onExportPng={handleExportPng}
          onExportCsv={exportSliceCsv}
          rightOpen={rightOpen}
          onToggleRight={() => setRightOpen((v) => !v)}
        />
        <div
          ref={fieldWrapRef}
          className={`min-h-0 flex-1 px-5 ${fsOn ? "fixed inset-0 z-50 bg-vp-bg p-3" : ""}`}
        >
          <SliceViewport
            ref={viewportRef}
            caseId={activeCase.id}
            field={fields.find((f) => f.key === activeField)}
            frame={frame}
            axis={axis}
            slicePos={slicePos}
            colormap={cmap.stops}
            mode={mode}
            iso={iso}
            showGrid={showGrid}
            onMeta={setSliceMeta}
            onSlicePosChange={setSlicePos}
            normal={
              axis === "view"
                ? [
                    Math.cos((cam.phi * Math.PI) / 180) * Math.cos((cam.theta * Math.PI) / 180),
                    Math.cos((cam.phi * Math.PI) / 180) * Math.sin((cam.theta * Math.PI) / 180),
                    Math.sin((cam.phi * Math.PI) / 180),
                  ]
                : null
            }
            viewAngles={cam}
            onCameraChange={(theta, phi) =>
              setCam({
                theta: ((theta % 360) + 360) % 360,
                phi: Math.max(-89, Math.min(89, phi)),
              })
            }
          />
        </div>
        <Timeline
          playing={playing}
          onTogglePlay={() => setPlaying((p) => !p)}
          frameIdx={frameIdx}
          framesLength={frames.length}
          frame={frame}
          onPrev={() => setFrameIdx(Math.max(0, frameIdx - 1))}
          onNext={() => setFrameIdx(Math.min(frames.length - 1, frameIdx + 1))}
          onScrub={(i) => setFrameIdx(i)}
          follow={follow}
          onToggleFollow={() => setFollow((f) => !f)}
          exporting={exporting}
          onExportSequence={exportSequence}
        />
      </section>

      {rightOpen && (
        <RightPanel
          cmap={cmap}
          sliceMeta={sliceMeta}
          axis={axis}
          axisOptions={axisOptions}
          onAxisChange={(v) => setAxis(v as typeof axis)}
          cam={cam}
          slicePos={slicePos}
          onSlicePosChange={setSlicePos}
          stats={stats}
          onPickColormap={onPickColormap}
        />
      )}
    </div>
  );
}
