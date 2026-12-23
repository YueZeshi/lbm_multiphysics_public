/** Canvas-based slice viewer.
 *
 * Fetches the slice payload from /api/fields/{case}/slice and colours it with
 * the server-side LUT stops. Overlays (grid lines, isolines, streamlines,
 * velocity arrows) are drawn on top in the same quad transform. When the
 * endpoint fails (no output yet, unknown field) it falls back to a synthetic
 * plume so the render path stays exercisable offline.
 *
 *  Role: 数据请求 / 交互监听（缩放平移、切片拖拽、键盘可达）/ 渲染编排；
 *        整幕 canvas 绘制在 viewer/sliceRender.ts，DOM chips 在
 *        viewer/SliceOverlay.tsx。
 *  Callers: views/Workbench.tsx（ref: SliceHandle —— toDataURL/resetView/getCsv）。
 *
 *  为什么拆：原文件 719 行，混合数据请求、交互监听、整幕绘制与叠加层
 *  chips 四个关注点（甲方评审 P1-10，远超 500 行红线）。
 */
import { forwardRef, useEffect, useImperativeHandle, useMemo, useRef, useState, type KeyboardEvent } from "react";
import { api } from "../lib/api";
import { t } from "../lib/i18n";
import { useTheme } from "../lib/theme";
import type { FieldDescriptor, FrameInfo, OverlayData, SliceResponse } from "../lib/types";
import { buildLut } from "../lib/colormap";
import { buildCsv, renderSliceScene, type ViewState } from "./sliceRender";
import { SliceOverlay } from "./SliceOverlay";

interface Props {
  caseId?: string;
  field?: FieldDescriptor;
  frame?: FrameInfo;
  axis: "x" | "y" | "z" | "view"; // view = 沿相机法向的倾斜切面
  slicePos: number; // 0..1
  colormap: string[];
  mode: string; // slice | iso | stream | vector
  /** 等轴测（2.5D 斜切）开关；关闭时按正视平铺绘制。 */
  iso: boolean;
  /** 显示实际网格线（像 ParaView 的 cell 线框）。 */
  showGrid?: boolean;
  /** 上报当前切片的 range/unit/extent，供右侧色标卡片显示真实数值。 */
  /** 画布内调整切片位置（Alt+滚轮 / Shift 或中键拖拽）时回传新位置。 */
  onSlicePosChange?: (pos: number) => void;
  /** 视图模式（axis==="view"）的切片法向（单位向量）；null 走正交轴切片。 */
  normal?: [number, number, number] | null;
  /** 相机角度（度），用于视图模式显示 */
  viewAngles?: { theta: number; phi: number };
  /** Ctrl+拖拽旋转相机时回传（度） */
  onCameraChange?: (theta: number, phi: number) => void;
  onMeta?: (meta: { range: [number, number]; unit: string; extent: SliceResponse["extent"] } | null) => void;
}

/** 供父组件调用的画布句柄（导出 PNG / CSV / 重置视图）。 */
export interface SliceHandle {
  toDataURL(): string | null;
  resetView(): void;
  /** 当前真实切片的 CSV 文本（含元信息头与物理坐标），无数据时为 null。 */
  getCsv(): string | null;
}

export const SliceViewport = forwardRef<SliceHandle, Props>(function SliceViewport(
  { caseId, field, frame, axis, slicePos, colormap, mode, iso, showGrid, onMeta, onSlicePosChange, normal, viewAngles, onCameraChange },
  ref,
) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const metaCb = useRef(onMeta);
  metaCb.current = onMeta;
  const slicePosCb = useRef(onSlicePosChange);
  slicePosCb.current = onSlicePosChange;
  const camCb = useRef(onCameraChange);
  camCb.current = onCameraChange;
  const lut = useMemo(() => buildLut(colormap), [colormap]);
  const [slice, setSlice] = useState<SliceResponse | null>(null);
  const [overlay, setOverlay] = useState<OverlayData | null>(null);
  const [loading, setLoading] = useState(false);
  const theme = useTheme(); // 主题变化时触发 canvas 重绘
  const [view, setView] = useState<ViewState>({ zoom: 1, panX: 0, panY: 0 });
  // 画布背衬尺寸随容器/全屏自适应（×dpr 保证清晰），变化时触发重绘
  const [size, setSize] = useState({ w: 992, h: 620 });
  const canvasRef2 = useRef<HTMLCanvasElement | null>(null);
  const posQ = Math.round(slicePos * 100) / 100;
  const slicePosRef = useRef(slicePos);
  slicePosRef.current = slicePos;
  const normalRef = useRef<[number, number, number] | null | undefined>(normal);
  normalRef.current = normal;
  // 稳定字符串键：内联数组每次渲染都是新引用，直接进 effect 依赖会导致重发请求
  const normalKey = normal ? normal.map((x) => x.toFixed(4)).join(",") : null;
  const viewAnglesRef = useRef(viewAngles);
  const camRotate = useRef<{ x: number; y: number } | null>(null);
  const needsOverlay = mode === "iso" || mode === "stream" || mode === "vector";

  // ResizeObserver：全屏/窗口缩放时背衬尺寸跟随 CSS 尺寸（×dpr），重绘由渲染 effect 依赖承担
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || typeof ResizeObserver === "undefined") return;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const ro = new ResizeObserver((entries) => {
      for (const entry of entries) {
        const { width, height } = entry.contentRect;
        if (width > 0 && height > 0) {
          setSize({ w: Math.round(width * dpr), h: Math.round(height * dpr) });
        }
      }
    });
    ro.observe(canvas);
    return () => ro.disconnect();
  }, []);

  // 切片位置交互：Alt+滚轮 / 中键拖拽 / 按住 Shift 拖拽 —— 每格 delta 即
  // 1% 位置（防抖由父层 fetch 取消逻辑承担），拖拽方向与物理轴一致：向下
  // 拖 = 增大（画布上低处 = 轴低端的垂直轴随切片面平移）
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || !onSlicePosChange) return;
    let sliceDragging = false;
    const onWheel = (e: WheelEvent) => {
      if (!e.altKey) return;
      e.preventDefault();
      e.stopPropagation();
      const step = Math.sign(e.deltaY) * 0.01;
      slicePosCb.current?.(Math.min(1, Math.max(0, slicePosRef.current + step)));
    };
    const onDown = (e: MouseEvent) => {
      if (e.button === 1 || (e.button === 0 && e.shiftKey)) {
        // 同一 canvas 上还有平移监听器：stopPropagation 挡不住同元素的
        // 其它监听器，必须 stopImmediatePropagation 才不会同时平移
        e.preventDefault();
        e.stopImmediatePropagation();
        sliceDragging = true;
      }
    };
    const onMove = (e: MouseEvent) => {
      if (!sliceDragging) return;
      e.stopImmediatePropagation(); // 切片拖拽期间不让平移监听器响应
      slicePosCb.current?.(Math.min(1, Math.max(0, slicePosRef.current + e.movementY * 0.003)));
    };
    const onUp = () => {
      sliceDragging = false;
    };
    canvas.addEventListener("wheel", onWheel, { passive: false });
    canvas.addEventListener("mousedown", onDown);
    window.addEventListener("mousemove", onMove);
    window.addEventListener("mouseup", onUp);
    return () => {
      canvas.removeEventListener("wheel", onWheel);
      canvas.removeEventListener("mousedown", onDown);
      window.removeEventListener("mousemove", onMove);
      window.removeEventListener("mouseup", onUp);
    };
  }, [onSlicePosChange]);

  // CAE 风格交互：滚轮以光标为中心缩放，左键拖拽平移
  useEffect(() => {
    canvasRef2.current = canvasRef.current;
    const canvas = canvasRef.current;
    if (!canvas) return;
    const toCanvas = (cx: number, cy: number) => {
      const r = canvas.getBoundingClientRect();
      return [((cx - r.left) * canvas.width) / r.width, ((cy - r.top) * canvas.height) / r.height];
    };
    const onWheel = (e: WheelEvent) => {
      if (e.altKey) return; // Alt+滚轮留给切片位置调整
      e.preventDefault();
      const [mx, my] = toCanvas(e.clientX, e.clientY);
      setView((vw) => {
        const factor = e.deltaY < 0 ? 1.15 : 1 / 1.15;
        const z2 = Math.min(30, Math.max(0.4, vw.zoom * factor));
        const W = canvas.width;
        const H = canvas.height;
        const cx = W / 2 + vw.panX;
        const cy = H / 2 + vw.panY;
        const ux = (mx - cx) / vw.zoom;
        const uy = (my - cy) / vw.zoom;
        // 光标下的场点在缩放后保持原位
        return { zoom: z2, panX: mx - ux * z2 - W / 2, panY: my - uy * z2 - H / 2 };
      });
    };
    let dragging = false;
    let lx = 0;
    let ly = 0;
    const onDown = (e: MouseEvent) => {
      if (e.button !== 0) return;
      dragging = true;
      if (e.ctrlKey || e.metaKey) {
        camRotate.current = { x: e.clientX, y: e.clientY };
        canvas.style.cursor = "move";
        return;
      }
      [lx, ly] = toCanvas(e.clientX, e.clientY);
      canvas.style.cursor = "grabbing";
    };
    const onMove = (e: MouseEvent) => {
      if (camRotate.current) {
        const dx = e.clientX - camRotate.current.x;
        const dy = e.clientY - camRotate.current.y;
        camRotate.current = { x: e.clientX, y: e.clientY };
        camCb.current?.(
          (viewAnglesRef.current?.theta ?? 45) + dx * 0.5,
          (viewAnglesRef.current?.phi ?? 45) - dy * 0.5,
        );
        return;
      }
      if (!dragging) return;
      const [mx, my] = toCanvas(e.clientX, e.clientY);
      setView((vw) => ({ ...vw, panX: vw.panX + (mx - lx), panY: vw.panY + (my - ly) }));
      lx = mx;
      ly = my;
    };
    const onUp = () => {
      dragging = false;
      camRotate.current = null;
      canvas.style.cursor = "grab";
    };
    canvas.addEventListener("wheel", onWheel, { passive: false });
    canvas.addEventListener("mousedown", onDown);
    window.addEventListener("mousemove", onMove);
    window.addEventListener("mouseup", onUp);
    canvas.style.cursor = "grab";
    return () => {
      canvas.removeEventListener("wheel", onWheel);
      canvas.removeEventListener("mousedown", onDown);
      window.removeEventListener("mousemove", onMove);
      window.removeEventListener("mouseup", onUp);
    };
  }, []);

  // 真实切片请求：field/frame/axis/pos/法向变化即刷新；失败回落合成场
  useEffect(() => {
    if (!caseId || !field) {
      setSlice(null);
      setOverlay(null);
      metaCb.current?.(null);
      return;
    }
    const ctrl = new AbortController();
    setLoading(true);
    // 200ms 防抖：旋转/拖拽时的连发参数合并为最后一次请求
    const timer = setTimeout(() => {
    const normal = normalRef.current;
    const params = {
      field: field.key,
      axis: normal ? "view" : axis,
      pos: posQ,
      step: frame?.step,
      ...(normal ? { normal: normal.map((x) => x.toFixed(4)).join(",") } : {}),
    };
    const jobs: Promise<unknown>[] = [api.slice(caseId, params)];
    // 每种模式只取自己需要的叠加层（iso→等值线；stream→流线；vector→箭头）
    const kind = mode === "iso" ? "iso" : mode === "stream" ? "stream" : "vector";
    if (needsOverlay) jobs.push(api.overlay(caseId, { ...params, kind }));
    Promise.all(jobs)
      .then(([s, ov]) => {
        if (ctrl.signal.aborted) return;
        const sr = s as SliceResponse;
        setSlice(sr);
        setOverlay((ov as OverlayData | undefined) ?? null);
        setLoading(false);
        metaCb.current?.({ range: sr.range, unit: sr.unit, extent: sr.extent });
      })
      .catch(() => {
        if (ctrl.signal.aborted) return;
        setSlice(null);
        setOverlay(null);
        setLoading(false);
        metaCb.current?.(null);
      });
    }, 200);
    return () => {
      clearTimeout(timer);
      ctrl.abort();
    };
  }, [caseId, field?.key, frame?.step, axis, posQ, needsOverlay, mode, normalKey]); // eslint-disable-line react-hooks/exhaustive-deps

  useImperativeHandle(
    ref,
    () => ({
      toDataURL: () => canvasRef.current?.toDataURL("image/png") ?? null,
      resetView: () => setView({ zoom: 1, panX: 0, panY: 0 }),
      getCsv: () => buildCsv(slice, caseId),
    }),
    [slice, caseId],
  );

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    renderSliceScene(canvas, {
      slice,
      overlay,
      mode,
      iso,
      showGrid,
      view,
      lut,
      frame,
      posQ,
      axis,
      normal: normalRef.current,
    });
  }, [lut, slice, overlay, mode, iso, showGrid, frame?.step, posQ, view, theme, size, normalKey]);

  const sliceAxis = slice?.axis ?? axis;
  const slicePct = slice ? Math.round(slice.pos * 100) : Math.round(slicePos * 100);
  const modeLabel = mode === "iso" ? t("等值线") : mode === "stream" ? t("流线") : mode === "vector" ? t("矢量") : null;

  /** 画布可访问描述：场 / 切片轴 / 位置 / 帧 —— 纯 canvas 对读屏用户是黑盒，
   *  role="img" + 动态 aria-label 把画面内容说出来。 */
  const viewportAria = [
    t("后处理视口"),
    field ? t("场：{field}", { field: field.label }) : t("未选择场"),
    t("切片轴 {axis}，位置 {pct}%", { axis: sliceAxis.toUpperCase(), pct: slicePct }),
    frame ? t("帧 step {n}", { n: frame.step.toLocaleString() }) : t("无输出帧"),
    onSlicePosChange ? t("按 ←/→ 或 +/- 调整切片位置") : null,
  ]
    .filter(Boolean)
    .join("，");

  /** 键盘可达：聚焦画布后 ←/→（或 +/-）以 1% 步进调整切片位置。
   *  位置是父组件 state，这里只通过 onSlicePosChange 回传，不私藏副本。
   *  stopPropagation 是必须的：Workbench 挂了全局 A/D/←/→ 切帧监听，
   *  不拦住的话聚焦画布按 ← 会一边切帧一边移切片——画布聚焦时方向键归切片管。 */
  const onCanvasKey = (e: KeyboardEvent<HTMLCanvasElement>) => {
    if (!onSlicePosChange) return;
    const k = e.key;
    const step = k === "ArrowLeft" || k === "-" || k === "_" ? -0.01 : k === "ArrowRight" || k === "+" || k === "=" ? 0.01 : 0;
    if (!step) return;
    e.preventDefault();
    e.stopPropagation();
    onSlicePosChange(Math.min(1, Math.max(0, slicePosRef.current + step)));
  };

  return (
    <div className="relative h-full w-full overflow-hidden rounded-card bg-surface-deep">
      <canvas
        ref={canvasRef}
        width={size.w}
        height={size.h}
        className="h-full w-full object-contain focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-primary"
        tabIndex={0}
        role="img"
        aria-label={viewportAria}
        onKeyDown={onCanvasKey}
      />
      <SliceOverlay
        field={field}
        sliceAxis={sliceAxis}
        slicePct={slicePct}
        frame={frame}
        slice={slice}
        loading={loading}
        modeLabel={modeLabel}
        showGrid={showGrid}
      />
    </div>
  );
});
