/** 切片视口的 canvas 纯绘制层（从 viewer/SliceViewport.tsx 拆出，P1-10）。
 *
 *  Role: base64 payload 解码、合成回落场、LUT 离屏场图、CAE 变换 quad
 *        （网格/等值线/流线/矢量叠加层 + 视口裁剪）、3D 轴指示、
 *        坐标范围标签、色标条，以及 CSV 导出文本构造。
 *  Callers: viewer/SliceViewport.tsx（渲染 effect 调 renderSliceScene；
 *           useImperativeHandle 的 getCsv 调 buildCsv）。
 *
 *  为什么拆：SliceViewport.tsx 单文件混合数据请求、交互监听、整幕 canvas
 *  绘制与叠加层 chips（719 行，远超 500 行红线）。本文件零 React 依赖，
 *  绘制逻辑可单独阅读/单测；变量名与原文件逐字保持一致。
 */
import { MONO_FONT, UI_FONT } from "../lib/fonts";
import { fmt } from "../lib/fmt";
import type { FrameInfo, OverlayData, SliceResponse } from "../lib/types";

export interface ViewState {
  zoom: number;
  panX: number;
  panY: number;
}

/** renderSliceScene 的全部输入（原渲染 effect 的依赖逐项对应）。 */
export interface RenderSceneOpts {
  slice: SliceResponse | null;
  overlay: OverlayData | null;
  mode: string;
  iso: boolean;
  showGrid?: boolean;
  view: ViewState;
  lut: Uint8Array;
  frame: FrameInfo | undefined;
  posQ: number;
  axis: string;
  normal: [number, number, number] | null | undefined;
}

/** base64 → float32（服务端编码为小端；x86/ARM 平台可安全直接解释）。 */
function decodePayload(b64: string): Float32Array {
  const bin = atob(b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return new Float32Array(bytes.buffer);
}

/** Synthetic plume — deterministic, field-shaped, stands in for the real slice. */
function syntheticField(nx: number, ny: number, seed: number): Float32Array {
  const out = new Float32Array(nx * ny);
  for (let j = 0; j < ny; j++) {
    for (let i = 0; i < nx; i++) {
      const x = i / nx;
      const y = j / ny;
      const d1 = Math.hypot(x - 0.62, y - 0.55);
      const d2 = Math.hypot(x - 0.35, y - 0.3);
      let v = 0.85 * Math.exp(-(d1 * d1) / 0.02) + 0.5 * Math.exp(-(d2 * d2) / 0.03);
      v += 0.15 * Math.sin(x * 9 + seed) * Math.cos(y * 7 - seed);
      out[j * nx + i] = Math.max(0, Math.min(1, v));
    }
  }
  return out;
}

/** 切片法向轴 → 两个面内轴的原始网格数（用于网格线绘制）。 */
function inPlaneDims(dims: [number, number, number], axis: string): [number, number] {
  if (axis === "x") return [dims[1], dims[2]];
  if (axis === "y") return [dims[0], dims[2]];
  return [dims[0], dims[1]];
}

/** 读取 CSS 变量的 rgb() 字符串，供 canvas 绘制色跟随主题。 */
function cssVar(name: string): string {
  return cssVarA(name, 1);
}

/** 带 alpha 的取色。
 *  为什么必须走 getComputedStyle：canvas 的 fillStyle / strokeStyle 是纯 CSS
 *  颜色解析，**不解析 var()**（没有宿主元素可继承自定义属性），写
 *  `rgb(var(--vp-bg))` 会被判为非法颜色并静默沿用上一个值 —— 于是「换主题
 *  画布不变色」这种 bug 在代码里完全看不出来。所以统一取回数值字面量再拼。
 *  变量真值见 styles/index.css（--vp-* / --axis-* / --series-* 双主题各一套）。 */
function cssVarA(name: string, alpha = 1): string {
  const v = getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  if (!v) return "";
  return alpha < 1 ? `rgb(${v} / ${alpha})` : `rgb(${v})`;
}

/** 当前真实切片的 CSV 文本（含元信息头与物理坐标），无数据时为 null。 */
export function buildCsv(slice: SliceResponse | null, caseId: string | undefined): string | null {
  if (!slice) return null;
  const fmtN = (v: number) => (isFinite(v) ? v.toExponential(6) : "0");
  const [h0, h1] = [slice.extent.min[0], slice.extent.max[0]];
  const [v0, v1] = [slice.extent.min[1], slice.extent.max[1]];
  const data = decodePayload(slice.data);
  const lines: string[] = [
    `# case=${caseId ?? "-"} field=${slice.field} axis=${slice.axis} index=${slice.index}`,
    `# step=${slice.step} time=${slice.time} unit=${slice.unit} dims=${slice.dims.join("x")}`,
    `# ${slice.extent.labels[0]} ${fmtN(h0)}..${fmtN(h1)}; ${slice.extent.labels[1]} ${fmtN(v0)}..${fmtN(v1)}`,
    slice.extent.labels.map((l) => l.replace(" ", "_")).concat("value").join(","),
  ];
  // payload 行 0 = 垂直轴高端（服务端已翻转），行坐标换算回物理 v
  for (let j = 0; j < slice.height; j++) {
    const vf = v1 - ((v1 - v0) * j) / Math.max(slice.height - 1, 1);
    for (let i = 0; i < slice.width; i++) {
      const hf = h0 + ((h1 - h0) * i) / Math.max(slice.width - 1, 1);
      lines.push(`${fmtN(hf)},${fmtN(vf)},${fmtN(data[j * slice.width + i])}`);
    }
  }
  return lines.join("\n");
}

/** 离屏场图：真实切片 payload（LUT 逐像素上色）或合成回落场。
 *  同时给出 quad 的绘制尺寸与网格线所需的面内网格数。 */
function buildFieldImage(
  slice: SliceResponse | null,
  lut: Uint8Array,
  frame: FrameInfo | undefined,
  posQ: number,
  W: number,
  H: number,
): { off: HTMLCanvasElement; qw: number; qh: number; gridDims: [number, number] | null } {
  // build the field image: real slice payload, else synthetic fallback
  let off: HTMLCanvasElement;
  let qw: number;
  let qh: number;
  let gridDims: [number, number] | null = null;
  if (slice) {
    const NX = slice.width;
    const NY = slice.height;
    const data = decodePayload(slice.data);
    const [lo, hi] = slice.range;
    off = document.createElement("canvas");
    off.width = NX;
    off.height = NY;
    const offCtx = off.getContext("2d")!;
    const img = offCtx.createImageData(NX, NY);
    for (let i = 0; i < NX * NY; i++) {
      const v = Math.max(0, Math.min(255, Math.round(((data[i] - lo) / (hi - lo)) * 255)));
      img.data[i * 4] = lut[v * 3];
      img.data[i * 4 + 1] = lut[v * 3 + 1];
      img.data[i * 4 + 2] = lut[v * 3 + 2];
      img.data[i * 4 + 3] = 255;
    }
    offCtx.putImageData(img, 0, 0);
    // keep the slice's aspect ratio inside a generous viewport box
    const maxW = W * 0.66;
    const maxH = H * 0.66;
    qw = maxW;
    qh = (qw * NY) / NX;
    if (qh > maxH) {
      qh = maxH;
      qw = (qh * NX) / NY;
    }
    gridDims = inPlaneDims(slice.dims, slice.axis);
  } else {
    const NX = 96;
    const NY = 72;
    const data = syntheticField(NX, NY, (frame?.step ?? 0) / 1000 + posQ);
    off = document.createElement("canvas");
    off.width = NX;
    off.height = NY;
    const offCtx = off.getContext("2d")!;
    const img = offCtx.createImageData(NX, NY);
    for (let i = 0; i < NX * NY; i++) {
      const v = Math.round(data[i] * 255);
      img.data[i * 4] = lut[v * 3];
      img.data[i * 4 + 1] = lut[v * 3 + 1];
      img.data[i * 4 + 2] = lut[v * 3 + 2];
      img.data[i * 4 + 3] = 255;
    }
    offCtx.putImageData(img, 0, 0);
    qw = W * 0.62;
    qh = H * 0.58;
  }
  return { off, qw, qh, gridDims };
}

/** CAE 变换下的 quad 绘制：场图 + 网格/等值线/流线/矢量 + 轮廓。
 *  返回 quad 在画布上的位置与尺寸，供坐标标签使用。 */
function drawQuad(
  ctx: CanvasRenderingContext2D,
  opts: {
    off: HTMLCanvasElement;
    qw: number;
    qh: number;
    gridDims: [number, number] | null;
    view: ViewState;
    W: number;
    H: number;
    iso: boolean;
    mode: string;
    overlay: OverlayData | null;
    showGrid?: boolean;
  },
): { qx: number; qy: number; drawW: number; drawH: number } {
  const { off, qw, qh, gridDims, view, W, H, iso, mode, overlay, showGrid } = opts;
  // CAE 视图变换：缩放 + 平移，叠加层/网格与图像共用同一变换
  const drawW = qw * view.zoom;
  const drawH = qh * view.zoom;
  const qx = W / 2 + view.panX - drawW / 2;
  const qy = H / 2 + view.panY - drawH / 2;
  ctx.imageSmoothingEnabled = true;
  ctx.save();
  ctx.translate(qx, iso ? qy + drawH * 0.24 : qy);
  if (iso) ctx.transform(1, -0.22, 0.34, 1, 0, 0); // fake 2.5D skew
  // 叠加层与图像共用同一变换保证对齐；坐标均为 quad 本地坐标
  ctx.drawImage(off, 0, 0, drawW, drawH);

  // ── overlays (fraction coords: h right, v up) ──
  const X = (h: number) => h * drawW;
  const Y = (v: number) => (1 - v) * drawH;

  // 视口裁剪：只画画布可见范围（含 25% 余量）内的元素——深放大时绝大多数
  // 网格线/折线都在画布外，跳过它们才能保持缩放平移流畅
  const visX0 = -qx - drawW * 0.25;
  const visX1 = -qx + W + drawW * 0.25;
  const visY0 = -qy - drawH * 0.25;
  const visY1 = -qy + H + drawH * 0.25;
  const segVisible = (pts: [number, number][]): boolean => {
    let x0 = Infinity;
    let x1 = -Infinity;
    let y0 = Infinity;
    let y1 = -Infinity;
    for (const [h, v] of pts) {
      const px = X(h);
      const py = Y(v);
      if (px < x0) x0 = px;
      if (px > x1) x1 = px;
      if (py < y0) y0 = py;
      if (py > y1) y1 = py;
    }
    return x1 >= visX0 && x0 <= visX1 && y1 >= visY0 && y0 <= visY1;
  };

  // 实际网格线（只画可见区间内的线，与真实划分一一对应）
  if (showGrid && gridDims) {
    const [nh, nv] = gridDims;
    ctx.strokeStyle = cssVarA("--vp-grid", 0.22);
    ctx.lineWidth = 0.6;
    ctx.beginPath();
    for (let i = 0; i <= nh - 1; i++) {
      const px = (i / (nh - 1)) * drawW;
      if (px < visX0 || px > visX1) continue;
      ctx.moveTo(px, 0);
      ctx.lineTo(px, drawH);
    }
    for (let j = 0; j <= nv - 1; j++) {
      const py = (1 - j / (nv - 1)) * drawH;
      if (py < visY0 || py > visY1) continue;
      ctx.moveTo(0, py);
      ctx.lineTo(drawW, py);
    }
    ctx.stroke();
  }

  // 等值线
  if (mode === "iso" && overlay) {
    ctx.strokeStyle = cssVarA("--ink", 0.85);
    ctx.lineWidth = 1.1;
    for (const seg of overlay.contours) {
      if (!segVisible(seg as [number, number][])) continue;
      ctx.beginPath();
      seg.forEach(([h, v], k) => (k === 0 ? ctx.moveTo(X(h), Y(v)) : ctx.lineTo(X(h), Y(v))));
      ctx.stroke();
    }
  }

  // 流线
  if (mode === "stream" && overlay) {
    ctx.strokeStyle = cssVarA("--series-2");
    ctx.lineWidth = 1.2;
    for (const line of overlay.streams) {
      if (!segVisible(line as [number, number][])) continue;
      ctx.beginPath();
      line.forEach(([h, v], k) => (k === 0 ? ctx.moveTo(X(h), Y(v)) : ctx.lineTo(X(h), Y(v))));
      ctx.stroke();
      if (line.length >= 2) {
        // arrowhead at the downstream end
        const [h1, v1] = line[line.length - 2];
        const [h2, v2] = line[line.length - 1];
        const dx = h2 - h1;
        const dy = -(v2 - v1);
        const len = Math.hypot(dx, dy) || 1;
        const ax = X(h2);
        const ay = Y(v2);
        ctx.beginPath();
        ctx.moveTo(ax, ay);
        ctx.lineTo(ax - (dx / len) * 8 - (dy / len) * 4, ay - (dy / len) * 8 + (dx / len) * 4);
        ctx.moveTo(ax, ay);
        ctx.lineTo(ax - (dx / len) * 8 + (dy / len) * 4, ay - (dy / len) * 8 - (dx / len) * 4);
        ctx.stroke();
      }
    }
  }

  // 速度矢量箭头
  if (mode === "vector" && overlay) {
    ctx.strokeStyle = cssVarA("--series-5");
    ctx.fillStyle = cssVarA("--series-5");
    ctx.lineWidth = 1.2;
    const base = Math.min(drawW, drawH) * 0.035;
    for (const [h, v, dh, dv, mag] of overlay.arrows) {
      const x0 = X(h);
      const y0 = Y(v);
      if (x0 < visX0 || x0 > visX1 || y0 < visY0 || y0 > visY1) continue;
      const len = base * (0.4 + 1.2 * mag);
      const dx = dh * len;
      const dy = -dv * len;
      ctx.beginPath();
      ctx.moveTo(x0, y0);
      ctx.lineTo(x0 + dx, y0 + dy);
      ctx.stroke();
      const ang = Math.atan2(dy, dx);
      ctx.beginPath();
      ctx.moveTo(x0 + dx, y0 + dy);
      ctx.lineTo(x0 + dx - 5 * Math.cos(ang - 0.45), y0 + dy - 5 * Math.sin(ang - 0.45));
      ctx.lineTo(x0 + dx - 5 * Math.cos(ang + 0.45), y0 + dy - 5 * Math.sin(ang + 0.45));
      ctx.closePath();
      ctx.fill();
    }
  }

  ctx.strokeStyle = cssVarA("--vp-outline", 0.4);
  ctx.lineWidth = 1.5;
  ctx.strokeRect(0, 0, drawW, drawH);
  ctx.restore();

  return { qx, qy, drawW, drawH };
}

/** 3D 轴指示（左下角）：世界 X/Y/Z 轴按当前视线投影，实时跟随相机旋转。
 *  视图模式用相机法向；x/y/z 正交模式用对应轴向，两组保持一致。 */
function drawAxisIndicator(
  ctx: CanvasRenderingContext2D,
  H: number,
  axis: string,
  normal: [number, number, number] | null | undefined,
) {
  const ax = axis === "x" ? [1, 0, 0] : axis === "y" ? [0, 1, 0] : [0, 0, 1];
  const nrm = normal ?? ax;
  const len = Math.hypot(nrm[0], nrm[1], nrm[2]) || 1;
  const n = [nrm[0] / len, nrm[1] / len, nrm[2] / len];
  const upW = Math.abs(n[2]) > 0.9 ? [1, 0, 0] : [0, 0, 1]; // n 平行 Z 轴时改用 X 作参考，避免叉积退化
  const cross = (a: number[], b: number[]) => [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ];
  let uu = cross(upW, n);
  const ul = Math.hypot(uu[0], uu[1], uu[2]) || 1;
  uu = [uu[0] / ul, uu[1] / ul, uu[2] / ul];
  const vv = cross(n, uu);
  // 世界轴的屏幕方向：right = a·u，up = a·v；深度 = a·n（远端淡、近端亮）
  const worldAxes: [number[], string, string][] = [
    [[1, 0, 0], cssVarA("--axis-x"), "X"],
    [[0, 1, 0], cssVarA("--axis-y"), "Y"],
    [[0, 0, 1], cssVarA("--axis-z"), "Z"],
  ];
  const ox = 44;
  const oy = H - 44;
  const arm = 32;
  const projected = worldAxes.map(([a, color, label]) => {
    const right = a[0] * uu[0] + a[1] * uu[1] + a[2] * uu[2];
    const up = a[0] * vv[0] + a[1] * vv[1] + a[2] * vv[2];
    const depth = a[0] * n[0] + a[1] * n[1] + a[2] * n[2];
    return { color, label, right, up, depth };
  });
  projected.sort((p, q) => p.depth - q.depth); // 远端先画
  // 深色底圆衬托，任何色图上三轴都清晰可读
  ctx.save();
  ctx.globalAlpha = 0.82;
  ctx.fillStyle = cssVarA("--vp-bg");
  ctx.beginPath();
  ctx.arc(ox, oy, arm + 18, 0, Math.PI * 2);
  ctx.fill();
  ctx.globalAlpha = 1;
  ctx.strokeStyle = cssVarA("--vp-label", 0.35);
  ctx.lineWidth = 1;
  ctx.stroke();
  ctx.lineWidth = 3.5;
  ctx.font = `700 12px ${UI_FONT}`;
  for (const p of projected) {
    ctx.globalAlpha = 1;
    ctx.strokeStyle = p.color;
    ctx.fillStyle = p.color;
    ctx.beginPath();
    ctx.moveTo(ox, oy);
    ctx.lineTo(ox + p.right * arm, oy - p.up * arm);
    ctx.stroke();
    ctx.fillText(p.label, ox + p.right * arm * 1.22 - 5, oy - p.up * arm * 1.22 + 5);
  }
  ctx.globalAlpha = 1;
  ctx.fillStyle = cssVarA("--vp-label-strong", 0.95);
  ctx.beginPath();
  ctx.arc(ox, oy, 2.5, 0, Math.PI * 2);
  ctx.fill();
  ctx.restore();
}

/** axis extent labels（真实物理坐标，来自服务端 extent） */
function drawExtentLabels(
  ctx: CanvasRenderingContext2D,
  slice: SliceResponse | null,
  qx: number,
  qy: number,
  drawW: number,
  drawH: number,
  iso: boolean,
) {
  if (slice) {
    const hLo = slice.extent.min[0];
    const hHi = slice.extent.max[0];
    const vLo = slice.extent.min[1];
    const vHi = slice.extent.max[1];
    ctx.font = `500 11px ${UI_FONT}`;
    ctx.fillStyle = cssVarA("--vp-label", 0.9);
    ctx.fillText(
      `${slice.extent.labels[0]}: ${fmt(hLo)} → ${fmt(hHi)} m`,
      qx + drawW / 2 - 70,
      qy + drawH + (iso ? 40 : 20),
    );
    ctx.fillText(`${slice.extent.labels[1]}: ${fmt(vLo)} → ${fmt(vHi)} m`, qx - 6, qy - 8);
  }
}

/** colorbar（右缘竖条 + min/max/单位，导出 PNG 一并保留） */
function drawColorbar(ctx: CanvasRenderingContext2D, W: number, H: number, lut: Uint8Array, slice: SliceResponse | null) {
  const barW = 14;
  const barH = Math.min(H * 0.55, 320);
  const bx = W - barW - 58;
  const by = (H - barH) / 2;
  for (let y = 0; y < barH; y++) {
    const v = Math.round((1 - y / (barH - 1)) * 255);
    ctx.fillStyle = `rgb(${lut[v * 3]},${lut[v * 3 + 1]},${lut[v * 3 + 2]})`;
    ctx.fillRect(bx, by + y, barW, 1);
  }
  ctx.strokeStyle = cssVarA("--vp-outline", 0.25);
  ctx.strokeRect(bx - 0.5, by - 0.5, barW + 1, barH + 1);
  const range = slice?.range ?? [0, 1];
  const unit = slice?.unit ?? "";
  ctx.fillStyle = cssVarA("--vp-label-strong", 0.95);
  ctx.font = `500 11px ${MONO_FONT}`;
  ctx.fillText(fmt(range[1]), bx + barW + 8, by + 10);
  ctx.fillText(fmt(range[0]), bx + barW + 8, by + barH);
  if (unit && unit !== "—") {
    ctx.fillStyle = cssVarA("--vp-label", 0.9);
    ctx.fillText(unit, bx + barW + 8, by + barH / 2 + 4);
  }
}

/** 整幕渲染：清底 → 离屏场图 → CAE quad（含叠加层）→ 轴指示 → 坐标标签 → 色标。 */
export function renderSliceScene(canvas: HTMLCanvasElement, opts: RenderSceneOpts): void {
  const ctx = canvas.getContext("2d");
  if (!ctx) return;

  const W = canvas.width;
  const H = canvas.height;
  ctx.fillStyle = cssVarA("--vp-bg");
  ctx.fillRect(0, 0, W, H);

  const field = buildFieldImage(opts.slice, opts.lut, opts.frame, opts.posQ, W, H);

  // CAE 视图变换：缩放 + 平移，叠加层/网格与图像共用同一变换
  const quad = drawQuad(ctx, {
    off: field.off,
    qw: field.qw,
    qh: field.qh,
    gridDims: field.gridDims,
    view: opts.view,
    W,
    H,
    iso: opts.iso,
    mode: opts.mode,
    overlay: opts.overlay,
    showGrid: opts.showGrid,
  });

  // 3D 轴指示（左下角）：世界 X/Y/Z 轴按当前视线投影，实时跟随相机旋转。
  // 视图模式用相机法向；x/y/z 正交模式用对应轴向，两组保持一致。
  drawAxisIndicator(ctx, H, opts.axis, opts.normal);

  // axis extent labels（真实物理坐标，来自服务端 extent）
  drawExtentLabels(ctx, opts.slice, quad.qx, quad.qy, quad.drawW, quad.drawH, opts.iso);

  // colorbar（右缘竖条 + min/max/单位，导出 PNG 一并保留）
  drawColorbar(ctx, W, H, opts.lut, opts.slice);
}
