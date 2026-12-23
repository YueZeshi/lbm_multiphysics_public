/** 几何画布与几何体参数编辑器（从 Setup.tsx 拆出，P1-10）。
 *  Role: 按参数实时渲染装配体（2D XY 正视 / 3D 斜二测轨道视角），
 *        以及按几何体类型给出可编辑参数字段。
 *  Callers: views/Setup.tsx（中栏视口 + 右栏参数编辑）。
 */
import { useRef, useState } from "react";
import { t } from "../../lib/i18n";
import { FieldRow, NumberInput } from "../../components/ui/primitives";
import { num0, vec0, PARAM_FIELDS } from "./model";

/** 真实几何画布：按参数实时渲染装配体。
 *  2D → XY 正视（X 右，Y 上）；3D → 斜二测（depth 往右上）。点击选中几何体。
 */
export function GeometryCanvas({
  geometry,
  dim,
  axisym,
  domain,
  selected,
  onSelect,
  onMove,
}: {
  geometry: Record<string, Record<string, unknown>>;
  dim: number;
  axisym?: boolean;
  domain: { x: number; y: number; z: number };
  selected: string | null;
  onSelect: (key: string | null) => void;
  /** 拖动几何体：写回绝对中心（世界坐标 XY，z 不变） */
  onMove: (key: string, cx: number, cy: number) => void;
}) {
  const W = 960;
  const H = 680;
  const M = 90;

  // 3D 轨道视角：方位角 theta（绕 z）+ 仰角 phi，正交投影；2D 固定 XY
  const [orbit, setOrbit] = useState({ theta: Math.PI / 4, phi: Math.PI / 5 });
  const dragRef = useRef<{ x: number; y: number; moved: boolean } | null>(null);
  /** 几何体拖动：跟手累加的世界中心 + 上次鼠标位置 */
  const geoDragRef = useRef<{ key: string; cur: number[]; lastX: number; lastY: number; moved: boolean } | null>(null);
  const ct = Math.cos(orbit.theta);
  const st_ = Math.sin(orbit.theta);
  const cp = Math.cos(orbit.phi);
  const sp = Math.sin(orbit.phi);

  // 世界坐标 → 投影坐标（2D: (x,y)；3D: 绕 z 转方位角后再绕水平轴抬仰角）
  const proj = (x: number, y: number, z: number): [number, number] => {
    if (dim === 2) return [x, y];
    const u = x * ct - y * st_; // 屏幕水平
    const w = x * st_ + y * ct; // 深度方向
    const v = z * cp - w * sp; // 屏幕竖直
    return [u, v];
  };
  // 世界包围盒 → 投影包围盒
  const pbounds = (b: { x0: number; x1: number; y0: number; y1: number; z0: number; z1: number }) => {
    const pts =
      dim === 2
        ? [
            proj(b.x0, b.y0, 0),
            proj(b.x1, b.y0, 0),
            proj(b.x0, b.y1, 0),
            proj(b.x1, b.y1, 0),
          ]
        : [
            proj(b.x0, b.y0, b.z0),
            proj(b.x1, b.y0, b.z0),
            proj(b.x0, b.y1, b.z0),
            proj(b.x1, b.y1, b.z0),
            proj(b.x0, b.y0, b.z1),
            proj(b.x1, b.y0, b.z1),
            proj(b.x0, b.y1, b.z1),
            proj(b.x1, b.y1, b.z1),
          ];
    const us = pts.map((p) => p[0]);
    const vs = pts.map((p) => p[1]);
    return { u0: Math.min(...us), u1: Math.max(...us), v0: Math.min(...vs), v1: Math.max(...vs) };
  };

  const domB = pbounds({ x0: 0, x1: domain.x, y0: 0, y1: domain.y, z0: 0, z1: domain.z });
  const s = Math.min((W - 2 * M) / Math.max(domB.u1 - domB.u0, 1e-9), (H - 2 * M) / Math.max(domB.v1 - domB.v0, 1e-9));
  const ox = (W - (domB.u1 - domB.u0) * s) / 2 - domB.u0 * s;
  const oy = (H + (domB.v1 - domB.v0) * s) / 2 + domB.v0 * s;
  const P = (x: number, y: number, z: number): [number, number] => {
    const [u, v] = proj(x, y, z);
    return [ox + u * s, oy - v * s];
  };

  /** 屏幕像素位移 → 世界 XY 平面的位移（z 保持不动）。
   *  2D 下投影即恒等；3D 下对 proj 的线性部分求逆：
   *  [u; v] = [[ct, −st_], [−sp·st_, −sp·ct]]·[x; y]，行列式 = −sp。
   *  俯视（phi=π/2）最自然；前视/侧视（sp≈0）时 XY 面在屏幕上退化成一条线，
   *  此时只沿屏幕水平方向平移，避免除零。 */
  const screenToWorldXY = (du: number, dv: number): [number, number] => {
    if (dim === 2) return [du, dv];
    const det = -sp;
    if (Math.abs(det) < 1e-6) return [du / (ct || 1), 0];
    const a = ct;
    const b = -st_;
    const c2 = -sp * st_;
    const d = -sp * ct;
    return [(d * du - b * dv) / det, (-c2 * du + a * dv) / det];
  };

  const num = (v: unknown, dflt = 0) => (typeof v === "number" && isFinite(v) ? v : dflt);
  const vec = (v: unknown, dflt: number[]): number[] => {
    const a = Array.isArray(v) ? v : [];
    return [num(a[0], dflt[0]), num(a[1], dflt[1]), num(a[2], dflt[2])];
  };

  type BBox = { x0: number; x1: number; y0: number; y1: number; z0: number; z1: number };

  /** 一个几何体的世界包围盒 */
  const bboxOf = (z: Record<string, unknown>): BBox => {
    const type = String(z.type ?? "box");
    const c = vec(z.center, vec(z.translate, [domain.x / 2, domain.y / 2, domain.z / 2]));
    if (type === "sphere") {
      const r = num(z.radius, 0.002);
      return { x0: c[0] - r, x1: c[0] + r, y0: c[1] - r, y1: c[1] + r, z0: c[2] - r, z1: c[2] + r };
    }
    if (type === "cylinder") {
      const r = num(z.radius, 0.002);
      const h = num(z.height, 0.006);
      const ax = vec(z.axis, [0, 0, 1]);
      const hx = ax[0] !== 0 ? h / 2 : r;
      const hy = ax[1] !== 0 ? h / 2 : r;
      const hz = ax[2] !== 0 ? h / 2 : r;
      return { x0: c[0] - hx, x1: c[0] + hx, y0: c[1] - hy, y1: c[1] + hy, z0: c[2] - hz, z1: c[2] + hz };
    }
    if (type === "stl") {
      const d = 0.2 * Math.min(domain.x, domain.y, domain.z || domain.x);
      const t = c;
      return { x0: t[0], x1: t[0] + d, y0: t[1], y1: t[1] + d, z0: t[2], z1: t[2] + d };
    }
    const sz = vec(z.size, [0.004, 0.004, 0.004]);
    return {
      x0: c[0] - sz[0] / 2,
      x1: c[0] + sz[0] / 2,
      y0: c[1] - sz[1] / 2,
      y1: c[1] + sz[1] / 2,
      z0: c[2] - sz[2] / 2,
      z1: c[2] + sz[2] / 2,
    };
  };

  /** 盒式线框（12 条边），投影后绘制 */
  const wireBox = (b: BBox) => {
    const c = dim === 2
      ? [
          P(b.x0, b.y0, 0), P(b.x1, b.y0, 0), P(b.x1, b.y1, 0), P(b.x0, b.y1, 0),
        ]
      : [
          P(b.x0, b.y0, b.z0), P(b.x1, b.y0, b.z0), P(b.x1, b.y1, b.z0), P(b.x0, b.y1, b.z0),
          P(b.x0, b.y0, b.z1), P(b.x1, b.y0, b.z1), P(b.x1, b.y1, b.z1), P(b.x0, b.y1, b.z1),
        ];
    const e =
      dim === 2
        ? [[0, 1], [1, 2], [2, 3], [3, 0]]
        : [[0, 1], [1, 2], [2, 3], [3, 0], [4, 5], [5, 6], [6, 7], [7, 4], [0, 4], [1, 5], [2, 6], [3, 7]];
    // key 用边两端点序号而非 index：边集固定 12 条（2D 4 条）不变，序号才是
    // 稳定标识，重排/重绘时不会错位复用（P2-11）
    return e.map(([a, b2]) => (
      <line key={`${a}-${b2}`} x1={c[a][0]} y1={c[a][1]} x2={c[b2][0]} y2={c[b2][1]} />
    ));
  };

  /** 圆柱轮廓：2D 正视（轴向 z → 圆；轴向 x/y → 矩形）；3D 任意视角 →
   *  端面圆采样多边形 + 沿投影轴垂线的两条侧线。 */
  const drawCylinder = (z: Record<string, unknown>, cWorld: number[]) => {
    const r = num(z.radius, 0.002);
    const h = num(z.height, 0.006);
    const ax = vec(z.axis, [0, 0, 1]);
    if (dim === 2) {
      const [px, py] = P(cWorld[0], cWorld[1], 0);
      if (ax[2] !== 0) {
        return <circle cx={px} cy={py} r={Math.max(r * s, 4)} />;
      }
      if (ax[1] !== 0) {
        const p0 = P(cWorld[0] - r, cWorld[1] - h / 2, 0);
        const p1 = P(cWorld[0] + r, cWorld[1] + h / 2, 0);
        return <rect x={p0[0]} y={p0[1]} width={p1[0] - p0[0]} height={p1[1] - p0[1]} />;
      }
      const p0 = P(cWorld[0] - h / 2, cWorld[1] - r, 0);
      const p1 = P(cWorld[0] + h / 2, cWorld[1] + r, 0);
      return <rect x={p0[0]} y={p0[1]} width={p1[0] - p0[0]} height={p1[1] - p0[1]} />;
    }
    // 3D 任意视角：端面圆 = 轴正交平面上的半径 r 圆，逐点投影成多边形；
    // 侧线取投影轴方向的 2D 垂线，端点在圆周上（草图级近似，视觉正确）
    const norm = (v: number[]) => {
      const l = Math.hypot(v[0], v[1], v[2]) || 1;
      return [v[0] / l, v[1] / l, v[2] / l];
    };
    const axv = norm(ax);
    const a0 = Math.abs(axv[0]) < 0.9 ? [1, 0, 0] : [0, 1, 0];
    const cross = (a: number[], b: number[]) => [
      a[1] * b[2] - a[2] * b[1],
      a[2] * b[0] - a[0] * b[2],
      a[0] * b[1] - a[1] * b[0],
    ];
    const u0 = norm(cross(axv, a0));
    const v0 = norm(cross(axv, u0));
    const dir = [axv[0] * (h / 2), axv[1] * (h / 2), axv[2] * (h / 2)];
    const capPts = (sgn: number): [number, number][] => {
      const pts: [number, number][] = [];
      for (let i = 0; i <= 24; i++) {
        const t = (i / 24) * Math.PI * 2;
        const c = Math.cos(t) * r;
        const d = Math.sin(t) * r;
        const w = [
          cWorld[0] + sgn * dir[0] + u0[0] * c + v0[0] * d,
          cWorld[1] + sgn * dir[1] + u0[1] * c + v0[1] * d,
          cWorld[2] + sgn * dir[2] + u0[2] * c + v0[2] * d,
        ];
        pts.push(P(w[0], w[1], w[2]));
      }
      return pts;
    };
    const c1p = P(cWorld[0] - dir[0], cWorld[1] - dir[1], cWorld[2] - dir[2]);
    const c2p = P(cWorld[0] + dir[0], cWorld[1] + dir[1], cWorld[2] + dir[2]);
    const ddx = c2p[0] - c1p[0];
    const ddy = c2p[1] - c1p[1];
    const dl = Math.hypot(ddx, ddy) || 1;
    const nx2 = (-ddy / dl) * r * s;
    const ny2 = (ddx / dl) * r * s;
    const poly = (pts: [number, number][]) => pts.map((p) => p.join(",")).join(" ");
    return (
      <>
        <polygon points={poly(capPts(-1))} />
        <polygon points={poly(capPts(1))} />
        <line x1={c1p[0] - nx2} y1={c1p[1] - ny2} x2={c2p[0] - nx2} y2={c2p[1] - ny2} />
        <line x1={c1p[0] + nx2} y1={c1p[1] + ny2} x2={c2p[0] + nx2} y2={c2p[1] + ny2} />
      </>
    );
  };

  return (
    <div className="relative h-full w-full">
      {dim === 3 && (
        <div className="absolute bottom-2 left-2 z-10 flex gap-1">
          {([
            ["等轴测", Math.PI / 4, Math.PI / 5],
            ["前视", 0, 0],
            ["俯视", 0, Math.PI / 2],
            ["侧视", Math.PI / 2, 0],
          ] as [string, number, number][]).map(([lb, th, ph]) => (
            <button
              key={lb}
              onClick={() => setOrbit({ theta: th, phi: ph })}
              className="rounded-chip bg-surface-2/90 px-2 py-0.5 text-[10px] text-ink-mute transition hover:text-ink"
              title={t("调整视角")}
            >
              {t(lb)}
            </button>
          ))}
          <span className="self-center px-1 text-[10px] text-ink-dim">{t("按住拖拽旋转")}</span>
        </div>
      )}
      {Object.keys(geometry).length > 0 && (
        <div className="absolute bottom-2 right-2 z-10 rounded-chip bg-surface-2/90 px-2 py-0.5 text-[10px] text-ink-dim">
          {t("拖拽几何体可在 XY 平面内移动")}
        </div>
      )}
      <svg
        className="h-full w-full"
        viewBox={`0 0 ${W} ${H}`}
        preserveAspectRatio="xMidYMid meet"
        onMouseDown={(e) => {
          if (dim !== 3 || e.button !== 0) return;
          e.preventDefault(); // 禁止从坐标轴文字开始的文本选择（否则后续拖拽变成拖文字）
          dragRef.current = { x: e.clientX, y: e.clientY, moved: false };
          (e.currentTarget as SVGSVGElement).style.userSelect = "none";
        }}
        onMouseMove={(e) => {
          const g = geoDragRef.current;
          if (g) {
            const dpx = e.clientX - g.lastX;
            const dpy = e.clientY - g.lastY;
            g.lastX = e.clientX;
            g.lastY = e.clientY;
            if (Math.abs(dpx) + Math.abs(dpy) > 2) g.moved = true;
            const [ddx, ddy] = screenToWorldXY(dpx / s, -dpy / s);
            // 越过计算域边界就停住，避免把几何体拖到网格外
            g.cur = [
              Math.max(0, Math.min(domain.x, g.cur[0] + ddx)),
              Math.max(0, Math.min(domain.y, g.cur[1] + ddy)),
              g.cur[2],
            ];
            onMove(g.key, g.cur[0], g.cur[1]);
            return;
          }
          const d = dragRef.current;
          if (!d) return;
          const dx = e.clientX - d.x;
          const dy = e.clientY - d.y;
          if (Math.abs(dx) + Math.abs(dy) > 3) d.moved = true;
          d.x = e.clientX;
          d.y = e.clientY;
          setOrbit((o) => ({
            theta: o.theta - dx * 0.008,
            phi: Math.max(-1.45, Math.min(1.45, o.phi + dy * 0.008)),
          }));
        }}
        onMouseUp={(e) => {
          const d = dragRef.current;
          (e.currentTarget as SVGSVGElement).style.userSelect = "";
          setTimeout(() => {
            dragRef.current = null;
            geoDragRef.current = null;
          }, 0);
          if (d?.moved) onSelect(null);
        }}
        onClick={(e) => {
          if (dragRef.current?.moved || geoDragRef.current?.moved) {
            e.stopPropagation();
            return;
          }
          onSelect(null);
        }}
      >
      {/* 计算域 */}
      <g stroke="rgb(var(--primary))" strokeOpacity="0.85" strokeWidth="1.6" fill="rgb(var(--primary) / 0.05)">
        {wireBox({ x0: 0, x1: domain.x, y0: 0, y1: domain.y, z0: 0, z1: domain.z })}
      </g>
      {axisym && (
        <g>
          <line
            x1={P(0, 0, 0)[0]}
            y1={P(0, 0, 0)[1]}
            x2={P(0, domain.y, 0)[0]}
            y2={P(0, domain.y, 0)[1]}
            stroke="rgb(var(--axis-z))"
            strokeWidth="2"
            strokeDasharray="8 4"
          />
          <text x={P(0, 0, 0)[0] + 6} y={P(0, domain.y, 0)[1] - 8} fontSize="11" fill="rgb(var(--axis-z))">
            {t("轴线 r=0")}
          </text>
        </g>
      )}

      {Object.entries(geometry).map(([key, z]) => {
        const b = bboxOf(z);
        const type = String(z.type ?? "box");
        const c = vec(z.center, vec(z.translate, [domain.x / 2, domain.y / 2, domain.z / 2]));
        const sel = selected === key;
        const stroke = sel ? "rgb(var(--select))" : "rgb(var(--data-magenta))";
        const sw = sel ? 2.2 : 1.4;
        const xs = [P(b.x0, b.y0, b.z0)[0], P(b.x1, b.y1, b.z1)[0]];
        const ys = [P(b.x0, b.y0, b.z0)[1], P(b.x1, b.y1, b.z1)[1]];
        const hx0 = Math.min(...xs);
        const hx1 = Math.max(...xs);
        const hy0 = Math.min(...ys);
        const hy1 = Math.max(...ys);
        return (
          <g
            key={key}
            onMouseDown={(e) => {
              if (e.button !== 0) return;
              e.stopPropagation(); // 抢在画布之前：拖几何体，而不是旋转视角
              e.preventDefault(); // 避免从标签文字开始拖拽时选中文本
              const c0 = vec(z.center, [domain.x / 2, domain.y / 2, domain.z / 2]);
              geoDragRef.current = {
                key,
                cur: [c0[0], c0[1], c0[2]],
                lastX: e.clientX,
                lastY: e.clientY,
                moved: false,
              };
              const svgEl = (e.currentTarget as SVGGElement).ownerSVGElement;
              if (svgEl) svgEl.style.userSelect = "none";
              onSelect(key);
            }}
            onClick={(e) => {
              if (dragRef.current?.moved || geoDragRef.current?.moved) return;
              e.stopPropagation();
              onSelect(key);
            }}
            className="cursor-move"
          >
            {/* 命中区 */}
            <rect x={hx0 - 6} y={hy0 - 6} width={hx1 - hx0 + 12} height={hy1 - hy0 + 12} fill="transparent" />
            <g stroke={stroke} fill="none" strokeWidth={sw}>
              {type === "sphere" ? (
                <circle cx={(hx0 + hx1) / 2} cy={(hy0 + hy1) / 2} r={Math.max((hx1 - hx0) / 2, 4)} />
              ) : type === "cylinder" ? (
                drawCylinder(z, c)
              ) : type === "stl" ? (
                <rect
                  x={hx0}
                  y={hy0}
                  width={Math.max(hx1 - hx0, 8)}
                  height={Math.max(hy1 - hy0, 8)}
                  strokeDasharray="5 4"
                  fill="rgb(var(--primary) / 0.12)"
                />
              ) : (
                wireBox(b)
              )}
            </g>
            <text x={hx0} y={hy0 - 6} fontSize="11" fontWeight="600" fill={stroke}>
              {key} · {type}
            </text>
          </g>
        );
      })}

      {/* 坐标轴示意 */}
      <g strokeWidth="1.6" strokeLinecap="round">
        {(() => {
          const o = P(0, 0, 0);
          const ex = P(Math.max(domain.x * 0.12, 1e-4), 0, 0);
          const ey = P(0, Math.max(domain.y * 0.12, 1e-4), 0);
          const ez = P(0, 0, Math.max(domain.z * 0.12, 1e-4));
          return (
            <>
              <line x1={o[0]} y1={o[1]} x2={ex[0]} y2={ex[1]} stroke="rgb(var(--axis-x))" />
              <line x1={o[0]} y1={o[1]} x2={ey[0]} y2={ey[1]} stroke="rgb(var(--axis-y))" />
              {dim === 3 && <line x1={o[0]} y1={o[1]} x2={ez[0]} y2={ez[1]} stroke="rgb(var(--axis-z))" />}
              <text x={ex[0] + 6} y={ex[1] + 4} fontSize="12" fill="rgb(var(--axis-x))">
                {axisym ? "R" : "X"}
              </text>
              <text x={ey[0] + 6} y={ey[1] + 4} fontSize="12" fill="rgb(var(--axis-y))">
                {axisym ? "Z" : "Y"}
              </text>
              {dim === 3 && <text x={ez[0] + 6} y={ez[1] + 4} fontSize="12" fill="rgb(var(--axis-z))">Z</text>}
            </>
          );
        })()}
      </g>
    </svg>
    </div>
  );
}

/** 几何体参数编辑：按类型给出可编辑字段（标量/向量），实时写回表单。 */
export function ZoneParamEditor({
  zone,
  onParam,
}: {
  zone: Record<string, unknown>;
  onParam: (field: string, idx: number | null, value: number) => void;
}) {
  const type = String(zone.type ?? "box");
  const fields = PARAM_FIELDS[type] ?? PARAM_FIELDS.box;
  return (
    <div>
      {fields.map((f) =>
        f.vec === 0 ? (
          <FieldRow key={f.key} label={`${t(f.label)} (${f.unit})`}>
            <NumberInput
              value={num0(zone[f.key])}
              step={0.0005}
              onChange={(v) => onParam(f.key, null, v)}
            />
          </FieldRow>
        ) : (
          <FieldRow key={f.key} label={`${t(f.label)} (${t(f.unit)})`}>
            <div className="flex gap-1">
              {["X", "Y", "Z"].map((ax, i) => (
                <NumberInput
                  key={ax}
                  value={vec0(zone[f.key], i)}
                  step={0.0005}
                  onChange={(v) => onParam(f.key, i, v)}
                />
              ))}
            </div>
          </FieldRow>
        ),
      )}
    </div>
  );
}

