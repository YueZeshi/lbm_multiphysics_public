/** 运行监控的历史序列：抽稀、日志重建、折线路径。
 *
 *  Role: 把「求解器吐出的进度行」变成「能画出来的点集」的纯算术层。
 *  Callers: views/Monitor.tsx（进度卡的三张小倍数图）。
 *
 *  为什么从 Monitor.tsx 里搬出来：这三者全是纯函数，历史上却只能靠"渲染
 *  一遍看看曲线对不对"来验证 —— 而曲线算错时界面通常是"看起来还在动"，
 *  用户毫无察觉。抽出来才有回归网（tests/unit/runHistory.test.ts）。
 */
import type { LogLine } from "./types";

/** 历史采样点：t = 仿真时间（s），w = 墙钟已历时间（s，从启动起累计延长） */
export interface HistPoint {
  t: number;
  w: number;
  pct: number;
  mlups: number;
  du: number | null;
}

/** 抽稀阈值：点数到此就隔点保留（采样间隔随之翻倍），防止长跑内存无限涨。 */
export const HIST_MAX_POINTS = 1800;

/** 抽稀防爆：点数翻倍超限时隔点保留 */
export function decimate(h: HistPoint[]): HistPoint[] {
  return h.length >= HIST_MAX_POINTS ? h.filter((_, i) => i % 2 === 0) : h;
}

/** 从运行日志重建历史（刷新/重连后曲线不丢，覆盖最近 ~2000 行）。
 *  坏行（JSON 解析失败 / 缺字段）一律跳过，绝不抛给渲染层。 */
export function seedHistoryFromLogs(logs: LogLine[]): HistPoint[] {
  const out: HistPoint[] = [];
  for (const l of logs) {
    const m = l.text.indexOf("__LBM_PROGRESS__");
    if (m < 0) continue;
    try {
      const d = JSON.parse(l.text.slice(m + 17)) as Record<string, unknown>;
      const t = Number(d.t ?? 0);
      const pct = d.total ? Math.min(100, (100 * Number(d.step ?? 0)) / Number(d.total)) : 0;
      const w = Math.max(0, Date.parse(l.ts) / 1000);
      const mlups = Number(d.mlups ?? 0);
      const duRaw = d.du;
      out.push({
        t: Number.isFinite(t) ? t : 0,
        w: Number.isFinite(w) ? w : 0,
        pct: Number.isFinite(pct) ? pct : 0,
        mlups: Number.isFinite(mlups) ? mlups : 0,
        du: duRaw != null && Number.isFinite(Number(duRaw)) ? Number(duRaw) : null,
      });
    } catch {
      /* 跳过坏行 */
    }
  }
  return out;
}

/** 小倍数图尺寸（viewBox 单位）。画布宽度跟随容器等比缩放 —— 刻意**不用**
 *  preserveAspectRatio="none"：那会让线宽与文字在水平方向被拉伸变形。 */
export const MC_W = 720;
export const MC_H = 80;

/** 折线路径生成：x 取墙钟已历时间，y 按 pick 值在 [lo,hi] 缩放，跳过 null 段。
 *  上下各留 10 单位给刻度文字。null / 非有限值处断开为新的一段（不连直线）。 */
export function histPath(
  samples: HistPoint[],
  xOf: (s: HistPoint) => number,
  pick: (s: HistPoint) => number | null,
  lo: number,
  hi: number,
  W: number = MC_W,
  H: number = MC_H,
): string {
  const segs: string[] = [];
  let cur = "";
  for (const s of samples) {
    const v = pick(s);
    if (v == null || !Number.isFinite(v)) {
      if (cur) segs.push(cur);
      cur = "";
      continue;
    }
    const x = xOf(s);
    const y = H - ((v - lo) / Math.max(hi - lo, 1e-9)) * (H - 20) - 10;
    cur += (cur ? " L" : "M") + x.toFixed(1) + "," + y.toFixed(1);
  }
  if (cur) segs.push(cur);
  return segs.join(" ");
}
