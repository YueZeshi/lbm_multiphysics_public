import { describe, expect, it } from "vitest";
import { HIST_MAX_POINTS, decimate, histPath, seedHistoryFromLogs } from "../../src/lib/runHistory";
import type { LogLine } from "../../src/lib/types";

const line = (ts: string, text: string): LogLine => ({ ts, level: "INFO", text });

const progressLine = (n: number, step: number, total = 100) =>
  line(
    `2026-10-24T00:0${n}:00`,
    `INFO step ${step} __LBM_PROGRESS__ ${JSON.stringify({
      step,
      t: step * 0.1,
      total,
      mlups: 42.5,
      vmax: 0.01,
      du: 1e-6,
    })}`,
  );

describe("seedHistoryFromLogs", () => {
  it("从进度行重建点集，非进度行跳过", () => {
    const logs = [line("t0", "Simulation initializing"), progressLine(1, 10), progressLine(2, 50)];
    const h = seedHistoryFromLogs(logs);
    expect(h).toHaveLength(2);
    expect(h[0].pct).toBeCloseTo(10, 6);
    expect(h[1].pct).toBeCloseTo(50, 6);
    expect(h[0].mlups).toBeCloseTo(42.5, 6);
    expect(h[0].du).toBeCloseTo(1e-6, 12);
  });

  it("坏行不抛异常，也不产出点（渲染层绝不能被日志带崩）", () => {
    const logs = [
      line("t0", "__LBM_PROGRESS__ {not json"),
      // tsc: 故意构造缺失字段的载荷
      line("t1", '__LBM_PROGRESS__ {"step":1}'),
    ];
    const h = seedHistoryFromLogs(logs);
    expect(h).toHaveLength(1);
    expect(h[0].pct).toBe(0); // total 缺失 → 不除零，退化为 0
    expect(Number.isFinite(h[0].t)).toBe(true);
  });

  it("时间戳非法时 w 退化为 0 而不是 NaN", () => {
    const h = seedHistoryFromLogs([line("not-a-date", "__LBM_PROGRESS__ {}")]);
    expect(h[0].w).toBe(0);
  });
});

describe("decimate", () => {
  it("未到阈值不动", () => {
    const h = Array.from({ length: HIST_MAX_POINTS - 1 }, (_, i) => ({
      t: i,
      w: i,
      pct: i,
      mlups: 1,
      du: null,
    }));
    expect(decimate(h)).toHaveLength(HIST_MAX_POINTS - 1);
  });

  it("达到阈值隔点保留（长跑内存不无限涨）", () => {
    const h = Array.from({ length: HIST_MAX_POINTS }, (_, i) => ({
      t: i,
      w: i,
      pct: i,
      mlups: 1,
      du: null,
    }));
    expect(decimate(h)).toHaveLength(HIST_MAX_POINTS / 2);
  });
});

describe("histPath", () => {
  const pts = [
    { t: 0, w: 0, pct: 0, mlups: 1, du: null },
    { t: 1, w: 1, pct: 50, mlups: 1, du: null },
    { t: 2, w: 2, pct: 100, mlups: 1, du: null },
  ];

  it("lo→下界、hi→上界映射，且上下各留 10 单位边距", () => {
    const d = histPath(pts, (s) => s.w, (s) => s.pct, 0, 100, 100, 80);
    // x 由 xOf 决定（此处 = w = 0/1/2）；y：0 → 70（H-10）、50 → 40、100 → 10
    expect(d).toBe("M0.0,70.0 L1.0,40.0 L2.0,10.0");
  });

  it("null / 非有限值处断段，不连成直线（这是收敛曲线最容易画错的地方）", () => {
    const withGap = [
      { t: 0, w: 0, pct: 0, mlups: 1, du: 1e-3 },
      { t: 1, w: 1, pct: 10, mlups: 1, du: null },
      { t: 2, w: 2, pct: 20, mlups: 1, du: 1e-5 },
    ];
    const d = histPath(withGap, (s) => s.w, (s) => s.du, -6, -2, 100, 80);
    // 两段：M...L... 与 M...（中间断开）
    expect(d.split("M").filter(Boolean)).toHaveLength(2);
  });

  it("lo === hi 时不除零（常量序列不该产出 NaN 路径）", () => {
    const d = histPath(pts, (s) => s.w, () => 5, 5, 5, 100, 80);
    expect(d).not.toContain("NaN");
    expect(d).toContain("0.0,70.0");
  });
});
