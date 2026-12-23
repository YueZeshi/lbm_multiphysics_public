import { describe, expect, it } from "vitest";
import { normAssembly } from "../../src/lib/assembly";
import type { CaseCreateRequest } from "../../src/lib/types";

const base = (over: Partial<CaseCreateRequest> = {}): CaseCreateRequest =>
  ({
    name: "t",
    dim: 3,
    nx: 10,
    ny: 10,
    nz: 10,
    dx: 1e-3,
    dt: 1e-4,
    bc: { left: "inlet", right: "outlet" },
    inlet_velocity: [0.1, 0, 0],
    geometry: {},
    ...over,
  }) as CaseCreateRequest;

describe("normAssembly", () => {
  // 事故背景（DEVELOPMENT.md 踩坑 #11）：「全局反选」把 invert 固定追加在
  // 序列末尾，于是「反选 → 再加几何体」表达不出来（新几何体会被一起反转）。
  it("无 assembly 时按 geometry 字典顺序展开", () => {
    const f = base({ geometry: { a: {}, b: {} } });
    expect(normAssembly(f)).toEqual([
      { kind: "zone", key: "a" },
      { kind: "zone", key: "b" },
    ]);
  });

  it("invert 保留在序列中的原始位置（可交错）", () => {
    const f = base({
      geometry: { a: {}, b: {} },
      assembly: [
        { kind: "zone", key: "a" },
        { kind: "invert" },
        { kind: "zone", key: "b" },
      ],
    });
    const out = normAssembly(f);
    expect(out[1]).toEqual({ kind: "invert" });
    expect(out).toHaveLength(3);
  });

  it("补齐未登记的几何体（追加在末尾）", () => {
    const f = base({
      geometry: { a: {}, b: {} },
      assembly: [{ kind: "zone", key: "a" }],
    });
    expect(normAssembly(f)).toEqual([{ kind: "zone", key: "a" }, { kind: "zone", key: "b" }]);
  });

  it("剔除已删除几何体的引用（删区域后序列不留悬空引用）", () => {
    const f = base({
      geometry: { a: {} },
      assembly: [
        { kind: "zone", key: "a" },
        { kind: "zone", key: "ghost" },
      ],
    });
    expect(normAssembly(f)).toEqual([{ kind: "zone", key: "a" }]);
  });

  it("invert 不受几何体删除影响（它不是区域引用）", () => {
    const f = base({
      geometry: {},
      assembly: [{ kind: "invert" }],
    });
    expect(normAssembly(f)).toEqual([{ kind: "invert" }]);
  });

  it("往返稳定：normalize(normalize(f)) === normalize(f)", () => {
    const f = base({
      geometry: { a: {}, b: {} },
      assembly: [{ kind: "invert" }, { kind: "zone", key: "b" }],
    });
    const once = normAssembly(f);
    const twice = normAssembly({ ...f, assembly: once });
    expect(twice).toEqual(once);
  });
});
