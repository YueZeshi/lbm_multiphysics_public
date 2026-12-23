/** 装配序列规范化：几何体字典 ↔ 有序装配序列的双向对齐。
 *
 *  Role: 保证「反选（invert）可交错在几何体序列任意位置」这条语义在往返
 *        （YAML → 表单 → YAML）中不被破坏的纯算术层。
 *  Callers: views/Setup.tsx（预览、增删区域、重命名、排序）。
 *
 *  为什么从 Setup.tsx 里搬出来：DEVELOPMENT.md 踩坑 #11 记录过"全局反选"
 *  把 invert 固定追加到序列尾部导致「反选 → 再加几何体」表达不出来的事故。
 *  这种语义必须有回归网，而它本来藏在一个 2300 行的视图文件里。
 */
import type { AssemblyStep, CaseCreateRequest } from "./types";

/** 规范化装配序列：补齐未登记的几何体、剔除已删除的引用。
 *  表单未显式记录 assembly 时（新表单/模板/旧算例）按 geometry 字典顺序展开，
 *  与旧版「无 assembly 即按区域顺序」的语义一致。
 */
export function normAssembly(f: CaseCreateRequest): AssemblyStep[] {
  const steps: AssemblyStep[] = f.assembly?.length ? f.assembly.filter((s) => !!s) : [];
  for (const key of Object.keys(f.geometry ?? {})) {
    if (!steps.some((s) => s.kind === "zone" && s.key === key)) steps.push({ kind: "zone", key });
  }
  return steps.filter((s) => s.kind === "invert" || !!f.geometry[s.key]);
}
