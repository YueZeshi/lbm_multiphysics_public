/** 数值格式化 —— 全站唯一的 fmt 实现（P2-14 收敛）。
 *
 *  Role: 把物理量数值转成显示字符串：普通量域三位小数（≥10 收一位），
 *        极小（<1e-2）/ 极大（≥1e4）走科学计数法，非有限值给占位符。
 *  Callers: views/Setup.tsx、views/SamplingSetup.tsx、views/Workbench.tsx、
 *           viewer/SliceViewport.tsx（原四份逐字重复的局部实现）。
 *
 *  为什么收敛：同一个格式规则曾抄了四份，任何一处微调（比如小数位、
 *  科学计数法阈值）都会让同一类数值在不同页面长得不一样 —— 统计卡里的
 *  ρ 均值和域图角标的范围值必须是同一套读数语言。
 */
export function fmt(v: number): string {
  if (!isFinite(v)) return "—";
  const a = Math.abs(v);
  if (a !== 0 && (a < 1e-2 || a >= 1e4)) return v.toExponential(2);
  return v.toFixed(a < 10 ? 3 : 1);
}
