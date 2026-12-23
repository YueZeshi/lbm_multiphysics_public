/** 后处理工作台共享常量与纯函数（从 Workbench.tsx 拆出，P1-10 / R18）。 */

/** 视图模式：label 存中文原键，渲染时再 t()。
 *  不要在模块作用域调 t()——那是 import 时求值，会固化在初次加载的语言上，
 *  之后切换语言这些标签不会跟着变。 */
export const VIEW_MODES = [
  { value: "slice", label: "切片" },
  { value: "iso", label: "等值线" },
  { value: "stream", label: "流线" },
  { value: "vector", label: "矢量" },
] as const;

export const CMAP_PRESETS = ["inferno", "turbo", "jet", "viridis", "plasma", "coolwarm"];

/** 相机视角（度）→ 视线法向单位向量。 */
export function cameraNormal(cam: { theta: number; phi: number }): [number, number, number] {
  return [
    Math.cos((cam.phi * Math.PI) / 180) * Math.cos((cam.theta * Math.PI) / 180),
    Math.cos((cam.phi * Math.PI) / 180) * Math.sin((cam.theta * Math.PI) / 180),
    Math.sin((cam.phi * Math.PI) / 180),
  ];
}
