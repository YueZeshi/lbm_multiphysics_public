/** Setup 页的纯数据与纯函数：模板 / 几何元数据 / 错误文本 / 序列化。
 *  Role: 从 Setup.tsx（2558 行）拆出的无状态层——模板常量、几何参数字段表、
 *        错误消息构造、表单序列化、数值守卫。
 *  Callers: views/Setup.tsx、views/setup/GeometryCanvas.tsx（ZoneParamEditor）、
 *           views/setup/WorkspacePicker.tsx（errText）。
 *
 *  为什么拆：Setup.tsx 一个文件混合了 5 个关注点（甲方评审 P1-10）。
 *  这层零 React 依赖，可单独单测；改动不会波及渲染层。
 */
import { isApiError } from "../../lib/api";
import type { CaseCreateRequest } from "../../lib/types";

export const errText = (e: unknown) => (e instanceof Error ? e.message : String(e));

/** 保存失败的消息：后端 422 的结构化 errors[] 校验列表逐条带上
 *  （api.ts 已把 detail = {message, errors[]} 解析进 ApiError.payload），
 *  其余错误取 message。主 CTA 不允许只有 finally 没有 catch（P0-2）。 */
export const saveErrText = (e: unknown): string =>
  isApiError(e)
    ? e.payload?.errors?.length
      ? `${e.message}\n· ${e.payload.errors.join("\n· ")}`
      : e.message
    : errText(e);

/** 草稿存取用的表单序列化（key 顺序稳定，保证能与基线逐字节可比）。 */
export const serializeForm = (f: CaseCreateRequest) => JSON.stringify(f);

/** 圆柱绕流模板：2D 通道绕流（Re≈80，涡脱落区）与 3D 展向圆柱。 */
export const CYLINDER_2D: CaseCreateRequest = {
  name: "cylinder_2d",
  dim: 2,
  axisym: false,
  invert_solid: false,
  run_mode: "transient",
  ss_check_interval: 0.1,
  ss_vel_tol: 1e-6,
  ss_temp_tol: 0.01,
  nx: 160,
  ny: 80,
  nz: 1,
  dx: 1e-4,
  dt: 2e-5,
  arch: "cpu",
  streaming: "ab",
  collision: "bgk",
  viscosity: 1e-5,
  steps: 10000,
  temperature: false,
  chemistry: false,
  porous_media: false,
  radiation: false,
  bc: { left: "inlet", right: "outlet", down: "symmetric", up: "symmetric" },
  inlet_velocity: [0.5, 0, 0],
  geometry: {
    cylinder1: {
      type: "cylinder",
      center: [0.004, 0.004, 5e-4],
      radius: 8e-4,
      height: 0.01,
      axis: [0, 0, 1],
    },
  },
};

export const CYLINDER_3D: CaseCreateRequest = {
  name: "cylinder_3d",
  dim: 3,
  axisym: false,
  invert_solid: false,
  run_mode: "transient",
  ss_check_interval: 0.1,
  ss_vel_tol: 1e-6,
  ss_temp_tol: 0.01,
  nx: 120,
  ny: 40,
  nz: 40,
  dx: 1e-4,
  dt: 2e-5,
  arch: "cpu",
  streaming: "ab",
  collision: "bgk",
  viscosity: 1e-5,
  steps: 2000,
  temperature: false,
  chemistry: false,
  porous_media: false,
  radiation: false,
  bc: {
    left: "inlet",
    right: "outlet",
    down: "symmetric",
    up: "symmetric",
    forward: "symmetric",
    back: "symmetric",
  },
  inlet_velocity: [0.5, 0, 0],
  geometry: {
    cylinder1: {
      type: "cylinder",
      center: [0.003, 0.002, 0.002],
      radius: 6e-4,
      height: 0.004,
      axis: [0, 1, 0],
    },
  },
};

export const PRIMITIVES = [
  { type: "box", label: "长方体" },
  { type: "cylinder", label: "圆柱" },
  { type: "sphere", label: "球体" },
];

export const BC_TYPES = ["inlet", "outlet", "wall", "inlet_flowrate", "outlet_convective", "symmetric"];

/** 轴对称面语义：left=轴线 r=0、right=外缘 R、down/up=轴向端面（DEVELOPMENT.md 语义备忘）。 */
export const AX_FACE_LABELS: Record<string, string> = {
  left: "left (轴线 r=0)",
  right: "right (外缘 R)",
  down: "down (轴向 z=0)",
  up: "up (轴向 z=L)",
};

/** 尺寸显示等数值格式统一走 lib/fmt（原四份重复实现的收敛点）。
 *  输入值去浮点噪声（0.30000000000000004 → 0.3）。 */
export const clean6 = (v: number) => Number(v.toFixed(6));

export const PARAM_FIELDS: Record<string, { key: string; label: string; unit: string; vec: number }[]> = {
  box: [
    { key: "center", label: "中心", unit: "m", vec: 3 },
    { key: "size", label: "尺寸", unit: "m", vec: 3 },
    { key: "rotate", label: "旋转", unit: "°", vec: 3 },
  ],
  sphere: [
    { key: "center", label: "中心", unit: "m", vec: 3 },
    { key: "radius", label: "半径", unit: "m", vec: 0 },
  ],
  cylinder: [
    { key: "center", label: "中心", unit: "m", vec: 3 },
    { key: "radius", label: "半径", unit: "m", vec: 0 },
    { key: "height", label: "高", unit: "m", vec: 0 },
    { key: "axis", label: "轴向", unit: "—", vec: 3 },
  ],
  stl: [
    { key: "translate", label: "平移", unit: "m", vec: 3 },
    { key: "scale", label: "缩放", unit: "×", vec: 0 },
    { key: "rotate", label: "旋转", unit: "°", vec: 3 },
  ],
};


export const num0 = (v: unknown) => (typeof v === "number" && isFinite(v) ? v : 0);
export const vec0 = (v: unknown, i: number) => {
  const a = Array.isArray(v) ? v : [];
  return num0(a[i]);
};


