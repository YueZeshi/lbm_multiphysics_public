/** API types — mirror frontend/server/schemas.py one-to-one. */

export type RunStatus =
  | "idle"
  | "starting"
  | "running"
  | "paused"
  | "finished"
  | "failed"
  | "killed";

export interface CaseSummary {
  id: string;
  name: string;
  dimension: number;
  arch: string;
  streaming: string;
  collision: string;
  steps: number;
  created_at: string;
  updated_at: string;
  config_path: string;
  status: RunStatus;
  /** 轴对称求解器标记（basic.axisym），列表页用于「2D AX」徽标 */
  axisym?: boolean;
}

/** 装配序列步骤：几何体或全局反选操作（顺序 = 求解器施加顺序）。 */
export type AssemblyStep = { kind: "zone"; key: string } | { kind: "invert" };

/** 黏度记录（flowProperties.viscosity）。
 *  YAML 里它是结构不是标量：constant 用 value（运动黏度 m²/s），
 *  sutherland 用 As + Ts，mixture 只武装模型、真正记录在逐物种。
 *  词汇表与 src/LBM/config/_case_factory.py 的守卫一致。 */
export type ViscosityRecord =
  | { type: "constant"; value: number }
  | { type: "sutherland"; As: number; Ts: number }
  | { type: "mixture" };

/** 可压缩性模型（flowProperties.eos）。
 *  ideal_gas 于 2026-10-20 改名为 compressible —— 这个开关从不闭合 p = ρRT，
 *  它只挑选载 rho 的平衡态与动力黏度分支。 */
export type EosType = "compressible" | "incompressible" | "vanderwaals";

/** 气相导热记录（thermalPropertiesFluid.conductivity）。
 *  eucken 仅 ax：k = μ(T)·Cv(T)·(1.32 + 1.77·R/Cv)，由逐物种黏度记录
 *  与 NASA7 容量导出，2D/3D 会被求解器拒绝。 */
export type FluidConductivityType = "constant" | "polynomial" | "mixture" | "eucken";

/** 辐射模型（radiationProperties.type）。rosseland 需要给出颗粒直径 dp。 */
export type RadiationType = "mean_temp" | "ramp" | "rosseland" | "none";

/** POST /cases/parse 的返回：只读解析结果（导入对话框预览）。 */
export interface CaseParseResult {
  ok: boolean;
  config: Record<string, unknown> | null;
  summary: {
    name?: string | null;
    dimension?: number | null;
    arch?: string | null;
    collision?: string | null;
    streaming?: string | null;
    dx?: number | null;
    dt?: number | null;
    grid?: number[];
    steps?: number;
    viscosity?: number | null;
    eos?: string | null;
    /** 导入预览要能看出这是不是轴对称算例（后端 summarise_config 现已输出） */
    axisym?: boolean;
    modules?: string[];
    zones?: number;
    solid_entries?: number;
  };
  errors: string[];
  warnings: string[];
}

/** POST /cases/import 的返回：新算例 + 归一化后的 YAML + 校验提示。 */
export interface CaseImportResult {
  case: CaseSummary;
  yaml: string;
  warnings: string[];
  /** 名称与工作区已有算例撞车、被自动加后缀时为 true */
  renamed: boolean;
  /** 请求 overwrite=true 且命中同名算例、就地覆盖时为 true（此时不新建） */
  overwritten: boolean;
}

export interface CaseCreateRequest {
  name: string;
  dim: number;
  /** 轴对称模式：dim=2 且 axisym=true → LBM_ax（r-z 半平面） */
  axisym: boolean;
  /** 运行模式：transient=跑满总步数；steady=稳态收敛检测（容差内提前停止） */
  run_mode: "transient" | "steady";
  /** 收敛检查间隔（物理秒） */
  ss_check_interval: number;
  /** 稳态速度容差（LU，相邻检查间 |Δu_max|） */
  ss_vel_tol: number;
  /** 稳态温度容差（K） */
  ss_temp_tol: number;
  /** 旧版全局反选开关（solid 序列末尾追加 invert）；新 UI 用 assembly 表达 */
  invert_solid: boolean;
  nx: number;
  ny: number;
  nz: number;
  dx: number;
  dt: number;
  arch: string;
  streaming: "ab" | "aa" | "slbm";
  collision: "bgk" | "mrt";
  /** 黏度：标量 = constant 记录的运动黏度；对象 = 原样透传的完整记录。
   *  只收标量会让 sutherland 算例在“打开 → 保存”这一趟里静默退化成 constant。 */
  viscosity: number | ViscosityRecord;
  /** 可压缩性模型（flowProperties.eos）。ideal_gas 已于 2026-10-20 改名 */
  eos?: EosType;
  /** 压力台账总开关（basic.pressureEvolution），ax 专有 */
  pressure_evolution?: boolean;
  /** 压力台账的源动量子键；仅在 pressure_evolution 打开时有意义 */
  pressure_source_momentum?: boolean;
  /** 气相体积热容口径（basic.fluidCapacityVolumetric） */
  fluid_capacity_volumetric?: boolean;
  /** 气相导热记录（thermalPropertiesFluid.conductivity）；eucken 仅 ax */
  fluid_conductivity?: Record<string, unknown>;
  /** 辐射模型记录（radiationProperties）：mean_temp / ramp / rosseland / none */
  radiation_properties?: Record<string, unknown>;
  steps: number;
  temperature: boolean;
  chemistry: boolean;
  porous_media: boolean;
  radiation: boolean;
  bc: Record<string, string>;
  /** 按面边界数值：face → {velocity: [m/s…]} 或 {rho: LU}；写 YAML 时换算 */
  bc_values?: Record<string, { velocity?: number[]; rho?: number }>;
  inlet_velocity: number[];
  body_force?: number[] | null;
  initial_velocity?: number[] | null;
  geometry: Record<string, Record<string, unknown>>;
  /** 装配序列：solid 条目施加顺序，可交错 invert 操作；缺省按 geometry 字典顺序 */
  assembly?: AssemblyStep[];
  /** 轴向闭合补偿（basic.dragSeedCompensation）：多孔阻力轴向密度亏空修正 */
  drag_seed_compensation?: boolean;
  /** 轴闭合补偿（basic.wallMassProjection）：NEES 盖章 H 排空修正 */
  wall_mass_projection?: boolean;
}

export interface RunSummary {
  run_id: string;
  case_id: string;
  status: RunStatus;
  started_at?: string | null;
  finished_at?: string | null;
  config_path: string;
  output_dir?: string | null;
  exit_code?: number | null;
  /** simulation = 仿真运行；aot = AOT 工件导出（构建动作） */
  kind?: string;
}

/** GET /runs/{case_id}/aot：AOT 工件状态 + 清单摘要。 */
export interface AotStatus {
  dir: string;
  exported: boolean;
  active_run?: { run_id: string; status: string; started_at?: string | null } | null;
  kernels?: number;
  fields?: number;
  excluded_kernels?: number;
  excluded_fields?: number;
  taichi?: string;
  arch?: string;
  has_fingerprint?: boolean;
  /** manifest.json mtime（epoch 秒） */
  exported_at?: number | null;
}

/** POST /runs/{case_id}/aot/check：config ↔ 工件指纹校验结果。 */
export interface AotCheckResult {
  ok: boolean;
  message?: string;
  kernels?: number;
  fields?: number;
  taichi?: string;
  arch?: string;
}

export interface RunProgress {
  run_id: string;
  status: RunStatus;
  step: number;
  total_steps: number;
  sim_time: number;
  end_time: number;
  percent: number;
  mlups: number;
  step_ms: number;
  compile_s?: number | null;
  /** 稳态模式：最近一次收敛检查的速度增量 |Δu_max|（LU） */
  du?: number | null;
  /** 稳态模式：最近一次收敛检查的温度增量 |ΔT_max|（K） */
  dT?: number | null;
  /** 稳态运行模式（预计结束时间显示为「最晚」） */
  steady?: boolean;
  /** 求解阶段：初始化求解器 / Taichi JIT 编译中 / 求解中 */
  phase: string;
  /** 当前阶段开始的 epoch 秒（前端实时计算已用时） */
  phase_since?: number | null;
  eta_s?: number | null;
  rho?: number | null;
  vmax?: number | null;
  tmax?: number | null;
  /** 求解器报出过 NaN/Inf（此时上面的诊断量已被后端置 null）；HTTP 无法承载
   *  非有限浮点，故由本标志转达「诊断异常」而不是让监控接口 500。 */
  nonfinite?: boolean;
  message?: string | null;
}

export interface LogLine {
  ts: string;
  level: "INFO" | "WARN" | "ERROR" | "DEBUG";
  text: string;
}

export interface FieldDescriptor {
  key: string;
  label: string;
  group: string;
  unit: string;
  enabled: boolean;
}

export interface FrameInfo {
  step: number;
  time: number;
  file: string;
}

export interface SliceExtent {
  labels: string[];
  min: number[];
  max: number[];
}

/** One 2D slice — data is base64 little-endian float32, row-major (row 0 = top). */
export interface SliceResponse {
  field: string;
  axis: string;
  index: number;
  pos: number;
  step: number;
  time: number;
  width: number;
  height: number;
  unit: string;
  data: string;
  range: [number, number];
  dims: [number, number, number];
  extent: SliceExtent;
}

/** 等值线/流线/矢量叠加层 — 坐标为切片平面上的分数坐标（v 自下而上）。 */
export interface OverlayData {
  field: string;
  axis: string;
  index: number;
  size: [number, number];
  /** 每条等值线为 [[h, v], …] 分数点列。 */
  contours: number[][][];
  /** [h, v, dirH, dirV, magRel] 归一化方向 + 相对幅值。 */
  arrows: number[][];
  /** 流线：[[[h, v], …], …]。 */
  streams: number[][][];
  extent: SliceExtent;
  step: number;
}

/** 用户自定义采样序列（solver sampling CSV 的解析结果）。 */
export interface SamplingSeries {
  name: string;
  type: "point" | "global_integral" | "source_integral" | "outlet_flux" | "inlet_flux" | string;
  file: string;
  columns: string[];
  rows: number[][];
  meta: string;
}

export interface DocNode {
  id: string;
  title: string;
  path: string;
  group: string;
  children?: DocNode[];
}

export interface DocPage {
  id: string;
  title: string;
  path: string;
  markdown: string;
  toc: { level: string; text: string; anchor: string }[];
  prev?: string | null;
  next?: string | null;
  /** 实际提供的语言；null = 该目录命名混杂、后端不宣称（不提示译文缺失）。 */
  lang?: string | null;
  /** 请求的语言（UI 语言）。lang 与它不同 = 后端回退了，应提示「暂无译文」。 */
  requested_lang?: string;
}

export interface StlUploadResponse {
  id: string;
  filename: string;
  path: string;
  triangles: number;
  bounds: { min: number[]; max: number[] };
  size_bytes: number;
}

export interface GeometryPreviewResponse {
  total: number;
  fluid: number;
  solid: number;
  solid_ratio: number;
  quality: number;
}

export interface WsMessage {
  type: "snapshot" | "log" | "progress" | "status" | "error";
  data: unknown;
}

/** 真实主机能力（/api/system/info）— 取代写死的 "RTX 4090" 之类占位。 */
export interface GpuInfo {
  index: number;
  name: string;
  memory_total_mb: number | null;
  utilization_pct: number | null;
}

export interface SystemInfo {
  host: string;
  platform: string;
  cpu: { name: string; cores: number | null };
  memory_total_mb: number | null;
  gpus: GpuInfo[];
  gpu_count: number;
  accelerator: boolean;
  taichi_installed: boolean;
  detector: string;
}
