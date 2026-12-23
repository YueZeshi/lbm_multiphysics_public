/** 采样配置页的纯数据与纯函数（从 views/SamplingSetup.tsx 拆出，P1-10）。
 *  Role: 采样类型 / 取样面 / 面标签等常量表，SampleItem 与 SamplingSection 类型，
 *        通量类型合并判定，列表/画布的稳定 key 生成。
 *  Callers: views/SamplingSetup.tsx、views/sampling-setup/useSamplingSetup.ts、
 *           views/sampling-setup/SamplingDomainCanvas.tsx（FACE_COLORS/itemKey）、
 *           views/sampling-setup/SamplingLeftRail.tsx（SAMPLE_TYPES/sampleTypeLabel）、
 *           views/sampling-setup/SamplingItemEditor.tsx（isFluxType）。
 *
 *  为什么拆：SamplingSetup.tsx 单文件混合常量表、hook、三栏 JSX 与域图画布
 *  （888 行，远超 500 行红线）。这层零 React 依赖，可单独单测。
 */
import { t } from "../../lib/i18n";

/** 下拉里「入口通量 / 出口通量」合并成一项「通量」：
 *  选面即决定入/出口，底层仍落盘成求解器契约里的 inlet_flux / outlet_flux。 */
const SAMPLE_TYPES = [
  { value: "point", label: "点采样" },
  { value: "global_integral", label: "全局积分" },
  { value: "flux", label: "通量" },
  { value: "source_integral", label: "组分产率" },
] as const;

/** 实际落盘 / 求解器识别的类型（不含仅用于下拉的合并项 "flux"）。 */
type SampleType = "point" | "global_integral" | "source_integral" | "inlet_flux" | "outlet_flux";

/** 两个通量类型在界面上合并展示 */
const FLUX_TYPE_SET = new Set(["inlet_flux", "outlet_flux"]);
const isFluxType = (v?: string | null) => FLUX_TYPE_SET.has(v ?? "");

/** 采样类型的展示名（左栏列表用）：走 t() 才能随界面语言切换。 */
const sampleTypeLabel = (type?: string | null) => {
  const ty = SAMPLE_TYPES.find((x) => x.value === type);
  if (ty) return t(ty.label);
  return isFluxType(type) ? t("通量") : (type ?? "");
};

/** 通量采样的取样面。求解器 `_parse_flux_face` 只接受这几个字面量；
 *  轴对称算例的场是 (r, z)，径向面是几何而非流动边界，故只有轴向两面。
 *  留空 = 让求解器用历史默认（2D/3D 的 x 两端、ax 的轴向两端）。 */
const FLUX_FACES_CARTESIAN = ["x-", "x+", "y-", "y+", "z-", "z+"] as const;
const FLUX_FACES_AX = ["z-", "z+"] as const;

/** 面 → 中文原键（渲染时才 t()）。 */
const FACE_LABELS: Record<string, string> = {
  "x-": "左边界 X−",
  "x+": "右边界 X+",
  "y-": "下边界 Y−",
  "y+": "上边界 Y+",
  "z-": "后边界 Z−",
  "z+": "前边界 Z+",
};
const AX_FACE_LABELS: Record<string, string> = {
  "z-": "轴向低端 Z−",
  "z+": "轴向高端 Z+",
};

/** boundaryCondition 的面名 → 域面标签（见 docs/config/bc.md）。
 *  轴对称算例的 left/right 是径向（几何轴 r=0 / 外缘 r=R）而不是流动边界，
 *  轴向两端才是 down (z=0) / up (z=L)。 */
const BC_FACE_LABELS_CART: Record<string, string> = {
  left: "x-",
  right: "x+",
  down: "y-",
  up: "y+",
  forward: "z-",
  back: "z+",
};
const BC_FACE_LABELS_AX: Record<string, string> = { down: "z-", up: "z+" };

/** 算入口/出口的 flow 边界类型（`inlet_flowrate` 也是入口） */
const INLET_BC_TYPES = new Set(["inlet", "inlet_flowrate"]);
const OUTLET_BC_TYPES = new Set(["outlet", "outlet_pressure"]);

/** 面高亮色：入口绿、出口橙（与既有配色一致，两处共用） */
const FACE_COLORS: Record<string, string> = {
  inlet_flux: "rgb(var(--series-2))",
  outlet_flux: "rgb(var(--series-3))",
};

interface SampleItem {
  type: SampleType;
  field: string;
  name?: string;
  /** 取样面（仅 inlet_flux / outlet_flux 使用）；缺省 = 求解器的历史默认面 */
  face?: string;
  location?: number[];
  interval?: number;
}

interface SamplingSection {
  output_dir?: string;
  interval?: number;
  clear?: boolean;
  items: SampleItem[];
}

const DEFAULT_SECTION: SamplingSection = { output_dir: "output/sampling", interval: 1.0, items: [] };

const FIELD_SUGGESTIONS = ["rho", "umag", "vx", "vy", "vz"];

/** 数值格式统一走 lib/fmt（原四份重复实现的收敛点）。 */

/** 列表/画布标记的稳定 key：优先条目自有名称，缺省按类型补序号。
 *  用数组索引当 key 时，删中间项会让后续项整体前移，React 按位置复用
 *  DOM/state，出现「选中的项换了名字」这类错位。 */
const itemKey = (it: SampleItem, i: number) => it.name?.trim() || `${it.type}_${i + 1}`;

export {
  SAMPLE_TYPES,
  type SampleType,
  FLUX_TYPE_SET,
  isFluxType,
  sampleTypeLabel,
  FLUX_FACES_CARTESIAN,
  FLUX_FACES_AX,
  FACE_LABELS,
  AX_FACE_LABELS,
  BC_FACE_LABELS_CART,
  BC_FACE_LABELS_AX,
  INLET_BC_TYPES,
  OUTLET_BC_TYPES,
  FACE_COLORS,
  type SampleItem,
  type SamplingSection,
  DEFAULT_SECTION,
  FIELD_SUGGESTIONS,
  itemKey,
};
