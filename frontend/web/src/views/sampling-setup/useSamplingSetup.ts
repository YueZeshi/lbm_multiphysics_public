/** 采样配置页的状态与动作 hook（从 views/SamplingSetup.tsx 拆出，P1-10）。
 *
 *  Role: 采样段配置加载/保存、域尺寸与边界条件反推、三相掩码防抖请求、
 *        采样项增删改与选中态、通量默认面/类型推导。
 *  Callers: views/SamplingSetup.tsx（三栏的全部数据与回调）。
 *
 *  为什么拆：SamplingSetup.tsx 单文件混合常量表、hook、三栏 JSX 与域图画布
 *  （888 行，远超 500 行红线）。
 *  effect 顺序与原文件逐条一致（savedTipTimer 清理 → 载入配置 → 掩码防抖）：
 *  载入配置 effect 与掩码 effect 的先后是修过的真实场景，不许换序。
 */
import { useEffect, useMemo, useRef, useState } from "react";
import { api } from "../../lib/api";
import { t, useLang, type Lang } from "../../lib/i18n";
import { useCases } from "../../lib/caseContext";
import { useConfirm } from "../../components/ui/feedback";
import {
  AX_FACE_LABELS,
  BC_FACE_LABELS_AX,
  BC_FACE_LABELS_CART,
  DEFAULT_SECTION,
  FACE_LABELS,
  FLUX_FACES_AX,
  FLUX_FACES_CARTESIAN,
  INLET_BC_TYPES,
  OUTLET_BC_TYPES,
  type SampleItem,
  type SamplingSection,
  type SampleType,
} from "./model";

/** hook 对外暴露的数据与回调（三栏 JSX 的全部输入）。 */
export interface SamplingSetupApi {
  section: SamplingSection;
  domain: { x: number; y: number; z: number };
  dim: number;
  axisym: boolean;
  bcByFace: Record<string, string>;
  species: string[];
  tempOn: boolean;
  /** 当前界面语言：左栏组分列表的分隔符随语言切换。 */
  lang: Lang;
  maskUrl: string | null;
  maskCounts: { fluid: number; solid: number; porous: number } | null;
  maskErr: string | null;
  uniformZ: boolean;
  selIdx: number | null;
  setSelIdx: React.Dispatch<React.SetStateAction<number | null>>;
  planeZ: number | null;
  setPlaneZ: React.Dispatch<React.SetStateAction<number | null>>;
  dirty: boolean;
  saving: boolean;
  savedTip: boolean;
  cfgLoading: boolean;
  error: string | null;
  fieldOptions: string[];
  faceOptions: string[];
  faceLabel: (face: string) => string;
  defaultFace: (type: SampleType) => string;
  fluxKindLabel: (face: string | null | undefined) => string;
  defaultFluxFace: () => string;
  fluxTypeFor: (face: string) => SampleType;
  update: (patch: Partial<SamplingSection>) => void;
  updateItem: (idx: number, patch: Partial<SampleItem>) => void;
  addItem: (kind: string) => void;
  removeItem: (idx: number) => Promise<void>;
  save: () => Promise<void>;
  loadConfig: () => void;
  sel: SampleItem | undefined;
}

export function useSamplingSetup(): SamplingSetupApi {
  const confirmAsk = useConfirm();
  const lang = useLang();
  const { activeCase } = useCases();
  const [section, setSection] = useState<SamplingSection>({ ...DEFAULT_SECTION, items: [] });
  const [domain, setDomain] = useState<{ x: number; y: number; z: number }>({ x: 0.1, y: 0.1, z: 0.1 });
  const [dim, setDim] = useState(2);
  /** 轴对称算例（basic.axisym）：场是 (r, z)，取样面只有轴向两端 */
  const [axisym, setAxisym] = useState(false);
  /** 由 boundaryCondition 反推出的入口/出口所在域面 —— 通量采样面的正确默认值。
   *  历史默认（inlet=x−、outlet=x+）在「右进左出」或上下进出的算例上是错的。 */
  const [bcFaces, setBcFaces] = useState<{ inlet: string | null; outlet: string | null }>({
    inlet: null,
    outlet: null,
  });
  /** 每个域面 → 该面的 flow 边界类型（用于「选通量后显示边界条件 + 预计通量」）。
   *  未列进来的面 = 壁面/对称/零梯度 ⇒ 无通量。 */
  const [bcByFace, setBcByFace] = useState<Record<string, string>>({});
  const [species, setSpecies] = useState<string[]>([]);
  const [tempOn, setTempOn] = useState(false);
  const [geometry, setGeometry] = useState<Record<string, Record<string, unknown>>>({});
  const [solid, setSolid] = useState<Record<string, Record<string, unknown>>>({});
  /** 解析后的三相掩码（data URL）：流体透明 / 固体 / 多孔 */
  const [maskUrl, setMaskUrl] = useState<string | null>(null);
  /** 当前切片的三相计数：用于区分「本算例没定义固体」与「底图没画出来」 */
  const [maskCounts, setMaskCounts] = useState<{ fluid: number; solid: number; porous: number } | null>(null);
  /** 底图请求失败原因（几何/装配不合法时后端 500）——静默吞掉会让域图看起来「就是没有固体」 */
  const [maskErr, setMaskErr] = useState<string | null>(null);
  /** 几何沿 z 均匀：各深度截面相同，拖滑条不会有可见变化 */
  const [uniformZ, setUniformZ] = useState(false);
  const [grid, setGrid] = useState({ nx: 160, ny: 160, nz: 160 });
  const [selIdx, setSelIdx] = useState<number | null>(null);
  /** 3D 放置平面深度：点击域图放置点采样时使用该 z（m） */
  const [planeZ, setPlaneZ] = useState<number | null>(null);
  const [dirty, setDirty] = useState(false);
  const [saving, setSaving] = useState(false);
  const [savedTip, setSavedTip] = useState(false);
  /** 「已保存」提示的定时器句柄：卸载时清理，避免切页后 setState-on-unmounted */
  const savedTipTimer = useRef<number | null>(null);
  /** 初始配置加载中：加载期间中栏显示 loading，避免表单先空闪再填充 */
  const [cfgLoading, setCfgLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(
    () => () => {
      if (savedTipTimer.current != null) window.clearTimeout(savedTipTimer.current);
    },
    [],
  );

  // 载入算例配置：sampling 段 + 域尺寸 + 组分名（供场表达式联想）。
  // 抽成函数是为了让错误卡片上的「重试」能复用同一条加载路径。
  const loadConfig = () => {
    if (!activeCase) {
      setCfgLoading(false);
      return;
    }
    api
      .getConfig(activeCase.id)
      .then((cfg) => {
        const s = (cfg.sampling ?? {}) as Partial<SamplingSection>;
        setSection({
          output_dir: s.output_dir ?? "output/sampling",
          interval: s.interval ?? 1.0,
          clear: s.clear ?? false,
          items: Array.isArray(s.items) ? (s.items as SampleItem[]) : [],
        });
        const space = (cfg.spaceControl ?? {}) as { geometry?: number[]; DX?: number };
        const g = space.geometry ?? [0.1, 0.1, 0.1];
        const dx = space.DX ?? 1e-3;
        const basic = (cfg.basic ?? {}) as { dimension?: number; axisym?: boolean };
        const d = Number(basic.dimension ?? 3);
        setDim(d);
        // 轴对称算例：场是 (r, z)，取样面只有轴向两端
        setAxisym(!!basic.axisym);
        // 入口/出口实际在哪个域面：通量采样的默认面必须跟着它走，
        // 否则「右进左出」的算例会把出口通量采到入口面上（且不报错）。
        const bcs = (cfg.boundaryCondition ?? {}) as Record<string, { flow?: { type?: string } }>;
        const faceMap = basic.axisym ? BC_FACE_LABELS_AX : BC_FACE_LABELS_CART;
        const found: { inlet: string | null; outlet: string | null } = { inlet: null, outlet: null };
        const byFace: Record<string, string> = {};
        for (const [bcName, entry] of Object.entries(bcs)) {
          const ft = entry?.flow?.type;
          if (!ft) continue;
          const face = faceMap[bcName] ?? null;
          if (!face) continue;
          byFace[face] = ft;
          if (INLET_BC_TYPES.has(ft) && !found.inlet) found.inlet = face;
          else if (OUTLET_BC_TYPES.has(ft) && !found.outlet) found.outlet = face;
        }
        setBcFaces(found);
        setBcByFace(byFace);
        setDomain({ x: g[0] ?? 0.1, y: g[1] ?? 0.1, z: d === 2 ? dx : (g[2] ?? 0.1) });
        setGrid({
          nx: Math.max(1, Math.round((g[0] ?? 0.1) / dx)),
          ny: Math.max(1, Math.round((g[1] ?? 0.1) / dx)),
          nz: Math.max(1, Math.round((g[2] ?? 0.1) / dx)),
        });
        const chem = cfg.chemicalProperties as { species?: Record<string, unknown> } | undefined;
        setSpecies(Object.keys(chem?.species ?? {}));
        const mod = (cfg.module ?? {}) as { temperature?: boolean };
        setTempOn(!!mod.temperature);
        setGeometry((cfg.geometry ?? {}) as Record<string, Record<string, unknown>>);
        const ic = cfg.initialCondition as { solid?: Record<string, Record<string, unknown>> } | undefined;
        setSolid((ic?.solid ?? {}) as Record<string, Record<string, unknown>>);
        setError(null);
      })
      .catch((e) => setError(e instanceof Error ? e.message : String(e)))
      .finally(() => setCfgLoading(false));
  };

  useEffect(() => {
    setDirty(false);
    setSelIdx(null);
    setError(null);
    setCfgLoading(true);
    loadConfig();
  }, [activeCase?.id]); // eslint-disable-line react-hooks/exhaustive-deps

  const fieldOptions = useMemo(() => {
    const base = ["rho", "umag", "vx", "vy", "vz"];
    if (tempOn) base.push("TF.S", "TS.S");
    for (const s of species) base.push(`${s}.S`, `${s}.dS`);
    return base;
  }, [species, tempOn]);

  /** 可选取样面：轴对称只有轴向两端（径向面是几何轴而非流动边界）；
   *  2D 无 z 向；3D 六个面全给。留空则回落到求解器的历史默认面。 */
  const faceOptions = useMemo(() => {
    if (axisym) return FLUX_FACES_AX as unknown as string[];
    if (dim === 3) return FLUX_FACES_CARTESIAN as unknown as string[];
    return ["x-", "x+", "y-", "y+"];
  }, [axisym, dim]);

  /** 面 → 本地化标签（渲染期才 t()，字典里存中文原键） */
  const faceLabel = (face: string) => t((axisym ? AX_FACE_LABELS[face] : FACE_LABELS[face]) ?? face);

  /** 通量项的默认面：优先跟随该算例的边界条件（入口/出口实际在哪一面），
   *  找不到才回落到历史语义（入口=左/x−，出口=右/x+；ax 落到轴向两端）。 */
  const defaultFace = (type: SampleType) => {
    const fromBc = type === "inlet_flux" ? bcFaces.inlet : bcFaces.outlet;
    if (fromBc) return fromBc;
    if (axisym) return type === "inlet_flux" ? "z-" : "z+";
    return type === "inlet_flux" ? "x-" : "x+";
  };

  /** 某面的预计通量：入口 / 出口 / 零梯度无通量。
   *  由该面实际的 flow 边界条件判定 —— 选中哪个面就采哪个面（求解器已按 face 取面），
   *  所以这里显示的就是真正会采到的行为，不再是「面和 BC 不一致」的告警。 */
  const fluxKind = (face: string | null | undefined): "inlet" | "outlet" | "none" => {
    if (!face) return "none";
    const ft = bcByFace[face];
    if (INLET_BC_TYPES.has(ft)) return "inlet";
    if (OUTLET_BC_TYPES.has(ft)) return "outlet";
    return "none"; // 壁面 / 对称 / 零梯度 ⇒ 无穿过该面的通量
  };
  /** 预计通量的展示文案 */
  const fluxKindLabel = (face: string | null | undefined) =>
    fluxKind(face) === "inlet" ? t("入口") : fluxKind(face) === "outlet" ? t("出口") : t("零梯度无通量");

  /** 通量项的默认面：优先该算例真实的入口面，其次出口面，最后才回落到历史默认。 */
  const defaultFluxFace = () => bcFaces.inlet ?? bcFaces.outlet ?? (axisym ? "z-" : "x-");
  /** 面 → 具体落盘类型：入口面记 inlet_flux，其余（出口 / 零梯度）记 outlet_flux。
   *  零梯度面没有穿过该面的通量，采出来恒为 0，界面会标明「零梯度无通量」。 */
  const fluxTypeFor = (face: string): SampleType =>
    fluxKind(face) === "inlet" ? "inlet_flux" : "outlet_flux";

  const update = (patch: Partial<SamplingSection>) => {
    setSection((s) => ({ ...s, ...patch }));
    setDirty(true);
  };

  // 解析后的三相掩码随几何/装配/放置平面刷新（防抖 300ms）
  useEffect(() => {
    if (!activeCase) return;
    const t = setTimeout(() => {
      api
        .geometryMask({
          dim,
          nx: grid.nx,
          ny: grid.ny,
          nz: dim === 3 ? grid.nz : 1,
          dx: domain.x / grid.nx,
          geometry,
          solid,
          plane_z: dim === 3 ? planeZ ?? domain.z / 2 : null,
        })
        .then((r) => {
          setMaskUrl(r.png);
          setUniformZ(!!r.uniform_z);
          setMaskCounts({ fluid: r.fluid, solid: r.solid, porous: r.porous });
          setMaskErr(null);
        })
        .catch((e) => {
          // 不要把失败吞成「空白域图」：那样 2D 掩码 500 会表现成「没有固体」
          setMaskUrl(null);
          setMaskCounts(null);
          setMaskErr(e instanceof Error ? e.message : String(e));
        });
    }, 300);
    return () => clearTimeout(t);
  }, [activeCase?.id, dim, geometry, solid, planeZ, domain.x, domain.z, grid]); // eslint-disable-line react-hooks/exhaustive-deps
  const updateItem = (idx: number, patch: Partial<SampleItem>) => {
    setSection((s) => {
      const items = s.items.map((it, i) => (i === idx ? { ...it, ...patch } : it));
      return { ...s, items };
    });
    setDirty(true);
  };

  const addItem = (kind: string) => {
    // 下拉里通量是合并项 "flux"：先定默认面，再由该面的边界条件落到具体类型
    const face = kind === "flux" ? defaultFluxFace() : null;
    const type = (kind === "flux" ? fluxTypeFor(face!) : kind) as SampleType;
    const baseField =
      type === "source_integral" ? species[0] ? `${species[0]}.dS` : "" : dim === 2 ? "rho" : "rho";
    const item: SampleItem = { type, field: baseField, name: `${type}_${section.items.length + 1}` };
    if (type === "point") item.location = dim === 2 ? [domain.x / 2, domain.y / 2] : [domain.x / 2, domain.y / 2, domain.z / 2];
    // 通量项显式写上面：右栏的面选择器/图上的高亮都以它为准
    if (face) item.face = face;
    setSection((s) => ({ ...s, items: [...s.items, item] }));
    setSelIdx(section.items.length);
    setDirty(true);
  };

  const removeItem = async (idx: number) => {
    // 危险操作先确认（机制见 feedback.tsx confirmAsk，用法同 Setup.tsx 删算例）
    const it = section.items[idx];
    const label = it?.name || `${it?.type ?? "point"}_${idx + 1}`;
    if (!(await confirmAsk({ message: t("删除采样项「{name}」？删除后需保存才生效。", { name: label }), confirmLabel: t("删除") })))
      return;
    setSection((s) => ({ ...s, items: s.items.filter((_, i) => i !== idx) }));
    // 删非选中项时保持当前选中（索引左移一位），避免编辑目标被无谓清空
    setSelIdx((cur) => {
      if (cur == null) return null;
      if (cur === idx) return null;
      return cur > idx ? cur - 1 : cur;
    });
    setDirty(true);
  };

  const save = async () => {
    if (!activeCase) return;
    setSaving(true);
    setError(null);
    try {
      const cfg = await api.getConfig(activeCase.id);
      // 通量项把面**显式写进 YAML**：求解器的缺省面是历史默认（x±），
      // 若不落盘，界面显示的面与运行时实际用的面会不一致。
      const items = section.items.map((it, i) => {
        const out: SampleItem = { ...it, name: it.name || `${it.type}_${i + 1}` };
        if (it.type === "inlet_flux" || it.type === "outlet_flux") out.face = it.face ?? defaultFace(it.type);
        return out;
      });
      cfg.sampling = { ...section, items };
      await api.patchConfig(activeCase.id, cfg);
      setDirty(false);
      setSavedTip(true);
      if (savedTipTimer.current != null) window.clearTimeout(savedTipTimer.current);
      savedTipTimer.current = window.setTimeout(() => setSavedTip(false), 2500);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setSaving(false);
    }
  };

  const sel = selIdx != null ? section.items[selIdx] : undefined;

  return {
    section,
    domain,
    dim,
    axisym,
    bcByFace,
    species,
    tempOn,
    lang,
    maskUrl,
    maskCounts,
    maskErr,
    uniformZ,
    selIdx,
    setSelIdx,
    planeZ,
    setPlaneZ,
    dirty,
    saving,
    savedTip,
    cfgLoading,
    error,
    fieldOptions,
    faceOptions,
    faceLabel,
    defaultFace,
    fluxKindLabel,
    defaultFluxFace,
    fluxTypeFor,
    update,
    updateItem,
    addItem,
    removeItem,
    save,
    loadConfig,
    sel,
  };
}
