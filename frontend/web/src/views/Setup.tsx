/** 几何与边界 Setup: primitives · STL import · geometry preview · domain · BC · YAML + "?" docs links. */
import { useEffect, useRef, useState } from "react";
import { useNavigate, useParams } from "react-router-dom";
import { api } from "../lib/api";
import { t } from "../lib/i18n";
import { useCases } from "../lib/caseContext";
import type {
  AssemblyStep,
  CaseCreateRequest,
  EosType,
  FluidConductivityType,
  GeometryPreviewResponse,
  RadiationType,
  StlUploadResponse,
  ViscosityRecord,
} from "../lib/types";
import { Button, Card, Chip, FieldRow, NumberInput, Segmented, Toggle } from "../components/ui/primitives";
import YamlImportDialog from "../components/YamlImportDialog";
import { copyText, downloadText, isYamlFile, yamlFileName } from "../lib/yamlIo";

const errText = (e: unknown) => (e instanceof Error ? e.message : String(e));

/** 圆柱绕流模板：2D 通道绕流（Re≈80，涡脱落区）与 3D 展向圆柱。 */
const CYLINDER_2D: CaseCreateRequest = {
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

const CYLINDER_3D: CaseCreateRequest = {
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

const PRIMITIVES = [
  { type: "box", label: "长方体" },
  { type: "cylinder", label: "圆柱" },
  { type: "sphere", label: "球体" },
];

const BC_TYPES = ["inlet", "outlet", "wall", "inlet_flowrate", "outlet_convective", "symmetric"];

/** 轴对称面语义：left=轴线 r=0、right=外缘 R、down/up=轴向端面（DEVELOPMENT.md 语义备忘）。 */
const AX_FACE_LABELS: Record<string, string> = {
  left: "left (轴线 r=0)",
  right: "right (外缘 R)",
  down: "down (轴向 z=0)",
  up: "up (轴向 z=L)",
};

/** 尺寸显示：小数值用科学计数，避免 5e-4 这类量级显示为 0.000。 */
const fmt = (v: number) => (v === 0 ? "0.000" : Math.abs(v) >= 0.01 ? v.toFixed(3) : v.toExponential(2));
/** 输入值去浮点噪声（0.30000000000000004 → 0.3）。 */
const clean6 = (v: number) => Number(v.toFixed(6));

/** 规范化装配序列：补齐未登记的几何体、剔除已删除的引用。
 *  表单未显式记录 assembly 时（新表单/模板/旧算例）按 geometry 字典顺序展开，
 *  与旧版「无 assembly 即按区域顺序」的语义一致。
 */
const normAssembly = (f: CaseCreateRequest): AssemblyStep[] => {
  const steps: AssemblyStep[] = f.assembly?.length ? f.assembly.filter((s) => !!s) : [];
  for (const key of Object.keys(f.geometry ?? {})) {
    if (!steps.some((s) => s.kind === "zone" && s.key === key)) steps.push({ kind: "zone", key });
  }
  return steps.filter((s) => s.kind === "invert" || !!f.geometry[s.key]);
};

export function Setup() {
  const { activeCase, setActiveCase, startNewCase, newModeRef, refresh, cases } = useCases();
  const navigate = useNavigate();
  const params = useParams();
  const fileRef = useRef<HTMLInputElement>(null);

  const DEFAULT_FORM: CaseCreateRequest = {
    name: "thick_particle_3d",
    dim: 3,
    axisym: false,
    invert_solid: false,
    run_mode: "transient",
     ss_check_interval: 0.1,
     ss_vel_tol: 1e-6,
     ss_temp_tol: 0.01,
    nx: 32,
    ny: 32,
    nz: 32,
    dx: 5e-4,
    dt: 1e-3,
    arch: "cpu",
    streaming: "ab",
    collision: "bgk",
    viscosity: 1e-5,
    steps: 1000,
    temperature: false,
    chemistry: false,
    porous_media: false,
    radiation: false,
    bc: { left: "inlet", right: "outlet", down: "wall", up: "wall", forward: "wall", back: "wall" },
    inlet_velocity: [0.1, 0, 0],
    geometry: {},
  };

  const [form, setForm] = useState<CaseCreateRequest>(DEFAULT_FORM);
  const [yaml, setYaml] = useState("");
  // 预览失败必须看得见：旧实现把 .catch 吞干净，于是 DX=0 这类不合法输入下
  // 「配置预览」停在上一份 YAML 上，页面其他地方（尺寸/格子粘度）也跟着显示
  // 旧值 —— 用户以为表单生效了，其实保存的是别的东西。
  const [previewErr, setPreviewErr] = useState<string | null>(null);
  const [preview, setPreview] = useState<GeometryPreviewResponse | null>(null);
  const [stls, setStls] = useState<StlUploadResponse[]>([]);
  const [busy, setBusy] = useState(false);
  const [saved, setSaved] = useState(false);
  /** 网格数 / 尺寸+分辨率 两种设定方式 */
  const [gridMode, setGridMode] = useState<"cells" | "size">("cells");
  /** 当前选中的几何体（画布点选或列表点选），驱动参数编辑卡片 */
  const [selZone, setSelZone] = useState<string | null>(null);
  /** 当前选中的反选操作（装配序列中的序号），驱动反选说明卡片 */
  const [selInv, setSelInv] = useState<number | null>(null);
  /** 编辑模式：表单从某个已有算例载入，「进入监控/保存草稿」回写该算例而非新建 */
  const [editingId, setEditingId] = useState<string | null>(null);
  const loadedForRef = useRef<string | null>(null);
  /** 多工作区：分组列表 + 折叠状态（missing = 路径在本机不存在，多为换机迁移残留） */
  const [wsList, setWsList] = useState<
    { path: string; name: string; cases: number; active: boolean; missing?: boolean; case_items: { id: string; name: string; dimension: number; axisym?: boolean }[] }[]
  >([]);
  const [collapsedWs, setCollapsedWs] = useState<Set<string>>(new Set());
  /** YAML 导入对话框；dropFiles 承载整页拖拽投递的文件 */
  const [importOpen, setImportOpen] = useState(false);
  const [dropFiles, setDropFiles] = useState<File[] | undefined>(undefined);
  const [dragDepth, setDragDepth] = useState(0);
  /** 轻量回执：导入/导出/复制的结果提示，3s 自动消失 */
  const [toast, setToast] = useState<{ text: string; tone: "success" | "error" } | null>(null);
  /** 导出范围：full = 当前表单完整配置；zone = 只保留选中几何体的单实体配置 */
  const [exportScope, setExportScope] = useState<"full" | "zone">("full");
  const showToast = (text: string, tone: "success" | "error" = "success") => {
    setToast({ text, tone });
    window.setTimeout(() => setToast((cur) => (cur?.text === text ? null : cur)), 3000);
  };

  const openImport = (files?: File[]) => {
    setDropFiles(files);
    setImportOpen(true);
  };

  const loadWs = () => {
    api
      .workspaces()
      .then((w) => {
        setWsList(w.workspaces);
        // 多工作区时默认折叠非活动区
        setCollapsedWs(
          new Set(w.workspaces.filter((x) => !x.active && w.workspaces.length > 1).map((x) => x.path)),
        );
      })
      .catch(() => {});
  };
  useEffect(loadWs, []);

  const openCase = async (ws: { path: string; active: boolean }, caseId: string) => {
    if (ws.active) {
      const c = cases.find((x) => x.id === caseId);
      if (c) setActiveCase(c);
      return;
    }
    // 跨工作区：先切换，再选中新工作区里的目标算例
    try {
      await api.switchWorkspace(ws.path);
      const list = await api.listCases();
      refresh();
      loadWs();
      setActiveCase(list.find((x) => x.id === caseId) ?? null);
    } catch (e) {
      window.alert(errText(e));
    }
  };

  /** 项目重命名：双击活动工作区的算例名进入内联编辑。 */
  const [renamingId, setRenamingId] = useState<string | null>(null);
  const [renameDraft, setRenameDraft] = useState("");
  const commitRename = async () => {
    const id = renamingId;
    if (!id) return;
    setRenamingId(null);
    const name = renameDraft.trim();
    if (!name) return;
    try {
      const updated = await api.renameCase(id, name);
      if (activeCase?.id === id) setActiveCase(updated);
      await refresh();
      loadWs();
    } catch (e) {
      window.alert(errText(e));
    }
  };

  const onDeleteCase = async (id: string) => {
    if (!window.confirm(t("删除该算例？其配置与输出目录将一并移除。"))) return;
    try {
      const res = await api.deleteCase(id);
      // 索引条目已删但目录残留（宿主沙箱的安全删除守卫会拦截大目录删除）。
      // 这不是请求失败，但必须如实说明，否则用户以为磁盘已清空。
      if (res && res.dir_removed === false) {
        showToast(t("算例已删除，但目录仍留在磁盘上（被安全删除策略拦截），可手动清理。"), "error");
      }
    } catch (e) {
      window.alert(errText(e));
    }
    await refresh();
    loadWs();
  };

  /** 列表行导出：取该算例**已存盘**的 config.yaml（与表单当前值无关）。
   *  只对当前工作区的算例可用 —— 非活动工作区的算例不在后端索引里，取不到。 */
  const onExportCase = async (id: string, name: string) => {
    try {
      const text = await api.getYaml(id);
      if (!text.trim()) {
        showToast(t("该算例尚无已存盘配置"), "error");
        return;
      }
      const file = yamlFileName(name);
      downloadText(file, text);
      showToast(t("已导出 {{file}}").replace("{{file}}", file));
    } catch (e) {
      showToast(errText(e), "error");
    }
  };

  const [pickerOpen, setPickerOpen] = useState(false);
  const addWorkspace = () => setPickerOpen(true);
  const onPickerPick = async (p: string) => {
    setPickerOpen(false);
    try {
      await api.addWorkspace(p);
      await api.switchWorkspace(p);
      refresh();
      setActiveCase(null); // 交给 App 在新工作区算例中自动选择
      loadWs();
    } catch (e) {
      window.alert(errText(e));
    }
  };

  const switchWorkspace = async (ws: { path: string; active: boolean }) => {
    try {
      await api.switchWorkspace(ws.path);
      refresh();
      setActiveCase(null); // 交给 App 在新工作区算例中自动选择
      loadWs();
    } catch (e) {
      window.alert(errText(e));
    }
  };

  const removeWorkspaceEntry = async (ws: { path: string; name: string }) => {
    if (!window.confirm(t("从列表移除工作区？(不会删除磁盘文件)"))) return;
    try {
      await api.removeWorkspace(ws.path);
      loadWs();
    } catch (e) {
      window.alert(errText(e));
    }
  };

  // 回显算例配置：优先路由参数，其次当前选中算例（刚改过的算例切回几何页可继续编辑）
  // 新建模式下跳过——用户点了"＋新建"，自动回填会把旧算例覆盖回表单
  useEffect(() => {
    if (newModeRef.current) return;
    const cid = params.caseId ?? activeCase?.id;
    if (!cid || loadedForRef.current === cid) return;
    loadedForRef.current = cid;
    api
      .getCaseForm(cid)
      .then((kw) => {
        setForm((f) => ({ ...f, ...kw } as CaseCreateRequest));
        setEditingId(cid);
      })
      .catch(() => setEditingId(null));
  }, [params.caseId, activeCase?.id]); // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => {
    // 300ms 防抖：每敲一个键不立刻打两个接口（YAML 预览 + 几何体素化），
    // 输入不卡；旧请求因定时器被取消而自然作废，不会有乱序覆盖
    const t = setTimeout(() => {
      api
        .previewYaml({ ...form, assembly: normAssembly(form), bc_values: normBcValues() })
        .then((r) => {
          setYaml(r.yaml);
          setPreviewErr(null);
        })
        .catch((e) => setPreviewErr(errText(e)));
      api
        .geometryPreview({
          dim: form.dim,
          nx: form.nx,
          ny: form.ny,
          nz: form.nz,
          dx: form.dx,
          geometry: form.geometry,
          assembly: normAssembly(form), // 反选操作影响固体统计，预览按序列算
        })
        .then(setPreview)
        .catch(() => setPreview(null));
    }, 300);
    return () => clearTimeout(t);
  }, [form]);

  const set = <K extends keyof CaseCreateRequest>(k: K, v: CaseCreateRequest[K]) =>
    setForm((f) => ({ ...f, [k]: v }));

  // 尺寸 ↔ 网格数 双向联动。唯一真源是 (nx,ny,nz,dx)：
  //   尺寸 = n * dx；反向 n = round(L / dx)。改任一侧另一侧即时刷新。
  const size = { lx: form.nx * form.dx, ly: form.ny * form.dx, lz: form.nz * form.dx };
  const setSizeAxis = (axis: "nx" | "ny" | "nz", metres: number) =>
    set(axis, Math.max(1, Math.round(metres / Math.max(form.dx, 1e-12))));

  // 格子粘度：ν_lu = ν·dt/dx²，决定驰豫时间 τ = 3ν_lu + 0.5 的位置。
  // viscosity 现在是 number | ViscosityRecord：记录形态下取它的 value（sutherland
  // 没有标量单值，用缺省 1e-5 估显示，仅作稳定性提示、不参与求解）。
  const nuVal =
    typeof form.viscosity === "number"
      ? form.viscosity
      : form.viscosity.type === "constant"
        ? form.viscosity.value
        : 1e-5;
  const nuLu = (nuVal * form.dt) / (form.dx * form.dx);
  // 黏度记录当前取值（渲染期取出，避免 onChange 闭包里丢失判别式收窄）
  const suth =
    typeof form.viscosity === "object" && form.viscosity.type === "sutherland" ? form.viscosity : null;
  const suthAs = suth?.As ?? 1.5e-6;
  const suthTs = suth?.Ts ?? 110.0;
  const constVal = typeof form.viscosity === "number" ? form.viscosity : nuVal;
  const nuWarn = nuLu < 0.001 || nuLu > 0.25;

  // 稳态容差预设归属（仅影响预设按钮高亮，不强制约束输入值）
  const ssPreset = form.ss_vel_tol >= 1e-4 ? "loose" : form.ss_vel_tol <= 1e-8 ? "strict" : "std";

  // ── 按面边界数值 ──
  const bcValOf = (face: string): { velocity?: number[]; rho?: number } => form.bc_values?.[face] ?? {};
  const setBcVal = (face: string, patch: { velocity?: number[]; rho?: number }) =>
    set("bc_values", { ...form.bc_values, [face]: { ...bcValOf(face), ...patch } });
  /** 按当前 BC 类型固化数值（inlet→速度、outlet→ρ），未编辑过的面用默认值。 */
  const normBcValues = (): CaseCreateRequest["bc_values"] => {
    const out: NonNullable<CaseCreateRequest["bc_values"]> = {};
    for (const [face, t] of Object.entries(form.bc)) {
      if (t === "inlet") out[face] = { velocity: bcValOf(face).velocity ?? form.inlet_velocity };
      else if (t === "outlet" || t === "outlet_pressure") out[face] = { rho: bcValOf(face).rho ?? 1.0 };
    }
    return out;
  };

  /** 尺寸模式下改分辨率：锁定 Lx/Ly/Lz，按旧尺寸反推新网格数。 */
  const changeDx = (v: number) => {
    if (!(v > 0)) return;
    if (gridMode === "size") {
      const { lx, ly, lz } = size;
      setForm((f) => ({
        ...f,
        dx: v,
        nx: Math.max(1, Math.round(lx / v)),
        ny: Math.max(1, Math.round(ly / v)),
        nz: f.dim === 2 ? 1 : Math.max(1, Math.round(lz / v)),
      }));
    } else {
      set("dx", v);
    }
  };

  const addPrimitive = (type: string) => {
    // 函数式更新 + 按类型取现有最大编号 +1（box1/cylinder1…），快速连点/删除后再加都不会撞名
    setForm((f) => {
      let mx = 0;
      for (const k of Object.keys(f.geometry)) {
        const m = new RegExp(`^${type}(\\d+)$`).exec(k);
        if (m) mx = Math.max(mx, Number(m[1]));
      }
      const zone = `${type}${mx + 1}`;
      const center = [f.nx * f.dx * 0.5, f.ny * f.dx * 0.5, f.nz * f.dx * 0.5];
      const entry: Record<string, unknown> = { type, role: "concrete" };
      if (type === "box") Object.assign(entry, { center, size: [0.004, 0.004, 0.004], rotate: [0, 0, 0] });
      else if (type === "sphere") Object.assign(entry, { center, radius: 0.002 });
      else if (type === "cylinder")
        Object.assign(entry, { center, radius: 0.002, height: 0.006, axis: [0, 0, 1] });
      setSelZone(zone); // 新增即选中，右侧立即出现参数编辑
      setSelInv(null);
      // 几何体登记进装配序列（追加到末尾 = 最后施加）
      return { ...f, geometry: { ...f.geometry, [zone]: entry }, assembly: [...normAssembly(f), { kind: "zone", key: zone }] };
    });
  };

  /** 修改一个几何体参数；idx=null 为标量字段，否则为向量第 idx 分量。 */
  const setZoneParam = (key: string, field: string, idx: number | null, value: number) => {
    const zone: Record<string, unknown> = { ...form.geometry[key] };
    if (idx == null) zone[field] = value;
    else {
      const arr = [...((zone[field] as number[]) ?? [0, 0, 0])];
      arr[idx] = value;
      zone[field] = arr;
    }
    set("geometry", { ...form.geometry, [key]: zone });
  };

  const removeZone = (key: string) => {
    const g = { ...form.geometry };
    delete g[key];
    setForm((f) => ({ ...f, geometry: g, assembly: normAssembly(f).filter((s) => !(s.kind === "zone" && s.key === key)) }));
    if (selZone === key) setSelZone(null);
  };

  /** 在当前选中项之后插入全局反选操作（无选中则追加到末尾）。 */
  const addInvert = () => {
    const steps = normAssembly(form);
    let at = steps.length;
    if (selZone) {
      const i = steps.findIndex((s) => s.kind === "zone" && s.key === selZone);
      if (i >= 0) at = i + 1;
    } else if (selInv != null && selInv <= steps.length) {
      at = selInv + 1;
    }
    steps.splice(at, 0, { kind: "invert" });
    setSelZone(null);
    setSelInv(at);
    set("assembly", steps);
  };

  /** 装配序列内上/下移动一步（顺序 = 求解器施加顺序）。 */
  const moveStep = (i: number, dir: -1 | 1) => {
    const j = i + dir;
    if (j < 0 || j >= normAssembly(form).length) return;
    const steps = normAssembly(form);
    [steps[i], steps[j]] = [steps[j], steps[i]];
    if (selInv === i) setSelInv(j);
    else if (selInv === j) setSelInv(i);
    set("assembly", steps);
  };

  const removeInvert = (i: number) => {
    set("assembly", normAssembly(form).filter((_, k) => k !== i));
    if (selInv === i) setSelInv(null);
    else if (selInv != null && selInv > i) setSelInv(selInv - 1);
  };

  /** 设置几何体的字符串字段（如材料角色 role）。 */
  const setZoneStr = (key: string, field: string, value: string) => {
    const zone: Record<string, unknown> = { ...form.geometry[key] };
    zone[field] = value;
    set("geometry", { ...form.geometry, [key]: zone });
  };

  /** 重命名几何体：保持原有顺序重建 geometry 字典，装配序列引用同步改名。 */
  const renameZone = (oldKey: string, newKey: string) => {
    newKey = newKey.trim();
    if (!newKey || newKey === oldKey || form.geometry[newKey]) return false;
    setForm((f) => {
      const g: Record<string, Record<string, unknown>> = {};
      for (const [k, v] of Object.entries(f.geometry)) {
        g[k === oldKey ? newKey : k] = v;
      }
      return {
        ...f,
        geometry: g,
        assembly: normAssembly(f).map((s) => (s.kind === "zone" && s.key === oldKey ? { kind: "zone", key: newKey } : s)),
      };
    });
    if (selZone === oldKey) setSelZone(newKey);
    return true;
  };

  const onStl = async (files: FileList | null) => {
    if (!files) return;
    setBusy(true);
    try {
      for (const f of Array.from(files)) {
        const info = await api.uploadStl(f);
        setStls((s) => [...s, info]);
        const zone = `stl_${info.id}`;
        setForm((fd) => ({
          ...fd,
          geometry: { ...fd.geometry, [zone]: { type: "stl", path: info.path, scale: 1, translate: [0, 0, 0] } },
          assembly: [...normAssembly(fd), { kind: "zone", key: zone }],
        }));
      }
    } finally {
      setBusy(false);
    }
  };

  const save = async () => {
    setBusy(true);
    try {
      // 保存前规范化装配序列与边界数值：保证 YAML 与界面一致
      const payload: CaseCreateRequest = { ...form, assembly: normAssembly(form), bc_values: normBcValues() };
      if (editingId) {
        // 编辑模式：回写已有算例，不产生副本
        const updated = await api.rebuildCase(editingId, payload);
        setActiveCase(updated);
      } else {
        const created = await api.createCase(payload);
        setActiveCase(created);
      }
      refresh();
      navigate(`/monitor`);
    } finally {
      setBusy(false);
    }
  };

  /** 保存草稿：编辑模式回写；新表单入库但不跳转，留在当前页继续编辑。 */
  const saveDraft = async () => {
    setBusy(true);
    try {
      const payload: CaseCreateRequest = { ...form, assembly: normAssembly(form), bc_values: normBcValues() };
      if (editingId) {
        await api.rebuildCase(editingId, payload);
      } else {
        const created = await api.createCase(payload);
        setActiveCase(created);
        setEditingId(created.id);
        loadedForRef.current = created.id;
      }
      refresh();
      setSaved(true);
      setTimeout(() => setSaved(false), 2000);
    } finally {
      setBusy(false);
    }
  };

  /** 仅保留选中几何体的导出载荷：geometry 只留该 zone，装配序列丢掉其他 zone
   *  的步骤（invert 是全局操作，保留），其余段沿用表单值。
   *  仍交给后端 build_config 组装 —— 这样 initialCondition.solid 这类派生段会按
   *  缩小后的 geometry 重新生成，不会留下指向已删 zone 的悬空引用。 */
  const scopedPayload = (zone: string): CaseCreateRequest => ({
    // 几何体名进文件名，避免与「完整配置」导出件同名互相覆盖
    ...form,
    name: `${form.name || "case"}-${zone}`,
    geometry: { [zone]: form.geometry[zone] },
    assembly: normAssembly(form).filter((s) => s.kind === "invert" || s.key === zone),
    bc_values: normBcValues(),
  });

  /** 导出当前表单 YAML：优先向后端要一份（含装配/边界规范化），失败回退本地预览。 */
  const exportYaml = async () => {
    const useZone = exportScope === "zone" && !!selZone && !!form.geometry[selZone];
    const payload: CaseCreateRequest = useZone
      ? scopedPayload(selZone as string)
      : { ...form, assembly: normAssembly(form), bc_values: normBcValues() };
    let text = "";
    try {
      text = (await api.previewYaml(payload)).yaml;
    } catch {
      // 后端不可用时只有「完整配置」能回退到上一次预览；缩小版没有本地副本，
      // 宁可报错也不要拿完整配置冒充，否则文件名与内容不一致。
      if (!useZone) text = yaml;
    }
    if (!text.trim()) {
      showToast(t("配置为空，无法导出"), "error");
      return;
    }
    const name = yamlFileName(payload.name || "case");
    downloadText(name, text);
    showToast(t("已导出 {{file}}").replace("{{file}}", name));
  };

  /** 复制配置到剪贴板，便于贴进 issue / 聊天窗口。 */
  const copyYaml = async () => {
    const ok = await copyText(yaml);
    showToast(ok ? t("配置已复制到剪贴板") : t("复制失败，请手动选择文本"), ok ? "success" : "error");
  };

  /** 导入完成：选中最后一个算例（表单由回显 effect 自动载入）。
   *  覆盖场景下算例 id 不变、回显 effect 的依赖不变化，必须显式重读一次表单，
   *  否则界面还停在被覆盖前的旧值。 */
  const onImported = (
    imported: import("../lib/types").CaseSummary[],
    info?: { overwritten: number; renamed: number },
  ) => {
    const last = imported[imported.length - 1];
    if (!last) return;
    setActiveCase(last);
    if (info?.overwritten) {
      loadedForRef.current = last.id;
      api
        .getCaseForm(last.id)
        .then((kw) => setForm((f) => ({ ...f, ...kw }) as CaseCreateRequest))
        .catch(() => {});
    }
    refresh();
    loadWs();
    const n = imported.length;
    let text: string;
    if (n === 1 && info?.overwritten) {
      text = t("已覆盖 {{name}}").replace("{{name}}", last.name);
    } else if (n === 1) {
      text = t("已导入 {{name}}").replace("{{name}}", last.name);
    } else {
      text = t("已导入 {{n}} 个算例").replace("{{n}}", String(n));
      if (info?.overwritten) text += ` · ${t("覆盖 {{n}} 个").replace("{{n}}", String(info.overwritten))}`;
    }
    showToast(text);
  };

  /** 新建：清空表单退出编辑模式，进入"新建"状态（保存草稿后才入库）。 */
  const newCase = () => {
    loadedForRef.current = null;
    setEditingId(null);
    setSelZone(null);
    setSelInv(null);
    setForm({ ...DEFAULT_FORM });
    startNewCase();
    if (params.caseId) navigate("/setup");
  };

  /** 应用模板：整体替换表单（等价于新建 + 预设参数）。 */
  const applyTemplate = (tpl: CaseCreateRequest) => {
    loadedForRef.current = null;
    setEditingId(null);
    setSelZone(null);
    setSelInv(null);
    setGridMode("cells");
    setForm({ ...tpl, geometry: JSON.parse(JSON.stringify(tpl.geometry)) });
    startNewCase();
    if (params.caseId) navigate("/setup");
  };

  /** 渲染/保存共用的装配序列（每轮渲染规范化一次）。 */
  const steps = normAssembly(form);

  // 整页拖拽导入：dragenter/leave 会因子元素反复触发，用进出计数判定真离开
  const hasFiles = (e: React.DragEvent) => Array.from(e.dataTransfer?.types ?? []).includes("Files");

  return (
    <div
      className="relative flex h-full"
      onDragEnter={(e) => {
        if (!hasFiles(e)) return;
        e.preventDefault();
        setDragDepth((d) => d + 1);
      }}
      onDragOver={(e) => {
        if (!hasFiles(e)) return;
        e.preventDefault(); // 不阻止的话浏览器会直接打开被拖入的文件
        e.dataTransfer.dropEffect = "copy";
      }}
      onDragLeave={(e) => {
        if (!hasFiles(e)) return;
        e.preventDefault();
        setDragDepth((d) => Math.max(0, d - 1));
      }}
      onDrop={(e) => {
        if (!hasFiles(e)) return;
        e.preventDefault();
        setDragDepth(0);
        const files = Array.from(e.dataTransfer.files).filter(isYamlFile);
        if (files.length) openImport(files);
        else showToast(t("只支持 .yaml / .yml 配置文件"), "error");
      }}
    >
      {/* ── 拖拽导入遮罩 ── */}
      {dragDepth > 0 && (
        <div className="pointer-events-none absolute inset-0 z-[55] flex items-center justify-center bg-canvas/70 p-8">
          <div className="flex flex-col items-center gap-2 rounded-2xl border-2 border-dashed border-primary px-10 py-8">
            <span className="text-3xl leading-none text-primary">⬆</span>
            <span className="text-[15px] font-semibold text-ink">{t("松手即导入 YAML 配置")}</span>
            <span className="text-[12px] text-ink-mute">{t("支持一次拖入多个 .yaml / .yml 文件")}</span>
          </div>
        </div>
      )}

      {/* ── left rail ── */}
      <aside className="flex w-72 shrink-0 flex-col overflow-y-auto bg-surface-2">
        <div className="px-4 py-4">
          {/* flex-wrap：栏宽固定 288px（内容 256px）。非中文时「标题 + 三个按钮」
              需要约 270px，一行放不下 —— 让按钮组整体换行并在组内继续折行
              （+ Espace / ⭳ Importer / + Nouveau），而不是把每个标签从空格处
              折断成「图标一行、文字一行」。缩到 0 也不行，会顶出栏右边界。 */}
          <div className="mb-2 flex flex-wrap items-center justify-between gap-x-2 gap-y-1.5">
            <h3 className="shrink-0 text-[11px] font-semibold uppercase tracking-[0.6px] text-ink-dim">{t("项目")}</h3>
            <div className="flex flex-wrap items-center justify-end gap-1">
              <Button kind="ghost" className="h-7 px-2 text-[11px]" title={t("添加并切换到新工作区")} onClick={addWorkspace}>
                {t("＋工作区")}
              </Button>
              <Button
                kind="ghost"
                className="h-7 px-2 text-[11px]"
                title={t("从 .yaml / .yml 文件导入算例（也可直接把文件拖到页面里）")}
                onClick={() => openImport()}
              >
                {t("⭳ 导入")}
              </Button>
              <Button kind="ghost" className="h-7 px-2 text-[11px]" onClick={newCase}>
                {t("＋ 新建")}
              </Button>
            </div>
          </div>
          {wsList.length === 0 && cases.length === 0 ? (
            <p className="px-1 text-[11px] text-ink-dim">{t("尚无算例 — 配置完成后点「创建并监控」。")}</p>
          ) : (
            wsList.map((ws) => {
              const folded = collapsedWs.has(ws.path) && wsList.length > 1;
              return (
                <div key={ws.path} className="mb-1.5">
                  <div className="flex items-center justify-between rounded-md px-1.5 py-1">
                    <button
                      className="flex min-w-0 flex-1 items-center gap-1.5 text-left"
                      title={ws.path}
                      onClick={() =>
                        setCollapsedWs((prev) => {
                          const n = new Set(prev);
                          if (n.has(ws.path)) n.delete(ws.path);
                          else n.add(ws.path);
                          return n;
                        })
                      }
                    >
                      <span className="w-3 shrink-0 text-[10px] text-ink-dim">{folded ? "▸" : "▾"}</span>
                      <span
                        className={`truncate font-mono text-[11px] ${ws.active ? "font-semibold text-ink" : "text-ink-mute"}`}
                        title={ws.missing ? t("该路径在本机不存在（可能是换机迁移残留），可从列表移除") : ws.path}
                      >
                        {ws.name}
                        {ws.missing && <span className="text-warn"> ⚠</span>}
                      </span>
                      <span className="shrink-0 text-[10px] text-ink-dim">{ws.cases}</span>
                      {ws.active && <span className="h-1.5 w-1.5 shrink-0 rounded-full bg-success" />}
                    </button>
                    {!ws.active && (
                      <span className="flex shrink-0">
                        <button
                          title={t("切换到此工作区")}
                          onClick={() => switchWorkspace(ws)}
                          className="px-1 text-[10px] text-ink-dim hover:text-primary"
                        >
                          {t("切换")}
                        </button>
                        <button
                          title={t("从列表移除（不删除磁盘文件）")}
                          onClick={() => removeWorkspaceEntry(ws)}
                          className="px-1 text-[10px] text-ink-dim hover:text-danger-text"
                        >
                          ✕
                        </button>
                      </span>
                    )}
                  </div>
                  {!folded && (
                    <div className="space-y-0.5">
                      {ws.case_items.length === 0 ? (
                        <p className="px-3 py-0.5 text-[11px] text-ink-dim">{t("空工作区")}</p>
                      ) : (
                        ws.case_items.map((ci) => (
                          <div
                            key={`${ws.path}/${ci.id}`}
                            className={`group flex items-center justify-between rounded-md px-2 py-1 text-left text-[12px] transition ${
                              activeCase?.id === ci.id
                                ? "bg-primary-soft font-semibold text-ink"
                                : "text-ink-mute hover:bg-surface hover:text-ink"
                            }`}
                          >
                            <button
                              className="flex min-w-0 flex-1 items-center gap-2"
                              title={t("单击打开 · 双击重命名")}
                              onClick={() => {
                                if (renamingId === ci.id) return;
                                openCase(ws, ci.id);
                              }}
                              onDoubleClick={() => {
                                if (!ws.active) return;
                                setRenamingId(ci.id);
                                setRenameDraft(ci.name);
                              }}
                            >
                              {activeCase?.id === ci.id && <span className="h-1.5 w-1.5 shrink-0 rounded-full bg-primary" />}
                              {renamingId === ci.id ? (
                                <input
                                  autoFocus
                                  value={renameDraft}
                                  onClick={(e) => e.stopPropagation()}
                                  onChange={(e) => setRenameDraft(e.target.value)}
                                  onBlur={commitRename}
                                  onKeyDown={(e) => {
                                    if (e.key === "Enter") commitRename();
                                    if (e.key === "Escape") setRenamingId(null);
                                  }}
                                  className="h-5 w-full min-w-0 rounded border border-primary bg-surface-deep px-1 font-mono text-[11px] text-ink outline-none"
                                />
                              ) : (
                                <span className="truncate">{ci.name}</span>
                              )}
                              <span className="shrink-0 font-mono text-[10px] text-ink-dim">{ci.axisym ? "2D AX" : `${ci.dimension}D`}</span>
                            </button>
                            {ws.active && (
                              <>
                                <button
                                  title={t("导出该算例已存盘的 YAML")}
                                  onClick={(e) => {
                                    e.stopPropagation();
                                    void onExportCase(ci.id, ci.name);
                                  }}
                                  className="hidden shrink-0 px-1 text-[10px] text-ink-dim hover:text-primary group-hover:block"
                                >
                                  ⭱
                                </button>
                                <button
                                  title={t("删除该算例")}
                                  onClick={() => onDeleteCase(ci.id)}
                                  className="hidden shrink-0 px-1 text-ink-dim hover:text-danger-text group-hover:block"
                                >
                                  ✕
                                </button>
                              </>
                            )}
                          </div>
                        ))
                      )}
                    </div>
                  )}
                </div>
              );
            })
          )}
        </div>
        <div className="hairline" />
        <div className="px-4 py-4">
          <h3 className="mb-2 text-[11px] font-semibold uppercase tracking-[0.6px] text-ink-dim">{t("模板")}</h3>
          <div className="mb-2 grid grid-cols-2 gap-1.5">
            <button
              onClick={() => applyTemplate(CYLINDER_2D)}
              className="rounded-lg border border-hairline bg-surface px-2 py-2 text-left transition hover:border-primary"
              title={t("160×80 · Re≈80 圆柱绕流（涡脱落区）")}
            >
              <div className="text-[12px] font-semibold text-ink">{t("2D 圆柱")}</div>
              <div className="text-[10px] text-ink-dim">{t("通道绕流")}</div>
            </button>
            <button
              onClick={() => applyTemplate(CYLINDER_3D)}
              className="rounded-lg border border-hairline bg-surface px-2 py-2 text-left transition hover:border-primary"
              title={t("120×40×40 展向圆柱")}
            >
              <div className="text-[12px] font-semibold text-ink">{t("3D 圆柱")}</div>
              <div className="text-[10px] text-ink-dim">{t("展向圆柱")}</div>
            </button>
          </div>
          <div className="rounded-lg bg-primary-soft px-2.5 py-2">
            <input
              value={form.name}
              onChange={(e) => set("name", e.target.value)}
              className="w-full bg-transparent font-mono text-[13px] font-semibold text-ink outline-none focus:border-primary"
              title={t("算例名称：新建算例在保存草稿时以此命名；已有算例修改后保存即重命名")}
            />
            <div className="text-[11px] text-ink-mute">
              {form.dim}D · {t("{n} 个几何体", { n: form.geometry ? Object.keys(form.geometry).length : 0 })}
            </div>
            {editingId ? (
              <div className="mt-1 text-[11px] font-semibold text-primary">
                {t("正在编辑已有算例 · 保存将回写")}
              </div>
            ) : (
              <div className="mt-1 text-[11px] font-semibold text-primary">
                {t("新算例")} · {t("保存草稿后加入项目列表")}
              </div>
            )}
          </div>
        </div>
        <div className="hairline" />
        <div className="flex-1 px-4 py-4">
          <h3 className="mb-2 text-[11px] font-semibold uppercase tracking-[0.6px] text-ink-dim">{t("几何体")}</h3>
          {PRIMITIVES.map((p) => (
            <button
              key={p.type}
              onClick={() => addPrimitive(p.type)}
              className="mb-1.5 flex w-full items-center rounded-lg border border-transparent px-2.5 py-2 text-left transition hover:border-hairline hover:bg-surface"
            >
              <span className="text-[13px] font-semibold text-ink">{t(p.label)}</span>
            </button>
          ))}
          <button
            onClick={() => fileRef.current?.click()}
            className="mt-1 flex w-full items-center justify-between rounded-lg bg-primary-soft px-2.5 py-2 text-left"
          >
            <span className="text-[13px] font-semibold">{t("导入 STL")}</span>
            <span className="text-[11px] text-ink-mute">{t("{n} 已添加", { n: stls.length })}</span>
          </button>
          <input ref={fileRef} type="file" accept=".stl" multiple hidden onChange={(e) => onStl(e.target.files)} />

          {Object.keys(form.geometry).length > 0 && (
            <>
              <div className="mb-2 mt-5 flex flex-wrap items-center justify-between gap-x-2 gap-y-1.5">
                <h3 className="shrink-0 text-[11px] font-semibold uppercase tracking-[0.6px] text-ink-dim">
                  {t("装配序列")}
                </h3>
                <button
                  onClick={addInvert}
                  className="shrink-0 whitespace-nowrap rounded-md bg-primary-soft px-2 py-1 text-[11px] font-semibold text-ink transition hover:bg-surface"
                  title={t("在选中项之后插入全局反选：solid ↔ fluid 翻转，之后的几何体在反转后的场上继续作用")}
                >
                  + {t("反选")}
                </button>
              </div>
              {steps.map((s, i) =>
                s.kind === "invert" ? (
                  <div
                    key={`inv-${i}`}
                    className={`group mb-1 flex items-center justify-between rounded-md px-2 py-1.5 text-left text-[13px] transition ${
                      selInv === i
                        ? "bg-primary-soft font-semibold text-ink"
                        : "text-ink-mute hover:bg-surface hover:text-ink"
                    }`}
                  >
                    <button
                      className="flex flex-1 items-center gap-2"
                      onClick={() => {
                        setSelInv(i);
                        setSelZone(null);
                      }}
                    >
                      {selInv === i && <span className="h-1.5 w-1.5 rounded-full bg-primary" />}
                      <span className="font-mono text-xs">⇄</span>
                      {t("全局反选")}
                      <span className="font-mono text-[10px] text-ink-dim">invert</span>
                    </button>
                    <span className="hidden gap-1 text-ink-dim group-hover:flex">
                      <button title={t("上移")} onClick={() => moveStep(i, -1)} className="hover:text-ink">↑</button>
                      <button title={t("下移")} onClick={() => moveStep(i, 1)} className="hover:text-ink">↓</button>
                      <button title={t("删除")} onClick={() => removeInvert(i)} className="hover:text-danger-text">✕</button>
                    </span>
                  </div>
                ) : (
                  <div
                    key={s.key}
                    className={`group mb-1 flex items-center justify-between rounded-md px-2 py-1.5 text-left text-[13px] transition ${
                      selZone === s.key
                        ? "bg-primary-soft font-semibold text-ink"
                        : "text-ink-mute hover:bg-surface hover:text-ink"
                    }`}
                  >
                    <button
                      className="flex flex-1 items-center gap-2"
                      onClick={() => {
                        setSelZone(s.key);
                        setSelInv(null);
                      }}
                    >
                      {selZone === s.key && <span className="h-1.5 w-1.5 rounded-full bg-primary" />}
                      <span className="font-mono text-xs">{s.key}</span>
                      <span className="text-[11px] text-ink-dim">{String(form.geometry[s.key]?.type ?? "")}</span>
                    </button>
                    <span className="hidden gap-1 text-ink-dim group-hover:flex">
                      <button title={t("上移")} onClick={() => moveStep(i, -1)} className="hover:text-ink">↑</button>
                      <button title={t("下移")} onClick={() => moveStep(i, 1)} className="hover:text-ink">↓</button>
                      <button title={t("删除")} onClick={() => removeZone(s.key)} className="hover:text-danger-text">✕</button>
                    </span>
                  </div>
                ),
              )}
            </>
          )}
        </div>
      </aside>

      {/* ── center: toolbar + viewport + mesh stats ── */}
      <section className="flex min-w-0 flex-1 flex-col">
        <div className="flex h-[52px] shrink-0 items-center justify-between px-5">
          <div className="flex items-center gap-2.5">
            <span className="text-[11px] font-semibold uppercase tracking-[0.6px] text-ink-dim">
              {t("算例配置")}
            </span>
            <Chip tone="neutral">{form.dim}D</Chip>
            <Chip tone="neutral">{Object.keys(form.geometry).length} {t("个区域")}</Chip>
          </div>
        </div>
        <div className="min-h-0 flex-1 px-5">
          <div className="relative h-full w-full overflow-hidden rounded-[14px] bg-surface-deep">
            <GeometryCanvas
              geometry={form.geometry}
              dim={form.dim}
              axisym={form.axisym}
              domain={{ x: form.nx * form.dx, y: form.ny * form.dx, z: form.nz * form.dx }}
              selected={selZone}
              onSelect={(k) => {
                setSelZone(k);
                setSelInv(null);
              }}
              onMove={(key, cx, cy) => {
                // 一次性写回完整 center：连调 setZoneParam 会各自基于同一份旧表单快照而互相覆盖
                setForm((fd) => {
                  const z = fd.geometry[key];
                  if (!z) return fd;
                  const cur = Array.isArray(z.center) ? (z.center as number[]) : [cx, cy, 0];
                  return {
                    ...fd,
                    geometry: { ...fd.geometry, [key]: { ...z, center: [cx, cy, cur[2] ?? 0] } },
                  };
                });
              }}
            />
            <div className="absolute left-4 top-3.5 rounded-[10px] bg-surface-2 px-3.5 py-2 text-xs text-ink-mute">
              {form.dim === 2 ? t("正视 XY") : t("等轴测")} · {Object.keys(form.geometry).length} {t("个区域")}
              {Object.keys(form.geometry).length > 0 && ` ${t("· 点击几何体编辑参数")}`}
            </div>
            <div className="absolute right-4 top-3.5 rounded-[10px] bg-surface-2 px-3 py-2 font-mono text-[11px] text-ink-mute">
              {t("网格密度 {nx}×{ny}×{nz}", { nx: form.nx, ny: form.ny, nz: form.nz })}
            </div>
          </div>
        </div>
        <div className="flex shrink-0 gap-3 px-5 py-3">
          {[
            [
              "网格规模",
              form.axisym
                ? `NR×NZ = ${((form.nx * form.ny)).toLocaleString()}`
                : t("{n} 格", { n: (form.nx * form.ny * (form.dim === 2 ? 1 : form.nz)).toLocaleString() }),
            ],
            ["流体格", preview ? `${(preview.total - preview.solid).toLocaleString()} · ${((1 - preview.solid_ratio) * 100).toFixed(1)}%` : "—"],
            ["固体格", preview ? `${preview.solid.toLocaleString()} · ${(preview.solid_ratio * 100).toFixed(1)}%` : "—"],
            ["网格质量", preview ? preview.quality.toFixed(2) : "—"],
            ["格子粘度 ν_lu", `${fmt(nuLu)}${nuWarn ? " ⚠" : ""}`],
          ].map(([l, v]) => (
            <div key={l} className="flex flex-1 flex-col gap-1 rounded-[10px] border border-hairline bg-elevated px-3.5 py-2.5">
              <span className="text-[10px] font-semibold uppercase tracking-[0.5px] text-ink-dim">{t(l)}</span>
              <span className="font-mono text-sm font-bold text-ink">{v}</span>
            </div>
          ))}
        </div>
      </section>

      {/* ── right panel ── */}
      <aside className="flex w-80 shrink-0 flex-col overflow-y-auto bg-surface-2">
        {/* 维度最先定义：2D / 3D / 轴对称（LBM_ax，r-z 半平面） */}
        <Card title={t("维度")}>
          <Segmented
            options={[
              { value: "2", label: "2D" },
              { value: "3", label: "3D" },
              { value: "ax", label: t("轴对称") },
            ]}
            value={form.axisym ? "ax" : String(form.dim)}
            onChange={(v) => {
              if (v === "ax") {
                setForm((f) => ({
                  ...f,
                  dim: 2,
                  axisym: true,
                  nz: 1,
                }));
                const { forward: _f, back: _b, ...bc4 } = form.bc;
                // 平面模板默认「左=入口」在轴对称下会把泵打在轴线上（r=0 无
                // 流入）——仅当仍是模板默认时换成 ax 惯例：进出口在轴向端面
                const bcAx: Record<string, string> =
                  bc4.left === "inlet"
                    ? { ...bc4, left: "wall", right: "wall", down: "inlet", up: "outlet" }
                    : bc4;
                set("bc", bcAx);
                return;
              }
              const d = Number(v);
              setForm((f) => ({ ...f, dim: d, axisym: false, nz: d === 2 ? 1 : f.nz }));
              if (d === 2) {
                const { forward: _f, back: _b, ...bc4 } = form.bc;
                set("bc", bc4);
              }
            }}
          />
          {form.axisym ? (
            <p className="mt-2 text-[11px] leading-relaxed text-ink-dim">
              {t("LBM_ax 轴对称求解器：域为 r-z 半平面，绕轴线回转成三维。left = 轴线 r=0，right = 外缘 R，down/up = 轴向端面（进出口通常设在这里）。")}
            </p>
          ) : (
            <p className="mt-2 text-[11px] text-ink-dim">{t("轴对称 = 2D r-z 半平面上的 LBM_ax 求解器（圆柱/球形颗粒算例用量纲一 2D 网格替代全 3D）。")}</p>
          )}
        </Card>
        <div className="hairline" />
        <Card title={t("计算域")}>
          <div className="mb-2 flex justify-center">
            <Segmented
              options={[
                { value: "cells", label: t("按网格数") },
                { value: "size", label: t("按尺寸+分辨率") },
              ]}
              value={gridMode}
              onChange={(v) => setGridMode(v as typeof gridMode)}
            />
          </div>

          {gridMode === "cells" ? (
            <>
              <FieldRow label={form.axisym ? t("NR 径向格数") : t("NX 网格数")}>
                <NumberInput value={form.nx} min={1} onChange={(v) => set("nx", Math.max(1, Math.round(v)))} />
              </FieldRow>
              <FieldRow label={form.axisym ? t("NZ 轴向格数") : t("NY 网格数")}>
                <NumberInput value={form.ny} min={1} onChange={(v) => set("ny", Math.max(1, Math.round(v)))} />
              </FieldRow>
              <FieldRow label={t("NZ 网格数")}>
                {form.dim === 2 ? (
                  <span className="font-mono text-xs text-ink-dim">{t("1（2D 固定）")}</span>
                ) : (
                  <NumberInput value={form.nz} min={1} onChange={(v) => set("nz", Math.max(1, Math.round(v)))} />
                )}
              </FieldRow>
            </>
          ) : (
            <>
              <FieldRow label={form.axisym ? t("径向长度 R (m)") : t("Lx 长度 (m)")}>
                <NumberInput value={clean6(size.lx)} step={form.dx} min={0} onChange={(v) => setSizeAxis("nx", v)} />
              </FieldRow>
              <FieldRow label={form.axisym ? t("轴向长度 L (m)") : t("Ly 长度 (m)")}>
                <NumberInput value={clean6(size.ly)} step={form.dx} min={0} onChange={(v) => setSizeAxis("ny", v)} />
              </FieldRow>
              <FieldRow label={t("Lz 长度 (m)")}>
                {form.dim === 2 ? (
                  <span className="font-mono text-xs text-ink-dim">—（2D）</span>
                ) : (
                  <NumberInput value={clean6(size.lz)} step={form.dx} min={0} onChange={(v) => setSizeAxis("nz", v)} />
                )}
              </FieldRow>
            </>
          )}

          <FieldRow label={t("DX 分辨率 (m/格)")}>
            <NumberInput value={form.dx} step={1e-4} min={0} onChange={changeDx} />
          </FieldRow>

          {/* 无论哪种模式，另一侧实时联动显示 */}
          <FieldRow label={t("物理尺寸 (m)")}>
            <span className="font-mono text-xs text-ink">
              {fmt(size.lx)} × {fmt(size.ly)} × {fmt(size.lz)}
            </span>
          </FieldRow>
          <FieldRow label={t("网格 NX×NY×NZ")}>
            <span className="font-mono text-xs text-ink">
              {form.nx} × {form.ny} × {form.nz} = {(form.nx * form.ny * form.nz).toLocaleString()}
            </span>
          </FieldRow>
          <FieldRow label={t("DT 步长")}>
            <NumberInput value={form.dt} step={1e-4} min={0} onChange={(v) => set("dt", v)} />
          </FieldRow>
          <FieldRow label={t("黏度模型")}>
            <Segmented
              options={[
                { value: "constant", label: t("常数") },
                { value: "sutherland", label: t("Sutherland") },
                { value: "mixture", label: t("混合物") },
              ]}
              value={typeof form.viscosity === "number" ? "constant" : form.viscosity.type}
              onChange={(v) => {
                if (v === "constant")
                  set("viscosity", { type: "constant", value: typeof form.viscosity === "number" ? form.viscosity : 1e-5 });
                else if (v === "sutherland")
                  set("viscosity", { type: "sutherland", As: 1.5e-6, Ts: 110.0 });
                else set("viscosity", { type: "mixture" });
              }}
            />
          </FieldRow>
          {typeof form.viscosity === "number" ? (
            <FieldRow label={t("粘度 ν (m²/s)")}>
              <NumberInput value={form.viscosity} step={1e-5} min={0} onChange={(v) => set("viscosity", v)} />
            </FieldRow>
          ) : form.viscosity.type === "constant" ? (
            <FieldRow label={t("粘度 ν (m²/s)")}>
              <NumberInput value={form.viscosity.value} step={1e-5} min={0} onChange={(v) => set("viscosity", { type: "constant", value: v })} />
            </FieldRow>
          ) : form.viscosity.type === "sutherland" ? (
            <>
              <FieldRow label={t("Sutherland As (K)")}>
                <NumberInput value={suthAs} step={1e-7} min={0} onChange={(v) => set("viscosity", { type: "sutherland", As: v, Ts: suthTs })} />
              </FieldRow>
              <FieldRow label={t("Sutherland Ts (K)")}>
                <NumberInput value={suthTs} step={1} min={0} onChange={(v) => set("viscosity", { type: "sutherland", As: suthAs, Ts: v })} />
              </FieldRow>
            </>
          ) : (
            <p className="text-[11px] leading-relaxed text-ink-dim">
              {t("混合物黏度由逐物种记录自动装配。")}
            </p>
          )}
          <FieldRow label={t("格子粘度 ν_lu")}>
            <span
              className={`font-mono text-xs ${nuWarn ? "text-warn" : "text-ink"}`}
              title={t("ν_lu = ν·dt/dx²，τ = 3ν_lu + 0.5；建议 0.005 ~ 0.1，过小或过大都易失稳。调节 DT 或 DX 可把 ν_lu 移入合适区间。")}
            >
              {fmt(nuLu)} · τ≈{(3 * nuLu + 0.5).toFixed(3)}
              {nuWarn ? ` ⚠ ${t("建议调 DT/DX")}` : ""}
            </span>
          </FieldRow>
          <FieldRow label={t("可压缩性模型")}>
            <Segmented
              options={[
                { value: "compressible", label: t("可压缩") },
                { value: "incompressible", label: t("不可压缩") },
                { value: "vanderwaals", label: t("范德瓦尔斯") },
              ]}
              value={form.eos ?? "compressible"}
              onChange={(v) => set("eos", v as CaseCreateRequest["eos"])}
            />
          </FieldRow>
          <FieldRow label={t("初始流场速度 (m/s)")}>
            <NumberInput
              value={(form.initial_velocity?.[0] ?? 0)}
              step={0.05}
              onChange={(v) => set("initial_velocity", [v, form.initial_velocity?.[1] ?? 0, form.initial_velocity?.[2] ?? 0])}
            />
          </FieldRow>
          <p className="text-[11px] leading-relaxed text-ink-dim">
            {t("建议与入口速度一致：全场预充流场可显著降低启动时的边界反射。固体格不施加（多孔格默认施加）。留 0 表示从静止开始。")}
          </p>
          <FieldRow label={t("运行模式")}>
            <Segmented
              options={[
                { value: "transient", label: t("瞬态") },
                { value: "steady", label: t("稳态") },
              ]}
              value={form.run_mode ?? "transient"}
              onChange={(v) => set("run_mode", v as CaseCreateRequest["run_mode"])}
            />
          </FieldRow>
          {form.run_mode === "steady" ? (
            <>
              <FieldRow label={t("速度容差 |Δu_max| (LU)")}>
                <NumberInput value={form.ss_vel_tol} step={1e-6} min={0} onChange={(v) => set("ss_vel_tol", v)} />
              </FieldRow>
              <FieldRow label={t("预设")}>
                <Segmented
                  options={[
                    { value: "loose", label: t("宽松 1e-4") },
                    { value: "std", label: t("标准 1e-6") },
                    { value: "strict", label: t("严格 1e-8") },
                  ]}
                  value={ssPreset}
                  onChange={(v) => {
                    if (v === "loose") set("ss_vel_tol", 1e-4);
                    else if (v === "std") set("ss_vel_tol", 1e-6);
                    else set("ss_vel_tol", 1e-8);
                  }}
                />
              </FieldRow>
              {form.temperature && (
                <FieldRow label={t("温度容差 |ΔT_max| (K)")}>
                  <NumberInput value={form.ss_temp_tol} step={0.001} min={0} onChange={(v) => set("ss_temp_tol", v)} />
                </FieldRow>
              )}
              <FieldRow label={t("检查间隔 (s)")}>
                <NumberInput value={form.ss_check_interval} step={0.05} min={0} onChange={(v) => set("ss_check_interval", v)} />
              </FieldRow>
              <FieldRow label={t("最大步数")}>
                <NumberInput value={form.steps} onChange={(v) => set("steps", v)} />
              </FieldRow>
              <p className="text-[11px] leading-relaxed text-ink-dim">
                {t(
                  "稳态模式每过一个检查间隔比较一次 u_max（温度场另加 T_max）：变化小于容差即判定收敛并提前停止，总步数是上限。容差建议：粗算 1e-4，常规 1e-6，严格 1e-8。",
                )}
              </p>
            </>
          ) : (
            <>
              <FieldRow label={t("终止时间 (s)")}>
                <NumberInput value={(form.steps * form.dt).toFixed(2) as unknown as number} onChange={(v) => set("steps", Math.round(v / form.dt))} />
              </FieldRow>
              <FieldRow label={t("总步数")}>
                <NumberInput value={form.steps} onChange={(v) => set("steps", v)} />
              </FieldRow>
            </>
          )}
        </Card>
        <div className="hairline" />
        {selZone && form.geometry[selZone] && (
          <>
            <Card title={t("几何体参数")}>
              <FieldRow label={t("名称")}>
                <input
                  key={selZone}
                  defaultValue={selZone}
                  onBlur={(e) => renameZone(selZone, e.target.value)}
                  onKeyDown={(e) => {
                    if (e.key === "Enter") (e.target as HTMLInputElement).blur();
                  }}
                  className="h-7 w-full rounded-md border border-hairline bg-surface-deep px-2 font-mono text-[11px] text-ink outline-none focus:border-primary"
                  title={t("回车或点击其他区域确认重命名")}
                />
              </FieldRow>
              <FieldRow label={t("材料角色 Role")}>
                <Segmented
                  options={[
                    { value: "concrete", label: t("实体域") },
                    ...(form.porous_media ? [{ value: "poro", label: t("多孔") }] : []),
                    { value: "substract", label: t("挖除") },
                  ]}
                  value={String(form.geometry[selZone].role || "concrete")}
                  onChange={(v) => setZoneStr(selZone, "role", v as string)}
                />
              </FieldRow>
              {String(form.geometry[selZone].role || "concrete") === "substract" && (
                <p className="text-[11px] leading-relaxed text-ink-dim">
                  {t("挖除：从先前的固体中减去该几何体 —— 圆管/方孔 = 外壳 + 挖除内腔。")}
                </p>
              )}
              {String(form.geometry[selZone].role || "concrete") === "poro" && (
                <>
                  <FieldRow label={t("孔隙率 Porosity")}>
                    <NumberInput
                      value={num0(form.geometry[selZone].porosity) || 0.4}
                      step={0.05}
                      min={0}
                      onChange={(v) => setZoneParam(selZone, "porosity", null, v)}
                    />
                  </FieldRow>
                  <FieldRow label="Darcy">
                    <NumberInput
                      value={num0(form.geometry[selZone].darcy) || 2.5e6}
                      step={100000}
                      min={0}
                      onChange={(v) => setZoneParam(selZone, "darcy", null, v)}
                    />
                  </FieldRow>
                </>
              )}
              <ZoneParamEditor
                zone={form.geometry[selZone]}
                onParam={(field, idx, value) => setZoneParam(selZone, field, idx, value)}
              />
              <div className="mt-3 flex flex-wrap gap-2">
                <Button kind="ghost" className="min-w-max flex-1" onClick={() => setSelZone(null)}>
                  {t("取消选择")}
                </Button>
                <Button kind="danger" className="min-w-max flex-1" onClick={() => removeZone(selZone)}>
                  {t("删除几何体")}
                </Button>
              </div>
            </Card>
            <div className="hairline" />
          </>
        )}
        {selInv != null && steps[selInv]?.kind === "invert" && (
          <>
            <Card title={t("全局反选")}>
              <p className="text-[11px] leading-relaxed text-ink-dim">
                {t(
                  "反转当前累积的 solid 场：solid ↔ fluid 全域互换。典型用法：先画流道几何 → 反选成管壁 → 再往腔内添加障碍物（后续几何体在反转后的场上继续作用）。",
                )}
              </p>
              <FieldRow label={t("序列位置")}>
                <span className="font-mono text-xs text-ink">
                  #{selInv + 1} / {steps.length}
                </span>
              </FieldRow>
              <div className="mt-3 flex flex-wrap gap-2">
                <Button kind="ghost" className="min-w-max flex-1" onClick={() => setSelInv(null)}>
                  {t("取消选择")}
                </Button>
                <Button kind="danger" className="min-w-max flex-1" onClick={() => removeInvert(selInv)}>
                  {t("删除操作")}
                </Button>
              </div>
            </Card>
            <div className="hairline" />
          </>
        )}
        <Card title={t("物理模块")}>
          {[
            ["temperature", "温度场"],
            ["chemistry", "化学反应"],
            ["porous_media", "多孔介质"],
            ["radiation", "辐射"],
          ].map(([k, label]) => (
            <FieldRow key={k} label={t(label)}>
              <Toggle checked={form[k as keyof CaseCreateRequest] as boolean} onChange={(v) => set(k as keyof CaseCreateRequest, v as never)} />
            </FieldRow>
          ))}
        </Card>
        {form.axisym && (
          <>
            <div className="hairline" />
            <Card title={t("轴对称设置")}>
              <p className="text-[11px] leading-relaxed text-ink-dim">
                {t("流格式与标量闭合不再可配：LBM_ax 只有一种流格式（strict 变换 Guo2009）和一种标量闭合（per-link exchange）；basic.flowFormat / basic.scalarStreamMode 已删除，带这两个键的算例会响亮报错。")}
              </p>
              <FieldRow label={t("压力台账 (p/ρ_g)")}>
                <Toggle
                  checked={!!form.pressure_evolution}
                  onChange={(v) => {
                    set("pressure_evolution", v);
                    // 关掉总开关时，子键失去意义——一并清掉，避免落盘死键
                    if (!v) set("pressure_source_momentum", false);
                  }}
                />
              </FieldRow>
              <p className="text-[11px] leading-relaxed text-ink-dim">
                {t("导出 p_abs / ρ_g / div_u 真实场（ax 专有，需开启温度场以初始化 T）。")}
              </p>
              {form.pressure_evolution && (
                <FieldRow label={t("压力源动量项")}>
                  <Toggle checked={!!form.pressure_source_momentum} onChange={(v) => set("pressure_source_momentum", v)} />
                </FieldRow>
              )}
              <FieldRow label={t("气相体积热容 (ε 口径)")}>
                <Toggle checked={!!form.fluid_capacity_volumetric} onChange={(v) => set("fluid_capacity_volumetric", v)} />
              </FieldRow>
              {form.temperature && (
                <FieldRow label={t("气相导热模型")}>
                  <Segmented
                    options={[
                      { value: "constant", label: t("常数") },
                      { value: "polynomial", label: t("多项式") },
                      { value: "mixture", label: t("混合物") },
                      { value: "eucken", label: t("Eucken") },
                    ]}
                    value={(form.fluid_conductivity?.type as FluidConductivityType | undefined) ?? "constant"}
                    onChange={(v) =>
                      set(
                        "fluid_conductivity",
                        v === "constant"
                          ? { type: "constant", value: 0.0258 }
                          : v === "eucken"
                            ? { type: "eucken" }
                            : { type: v },
                      )
                    }
                  />
                </FieldRow>
              )}
              {form.temperature && (form.fluid_conductivity as { type?: string } | undefined)?.type === "eucken" && (
                <p className="text-[11px] leading-relaxed text-ink-dim">
                  {t("Eucken（ax 专有，由逐物种黏度与 NASA7 容量导出）")}
                </p>
              )}
              {form.radiation && (
                <FieldRow label={t("辐射模型")}>
                  <Segmented
                    options={[
                      { value: "mean_temp", label: t("平均温度") },
                      { value: "ramp", label: t("斜坡") },
                      { value: "rosseland", label: t("Rosseland") },
                      { value: "none", label: t("关闭") },
                    ]}
                    value={(form.radiation_properties?.type as RadiationType | undefined) ?? "mean_temp"}
                    onChange={(v) => set("radiation_properties", { type: v })}
                  />
                </FieldRow>
              )}
              <FieldRow label={t("阻力种子补偿")}>
                <Toggle checked={!!form.drag_seed_compensation} onChange={(v) => set("drag_seed_compensation", v)} />
              </FieldRow>
              <FieldRow label={t("壁面质量投影")}>
                <Toggle checked={!!form.wall_mass_projection} onChange={(v) => set("wall_mass_projection", v)} />
              </FieldRow>
              <p className="text-[11px] leading-relaxed text-ink-dim">
                {t("多孔轴对称通道的轴密度亏空 / NEES 盖章 H 排空补偿（求解器默认关；多孔颗粒算例建议开启）。小网格（<10⁵ 格）建议 arch 用 CPU，比 GPU 快约 1.8×。")}
              </p>
            </Card>
          </>
        )}
        <div className="hairline" />
        <Card title={t("边界条件")}>
          {form.axisym && (
            <p className="mb-2 text-[11px] leading-relaxed text-ink-dim">
              {t("AX 边界说明")}
            </p>
          )}
          {(form.dim === 2 ? ["left", "right", "down", "up"] : ["left", "right", "down", "up", "forward", "back"]).map((face) => (
            <div key={face}>
              <FieldRow label={form.axisym ? t(AX_FACE_LABELS[face] ?? face) : face}>
                <select
                  value={form.bc[face]}
                  onChange={(e) => set("bc", { ...form.bc, [face]: e.target.value })}
                  className="h-7 rounded-md border border-hairline bg-surface-deep px-2 font-mono text-[11px] text-ink outline-none"
                >
                  {BC_TYPES.map((t) => (
                    <option key={t} value={t}>
                      {t}
                    </option>
                  ))}
                </select>
              </FieldRow>
              {form.bc[face] === "inlet" && (() => {
                const v = bcValOf(face).velocity ?? form.inlet_velocity;
                const lu = (v[0] * form.dt) / Math.max(form.dx, 1e-12);
                const ma = lu * Math.sqrt(3);
                return (
                  <div className="mb-1 ml-3">
                    <div className="flex items-center gap-1.5">
                      <span className="text-[10px] text-ink-dim">v</span>
                      {["x", "y", ...(form.dim === 3 ? ["z"] : [])].map((ax, i) => (
                        <NumberInput
                          key={ax}
                          className="!h-6 !w-16 text-[11px]"
                          value={v[i] ?? 0}
                          step={0.05}
                          onChange={(val) => {
                            const next = [...v];
                            next[i] = val;
                            setBcVal(face, { velocity: next });
                          }}
                        />
                      ))}
                      <span className="text-[10px] text-ink-dim">m/s</span>
                    </div>
                    <p
                      className={`mt-0.5 text-[10px] leading-relaxed ${ma > 0.2 ? "text-warn" : "text-ink-dim"}`}
                      title={t("求解器以格子单位读取入口速度：保存时自动按 u_lu = U·dt/dx 换算写入 YAML")}
                    >
                      {face} u_lu = {fmt(lu)} · Ma≈{ma.toFixed(2)}
                      {ma > 0.2 ? ` ⚠ ${t("Ma 过大易失稳，建议 < 0.2（调小 U 或 dt）")}` : ""}
                    </p>
                  </div>
                );
              })()}
              {(form.bc[face] === "outlet" || form.bc[face] === "outlet_pressure") && (() => {
                const rho = bcValOf(face).rho ?? 1.0;
                return (
                  <div className="mb-1 ml-3">
                    <div className="flex items-center gap-1.5">
                      <span className="text-[10px] text-ink-dim">ρ</span>
                      <NumberInput
                        className="!h-6 !w-20 text-[11px]"
                        value={rho}
                        step={0.001}
                        min={0}
                        onChange={(val) => setBcVal(face, { rho: val })}
                      />
                      <span className="text-[10px] text-ink-dim">LU</span>
                    </div>
                    <p className="mt-0.5 text-[10px] leading-relaxed text-ink-dim">
                      Δp ≈ {(((rho - 1) / 3) * 100).toFixed(2)}e-2 {t("(格子压强，弱可压 Δp = (ρ−1)/3)")}
                    </p>
                  </div>
                );
              })()}
            </div>
          ))}
        </Card>
        <div className="hairline" />
        <Card
          title={t("配置预览")}
          right={
            <div className="flex shrink-0 flex-wrap justify-end gap-1">
              <Button
                kind="ghost"
                className="h-6 px-2 text-[10px]"
                title={t("从文件导入配置")}
                onClick={() => openImport()}
              >
                ⭳ {t("导入")}
              </Button>
              <Button
                kind="ghost"
                className="h-6 px-2 text-[10px]"
                title={t("把当前配置下载为 .yaml 文件（含未保存的修改）")}
                onClick={exportYaml}
              >
                ⭱ {t("导出")}
              </Button>
              <Button
                kind="ghost"
                className="h-6 px-2 text-[10px]"
                title={t("复制配置文本")}
                onClick={copyYaml}
              >
                ⧉ {t("复制")}
              </Button>
            </div>
          }
        >
          {selZone && form.geometry[selZone] && (
            <div className="mb-2">
              <div className="mb-1 text-[10px] text-ink-dim">{t("导出范围")}</div>
              <Segmented
                value={exportScope}
                onChange={setExportScope}
                options={[
                  { value: "full", label: t("完整配置") },
                  { value: "zone", label: t("仅选中几何体") },
                ]}
              />
            </div>
          )}
          {previewErr && (
            <p className="mb-2 text-[11px] leading-relaxed text-warn">
              {t("配置预览未更新（下面的 YAML 是上一次成功的结果，不是当前表单）：")}
              {previewErr}
            </p>
          )}
          <pre className="max-h-44 overflow-auto rounded-[10px] bg-surface-deep p-3 font-mono text-[11px] leading-relaxed text-ink-mute">
            {yaml || t("（配置生成中…）")}
          </pre>
        </Card>
        {pickerOpen && (
          <WorkspacePicker
            onClose={() => setPickerOpen(false)}
            onPick={onPickerPick}
          />
        )}
        <div className="space-y-2 px-4 pb-4 pt-2">
          {/* min-w-max + flex-wrap：按钮文案不得被压缩换行（中文 2~4 字 vs
              法文 "Enregistrer les modifications" 28 字符），放不下就整行落到下一排。 */}
          <div className="flex flex-wrap gap-2">
            <Button kind="ghost" className="min-w-max flex-1" onClick={() => navigate(-1)}>
              {t("取消")}
            </Button>
            <Button kind="ghost" className="min-w-max flex-1" disabled={busy} onClick={saveDraft}>
              {saved ? t("已保存 ✓") : busy ? t("保存中…") : editingId ? t("保存修改") : t("保存草稿")}
            </Button>
          </div>
          <Button kind="primary" className="w-full" disabled={busy} onClick={save}>
            {busy ? t("创建中…") : editingId ? t("进入监控") : t("创建并监控")}
          </Button>
          {/* 采样是工作流的第二站：保存后可直接过去配采样项，不必先绕到监控页 */}
          <Button
            kind="ghost"
            className="w-full"
            disabled={busy || !editingId}
            title={editingId ? undefined : t("先保存算例，再配置采样")}
            onClick={() => navigate("/sampling-setup")}
          >
            {t("配置采样 →")}
          </Button>
        </div>
      </aside>

      {importOpen && (
        <YamlImportDialog initialFiles={dropFiles} onClose={() => setImportOpen(false)} onImported={onImported} />
      )}

      {/* 操作回执：导入/导出/复制 */}
      {toast && (
        <div className="pointer-events-none fixed bottom-5 right-5 z-[70]">
          <div
            className={`rounded-lg px-3.5 py-2 text-[12px] shadow-2xl ${
              toast.tone === "success" ? "bg-success-bg text-success" : "bg-danger-bg text-danger-text"
            }`}
          >
            {toast.text}
          </div>
        </div>
      )}
    </div>
  );
}

/** 真实几何画布：按参数实时渲染装配体。
 *  2D → XY 正视（X 右，Y 上）；3D → 斜二测（depth 往右上）。点击选中几何体。
 */
function GeometryCanvas({
  geometry,
  dim,
  axisym,
  domain,
  selected,
  onSelect,
  onMove,
}: {
  geometry: Record<string, Record<string, unknown>>;
  dim: number;
  axisym?: boolean;
  domain: { x: number; y: number; z: number };
  selected: string | null;
  onSelect: (key: string | null) => void;
  /** 拖动几何体：写回绝对中心（世界坐标 XY，z 不变） */
  onMove: (key: string, cx: number, cy: number) => void;
}) {
  const W = 960;
  const H = 680;
  const M = 90;

  // 3D 轨道视角：方位角 theta（绕 z）+ 仰角 phi，正交投影；2D 固定 XY
  const [orbit, setOrbit] = useState({ theta: Math.PI / 4, phi: Math.PI / 5 });
  const dragRef = useRef<{ x: number; y: number; moved: boolean } | null>(null);
  /** 几何体拖动：跟手累加的世界中心 + 上次鼠标位置 */
  const geoDragRef = useRef<{ key: string; cur: number[]; lastX: number; lastY: number; moved: boolean } | null>(null);
  const ct = Math.cos(orbit.theta);
  const st_ = Math.sin(orbit.theta);
  const cp = Math.cos(orbit.phi);
  const sp = Math.sin(orbit.phi);

  // 世界坐标 → 投影坐标（2D: (x,y)；3D: 绕 z 转方位角后再绕水平轴抬仰角）
  const proj = (x: number, y: number, z: number): [number, number] => {
    if (dim === 2) return [x, y];
    const u = x * ct - y * st_; // 屏幕水平
    const w = x * st_ + y * ct; // 深度方向
    const v = z * cp - w * sp; // 屏幕竖直
    return [u, v];
  };
  // 世界包围盒 → 投影包围盒
  const pbounds = (b: { x0: number; x1: number; y0: number; y1: number; z0: number; z1: number }) => {
    const pts =
      dim === 2
        ? [
            proj(b.x0, b.y0, 0),
            proj(b.x1, b.y0, 0),
            proj(b.x0, b.y1, 0),
            proj(b.x1, b.y1, 0),
          ]
        : [
            proj(b.x0, b.y0, b.z0),
            proj(b.x1, b.y0, b.z0),
            proj(b.x0, b.y1, b.z0),
            proj(b.x1, b.y1, b.z0),
            proj(b.x0, b.y0, b.z1),
            proj(b.x1, b.y0, b.z1),
            proj(b.x0, b.y1, b.z1),
            proj(b.x1, b.y1, b.z1),
          ];
    const us = pts.map((p) => p[0]);
    const vs = pts.map((p) => p[1]);
    return { u0: Math.min(...us), u1: Math.max(...us), v0: Math.min(...vs), v1: Math.max(...vs) };
  };

  const domB = pbounds({ x0: 0, x1: domain.x, y0: 0, y1: domain.y, z0: 0, z1: domain.z });
  const s = Math.min((W - 2 * M) / Math.max(domB.u1 - domB.u0, 1e-9), (H - 2 * M) / Math.max(domB.v1 - domB.v0, 1e-9));
  const ox = (W - (domB.u1 - domB.u0) * s) / 2 - domB.u0 * s;
  const oy = (H + (domB.v1 - domB.v0) * s) / 2 + domB.v0 * s;
  const P = (x: number, y: number, z: number): [number, number] => {
    const [u, v] = proj(x, y, z);
    return [ox + u * s, oy - v * s];
  };

  /** 屏幕像素位移 → 世界 XY 平面的位移（z 保持不动）。
   *  2D 下投影即恒等；3D 下对 proj 的线性部分求逆：
   *  [u; v] = [[ct, −st_], [−sp·st_, −sp·ct]]·[x; y]，行列式 = −sp。
   *  俯视（phi=π/2）最自然；前视/侧视（sp≈0）时 XY 面在屏幕上退化成一条线，
   *  此时只沿屏幕水平方向平移，避免除零。 */
  const screenToWorldXY = (du: number, dv: number): [number, number] => {
    if (dim === 2) return [du, dv];
    const det = -sp;
    if (Math.abs(det) < 1e-6) return [du / (ct || 1), 0];
    const a = ct;
    const b = -st_;
    const c2 = -sp * st_;
    const d = -sp * ct;
    return [(d * du - b * dv) / det, (-c2 * du + a * dv) / det];
  };

  const num = (v: unknown, dflt = 0) => (typeof v === "number" && isFinite(v) ? v : dflt);
  const vec = (v: unknown, dflt: number[]): number[] => {
    const a = Array.isArray(v) ? v : [];
    return [num(a[0], dflt[0]), num(a[1], dflt[1]), num(a[2], dflt[2])];
  };

  type BBox = { x0: number; x1: number; y0: number; y1: number; z0: number; z1: number };

  /** 一个几何体的世界包围盒 */
  const bboxOf = (z: Record<string, unknown>): BBox => {
    const type = String(z.type ?? "box");
    const c = vec(z.center, vec(z.translate, [domain.x / 2, domain.y / 2, domain.z / 2]));
    if (type === "sphere") {
      const r = num(z.radius, 0.002);
      return { x0: c[0] - r, x1: c[0] + r, y0: c[1] - r, y1: c[1] + r, z0: c[2] - r, z1: c[2] + r };
    }
    if (type === "cylinder") {
      const r = num(z.radius, 0.002);
      const h = num(z.height, 0.006);
      const ax = vec(z.axis, [0, 0, 1]);
      const hx = ax[0] !== 0 ? h / 2 : r;
      const hy = ax[1] !== 0 ? h / 2 : r;
      const hz = ax[2] !== 0 ? h / 2 : r;
      return { x0: c[0] - hx, x1: c[0] + hx, y0: c[1] - hy, y1: c[1] + hy, z0: c[2] - hz, z1: c[2] + hz };
    }
    if (type === "stl") {
      const d = 0.2 * Math.min(domain.x, domain.y, domain.z || domain.x);
      const t = c;
      return { x0: t[0], x1: t[0] + d, y0: t[1], y1: t[1] + d, z0: t[2], z1: t[2] + d };
    }
    const sz = vec(z.size, [0.004, 0.004, 0.004]);
    return {
      x0: c[0] - sz[0] / 2,
      x1: c[0] + sz[0] / 2,
      y0: c[1] - sz[1] / 2,
      y1: c[1] + sz[1] / 2,
      z0: c[2] - sz[2] / 2,
      z1: c[2] + sz[2] / 2,
    };
  };

  /** 盒式线框（12 条边），投影后绘制 */
  const wireBox = (b: BBox) => {
    const c = dim === 2
      ? [
          P(b.x0, b.y0, 0), P(b.x1, b.y0, 0), P(b.x1, b.y1, 0), P(b.x0, b.y1, 0),
        ]
      : [
          P(b.x0, b.y0, b.z0), P(b.x1, b.y0, b.z0), P(b.x1, b.y1, b.z0), P(b.x0, b.y1, b.z0),
          P(b.x0, b.y0, b.z1), P(b.x1, b.y0, b.z1), P(b.x1, b.y1, b.z1), P(b.x0, b.y1, b.z1),
        ];
    const e =
      dim === 2
        ? [[0, 1], [1, 2], [2, 3], [3, 0]]
        : [[0, 1], [1, 2], [2, 3], [3, 0], [4, 5], [5, 6], [6, 7], [7, 4], [0, 4], [1, 5], [2, 6], [3, 7]];
    return e.map(([a, b2], i) => (
      <line key={i} x1={c[a][0]} y1={c[a][1]} x2={c[b2][0]} y2={c[b2][1]} />
    ));
  };

  /** 圆柱轮廓：2D 正视（轴向 z → 圆；轴向 x/y → 矩形）；3D 任意视角 →
   *  端面圆采样多边形 + 沿投影轴垂线的两条侧线。 */
  const drawCylinder = (z: Record<string, unknown>, cWorld: number[]) => {
    const r = num(z.radius, 0.002);
    const h = num(z.height, 0.006);
    const ax = vec(z.axis, [0, 0, 1]);
    if (dim === 2) {
      const [px, py] = P(cWorld[0], cWorld[1], 0);
      if (ax[2] !== 0) {
        return <circle cx={px} cy={py} r={Math.max(r * s, 4)} />;
      }
      if (ax[1] !== 0) {
        const p0 = P(cWorld[0] - r, cWorld[1] - h / 2, 0);
        const p1 = P(cWorld[0] + r, cWorld[1] + h / 2, 0);
        return <rect x={p0[0]} y={p0[1]} width={p1[0] - p0[0]} height={p1[1] - p0[1]} />;
      }
      const p0 = P(cWorld[0] - h / 2, cWorld[1] - r, 0);
      const p1 = P(cWorld[0] + h / 2, cWorld[1] + r, 0);
      return <rect x={p0[0]} y={p0[1]} width={p1[0] - p0[0]} height={p1[1] - p0[1]} />;
    }
    // 3D 任意视角：端面圆 = 轴正交平面上的半径 r 圆，逐点投影成多边形；
    // 侧线取投影轴方向的 2D 垂线，端点在圆周上（草图级近似，视觉正确）
    const norm = (v: number[]) => {
      const l = Math.hypot(v[0], v[1], v[2]) || 1;
      return [v[0] / l, v[1] / l, v[2] / l];
    };
    const axv = norm(ax);
    const a0 = Math.abs(axv[0]) < 0.9 ? [1, 0, 0] : [0, 1, 0];
    const cross = (a: number[], b: number[]) => [
      a[1] * b[2] - a[2] * b[1],
      a[2] * b[0] - a[0] * b[2],
      a[0] * b[1] - a[1] * b[0],
    ];
    const u0 = norm(cross(axv, a0));
    const v0 = norm(cross(axv, u0));
    const dir = [axv[0] * (h / 2), axv[1] * (h / 2), axv[2] * (h / 2)];
    const capPts = (sgn: number): [number, number][] => {
      const pts: [number, number][] = [];
      for (let i = 0; i <= 24; i++) {
        const t = (i / 24) * Math.PI * 2;
        const c = Math.cos(t) * r;
        const d = Math.sin(t) * r;
        const w = [
          cWorld[0] + sgn * dir[0] + u0[0] * c + v0[0] * d,
          cWorld[1] + sgn * dir[1] + u0[1] * c + v0[1] * d,
          cWorld[2] + sgn * dir[2] + u0[2] * c + v0[2] * d,
        ];
        pts.push(P(w[0], w[1], w[2]));
      }
      return pts;
    };
    const c1p = P(cWorld[0] - dir[0], cWorld[1] - dir[1], cWorld[2] - dir[2]);
    const c2p = P(cWorld[0] + dir[0], cWorld[1] + dir[1], cWorld[2] + dir[2]);
    const ddx = c2p[0] - c1p[0];
    const ddy = c2p[1] - c1p[1];
    const dl = Math.hypot(ddx, ddy) || 1;
    const nx2 = (-ddy / dl) * r * s;
    const ny2 = (ddx / dl) * r * s;
    const poly = (pts: [number, number][]) => pts.map((p) => p.join(",")).join(" ");
    return (
      <>
        <polygon points={poly(capPts(-1))} />
        <polygon points={poly(capPts(1))} />
        <line x1={c1p[0] - nx2} y1={c1p[1] - ny2} x2={c2p[0] - nx2} y2={c2p[1] - ny2} />
        <line x1={c1p[0] + nx2} y1={c1p[1] + ny2} x2={c2p[0] + nx2} y2={c2p[1] + ny2} />
      </>
    );
  };

  return (
    <div className="relative h-full w-full">
      {dim === 3 && (
        <div className="absolute bottom-2 left-2 z-10 flex gap-1">
          {([
            ["等轴测", Math.PI / 4, Math.PI / 5],
            ["前视", 0, 0],
            ["俯视", 0, Math.PI / 2],
            ["侧视", Math.PI / 2, 0],
          ] as [string, number, number][]).map(([lb, th, ph]) => (
            <button
              key={lb}
              onClick={() => setOrbit({ theta: th, phi: ph })}
              className="rounded-md bg-surface-2/90 px-2 py-0.5 text-[10px] text-ink-mute transition hover:text-ink"
              title={t("调整视角")}
            >
              {t(lb)}
            </button>
          ))}
          <span className="self-center px-1 text-[10px] text-ink-dim">{t("按住拖拽旋转")}</span>
        </div>
      )}
      {Object.keys(geometry).length > 0 && (
        <div className="absolute bottom-2 right-2 z-10 rounded-md bg-surface-2/90 px-2 py-0.5 text-[10px] text-ink-dim">
          {t("拖拽几何体可在 XY 平面内移动")}
        </div>
      )}
      <svg
        className="h-full w-full"
        viewBox={`0 0 ${W} ${H}`}
        preserveAspectRatio="xMidYMid meet"
        onMouseDown={(e) => {
          if (dim !== 3 || e.button !== 0) return;
          e.preventDefault(); // 禁止从坐标轴文字开始的文本选择（否则后续拖拽变成拖文字）
          dragRef.current = { x: e.clientX, y: e.clientY, moved: false };
          (e.currentTarget as SVGSVGElement).style.userSelect = "none";
        }}
        onMouseMove={(e) => {
          const g = geoDragRef.current;
          if (g) {
            const dpx = e.clientX - g.lastX;
            const dpy = e.clientY - g.lastY;
            g.lastX = e.clientX;
            g.lastY = e.clientY;
            if (Math.abs(dpx) + Math.abs(dpy) > 2) g.moved = true;
            const [ddx, ddy] = screenToWorldXY(dpx / s, -dpy / s);
            // 越过计算域边界就停住，避免把几何体拖到网格外
            g.cur = [
              Math.max(0, Math.min(domain.x, g.cur[0] + ddx)),
              Math.max(0, Math.min(domain.y, g.cur[1] + ddy)),
              g.cur[2],
            ];
            onMove(g.key, g.cur[0], g.cur[1]);
            return;
          }
          const d = dragRef.current;
          if (!d) return;
          const dx = e.clientX - d.x;
          const dy = e.clientY - d.y;
          if (Math.abs(dx) + Math.abs(dy) > 3) d.moved = true;
          d.x = e.clientX;
          d.y = e.clientY;
          setOrbit((o) => ({
            theta: o.theta - dx * 0.008,
            phi: Math.max(-1.45, Math.min(1.45, o.phi + dy * 0.008)),
          }));
        }}
        onMouseUp={(e) => {
          const d = dragRef.current;
          (e.currentTarget as SVGSVGElement).style.userSelect = "";
          setTimeout(() => {
            dragRef.current = null;
            geoDragRef.current = null;
          }, 0);
          if (d?.moved) onSelect(null);
        }}
        onClick={(e) => {
          if (dragRef.current?.moved || geoDragRef.current?.moved) {
            e.stopPropagation();
            return;
          }
          onSelect(null);
        }}
      >
      {/* 计算域 */}
      <g stroke="#5A66D8" strokeOpacity="0.85" strokeWidth="1.6" fill="rgba(90,102,216,0.05)">
        {wireBox({ x0: 0, x1: domain.x, y0: 0, y1: domain.y, z0: 0, z1: domain.z })}
      </g>
      {axisym && (
        <g>
          <line
            x1={P(0, 0, 0)[0]}
            y1={P(0, 0, 0)[1]}
            x2={P(0, domain.y, 0)[0]}
            y2={P(0, domain.y, 0)[1]}
            stroke="#00B0F4"
            strokeWidth="2"
            strokeDasharray="8 4"
          />
          <text x={P(0, 0, 0)[0] + 6} y={P(0, domain.y, 0)[1] - 8} fontSize="11" fill="#00B0F4">
            {t("轴线 r=0")}
          </text>
        </g>
      )}

      {Object.entries(geometry).map(([key, z]) => {
        const b = bboxOf(z);
        const type = String(z.type ?? "box");
        const c = vec(z.center, vec(z.translate, [domain.x / 2, domain.y / 2, domain.z / 2]));
        const sel = selected === key;
        const stroke = sel ? "#F5A623" : "#B0327E";
        const sw = sel ? 2.2 : 1.4;
        const xs = [P(b.x0, b.y0, b.z0)[0], P(b.x1, b.y1, b.z1)[0]];
        const ys = [P(b.x0, b.y0, b.z0)[1], P(b.x1, b.y1, b.z1)[1]];
        const hx0 = Math.min(...xs);
        const hx1 = Math.max(...xs);
        const hy0 = Math.min(...ys);
        const hy1 = Math.max(...ys);
        return (
          <g
            key={key}
            onMouseDown={(e) => {
              if (e.button !== 0) return;
              e.stopPropagation(); // 抢在画布之前：拖几何体，而不是旋转视角
              e.preventDefault(); // 避免从标签文字开始拖拽时选中文本
              const c0 = vec(z.center, [domain.x / 2, domain.y / 2, domain.z / 2]);
              geoDragRef.current = {
                key,
                cur: [c0[0], c0[1], c0[2]],
                lastX: e.clientX,
                lastY: e.clientY,
                moved: false,
              };
              const svgEl = (e.currentTarget as SVGGElement).ownerSVGElement;
              if (svgEl) svgEl.style.userSelect = "none";
              onSelect(key);
            }}
            onClick={(e) => {
              if (dragRef.current?.moved || geoDragRef.current?.moved) return;
              e.stopPropagation();
              onSelect(key);
            }}
            className="cursor-move"
          >
            {/* 命中区 */}
            <rect x={hx0 - 6} y={hy0 - 6} width={hx1 - hx0 + 12} height={hy1 - hy0 + 12} fill="transparent" />
            <g stroke={stroke} fill="none" strokeWidth={sw}>
              {type === "sphere" ? (
                <circle cx={(hx0 + hx1) / 2} cy={(hy0 + hy1) / 2} r={Math.max((hx1 - hx0) / 2, 4)} />
              ) : type === "cylinder" ? (
                drawCylinder(z, c)
              ) : type === "stl" ? (
                <rect
                  x={hx0}
                  y={hy0}
                  width={Math.max(hx1 - hx0, 8)}
                  height={Math.max(hy1 - hy0, 8)}
                  strokeDasharray="5 4"
                  fill="rgba(88,101,242,0.12)"
                />
              ) : (
                wireBox(b)
              )}
            </g>
            <text x={hx0} y={hy0 - 6} fontSize="11" fontWeight="600" fill={stroke}>
              {key} · {type}
            </text>
          </g>
        );
      })}

      {/* 坐标轴示意 */}
      <g strokeWidth="1.6" strokeLinecap="round">
        {(() => {
          const o = P(0, 0, 0);
          const ex = P(Math.max(domain.x * 0.12, 1e-4), 0, 0);
          const ey = P(0, Math.max(domain.y * 0.12, 1e-4), 0);
          const ez = P(0, 0, Math.max(domain.z * 0.12, 1e-4));
          return (
            <>
              <line x1={o[0]} y1={o[1]} x2={ex[0]} y2={ex[1]} stroke="#EC48BD" />
              <line x1={o[0]} y1={o[1]} x2={ey[0]} y2={ey[1]} stroke="#35ED7E" />
              {dim === 3 && <line x1={o[0]} y1={o[1]} x2={ez[0]} y2={ez[1]} stroke="#00B0F4" />}
              <text x={ex[0] + 6} y={ex[1] + 4} fontSize="12" fill="#EC48BD">
                {axisym ? "R" : "X"}
              </text>
              <text x={ey[0] + 6} y={ey[1] + 4} fontSize="12" fill="#35ED7E">
                {axisym ? "Z" : "Y"}
              </text>
              {dim === 3 && <text x={ez[0] + 6} y={ez[1] + 4} fontSize="12" fill="#00B0F4">Z</text>}
            </>
          );
        })()}
      </g>
    </svg>
    </div>
  );
}

const PARAM_FIELDS: Record<string, { key: string; label: string; unit: string; vec: number }[]> = {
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

/** 几何体参数编辑：按类型给出可编辑字段（标量/向量），实时写回表单。 */
function ZoneParamEditor({
  zone,
  onParam,
}: {
  zone: Record<string, unknown>;
  onParam: (field: string, idx: number | null, value: number) => void;
}) {
  const type = String(zone.type ?? "box");
  const fields = PARAM_FIELDS[type] ?? PARAM_FIELDS.box;
  return (
    <div>
      {fields.map((f) =>
        f.vec === 0 ? (
          <FieldRow key={f.key} label={`${t(f.label)} (${f.unit})`}>
            <NumberInput
              value={num0(zone[f.key])}
              step={0.0005}
              onChange={(v) => onParam(f.key, null, v)}
            />
          </FieldRow>
        ) : (
          <FieldRow key={f.key} label={`${t(f.label)} (${t(f.unit)})`}>
            <div className="flex gap-1">
              {["X", "Y", "Z"].map((ax, i) => (
                <NumberInput
                  key={ax}
                  value={vec0(zone[f.key], i)}
                  step={0.0005}
                  onChange={(v) => onParam(f.key, i, v)}
                />
              ))}
            </div>
          </FieldRow>
        ),
      )}
    </div>
  );
}

const num0 = (v: unknown) => (typeof v === "number" && isFinite(v) ? v : 0);
const vec0 = (v: unknown, i: number) => {
  const a = Array.isArray(v) ? v : [];
  return num0(a[i]);
};


/** 服务端目录浏览式工作区选择弹窗。
 *  浏览器原生文件夹选择框拿不到绝对路径（安全限制），因此由后端列出目录、
 *  前端弹窗导航，选定后交给后端创建/切换工作区。
 */
function WorkspacePicker({
  onClose,
  onPick,
}: {
  onClose: () => void;
  onPick: (path: string) => void;
}) {
  const [cur, setCur] = useState<{ path: string; parent: string | null }>({ path: "", parent: null });
  const [dirs, setDirs] = useState<{ name: string; path: string }[]>([]);
  const [manual, setManual] = useState("");
  const [home, setHome] = useState("");
  const [error, setError] = useState<string | null>(null);

  const browse = (p?: string) => {
    api
      .browseDirs(p)
      .then((r) => {
        setCur({ path: r.path, parent: r.parent });
        setDirs(r.dirs);
        setHome(r.home);
        setManual(r.path);
        setError(null);
      })
      .catch((e) => setError(errText(e)));
  };
  useEffect(() => browse(), []);

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/60" onClick={onClose}>
      <div
        className="flex h-[560px] w-[680px] flex-col overflow-hidden rounded-xl bg-surface-2 shadow-2xl"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="flex h-12 shrink-0 items-center justify-between border-b border-hairline px-5">
          <h3 className="text-[14px] font-semibold">{t("选择工作区文件夹")}</h3>
          <button onClick={onClose} className="text-ink-dim hover:text-ink">
            ✕
          </button>
        </div>
        <div className="flex shrink-0 items-center gap-2 border-b border-hairline px-5 py-2.5">
          <Button kind="ghost" className="h-7 px-2 text-[11px]" disabled={!cur.parent} onClick={() => browse(cur.parent ?? undefined)}>
            {t("⬆ 上级")}
          </Button>
          <Button kind="ghost" className="h-7 px-2 text-[11px]" onClick={() => browse(undefined)}>
            {t("此电脑")}
          </Button>
          <Button kind="ghost" className="h-7 px-2 text-[11px]" onClick={() => browse(home)}>
            {t("主目录")}
          </Button>
          <span className="ml-auto truncate font-mono text-[11px] text-ink-mute" title={cur.path}>
            {cur.path || t("此电脑")}
          </span>
        </div>
        <div className="min-h-0 flex-1 overflow-y-auto px-3 py-2">
          {error ? (
            <p className="px-2 text-xs text-warn">{error}</p>
          ) : dirs.length === 0 ? (
            <p className="px-2 text-xs text-ink-dim">{t("没有子文件夹。")}</p>
          ) : (
            dirs.map((d) => (
              <button
                key={d.path}
                onClick={() => browse(d.path)}
                className="block w-full truncate rounded-md px-2 py-1.5 text-left text-[13px] text-ink-mute transition hover:bg-surface hover:text-ink"
                title={d.path}
              >
                📁 {d.name}
              </button>
            ))
          )}
        </div>
        <div className="flex shrink-0 items-center gap-2 border-t border-hairline px-5 py-3">
          <input
            value={manual}
            onChange={(e) => setManual(e.target.value)}
            placeholder={t("或直接输入绝对路径")}
            className="h-8 flex-1 rounded-md border border-hairline bg-surface-deep px-2 font-mono text-[11px] text-ink outline-none focus:border-primary"
          />
          <Button kind="ghost" className="h-8 px-3 text-[11px]" onClick={() => browse(manual)}>
            {t("转到")}
          </Button>
          <Button
            kind="primary"
            className="h-8 px-3 text-[11px]"
            onClick={() => (manual.trim() ? onPick(manual.trim()) : cur.path && onPick(cur.path))}
          >
            {t("选择此文件夹")}
          </Button>
        </div>
      </div>
    </div>
  );
}
