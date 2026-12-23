/** Setup 页的表单核心 hook（从 Setup.tsx 拆出，P1-10）。
 *
 *  Role: 算例表单状态、本地草稿存取与全部 draft effects（回显/恢复/防抖/
 *        beforeunload）、YAML 与几何预览的防抖请求、派生量（尺寸/格子粘度/
 *        稳态预设/BC 数值）与几何体操作（增删改/重命名/装配序列/STL 上传）。
 *  Callers: views/Setup.tsx（三个面板的全部数据与回调）；
 *           useSetupCaseActions.ts（save/saveDraft/export/import/newCase/
 *           applyTemplate 以参数形式从这里取 form/set/ref 等）。
 *
 *  为什么拆：Setup.tsx 单文件混合多个关注点（1861 行，远超 500 行红线）。
 *  effect 顺序与原文件逐条一致（loadWs 之后的回显 → 草稿恢复 → 防抖 →
 *  beforeunload → 徽标回收 → 预览）：草稿恢复 effect 与回显 effect 的先后
 *  是修过的真实 bug 场景（loadedForRef 凭据），不许换序。
 *  保存相关的呈现状态（busy/saved/saveErr/savedTimer）与表单同生命周期，
 *  留在此 hook 内以保住 savedTimer 清理 effect 的原位。
 */
import { useEffect, useRef, useState } from "react";
import { useParams } from "react-router-dom";
import { api } from "../../lib/api";
import { t } from "../../lib/i18n";
import { useCases } from "../../lib/caseContext";
import { useToast } from "../../components/ui/feedback";
import { normAssembly } from "../../lib/assembly";
import type { CaseCreateRequest, GeometryPreviewResponse, StlUploadResponse } from "../../lib/types";
import { errText, serializeForm } from "./model";

export const DEFAULT_FORM: CaseCreateRequest = {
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

export function useSetupForm() {
  const { activeCase, newModeRef } = useCases();
  const params = useParams();
  const toast = useToast();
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
  /** 保存失败的表单 inline 报错（P0-2：与 previewErr 同一呈现模式） */
  const [saveErr, setSaveErr] = useState<string | null>(null);
  /** 「已保存」徽标 2s 回收定时器：卸载时必须清理（P2-2） */
  const savedTimer = useRef<number | null>(null);
  /** 网格数 / 尺寸+分辨率 两种设定方式 */
  const [gridMode, setGridMode] = useState<"cells" | "size">("cells");
  /** 当前选中的几何体（画布点选或列表点选），驱动参数编辑卡片 */
  const [selZone, setSelZone] = useState<string | null>(null);
  /** 当前选中的反选操作（装配序列中的序号），驱动反选说明卡片 */
  const [selInv, setSelInv] = useState<number | null>(null);
  /** 编辑模式：表单从某个已有算例载入，「进入监控/保存草稿」回写该算例而非新建 */
  const [editingId, setEditingId] = useState<string | null>(null);
  const loadedForRef = useRef<string | null>(null);
  /** 草稿机制（P1-3）：渲染期同步的最新表单（异步回调里取当前值）与
   *  上次加载/保存/放弃时的序列化基线 —— 表单 ≠ 基线 ⇒ 有未保存修改。 */
  const formRef = useRef(form);
  formRef.current = form;
  const baselineRef = useRef(serializeForm(DEFAULT_FORM));
  /** 存在未保存修改：beforeunload 拦截浏览器刷新/关页 */
  const [dirty, setDirty] = useState(false);
  /** 草稿写失败每个 mount 只提醒一次，避免防抖触发时 toast 刷屏 */
  const draftWarned = useRef(false);

  /** 导出范围：full = 当前表单完整配置；zone = 只保留选中几何体的单实体配置 */
  const [exportScope, setExportScope] = useState<"full" | "zone">("full");
  // ── 本地草稿（P1-3）：sessionStorage 键按编辑目标隔离，恢复时不跨算例串数据 ──
  const draftKeyFor = (id: string | null) => `lbm_console_draft_setup_${id ?? "new"}`;
  /** 读草稿；条目损坏先清除再响亮失败（调用点 toast）——不清则每次 mount 重复解析失败。 */
  const readDraft = (key: string): CaseCreateRequest | null => {
    const raw = sessionStorage.getItem(key);
    if (!raw) return null;
    try {
      return JSON.parse(raw) as CaseCreateRequest;
    } catch {
      sessionStorage.removeItem(key);
      throw new Error(t("本地草稿已损坏，已自动清除"));
    }
  };
  /** 写草稿：storage 不可用（隐私模式/配额满）时响亮失败一次，不静默丢失。 */
  const writeDraft = (key: string, f: CaseCreateRequest) => {
    try {
      sessionStorage.setItem(key, serializeForm(f));
    } catch (e) {
      if (!draftWarned.current) {
        draftWarned.current = true;
        toast(t("本地草稿保存失败：{msg}", { msg: errText(e) }), "error");
      }
    }
  };
  const clearDraft = (key: string) => {
    try {
      sessionStorage.removeItem(key);
    } catch (e) {
      // 清不掉不至于毁数据（最坏是多恢复一次旧草稿），warn 即可
      console.warn("[Setup] 清除本地草稿失败", e);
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
        // 该算例名下有未保存的本地草稿：以服务端配置为底，把草稿的未保存
        // 修改叠回去（P1-3）——「误点栏目切走再切回」时编辑中的修改不丢。
        // 显式打开的正是本算例本人，不违反「草稿不覆盖显式回显」的约束。
        let draft: CaseCreateRequest | null = null;
        try {
          draft = readDraft(draftKeyFor(cid));
        } catch (e) {
          toast(errText(e), "error");
        }
        const merged = { ...formRef.current, ...kw } as CaseCreateRequest;
        // 基线取服务端配置（不含草稿）：表单随即被草稿顶离基线，未保存
        // 修改继续留存、dirty 继续为真。
        baselineRef.current = serializeForm(merged);
        setForm(draft ? { ...merged, ...draft } : merged);
        setEditingId(cid);
        if (draft) toast(t("已恢复本地草稿"));
      })
      .catch((e) => {
        setEditingId(null);
        toast(t("算例配置回读失败：{msg}", { msg: String(e?.message ?? e) }), "error");
      });
  }, [params.caseId, activeCase?.id]); // eslint-disable-line react-hooks/exhaustive-deps

  // 草稿恢复（mount 一次）：仅当没有任何显式加载占用 loadedForRef 时
  // （显式打开算例 / 导入 / 保存都以它为凭据，服务端配置优先）。
  const draftRestored = useRef(false);
  useEffect(() => {
    if (draftRestored.current) return;
    draftRestored.current = true;
    if (loadedForRef.current) return;
    try {
      const draft = readDraft(draftKeyFor(null));
      if (!draft) return;
      setForm((f) => ({ ...f, ...draft }));
      // 基线保持初值：恢复出来的正是「未保存修改」——草稿继续留存、
      // dirty 为真，刷新/关页仍被 beforeunload 拦截。
      toast(t("已恢复本地草稿"));
    } catch (e) {
      toast(errText(e), "error");
    }
  }, []); // eslint-disable-line react-hooks/exhaustive-deps

  // 草稿防抖落盘（500ms）：与预览同一模式。表单与基线一致（刚加载/刚
  // 保存/刚放弃）时清除草稿并解除 dirty；否则写入并置 dirty。
  useEffect(() => {
    const timer = setTimeout(() => {
      const key = draftKeyFor(editingId);
      if (serializeForm(form) === baselineRef.current) {
        clearDraft(key);
        setDirty(false);
        return;
      }
      writeDraft(key, form);
      setDirty(true);
    }, 500);
    return () => clearTimeout(timer);
  }, [form, editingId]); // eslint-disable-line react-hooks/exhaustive-deps

  // dirty 时拦截浏览器刷新/关页（SPA 内路由切换由上面的草稿机制兜底）
  useEffect(() => {
    if (!dirty) return;
    const onBeforeUnload = (e: BeforeUnloadEvent) => {
      e.preventDefault();
      e.returnValue = ""; // Chrome 要求 returnValue 才弹确认框
    };
    window.addEventListener("beforeunload", onBeforeUnload);
    return () => window.removeEventListener("beforeunload", onBeforeUnload);
  }, [dirty]);

  // 「已保存」徽标回收定时器的卸载清理（P2-2）
  useEffect(
    () => () => {
      if (savedTimer.current) clearTimeout(savedTimer.current);
    },
    [],
  );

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
        // 静默理由：几何预览失败时配置预览卡已用 previewErr 明示，不重复弹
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
    // 每个 await 都在 try/catch 里（P0-4）：上传超时（300s）/ 格式错误 /
    // 超 50MB 按文件逐个 toast；单个文件失败不中断批量导入，其余文件继续。
    for (const f of Array.from(files)) {
      try {
        const info = await api.uploadStl(f);
        setStls((s) => [...s, info]);
        const zone = `stl_${info.id}`;
        setForm((fd) => ({
          ...fd,
          geometry: { ...fd.geometry, [zone]: { type: "stl", path: info.path, scale: 1, translate: [0, 0, 0] } },
          assembly: [...normAssembly(fd), { kind: "zone", key: zone }],
        }));
      } catch (e) {
        toast(t("上传 {name} 失败：{msg}", { name: f.name, msg: errText(e) }), "error");
      }
    }
    setBusy(false);
  };

  /** 渲染/保存共用的装配序列（每轮渲染规范化一次）。 */
  const steps = normAssembly(form);

  return {
    form,
    setForm,
    set,
    editingId,
    setEditingId,
    loadedForRef,
    formRef,
    baselineRef,
    draftKeyFor,
    clearDraft,
    yaml,
    previewErr,
    preview,
    busy,
    setBusy,
    saved,
    setSaved,
    savedTimer,
    saveErr,
    setSaveErr,
    stls,
    gridMode,
    setGridMode,
    selZone,
    setSelZone,
    selInv,
    setSelInv,
    exportScope,
    setExportScope,
    steps,
    size,
    setSizeAxis,
    nuLu,
    suthAs,
    suthTs,
    nuWarn,
    ssPreset,
    bcValOf,
    setBcVal,
    normBcValues,
    changeDx,
    addPrimitive,
    setZoneParam,
    removeZone,
    addInvert,
    moveStep,
    removeInvert,
    setZoneStr,
    renameZone,
    onStl,
  };
}
