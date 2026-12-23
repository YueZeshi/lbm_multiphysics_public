/** Setup 页右栏容器：五个 section 卡片的组合（从 Setup.tsx 拆出，P1-10）。
 *
 *  Role: 只负责组合 —— 维度/计算域、几何体参数/全局反选、物理模块/轴对称、
 *        边界条件、配置预览/保存按钮区，并按原顺序保留间隔 hairline。
 *  Callers: views/Setup.tsx（根容器第三栏）。
 *
 *  为什么拆：Setup.tsx 单文件混合多个关注点（1861 行，远超 500 行红线）。
 *  本组件零 state 零 effect：五个 section 的 props 在此原样转发；
 *  WorkspacePicker 弹窗按目标结构留在 Setup.tsx（fixed 遮罩，DOM 位置无关）。
 */
import type { Dispatch, SetStateAction } from "react";
import type { AssemblyStep, CaseCreateRequest } from "../../lib/types";
import { SetupDomainSection } from "./sections/SetupDomainSection";
import { SetupGeometrySection } from "./sections/SetupGeometrySection";
import { SetupPhysicsSection } from "./sections/SetupPhysicsSection";
import { SetupBcSection } from "./sections/SetupBcSection";
import { SetupYamlSection } from "./sections/SetupYamlSection";

export function SetupRightPanel({
  form,
  set,
  setForm,
  gridMode,
  setGridMode,
  size,
  setSizeAxis,
  changeDx,
  suthAs,
  suthTs,
  nuLu,
  nuWarn,
  ssPreset,
  selZone,
  setSelZone,
  selInv,
  setSelInv,
  steps,
  renameZone,
  setZoneStr,
  setZoneParam,
  removeZone,
  removeInvert,
  bcValOf,
  setBcVal,
  exportScope,
  setExportScope,
  previewErr,
  yaml,
  openImport,
  exportYaml,
  copyYaml,
  editingId,
  busy,
  saved,
  saveErr,
  saveDraft,
  save,
  onCancel,
  onSampling,
}: {
  form: CaseCreateRequest;
  set: <K extends keyof CaseCreateRequest>(k: K, v: CaseCreateRequest[K]) => void;
  setForm: Dispatch<SetStateAction<CaseCreateRequest>>;
  gridMode: "cells" | "size";
  setGridMode: Dispatch<SetStateAction<"cells" | "size">>;
  size: { lx: number; ly: number; lz: number };
  setSizeAxis: (axis: "nx" | "ny" | "nz", metres: number) => void;
  changeDx: (v: number) => void;
  suthAs: number;
  suthTs: number;
  nuLu: number;
  nuWarn: boolean;
  ssPreset: string;
  selZone: string | null;
  setSelZone: Dispatch<SetStateAction<string | null>>;
  selInv: number | null;
  setSelInv: Dispatch<SetStateAction<number | null>>;
  steps: AssemblyStep[];
  renameZone: (oldKey: string, newKey: string) => boolean;
  setZoneStr: (key: string, field: string, value: string) => void;
  setZoneParam: (key: string, field: string, idx: number | null, value: number) => void;
  removeZone: (key: string) => void;
  removeInvert: (i: number) => void;
  bcValOf: (face: string) => { velocity?: number[]; rho?: number };
  setBcVal: (face: string, patch: { velocity?: number[]; rho?: number }) => void;
  exportScope: "full" | "zone";
  setExportScope: Dispatch<SetStateAction<"full" | "zone">>;
  previewErr: string | null;
  yaml: string;
  openImport: (files?: File[]) => void;
  exportYaml: () => void;
  copyYaml: () => void;
  editingId: string | null;
  busy: boolean;
  saved: boolean;
  saveErr: string | null;
  saveDraft: () => void;
  save: () => void;
  onCancel: () => void;
  onSampling: () => void;
}) {
  return (
    <aside className="flex w-full shrink-0 flex-col overflow-y-auto bg-surface-2 xl:w-80">
      <SetupDomainSection
        form={form}
        set={set}
        setForm={setForm}
        gridMode={gridMode}
        setGridMode={setGridMode}
        size={size}
        setSizeAxis={setSizeAxis}
        changeDx={changeDx}
        suthAs={suthAs}
        suthTs={suthTs}
        nuLu={nuLu}
        nuWarn={nuWarn}
        ssPreset={ssPreset}
      />
      <SetupGeometrySection
        selZone={selZone}
        form={form}
        renameZone={renameZone}
        setZoneStr={setZoneStr}
        setZoneParam={setZoneParam}
        setSelZone={setSelZone}
        removeZone={removeZone}
        selInv={selInv}
        steps={steps}
        removeInvert={removeInvert}
        setSelInv={setSelInv}
      />
      <SetupPhysicsSection form={form} set={set} />
      <SetupBcSection form={form} set={set} bcValOf={bcValOf} setBcVal={setBcVal} />
      <SetupYamlSection
        selZone={selZone}
        form={form}
        openImport={openImport}
        exportYaml={exportYaml}
        copyYaml={copyYaml}
        exportScope={exportScope}
        setExportScope={setExportScope}
        previewErr={previewErr}
        yaml={yaml}
        saveErr={saveErr}
        editingId={editingId}
        busy={busy}
        saved={saved}
        saveDraft={saveDraft}
        save={save}
        onCancel={onCancel}
        onSampling={onSampling}
      />
    </aside>
  );
}
