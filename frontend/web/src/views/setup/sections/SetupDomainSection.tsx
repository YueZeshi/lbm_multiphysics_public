/** Setup 页右栏「维度 + 计算域」section（从 Setup.tsx 拆出，P1-10）。
 *
 *  Role: 维度切换（2D/3D/轴对称，含 BC 面集联动）、网格数 ↔ 尺寸+分辨率
 *        双向联动、DX/DT、黏度模型（常数/Sutherland/混合物）、格子粘度与
 *        τ 提示、可压缩性模型、初始流场速度、运行模式与终止时间/稳态容差。
 *  Callers: views/setup/SetupRightPanel.tsx。
 *
 *  为什么拆：Setup.tsx 单文件混合多个关注点（1861 行，远超 500 行红线）。
 *  纯展示 + 回调：派生量（size/nuLu/ssPreset…）由 useSetupForm 算好传入；
 *  尾部 hairline（原 1459 行）随本节搬入，右栏分隔线总数不变。
 */
import type { Dispatch, SetStateAction } from "react";
import { t } from "../../../lib/i18n";
import { Card, FieldRow, NumberInput, Segmented } from "../../../components/ui/primitives";
import { Icon } from "../../../components/ui/icons";
import type { CaseCreateRequest } from "../../../lib/types";
import { fmt } from "../../../lib/fmt";
import { clean6 } from "../model";

export function SetupDomainSection({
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
}) {
  return (
    <>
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
                // 首次切到轴对称给验收配方默认（strict；标量闭合是唯一行为，无模式可配）
                flow_format: f.flow_format ?? "strict",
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
          {/* 与 DX 同标准（changeDx 的 if (!(v > 0)) return;）：dt<=0 会让
              ν_lu=0、steps=Infinity，坏配置不许进表单（P1-1） */}
          <NumberInput
            value={form.dt}
            step={1e-4}
            min={0}
            onChange={(v) => {
              if (!(v > 0)) return;
              set("dt", v);
            }}
          />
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
            {nuWarn ? (
                  <>
                    <Icon name="alert" size={12} /> {t("建议调 DT/DX")}
                  </>
                ) : null}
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
              {/* dt 无效（<=0）时拒绝反算 steps：v/0 = Infinity 会写坏配置（P1-1）。
                  显示值一次 Number() 转换，不再强转类型（P2-9）。 */}
              <NumberInput
                value={Number((form.steps * form.dt).toFixed(2))}
                onChange={(v) => {
                  if (!(form.dt > 0)) return;
                  set("steps", Math.round(v / form.dt));
                }}
              />
            </FieldRow>
            <FieldRow label={t("总步数")}>
              <NumberInput value={form.steps} onChange={(v) => set("steps", v)} />
            </FieldRow>
          </>
        )}
      </Card>
      <div className="hairline" />

    </>
  );
}
