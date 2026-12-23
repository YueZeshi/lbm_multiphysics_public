/** Setup 页右栏「边界条件」section（从 Setup.tsx 拆出，P1-10）。
 *
 *  Role: 按维度列出各面 BC 类型（原生 select，P2-8 取舍注释原样保留），
 *        inlet 面速度与 Ma 提示、outlet 面 ρ 与 Δp 提示。
 *  Callers: views/setup/SetupRightPanel.tsx。
 *
 *  为什么拆：Setup.tsx 单文件混合多个关注点（1861 行，远超 500 行红线）。
 *  前置 hairline（原 1663 行）随本节搬入，右栏分隔线总数不变。
 */
import { t } from "../../../lib/i18n";
import { Card, FieldRow, NumberInput } from "../../../components/ui/primitives";
import { Icon } from "../../../components/ui/icons";
import type { CaseCreateRequest } from "../../../lib/types";
import { fmt } from "../../../lib/fmt";
import { AX_FACE_LABELS, BC_TYPES } from "../model";

export function SetupBcSection({
  form,
  set,
  bcValOf,
  setBcVal,
}: {
  form: CaseCreateRequest;
  set: <K extends keyof CaseCreateRequest>(k: K, v: CaseCreateRequest[K]) => void;
  bcValOf: (face: string) => { velocity?: number[]; rho?: number };
  setBcVal: (face: string, patch: { velocity?: number[]; rho?: number }) => void;
}) {
  return (
    <>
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
              {/* 取舍（P2-8）：6 个 BC 选项（含 outlet_convective 这类长标识符）
                  用 Segmented 在 288px 侧栏里必然溢出爆版，故保留原生 select；
                  aria-label 补上无障碍名称（覆盖外层 label 的面名），
                  样式沿用本文件紧凑控件规范（border-hairline / bg-surface-deep /
                  rounded-chip / focus ring），与 NumberInput 一致。 */}
              <select
                value={form.bc[face]}
                onChange={(e) => set("bc", { ...form.bc, [face]: e.target.value })}
                aria-label={t("{face} 边界条件类型", { face })}
                className="h-7 rounded-chip border border-hairline bg-surface-deep px-2 font-mono text-[11px] text-ink outline-none focus-visible:ring-2 focus-visible:ring-primary/70"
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
                    {ma > 0.2 ? (
                <>
                  <Icon name="alert" size={12} /> {t("Ma 过大易失稳，建议 < 0.2（调小 U 或 dt）")}
                </>
              ) : null}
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

    </>
  );
}
