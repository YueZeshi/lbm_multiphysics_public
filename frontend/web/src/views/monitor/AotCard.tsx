/** 监控页侧栏的 AOT 工件卡（从 views/Monitor.tsx 拆出，P1-10）。
 *
 *  Role: 导出状态展示 / arch 选择 / 编译并导出 / 校验当前配置。
 *  Callers: views/Monitor.tsx（侧栏 AOT 卡）。
 *
 *  为什么拆：Monitor.tsx 单文件混合 hook/effect 编排与六块展示 UI
 *  （810 行，远超 500 行红线）。导出/校验的动作与轮询 effect 仍留在
 *  Monitor 本体，本组件只消费 props。
 */
import { t } from "../../lib/i18n";
import type { AotCheckResult, AotStatus, CaseSummary } from "../../lib/types";
import { Button, Card, Chip, Segmented } from "../../components/ui/primitives";
import { Icon } from "../../components/ui/icons";

/** AOT 卡的全部输入：状态 / arch / 忙碌态 / 四个动作回调。 */
export interface AotCardProps {
  aot: AotStatus | null;
  aotArch: string;
  setAotArch: React.Dispatch<React.SetStateAction<string>>;
  aotBusy: boolean;
  exportAot: () => void;
  aotCheck: AotCheckResult | null;
  aotCheckBusy: boolean;
  checkAot: () => void;
  activeCase: CaseSummary | null;
}

export function AotCard({
  aot,
  aotArch,
  setAotArch,
  aotBusy,
  exportAot,
  aotCheck,
  aotCheckBusy,
  checkAot,
  activeCase,
}: AotCardProps) {
  return (
    <Card title={t("AOT 工件")}>
      <p className="mb-2 text-[11px] leading-relaxed text-ink-dim">
        {t("把当前变体的 kernels + fields 编译为 AOT 工件（含配置指纹），供目标平台的 C++ Taichi 运行时免编译加载。冷变体首次编译约 1-3 分钟。")}
      </p>
      {aot?.exported && (
        <div className="mb-2 space-y-0.5 rounded-chip border border-hairline bg-elevated px-2.5 py-2 font-mono text-[11px] text-ink">
          <div className="flex items-center justify-between">
            <span className="inline-flex items-center gap-1 text-success">
                <Icon name="check" size={12} strokeWidth={2.5} />
                {t("已导出")}
              </span>
            <span className="text-ink-dim">{aot.arch}</span>
          </div>
          <div className="text-ink-dim">
            {aot.kernels} kernels · {aot.fields} fields
            {aot.excluded_kernels ? ` · ${aot.excluded_kernels} ${t("排除")}` : ""}
          </div>
          <div className="text-ink-dim">Taichi {aot.taichi}</div>
        </div>
      )}
      {aotCheck && (
        <div
          className={`mb-2 rounded-chip border px-2.5 py-2 text-[11px] leading-relaxed ${
            aotCheck.ok ? "border-success/40 text-success" : "border-warn/40 text-warn"
          }`}
        >
          {aotCheck.ok
            ? t("配置与工件匹配（编译期冻结项一致）。")
            : `${t("配置与工件不匹配：")}${aotCheck.message ?? ""}`}
        </div>
      )}
      <div className="mb-2 flex justify-center">
        <Segmented
          options={[
            { value: "cpu", label: "CPU" },
            { value: "gpu", label: "GPU" },
            { value: "cuda", label: "CUDA" },
          ]}
          value={aotArch}
          onChange={(v) => setAotArch(v as string)}
        />
      </div>
      {aot?.active_run ? (
        <Chip tone="warn">
          <span className="mr-1.5 inline-block h-2 w-2 animate-pulse rounded-full bg-warn align-middle" />
          {t("导出中…")}
        </Chip>
      ) : (
        <Button kind="ghost" className="w-full" disabled={!activeCase || aotBusy} onClick={exportAot}>
          {aotBusy ? t("启动中…") : t("编译并导出")}
        </Button>
      )}
      {aot?.exported && (
        <Button kind="ghost" className="mt-1.5 w-full" disabled={aotCheckBusy} onClick={checkAot}>
          {aotCheckBusy ? t("校验中…") : t("校验当前配置")}
        </Button>
      )}
    </Card>
  );
}
