/** 监控页侧栏的统计卡 + 资源卡（从 views/Monitor.tsx 拆出，P1-10）。
 *
 *  Role: 五张 Stat（MLUPS/JIT/单步/GPU/RAM）+ 四行资源条
 *        （CPU/内存/加速器/后端），真实硬件探测不到就显示「未检测到」。
 *  Callers: views/Monitor.tsx（侧栏前两张卡）。
 *
 *  为什么拆：Monitor.tsx 单文件混合 hook/effect 编排与六块展示 UI
 *  （810 行，远超 500 行红线）。gpu/ramGb 的推导行随本组件搬入，
 *  与原文件逐字一致。
 */
import { t } from "../../lib/i18n";
import type { RunProgress, SystemInfo } from "../../lib/types";
import { Card, ProgressBar, Stat } from "../../components/ui/primitives";
import { num } from "./model";

/** 资源卡的全部输入：系统探测结果 + 当前进度。 */
export interface ResourceCardsProps {
  sys: SystemInfo | null;
  progress: RunProgress | null;
}

/** 一行资源：有真实百分比才画进度条，否则留空位（不编造利用率）。 */
function ResourceRow({
  label,
  detail,
  pct,
  bar,
}: {
  label: string;
  detail: string;
  pct: number | null;
  bar: string;
}) {
  // nvidia-smi 可能给出 "nan"/"N/A"，_num 会照收成 NaN；非有限一律当未采集。
  const p = pct != null && Number.isFinite(pct) ? pct : null;
  return (
    <div className="mb-3 last:mb-0">
      <div className="mb-1.5 flex items-center justify-between gap-3">
        <span className="shrink-0 text-xs text-ink-mute">{label}</span>
        <span className="truncate text-right font-mono text-[11px] text-ink-dim" title={detail}>
          {detail}
        </span>
      </div>
      {p != null ? (
        <div className="flex items-center gap-2">
          <ProgressBar value={p} className={bar} />
          <span className="w-9 shrink-0 text-right font-mono text-[11px] font-semibold">{p.toFixed(0)}%</span>
        </div>
      ) : (
        <div className="h-1.5" />
      )}
    </div>
  );
}

export function ResourceCards({ sys, progress }: ResourceCardsProps) {
  const gpu = sys?.gpus?.[0] ?? null;
  const ramGb = sys?.memory_total_mb ? (sys.memory_total_mb / 1024).toFixed(1) : null;
  return (
    <>
      <div className="grid grid-cols-2 gap-3">
        <Stat
          label={t("MLUPS 当前")}
          value={progress ? num(progress.mlups).toFixed(2) : "—"}
          hint={progress ? (progress.steady ? t("稳态步进") : t("瞬态推进")) : "—"}
          tone="success"
        />
        <Stat
          label={t("JIT 编译")}
          value={progress?.compile_s != null ? `${num(progress.compile_s).toFixed(2)} s` : "—"}
          hint={progress?.compile_s != null ? t("首步编译 · 不计入 MLUPS") : "—"}
        />
        <Stat label={t("单步耗时")} value={progress ? `${(num(progress.step_ms) / 1000).toFixed(1)} s` : "—"} hint={progress ? t("打印间隔") : "—"} />
        <Stat
          label="GPU"
          value={gpu ? (gpu.utilization_pct != null ? `${num(gpu.utilization_pct).toFixed(0)} %` : t("在线")) : t("未检测到")}
          hint={gpu ? gpu.name : sys ? t("本机无 NVIDIA GPU") : t("检测中…")}
          tone={gpu ? "success" : "default"}
        />
        <Stat
          label="RAM"
          value={ramGb ? `${ramGb} GB` : "—"}
          hint={sys?.cpu.cores ? `${sys.cpu.cores} ${t("逻辑核")}` : "—"}
        />
      </div>

      <Card title={t("资源")}>
        <ResourceRow
          label="CPU"
          detail={sys?.cpu.name ?? t("检测中…")}
          pct={null}
          bar="bg-data-cyan"
        />
        <ResourceRow
          label={t("内存")}
          detail={ramGb ? `${ramGb} GB ${t("总量")}` : "—"}
          pct={null}
          bar="bg-success"
        />
        <ResourceRow
          label={t("加速器")}
          detail={gpu ? gpu.name : t("未检测到 NVIDIA GPU（将使用 CPU）")}
          pct={gpu?.utilization_pct ?? null}
          bar="bg-primary"
        />
        <ResourceRow label={t("后端")} detail={sys?.taichi_installed ? t("Taichi 已安装") : t("Taichi 缺失")} pct={null} bar="bg-data-cyan" />
      </Card>
    </>
  );
}
