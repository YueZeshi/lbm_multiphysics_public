/** 监控页侧栏的诊断表卡（从 views/Monitor.tsx 拆出，P1-10）。
 *
 *  Role: 三态圆点 + 等宽数值的诊断行渲染（数据行由 monitor/model.ts 的
 *        diagRowsOf 构造）。
 *  Callers: views/Monitor.tsx（侧栏诊断卡）。
 *
 *  为什么拆：Monitor.tsx 单文件混合 hook/effect 编排与六块展示 UI
 *  （810 行，远超 500 行红线）。
 */
import { t } from "../../lib/i18n";
import { Card } from "../../components/ui/primitives";
import { DIAG_DOT, DIAG_TEXT, type DiagRow } from "./model";

/** 诊断表卡的全部输入：构造好的诊断行。 */
export interface DiagTableProps {
  diagRows: DiagRow[];
}

export function DiagTable({ diagRows }: DiagTableProps) {
  return (
    <Card title={t("诊断")}>
      <div className="space-y-1.5">
        {diagRows.map(([label, val, tone]) => (
          <div key={label} className="flex items-center justify-between">
            <span className="flex items-center gap-2.5 text-xs text-ink-mute">
              <span className={`h-2 w-2 rounded-full ${DIAG_DOT[tone]}`} />
              {t(label)}
            </span>
            <span className={`font-mono text-xs font-semibold ${DIAG_TEXT[tone]}`}>{t(val)}</span>
          </div>
        ))}
      </div>
    </Card>
  );
}
