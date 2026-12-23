/** 左栏：算例信息 + 物理场树（从 Workbench.tsx 拆出，P1-10 / R18）。 */
import { t } from "../../lib/i18n";
import type { CaseSummary, FieldDescriptor } from "../../lib/types";

interface FieldTreeProps {
  activeCase: CaseSummary;
  groups: [string, FieldDescriptor[]][];
  activeField: string;
  onSelectField: (key: string) => void;
}

export function FieldTree({ activeCase, groups, activeField, onSelectField }: FieldTreeProps) {
  return (
    <aside className="flex w-48 shrink-0 flex-col overflow-y-auto bg-surface-2 xl:w-60">
      <div className="px-4 py-4">
        <h3 className="mb-2 text-[11px] font-semibold uppercase tracking-[0.6px] text-ink-dim">{t("算例")}</h3>
        <div className="rounded-chip bg-primary-soft px-2.5 py-2">
          <div className="font-mono text-[13px] font-semibold">{activeCase.name}</div>
          <div className="text-[11px] text-ink-mute">
            {activeCase.dimension}D · {activeCase.status === "running" ? t("运行中") : t("已完成")}
          </div>
        </div>
      </div>
      <div className="hairline" />
      <div className="flex-1 px-4 py-4">
        <h3 className="mb-2 text-[11px] font-semibold uppercase tracking-[0.6px] text-ink-dim">{t("物理场")}</h3>
        {groups.map(([group, items]) => (
          <div key={group} className="mb-3">
            <div className="px-1 pb-1 pt-2 text-[11px] font-semibold tracking-[0.5px] text-ink-dim">{group}</div>
            {items.map((f) => (
              <button
                key={f.key}
                onClick={() => onSelectField(f.key)}
                className={`flex w-full items-center gap-2 rounded-chip px-2 py-1.5 text-left text-[13px] transition ${
                  activeField === f.key
                    ? "bg-primary-soft font-semibold text-ink"
                    : "text-ink-mute hover:bg-surface hover:text-ink"
                }`}
              >
                {activeField === f.key && <span className="h-1.5 w-1.5 rounded-full bg-primary" />}
                {f.label}
              </button>
            ))}
          </div>
        ))}
      </div>
    </aside>
  );
}
