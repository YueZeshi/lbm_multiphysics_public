/** Shared UI primitives — the design-token layer of the console.
 *  All colours come from tailwind.config.ts (CSS-variable-driven, theme-aware).
 *  No hardcoded hex — every colour is a semantic token that auto-flips
 *  between dark and light via [data-theme] on <html>.
 */
import { useState, type ReactNode } from "react";
import { Icon, type IconName } from "./icons";

export function Chip({
  children,
  tone = "neutral",
  dot,
}: {
  children: ReactNode;
  tone?: "neutral" | "active" | "success" | "warn" | "danger";
  dot?: boolean;
}) {
  const tones: Record<string, string> = {
    neutral: "bg-surface text-ink-mute",
    active: "bg-primary-soft text-ink",
    success: "bg-success-bg text-success",
    warn: "bg-warn-bg text-warn",
    danger: "bg-danger-bg text-danger-text",
  };
  // 状态不只靠颜色承载：色觉障碍用户拿不到色调差异，给一个语义图标前缀。
  // dot 形态（顶栏连接状态）已有视觉点，不再叠图标。
  // 字形用 Icon 而不是 "✓/!/✕" 文本：跨字体基线不齐，且与全站 stroke 语言一致。
  const glyph: Record<string, IconName> = { success: "check", warn: "alert", danger: "close" };
  return (
    <span className={`inline-flex items-center gap-1.5 rounded-chip px-2.5 py-1 text-[11px] font-medium ${tones[tone]}`}>
      {dot ? (
        <span className="h-1.5 w-1.5 rounded-full bg-current" />
      ) : glyph[tone] ? (
        <Icon name={glyph[tone]} size={12} strokeWidth={2.5} />
      ) : null}
      {children}
    </span>
  );
}

export function Button({
  children,
  kind = "ghost",
  className = "",
  ...rest
}: {
  kind?: "primary" | "ghost" | "danger" | "success";
} & React.ButtonHTMLAttributes<HTMLButtonElement>) {
  const kinds: Record<string, string> = {
    primary: "bg-primary text-ink font-semibold hover:brightness-110 shadow-glow",
    ghost: "bg-surface text-ink-mute hover:text-ink hover:bg-surface-3",
    success: "bg-success-bg text-success font-medium hover:brightness-110",
    danger: "bg-danger-bg text-danger-text font-semibold hover:brightness-110",
  };
  // 尺寸/内边距/字号走 .btn-base（components 层，见 styles/index.css），
  // 不再写成 h-9 px-3.5 text-[13px] —— 否则调用方传的紧凑尺寸（h-7 / px-2 /
  // text-[11px]）会被产物 CSS 的顺序静默覆盖掉。
  // whitespace-nowrap 是刻意的：按钮文案在窄容器里被挤到时，浏览器会退化成
  // 逐词换行，像 "＋工作区 → + Espace" 这种「图标和文字各占一行」的破版。
  // 宁可让按钮组整体换行（容器 flex-wrap），也不让标签内部断开。
  return (
    <button
      className={`btn-base inline-flex items-center justify-center gap-2 whitespace-nowrap rounded-chip transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-primary/70 disabled:opacity-50 ${kinds[kind]} ${className}`}
      {...rest}
    >
      {children}
    </button>
  );
}

export function Card({
  title,
  right,
  children,
  className = "",
}: {
  title?: string;
  right?: ReactNode;
  children: ReactNode;
  className?: string;
}) {
  return (
    <section className={`rounded-card border border-hairline bg-surface-2 px-4 py-4 shadow-card ${className}`}>
      {(title || right) && (
        // flex-wrap：标题 + 右侧动作在窄面板（w-80）下放不下时整块换行，
        // 而不是把标题挤成多行、把按钮压到溢出。非中文标题明显更长。
        <header className="mb-3 flex flex-wrap items-center justify-between gap-x-3 gap-y-2">
          {title && (
            <h3 className="text-[11px] font-semibold uppercase tracking-[0.6px] text-ink-dim">{title}</h3>
          )}
          {right}
        </header>
      )}
      {children}
    </section>
  );
}

/** 统计卡（P2-9 #2：Home 的 StatCard 与本组件合并为一个）。
 *
 *  此前同一产品有两套统计卡：圆角（12 vs 16）、内距、字号、底色、hint 位置
 *  全不一样，改一处就是两套视觉。现在用 `layout` 变体表达：
 *  - `stack`（默认）：值在标签下方，hint 再下一行 —— 侧栏窄栏用；
 *  - `row`：值在左、hint 右对齐同一行 —— 首页概览这种宽卡片用。
 */
export function Stat({
  label,
  value,
  hint,
  tone = "default",
  layout = "stack",
  title,
  className = "",
}: {
  label: string;
  value: string;
  hint?: string;
  tone?: "default" | "success" | "warn" | "magenta" | "cyan";
  layout?: "stack" | "row";
  title?: string;
  className?: string;
}) {
  const tones: Record<string, string> = {
    default: "text-ink",
    success: "text-success",
    warn: "text-warn",
    magenta: "text-data-magenta",
    cyan: "text-data-cyan",
  };
  const labelCls = "text-[10px] font-semibold uppercase tracking-[0.5px] text-ink-dim";
  if (layout === "row") {
    return (
      <div
        title={title}
        className={`flex items-center justify-between gap-3 rounded-card border border-hairline bg-surface-2 px-4 py-3 shadow-card ${className}`}
      >
        <div className="flex min-w-0 flex-col gap-1.5">
          <span className={labelCls}>{label}</span>
          <span className={`truncate font-mono text-xl font-bold leading-none ${tones[tone]}`}>{value}</span>
        </div>
        {hint && <span className="max-w-[48%] shrink-0 truncate text-right text-[10px] text-ink-dim">{hint}</span>}
      </div>
    );
  }
  return (
    <div
      title={title}
      className={`flex flex-col gap-1 rounded-modal border border-hairline bg-elevated px-4 py-3 ${className}`}
    >
      <span className={labelCls}>{label}</span>
      <span className={`font-mono text-lg font-bold ${tones[tone]}`}>{value}</span>
      {hint && <span className="font-mono text-[10px] text-ink-dim">{hint}</span>}
    </div>
  );
}

export function ProgressBar({
  value,
  tone = "primary",
  className = "",
}: {
  value: number; // 0..100
  tone?: "primary" | "success" | "warn" | "cyan";
  className?: string;
}) {
  const tones: Record<string, string> = {
    primary: "bg-primary",
    success: "bg-success",
    warn: "bg-warn",
    cyan: "bg-data-cyan",
  };
  return (
    <div className={`h-1.5 w-full overflow-hidden rounded-full bg-surface-3 ${className}`}>
      <div
        className={`h-full rounded-full ${tones[tone]} transition-[width] duration-500`}
        style={{ width: `${Math.min(100, Math.max(0, value))}%` }}
      />
    </div>
  );
}

export function Segmented<T extends string>({
  options,
  value,
  onChange,
}: {
  options: { value: T; label: string }[];
  value: T;
  onChange: (v: T) => void;
}) {
  return (
    <div className="inline-flex gap-0.5 rounded-modal border border-hairline bg-elevated p-[3px]">
      {options.map((o) => (
        <button
          key={o.value}
          type="button"
          aria-pressed={o.value === value}
          onClick={() => onChange(o.value)}
          className={`rounded-chip px-3.5 py-1.5 text-xs transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-primary/70 ${
            o.value === value ? "bg-primary font-semibold text-ink" : "text-ink-mute hover:text-ink"
          }`}
        >
          {o.label}
        </button>
      ))}
    </div>
  );
}

export function FieldRow({ label, children }: { label: string; children: ReactNode }) {
  return (
    <label className="flex items-center justify-between gap-3 py-1">
      <span className="text-xs text-ink-mute">{label}</span>
      {children}
    </label>
  );
}

export function NumberInput({
  value,
  onChange,
  min,
  className = "",
}: {
  value: number;
  onChange: (v: number) => void;
  /** 保留参数（历史调用点在传）；文本输入模式下无步进语义 */
  step?: number;
  min?: number;
  className?: string;
}) {
  // 草稿机制：聚焦期间显示用户键入的原文（"0" 就是 "0"，不会被弹回
  // 0.0001，小数点不会被吃掉）；失焦/回车才提交规范化值。非法或空草稿
  // 不提交，失焦后回显当前值。
  const [draft, setDraft] = useState<string | null>(null);
  const commit = (text: string) => {
    const t = text.trim();
    if (t === "") return;
    const n = Number(t);
    if (Number.isNaN(n)) return;
    onChange(min !== undefined ? Math.max(min, n) : n);
  };
  return (
    <input
      type="text"
      inputMode="decimal"
      spellCheck={false}
      value={draft ?? String(value ?? "")}
      onChange={(e) => {
        setDraft(e.target.value);
        commit(e.target.value); // 合法中间值即时生效（联动预览），非法只留在草稿
      }}
      onFocus={(e) => setDraft(e.target.value)}
      onBlur={() => {
        if (draft !== null) commit(draft);
        setDraft(null);
      }}
      onKeyDown={(e) => {
        if (e.key === "Enter") (e.target as HTMLInputElement).blur();
      }}
      className={`h-8 w-28 rounded-chip border border-hairline bg-surface-deep px-2 text-right font-mono text-xs text-ink outline-none transition focus:border-primary focus:ring-1 focus:ring-primary/40 ${className}`}
    />
  );
}

export function Toggle({ checked, onChange }: { checked: boolean; onChange: (v: boolean) => void }) {
  return (
    <button
      role="switch"
      aria-checked={checked}
      onClick={() => onChange(!checked)}
      className={`relative h-5 w-9 rounded-full transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-primary/70 ${checked ? "bg-primary" : "bg-surface-3"}`}
    >
      <span
        className={`absolute top-0.5 h-4 w-4 rounded-full bg-white transition-all ${checked ? "left-[18px]" : "left-0.5"}`}
      />
    </button>
  );
}
