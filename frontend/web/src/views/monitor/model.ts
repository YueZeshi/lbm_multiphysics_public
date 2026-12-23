/** 监控页的纯数据与纯函数（从 views/Monitor.tsx 拆出，P1-10）。
 *  Role: 时间显示区域映射、数值兜底 / 指数格式化、诊断三态查表。
 *  Callers: views/Monitor.tsx（fmtExpr/diagToneOf/DiagTone）、
 *           views/monitor/ProgressHero.tsx（num/LOCALE_BY_LANG）、
 *           views/monitor/ResourceCards.tsx（num）、
 *           views/monitor/DiagTable.tsx（DIAG_DOT/DIAG_TEXT/DiagTone）。
 *
 *  为什么拆：Monitor.tsx 单文件混合 hook/effect 编排与六块展示 UI
 *  （810 行，远超 500 行红线）。这层零 React 依赖，可单独单测。
 *  状态标签表 / 诊断行构造留在 Monitor 本体：两者在渲染期调 t()，
 *  与 statusLabel/nanState/diagRows 的原位求值语义保持一致。
 */
import { getLang } from "../../lib/i18n";
import type { RunProgress } from "../../lib/types";

export type DiagTone = "success" | "warn" | "neutral";
export type DiagRow = [string, string, DiagTone];

/** 时间显示区域按界面语言映射（P1-11）：写死 "zh-CN" 会让 en/fr 用户
 *  看到中文区域格式的时间。 */
export const LOCALE_BY_LANG: Record<ReturnType<typeof getLang>, string> = {
  zh: "zh-CN",
  en: "en-US",
  fr: "fr-FR",
};

/** 有限性兜底：任何缺失 / 非有限数值都退回 fallback —— 界面永不出现
 *  NaN / Infinity / Invalid Date。后端也会清理，此处是显示层最后一道闸。 */
export const num = (v: number | null | undefined, fallback = 0): number =>
  typeof v === "number" && Number.isFinite(v) ? v : fallback;

/** 数值格式化：未采集（null）与非有限值都记作「—」。 */
export const fmtExpr = (v: number | null | undefined, digits = 1): string =>
  v != null && Number.isFinite(v) ? v.toExponential(digits) : "—";

export const DIAG_DOT: Record<DiagTone, string> = {
  success: "bg-success",
  warn: "bg-warn",
  neutral: "bg-divider",
};
export const DIAG_TEXT: Record<DiagTone, string> = {
  success: "text-success",
  warn: "text-warn",
  neutral: "text-ink-dim",
};
/** 单值三态：未采集 ≠ 异常。 */
export const diagToneOf = (v: number | null | undefined): DiagTone =>
  v == null ? "neutral" : Number.isFinite(v) ? "success" : "warn";

/** RunProgress 复导出：DiagRow 的消费方与 Monitor 共用同一进度类型。 */
export type { RunProgress };
