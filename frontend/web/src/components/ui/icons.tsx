/** 统一 stroke 图标集（P2-9 #1）。
 *
 *  整改前 Workbench/Monitor/Setup 混用 ◀ ▶ ❚❚ ⇤ ⇥ ⭳ ⭱ ⧉ 九种**文本字形**当
 *  图标：跨平台基线不齐（⭳⭱ 在部分字体里缺字变豆腐块），字号一改就错位，
 *  且与全站的 stroke 语言不一致。这里内联一套 24×24 / stroke-width 2 的
 *  lucide 风格图标 —— 不引第三方包（离线工具，且只需要这几个）。
 *
 *  用法：`<Icon name="play" />`，颜色与字号随父级 `currentColor`。
 */
import type { ReactElement, SVGProps } from "react";

export type IconName =
  | "play"
  | "pause"
  | "skipBack"
  | "skipForward"
  | "chevronsLeft"
  | "chevronsRight"
  | "download"
  | "upload"
  | "copy"
  | "check"
  | "alert"
  | "close"
  | "plus"
  | "trash"
  | "arrowUp"
  | "arrowDown"
  | "swap";

/** 每个图标的 path/几何，统一在 24×24 视口内。 */
const PATHS: Record<IconName, ReactElement> = {
  // 媒体控制
  play: <polygon points="7 4 20 12 7 20 7 4" />,
  pause: (
    <>
      <rect x="6" y="4" width="4" height="16" rx="1" />
      <rect x="14" y="4" width="4" height="16" rx="1" />
    </>
  ),
  skipBack: (
    <>
      <polygon points="19 4 9 12 19 20 19 4" />
      <line x1="5" y1="4" x2="5" y2="20" />
    </>
  ),
  skipForward: (
    <>
      <polygon points="5 4 15 12 5 20 5 4" />
      <line x1="19" y1="4" x2="19" y2="20" />
    </>
  ),
  // 面板折叠
  chevronsLeft: (
    <>
      <polyline points="11 17 6 12 11 7" />
      <polyline points="18 17 13 12 18 7" />
    </>
  ),
  chevronsRight: (
    <>
      <polyline points="13 17 18 12 13 7" />
      <polyline points="6 17 11 12 6 7" />
    </>
  ),
  // 文件动作
  download: (
    <>
      <path d="M12 3v12" />
      <polyline points="7 11 12 16 17 11" />
      <path d="M4 20h16" />
    </>
  ),
  upload: (
    <>
      <path d="M12 16V4" />
      <polyline points="7 8 12 3 17 8" />
      <path d="M4 20h16" />
    </>
  ),
  copy: (
    <>
      <rect x="9" y="9" width="11" height="11" rx="2" />
      <path d="M5 15V6a2 2 0 0 1 2-2h9" />
    </>
  ),
  // 状态
  check: <polyline points="4 12 10 18 20 6" />,
  alert: (
    <>
      <path d="M12 3 2 20h20L12 3z" />
      <line x1="12" y1="9" x2="12" y2="14" />
      <circle cx="12" cy="17.2" r="1.1" fill="currentColor" stroke="none" />
    </>
  ),
  close: (
    <>
      <line x1="6" y1="6" x2="18" y2="18" />
      <line x1="18" y1="6" x2="6" y2="18" />
    </>
  ),
  plus: (
    <>
      <line x1="12" y1="5" x2="12" y2="19" />
      <line x1="5" y1="12" x2="19" y2="12" />
    </>
  ),
  arrowUp: (
    <>
      <line x1="12" y1="20" x2="12" y2="5" />
      <polyline points="6 11 12 5 18 11" />
    </>
  ),
  arrowDown: (
    <>
      <line x1="12" y1="4" x2="12" y2="19" />
      <polyline points="6 13 12 19 18 13" />
    </>
  ),
  swap: (
    <>
      <polyline points="7 7 17 17" />
      <polyline points="17 4 17 10 11 10" />
      <polyline points="7 20 7 14 13 14" />
    </>
  ),
  trash: (
    <>
      <polyline points="4 7 20 7" />
      <path d="M9 7V5a1 1 0 0 1 1-1h4a1 1 0 0 1 1 1v2" />
      <path d="M6 7l1 13a2 2 0 0 0 2 2h6a2 2 0 0 0 2-2l1-13" />
      <line x1="10" y1="11" x2="10" y2="17" />
      <line x1="14" y1="11" x2="14" y2="17" />
    </>
  ),
};

export interface IconProps extends Omit<SVGProps<SVGSVGElement>, "name"> {
  name: IconName;
  /** 边长（px）。默认 16 —— 与 h-8 按钮里的正文同一视觉重量。 */
  size?: number;
  /** 无障碍：图标是装饰性的，语义由旁边的文字或 aria-label 承担。 */
  title?: string;
}

export function Icon({ name, size = 16, title, ...rest }: IconProps) {
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth={2}
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden={title ? undefined : true}
      role={title ? "img" : undefined}
      focusable="false"
      className="shrink-0"
      {...rest}
    >
      {title ? <title>{title}</title> : null}
      {PATHS[name]}
    </svg>
  );
}
