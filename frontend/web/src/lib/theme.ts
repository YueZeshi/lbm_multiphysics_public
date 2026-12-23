/** 主题管理：深色 / 浅色双模式。
 *  镜像 i18n.ts 的发布-订阅模式：theme 模块级变量 + listeners Set，
 *  组件用 useTheme() 订阅切换，触发整棵树重渲染。
 *  主题持久化在 localStorage；首次加载若无记录则尊重系统
 *  prefers-color-scheme。data-theme 属性写在 <html> 上，CSS 变量据此切换。
 */
import { useEffect, useState } from "react";

export type Theme = "dark" | "light";

const THEME_KEY = "lbm_console_theme";

/** 读取已存主题；无记录时跟随系统偏好。 */
function loadTheme(): Theme {
  try {
    const v = localStorage.getItem(THEME_KEY) as Theme | null;
    if (v === "dark" || v === "light") return v;
  } catch {
    /* ignore */
  }
  // 首次访问：跟随系统
  if (typeof window !== "undefined" && window.matchMedia) {
    return window.matchMedia("(prefers-color-scheme: light)").matches ? "light" : "dark";
  }
  return "dark";
}

/** 主题切换动画时长，与 index.css 里 .theme-switching 的 transition 对齐。 */
const THEME_TRANSITION_MS = 360;

/** 首次应用（模块加载 / 内联脚本之后的第一次回写）不做过渡：否则首屏每个
 *  元素都会各自淡入一遍，看起来像整页抽搐。 */
let firstApply = true;
let switchTimer: number | undefined;

/** 切换期间临时给 <html> 挂 .theme-switching，动画结束后摘掉。
 *
 *  整改前这个类是**常驻**在 #root 上的（`.theme-transition`），于是整棵树
 *  的 8 个属性永远带着 0.32s transition —— 大 DOM 切主题掉帧，更糟的是任何
 *  一次 hover 变色都被拖成动画。
 */
function beginThemeTransition() {
  if (typeof document === "undefined") return;
  const root = document.documentElement;
  root.classList.add("theme-switching");
  if (switchTimer !== undefined) window.clearTimeout(switchTimer);
  // 用定时器而不是 transitionend：后者在元素被卸载/隐藏时可能永远不触发，
  // 类就永久留在 html 上（等于退回常驻方案）。
  switchTimer = window.setTimeout(() => {
    root.classList.remove("theme-switching");
    switchTimer = undefined;
  }, THEME_TRANSITION_MS);
}

/** 把 data-theme 写到 <html> 上 —— CSS 变量的唯一真值来源。 */
function applyTheme(t: Theme) {
  const root = document.documentElement;
  if (!firstApply) beginThemeTransition();
  root.setAttribute("data-theme", t);
  root.style.colorScheme = t;
  firstApply = false;
}

let theme: Theme = loadTheme();
const listeners = new Set<(t: Theme) => void>();

/** 初始化：在模块加载时立刻应用，避免首帧闪烁（index.html 也有更早的内联脚本兜底）。 */
if (typeof document !== "undefined") applyTheme(theme);

export function setTheme(t: Theme) {
  theme = t;
  applyTheme(t);
  try {
    localStorage.setItem(THEME_KEY, t);
  } catch {
    /* ignore */
  }
  listeners.forEach((f) => f(t));
}

export function getTheme(): Theme {
  return theme;
}

/** 在两种主题间切换。 */
export function toggleTheme() {
  setTheme(theme === "dark" ? "light" : "dark");
}

/** 订阅主题变化的 hook：组件内 const theme = useTheme() 触发重渲染。 */
export function useTheme(): Theme {
  const [t, setT] = useState<Theme>(theme);
  useEffect(() => {
    listeners.add(setT);
    return () => {
      listeners.delete(setT);
    };
  }, []);
  return t;
}
