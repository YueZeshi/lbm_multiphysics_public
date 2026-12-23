/** 字体栈常量 —— 全站唯一真值来源（P2-1）。
 *
 *  `styles/index.css`（--font-ui / --font-mono 变量，body 与 prose 引用）与
 *  `tailwind.config.ts`（fontFamily.ui / .mono）都必须与本文件逐字一致：
 *  tailwind 直接 import 这里的数组，CSS 里的字面量由
 *  `tests/unit/fonts.test.ts` 三处对账钉住 —— 注释不再是空话。
 *
 *  为什么单独抽一份：canvas 的 `ctx.font` 只吃完整 CSS font 串，用不了
 *  Tailwind 的 font-mono 类；SVG 的 fontFamily 同理。字体栈因此天然有两处
 *  字面量，不加约束就会漂移（历史上 Inter 就是这个漂移的受害者：CSS 里
 *  声明了、但没有任何地方真正加载，全站落到 Segoe UI；后来补了自托管，
 *  UI_FONT 又漏了 "Microsoft YaHei" / "Noto Sans SC" 两级中文兜底，
 *  canvas 文字与 DOM 文字在缺 Sarasa 的机上落到不同字体）。
 *
 *  栈序说明：拉丁字形（自托管 Inter）→ 中文系统字体（Sarasa → PingFang →
 *  YaHei → Noto）→ system-ui → sans-serif。最后一级必须落在无衬线：
 *  Windows 上兜到 SimSun/宋体会让全站气质崩掉。
 */

/** UI 字体栈（数组形式）：tailwind.config.ts 的 fontFamily.ui 引用。 */
const UI_STACK = [
  "'Inter Variable'",
  "Inter",
  "'Sarasa Gothic SC'",
  "'PingFang SC'",
  "'Microsoft YaHei UI'",
  "'Microsoft YaHei'",
  "'Noto Sans SC'",
  "system-ui",
  "sans-serif",
];

/** 等宽字体栈（数组形式）：tailwind.config.ts 的 fontFamily.mono 引用。 */
const MONO_STACK = [
  "'JetBrains Mono Variable'",
  "'JetBrains Mono'",
  "ui-monospace",
  "'Cascadia Mono'",
  "Consolas",
  "monospace",
];

/** UI 字体栈（CSS font-family 字符串形式）：canvas `ctx.font` / SVG fontFamily 用。 */
export const UI_FONT = UI_STACK.join(", ");

/** 等宽字体栈（CSS font-family 字符串形式）：canvas `ctx.font` / SVG fontFamily 用。 */
export const MONO_FONT = MONO_STACK.join(", ");

/** 同一栈的数组导出：给 tailwind.config.ts 引用，避免那里再抄一份字面量。 */
export const UI_FONT_STACK = UI_STACK;
export const MONO_FONT_STACK = MONO_STACK;
