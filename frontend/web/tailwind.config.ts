/** @type {import('tailwindcss').Config}
 *
 * 所有颜色通过 CSS 变量驱动（rgb(var(--token) / <alpha-value>)），
 * 变量的真值在 src/styles/index.css 里按 [data-theme="dark"] /
 * [data-theme="light"] 两套定义。切换主题只改 <html data-theme>，
 * 无需 dark: 前缀，整棵树自动响应。
 *
 * 字体栈真值在 src/lib/fonts.ts（canvas / SVG 只能用那里的字符串形式），
 * 这里 import 同一份数组，不再抄字面量 —— tests/unit/fonts.test.ts
 * 对账三处（P2-1）。
 */
import { MONO_FONT_STACK, UI_FONT_STACK } from "./src/lib/fonts";
export default {
  content: ["./index.html", "./src/**/*.{ts,tsx}"],
  theme: {
    extend: {
      colors: {
        // ── 表面层（由深到浅）──
        canvas: "rgb(var(--canvas) / <alpha-value>)",
        surface: "rgb(var(--surface) / <alpha-value>)",
        "surface-2": "rgb(var(--surface-2) / <alpha-value>)",
        "surface-3": "rgb(var(--surface-3) / <alpha-value>)",
        "surface-deep": "rgb(var(--surface-deep) / <alpha-value>)",
        elevated: "rgb(var(--elevated) / <alpha-value>)",
        // ── 分隔 / 状态栏 ──
        hairline: "rgb(var(--hairline) / <alpha-value>)",
        divider: "rgb(var(--divider) / <alpha-value>)",
        statusbar: "rgb(var(--statusbar) / <alpha-value>)",
        // ── 文字 ──
        ink: "rgb(var(--ink) / <alpha-value>)",
        "ink-mute": "rgb(var(--ink-mute) / <alpha-value>)",
        "ink-dim": "rgb(var(--ink-dim) / <alpha-value>)",
        // ── 主色 ──
        primary: "rgb(var(--primary) / <alpha-value>)",
        "primary-soft": "rgb(var(--primary-soft) / <alpha-value>)",
        // ── 实心填充上的文字（P2-7）：与 primary / danger 成对，见 index.css ──
        "on-primary": "rgb(var(--on-primary) / <alpha-value>)",
        "on-danger": "rgb(var(--on-danger) / <alpha-value>)",
        // ── 语义色 ──
        success: "rgb(var(--success) / <alpha-value>)",
        "success-bg": "rgb(var(--success-bg) / <alpha-value>)",
        warn: "rgb(var(--warn) / <alpha-value>)",
        "warn-bg": "rgb(var(--warn-bg) / <alpha-value>)",
        danger: "rgb(var(--danger) / <alpha-value>)",
        "danger-bg": "rgb(var(--danger-bg) / <alpha-value>)",
        "danger-text": "rgb(var(--danger-text) / <alpha-value>)",
        // ── 数据可视化：7 条序列色（换主题自动换对比度档位）──
        "series-1": "rgb(var(--series-1) / <alpha-value>)",
        "series-2": "rgb(var(--series-2) / <alpha-value>)",
        "series-3": "rgb(var(--series-3) / <alpha-value>)",
        "series-4": "rgb(var(--series-4) / <alpha-value>)",
        "series-5": "rgb(var(--series-5) / <alpha-value>)",
        "series-6": "rgb(var(--series-6) / <alpha-value>)",
        "series-7": "rgb(var(--series-7) / <alpha-value>)",
        // ── 三轴指示（X/Y/Z 全站唯一口径）──
        "axis-x": "rgb(var(--axis-x) / <alpha-value>)",
        "axis-y": "rgb(var(--axis-y) / <alpha-value>)",
        "axis-z": "rgb(var(--axis-z) / <alpha-value>)",
        // ── 选中 / 高亮 ──
        select: "rgb(var(--select) / <alpha-value>)",
        // ── 视口（canvas 画布随主题）──
        "vp-bg": "rgb(var(--vp-bg) / <alpha-value>)",
        "vp-grid": "rgb(var(--vp-grid) / <alpha-value>)",
        "vp-outline": "rgb(var(--vp-outline) / <alpha-value>)",
        "vp-label": "rgb(var(--vp-label) / <alpha-value>)",
        "vp-label-strong": "rgb(var(--vp-label-strong) / <alpha-value>)",
        // ── 数据可视化色 ──
        "data-magenta": "rgb(var(--data-magenta) / <alpha-value>)",
        "data-cyan": "rgb(var(--data-cyan) / <alpha-value>)",
      },
      fontFamily: {
        // 字体栈唯一真值在 src/lib/fonts.ts（canvas / SVG 与 DOM 共用），
        // 这里只引用不抄写；tests/unit/fonts.test.ts 逐字对账。
        ui: UI_FONT_STACK,
        mono: MONO_FONT_STACK,
      },
      // 圆角只留 3 档（P2-9 #8）：chip=8 / modal=12 / card=16。
      // 此前全站混用 2/4/6/8/10/12/14/16px 八档，整改后由
      // tests/unit/designTokens.test.ts 守住。rounded-full 是形状不是档位，不在此列。
      borderRadius: { chip: "8px", modal: "12px", card: "16px" },
      backgroundImage: {
        "lattice-grid":
          "radial-gradient(circle, rgb(var(--lattice-dot) / 0.4) 1px, transparent 1px)",
        "aurora":
          "radial-gradient(60% 80% at 15% 10%, rgb(var(--primary) / 0.12), transparent 60%)," +
          "radial-gradient(50% 70% at 85% 20%, rgb(var(--data-cyan) / 0.08), transparent 60%)," +
          "radial-gradient(55% 75% at 70% 90%, rgb(var(--data-magenta) / 0.07), transparent 60%)",
      },
      boxShadow: {
        glow: "0 0 0 1px rgb(var(--primary) / 0.3), 0 4px 24px -4px rgb(var(--primary) / 0.35)",
        card: "0 1px 3px rgb(0 0 0 / 0.08), 0 1px 2px rgb(0 0 0 / 0.06)",
        "card-dark": "0 4px 24px -8px rgb(0 0 0 / 0.5)",
      },
      keyframes: {
        "fade-in": {
          "0%": { opacity: "0", transform: "translateY(4px)" },
          "100%": { opacity: "1", transform: "translateY(0)" },
        },
        "gradient-pan": {
          "0%, 100%": { backgroundPosition: "0% 50%" },
          "50%": { backgroundPosition: "100% 50%" },
        },
        "pulse-soft": {
          "0%, 100%": { opacity: "1" },
          "50%": { opacity: "0.6" },
        },
      },
      animation: {
        "fade-in": "fade-in 0.3s ease-out",
        // 首屏延迟淡入（P2-9 #7）：Hero 的流线先出场，点阵底纹晚 0.3s
        // 跟上，消除一上来就「平」的感觉。both 保证延迟期间保持 0 透明。
        "fade-in-late": "fade-in 0.5s ease-out 0.3s both",
        "gradient-pan": "gradient-pan 8s ease infinite",
        "pulse-soft": "pulse-soft 2.5s ease-in-out infinite",
      },
    },
  },
  plugins: [],
};
