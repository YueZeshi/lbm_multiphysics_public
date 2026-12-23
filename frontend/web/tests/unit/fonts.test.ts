/** 字体栈三处对账（P2-1）—— lib/fonts.ts 是唯一真值来源。
 *
 *  事故背景：CSS 与 tailwind 一直声明 Inter / JetBrains Mono，但仓库里
 *  从来没有 @font-face 也没有 CDN 引用 —— 全站排版静默落到 Segoe UI +
 *  Consolas。补了自托管之后，fonts.ts 的 UI_FONT 又漏了 "Microsoft YaHei"
 *  / "Noto Sans SC" 两级中文兜底，与 index.css、tailwind.config.ts 三处
 *  漂移 —— canvas/SVG 文字与 DOM 文字在缺 Sarasa 的机上落到不同字体。
 *
 *  这条测试钉住「唯一真值 == 三处引用」：index.css 只准经 --font-ui /
 *  --font-mono 变量引用，tailwind.config.ts 只准 import 数组，两边都不
 *  允许出现第二份字面栈（出现即漂移复发）。
 */
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { describe, expect, it } from "vitest";
import { MONO_FONT, MONO_FONT_STACK, UI_FONT, UI_FONT_STACK } from "../../src/lib/fonts";
import tw from "../../tailwind.config";

// vitest 以 web/ 为 cwd（jsdom 环境下 import.meta.url 不是 file: 协议）
const ROOT = resolve(process.cwd()) + "/";
const css = readFileSync(`${ROOT}src/styles/index.css`, "utf8");
const tailwindSrc = readFileSync(`${ROOT}tailwind.config.ts`, "utf8");

/** 归一化一个字体栈：按逗号拆开、去首尾空白、剥掉引号与 TS 转义反斜杠。
 *  CSS（单引号）/ TS 字符串（双引号转义）/ TS 数组元素三种写法归一到同一形态。 */
const bare = (s: string) => s.replace(/\\/g, "").replace(/^['"]|['"]$/g, "");
const families = (stack: string) => stack.split(",").map((s) => bare(s.trim())).filter(Boolean);

/** 从 index.css 里取自定义属性的完整值（--font-ui: ...;）。 */
const cssVar = (name: string) => new RegExp(`--${name}:\\s*([^;]+);`).exec(css)?.[1] ?? "";

describe("字体栈三处对账（P2-1）", () => {
  it("index.css 的 --font-ui 与 UI_FONT 逐字一致", () => {
    expect(families(cssVar("font-ui"))).toEqual(families(UI_FONT));
  });

  it("index.css 的 --font-mono 与 MONO_FONT 逐字一致", () => {
    expect(families(cssVar("font-mono"))).toEqual(families(MONO_FONT));
  });

  it("body / .prose-console 走 --font-ui，prose code 走 --font-mono", () => {
    expect(css).toMatch(/body\s*\{[^}]*font-family:\s*var\(--font-ui\)/);
    expect(css).toMatch(/\.prose-console\s*\{[^}]*font-family:\s*var\(--font-ui\)/);
    expect(css).toMatch(/\.prose-console code\s*\{[^}]*font-family:\s*var\(--font-mono\)/);
  });

  it("tailwind 的 fontFamily.ui / .mono 与 fonts.ts 同一份栈", () => {
    expect(tw.theme.extend.fontFamily.ui.map(bare)).toEqual(families(UI_FONT));
    expect(tw.theme.extend.fontFamily.mono.map(bare)).toEqual(families(MONO_FONT));
  });

  it("tailwind.config.ts 引用 fonts.ts，而不是又抄一份字面栈", () => {
    expect(tailwindSrc).toMatch(/import\s*\{[^}]*\}\s*from\s*["']\.\/src\/lib\/fonts["']/);
    // 出现栈首字体字面量 = 漂移复发：真值只许在 fonts.ts 与 index.css 变量里各一份
    expect(tailwindSrc).not.toContain("Inter Variable");
  });

  it("UI 栈包含中文兜底（Microsoft YaHei / Noto Sans SC），不再缺级", () => {
    const f = families(UI_FONT);
    expect(f).toContain("Microsoft YaHei");
    expect(f).toContain("Noto Sans SC");
  });

  it("字符串导出与数组导出同栈（canvas 用串、tailwind 用数组）", () => {
    expect(UI_FONT_STACK.map(bare)).toEqual(families(UI_FONT));
    expect(MONO_FONT_STACK.map(bare)).toEqual(families(MONO_FONT));
  });

  it("字体包确实被引入（main.tsx 里挂 @fontsource）", () => {
    const main = readFileSync(`${ROOT}src/main.tsx`, "utf8");
    expect(main).toContain("@fontsource-variable/inter");
    expect(main).toContain("@fontsource-variable/jetbrains-mono");
  });

  it("依赖里真的装了这两个字体包（不是只写在 import 里）", () => {
    const pkg = JSON.parse(readFileSync(`${ROOT}package.json`, "utf8")) as Record<
      string,
      Record<string, string>
    >;
    expect(pkg.dependencies).toHaveProperty("@fontsource-variable/inter");
    expect(pkg.dependencies).toHaveProperty("@fontsource-variable/jetbrains-mono");
  });
});
