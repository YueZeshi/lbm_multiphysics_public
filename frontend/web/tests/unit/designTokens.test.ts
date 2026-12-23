/** 设计系统门禁 —— P2-9 视觉细节清单的机械验收。
 *
 *  「设计走查零红项」这句话如果不能自动化，第二次评审就会回到原点。这里把
 *  圆角收敛、图标统一、CSS 性能两条、主题过渡常驻这四条钉成测试；
 *  另加两组对比度门禁：浅色序列色（P0）与 ink-dim / 实心填充文字（P1-6 / P2-7）。
 */
import { readFileSync, readdirSync, statSync } from "node:fs";
import { resolve } from "node:path";
import { describe, expect, it } from "vitest";
import { Icon, type IconName } from "../../src/components/ui/icons";

const SRC = resolve(process.cwd(), "src");
/** 去掉注释后的 CSS —— 注释里会引用被禁用的旧写法（说明为什么禁）。 */
const CSS = readFileSync(resolve(SRC, "styles/index.css"), "utf8").replace(/\/\*[\s\S]*?\*\//g, "");

function walk(dir: string, out: string[] = []): string[] {
  for (const e of readdirSync(dir)) {
    const p = `${dir}/${e}`;
    if (statSync(p).isDirectory()) walk(p, out);
    else if (/\.tsx?$/.test(e)) out.push(p);
  }
  return out;
}
const TSX = walk(SRC).filter((f) => f.endsWith(".tsx"));

/** 去掉注释（// 行与 /* 块 *\/）后剩下的才是"会被渲染出来的文本"。 */
function stripComments(text: string): string[] {
  const noBlocks = text.replace(/\/\*[\s\S]*?\*\//g, "");
  // 注意：文件是 CRLF，JS 的 `.` 不吃 \r —— 用不带 $ 的正则，否则行尾注释剥不掉
  return noBlocks.split(/\r?\n/).map((l) => l.replace(/\/\/.*/, ""));
}

// ── WCAG 对比度工具（序列色 / ink-dim / 实心填充文字三组断言共用）──
const lin = (c: number) => {
  const s = c / 255;
  return s <= 0.03928 ? s / 12.92 : Math.pow((s + 0.055) / 1.055, 2.4);
};
const lum = ([r, g, b]: [number, number, number]) => 0.2126 * lin(r) + 0.7152 * lin(g) + 0.0722 * lin(b);
const ratio = (a: number, b: number) => {
  const L1 = Math.max(a, b), L2 = Math.min(a, b);
  return (L1 + 0.05) / (L2 + 0.05);
};

/** 剥注释后 CSS 里的两个主题块（各自第一个匹配：后面还有 --bg-* 的共用块）。 */
const darkBlock = /:root,\s*\[data-theme="dark"\]\s*\{([\s\S]*?)\n\}/.exec(CSS)?.[1] ?? "";
const lightBlock = /\[data-theme="light"\]\s*\{([\s\S]*?)\n\}/.exec(CSS)?.[1] ?? "";

/** 从主题块里取 RGB 三元组 token（--name: r g b）。取不到直接抛：测试必须红。 */
const rgbOf = (block: string, name: string): [number, number, number] => {
  const m = new RegExp(`--${name}:\\s*(\\d+)\\s+(\\d+)\\s+(\\d+)`).exec(block);
  if (!m) throw new Error(`主题块里找不到 --${name}`);
  return [+m[1], +m[2], +m[3]];
};

describe("圆角只留 3 档（P2-9 #8）", () => {
  it("tsx 里只出现 chip / modal / card / full", () => {
    const allowed = new Set(["rounded-chip", "rounded-modal", "rounded-card", "rounded-full"]);
    const bad: string[] = [];
    for (const f of TSX) {
      stripComments(readFileSync(f, "utf8")).forEach((ln, i) => {
        for (const m of ln.matchAll(/rounded(?:-[a-z]+(?:-\d+)?|-\[\d+px\])?/g)) {
          if (!allowed.has(m[0])) bad.push(`${f}:${i + 1}: ${m[0]}`);
        }
      });
    }
    expect(bad).toEqual([]);
  });

  it("tailwind 只声明这 3 档", () => {
    const cfg = readFileSync(resolve(process.cwd(), "tailwind.config.ts"), "utf8");
    expect(cfg).toMatch(/borderRadius:\s*\{\s*chip:\s*"8px",\s*modal:\s*"12px",\s*card:\s*"16px"/);
  });
});

describe("图标统一（P2-9 #1）", () => {
  // 曾经被当图标用的文本字形。留着就是"某台机器上变豆腐块"的债。
  const GLYPHS = /[◀▶❚⇤⇥⭳⭱⧉✕✓⚠◌○⏸⏵＋]/;

  it("tsx 里不再把文本字形当图标渲染", () => {
    const bad: string[] = [];
    for (const f of TSX) {
      if (f.endsWith("icons.tsx")) continue; // 注释里要引用旧字形说明原因
      stripComments(readFileSync(f, "utf8")).forEach((ln, i) => {
        const m = ln.match(GLYPHS);
        if (m) bad.push(`${f}:${i + 1}: ${m[0]} — ${ln.trim().slice(0, 80)}`);
      });
    }
    expect(bad).toEqual([]);
  });

  it("每个 IconName 都画得出东西（不是空 <svg>）", () => {
    const names: IconName[] = [
      "play", "pause", "skipBack", "skipForward", "chevronsLeft", "chevronsRight",
      "download", "upload", "copy", "check", "alert", "close", "plus", "trash",
    ];
    for (const n of names) {
      const el = Icon({ name: n, size: 16 });
      const kids = (el.props.children ?? []) as unknown[];
      expect(kids.length, `Icon "${n}" 没有几何`).toBeGreaterThan(0);
    }
  });

  it("图标默认对读屏隐藏（语义由旁边的文字/title 承担）", () => {
    const el = Icon({ name: "play" });
    expect(el.props["aria-hidden"]).toBe(true);
    expect(el.props.focusable).toBe("false");
  });
});

describe("CSS 性能与主题过渡（P2-9 #3 #4）", () => {
  it("不再有 background-attachment: fixed（滚动强制重绘）", () => {
    expect(CSS).not.toMatch(/background-attachment:\s*fixed/);
  });

  it("背景层搬到固定定位的伪元素", () => {
    expect(CSS).toMatch(/body::before\s*\{[^}]*position:\s*fixed/);
    expect(CSS).toMatch(/body::before\s*\{[^}]*pointer-events:\s*none/);
  });

  it("主题过渡是临时类，不是常驻选择器", () => {
    expect(CSS).toMatch(/\.theme-switching \*/);
    expect(CSS).not.toMatch(/\.theme-transition/);
  });

  it("tsx 里没有常驻的 theme-transition 类", () => {
    const bad = TSX.filter((f) => readFileSync(f, "utf8").includes("theme-transition"));
    expect(bad).toEqual([]);
  });
});

describe("浅色主题图表序列色满足 WCAG AA（P0 对比度）", () => {
  // 折线是「非文本图形对象」，WCAG AA 阈值是 3:1；图例文字复用同一色时要求 4.5:1。
  // 这里把 index.css 里浅色主题的 7 个 series 取值抠出来，对浅色 surface 算对比度。
  function parseSeries(css: string): Record<number, [number, number, number]> {
    const re = /--series-(\d):\s*(\d+)\s+(\d+)\s+(\d+)/g;
    const out: Record<number, [number, number, number]> = {};
    let m: RegExpExecArray | null;
    while ((m = re.exec(css))) out[+m[1]] = [+m[2], +m[3], +m[4]]; // 取后者（浅色块在后）
    return out;
  }

  it("浅色块恰好声明 7 个序列色", () => {
    expect(Object.keys(parseSeries(CSS)).length).toBe(7);
  });

  it("全部 7 色对浅色 surface 满足 3:1（图形 AA）", () => {
    const series = parseSeries(CSS);
    const sLum = lum([255, 255, 255]); // 浅色 --surface: 255 255 255
    for (const [n, c] of Object.entries(series)) {
      const r = ratio(lum(c as [number, number, number]), sLum);
      expect(r, `series-${n} 浅色对比度 ${r.toFixed(2)}:1 < 3:1`).toBeGreaterThanOrEqual(3.0);
    }
  });

  it("除 series-5（青）外全部满足 4.5:1（图例文字 AA）", () => {
    const series = parseSeries(CSS);
    const sLum = lum([255, 255, 255]);
    const textExempt = new Set(["5"]);
    for (const [n, c] of Object.entries(series)) {
      if (textExempt.has(n)) continue;
      const r = ratio(lum(c as [number, number, number]), sLum);
      expect(r, `series-${n} 浅色对比度 ${r.toFixed(2)}:1 < 4.5:1`).toBeGreaterThanOrEqual(4.5);
    }
  });
});

describe("ink-dim 对比度达 AA（P1-6）", () => {
  // ink-dim 是 10-11px 辅助文字的专用色（状态栏 / 卡片标题 / 统计标签 /
  // prose 死链），小字号 + 低对比双重叠加，旧值深色 3.30:1（on surface）、
  // 浅色 2.72:1（on statusbar）都不达 WCAG AA 的 4.5:1。
  // 必须对它真实出现的每个背景都成立：深色主题最亮背景是 surface（约束边），
  // 浅色主题最暗背景是 statusbar（约束边）。
  const INK_DIM_BGS = ["canvas", "surface", "surface-2", "statusbar", "elevated"] as const;

  it("深色 ink-dim 对 5 个背景均 ≥4.5:1", () => {
    const fg = lum(rgbOf(darkBlock, "ink-dim"));
    for (const name of INK_DIM_BGS) {
      const r = ratio(fg, lum(rgbOf(darkBlock, name)));
      expect(r, `dark ink-dim on ${name} = ${r.toFixed(2)}:1 < 4.5:1`).toBeGreaterThanOrEqual(4.5);
    }
  });

  it("浅色 ink-dim 对 5 个背景均 ≥4.5:1", () => {
    const fg = lum(rgbOf(lightBlock, "ink-dim"));
    for (const name of INK_DIM_BGS) {
      const r = ratio(fg, lum(rgbOf(lightBlock, name)));
      expect(r, `light ink-dim on ${name} = ${r.toFixed(2)}:1 < 4.5:1`).toBeGreaterThanOrEqual(4.5);
    }
  });
});

describe("实心填充上的文字 token 对比度达 AA（P2-7）", () => {
  // on-primary / on-danger：确认对话框等实心 primary / danger 按钮上的文字。
  // --ink 双主题翻转（深=白 / 浅=深青）而两种填充都是中明度，单一文字
  // token 无法两主题都达 AA，故按填充拆一对、各自取值。这条断言防止
  // 回退成写死的 text-white（深色 danger 上白字仅 3.00:1）。
  it("深色 on-primary / on-danger 对各自填充 ≥4.5:1", () => {
    expect(
      ratio(lum(rgbOf(darkBlock, "on-primary")), lum(rgbOf(darkBlock, "primary"))),
    ).toBeGreaterThanOrEqual(4.5);
    expect(
      ratio(lum(rgbOf(darkBlock, "on-danger")), lum(rgbOf(darkBlock, "danger"))),
    ).toBeGreaterThanOrEqual(4.5);
  });

  it("浅色 on-primary / on-danger 对各自填充 ≥4.5:1", () => {
    expect(
      ratio(lum(rgbOf(lightBlock, "on-primary")), lum(rgbOf(lightBlock, "primary"))),
    ).toBeGreaterThanOrEqual(4.5);
    expect(
      ratio(lum(rgbOf(lightBlock, "on-danger")), lum(rgbOf(lightBlock, "danger"))),
    ).toBeGreaterThanOrEqual(4.5);
  });
});
