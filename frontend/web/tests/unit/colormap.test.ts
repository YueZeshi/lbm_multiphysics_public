import { readFileSync, readdirSync, statSync } from "node:fs";
import { resolve } from "node:path";
import { describe, expect, it } from "vitest";
import { buildLut, hexToRgb } from "../../src/lib/colormap";

describe("hexToRgb", () => {
  it("解析 6 位 hex（含/不含 #）", () => {
    expect(hexToRgb("#FF0000")).toEqual([255, 0, 0]);
    expect(hexToRgb("00FF00")).toEqual([0, 255, 0]);
    expect(hexToRgb("#0000FF")).toEqual([0, 0, 255]);
  });
});

describe("buildLut", () => {
  it("停靠色不足时回落到内置渐变，长度为 256×3", () => {
    const lut = buildLut([]);
    expect(lut).toHaveLength(256 * 3);
    expect(lut[0]).toBe(0); // 首色 = 蓝
    expect(lut[2]).toBe(255);
  });

  it("两端停靠色精确命中（端点不漂移）", () => {
    const lut = buildLut(["#000000", "#FFFFFF"]);
    expect([lut[0], lut[1], lut[2]]).toEqual([0, 0, 0]);
    const last = 255 * 3;
    expect([lut[last], lut[last + 1], lut[last + 2]]).toEqual([255, 255, 255]);
  });

  it("中点取两停靠色的均值", () => {
    const lut = buildLut(["#000000", "#FFFFFF"]);
    expect(lut[128 * 3]).toBe(128);
  });

  it("三个停靠色时中段按第二段取色", () => {
    const lut = buildLut(["#000000", "#FF0000", "#0000FF"]);
    // i=255 → t=2 → k=min(1, 2)=1, f=1 → 第二段末端 = #0000FF
    const last = 255 * 3;
    expect([lut[last], lut[last + 1], lut[last + 2]]).toEqual([0, 0, 255]);
  });
});

/** 设计系统门禁：src 下不得出现绕过 token 的硬编码颜色。
 *  整改前全站 83 处（浅色主题下白网格消失、荧光绿对比不足）。
 *  白名单只保留"运行时计算出来的颜色"（LUT 取值 / CSS 变量拼接）。 */
describe("设计 token 门禁", () => {
  // vitest 以 web/ 为 cwd（jsdom 环境下 import.meta.url 不是 file: 协议）
const SRC = resolve(process.cwd(), "src");
  const files: string[] = [];
  const isDir = (p: string) => {
    try {
      return statSync(p).isDirectory();
    } catch {
      return false;
    }
  };
  const walk = (dir: string) => {
    for (const e of readdirSync(dir)) {
      const p = `${dir}/${e}`;
      if (isDir(p)) walk(p);
      else if (/\.(ts|tsx)$/.test(e)) files.push(p);
    }
  };
  walk(SRC);

  it("扫描到源文件（门必须有牙：扫不到文件就是没生效）", () => {
    expect(files.length).toBeGreaterThan(10);
  });

  it("无硬编码 hex / rgba（除运行时计算的白名单行）", () => {
    const offenders: string[] = [];
    for (const f of files) {
      const text = readFileSync(f, "utf8");
      text.split("\n").forEach((ln, i) => {
        const trimmed = ln.trim();
        // 注释行不算（文档里出现 rgb() 是正常的）
        if (trimmed.startsWith("*") || trimmed.startsWith("//") || trimmed.startsWith("/*")) return;
        // 先把合法的 token 引用整段剥掉，再判剩余部分 —— 否则一行里只要出现
        // 一个 rgb(var(--x)/.5) 就能夹带一个 #35ED7E 混过去。
        //（--series-${i} 这种动态变量名也要能剥）
        const rest = ln.replace(
          /rgba?\(\s*var\(--[a-zA-Z0-9-]+(?:\$\{[^}]*\})?[^)]*\)\s*(?:\/\s*[^)]*)?\)/gi,
          "",
        );
        if (!/#[0-9A-Fa-f]{6}\b|rgba?\(/.test(rest)) return;
        // 白名单：LUT 取值、CSS 变量拼接、字体栈里的引号字符串
        if (/lut\[|cssVar|\$\{v\}|font-family|fontFamily|@font-face/.test(ln)) return;
        offenders.push(`${f}:${i + 1}: ${ln.trim().slice(0, 90)}`);
      });
    }
    expect(offenders).toEqual([]);
  });

  it("门禁有牙：故意塞一行硬编码必须被抓到", () => {
    // 反证：上面的正则组合真能命中，而不是因为写错了而恒绿。
    const probe = 'const c = "#35ED7E";';
    const probeToken = "const c = `rgb(var(--success) / 0.5)`;";
    const strip = (ln: string) =>
      ln.replace(/rgba?\(\s*var\(--[a-zA-Z0-9-]+(?:\$\{[^}]*\})?[^)]*\)\s*(?:\/\s*[^)]*)?\)/gi, "");
    expect(/#[0-9A-Fa-f]{6}\b|rgba?\(/.test(strip(probe))).toBe(true);
    expect(/#[0-9A-Fa-f]{6}\b|rgba?\(/.test(strip(probeToken))).toBe(false);
  });

  it("styles/index.css 里的 hex 只能出现在注释里（token 的对照表）", () => {
    // 先整段去掉块注释（token 定义行尾的 /* #0A0D3A */ 是给人看的对照表）
    const css = readFileSync(resolve(SRC, "styles/index.css"), "utf8").replace(
      /\/\*[\s\S]*?\*\//g,
      "",
    );
    const bad: string[] = [];
    css.split("\n").forEach((ln, i) => {
      if (/#[0-9A-Fa-f]{6}\b/.test(ln)) bad.push(`${i + 1}: ${ln.trim().slice(0, 90)}`);
    });
    expect(bad).toEqual([]);
  });
});
