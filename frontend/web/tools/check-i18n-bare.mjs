/** i18n 反向体检：找「用户可见但没走 t()」的中文原文。
 *
 *  check-i18n.mjs 查的是「代码里 t("...") 用到的键，EN/FR 里有没有译文」；
 *  本脚本查反方向 —— 源码里有没有**根本没包 t()** 的中文，切到 en/fr 后会一直
 *  显示中文。两者互补，都该进 CI。
 *
 *  判定分两档：
 *    ERROR  未包 t()，且字典里也没有该键 → 确认漏译（JSX 文本节点一律 ERROR）。
 *    WARN   未包 t()，但键已在字典 → 多半是「映射表声明 + 渲染时 t(x)」的正常写法，
 *           仅提示人工确认（如 App.tsx 的 TABS、Setup.tsx 的 PARAM_FIELDS）。
 *
 *  用法（frontend/web 目录下）：node tools/check-i18n-bare.mjs
 *  退出码 0 = 无 ERROR；1 = 存在 ERROR。
 */
import fs from "node:fs";
import path from "node:path";

const SRC = "src";
const I18N = path.join(SRC, "lib", "i18n.ts");
const CJK_TEST = /[\u4e00-\u9fff]/;

function walk(dir, out = []) {
  for (const e of fs.readdirSync(dir, { withFileTypes: true })) {
    const p = path.join(dir, e.name);
    if (e.isDirectory()) walk(p, out);
    else if (/\.tsx?$/.test(e.name)) out.push(p);
  }
  return out;
}

/** 抽取 `const NAME: Record<string, string> = { ... }` 的顶层键 */
function dictKeys(name) {
  const text = fs.readFileSync(I18N, "utf8");
  const start = text.indexOf(`const ${name}: Record<string, string> = {`);
  if (start < 0) throw new Error(`字典 ${name} 未找到`);
  const end = text.indexOf("\n};", start);
  const keys = new Set();
  for (const m of text.slice(start, end).matchAll(/^\s{2}"((?:[^"\\]|\\.)*)":/gm)) keys.add(m[1]);
  return keys;
}

/**
 * 单遍扫描源码，同时产出：
 *   code  —— 注释与正则字面量被空格替换（保持列位置），其余原样；
 *   spans —— 所有字符串字面量的内容区间 [start, end)，含模板字面量与 ${} 内嵌字符串。
 *
 * ⚠ 必须一次扫完、共用同一套词法判断：若把 code 与 spans 分成两遍算，
 *   两遍对正则/注释的处理稍有差异（例如 /[\\/:*?"<>|\s]+/ 里的引号），
 *   spans 就会错位出跨行假区间 —— 这是本工具上一版的真实 bug。
 */
function analyzeSource(text) {
  const n = text.length;
  const out = text.split("");
  const spans = [];
  const blank = (a, b) => {
    for (let k = a; k < b && k < n; k++) if (out[k] !== "\n") out[k] = " ";
  };

  /** 单双引号：i 指向开引号，返回闭引号之后的位置 */
  function scanQuoted(q, i) {
    const innerStart = i + 1;
    let j = innerStart;
    while (j < n) {
      if (text[j] === "\\") { j += 2; continue; }
      if (text[j] === q) break;
      j++;
    }
    spans.push([innerStart, j]);
    return j + 1;
  }

  /** 模板字面量：i 指向反引号；${...} 里的字符串单独成 span */
  function scanTemplate(i) {
    const innerStart = i + 1;
    let j = i + 1;
    while (j < n) {
      if (text[j] === "\\") { j += 2; continue; }
      if (text[j] === "`") { spans.push([innerStart, j]); return j + 1; }
      if (text[j] === "$" && text[j + 1] === "{") { j = scanExpr(j + 2); continue; }
      j++;
    }
    spans.push([innerStart, j]);
    return j;
  }

  /** ${ 之后：跟踪花括号深度，内部字符串/模板/注释逐个跳过 */
  function scanExpr(i) {
    let depth = 1;
    while (i < n) {
      const c = text[i];
      if (c === "{") { depth++; i++; continue; }
      if (c === "}") { depth--; i++; if (depth === 0) return i; continue; }
      if (c === '"' || c === "'") { i = scanQuoted(c, i); continue; }
      if (c === "`") { i = scanTemplate(i); continue; }
      if (c === "/" && text[i + 1] === "/") { while (i < n && text[i] !== "\n") i++; continue; }
      if (c === "/" && text[i + 1] === "*") {
        while (i < n && !(text[i] === "*" && text[i + 1] === "/")) i++;
        i += 2; continue;
      }
      i++;
    }
    return i;
  }

  let i = 0;
  let prev = "";
  let prevWord = "";
  // 正则字面量的合法前导字符。刻意不含 < 与 >：
  // JSX 自闭合标签的 `/>` 会命中 `>`，把后续代码误当正则吞掉 → 状态机失步。
  const REGEX_OK = new Set([..."(,=:[!&|?{};+-*%~^"]);
  const KEYWORDS = ["return", "typeof", "case", "in", "of", "new", "delete", "void", "instanceof", "do", "else", "yield"];

  while (i < n) {
    const c = text[i];

    if (c === '"' || c === "'") { i = scanQuoted(c, i); prev = c; prevWord = ""; continue; }
    if (c === "`") { i = scanTemplate(i); prev = "`"; prevWord = ""; continue; }

    if (c === "/" && text[i + 1] === "/") {
      const s = i;
      while (i < n && text[i] !== "\n") i++;
      blank(s, i); continue;
    }
    if (c === "/" && text[i + 1] === "*") {
      const s = i;
      i += 2;
      while (i < n && !(text[i] === "*" && text[i + 1] === "/")) i++;
      i = Math.min(i + 2, n);
      blank(s, i); continue;
    }
    // 正则字面量 / 除号：靠上一个有效字符判别
    if (c === "/" && text[i + 1] !== ">" && (prev === "" || REGEX_OK.has(prev) || KEYWORDS.includes(prevWord))) {
      let j = i + 1, inClass = false, closed = false;
      while (j < n) {
        const d = text[j];
        if (d === "\\") { j += 2; continue; }
        if (d === "\n") break; // 未闭合 → 当除号
        if (d === "[") inClass = true;
        else if (d === "]") inClass = false;
        else if (d === "/" && !inClass) { closed = true; break; }
        j++;
      }
      if (closed) {
        let k = j + 1;
        while (k < n && /[a-z]/i.test(text[k])) k++; // flags
        blank(i, k);
        i = k; prev = "/"; prevWord = "";
        continue;
      }
    }

    if (!/\s/.test(c)) {
      prev = c;
      prevWord = /[A-Za-z_$]/.test(c) ? prevWord + c : "";
    }
    i++;
  }

  return { code: out.join(""), spans };
}

/** 该字符串字面量（span 起点）是否是 t(...) 的实参 */
function isTArg(text, spanStart) {
  let k = spanStart - 2; // 跳过开引号
  while (k >= 0 && /\s/.test(text[k])) k--;
  if (text[k] !== "(") return false;
  k--;
  while (k >= 0 && /\s/.test(text[k])) k--;
  if (text[k] !== "t") return false;
  return !/[A-Za-z0-9_$.]/.test(text[k - 1] ?? "");
}

const EN = dictKeys("EN");
const FR = dictKeys("FR");

let errors = 0;
let warns = 0;
console.log("i18n 反向体检：源码里未走 t() 的中文\n");

for (const file of walk(SRC).sort()) {
  if (file.endsWith(path.join("lib", "i18n.ts"))) continue; // 字典自身就是中文原文
  const text = fs.readFileSync(file, "utf8");
  const { code, spans } = analyzeSource(text);
  const lines = text.split(/\r?\n/);
  if (!CJK_TEST.test(code)) continue;

  const lineOf = (pos) => code.slice(0, pos).split("\n").length;
  /** 显式豁免：命中行或其上一行含 i18n-bare-ignore 注释则跳过。
   *  用于「中文属于语法示例/占位符，翻译反而错」的场景（如 `组分.S`）。 */
  const ignored = (pos) => {
    const ln = lineOf(pos);
    return /i18n-bare-ignore/.test(lines[ln - 1] ?? "") || /i18n-bare-ignore/.test(lines[ln - 2] ?? "");
  };
  const rows = [];
  const grouped = new Map(); // spanStart -> row

  const cjkRe = /[\u4e00-\u9fff]/g;
  let m;
  while ((m = cjkRe.exec(code))) {
    const pos = m.index;
    if (ignored(pos)) continue;
    // 取「最内层」包含该位置的字符串区间：模板字面量里嵌 t("…") 时不能误判成外层
    let best = null;
    for (const s of spans) {
      if (pos >= s[0] && pos < s[1] && (!best || s[1] - s[0] < best[1] - best[0])) best = s;
    }
    if (best) {
      if (grouped.has(best[0])) continue;
      if (isTArg(text, best[0])) { grouped.set(best[0], null); continue; }
      const lit = text.slice(best[0], best[1]);
      const inDict = EN.has(lit) || FR.has(lit);
      grouped.set(best[0], {
        level: inDict ? "WARN" : "ERROR",
        pos: best[0],
        lit,
        note: inDict
          ? "未包 t()，但键已在字典 —— 疑似「声明处 + 渲染时 t(x)」，请确认"
          : "未包 t()，且字典里没有该键",
      });
    } else {
      const key = `jsx:${lineOf(pos)}`;
      if (grouped.has(key)) continue;
      grouped.set(key, {
        level: "ERROR",
        pos,
        lit: null,
        note: "JSX 文本节点，没有任何翻译包裹",
      });
    }
  }

  for (const r of grouped.values()) {
    if (r) rows.push(r);
  }
  if (!rows.length) continue;
  rows.sort((x, y) => x.pos - y.pos);

  const e = rows.filter((r) => r.level === "ERROR").length;
  const w = rows.length - e;
  errors += e;
  warns += w;
  console.log(`--- ${file.replace(/\\/g, "/")}   ERROR ${e} / WARN ${w}`);
  for (const r of rows) {
    const line = lineOf(r.pos);
    const col = r.pos - code.lastIndexOf("\n", r.pos - 1);
    console.log(`  ${r.level}  L${line}:${col}  ${(lines[line - 1] ?? "").trim().slice(0, 110)}`);
    console.log(`         ↳ ${r.note}${r.lit ? `  「${r.lit.slice(0, 40)}」` : ""}`);
  }
  console.log("");
}

console.log(`合计 ERROR ${errors} 条，WARN ${warns} 条`);
if (errors) {
  console.log("\nERROR = 切到 en/fr 后会一直显示中文：请补 t()，并在 lib/i18n.ts 的 EN / FR 加译文。");
  console.log("WARN 是「声明处 + 渲染时 t(x)」的常见写法，人工确认后即可忽略。");
}
process.exit(errors ? 1 : 0);
