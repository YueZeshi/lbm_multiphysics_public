/** i18n 词条覆盖体检：扫 src 下所有 t("中文原文") 调用，与 EN / FR 字典对账。
 *
 *  这条命令能挡住两类回归：
 *  ① 新增界面文案忘了补 en/fr —— 非中文用户会看到中文原文（t() 的回退链末端）；
 *  ② EN 有、FR 漏 —— 法语用户静默回落英文。
 *
 *  用法（frontend/web 目录下）：node tools/check-i18n.mjs
 *  退出码 0 = 覆盖完整；1 = 有缺漏。
 */
import fs from "node:fs";
import path from "node:path";

const SRC = "src";
const I18N = path.join(SRC, "lib", "i18n.ts");

/** 递归收集 src 下所有 .ts/.tsx 文件 */
function walk(dir, out = []) {
  for (const e of fs.readdirSync(dir, { withFileTypes: true })) {
    const p = path.join(dir, e.name);
    if (e.isDirectory()) walk(p, out);
    else if (/\.tsx?$/.test(e.name)) out.push(p);
  }
  return out;
}

/** 收集代码里用到的键：t("...")（含 `${t("...")}` 模板内嵌） */
function usedKeys(files) {
  const used = new Map(); // key -> 首个出现位置
  for (const f of files) {
    const text = fs.readFileSync(f, "utf8");
    for (const m of text.matchAll(/\bt\(\s*"((?:[^"\\]|\\.)*)"/g)) {
      if (!used.has(m[1])) used.set(m[1], f);
    }
  }
  return used;
}

/** 抽取 `const NAME: Record<string, string> = { ... };` 里的顶层键 */
function readDict(name) {
  const text = fs.readFileSync(I18N, "utf8");
  const start = text.indexOf(`const ${name}: Record<string, string> = {`);
  if (start < 0) throw new Error(`字典 ${name} 未找到`);
  const end = text.indexOf("\n};", start);
  const keys = [];
  for (const m of text.slice(start, end).matchAll(/^\s{2}"((?:[^"\\]|\\.)*)":/gm)) {
    keys.push(m[1]);
  }
  const dupes = [...new Set(keys.filter((k, i) => keys.indexOf(k) !== i))];
  return { keys: new Set(keys), dupes };
}

const used = usedKeys(walk(SRC));
const { keys: EN, dupes: ENdupes } = readDict("EN");
const { keys: FR, dupes: FRdupes } = readDict("FR");

const missEn = [...used].filter(([k]) => !EN.has(k)).sort((a, b) => a[0].localeCompare(b[0]));
const missFr = [...used].filter(([k]) => !FR.has(k)).sort((a, b) => a[0].localeCompare(b[0]));
const enOnly = [...EN].filter((k) => !FR.has(k)).sort();

console.log(`代码引用 ${used.size} 条 | EN ${EN.size} 条 | FR ${FR.size} 条`);

const report = (title, list) => {
  if (!list.length) return false;
  console.log(`\n${title} (${list.length})`);
  for (const item of list) {
    const [k, where] = Array.isArray(item) ? item : [item, ""];
    console.log(`  · ${k}${where ? `   ← ${where}` : ""}`);
  }
  return true;
};

let bad = false;
bad = report("EN 缺词", missEn) || bad;
bad = report("FR 缺词", missFr) || bad;
bad = report("EN 有但 FR 缺", enOnly.map((k) => [k, ""])) || bad;
bad = report("EN 重复键（后者覆盖前者）", ENdupes.map((k) => [k, ""])) || bad;
bad = report("FR 重复键（后者覆盖前者）", FRdupes.map((k) => [k, ""])) || bad;

console.log(bad ? "\n结果：有缺漏，请补齐 lib/i18n.ts" : "\n结果：三语覆盖完整、无重复键");
process.exit(bad ? 1 : 0);
