/** 复验走查：1366×768 双主题，逐页测横向溢出并截图。 */
// playwright 只装在 npx 缓存里（不进 package.json），ESM 不认 NODE_PATH，直接按路径引
import { chromium } from "file:///C:/Users/administer/AppData/Local/npm-cache/_npx/e41f203b7505f1fb/node_modules/playwright/index.mjs";
import { mkdirSync } from "node:fs";

const BASE = "http://127.0.0.1:8010";
const OUT = "D:/YZS/lbm_multiphysics/docs/audit/shots";
mkdirSync(OUT, { recursive: true });

const ROUTES = [
  ["home", "/"],
  ["docs", "/docs"],
  ["setup", "/setup"],
  ["monitor", "/monitor"],
  ["sampling", "/sampling"],
  ["workbench", "/workbench"],
];

const browser = await chromium.launch();
const rows = [];
for (const theme of ["dark", "light"]) {
  for (const [name, path] of ROUTES) {
    const page = await browser.newPage({ viewport: { width: 1366, height: 768 } });
    await page.addInitScript((t) => {
      localStorage.setItem("lbm_console_theme", t);
    }, theme);
    const errs = [];
    page.on("pageerror", (e) => errs.push(String(e).slice(0, 120)));
    page.on("console", (m) => {
      if (m.type() === "error") errs.push("console: " + m.text().slice(0, 120));
    });
    await page.goto(BASE + path, { waitUntil: "networkidle" });
    await page.waitForTimeout(700);
    const m = await page.evaluate(() => {
      const de = document.documentElement;
      // 找出真正撑破视口的元素（横向溢出的元凶）
      const over = [];
      for (const el of document.querySelectorAll("*")) {
        const r = el.getBoundingClientRect();
        if (r.width > 0 && r.right > de.clientWidth + 1) {
          over.push(
            `${el.tagName.toLowerCase()}.${(el.className || "").toString().split(" ").slice(0, 3).join(".")} right=${Math.round(r.right)}`,
          );
        }
      }
      return {
        scrollW: de.scrollWidth,
        clientW: de.clientWidth,
        bodyScrollW: document.body.scrollWidth,
        over: over.slice(0, 5),
        font: getComputedStyle(document.body).fontFamily.slice(0, 40),
      };
    });
    await page.screenshot({ path: `${OUT}/${theme}-${name}.png`, fullPage: false });
    rows.push({ theme, name, ...m, errs: errs.slice(0, 3) });
    await page.close();
  }
}
await browser.close();

let bad = 0;
for (const r of rows) {
  const overflow = r.scrollW > r.clientW + 1;
  if (overflow) bad++;
  console.log(
    `${overflow ? "✗" : "✓"} ${r.theme.padEnd(5)} ${r.name.padEnd(10)} scrollW=${r.scrollW} clientW=${r.clientW} font=${r.font}` +
      (r.over.length ? `\n     撑破: ${r.over.join(" | ")}` : "") +
      (r.errs.length ? `\n     错误: ${r.errs.join(" | ")}` : ""),
  );
}
console.log(`\n横向溢出页面数: ${bad} / ${rows.length}`);
