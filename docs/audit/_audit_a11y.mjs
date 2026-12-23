// 键盘可达性走查（P1 a11y）：仅用键盘从首页走到「新建算例 → 配置页」。
// 不依赖后端 —— navigate("/setup") 是客户端路由，验证键盘可操作性即可。
import { chromium } from "file:///C:/Users/administer/AppData/Local/npm-cache/_npx/e41f203b7505f1fb/node_modules/playwright/index.mjs";

const BASE = "http://localhost:5173";
const PW = "新建算例";

const browser = await chromium.launch();
const page = await browser.newPage();
const errors = [];
page.on("pageerror", (e) => errors.push(String(e)));

await page.goto(BASE + "/", { waitUntil: "networkidle" });
await page.getByRole("button", { name: PW }).waitFor({ timeout: 10000 });

// 纯键盘：从文档起点连续 Tab，直到焦点落在「新建算例」上。
let reached = false;
const seen = [];
for (let i = 0; i < 50; i++) {
  const info = await page.evaluate(() => {
    const el = document.activeElement;
    if (!el || el === document.body) return { tag: "BODY", name: "" };
    const name =
      el.getAttribute("aria-label") ||
      el.getAttribute("title") ||
      (el.shadowRoot ? "" : el.textContent?.replace(/\s+/g, " ").trim()) ||
      "";
    return { tag: el.tagName, name: name.slice(0, 30) };
  });
  seen.push(info.tag + (info.name ? `:"${info.name}"` : ""));
  if (info.name && info.name.includes(PW)) {
    reached = true;
    break;
  }
  await page.keyboard.press("Tab");
}

console.log("Tab 路径(去重):", [...new Set(seen)].join("  →  "));

let navOk = false;
if (reached) {
  await page.keyboard.press("Enter");
  await page.waitForURL("**/setup*", { timeout: 8000 }).catch(() => {});
  const url = page.url();
  navOk = /setup/.test(url);
  console.log("Enter 后 URL:", url);
  await page.screenshot({ path: "docs/audit/shots/a11y-setup.png" }).catch(() => {});
}

console.log("键盘到达「新建算例」:", reached ? "✓" : "✗");
console.log("Enter 导航到 /setup:", navOk ? "✓" : "✗");
console.log("页面运行时错误:", errors.length ? errors.join("; ") : "无");
console.log("结论:", reached && navOk && !errors.length ? "PASS" : "FAIL");

await browser.close();
process.exit(reached && navOk && !errors.length ? 0 : 1);
