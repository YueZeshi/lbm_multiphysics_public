/** P1-9：Docs 页 markdown 消毒回归测试。
 *
 *  背景：marked v5+ 移除了内置 sanitize，而 Docs 用 dangerouslySetInnerHTML
 *  直接注入渲染结果 —— 文档库（含仓库根 markdown）里任何原始 HTML / 危险
 *  协议链接都是存储型 XSS 开放面。整改方案是覆写 marked renderer（零依赖），
 *  本测试把各攻击向量钉死：喂进去的 markdown 渲染出来后不得含可执行 HTML。
 *
 *  判定标准对齐报告的判据设计：不断言「不崩」，断言「输出里没有危险结构」。
 */
import { describe, expect, it } from "vitest";
import { renderMarkdown } from "../src/views/Docs";

describe("renderMarkdown：原始 HTML 一律转义为文本", () => {
  it("块级 <script> 被转义，不进 DOM", () => {
    const html = renderMarkdown("<script>alert(1)</script>\n\n正文");
    expect(html).not.toContain("<script");
    expect(html).not.toContain("</script>");
    expect(html).toContain("&lt;script&gt;alert(1)&lt;/script&gt;");
    expect(html).toContain("<p>正文</p>");
  });

  it("行内 <img onerror> 被转义（onerror 只以文本形态存在）", () => {
    const html = renderMarkdown('前 <img src=x onerror="alert(1)"> 后');
    expect(html).not.toContain("<img");
    expect(html).toContain("&lt;img src=x onerror=&quot;alert(1)&quot;&gt;");
    // 转义后的文本不含未闭合标签，浏览器不会重建出 img 元素
    expect(html).not.toMatch(/<img[^>]*onerror/i);
  });

  it("块级带事件属性的 <div> 被转义", () => {
    const html = renderMarkdown('<div onclick="alert(1)">hi</div>');
    expect(html).not.toContain("<div");
    expect(html).toContain("&lt;div onclick=&quot;alert(1)&quot;&gt;");
  });

  it("表格单元格里的 HTML 同样被转义", () => {
    const html = renderMarkdown("| a | b |\n|---|---|\n| <script>x</script> | c |");
    expect(html).not.toContain("<script");
    expect(html).toContain("&lt;script&gt;x&lt;/script&gt;");
  });
});

describe("renderMarkdown：危险协议链接/图片被中和", () => {
  it("javascript: 链接退化为纯文本（无 href、无协议字样）", () => {
    const html = renderMarkdown("[点我](javascript:alert(1))");
    expect(html).not.toContain("javascript:");
    expect(html).not.toContain("<a ");
    expect(html).toContain("点我");
  });

  it("vbscript: 链接同样退化", () => {
    const html = renderMarkdown("[x](vbscript:msgbox)");
    expect(html).not.toContain("vbscript:");
  });

  it("javascript: 图片源被清空", () => {
    const html = renderMarkdown("![x](javascript:alert(1))");
    expect(html).not.toContain("javascript:");
    expect(html).toContain('src=""');
  });

  it("data: 图片源被清空（可藏 text/html 与 SVG 脚本）", () => {
    const html = renderMarkdown("![x](data:text/html;base64,PHNjcmlwdD4=)");
    expect(html).not.toContain("data:text/html");
    expect(html).toContain('src=""');
  });

  it("大小写与空白混淆的协议也拦得住", () => {
    const html = renderMarkdown("[x](  JavaScript:alert(1))");
    expect(html).not.toContain("avaScript:alert");
    expect(html).not.toContain("<a ");
  });
});

describe("renderMarkdown：正常 markdown 不受影响", () => {
  it("加粗 / 行内码 / 代码块 / 表格照常渲染", () => {
    const html = renderMarkdown("**粗体** `码`\n\n```js\nconst a = 1 < 2;\n```\n\n| a | b |\n|---|---|\n| 1 | 2 |");
    expect(html).toContain("<strong>粗体</strong>");
    expect(html).toContain("<code>码</code>");
    expect(html).toContain("<pre>");
    expect(html).toContain("<table>");
    expect(html).toContain("const a = 1 &lt; 2;"); // 代码块内 < 仍转义
  });

  it("正常 https 链接与图片保留，title 转义", () => {
    const html = renderMarkdown('[链](https://example.com "a&b") ![图](https://a/b.png)');
    expect(html).toContain('<a href="https://example.com"');
    expect(html).toContain('title="a&amp;b"');
    expect(html).toContain('<img src="https://a/b.png" alt="图">');
  });

  it("相对路径链接保留（站内跳转由点击处理器解析）", () => {
    const html = renderMarkdown("[配置](../config/basic.md)");
    expect(html).toContain('href="../config/basic.md"');
  });
});
