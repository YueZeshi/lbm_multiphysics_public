/** YAML 导入/导出的浏览器侧工具：文件选择、读取、下载、剪贴板。
 *  纯函数层 —— 不依赖 React 组件，便于在对话框与 Setup 页共用。
 */
import { t } from "./i18n";

export const YAML_ACCEPT = ".yaml,.yml,.txt,text/yaml,application/x-yaml";

/** 文件名安全化：非法字符 → 短横，空名兜底。 */
export function slugify(name: string, fallback = "case"): string {
  const s = (name || "")
    .trim()
    .replace(/[\\/:*?"<>|\s]+/g, "-")
    .replace(/^-+|-+$/g, "")
    .slice(0, 64);
  return s || fallback;
}

/** 下拉文件名：保证 .yaml 结尾，且只加一次。 */
export function yamlFileName(name: string): string {
  const base = slugify(name);
  return /\.ya?ml$/i.test(base) ? base : `${base}.yaml`;
}

/** 按扩展名初筛（拖拽时 MIME 常常为空，不能只信 type）。 */
export function isYamlFile(file: File): boolean {
  if (/\.(ya?ml|txt)$/i.test(file.name)) return true;
  return /ya?ml|text\/plain/.test(file.type || "");
}

/** 触发下载：Blob → 临时 a 标签 → 立即释放。 */
export function downloadText(filename: string, text: string, mime = "text/yaml;charset=utf-8"): void {
  const blob = new Blob([text], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.style.display = "none";
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  // 立刻 revoke 会让部分浏览器来不及取数据，交还一帧再释放
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

/** 弹出系统文件选择框。取消时 resolve(null)（change 事件不会触发）。
 *  用临时 input 而非常驻 DOM 节点：调用方不必挂载隐藏元素。
 */
export function pickFile(accept = YAML_ACCEPT, multiple = false): Promise<File[] | null> {
  return new Promise((resolve) => {
    const input = document.createElement("input");
    input.type = "file";
    input.accept = accept;
    input.multiple = multiple;
    input.style.display = "none";
    let settled = false;
    const finish = (files: File[] | null) => {
      if (settled) return;
      settled = true;
      input.remove();
      resolve(files);
    };
    input.addEventListener("change", () => {
      const list = input.files ? Array.from(input.files) : [];
      finish(list.length ? list : null);
    });
    // 某些浏览器/环境不派发 cancel 事件，用窗口聚焦兜底判定取消
    input.addEventListener("cancel", () => finish(null));
    document.body.appendChild(input);
    input.click();
  });
}

export function readTextFile(file: File): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result ?? ""));
    reader.onerror = () => reject(new Error(t("读取文件失败：{name}", { name: file.name })));
    reader.readAsText(file, "utf-8");
  });
}

/** 复制到剪贴板：优先 async API，非安全上下文（http 局域网）下回退 execCommand。 */
export async function copyText(text: string): Promise<boolean> {
  try {
    if (navigator.clipboard?.writeText) {
      await navigator.clipboard.writeText(text);
      return true;
    }
  } catch {
    /* 继续尝试回退 */
  }
  try {
    const ta = document.createElement("textarea");
    ta.value = text;
    ta.style.position = "fixed";
    ta.style.opacity = "0";
    document.body.appendChild(ta);
    ta.select();
    const ok = document.execCommand("copy");
    document.body.removeChild(ta);
    return ok;
  } catch {
    return false;
  }
}

export function formatBytes(n: number): string {
  if (n < 1024) return `${n} B`;
  if (n < 1024 * 1024) return `${(n / 1024).toFixed(1)} KB`;
  return `${(n / 1024 / 1024).toFixed(1)} MB`;
}
