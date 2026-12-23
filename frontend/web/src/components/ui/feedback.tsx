/** 全局反馈层：toast（轻回执）+ confirm（危险确认对话框）。
 *
 *  Role: 全站唯一的"告诉用户发生了什么"与"问用户确不确定"通道。
 *  Callers: App.tsx（挂载 Provider）/ 各 view 通过 useToast()·useConfirm()。
 *
 *  为什么要有这一层：整改前反馈是三套并存的 —— Setup 里有一套自制 toast，
 *  其它页面一律 `window.alert` / `window.confirm`（9 处）。原生弹窗与全站的
 *  玻璃拟态语言完全冲突，还阻塞主线程；而"某个页面有 toast、其他页面没有"
 *  意味着同一类错误在不同页面长得不一样。反馈是基础设施，不是页面私产。
 */
import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useRef,
  useState,
  type ReactNode,
} from "react";
import { t } from "../../lib/i18n";

export type ToastTone = "success" | "error" | "warn";

interface ToastItem {
  id: number;
  text: string;
  tone: ToastTone;
}

const TOAST_MS = 4000;

const ToastCtx = createContext<(text: string, tone?: ToastTone) => void>(() => {});

/** 发一条回执。用不到返回值，调用点不需要 await。 */
export const useToast = () => useContext(ToastCtx);

export interface ConfirmOptions {
  message: string;
  /** 确认按钮文案（默认「删除」，调用点按动作给准确动词） */
  confirmLabel?: string;
  danger?: boolean;
}

type ConfirmFn = (opts: ConfirmOptions) => Promise<boolean>;

const ConfirmCtx = createContext<ConfirmFn>(async () => false);

/** 危险确认：返回 Promise<boolean>，替代 window.confirm 且不阻塞主线程。 */
export const useConfirm = () => useContext(ConfirmCtx);

const TONE_CLASS: Record<ToastTone, string> = {
  success: "border-success/40 bg-success-bg text-success",
  error: "border-danger/40 bg-danger-bg text-danger-text",
  warn: "border-warn/40 bg-warn-bg text-warn",
};

export function FeedbackProvider({ children }: { children: ReactNode }) {
  const [items, setItems] = useState<ToastItem[]>([]);
  const seq = useRef(0);

  const toast = useCallback((text: string, tone: ToastTone = "success") => {
    const id = (seq.current += 1);
    setItems((cur) => [...cur.slice(-3), { id, text, tone }]);
    window.setTimeout(() => setItems((cur) => cur.filter((x) => x.id !== id)), TOAST_MS);
  }, []);

  // ── confirm 对话框：Promise 化，resolver 存在 ref 里 ──
  const [confirmState, setConfirmState] = useState<ConfirmOptions | null>(null);
  const resolver = useRef<((ok: boolean) => void) | null>(null);
  const confirmBtn = useRef<HTMLButtonElement>(null);
  const dialogRef = useRef<HTMLDivElement>(null);
  /** 打开对话框前的焦点持有者：关闭时把焦点还回去（P2-12）。
   *  不记录的话，键盘用户回答完确认框，焦点丢在 <body> 上，下次 Tab 从头开始。 */
  const openerRef = useRef<HTMLElement | null>(null);

  const confirm = useCallback<ConfirmFn>((opts) => {
    openerRef.current = document.activeElement as HTMLElement | null;
    setConfirmState(opts);
    return new Promise<boolean>((resolve) => {
      resolver.current = resolve;
    });
  }, []);

  const settle = useCallback((ok: boolean) => {
    setConfirmState(null);
    resolver.current?.(ok);
    resolver.current = null;
    // 焦点回归触发按钮：对话框是模态的，关闭后焦点不能留在 body 上。
    // 触发按钮可能已随页面切换卸载 —— 对已分离节点 focus() 是无害空操作。
    openerRef.current?.focus();
    openerRef.current = null;
  }, []);

  // 打开对话框即把焦点落到确认按钮上：键盘用户不用 Tab 穿一遍背景才能回答
  useEffect(() => {
    if (confirmState) confirmBtn.current?.focus();
  }, [confirmState]);

  useEffect(() => {
    if (!confirmState) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        e.preventDefault();
        settle(false);
        return;
      }
      // 焦点陷阱（P2-12）：Tab / Shift+Tab 在对话框内循环，不逃到背景页面。
      // 模态对话框的背景此时只是视觉可见，焦点与读屏顺序都必须锁在框内。
      if (e.key !== "Tab") return;
      const root = dialogRef.current;
      if (!root) return;
      const focusable = Array.from(
        root.querySelectorAll<HTMLElement>(
          'button:not([disabled]), [href], input:not([disabled]), select:not([disabled]), textarea:not([disabled]), [tabindex]:not([tabindex="-1"])',
        ),
      ).filter((el) => el.offsetWidth > 0 || el.offsetHeight > 0 || el === document.activeElement);
      if (focusable.length === 0) return;
      const first = focusable[0];
      const last = focusable[focusable.length - 1];
      const active = document.activeElement as HTMLElement | null;
      // 焦点在框外（理论上不会，初始焦点在框内）同样拉回，双保险
      if (!e.shiftKey && (active === last || !root.contains(active))) {
        e.preventDefault();
        first.focus();
      } else if (e.shiftKey && (active === first || !root.contains(active))) {
        e.preventDefault();
        last.focus();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [confirmState, settle]);

  const value = useMemo(() => toast, [toast]);

  return (
    <ToastCtx.Provider value={value}>
      <ConfirmCtx.Provider value={confirm}>
        {children}
        {/* ── toast 栈 ── */}
        <div
          className="pointer-events-none fixed bottom-6 right-6 z-[80] flex flex-col items-end gap-2"
          role="status"
          aria-live="polite"
        >
          {items.map((it) => (
            <div
              key={it.id}
              className={`animate-fade-in max-w-[420px] rounded-chip border px-3.5 py-2 text-[12px] leading-relaxed shadow-2xl ${TONE_CLASS[it.tone]}`}
            >
              {it.text}
            </div>
          ))}
        </div>
        {/* ── 确认对话框 ── */}
        {confirmState && (
          <div
            className="fixed inset-0 z-[90] flex items-center justify-center bg-canvas/70 p-6"
            onClick={() => settle(false)}
          >
            <div
              ref={dialogRef}
              role="dialog"
              aria-modal="true"
              aria-label={confirmState.message}
              onClick={(e) => e.stopPropagation()}
              className="animate-fade-in w-full max-w-[420px] rounded-card border border-hairline bg-surface-2 p-5 shadow-2xl"
            >
              <p className="text-[13px] leading-relaxed text-ink">{confirmState.message}</p>
              <div className="mt-5 flex justify-end gap-2">
                <button
                  onClick={() => settle(false)}
                  className="btn-base rounded-chip border border-hairline bg-surface text-ink-mute transition hover:text-ink focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-primary"
                >
                  {t("取消")}
                </button>
                <button
                  ref={confirmBtn}
                  onClick={() => settle(true)}
                  className={`btn-base rounded-chip font-semibold transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-primary ${
                    confirmState.danger === false
                      ? "bg-primary text-on-primary hover:brightness-110"
                      : "bg-danger text-on-danger hover:brightness-110"
                  }`}
                >
                  {confirmState.confirmLabel ?? t("删除")}
                </button>
              </div>
            </div>
          </div>
        )}
      </ConfirmCtx.Provider>
    </ToastCtx.Provider>
  );
}
