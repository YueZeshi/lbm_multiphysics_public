/** 渲染错误边界：任何一页抛异常时给出可操作的降级界面，而不是白屏。
 *
 *  Role: 路由内容的最后一道兜底。
 *  Callers: App.tsx（包住 <Outlet />）。
 *
 *  为什么必须有：整改前全站 0 个 ErrorBoundary —— 一个视图里的渲染异常会
 *  让 React 卸载整棵树，用户看到的是纯白页面，连"发生了什么"都没有。
 *  这是零测试网的产品最便宜也最该先装的保险。
 */
import { Component, type ErrorInfo, type ReactNode } from "react";
import { Button } from "./primitives";
import { t } from "../../lib/i18n";

interface State {
  error: Error | null;
}

export class ErrorBoundary extends Component<{ children: ReactNode }, State> {
  state: State = { error: null };

  static getDerivedStateFromError(error: Error): State {
    return { error };
  }

  componentDidCatch(error: Error, info: ErrorInfo) {
    // 留痕：控制台是现场唯一的线索来源，不写日志等于事故无法复盘
    // eslint-disable-next-line no-console
    console.error("[console] render error:", error, info.componentStack);
  }

  render() {
    const err = this.state.error;
    if (!err) return this.props.children;
    return (
      <div className="flex h-full items-center justify-center p-8">
        <div className="max-w-[560px] rounded-card border border-hairline bg-surface-2 p-6 shadow-card">
          <h2 className="text-[15px] font-semibold text-ink">{t("页面渲染出错")}</h2>
          <p className="mt-2 text-[13px] leading-relaxed text-ink-mute">
            {t("本页的渲染过程抛出了异常，其余栏目不受影响。可以重试本页，或回到首页继续。")}
          </p>
          <pre className="mt-3 max-h-40 overflow-auto rounded-modal bg-surface-deep p-3 font-mono text-[11px] leading-relaxed text-ink-dim">
            {err.message}
          </pre>
          <div className="mt-4 flex gap-2">
            <Button kind="primary" onClick={() => this.setState({ error: null })}>
              {t("重试")}
            </Button>
            <Button kind="ghost" onClick={() => window.location.assign("/home")}>
              {t("回到首页")}
            </Button>
          </div>
        </div>
      </div>
    );
  }
}
