/** 服务端目录浏览式工作区选择弹窗（从 Setup.tsx 拆出，P1-10）。
 *  浏览器原生文件夹选择框拿不到绝对路径（安全限制），因此由后端列出目录、
 *  前端弹窗导航，选定后交给后端创建/切换工作区。
 *  Callers: views/Setup.tsx（左栏工作区操作）。
 */
import { useEffect, useState } from "react";
import { api } from "../../lib/api";
import { t } from "../../lib/i18n";
import { Button } from "../../components/ui/primitives";
import { Icon } from "../../components/ui/icons";
import { errText } from "./model";

export function WorkspacePicker({
  onClose,
  onPick,
}: {
  onClose: () => void;
  onPick: (path: string) => void;
}) {
  const [cur, setCur] = useState<{ path: string; parent: string | null }>({ path: "", parent: null });
  const [dirs, setDirs] = useState<{ name: string; path: string }[]>([]);
  const [manual, setManual] = useState("");
  const [home, setHome] = useState("");
  const [error, setError] = useState<string | null>(null);

  const browse = (p?: string) => {
    api
      .browseDirs(p)
      .then((r) => {
        setCur({ path: r.path, parent: r.parent });
        setDirs(r.dirs);
        setHome(r.home);
        setManual(r.path);
        setError(null);
      })
      .catch((e) => setError(errText(e)));
  };
  useEffect(() => browse(), []);

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-canvas/70" onClick={onClose}>
      <div
        className="flex h-[560px] w-[680px] flex-col overflow-hidden rounded-modal bg-surface-2 shadow-2xl"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="flex h-12 shrink-0 items-center justify-between border-b border-hairline px-5">
          <h3 className="text-[14px] font-semibold">{t("选择工作区文件夹")}</h3>
          {/* 关闭按钮：损坏重构曾把整个 <button> wrapper 删掉只剩裸 Icon
              （点了没反应，只能点遮罩关闭）——此处恢复完整可点按钮，
              样式与左栏图标按钮一致。 */}
          <button
            onClick={onClose}
            aria-label={t("关闭")}
            className="px-1 text-ink-dim transition hover:text-ink"
          >
            <Icon name="close" size={14} />
          </button>
        </div>
        <div className="flex shrink-0 items-center gap-2 border-b border-hairline px-5 py-2.5">
          <Button kind="ghost" className="h-7 px-2 text-[11px]" disabled={!cur.parent} onClick={() => browse(cur.parent ?? undefined)}>
            {t("⬆ 上级")}
          </Button>
          <Button kind="ghost" className="h-7 px-2 text-[11px]" onClick={() => browse(undefined)}>
            {t("此电脑")}
          </Button>
          <Button kind="ghost" className="h-7 px-2 text-[11px]" onClick={() => browse(home)}>
            {t("主目录")}
          </Button>
          <span className="ml-auto truncate font-mono text-[11px] text-ink-mute" title={cur.path}>
            {cur.path || t("此电脑")}
          </span>
        </div>
        <div className="min-h-0 flex-1 overflow-y-auto px-3 py-2">
          {error ? (
            <p className="px-2 text-xs text-warn">{error}</p>
          ) : dirs.length === 0 ? (
            <p className="px-2 text-xs text-ink-dim">{t("没有子文件夹。")}</p>
          ) : (
            dirs.map((d) => (
              <button
                key={d.path}
                onClick={() => browse(d.path)}
                className="block w-full truncate rounded-chip px-2 py-1.5 text-left text-[13px] text-ink-mute transition hover:bg-surface hover:text-ink"
                title={d.path}
              >
                📁 {d.name}
              </button>
            ))
          )}
        </div>
        <div className="flex shrink-0 items-center gap-2 border-t border-hairline px-5 py-3">
          <input
            value={manual}
            onChange={(e) => setManual(e.target.value)}
            placeholder={t("或直接输入绝对路径")}
            className="h-8 flex-1 rounded-chip border border-hairline bg-surface-deep px-2 font-mono text-[11px] text-ink outline-none focus-visible:ring-2 focus-visible:ring-primary/70 focus:border-primary"
          />
          <Button kind="ghost" className="h-8 px-3 text-[11px]" onClick={() => browse(manual)}>
            {t("转到")}
          </Button>
          <Button
            kind="primary"
            className="h-8 px-3 text-[11px]"
            onClick={() => (manual.trim() ? onPick(manual.trim()) : cur.path && onPick(cur.path))}
          >
            {t("选择此文件夹")}
          </Button>
        </div>
      </div>
    </div>
  );
}
