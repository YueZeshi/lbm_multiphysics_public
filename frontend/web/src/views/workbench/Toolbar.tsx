/** 中栏顶部工具条：折叠 / 视图模式 / 网格 / 等轴测 / 重置 / 全屏 / 导出
 *  （从 Workbench.tsx 拆出，P1-10 / R18）。纯展示组件，状态全部来自父组件。 */
import { t } from "../../lib/i18n";
import { Button, Segmented } from "../../components/ui/primitives";
import { Icon } from "../../components/ui/icons";
import { VIEW_MODES } from "./model";
import type { FrameInfo } from "../../lib/types";

interface ToolbarProps {
  leftOpen: boolean;
  onToggleLeft: () => void;
  mode: string;
  onModeChange: (v: string) => void;
  showGrid: boolean;
  onToggleGrid: () => void;
  iso: boolean;
  onToggleIso: () => void;
  onResetView: () => void;
  fsOn: boolean;
  onToggleFullscreen: () => void;
  frame: FrameInfo | undefined;
  onExportPng: () => void;
  onExportCsv: () => void;
  rightOpen: boolean;
  onToggleRight: () => void;
}

export function Toolbar(props: ToolbarProps) {
  const {
    leftOpen,
    onToggleLeft,
    mode,
    onModeChange,
    showGrid,
    onToggleGrid,
    iso,
    onToggleIso,
    onResetView,
    fsOn,
    onToggleFullscreen,
    frame,
    onExportPng,
    onExportCsv,
    rightOpen,
    onToggleRight,
  } = props;
  return (
    <div className="flex min-h-[52px] shrink-0 flex-wrap items-center justify-between gap-2 px-5 py-2">
      <div className="flex items-center gap-2">
        <Button kind="ghost" aria-label={t("折叠/展开左侧面板")} title={t("折叠/展开左侧面板")} onClick={onToggleLeft}>
          <Icon name={leftOpen ? "chevronsLeft" : "chevronsRight"} />
        </Button>
        <Segmented options={VIEW_MODES.map((m) => ({ value: m.value, label: t(m.label) }))} value={mode} onChange={(v) => onModeChange(v)} />
      </div>
      <div className="flex items-center gap-2">
        <Button kind={showGrid ? "primary" : "ghost"} title={t("网格")} onClick={onToggleGrid}>
          {t("网格")}
        </Button>
        <Button kind={iso ? "primary" : "ghost"} onClick={onToggleIso}>
          {t("等轴测")}
        </Button>
        <Button kind="ghost" onClick={onResetView}>
          {t("重置视角")}
        </Button>
        <Button kind={fsOn ? "primary" : "ghost"} title={t("场图全屏显示（Esc 退出）")} onClick={onToggleFullscreen}>
          {fsOn ? t("退出全屏") : t("全屏")}
        </Button>
        <Button kind="ghost" aria-label={t("折叠/展开右侧面板")} title={t("折叠/展开右侧面板")} onClick={onToggleRight}>
          <Icon name={rightOpen ? "chevronsRight" : "chevronsLeft"} />
        </Button>
        <Button kind="ghost" disabled={!frame} onClick={onExportPng}>
          {t("导出 PNG")}
        </Button>
        <Button kind="ghost" disabled={!frame} onClick={onExportCsv}>
          {t("导出 CSV")}
        </Button>
      </div>
    </div>
  );
}
