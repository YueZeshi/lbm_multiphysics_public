/** 采样配置 SamplingSetup: 在界面上为当前算例定义采样项（点/积分/通量/源项），
 *  写入算例 YAML 的 ``sampling:`` 段，运行后到「曲线」页查看结果。
 *
 *  可视化交互：中央域图按算例尺寸绘制，点采样可直接**点击放置**，
 *  入口/出口通量在对应边界高亮，2D/3D 自适应坐标输入与标注。
 *
 *  Role: 三栏布局的组合层——左栏（sampling-setup/SamplingLeftRail.tsx）、
 *        中栏域图（sampling-setup/SamplingDomainCanvas.tsx）、右栏编辑器
 *        （sampling-setup/SamplingItemEditor.tsx）；数据与动作全部来自
 *        sampling-setup/useSamplingSetup.ts，常量表在 sampling-setup/model.ts。
 *  Callers: App.tsx（路由 /sampling-setup）。
 *
 *  为什么拆：原文件 888 行，混合常量表、hook、三栏 JSX 与域图画布四个关注点
 *  （甲方评审 P1-10，远超 500 行红线）。拆分后本文件只剩布局组合。
 */
import { t } from "../lib/i18n";
import { useCases } from "../lib/caseContext";
import { Button, Chip } from "../components/ui/primitives";
import { Icon } from "../components/ui/icons";
import { useSamplingSetup } from "./sampling-setup/useSamplingSetup";
import { SamplingDomainCanvas } from "./sampling-setup/SamplingDomainCanvas";
import { SamplingItemEditor } from "./sampling-setup/SamplingItemEditor";
import { SamplingLeftRail } from "./sampling-setup/SamplingLeftRail";

export function SamplingSetup() {
  const { activeCase } = useCases();
  const {
    section,
    dim,
    dirty,
    savedTip,
    saving,
    error,
    cfgLoading,
    domain,
    planeZ,
    setPlaneZ,
    uniformZ,
    maskErr,
    maskCounts,
    axisym,
    selIdx,
    sel,
    maskUrl,
    faceLabel,
    defaultFace,
    fieldOptions,
    faceOptions,
    bcByFace,
    fluxKindLabel,
    defaultFluxFace,
    fluxTypeFor,
    update,
    updateItem,
    addItem,
    removeItem,
    save,
    loadConfig,
    setSelIdx,
    species,
    lang,
    tempOn,
  } = useSamplingSetup();

  return (
    // 响应式：窄屏三栏纵向堆叠、整页滚动；lg 起恢复三栏、各自内部滚动
    // （模式参照 Monitor.tsx 的 flex-col xl:flex-row）
    <div className="flex h-full flex-col overflow-y-auto lg:flex-row lg:overflow-hidden">
      {/* ── left rail: items + root settings ── */}
      <SamplingLeftRail
        section={section}
        selIdx={selIdx}
        setSelIdx={setSelIdx}
        removeItem={removeItem}
        addItem={addItem}
        update={update}
        species={species}
        lang={lang}
        tempOn={tempOn}
      />

      {/* ── center: domain preview ── */}
      <section className="flex min-h-[460px] min-w-0 flex-1 flex-col px-5 py-4 lg:min-h-0">
        <div className="mb-3 flex items-center justify-between">
          <div className="flex items-center gap-2.5">
            <h2 className="text-[15px] font-semibold">{t("采样配置")}</h2>
            <Chip tone="neutral">{activeCase?.name ?? t("未选择算例")}</Chip>
            <Chip tone="neutral">{dim}D</Chip>
            {dirty && <Chip tone="warn">{t("未保存")}</Chip>}
            {savedTip && <Chip tone="neutral">{t("已保存，运行后到「曲线」页查看")}</Chip>}
          </div>
          <Button kind="primary" disabled={!activeCase || saving} onClick={save}>
            {saving ? t("保存中…") : t("保存到算例")}
          </Button>
        </div>
        {/* 错误呈现：一行纯文本升级为带图标 + 重试的卡片（与 Docs 的失败卡片同风格），
            保存失败与初始加载失败共用这一条路径 */}
        {error && (
          <div className="mb-2 flex flex-wrap items-center justify-between gap-2 rounded-card border border-danger/40 bg-danger-bg px-3 py-2">
            <span className="flex min-w-0 items-center gap-2 text-xs leading-relaxed text-danger-text">
              <Icon name="alert" size={14} />
              <span className="min-w-0 break-all">{error}</span>
            </span>
            <Button kind="ghost" className="h-7 shrink-0 px-2 text-[11px]" disabled={!activeCase} onClick={loadConfig}>
              {t("重试")}
            </Button>
          </div>
        )}
        {/* 初始配置加载期间中栏显示 loading，避免域图/表单先空闪再填充 */}
        {cfgLoading ? (
          <div className="flex min-h-[300px] flex-1 items-center justify-center gap-2 rounded-card bg-surface-deep text-ink-dim">
            <span className="h-3.5 w-3.5 animate-spin rounded-full border border-divider border-t-primary" />
            {t("加载中…")}
          </div>
        ) : (
          <SamplingDomainCanvas
            section={section}
            selIdx={selIdx}
            sel={sel}
            domain={domain}
            dim={dim}
            axisym={axisym}
            maskUrl={maskUrl}
            maskCounts={maskCounts}
            maskErr={maskErr}
            uniformZ={uniformZ}
            planeZ={planeZ}
            setPlaneZ={setPlaneZ}
            faceLabel={faceLabel}
            defaultFace={defaultFace}
            updateItem={updateItem}
          />
        )}
      </section>

      {/* ── right rail: item editor ── */}
      <SamplingItemEditor
        sel={sel}
        selIdx={selIdx}
        dim={dim}
        domain={domain}
        fieldOptions={fieldOptions}
        faceOptions={faceOptions}
        faceLabel={faceLabel}
        defaultFace={defaultFace}
        bcByFace={bcByFace}
        fluxKindLabel={fluxKindLabel}
        defaultFluxFace={defaultFluxFace}
        fluxTypeFor={fluxTypeFor}
        updateItem={updateItem}
        removeItem={removeItem}
        activeCase={activeCase}
        saving={saving}
        save={save}
      />
    </div>
  );
}
