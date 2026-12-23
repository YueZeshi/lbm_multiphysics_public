/** P0 回归组件测试（甲方评审 2026-10-24 报告 §1.1 / §2.1）。
 *
 *  四个 P0 的共同病灶是 happy path 雕花、error path 裸奔：主 CTA 与启动/
 *  上传失败时用户看不到任何反馈（try/finally 无 catch），以及一次损坏重构
 *  留下的「看起来是关闭按钮的装饰片」。这些测试钉住「失败必须被用户看见」
 *  与「控件必须可点」两条契约，防止整改回退。
 *
 *  覆盖：
 *   · P0-1 WorkspacePicker 关闭按钮是真实 <button> 且有点击行为
 *   · P0-2 创建算例失败 → toast + inline 报错（结构化 errors[] 逐条呈现）
 *   · P0-3 启动仿真失败 → toast
 *   · P0-4 STL 上传失败 → 按文件 toast
 */
import { render, screen, fireEvent, waitFor } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { FeedbackProvider } from "../../src/components/ui/feedback";
import { CaseContext, type CaseCtx } from "../../src/lib/caseContext";
import type { CaseSummary } from "../../src/lib/types";
import { Setup } from "../../src/views/Setup";
import { Monitor } from "../../src/views/Monitor";
import { WorkspacePicker } from "../../src/views/setup/WorkspacePicker";

// vi.mock 的工厂会提升到 import 之前，外层引用必须走 vi.hoisted
const h = vi.hoisted(() => {
  class ApiError extends Error {
    status: number;
    payload?: { errors?: string[]; warnings?: string[] };
    constructor(message: string, status: number, payload?: { errors?: string[]; warnings?: string[] }) {
      super(message);
      this.name = "ApiError";
      this.status = status;
      this.payload = payload;
    }
  }
  const api = {
    listCases: vi.fn(),
    workspaces: vi.fn(),
    systemInfo: vi.fn(),
    health: vi.fn(),
    browseDirs: vi.fn(),
    switchWorkspace: vi.fn(),
    addWorkspace: vi.fn(),
    removeWorkspace: vi.fn(),
    renameCase: vi.fn(),
    deleteCase: vi.fn(),
    getYaml: vi.fn(),
    getCaseForm: vi.fn(),
    getConfig: vi.fn(),
    createCase: vi.fn(),
    rebuildCase: vi.fn(),
    previewYaml: vi.fn(),
    geometryPreview: vi.fn(),
    validateConfig: vi.fn(),
    uploadStl: vi.fn(),
    aotStatus: vi.fn(),
    listRuns: vi.fn(),
    startRun: vi.fn(),
    stopRun: vi.fn(),
    exportAot: vi.fn(),
    aotCheck: vi.fn(),
  };
  return { ApiError, api, isApiError: (e: unknown) => e instanceof ApiError, openRunSocket: vi.fn() };
});

vi.mock("../../src/lib/api", () => ({
  api: h.api,
  isApiError: h.isApiError,
  ApiError: h.ApiError,
  openRunSocket: h.openRunSocket,
}));

const CASE: CaseSummary = {
  id: "case-1",
  name: "park_macro_ax_m3_688",
  dimension: 2,
  streaming: "ab",
  collision: "bgk",
  arch: "cpu",
  steps: 1200,
  status: "idle",
  updated_at: "2026-10-24T00:00:00Z",
};

function ctx(overrides: Partial<CaseCtx> = {}): CaseCtx {
  return {
    cases: [CASE],
    activeCase: null,
    setActiveCase: vi.fn(),
    startNewCase: vi.fn(),
    newModeRef: { current: false },
    refresh: vi.fn(),
    ...overrides,
  };
}

function renderWith(ui: React.ReactNode, overrides: Partial<CaseCtx> = {}) {
  return render(
    <MemoryRouter>
      <FeedbackProvider>
        <CaseContext.Provider value={ctx(overrides)}>{ui}</CaseContext.Provider>
      </FeedbackProvider>
    </MemoryRouter>,
  );
}

beforeEach(() => {
  sessionStorage.clear();
  // 默认全部成功路径；各测试按需覆写为失败
  h.api.listCases.mockResolvedValue([]);
  h.api.workspaces.mockResolvedValue({ active: "D:\\YZS\\lbm_multiphysics", workspaces: [] });
  h.api.systemInfo.mockResolvedValue({ host: "h", platform: "p", cpu: { name: "c", cores: 8 }, memory_total_mb: 16384, gpus: [], gpu_count: 0, accelerator: false, taichi_installed: true, detector: "d" });
  h.api.health.mockResolvedValue({ ok: true, solver: { available: true } });
  h.api.browseDirs.mockResolvedValue({ path: "", parent: null, dirs: [], home: "C:\\" });
  h.api.getCaseForm.mockResolvedValue({});
  h.api.previewYaml.mockResolvedValue({ yaml: "preview: ok" });
  h.api.geometryPreview.mockResolvedValue(null);
  h.api.aotStatus.mockResolvedValue(null);
  h.api.listRuns.mockResolvedValue([]);
});

describe("P0-2 创建算例失败必须可见", () => {
  it("后端 422 带 errors[] 时：toast + inline 报错逐条呈现，不静默", async () => {
    h.api.createCase.mockRejectedValue(
      new h.ApiError("算例配置校验失败", 422, { errors: ["DX 必须大于 0", "DT 必须大于 0"] }),
    );
    renderWith(<Setup />);

    fireEvent.click(screen.getByRole("button", { name: "创建并监控" }));

    // 主 CTA 失败不允许只有 finally 没有 catch：消息与结构化 errors 都要上浮
    const toasts = await screen.findByRole("status");
    expect(toasts.textContent).toContain("算例配置校验失败");
    expect(toasts.textContent).toContain("DX 必须大于 0");
    expect(toasts.textContent).toContain("DT 必须大于 0");
    // inline 报错与 toast 同源（保存按钮区上方）：同一错误在两层呈现
    const inline = await screen.findAllByText(/DX 必须大于 0/);
    expect(inline.length).toBeGreaterThanOrEqual(2); // toast + inline 各一处
  });
});

describe("P0-4 STL 上传失败必须可见", () => {
  it("上传被拒时：按文件 toast 报错，不静默", async () => {
    h.api.uploadStl.mockRejectedValue(new h.ApiError("上传超时（300s）", 408));
    const { container } = renderWith(<Setup />);

    const input = container.querySelector('input[type="file"]') as HTMLInputElement;
    expect(input).not.toBeNull();
    const file = new File(["solid"], "part.stl", { type: "model/stl" });
    fireEvent.change(input, { target: { files: [file] } });

    const toasts = await screen.findByRole("status");
    expect(toasts.textContent).toContain("上传 part.stl 失败");
    expect(toasts.textContent).toContain("上传超时");
  });
});

describe("P0-1 工作区选择器关闭按钮是真实可点按钮", () => {
  it("aria-label 可定位、是 <button>、点击回调生效", async () => {
    const onClose = vi.fn();
    const { container } = render(
      <MemoryRouter>
        <FeedbackProvider>
          <WorkspacePicker onClose={onClose} onPick={vi.fn()} />
        </FeedbackProvider>
      </MemoryRouter>,
    );
    const btn = await screen.findByRole("button", { name: "关闭" });
    // 损坏重构曾把 <button> wrapper 删掉只剩裸 Icon（点了没反应）
    expect(btn.tagName).toBe("BUTTON");
    expect(container.querySelector("button[aria-label='关闭']")).not.toBeNull();
    fireEvent.click(btn);
    expect(onClose).toHaveBeenCalledTimes(1);
  });
});

describe("P0-3 启动仿真失败必须可见", () => {
  it("startRun 被拒时：toast 报错，不静默", async () => {
    h.api.startRun.mockRejectedValue(new h.ApiError("求解器未安装或启动模式配置错误", 422));
    renderWith(<Monitor />, { activeCase: CASE });

    fireEvent.click(screen.getByRole("button", { name: "启动仿真" }));

    const toasts = await screen.findByRole("status");
    await waitFor(() => expect(toasts.textContent).toContain("启动仿真失败"));
    expect(toasts.textContent).toContain("求解器未安装或启动模式配置错误");
  });
});
