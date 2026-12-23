import { getLang, t } from "./i18n";
import type {
  AssemblyStep,
  CaseCreateRequest,
  CaseImportResult,
  CaseSummary,
  DocNode,
  DocPage,
  FieldDescriptor,
  FrameInfo,
  GeometryPreviewResponse,
  RunSummary,
  StlUploadResponse,
} from "./types";

const BASE = "/api";

// 请求必须有超时：后端挂起时旧实现会让 UI 永远转圈，「点了没反应」和
// 「正在算」在界面上不可区分。重计算端点（切片/叠加层/掩码/AOT 校验）单独放宽。
const TIMEOUT_MS = 60_000;
const LONG_TIMEOUT_MS = 300_000;

/** 解析错误响应体（P1-16：后端 53 处收敛完毕，主路径是对象形）。
 *
 *  Role: 把非 2xx 响应转成 ApiError 的 message 与结构化附件（errors/warnings），
 *        全站唯一的错误 detail 解析真值。
 *  Callers: request() 主管道、uploadStl()、getYaml()。
 *
 *  主路径：detail = {message, errors[], warnings[]} 对象形（导入校验等
 *  结构化错误）。字符串形只是尚未收敛的老端点的兜底 —— 见到应推动后端
 *  升级，不要在这里再养一套解析。
 */
async function readErrorDetail(res: Response): Promise<{
  detail: string;
  payload?: { errors?: string[]; warnings?: string[] };
}> {
  let detail = `${res.status} ${res.statusText}`;
  let payload: { errors?: string[]; warnings?: string[] } | undefined;
  try {
    const d = (await res.json())?.detail;
    if (typeof d === "string") {
      detail = d;
    } else if (d && typeof d === "object") {
      const o = d as { message?: string; errors?: string[]; warnings?: string[] };
      payload = { errors: o.errors, warnings: o.warnings };
      detail = o.message ?? JSON.stringify(d);
      if (o.errors?.length) detail += `\n· ${o.errors.join("\n· ")}`;
    }
  } catch {
    /* keep default */
  }
  return { detail, payload };
}

async function request<T>(path: string, init?: RequestInit, timeoutMs = TIMEOUT_MS): Promise<T> {
  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), timeoutMs);
  let res: Response;
  try {
    res = await fetch(`${BASE}${path}`, {
      // 语言随每个请求带上：后端据此返回对应语言的文档（/api/docs/*）。
      // 同源（dev 走 vite proxy、prod 由后端托管 dist），不会触发 CORS 预检。
      headers: { "Content-Type": "application/json", "X-Console-Lang": getLang() },
      ...init,
      signal: ctrl.signal,
    });
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    throw new ApiError(
      ctrl.signal.aborted
        ? t("请求超时（{s}s）：{path}", { s: String(Math.round(timeoutMs / 1000)), path })
        : t("无法连接后端（服务未启动或已退出）：{msg}", { msg }),
      ctrl.signal.aborted ? 408 : 0,
    );
  } finally {
    clearTimeout(timer);
  }
  if (!res.ok) {
    const { detail, payload } = await readErrorDetail(res);
    throw new ApiError(detail, res.status, payload);
  }
  return res.json() as Promise<T>;
}

/** 带结构化附件的错误：导入对话框据此渲染 errors / warnings 列表。 */
export class ApiError extends Error {
  status: number;
  payload?: { errors?: string[]; warnings?: string[] };
  constructor(message: string, status: number, payload?: { errors?: string[]; warnings?: string[] }) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.payload = payload;
  }
}

export const isApiError = (e: unknown): e is ApiError => e instanceof ApiError;

export const api = {
  health: () => request<{ ok: boolean; solver: { available: boolean; error?: string } }>("/health"),
  systemInfo: (refresh = false) =>
    request<{
      host: string;
      platform: string;
      cpu: { name: string; cores: number | null };
      memory_total_mb: number | null;
      gpus: { index: number; name: string; memory_total_mb: number | null; utilization_pct: number | null }[];
      gpu_count: number;
      accelerator: boolean;
      taichi_installed: boolean;
      detector: string;
    }>(`/system/info${refresh ? "?refresh=true" : ""}`),

  // cases
  listCases: () => request<CaseSummary[]>("/cases"),
  createCase: (payload: CaseCreateRequest) =>
    request<CaseSummary>("/cases", { method: "POST", body: JSON.stringify(payload) }),
  /** dir_removed=false：索引条目已删但磁盘目录残留（被宿主安全删除守卫拦截）。 */
  deleteCase: (id: string) =>
    request<{ deleted: string; dir_removed?: boolean }>(`/cases/${id}`, { method: "DELETE" }),
  renameCase: (id: string, name: string) =>
    request<CaseSummary>(`/cases/${id}/rename`, { method: "POST", body: JSON.stringify({ name }) }),
  workspaces: () =>
    request<{
      active: string;
      workspaces: { path: string; name: string; cases: number; active: boolean; case_items: { id: string; name: string; dimension: number }[] }[];
    }>("/system/workspaces"),
  browseDirs: (path?: string) =>
    request<{
      path: string;
      parent: string | null;
      dirs: { name: string; path: string }[];
      home: string;
    }>(`/system/workspaces/browse${path ? `?path=${encodeURIComponent(path)}` : ""}`),
  switchWorkspace: (path: string) =>
    request<{ active: string }>("/system/workspaces/switch", {
      method: "POST",
      body: JSON.stringify({ path }),
    }),
  addWorkspace: (path: string) =>
    request<{ active: string }>("/system/workspaces/add", {
      method: "POST",
      body: JSON.stringify({ path }),
    }),
  removeWorkspace: (path: string) =>
    request<{ active: string }>("/system/workspaces/remove", {
      method: "POST",
      body: JSON.stringify({ path }),
    }),
  getConfig: (id: string) => request<Record<string, unknown>>(`/cases/${id}/config`),
  patchConfig: (id: string, config: Record<string, unknown>) =>
    request<{ yaml: string }>(`/cases/${id}/config`, {
      method: "PATCH",
      body: JSON.stringify({ config }),
    }),
  getCaseForm: (id: string) => request<Partial<CaseCreateRequest>>(`/cases/${id}/form`),
  rebuildCase: (id: string, payload: CaseCreateRequest) =>
    request<CaseSummary>(`/cases/${id}/rebuild`, { method: "POST", body: JSON.stringify(payload) }),
  /** 导出算例已存盘的 YAML 原文（text/plain，不走 request 管道：它解析 JSON）。
   *  超时 + res.ok 检查 + 失败抛 ApiError —— 旧实现是裸 fetch，把错误 body
   *  （可能是 HTML/JSON）当 YAML 返回，调用方只查非空，可能把错误体存成
   *  .yaml 文件（P2-10）。保持 Promise<string> 签名不变。 */
  getYaml: async (id: string): Promise<string> => {
    const ctrl = new AbortController();
    const timer = setTimeout(() => ctrl.abort(), TIMEOUT_MS);
    let res: Response;
    try {
      res = await fetch(`${BASE}/cases/${id}/yaml`, { signal: ctrl.signal });
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      throw new ApiError(
        ctrl.signal.aborted
          ? t("请求超时（{s}s）：{path}", { s: String(Math.round(TIMEOUT_MS / 1000)), path: `/cases/${id}/yaml` })
          : t("无法连接后端（服务未启动或已退出）：{msg}", { msg }),
        ctrl.signal.aborted ? 408 : 0,
      );
    } finally {
      clearTimeout(timer);
    }
    if (!res.ok) {
      const { detail, payload } = await readErrorDetail(res);
      throw new ApiError(detail, res.status, payload);
    }
    return res.text();
  },
  /** 只读解析：不落盘，用于导入前的预览与校验。 */
  parseYaml: (yaml: string) =>
    request<import("./types").CaseParseResult>("/cases/parse", {
      method: "POST",
      body: JSON.stringify({ yaml }),
    }),
  /** 导入原始 YAML 文本为新算例。skipValidation=true 时只解析落盘、跳过往返校验；
   *  overwrite=true 时命中同名已有算例就地覆盖（沿用其 id，不新建副本）。 */
  importYaml: (
    yaml: string,
    opts: { name?: string | null; skipValidation?: boolean; overwrite?: boolean } = {},
  ) =>
    request<CaseImportResult>("/cases/import", {
      method: "POST",
      body: JSON.stringify({
        yaml,
        name: opts.name || null,
        skip_validation: !!opts.skipValidation,
        overwrite: !!opts.overwrite,
      }),
    }),
  previewYaml: (payload: CaseCreateRequest) =>
    request<{ yaml: string }>("/cases/preview", { method: "POST", body: JSON.stringify(payload) }),
  validateConfig: (config: Record<string, unknown>) =>
    request<{ ok: boolean; errors: string[]; warnings: string[] }>("/cases/validate", {
      method: "POST",
      body: JSON.stringify({ config }),
    }),

  // runs
  /** case_id 只走路径参数（P1-14）：后端已从 RunRequest 删除 body 里的该字段，
   *  旧实现两处同传属于「两个来源可不一致且不报错」的契约冗余。 */
  startRun: (caseId: string, mode = "production") =>
    request<RunSummary>(`/runs/${caseId}`, {
      method: "POST",
      body: JSON.stringify({ mode }),
    }),
  stopRun: (runId: string) =>
    request<{ stopped: string }>(`/runs/${runId}/stop`, { method: "POST" }),
  listRuns: () => request<RunSummary[]>("/runs"),
  getRun: (runId: string) =>
    request<{ run: RunSummary; progress: import("./types").RunProgress; logs: import("./types").LogLine[] }>(
      `/runs/${runId}`,
    ),

  // AOT 工件（编译变体 → workspace/cases/<id>/aot/，manifest 指纹可校验）
  exportAot: (caseId: string, arch?: string) =>
    request<RunSummary>(`/runs/${caseId}/aot`, {
      method: "POST",
      body: JSON.stringify(arch ? { arch } : {}),
    }),
  aotStatus: (caseId: string) =>
    request<import("./types").AotStatus>(`/runs/${caseId}/aot`),
  aotCheck: (caseId: string) =>
    request<import("./types").AotCheckResult>(`/runs/${caseId}/aot/check`, { method: "POST" }, LONG_TIMEOUT_MS),

  // fields / post-processing
  fieldCatalogue: (caseId?: string) =>
    request<FieldDescriptor[]>(`/fields/catalogue${caseId ? `?case_id=${caseId}` : ""}`),
  frames: (caseId: string) =>
    request<{ frames: FrameInfo[]; pvd?: string | null }>(`/fields/${caseId}/frames`),
  slice: (caseId: string, params: { field: string; axis: string; pos: number; step?: number; normal?: string }) => {
    const q = new URLSearchParams({
      field: params.field,
      axis: params.axis,
      // 全精度传输（P2-22）：旧实现 toFixed(4) 把位置精度静默锁在 1e-4，
      // 细调切片时请求与界面显示对不上。服务端 float() 可直接解析。
      pos: String(params.pos),
    });
    if (params.step != null) q.set("step", String(params.step));
    if (params.normal) q.set("normal", params.normal);
    return request<import("./types").SliceResponse>(`/fields/${caseId}/slice?${q}`, undefined, LONG_TIMEOUT_MS);
  },
  overlay: (caseId: string, params: { field: string; axis: string; pos: number; step?: number; kind?: string; normal?: string }) => {
    const q = new URLSearchParams({
      field: params.field,
      axis: params.axis,
      // 全精度传输（P2-22）：同 slice，见上方说明
      pos: String(params.pos),
    });
    if (params.step != null) q.set("step", String(params.step));
    if (params.kind) q.set("kind", params.kind);
    if (params.normal) q.set("normal", params.normal);
    return request<import("./types").OverlayData>(`/fields/${caseId}/overlay?${q}`, undefined, LONG_TIMEOUT_MS);
  },
  sampling: (caseId: string) =>
    request<{ series: import("./types").SamplingSeries[] }>(`/fields/${caseId}/sampling`),
  samplingRawUrl: (caseId: string, file: string) =>
    `${BASE}/fields/${caseId}/sampling/raw?file=${encodeURIComponent(file)}`,
  caseStats: (caseId: string) =>
    request<{ available: boolean; rho?: number; vmax?: number; tmax?: number; mlups?: number; percent?: number }>(
      `/fields/${caseId}/stats`,
    ),
  colormap: (name: string) => request<{ name: string; stops: string[] }>(`/fields/x/colormap?name=${name}`),

  // geometry
  uploadStl: async (file: File): Promise<StlUploadResponse> => {
    const fd = new FormData();
    fd.append("file", file);
    const ctrl = new AbortController();
    const timer = setTimeout(() => ctrl.abort(), LONG_TIMEOUT_MS);
    let res: Response;
    try {
      res = await fetch(`${BASE}/geometry/stl`, { method: "POST", body: fd, signal: ctrl.signal });
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      throw new ApiError(
        ctrl.signal.aborted
          ? t("上传超时（{s}s）", { s: String(Math.round(LONG_TIMEOUT_MS / 1000)) })
          : t("无法连接后端（服务未启动或已退出）：{msg}", { msg }),
        ctrl.signal.aborted ? 408 : 0,
      );
    } finally {
      clearTimeout(timer);
    }
    if (!res.ok) {
      const { detail, payload } = await readErrorDetail(res);
      throw new ApiError(detail, res.status, payload);
    }
    return res.json() as Promise<StlUploadResponse>;
  },
  geometryPreview: (payload: {
    dim: number;
    nx: number;
    ny: number;
    nz: number;
    dx: number;
    geometry: Record<string, Record<string, unknown>>;
    assembly?: AssemblyStep[];
  }) =>
    request<GeometryPreviewResponse>("/geometry/preview", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  geometryMask: (payload: {
    dim: number;
    nx: number;
    ny: number;
    nz: number;
    dx: number;
    geometry: Record<string, Record<string, unknown>>;
    solid: Record<string, Record<string, unknown>>;
    plane_z?: number | null;
  }) => request<{
    width: number;
    height: number;
    png: string;
    uniform_z: boolean;
    z_index: number;
    fluid: number;
    solid: number;
    porous: number;
  }>("/geometry/mask", {
    method: "POST",
    body: JSON.stringify(payload),
  }, LONG_TIMEOUT_MS),

  // docs — in-app user guide backed by docs/ (+ repo-root namespace)
  docTree: () => request<DocNode[]>("/docs/tree"),
  docPage: (id: string) => request<DocPage>(`/docs/page/${id}`),
  docSearch: (q: string) =>
    request<{ query: string; results: { id: string; title: string; snippet: string }[] }>(
      `/docs/search?q=${encodeURIComponent(q)}`,
    ),
  /** 可到达的全部 doc id（docs/ + `repo/` 命名空间）—— 判定正文内链可达性 */
  docPageIds: () => request<string[]>("/docs/page-ids"),
  docSectionMap: () => request<Record<string, string>>("/docs/section-map"),
};

export interface RunSocket {
  /** 当前（或最后一次）套接字实例 */
  readonly ws: WebSocket | null;
  /** 停止并禁止后续重连（组件卸载 / 切换运行时调用） */
  close(): void;
}

/** 重连退避（ms）：1s → 2s → 5s → 10s 封顶。 */
const WS_BACKOFF = [1000, 2000, 5000, 10000];
/** 终态：后端对终态 run 发完 snapshot 就收流，重连没有意义还会打成死循环。 */
const WS_TERMINAL = new Set(["finished", "failed", "killed"]);
const WS_MAX_ATTEMPTS = 10;

/** Live run stream: snapshot → log/progress/status events，带自动重连。
 *
 *  onConnection 让调用方区分「套接字断了」与「求解器没有新进展」：旧实现
 *  只挂 onmessage，掉线时监控页停在最后一条进度上不动，看起来像在算。
 *
 *  为什么还要自动重连：只上报"已断开"是不够的 —— 断网 10 秒恢复后页面会
 *  永远停在最后一条进度上，除非用户手动刷新。后端 `run_manager.stream()`
 *  每次连接都先发 snapshot（含最近 400 行日志 + 进度），所以重连可以无缝续上。
 *  终态运行不再重连：否则后端发完 snapshot 立刻收流，会变成 10s 一次的死循环。
 */
export function openRunSocket(
  runId: string,
  onMessage: (msg: import("./types").WsMessage) => void,
  onConnection?: (state: "open" | "closed" | "error") => void,
): RunSocket {
  const proto = location.protocol === "https:" ? "wss" : "ws";
  const url = `${proto}://${location.host}${BASE}/runs/${runId}/ws`;
  let stopped = false;
  let attempt = 0;
  let terminal = false;
  let timer: number | null = null;
  let current: WebSocket | null = null;

  const connect = () => {
    if (stopped || terminal) return;
    const ws = new WebSocket(url);
    current = ws;
    ws.onopen = () => {
      attempt = 0;
      onConnection?.("open");
    };
    ws.onmessage = (ev) => {
      try {
        const msg = JSON.parse(ev.data) as import("./types").WsMessage;
        // 终态判定必须在重连之前：收到终态后停止，避免"发完快照即断"的循环
        if (msg.type === "status") {
          const st = (msg.data as { status?: string } | undefined)?.status;
          if (st && WS_TERMINAL.has(st)) terminal = true;
        }
        onMessage(msg);
      } catch {
        /* ignore malformed frames */
      }
    };
    ws.onerror = () => onConnection?.("error");
    ws.onclose = () => {
      onConnection?.("closed");
      if (stopped || terminal) return;
      if (attempt >= WS_MAX_ATTEMPTS) return;
      const delay = WS_BACKOFF[Math.min(attempt, WS_BACKOFF.length - 1)];
      attempt += 1;
      timer = window.setTimeout(connect, delay);
    };
  };

  connect();

  return {
    get ws() {
      return current;
    },
    close() {
      stopped = true;
      if (timer !== null) window.clearTimeout(timer);
      current?.close();
    },
  };
}
