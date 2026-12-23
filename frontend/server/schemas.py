"""Pydantic models shared by the HTTP and WebSocket layers.

These mirror the YAML sections documented in ``docs/config/*.md`` one-to-one,
so the Setup view can be generated from the same vocabulary the solver reads.
"""
from __future__ import annotations

from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

# 网格/时间步的入参范围：非正值会让 build_case 生成求解器跑不了的 YAML
# （DX=0 → 除零；nx=0 → 空网格），在接口层拒绝比让子进程崩了再回来更省。
# 单维上限与几何预览的字节级守卫（services/geometry.preview_memory_estimate，
# 256MB 预算）对齐：1100 万格 × 8B × 3 ≈ 264MB 已是单请求危险量级，真实
# 算例的单维远小于此（千级），这里不收紧到「够用」而只挡住荒谬值。
_CELL_MAX = 11_000_000

# 算例名会被求解器拼进输出路径与采样 CSV 名（``{name}_{type}.csv``）和 PVD
# 集合名，所以路径分隔符与控制字符必须挡在门口——名字里的 ``/`` 过去能一路
# 走到子进程里，报错点落在别人的文件系统上。
_NAME_MAX = 120
_NAME_BANNED = set('/\\<>:"|?*') | {chr(c) for c in range(0x20)} | {chr(0x7F)}

# 求解器配置的**记录型**（record）字段词汇表。这些字段在 YAML 里是
# ``{"type": ...}`` 结构而不是标量，控制台必须原样透传——压平成标量会让
# 落盘写成嵌套字典（见 bridge._echo_viscosity 的注释）。词汇表与
# ``src/LBM/config/_case_factory.py`` 的守卫保持一致；这里再挡一道，是为了
# 让非法值变成 422 而不是一份能过校验、跑起来才炸的 YAML。
_VISCOSITY_TYPES = ("constant", "sutherland", "mixture")
_FLUID_CONDUCTIVITY_TYPES = ("constant", "polynomial", "mixture", "eucken")
_EOS_TYPES = ("compressible", "incompressible", "vanderwaals")
_RADIATION_TYPES = ("mean_temp", "ramp", "rosseland", "none")


def _check_name(value: str) -> str:
    name = (value or "").strip()
    if not name:
        raise ValueError("名称不能为空")
    if len(name) > _NAME_MAX:
        raise ValueError(f"名称不能超过 {_NAME_MAX} 个字符")
    bad = sorted({c for c in name if c in _NAME_BANNED})
    if bad:
        raise ValueError("名称不能包含路径分隔符或控制字符：" + " ".join(repr(c) for c in bad))
    return name


# ────────────────────────────────────────────────────────────────
# Enums — kept in sync with docs/config/*.md and src/LBM/util/flag.py
# ────────────────────────────────────────────────────────────────
class Dimension(int, Enum):
    d2 = 2
    d3 = 3


class Arch(str, Enum):
    cpu = "cpu"
    gpu = "gpu"
    cuda = "cuda"
    vulkan = "vulkan"


class Streaming(str, Enum):
    ab = "ab"
    aa = "aa"
    slbm = "slbm"


class Collision(str, Enum):
    bgk = "bgk"
    mrt = "mrt"


class GeometryType(str, Enum):
    sphere = "sphere"
    cylinder = "cylinder"
    box = "box"
    cone = "cone"
    stl = "stl"


class FlowBCType(str, Enum):
    inlet = "inlet"
    outlet = "outlet"
    wall = "wall"
    inlet_flowrate = "inlet_flowrate"
    outlet_convective = "outlet_convective"
    symmetric = "symmetric"


class ThermalBCType(str, Enum):
    fixedValue = "fixedValue"
    zeroGradient = "zeroGradient"
    periodic = "periodic"
    ramp = "ramp"


class RunStatus(str, Enum):
    idle = "idle"
    starting = "starting"
    running = "running"
    paused = "paused"
    finished = "finished"
    failed = "failed"
    killed = "killed"


# ────────────────────────────────────────────────────────────────
# Case / config
# ────────────────────────────────────────────────────────────────
class CaseSummary(BaseModel):
    id: str
    name: str
    dimension: int
    arch: str
    streaming: str
    collision: str
    steps: int
    created_at: str
    updated_at: str
    config_path: str
    status: RunStatus = RunStatus.idle
    """轴对称求解器标记（basic.axisym）：列表页用于「2D AX」徽标。"""
    axisym: bool = False


class CaseCreateRequest(BaseModel):
    """Payload emitted by the Setup view. Maps onto ``_case_factory.build_case``."""

    name: str = "case"
    dim: int = Field(3, ge=2, le=3)
    axisym: bool = False
    # 运行模式：transient=跑满总步数；steady=稳态收敛检测（容差内提前停止）
    run_mode: str = "transient"
    ss_check_interval: float = 0.1   # 收敛检查间隔（物理秒）
    ss_vel_tol: float = 1e-6         # 速度容差（LU，|Δu_max| 相邻检查间）
    ss_temp_tol: float = 0.01        # 温度容差（K）
    # 旧版全局反选开关（在 solid 序列末尾追加 invert）；新 UI 用 assembly 表达
    # 任意位置的 invert 操作，此字段仅为兼容旧保存的算例保留。
    invert_solid: bool = False
    nx: int = Field(32, ge=1, le=_CELL_MAX)
    ny: int = Field(32, ge=1, le=_CELL_MAX)
    nz: int = Field(32, ge=1, le=_CELL_MAX)
    dx: float = Field(5e-4, gt=0)
    dt: float = Field(1e-3, gt=0)
    arch: str = "cpu"
    streaming: Streaming = Streaming.ab
    collision: Collision = Collision.bgk
    # 黏度在 YAML 里是**记录**：``{"type": "constant", "value": nu}`` /
    # ``{"type": "sutherland", "As": ..., "Ts": ...}`` / ``{"type": "mixture"}``。
    # 只收 float 的话，sutherland 算例在「打开 → 保存」这一趟里会被静默改回
    # constant；收下整个记录再原样透传，往返才是幂等的。
    viscosity: float | dict[str, Any] = 1e-5
    # ── 以下 5 个键是 build_case 在 2026-10 之后新增/改名的能力 ──────────
    # ``_config_to_kwargs`` 会把它们从 YAML 反向读出来，但 pydantic 若不声明，
    # ``model_dump()`` 就在往返路上把值丢了（model_dump 只吐声明过的字段）。
    eos: str | None = None                        # compressible | incompressible | vanderwaals
    pressure_evolution: bool | None = None        # ax 专有：显式 p / rho_g 台账
    pressure_source_momentum: bool | None = None  # 仅在 pressure_evolution 打开时有意义
    fluid_capacity_volumetric: bool | None = None # 气相体积热容口径（孔隙体积 vs 整格）
    fluid_conductivity: dict[str, Any] | None = None  # eucken 仅 ax
    radiation_properties: dict[str, Any] | None = None  # mean_temp | ramp | rosseland | none
    steps: int = Field(1000, ge=0)
    temperature: bool = False
    chemistry: bool = False
    porous_media: bool = False
    radiation: bool = False
    bc: dict[str, str] = Field(default_factory=dict)
    # 按面的边界数值：face -> {"velocity": [vx,vy,vz] (物理 m/s)} 或
    # {"rho": float (LU，弱可压下 Δp = (ρ−1)/3)}。bridge 写 YAML 时换算。
    bc_values: dict[str, dict[str, Any]] = Field(default_factory=dict)
    inlet_velocity: list[float] = Field(default_factory=lambda: [0.1, 0.0, 0.0])
    body_force: list[float] | None = None
    initial_velocity: list[float] | None = None
    geometry: dict[str, dict[str, Any]] = Field(default_factory=dict)
    # 装配序列：solid 条目的施加顺序，可交错插入全局反选操作。
    # 步骤形如 {"kind": "zone", "key": "cylinder1"} 或 {"kind": "invert"}。
    # 缺省时按 geometry 字典顺序展开（全部为 zone 步骤）。
    assembly: list[dict[str, Any]] = Field(default_factory=list)
    # ── 轴对称（LBM_ax）专有：仅 dim=2 + axisym=true 时写 YAML，其余维度忽略 ──
    # 已删除键（2026-11）：`basic.flowFormat` 不再是配置键 —— LBM_ax 只有
    # strict 变换 Guo2009 一个流格式。字段保留只为让旧载荷**响亮失败**：
    # bridge 见到非空值即 BuildError → 422 并说明删除；pydantic 若静默丢掉
    # 未知字段，旧客户端会以为自己仍在选格式（R16）。
    flow_format: str | None = None
    # 轴闭合补偿开关（求解器默认 OFF，thick_particle_ax 生产配方开启）
    drag_seed_compensation: bool = False
    wall_mass_projection: bool = False

    @field_validator("name")
    @classmethod
    def _valid_name(cls, v: str) -> str:
        return _check_name(v)

    @field_validator("viscosity")
    @classmethod
    def _valid_viscosity(cls, v: Any) -> Any:
        """标量必须为正；记录必须落在求解器词汇表里。

        记录形态下 ``value`` 必须是数字——整块记录被当成 value 传进来正是
        「回写即毒化配置」的成因：嵌套字典能过控制台与求解器两个校验器，
        要等 ``set_viscosity(dict)`` 在运行时才炸。
        """
        if isinstance(v, dict):
            vtype = str(v.get("type", "constant")).lower()
            if vtype not in _VISCOSITY_TYPES:
                raise ValueError(
                    f"viscosity.type 必须是 {_VISCOSITY_TYPES} 之一，实际是 {vtype!r}"
                )
            if vtype == "constant" and not isinstance(v.get("value"), (int, float)):
                raise ValueError(
                    f"viscosity.value 必须是数字，实际是 {v.get('value')!r}"
                )
            if vtype == "sutherland" and (v.get("As") is None or v.get("Ts") is None):
                raise ValueError("viscosity.type=sutherland 需要同时给出 As 与 Ts")
            return v
        if isinstance(v, bool) or not isinstance(v, (int, float)) or v <= 0:
            raise ValueError(f"viscosity 必须是正数，实际是 {v!r}")
        return v

    @field_validator("eos")
    @classmethod
    def _valid_eos(cls, v: str | None) -> str | None:
        if v is None:
            return v
        eos = str(v).strip().lower()
        if eos not in _EOS_TYPES:
            raise ValueError(
                f"eos 必须是 {_EOS_TYPES} 之一，实际是 {v!r}"
                "（ideal_gas 已于 2026-10-20 改名为 compressible）"
            )
        return eos

    @field_validator("pressure_source_momentum")
    @classmethod
    def _valid_pressure_momentum(cls, v: bool | None, info: Any) -> bool | None:
        """子键只在总开关打开时才有意义——与 build_case 的护栏同一口径。"""
        if v is not None and not info.data.get("pressure_evolution"):
            raise ValueError(
                "pressure_source_momentum 需要同时打开 pressure_evolution，"
                "否则这个子键没有任何作用、会被静默忽略"
            )
        return v

    @field_validator("fluid_conductivity")
    @classmethod
    def _valid_fluid_conductivity(cls, v: Any) -> Any:
        if v is None:
            return v
        if not isinstance(v, dict):
            raise ValueError(f"fluid_conductivity 必须是对象，实际是 {v!r}")
        ctype = str(v.get("type", "constant")).lower()
        if ctype not in _FLUID_CONDUCTIVITY_TYPES:
            raise ValueError(
                f"fluid_conductivity.type 必须是 {_FLUID_CONDUCTIVITY_TYPES} 之一，"
                f"实际是 {ctype!r}"
            )
        if ctype == "constant" and not isinstance(v.get("value"), (int, float)):
            raise ValueError(
                f"fluid_conductivity.value 必须是数字，实际是 {v.get('value')!r}"
            )
        return v

    @field_validator("radiation_properties")
    @classmethod
    def _valid_radiation_properties(cls, v: Any) -> Any:
        if v is None:
            return v
        if not isinstance(v, dict):
            raise ValueError(f"radiation_properties 必须是对象，实际是 {v!r}")
        rtype = str(v.get("type", "mean_temp")).lower()
        if rtype not in _RADIATION_TYPES:
            raise ValueError(
                f"radiation_properties.type 必须是 {_RADIATION_TYPES} 之一，"
                f"实际是 {rtype!r}"
            )
        return v


class CasePatchRequest(BaseModel):
    """Free-form YAML patch — escape hatch for fields the UI does not expose."""

    config: dict[str, Any]


class CaseRenameRequest(BaseModel):
    name: str

    @field_validator("name")
    @classmethod
    def _valid_name(cls, v: str) -> str:
        return _check_name(v)


# YAML 文本上限：解析器对任意深度/规模的结构都会吃内存（实测 400 层嵌套把
# /cases/parse 打成 500）。5 MB 远超任何真实算例配置（仓内最大 ~60 KB）。
_YAML_MAX_CHARS = 5_000_000


def _check_yaml_text(value: str) -> str:
    if len(value) > _YAML_MAX_CHARS:
        raise ValueError(f"YAML 文本超过 {_YAML_MAX_CHARS} 字符上限")
    if "\x00" in value:
        raise ValueError("YAML 文本含 NUL 字节")
    return value


class CaseImportRequest(BaseModel):
    """Raw YAML text → new case. Backs the Setup view's import dialog.

    ``name`` 可选覆盖 ``basic.name``；``skip_validation`` 只解析落盘、跳过
    build_case 往返校验（求解器离线时用户明确要求的兜底路径）。
    """

    yaml: str
    name: str | None = None
    skip_validation: bool = False
    """工作区内已有同名算例时：False（默认）= 新建并自动加后缀；
    True = 覆盖那个已有算例（沿用其 id，不产生副本）。"""
    overwrite: bool = False

    @field_validator("yaml")
    @classmethod
    def _valid_yaml(cls, v: str) -> str:
        return _check_yaml_text(v)

    @field_validator("name")
    @classmethod
    def _valid_name(cls, v: str | None) -> str | None:
        return v if v is None else _check_name(v)


class CaseParseRequest(BaseModel):
    """只读解析：不落盘，供导入对话框展示「即将导入什么」。"""

    yaml: str

    @field_validator("yaml")
    @classmethod
    def _valid_yaml(cls, v: str) -> str:
        return _check_yaml_text(v)


class CaseParseResponse(BaseModel):
    ok: bool
    config: dict[str, Any] | None = None
    """人类可读摘要（名称/维度/网格/步数/模块/几何体数），键见 bridge.summarise_config。"""
    summary: dict[str, Any] = Field(default_factory=dict)
    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class CaseImportResponse(BaseModel):
    case: CaseSummary
    """归一化回写后的 YAML（求解器 write_case 可能重排/补默认值）。"""
    yaml: str
    warnings: list[str] = Field(default_factory=list)
    """导入名与工作区已有算例撞车时自动加后缀，前端据此提示。"""
    renamed: bool = False
    """overwrite=True 且命中同名算例、已就地覆盖时为 true（此时 renamed 恒为 false）。"""
    overwritten: bool = False


class ValidateResponse(BaseModel):
    ok: bool
    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    normalised: dict[str, Any] | None = None


class YamlPreview(BaseModel):
    yaml: str


# ────────────────────────────────────────────────────────────────
# Runs
# ────────────────────────────────────────────────────────────────
class RunRequest(BaseModel):
    """启动仿真的请求体。case_id 只来自路径参数（P1-14，2026-10-24）：

    旧 schema 在这里也声明了必填 ``case_id``，而 body 里的值被
    ``_resolve`` 静默忽略（路径参数才是真值）——两个来源可以不一致且
    不报错。前端 ``lib/api.ts`` 目前仍同时传两处，删字段后旧请求体里的
    多余 ``case_id`` 被 pydantic 默认忽略（不 422），主代理同步前端。
    """

    mode: str = "production"  # production | verify
    restart: str | None = None
    slbm: bool = False
    verbose: int = 1
    # kind = "aot"：AOT 工件导出（CLI --export-aot，构建 2 编译步后退出），
    # 不是仿真运行——运行列表可区分显示，算例状态不被改写。
    kind: str = "simulation"
    # AOT 工件的平台 arch（CPU/GPU 工件不通用）：经 CLI --arch 运行时覆盖，
    # 算例 config 不改。None = 用 config 的 basic.arch。
    # 白名单与 src/cli.py 的 click.Choice(['cpu', 'gpu', 'vulkan', 'cuda'])
    # 对齐（P2-19）：旧实现是裸 dict body，arch 未经校验直达 argv。
    arch: Literal["cpu", "gpu", "vulkan", "cuda"] | None = None


class AotExportRequest(BaseModel):
    """POST /runs/{case_id}/aot 的请求体（P2-19）。

    旧签名是 ``dict | None``：``arch`` 未经校验直达子进程 argv，click
    Choice 是唯一护栏（且它在子进程里才炸）。白名单与 ``src/cli.py``
    的 ``--arch`` Choice 逐字对齐；缺失 arch = None（用 config 的
    basic.arch），不是猜默认值。
    """

    arch: Literal["cpu", "gpu", "vulkan", "cuda"] | None = None


class RunProgress(BaseModel):
    # Defaults so a RunProgress can be constructed before a run_id exists
    # (Run.progress uses it as a dataclass default_factory).
    run_id: str = ""
    status: RunStatus = RunStatus.idle
    step: int = 0
    total_steps: int = 0
    sim_time: float = 0.0
    end_time: float = 0.0
    percent: float = 0.0
    mlups: float = 0.0
    step_ms: float = 0.0
    compile_s: float | None = None
    # 稳态模式：最近一次收敛检查的增量（收敛曲线数据）
    du: float | None = None
    dT: float | None = None
    # 稳态运行模式（预计结束时间显示为「最晚」）
    steady: bool = False
    phase: str = ""
    phase_since: float | None = None  # epoch 秒：当前阶段开始时刻（前端实时跳动用）
    eta_s: float | None = None
    rho: float | None = None
    vmax: float | None = None
    tmax: float | None = None
    # 诊断量里出现过 NaN/Inf：HTTP 响应无法承载非有限浮点（starlette 的
    # JSONResponse 用 allow_nan=False），故这些值统一置 None 由本标志转达，
    # 监控页据此报「异常」而不是收到一个 500。
    nonfinite: bool = False
    message: str | None = None


class LogLine(BaseModel):
    ts: str
    level: str  # INFO | WARN | ERROR | DEBUG
    text: str


class RunSummary(BaseModel):
    run_id: str
    case_id: str
    status: RunStatus
    started_at: str | None = None
    finished_at: str | None = None
    config_path: str
    output_dir: str | None = None
    exit_code: int | None = None
    # simulation = 仿真运行；aot = AOT 工件导出（构建动作，不改算例状态）
    kind: str = "simulation"


# ────────────────────────────────────────────────────────────────
# Post-processing
# ────────────────────────────────────────────────────────────────
class FieldDescriptor(BaseModel):
    key: str
    label: str
    group: str
    unit: str = ""
    enabled: bool = True


class FrameInfo(BaseModel):
    step: int
    time: float
    file: str


class TimeSeriesResponse(BaseModel):
    frames: list[FrameInfo]
    pvd: str | None = None


class SliceExtent(BaseModel):
    """Physical coordinate ranges of the two in-plane axes (horizontal, vertical)."""

    labels: list[str] = Field(default_factory=list)
    min: list[float] = Field(default_factory=list)
    max: list[float] = Field(default_factory=list)


class SliceResponse(BaseModel):
    """One 2D slice, base64-encoded little-endian float32, row-major.

    Row 0 is the *top* of the image; the server flips the vertical axis so
    low physical coordinates render at the canvas bottom.
    """

    field: str
    axis: str
    index: int
    pos: float
    step: int
    time: float
    width: int
    height: int
    unit: str
    data: str
    range: list[float]
    dims: list[int]
    extent: SliceExtent


# ────────────────────────────────────────────────────────────────
# Geometry / STL
# ────────────────────────────────────────────────────────────────
class StlUploadResponse(BaseModel):
    id: str
    filename: str
    path: str
    triangles: int
    bounds: dict[str, list[float]]
    size_bytes: int


class GeometryPreviewRequest(BaseModel):
    dim: int = Field(3, ge=2, le=3)
    nx: int = Field(32, ge=1, le=_CELL_MAX)
    ny: int = Field(32, ge=1, le=_CELL_MAX)
    nz: int = Field(32, ge=1, le=_CELL_MAX)
    dx: float = Field(1e-3, gt=0)
    geometry: dict[str, dict[str, Any]] = Field(default_factory=dict)
    # 与 CaseCreateRequest.assembly 同构；含 invert 步骤时预览统计随之翻转
    assembly: list[dict[str, Any]] = Field(default_factory=list)


class GeometryMaskRequest(BaseModel):
    """解析后的流体/固体/多孔归属掩码请求（采样页域图）。"""

    dim: int = Field(2, ge=2, le=3)
    nx: int = Field(32, ge=1, le=_CELL_MAX)
    ny: int = Field(32, ge=1, le=_CELL_MAX)
    nz: int = Field(1, ge=1, le=_CELL_MAX)
    dx: float = Field(1e-3, gt=0)
    geometry: dict[str, dict[str, Any]] = Field(default_factory=dict)
    # YAML initialCondition.solid（保序），装配层级在此解析为三相
    solid: dict[str, dict[str, Any]] = Field(default_factory=dict)
    # 3D 时取该 z 坐标（米）的切片；None 取中面
    plane_z: float | None = None


class GeometryPreviewResponse(BaseModel):
    total: int
    fluid: int
    solid: int
    solid_ratio: float
    quality: float


# ────────────────────────────────────────────────────────────────
# Docs (in-app User Guide)
# ────────────────────────────────────────────────────────────────
class DocNode(BaseModel):
    id: str          # "config/basic"
    title: str       # "1. basic — 配置参考"
    path: str        # "docs/config/basic.md"
    group: str       # "config" | "api" | "dev" | "root"
    children: list["DocNode"] = Field(default_factory=list)


DocNode.model_rebuild()


class DocPage(BaseModel):
    id: str
    title: str
    path: str
    markdown: str
    toc: list[dict[str, str]] = Field(default_factory=list)
    prev: str | None = None
    next: str | None = None
    # 实际提供的语言 / 请求的语言：不相等时前端提示「本文暂无译文」，
    # 而不是静默把别的语言端上来（见 services/doc_index 模块 docstring）。
    # lang=None 表示该目录命名混杂、不宣称主版本语言（如 docs/archive/），
    # 此时不提示。
    lang: str | None = None
    requested_lang: str = "zh"

