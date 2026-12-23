"""统一 SNode 布局辅助 — 2D/3D 宏量场与分布函数共用。

稠密 ``dense`` 覆盖逻辑域 (nx, ny[, nz])；稀疏 ``pointer``(块索引)+``dense``(块内)，
只有被写入的块才分配。宏量场与 3D 分布函数挂在同一 3D 根节点 ``_cell_root`` 上（共享块
激活）；2D 分布函数因 2D dense 子节点不能挂在 3D pointer 之下，仍用独立 2D 树。"""

import logging

import taichi as ti
import taichi.lang.impl as _impl

logger = logging.getLogger(__name__)

# Taichi 1.7.4 pointer/bitmasked 树的 struct-for 漏访缺陷（实测）：
# pointer 层子节点总数 T = nbx*nby(*nbz) 落在 {3, 6, 7} 时 ``ti.grouped`` 会确定性漏访
# 已物化块内的格点（T=3 漏整列 4 格，T=6/7 漏角格 1 格），无任何报错。构造期直接拒绝。
_SPARSE_BAD_POINTER_COUNTS = (3, 6, 7)


def sparse_pointer_count(nx, ny, nz, blk):
    nbx = (nx + blk - 1) // blk
    nby = (ny + blk - 1) // blk
    nbz = max((nz + blk - 1) // blk, 1)
    return nbx * nby * nbz


def check_sparse_pointer_count(nx, ny, nz, blk, name=""):
    """稀疏网格构造期守卫：pointer 子节点数落入 Taichi 1.7.4 漏访坏集合即拒绝。

    静默漏访让部分流体格点每步冻结（"隐形静止点阵"），比崩溃更危险 ⇒ ValueError。"""
    t = sparse_pointer_count(nx, ny, nz, blk)
    if t in _SPARSE_BAD_POINTER_COUNTS:
        raise ValueError(
            f"sparse_grid{f' ({name})' if name else ''}: pointer 子节点总数 "
            f"T={t}（{nx}x{ny}x{nz}, blk={blk}）落在 Taichi 1.7.4 struct-for "
            f"漏访坏集合 {_SPARSE_BAD_POINTER_COUNTS} 内——部分块内格点会被确定性"
            f"漏访（分布永不更新）。请调整网格尺寸/blk 使 T 离开该集合，或改用"
            f"dense 模式。见"
            f" §5.1。"
        )


def _build(box, sparse_grid, blk, nx, ny, nz):
    """从**当前**全局 root 构建全新 SNode 树（布局规则同 ``snode()``），供
    ``_LiveSNode`` 在旧 builder 失效后重建同构树。"""
    if sparse_grid:
        nbx = (nx + blk - 1) // blk
        nby = (ny + blk - 1) // blk
        if box is ti.ij:
            return ti.root.pointer(ti.ij, (nbx, nby)).dense(ti.ij, (blk, blk))
        nbz = (nz + blk - 1) // blk
        return ti.root.pointer(ti.ijk, (nbx, nby, nbz)).dense(
            ti.ijk, (blk, blk, min(blk, nz))
        )
    if box is ti.ij:
        return ti.root.dense(ti.ij, (nx, ny))
    return ti.root.dense(ti.ijk, (nx, ny, nz))


class _LiveSNode:
    """SNode 构建器代理：在 taichi 全局 root 被替换后自动重建。

    taichi 1.7.x 每次 kernel 编译都会 finalize 当前 root 并替换全局
    ``taichi.lang.impl._root_fb``；此时向之前捕获的 builder ``.place()`` 新字段会静默
    丢失（无 struct module，后续 codegen 报 ``Struct function get_..._to_S... not found``）。
    ``place()`` 每次调用前用 ``_impl._root_fb`` 身份比较检查，失效则从 ``ti.root`` 重建
    同构树再 place。

    稀疏 + 热/化学：晚放置的 S/dS/rhos/rho1 落在独立树，不再与 rho/drho/v 共享块激活，
    布局与数值语义不变；纯流动 / 3D 路径行为与原生 SNode 一致。
    """

    def __init__(self, box, sparse_grid, blk, nx, ny, nz):
        self._params = (box, sparse_grid, blk, nx, ny, nz)
        self._root_fb = _impl._root_fb
        self._builder = _build(*self._params)

    def place(self, *args, **kwargs):
        if _impl._root_fb is not self._root_fb:
            self._builder = _build(*self._params)
            self._root_fb = _impl._root_fb
            names = [getattr(a, "name", type(a).__name__) for a in args]
            if self._params[1]:  # sparse_grid：树分裂 = 块激活不再共享
                logger.warning(
                    "sparse SNode tree rebuilt for late .place(%s) — 这些字段"
                    "落在独立树上，不再与 _cell_root 共享块激活（稀疏下激活集"
                    "可能与主树不一致）；如遇未物化读取请检查。见 "
                    "docs/dev/sparse-macro-fields.md §7。",
                    names,
                )
        return self._builder.place(*args, **kwargs)


def snode(box, sparse_grid, blk, nx, ny, nz=1):
    """返回活代理 SNode 构建器（dense 或 pointer+dense），可链式 ``.place(field)``。

    box : ti.ij | ti.ijk — 2D（D2Q9/D2Q5 分布函数）或 3D（宏量场）布局；
    sparse_grid — 稀疏 ``pointer``(块索引).``dense``(块内)，稠密直接 ``dense``(全域)；
    blk — 稀疏块边长；nx, ny, nz — 逻辑域尺寸（2D 域 nz 默认 1）。

    Notes
    -----
    - ``box is ti.ij``：稀疏时 ``pointer(ti.ij).dense(ti.ij, (blk, blk))``。
    - ``box is ti.ijk``：稀疏时 z 维块取 ``min(blk, nz)``。2D 流场（nz==1）的宏量场
      也挂在这个 3D 根上，若用 ``dense(blk, blk, blk)`` 则 ``grouped`` 对每个 (x,y)
      产出 blk 遍 z，越界读 solid→0，稀疏流场每个 (x,y) 被处理 blk 遍而损坏。
    - 返回的代理在 root 被替换后自动重建（见 ``_LiveSNode``）。"""
    return _LiveSNode(box, sparse_grid, blk, nx, ny, nz)
