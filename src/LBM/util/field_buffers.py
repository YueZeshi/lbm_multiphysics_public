"""Nine population fields addressed by static direction index.

Role: hold ``f_comp`` / ``F_comp`` as one object so a kernel can take "the
      current buffer" and "the next buffer" as ``ti.template()`` parameters
      instead of naming ``self.LBM.f_comp`` / ``F_comp``.
Callers: ``LBM2D._core`` (creates ``_buf_f`` / ``_buf_F``),
         ``LBM2D._flow`` (``ab_step_fluid_*`` / ``ab_macro_flow_kernel``).

Why not pass the Python list directly: Taichi 1.7 requires a template
argument to be weak-referenceable and hashable, and ``list`` is neither
(``TypeError: cannot create weak reference to 'list' object``; a list
subclass fails with ``unhashable type``).  A plain object with
``__getitem__`` passes both checks, and ``buf[s][i]`` with a ``ti.static``
``s`` compiles to the underlying field access.
"""


class FieldBuffers:
    """Tuple of fields exposed by static index (``buf[s][i]``)."""

    __slots__ = ("fields",)

    def __init__(self, fields):
        self.fields = tuple(fields)

    def __getitem__(self, s):
        return self.fields[s]

    def __len__(self):
        return len(self.fields)
