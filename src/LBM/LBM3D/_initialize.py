"""LBM3D initialization module.

Role:
    LBM3DInitialization mixin: seeds the fields from the configuration --
    lattice constants, MRT tables, default density / velocity / solid
    states, and the distribution initialisation. Owns the state at t=0.
    Reads the reference MRT data from _collision.py.
Callers:
    __init__.py (base of LBM3DSolver); init_simulation() is called by the
    config loader, the runner and the test fixtures.
"""

import numpy as np
import taichi as ti

from ..common._eq import equilibrium_cs4
from ..util.flag import (
    BC_FLOW,
    COLLISION_MODEL,
    CONDUCTIVITY_MODEL,
    STREAMING_MODEL,
    VISCOSITY_MODEL,
)
from ._collision import _REF_M7_DATA, _REF_invM7_DATA
from ._core import LBM3DBase


# NOTE: intentionally NOT @ti.data_oriented -- only LBM3DSolver + LBM3DBase carry the
# binding hook (each data-oriented MRO class adds a __getattribute__ hop); see __init__.py.
class LBM3DInitialization(LBM3DBase):
    """Initialization routines for the 3D LBM solver."""

    @ti.kernel
    def default_init(self):
        """Initialize density, velocity, and solid fields to default values.

        Sets rho=1.0, v=[0,0,0], solid=0.0 and the rho_BC/v_BC face defaults. 稀疏模式跳过 rho/v
        写入（会激活全域块），改由 init_simulation 的 _activate_fluid_blocks 写 rho=1/v=0。"""
        for i in ti.ndrange(6):
            self.rho_BC[i] = 1.0
            self.v_BC[i] = ti.Vector([0, 0, 0])
        for i in ti.grouped(self.solid):
            self.solid[i] = 0.0
            if ti.static(not self.sparse_grid):
                self.v[i] = ti.Vector([0, 0, 0])
                self.rho[i] = 1.0

    def init_simulation(self):
        """Initialize the full simulation state.

        init_python (matrices, reactions) → _activate_fluid_blocks (激活块 + 写 rho=1/v=0 默认值 +
        平衡态) → init_kernel (遍历已激活块，末尾 init_boundary)。mass_fraction 时序同 2D：播种前
        清掉上次遗留的 dS/drho 与 sticky 旗标，init_kernel 之后按最终分布再校验一次。"""
        mass_fraction = self.compiled_species_diffusion_form in (
            "mass_fraction", "mass_fraction_porous")
        if getattr(self, "_p_visc_basis_dynamic", False) and not (
            float(getattr(self, "_gas_p0", 0.0)) > 0.0
            and float(getattr(self, "_gas_R", 0.0)) > 0.0
        ):
            # Loud, not a silent degradation (R16): the dynamic Sutherland book needs
            # rho_g = P0/(R T) to turn mu [Pa s] into nu [m^2/s]. The config loader
            # already validates this after gasState; this backstop catches direct-API
            # users who call set_viscosity_sutherland(dynamic=True) on their own.
            raise ValueError(
                "flowProperties.viscosity.basis: 'dynamic' needs "
                "flowProperties.gasState (referencePressure + carrier-gas R) to "
                "convert mu(T) [Pa s] into nu(T) = mu/rho_g. Add the gas state or "
                "use basis: kinematic."
            )
        # Pure-flow solvers (temperature: false) carry no TF at all: the two Eucken
        # contracts below are vacuous there, so read the field defensively instead of
        # raising AttributeError from init_simulation (F13).
        _tf = getattr(self, "TF", None)
        if (
            _tf is not None
            and _tf.conductivity_model == CONDUCTIVITY_MODEL.EUCKEN
            and not float(getattr(self, "_gas_R", 0.0)) > 0.0
        ):
            # Eucken's Cv = cp - R: without a gas state R is zero and the kernel would
            # silently return k = cp*mu*1.32 (a 10 %-level error nobody can see in a
            # finite-temperature check). Same contract as ax (`_io.set_fluid_conductivity_eucken`).
            raise ValueError(
                "thermalPropertiesFluid.conductivity.type: 'eucken' needs "
                "flowProperties.gasState (referencePressure + carrier-gas R): "
                "Cv = cp - R is undefined without it. Add the gas state or use "
                "constant | polynomial."
            )
        if (
            _tf is not None
            and _tf.conductivity_model == CONDUCTIVITY_MODEL.EUCKEN
            and self.viscosity_model == VISCOSITY_MODEL.SUTHERLAND
            and not getattr(self, "_p_visc_basis_dynamic", False)
        ):
            # Eucken multiplies mu [Pa s] by cv. With `basis: kinematic` the same
            # polynomial is a kinematic coefficient, so mu would be rho_g times too
            # large and the gas conductivity with it (at 879 K that is 2.5x).
            raise ValueError(
                "thermalPropertiesFluid.conductivity.type: 'eucken' needs a dynamic "
                "viscosity: set flowProperties.viscosity.basis: dynamic (Eucken's mu "
                "is in Pa s), or use a constant viscosity."
            )
        if mass_fraction:
            self._species_transport_error[None] = 0
            self._reset_pending_species_sources()
        if (self.species_diffusion_form == "mass_fraction_porous"
                and not getattr(self, "_porous_field_ready", False)):
            # Solid ICs are loaded by now, so eps=1-solid sees the configured porosity; rho_g/q/basis
            # come from the staged chemicalProperties.porous.
            self._auto_build_porous_fields()
        self.init_python()
        if self.sparse_grid:
            self._activate_fluid_blocks()
        self.init_kernel()
        # Re-check after seeding: a later init_python (restart, re-init) can rebuild the `_LiveSNode`
        # root and corrupt the tables again even though the replay ran clean.
        self._require_lattice_tables_consistent("after init_kernel seeding")
        self._seed_rhos_ref()
        self._refresh_fixed_wall_temperature()
        self._require_solid_density_defined()
        if mass_fraction:
            self._prepare_species_transport_step()
            self._check_species_transport_error()

    @ti.kernel
    def _seed_rhos_ref_kernel(self):
        """Freeze the apparent solid density per cell (README 8.74, step A).

        Deliberately a kernel rather than numpy (``np.where(solid.to_numpy() > 0, ...)``):
        in sparse mode ``solid`` and ``rhos`` are allocated on different roots and their
        ``to_numpy()`` shapes disagree -- ``(13, 6, 5)`` vs the block-padded ``(16, 8, 8)``
        for a 13x6x5 case -- so the numpy form raised
        ``operands could not be broadcast together`` on every sparse 3D leg
        (``tests/core/test_sparse_silent_errors.py::test_sparse_dense_equivalence_after_init_3d``).
        A kernel indexes both fields with the same ``i`` and needs no shape reconciliation.
        """
        for i in ti.grouped(self.solid):
            if self.solid[i] > 0.0:
                self.rhos_ref[i] = self.rhos[i]
            else:
                self.rhos_ref[i] = 0.0

    def _seed_rhos_ref(self) -> None:
        """Freeze the t=0 apparent solid density (ax ``_io.py:179`` port, step A).

        The solid diffusivity book keeps dividing by the density the tabulated
        conductivity was paired with, not by the mass pyrolysis later removes
        (ax ``_step_sources.py:505``: ``D = k / (cp_s * max(rhos_ref, EPS))``).
        3D never wrote ``rhos_ref``, so it read 0 everywhere. Only cells that are at
        least partly solid get a value, so a later ``rhos_ref > tol`` test cannot fire
        in the fluid.
        """
        ref = getattr(self, "rhos_ref", None)
        rhos = getattr(self, "rhos", None)
        solid = getattr(self, "solid", None)
        if ref is None or rhos is None or solid is None:
            return
        self._seed_rhos_ref_kernel()

    def _refresh_fixed_wall_temperature(self) -> None:
        """Re-normalise the stored wall temperature through the current affine Trange (README 8.78).

        ``set_fixed_wall_temperature`` is called by the app loader while the solid ICs load, i.e.
        before ``init_simulation`` -- and it must be, because the solid-density guards run inside
        init. Re-deriving the stored value here keeps the stamp on the physical wall temperature
        whatever order the Trange was configured in.
        """
        if getattr(self, "_fixed_wall_count", 0) <= 0:
            return
        self.fixed_wall_temperature[None] = (
            float(self._fixed_wall_k) - float(self.TS.v_ref)
        ) / float(self.TS.v_scale)

    def set_fixed_wall_temperature(self, wall_temperature, mask=None) -> int:
        """Flag solid cells as a fixed-temperature gas boundary (README 8.78).

        Flagged cells do not solve the solid energy equation (``step_ab_solid_stream`` skips them),
        so their heat capacity is effectively infinite; ``_stamp_fixed_wall_temperature`` holds them
        at the given temperature after every macro step, which is exactly the temperature the gas
        reads off them through its D3Q7 populations.

        ``mask`` is the zone occupancy (0..1) of an explicitly marked zone -- ``geometry.<zone>.fixedWall``
        -- so the particle bed next to a fixed wall keeps solving its own energy equation. With
        ``mask=None`` every ``solid >= 1`` cell outside the domain BC layer is flagged (the scripted
        form). Loud on an empty mask (R16): a key that flags nothing is a typo, not a default.

        Returns the number of flagged cells.
        """
        if not getattr(self, "temperature", False):
            raise ValueError(
                "set_fixed_wall_temperature: this solver has no temperature module "
                "(module.temperature is false), so there is no solid energy equation to exempt. "
                "Enable module.temperature or drop geometry.<zone>.fixedWall."
            )
        wall_k = float(wall_temperature)
        if not np.isfinite(wall_k) or wall_k <= 0.0:
            raise ValueError(
                "set_fixed_wall_temperature: the wall temperature must be a positive Kelvin value, "
                f"got {wall_temperature!r}."
            )
        solid = self.solid.to_numpy()
        wall = self.wall_mask.to_numpy()
        if mask is None:
            zone = solid >= 1.0
        else:
            zone_arr = np.asarray(mask, dtype=np.float64)
            if zone_arr.shape != solid.shape:
                raise ValueError(
                    "set_fixed_wall_temperature: the zone mask shape "
                    f"{zone_arr.shape} does not match the solid mask {solid.shape}."
                )
            zone = zone_arr > 0.5
        # `solid >= 1` keeps the PLIC interface cells (0 < solid < 1) out: they are not walls.
        flag = zone & (solid >= 1.0) & (wall < 1.0)
        n = int(flag.sum())
        if n == 0:
            raise ValueError(
                "set_fixed_wall_temperature: the mask covers no solid cell, so nothing would be "
                "pinned. Point geometry.<zone>.fixedWall at a zone that loads solid cells "
                "(solid >= 1), or drop the key."
            )
        self.is_fixed_wall.from_numpy(flag.astype(np.int8))
        self._fixed_wall_k = wall_k
        self._fixed_wall_count = n
        self._refresh_fixed_wall_temperature()
        return n

    def _require_solid_density_defined(self) -> None:
        """Refuse a fully solid region that carries no solid-phase density (R16).

        ``rhos`` is the SUM of the FIX (solid) species densities, so a zone created
        purely by geometry (an STL tube wall, a shell, any ``solid >= 1`` patch with no
        solid species) ends up with ``rhos = 0``. The scalar conduction then evaluates
        ``D = k / max(rhos, tol) / cp * dt/dx^2`` with ``rhos`` stuck at ``tol``, which
        makes ``tau`` non-physical and drives every D3Q7 population to NaN on the FIRST
        step -- measured on a 3D tube wall: 7,200 interior solid cells NaN at step 1,
        fluids clean (devlog 2026-11-17, README 8.74.7).

        Loud instead of silent (R16, same class as the ``rhos_ref`` seeding fix in
        a3766110): a wall that cannot conduct must say so at load time, not produce NaN
        twenty steps later.
        """
        solid_field = getattr(self, "solid", None)
        rhos_field = getattr(self, "rhos", None)
        if solid_field is None or rhos_field is None:
            # Pure-flow / no-porosity builds may not allocate these at all.
            return
        # `_logical_arr` 而不是 `to_numpy()`：稀疏模式下宏量场带块 padding，两个字段的
        # 形状可能不一致（13x6x5 用例实测 solid=(13,6,5)、rhos=(16,8,8)），直接相减会抛
        # `operands could not be broadcast together`。裁剪到逻辑形状后逐格对齐。
        # 取不到就退回 `to_numpy()`：本方法也被只带 solid/rhos/tol 的桩对象直接调用
        # （`tests/core/test_solid_zone_without_density_is_loud.py`），桩上没有这个 mixin。
        logical = getattr(self, "_logical_arr", None) or (lambda f: f.to_numpy())
        solid = logical(solid_field)
        rhos = logical(rhos_field)
        # A flagged fixed-temperature wall (README 8.78) has no solid energy equation at
        # all, so it needs neither a density nor a species: exempt it from both checks.
        fixed = getattr(self, "is_fixed_wall", None)
        exempt = (
            logical(fixed).astype(bool)
            if fixed is not None
            else np.zeros(solid.shape, dtype=bool)
        )
        bare = (solid >= 1.0) & (rhos <= float(self.tol)) & (~exempt)
        n = int(bare.sum())
        if n:
            raise ValueError(
                f"{n:,} cell(s) are fully solid (solid >= 1) but carry no solid-phase "
                "density (rhos = 0). A solid region needs at least one species tagged "
                "is_solid/FIX (or chemistry: true with a solid species); a geometry-only "
                "zone (e.g. an STL tube wall) gets rhos = 0, which makes the scalar "
                "conduction rate non-physical and turns every temperature to NaN on the "
                "first step. Either give the zone a solid species, or leave a fluid gap "
                "so it is not sampled as pure solid."
            )
        # A cell can carry a density (seeded by set_porous_solid) and still have no
        # solid SPECIES: the mixture capacity then reads 0, so
        # D = k / max(rhos_ref, tol) / capacity_m ends up Inf and the temperature goes
        # NaN. Same class as above, one factor further along (README 8.75): refuse it
        # here instead of letting Inf propagate.
        if getattr(self, "chemistry", False):
            mass = None
            for specie in self.species:
                if not getattr(specie, "fix", False):
                    continue
                data = logical(specie.S)
                mass = data if mass is None else mass + data
            if mass is not None:
                dry = (solid >= 1.0) & (mass <= float(self.tol)) & (~exempt)
                m = int(dry.sum())
                if m:
                    raise ValueError(
                        f"{m:,} cell(s) are fully solid and carry no solid species mass, "
                        "so the solid heat capacity is undefined (mixture capacity sums "
                        "over the FIX species and divides by rhos). The scalar conduction "
                        "rate then becomes Inf and the temperature turns to NaN on the "
                        "first step (README 8.75). Give the zone a solid species, or keep "
                        "it out of the pure-solid mask."
                    )

    @ti.kernel
    def _reset_pending_species_sources(self):
        """Clear stale drho / species dS between (re)initializations — sparse-safe.

        ``field.fill`` would materialize every chunk of the ``_cell_root`` tree; this iterates the
        already-activated cells only."""
        for i in ti.grouped(self.rho):
            if i[0] >= self.nx or i[1] >= self.ny or i[2] >= self.nz:
                continue
            self.drho[i] = 0.0
            for sp in ti.static(list(self.species)):
                sp.dS[i] = 0.0

    def build_reaction_dS(self):
        """Create + place the reaction dS field once per solver instance (idempotent).

        dS must be shapeless+place: with a sparse grid, shape=rho.shape would produce a padded
        dense field. The placement goes through _LiveSNode.place, which rebuilds the SNode tree
        whenever Taichi has already replaced the global root; that rebuild also writes one element
        past its buffer (see the replay note in init_python).

        Restart must pay that rebuild BEFORE import_checkpoint fills the fields: doing it afterwards
        leaves the imported state in a tree Taichi has finalized, and the first step then diverges
        on the z faces (k=0 / k=nz-1). prepare_restart_fields is the hook the runner calls ahead of
        the import.
        """
        if not self.chemistry or getattr(self, "_reaction_dS_ready", False):
            return
        if hasattr(self.reactions, "dS"):
            del self.reactions.dS
        self.reactions.dS = ti.Vector.field(len(self.species) + 1, dtype=float)
        self._cell_root.place(self.reactions.dS)
        self.reactions.specieNum = len(self.species)
        self._reaction_dS_ready = True

    def prepare_restart_fields(self):
        """Build every late-placed kernel field before import_checkpoint (restart path).

        init_python deliberately runs after the import (it consumes porous capacities staged by
        the checkpoint), so any field it *creates* would be placed into a rebuilt SNode tree after
        the state was restored. This hook front-loads that creation so the import lands in the
        final tree.
        """
        self.build_reaction_dS()

    def init_python(self):
        """Python-side initialization of MRT matrices, reactions, and scalar fields.

        D3Q19 MRT via from_numpy (the D2Q9 matrix is inlined in _collision); D3Q7 M7/invM7 + default
        rates; reaction dS size; F01 每面 outlet-drop 标志（flow BC == outlet → 越界 population 删除，
        真出流；非 FIX 物种与 TF 同，TS 仍反弹）。"""
        # 2D parity: re-validate through the setter, which refuses any form that disagrees with the
        # compiled-form latch.
        self.set_species_diffusion_form(self.species_diffusion_form)
        for _f in range(6):
            self._species_outlet_drop[_f] = (
                1 if self.bc[_f] == BC_FLOW.outlet else 0
            )
        # Copy MRT matrices to instance fields (from_numpy cannot be used inside ti.kernel)
        if ti.static(self.collision_model == COLLISION_MODEL.MRT):
            self._copy_mrt_matrices()
            # Re-compute MRT rates with the current viscosity (constructor used the default).
            if self.viscosity_model == VISCOSITY_MODEL.CONSTANT:
                visco_lu = self.visco[None]  # pre-converted at set_viscosity()
            else:
                visco_lu = self.visco[None] * self.dt / self.dx**2  # phys → LU
            tau = 3.0 * visco_lu + 0.5
            omega = 1.0 / tau
            S_MAGIC = 1.0  # critical damping: s>1.0 amplifies boundary reconstruction errors
            s_np = np.full(19, S_MAGIC, dtype=np.float64)
            s_np[0] = 0.0
            s_np[1] = 0.0
            s_np[3] = 0.0
            s_np[9] = 0.0  # conserved
            for idx in [2, 4, 6, 8, 10, 12, 14]:  # shear moments
                s_np[idx] = omega
            self.s_mrt_D3Q19.from_numpy(s_np)
        # D3Q7 scalar MRT matrices (always initialized, similar to D2Q5 MRT)

        self.M7.from_numpy(_REF_M7_DATA.astype(np.float64))
        self.invM7.from_numpy(_REF_invM7_DATA.astype(np.float64))
        # D3Q7 MRT default relaxation rates: m0(φ)=conserved, m1-3(flux)=s_magic, m4-6(high-order)=s_magic
        s_magic = self.s_high if hasattr(self, "s_high") else 1.0
        s7_np = np.full(7, s_magic, dtype=np.float64)
        s7_np[0] = 0.0  # scalar density — conserved
        self.s_mrt_q7.from_numpy(s7_np)
        # Initialize per-field MRT rates for all scalar fields
        self._init_scalar_mrt_rates()
        if ti.static(self.chemistry):
            self.build_reaction_dS()
            # Plain mass_fraction: face contract once all BCs are loaded, plus a clean corruption-net
            # state per (re)init (sticky flags from a failed run must not poison it).
            if (self.species_diffusion_form == "mass_fraction_porous"
                    and not getattr(self, "_porous_field_ready", False)):
                # Readiness gate BEFORE the boundary contract and any transport kernel JIT.
                self._auto_build_porous_fields()
            # Archived porous capacity (staged by _ckpt_load_porous_species_capacity): applied AFTER
            # the fields exist — the archived state is authoritative.
            self._consume_porous_R_checkpoint()
            self._validate_species_boundary_contract()
            self._species_transport_error[None] = 0
        # Latch the compiled form for BOTH paths: the step/init gates and the seeding kernel (ti.static
        # form) must agree for every solver.
        self._compiled_species_diffusion_form = self.species_diffusion_form

        # Lattice-constant integrity replay (ax/3D parity fix). The chemistry branch above re-creates
        # `reactions.dS` and hands it to `_cell_root.place()`; once a kernel compilation has replaced
        # the Taichi root, `_LiveSNode.place` rebuilds the SNode tree and writes ONE element past its
        # buffer: e19[18][2] flips -1 -> 0, so direction (0,-1,-1) becomes (0,-1,0). Consequence:
        # sum_q e_q*w_q = (0,0,1/36) — a phantom +z momentum of 0.0277778 LU from a quiescent field,
        # pinning |v| at 0.3 VELOCITY_LIMIT within ~50 steps. `static_init_kernel` writes only the
        # constant tables (idempotent) so replaying it is a safe repair.
        self.static_init_kernel()
        self._require_lattice_tables_consistent("after init_python replay")

    def resume_python_init(self):
        """Python-side re-initialisation for a solver restored from a checkpoint.

        The restart path never runs "init_simulation", so it has to replay by hand everything that
        kernel sequence installs and that the first "step()" reads:

        * "init_python" -- MRT matrices/rates, reaction fields, outlet-drop flags;
        * "refresh_boundary_profiles" -- "v_bc_profile" / "rho_bc_profile", the flattened copies of
          "v_BC" / "rho_BC" that the NEE face kernels actually read. They are filled only by
          "init_boundary()", which "init_kernel()" launches from inside "init_simulation". Without
          this call both profiles stayed at zero, so the first "step_ab_bc_tail" stamped v=0 on a
          fixedValue inlet and rho=0 on an outlet_pressure outlet: the whole outlet plane collapsed
          to f = feq(0, .) = 0, |v| pinned at VELOCITY_LIMIT and the corruption spread inward.
          Evidence: README 8.92 / OI-12.

        The runner calls this instead of bare "init_python" so a gate can exercise the exact same
        sequence the production restart takes.
        """
        self.init_python()
        self.refresh_boundary_profiles()

    @ti.kernel
    def assert_lattice_tables_consistent(self):
        """Set a sticky flag when a velocity table fails its invariants.

        The invariant is ``sum_q e_q * w_q == 0`` (rest-state momentum); the (0,-1,-1) → (0,-1,0)
        corruption breaks it by exactly 1/36 in z — small enough to hide in a trajectory diff.
        """
        s = ti.Vector([0.0, 0.0, 0.0])
        for q in ti.static(range(19)):
            s += ti.cast(self.e19[q], ti.f32) * self.w19[q]
        if ti.abs(s[0]) > 1e-6 or ti.abs(s[1]) > 1e-6 or ti.abs(s[2]) > 1e-6:
            self._lattice_table_error[None] = 1
        # D3Q7 is written and rebuilt by the same path → same invariant.
        s7 = ti.Vector([0.0, 0.0, 0.0])
        for q in ti.static(range(7)):
            s7 += ti.cast(self.e7[q], ti.f32) * self.w7[q]
        if ti.abs(s7[0]) > 1e-6 or ti.abs(s7[1]) > 1e-6 or ti.abs(s7[2]) > 1e-6:
            self._lattice_table_error[None] = 1

    def _require_lattice_tables_consistent(self, where):
        """Run the lattice-table invariant and raise if it fails.

        ``assert_lattice_tables_consistent`` only sets a sticky flag, so every launch site goes
        through here."""
        self._lattice_table_error[None] = 0
        self.assert_lattice_tables_consistent()
        if int(self._lattice_table_error[None]) == 0:
            return
        e19 = np.asarray(self.e19.to_numpy(), dtype=np.int64)
        w19 = np.asarray(self.w19.to_numpy(), dtype=np.float64)
        w7 = np.asarray(self.w7.to_numpy(), dtype=np.float64)
        e7 = np.asarray(self.e7.to_numpy(), dtype=np.int64)
        m19 = (e19.astype(np.float64) * w19[:, None]).sum(axis=0)
        m7 = (e7.astype(np.float64) * w7[:, None]).sum(axis=0)
        raise RuntimeError(
            f"Lattice velocity table corrupted at {where}: "
            f"sum(e19*w19)={m19} and sum(e7*w7)={m7}, both required to be 0. "
            f"e19[18]={e19[18].tolist()} (correct value [0, -1, -1]). "
            "A nonzero momentum of the rest state means every seeded cell "
            "carries a phantom velocity (1/36 LU in z for the known overrun), "
            "which pins |v| at VELOCITY_LIMIT and inverts the solid "
            "temperature profile.  See `init_python` above for the "
            "`_LiveSNode` rebuild overrun and "
            "."
        )

    def _consume_porous_R_checkpoint(self):
        """Correct the injected porous R with the archived checkpoint value.

        Restarts import the checkpoint BEFORE init_python, so the R=eps*rho_g capacity grown by Route-A
        arrives as staged numpy (``_porous_R_checkpoint``) and must be applied after the injection: the
        restored g still carries the grown inventory, so resetting R would desynchronize capacity and Y.
        """
        staged = getattr(self, "_porous_R_checkpoint", None)
        if staged is None:
            return
        shape = (int(self.nx), int(self.ny), int(self.nz))
        if staged.shape != shape:
            raise ValueError(
                f"Checkpoint porous_R shape {staged.shape} does not match the "
                f"grid {shape}"
            )
        if not np.isfinite(staged).all() or np.any(staged <= 0):
            raise ValueError("checkpoint porous_R must be finite and positive")
        self.porous_R.from_numpy(staged.astype(np.float32))
        with np.errstate(divide="ignore", invalid="ignore"):
            rho_g = staged / np.maximum(
                self.porous_eps.to_numpy().astype(np.float64), 1e-300)
        if np.isfinite(rho_g).all():
            self.porous_rho_g.from_numpy(rho_g.astype(np.float32))
        del self._porous_R_checkpoint

    @ti.kernel
    def static_init_kernel(self):
        """Initialize D3Q19 / D3Q7 lattice constants and control parameters.

        e19/w19, e7/w7, and conv_alpha (convective BC parameter, default 0.5)."""
        self.e19[0] = ti.Vector([0, 0, 0])
        self.e19[1] = ti.Vector([1, 0, 0])
        self.e19[2] = ti.Vector([-1, 0, 0])
        self.e19[3] = ti.Vector([0, 1, 0])
        self.e19[4] = ti.Vector([0, -1, 0])
        self.e19[5] = ti.Vector([0, 0, 1])
        self.e19[6] = ti.Vector([0, 0, -1])
        self.e19[7] = ti.Vector([1, 1, 0])
        self.e19[8] = ti.Vector([-1, 1, 0])
        self.e19[9] = ti.Vector([1, -1, 0])
        self.e19[10] = ti.Vector([-1, -1, 0])
        self.e19[11] = ti.Vector([1, 0, 1])
        self.e19[12] = ti.Vector([-1, 0, 1])
        self.e19[13] = ti.Vector([1, 0, -1])
        self.e19[14] = ti.Vector([-1, 0, -1])
        self.e19[15] = ti.Vector([0, 1, 1])
        self.e19[16] = ti.Vector([0, -1, 1])
        self.e19[17] = ti.Vector([0, 1, -1])
        self.e19[18] = ti.Vector([0, -1, -1])

        self.w19[0] = 1.0 / 3.0
        self.w19[1] = 1.0 / 18.0
        self.w19[2] = 1.0 / 18.0
        self.w19[3] = 1.0 / 18.0
        self.w19[4] = 1.0 / 18.0
        self.w19[5] = 1.0 / 18.0
        self.w19[6] = 1.0 / 18.0
        self.w19[7] = 1.0 / 36.0
        self.w19[8] = 1.0 / 36.0
        self.w19[9] = 1.0 / 36.0
        self.w19[10] = 1.0 / 36.0
        self.w19[11] = 1.0 / 36.0
        self.w19[12] = 1.0 / 36.0
        self.w19[13] = 1.0 / 36.0
        self.w19[14] = 1.0 / 36.0
        self.w19[15] = 1.0 / 36.0
        self.w19[16] = 1.0 / 36.0
        self.w19[17] = 1.0 / 36.0
        self.w19[18] = 1.0 / 36.0

        self.e7[0] = ti.Vector([0, 0, 0])
        self.e7[1] = ti.Vector([1, 0, 0])
        self.e7[2] = ti.Vector([-1, 0, 0])
        self.e7[3] = ti.Vector([0, 1, 0])
        self.e7[4] = ti.Vector([0, -1, 0])
        self.e7[5] = ti.Vector([0, 0, 1])
        self.e7[6] = ti.Vector([0, 0, -1])

        self.w7[0] = 1.0 / 4.0
        self.w7[1] = 1.0 / 8.0
        self.w7[2] = 1.0 / 8.0
        self.w7[3] = 1.0 / 8.0
        self.w7[4] = 1.0 / 8.0
        self.w7[5] = 1.0 / 8.0
        self.w7[6] = 1.0 / 8.0

        # Convective boundary condition parameter defaults
        for i in ti.ndrange(6):
            self.conv_alpha[i] = 0.5

    @ti.func
    def _init_all_distributions(self, iter_field: ti.template()):
        """Initialize all D3Q19/D3Q7 distributions over ``iter_field``.

        稠密模式遍历 rho（全域）；稀疏模式遍历 _sparse_iter（已激活块）。"""
        for i in ti.grouped(iter_field):
            if i[0] >= self.nx or i[1] >= self.ny or i[2] >= self.nz:
                continue
            if ti.static(self.poro):
                if ti.static(self.chemistry):  # compute solid species density
                    # Keep the density that `set_porous_solid` seeded
                    # (`add_rho_solid(rhos * occupancy)`, shared_io.py:1149) unless the
                    # cell actually carries FIX species mass. The old unconditional
                    # `rhos = 0; rhos += sum(S)` wiped the seeded value in every solid
                    # region without solid species (a geometry-only zone such as an STL
                    # tube wall), which made the scalar conduction rate non-physical and
                    # turned the temperature to NaN on the first step.
                    rho_sum = 0.0
                    for specie in ti.static(list(self.species)):
                        if ti.static(specie.fix):
                            rho_sum += specie.S[i]
                    if rho_sum > self.tol:
                        self.rhos[i] = rho_sum
            # 稀疏模式：只初始化流体格点的 D3Q19 分布函数（ghost 固体 f_comp 由 _activate_fluid_blocks 写入）
            if ti.static(not self.sparse_grid) or (self.wall_mask[i] < 1 and self.solid[i] < 1):
                for s in ti.static(range(19)):
                    ti.static(self.f_comp[s])[i[0], i[1], i[2]] = self.feq19_no_poro(
                        s, self.rho[i], i[0], i[1], i[2]
                    )
                    if ti.static(self.streaming_model == STREAMING_MODEL.AB):
                        ti.static(self.F_comp[s])[i[0], i[1], i[2]] = ti.static(self.f_comp[s])[
                            i[0], i[1], i[2]
                        ]
                for s in ti.static(range(7)):
                    if ti.static(self.chemistry):
                        for specie in ti.static(list(self.species)):
                            if ti.static(not specie.fix):
                                amount, u_init = self._species_init_state(specie, i)
                                ti.static(specie.g_comp[s])[i[0], i[1], i[2]] = equilibrium_cs4(
                                    s, amount, u_init, self.w7, self.e7
                                )
                                if ti.static(self.streaming_model == STREAMING_MODEL.AB):
                                    ti.static(specie.G_comp[s])[i[0], i[1], i[2]] = ti.static(
                                        specie.g_comp[s]
                                    )[i[0], i[1], i[2]]
                    if ti.static(self.temperature):
                        ti.static(self.TF.g_comp[s])[i[0], i[1], i[2]] = equilibrium_cs4(
                            s, self.TF.S[i], self.v[i], self.w7, self.e7
                        )
                        if ti.static(self.streaming_model == STREAMING_MODEL.AB):
                            ti.static(self.TF.G_comp[s])[i[0], i[1], i[2]] = ti.static(
                                self.TF.g_comp[s]
                            )[i[0], i[1], i[2]]
                # 初始化 raw_S = Σg_comp（concentration 下 = S；porous 下 = C=R*Y，与宏恢复 phi 语义
                # 一致）。否则第一次碰撞用 raw_S=0 会把分布乘成 (1-ω)·g < 0，引发边界邻格 raw 和塌陷。
                if ti.static(self.chemistry):
                    for specie in ti.static(list(self.species)):
                        if ti.static(not specie.fix):
                            amount, u_init = self._species_init_state(specie, i)
                            specie.raw_S[i] = ti.max(amount, 0.0)
            # TS 固体温度始终初始化（固体格点也需要温度场）
            if ti.static(self.temperature):
                for s in ti.static(range(7)):
                    ti.static(self.TS.g_comp[s])[i[0], i[1], i[2]] = equilibrium_cs4(
                        s, self.TS.S[i], ti.Vector([0.0, 0.0, 0.0]), self.w7, self.e7
                    )
                    if ti.static(self.streaming_model == STREAMING_MODEL.AB):
                        ti.static(self.TS.G_comp[s])[i[0], i[1], i[2]] = ti.static(
                            self.TS.g_comp[s]
                        )[i[0], i[1], i[2]]

    @ti.func
    def _species_init_state(self, specie: ti.template(), i):
        """Return (stored amount, velocity) for species g initialization.

        concentration: S, flow velocity. mass_fraction: C=rho*Y, flow velocity. porous: C=R*Y,
        u=q/eps (matching the macro recovery phi, phi/rho, phi/R)."""
        amount = specie.S[i]
        u = self.v[i]
        if ti.static(getattr(self, "species_diffusion_form", "concentration") == "mass_fraction"):
            amount = specie.S[i] * self.rho[i]
        if ti.static(getattr(self, "_porous_species_mode_active", False)):
            amount = specie.S[i] * self.porous_R[i]
            u = self.porous_u[i]
        return amount, u

    @ti.kernel
    def reinit_mass_fraction_species(self):
        """Rebuild species g/G/raw_S with plain mass_fraction semantics (g = C = rho*Y).

        Needs its own kernel: the shared init_kernel may already be JIT-compiled with the
        concentration branch (ti.static is frozen at first compilation)."""
        for i in ti.grouped(self.rho):
            if i[0] >= self.nx or i[1] >= self.ny or i[2] >= self.nz:
                continue
            if ti.static(self.chemistry):
                for specie in ti.static(list(self.species)):
                    if ti.static(not specie.fix):
                        amount = specie.S[i] * self.rho[i]
                        u = self.v[i]
                        for s in ti.static(range(7)):
                            val = equilibrium_cs4(s, amount, u, self.w7, self.e7)
                            ti.static(specie.g_comp[s])[i[0], i[1], i[2]] = val
                            ti.static(specie.G_comp[s])[i[0], i[1], i[2]] = val
                        specie.raw_S[i] = ti.max(amount, 0.0)

    @ti.kernel
    def reinit_porous_species(self):
        """Rebuild species g/G/raw_S with porous capacity semantics (g = C = R*Y at u=q/eps).

        Needs its own kernel: the shared init_kernel may already be JIT-compiled with the
        concentration branch (ti.static is frozen at first compilation)."""
        for i in ti.grouped(self.rho):
            if i[0] >= self.nx or i[1] >= self.ny or i[2] >= self.nz:
                continue
            if ti.static(self.chemistry):
                for specie in ti.static(list(self.species)):
                    if ti.static(not specie.fix):
                        amount = specie.S[i] * self.porous_R[i]
                        u = self.porous_u[i]
                        for s in ti.static(range(7)):
                            val = equilibrium_cs4(s, amount, u, self.w7, self.e7)
                            ti.static(specie.g_comp[s])[i[0], i[1], i[2]] = val
                            ti.static(specie.G_comp[s])[i[0], i[1], i[2]] = val
                        specie.raw_S[i] = ti.max(amount, 0.0)

    def init_kernel(self):
        """Python entry mirroring the 2D init_kernel: readiness gate, then JIT.

        Plain method (not @ti.kernel) so the porous gate can run host-side numpy without a Taichi
        SyntaxWarning; the JIT body lives in ``_init_distribution_kernel``."""
        self.set_species_diffusion_form(self.species_diffusion_form)
        self._ensure_porous_fields_ready()
        self._validate_species_boundary_contract()
        self._compiled_species_diffusion_form = self.species_diffusion_form
        self._init_distribution_kernel()

    @ti.kernel
    def _init_distribution_kernel(self):
        """Initialize all D3Q19 and D3Q7 distributions at every cell, then init_boundary().

        稠密模式遍历 rho；稀疏模式遍历 _sparse_iter（已激活块）。"""
        if ti.static(self.sparse_grid):
            self._init_all_distributions(self._sparse_iter)
        else:
            self._init_all_distributions(self.rho)
        self.init_boundary()

    def _ensure_porous_fields_ready(self):
        """Python-level readiness gate for the porous species mode (2D parity).

        Auto-builds the prescribed porous fields from the staged config request when the mode is
        declared but the fields were never injected; no-op otherwise (so a scripted re-injection is
        never overwritten by the defaults)."""
        if (self.species_diffusion_form == "mass_fraction_porous"
                and not getattr(self, "_porous_field_ready", False)):
            self._auto_build_porous_fields()

    @ti.func
    def _needs_activate(self, i):
        """Sparse-block activation predicate: domain boundary, solid-adjacent
        ghost layer, or fluid cell (all D3Q19 non-zero directions)."""
        need_activate = False
        # 条件 A：域边界
        if (
            i[0] == 0
            or i[0] == self.nx - 1
            or i[1] == 0
            or i[1] == self.ny - 1
            or i[2] == 0
            or i[2] == self.nz - 1
        ):
            need_activate = True
        # 条件 B：ghost 层（固体邻接流体）— 全 18 邻域 (D3Q19 非零方向)
        if not need_activate and (self.wall_mask[i] >= 1 or self.solid[i] >= 1):
            for d in ti.static([
                (1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1),
                (1, 1, 0), (1, -1, 0), (-1, 1, 0), (-1, -1, 0),
                (0, 1, 1), (0, 1, -1), (0, -1, 1), (0, -1, -1),
                (1, 0, 1), (1, 0, -1), (-1, 0, 1), (-1, 0, -1),
            ]):
                nb = ti.Vector([i[0] + d[0], i[1] + d[1], i[2] + d[2]])
                if 0 <= nb[0] < self.nx and 0 <= nb[1] < self.ny and 0 <= nb[2] < self.nz:
                    if self.wall_mask[nb] < 1 and self.solid[nb] < 1:
                        need_activate = True
        # 条件 C：流体格点（激活 _sparse_iter 用）
        if not need_activate and self.wall_mask[i] < 1 and self.solid[i] < 1:
            need_activate = True
        return need_activate

    @ti.func
    def _activate_point(self, i):
        """Write default macro + equilibrium distributions for an activated cell.

        两阶段（稀疏 IC）：``_sparse_defaults_done == 0`` 时才写默认宏量（rho=1/v=0）；二次激活跳过
        默认宏量、按**当前**（IC）宏量播种平衡分布，与稠密模式语义一致。"""
        self._sparse_iter[i] = 0.0
        if ti.static(self.sparse_grid):
            if self._sparse_defaults_done[None] == 0:
                # 默认宏量（dense≡sparse 的关键）：首次激活时 BC v 尚未写入。
                self.rho[i] = 1.0
                self.v[i] = ti.Vector([0.0, 0.0, 0.0])
        rho_i = self.rho[i]
        # D3Q19: 写入平衡态分布（非 0）
        for s in ti.static(range(19)):
            val = self.feq19_no_poro(s, rho_i, i[0], i[1], i[2])
            ti.static(self.f_comp[s])[i[0], i[1], i[2]] = val
            if ti.static(self.streaming_model == STREAMING_MODEL.AB):
                ti.static(self.F_comp[s])[i[0], i[1], i[2]] = val
        # 标量场：写入平衡态
        if ti.static(self.temperature):
            for s in ti.static(range(7)):
                tf_val = equilibrium_cs4(s, self.TF.S[i], self.v[i], self.w7, self.e7)
                ti.static(self.TF.g_comp[s])[i[0], i[1], i[2]] = tf_val
                if ti.static(self.streaming_model == STREAMING_MODEL.AB):
                    ti.static(self.TF.G_comp[s])[i[0], i[1], i[2]] = tf_val
            for s in ti.static(range(7)):
                # TS 平衡态零速度播种，与稠密 init_kernel 一致（固体导热不对流）。用流速度 v[i] 时
                # 首次激活无差，但预激活后二次激活会种出带对流偏移的平衡态（伪对流起始扰动）。
                ts_val = equilibrium_cs4(
                    s, self.TS.S[i], ti.Vector([0.0, 0.0, 0.0]), self.w7, self.e7
                )
                ti.static(self.TS.g_comp[s])[i[0], i[1], i[2]] = ts_val
                if ti.static(self.streaming_model == STREAMING_MODEL.AB):
                    ti.static(self.TS.G_comp[s])[i[0], i[1], i[2]] = ts_val
        if ti.static(self.chemistry):
            for specie in ti.static(list(self.species)):
                if ti.static(not specie.fix):
                    amount, u_init = self._species_init_state(specie, i)
                    for s in ti.static(range(7)):
                        sp_val = equilibrium_cs4(s, amount, u_init, self.w7, self.e7)
                        ti.static(specie.g_comp[s])[i[0], i[1], i[2]] = sp_val
                        if ti.static(self.streaming_model == STREAMING_MODEL.AB):
                            ti.static(specie.G_comp[s])[i[0], i[1], i[2]] = sp_val

    def _activate_fluid_blocks(self):
        """激活入口（Python 包装）：kernel + 首次激活后的完整性自检。

        Taichi 1.7.4 pointer 树 struct-for / from_numpy 存在**确定性漏访**（坏几何下部分格点永不
        被写，「隐形静止点阵」）；坏集合无法按 pointer 子节点总数完备枚举（实测 T=12 的 (3,2,2)
        几何也漏），故以首次激活后的读回校验为权威门卫：应激活格点没写到的数 > 0 即 ValueError
        （不静默降级）。补救：调整网格尺寸（使某维块数变化）或改用 dense。"""
        first = int(self._sparse_defaults_done[None]) == 0
        self._activate_fluid_blocks_kernel()
        if first:
            self._verify_activation_completeness()

    def _verify_activation_completeness(self):
        """校验首次激活确实覆盖了全部应激活格点（numpy 复刻 _needs_activate）。"""
        solid = self.solid.to_numpy()
        rho = self.rho.to_numpy()[: self.nx, : self.ny, : self.nz]
        wall = self.wall_mask.to_numpy()[: self.nx, : self.ny, : self.nz]
        fluid = (solid < 1) & (wall < 1)
        blocked = ~fluid
        # 条件 A：域边界
        need = np.zeros_like(fluid)
        need[0, :, :] = need[-1, :, :] = True
        need[:, 0, :] = need[:, -1, :] = True
        need[:, :, 0] = need[:, :, -1] = True
        # 条件 B：固体/阻挡格点的 18 邻域存在流体 → ghost 层
        fluid_p = np.pad(fluid, 1)
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    if dx == dy == dz == 0:
                        continue
                    nb = fluid_p[1 + dx: 1 + dx + solid.shape[0],
                                 1 + dy: 1 + dy + solid.shape[1],
                                 1 + dz: 1 + dz + solid.shape[2]]
                    need |= blocked & nb
        # 条件 C：流体格点
        need |= fluid
        missed = need & (rho != 1.0)
        n_miss = int(missed.sum())
        if n_miss:
            idx = np.argwhere(missed)[:5].tolist()
            raise ValueError(
                f"稀疏激活完整性校验失败：{n_miss} 个应激活格点未被写入 "
                f"(Taichi 1.7.4 pointer 树漏访, 如 {idx})。"
                "请调整网格尺寸（改变某维块数）或改用 dense 模式。"
                "见  §5.1。"
            )

    @ti.kernel
    def apply_ic_sparse(self, rho_src: ti.template(), v_src: ti.template()):
        """稀疏 IC 写入：只遍历已物化块、只写流体格。

        ``from_numpy`` 的写入会物化所在块，全量写入会把稀疏场稠密化；深固体块不被触碰。"""
        for i in ti.grouped(self._sparse_iter):
            if i[0] >= self.nx or i[1] >= self.ny or i[2] >= self.nz:
                continue
            if self.solid[i] < 1:
                self.rho[i] = rho_src[i[0], i[1], i[2]]
                self.v[i] = v_src[i[0], i[1], i[2]]

    @ti.kernel
    def restore_sparse_flow(
        self,
        rho_src: ti.template(),
        drho_src: ti.template(),
        v_src: ti.template(),
        rhos_src: ti.template(),
        rhos0_src: ti.template(),
        f_src: ti.template(),
        F_src: ti.template(),
    ):
        """checkpoint 稀疏恢复：from_numpy 会物化块，改走 staging 稠密数组 → 已物化块内逐格拷贝。"""
        for i in ti.grouped(self._sparse_iter):
            if i[0] >= self.nx or i[1] >= self.ny or i[2] >= self.nz:
                continue
            self.rho[i] = rho_src[i[0], i[1], i[2]]
            self.drho[i] = drho_src[i[0], i[1], i[2]]
            self.v[i] = v_src[i[0], i[1], i[2]]
            self.rhos[i] = rhos_src[i[0], i[1], i[2]]
            self.rhos0[i] = rhos0_src[i[0], i[1], i[2]]
            for k in ti.static(range(19)):
                self.f_comp[k][i] = f_src[i[0], i[1], i[2]][k]
                if ti.static(self.streaming_model == STREAMING_MODEL.AB):
                    self.F_comp[k][i] = F_src[i[0], i[1], i[2]][k]

    @ti.kernel
    def _activate_fluid_blocks_kernel(self):
        """预激活稀疏场所在块并写入正确初值。

        额外激活：域边界格点（BC 写入目标）、流体-固体 ghost 层（反弹边界读取目标）、流体格点
        （_sparse_iter 用）。ghost 层必须写平衡态分布（非 0），否则首个 step 的邻域读取得到 ρ=0 的
        分布 → 速度/密度错误。可重入（稀疏 IC 两阶段）：首次调用写默认宏量并置
        ``_sparse_defaults_done = 1``；再次调用不再覆盖宏量，只按当前宏量重播种平衡分布。"""
        for i in ti.grouped(self.solid):
            if self._needs_activate(i):
                self._activate_point(i)
        self._sparse_defaults_done[None] = 1

    @ti.func
    def _init_boundary_face(self, face: ti.template()):
        """Initialize velocity/density BC profiles for one face.

        face: 0=x-lo, 1=x-hi, 2=y-lo, 3=y-hi, 4=z-lo, 5=z-hi. inlet_flow: converts flow_BC to a
        per-cell velocity profile; inlet/wall/outlet_convective: v_bc_profile from v_BC; rho_bc_profile
        from rho_BC."""
        if ti.static(face < 2):
            # x-normal face: cells span (ny × nz), velocity x-component
            if ti.static(self.bc[face] == BC_FLOW.inlet_flow):
                v_face = self.flow_BC[face] / self.ny / self.nz
                for j, k in ti.ndrange(self.ny, self.nz):
                    self.v_bc_profile[face][0, j, k] = ti.Vector([v_face, 0.0, 0.0])
                    if ti.static(face == 0):
                        self.v[0, j, k] = ti.Vector([v_face, 0.0, 0.0])
                        self.v[1, j, k] = ti.Vector([v_face, 0.0, 0.0])
            if ti.static(self.bc[face] == BC_FLOW.inlet
                         or self.bc[face] == BC_FLOW.wall
                         or self.bc[face] == BC_FLOW.outlet_convective):
                # velocityProfile: when the loader installed a per-cell profile the field already holds
                # it — re-flattening from scalar v_BC would silently restore a flat inlet.
                if self.v_bc_profile_active[face] == 0:
                    for j, k in ti.ndrange(self.ny, self.nz):
                        self.v_bc_profile[face][0, j, k] = self.v_BC[face]
            for j, k in ti.ndrange(self.ny, self.nz):
                self.rho_bc_profile[face][0, j, k] = self.rho_BC[face]
        elif ti.static(face < 4):
            # y-normal face: cells span (nx × nz), velocity y-component
            if ti.static(self.bc[face] == BC_FLOW.inlet_flow):
                v_face = self.flow_BC[face] / self.nx / self.nz
                for i, k in ti.ndrange(self.nx, self.nz):
                    self.v_bc_profile[face][i, 0, k] = ti.Vector([0.0, v_face, 0.0])
            if ti.static(self.bc[face] == BC_FLOW.inlet
                         or self.bc[face] == BC_FLOW.wall
                         or self.bc[face] == BC_FLOW.outlet_convective):
                if self.v_bc_profile_active[face] == 0:
                    for i, k in ti.ndrange(self.nx, self.nz):
                        self.v_bc_profile[face][i, 0, k] = self.v_BC[face]
            for i, k in ti.ndrange(self.nx, self.nz):
                self.rho_bc_profile[face][i, 0, k] = self.rho_BC[face]
        else:
            # z-normal face: cells span (nx × ny), velocity z-component
            if ti.static(self.bc[face] == BC_FLOW.inlet_flow):
                v_face = self.flow_BC[face] / self.nx / self.ny
                for i, j in ti.ndrange(self.nx, self.ny):
                    self.v_bc_profile[face][i, j, 0] = ti.Vector([0.0, 0.0, v_face])
            if ti.static(self.bc[face] == BC_FLOW.inlet
                         or self.bc[face] == BC_FLOW.wall
                         or self.bc[face] == BC_FLOW.outlet_convective):
                if self.v_bc_profile_active[face] == 0:
                    for i, j in ti.ndrange(self.nx, self.ny):
                        self.v_bc_profile[face][i, j, 0] = self.v_BC[face]
            for i, j in ti.ndrange(self.nx, self.ny):
                self.rho_bc_profile[face][i, j, 0] = self.rho_BC[face]

    @ti.func
    def init_boundary(self):
        """Initialize boundary profiles for velocity, density, and flow rate BCs.

        Per face: inlet_flow distributes flow_BC over the face cells; inlet/wall/outlet_convective copy
        v_BC; rho_bc_profile always comes from rho_BC."""
        for face in ti.static(range(6)):
            self._init_boundary_face(face)

    @ti.kernel
    def refresh_boundary_profiles(self):
        """Rebuild v_bc_profile / rho_bc_profile from the (possibly restored) v_BC / rho_BC.

        init_boundary() is a @ti.func reached only from _init_distribution_kernel, i.e. only through
        init_kernel() inside init_simulation(). The restart path runs import_checkpoint + init_python
        and never init_simulation, so the two profile fields kept their zero initial values and the
        first step_ab_bc_tail() wrote v = 0 on a fixedValue inlet and rho = 0 on an outlet_pressure
        outlet (the outlet plane collapsed to f = feq(0,.) = 0, |v| pinned at VELOCITY_LIMIT, and the
        corruption spread inward). Idempotent: the velocityProfile latch keeps a loader-installed
        inlet intact and rho_bc_profile is a pure copy of rho_BC.
        """
        self.init_boundary()
