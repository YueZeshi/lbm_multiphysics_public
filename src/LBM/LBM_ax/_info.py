"""LBM_ax._info — Solver description for axisymmetric LBM.

Role:
    AxialInfo: human-readable dump of the live solver configuration.
Callers:
    __init__.py (mixin of LBM2DAxialSolver); LBM.app / LBM.run.runner.
"""


class AxialInfo:
    """Solver description mixin."""

    def __str__(self):
        return self.description()

    def description(self):
        des = "\n------------------------------------------\n"
        des += self.description_basic() + "\n"
        des += self.description_BC() + "\n"
        des += "------------------------------------------\n\n"
        return des

    def description_basic(self):
        bc_names = {0: "periodic", 1: "inlet", 2: "outlet", 3: "wall",
                    4: "symmetric", 7: "axis"}
        rbc = bc_names.get(self.bc[0], f"unknown({self.bc[0]})")
        rbc2 = bc_names.get(self.bc[1], f"unknown({self.bc[1]})")
        zbc = bc_names.get(self.bc[2], f"unknown({self.bc[2]})")
        zbc2 = bc_names.get(self.bc[3], f"unknown({self.bc[3]})")
        return (
            f"Axisymmetric LBM solver\n"
            f"Grid: nr={self.nr}, nz={self.nz}, dx={self.dx:.6f}\n"
            f"  r=[0, {self.Lr:.4f}], z=[0, {self.Lz:.4f}]\n"
            f"Streaming: {self.streaming_model.name}\n"
            f"Collision: {self.collision_model.name}\n"
            f"BC: left(r=0)={rbc}, right(r=R)={rbc2}, bottom(z=0)={zbc}, top(z=L)={zbc2}\n"
            f"ν_LU = {self.visco:.6f}, τ = {3*self.visco+0.5:.4f}\n"
        )

    def description_BC(self):
        bc_names = {0: "periodic", 1: "inlet", 2: "outlet", 3: "wall",
                    4: "symmetric", 7: "axis"}
        rbc = bc_names.get(self.bc[0], f"unknown({self.bc[0]})")
        rbc2 = bc_names.get(self.bc[1], f"unknown({self.bc[1]})")
        zbc = bc_names.get(self.bc[2], f"unknown({self.bc[2]})")
        zbc2 = bc_names.get(self.bc[3], f"unknown({self.bc[3]})")
        return (
            f"Boundary conditions:\n"
            f"  left (r=0):   {rbc}\n"
            f"  right (r=R):  {rbc2}\n"
            f"  bottom (z=0): {zbc}\n"
            f"  top (z=L):    {zbc2}\n"
        )
