"""Mutation harness for the two new fused-body race gates .

Injects each violation in turn into ``src/LBM/LBM_ax/_step_sources.py``,
checks that the matching gate in
``tests/axisym/test_ax_fused_scalar_body_shape.py`` goes RED, then restores
the file from the backup taken before the run.

A gate that cannot go red is not a gate.  Usage:

    python scripts/experiments/_mutate_fused_gate.py \
        --src src/LBM/LBM_ax/_step_sources.py --backup /tmp/_step_sources.py.bak
"""
import argparse
import io
import subprocess
import sys

TESTS = "tests/axisym/test_ax_fused_scalar_body_shape.py"

# Mutation A: de-indent the G_comp clear out of `if ti.static(reset):` so it
# runs inside the same parallel loop as the streaming scatter.  Also kill the
# now-empty gate line so the file stays valid Python.
MUT_A_OLD = """            # Zero G_comp first (from reset_scalar_G).  Compile-time gated:
            # this must NOT share a parallel loop with the scatter below.
            if ti.static(reset):
                if ti.static(self.LBM.temperature):
                    for s in ti.static(range(5)):
                        ti.static(self.LBM.TF_G_comp[s])[i, j] = 0.0
                        ti.static(self.LBM.TS_G_comp[s])[i, j] = 0.0
                if ti.static(self.LBM.chemistry):
                    for sp_idx in ti.static(range(len(self.LBM.sp_S))):
                        for s in ti.static(range(5)):
                            ti.static(self.LBM.sp_G_comp[sp_idx][s])[i, j] = 0.0
"""
MUT_A_NEW = """            # Zero G_comp first (from reset_scalar_G).  MUTATION A: ungated.
            if ti.static(self.LBM.temperature):
                for s in ti.static(range(5)):
                    ti.static(self.LBM.TF_G_comp[s])[i, j] = 0.0
                    ti.static(self.LBM.TS_G_comp[s])[i, j] = 0.0
            if ti.static(self.LBM.chemistry):
                for sp_idx in ti.static(range(len(self.LBM.sp_S))):
                    for s in ti.static(range(5)):
                        ti.static(self.LBM.sp_G_comp[sp_idx][s])[i, j] = 0.0
"""

# Mutation B: a THIRD entry that asks for the clear and the scatter in one
# launch -- the shape the named-entry gate cannot see.
MUT_B_ANCHOR = """    @ti.kernel
    def reset_scalar_G(self):
        \"\"\"Reset only - zero G_comp buffers without processing.\"\"\"
        # Kept separately for backward compatibility and cases needing only reset
        self._fused_scalar_body(process=True, do_process=True, reset=True)
"""
MUT_B_NEW = MUT_B_ANCHOR + """
    @ti.kernel
    def _mutation_b_entry(self):
        \"\"\"MUTATION B: clear AND scatter in one launch (the race).\"\"\"
        self._fused_scalar_body(process=True, do_process=False, reset=True)
"""

# Mutation C (PROXY, not a full replay of gitee 2545d690): that commit's real
# defect was the WHOLE TS arm sliding out of the temperature gate -- 159 lines
# of re-indentation.  A single TS reference planted outside the gate is the
# minimal shape with the same signature (a TS_* touch not behind the gate), so
# it proves the gate's detection; it does not reproduce the compile error.
MUT_C_ANCHOR = """            rho = self.LBM.rho[i, j]
            t_phys = self.LBM.t[None]
"""
MUT_C_NEW = MUT_C_ANCHOR + """            # MUTATION C (proxy): a TS reference outside the temperature gate
            _mut_ts = self.LBM.TS_S[i, j]
"""

CASES = [
    ("A: G_comp clear de-gated out of `if ti.static(reset)`",
     MUT_A_OLD, MUT_A_NEW, "test_gcomp_constant_clears_live_inside_the_reset_gate"),
    ("B: a third entry passing reset=True with do_process=False",
     MUT_B_ANCHOR, MUT_B_NEW, "test_no_call_site_pairs_reset_with_scatter"),
    ("C (proxy): a TS_* reference planted outside the temperature gate",
     MUT_C_ANCHOR, MUT_C_NEW, "test_ts_arm_stays_inside_the_temperature_gate"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--backup", required=True)
    ap.add_argument("--python", default=".venv/Scripts/python.exe")
    args = ap.parse_args()

    clean = io.open(args.backup, encoding="utf-8").read()
    results = []
    for label, old, new, gate in CASES:
        if old not in clean:
            results.append((label, gate, "SKIP (anchor not found)"))
            continue
        io.open(args.src, "w", encoding="utf-8").write(clean.replace(old, new, 1))
        proc = subprocess.run(
            [args.python, "-m", "pytest", f"{TESTS}::{gate}", "-q",
             "-p", "no:cacheprovider"],
            capture_output=True, text=True,
        )
        red = proc.returncode != 0 and ("1 failed" in proc.stdout
                                        or "1 error" in proc.stdout)
        results.append((label, gate,
                        "RED (gate bites)" if red
                        else f"GREEN -- gate is toothless! rc={proc.returncode}"))
        io.open(args.src, "w", encoding="utf-8").write(clean)

    same = io.open(args.src, encoding="utf-8").read() == clean
    print("=== mutation results ===")
    for label, gate, verdict in results:
        print(f"  [{verdict}]  {gate}\n      {label}")
    print(f"source restored byte-identical: {same}")
    return 0 if (same and all("RED" in v for _, _, v in results)) else 1


if __name__ == "__main__":
    sys.exit(main())
