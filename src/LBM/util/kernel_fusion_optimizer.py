"""Kernel fusion analysis for solver evolution loops.

Role: identify adjacent small kernels and estimate the speedup of fusing them.
Analysis only — `propose_fusion` returns None, so the fused leg and its A/B
verdict are not implemented and raise NotImplementedError (no silent fallback).
Callers: scripts/diagnostics; not on the solver hot path.
"""
from __future__ import annotations

import inspect
from typing import Callable, Dict, List, Set, Tuple

import numpy as np
import taichi as ti


class FusionCandidate:

    def __init__(self, name: str, kernel1: Callable, kernel2: Callable,
                 share_grid: bool = True, has_dependency: bool = False):
        self.name = name
        self.kernel1 = kernel1
        self.kernel2 = kernel2
        self.share_grid = share_grid
        self.has_dependency = has_dependency
        self.expected_speedup = 0.0
        self.risk_level = "low"  # low/medium/high

    def __repr__(self):
        return f"FusionCandidate({self.name}, risk={self.risk_level})"


class KernelFusionOptimizer:
    """
    Optimizer for kernel fusion across solver evolution loops.

    Only fuses small kernels (< 100 lines) where launch overhead dominates, and
    validates against an unfused reference before use.
    """

    def __init__(self, target_arch: str = "cuda"):
        self.target_arch = target_arch
        self.candidates: List[FusionCandidate] = []
        self.fused_kernels: Dict[str, Callable] = {}

        self._kernel_sizes: Dict[str, int] = {}
        self._kernel_deps: Dict[str, Set[str]] = {}

    def analyze_evolutions(self, evolution_module) -> List[FusionCandidate]:
        """
        Analyze an evolution module for fusion opportunities.

        Returns candidates ranked by expected speedup.
        """
        candidates = []

        kernel_methods = self._find_kernel_methods(evolution_module)

        deps = self._build_call_dependencies(kernel_methods)

        for i, (name1, method1) in enumerate(kernel_methods.items()):
            for name2, method2 in list(kernel_methods.items())[i+1:i+4]:
                if not self._are_adjacent(name1, name2, deps):
                    continue

                size1 = self._get_kernel_size(method1)
                size2 = self._get_kernel_size(method2)

                if size1 + size2 > 200:
                    continue

                candidate = FusionCandidate(
                    f"{name1}+{name2}",
                    method1,
                    method2,
                    share_grid=True,
                    has_dependency=name2 in deps.get(name1, set())
                )

                candidate.expected_speedup = self._estimate_speedup(size1, size2)
                candidate.risk_level = self._assess_risk(candidate)

                candidates.append(candidate)

        self.candidates = candidates
        return sorted(candidates, key=lambda c: c.expected_speedup, reverse=True)

    def _find_kernel_methods(self, module) -> Dict[str, Callable]:
        kernels = {}

        for name, obj in inspect.getmembers(module):
            if inspect.ismethod(obj) and hasattr(obj, 'type') and obj.type == ti.lang.kernel_impl.Kernel:
                kernels[name] = obj

        return kernels

    def _build_call_dependencies(self, kernel_methods) -> Dict[str, Set[str]]:
        deps = {name: set() for name in kernel_methods}

        for name, method in kernel_methods.items():
            source = inspect.getsource(method)

            for other_name in kernel_methods:
                if other_name != name and other_name in source:
                    deps[name].add(other_name)

        return deps

    def _are_adjacent(self, name1: str, name2: str, deps: Dict[str, Set[str]]) -> bool:
        common_seq = [
            ['reset_scalar_G', 'step_ab_scalar_sources'],
            ['apply_scalar_BC', 'swap_scalar_G'],
            ['aa_prepare_wall', 'aa_step_local_reverse'],
            ['aa_prepare_wall_twisted', 'aa_step_neighbor_scatter'],
        ]

        for seq in common_seq:
            if name1 in seq and name2 in seq:
                idx1 = seq.index(name1)
                idx2 = seq.index(name2)
                return abs(idx1 - idx2) == 1

        return False

    def _get_kernel_size(self, method) -> int:
        try:
            source = inspect.getsource(method)
            lines = [l for l in source.split('\n') if l.strip() and not l.strip().startswith('#')]
            return len(lines)
        except Exception:
            return 0

    def _estimate_speedup(self, size1: int, size2: int) -> float:
        # Rule of thumb: fusion saves ~50µs per pair (launch overhead).
        base_overhead_savings = 0.00005

        min_kernel_time = 0.0001
        estimated_total = max(size1 * 0.00001, min_kernel_time) + \
                         max(size2 * 0.00001, min_kernel_time)

        return base_overhead_savings / estimated_total if estimated_total > 0 else 0

    def _assess_risk(self, candidate: FusionCandidate) -> str:
        if candidate.has_dependency:
            if candidate.kernel1.__name__.endswith('_macro') or \
               candidate.kernel1.__name__.endswith('sync'):
                return "medium"

        if candidate.expected_speedup < 0.05:
            return "low"

        return "low"

    def propose_fusion(self, candidate: FusionCandidate) -> Callable:
        """
        Propose a fused version of two kernels.

        Not implemented: returns None, preserving the unfused execution path.
        """
        if not self._validate_candidate(candidate):
            raise ValueError(f"Cannot fuse {candidate.name}: validation failed")

        print(f"Fusion proposed: {candidate.name} (estimated {candidate.expected_speedup*100:.1f}% speedup)")
        return None

    def _validate_candidate(self, candidate: FusionCandidate) -> bool:
        k1_source = inspect.getsource(candidate.kernel1)
        k2_source = inspect.getsource(candidate.kernel2)

        if 'for ' in k1_source and 'while ' in k1_source:
            return False

        if 'ti.sync()' in k1_source or 'ti.sync()' in k2_source:
            return False

        return True

    def execute_fusion_a_b_test(self, lb_solver, candidate: FusionCandidate,
                                n_steps: int = 100) -> Tuple[bool, float]:
        """
        Run an A/B test to verify a fused kernel produces identical results.

        Returns (success: bool, max_difference: float).

        Raises:
            NotImplementedError: the fused leg is not implemented (`propose_fusion`
                returns None), so no A/B verdict can be produced.
        """
        baseline_state = self._snapshot_state(lb_solver)

        for _ in range(n_steps):
            candidate.kernel1(lb_solver)
            candidate.kernel2(lb_solver)

        self._restore_state(lb_solver, baseline_state)

        # No second state exists to compare against: refuse loudly instead of
        # returning a fabricated A/B verdict (R16: no silent fallback).
        raise NotImplementedError(
            "execute_fusion_a_b_test: fused-kernel path is not implemented; "
            "no A/B comparison is possible"
        )

    def _snapshot_state(self, lb_solver) -> dict:
        state = {}

        if hasattr(lb_solver, 'rho'):
            state['rho'] = lb_solver.rho.to_numpy().copy()
        if hasattr(lb_solver, 'v'):
            state['v'] = lb_solver.v.to_numpy().copy()
        if hasattr(lb_solver, 'TF_S'):
            state['TF_S'] = lb_solver.TF_S.to_numpy().copy()

        return state

    def _restore_state(self, lb_solver, state: dict):
        for key, value in state.items():
            if hasattr(lb_solver, key):
                getattr(lb_solver, key).from_numpy(value)

    def _compare_states(self, state1: dict, state2: dict) -> float:
        max_diff = 0.0

        for key in state1.keys():
            if key in state2:
                diff = np.abs(state1[key] - state2[key])
                rel_diff = np.max(diff / (np.abs(state1[key]) + 1e-12))
                max_diff = max(max_diff, rel_diff)

        return max_diff
