"""Benchmarking Module — adaptive pipeline + optional full comparison."""

from __future__ import annotations

import random
import statistics
import time
from typing import Any, Dict, List, Optional

from .analyzer import analyze
from .graph_view import GraphView
from .selector import StrategySelector
from .solvers import SOLVER_REGISTRY, Solver


class Benchmark:
    """Run the adaptive shortest-path pipeline and optionally compare all solvers."""

    def __init__(self, config_path: Optional[str] = None) -> None:
        self.selector = StrategySelector(config_path)

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #

    def run(
        self,
        graph: GraphView,
        source: Any,
        compare_all: bool = False,
        iterations: int = 10,
        warmup: int = 2,
    ) -> Dict[str, Any]:
        """Execute the adaptive pipeline and return benchmark results.

        Parameters
        ----------
        graph : GraphView
        source : vertex id
        compare_all : if True, run all 4 solvers and verify identical output
        iterations : total iterations (including warm-up)
        warmup : warm-up iterations to discard

        Returns
        -------
        dict with keys:
            chosen_strategy : str
            features : dict (from analyzer)
            adaptive : {median_ns, ci_95}
            all_solvers : dict[str, {median_ns, ci_95, dist}]  (only if compare_all)
        """
        # ---- Adaptive pipeline ---- #
        features = analyze(graph)
        strategy = self.selector.select(features)
        solver = SOLVER_REGISTRY[strategy]

        adaptive_times = self._timed_runs(solver, graph, source, iterations, warmup)
        adaptive_dist = solver.solve(graph, source)

        result: Dict[str, Any] = {
            "chosen_strategy": strategy,
            "features": features,
            "adaptive": self._stats(adaptive_times),
        }

        # ---- Full comparison ---- #
        if compare_all:
            all_results: Dict[str, Any] = {}
            for name, s in SOLVER_REGISTRY.items():
                times = self._timed_runs(s, graph, source, iterations, warmup)
                dist = s.solve(graph, source)
                all_results[name] = {**self._stats(times), "dist": dist}

            # Verify identical distances among weight-aware solvers.
            # BFS is only valid on unit-weight graphs, so we use
            # HEAP_DIJKSTRA as reference and skip BFS when weights vary.
            ref_name = "HEAP_DIJKSTRA"
            ref_dist = all_results[ref_name]["dist"]
            is_unit = features.get("is_unit_weight", False)
            for name, data in all_results.items():
                if name == ref_name:
                    continue
                if name == "BFS" and not is_unit:
                    continue  # BFS distances differ on weighted graphs
                if data["dist"] != ref_dist:
                    raise AssertionError(
                        f"Distance mismatch between {ref_name} and {name}"
                    )

            result["all_solvers"] = all_results

        return result

    # ------------------------------------------------------------------ #
    # Internal helpers
    # ------------------------------------------------------------------ #

    @staticmethod
    def _timed_runs(
        solver: Solver,
        graph: GraphView,
        source: Any,
        iterations: int,
        warmup: int,
    ) -> List[int]:
        """Run *solver* multiple times, return list of wall-clock ns (warm-up discarded)."""
        times: List[int] = []
        for i in range(iterations):
            start = time.perf_counter_ns()
            solver.solve(graph, source)
            elapsed = time.perf_counter_ns() - start
            if i >= warmup:
                times.append(elapsed)
        return times

    @staticmethod
    def _stats(times_ns: List[int]) -> Dict[str, Any]:
        """Compute median and 95 % bootstrap confidence interval."""
        median = int(statistics.median(times_ns))
        ci = Benchmark._bootstrap_ci(times_ns)
        return {"median_ns": median, "ci_95": ci}

    @staticmethod
    def _bootstrap_ci(
        data: List[int],
        n_boot: int = 1000,
        alpha: float = 0.05,
    ) -> tuple[int, int]:
        """Return (lo, hi) for a 95 % CI of the median via bootstrap resampling."""
        n = len(data)
        if n == 0:
            return (0, 0)
        medians: List[float] = []
        for _ in range(n_boot):
            sample = random.choices(data, k=n)
            medians.append(statistics.median(sample))
        medians.sort()
        lo = int(medians[int(alpha / 2 * n_boot)])
        hi = int(medians[int((1 - alpha / 2) * n_boot) - 1])
        return (lo, hi)
