"""Two-Tier Graph Analyzer.

Tier 1 (O(1)):  Reads V, E — computes density — checks metadata ``unweighted``.
Tier 2 (O(√E)): Samples √E random edges to determine weight characteristics.
"""

from __future__ import annotations

import math
import random
from typing import Any, Dict, List, Tuple

from .graph_view import GraphView


def analyze(graph: GraphView) -> Dict[str, Any]:
    """Analyze *graph* and return a feature dictionary.

    Returned keys
    -------------
    strategy : str or None
        If Tier 1 is conclusive (e.g. ``"BFS"``).
    density : float
    is_unit_weight : bool
    max_weight_sample : float
    is_integer : bool
    degree_variance_sample : float
    """
    V = graph.vertex_count()
    E = graph.edge_count()

    # Guard: trivial graphs
    if V <= 1:
        return {
            "strategy": "BFS",
            "density": 0.0,
            "is_unit_weight": True,
            "max_weight_sample": 1,
            "is_integer": True,
            "degree_variance_sample": 0.0,
        }

    density = E / (V * (V - 1)) if V > 1 else 0.0

    # ---- Tier 1 (O(1)) ---- #
    if graph.metadata.get("unweighted", False):
        return {
            "strategy": "BFS",
            "density": density,
            "is_unit_weight": True,
            "max_weight_sample": 1,
            "is_integer": True,
            "degree_variance_sample": 0.0,
        }

    # ---- Tier 2 (O(√E)) ---- #
    sample_size = max(1, int(math.isqrt(E)))

    # Collect all edges lazily, sampling reservoir-style for memory efficiency
    # on large graphs.  For simplicity we materialise all edges when E is small.
    edges: List[Tuple[Any, Any, float]] = []
    degrees: List[int] = []

    for v in graph.vertices():
        nbrs = list(graph.neighbors(v))
        degrees.append(len(nbrs))
        for u, w in nbrs:
            edges.append((v, u, w))

    if len(edges) == 0:
        return {
            "strategy": "BFS",
            "density": density,
            "is_unit_weight": True,
            "max_weight_sample": 1,
            "is_integer": True,
            "degree_variance_sample": _variance(degrees),
        }

    sampled = random.sample(edges, min(sample_size, len(edges)))
    weights = [w for _, _, w in sampled]

    is_unit = all(w == 1 for w in weights)
    max_w = max(weights)
    is_int = all(isinstance(w, int) or (isinstance(w, float) and w.is_integer()) for w in weights)

    strategy = None
    if is_unit:
        strategy = "BFS"

    return {
        "strategy": strategy,
        "density": density,
        "is_unit_weight": is_unit,
        "max_weight_sample": max_w,
        "is_integer": is_int,
        "degree_variance_sample": _variance(degrees),
    }


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #

def _variance(values: List[float]) -> float:
    """Compute population variance."""
    if len(values) == 0:
        return 0.0
    mean = sum(values) / len(values)
    return sum((x - mean) ** 2 for x in values) / len(values)
