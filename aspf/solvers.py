"""Execution Engine — four shortest-path solvers behind a common interface."""

from __future__ import annotations

import abc
import heapq
import math
from collections import deque
from typing import Any, Dict

from .graph_view import GraphView


class Solver(abc.ABC):
    """Common interface for every shortest-path solver."""

    @abc.abstractmethod
    def solve(self, graph: GraphView, source: Any) -> Dict[Any, float]:
        """Return ``{vertex: distance}`` from *source*.

        Unreachable vertices are **not** included in the result.
        """


# --------------------------------------------------------------------------- #
# BFS — unit-weight graphs
# --------------------------------------------------------------------------- #


class BFSSolver(Solver):
    """Standard BFS using a deque — correct only for unit-weight graphs."""

    def solve(self, graph: GraphView, source: Any) -> Dict[Any, float]:
        dist: Dict[Any, float] = {source: 0}
        q: deque = deque([source])
        while q:
            v = q.popleft()
            d = dist[v]
            for u, _ in graph.neighbors(v):
                if u not in dist:
                    dist[u] = d + 1
                    q.append(u)
        return dist


# --------------------------------------------------------------------------- #
# Array Dijkstra — O(V²), best for dense graphs
# --------------------------------------------------------------------------- #


class ArrayDijkstraSolver(Solver):
    """Dijkstra with a linear-scan minimum extraction — O(V²)."""

    def solve(self, graph: GraphView, source: Any) -> Dict[Any, float]:
        verts = list(graph.vertices())
        dist: Dict[Any, float] = {v: math.inf for v in verts}
        dist[source] = 0
        visited: set = set()

        for _ in range(len(verts)):
            # Linear scan for the unvisited vertex with smallest dist
            u = None
            best = math.inf
            for v in verts:
                if v not in visited and dist[v] < best:
                    best = dist[v]
                    u = v
            if u is None:
                break
            visited.add(u)
            for w, weight in graph.neighbors(u):
                nd = dist[u] + weight
                if nd < dist.get(w, math.inf):
                    dist[w] = nd

        # Return only reachable vertices
        return {v: d for v, d in dist.items() if d < math.inf}


# --------------------------------------------------------------------------- #
# Heap Dijkstra — O((V+E) log V), general purpose
# --------------------------------------------------------------------------- #


class HeapDijkstraSolver(Solver):
    """Dijkstra with a binary heap (``heapq``) and lazy deletion."""

    def solve(self, graph: GraphView, source: Any) -> Dict[Any, float]:
        dist: Dict[Any, float] = {source: 0}
        heap: list = [(0, source)]

        while heap:
            d, v = heapq.heappop(heap)
            if d > dist.get(v, math.inf):
                continue  # lazy deletion — stale entry
            for u, w in graph.neighbors(v):
                nd = d + w
                if nd < dist.get(u, math.inf):
                    dist[u] = nd
                    heapq.heappush(heap, (nd, u))
        return dist


# --------------------------------------------------------------------------- #
# Dial's algorithm — bucket-based, for small-integer weights
# --------------------------------------------------------------------------- #


class DialSolver(Solver):
    """Dial's algorithm with a circular bucket array.

    Bucket size = ``max_weight + 1``; bucket index = ``dist % bucket_size``.
    Only correct for non-negative integer edge weights.
    """

    def solve(
        self,
        graph: GraphView,
        source: Any,
        max_weight: int | None = None,
    ) -> Dict[Any, float]:
        # If max_weight is not provided, compute it from the graph
        if max_weight is None:
            max_weight = 0
            for v in graph.vertices():
                for _, w in graph.neighbors(v):
                    if int(w) > max_weight:
                        max_weight = int(w)
            if max_weight == 0:
                max_weight = 1

        bucket_size = max_weight + 1
        buckets: list[list] = [[] for _ in range(bucket_size)]

        dist: Dict[Any, float] = {}
        dist[source] = 0
        buckets[0].append(source)

        V = graph.vertex_count()
        processed = 0
        idx = 0

        while processed < V:
            # Scan forward for next non-empty bucket
            scanned = 0
            while scanned < bucket_size and not buckets[idx % bucket_size]:
                idx += 1
                scanned += 1
            if scanned == bucket_size:
                break  # all remaining vertices unreachable

            bi = idx % bucket_size
            while buckets[bi]:
                v = buckets[bi].pop()
                if dist.get(v, math.inf) < idx:
                    continue  # stale entry
                processed += 1
                for u, w in graph.neighbors(v):
                    nd = idx + int(w)
                    if nd < dist.get(u, math.inf):
                        dist[u] = nd
                        buckets[nd % bucket_size].append(u)

        return dist


# --------------------------------------------------------------------------- #
# Registry — map strategy name → solver instance
# --------------------------------------------------------------------------- #

SOLVER_REGISTRY: Dict[str, Solver] = {
    "BFS": BFSSolver(),
    "DIAL": DialSolver(),
    "ARRAY_DIJKSTRA": ArrayDijkstraSolver(),
    "HEAP_DIJKSTRA": HeapDijkstraSolver(),
}
