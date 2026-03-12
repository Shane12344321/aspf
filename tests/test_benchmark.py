"""Tests for the Benchmarking Module."""

import pytest

from aspf.benchmark import Benchmark
from aspf.graph_view import AdjListAdapter


@pytest.fixture()
def small_graph():
    adj = {
        0: [(1, 1), (2, 4)],
        1: [(2, 2), (3, 5)],
        2: [(3, 1)],
        3: [],
    }
    return AdjListAdapter(adj)


class TestBenchmark:
    def test_run_adaptive(self, small_graph):
        bm = Benchmark()
        result = bm.run(small_graph, source=0, iterations=4, warmup=1)
        assert "chosen_strategy" in result
        assert "features" in result
        assert "adaptive" in result
        assert "median_ns" in result["adaptive"]
        assert "ci_95" in result["adaptive"]

    def test_run_compare_all(self, small_graph):
        bm = Benchmark()
        result = bm.run(small_graph, source=0, compare_all=True, iterations=4, warmup=1)
        assert "all_solvers" in result
        # All 4 solvers should be present
        for name in ("BFS", "DIAL", "ARRAY_DIJKSTRA", "HEAP_DIJKSTRA"):
            assert name in result["all_solvers"]
            assert "median_ns" in result["all_solvers"][name]
            assert "ci_95" in result["all_solvers"][name]

    def test_compare_all_distances_match(self, small_graph):
        bm = Benchmark()
        result = bm.run(small_graph, source=0, compare_all=True, iterations=4, warmup=1)
        # On a weighted graph BFS gives unit-weight distances, so only check
        # the three weight-aware solvers agree.
        weighted_dists = [
            result["all_solvers"][n]["dist"]
            for n in ("DIAL", "ARRAY_DIJKSTRA", "HEAP_DIJKSTRA")
        ]
        for d in weighted_dists[1:]:
            assert d == weighted_dists[0]

    def test_ci_95_is_tuple(self, small_graph):
        bm = Benchmark()
        result = bm.run(small_graph, source=0, iterations=4, warmup=1)
        ci = result["adaptive"]["ci_95"]
        assert isinstance(ci, (list, tuple))
        assert len(ci) == 2
        assert ci[0] <= ci[1]

    def test_unit_weight_graph_picks_bfs(self):
        adj = {0: [(1, 1), (2, 1)], 1: [(3, 1)], 2: [(3, 1)], 3: []}
        g = AdjListAdapter(adj)
        bm = Benchmark()
        result = bm.run(g, source=0, iterations=4, warmup=1)
        assert result["chosen_strategy"] == "BFS"
