"""Tests for the Two-Tier Graph Analyzer."""

import pytest

from aspf.analyzer import analyze
from aspf.graph_view import AdjListAdapter


class TestAnalyzerTier1:
    """Tier 1 — O(1) checks."""

    def test_unweighted_metadata_returns_bfs(self):
        adj = {0: [(1, 1)], 1: [(0, 1)]}
        adapter = AdjListAdapter(adj, metadata={"unweighted": True})
        features = analyze(adapter)
        assert features["strategy"] == "BFS"
        assert features["is_unit_weight"] is True

    def test_trivial_single_vertex(self):
        adapter = AdjListAdapter({0: []})
        features = analyze(adapter)
        assert features["strategy"] == "BFS"

    def test_density_computation(self):
        # 4 vertices, 5 edges → density = 5 / (4*3) ≈ 0.4167
        adj = {0: [(1, 2), (2, 4)], 1: [(2, 2), (3, 5)], 2: [(3, 1)], 3: []}
        adapter = AdjListAdapter(adj)
        features = analyze(adapter)
        assert abs(features["density"] - 5 / 12) < 1e-9


class TestAnalyzerTier2:
    """Tier 2 — sampling √E edges."""

    def test_unit_weight_detected(self):
        # All weights are 1 → strategy should be BFS
        adj = {0: [(1, 1), (2, 1)], 1: [(3, 1)], 2: [(3, 1)], 3: []}
        adapter = AdjListAdapter(adj)
        features = analyze(adapter)
        assert features["is_unit_weight"] is True
        assert features["strategy"] == "BFS"

    def test_integer_weights(self):
        adj = {0: [(1, 3), (2, 5)], 1: [(2, 2)], 2: []}
        adapter = AdjListAdapter(adj)
        features = analyze(adapter)
        assert features["is_integer"] is True
        assert features["is_unit_weight"] is False
        assert features["strategy"] is None  # not BFS — let selector decide

    def test_float_weights(self):
        adj = {0: [(1, 1.5), (2, 2.7)], 1: [(2, 0.3)], 2: []}
        adapter = AdjListAdapter(adj)
        features = analyze(adapter)
        assert features["is_integer"] is False

    def test_max_weight_sample(self):
        adj = {0: [(1, 10), (2, 50)], 1: [(2, 30)], 2: []}
        adapter = AdjListAdapter(adj)
        features = analyze(adapter)
        assert features["max_weight_sample"] <= 50
        assert features["max_weight_sample"] >= 10

    def test_no_edges_returns_bfs(self):
        adj = {0: [], 1: [], 2: []}
        adapter = AdjListAdapter(adj)
        features = analyze(adapter)
        assert features["strategy"] == "BFS"

    def test_feature_dict_keys(self):
        adj = {0: [(1, 2)], 1: [(0, 3)]}
        adapter = AdjListAdapter(adj)
        features = analyze(adapter)
        expected_keys = {
            "strategy", "density", "is_unit_weight",
            "max_weight_sample", "is_integer", "degree_variance_sample",
        }
        assert expected_keys == set(features.keys())
