"""Tests for the Strategy Selector."""

import json
import os
import tempfile

import pytest

from aspf.selector import StrategySelector


class TestStrategySelector:
    """Decision-tree coverage for StrategySelector."""

    def test_bfs_from_analyzer_strategy(self):
        sel = StrategySelector()
        features = {"strategy": "BFS", "density": 0.1}
        assert sel.select(features) == "BFS"

    def test_bfs_from_unit_weight(self):
        sel = StrategySelector()
        features = {
            "strategy": None, "is_unit_weight": True,
            "density": 0.1, "is_integer": True, "max_weight_sample": 1,
        }
        assert sel.select(features) == "BFS"

    def test_dial_small_integer(self):
        sel = StrategySelector()
        features = {
            "strategy": None, "is_unit_weight": False,
            "is_integer": True, "max_weight_sample": 50,
            "density": 0.1,
        }
        assert sel.select(features) == "DIAL"

    def test_dial_at_threshold(self):
        sel = StrategySelector()
        features = {
            "strategy": None, "is_unit_weight": False,
            "is_integer": True, "max_weight_sample": 100,  # == bucket_threshold
            "density": 0.1,
        }
        assert sel.select(features) == "DIAL"

    def test_dial_above_threshold_falls_to_heap(self):
        sel = StrategySelector()
        features = {
            "strategy": None, "is_unit_weight": False,
            "is_integer": True, "max_weight_sample": 101,
            "density": 0.1,
        }
        assert sel.select(features) == "HEAP_DIJKSTRA"

    def test_array_dijkstra_dense(self):
        sel = StrategySelector()
        features = {
            "strategy": None, "is_unit_weight": False,
            "is_integer": False, "max_weight_sample": 200,
            "density": 0.8, "vertex_count": 500,
        }
        assert sel.select(features) == "ARRAY_DIJKSTRA"

    def test_confidence_margin_near_threshold(self):
        sel = StrategySelector()
        # density within 0.05 of 0.5 → HEAP
        for d in [0.46, 0.50, 0.54]:
            features = {
                "strategy": None, "is_unit_weight": False,
                "is_integer": False, "max_weight_sample": 200,
                "density": d, "vertex_count": 500,
            }
            assert sel.select(features) == "HEAP_DIJKSTRA", f"Failed for density={d}"

    def test_heap_default(self):
        sel = StrategySelector()
        features = {
            "strategy": None, "is_unit_weight": False,
            "is_integer": False, "max_weight_sample": 200,
            "density": 0.1,
        }
        assert sel.select(features) == "HEAP_DIJKSTRA"

    def test_custom_config(self):
        config = {"bucket_threshold": 10, "dense_threshold": 0.3, "size_limit": 100}
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
            json.dump(config, f)
            f.flush()
            path = f.name
        try:
            sel = StrategySelector(config_path=path)
            # max_weight_sample 5 ≤ 10 → DIAL
            features = {
                "strategy": None, "is_unit_weight": False,
                "is_integer": True, "max_weight_sample": 5,
                "density": 0.1,
            }
            assert sel.select(features) == "DIAL"
            # max_weight_sample 11 > 10 → not DIAL
            features["max_weight_sample"] = 11
            assert sel.select(features) != "DIAL"
        finally:
            os.unlink(path)
