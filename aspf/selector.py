"""Strategy Selector — decision tree with configurable JSON thresholds."""

from __future__ import annotations

import json
import os
from typing import Any, Dict, Optional

_DEFAULT_CONFIG = {
    "bucket_threshold": 100,
    "dense_threshold": 0.5,
    "size_limit": 10000,
}

_HERE = os.path.dirname(__file__)
_DEFAULT_CONFIG_PATH = os.path.join(_HERE, "default_config.json")


class StrategySelector:
    """Select the best shortest-path strategy from a feature dict."""

    def __init__(self, config_path: Optional[str] = None) -> None:
        self.config = dict(_DEFAULT_CONFIG)  # start with built-in defaults
        path = config_path or _DEFAULT_CONFIG_PATH
        if os.path.isfile(path):
            with open(path, "r") as f:
                self.config.update(json.load(f))

    def select(self, features: Dict[str, Any]) -> str:
        """Return one of ``'BFS'``, ``'DIAL'``, ``'ARRAY_DIJKSTRA'``, ``'HEAP_DIJKSTRA'``."""

        # Short-circuit if the analyzer already resolved a strategy
        if features.get("strategy") is not None:
            return features["strategy"]

        bucket_thr = self.config["bucket_threshold"]
        dense_thr = self.config["dense_threshold"]
        size_limit = self.config["size_limit"]

        density = features.get("density", 0.0)
        is_unit = features.get("is_unit_weight", False)
        is_int = features.get("is_integer", False)
        max_w = features.get("max_weight_sample", float("inf"))

        # Decision tree
        if is_unit:
            return "BFS"

        if is_int and max_w <= bucket_thr:
            return "DIAL"

        # Confidence margin: if density is within 0.05 of the threshold, fall
        # back to HEAP to avoid a bad ARRAY pick on a borderline graph.
        if abs(density - dense_thr) <= 0.05:
            return "HEAP_DIJKSTRA"

        V = features.get("vertex_count", float("inf"))
        if density > dense_thr and V <= size_limit:
            return "ARRAY_DIJKSTRA"

        return "HEAP_DIJKSTRA"
