# Adaptive Shortest-Path Framework (ASPF)

A Python system that selects and runs the best shortest-path algorithm for a given graph at runtime.

## Features

- **Input Adapters** — Zero-copy `AdjListAdapter` and `NetworkXAdapter` behind a common `GraphView` ABC
- **Two-Tier Analyzer** — O(1) metadata check + O(√E) edge sampling to profile graph properties
- **Strategy Selector** — Configurable decision tree (JSON thresholds) picks from BFS, Dial, Array Dijkstra, or Heap Dijkstra
- **Four Solvers** — BFS (deque), Array Dijkstra (O(V²)), Heap Dijkstra (heapq), Dial (circular buckets)
- **Benchmarking** — Timed runs with warm-up, median + 95% bootstrap CI, cross-solver correctness verification

## Quick Start

```bash
pip install networkx
```

```python
from aspf.graph_view import AdjListAdapter
from aspf.benchmark import Benchmark

g = {0: [(1,1),(2,4)], 1: [(2,2),(3,5)], 2: [(3,1)], 3: []}
bm = Benchmark()
result = bm.run(AdjListAdapter(g), source=0, compare_all=True)
print(result["chosen_strategy"])  # e.g. "DIAL"
```

## Running Tests

```bash
pip install pytest networkx
python -m pytest tests/ -v
```
