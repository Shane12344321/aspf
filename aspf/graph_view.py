"""Input Adapter Layer — GraphView ABC and concrete adapters."""

from __future__ import annotations

import abc
from typing import Any, Dict, Iterator, List, Tuple


class GraphView(abc.ABC):
    """Abstract interface for graph access.

    Adapters must implement *neighbors*, *vertex_count*, and *edge_count*.
    An optional *metadata* dict can carry flags such as ``unweighted=True``.
    """

    @abc.abstractmethod
    def neighbors(self, v: Any) -> Iterator[Tuple[Any, float]]:
        """Yield ``(neighbour, weight)`` tuples reachable from *v*."""

    @abc.abstractmethod
    def vertex_count(self) -> int:
        """Return the number of vertices."""

    @abc.abstractmethod
    def edge_count(self) -> int:
        """Return the number of directed edges."""

    @abc.abstractmethod
    def vertices(self) -> Iterator[Any]:
        """Yield every vertex in the graph."""

    @property
    def metadata(self) -> Dict[str, Any]:
        """Return an optional metadata dictionary (default empty)."""
        return {}


# --------------------------------------------------------------------------- #
# Concrete adapters
# --------------------------------------------------------------------------- #


class AdjListAdapter(GraphView):
    """Thin wrapper around ``dict[vertex, list[(vertex, weight)]]``.

    No data is copied — the adapter stores a *reference* to the original dict.
    """

    def __init__(
        self,
        adj: Dict[Any, List[Tuple[Any, float]]],
        metadata: Dict[str, Any] | None = None,
    ) -> None:
        self._adj = adj  # reference, no copy
        self._metadata = metadata or {}
        # Pre-compute edge count once (O(V+E))
        self._edge_count = sum(len(neighbors) for neighbors in self._adj.values())

    # -- GraphView interface ------------------------------------------------ #

    def neighbors(self, v: Any) -> Iterator[Tuple[Any, float]]:
        return iter(self._adj.get(v, []))

    def vertex_count(self) -> int:
        return len(self._adj)

    def edge_count(self) -> int:
        return self._edge_count

    def vertices(self) -> Iterator[Any]:
        return iter(self._adj)

    @property
    def metadata(self) -> Dict[str, Any]:
        return self._metadata


class NetworkXAdapter(GraphView):
    """Thin wrapper around a NetworkX ``Graph`` or ``DiGraph``.

    No data is copied — all calls delegate to the underlying nx graph object.
    """

    def __init__(self, nxg: Any, metadata: Dict[str, Any] | None = None) -> None:
        self._g = nxg  # reference, no copy
        self._metadata = metadata or {}

    # -- GraphView interface ------------------------------------------------ #

    def neighbors(self, v: Any) -> Iterator[Tuple[Any, float]]:
        for u, data in self._g[v].items():
            yield (u, data.get("weight", 1))

    def vertex_count(self) -> int:
        return self._g.number_of_nodes()

    def edge_count(self) -> int:
        return self._g.number_of_edges()

    def vertices(self) -> Iterator[Any]:
        return iter(self._g.nodes)

    @property
    def metadata(self) -> Dict[str, Any]:
        return self._metadata
