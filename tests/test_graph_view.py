"""Tests for the Input Adapter Layer (GraphView, AdjListAdapter, NetworkXAdapter)."""

import pytest

from aspf.graph_view import AdjListAdapter, NetworkXAdapter


# ------------------------------------------------------------------ #
# AdjListAdapter
# ------------------------------------------------------------------ #

class TestAdjListAdapter:
    """Tests for AdjListAdapter."""

    @pytest.fixture()
    def simple_graph(self):
        adj = {
            0: [(1, 1), (2, 4)],
            1: [(2, 2), (3, 5)],
            2: [(3, 1)],
            3: [],
        }
        return adj, AdjListAdapter(adj)

    def test_vertex_count(self, simple_graph):
        _, adapter = simple_graph
        assert adapter.vertex_count() == 4

    def test_edge_count(self, simple_graph):
        _, adapter = simple_graph
        assert adapter.edge_count() == 5

    def test_neighbors(self, simple_graph):
        _, adapter = simple_graph
        assert list(adapter.neighbors(0)) == [(1, 1), (2, 4)]
        assert list(adapter.neighbors(3)) == []

    def test_neighbors_missing_vertex(self, simple_graph):
        _, adapter = simple_graph
        assert list(adapter.neighbors(999)) == []

    def test_vertices(self, simple_graph):
        _, adapter = simple_graph
        assert set(adapter.vertices()) == {0, 1, 2, 3}

    def test_zero_copy(self, simple_graph):
        adj, adapter = simple_graph
        # The adapter should hold a reference, not a copy
        assert adapter._adj is adj

    def test_metadata_default(self, simple_graph):
        _, adapter = simple_graph
        assert adapter.metadata == {}

    def test_metadata_custom(self):
        adj = {0: [(1, 1)], 1: []}
        adapter = AdjListAdapter(adj, metadata={"unweighted": True})
        assert adapter.metadata["unweighted"] is True


# ------------------------------------------------------------------ #
# NetworkXAdapter
# ------------------------------------------------------------------ #

class TestNetworkXAdapter:
    """Tests for NetworkXAdapter."""

    @pytest.fixture()
    def nx_graph(self):
        networkx = pytest.importorskip("networkx")
        G = networkx.DiGraph()
        G.add_weighted_edges_from([(0, 1, 1), (0, 2, 4), (1, 2, 2), (1, 3, 5), (2, 3, 1)])
        return G, NetworkXAdapter(G)

    def test_vertex_count(self, nx_graph):
        _, adapter = nx_graph
        assert adapter.vertex_count() == 4

    def test_edge_count(self, nx_graph):
        _, adapter = nx_graph
        assert adapter.edge_count() == 5

    def test_neighbors(self, nx_graph):
        _, adapter = nx_graph
        nbrs = sorted(adapter.neighbors(0))
        assert nbrs == [(1, 1), (2, 4)]

    def test_vertices(self, nx_graph):
        _, adapter = nx_graph
        assert set(adapter.vertices()) == {0, 1, 2, 3}

    def test_zero_copy(self, nx_graph):
        G, adapter = nx_graph
        assert adapter._g is G

    def test_default_weight(self):
        networkx = pytest.importorskip("networkx")
        G = networkx.DiGraph()
        G.add_edge(0, 1)  # no weight attr
        adapter = NetworkXAdapter(G)
        assert list(adapter.neighbors(0)) == [(1, 1)]
