"""Tests for the Execution Engine — all four solvers."""

import math

import pytest

from aspf.graph_view import AdjListAdapter
from aspf.solvers import (
    ArrayDijkstraSolver,
    BFSSolver,
    DialSolver,
    HeapDijkstraSolver,
)


# ------------------------------------------------------------------ #
# Shared fixtures
# ------------------------------------------------------------------ #

@pytest.fixture()
def weighted_graph():
    """
    0 --(1)--> 1 --(2)--> 2
    |                      ^
    +--------(4)-----------+
    1 --(5)--> 3
    2 --(1)--> 3

    Shortest from 0: {0:0, 1:1, 2:3, 3:4}
    """
    adj = {
        0: [(1, 1), (2, 4)],
        1: [(2, 2), (3, 5)],
        2: [(3, 1)],
        3: [],
    }
    return AdjListAdapter(adj)


@pytest.fixture()
def unit_graph():
    """Unweighted graph for BFS."""
    adj = {
        0: [(1, 1), (2, 1)],
        1: [(3, 1)],
        2: [(3, 1)],
        3: [],
    }
    return AdjListAdapter(adj)


@pytest.fixture()
def disconnected_graph():
    adj = {
        0: [(1, 1)],
        1: [],
        2: [(3, 2)],
        3: [],
    }
    return AdjListAdapter(adj)


@pytest.fixture()
def single_vertex():
    return AdjListAdapter({0: []})


# ------------------------------------------------------------------ #
# BFSSolver
# ------------------------------------------------------------------ #

class TestBFSSolver:
    def test_unit_weight(self, unit_graph):
        dist = BFSSolver().solve(unit_graph, 0)
        assert dist == {0: 0, 1: 1, 2: 1, 3: 2}

    def test_single_vertex(self, single_vertex):
        dist = BFSSolver().solve(single_vertex, 0)
        assert dist == {0: 0}

    def test_disconnected(self, disconnected_graph):
        dist = BFSSolver().solve(disconnected_graph, 0)
        assert dist == {0: 0, 1: 1}


# ------------------------------------------------------------------ #
# HeapDijkstraSolver
# ------------------------------------------------------------------ #

class TestHeapDijkstraSolver:
    def test_weighted(self, weighted_graph):
        dist = HeapDijkstraSolver().solve(weighted_graph, 0)
        assert dist == {0: 0, 1: 1, 2: 3, 3: 4}

    def test_unit_weight(self, unit_graph):
        dist = HeapDijkstraSolver().solve(unit_graph, 0)
        assert dist == {0: 0, 1: 1, 2: 1, 3: 2}

    def test_single_vertex(self, single_vertex):
        dist = HeapDijkstraSolver().solve(single_vertex, 0)
        assert dist == {0: 0}

    def test_disconnected(self, disconnected_graph):
        dist = HeapDijkstraSolver().solve(disconnected_graph, 0)
        assert dist == {0: 0, 1: 1}


# ------------------------------------------------------------------ #
# ArrayDijkstraSolver
# ------------------------------------------------------------------ #

class TestArrayDijkstraSolver:
    def test_weighted(self, weighted_graph):
        dist = ArrayDijkstraSolver().solve(weighted_graph, 0)
        assert dist == {0: 0, 1: 1, 2: 3, 3: 4}

    def test_unit_weight(self, unit_graph):
        dist = ArrayDijkstraSolver().solve(unit_graph, 0)
        assert dist == {0: 0, 1: 1, 2: 1, 3: 2}

    def test_single_vertex(self, single_vertex):
        dist = ArrayDijkstraSolver().solve(single_vertex, 0)
        assert dist == {0: 0}

    def test_disconnected(self, disconnected_graph):
        dist = ArrayDijkstraSolver().solve(disconnected_graph, 0)
        assert dist == {0: 0, 1: 1}


# ------------------------------------------------------------------ #
# DialSolver
# ------------------------------------------------------------------ #

class TestDialSolver:
    def test_weighted(self, weighted_graph):
        dist = DialSolver().solve(weighted_graph, 0)
        assert dist == {0: 0, 1: 1, 2: 3, 3: 4}

    def test_unit_weight(self, unit_graph):
        dist = DialSolver().solve(unit_graph, 0)
        assert dist == {0: 0, 1: 1, 2: 1, 3: 2}

    def test_single_vertex(self, single_vertex):
        dist = DialSolver().solve(single_vertex, 0)
        assert dist == {0: 0}

    def test_disconnected(self, disconnected_graph):
        dist = DialSolver().solve(disconnected_graph, 0)
        assert dist == {0: 0, 1: 1}

    def test_explicit_max_weight(self, weighted_graph):
        dist = DialSolver().solve(weighted_graph, 0, max_weight=5)
        assert dist == {0: 0, 1: 1, 2: 3, 3: 4}


# ------------------------------------------------------------------ #
# Cross-solver agreement
# ------------------------------------------------------------------ #

class TestCrossSolverAgreement:
    """All solvers that handle weighted graphs must agree on distances."""

    def test_all_solvers_agree(self, weighted_graph):
        solvers = [HeapDijkstraSolver(), ArrayDijkstraSolver(), DialSolver()]
        results = [s.solve(weighted_graph, 0) for s in solvers]
        for r in results[1:]:
            assert r == results[0]
