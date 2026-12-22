"""T04: lineage is rebuilt correctly, including when clients skip rounds."""

import networkx as nx
import pytest

import lineage


@pytest.fixture
def tables():
    return lineage.load_tables()


def skip(clients, client_id, round_num):
    return clients[~((clients["client_id"] == client_id) & (clients["round"] == round_num))]


def test_skipped_client_is_not_credited(tables):
    clients, rounds = tables
    clients = skip(clients, "C2", 4)
    graph = lineage.build_lineage_graph(clients, rounds)
    models = {m["round"]: m["clients"] for m in lineage.lineage_payload(graph, clients, rounds)["models"]}
    assert models[4] == ["C1", "C3", "C4", "C5"]
    assert models[5] == ["C1", "C2", "C3", "C4", "C5"]
    assert "Update_C2_R4" not in graph


def test_ancestry_reaches_the_first_round_only_backwards(tables):
    graph = lineage.build_lineage_graph(*tables)
    ancestors = nx.ancestors(graph, "Global_Model_V7")
    assert nx.is_directed_acyclic_graph(graph)
    assert {"Global_Model_V1", "Update_C3_R7"} <= ancestors
    assert "Update_C3_R8" not in ancestors


def test_view_includes_previous_version(tables):
    graph = lineage.build_lineage_graph(*tables)
    assert "Global_Model_V6" in lineage.subgraph_nodes(graph, 7)
    assert "Global_Model_V0" not in lineage.subgraph_nodes(graph, 1)


def test_dip_and_spike_are_round_seven(tables):
    _, rounds = tables
    assert lineage.largest_change(rounds, "global_accuracy", -1)["round"] == 7
    assert lineage.largest_change(rounds, "global_loss", 1)["round"] == 7


def test_no_dip_when_accuracy_only_rises(tables):
    _, rounds = tables
    rounds = rounds.assign(global_accuracy=range(len(rounds)))
    assert lineage.largest_change(rounds, "global_accuracy", -1) is None
