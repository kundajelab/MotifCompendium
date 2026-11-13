import numpy as np

import MotifCompendium.utils.clustering as utils_clustering


def graph(num_nodes, edges):
    """Symmetric boolean adjacency matrix with self-loops, as similarity >= threshold gives."""
    adjacency = np.eye(num_nodes, dtype=bool)
    for i, j in edges:
        adjacency[i, j] = adjacency[j, i] = True
    return adjacency


def reference_dcc(adjacency, node_order, density):
    """densely_cc_clustering, written plainly: one pass per cluster over the later nodes not
    yet in a cluster; a node joins if it is adjacent to >= density of the members so far."""
    clustering = np.zeros(len(adjacency), dtype=int)
    current_cluster = 1
    for i, seed_node in enumerate(node_order):
        if clustering[seed_node] != 0:
            continue
        clustering[seed_node] = current_cluster
        members = [seed_node]
        for node in node_order[i + 1 :]:
            if clustering[node] == 0 and adjacency[node, members].sum() / len(members) >= density:
                clustering[node] = current_cluster
                members.append(node)
        current_cluster += 1
    return clustering - 1


def random_graph(rng):
    num_nodes = int(rng.integers(2, 40))
    upper = np.triu(rng.random((num_nodes, num_nodes)) < rng.uniform(0.05, 0.8), 1)
    return upper | upper.T | np.eye(num_nodes, dtype=bool)


def test_path():
    # a - b - c, visited in order: c is not adjacent to a, so it starts its own cluster
    membership = utils_clustering.densely_cc_clustering(graph(3, [(0, 1), (1, 2)]), seed=0)
    assert membership.tolist() == [0, 0, 1]


def test_node_stays_in_first_cluster():
    # a, b, c, d with a-c, b-c, b-d, c-d: c joins a's cluster first and stays there, so b's
    # cluster is {b, d} (c is not taken over into {b, c, d})
    adjacency = graph(4, [(0, 2), (1, 2), (1, 3), (2, 3)])
    membership = utils_clustering.densely_cc_clustering(adjacency, seed=0)
    assert membership.tolist() == [0, 1, 0, 1]


def test_matches_reference():
    rng = np.random.default_rng(0)
    for _ in range(300):
        adjacency = random_graph(rng)
        seed = int(rng.integers(1, 1000))
        node_order = np.random.default_rng(seed).permutation(len(adjacency))
        for density in [1.0, 0.75, 0.5]:
            membership = utils_clustering.densely_cc_clustering(adjacency, density=density, seed=seed)
            assert np.array_equal(membership, reference_dcc(adjacency, node_order, density))


def test_matches_reference_with_init_membership():
    rng = np.random.default_rng(1)
    for _ in range(100):
        adjacency = random_graph(rng)
        init_membership = rng.integers(0, 5, size=len(adjacency))
        # Nodes grouped by initial cluster, clusters in order of first occurrence
        _, first_idx, inverse = np.unique(init_membership, return_index=True, return_inverse=True)
        node_order = np.argsort(np.argsort(np.argsort(first_idx))[inverse], kind="stable")
        membership = utils_clustering.densely_cc_clustering(adjacency, init_membership=init_membership)
        assert np.array_equal(membership, reference_dcc(adjacency, node_order, 1.0))


def test_density_guarantee():
    # Each cluster of n nodes has >= density * n * (n - 1) / 2 edges; with density 1, a clique
    rng = np.random.default_rng(2)
    for _ in range(200):
        adjacency = random_graph(rng)
        for density in [1.0, 0.75, 0.5]:
            membership = utils_clustering.densely_cc_clustering(adjacency, density=density, seed=7)
            assert sorted(set(membership.tolist())) == list(range(membership.max() + 1))
            for cluster in np.unique(membership):
                nodes = np.flatnonzero(membership == cluster)
                n = len(nodes)
                num_edges = (adjacency[np.ix_(nodes, nodes)].sum() - n) / 2
                assert num_edges >= density * n * (n - 1) / 2 - 1e-9
