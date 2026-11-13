import pytest
from src.split import make_group, group_split, cluster_labels, _leader_clusters

def test_no_group_overlap():
    """Verify zero data leakage between train and test, and no lost/duplicate indices."""
    # 10 molecules (indices 0 to 9). Groups A and B have 2 molecules each; C..H have 1 each.
    group = ["A", "A", "B", "B", "C","D", "E", "F", "G", "H"]
    train_idx, test_idex = group_split(group, test_frac=0.2)
    # Convert indices back to group names using sets (removes duplicates).
    # Example: train_groups = {"A", "B", "C", "D", "F", "H"}, test_groups = {"E", "G"}
    assert {group[i] for i in train_idx}.isdisjoint({group[i] for i in test_idex})
    # Combine train + test indices, sort them, and compare against [0, 1, 2, ..., 9].
    # Proves every single row was assigned once and nothing was dropped.
    assert sorted(train_idx + test_idex) == list(range(len(group)))

def test_split_is_determinsitic():
    """Same input + same seed must always produce the exact same split."""
    # list("AABBCDEFGH") is a shortcut for ['A', 'A', 'B', 'B', 'C', 'D', 'E', 'F', 'G', 'H']
    group = list("AABBCDEFGH")
    # Running it twice with seed=1 must yield identical (train_idx, test_idx) tuples.
    assert group_split(group, seed=1) == group_split(group, seed=1)

def test_invalid_test_frac():
    """test_frac must be strictly inside (0, 1). Any boundary or out-of-range value must fail."""
    # pytest.raises(ValueError) acts as a trap: the test PASSES only if group_split raises ValueError.
    with pytest.raises(ValueError):
        group_split(["A", "B"], test_frac=1.5)

def test_leader_cluster():
    """Test greedy Butina clustering logic in isolation (without RDKit)."""
    # Precomputed neighbor lists for 4 molecules (indices 0, 1, 2, 3):
    # - Molecule 0 has 2 neighbors: [1, 2] -> most connected, so it becomes Leader ("cluster_0")
    # - Molecule 1 has 1 neighbor:  [0]    -> claimed by leader 0
    # - Molecule 2 has 1 neighbor:  [0]    -> claimed by leader 0
    # - Molecule 3 has 0 neighbors: []     -> isolated, forms its own cluster ("cluster_3")
    labels = _leader_clusters([[1,2], [0], [0],[]])
    # Leader 0 and its neighbors 1 & 2 must share the exact same cluster label
    assert labels[0] == labels[1] == labels[2]
    # Isolated molecule 3 must NOT be merged with leader 0
    assert labels[3] != labels[0]

def test_cluster_label_inditical_molecule_share_cluster():
    """Verify RDKit Morgan fingerprints + Tanimoto cutoff group similar molecules together."""
    # "CCO" = Ethanol, "CCCO" = Propanol (structurally close), "c1ccccc1" = Benzene (aromatic ring)"""
    labels = cluster_labels(["CCO", "CCO", "c1ccccc1"])
    assert labels[0] == labels[1]
    assert labels[0] != labels[2]

def test_make_groups_unkown_strategy():
    with pytest.raises(ValueError):
        make_group(["CCO", "c1ccccc1"], strategy="random")