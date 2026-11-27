import pytest

from src.split import _leader_clusters, cluster_labels, group_split, make_group


def test_no_group_overlap():
    """Verify zero data leakage between train and test, and no lost/duplicate indices."""

    group = ["A", "A", "B", "B", "C", "D", "E", "F", "G", "H"]
    train_idx, test_idex = group_split(group, test_frac=0.2)

    assert {group[i] for i in train_idx}.isdisjoint({group[i] for i in test_idex})

    assert sorted(train_idx + test_idex) == list(range(len(group)))


def test_split_is_determinsitic():
    """Same input + same seed must always produce the exact same split."""

    group = list("AABBCDEFGH")

    assert group_split(group, seed=1) == group_split(group, seed=1)


def test_invalid_test_frac():
    """test_frac must be strictly inside (0, 1). Any boundary or out-of-range value must fail."""

    with pytest.raises(ValueError):
        group_split(["A", "B"], test_frac=1.5)


def test_leader_cluster():
    """Test greedy Butina clustering logic in isolation (without RDKit)."""

    labels = _leader_clusters([[1, 2], [0], [0], []])

    assert labels[0] == labels[1] == labels[2]

    assert labels[3] != labels[0]


def test_cluster_label_inditical_molecule_share_cluster():
    """Verify RDKit Morgan fingerprints + Tanimoto cutoff group similar molecules together."""

    labels = cluster_labels(["CCO", "CCO", "c1ccccc1"])
    assert labels[0] == labels[1]
    assert labels[0] != labels[2]


def test_make_groups_unkown_strategy():
    with pytest.raises(ValueError):
        make_group(["CCO", "c1ccccc1"], strategy="random")
