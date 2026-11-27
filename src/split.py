"""
the Core Concept:
When training a Machine Learning model on chemical compounds, we cannot put a
molecule in the training set (Train) and its structural "twin" or very similar compound
in the test set (Test). If we do, the model will simply memorize the molecule instead
of learning actual underlying chemical properties (Data Leakage)!

This script solves that problem: it groups similar molecules into families (Groups),
ensuring an entire chemical family goes strictly to EITHER Training OR Testing.
"""

from collections import defaultdict

import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold

fp_bits = 2048


def git_scaffold(smiles: str) -> str:
    """
    Extracts the core "Murcko Scaffold" (carbon rings) of a molecule.

    How it works:
    Most chemical molecules consist of core ring structures + side chains/branches.
    This function strips away the side branches and keeps only the core ring framework.

    Examples:
    1. Aspirin molecule -> its scaffold is just the core benzene ring ('c1ccccc1').
    2. Ethanol ('CCO') -> a straight-chain molecule with NO ring structures!
       In this case, the function returns the original SMILES ('CCO') as its own standalone group.
    """

    mol = Chem.MolFromSmiles(smiles)

    if mol is None:
        raise ValueError(f"Invalid SMILES string: {smiles}")

    scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=mol)

    return scaffold if scaffold else smiles


def _leader_clusters(neighbors: list[list[int]]) -> list[int]:
    """
    Greedy Butina Clustering algorithm.
    A private function (starts with _) that takes precomputed neighbor lists and assigns a "Leader" to each cluster.

    Example of `neighbors`:
    For 3 molecules (indexed 0, 1, 2):
    neighbors = [
        [1],    # Molecule 0: neighbor with Molecule 1
        [0, 2], # Molecule 1: neighbors with both 0 and 2 (Most neighbors -> becomes Leader!)
        [1]     # Molecule 2: neighbor with Molecule 1
    ]
    """

    n = len(neighbors)

    order = sorted(range(n), key=lambda i: (-len(neighbors[i]), i))

    labels: list[str | None] = [None] * n

    for center in order:
        if labels[center] is not None:
            continue

        label = f"cluster_{center}"
        labels[center] = label

        for j in neighbors[center]:
            if labels[j] is None:
                labels[j] = label

    return labels


def cluster_labels(smiles: list[str], cutoff: float = 0.6) -> list[str]:
    """
    Clusters molecules based on chemical similarity using Morgan Fingerprints.

    What does cutoff = 0.6 mean?
    It means the maximum allowed "distance" between molecules in the same cluster is 0.6.
    Since Similarity = 1.0 - Distance, any two molecules with a Tanimoto similarity >= 0.4 (1.0 - 0.6 = 0.4)
    are considered "neighbors" and grouped together.
    """

    if not 0 < cutoff < 1:
        raise ValueError(f"cutoff must be between 0 and 1, got {cutoff}")

    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=fp_bits)

    fps = []

    for s in smiles:
        mol = Chem.MolFromSmiles(s)
        if mol is None:
            raise ValueError(f"Invalid SMILES string: {s!r}")
        fps.append(generator.GetFingerprint(mol))

    min_similary = 1 - cutoff

    neighbors = []

    for i, fp in enumerate(fps):
        smi = np.asarray(DataStructs.BulkTanimotoSimilarity(fp, fps))

        neighbors.append([int(j) for j in np.flatnonzero(smi >= min_similary) if j != i])

    return _leader_clusters(neighbors)


def make_group(smiles: list[str], strategy: str = "scaffold", cutoff: float = 0.6) -> list[str]:
    """
    Router / Dispatcher Function:
    Takes the list of SMILES and the requested strategy, then routes execution to the right pipeline.

    Options:
    - strategy = "scaffold": Grouping by core carbon ring scaffolds (default & recommended choice).
    - strategy = "cluster" : Grouping by fingerprint similarity (Butina Clustering).
    """
    if strategy == "scaffold":
        return [git_scaffold(s) for s in smiles]

    if strategy == "cluster":
        return cluster_labels(smiles, cutoff=cutoff)

    raise ValueError(f"Invalid strategy: {strategy}. Must be 'scaffold' or 'cluster'.")


def group_split(group: list[str], test_frac: float = 0.2, seed: int = 42):
    """
    Splits data indices into Train and Test sets:
    Ensures that an entire chemical group/family lands strictly on one side (Train or Test),
    preventing data leakage.

    Parameters:
    - test_frac = 0.2  -> Reserve 20% of the total dataset size for testing (80% for training).
    - seed = 42        -> Random seed to ensure reproducible splits across runs.
    """

    if not 0 < test_frac < 1:
        raise ValueError(f"test_frac must be between 0 and 1, got {test_frac}")

    by_group = defaultdict(list)

    for i, g in enumerate(group):
        by_group[g].append(i)

    n_test = int(len(by_group) * test_frac)

    big = [idx for idx in by_group.values() if len(idx) > n_test / 2]
    small = [idx for idx in by_group.values() if len(idx) <= n_test / 2]

    np.random.RandomState(seed).shuffle(small)

    train_idx = [i for idx in big for i in idx]

    test_idx: list[int] = []

    for idx in small:
        if len(test_idx) + len(idx) <= n_test:
            test_idx += idx
        else:
            train_idx += idx

    return train_idx, test_idx
