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
from rdkit import Chem,DataStructs
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold

# Size of the molecular fingerprint:
# Represents the molecule as a 2048-bit array of 0s and 1s to calculate structural similarity programmatically.
fp_bits = 2048

def git_scaffold(smiles:str) -> str:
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
    # 1. Convert SMILES text into an RDKit molecule object
    mol = Chem.MolFromSmiles(smiles)
    # Defensive check: raise an error immediately if the SMILES string is invalid
    if mol is None:
        raise ValueError(f"Invalid SMILES string: {smiles}")
    # 2. Extract the core Murcko scaffold (rings only)
    scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=mol)
    # 3. If rings exist, return the scaffold; if linear/acyclic, return the original SMILES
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
    # Priority sorting: put the molecule with the MOST neighbors first so it becomes a Leader.
    # The minus sign (-len) sorts in descending order (highest to lowest number of neighbors).
    # The variable `i` at the end breaks ties deterministically if two molecules have equal neighbors.
    order = sorted(range(n), key=lambda i: (-len(neighbors[i]), i))
    # Tracking array: initialize a list filled with None to record each molecule's cluster label.
    # Initially: [None, None, None, ...]
    labels: list[str | None] = [None] * n
    # Main loop: iterate through molecules in order of leader priority
    for center in order:
        if labels[center] is not None:
            continue
        # Create a unique cluster name based on the leader molecule index (e.g., "cluster_1")
        label = f"cluster_{center}"
        labels[center] = label
        # The leader checks its list of neighbors and assigns the same label to any unassigned neighbor
        for j in neighbors[center]:
            if labels[j] is None:
                labels[j] = label
    # Return the final list containing cluster names for all molecules
    return labels

def cluster_labels(smiles: list[str], cutoff: float = 0.6) -> list[str]:
    """
    Clusters molecules based on chemical similarity using Morgan Fingerprints.
    
    What does cutoff = 0.6 mean?
    It means the maximum allowed "distance" between molecules in the same cluster is 0.6.
    Since Similarity = 1.0 - Distance, any two molecules with a Tanimoto similarity >= 0.4 (1.0 - 0.6 = 0.4) 
    are considered "neighbors" and grouped together.
    """
    # Defensive check: ensure cutoff is strictly between 0 and 1
    if not 0 < cutoff < 1:
        raise ValueError(f"cutoff must be between 0 and 1, got {cutoff}")
    # Initialize the fingerprint generator (2048-bit Morgan Fingerprints)
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=fp_bits)
    # Convert every SMILES string in the list into a digital fingerprint (fps)
    fps = []
    
    for s in smiles:
        mol = Chem.MolFromSmiles(s)
        if mol is None:
            raise ValueError(f"Invalid SMILES string: {s!r}")
        fps.append(generator.GetFingerprint(mol))

    # Minimum required similarity threshold
    min_similary = 1 - cutoff
    # Build the neighbor list for each molecule
    neighbors = []

    for i,fp in enumerate(fps):
        # Calculate Tanimoto similarity of current molecule (fp) against ALL molecules at once
        smi = np.asarray(DataStructs.BulkTanimotoSimilarity(fp,fps))
        # Get indices of molecules meeting or exceeding the minimum similarity, excluding itself (j != i)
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
    # Defensive check on test fraction
    if not 0 < test_frac < 1:
        raise ValueError(f"test_frac must be between 0 and 1, got {test_frac}")
    # 1. Group indices by their chemical group label
    # Example: by_group = {'c1ccccc1': [0, 1, 2], 'CCO': [3, 4]}
    by_group = defaultdict(list)

    for i, g in enumerate(group):
        by_group[g].append(i)
    # 2. Calculate target number of items for the test set
    n_test = int(len(by_group) * test_frac)
    # 3. Separate groups into "big" and "small":
    # Very large groups go straight to training so they don't instantly overflow the test set budget!
    big = [idx for idx in by_group.values() if len(idx) > n_test / 2]
    small = [idx for idx in by_group.values() if len(idx) <= n_test / 2]
    # 4. Shuffle small groups randomly to ensure variety
    np.random.RandomState(seed).shuffle(small)
    # 5. Flatten big group indices directly into the training set (train_idx)
    train_idx = [i for idx in big for i in idx]
    # 6. Fill the test set (test_idx) with small groups until reaching target size (n_test)
    test_idx: list[int] = []

    for idx in small:
        if len(test_idx) + len(idx) <= n_test:
            test_idx += idx
        else:
            # Overflow small groups are routed to training
            train_idx += idx
    # Return final lists of row indices for training and testing
    return train_idx, test_idx