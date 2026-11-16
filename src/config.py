from dataclasses import dataclass
from pathlib import Path

# Project root path (2 levels up from src/config.py)
PATH_ROOT = Path(__file__).resolve().parents[1]
#2. Global constant defining valid splitting strategies
# Using an immutable tuple prevents accidental modifications at runtime
VALID_SPLIT_STRATEGIES = ('scaffold', 'cluster')
# Read-only config (prevents accidental runtime changes)
@dataclass(frozen=True)
class DataConfig:
    raw_path: Path = PATH_ROOT / "data" / "aqsol_final_df_with_features.csv"  # Path to raw CSV
    seed: int = 42  # Input SMILES column
    # Multiple random seeds for statistical validation across multiple train/test splits
    seeds: tuple[int,...] = (42, 7, 123, 2024, 99)
    target_cols: str = "Y"  # Target LogS column
    smiles_col: str = "SMILES"  # Input SMILES column
    test_frac: float = 0.2  # Test set fraction
    # Tanimoto distance threshold used when split_strategy is set to "cluster"
    cluster_cutoff: float = 0.6
    # Data splitting technique ("scaffold" groups compounds by chemical core structure)
    split_strategy:str = "scaffold"
    model_path: Path = PATH_ROOT / "models" / "model.joblib"  # Path to save trained model bundle
    def __post_init__(self):

        """
        Defensive validation hook executed automatically immediately after __init__.
        Fails fast by throwing an exception if invalid options or values are supplied.
        """
        # Defensive Check 1: Enforce strategy validation against defined global options
        if self.split_strategy not in VALID_SPLIT_STRATEGIES:
             raise ValueError(
                f"split_strategy must be one of {VALID_SPLIT_STRATEGIES}, got {self.split_strategy!r}"
            )
        # Defensive Check 2: Prevent passing an empty tuple for multi-seed validation
        if not self.seeds:
            raise ValueError("seeds must not be empty")
