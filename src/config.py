from dataclasses import dataclass
from pathlib import Path

# Project root path (2 levels up from src/config.py)
PATH_ROOT = Path(__file__).resolve().parents[1]

# Read-only config (prevents accidental runtime changes)
@dataclass(frozen=True)
class DataConfig:
    raw_path: Path = PATH_ROOT / "data" / "aqsol_final_df_with_features.csv"  # Path to raw CSV
    seed: int = 42  # Input SMILES column
    target_cols: str = "Y"  # Target LogS column
    smiles_col: str = "SMILES"  # Input SMILES column
    test_frac: float = 0.2  # Test set fraction