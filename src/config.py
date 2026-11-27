from dataclasses import dataclass
from pathlib import Path

PATH_ROOT = Path(__file__).resolve().parents[1]


VALID_SPLIT_STRATEGIES = ("scaffold", "cluster")


@dataclass(frozen=True)
class DataConfig:
    raw_path: Path = PATH_ROOT / "data" / "aqsol_final_df_with_features.csv"
    seed: int = 42

    seeds: tuple[int, ...] = (42, 7, 123, 2024, 99)
    target_cols: str = "Y"
    smiles_col: str = "SMILES"
    test_frac: float = 0.2

    cluster_cutoff: float = 0.6

    split_strategy: str = "scaffold"
    model_path: Path = PATH_ROOT / "models" / "model.joblib"

    def __post_init__(self):
        """
        Defensive validation hook executed automatically immediately after __init__.
        Fails fast by throwing an exception if invalid options or values are supplied.
        """

        if self.split_strategy not in VALID_SPLIT_STRATEGIES:
            raise ValueError(
                f"split_strategy must be one of {VALID_SPLIT_STRATEGIES}, got {self.split_strategy!r}"
            )

        if not self.seeds:
            raise ValueError("seeds must not be empty")
