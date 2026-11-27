from dataclasses import dataclass

import pandas as pd

from src.config import DataConfig
from src.features import base_cols, eng_cols, fp_cols, smiles_toframe
from src.logger import get_logger
from src.split import group_split, make_group

logger = get_logger(__name__)
ALL_FEATURES = base_cols + eng_cols + fp_cols


@dataclass(frozen=True)
class FeaturizedData:
    """
    Container holding all molecules AFTER converting SMILES to numbers,
    but BEFORE splitting into train and test sets.

    Concrete Example (3 molecules: Ethanol, Benzene, Toluene):
        X      -> DataFrame (3 rows x N numeric feature columns)
        y      -> Series    [-0.77, -2.13, -2.73]  (target LogS solubility values)
        groups -> Series    ["", "c1ccccc1", "c1ccccc1"]  (chemical scaffolds)
    """

    X: pd.DataFrame
    y: pd.Series
    group: pd.Series


@dataclass(frozen=True)
class TransformedData:
    """
    Final container holding leak-free train and test sets ready for ModelTrainer.
    Note: We keep `groups_train` so cross-validation (GroupKFold) inside ModelTrainer
    also respects chemical scaffolds and never leaks data between folds.
    """

    X_train: pd.DataFrame
    y_train: pd.Series
    group_train: pd.Series
    X_test: pd.DataFrame
    y_test: pd.Series
    group_test: pd.Series


class DataTransformer:
    """
    Pipeline component that takes a cleaned DataFrame [SMILES, Y],
    computes chemical features, and performs leak-free group splitting.
    """

    def __init__(self, config: DataConfig):

        self.config = config

    def featurize(self, df: pd.DataFrame) -> FeaturizedData:
        """
        Step 1 (The slow/expensive step): Convert SMILES strings into numeric features
        and assign each molecule to a chemical group (scaffold or cluster).
        We do this ONCE here so we can split the data multiple times quickly later.
        """
        cfg = self.config

        smi, y = cfg.smiles_col, cfg.target_cols

        missing = {smi, y} - set(df.columns)

        if missing:
            raise KeyError(f"Missing required columns in input DataFrame: {sorted(missing)}")

        if df.empty:
            raise ValueError("Input DataFrame is empty. Cannot featurize an empty dataset.")

        df = df.reset_index(drop=True)

        smiles = df[smi].tolist()

        group = pd.Series(
            make_group(smiles, strategy=cfg.split_strategy, cutoff=cfg.cluster_cutoff)
        )

        X = smiles_toframe(smiles, ALL_FEATURES)

        logger.info(
            "featurized %d molexules | groups=%d | strategy=%s",
            len(df),
            group.nunique(),
            cfg.split_strategy,
        )

        return FeaturizedData(X=X, y=df[y], group=group)

    def split(self, data: FeaturizedData, seed: int | None = None) -> TransformedData:
        """
        Step 2 (The fast step): Split already-featurized data into train and test sets
        without allowing any chemical group to appear in both sets.
        """
        cfg = self.config

        seed = seed if seed is not None else cfg.seed
        train_idx, test_idx = group_split(data.group.tolist(), cfg.test_frac, seed)

        overlap = set(data.group.iloc[train_idx]) & set(data.group.iloc[test_idx])

        if overlap:
            raise ValueError(
                f"Data leakage detected! Overlapping groups in train/test split: {overlap}"
            )

        def take(obj, idx):
            return obj.iloc[idx].reset_index(drop=True)

        out = TransformedData(
            X_train=take(data.X, train_idx),
            y_train=take(data.y, train_idx),
            group_train=take(data.group, train_idx),
            X_test=take(data.X, test_idx),
            y_test=take(data.y, test_idx),
            group_test=take(data.group, test_idx),
        )

        logger.info(
            "seed=%d | train=%d | test=%d (%.1f%%)",
            seed,
            len(train_idx),
            len(test_idx),
            100 * len(test_idx) / len(data.y),
        )

        return out

    def transform(self, df: pd.DataFrame, seed: int | None = None) -> TransformedData:
        """
        Convenience shortcut for a SINGLE split:
        Runs featurize(df) first, then immediately passes the result into split(..., seed).
        """
        return self.split(self.featurize(df), seed)

    def transform_many(self, df: pd.DataFrame, seeds=None) -> list[TransformedData]:
        """
        Convenience shortcut for MULTIPLE splits (e.g., 5 seeds for statistical evaluation).
        Crucial optimization: `featurize(df)` runs ONLY ONCE before the loop,
        saving ~80% runtime compared to recomputing RDKit features on every seed.
        """
        data = self.featurize(df)

        return [self.split(data, s) for s in (seeds or self.config.seeds)]
