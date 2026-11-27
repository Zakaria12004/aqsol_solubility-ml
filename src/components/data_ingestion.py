import pandas as pd
from rdkit import Chem

from src.config import DataConfig
from src.logger import get_logger

logger = get_logger(__name__)


class DataIngestion:
    """Read the raw AqSolDB dataset file, perform validation checks, and return a clean DataFrame containing [SMILES, Y]."""

    def __init__(self, config: DataConfig):

        self.config = config

    @staticmethod
    def _is_valid_smiles(smiles: str) -> bool:

        if not isinstance(smiles, str):
            return False
        mol = Chem.MolFromSmiles(smiles)
        return mol is not None and mol.GetNumAtoms() > 0

    def load_data(self) -> pd.DataFrame:

        cfg = self.config
        smi, y = cfg.smiles_col, cfg.target_cols

        if cfg.raw_path is None:
            raise FileNotFoundError("Raw data path is not specified in the configuration.")
        df = pd.read_csv(cfg.raw_path)

        missing = {smi, y} - set(df.columns)
        if missing:
            raise KeyError(f"Missing required columns in the dataset: {sorted(missing)}")

        n_raw = len(df)

        df = df[[smi, y]].copy()

        df[y] = pd.to_numeric(df[y], errors="coerce")

        df.dropna(subset=[smi, y])
        n_missing = n_raw - len(df)

        df[smi] = df[smi].astype(str).str.strip()

        before = len(df)
        df = df.drop_duplicates(subset=smi, keep="first")
        n_duplicates = before - len(df)

        before = len(df)
        df = df[df[smi].map(self._is_valid_smiles)]
        n_invalid = before - len(df)

        if df.empty:
            raise ValueError("No valid data remains after cleaning. Check the input dataset.")

        logger.info(
            "raw: %d | missing: %d | duplicates: %d | invalid: %d | clean: %d",
            n_raw,
            n_missing,
            n_duplicates,
            n_invalid,
            len(df),
        )

        return df.reset_index(drop=True)
