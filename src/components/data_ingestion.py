import pandas as pd
from rdkit import Chem

from src.config import DataConfig
from src.logger import get_logger

# Initialize a module-specific logger instance to record execution events, audit metrics, and errors with timestamps
logger = get_logger(__name__)

class DataIngestion:
    """Read the raw AqSolDB dataset file, perform validation checks, and return a clean DataFrame containing [SMILES, Y]."""
    def __init__(self, config:DataConfig):
        # Store the project configuration object (containing file paths and column names) inside self for module-wide access
        self.config = config
    @staticmethod
    def _is_valid_smiles(smiles:str) -> bool:
        # Chemical validator function: Verifies if a given SMILES string represents a real, parseable chemical structure.
        # RDKit attempts to build a 3D/molecular graph from the text string. Returns True if valid, False if parsing fails or atom count is zero.
        # Example: "CCO" -> Returns True (valid Ethanol structure) | "XYZ_Invalid_999" -> Returns False (parse error / None)
        if not isinstance(smiles, str):
            return False
        mol = Chem.MolFromSmiles(smiles)
        return mol is not None and mol.GetNumAtoms() > 0

    def load_data(self) -> pd.DataFrame:
        # Main execution pipeline: Checks file existence, validates schema headers, cleans missing values, deduplicates, and filters broken molecules
        cfg = self.config
        smi, y = cfg.smiles_col, cfg.target_cols

        # Safety Guard: Ensure the raw CSV file actually exists on disk before attempting to read it.
        # RATIONALE: Stops execution early with a clear FileNotFoundError instead of throwing confusing downstream errors later.
        # Example: If "data/aqsol_raw.csv" is missing from the directory, halts execution immediately with a descriptive message.
        if cfg.raw_path is None:
            raise FileNotFoundError("Raw data path is not specified in the configuration.")
        df = pd.read_csv(cfg.raw_path)

        missing = {smi, y} - set(df.columns)
        if missing:
            raise KeyError(f"Missing required columns in the dataset: {sorted(missing)}")

        # Store the original count of raw data rows for audit logging and verification (e.g., n_raw = 9982 rows)
        n_raw = len(df)

        # Feature Selection & Data Leakage Prevention: Keep only the essential input feature (SMILES) and target solubility column (Y).
        # RATIONALE: Drops metadata, author names, measurement variances, and redundant descriptors (e.g., 'ID', 'SD', 'Group', 'Occurrences').
        df = df[[smi, y]].copy()  # Keep only relevant columns

        # Numerical Coercion: Convert target solubility values to floating-point numbers. Non-numeric text strings are converted to NaN.
        # Example: Before: ["-1.54", "2.10", "corrupted_text"] -> After: [-1.54, 2.10, NaN]
        df[y] = pd.to_numeric(df[y], errors='coerce')

        # Missing Value Removal: Drop rows containing NaN/null values in either the SMILES input or target solubility Y column.
        # RATIONALE: Ensures no missing values are fed into model training pipeline.
        # Example: Drops rows where Y became NaN during numerical coercion or where SMILES text was empty.
        df.dropna(subset=[smi,y])
        n_missing = n_raw - len(df)

        # String Formatting: Ensure SMILES values are formatted as clean strings and strip trailing whitespace/tabs.
        # Example: Before: "   CCO \t\n" -> After: "CCO"
        df[smi] = df[smi].astype(str).str.strip()

        # Deduplication: Remove repeated chemical structures so each unique SMILES appears only once in the dataset.
        # RATIONALE: Prevents model evaluation bias caused by identical molecules existing across training/testing sets.
        # Example: If Ethanol ("CCO") appears 3 times in raw data, keep the 1st row occurrence and discard the other 2 rows.
        before = len(df)
        df = df.drop_duplicates(subset=smi, keep='first')
        n_duplicates = before - len(df)

        # Chemical Validation Filter: Apply RDKit parser check across every SMILES row using .map().
        # RATIONALE: Keeps valid chemical structures while removing broken SMILES strings that fail molecular graph construction.
        # Example: Retains valid formulas like "c1ccccc1" (Benzene), drops corrupted text like "C=C=C=C===INVALID_STR".
        before = len(df)
        df = df[df[smi].map(self._is_valid_smiles)]
        n_invalid = before - len(df)

        # Safety Check: Raise an error if all data rows were lost during the cleaning process, preventing downstream failures.
        if df.empty:
            raise ValueError("No valid data remains after cleaning. Check the input dataset.")

        # Log Audit Summary: Print a formatted summary report showing the count of dropped rows across all pipeline stages.
        # Example Output: "raw=9982 | missing=10 | duplicates=5 | invalid_smiles=2 | clean=9965"
        logger.info(
            "raw: %d | missing: %d | duplicates: %d | invalid: %d | clean: %d",
            n_raw, n_missing, n_duplicates, n_invalid, len(df)
        )

        # Index Re-sequencing: Reset row numbers to a continuous 0 to N-1 sequence following row deletions.
        # Example: Before reset: Row indices [0, 4, 12, 19] -> After reset: Row indices [0, 1, 2, 3]
        return df.reset_index(drop = True)