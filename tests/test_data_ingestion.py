import pandas as pd

from src.components.data_ingestion import DataIngestion
from src.config import DataConfig

# 'tmp_path' is a pytest fixture providing a isolated temporary directory for test files
def test_load_data_clean(tmp_path):

    csv = tmp_path / "raw_data.csv"

    # Create a dummy DataFrame with specific edge-case bugs:
    # - Row 1 ("CCO"): Valid Ethanol molecule -> (Expected: KEEP)
    # - Row 2 ("CCO"): Duplicate Ethanol molecule -> (Expected: DROP by drop_duplicates)
    # - Row 3 ("not_a_smiles"): Invalid chemical formula -> (Expected: DROP by RDKit filter)
    # - Row 4 ("c1ccccc1"): Valid Benzene molecule -> (Expected: KEEP)
    # - Row 5 (None): Missing SMILES entry -> (Expected: DROP by dropna)
    # - Column "SD": Unnecessary metadata column -> (Expected: DROP during column selection)
    pd.DataFrame({
        "SMILES": ["CCO", "CCO", "not_a_smiles", "c1ccccc1", None],
        "Y": [0.1, 0.2, 0.3, -1.5, 0.4],
        "SD": [0, 0, 0, 0, 0]
    }).to_csv(csv, index=False)

    # Pass the mock file path into DataConfig and run the load() pipeline
    df = DataIngestion(DataConfig(raw_path=csv)).load_data()

    # Assert 1: Verify schema filtering dropped the 'SD' metadata column
    # Example: Before headers = ['SMILES', 'Y', 'SD'] -> After headers = ['SMILES', 'Y']
    assert list(df.columns) == ["SMILES", "Y"]
    
    # Assert 2: Verify only valid, non-duplicate SMILES survive the cleaning steps
    # Example: Before SMILES = ["CCO", "CCO", "not_a_smiles", "c1ccccc1", None] 
    #          -> After SMILES = ["CCO", "c1ccccc1"]
    assert df["SMILES"].tolist() == ["CCO", "c1ccccc1"]