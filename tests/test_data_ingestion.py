import pandas as pd

from src.components.data_ingestion import DataIngestion
from src.config import DataConfig


def test_load_data_clean(tmp_path):

    csv = tmp_path / "raw_data.csv"

    pd.DataFrame(
        {
            "SMILES": ["CCO", "CCO", "not_a_smiles", "c1ccccc1", None],
            "Y": [0.1, 0.2, 0.3, -1.5, 0.4],
            "SD": [0, 0, 0, 0, 0],
        }
    ).to_csv(csv, index=False)

    df = DataIngestion(DataConfig(raw_path=csv)).load_data()

    assert list(df.columns) == ["SMILES", "Y"]

    assert df["SMILES"].tolist() == ["CCO", "c1ccccc1"]
