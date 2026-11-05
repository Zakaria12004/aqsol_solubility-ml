import pytest
from src.features import compute_features, smiles_toframe, base_cols, eng_cols


def test_aspirin_molwt():
    """
    Chemical Calculation Accuracy Test:
    Verifies that compute_features calculates the molecular weight (MolWt) of Aspirin 
    matching the theoretical value (180.16 g/mol) within a tight tolerance (abs=0.01).
    """

    f = compute_features("CC(=O)OC1=CC=CC=C1C(=O)O")  # Aspirin SMILES
    # Assert that the computed molecular weight equals 180.16 ± 0.01
    assert f["MolWt"] == pytest.approx(180.16, abs=0.01)

def test_invalid_smiles():
    """
    Invalid Input Handling Test (Robustness Test):
    Ensures the function does not fail silently or return random values on invalid SMILES,
    but instead raises an explicit ValueError to be caught cleanly (e.g., HTTP 400 in API).
    """
    # Expect compute_features to raise a ValueError when passed an invalid chemical string
    with pytest.raises(ValueError):
        compute_features("not_a_smile")

def test_smiles_toframe_columns():
    """
    DataFrame Structure & Column Order Alignment Test:
    A critical MLOps safeguard ensuring the DataFrame builder returns columns in the 
    exact order expected by the trained model, preventing silent prediction shifts.
    """
    # 1. Assemble the strict reference column order (Base + Engineered features)
    cols = base_cols + eng_cols
    # 2. Build a DataFrame for a test batch of 2 compounds (Ethanol & Benzene)
    df = smiles_toframe(["CCO","c1ccccc1"],cols)
    # 3. Assert that resulting DataFrame columns match the reference list and order exactly
    assert list(df.columns) == cols
    # 4. Assert that the number of rows equals the number of input SMILES strings (2)
    assert len(df) == 2