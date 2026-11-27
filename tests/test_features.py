import pytest

from src.features import base_cols, compute_features, eng_cols, smiles_toframe


def test_aspirin_molwt():
    """
    Chemical Calculation Accuracy Test:
    Verifies that compute_features calculates the molecular weight (MolWt) of Aspirin
    matching the theoretical value (180.16 g/mol) within a tight tolerance (abs=0.01).
    """

    f = compute_features("CC(=O)OC1=CC=CC=C1C(=O)O")

    assert f["MolWt"] == pytest.approx(180.16, abs=0.01)


def test_invalid_smiles():
    """
    Invalid Input Handling Test (Robustness Test):
    Ensures the function does not fail silently or return random values on invalid SMILES,
    but instead raises an explicit ValueError to be caught cleanly (e.g., HTTP 400 in API).
    """

    with pytest.raises(ValueError):
        compute_features("not_a_smile")


def test_smiles_toframe_columns():
    """
    DataFrame Structure & Column Order Alignment Test:
    A critical MLOps safeguard ensuring the DataFrame builder returns columns in the
    exact order expected by the trained model, preventing silent prediction shifts.
    """

    cols = base_cols + eng_cols

    df = smiles_toframe(["CCO", "c1ccccc1"], cols)

    assert list(df.columns) == cols

    assert len(df) == 2
