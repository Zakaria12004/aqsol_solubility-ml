import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors, rdFingerprintGenerator

base_cols = [
    "MolWt",
    "MolLogP",
    "MolMR",
    "HeavyAtomCount",
    "NumHAcceptors",
    "NumHDonors",
    "NumHeteroatoms",
    "NumRotatableBonds",
    "NumValenceElectrons",
    "NumAromaticRings",
    "NumSaturatedRings",
    "NumAliphaticRings",
    "RingCount",
    "TPSA",
    "LabuteASA",
    "BalabanJ",
    "BertzCT",
]

eng_cols = [
    "TPSA_Density",
    "Total_HBonds",
    "Aromaticity_Ratio",
    "Flexibility",
    "Log_MolWt",
    "Log_TPSA",
    "Log_LabuteASA",
]

fp_bits = 1024
fp_cols = [f"fp_{i}" for i in range(fp_bits)]
morgan = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=fp_bits)


def compute_features(smiles: str, with_fp: bool = False) -> dict:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or mol.GetAtoms() == 0:
        raise ValueError(f"Invalid SMILES string: {smiles}")

    f = {name: getattr(Descriptors, name)(mol) for name in base_cols}

    f["TPSA_Density"] = f["TPSA"] / f["MolWt"]
    f["Total_HBonds"] = f["NumHDonors"] + f["NumHAcceptors"]
    f["Aromaticity_Ratio"] = f["NumAromaticRings"] / (f["RingCount"] + 1e-5)
    f["Flexibility"] = f["NumRotatableBonds"] / (f["HeavyAtomCount"] + 1e-5)
    f["Log_MolWt"] = np.log1p(f["MolWt"])
    f["Log_TPSA"] = np.log1p(f["TPSA"])
    f["Log_LabuteASA"] = np.log1p(f["LabuteASA"])

    if with_fp:
        bits = morgan.GetFingerprintAsNumPy(mol)
        f.update({f"fp_{i}": int(b) for i, b in enumerate(bits)})

    return f


def smiles_toframe(smiles_list, features) -> pd.DataFrame:
    with_fp = any(col.startswith("fp_") for col in features)
    row = [compute_features(s, with_fp=with_fp) for s in smiles_list]
    return pd.DataFrame(row)[list(features)]
