import os
import sys
from pathlib import Path

import pandas as pd
import streamlit as st
from rdkit import Chem
from rdkit.Chem import QED, Crippen, Descriptors, Draw, Lipinski, rdMolDescriptors

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

API_URL = os.getenv("API_URL")
TEST_RMSE = 1.16
BASRLINE_RMSE = 2.29
MAX_BATCH = 1000

EXAMPLES = {
    "Ethanol": "CCO",
    "Paracetamol": "CC(=O)NC1=CC=C(O)C=C1",
    "Ibuprofen": "CC(C)CC1=CC=C(C=C1)C(C)C(=O)O",
    "Naphthalene": "C1=CC=C2C=CC=CC2=C1",
}

BANDS = [(-1, "High"), (-3, "Moderate"), (-5, "Low")]
st.markdown(
    """
    <style>
      .block-container {padding-top: 2.2rem; max-width: 1100px;}
      h1 {font-weight: 600; letter-spacing: -0.5px;}
      [data-testid="stMetricValue"] {font-size: 1.8rem;}
      footer, #MainMenu {visibility: hidden;}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_pipeline():
    from src.pipeline.predict_pipeline import PredictPipeline

    return PredictPipeline()


def predict(smiles: list[str]) -> list[dict]:
    if API_URL:
        import requests

        out = []
        for i in range(0, len(smiles), 100):
            r = requests.post(
                f"{API_URL}/predict/batch", json={"smiles": smiles[i : i + 100]}, timeout=60
            )
            r.raise_for_status()
            for item in r.json():
                item.setdefault("canonical_smiles", item.get("canonical"))
                out.append(item)
        return out
    res = load_pipeline().predict(smiles)
    return [
        {"smiles": x.smiles, "canonical_smiles": x.canonical, "log_s": x.log_s, "error": x.error}
        for x in res
    ]


def bands(log_s: float) -> str:
    for num, name in BANDS:
        if log_s >= num:
            return name
    return "Very Low"


def fmt(x: float) -> str:
    return f"{x:.3g}"


def esol(logp: float, mw: float, rotb: int, arom_prop: float) -> float:
    return 0.16 - 0.63 * logp - 0.0062 * mw + 0.066 * rotb - 0.74 * arom_prop


def mol_props(canonical: str) -> dict:
    mol = Chem.MolFromSmiles(canonical)
    mw = Descriptors.MolWt(mol)
    logp = Crippen.MolLogP(mol)
    hbd = Lipinski.NumHDonors(mol)
    hba = Lipinski.NumHAcceptors(mol)
    rotb = rdMolDescriptors.CalcNumRotatableBonds(mol)
    heavy = mol.GetNumHeavyAtoms()
    arom_prop = sum(a.GetIsAromatic() for a in mol.GetAtoms()) / heavy if heavy else 0.0
    violations = [
        name
        for name, bad in [
            ("MW > 500", mw > 500),
            ("LogP > 5", logp > 5),
            ("HBD > 5", hbd > 5),
            ("HBA > 10", hba > 10),
        ]
        if bad
    ]
    return {
        "mol": mol,
        "mw": mw,
        "logp": logp,
        "tpsa": rdMolDescriptors.CalcTPSA(mol),
        "formula": rdMolDescriptors.CalcMolFormula(mol),
        "hbd": hbd,
        "hba": hba,
        "violations": violations,
        "qed": QED.qed(mol),
        "esol": esol(logp, mw, rotb, arom_prop),
    }


def use_examples():
    st.session_state["smiles"] = EXAMPLES.get(st.session_state["example"], "")


st.session_state.setdefault("history", [])
st.session_state.setdefault("last", None)

with st.sidebar:
    st.header("About The Model")
    st.write("CatBoost Regressor on RDkit Descriptors and FingerPrints")
    st.metric("Test RMSE (Scaffold Split)", f"{TEST_RMSE:.2f}")
    st.metric("BaseLine RMSE", f"{BASRLINE_RMSE:.2f}")

st.title("Aqueous solubility predictor")
st.write("Estimate logS (mol/L, water, about 25 C) from a SMILES string")

tab_single, tab_batch = st.tabs(["Single Molecule", "Batch (CSV)"])

with tab_single:
    st.selectbox("Examples", ["(none)"] + list(EXAMPLES), key="example", on_change=use_examples)
    st.text_input("Smiles", key="smiles", placeholder="CCO")

    if st.button("Predict", type="primary"):
        smi = st.session_state["smiles"].strip()
        if smi:
            with st.spinner("Computing"):
                res = predict([smi])[0]
                if res["log_s"] is None:
                    st.session_state["last"] = {"error": True, "smiles": smi}
                else:
                    st.session_state["last"] = {
                        "error": False,
                        **res,
                        **mol_props(res["canonical_smiles"]),
                    }
                    st.session_state["history"].insert(
                        0,
                        {
                            "SMILES": res["canonical_smiles"],
                            "Log_S": round(res["log_s"], 2),
                            "MW": round(st.session_state["last"]["mw"], 2),
                            "Class": bands(res["log_s"]),
                        },
                    )
    last = st.session_state["last"]
    if last and last["error"]:
        st.error(f"Could not parse this SMILES string: {last['smiles']}")
    elif last:
        c1, c2, c3 = st.columns(3)
        c1.metric("Predicted logS", f"{last['log_s']:.2f}", help="mol/L")
        c1.caption(f"Solubility band: {bands(last['log_s'])}")
        c2.metric("Molecular weight", f"{last['mw']:.2f} g/mol")
        c2.caption(last["formula"])
        c3.metric("Calculated logP", f"{last['logp']:.2f}")
        c3.caption(f"TPSA: {last['tpsa']:.1f}")
        st.caption(
            f"Typical error about +/- {TEST_RMSE:.1f} log units. "
            "Bands are approximate display labels."
        )
        st.subheader("Other Units")
        conc = 10 ** last["log_s"]
        u1, u2, u3, u4 = st.columns(4)
        u1.metric("mol/L", fmt(conc))
        u2.metric("g/L", fmt(conc * last["mw"]))
        u3.metric("mg/mL", fmt(conc * last["mw"]))
        u4.metric("µM", fmt(conc * 1e6))

        st.subheader("Model vs ESOL")
        e1, e2, e3 = st.columns(3)
        e1.metric("My Model", f"{last['log_s']:.2f}")
        e2.metric("ESOL", f"{last['esol']:.2f}")
        e3.metric("Difference", f"{last['log_s'] - last['esol']:+.2f}")
        st.caption(
            "ESOL is a classic 4-descriptor linear equation (Delaney, 2004). "
            "Here it uses RDKit's Crippen logP, so numbers differ a little from the paper. "
            "A big gap means look closer; neither value is ground truth."
        )

        st.subheader("Drug-likeness")
        d1, d2 = st.columns(2)
        d1.metric("QED", f"{last['qed']:.2f}", help="0 to 1, higher = more drug-like")
        n_bad = len(last["violations"])
        if n_bad <= 1:
            d1.success(f"Passes Lipinski's rule of five ({n_bad} violation)")
        else:
            d1.warning("Fails Lipinski: " + ", ".join(last["violations"]))
        d2.dataframe(
            pd.DataFrame(
                {
                    "Property": ["MW", "LogP", "HBD", "HBA"],
                    "Value": [
                        round(last["mw"], 1),
                        round(last["logp"], 2),
                        last["hbd"],
                        last["hba"],
                    ],
                    "Limit": ["<= 500", "<= 5", "<= 5", "<= 10"],
                }
            ),
            hide_index=True,
        )

        left, right = st.columns(2)
        with left:
            st.subheader("2D structure")
            st.image(Draw.MolToImage(last["mol"], size=(420, 320)))
        with right:
            st.subheader("session history")
            st.dataframe(pd.DataFrame(st.session_state["history"]), hide_index=True)
            if st.button("Clear History"):
                st.session_state["history"] = []
                st.rerun()
with tab_batch:
    st.write(f"Upload a CSV with a column named `smiles` (up to {MAX_BATCH} rows).")
    up = st.file_uploader("CSV File", type="csv")
    if up is not None:
        df = pd.read_csv(up)
        col = next((c for c in df.columns if c.lower() == "smiles"), None)
        if col is None:
            st.error("No `smiles` column found.")
        else:
            df = df.head(MAX_BATCH)
            with st.spinner("Computing..."):
                res = predict(df[col].astype(str).tolist())
            out = df.copy()
            out["canonical_smiles"] = [r["canonical_smiles"] for r in res]
            out["log_s"] = [r["log_s"] for r in res]
            out["error"] = [r["error"] for r in res]
            st.dataframe(out)
            st.download_button(
                "Download Results", out.to_csv(index=False), "predictions.csv", "text/csv"
            )
