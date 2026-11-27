import sys
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import joblib
from rdkit import Chem

from src.config import DataConfig
from src.features import smiles_toframe
from src.logger import get_logger

logger = get_logger(__name__)


class InvalidSmileError(ValueError):
    pass


@dataclass(frozen=True)
class Prediction:
    smiles: str
    canonical: str | None
    log_s: float | None
    error: str | None = None


def Canonical(smiles) -> str | None:
    if not isinstance(smiles, str) or not smiles.strip():
        return None
    mol = Chem.MolFromSmiles(smiles.strip())
    return None if mol is None else Chem.MolToSmiles(mol)


class PredictPipeline:
    def __init__(self, model_path: Path | None = None):
        path = Path(model_path or DataConfig().model_path)
        if not path.exists():
            raise FileNotFoundError("model not found")
        bundle = joblib.load(path)
        features = bundle.get("features") or bundle.get("feature")
        if not features:
            raise KeyError("model bundle has no feature list")

        self.model = bundle["model"]
        self.features = list(features)
        self.meta = {
            k: bundle.get(k) for k in ("model_name", "feature_set", "cv_rmse", "created_at")
        }
        self._check_versions(bundle.get("versions", {}))

    @staticmethod
    def _check_versions(saved: dict) -> None:
        for name, built_with in saved.items():
            try:
                now = version(name)
            except PackageNotFoundError:
                now = "not installed"
            if now != built_with:
                logger.warning("%s: model built with %s, running %s", name, built_with, now)

    def predict(self, smiles: list[str]) -> list[Prediction]:
        canon = [Canonical(s) for s in smiles]
        results = [
            Prediction(s, c, None, "invalid Smile" if c is None else None)
            for s, c in zip(smiles, canon, strict=False)
        ]
        valid = [i for i, c in enumerate(canon) if c is not None]

        if not valid:
            return results

        X = smiles_toframe([canon[i] for i in valid], self.features)
        if len(X) != len(valid):
            raise RuntimeError(f"featurizer returned {len(X)} rows for {len(valid)} molecules")

        preds = self.model.predict(X[self.features])

        for i, p in zip(valid, preds, strict=False):
            results[i] = Prediction(smiles[i], canon[i], float(p))
        return results

    def predict_one(self, smiles: str) -> float:
        result = self.predict([smiles])[0]
        if result.log_s is None:
            raise InvalidSmileError(f"{smiles!r}: {result.error}")
        return result.log_s


def main():
    pipe = PredictPipeline()
    for r in pipe.predict(sys.argv[1:]):
        print(r.smiles, f"->{r.log_s:.2f}" if r.log_s is not None else r.error)


if __name__ == "__main__":
    main()
