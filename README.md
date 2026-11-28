# Aqsol: predicting how well a molecule dissolves in water

[![CI](https://github.com/Zakaria12004/aqsol_solubility-ml/actions/workflows/ci.yml/badge.svg)](https://github.com/Zakaria12004/aqsol_solubility-ml/actions/workflows/ci.yml)

You type a molecule as a SMILES string (for example `CCO` for ethanol) and the model predicts its
aqueous solubility as **LogS**, the log10 of mol/L. A higher LogS means it dissolves more easily.

**Try It:** https://aqsol-solubility-ml.streamlit.app/
![The web app](docs/Screenshot%202026-11-28%20102356.png)


## Results

| Models | Error (RMSE, in Logs units) |
|---|---|
| Always predict the average (baseline) | 2.29 |
| my model (CatBoost) | **1.17** on the test set

So the models cuts the error of the simple base line roughly in half

How I measured it:
- The test set is a **scaffold split**: molecules with the same core structure stay on the same side.
  This is harder than a random split, but it is closer to the real use case, which is predicting
  molecules the model has not seen anything similar to.
- I touched the test set once, at the end. All model and feature choices were made with
  cross-validation on the training data only (CV RMSE 1.10, with a spread of about 0.12 between folds).
- Other test metrics: MAE 0.82, R² 0.80.
- The model in this repo is retrained on train + test, so these numbers describe the version trained on the training split only.

## How it works

1. **Features.** From each SMILES I compute RDKit descriptors, a few features of my own, and a
   1024-bit Morgan fingerprint (1048 features in total). Adding the fingerprint gave a better
   score than descriptors alone for every model I tried.
2. **One feature function for training and serving.** The API and the web app use the same
   function as training. If they computed features differently, the model would silently give
   wrong answers in production.
3. **Honest validation.** Scaffold split plus grouped cross-validation, as described above.
4. **Experiment tracking.** Every run is logged to MLflow (settings, scores, the comparison
   table and the model), and the chosen model is versioned in the MLflow model registry.
5. **API.** FastAPI loads the saved model once when it starts. It has `/predict` for one
   molecule and `/predict/batch` for many. A bad SMILES returns a clear error and does not crash
   the service. It is packaged in a Docker image.
6. **Web app.** Streamlit shows the prediction. It also shows molecular weight, logP,
   Lipinski's rule of five, QED, a classic ESOL estimate for comparison, and the solubility in
   several units. Those extra values are calculated with RDKit and are not model output.
7. **Tests and CI.** pytest covers the features, the prediction pipeline and the API. On every
   push, GitHub Actions runs ruff and pytest, builds the Docker image and checks that it starts.

## Tech stack

| Part | Tools |
|---|---|
| Chemistry and features | RDKit |
| Models | CatBoost, scikit-learn |
| Experiment tracking | MLflow |
| API | FastAPI, Pydantic, Uvicorn |
| Web app | Streamlit |
| Packaging | Docker |
| Quality | pytest, ruff, GitHub Actions |

Dependency versions are pinned in the requirements files, and the project runs on Python 3.14.

## Run it

Web app:
  
```bash
git clone https://github.com/Zakaria12004/aqsol_solubility-ml.git
cd aqsol_solubility-ml
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt streamlit
streamlit run app/streamlit_app.py
```

API (needs Docker):

```bash
docker build -t aqsol-api .
docker run --rm -p 8000:8000 aqsol-api
```

Then open http://localhost:8000/docs to try the endpoints in the browser, or call it directly:
```bash
curl -X POST http://localhost:8000/predict \
      -H "Content-Type: application/json" \
      -d '{"smiles": "CCO"}'
```

## Retrain

    python -m src.pipeline.train_pipeline                    # logs the run to MLflow
    mlflow ui --backend-store-uri sqlite:///mlflow.db        # browse the runs
    python -m src.pipeline.predict_pipeline CCO c1ccccc1     # predict from the command line
    python -m pytest -q                                      # run the tests

## Intended use and limitations

This is a learning project and a screening-style estimate. Do not use it for safety, dosing
or any real chemical decision.

- **Molecules unlike the training data can be badly wrong.** For PFOA, a perfluorinated acid,
  the model predicts -4.46 while published values are roughly -1.6 to -2.1. There are very few
  molecules like it in the data.
- It predicts for water at about 25 C. Temperature, pH and salts are not part of the model.

## What I learned

- A good score on a random split can be misleading. The split has to match how the model will be used.
- Keeping the test set untouched until the end is harder than it sounds, because every look at it is a leak.
- The same code has to build the features in training and in serving, or the model fails silently.
- Experiment tracking is only useful if every run logs the same things, so runs can be compared later.
- Writing tests for the API and the pipeline caught mistakes that looked fine when I ran the app by hand.

## Data

AqSolDB: Sorkun, Khetan and Er, *AqSolDB, a curated reference set of aqueous solubility and 2D
descriptors for a diverse set of compounds*, Scientific Data 6, 143 (2019).

## Author

Zakaria, [GitHub](https://github.com/Zakaria12004)