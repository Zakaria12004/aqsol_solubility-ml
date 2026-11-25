from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from src.pipeline.predict_pipeline import PredictPipeline

class PredictRequest(BaseModel):
    smiles: str = Field(min_length=1, max_length=2000, examples=["CCO"])

class PredictResponse(BaseModel):
    smiles: str
    canonical: str
    log_s: float
    model: str | None = None

class BatchRequest(BaseModel):
    smiles: list[str] = Field(min_length=1, max_length=100)

class BatchResponse(BaseModel):
    smiles: str
    canonical: str | None
    log_s: float | None
    error: str | None

def create_app(model_path: Path | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # AS Bag
        app.state.pipeline = PredictPipeline(model_path)
        yield

    app = FastAPI(title="Aqsol Solubility Api", version="0.1.0", lifespan=lifespan)

    @app.get("/health")
    def health(request: Request):
        return {'status': 'OK', 'model': request.app.state.pipeline.meta}

    @app.post("/predict", response_model=PredictResponse)
    def predict(body: PredictRequest, request: Request):
        pipe = request.app.state.pipeline
        result = pipe.predict([body.smiles])[0]
        if result.log_s is None:
            raise HTTPException(status_code=422, detail=f'invalid smiles: {body.smiles!r}')
        return PredictResponse(
            smiles = result.smiles,
            canonical = result.canonical,
            log_s = result.log_s,
            model = pipe.meta.get('model_name')
        )
    
    @app.post("/predict/batch", response_model=list[BatchResponse])
    def predict_batch(body: BatchRequest, request: Request):
        results = request.app.state.pipeline.predict(body.smiles)
        return [
            BatchResponse(smiles=r.smiles,canonical=r.canonical, log_s=r.log_s, error=r.error) 
                             for r in results
                             ]
    return app

app = create_app()
