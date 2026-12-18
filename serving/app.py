from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException

from src.api.schemas import HealthResponse, PredictionResponse, TicketRequest
from src.inference.predictor import TicketPredictor
from src.config import load_config


@asynccontextmanager
async def lifespan(app: FastAPI):
    config = load_config()
    app.state.predictor = TicketPredictor(
        artifacts_dir=config["paths"]["artifacts_dir"],
        max_len=config["data"]["max_len"],
    )
    yield


app = FastAPI(title="Support Ticket Router API", lifespan=lifespan)


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(status="ok")


@app.post("/predict", response_model=PredictionResponse)
def predict(request: TicketRequest) -> PredictionResponse:
    predictor: TicketPredictor | None = getattr(app.state, "predictor", None)
    if predictor is None:
        raise HTTPException(status_code=503, detail="Model predictor is not loaded.")

    try:
        result = predictor.predict(subject=request.subject, body=request.body)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return PredictionResponse(**result)
