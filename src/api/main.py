from __future__ import annotations

import logging
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse

from src.api.schemas import (ForecastRequest, ForecastResponse, HealthResponse, ModelInfo,
                             ModelsResponse, RecommendRequest, RecommendResponse)
from src.api.service import STEP, UNITS, ForecastService, InvalidRequest

MODEL_PATH = Path(os.environ.get("MODEL_PATH", "models/lgbm_api.pkl"))
LOG_PATH = Path("logs/api.log")
log = logging.getLogger("api")


def setup_logging() -> None:
    LOG_PATH.parent.mkdir(exist_ok=True)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    for handler in (logging.StreamHandler(), logging.FileHandler(LOG_PATH, encoding="utf-8")):
        handler.setFormatter(fmt)
        log.addHandler(handler)
    log.setLevel(logging.INFO)


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not log.handlers:
        setup_logging()
    if MODEL_PATH.exists():
        app.state.service = ForecastService.load(MODEL_PATH)
        log.info("моделі завантажено з %s", MODEL_PATH)
    else:
        app.state.service = None
        log.warning("файл моделей %s не знайдено: запустіть python -m experiments.export_models", MODEL_PATH)
    yield


app = FastAPI(title="Прогнозування навантаження серверної системи", version="1.0", lifespan=lifespan)


@app.middleware("http")
async def log_requests(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    log.info("%s %s -> %d (%.0f мс)", request.method, request.url.path, response.status_code,
             1000 * (time.perf_counter() - start))
    return response


@app.exception_handler(InvalidRequest)
async def invalid_request(request: Request, exc: InvalidRequest):
    log.warning("відхилено запит %s: %s", request.url.path, exc)
    return JSONResponse(status_code=422, content={"detail": str(exc)})


def service(request: Request) -> ForecastService:
    svc = request.app.state.service
    if svc is None:
        raise HTTPException(503, "моделі не завантажено")
    return svc


@app.get("/health", response_model=HealthResponse)
def health(request: Request):
    if request.app.state.service is None:
        return JSONResponse(status_code=503, content={"status": "models_not_loaded"})
    return {"status": "ok"}


@app.get("/models", response_model=ModelsResponse)
def models(request: Request):
    svc = service(request)
    meta, d = svc.meta, svc.decision
    return {
        "trained_at": meta["trained_at"],
        "train_period": meta["train_period"],
        "val_period": meta["val_period"],
        "min_history_points": svc.min_points,
        "models": [{"target": t, "unit": UNITS[t], "model": meta["model"],
                    "horizons_min": [5 * h for h in meta["horizons"]], "quantile": meta["quantile"],
                    "margin": d["margins"][t], "unit_size": d["units"][t]} for t in meta["targets"]],
    }


@app.post("/forecast", response_model=ForecastResponse)
def forecast(body: ForecastRequest, request: Request):
    svc = service(request)
    history = svc.prepare([p.model_dump() for p in body.history])
    result = svc.forecast(history, body.target, body.horizons)
    log.info("прогноз %s: %d точок історії, відновлено %d", body.target, len(body.history),
             len(history.repaired))
    return {"target": body.target, "unit": UNITS[body.target], "origin": history.data.index[-1],
            "repaired_points": history.repaired, "forecasts": result}


@app.post("/recommend", response_model=RecommendResponse)
def recommend(body: RecommendRequest, request: Request):
    svc = service(request)
    history = svc.prepare([p.model_dump() for p in body.history])
    rec, margin = svc.recommend(history, body.target, body.current_units, body.minutes_since_last_action)
    origin = history.data.index[-1]
    log.info("рекомендація %s: %s %d од. -> %d од.", body.target, rec.action, rec.units, rec.capacity_units)
    return {"target": body.target, "unit": UNITS[body.target], "origin": origin,
            "for_time": origin + svc.decision["lead_steps"] * STEP,
            "action": rec.action, "units": rec.units, "capacity_units": rec.capacity_units,
            "required_units": rec.required_units, "unit_size": svc.decision["units"][body.target],
            "forecast_upper": rec.forecast, "margin": margin, "explanation": rec.explanation,
            "repaired_points": history.repaired}
