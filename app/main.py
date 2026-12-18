"""Serve the saved ETA and cancellation pipelines and the Part D assistant."""

import logging
import math
from contextlib import asynccontextmanager
from pathlib import Path
from time import perf_counter

import pandas as pd
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from app.schemas import OrderInput, SupportInput
from app.dashboard_data import dashboard_data
from mlops.artifacts import MODEL_VERSION, RAW_INPUTS, cancel_probabilities, eta_validation_rmse, load_models
from mlops.monitoring import PredictionMonitor

PREDICTION_PATHS = {"/predict/eta", "/predict/cancel-risk", "/support/ask"}
REFUSAL = "I don't have information about that. Please contact support."
LOGGER = logging.getLogger(__name__)


def load_support():
    answer = None
    try:
        from app.support_assistant import answer, load_support_config
        from app.local_model import load_model
        from app.retrieval import initialize_retrieval, prepare_cached_reranker

        config = load_support_config()
        resources = initialize_retrieval(local_only=True)
        if config["retriever"] == "Re-ranked":
            prepare_cached_reranker()
        model = load_model()
        LOGGER.info("Support retriever: %s, index: %s, local model available: %s",
                    config["retriever"], resources["backend"]["name"], model["available"])
        return answer, config
    except Exception as error:
        LOGGER.warning("Support resources unavailable (%s)", type(error).__name__)
        return answer, None


@asynccontextmanager
async def lifespan(app):
    app.state.eta, app.state.cancel, settings = load_models()
    app.state.threshold = settings["threshold"]
    app.state.eta_rmse = eta_validation_rmse()
    app.state.monitor = app.state.monitor_factory()
    app.state.support, app.state.support_config = load_support()
    yield


TITLE = "Zomato Order Intelligence Platform: Delivery-Time, Cancellation-Risk and Support-Assistant System"
STATIC = Path(__file__).resolve().parent / "static"
app = FastAPI(
    title=TITLE,
    description="Academic capstone for order prediction and policy support. Independent of Zomato.",
    lifespan=lifespan,
)
app.state.monitor_factory = PredictionMonitor
app.mount("/dashboard/assets", StaticFiles(directory=STATIC), name="dashboard_assets")


@app.get("/dashboard", include_in_schema=False)
def dashboard():
    return FileResponse(STATIC / "dashboard.html", media_type="text/html")


@app.get("/dashboard/data", include_in_schema=False)
def dashboard_results():
    return dashboard_data()


@app.exception_handler(RequestValidationError)
async def invalid_request(request, error):
    # Pydantic errors can contain the original input. Return field errors only.
    known_fields = {*RAW_INPUTS, "body", "question"}
    details = [
        {"loc": [part for part in item["loc"] if part in known_fields], "type": item["type"]}
        for item in error.errors()
    ]
    return JSONResponse(status_code=422, content={"detail": details})


@app.middleware("http")
async def monitor_prediction(request, call_next):
    path = request.url.path
    if request.method != "POST" or path not in PREDICTION_PATHS:
        return await call_next(request)
    started = perf_counter()
    try:
        response = await call_next(request)
    except Exception as error:
        LOGGER.error("Prediction failed at %s (%s)", path, type(error).__name__)
        response = JSONResponse(status_code=500, content={"detail": "Prediction unavailable."})
    prediction, confidence = getattr(request.state, "observation", (None, None))
    request.app.state.monitor.record(path, (perf_counter() - started) * 1000,
                                     response.status_code, prediction, confidence,
                                     backend_error=getattr(request.state, "backend_error", False))
    return response


@app.get("/")
def welcome():
    return {"message": f"Welcome to the {TITLE}"}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/info")
def info(request: Request):
    return {
        name: {
            "model_name": type(pipeline.steps[-1][1]).__name__,
            "model_version": MODEL_VERSION,
            "input_features": RAW_INPUTS,
        }
        for name, pipeline in [("eta", request.app.state.eta), ("cancel_risk", request.app.state.cancel)]
    }


@app.post("/predict/eta")
def predict_eta(order: OrderInput, request: Request):
    state = request.app.state
    minutes = float(state.eta.predict(pd.DataFrame([order.model_dump()]))[0])
    if not math.isfinite(minutes) or minutes <= 0:
        raise ValueError("Invalid ETA")
    result = {"eta_minutes": minutes}
    request.state.observation = result, state.eta_rmse
    return {**result, "model_version": MODEL_VERSION}


@app.post("/predict/cancel-risk")
def predict_cancel(order: OrderInput, request: Request):
    state = request.app.state
    probability = float(cancel_probabilities(state.cancel, pd.DataFrame([order.model_dump()]))[0])
    if not 0 <= probability <= 1:
        raise ValueError("Invalid cancellation probability")
    flag = int(probability >= state.threshold)
    result = {"cancel_probability": probability, "flag": flag}
    request.state.observation = result, probability if flag else 1 - probability
    return {**result, "threshold": state.threshold, "model_version": MODEL_VERSION}


@app.post("/support/ask")
def ask_support(body: SupportInput, request: Request):
    state = request.app.state
    result = {
        "answer": REFUSAL, "refused": True, "sources": [],
        "input_guard": "unavailable", "threshold_guard": "not_run", "output_guard": "not_run",
    }
    score = None
    backend_error = state.support is None
    if state.support is not None:
        try:
            answer = state.support(body.question, state.support_config, state.support_config is not None)
            guards = answer["guardrail_decisions"]
            score = guards.get("dense_similarity")
            blocked = guards["harmful"]["action"] != "allow" or guards.get("injection", {}).get("blocked")
            backend_error = state.support_config is None and not blocked
            result = {
                "answer": answer["answer"], "refused": answer["refused"], "sources": answer["sources"],
                "input_guard": "block" if blocked else "allow",
                "threshold_guard": "not_run" if score is None else (
                    "pass" if score >= state.support_config["threshold"] else "refuse"
                ),
                "output_guard": {True: "filtered", False: "pass"}.get(guards.get("output_filtered"), "not_run"),
            }
        except Exception as error:
            LOGGER.warning("Support request unavailable (%s)", type(error).__name__)
            backend_error = True
            score = None
    request.state.backend_error = backend_error
    request.state.observation = {"refused": result["refused"]}, score
    return result

