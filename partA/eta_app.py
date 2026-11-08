import os
import time
import uuid
import threading
from typing import List

import joblib
import pandas as pd
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, PlainTextResponse
from pydantic import BaseModel, Field, model_validator

MODEL_PATH = os.getenv("ETA_MODEL", "data/eta_v1.joblib")
bundle = joblib.load(MODEL_PATH)  # loaded once at import
model = bundle["model"]
FEATURES = bundle["feature_columns"]
VERSION = bundle["version"]

app = FastAPI(title="SwiftParcel ETA")


class Delivery(BaseModel):
    distance_km: float = Field(ge=0.1, le=500)
    n_stops: int = Field(ge=1, le=60)
    hour: int = Field(ge=0, le=23)
    weekday: int = Field(ge=0, le=6)
    traffic_index: float = Field(ge=0, le=1)
    rain: int = Field(ge=0, le=1)
    weight_kg: float = Field(gt=0, le=1000)

    @model_validator(mode="after")
    def check_feasible(self):
        if self.distance_km > 150 and self.n_stops > 20:
            raise ValueError("infeasible delivery: distance_km > 150 and n_stops > 20")
        return self


class PredictRequest(BaseModel):
    instances: List[Delivery] = Field(min_length=1, max_length=500)


# --- metrics (hand written prometheus text) ---
BUCKETS = [0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0]
lock = threading.Lock()
req_counts = {}
bucket_counts = [0] * (len(BUCKETS) + 1)
lat_sum = 0.0
lat_count = 0


def record(path, status, secs):
    global lat_sum, lat_count
    with lock:
        req_counts[(path, status)] = req_counts.get((path, status), 0) + 1
        for i, b in enumerate(BUCKETS):
            if secs <= b:
                bucket_counts[i] += 1
        bucket_counts[-1] += 1
        lat_sum += secs
        lat_count += 1


@app.middleware("http")
async def request_id_and_metrics(request: Request, call_next):
    rid = request.headers.get("X-Request-ID") or str(uuid.uuid4())
    request.state.request_id = rid
    t0 = time.perf_counter()
    resp = await call_next(request)
    resp.headers["X-Request-ID"] = rid
    if request.url.path != "/metrics":
        record(request.url.path, resp.status_code, time.perf_counter() - t0)
    return resp


@app.exception_handler(RequestValidationError)
async def validation_handler(request: Request, exc: RequestValidationError):
    details = []
    for e in exc.errors():
        loc = [str(x) for x in e["loc"] if x != "body"]
        details.append({"field": ".".join(loc) or "body", "msg": e["msg"]})
    return JSONResponse(status_code=422, content={"error": "validation_failed", "details": details,
                                                  "request_id": request.state.request_id})


@app.post("/v1/models/eta:predict")
def predict(req: PredictRequest, request: Request):
    rid = request.state.request_id
    X = pd.DataFrame([d.model_dump() for d in req.instances])[FEATURES]
    try:
        preds = model.predict(X)
    except Exception:
        return JSONResponse(status_code=500, content={"error": "internal_error", "request_id": rid})
    return {"predictions": [round(float(p), 1) for p in preds], "model_version": VERSION, "request_id": rid}


@app.get("/healthz")
def healthz():
    return {"status": "ok", "model_version": VERSION}


@app.get("/metrics")
def metrics():
    lines = ["# HELP eta_requests_total Total HTTP requests",
             "# TYPE eta_requests_total counter"]
    with lock:
        for (path, status), n in sorted(req_counts.items()):
            lines.append(f'eta_requests_total{{path="{path}",status="{status}"}} {n}')
        lines += ["# HELP eta_request_latency_seconds Request latency",
                  "# TYPE eta_request_latency_seconds histogram"]
        for b, n in zip(BUCKETS, bucket_counts):
            lines.append(f'eta_request_latency_seconds_bucket{{le="{b}"}} {n}')
        lines.append(f'eta_request_latency_seconds_bucket{{le="+Inf"}} {bucket_counts[-1]}')
        lines.append(f"eta_request_latency_seconds_sum {lat_sum}")
        lines.append(f"eta_request_latency_seconds_count {lat_count}")
    return PlainTextResponse("\n".join(lines) + "\n", media_type="text/plain; version=0.0.4")
