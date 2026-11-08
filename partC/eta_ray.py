import hashlib
import time
from pathlib import Path
from typing import Dict, List

import joblib
import pandas as pd
from fastapi import FastAPI, Request
from pydantic import BaseModel
from ray import serve
from ray.serve.handle import DeploymentHandle

DATA = Path(__file__).resolve().parent.parent / "data"

MODEL_CPUS = 0.25
ROUTER_CPUS = 0.1
CANDIDATE_AUTOSCALING = {
    "min_replicas": 1,
    "max_replicas": 3,
    "target_ongoing_requests": 2,
    "upscale_delay_s": 5,
    "downscale_delay_s": 30,
}


def bucket(customer_id: str) -> float:
    # stable across processes, unlike hash()
    h = hashlib.sha256(customer_id.encode()).hexdigest()[:16]
    return int(h, 16) / 16 ** 16


def pick_arm(customer_id: str, weight: float, beta: bool = False) -> str:
    if beta or bucket(customer_id) < weight:
        return "v2"
    return "v1"


@serve.deployment(ray_actor_options={"num_cpus": MODEL_CPUS}, max_ongoing_requests=16)
class EtaModel:
    def __init__(self, path: str, extra_work_ms: float = 0.0):
        b = joblib.load(path)
        self.model, self.cols, self.version = b["model"], b["feature_columns"], b["version"]
        self.extra_work_ms = extra_work_ms

    async def __call__(self, rows: List[Dict]):
        if self.extra_work_ms > 0:
            time.sleep(self.extra_work_ms / 1000)
        X = pd.DataFrame(rows)[self.cols]
        preds = [round(float(p), 1) for p in self.model.predict(X)]
        return {"predictions": preds, "model_version": self.version}


class Delivery(BaseModel):
    distance_km: float
    n_stops: int
    hour: int
    weekday: int
    traffic_index: float
    rain: int
    weight_kg: float


class RouteRequest(BaseModel):
    customer_id: str
    instances: List[Delivery]


api = FastAPI()


@serve.deployment(ray_actor_options={"num_cpus": ROUTER_CPUS})
@serve.ingress(api)
class Router:
    def __init__(self, v1: DeploymentHandle, v2: DeploymentHandle, weight: float):
        self.arms = {"v1": v1, "v2": v2}
        self.weight = weight

    @api.post("/v1/models/eta:predict")
    async def predict(self, req: RouteRequest, request: Request):
        beta = request.headers.get("X-Beta") == "1"
        arm = pick_arm(req.customer_id, self.weight, beta)
        out = await self.arms[arm].remote([d.model_dump() for d in req.instances])
        return {**out, "arm": arm, "customer_id": req.customer_id}

    @api.get("/healthz")
    async def healthz(self):
        return {"status": "ok", "weight": self.weight}


def build(weight=0.1, extra_work_ms=0.0):
    prod = EtaModel.options(name="EtaV1", num_replicas=2).bind(str(DATA / "eta_v1.joblib"), extra_work_ms)
    cand = EtaModel.options(name="EtaV2", autoscaling_config=CANDIDATE_AUTOSCALING).bind(
        str(DATA / "eta_v2.joblib"), extra_work_ms)
    return Router.bind(prod, cand, weight)
