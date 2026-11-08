import os
import sys
import time
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import eta_data  # noqa: E402

os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import mlflow  # noqa: E402
from mlflow.models import infer_signature  # noqa: E402
from mlflow.tracking import MlflowClient  # noqa: E402

NAME = "eta-model"
RUSH_HOURS = [7, 8, 9, 16, 17, 18, 19]


def setup():
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    mlflow.set_experiment("eta-serving")


class EtaPyfunc(mlflow.pyfunc.PythonModel):
    def load_context(self, context):
        import joblib
        b = joblib.load(context.artifacts["bundle"])
        self.model, self.cols, self.version = b["model"], b["feature_columns"], b["version"]

    def predict(self, context, model_input: pd.DataFrame, params=None):
        X = pd.DataFrame(model_input)[self.cols]
        p = self.model.predict(X)
        return pd.DataFrame({"eta_minutes": np.round(p, 1), "model_version": self.version})


def pinned_reqs():
    import sklearn, joblib
    return [f"mlflow=={mlflow.__version__}", f"scikit-learn=={sklearn.__version__}",
            f"pandas=={pd.__version__}", f"numpy=={np.__version__}", f"joblib=={joblib.__version__}"]


def register():
    setup()
    X = eta_data.make_data(200, seed=1)[eta_data.FEATURES].astype("float64")
    out_example = pd.DataFrame({"eta_minutes": [30.5], "model_version": ["v1"]})
    sig = infer_signature(X.head(5), out_example)
    client = MlflowClient()
    versions = {}
    for v in ["v1", "v2"]:
        with mlflow.start_run(run_name=f"eta-{v}"):
            mlflow.log_param("bundle_version", v)
            info = mlflow.pyfunc.log_model(
                name="model", python_model=EtaPyfunc(),
                artifacts={"bundle": str(ROOT / f"data/eta_{v}.joblib")},
                signature=sig, input_example=X.head(2),
                pip_requirements=pinned_reqs(), registered_model_name=NAME)
            versions[v] = info.registered_model_version
    client.set_registered_model_alias(NAME, "prod", versions["v1"])
    client.set_registered_model_alias(NAME, "candidate", versions["v2"])
    print_registry()


def print_registry():
    client = MlflowClient()
    aliases = client.get_registered_model(NAME).aliases
    print(f"{'version':>8} | alias      | bundle")
    for mv in sorted(client.search_model_versions(f"name='{NAME}'"), key=lambda m: int(m.version)):
        al = ",".join(a for a, ver in aliases.items() if str(ver) == str(mv.version)) or "-"
        run = client.get_run(mv.run_id)
        print(f"{mv.version:>8} | {al:10s} | {run.data.params.get('bundle_version')}")


def decide(prod, cand, min_rel_gain=0.03, max_p95_ms=10.0, max_slice_regression=0.05):
    rel_gain = (prod["mae"] - cand["mae"]) / prod["mae"]
    criteria = {
        "mae_gain": {"value": round(rel_gain, 4), "ok": rel_gain >= min_rel_gain},
        "p95_ms": {"value": round(cand["p95_ms"], 3), "ok": cand["p95_ms"] <= max_p95_ms},
        "rush_slice": {"value": round(cand["mae_rush"] / prod["mae_rush"] - 1, 4),
                       "ok": cand["mae_rush"] <= prod["mae_rush"] * (1 + max_slice_regression)},
        "rain_slice": {"value": round(cand["mae_rain"] / prod["mae_rain"] - 1, 4),
                       "ok": cand["mae_rain"] <= prod["mae_rain"] * (1 + max_slice_regression)},
    }
    return {"criteria": criteria, "promote": all(c["ok"] for c in criteria.values())}


def evaluate(m, df):
    X = df[eta_data.FEATURES].astype("float64")
    pred = m.predict(X)["eta_minutes"].to_numpy()
    err = np.abs(pred - df["eta_minutes"].to_numpy())
    rush = df["hour"].isin(RUSH_HOURS).to_numpy()
    rain = (df["rain"] == 1).to_numpy()
    times = []
    for i in range(200):
        t0 = time.perf_counter()
        m.predict(X.iloc[[i]])
        times.append((time.perf_counter() - t0) * 1000)
    return {"mae": float(err.mean()), "mae_rush": float(err[rush].mean()),
            "mae_rain": float(err[rain].mean()), "p95_ms": float(np.percentile(times, 95))}


def promotion_gate(**thresholds):
    setup()
    fresh = eta_data.make_data(2000, seed=99)
    metrics = {}
    for alias in ["prod", "candidate"]:
        m = mlflow.pyfunc.load_model(f"models:/{NAME}@{alias}")
        metrics[alias] = evaluate(m, fresh)
    result = decide(metrics["prod"], metrics["candidate"], **thresholds)
    result["metrics"] = {k: {kk: round(vv, 3) for kk, vv in v.items()} for k, v in metrics.items()}
    return result


def shadow(n=200, prod_url="http://127.0.0.1:5101/invocations", cand_url="http://127.0.0.1:5102/invocations"):
    rows = pd.read_csv(ROOT / "data/eta_fresh.csv")[eta_data.FEATURES].head(n).astype("float64")
    s = requests.Session()
    preds = {"prod": [], "candidate": []}
    lat = {"prod": [], "candidate": []}
    for rec in rows.to_dict(orient="records"):
        body = {"dataframe_records": [rec]}
        for arm, url in [("prod", prod_url), ("candidate", cand_url)]:
            t0 = time.perf_counter()
            r = s.post(url, json=body, timeout=10)
            lat[arm].append((time.perf_counter() - t0) * 1000)
            r.raise_for_status()
            preds[arm].append(r.json()["predictions"][0]["eta_minutes"])
    diff = np.abs(np.array(preds["prod"]) - np.array(preds["candidate"]))
    print(f"requests sent to each server: {n} (same rows, data/eta_fresh.csv head)")
    print(f"mean |prod - candidate|      : {diff.mean():.2f} min")
    print(f"share with diff > 10 min     : {100 * (diff > 10).mean():.1f} %  ({int((diff > 10).sum())}/{n})")
    print(f"max diff                     : {diff.max():.1f} min")
    for arm in lat:
        print(f"{arm:9s} p50 = {np.percentile(lat[arm], 50):.2f} ms, p95 = {np.percentile(lat[arm], 95):.2f} ms")


if __name__ == "__main__":
    import json
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["register", "gate", "shadow"])
    a = ap.parse_args()
    if a.cmd == "register":
        register()
    elif a.cmd == "gate":
        print("== default thresholds ==")
        print(json.dumps(promotion_gate(), indent=2))
        print("== min_rel_gain=0.60 ==")
        print(json.dumps(promotion_gate(min_rel_gain=0.60), indent=2))
    else:
        shadow()
