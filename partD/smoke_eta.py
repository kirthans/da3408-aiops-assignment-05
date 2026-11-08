import argparse
import math
import sys
import time

import numpy as np
import requests

BASE = {"distance_km": 20.0, "n_stops": 5, "hour": 11, "weekday": 2,
        "traffic_index": 0.3, "rain": 0, "weight_kg": 8.0}


def row(**kw):
    r = dict(BASE)
    r.update(kw)
    return r


class Smoke:
    def __init__(self, url):
        self.url = url.rstrip("/")
        self.pred_url = self.url + "/v1/models/eta:predict"
        self.s = requests.Session()
        self.results = []

    def predict(self, rows):
        r = self.s.post(self.pred_url, json={"instances": rows}, timeout=10)
        r.raise_for_status()
        return r.json()["predictions"]

    def check(self, name, fn):
        try:
            ok, info = fn()
        except Exception as e:
            ok, info = False, f"error: {type(e).__name__}: {e}"
        self.results.append(ok)
        print(f"[{'PASS' if ok else 'FAIL'}] {name} -- {info}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True, help="base url, e.g. http://localhost:8000")
    ap.add_argument("--expect-version", required=True)
    ap.add_argument("--max-p95-ms", type=float, default=80.0)
    a = ap.parse_args()
    sm = Smoke(a.url)

    def health():
        j = sm.s.get(sm.url + "/healthz", timeout=5).json()
        return j.get("status") == "ok" and j.get("model_version") == a.expect_version, j

    def valid_batch():
        rows = [row(distance_km=d) for d in (5, 25, 60)]
        r = sm.s.post(sm.pred_url, json={"instances": rows}, timeout=10)
        j = r.json()
        preds = j.get("predictions", [])
        ok = (r.status_code == 200 and len(preds) == 3 and "X-Request-ID" in r.headers
              and j.get("model_version") == a.expect_version
              and all(math.isfinite(p) and 0 < p < 1000 for p in preds))
        return ok, f"status={r.status_code} preds={preds}"

    def invalid():
        codes = [sm.s.post(sm.pred_url, json={"instances": [row(hour=30)]}, timeout=5).status_code,
                 sm.s.post(sm.pred_url, json={"instances": []}, timeout=5).status_code,
                 sm.s.post(sm.pred_url, json={"instances": [row(distance_km=200, n_stops=30)]}, timeout=5).status_code]
        return codes == [422, 422, 422], f"codes={codes}"

    def monotone(field, values):
        def fn():
            preds = sm.predict([row(**{field: v}) for v in values])
            ok = all(b >= a_ for a_, b in zip(preds, preds[1:]))
            return ok, f"{field}={values} -> {preds}"
        return fn

    def latency():
        times = []
        for _ in range(50):
            t0 = time.perf_counter()
            sm.predict([BASE])
            times.append((time.perf_counter() - t0) * 1000)
        p95 = float(np.percentile(times, 95))
        return p95 <= a.max_p95_ms, f"p95={p95:.1f} ms (limit {a.max_p95_ms})"

    sm.check("health + version", health)
    sm.check("valid batch", valid_batch)
    sm.check("invalid input -> 422", invalid)
    sm.check("sanity: longer distance not faster", monotone("distance_km", [5, 20, 50, 100]))
    sm.check("sanity: more traffic not faster", monotone("traffic_index", [0.0, 0.5, 1.0]))
    sm.check("sanity: more stops not faster", monotone("n_stops", [1, 5, 10, 20]))
    sm.check("latency p95", latency)

    passed = sum(sm.results)
    print(f"{passed}/{len(sm.results)} checks passed")
    sys.exit(0 if passed == len(sm.results) else 1)


if __name__ == "__main__":
    main()
