import sys
import time
from pathlib import Path

import ray
import requests
from ray import serve

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import eta_ray  # noqa: E402

PORT = 8100
URL = f"http://127.0.0.1:{PORT}/v1/models/eta:predict"
ROW = {"distance_km": 18.0, "n_stops": 6, "hour": 8, "weekday": 2,
       "traffic_index": 0.4, "rain": 1, "weight_kg": 7.5}
IDS = [f"cust-{i:04d}" for i in range(1000)]
sess = requests.Session()


def call(cid, beta=False):
    headers = {"X-Beta": "1"} if beta else {}
    r = sess.post(URL, json={"customer_id": cid, "instances": [ROW]}, headers=headers, timeout=30)
    r.raise_for_status()
    body = r.json()
    assert body["arm"] == body["model_version"], body
    return body["arm"]


def deploy(weight):
    serve.run(eta_ray.build(weight=weight), name="default", route_prefix="/")
    time.sleep(2)


def show_status():
    st = serve.status().applications["default"]
    for name, d in st.deployments.items():
        print(f"  {name:8s} status={d.status} replicas={dict(d.replica_states)}")


def main():
    ray.init(num_cpus=2, include_dashboard=False, log_to_driver=False, logging_level="ERROR",
             runtime_env={"env_vars": {"PYTHONPATH": str(HERE)}})
    serve.start(http_options={"host": "127.0.0.1", "port": PORT}, logging_config={"log_level": "WARNING"})
    print(f"ray cluster CPUs: {ray.cluster_resources().get('CPU')}")
    print(f"CPU per model replica = {eta_ray.MODEL_CPUS}, router = {eta_ray.ROUTER_CPUS}")
    worst = eta_ray.ROUTER_CPUS + 2 * eta_ray.MODEL_CPUS + eta_ray.CANDIDATE_AUTOSCALING["max_replicas"] * eta_ray.MODEL_CPUS
    print(f"worst case CPU use (router + 2 prod + 3 candidate) = {worst:.2f} <= 2")
    assert worst <= 2
    print(f"candidate autoscaling_config = {eta_ray.CANDIDATE_AUTOSCALING}")

    deploy(0.2)
    show_status()

    print("\n(a) share of 1000 customers routed to candidate, weight=0.2")
    first = {cid: call(cid) for cid in IDS}
    share = sum(a == "v2" for a in first.values()) / len(IDS)
    print(f"  v2 share = {share:.3f} ({sum(a == 'v2' for a in first.values())}/1000)")
    assert abs(share - 0.2) <= 0.04
    print("  PASS")

    print("\n(b) 200 customers called again get the same arm")
    sample = IDS[:200]
    same = sum(call(cid) == first[cid] for cid in sample)
    print(f"  same arm: {same}/200")
    assert same == 200
    print("  PASS")

    print("\n(c) delete the app, redeploy the identical app, call the 200 again")
    serve.delete("default")
    time.sleep(3)
    deploy(0.2)
    show_status()
    same = sum(call(cid) == first[cid] for cid in sample)
    print(f"  same arm after redeploy: {same}/200")
    assert same == 200
    print("  PASS")

    print("\n(d) raise weight 0.2 -> 0.5")
    deploy(0.5)
    second = {cid: call(cid) for cid in IDS}
    was_v2 = [c for c in IDS if first[c] == "v2"]
    moved_back = [c for c in was_v2 if second[c] == "v1"]
    new_share = sum(a == "v2" for a in second.values()) / len(IDS)
    moved_up = sum(first[c] == "v1" and second[c] == "v2" for c in IDS)
    print(f"  v2 share now = {new_share:.3f}; v1->v2 moves = {moved_up}; v2->v1 moves = {len(moved_back)} "
          f"(out of {len(was_v2)} previously on v2)")
    assert len(moved_back) == 0
    print("  PASS")

    print("\n(e) X-Beta: 1 forces candidate for 50 requests from customers normally on v1")
    v1_customers = [c for c in IDS if second[c] == "v1"][:50]
    forced = sum(call(c, beta=True) == "v2" for c in v1_customers)
    without = sum(call(c) == "v1" for c in v1_customers)
    print(f"  with header -> v2: {forced}/50 ; same customers without header -> v1: {without}/50")
    assert forced == 50 and without == 50
    print("  PASS")

    print("\nall 5 checks passed")
    serve.shutdown()
    ray.shutdown()


if __name__ == "__main__":
    main()
