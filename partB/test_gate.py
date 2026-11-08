import copy

from eta_mlflow import decide

PROD = {"mae": 10.0, "mae_rush": 12.0, "mae_rain": 11.0, "p95_ms": 3.0}


def cand(**kw):
    c = {"mae": 9.0, "mae_rush": 11.0, "mae_rain": 10.0, "p95_ms": 5.0}
    c.update(kw)
    return c


def test_clear_win_promotes():
    out = decide(PROD, cand())
    assert out["promote"] is True
    assert all(c["ok"] for c in out["criteria"].values())


def test_gain_just_inside():
    # 3.1% better than prod
    assert decide(PROD, cand(mae=9.69))["promote"] is True


def test_gain_just_outside():
    # only 2.9% better
    out = decide(PROD, cand(mae=9.71))
    assert out["promote"] is False
    assert out["criteria"]["mae_gain"]["ok"] is False


def test_worse_mae_blocks():
    assert decide(PROD, cand(mae=10.5))["promote"] is False


def test_p95_boundary():
    assert decide(PROD, cand(p95_ms=10.0))["promote"] is True
    out = decide(PROD, cand(p95_ms=10.01))
    assert out["promote"] is False
    assert out["criteria"]["p95_ms"]["ok"] is False


def test_rush_slice_boundary():
    # prod rush = 12, 5% allowance -> 12.6
    assert decide(PROD, cand(mae_rush=12.59))["promote"] is True
    out = decide(PROD, cand(mae_rush=12.61))
    assert out["promote"] is False
    assert out["criteria"]["rush_slice"]["ok"] is False


def test_rain_slice_boundary():
    # prod rain = 11, 5% allowance -> 11.55
    assert decide(PROD, cand(mae_rain=11.54))["promote"] is True
    out = decide(PROD, cand(mae_rain=11.56))
    assert out["promote"] is False
    assert out["criteria"]["rain_slice"]["ok"] is False
    assert out["criteria"]["mae_gain"]["ok"] is True


def test_custom_thresholds():
    assert decide(PROD, cand(), min_rel_gain=0.60)["promote"] is False
    assert decide(PROD, cand(p95_ms=20), max_p95_ms=25)["promote"] is True
    assert decide(PROD, cand(mae_rush=13.0), max_slice_regression=0.10)["promote"] is True


def test_pure_no_mutation():
    p, c = copy.deepcopy(PROD), cand()
    c_before = copy.deepcopy(c)
    first = decide(p, c)
    assert p == PROD and c == c_before
    assert decide(p, c) == first
