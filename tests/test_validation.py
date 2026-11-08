import pytest

OK = dict(t_b=8.0, t_w=6.0, r_f=5.0, L_g=0.0, t_g=5.0, d_h=0.0)


@pytest.mark.parametrize("change", [
    dict(t_b=25.0),                      # outside the accepted range
    dict(L_g=5.0),                       # gussets must be 0 or >= 10 mm
    dict(L_g=12.0),                      # gusset too small for the fillet (BracketParams.check)
    dict(L_g=30.0, family=dict(W=60.0)), # gusset too close to the plate edge
    dict(unknown=1.0),                   # extra fields are rejected
    dict(family=dict(W=200.0)),
    dict(family=dict(x_bolt=90.0, L_b=95.0)),
])
def test_invalid_designs_are_rejected(client, change):
    r = client.post("/predict", json={**OK, **change, "fea": "never"})
    assert r.status_code == 422, r.text


def test_missing_variable_is_rejected(client):
    body = {k: v for k, v in OK.items() if k != "t_b"}
    assert client.post("/predict", json=body).status_code == 422


def test_family_defaults_follow_the_shifted_family_rule():
    from service.app import Design
    p = Design(**OK, family=dict(H=104.0, x_bolt=76.0)).params()
    assert p["z_mount"] == 82.0 and p["L_b"] == 96.0 and p["W"] == 70.0
    assert "W" not in Design(**OK).params()


def test_valid_design_answers(client):
    r = client.post("/predict", json={**OK, "fea": "never"})
    assert r.status_code == 200
    d = r.json()
    assert d["status"] in ("surrogate", "low_confidence")
    assert 20 < d["prediction"]["f1_hz"] < 300
    assert set(d["uncertainty"]["all"]) == {"S1", "S2", "S3", "S4"}
    assert d["fea_job"] is None
    assert {"mesh", "graph", "model", "score", "total"} <= set(d["timing_ms"])
