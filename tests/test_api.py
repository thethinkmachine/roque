import pytest
from fastapi.testclient import TestClient

from roque.api import app

PROMPT = "Explain vector databases"


@pytest.fixture
def client(trained_checkpoint, fake_encoder, monkeypatch):
    monkeypatch.setenv("ROQUE_CHECKPOINT", str(trained_checkpoint))
    with TestClient(app) as c:
        yield c


def test_ready_and_health_when_checkpoint_loaded(client):
    assert client.get("/ready").status_code == 200
    health = client.get("/health").json()
    assert health["status"] == "ok" and health["model_loaded"] is True
    assert isinstance(health["calibrated_threshold"], float)


def test_route_ranks_all_models_by_utility(client):
    body = client.post("/route", json={"prompt": PROMPT}).json()
    ranking = body["ranking"]
    assert len(ranking) == 3
    assert body["selected_model"] == ranking[0]["model"]
    utilities = [r["utility"] for r in ranking]
    assert utilities == sorted(utilities, reverse=True)
    assert all("cost_per_1k_tokens" in r for r in ranking)


def test_route_rejects_unknown_candidates(client):
    r = client.post("/route", json={"prompt": PROMPT, "candidate_models": ["provider/nope"]})
    assert r.status_code == 400


def test_route_rejects_empty_candidate_list(client):
    # Regression: an empty list used to fall back silently to every trained model.
    r = client.post("/route", json={"prompt": PROMPT, "candidate_models": []})
    assert r.status_code == 400


def test_route_rejects_duplicate_candidates(client):
    r = client.post(
        "/route",
        json={"prompt": PROMPT, "candidate_models": ["provider/model-mid", "provider/model-mid"]},
    )
    assert r.status_code == 400


def test_cost_budget_filters_candidates(client):
    body = client.post("/route", json={"prompt": PROMPT, "max_cost_per_1k_tokens": 0.002}).json()
    assert [r["model"] for r in body["ranking"]] == ["provider/model-budget"]
    assert body["selected_model"] == "provider/model-budget"


def test_cost_budget_with_no_survivors_is_422(client):
    r = client.post("/route", json={"prompt": PROMPT, "max_cost_per_1k_tokens": 0.0001})
    assert r.status_code == 422


def test_cost_weight_can_override_quality(client):
    # Cost penalty of 1000 per unit dwarfs any utility difference, so the cheapest model wins.
    body = client.post("/route", json={"prompt": PROMPT, "cost_weight": 1000}).json()
    assert body["selected_model"] == "provider/model-budget"
    scores = [r["score"] for r in body["ranking"]]
    assert scores == sorted(scores, reverse=True)


def test_unloaded_service_is_live_but_not_ready(tmp_path, monkeypatch):
    monkeypatch.setenv("ROQUE_CHECKPOINT", str(tmp_path / "missing.pt"))
    with TestClient(app) as c:
        assert c.get("/health").json()["model_loaded"] is False
        assert c.get("/ready").status_code == 503
        assert c.post("/route", json={"prompt": PROMPT}).status_code == 503
