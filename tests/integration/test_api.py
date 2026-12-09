"""API integration tests via FastAPI TestClient (in-process)."""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from creditscore.api import main
from tests.conftest import requires_model

pytestmark = [pytest.mark.integration, requires_model]


@pytest.fixture(scope="module")
def client():
    return TestClient(main.app)


def test_health_and_model(client):
    h = client.get("/health").json()
    assert h["status"] == "ok" and h["llm_provider"] == "mock" and h["champion"]
    m = client.get("/model").json()
    assert m["card"]["target"] == "default_next_month"


def test_score_review_audit_flow(client):
    samples = client.get("/samples/applications", params={"n": 20, "seed": 4}).json()
    views = [client.post("/applications/score", json=s["application"]).json() for s in samples]
    assert all(0 < v["model"]["pd"] < 1 for v in views)
    pending = [v for v in views if v["status"] == "pending_review"]
    assert pending
    aid = pending[0]["application_id"]
    assert client.post(f"/reviews/{aid}", json={"reviewer": "agent:x", "final_outcome": "APPROVE",
                                               "comment": "auto"}).status_code == 403
    ok = client.post(f"/reviews/{aid}", json={"reviewer": "analyst.tran", "final_outcome": "REJECT",
                                             "comment": "affordability concern"})
    assert ok.status_code == 200
    assert client.post(f"/reviews/{aid}", json={"reviewer": "analyst.tran", "final_outcome": "APPROVE",
                                               "comment": "again"}).status_code == 409
    detail = client.get(f"/applications/{aid}").json()
    assert any(e["event"] == "review.recorded" for e in detail["audit"])
    assert client.get("/audit/verify").json()["valid"]


def test_invalid_input_rejected(client):
    s = client.get("/samples/applications", params={"n": 1}).json()[0]["application"]
    bad = {**s, "pay_status_1": 99}
    assert client.post("/applications/score", json=bad).status_code == 422
    assert client.post("/applications/score", json={**s, "role": "admin"}).status_code == 422
    assert client.get("/applications/does-not-exist").status_code == 404


def test_data_quality_endpoint(client):
    r = client.post("/data/quality", json={"source": "test_accounts"}).json()
    assert r["summary"]["status"] in ("pass", "warn")
    csv = "client_id,credit_limit\n1,abc\n"
    r2 = client.post("/data/quality", json={"source": "csv", "csv_text": csv}).json()
    assert r2["summary"]["status"] == "fail"


def test_monitoring_and_approval_endpoints(client):
    assert "unit_change" in client.get("/monitoring/scenarios").json()
    r = client.post("/monitoring/run", json={"scenario": "unit_change", "seed": 2, "size": 1000}).json()
    assert r["status"] == "awaiting_approval"
    iid = r["incident_id"]
    assert client.post(f"/incidents/{iid}/approve", json={"approver": "system", "decision": "approve"}).status_code == 403
    done = client.post(f"/incidents/{iid}/approve", json={"approver": "risk.ops.nguyen", "decision": "approve"}).json()
    assert done["status"] == "resolved"
    assert client.get(f"/incidents/{iid}").json()["status"] == "resolved"
    assert client.post("/monitoring/run", json={"scenario": "nope"}).status_code == 422
    assert client.get("/agents/stats").status_code == 200


def test_feature_review_endpoint(client):
    r = client.post("/features/review")
    assert r.status_code == 200, r.text
    body = r.json()
    status = {p["name"]: p["status"] for p in body["review"]["proposals"]}
    assert status["next_month_default_flag"] == "rejected_leakage"
    assert body["valid"] and body["grounded"]
    assert {t["tool"] for t in body["tool_calls"]} >= {"leakage_scan", "validate_candidate", "iv_table"}
