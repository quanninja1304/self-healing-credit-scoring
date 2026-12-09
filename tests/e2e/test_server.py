"""E2E: start the real API server (uvicorn subprocess) and drive it over HTTP."""
from __future__ import annotations

import os
import socket
import subprocess
import sys
import time

import httpx
import pytest

from tests.conftest import ROOT, requires_model

pytestmark = [pytest.mark.e2e, requires_model]


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="module")
def server(tmp_path_factory):
    port = _free_port()
    db = tmp_path_factory.mktemp("e2e") / "e2e.db"
    env = {**os.environ, "DATABASE_URL": f"sqlite:///{db.as_posix()}", "LLM_PROVIDER": "mock"}
    proc = subprocess.Popen([sys.executable, "-m", "uvicorn", "creditscore.api.main:app", "--port", str(port),
                             "--log-level", "warning"], cwd=ROOT, env=env,
                            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    base = f"http://127.0.0.1:{port}"
    for _ in range(120):
        try:
            if httpx.get(f"{base}/health", timeout=1).status_code == 200:
                break
        except httpx.HTTPError:
            time.sleep(0.5)
    else:
        proc.kill()
        pytest.fail("server did not start: " + proc.stderr.read().decode()[-2000:])
    yield base
    proc.terminate()
    proc.wait(10)


def test_full_http_flow(server):
    c = httpx.Client(base_url=server, timeout=120)
    assert c.get("/health").json()["status"] == "ok"
    app = c.get("/samples/applications", params={"n": 1, "seed": 11}).json()[0]["application"]
    v = c.post("/applications/score", json=app).json()
    assert 0 < v["model"]["pd"] < 1 and v["decision"]["outcome"] in ("APPROVE", "MANUAL_REVIEW", "REJECT")
    assert c.get(f"/applications/{v['application_id']}").json()["status"] == v["status"]
    h = c.post("/monitoring/run", json={"scenario": "schema_rename", "size": 1000}).json()
    assert h["status"] == "resolved" and h["category"] == "schema_change"
    assert c.get("/incidents").json()
    assert c.get("/audit/verify").json()["valid"]


def test_streamlit_ui_against_live_api(server, monkeypatch):
    """Render the real Streamlit script headlessly and click through the main flows."""
    from streamlit.testing.v1 import AppTest
    monkeypatch.setenv("API_URL", server)
    at = AppTest.from_file(str(ROOT / "ui" / "app.py"), default_timeout=180)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert len(at.tabs) == 7

    def click(label):
        btn = [b for b in at.button if b.label == label]
        assert btn, f"button {label!r} not found"
        btn[0].click()
        at.run()
        assert not at.exception, (label, [e.value for e in at.exception])
        assert not [e.value for e in at.error], (label, [e.value for e in at.error])

    click("Run data-contract validation")
    click("Submit application")
    assert any("PD" in m.label for m in at.metric) or any("PD" in md.value for md in at.markdown)
    click("Run monitoring on batch")
    click("Run feature review")
