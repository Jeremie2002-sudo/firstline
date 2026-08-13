"""Tests for firstline.app: the FastAPI control plane and inline dashboard.

Offline by default: every test pins ``FIRSTLINE_BACKEND=rules`` so neither the
health probe nor auto-selection ever touches the network. Full-shift runs use
``tick_ms=1`` so a 480-minute shift completes in well under a second of wall time.
"""
from __future__ import annotations

import time
from collections.abc import Iterator
from typing import Any

import pytest
from fastapi.testclient import TestClient

import firstline.app as appmod
from firstline.scenarios import SCENARIOS

START_CALM: dict[str, Any] = {
    "scenario": "calm_tuesday",
    "backend": "rules",
    "seed": 1,
    "tick_ms": 1,
}
#: tick_ms big enough that a started run reliably stays alive mid-test; the
#: runner sleeps on an Event, so stop() still interrupts it instantly.
SLOW = 60_000

SCORECARD_FIELDS = {
    "scenario",
    "backend",
    "seed",
    "tickets",
    "triage_accuracy",
    "priority_exact",
    "priority_within_one",
    "missed_p0",
    "escalation_precision",
    "escalation_recall",
    "cluster_accuracy",
    "sla_breach_rate",
    "resolved_rate",
    "score",
}


@pytest.fixture(autouse=True)
def rules_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    """Force auto-selection to 'rules' so no test ever probes the network."""
    monkeypatch.setenv("FIRSTLINE_BACKEND", "rules")
    monkeypatch.delenv("GROQ_API_KEY", raising=False)


@pytest.fixture(autouse=True)
def fresh_holder() -> Iterator[None]:
    """Isolate tests from each other despite the module-level RunHolder."""
    appmod.HOLDER.reset()
    yield
    appmod.HOLDER.reset()


@pytest.fixture()
def client() -> Iterator[TestClient]:
    with TestClient(appmod.app) as c:
        yield c


def wait_finished(client: TestClient, deadline_s: float = 30.0) -> dict:
    """Poll /api/state until the run reports finished and the thread has exited."""
    end = time.monotonic() + deadline_s
    while time.monotonic() < end:
        data = client.get("/api/state").json()
        if data.get("finished") and not data.get("running"):
            return data
        time.sleep(0.02)
    raise AssertionError("shift did not finish within deadline")


def run_to_completion(client: TestClient, body: dict) -> dict:
    resp = client.post("/api/shift/start", json=body)
    assert resp.status_code == 200, resp.text
    return wait_finished(client)


# ---------------------------------------------------------------- /api/health


class TestHealth:
    def test_health_shape(self, client: TestClient) -> None:
        resp = client.get("/api/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ok"
        assert data["backend_auto"] == "rules"  # pinned by the env fixture

    def test_health_has_no_side_effects(self, client: TestClient) -> None:
        client.get("/api/health")
        state = client.get("/api/state").json()
        assert state["running"] is False
        assert state["run"] is None


# ------------------------------------------------------------- /api/scenarios


class TestScenarios:
    def test_lists_every_registered_scenario(self, client: TestClient) -> None:
        resp = client.get("/api/scenarios")
        assert resp.status_code == 200
        data = resp.json()
        assert isinstance(data, list)
        assert {entry["name"] for entry in data} == set(SCENARIOS)

    def test_entries_carry_form_metadata(self, client: TestClient) -> None:
        for entry in client.get("/api/scenarios").json():
            assert isinstance(entry["name"], str) and entry["name"]
            assert isinstance(entry["description"], str) and entry["description"]
            assert len(entry["total_tickets"]) == 2
            assert len(entry["n_incidents"]) == 2
            assert entry["arrival"] in {"uniform", "midshift_surge", "cascade_front"}


# ------------------------------------------------------------------- GET /


class TestDashboardPage:
    def test_returns_html_naming_firstline(self, client: TestClient) -> None:
        resp = client.get("/")
        assert resp.status_code == 200
        assert resp.headers["content-type"].startswith("text/html")
        assert "firstline" in resp.text

    def test_page_is_wired_to_the_api(self, client: TestClient) -> None:
        html = client.get("/").text
        for needle in ("/api/state", "/api/shift/start", "/api/shift/stop", "/api/scenarios"):
            assert needle in html

    def test_page_has_priority_columns_and_controls(self, client: TestClient) -> None:
        html = client.get("/").text
        for pid in ("cards-P0", "cards-P1", "cards-P2", "cards-P3"):
            assert pid in html
        for control in ('id="scenario"', 'id="backend"', 'id="seed"', 'id="btn-start"', 'id="btn-stop"'):
            assert control in html
        assert 'value="auto"' in html  # backend input defaults to auto

    def test_page_is_self_contained_and_responsive(self, client: TestClient) -> None:
        html = client.get("/").text
        assert 'src="http' not in html and 'href="http' not in html
        assert "cdn." not in html
        assert 'name="viewport"' in html
        assert "@media" in html  # degrades to narrow widths


# ------------------------------------------------------ start/state lifecycle


class TestLifecycle:
    def test_start_returns_run_info(self, client: TestClient) -> None:
        resp = client.post("/api/shift/start", json=START_CALM)
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "started"
        run = data["run"]
        assert run["scenario"] == "calm_tuesday"
        assert run["backend"] == "rules"
        assert run["seed"] == 1
        assert run["tick_ms"] == 1
        assert run["duration_min"] >= 480

    def test_run_finishes_and_scores(self, client: TestClient) -> None:
        final = run_to_completion(client, START_CALM)
        assert final["finished"] is True
        assert final["running"] is False
        assert final["now"] >= 480
        assert final["error"] is None
        assert final["has_truth"] is True
        card = final["scorecard"]
        assert card is not None
        assert SCORECARD_FIELDS <= set(card)
        assert card["scenario"] == "calm_tuesday"
        assert card["backend"] == "rules"
        assert card["seed"] == 1
        assert 22 <= card["tickets"] <= 30  # calm_tuesday contract bounds
        assert 0.0 <= card["score"] <= 100.0
        for rate in ("triage_accuracy", "priority_exact", "priority_within_one",
                     "escalation_precision", "escalation_recall", "cluster_accuracy",
                     "sla_breach_rate", "resolved_rate"):
            assert 0.0 <= card[rate] <= 1.0, rate

    def test_run_info_survives_completion(self, client: TestClient) -> None:
        final = run_to_completion(client, START_CALM)
        assert final["run"]["scenario"] == "calm_tuesday"
        assert final["run"]["backend"] == "rules"

    def test_two_runs_same_seed_are_identical(self, client: TestClient) -> None:
        first = run_to_completion(client, START_CALM)["scorecard"]
        appmod.HOLDER.reset()
        second = run_to_completion(client, START_CALM)["scorecard"]
        assert first == second

    def test_restart_allowed_after_finish(self, client: TestClient) -> None:
        run_to_completion(client, START_CALM)
        resp = client.post("/api/shift/start", json=START_CALM)
        assert resp.status_code == 200

    def test_default_seed_and_tick(self, client: TestClient) -> None:
        resp = client.post(
            "/api/shift/start", json={"scenario": "calm_tuesday", "backend": "rules"}
        )
        assert resp.status_code == 200
        run = resp.json()["run"]
        assert run["seed"] == 0
        assert run["tick_ms"] == appmod.DEFAULT_TICK_MS == 700
        client.post("/api/shift/stop")

    def test_backend_auto_maps_to_env_choice(self, client: TestClient) -> None:
        resp = client.post(
            "/api/shift/start",
            json={"scenario": "calm_tuesday", "backend": "auto", "seed": 0, "tick_ms": SLOW},
        )
        assert resp.status_code == 200
        assert resp.json()["run"]["backend"] == "rules"
        client.post("/api/shift/stop")


# -------------------------------------------------------------- double start


class TestDoubleStart:
    def test_second_start_is_409(self, client: TestClient) -> None:
        body = dict(START_CALM, tick_ms=SLOW)
        assert client.post("/api/shift/start", json=body).status_code == 200
        resp = client.post("/api/shift/start", json=body)
        assert resp.status_code == 409
        assert "running" in resp.json()["detail"]
        client.post("/api/shift/stop")

    def test_409_leaves_original_run_intact(self, client: TestClient) -> None:
        client.post("/api/shift/start", json=dict(START_CALM, tick_ms=SLOW))
        client.post("/api/shift/start", json={"scenario": "surge", "backend": "rules"})
        state = client.get("/api/state").json()
        assert state["run"]["scenario"] == "calm_tuesday"
        client.post("/api/shift/stop")


# --------------------------------------------------------------------- stop


class TestStop:
    def test_stop_running_shift(self, client: TestClient) -> None:
        client.post("/api/shift/start", json=dict(START_CALM, tick_ms=SLOW))
        resp = client.post("/api/shift/stop")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "stopped"
        assert data["was_running"] is True
        assert client.get("/api/state").json()["running"] is False

    def test_stop_is_idempotent(self, client: TestClient) -> None:
        client.post("/api/shift/start", json=dict(START_CALM, tick_ms=SLOW))
        client.post("/api/shift/stop")
        again = client.post("/api/shift/stop")
        assert again.status_code == 200
        assert again.json()["was_running"] is False

    def test_stop_when_idle(self, client: TestClient) -> None:
        resp = client.post("/api/shift/stop")
        assert resp.status_code == 200
        assert resp.json() == {"status": "stopped", "was_running": False}

    def test_start_allowed_after_stop(self, client: TestClient) -> None:
        client.post("/api/shift/start", json=dict(START_CALM, tick_ms=SLOW))
        client.post("/api/shift/stop")
        resp = client.post("/api/shift/start", json=START_CALM)
        assert resp.status_code == 200


# --------------------------------------------------------- start validation


class TestStartValidation:
    def test_unknown_scenario_400(self, client: TestClient) -> None:
        resp = client.post("/api/shift/start", json={"scenario": "does_not_exist"})
        assert resp.status_code == 400
        assert "scenario" in resp.json()["detail"]

    def test_missing_scenario_400(self, client: TestClient) -> None:
        assert client.post("/api/shift/start", json={"seed": 3}).status_code == 400

    def test_empty_body_400(self, client: TestClient) -> None:
        resp = client.post("/api/shift/start")
        assert resp.status_code == 400
        assert "JSON object" in resp.json()["detail"]

    def test_non_object_body_400(self, client: TestClient) -> None:
        assert client.post("/api/shift/start", json=[1, 2, 3]).status_code == 400

    def test_non_integer_seed_400(self, client: TestClient) -> None:
        resp = client.post(
            "/api/shift/start", json={"scenario": "calm_tuesday", "seed": "not-a-number"}
        )
        assert resp.status_code == 400
        assert "seed" in resp.json()["detail"]

    def test_non_string_backend_400(self, client: TestClient) -> None:
        resp = client.post(
            "/api/shift/start", json={"scenario": "calm_tuesday", "backend": 42}
        )
        assert resp.status_code == 400

    def test_unknown_backend_spec_400(self, client: TestClient) -> None:
        resp = client.post(
            "/api/shift/start", json={"scenario": "calm_tuesday", "backend": "bogus"}
        )
        assert resp.status_code == 400
        assert "backend" in resp.json()["detail"]

    def test_validation_does_not_leave_a_run_behind(self, client: TestClient) -> None:
        client.post("/api/shift/start", json={"scenario": "nope"})
        state = client.get("/api/state").json()
        assert state["running"] is False
        assert state["run"] is None


# ---------------------------------------------------------------- /api/state


class TestState:
    def test_idle_shape(self, client: TestClient) -> None:
        data = client.get("/api/state").json()
        assert data["running"] is False
        assert data["finished"] is False
        assert data["now"] == 0
        assert data["duration_min"] == 480
        assert data["run"] is None
        assert data["scorecard"] is None
        assert data["has_truth"] is False
        assert data["error"] is None
        assert data["queue"] == []
        assert data["incidents"] == []
        assert data["events"] == []

    def test_state_is_json_all_the_way_down(self, client: TestClient) -> None:
        run_to_completion(client, START_CALM)
        resp = client.get("/api/state")
        assert resp.status_code == 200
        resp.json()  # would raise on non-JSON-safe content


# ------------------------------------------------------------ RunHolder unit


class TestRunHolder:
    def test_fresh_holder_is_idle(self) -> None:
        holder = appmod.RunHolder()
        assert holder.running is False
        assert holder.stop() is False
        snap = holder.snapshot()
        assert snap["running"] is False and snap["scorecard"] is None

    def test_start_runs_to_completion(self) -> None:
        holder = appmod.RunHolder()
        info = holder.start("calm_tuesday", "rules", 1, 1)
        assert info["backend"] == "rules"
        end = time.monotonic() + 30.0
        while time.monotonic() < end and holder.running:
            time.sleep(0.02)
        snap = holder.snapshot()
        assert snap["finished"] is True
        assert snap["scorecard"] is not None
        holder.reset()

    def test_double_start_raises(self) -> None:
        holder = appmod.RunHolder()
        holder.start("calm_tuesday", "rules", 1, SLOW)
        with pytest.raises(appmod.RunActiveError):
            holder.start("calm_tuesday", "rules", 2, SLOW)
        holder.reset()
        assert holder.running is False

    def test_reset_clears_everything(self) -> None:
        holder = appmod.RunHolder()
        holder.start("calm_tuesday", "rules", 0, SLOW)
        holder.reset()
        snap = holder.snapshot()
        assert snap["run"] is None
        assert snap["running"] is False
        assert snap["queue"] == []
