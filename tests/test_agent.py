"""Tests for firstline.agent.TriageAgent.

Offline only: RuleBackend, MockBackend, and two tiny local protocol stubs
(a prompt-recording spy and an always-raising backend). rule_classify is
monkeypatched (on the agent module) wherever a test needs exact confidence
control, so these tests pin the agent pipeline, not the archetype keyword
scoring (test_archetypes covers that).
"""
from __future__ import annotations

import json

import pytest

from firstline import agent as agent_mod
from firstline.agent import DIGEST_ITEMS, LOW_CONFIDENCE, RESOLVE_THRESHOLD, TriageAgent
from firstline.backends import BackendError, MockBackend, RuleBackend
from firstline.models import Channel, Priority, Ticket, TicketTruth, TriageDecision


def make_ticket(
    tid: str = "T-0001",
    *,
    title: str = "Checkout errors spiking",
    body: str = "Users report intermittent 500s on checkout.",
    service: str = "checkout-api",
    channel: Channel = Channel.MONITORING,
    severity: str = "sev3",
    created: int = 0,
    truth: TicketTruth | None = None,
) -> Ticket:
    """Build a minimal ticket for agent tests."""
    return Ticket(
        id=tid,
        created_min=created,
        title=title,
        body=body,
        service=service,
        channel=channel,
        reported_severity=severity,
        truth=truth,
    )


def verdict(**overrides: object) -> str:
    """A well-formed strict-JSON backend reply, with per-test field overrides."""
    data: dict[str, object] = {
        "root_cause": "bad_deploy",
        "priority": "P1",
        "escalate": False,
        "resolve": True,
        "rationale": "regression matches the recent deploy window",
        "confidence": 0.9,
    }
    data.update(overrides)
    return json.dumps(data)


class SpyBackend:
    """Offline stub: records every (system, user) prompt, replies with one string."""

    def __init__(self, response: str) -> None:
        self.name = "mock"
        self.response = response
        self.calls: list[tuple[str, str]] = []

    def complete(self, system: str, user: str) -> str:
        self.calls.append((system, user))
        return self.response


class BoomBackend:
    """Offline stub whose complete() always raises BackendError."""

    name = "boom"

    def complete(self, system: str, user: str) -> str:
        raise BackendError("backend unavailable")


def patch_rules(
    monkeypatch: pytest.MonkeyPatch,
    result: tuple[str, float] = ("bad_deploy", 0.8),
    per_title: dict[str, tuple[str, float]] | None = None,
) -> None:
    """Replace rule_classify in the agent module with a controlled fake."""

    def fake(title: str, body: str) -> tuple[str, float]:
        if per_title and title in per_title:
            return per_title[title]
        return result

    monkeypatch.setattr(agent_mod, "rule_classify", fake)


def rules_agent() -> TriageAgent:
    return TriageAgent(RuleBackend(), seed=0)


# --------------------------------------------------------------------------- rules


class TestRulePipeline:
    def test_basic_decision_fields(self, monkeypatch: pytest.MonkeyPatch) -> None:
        patch_rules(monkeypatch, ("bad_deploy", 0.8))
        decision = rules_agent().process([make_ticket()], [], now=10)[0]
        assert isinstance(decision, TriageDecision)
        assert decision.ticket_id == "T-0001"
        assert decision.root_cause == "bad_deploy"
        assert decision.priority is Priority.P1
        assert decision.escalate is False
        assert decision.resolve is True
        assert decision.confidence == 0.8
        assert decision.backend == "rules"

    def test_rationale_mentions_root_cause_and_confidence(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        patch_rules(monkeypatch, ("bad_deploy", 0.8))
        decision = rules_agent().process([make_ticket()], [], 0)[0]
        assert "bad_deploy" in decision.rationale
        assert "0.80" in decision.rationale

    def test_resolve_at_threshold(self, monkeypatch: pytest.MonkeyPatch) -> None:
        patch_rules(monkeypatch, ("queue_backlog", RESOLVE_THRESHOLD))
        decision = rules_agent().process([make_ticket()], [], 0)[0]
        assert decision.resolve is True

    def test_no_resolve_below_threshold(self, monkeypatch: pytest.MonkeyPatch) -> None:
        patch_rules(monkeypatch, ("queue_backlog", RESOLVE_THRESHOLD - 0.01))
        decision = rules_agent().process([make_ticket()], [], 0)[0]
        assert decision.resolve is False

    def test_severity_nudge_p2_to_p1(self, monkeypatch: pytest.MonkeyPatch) -> None:
        patch_rules(monkeypatch, ("disk_full", 0.7))
        decision = rules_agent().process([make_ticket(severity="sev1")], [], 0)[0]
        assert decision.priority is Priority.P1

    def test_severity_nudge_p3_to_p2(self, monkeypatch: pytest.MonkeyPatch) -> None:
        patch_rules(monkeypatch, ("password_reset_noise", 0.7))
        ticket = make_ticket(severity="sev1", channel=Channel.CUSTOMER)
        decision = rules_agent().process([ticket], [], 0)[0]
        assert decision.priority is Priority.P2

    def test_no_nudge_without_sev1(self, monkeypatch: pytest.MonkeyPatch) -> None:
        patch_rules(monkeypatch, ("disk_full", 0.7))
        decision = rules_agent().process([make_ticket(severity="sev3")], [], 0)[0]
        assert decision.priority is Priority.P2

    @pytest.mark.parametrize(
        ("root", "expected"),
        [("cert_expiry", Priority.P0), ("bad_deploy", Priority.P1)],
    )
    def test_no_nudge_for_p0_p1(
        self, monkeypatch: pytest.MonkeyPatch, root: str, expected: Priority
    ) -> None:
        patch_rules(monkeypatch, (root, 0.7))
        decision = rules_agent().process([make_ticket(severity="sev1")], [], 0)[0]
        assert decision.priority is expected

    @pytest.mark.parametrize("root", ["security_breach", "data_corruption"])
    def test_escalation_required_archetypes(
        self, monkeypatch: pytest.MonkeyPatch, root: str
    ) -> None:
        patch_rules(monkeypatch, (root, 0.9))
        decision = rules_agent().process([make_ticket()], [], 0)[0]
        assert decision.escalate is True
        assert decision.resolve is False
        assert decision.priority is Priority.P0

    def test_unknown_defaults_and_escalates(self, monkeypatch: pytest.MonkeyPatch) -> None:
        patch_rules(monkeypatch, ("unknown", 0.0))
        decision = rules_agent().process([make_ticket()], [], 0)[0]
        assert decision.root_cause == "unknown"
        assert decision.priority is Priority.P2
        assert decision.escalate is True  # honesty rule: low-confidence unknown
        assert decision.resolve is False
        assert decision.backend == "rules"

    def test_unregistered_rule_label_treated_as_unknown(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        patch_rules(monkeypatch, ("gremlins", 0.1))
        decision = rules_agent().process([make_ticket()], [], 0)[0]
        assert decision.root_cause == "unknown"
        assert decision.escalate is True

    def test_real_rule_classify_smoke(self) -> None:
        ticket = make_ticket(
            title="Regression since release 2.4.1",
            body="Errors spiked right after the deploy; requesting a rollback of the deploy.",
        )
        decision = rules_agent().process([ticket], [], 0)[0]
        assert decision.root_cause == "bad_deploy"
        assert decision.backend == "rules"


# ----------------------------------------------------------------------------- llm


class TestLLMPath:
    def test_happy_json(self) -> None:
        agent = TriageAgent(MockBackend([verdict()]), seed=0)
        decision = agent.process([make_ticket()], [], now=30)[0]
        assert decision.ticket_id == "T-0001"
        assert decision.root_cause == "bad_deploy"
        assert decision.priority is Priority.P1
        assert decision.escalate is False
        assert decision.resolve is True
        assert decision.rationale == "regression matches the recent deploy window"
        assert decision.confidence == 0.9
        assert decision.backend == "mock"

    def test_one_call_per_ticket(self) -> None:
        spy = SpyBackend(verdict())
        agent = TriageAgent(spy, seed=0)
        tickets = [make_ticket(f"T-000{i}") for i in (1, 2, 3)]
        agent.process(tickets, [], 0)
        assert len(spy.calls) == 3

    def test_json_wrapped_in_prose(self) -> None:
        raw = "Sure! Here is my verdict:\n" + verdict() + "\nHope that helps."
        decision = TriageAgent(MockBackend([raw]), 0).process([make_ticket()], [], 0)[0]
        assert decision.root_cause == "bad_deploy"
        assert decision.backend == "mock"

    def test_no_json_falls_back(self, monkeypatch: pytest.MonkeyPatch) -> None:
        patch_rules(monkeypatch, ("disk_full", 0.6))
        agent = TriageAgent(MockBackend(["I think it is probably a deploy issue."]), 0)
        decision = agent.process([make_ticket()], [], 0)[0]
        assert decision.backend == "rules-fallback"
        assert decision.root_cause == "disk_full"
        assert decision.priority is Priority.P2
        assert decision.escalate is False
        assert decision.resolve is True
        assert decision.confidence == 0.6

    def test_invalid_json_falls_back(self, monkeypatch: pytest.MonkeyPatch) -> None:
        patch_rules(monkeypatch, ("dns_failure", 0.7))
        agent = TriageAgent(MockBackend(["{definitely not json}"]), 0)
        decision = agent.process([make_ticket()], [], 0)[0]
        assert decision.backend == "rules-fallback"
        assert decision.root_cause == "dns_failure"
        assert decision.priority is Priority.P0

    def test_backend_error_falls_back(self, monkeypatch: pytest.MonkeyPatch) -> None:
        patch_rules(monkeypatch, ("cache_stampede", 0.5))
        decision = TriageAgent(BoomBackend(), 0).process([make_ticket()], [], 0)[0]
        assert decision.backend == "rules-fallback"
        assert decision.root_cause == "cache_stampede"

    @pytest.mark.parametrize("bad_priority", ["super urgent", "P9", None])
    def test_bad_priority_uses_rule_priority(
        self, monkeypatch: pytest.MonkeyPatch, bad_priority: object
    ) -> None:
        patch_rules(monkeypatch, ("cert_expiry", 0.9))
        agent = TriageAgent(MockBackend([verdict(priority=bad_priority)]), 0)
        decision = agent.process([make_ticket()], [], 0)[0]
        assert decision.priority is Priority.P0  # cert_expiry's rule priority
        assert decision.root_cause == "bad_deploy"  # rest of the JSON still used
        assert decision.backend == "mock"  # soft repair, not a full fallback

    def test_missing_priority_uses_rule_priority(self, monkeypatch: pytest.MonkeyPatch) -> None:
        patch_rules(monkeypatch, ("queue_backlog", 0.4))
        agent = TriageAgent(MockBackend(['{"root_cause": "bad_deploy"}']), 0)
        decision = agent.process([make_ticket()], [], 0)[0]
        assert decision.backend == "mock"
        assert decision.root_cause == "bad_deploy"
        assert decision.priority is Priority.P2  # queue_backlog's rule priority
        assert decision.escalate is False
        assert decision.resolve is False
        assert decision.confidence == 0.0
        assert decision.rationale == ""

    def test_unregistered_root_cause_becomes_unknown(self) -> None:
        agent = TriageAgent(MockBackend([verdict(root_cause="alien_invasion")]), 0)
        decision = agent.process([make_ticket()], [], 0)[0]
        assert decision.root_cause == "unknown"
        assert decision.escalate is False  # confidence 0.9 >= LOW_CONFIDENCE
        assert decision.backend == "mock"

    def test_unknown_low_confidence_escalates(self) -> None:
        raw = verdict(root_cause="unknown", escalate=False, resolve=True, confidence=0.05)
        decision = TriageAgent(MockBackend([raw]), 0).process([make_ticket()], [], 0)[0]
        assert decision.escalate is True
        assert decision.resolve is False

    @pytest.mark.parametrize(
        ("confidence", "escalated"),
        [(LOW_CONFIDENCE - 0.01, True), (LOW_CONFIDENCE, False)],
    )
    def test_honesty_threshold_boundary(self, confidence: float, escalated: bool) -> None:
        raw = verdict(root_cause="unknown", escalate=False, resolve=False, confidence=confidence)
        decision = TriageAgent(MockBackend([raw]), 0).process([make_ticket()], [], 0)[0]
        assert decision.escalate is escalated

    @pytest.mark.parametrize(("raw", "clamped"), [(3.5, 1.0), (-2, 0.0)])
    def test_confidence_clamped(self, raw: float, clamped: float) -> None:
        agent = TriageAgent(MockBackend([verdict(confidence=raw)]), 0)
        assert agent.process([make_ticket()], [], 0)[0].confidence == clamped

    def test_confidence_non_numeric_falls_back(self, monkeypatch: pytest.MonkeyPatch) -> None:
        patch_rules(monkeypatch, ("memory_leak", 0.5))
        agent = TriageAgent(MockBackend([verdict(confidence="high")]), 0)
        decision = agent.process([make_ticket()], [], 0)[0]
        assert decision.backend == "rules-fallback"
        assert decision.root_cause == "memory_leak"

    def test_string_bool_flags(self) -> None:
        raw = verdict(escalate="true", resolve="false")
        decision = TriageAgent(MockBackend([raw]), 0).process([make_ticket()], [], 0)[0]
        assert decision.escalate is True
        assert decision.resolve is False

    def test_mock_repeats_last_response(self) -> None:
        agent = TriageAgent(MockBackend([verdict()]), 0)
        tickets = [make_ticket("T-0001"), make_ticket("T-0002"), make_ticket("T-0003")]
        decisions = agent.process(tickets, [], 0)
        assert [d.root_cause for d in decisions] == ["bad_deploy"] * 3
        assert [d.backend for d in decisions] == ["mock"] * 3


# ------------------------------------------------------------ batching / determinism


class TestBatchAndDeterminism:
    def test_empty_batch(self) -> None:
        assert rules_agent().process([], [], 0) == []
        assert TriageAgent(MockBackend([verdict()]), 0).process([], [], 0) == []

    def test_rules_decisions_sorted_by_ticket_id(self, monkeypatch: pytest.MonkeyPatch) -> None:
        patch_rules(monkeypatch, ("bad_deploy", 0.8))
        tickets = [make_ticket("T-0003"), make_ticket("T-0001"), make_ticket("T-0002")]
        decisions = rules_agent().process(tickets, [], 0)
        assert [d.ticket_id for d in decisions] == ["T-0001", "T-0002", "T-0003"]

    def test_llm_responses_consumed_in_ticket_id_order(self) -> None:
        backend = MockBackend(
            [verdict(root_cause="bad_deploy"), verdict(root_cause="disk_full", priority="P2")]
        )
        tickets = [make_ticket("T-0002"), make_ticket("T-0001")]
        decisions = TriageAgent(backend, 0).process(tickets, [], 0)
        assert [d.ticket_id for d in decisions] == ["T-0001", "T-0002"]
        assert decisions[0].root_cause == "bad_deploy"  # first response -> lowest id
        assert decisions[1].root_cause == "disk_full"

    def test_rules_determinism(self, monkeypatch: pytest.MonkeyPatch) -> None:
        patch_rules(
            monkeypatch,
            per_title={"A": ("bad_deploy", 0.8), "B": ("unknown", 0.0)},
            result=("disk_full", 0.5),
        )
        tickets = [
            make_ticket("T-0001", title="A"),
            make_ticket("T-0002", title="B"),
            make_ticket("T-0003", title="C"),
        ]
        first = rules_agent().process(tickets, [], 0)
        second = rules_agent().process(tickets, [], 0)
        assert first == second

    def test_mock_determinism(self) -> None:
        def run() -> list[TriageDecision]:
            backend = MockBackend(
                [verdict(), verdict(root_cause="unknown", confidence=0.1, resolve=False)]
            )
            tickets = [make_ticket("T-0002"), make_ticket("T-0001")]
            return TriageAgent(backend, seed=7).process(tickets, [], 45)

        assert run() == run()


# -------------------------------------------------------------------------- prompts


class TestPrompts:
    def spy_run(
        self,
        ticket: Ticket | None = None,
        queue_view: list[dict] | None = None,
        now: int = 0,
    ) -> SpyBackend:
        spy = SpyBackend(verdict())
        TriageAgent(spy, seed=0).process([ticket or make_ticket()], queue_view or [], now)
        return spy

    def test_system_prompt_lists_all_labels(self) -> None:
        system, _ = self.spy_run().calls[0]
        for label in agent_mod.ARCHETYPES:
            assert label in system
        assert "unknown" in system

    def test_system_prompt_demands_strict_json(self) -> None:
        system, _ = self.spy_run().calls[0]
        assert "JSON" in system
        assert "root_cause" in system
        assert "confidence" in system

    def test_user_prompt_contains_ticket_and_now(self) -> None:
        ticket = make_ticket("T-0042", title="Payments timing out at gateway")
        _, user = self.spy_run(ticket=ticket, now=137).calls[0]
        assert "T-0042" in user
        assert "Payments timing out at gateway" in user
        assert "137" in user

    def test_user_prompt_contains_queue_digest(self) -> None:
        queue = [
            {
                "id": "T-0007",
                "service": "auth",
                "status": "triaged",
                "root_cause": "dns_failure",
                "title": "auth lookups failing",
            }
        ]
        _, user = self.spy_run(queue_view=queue).calls[0]
        assert "T-0007" in user
        assert "dns_failure" in user

    def test_digest_limited_to_recent_items(self) -> None:
        total = DIGEST_ITEMS + 8
        queue = [
            {"id": f"Q-{i:02d}", "service": "auth", "status": "new", "title": f"item {i}"}
            for i in range(total)
        ]
        _, user = self.spy_run(queue_view=queue).calls[0]
        first_included = total - DIGEST_ITEMS
        assert f"Q-{total - 1:02d}" in user
        assert f"Q-{first_included:02d}" in user
        assert f"Q-{first_included - 1:02d}" not in user

    def test_digest_tolerates_sparse_dicts(self) -> None:
        spy = self.spy_run(queue_view=[{}, {"id": "T-0009"}])
        decision_count = len(spy.calls)
        assert decision_count == 1  # no crash, ticket still classified

    def test_truth_never_leaks_into_prompts(self) -> None:
        truth = TicketTruth(
            root_cause="security_breach",
            priority=Priority.P0,
            incident_key="KEY-SECRET-9",
            escalation_required=True,
        )
        spy = self.spy_run(ticket=make_ticket(truth=truth))
        system, user = spy.calls[0]
        assert "KEY-SECRET-9" not in user
        assert "KEY-SECRET-9" not in system
        assert "truth" not in user
