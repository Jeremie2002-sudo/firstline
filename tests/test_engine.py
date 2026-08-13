"""Tests for firstline.engine.ShiftEngine.

Most tests drive the engine with a fully scripted stand-in agent so each
behavior (SLA timing, clustering windows, RCA paths) can be pinned exactly.
Integration tests at the bottom use the real TriageAgent + RuleBackend.
"""
from __future__ import annotations

import json

from firstline.agent import TriageAgent
from firstline.backends import RuleBackend
from firstline.engine import CLUSTER_WINDOW_MINUTES, SLA_WARNING_MINUTES, ShiftEngine
from firstline.models import (
    SLA_RESOLVE_MINUTES,
    TICK_MINUTES,
    Channel,
    Priority,
    ShiftScript,
    Ticket,
    TicketStatus,
    TicketTruth,
    TriageDecision,
    to_json,
)

EVENT_KINDS = {
    "ticket_created",
    "triaged",
    "clustered",
    "escalated",
    "resolved",
    "sla_warning",
    "sla_breach",
    "rca_written",
    "shift_start",
    "shift_end",
    "backend_note",
}


# ------------------------------------------------------------------- helpers


class StubBackend:
    """Minimal Backend stand-in with a scriptable complete()."""

    def __init__(self, name: str = "rules", responses: list[str] | None = None,
                 error: Exception | None = None) -> None:
        self.name = name
        self._responses = list(responses or [])
        self._error = error
        self.calls: list[tuple[str, str]] = []

    def complete(self, system: str, user: str) -> str:
        self.calls.append((system, user))
        if self._error is not None:
            raise self._error
        if self._responses:
            return self._responses.pop(0)
        return ""


class ScriptedAgent:
    """Duck-typed TriageAgent returning pre-scripted decisions by ticket id."""

    def __init__(self, decisions: dict[str, TriageDecision] | None = None,
                 backend: StubBackend | None = None) -> None:
        self.backend = backend if backend is not None else StubBackend("rules")
        self.decisions = dict(decisions or {})
        self.calls: list[dict] = []

    def process(self, new_tickets: list[Ticket], queue_view: list[dict],
                now: int) -> list[TriageDecision]:
        self.calls.append(
            {"ids": [t.id for t in new_tickets], "queue_view": queue_view, "now": now}
        )
        return [
            self.decisions[t.id]
            for t in sorted(new_tickets, key=lambda t: t.id)
            if t.id in self.decisions
        ]


class RogueAgent(ScriptedAgent):
    """Returns a decision for a ticket that does not exist."""

    def process(self, new_tickets: list[Ticket], queue_view: list[dict],
                now: int) -> list[TriageDecision]:
        return [make_decision("T-9999")]


def make_ticket(tid: str, created: int = 0, *, title: str = "widget alert",
                body: str = "widget symptoms observed", service: str = "checkout-api",
                channel: Channel = Channel.INTERNAL, severity: str = "sev3",
                truth: TicketTruth | None = None) -> Ticket:
    return Ticket(id=tid, created_min=created, title=title, body=body, service=service,
                  channel=channel, reported_severity=severity, truth=truth)


def make_decision(tid: str, *, rc: str = "disk_full", priority: Priority = Priority.P2,
                  escalate: bool = False, resolve: bool = False, confidence: float = 0.9,
                  backend: str = "rules") -> TriageDecision:
    return TriageDecision(ticket_id=tid, root_cause=rc, priority=priority, escalate=escalate,
                          resolve=resolve, rationale="scripted", confidence=confidence,
                          backend=backend)


def make_script(tickets: list[Ticket], *, duration: int = 60, scenario: str = "unit-test",
                seed: int = 0) -> ShiftScript:
    return ShiftScript(scenario=scenario, seed=seed, duration_min=duration, tickets=list(tickets))


def kinds(events: list) -> list[str]:
    return [e.kind for e in events]


def of_kind(events: list, kind: str) -> list:
    return [e for e in events if e.kind == kind]


# ------------------------------------------------------------- basic mechanics


def test_engine_constants():
    assert CLUSTER_WINDOW_MINUTES == 90
    assert SLA_WARNING_MINUTES == 15


def test_shift_start_emitted_on_init():
    script = make_script([make_ticket("T-0001")], duration=30, scenario="s", seed=7)
    engine = ShiftEngine(script, ScriptedAgent())
    assert engine.events[0].kind == "shift_start"
    assert engine.events[0].at_min == 0
    assert engine.events[0].data == {
        "scenario": "s",
        "seed": 7,
        "duration_min": 30,
        "total_tickets": 1,
    }


def test_now_and_finished_initial():
    engine = ShiftEngine(make_script([]), ScriptedAgent())
    assert engine.now == 0
    assert engine.finished is False


def test_tick_advances_now_by_tick_minutes():
    engine = ShiftEngine(make_script([]), ScriptedAgent())
    engine.tick()
    assert engine.now == TICK_MINUTES


def test_empty_script_zero_duration_ends_on_first_tick():
    engine = ShiftEngine(make_script([], duration=0), ScriptedAgent())
    events = engine.tick()
    assert kinds(events) == ["shift_end"]
    assert engine.finished is True
    assert engine.tick() == []


def test_tick_returns_suffix_of_log():
    engine = ShiftEngine(make_script([make_ticket("T-0001")], duration=10), ScriptedAgent())
    before = len(engine.events)
    out = engine.tick()
    assert engine.events[before:] == out


# ------------------------------------------------------------- arrival gating


def test_arrival_gating_delivers_by_created_min():
    tickets = [make_ticket("T-0001", 0), make_ticket("T-0002", 5), make_ticket("T-0003", 12)]
    agent = ScriptedAgent()
    engine = ShiftEngine(make_script(tickets, duration=30), agent)

    first = engine.tick()  # now = 5
    created = of_kind(first, "ticket_created")
    assert [e.data["id"] for e in created] == ["T-0001", "T-0002"]
    assert all(e.at_min == 5 for e in created)
    assert agent.calls[-1]["ids"] == ["T-0001", "T-0002"]
    assert agent.calls[-1]["now"] == 5

    second = engine.tick()  # now = 10, nothing due
    assert of_kind(second, "ticket_created") == []
    assert len(agent.calls) == 1  # agent not called without arrivals

    third = engine.tick()  # now = 15
    assert [e.data["id"] for e in of_kind(third, "ticket_created")] == ["T-0003"]
    assert len(agent.calls) == 2


def test_ticket_created_data_is_public_view_without_truth():
    ticket = make_ticket(
        "T-0001", 0, truth=TicketTruth(root_cause="disk_full", priority=Priority.P2)
    )
    engine = ShiftEngine(make_script([ticket], duration=10), ScriptedAgent())
    event = of_kind(engine.tick(), "ticket_created")[0]
    assert event.data == ticket.public_view()
    assert "truth" not in event.data


def test_queue_view_excludes_new_batch_and_shows_prior_decisions():
    tickets = [make_ticket("T-0001", 0), make_ticket("T-0002", 30)]
    agent = ScriptedAgent({"T-0001": make_decision("T-0001", resolve=True)})
    engine = ShiftEngine(make_script(tickets, duration=40), agent)
    engine.run()

    second_call = agent.calls[1]
    assert second_call["ids"] == ["T-0002"]
    view = second_call["queue_view"]
    assert len(view) == 1
    entry = view[0]
    assert set(entry) == {
        "id", "title", "service", "channel", "created_min", "status",
        "root_cause", "priority", "incident_id",
    }
    assert entry["id"] == "T-0001"
    assert entry["status"] == "resolved"
    assert entry["root_cause"] == "disk_full"
    assert entry["priority"] == "P2"


# --------------------------------------------------------- decision application


def test_resolve_decision_applied():
    truth = TicketTruth(root_cause="disk_full", priority=Priority.P1)
    ticket = make_ticket("T-0001", 0, truth=truth)
    agent = ScriptedAgent({"T-0001": make_decision("T-0001", resolve=True)})
    engine = ShiftEngine(make_script([ticket], duration=5), agent)

    events = engine.tick()
    assert kinds(events) == ["ticket_created", "triaged", "resolved", "shift_end"]
    item = engine.items["T-0001"]
    assert item.status is TicketStatus.RESOLVED
    assert item.triaged_min == 5
    assert item.resolved_min == 5
    # truth priority (P1) wins over decided priority (P2) for the deadline
    assert item.sla_deadline_min == 0 + SLA_RESOLVE_MINUTES[Priority.P1]
    triaged = of_kind(events, "triaged")[0]
    assert triaged.data["ticket_id"] == "T-0001"
    assert triaged.data["priority"] == "P2"
    assert triaged.data["backend"] == "rules"
    assert triaged.data["sla_deadline_min"] == SLA_RESOLVE_MINUTES[Priority.P1]


def test_escalate_takes_precedence_over_resolve():
    ticket = make_ticket("T-0001", 0)
    agent = ScriptedAgent({"T-0001": make_decision("T-0001", escalate=True, resolve=True)})
    engine = ShiftEngine(make_script([ticket], duration=5), agent)
    events = engine.tick()
    assert kinds(events) == ["ticket_created", "triaged", "escalated", "shift_end"]
    item = engine.items["T-0001"]
    assert item.status is TicketStatus.ESCALATED
    assert item.escalated_min == 5
    assert item.resolved_min is None


def test_sla_deadline_from_decided_priority_without_truth():
    ticket = make_ticket("T-0001", 0)
    agent = ScriptedAgent({"T-0001": make_decision("T-0001", priority=Priority.P0)})
    engine = ShiftEngine(make_script([ticket], duration=10), agent)
    engine.tick()
    assert engine.items["T-0001"].sla_deadline_min == SLA_RESOLVE_MINUTES[Priority.P0]


def test_plain_triage_keeps_ticket_open():
    ticket = make_ticket("T-0001", 0)
    agent = ScriptedAgent({"T-0001": make_decision("T-0001")})
    engine = ShiftEngine(make_script([ticket], duration=10), agent)
    engine.tick()
    item = engine.items["T-0001"]
    assert item.status is TicketStatus.TRIAGED
    assert item.resolved_min is None
    assert item.escalated_min is None


def test_undecided_ticket_stays_new_with_no_sla():
    ticket = make_ticket("T-0001", 0)
    engine = ShiftEngine(make_script([ticket], duration=30), ScriptedAgent())
    events = engine.run()
    item = engine.items["T-0001"]
    assert item.status is TicketStatus.NEW
    assert item.sla_deadline_min is None
    assert of_kind(events, "triaged") == []
    assert of_kind(events, "sla_warning") == []
    assert of_kind(events, "sla_breach") == []


def test_decision_for_unknown_ticket_is_ignored():
    ticket = make_ticket("T-0001", 0)
    engine = ShiftEngine(make_script([ticket], duration=10), RogueAgent())
    events = engine.run()
    assert of_kind(events, "triaged") == []
    assert engine.items["T-0001"].status is TicketStatus.NEW


def test_backend_note_emitted_for_fallback_decisions():
    ticket = make_ticket("T-0001", 0)
    agent = ScriptedAgent(
        {"T-0001": make_decision("T-0001", resolve=True, backend="rules-fallback")}
    )
    engine = ShiftEngine(make_script([ticket], duration=10), agent)
    events = engine.run()
    notes = of_kind(events, "backend_note")
    assert len(notes) == 1
    assert notes[0].data["ticket_id"] == "T-0001"
    assert notes[0].data["backend"] == "rules-fallback"


# ----------------------------------------------------------------------- SLA


def test_sla_warning_exactly_once_then_breach_exactly_once():
    truth = TicketTruth(root_cause="disk_full", priority=Priority.P0)  # 60 min SLA
    ticket = make_ticket("T-0001", 0, truth=truth)
    agent = ScriptedAgent({"T-0001": make_decision("T-0001")})  # stays TRIAGED
    engine = ShiftEngine(make_script([ticket], duration=90), agent)
    events = engine.run()

    warnings = of_kind(events, "sla_warning")
    assert len(warnings) == 1
    assert warnings[0].at_min == 60 - SLA_WARNING_MINUTES
    assert warnings[0].data == {
        "ticket_id": "T-0001",
        "deadline_min": 60,
        "minutes_left": SLA_WARNING_MINUTES,
    }

    breaches = of_kind(events, "sla_breach")
    assert len(breaches) == 1
    assert breaches[0].at_min == 60
    assert breaches[0].data == {"ticket_id": "T-0001", "deadline_min": 60}
    assert engine.items["T-0001"].sla_breached is True
    # warning precedes breach in the log
    assert warnings[0].seq < breaches[0].seq


def test_resolved_ticket_gets_no_sla_events():
    truth = TicketTruth(root_cause="disk_full", priority=Priority.P0)
    ticket = make_ticket("T-0001", 0, truth=truth)
    agent = ScriptedAgent({"T-0001": make_decision("T-0001", resolve=True)})
    engine = ShiftEngine(make_script([ticket], duration=90), agent)
    events = engine.run()
    assert of_kind(events, "sla_warning") == []
    assert of_kind(events, "sla_breach") == []
    assert engine.items["T-0001"].sla_breached is False


def test_escalated_ticket_never_warns_or_breaches():
    truth = TicketTruth(root_cause="security_breach", priority=Priority.P0,
                        escalation_required=True)
    ticket = make_ticket("T-0001", 0, truth=truth)
    agent = ScriptedAgent(
        {"T-0001": make_decision("T-0001", rc="security_breach", escalate=True)}
    )
    engine = ShiftEngine(make_script([ticket], duration=120), agent)
    events = engine.run()
    assert of_kind(events, "sla_warning") == []
    assert of_kind(events, "sla_breach") == []
    assert engine.items["T-0001"].sla_breached is False


def test_breach_only_hits_the_open_ticket():
    truth = TicketTruth(root_cause="disk_full", priority=Priority.P0)
    tickets = [
        make_ticket("T-0001", 0, truth=truth),
        make_ticket("T-0002", 0, truth=truth),
    ]
    agent = ScriptedAgent({
        "T-0001": make_decision("T-0001", resolve=True),
        "T-0002": make_decision("T-0002"),
    })
    engine = ShiftEngine(make_script(tickets, duration=90), agent)
    events = engine.run()
    breaches = of_kind(events, "sla_breach")
    assert [e.data["ticket_id"] for e in breaches] == ["T-0002"]


# ----------------------------------------------------------------- clustering


def cluster_pair(created: tuple[int, int] = (0, 0), *, rc: str = "disk_full",
                 resolve: bool = False, duration: int = 60):
    """Two same-root-cause tickets plus a scripted agent, ready to cluster."""
    tickets = [
        make_ticket("T-0001", created[0], service="checkout-api"),
        make_ticket("T-0002", created[1], service="payments"),
    ]
    agent = ScriptedAgent({
        "T-0001": make_decision("T-0001", rc=rc, resolve=resolve),
        "T-0002": make_decision("T-0002", rc=rc, resolve=resolve),
    })
    return tickets, agent, duration


def test_two_tickets_same_tick_form_incident():
    tickets, agent, duration = cluster_pair()
    engine = ShiftEngine(make_script(tickets, duration=duration), agent)
    events = engine.tick()
    clustered = of_kind(events, "clustered")
    assert len(clustered) == 2
    assert [e.data["ticket_id"] for e in clustered] == ["T-0001", "T-0002"]
    assert all(e.data["incident_id"] == "INC-01" for e in clustered)
    assert all(e.data["root_cause"] == "disk_full" for e in clustered)
    incident = engine.incidents["INC-01"]
    assert incident.opened_min == 5
    assert incident.resolved_min is None
    assert incident.ticket_ids == ["T-0001", "T-0002"]
    assert engine.items["T-0001"].incident_id == "INC-01"
    assert engine.items["T-0002"].incident_id == "INC-01"


def test_single_ticket_never_forms_incident():
    ticket = make_ticket("T-0001", 0)
    agent = ScriptedAgent({"T-0001": make_decision("T-0001")})
    engine = ShiftEngine(make_script([ticket], duration=30), agent)
    events = engine.run()
    assert engine.incidents == {}
    assert of_kind(events, "clustered") == []


def test_third_ticket_attaches_within_window():
    tickets, agent, _ = cluster_pair()
    tickets.append(make_ticket("T-0003", 30, service="auth"))
    agent.decisions["T-0003"] = make_decision("T-0003")
    engine = ShiftEngine(make_script(tickets, duration=60), agent)
    events = engine.run()
    assert list(engine.incidents) == ["INC-01"]
    assert engine.incidents["INC-01"].ticket_ids == ["T-0001", "T-0002", "T-0003"]
    late = [e for e in of_kind(events, "clustered") if e.data["ticket_id"] == "T-0003"]
    assert late[0].at_min == 30


def test_gap_over_90_minutes_makes_a_new_incident():
    tickets, agent, _ = cluster_pair()  # INC-01 activity at minute 5
    tickets += [make_ticket("T-0003", 100), make_ticket("T-0004", 100)]
    agent.decisions["T-0003"] = make_decision("T-0003")
    agent.decisions["T-0004"] = make_decision("T-0004")
    engine = ShiftEngine(make_script(tickets, duration=100), agent)
    engine.run()
    # gap from last activity (5) to arrival (100) is 95 > 90 -> second incident
    assert list(engine.incidents) == ["INC-01", "INC-02"]
    assert engine.incidents["INC-01"].ticket_ids == ["T-0001", "T-0002"]
    assert engine.incidents["INC-02"].ticket_ids == ["T-0003", "T-0004"]
    assert engine.incidents["INC-02"].opened_min == 100


def test_attach_at_exact_window_boundary():
    tickets, agent, _ = cluster_pair()  # INC-01 activity at minute 5
    tickets.append(make_ticket("T-0003", 95))  # 95 - 5 == 90, still inside
    agent.decisions["T-0003"] = make_decision("T-0003")
    engine = ShiftEngine(make_script(tickets, duration=95), agent)
    engine.run()
    assert list(engine.incidents) == ["INC-01"]
    assert "T-0003" in engine.incidents["INC-01"].ticket_ids


def test_attachment_refreshes_activity_window():
    tickets, agent, _ = cluster_pair()  # opened at 5
    tickets.append(make_ticket("T-0003", 90))   # gap 85 -> attach, activity now 90
    tickets.append(make_ticket("T-0004", 175))  # gap 85 from refresh (170 from open)
    agent.decisions["T-0003"] = make_decision("T-0003")
    agent.decisions["T-0004"] = make_decision("T-0004")
    engine = ShiftEngine(make_script(tickets, duration=175), agent)
    engine.run()
    assert list(engine.incidents) == ["INC-01"]
    assert engine.incidents["INC-01"].ticket_ids == ["T-0001", "T-0002", "T-0003", "T-0004"]


def test_unknown_root_cause_never_clusters():
    tickets, agent, duration = cluster_pair(rc="unknown")
    engine = ShiftEngine(make_script(tickets, duration=duration), agent)
    events = engine.run()
    assert engine.incidents == {}
    assert of_kind(events, "clustered") == []


def test_escalated_tickets_do_not_cluster():
    tickets = [make_ticket("T-0001", 0), make_ticket("T-0002", 0)]
    agent = ScriptedAgent({
        "T-0001": make_decision("T-0001", escalate=True),
        "T-0002": make_decision("T-0002", escalate=True),
    })
    engine = ShiftEngine(make_script(tickets, duration=30), agent)
    events = engine.run()
    assert engine.incidents == {}
    assert of_kind(events, "clustered") == []


# ---------------------------------------------------------------- RCA writing


def test_rca_emitted_when_last_member_resolves():
    tickets = [make_ticket("T-0001", 0), make_ticket("T-0002", 30, service="payments")]
    agent = ScriptedAgent({
        "T-0001": make_decision("T-0001", resolve=True),
        "T-0002": make_decision("T-0002", resolve=True),
    })
    engine = ShiftEngine(make_script(tickets, duration=60), agent)
    for _ in range(5):
        engine.tick()  # now = 25, only T-0001 delivered (resolved, unclustered)
    assert engine.incidents == {}

    closing = engine.tick()  # now = 30: T-0002 resolves -> incident forms and closes
    assert kinds(closing) == [
        "ticket_created", "triaged", "resolved",
        "clustered", "clustered", "resolved", "rca_written",
    ]
    incident = engine.incidents["INC-01"]
    assert incident.opened_min == 30
    assert incident.resolved_min == 30
    inc_resolved = [e for e in of_kind(closing, "resolved") if "incident_id" in e.data]
    assert inc_resolved[0].data == {
        "incident_id": "INC-01",
        "root_cause": "disk_full",
        "ticket_ids": ["T-0001", "T-0002"],
    }
    rca_event = of_kind(closing, "rca_written")[0]
    assert rca_event.data["incident_id"] == "INC-01"
    assert rca_event.data["rca"] == incident.rca


def test_template_rca_contents():
    tickets = [make_ticket("T-0001", 0), make_ticket("T-0002", 30, service="payments")]
    agent = ScriptedAgent({
        "T-0001": make_decision("T-0001", resolve=True),
        "T-0002": make_decision("T-0002", resolve=True),
    })
    engine = ShiftEngine(make_script(tickets, duration=60), agent)
    engine.run()
    rca = engine.incidents["INC-01"].rca
    assert rca is not None
    assert "INC-01" in rca
    assert "disk_full" in rca
    assert "T-0001 at minute 0" in rca
    assert "T-0002 at minute 30" in rca
    assert "checkout-api" in rca and "payments" in rca
    assert "Suggested corrective action:" in rca


def test_no_rca_while_a_member_is_still_open():
    tickets = [make_ticket("T-0001", 0), make_ticket("T-0002", 0)]
    agent = ScriptedAgent({
        "T-0001": make_decision("T-0001", resolve=True),
        "T-0002": make_decision("T-0002"),  # stays TRIAGED forever
    })
    engine = ShiftEngine(make_script(tickets, duration=60), agent)
    events = engine.run()
    incident = engine.incidents["INC-01"]
    assert incident.resolved_min is None
    assert incident.rca is None
    assert of_kind(events, "rca_written") == []


def test_llm_backend_writes_rca_via_one_shot():
    backend = StubBackend(name="mock", responses=["LLM RCA TEXT"])
    tickets = [make_ticket("T-0001", 0), make_ticket("T-0002", 0)]
    agent = ScriptedAgent({
        "T-0001": make_decision("T-0001", resolve=True, backend="mock"),
        "T-0002": make_decision("T-0002", resolve=True, backend="mock"),
    }, backend=backend)
    engine = ShiftEngine(make_script(tickets, duration=30), agent)
    events = engine.run()
    assert engine.incidents["INC-01"].rca == "LLM RCA TEXT"
    assert len(backend.calls) == 1
    system, user = backend.calls[0]
    assert "RCA" in system
    assert "INC-01" in user and "disk_full" in user
    assert of_kind(events, "backend_note") == []


def test_llm_rca_error_falls_back_to_template_with_note():
    backend = StubBackend(name="mock", error=RuntimeError("boom"))
    tickets = [make_ticket("T-0001", 0), make_ticket("T-0002", 0)]
    agent = ScriptedAgent({
        "T-0001": make_decision("T-0001", resolve=True, backend="mock"),
        "T-0002": make_decision("T-0002", resolve=True, backend="mock"),
    }, backend=backend)
    engine = ShiftEngine(make_script(tickets, duration=30), agent)
    events = engine.run()
    rca = engine.incidents["INC-01"].rca
    assert rca is not None and "Suggested corrective action:" in rca
    notes = of_kind(events, "backend_note")
    assert len(notes) == 1
    assert notes[0].data["incident_id"] == "INC-01"


def test_llm_rca_empty_reply_falls_back_to_template_with_note():
    backend = StubBackend(name="mock", responses=["   "])
    tickets = [make_ticket("T-0001", 0), make_ticket("T-0002", 0)]
    agent = ScriptedAgent({
        "T-0001": make_decision("T-0001", resolve=True, backend="mock"),
        "T-0002": make_decision("T-0002", resolve=True, backend="mock"),
    }, backend=backend)
    engine = ShiftEngine(make_script(tickets, duration=30), agent)
    events = engine.run()
    assert "Suggested corrective action:" in engine.incidents["INC-01"].rca
    assert len(of_kind(events, "backend_note")) == 1


# -------------------------------------------------------------- shift end/run


def test_shift_end_is_last_event_with_summary_counts():
    tickets = [make_ticket("T-0001", 0), make_ticket("T-0002", 0), make_ticket("T-0003", 0)]
    agent = ScriptedAgent({
        "T-0001": make_decision("T-0001", resolve=True),
        "T-0002": make_decision("T-0002", escalate=True),
        # T-0003 left undecided -> stays NEW
    })
    engine = ShiftEngine(make_script(tickets, duration=10), agent)
    events = engine.run()
    assert events[-1].kind == "shift_end"
    assert events[-1].data == {
        "tickets": 3,
        "new": 1,
        "triaged": 0,
        "resolved": 1,
        "escalated": 1,
        "sla_breached": 0,
        "incidents": 0,
        "incidents_resolved": 0,
    }
    assert engine.finished is True
    assert engine.tick() == []


def test_shift_end_appears_exactly_once():
    engine = ShiftEngine(make_script([make_ticket("T-0001", 0)], duration=10), ScriptedAgent())
    events = engine.run()
    assert len(of_kind(events, "shift_end")) == 1
    assert engine.run() == events  # idempotent once finished


def test_finished_waits_for_late_tickets_past_duration():
    ticket = make_ticket("T-0001", 50)
    agent = ScriptedAgent({"T-0001": make_decision("T-0001", resolve=True)})
    engine = ShiftEngine(make_script([ticket], duration=20), agent)
    for _ in range(4):
        engine.tick()
    assert engine.now == 20
    assert engine.finished is False  # duration reached but a ticket is undelivered
    events = engine.run()
    assert engine.finished is True
    assert events[-1].kind == "shift_end"
    assert events[-1].at_min == 50
    created = of_kind(events, "ticket_created")
    assert created[0].at_min == 50


def test_run_returns_full_log_including_shift_start():
    engine = ShiftEngine(make_script([make_ticket("T-0001", 0)], duration=10), ScriptedAgent())
    events = engine.run()
    assert events == engine.events
    assert events[0].kind == "shift_start"


def test_seq_strictly_increasing_and_kinds_valid():
    tickets = [
        make_ticket("T-0001", 0, truth=TicketTruth(root_cause="disk_full", priority=Priority.P0)),
        make_ticket("T-0002", 0),
        make_ticket("T-0003", 10),
    ]
    agent = ScriptedAgent({
        "T-0001": make_decision("T-0001"),  # will warn then breach
        "T-0002": make_decision("T-0002", resolve=True),
        "T-0003": make_decision("T-0003", resolve=True),
    })
    engine = ShiftEngine(make_script(tickets, duration=90), agent)
    events = engine.run()
    seqs = [e.seq for e in events]
    assert seqs == sorted(seqs)
    assert len(set(seqs)) == len(seqs)
    assert {e.kind for e in events} <= EVENT_KINDS


def test_event_log_json_round_trip():
    tickets = [make_ticket("T-0001", 0), make_ticket("T-0002", 0)]
    agent = ScriptedAgent({
        "T-0001": make_decision("T-0001", resolve=True),
        "T-0002": make_decision("T-0002", resolve=True),
    })
    engine = ShiftEngine(make_script(tickets, duration=10), agent)
    engine.run()
    payload = json.loads(to_json(engine.events))
    assert isinstance(payload, list)
    assert all(set(e) == {"seq", "at_min", "kind", "data"} for e in payload)


# -------------------------------------------------------------------- state()


def test_state_before_any_tick():
    engine = ShiftEngine(make_script([make_ticket("T-0001", 0)], duration=10), ScriptedAgent())
    state = engine.state()
    assert state["now"] == 0
    assert state["finished"] is False
    assert state["queue"] == []
    assert state["backend"] == "rules"
    assert [e["kind"] for e in state["recent_events"]] == ["shift_start"]


def test_state_shape_and_json_safety():
    truth = TicketTruth(root_cause="disk_full", priority=Priority.P2, incident_key="K1")
    tickets = [make_ticket("T-0001", 0, truth=truth), make_ticket("T-0002", 0, truth=truth)]
    agent = ScriptedAgent({
        "T-0001": make_decision("T-0001", resolve=True),
        "T-0002": make_decision("T-0002", resolve=True),
    })
    engine = ShiftEngine(make_script(tickets, duration=10), agent)
    engine.run()
    state = engine.state()
    assert set(state) == {
        "scenario", "seed", "backend", "now", "duration_min", "finished",
        "counters", "queue", "incidents", "recent_events",
    }
    dumped = json.dumps(state)  # must be JSON-safe as-is
    assert "truth" not in dumped  # ground truth never leaks to the dashboard
    row = state["queue"][0]
    assert set(row) == {
        "id", "title", "service", "channel", "reported_severity", "created_min",
        "status", "root_cause", "priority", "confidence", "incident_id",
        "triaged_min", "resolved_min", "escalated_min", "sla_deadline_min", "sla_breached",
    }
    assert row["status"] == "resolved"
    assert row["priority"] == "P2"
    assert all(isinstance(v, int) for v in state["counters"].values())
    assert len(state["recent_events"]) <= 50
    assert state["incidents"][0]["id"] == "INC-01"
    assert isinstance(state["incidents"][0]["rca"], str)


def test_state_counters_after_run():
    tickets = [make_ticket("T-0001", 0), make_ticket("T-0002", 0), make_ticket("T-0003", 0)]
    agent = ScriptedAgent({
        "T-0001": make_decision("T-0001", resolve=True),
        "T-0002": make_decision("T-0002", escalate=True),
    })
    engine = ShiftEngine(make_script(tickets, duration=10), agent)
    engine.run()
    counters = engine.state()["counters"]
    assert counters["tickets_total"] == 3
    assert counters["delivered"] == 3
    assert counters["new"] == 1
    assert counters["resolved"] == 1
    assert counters["escalated"] == 1
    assert counters["triaged"] == 0
    assert counters["incidents"] == 0
    assert counters["incidents_open"] == 0
    assert engine.state()["finished"] is True


def test_state_queue_sorted_by_creation_then_id():
    tickets = [make_ticket("T-0002", 10), make_ticket("T-0003", 0), make_ticket("T-0001", 10)]
    engine = ShiftEngine(make_script(tickets, duration=20), ScriptedAgent())
    engine.run()
    assert [row["id"] for row in engine.state()["queue"]] == ["T-0003", "T-0001", "T-0002"]


# ------------------------------------------------- integration with RuleBackend


def _rules_script(seed: int = 0) -> ShiftScript:
    """Keyword-rich tickets so RuleBackend classification is unambiguous."""
    disk_truth = TicketTruth(root_cause="disk_full", priority=Priority.P2, incident_key="K1")
    tickets = [
        make_ticket(
            "T-0001", 0,
            title="Disk space alert on warehouse-sync",
            body="Volume at 98%: no space left on device, storage nearly full, disk climbing.",
            service="warehouse-sync", channel=Channel.MONITORING, severity="sev2",
            truth=disk_truth,
        ),
        make_ticket(
            "T-0002", 5,
            title="Storage volume filling on reporting",
            body="Disk almost out of storage; no space left errors appearing in logs.",
            service="reporting", channel=Channel.MONITORING, severity="sev3",
            truth=disk_truth,
        ),
        make_ticket(
            "T-0003", 10,
            title="Suspicious login burst on auth",
            body="Multiple unauthorized access attempts detected; possible breach via "
                 "suspicious login activity from unknown IPs.",
            service="auth", channel=Channel.INTERNAL, severity="sev1",
            truth=TicketTruth(root_cause="security_breach", priority=Priority.P0,
                              escalation_required=True),
        ),
        make_ticket(
            "T-0004", 20,
            title="Database connection pool exhausted",
            body="Checkout database connection pool exhausted; queries piling up.",
            service="checkout-api", channel=Channel.MONITORING, severity="sev2",
            truth=TicketTruth(root_cause="db_pool_exhaustion", priority=Priority.P1),
        ),
        make_ticket(
            "T-0005", 25,
            title="Customer locked out, needs password reset",
            body="Customer reports being locked out after failed password attempts and "
                 "is requesting a password reset.",
            service="auth", channel=Channel.CUSTOMER, severity="sev4",
            truth=TicketTruth(root_cause="password_reset_noise", priority=Priority.P3),
        ),
    ]
    return make_script(tickets, duration=60, scenario="rules-integration", seed=seed)


def test_full_run_determinism_with_rule_backend():
    engine_a = ShiftEngine(_rules_script(), TriageAgent(RuleBackend(), seed=0))
    engine_b = ShiftEngine(_rules_script(), TriageAgent(RuleBackend(), seed=0))
    engine_a.run()
    engine_b.run()
    assert to_json(engine_a.events) == to_json(engine_b.events)
    assert engine_a.state() == engine_b.state()


def test_rule_backend_triages_every_ticket_and_finishes():
    engine = ShiftEngine(_rules_script(), TriageAgent(RuleBackend(), seed=0))
    events = engine.run()
    assert engine.finished is True
    assert len(of_kind(events, "triaged")) == 5
    assert all(item.status is not TicketStatus.NEW for item in engine.items.values())
    assert all(item.sla_deadline_min is not None for item in engine.items.values())
    # deadlines come from TRUE priority when truth is present
    assert engine.items["T-0003"].sla_deadline_min == 10 + SLA_RESOLVE_MINUTES[Priority.P0]
    assert events[-1].kind == "shift_end"
    assert {e.kind for e in events} <= EVENT_KINDS
    json.loads(to_json(events))  # whole log is JSON-safe
