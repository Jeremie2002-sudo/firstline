"""Tests for firstline.models: Priority.parse, serialization, and public_view."""
from __future__ import annotations

import dataclasses
import json

import pytest

from firstline.models import (
    SHIFT_MINUTES,
    SLA_RESOLVE_MINUTES,
    TICK_MINUTES,
    Channel,
    Incident,
    Priority,
    QueueItem,
    ShiftEvent,
    ShiftScript,
    Ticket,
    TicketStatus,
    TicketTruth,
    TriageDecision,
    serialize,
    to_json,
)

# ------------------------------------------------------------------- fixtures


def make_ticket(with_truth: bool = True, **overrides: object) -> Ticket:
    """Build a representative ticket, optionally carrying ground truth."""
    truth = (
        TicketTruth(
            root_cause="dns_failure",
            priority=Priority.P0,
            incident_key="K1",
            escalation_required=False,
        )
        if with_truth
        else None
    )
    fields: dict = {
        "id": "T-0042",
        "created_min": 137,
        "title": "DNS lookups failing for checkout-api",
        "body": "Resolver fleet returning NXDOMAIN for internal names.",
        "service": "checkout-api",
        "channel": Channel.MONITORING,
        "reported_severity": "sev2",
        "truth": truth,
    }
    fields.update(overrides)
    return Ticket(**fields)


def make_decision() -> TriageDecision:
    return TriageDecision(
        ticket_id="T-0042",
        root_cause="dns_failure",
        priority=Priority.P0,
        escalate=False,
        resolve=True,
        rationale="Rules: matched root_cause 'dns_failure' at confidence 0.75.",
        confidence=0.75,
        backend="rules",
    )


# -------------------------------------------------------------- Priority.parse


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("P0", Priority.P0),
        ("P1", Priority.P1),
        ("P2", Priority.P2),
        ("P3", Priority.P3),
        ("p1", Priority.P1),
        (" p2 ", Priority.P2),
        ("0", Priority.P0),
        ("2", Priority.P2),
        ("priority 3", Priority.P3),
        ("Priority 1", Priority.P1),
        ("PRIORITY2", Priority.P2),
        ("priority p1", Priority.P1),
        ("P3 - low", Priority.P3),
        ("p2 high", Priority.P2),
        ("P10", Priority.P1),  # lenient: extra digits after "P1" are dropped
        ("3 - low", Priority.P3),
    ],
)
def test_priority_parse_lenient_accepts(raw: str, expected: Priority) -> None:
    assert Priority.parse(raw) is expected


@pytest.mark.parametrize(
    "raw",
    ["", "sev1", "high", "critical", "P", "P9", "P4", "5", "P-1", "urgent!!", "??"],
)
def test_priority_parse_hopeless_returns_none(raw: str) -> None:
    assert Priority.parse(raw) is None


def test_priority_parse_none_input_returns_none() -> None:
    assert Priority.parse(None) is None  # type: ignore[arg-type]


def test_priority_rank_orders_p0_most_urgent() -> None:
    assert [p.rank for p in (Priority.P0, Priority.P1, Priority.P2, Priority.P3)] == [0, 1, 2, 3]


def test_priority_is_a_string_enum() -> None:
    assert Priority.P2 == "P2"
    assert Priority("P3") is Priority.P3
    assert Priority.P0.value == "P0"


# ------------------------------------------------------------------- constants


def test_sla_table_covers_every_priority_with_expected_minutes() -> None:
    assert SLA_RESOLVE_MINUTES == {
        Priority.P0: 60,
        Priority.P1: 120,
        Priority.P2: 240,
        Priority.P3: 480,
    }


def test_sla_minutes_grow_with_rank() -> None:
    ordered = [SLA_RESOLVE_MINUTES[p] for p in sorted(Priority, key=lambda p: p.rank)]
    assert ordered == sorted(ordered)
    assert len(set(ordered)) == len(ordered)


def test_shift_constants() -> None:
    assert SHIFT_MINUTES == 480
    assert TICK_MINUTES == 5
    assert SHIFT_MINUTES % TICK_MINUTES == 0


def test_channel_and_status_values() -> None:
    assert {c.value for c in Channel} == {"monitoring", "customer", "internal"}
    assert {s.value for s in TicketStatus} == {"new", "triaged", "escalated", "resolved"}


# ------------------------------------------------------------------- serialize


def test_serialize_enum_becomes_value() -> None:
    assert serialize(Priority.P1) == "P1"
    assert serialize(Channel.CUSTOMER) == "customer"
    assert serialize(TicketStatus.ESCALATED) == "escalated"


def test_serialize_scalars_pass_through() -> None:
    for value in (0, 42, 1.5, "text", None, True, False):
        assert serialize(value) == value


def test_serialize_list_and_tuple_become_lists() -> None:
    assert serialize((Priority.P0, Priority.P3)) == ["P0", "P3"]
    assert serialize([Channel.INTERNAL]) == ["internal"]
    assert serialize([]) == []


def test_serialize_plain_dict_converts_enum_values() -> None:
    assert serialize({"prio": Priority.P2, "n": 3}) == {"prio": "P2", "n": 3}


def test_serialize_nested_ticket_with_truth() -> None:
    ticket = make_ticket()
    assert serialize(ticket) == {
        "id": "T-0042",
        "created_min": 137,
        "title": "DNS lookups failing for checkout-api",
        "body": "Resolver fleet returning NXDOMAIN for internal names.",
        "service": "checkout-api",
        "channel": "monitoring",
        "reported_severity": "sev2",
        "truth": {
            "root_cause": "dns_failure",
            "priority": "P0",
            "incident_key": "K1",
            "escalation_required": False,
        },
    }


def test_serialize_ticket_without_truth_keeps_none() -> None:
    assert serialize(make_ticket(with_truth=False))["truth"] is None


def test_serialize_decision_converts_priority() -> None:
    data = serialize(make_decision())
    assert data["priority"] == "P0"
    assert data["escalate"] is False
    assert data["confidence"] == 0.75
    assert data["backend"] == "rules"


def test_serialize_queue_item_deeply() -> None:
    item = QueueItem(ticket=make_ticket(), status=TicketStatus.TRIAGED, decision=make_decision())
    data = serialize(item)
    assert data["status"] == "triaged"
    assert data["ticket"]["truth"]["priority"] == "P0"
    assert data["decision"]["ticket_id"] == "T-0042"
    assert data["incident_id"] is None
    assert data["sla_breached"] is False


def test_serialize_shift_script_and_event() -> None:
    script = ShiftScript(scenario="fog", seed=7, duration_min=480, tickets=[make_ticket()])
    data = serialize(script)
    assert data["scenario"] == "fog"
    assert data["tickets"][0]["channel"] == "monitoring"

    event = ShiftEvent(seq=3, at_min=25, kind="triaged", data={"priority": Priority.P1})
    assert serialize(event) == {
        "seq": 3,
        "at_min": 25,
        "kind": "triaged",
        "data": {"priority": "P1"},
    }


def test_serialize_incident() -> None:
    incident = Incident(id="INC-01", root_cause="bad_deploy", ticket_ids=["T-0001"], opened_min=90)
    assert serialize(incident) == {
        "id": "INC-01",
        "root_cause": "bad_deploy",
        "ticket_ids": ["T-0001"],
        "opened_min": 90,
        "resolved_min": None,
        "rca": None,
    }


# --------------------------------------------------------------------- to_json


def test_to_json_round_trips_through_json_loads() -> None:
    ticket = make_ticket()
    assert json.loads(to_json(ticket)) == serialize(ticket)


def test_to_json_accepts_dumps_kwargs() -> None:
    text = to_json(make_decision(), sort_keys=True, indent=2)
    assert isinstance(text, str)
    assert "\n" in text
    keys = list(json.loads(text))
    assert keys == sorted(keys)


def test_to_json_of_sla_table_uses_string_keys() -> None:
    assert json.loads(to_json(SLA_RESOLVE_MINUTES)) == {"P0": 60, "P1": 120, "P2": 240, "P3": 480}


def test_to_json_identical_for_equal_objects() -> None:
    assert to_json(make_ticket(), sort_keys=True) == to_json(make_ticket(), sort_keys=True)


# ----------------------------------------------------------------- public_view


def test_public_view_has_exactly_the_allowed_keys() -> None:
    view = make_ticket().public_view()
    assert set(view) == {
        "id",
        "created_min",
        "title",
        "body",
        "service",
        "channel",
        "reported_severity",
    }


def test_public_view_strips_truth_entirely() -> None:
    view = make_ticket().public_view()
    assert "truth" not in view
    assert "dns_failure" not in json.dumps(view)  # root cause never leaks
    assert make_ticket().public_view() == make_ticket(with_truth=False).public_view()


def test_public_view_values_and_channel_string() -> None:
    view = make_ticket().public_view()
    assert view["id"] == "T-0042"
    assert view["created_min"] == 137
    assert view["channel"] == "monitoring"
    assert isinstance(view["channel"], str)
    assert view["reported_severity"] == "sev2"


def test_public_view_is_json_safe() -> None:
    json.dumps(make_ticket().public_view())  # must not raise


# ----------------------------------------------------------- dataclass hygiene


def test_ticket_and_truth_are_frozen() -> None:
    ticket = make_ticket()
    with pytest.raises(dataclasses.FrozenInstanceError):
        ticket.title = "edited"  # type: ignore[misc]
    with pytest.raises(dataclasses.FrozenInstanceError):
        ticket.truth.priority = Priority.P3  # type: ignore[union-attr, misc]


def test_triage_decision_is_mutable_for_honesty_pass() -> None:
    decision = make_decision()
    decision.escalate = True
    decision.resolve = False
    assert decision.escalate and not decision.resolve


def test_queue_item_defaults() -> None:
    item = QueueItem(ticket=make_ticket())
    assert item.status is TicketStatus.NEW
    assert item.decision is None
    assert item.incident_id is None
    assert item.triaged_min is None
    assert item.resolved_min is None
    assert item.escalated_min is None
    assert item.sla_deadline_min is None
    assert item.sla_breached is False


def test_default_factories_are_not_shared() -> None:
    a, b = Incident(id="INC-01", root_cause="x"), Incident(id="INC-02", root_cause="y")
    a.ticket_ids.append("T-0001")
    assert b.ticket_ids == []

    e1, e2 = ShiftEvent(seq=1, at_min=0, kind="shift_start"), ShiftEvent(seq=2, at_min=0, kind="k")
    e1.data["x"] = 1
    assert e2.data == {}

    s1 = ShiftScript(scenario="a", seed=0, duration_min=480)
    s2 = ShiftScript(scenario="b", seed=1, duration_min=480)
    s1.tickets.append(make_ticket())
    assert s2.tickets == []
