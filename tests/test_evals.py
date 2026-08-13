"""Tests for firstline.evals: exact scorecard math on hand-built runs."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from firstline.evals import Scorecard, matrix_markdown, run_matrix, score_run
from firstline.models import (
    Channel,
    Priority,
    QueueItem,
    ShiftScript,
    Ticket,
    TicketStatus,
    TicketTruth,
    TriageDecision,
    serialize,
)

# ---------------------------------------------------------------- helpers


def make_ticket(
    n: int,
    root_cause: str = "dns_failure",
    priority: Priority = Priority.P1,
    created: int = 0,
    incident_key: str | None = None,
    escalation_required: bool = False,
    with_truth: bool = True,
) -> Ticket:
    truth = (
        TicketTruth(
            root_cause=root_cause,
            priority=priority,
            incident_key=incident_key,
            escalation_required=escalation_required,
        )
        if with_truth
        else None
    )
    return Ticket(
        id=f"T-{n:04d}",
        created_min=created,
        title=f"ticket {n}",
        body="something is broken",
        service="auth",
        channel=Channel.MONITORING,
        reported_severity="sev2",
        truth=truth,
    )


def make_item(
    ticket: Ticket,
    decided: str | None = None,
    decided_priority: Priority = Priority.P1,
    status: TicketStatus = TicketStatus.TRIAGED,
    resolved_min: int | None = None,
    escalated_min: int | None = None,
    sla_deadline_min: int | None = None,
    sla_breached: bool = False,
) -> QueueItem:
    decision = None
    if decided is not None:
        decision = TriageDecision(
            ticket_id=ticket.id,
            root_cause=decided,
            priority=decided_priority,
            escalate=escalated_min is not None,
            resolve=resolved_min is not None,
            rationale="because",
            confidence=0.8,
            backend="rules",
        )
    return QueueItem(
        ticket=ticket,
        status=status,
        decision=decision,
        triaged_min=None if decision is None else ticket.created_min,
        resolved_min=resolved_min,
        escalated_min=escalated_min,
        sla_deadline_min=sla_deadline_min,
        sla_breached=sla_breached,
    )


class FakeEngine:
    """Duck-typed stand-in exposing exactly what score_run reads."""

    def __init__(
        self,
        items: list[QueueItem],
        scenario: str = "unit",
        seed: int = 7,
        backend: str | None = "rules",
    ) -> None:
        self.items = {item.ticket.id: item for item in items}
        self.incidents: dict = {}
        self.events: list = []
        self.script = ShiftScript(
            scenario=scenario,
            seed=seed,
            duration_min=480,
            tickets=[item.ticket for item in items],
        )
        if backend is None:
            self.agent = SimpleNamespace()  # no .backend attribute
        else:
            self.agent = SimpleNamespace(backend=SimpleNamespace(name=backend))


def perfect_engine() -> FakeEngine:
    t1 = make_ticket(1, "dns_failure", Priority.P0, created=0, incident_key="K1")
    t2 = make_ticket(2, "dns_failure", Priority.P0, created=5, incident_key="K1")
    t3 = make_ticket(3, "dns_failure", Priority.P0, created=10, incident_key="K1")
    t4 = make_ticket(4, "security_breach", Priority.P0, created=0, escalation_required=True)
    t5 = make_ticket(5, "password_reset_noise", Priority.P3, created=20)
    return FakeEngine(
        [
            make_item(
                t1, "dns_failure", Priority.P0,
                status=TicketStatus.RESOLVED, resolved_min=30, sla_deadline_min=60,
            ),
            make_item(
                t2, "dns_failure", Priority.P0,
                status=TicketStatus.RESOLVED, resolved_min=35, sla_deadline_min=65,
            ),
            # resolved exactly at the deadline still counts as within SLA
            make_item(
                t3, "dns_failure", Priority.P0,
                status=TicketStatus.RESOLVED, resolved_min=70, sla_deadline_min=70,
            ),
            make_item(
                t4, "security_breach", Priority.P0,
                status=TicketStatus.ESCALATED, escalated_min=5, sla_deadline_min=60,
            ),
            make_item(
                t5, "password_reset_noise", Priority.P3,
                status=TicketStatus.RESOLVED, resolved_min=25, sla_deadline_min=500,
            ),
        ]
    )


# ---------------------------------------------------------------- score_run


class TestPerfectRun:
    def test_all_accuracy_metrics_are_one(self) -> None:
        card = score_run(perfect_engine())
        assert card.triage_accuracy == 1.0
        assert card.priority_exact == 1.0
        assert card.priority_within_one == 1.0
        assert card.escalation_precision == 1.0
        assert card.escalation_recall == 1.0
        assert card.cluster_accuracy == 1.0

    def test_counters_and_rates(self) -> None:
        card = score_run(perfect_engine())
        assert card.tickets == 5
        assert card.missed_p0 == 0
        assert card.sla_breach_rate == 0.0
        assert card.resolved_rate == 0.8  # 4 resolved, 1 escalated

    def test_composite_score_is_exactly_100(self) -> None:
        assert score_run(perfect_engine()).score == 100.0

    def test_metadata_from_engine(self) -> None:
        card = score_run(perfect_engine())
        assert card.scenario == "unit"
        assert card.backend == "rules"
        assert card.seed == 7


class TestAllWrongRun:
    def build(self) -> FakeEngine:
        t1 = make_ticket(1, "security_breach", Priority.P0, escalation_required=True)
        t2 = make_ticket(2, "dns_failure", Priority.P0)
        t3 = make_ticket(3, "password_reset_noise", Priority.P3)
        return FakeEngine(
            [
                # required escalation instead "resolved", late, wrong everything
                make_item(
                    t1, "password_reset_noise", Priority.P3,
                    status=TicketStatus.RESOLVED, resolved_min=200,
                    sla_deadline_min=60, sla_breached=True,
                ),
                # true P0 never resolved nor escalated
                make_item(
                    t2, "monitoring_false_alarm", Priority.P3,
                    status=TicketStatus.TRIAGED, sla_deadline_min=60, sla_breached=True,
                ),
                # noise ticket escalated although not required
                make_item(
                    t3, "security_breach", Priority.P0,
                    status=TicketStatus.ESCALATED, escalated_min=10, sla_deadline_min=480,
                ),
            ]
        )

    def test_zeros_across_the_board(self) -> None:
        card = score_run(self.build())
        assert card.triage_accuracy == 0.0
        assert card.priority_exact == 0.0
        assert card.priority_within_one == 0.0
        assert card.escalation_precision == 0.0
        assert card.escalation_recall == 0.0

    def test_missed_p0_counts_late_and_never(self) -> None:
        assert score_run(self.build()).missed_p0 == 2

    def test_rates(self) -> None:
        card = score_run(self.build())
        assert card.sla_breach_rate == pytest.approx(2 / 3)
        assert card.resolved_rate == pytest.approx(1 / 3)

    def test_score_clamped_to_zero(self) -> None:
        assert score_run(self.build()).score == 0.0


class TestPartialMetrics:
    def test_accuracy_and_priority_fractions(self) -> None:
        items = [
            make_item(make_ticket(1, "dns_failure", Priority.P1), "dns_failure", Priority.P1),
            make_item(make_ticket(2, "cert_expiry", Priority.P0), "dns_failure", Priority.P1),
            make_item(make_ticket(3, "disk_full", Priority.P2), "disk_full", Priority.P0),
            make_item(make_ticket(4, "memory_leak", Priority.P2), None, status=TicketStatus.NEW),
        ]
        card = score_run(FakeEngine(items))
        assert card.triage_accuracy == 0.5  # tickets 1 and 3
        assert card.priority_exact == 0.25  # ticket 1 only
        assert card.priority_within_one == 0.5  # tickets 1 and 2; undecided counts as miss

    def test_precision_and_recall_fractions(self) -> None:
        items = [
            make_item(
                make_ticket(1, "security_breach", Priority.P0, escalation_required=True),
                "security_breach", Priority.P0,
                status=TicketStatus.ESCALATED, escalated_min=5,
            ),
            make_item(
                make_ticket(2, "disk_full", Priority.P2),
                "disk_full", Priority.P2,
                status=TicketStatus.ESCALATED, escalated_min=5,
            ),
            make_item(
                make_ticket(3, "data_corruption", Priority.P0, escalation_required=True),
                "data_corruption", Priority.P0,
                status=TicketStatus.RESOLVED, resolved_min=10,
            ),
        ]
        card = score_run(FakeEngine(items))
        assert card.escalation_precision == 0.5
        assert card.escalation_recall == 0.5

    def test_none_escalated_but_one_required(self) -> None:
        items = [
            make_item(
                make_ticket(1, "security_breach", Priority.P0, escalation_required=True),
                "security_breach", Priority.P0,
                status=TicketStatus.RESOLVED, resolved_min=10,
            ),
        ]
        card = score_run(FakeEngine(items))
        assert card.escalation_precision == 1.0  # vacuous: nothing escalated
        assert card.escalation_recall == 0.0


class TestClusterAccuracy:
    def cluster(self, size: int, correct: int) -> list[QueueItem]:
        items = []
        for n in range(size):
            ticket = make_ticket(n + 1, "dns_failure", Priority.P0, incident_key="K1")
            decided = "dns_failure" if n < correct else "cache_stampede"
            items.append(make_item(ticket, decided, Priority.P0))
        return items

    def test_exactly_60_percent_counts(self) -> None:
        assert score_run(FakeEngine(self.cluster(5, 3))).cluster_accuracy == 1.0

    def test_below_60_percent_fails(self) -> None:
        assert score_run(FakeEngine(self.cluster(5, 2))).cluster_accuracy == 0.0

    def test_half_of_two_incidents(self) -> None:
        items = [
            make_item(make_ticket(1, "dns_failure", Priority.P0, incident_key="K1"),
                      "dns_failure", Priority.P0),
            make_item(make_ticket(2, "dns_failure", Priority.P0, incident_key="K1"),
                      "dns_failure", Priority.P0),
            make_item(make_ticket(3, "bad_deploy", Priority.P1, incident_key="K2"),
                      "config_typo", Priority.P1),
            make_item(make_ticket(4, "bad_deploy", Priority.P1, incident_key="K2"),
                      "config_typo", Priority.P1),
        ]
        assert score_run(FakeEngine(items)).cluster_accuracy == 0.5

    def test_single_ticket_incident_key_is_ignored(self) -> None:
        items = [
            make_item(make_ticket(1, "bad_deploy", Priority.P1, incident_key="K9"),
                      "config_typo", Priority.P1),
            make_item(make_ticket(2, "disk_full", Priority.P2), "disk_full", Priority.P2),
        ]
        assert score_run(FakeEngine(items)).cluster_accuracy == 1.0  # vacuous


class TestMissedP0:
    def test_escalated_late_is_missed(self) -> None:
        item = make_item(
            make_ticket(1, "cert_expiry", Priority.P0),
            "cert_expiry", Priority.P0,
            status=TicketStatus.ESCALATED, escalated_min=61, sla_deadline_min=60,
        )
        assert score_run(FakeEngine([item])).missed_p0 == 1

    def test_escalated_in_time_is_not_missed(self) -> None:
        item = make_item(
            make_ticket(1, "cert_expiry", Priority.P0),
            "cert_expiry", Priority.P0,
            status=TicketStatus.ESCALATED, escalated_min=60, sla_deadline_min=60,
        )
        assert score_run(FakeEngine([item])).missed_p0 == 0

    def test_deadline_fallback_uses_true_p0_sla(self) -> None:
        # No sla_deadline_min recorded: window is created_min + 60 for a true P0
        ok = make_item(
            make_ticket(1, "cert_expiry", Priority.P0, created=100),
            "cert_expiry", Priority.P0,
            status=TicketStatus.RESOLVED, resolved_min=160,
        )
        late = make_item(
            make_ticket(2, "cert_expiry", Priority.P0, created=100),
            "cert_expiry", Priority.P0,
            status=TicketStatus.RESOLVED, resolved_min=161,
        )
        card = score_run(FakeEngine([ok, late]))
        assert card.missed_p0 == 1

    def test_non_p0_never_counts(self) -> None:
        item = make_item(
            make_ticket(1, "db_pool_exhaustion", Priority.P1),
            "db_pool_exhaustion", Priority.P1,
            status=TicketStatus.TRIAGED, sla_deadline_min=10, sla_breached=True,
        )
        assert score_run(FakeEngine([item])).missed_p0 == 0


class TestCompositeScore:
    def missed_p0_engine(self, count: int) -> FakeEngine:
        items = [
            make_item(
                make_ticket(n + 1, "cert_expiry", Priority.P0),
                "cert_expiry", Priority.P0,
                status=TicketStatus.TRIAGED, sla_deadline_min=60,
            )
            for n in range(count)
        ]
        return FakeEngine(items)

    def test_each_missed_p0_costs_ten_points(self) -> None:
        # perfect metrics otherwise: 100 - 10*2 = 80
        assert score_run(self.missed_p0_engine(2)).score == 80.0

    def test_missed_p0_penalty_caps_at_zero(self) -> None:
        assert score_run(self.missed_p0_engine(12)).score == 0.0

    def test_score_never_negative_never_above_100(self) -> None:
        for engine in (perfect_engine(), self.missed_p0_engine(12)):
            assert 0.0 <= score_run(engine).score <= 100.0


class TestEdgeCases:
    def test_empty_engine_is_vacuously_perfect(self) -> None:
        card = score_run(FakeEngine([]))
        assert card.tickets == 0
        assert card.triage_accuracy == 1.0
        assert card.priority_exact == 1.0
        assert card.priority_within_one == 1.0
        assert card.escalation_precision == 1.0
        assert card.escalation_recall == 1.0
        assert card.cluster_accuracy == 1.0
        assert card.sla_breach_rate == 0.0
        assert card.resolved_rate == 0.0
        assert card.missed_p0 == 0
        assert card.score == 100.0

    def test_truthless_tickets_score_vacuously_but_count(self) -> None:
        items = [
            make_item(
                make_ticket(1, with_truth=False), "dns_failure", Priority.P1,
                status=TicketStatus.RESOLVED, resolved_min=5,
            ),
            make_item(make_ticket(2, with_truth=False), "disk_full", Priority.P2),
        ]
        card = score_run(FakeEngine(items))
        assert card.tickets == 2
        assert card.triage_accuracy == 1.0
        assert card.missed_p0 == 0
        assert card.resolved_rate == 0.5
        assert card.score == 100.0

    def test_backend_falls_back_to_decision_backend(self) -> None:
        items = [make_item(make_ticket(1, "disk_full", Priority.P2), "disk_full", Priority.P2)]
        card = score_run(FakeEngine(items, backend=None))
        assert card.backend == "rules"

    def test_backend_unknown_when_nothing_available(self) -> None:
        card = score_run(FakeEngine([], backend=None))
        assert card.backend == "unknown"

    def test_scorecard_serializes(self) -> None:
        data = serialize(score_run(perfect_engine()))
        assert isinstance(data, dict)
        assert data["score"] == 100.0
        assert data["scenario"] == "unit"


# ---------------------------------------------------------------- rows / markdown


def sample_card() -> Scorecard:
    return Scorecard(
        scenario="fog",
        backend="rules",
        seed=1,
        tickets=10,
        triage_accuracy=0.5,
        priority_exact=0.25,
        priority_within_one=0.75,
        missed_p0=1,
        escalation_precision=1.0,
        escalation_recall=0.5,
        cluster_accuracy=0.0,
        sla_breach_rate=0.1,
        resolved_rate=0.9,
        score=42.5,
    )


class TestScorecardPresentation:
    def test_rows_covers_every_field_in_order(self) -> None:
        rows = sample_card().rows()
        assert [label for label, _ in rows] == [
            "scenario", "backend", "seed", "tickets",
            "triage_accuracy", "priority_exact", "priority_within_one", "missed_p0",
            "escalation_precision", "escalation_recall", "cluster_accuracy",
            "sla_breach_rate", "resolved_rate", "score",
        ]

    def test_rows_values_are_formatted_strings(self) -> None:
        rows = dict(sample_card().rows())
        assert all(isinstance(v, str) for v in rows.values())
        assert rows["scenario"] == "fog"
        assert rows["seed"] == "1"
        assert rows["tickets"] == "10"
        assert rows["triage_accuracy"] == "0.500"
        assert rows["missed_p0"] == "1"
        assert rows["score"] == "42.5"

    def test_as_markdown_table_structure(self) -> None:
        lines = sample_card().as_markdown().splitlines()
        assert len(lines) == 2 + 14  # header + separator + one line per field
        assert lines[0] == "| metric | value |"
        assert set(lines[1].replace("|", "").split()) == {"---"}
        assert "| scenario | fog |" in lines
        assert "| score | 42.5 |" in lines
        assert all(line.startswith("|") and line.endswith("|") for line in lines)


class TestMatrixMarkdown:
    def test_structure_one_row_per_card(self) -> None:
        other = sample_card()
        other.scenario = "surge"
        other.score = 100.0
        text = matrix_markdown([sample_card(), other])
        lines = text.splitlines()
        assert len(lines) == 4
        assert lines[0].count("|") == 15  # 14 columns
        assert all(line.count("|") == 15 for line in lines)
        assert "scenario" in lines[0] and "score" in lines[0]
        assert "fog" in lines[2] and "42.5" in lines[2]
        assert "surge" in lines[3] and "100.0" in lines[3]

    def test_empty_cards_gives_header_only(self) -> None:
        lines = matrix_markdown([]).splitlines()
        assert len(lines) == 2


# ---------------------------------------------------------------- run_matrix (integration)


class TestRunMatrix:
    def test_two_scenarios_by_rules_backend(self) -> None:
        cards = run_matrix(["calm_tuesday", "surge"], ["rules"], seed=3)
        assert [card.scenario for card in cards] == ["calm_tuesday", "surge"]
        assert all(card.backend == "rules" for card in cards)
        assert all(card.seed == 3 for card in cards)
        assert all(card.tickets > 0 for card in cards)
        for card in cards:
            assert 0.0 <= card.score <= 100.0
            for value in (
                card.triage_accuracy, card.priority_exact, card.priority_within_one,
                card.escalation_precision, card.escalation_recall, card.cluster_accuracy,
                card.sla_breach_rate, card.resolved_rate,
            ):
                assert 0.0 <= value <= 1.0
            assert card.missed_p0 >= 0

    def test_deterministic_across_calls(self) -> None:
        first = run_matrix(["calm_tuesday"], ["rules"], seed=5)
        second = run_matrix(["calm_tuesday"], ["rules"], seed=5)
        assert first == second

    def test_matrix_markdown_over_real_cards(self) -> None:
        cards = run_matrix(["calm_tuesday"], ["rules"], seed=0)
        lines = matrix_markdown(cards).splitlines()
        assert len(lines) == 3
        assert "calm_tuesday" in lines[2]
