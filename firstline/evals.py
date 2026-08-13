"""Eval harness: score a finished shift run against the hidden ground truth.

This is the ONLY module in firstline allowed to read ``Ticket.truth``. It reads a
run's outcome exclusively from the engine's ``items`` / ``incidents`` / ``events``
(plus the script/agent metadata needed to label the scorecard) and never re-runs
the agent.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from .models import SLA_RESOLVE_MINUTES, Priority, QueueItem, TicketStatus

if TYPE_CHECKING:  # pragma: no cover - import for type checkers only
    from .engine import ShiftEngine


@dataclass
class Scorecard:
    """Metrics for one (scenario, backend, seed) run. All fields float or int."""

    scenario: str
    backend: str
    seed: int
    tickets: int
    triage_accuracy: float
    priority_exact: float
    priority_within_one: float
    missed_p0: int
    escalation_precision: float
    escalation_recall: float
    cluster_accuracy: float
    sla_breach_rate: float
    resolved_rate: float
    score: float

    def rows(self) -> list[tuple[str, str]]:
        """Pretty (label, value) pairs, one per field, in declaration order."""
        return [
            ("scenario", self.scenario),
            ("backend", self.backend),
            ("seed", str(self.seed)),
            ("tickets", str(self.tickets)),
            ("triage_accuracy", f"{self.triage_accuracy:.3f}"),
            ("priority_exact", f"{self.priority_exact:.3f}"),
            ("priority_within_one", f"{self.priority_within_one:.3f}"),
            ("missed_p0", str(self.missed_p0)),
            ("escalation_precision", f"{self.escalation_precision:.3f}"),
            ("escalation_recall", f"{self.escalation_recall:.3f}"),
            ("cluster_accuracy", f"{self.cluster_accuracy:.3f}"),
            ("sla_breach_rate", f"{self.sla_breach_rate:.3f}"),
            ("resolved_rate", f"{self.resolved_rate:.3f}"),
            ("score", f"{self.score:.1f}"),
        ]

    def as_markdown(self) -> str:
        """Two-column markdown table (metric / value) built from :meth:`rows`."""
        lines = ["| metric | value |", "| --- | --- |"]
        lines.extend(f"| {label} | {value} |" for label, value in self.rows())
        return "\n".join(lines)


def _composite(
    triage_accuracy: float,
    priority_within_one: float,
    escalation_precision: float,
    escalation_recall: float,
    sla_breach_rate: float,
    missed_p0: int,
) -> float:
    """0-100 composite score per the design contract, clamped to [0, 100]."""
    raw = (
        30.0 * triage_accuracy
        + 20.0 * priority_within_one
        + 15.0 * escalation_precision
        + 15.0 * escalation_recall
        + 20.0 * (1.0 - sla_breach_rate)
        - 10.0 * missed_p0
    )
    return max(0.0, min(100.0, raw))


def _decided_root_cause(item: QueueItem) -> str | None:
    return item.decision.root_cause if item.decision is not None else None


def _was_escalated(item: QueueItem) -> bool:
    return item.status is TicketStatus.ESCALATED or item.escalated_min is not None


def score_run(engine: ShiftEngine) -> Scorecard:
    """Score a finished (or in-progress) run against ``Ticket.truth``.

    Reads only the engine's ``items`` (queue state, decisions, timestamps) plus
    script/agent metadata for labeling. Vacuous denominators score 1.0: no
    truth-bearing tickets, nothing escalated (precision), nothing requiring
    escalation (recall), no true multi-ticket incidents (cluster accuracy).
    """
    items: dict[str, QueueItem] = engine.items
    all_items = list(items.values())
    truthy = [it for it in all_items if it.ticket.truth is not None]

    n_truth = len(truthy)
    correct_rc = 0
    prio_exact = 0
    prio_within = 0
    for it in truthy:
        truth = it.ticket.truth
        assert truth is not None  # narrowed above
        if it.decision is None:
            continue
        if it.decision.root_cause == truth.root_cause:
            correct_rc += 1
        gap = abs(it.decision.priority.rank - truth.priority.rank)
        if gap == 0:
            prio_exact += 1
        if gap <= 1:
            prio_within += 1

    triage_accuracy = correct_rc / n_truth if n_truth else 1.0
    priority_exact = prio_exact / n_truth if n_truth else 1.0
    priority_within_one = prio_within / n_truth if n_truth else 1.0

    escalated = [it for it in truthy if _was_escalated(it)]
    required = [it for it in truthy if it.ticket.truth.escalation_required]  # type: ignore[union-attr]
    esc_and_req = sum(1 for it in escalated if it.ticket.truth.escalation_required)  # type: ignore[union-attr]
    escalation_precision = esc_and_req / len(escalated) if escalated else 1.0
    escalation_recall = esc_and_req / len(required) if required else 1.0

    missed_p0 = 0
    for it in truthy:
        truth = it.ticket.truth
        assert truth is not None
        if truth.priority is not Priority.P0:
            continue
        deadline = it.sla_deadline_min
        if deadline is None:
            deadline = it.ticket.created_min + SLA_RESOLVE_MINUTES[Priority.P0]
        resolved_in_time = it.resolved_min is not None and it.resolved_min <= deadline
        escalated_in_time = it.escalated_min is not None and it.escalated_min <= deadline
        if not (resolved_in_time or escalated_in_time):
            missed_p0 += 1

    groups: dict[str, list[QueueItem]] = {}
    for it in truthy:
        key = it.ticket.truth.incident_key  # type: ignore[union-attr]
        if key:
            groups.setdefault(key, []).append(it)
    multi = [members for members in groups.values() if len(members) >= 2]
    if multi:
        good = 0
        for members in multi:
            hits = sum(
                1
                for it in members
                if _decided_root_cause(it) == it.ticket.truth.root_cause  # type: ignore[union-attr]
            )
            if 5 * hits >= 3 * len(members):  # hits/len >= 0.6 in exact integer math
                good += 1
        cluster_accuracy = good / len(multi)
    else:
        cluster_accuracy = 1.0

    n_all = len(all_items)
    sla_breach_rate = sum(1 for it in all_items if it.sla_breached) / n_all if n_all else 0.0
    resolved_rate = (
        sum(1 for it in all_items if it.status is TicketStatus.RESOLVED) / n_all if n_all else 0.0
    )

    script = getattr(engine, "script", None)
    agent = getattr(engine, "agent", None)
    backend_name = getattr(getattr(agent, "backend", None), "name", None)
    if not backend_name:
        backend_name = next(
            (it.decision.backend for it in all_items if it.decision is not None), "unknown"
        )

    return Scorecard(
        scenario=str(getattr(script, "scenario", "unknown")),
        backend=str(backend_name),
        seed=int(getattr(script, "seed", 0)),
        tickets=n_all,
        triage_accuracy=triage_accuracy,
        priority_exact=priority_exact,
        priority_within_one=priority_within_one,
        missed_p0=missed_p0,
        escalation_precision=escalation_precision,
        escalation_recall=escalation_recall,
        cluster_accuracy=cluster_accuracy,
        sla_breach_rate=sla_breach_rate,
        resolved_rate=resolved_rate,
        score=_composite(
            triage_accuracy,
            priority_within_one,
            escalation_precision,
            escalation_recall,
            sla_breach_rate,
            missed_p0,
        ),
    )


def run_matrix(scenarios: list[str], backends: list[str], seed: int) -> list[Scorecard]:
    """Run every (scenario, backend) cell with a fresh engine and score each run.

    Cells are ordered scenario-major (all backends for the first scenario, then
    the next scenario). ``backends`` entries are specs for ``choose_backend``.
    """
    from .agent import TriageAgent
    from .backends import choose_backend
    from .engine import ShiftEngine
    from .simulator import generate_shift

    cards: list[Scorecard] = []
    for scenario in scenarios:
        for spec in backends:
            script = generate_shift(scenario, seed=seed)
            backend = choose_backend(spec, seed=seed)
            agent = TriageAgent(backend, seed=seed)
            eng = ShiftEngine(script, agent)
            eng.run()
            cards.append(score_run(eng))
    return cards


_MATRIX_HEADERS = (
    "scenario",
    "backend",
    "seed",
    "tickets",
    "triage_acc",
    "prio_exact",
    "prio_w1",
    "missed_p0",
    "esc_prec",
    "esc_recall",
    "cluster_acc",
    "sla_breach",
    "resolved",
    "score",
)


def matrix_markdown(cards: list[Scorecard]) -> str:
    """Render scorecards as one markdown table, one row per card."""
    lines = [
        "| " + " | ".join(_MATRIX_HEADERS) + " |",
        "| " + " | ".join("---" for _ in _MATRIX_HEADERS) + " |",
    ]
    for c in cards:
        cells = (
            c.scenario,
            c.backend,
            str(c.seed),
            str(c.tickets),
            f"{c.triage_accuracy:.3f}",
            f"{c.priority_exact:.3f}",
            f"{c.priority_within_one:.3f}",
            str(c.missed_p0),
            f"{c.escalation_precision:.3f}",
            f"{c.escalation_recall:.3f}",
            f"{c.cluster_accuracy:.3f}",
            f"{c.sla_breach_rate:.3f}",
            f"{c.resolved_rate:.3f}",
            f"{c.score:.1f}",
        )
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)
