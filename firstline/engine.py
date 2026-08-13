"""Shift engine: the deterministic heart of firstline.

:class:`ShiftEngine` advances simulated time in ``TICK_MINUTES`` steps. Each tick
it delivers due tickets, hands them to the :class:`~firstline.agent.TriageAgent`,
applies the resulting decisions (status transitions plus SLA deadlines), clusters
tickets into incidents, writes RCAs for incidents whose members are all terminal,
and raises SLA warnings and breaches. Every state change is appended to an
event log whose ``seq`` is strictly increasing; with a deterministic agent the
log is byte-identical across runs of the same script.
"""
from __future__ import annotations

from collections import Counter
from typing import TYPE_CHECKING

from firstline.models import (
    SLA_RESOLVE_MINUTES,
    TICK_MINUTES,
    Incident,
    QueueItem,
    ShiftEvent,
    ShiftScript,
    Ticket,
    TicketStatus,
    TriageDecision,
    serialize,
)

if TYPE_CHECKING:  # pragma: no cover - import for type checkers only
    from firstline.agent import TriageAgent

#: An incident accepts new tickets only within this many minutes of its last activity.
CLUSTER_WINDOW_MINUTES = 90

#: An SLA warning fires once a ticket is within this many minutes of its deadline.
SLA_WARNING_MINUTES = 15

#: How many trailing events ``ShiftEngine.state`` includes.
RECENT_EVENTS = 50

#: Ticket statuses that count as "done" for incident resolution.
_TERMINAL = (TicketStatus.RESOLVED, TicketStatus.ESCALATED)

#: Ticket statuses eligible for clustering into incidents.
_CLUSTERABLE = (TicketStatus.TRIAGED, TicketStatus.RESOLVED)

_RCA_SYSTEM_PROMPT = (
    "You are a senior SRE writing a concise incident RCA. Respond in plain text "
    "with: a one-line summary, a timeline, the affected services, the root cause, "
    "and a suggested corrective action. No markdown, no JSON."
)

#: Per-archetype corrective action used by the template RCA.
CORRECTIVE_ACTIONS: dict[str, str] = {
    "bad_deploy": "Roll back the offending release and gate future deploys behind a canary stage.",
    "cert_expiry": "Renew and roll out the certificate; add expiry monitoring with 30-day alerts.",
    "db_pool_exhaustion": (
        "Raise pool limits, recycle leaked connections, and alert on pool saturation."
    ),
    "disk_full": "Purge or archive stale data, expand the volume, and alert at 80% disk usage.",
    "memory_leak": "Restart affected instances, ship the leak fix, and alert on memory growth.",
    "dns_failure": (
        "Fail over to secondary DNS, correct the zone records, and lower TTLs during recovery."
    ),
    "upstream_rate_limit": (
        "Add client-side backoff and caching; negotiate a higher quota with the provider."
    ),
    "payment_gateway_timeout": (
        "Fail over to the backup payment provider and tighten gateway timeout alerting."
    ),
    "cache_stampede": "Add request coalescing and staggered TTLs; pre-warm the cache after flushes.",
    "config_typo": "Revert the config change and require review plus validation for config edits.",
    "queue_backlog": "Scale out consumers, drain the backlog, and alert on consumer lag thresholds.",
    "monitoring_false_alarm": "Tune alert thresholds and add hysteresis to the flapping monitor.",
    "security_breach": (
        "Rotate exposed credentials, lock affected accounts, and run a full forensic review."
    ),
    "data_corruption": (
        "Restore from the last known-good backup and add integrity checks to the write path."
    ),
    "password_reset_noise": (
        "Point users at self-service reset and rate-limit automated lockout handling."
    ),
}

_DEFAULT_ACTION = "Investigate with the owning team and document the permanent fix."


class ShiftEngine:
    """Drives one simulated shift tick by tick.

    Attributes:
        script: The immutable shift being replayed.
        agent: The triage agent consulted for every batch of arrivals.
        items: Mutable per-ticket state, keyed by ticket id.
        incidents: Clusters the agent's decisions produced, keyed by incident id.
        events: The append-only event log (``seq`` strictly increasing).
    """

    def __init__(self, script: ShiftScript, agent: TriageAgent) -> None:
        """Bind a script to an agent and emit ``shift_start`` at minute 0."""
        self.script = script
        self.agent = agent
        self.items: dict[str, QueueItem] = {}
        self.incidents: dict[str, Incident] = {}
        self.events: list[ShiftEvent] = []
        self._now = 0
        self._seq = 0
        self._ended = False
        self._delivered = 0
        self._ordered: list[Ticket] = sorted(script.tickets, key=lambda t: (t.created_min, t.id))
        self._warned: set[str] = set()
        self._activity: dict[str, int] = {}
        self._inc_counter = 0
        self._emit(
            "shift_start",
            {
                "scenario": script.scenario,
                "seed": script.seed,
                "duration_min": script.duration_min,
                "total_tickets": len(script.tickets),
            },
        )

    @property
    def now(self) -> int:
        """Current simulated time in minutes from shift start."""
        return self._now

    @property
    def finished(self) -> bool:
        """True once the shift has ended.

        The shift ends on the first tick where ``now >= duration_min`` and every
        scripted ticket has been delivered; ``shift_end`` is emitted exactly then.
        """
        return self._ended

    def tick(self) -> list[ShiftEvent]:
        """Advance ``TICK_MINUTES`` and run one engine cycle.

        Order within a tick: deliver due tickets, triage them via the agent,
        apply decisions, cluster, resolve incidents (with RCA), check SLAs, and
        finally end the shift when due. Returns only this tick's new events
        (which are also appended to :attr:`events`). No-op once finished.
        """
        if self._ended:
            return []
        mark = len(self.events)
        self._now += TICK_MINUTES
        arrivals = self._deliver_due()
        decided: list[str] = []
        if arrivals:
            view = self._queue_view(exclude={t.id for t in arrivals})
            decisions: list[TriageDecision] = self.agent.process(list(arrivals), view, self._now)
            decided = self._apply_decisions(decisions)
        self._cluster(decided)
        self._close_incidents()
        self._check_sla()
        if self._now >= self.script.duration_min and self._delivered >= len(self._ordered):
            self._emit("shift_end", self._summary())
            self._ended = True
        return self.events[mark:]

    def run(self) -> list[ShiftEvent]:
        """Tick until the shift finishes; return the full event log (a copy)."""
        while not self._ended:
            self.tick()
        return list(self.events)

    def state(self) -> dict:
        """JSON-safe dashboard snapshot: clock, counters, queue, incidents, recent events."""
        counters = self._summary()
        counters["tickets_total"] = len(self._ordered)
        counters["delivered"] = self._delivered
        counters["incidents_open"] = counters["incidents"] - counters["incidents_resolved"]
        backend = getattr(self.agent, "backend", None)
        return {
            "scenario": self.script.scenario,
            "seed": self.script.seed,
            "backend": str(getattr(backend, "name", "unknown")),
            "now": self._now,
            "duration_min": self.script.duration_min,
            "finished": self._ended,
            "counters": counters,
            "queue": [self._item_view(item) for item in self._sorted_items()],
            "incidents": [serialize(inc) for inc in self.incidents.values()],
            "recent_events": [serialize(ev) for ev in self.events[-RECENT_EVENTS:]],
        }

    # ------------------------------------------------------------------ internals

    def _emit(self, kind: str, data: dict) -> ShiftEvent:
        """Append one event to the log with the next sequence number."""
        self._seq += 1
        event = ShiftEvent(seq=self._seq, at_min=self._now, kind=kind, data=data)
        self.events.append(event)
        return event

    def _deliver_due(self) -> list[Ticket]:
        """Move every ticket with ``created_min <= now`` into the queue."""
        arrivals: list[Ticket] = []
        while self._delivered < len(self._ordered):
            ticket = self._ordered[self._delivered]
            if ticket.created_min > self._now:
                break
            self._delivered += 1
            self.items[ticket.id] = QueueItem(ticket=ticket)
            self._emit("ticket_created", ticket.public_view())
            arrivals.append(ticket)
        return arrivals

    def _sorted_items(self) -> list[QueueItem]:
        """Queue items in deterministic (created_min, id) order."""
        return sorted(self.items.values(), key=lambda it: (it.ticket.created_min, it.ticket.id))

    def _queue_view(self, exclude: set[str]) -> list[dict]:
        """Compact truth-free digest of the existing queue for the agent."""
        view: list[dict] = []
        for item in self._sorted_items():
            ticket = item.ticket
            if ticket.id in exclude:
                continue
            decision = item.decision
            view.append(
                {
                    "id": ticket.id,
                    "title": ticket.title,
                    "service": ticket.service,
                    "channel": ticket.channel.value,
                    "created_min": ticket.created_min,
                    "status": item.status.value,
                    "root_cause": decision.root_cause if decision else None,
                    "priority": decision.priority.value if decision else None,
                    "incident_id": item.incident_id,
                }
            )
        return view

    def _apply_decisions(self, decisions: list[TriageDecision]) -> list[str]:
        """Apply agent verdicts to NEW tickets; return the ids actually decided."""
        applied: list[str] = []
        for decision in decisions:
            item = self.items.get(decision.ticket_id)
            if item is None or item.status is not TicketStatus.NEW:
                continue
            ticket = item.ticket
            item.decision = decision
            item.status = TicketStatus.TRIAGED
            item.triaged_min = self._now
            truth = ticket.truth
            sla_priority = truth.priority if truth is not None else decision.priority
            item.sla_deadline_min = ticket.created_min + SLA_RESOLVE_MINUTES[sla_priority]
            self._emit(
                "triaged",
                {
                    "ticket_id": ticket.id,
                    "root_cause": decision.root_cause,
                    "priority": decision.priority.value,
                    "escalate": decision.escalate,
                    "resolve": decision.resolve,
                    "confidence": decision.confidence,
                    "rationale": decision.rationale,
                    "backend": decision.backend,
                    "sla_deadline_min": item.sla_deadline_min,
                },
            )
            if "fallback" in decision.backend:
                self._emit(
                    "backend_note",
                    {
                        "ticket_id": ticket.id,
                        "backend": decision.backend,
                        "note": "agent fell back to rules for this ticket",
                    },
                )
            if decision.escalate:
                item.status = TicketStatus.ESCALATED
                item.escalated_min = self._now
                self._emit(
                    "escalated", {"ticket_id": ticket.id, "root_cause": decision.root_cause}
                )
            elif decision.resolve:
                item.status = TicketStatus.RESOLVED
                item.resolved_min = self._now
                self._emit(
                    "resolved", {"ticket_id": ticket.id, "root_cause": decision.root_cause}
                )
            applied.append(ticket.id)
        return applied

    def _clusterable(self, item: QueueItem) -> bool:
        """True when a ticket may join or found an incident."""
        return (
            item.decision is not None
            and item.decision.root_cause != "unknown"
            and item.status in _CLUSTERABLE
        )

    def _open_incident_within_window(self, root_cause: str) -> Incident | None:
        """First open incident with this root cause whose activity is recent enough."""
        for incident in self.incidents.values():
            if (
                incident.resolved_min is None
                and incident.root_cause == root_cause
                and self._now - self._activity[incident.id] <= CLUSTER_WINDOW_MINUTES
            ):
                return incident
        return None

    def _attach(self, incident: Incident, item: QueueItem) -> None:
        """Add a ticket to an incident, refresh its activity, and log it."""
        item.incident_id = incident.id
        incident.ticket_ids.append(item.ticket.id)
        self._activity[incident.id] = self._now
        self._emit(
            "clustered",
            {
                "incident_id": incident.id,
                "ticket_id": item.ticket.id,
                "root_cause": incident.root_cause,
            },
        )

    def _cluster(self, decided: list[str]) -> None:
        """Attach freshly decided tickets to incidents, founding new ones as needed."""
        order = sorted(decided, key=lambda tid: (self.items[tid].ticket.created_min, tid))
        for tid in order:
            item = self.items[tid]
            if item.incident_id is not None or not self._clusterable(item):
                continue
            root_cause = item.decision.root_cause  # type: ignore[union-attr]
            incident = self._open_incident_within_window(root_cause)
            if incident is not None:
                self._attach(incident, item)
                continue
            members = [
                candidate
                for candidate in self._sorted_items()
                if candidate.incident_id is None
                and self._clusterable(candidate)
                and candidate.decision is not None
                and candidate.decision.root_cause == root_cause
            ]
            if len(members) < 2:
                continue
            self._inc_counter += 1
            incident = Incident(
                id=f"INC-{self._inc_counter:02d}", root_cause=root_cause, opened_min=self._now
            )
            self.incidents[incident.id] = incident
            self._activity[incident.id] = self._now
            for member in members:
                self._attach(incident, member)

    def _close_incidents(self) -> None:
        """Resolve incidents whose members are all terminal and write their RCAs."""
        for incident in self.incidents.values():
            if incident.resolved_min is not None or not incident.ticket_ids:
                continue
            if not all(self.items[tid].status in _TERMINAL for tid in incident.ticket_ids):
                continue
            incident.resolved_min = self._now
            self._emit(
                "resolved",
                {
                    "incident_id": incident.id,
                    "root_cause": incident.root_cause,
                    "ticket_ids": list(incident.ticket_ids),
                },
            )
            incident.rca = self._write_rca(incident)
            self._emit(
                "rca_written",
                {
                    "incident_id": incident.id,
                    "root_cause": incident.root_cause,
                    "rca": incident.rca,
                },
            )

    def _write_rca(self, incident: Incident) -> str:
        """Produce the RCA: one LLM shot for LLM backends, template otherwise."""
        backend = getattr(self.agent, "backend", None)
        name = str(getattr(backend, "name", "rules"))
        complete = getattr(backend, "complete", None)
        if backend is None or complete is None or name.startswith("rules"):
            return self._template_rca(incident)
        try:
            text = str(complete(_RCA_SYSTEM_PROMPT, self._rca_user_prompt(incident)) or "").strip()
            if not text:
                raise ValueError("empty RCA completion")
            return text
        except Exception as exc:
            self._emit(
                "backend_note",
                {
                    "incident_id": incident.id,
                    "backend": name,
                    "note": f"rca fell back to template: {type(exc).__name__}",
                },
            )
            return self._template_rca(incident)

    def _members(self, incident: Incident) -> list[Ticket]:
        """Member tickets of an incident in (created_min, id) order."""
        tickets = [self.items[tid].ticket for tid in incident.ticket_ids]
        return sorted(tickets, key=lambda t: (t.created_min, t.id))

    def _rca_user_prompt(self, incident: Incident) -> str:
        """Deterministic fact sheet handed to an LLM backend for the RCA."""
        parts = [
            f"{t.id} ({t.service}, minute {t.created_min}): {t.title}"
            for t in self._members(incident)
        ]
        return (
            f"Write the RCA for incident {incident.id} with root cause "
            f"{incident.root_cause}. Opened at minute {incident.opened_min}; all "
            f"tickets terminal at minute {self._now}. Tickets: " + " | ".join(parts)
        )

    def _template_rca(self, incident: Incident) -> str:
        """Deterministic RCA text used for rules backends and LLM fallback."""
        members = self._members(incident)
        first, last = members[0], members[-1]
        services = sorted({t.service for t in members})
        action = CORRECTIVE_ACTIONS.get(incident.root_cause, _DEFAULT_ACTION)
        return "\n".join(
            [
                f"RCA {incident.id}: {incident.root_cause}",
                (
                    f"Summary: {len(members)} ticket(s) across {len(services)} service(s) "
                    f"attributed to {incident.root_cause}."
                ),
                (
                    f"Timeline: first ticket {first.id} at minute {first.created_min}; "
                    f"last ticket {last.id} at minute {last.created_min}; "
                    f"incident resolved at minute {incident.resolved_min}."
                ),
                f"Affected services: {', '.join(services)}.",
                f"Root cause: {incident.root_cause}.",
                f"Suggested corrective action: {action}",
            ]
        )

    def _check_sla(self) -> None:
        """Emit sla_warning/sla_breach (each at most once) for open, dated tickets."""
        for item in self._sorted_items():
            deadline = item.sla_deadline_min
            if deadline is None or item.sla_breached or item.status in _TERMINAL:
                continue
            tid = item.ticket.id
            if self._now >= deadline:
                item.sla_breached = True
                self._emit("sla_breach", {"ticket_id": tid, "deadline_min": deadline})
            elif self._now >= deadline - SLA_WARNING_MINUTES and tid not in self._warned:
                self._warned.add(tid)
                self._emit(
                    "sla_warning",
                    {
                        "ticket_id": tid,
                        "deadline_min": deadline,
                        "minutes_left": deadline - self._now,
                    },
                )

    def _summary(self) -> dict:
        """Counts used both by the shift_end event and by ``state()``."""
        counts = Counter(item.status for item in self.items.values())
        return {
            "tickets": self._delivered,
            "new": counts.get(TicketStatus.NEW, 0),
            "triaged": counts.get(TicketStatus.TRIAGED, 0),
            "resolved": counts.get(TicketStatus.RESOLVED, 0),
            "escalated": counts.get(TicketStatus.ESCALATED, 0),
            "sla_breached": sum(1 for item in self.items.values() if item.sla_breached),
            "incidents": len(self.incidents),
            "incidents_resolved": sum(
                1 for inc in self.incidents.values() if inc.resolved_min is not None
            ),
        }

    def _item_view(self, item: QueueItem) -> dict:
        """One truth-free queue row for ``state()``."""
        ticket = item.ticket
        decision = item.decision
        return {
            "id": ticket.id,
            "title": ticket.title,
            "service": ticket.service,
            "channel": ticket.channel.value,
            "reported_severity": ticket.reported_severity,
            "created_min": ticket.created_min,
            "status": item.status.value,
            "root_cause": decision.root_cause if decision else None,
            "priority": decision.priority.value if decision else None,
            "confidence": decision.confidence if decision else None,
            "incident_id": item.incident_id,
            "triaged_min": item.triaged_min,
            "resolved_min": item.resolved_min,
            "escalated_min": item.escalated_min,
            "sla_deadline_min": item.sla_deadline_min,
            "sla_breached": item.sla_breached,
        }
