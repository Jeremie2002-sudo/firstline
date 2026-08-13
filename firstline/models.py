"""Core data models for firstline.

Everything downstream (simulator, engine, agent, evals, dashboard) speaks these
types. All simulation time is in integer minutes from shift start ("sim minutes");
there is no wall-clock anywhere in the core, which is what makes runs seeded and
reproducible.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from enum import Enum


class Priority(str, Enum):
    P0 = "P0"
    P1 = "P1"
    P2 = "P2"
    P3 = "P3"

    @property
    def rank(self) -> int:
        """P0 -> 0 ... P3 -> 3. Lower is more urgent."""
        return int(self.value[1])

    @classmethod
    def parse(cls, value: str) -> "Priority | None":
        """Lenient parse: 'P1', 'p1', '1', 'priority 1' -> P1; None if hopeless."""
        if not value:
            return None
        cleaned = str(value).strip().upper().replace("PRIORITY", "").replace(" ", "")
        if cleaned.startswith("P") and len(cleaned) >= 2:
            cleaned = cleaned[:2]
        elif cleaned[:1].isdigit():
            cleaned = "P" + cleaned[0]
        try:
            return cls(cleaned)
        except ValueError:
            return None


#: Minutes allowed from ticket creation to resolution/escalation, by TRUE priority.
SLA_RESOLVE_MINUTES: dict[Priority, int] = {
    Priority.P0: 60,
    Priority.P1: 120,
    Priority.P2: 240,
    Priority.P3: 480,
}

#: Length of one simulated shift.
SHIFT_MINUTES = 480

#: The engine advances in ticks of this many sim-minutes.
TICK_MINUTES = 5


class Channel(str, Enum):
    MONITORING = "monitoring"
    CUSTOMER = "customer"
    INTERNAL = "internal"


class TicketStatus(str, Enum):
    NEW = "new"
    TRIAGED = "triaged"
    ESCALATED = "escalated"
    RESOLVED = "resolved"


@dataclass(frozen=True)
class TicketTruth:
    """Hidden ground truth attached by the simulator. Absent for CSV imports.

    The agent must NEVER see this; it exists for the eval harness only.
    """

    root_cause: str
    priority: Priority
    incident_key: str | None = None  # tickets sharing a key are one true incident
    escalation_required: bool = False


@dataclass(frozen=True)
class Ticket:
    """An immutable inbound ticket. Mutable queue state lives in QueueItem."""

    id: str  # "T-0042"
    created_min: int
    title: str
    body: str
    service: str
    channel: Channel
    reported_severity: str  # "sev1".."sev4" as reported â€” may mislead
    truth: TicketTruth | None = None

    def public_view(self) -> dict:
        """The dict the agent is allowed to see (truth stripped)."""
        return {
            "id": self.id,
            "created_min": self.created_min,
            "title": self.title,
            "body": self.body,
            "service": self.service,
            "channel": self.channel.value,
            "reported_severity": self.reported_severity,
        }


@dataclass
class TriageDecision:
    """The agent's verdict for one ticket."""

    ticket_id: str
    root_cause: str
    priority: Priority
    escalate: bool
    resolve: bool  # agent believes this is L1-resolvable now
    rationale: str
    confidence: float  # 0.0-1.0
    backend: str  # backend name that produced it


@dataclass
class QueueItem:
    """Engine-side mutable state for one ticket."""

    ticket: Ticket
    status: TicketStatus = TicketStatus.NEW
    decision: TriageDecision | None = None
    incident_id: str | None = None
    triaged_min: int | None = None
    resolved_min: int | None = None
    escalated_min: int | None = None
    sla_deadline_min: int | None = None  # created_min + SLA of TRUE priority (sim) or decided priority (import)
    sla_breached: bool = False


@dataclass
class Incident:
    """A cluster of tickets the agent has attributed to one root cause."""

    id: str  # "INC-01"
    root_cause: str
    ticket_ids: list[str] = field(default_factory=list)
    opened_min: int = 0
    resolved_min: int | None = None
    rca: str | None = None


@dataclass
class ShiftEvent:
    """One entry in the append-only event log. Powers the dashboard and evals."""

    seq: int
    at_min: int
    kind: str  # ticket_created|triaged|clustered|escalated|resolved|sla_warning|sla_breach|rca_written|shift_start|shift_end|backend_note
    data: dict = field(default_factory=dict)


@dataclass
class ShiftScript:
    """A fully generated, seeded shift: the simulator's output, the engine's input."""

    scenario: str
    seed: int
    duration_min: int
    tickets: list[Ticket] = field(default_factory=list)  # sorted by created_min


def serialize(obj: object) -> object:
    """JSON-safe deep conversion for any model object (Enums -> values)."""
    if isinstance(obj, Enum):
        return obj.value
    if hasattr(obj, "__dataclass_fields__"):
        return {k: serialize(v) for k, v in asdict(obj).items()}  # type: ignore[call-overload]
    if isinstance(obj, dict):
        return {k: serialize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [serialize(v) for v in obj]
    return obj


def to_json(obj: object, **kwargs: object) -> str:
    return json.dumps(serialize(obj), **kwargs)  # type: ignore[arg-type]
