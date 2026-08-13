"""firstline — an AI first line of support.

Agentic ops-queue triage with SLA clocks, escalation judgment, incident
clustering, RCA drafting, and a self-scoring eval harness.
"""

__version__ = "0.1.0"

from .models import (  # noqa: F401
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
)
