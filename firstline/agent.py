"""Triage agent: one backend call per ticket, defensive parsing, rule fallback.

``TriageAgent`` is firstline's decision-maker. With :class:`RuleBackend` active it
skips the LLM entirely and keyword-scores each ticket via ``rule_classify``. With
any other backend it makes exactly ONE ``complete()`` call per ticket, demanding a
strict-JSON verdict, then repairs or falls back defensively:

* first ``{...}`` block (regex ``\\{.*\\}``, DOTALL) -> ``json.loads``;
* ``root_cause`` not in the archetype registry -> ``"unknown"``;
* unparseable ``priority`` -> the rule pipeline's priority for that ticket;
* ANY exception -> a full rule-pipeline decision tagged ``backend="rules-fallback"``.

Decisions with ``root_cause == "unknown"`` and confidence below ``LOW_CONFIDENCE``
are escalated instead of guessed at (the honesty rule). Batches are processed in
ticket-id order, so a run is deterministic for a deterministic backend. The agent
only ever sees ``Ticket.public_view()`` — never ``Ticket.truth``.
"""
from __future__ import annotations

import json
import math
import random
import re

from firstline.archetypes import ARCHETYPES, rule_classify
from firstline.backends import Backend, RuleBackend
from firstline.models import Priority, Ticket, TriageDecision

#: Minimum confidence for the rule pipeline to mark a ticket L1-resolvable.
RESOLVE_THRESHOLD = 0.35

#: Below this confidence an "unknown" verdict escalates instead of guessing.
LOW_CONFIDENCE = 0.2

#: Root causes the rule pipeline always escalates, whatever the archetype flag says.
ALWAYS_ESCALATE = frozenset({"security_breach", "data_corruption"})

#: Priority assigned when the rule pipeline cannot match any archetype.
UNKNOWN_PRIORITY = Priority.P2

#: Number of most-recent queue items included in the LLM cluster digest.
DIGEST_ITEMS = 12

_JSON_BLOCK = re.compile(r"\{.*\}", re.DOTALL)
_PRIORITY_LADDER = (Priority.P0, Priority.P1, Priority.P2, Priority.P3)


def _coerce_bool(value: object) -> bool:
    """Booleanize an LLM-supplied flag, accepting string spellings of true/false."""
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"true", "yes", "y", "1"}
    return bool(value)


class TriageAgent:
    """Turns batches of new tickets into :class:`TriageDecision` verdicts.

    One instance per shift. The agent is stateless between ``process`` calls apart
    from its backend and seed; determinism comes from processing tickets in id
    order and never drawing randomness outside ``self.rng``.
    """

    def __init__(self, backend: Backend, seed: int = 0) -> None:
        """Bind a backend and seed.

        Args:
            backend: Any object satisfying the ``Backend`` protocol. A
                :class:`RuleBackend` short-circuits straight to ``rule_classify``.
            seed: Reserved for stochastic tie-breaking; the agent currently makes
                no random draws, but the rng exists so future draws stay seeded.
        """
        self.backend = backend
        self.seed = seed
        self.rng = random.Random(seed)
        self._labels: list[str] = sorted(ARCHETYPES) + ["unknown"]
        self._system = self._build_system_prompt()

    def process(
        self, new_tickets: list[Ticket], queue_view: list[dict], now: int
    ) -> list[TriageDecision]:
        """Triage a batch of newly arrived tickets.

        Args:
            new_tickets: Tickets delivered this tick, in any order.
            queue_view: JSON-safe dicts describing the recent queue (engine-shaped);
                shown to LLM backends as a compact digest so they can spot clusters.
            now: Current sim minute, for prompt context only.

        Returns:
            One decision per ticket, in ticket-id order (also processing order).
        """
        decisions: list[TriageDecision] = []
        for ticket in sorted(new_tickets, key=lambda t: t.id):
            if isinstance(self.backend, RuleBackend):
                decision = self._rule_decision(ticket, backend_name=self.backend.name)
            else:
                decision = self._llm_decision(ticket, queue_view, now)
            self._apply_honesty(decision)
            decisions.append(decision)
        return decisions

    # ------------------------------------------------------------------ rules

    def _rule_decision(self, ticket: Ticket, backend_name: str = "rules") -> TriageDecision:
        """Deterministic keyword pipeline: classify, nudge priority, apply policy."""
        root_cause, confidence = rule_classify(ticket.title, ticket.body)
        if root_cause in ARCHETYPES:
            archetype = ARCHETYPES[root_cause]
            priority = archetype.true_priority
            if ticket.reported_severity == "sev1" and priority in (Priority.P2, Priority.P3):
                priority = _PRIORITY_LADDER[priority.rank - 1]
            escalate = archetype.escalation_required or root_cause in ALWAYS_ESCALATE
        else:
            root_cause = "unknown"
            priority = UNKNOWN_PRIORITY
            escalate = False
        resolve = (not escalate) and confidence >= RESOLVE_THRESHOLD
        rationale = (
            f"Rules: matched root_cause '{root_cause}' at confidence {confidence:.2f}; "
            f"priority {priority.value}"
            + ("; escalation required by policy" if escalate else "")
            + "."
        )
        return TriageDecision(
            ticket_id=ticket.id,
            root_cause=root_cause,
            priority=priority,
            escalate=escalate,
            resolve=resolve,
            rationale=rationale,
            confidence=confidence,
            backend=backend_name,
        )

    # -------------------------------------------------------------------- llm

    def _llm_decision(self, ticket: Ticket, queue_view: list[dict], now: int) -> TriageDecision:
        """One backend call for one ticket; any failure falls back to the rules."""
        try:
            user = self._build_user_prompt(ticket, queue_view, now)
            raw = self.backend.complete(self._system, user)
            match = _JSON_BLOCK.search(raw)
            if match is None:
                raise ValueError("no JSON object in backend reply")
            data = json.loads(match.group(0))
            if not isinstance(data, dict):
                raise ValueError("backend reply JSON is not an object")
            root_cause = str(data.get("root_cause", "unknown")).strip()
            if root_cause not in ARCHETYPES:
                root_cause = "unknown"
            priority = Priority.parse(str(data.get("priority", "")))
            if priority is None:
                priority = self._rule_decision(ticket).priority
            escalate = _coerce_bool(data.get("escalate", False))
            resolve = _coerce_bool(data.get("resolve", False))
            rationale = str(data.get("rationale", ""))
            confidence = float(data.get("confidence", 0.0))
            if not math.isfinite(confidence):
                # json.loads accepts bare NaN/Infinity; a NaN would clamp to 1.0
                # and sail past the low-confidence honesty escalation.
                raise ValueError("non-finite confidence")
            confidence = max(0.0, min(1.0, confidence))
            return TriageDecision(
                ticket_id=ticket.id,
                root_cause=root_cause,
                priority=priority,
                escalate=escalate,
                resolve=resolve,
                rationale=rationale,
                confidence=confidence,
                backend=self.backend.name,
            )
        except Exception:
            return self._rule_decision(ticket, backend_name="rules-fallback")

    # ---------------------------------------------------------------- prompts

    def _build_system_prompt(self) -> str:
        """Strict-JSON system prompt enumerating every allowed root_cause label."""
        labels = ", ".join(self._labels)
        return (
            "You are FirstLine, an L1 operations triage agent. Classify exactly ONE "
            "ticket per request.\n"
            f"Allowed root_cause labels (use one, verbatim): {labels}.\n"
            'Use "unknown" when no label fits; never invent a new label.\n'
            "Respond with STRICT JSON only - a single object, no prose, no code fences:\n"
            '{"root_cause": "<label>", "priority": "P0"|"P1"|"P2"|"P3", '
            '"escalate": true|false, "resolve": true|false, '
            '"rationale": "<one short sentence>", "confidence": <float 0.0-1.0>}\n'
            "Set escalate=true for anything security- or data-integrity-related, or when "
            "an L1 operator should not handle it alone. Set resolve=true only when the "
            "ticket is confidently resolvable at L1 right now. Use the recent-queue "
            "digest to spot clusters of related tickets."
        )

    def _build_user_prompt(self, ticket: Ticket, queue_view: list[dict], now: int) -> str:
        """Ticket public view plus a compact recent-queue digest for cluster spotting."""
        return (
            f"Sim time: minute {now}.\n"
            "New ticket (JSON):\n"
            f"{json.dumps(ticket.public_view(), sort_keys=True)}\n\n"
            f"Recent queue digest (up to {DIGEST_ITEMS} items, oldest first):\n"
            f"{self._digest(queue_view)}\n\n"
            "Classify this single ticket. Reply with the strict JSON object only."
        )

    @staticmethod
    def _digest(queue_view: list[dict]) -> str:
        """Compact one-line-per-item summary of the most recent queue entries."""
        if not queue_view:
            return "(queue is empty)"
        lines: list[str] = []
        for item in queue_view[-DIGEST_ITEMS:]:
            ticket_id = str(item.get("id", "?"))
            service = str(item.get("service", "?"))
            status = str(item.get("status", "?"))
            root = str(item.get("root_cause") or "?")
            title = str(item.get("title", ""))[:60]
            lines.append(f"- {ticket_id} [{service}] status={status} root_cause={root} :: {title}")
        return "\n".join(lines)

    # ---------------------------------------------------------------- honesty

    @staticmethod
    def _apply_honesty(decision: TriageDecision) -> None:
        """Low-confidence unknowns are handed to a human, never guessed at."""
        if decision.root_cause == "unknown" and decision.confidence < LOW_CONFIDENCE:
            if not decision.escalate:
                decision.escalate = True
                decision.rationale = (
                    decision.rationale + " " if decision.rationale else ""
                ) + "[low-confidence unknown -> escalated for human review]"
            decision.resolve = False
