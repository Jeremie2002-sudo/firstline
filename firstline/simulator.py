"""Seeded shift generator: turns a scenario name plus a seed into a ShiftScript.

Every random draw flows from one ``random.Random(seed)`` created inside
:func:`generate_shift`, so the same ``(scenario, seed)`` pair always yields a
byte-identical script (compare with :func:`firstline.models.to_json`). All
times are integer sim-minutes from shift start; no wall-clock is consulted.
"""
from __future__ import annotations

import random

from firstline.archetypes import ARCHETYPES, Archetype
from firstline.models import SHIFT_MINUTES, ShiftScript, Ticket, TicketTruth
from firstline.scenarios import SCENARIOS

__all__ = ["generate_shift"]

#: Inclusive (min, max) length in minutes of the burst window one incident spans.
_INCIDENT_WINDOW = (20, 90)

#: The mid-shift band that ``midshift_surge`` concentrates arrivals into.
_SURGE_BAND = (160, 320)

#: Share of ``midshift_surge`` arrivals drawn from the surge band.
_SURGE_SHARE = 0.6


def _reported_severity(rng: random.Random, honest_sev: int, mislead_prob: float) -> str:
    """Return the ``"sevN"`` string a reporter files for an honest severity 1..4.

    With probability ``mislead_prob`` the honest value is shifted by two levels
    (direction drawn from ``rng``, flipped when it would leave 1..4), so a
    misleading ticket always lands at least two levels from the truth.
    Otherwise light +-1 noise is applied and clamped to 1..4.
    """
    if rng.random() < mislead_prob:
        delta = rng.choice((-2, 2))
        if not 1 <= honest_sev + delta <= 4:
            delta = -delta
        return f"sev{honest_sev + delta}"
    noisy = honest_sev + rng.choice((-1, 0, 0, 1))
    return f"sev{min(4, max(1, noisy))}"


def _draw_minute(arrival: str, rng: random.Random, duration: int, *, incident: bool) -> int:
    """Draw one arrival minute in ``[0, duration)`` according to the arrival curve.

    ``midshift_surge`` sends ~60% of draws into a triangular bump over minutes
    160-320 and spreads the rest uniformly. ``cascade_front`` anchors incident
    bursts in the first third of the shift while singleton fallout arrives
    uniformly. ``uniform`` (and any other value) spreads everything evenly.
    """
    if arrival == "midshift_surge" and rng.random() < _SURGE_SHARE:
        lo, hi = _SURGE_BAND
        hi = min(hi, duration - 1)
        return int(rng.triangular(lo, hi, (lo + hi) / 2))
    if arrival == "cascade_front" and incident:
        return rng.randint(0, duration // 3)
    return rng.randint(0, duration - 1)


def _ticket_fields(
    rng: random.Random,
    arch: Archetype,
    service: str,
    incident_key: str | None,
    mislead_prob: float,
) -> dict:
    """Draw channel/title/body/severity and build the hidden truth for one ticket."""
    channel = rng.choice(arch.channels)
    title = rng.choice(arch.title_templates).replace("{service}", service)
    body = rng.choice(arch.body_templates).replace("{service}", service)
    severity = _reported_severity(rng, arch.true_priority.rank + 1, mislead_prob)
    truth = TicketTruth(
        root_cause=arch.root_cause,
        priority=arch.true_priority,
        incident_key=incident_key,
        escalation_required=arch.escalation_required,
    )
    return {
        "title": title,
        "body": body,
        "service": service,
        "channel": channel,
        "reported_severity": severity,
        "truth": truth,
    }


def generate_shift(scenario: str, seed: int = 0) -> ShiftScript:
    """Generate the fully deterministic :class:`ShiftScript` for a scenario.

    Incidents are drawn from the scenario's incident pool; each gets an
    ``incident_key`` ("K1", "K2", ...) shared by its tickets, a burst window of
    20-90 minutes placed per the scenario's arrival curve, and a cluster size
    within the archetype's range (always the maximum for ``cascade_front``).
    The remaining ticket budget is filled with singletons; whenever the
    singleton pool contains an escalation-required archetype, at least one such
    singleton is guaranteed to appear. Ticket ids are "T-0001"... in creation
    order, ties broken by planning order; the returned ticket list is sorted by
    ``created_min``.

    Args:
        scenario: A key of :data:`firstline.scenarios.SCENARIOS`.
        seed: Seed for the single ``random.Random`` driving every draw.

    Returns:
        A :class:`ShiftScript` with ``duration_min == SHIFT_MINUTES``.

    Raises:
        ValueError: If ``scenario`` is not a known scenario name.
    """
    if scenario not in SCENARIOS:
        known = ", ".join(sorted(SCENARIOS))
        raise ValueError(f"unknown scenario {scenario!r}; expected one of: {known}")
    scen = SCENARIOS[scenario]
    rng = random.Random(seed)
    duration = SHIFT_MINUTES

    total = rng.randint(*scen.total_tickets)
    n_incidents = rng.randint(*scen.n_incidents)
    pool = list(scen.incident_archetypes)
    if n_incidents <= len(pool):
        chosen = rng.sample(pool, n_incidents)
    else:  # pragma: no cover - no shipped scenario over-draws its pool
        chosen = [rng.choice(pool) for _ in range(n_incidents)]

    # Planned tickets as (created_min, plan_index, field-dict); plan_index is the
    # deterministic tie-breaker for simultaneous arrivals.
    plan: list[tuple[int, int, dict]] = []

    for index, arch_id in enumerate(chosen, start=1):
        arch = ARCHETYPES[arch_id]
        incident_key = f"K{index}"
        if scen.arrival == "cascade_front":
            size = arch.cluster_size[1]
        else:
            size = rng.randint(*arch.cluster_size)
        service = rng.choice(arch.services)
        window = rng.randint(*_INCIDENT_WINDOW)
        anchor = _draw_minute(scen.arrival, rng, duration, incident=True)
        anchor = max(0, min(anchor, duration - 1 - window))
        for _ in range(size):
            minute = anchor + rng.randint(0, window)
            fields = _ticket_fields(rng, arch, service, incident_key, scen.misleading_severity_prob)
            plan.append((minute, len(plan), fields))

    must_escalate = any(ARCHETYPES[a].escalation_required for a in scen.singleton_archetypes)
    n_singletons = max(1 if must_escalate else 0, total - len(plan))
    singleton_ids = [rng.choice(scen.singleton_archetypes) for _ in range(n_singletons)]
    if must_escalate and not any(ARCHETYPES[a].escalation_required for a in singleton_ids):
        esc_pool = [
            a for a in dict.fromkeys(scen.singleton_archetypes) if ARCHETYPES[a].escalation_required
        ]
        singleton_ids[rng.randrange(len(singleton_ids))] = rng.choice(esc_pool)

    for arch_id in singleton_ids:
        arch = ARCHETYPES[arch_id]
        service = rng.choice(arch.services)
        minute = _draw_minute(scen.arrival, rng, duration, incident=False)
        fields = _ticket_fields(rng, arch, service, None, scen.misleading_severity_prob)
        plan.append((minute, len(plan), fields))

    plan.sort(key=lambda item: (item[0], item[1]))
    tickets = [
        Ticket(id=f"T-{number:04d}", created_min=minute, **fields)
        for number, (minute, _, fields) in enumerate(plan, start=1)
    ]
    return ShiftScript(scenario=scenario, seed=seed, duration_min=duration, tickets=tickets)
