"""Scenario registry for the firstline shift simulator.

A :class:`Scenario` is a declarative recipe: how many tickets a shift should
contain, which archetypes may fire as clustered incidents, what fills the gaps
as singleton noise, how often the reported severity lies, and the shape of the
arrival curve. :func:`firstline.simulator.generate_shift` turns a scenario plus
a seed into a concrete, fully deterministic :class:`firstline.models.ShiftScript`.

Arrival curves:

- ``uniform`` — tickets spread evenly across the whole shift.
- ``midshift_surge`` — roughly 60% of tickets land in minutes 160-320
  (triangular, peaking at 240); the rest spread uniformly.
- ``cascade_front`` — incident bursts anchor in the first third of the shift
  and fire at their maximum cluster sizes; the fallout fills the rest.
"""
from __future__ import annotations

from dataclasses import dataclass

__all__ = ["SCENARIOS", "Scenario"]


@dataclass(frozen=True)
class Scenario:
    """A named recipe for one simulated shift.

    Attributes:
        name: Registry key; always equals this scenario's key in ``SCENARIOS``.
        description: One-line human summary for the CLI and dashboard.
        total_tickets: Inclusive ``(min, max)`` target for total ticket count.
        incident_archetypes: Archetype ids that may fire as clustered incidents.
        n_incidents: Inclusive ``(min, max)`` number of incidents to fire.
        singleton_archetypes: Archetype ids used to fill the shift with
            unclustered tickets. Repeated entries act as sampling weights.
        misleading_severity_prob: Probability that a ticket's reported severity
            contradicts its ground truth (shifted two levels, clamped to 1..4).
        arrival: ``"uniform"``, ``"midshift_surge"``, or ``"cascade_front"``.
    """

    name: str
    description: str
    total_tickets: tuple[int, int]
    incident_archetypes: tuple[str, ...]
    n_incidents: tuple[int, int]
    singleton_archetypes: tuple[str, ...]
    misleading_severity_prob: float
    arrival: str


SCENARIOS: dict[str, Scenario] = {
    "calm_tuesday": Scenario(
        name="calm_tuesday",
        description="A quiet weekday: routine noise, one or two small incidents, honest reporters.",
        total_tickets=(22, 30),
        incident_archetypes=(
            "disk_full",
            "memory_leak",
            "queue_backlog",
            "upstream_rate_limit",
            "cache_stampede",
            "config_typo",
        ),
        n_incidents=(1, 2),
        singleton_archetypes=(
            "password_reset_noise",
            "monitoring_false_alarm",
            "disk_full",
            "memory_leak",
            "queue_backlog",
            "upstream_rate_limit",
            "config_typo",
            "cache_stampede",
        ),
        misleading_severity_prob=0.1,
        arrival="uniform",
    ),
    "surge": Scenario(
        name="surge",
        description="A heavy mid-shift wave: ticket volume triples as several incidents land at once.",
        total_tickets=(60, 80),
        incident_archetypes=(
            "bad_deploy",
            "db_pool_exhaustion",
            "cert_expiry",
            "payment_gateway_timeout",
            "cache_stampede",
            "upstream_rate_limit",
        ),
        n_incidents=(3, 5),
        singleton_archetypes=(
            "password_reset_noise",
            "monitoring_false_alarm",
            "disk_full",
            "memory_leak",
            "config_typo",
            "queue_backlog",
            "security_breach",
            "data_corruption",
        ),
        misleading_severity_prob=0.15,
        arrival="midshift_surge",
    ),
    "cascade": Scenario(
        name="cascade",
        description="An early platform failure cascades: big correlated bursts up front, fallout all shift.",
        total_tickets=(40, 50),
        incident_archetypes=(
            "dns_failure",
            "payment_gateway_timeout",
            "bad_deploy",
        ),
        n_incidents=(2, 3),
        singleton_archetypes=(
            "monitoring_false_alarm",
            "password_reset_noise",
            "memory_leak",
            "disk_full",
            "queue_backlog",
            "upstream_rate_limit",
            "security_breach",
            "data_corruption",
        ),
        misleading_severity_prob=0.15,
        arrival="cascade_front",
    ),
    "fog": Scenario(
        name="fog",
        description="The fog of war: half the severities lie and flapping monitors bury the real signal.",
        total_tickets=(30, 40),
        incident_archetypes=(
            "cache_stampede",
            "db_pool_exhaustion",
            "memory_leak",
            "config_typo",
            "queue_backlog",
        ),
        n_incidents=(2, 3),
        singleton_archetypes=(
            "monitoring_false_alarm",
            "monitoring_false_alarm",
            "monitoring_false_alarm",
            "monitoring_false_alarm",
            "password_reset_noise",
            "disk_full",
            "memory_leak",
            "upstream_rate_limit",
            "security_breach",
            "data_corruption",
        ),
        misleading_severity_prob=0.5,
        arrival="uniform",
    ),
    "mixed_shift": Scenario(
        name="mixed_shift",
        description="A realistic full shift: a mid-day swell, varied incidents, and moderately noisy reporters.",
        total_tickets=(45, 60),
        incident_archetypes=(
            "bad_deploy",
            "cert_expiry",
            "db_pool_exhaustion",
            "dns_failure",
            "payment_gateway_timeout",
            "cache_stampede",
            "config_typo",
        ),
        n_incidents=(3, 4),
        singleton_archetypes=(
            "password_reset_noise",
            "monitoring_false_alarm",
            "disk_full",
            "memory_leak",
            "queue_backlog",
            "upstream_rate_limit",
            "config_typo",
            "security_breach",
            "data_corruption",
        ),
        misleading_severity_prob=0.25,
        arrival="midshift_surge",
    ),
}
