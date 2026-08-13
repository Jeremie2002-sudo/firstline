"""Tests for firstline.simulator.generate_shift."""
from __future__ import annotations

import re
from collections import defaultdict

import pytest

from firstline.archetypes import ARCHETYPES
from firstline.models import SHIFT_MINUTES, ShiftScript, Ticket, TicketTruth, to_json
from firstline.scenarios import SCENARIOS
from firstline.simulator import generate_shift

SCENARIO_NAMES = sorted(SCENARIOS)
NON_CALM = [name for name in SCENARIO_NAMES if name != "calm_tuesday"]
SEEDS = [0, 1, 2]
STAT_SEEDS = range(10)

SEVERITY_RE = re.compile(r"^sev[1-4]$")


def incidents_of(script: ShiftScript) -> dict[str, list[Ticket]]:
    """Group a script's tickets by truth.incident_key, dropping singletons."""
    groups: dict[str, list[Ticket]] = defaultdict(list)
    for ticket in script.tickets:
        assert ticket.truth is not None
        if ticket.truth.incident_key is not None:
            groups[ticket.truth.incident_key].append(ticket)
    return dict(groups)


def misleading_fraction(scripts: list[ShiftScript]) -> float:
    """Fraction of tickets whose reported severity sits >= 2 levels from the truth."""
    total = 0
    misleading = 0
    for script in scripts:
        for ticket in script.tickets:
            assert ticket.truth is not None
            honest = ticket.truth.priority.rank + 1
            reported = int(ticket.reported_severity[3:])
            total += 1
            misleading += abs(reported - honest) >= 2
    return misleading / total


# ---------------------------------------------------------------- basic shape


def test_unknown_scenario_raises_value_error() -> None:
    with pytest.raises(ValueError, match="unknown scenario"):
        generate_shift("no_such_shift")


@pytest.mark.parametrize("name", SCENARIO_NAMES)
def test_script_metadata(name: str) -> None:
    script = generate_shift(name, seed=3)
    assert isinstance(script, ShiftScript)
    assert script.scenario == name
    assert script.seed == 3
    assert script.duration_min == SHIFT_MINUTES


@pytest.mark.parametrize("name", SCENARIO_NAMES)
@pytest.mark.parametrize("seed", SEEDS)
def test_ticket_count_within_scenario_bounds(name: str, seed: int) -> None:
    scen = SCENARIOS[name]
    script = generate_shift(name, seed)
    assert scen.total_tickets[0] <= len(script.tickets) <= scen.total_tickets[1]


@pytest.mark.parametrize("name", SCENARIO_NAMES)
def test_ids_are_sequential_in_creation_order(name: str) -> None:
    script = generate_shift(name, seed=5)
    expected = [f"T-{n:04d}" for n in range(1, len(script.tickets) + 1)]
    assert [t.id for t in script.tickets] == expected


@pytest.mark.parametrize("name", SCENARIO_NAMES)
@pytest.mark.parametrize("seed", SEEDS)
def test_created_min_sorted_and_in_range(name: str, seed: int) -> None:
    script = generate_shift(name, seed)
    minutes = [t.created_min for t in script.tickets]
    assert minutes == sorted(minutes)
    for minute in minutes:
        assert 0 <= minute < script.duration_min
        assert isinstance(minute, int)


@pytest.mark.parametrize("name", SCENARIO_NAMES)
def test_truth_is_consistent_with_the_archetype_registry(name: str) -> None:
    script = generate_shift(name, seed=1)
    for ticket in script.tickets:
        assert isinstance(ticket.truth, TicketTruth)
        arch = ARCHETYPES[ticket.truth.root_cause]
        assert ticket.truth.priority == arch.true_priority
        assert ticket.truth.escalation_required == arch.escalation_required
        assert ticket.service in arch.services
        assert ticket.channel in arch.channels


@pytest.mark.parametrize("name", SCENARIO_NAMES)
def test_reported_severity_format(name: str) -> None:
    script = generate_shift(name, seed=2)
    for ticket in script.tickets:
        assert SEVERITY_RE.match(ticket.reported_severity), ticket.reported_severity


@pytest.mark.parametrize("name", SCENARIO_NAMES)
def test_titles_and_bodies_are_rendered(name: str) -> None:
    script = generate_shift(name, seed=4)
    for ticket in script.tickets:
        assert ticket.title.strip()
        assert ticket.body.strip()
        assert "{service}" not in ticket.title
        assert "{service}" not in ticket.body


# ------------------------------------------------------------------ incidents


@pytest.mark.parametrize("name", SCENARIO_NAMES)
@pytest.mark.parametrize("seed", SEEDS)
def test_incident_keys_are_contiguous_and_bounded(name: str, seed: int) -> None:
    scen = SCENARIOS[name]
    incidents = incidents_of(generate_shift(name, seed))
    assert scen.n_incidents[0] <= len(incidents) <= scen.n_incidents[1]
    assert set(incidents) == {f"K{i}" for i in range(1, len(incidents) + 1)}


@pytest.mark.parametrize("name", SCENARIO_NAMES)
def test_incident_members_share_a_root_cause_from_the_pool(name: str) -> None:
    scen = SCENARIOS[name]
    for members in incidents_of(generate_shift(name, seed=6)).values():
        causes = {t.truth.root_cause for t in members}
        assert len(causes) == 1
        assert causes.pop() in scen.incident_archetypes


@pytest.mark.parametrize("name", [n for n in SCENARIO_NAMES if n != "cascade"])
@pytest.mark.parametrize("seed", SEEDS)
def test_cluster_sizes_within_archetype_bounds(name: str, seed: int) -> None:
    for members in incidents_of(generate_shift(name, seed)).values():
        lo, hi = ARCHETYPES[members[0].truth.root_cause].cluster_size
        assert lo <= len(members) <= hi


@pytest.mark.parametrize("seed", SEEDS)
def test_cascade_incidents_fire_at_max_cluster_size(seed: int) -> None:
    for members in incidents_of(generate_shift("cascade", seed)).values():
        assert len(members) == ARCHETYPES[members[0].truth.root_cause].cluster_size[1]


@pytest.mark.parametrize("name", SCENARIO_NAMES)
@pytest.mark.parametrize("seed", SEEDS)
def test_incident_burst_spans_at_most_90_minutes(name: str, seed: int) -> None:
    for members in incidents_of(generate_shift(name, seed)).values():
        minutes = [t.created_min for t in members]
        assert max(minutes) - min(minutes) <= 90


@pytest.mark.parametrize("name", SCENARIO_NAMES)
def test_singleton_root_causes_come_from_the_singleton_pool(name: str) -> None:
    scen = SCENARIOS[name]
    script = generate_shift(name, seed=8)
    singles = [t for t in script.tickets if t.truth.incident_key is None]
    assert singles
    for ticket in singles:
        assert ticket.truth.root_cause in set(scen.singleton_archetypes)


# --------------------------------------------------------------- determinism


@pytest.mark.parametrize("name", SCENARIO_NAMES)
def test_same_seed_is_byte_identical(name: str) -> None:
    assert to_json(generate_shift(name, seed=7)) == to_json(generate_shift(name, seed=7))


def test_default_seed_is_zero() -> None:
    assert to_json(generate_shift("mixed_shift")) == to_json(generate_shift("mixed_shift", seed=0))


@pytest.mark.parametrize("name", SCENARIO_NAMES)
def test_different_seeds_differ(name: str) -> None:
    assert to_json(generate_shift(name, seed=0)) != to_json(generate_shift(name, seed=1))


# ---------------------------------------------------------------- escalation


@pytest.mark.parametrize("name", NON_CALM)
@pytest.mark.parametrize("seed", range(5))
def test_noncalm_scenarios_contain_an_escalation_required_singleton(name: str, seed: int) -> None:
    script = generate_shift(name, seed)
    assert any(
        t.truth.escalation_required and t.truth.incident_key is None for t in script.tickets
    )


@pytest.mark.parametrize("seed", range(5))
def test_calm_tuesday_has_no_escalation_required_tickets(seed: int) -> None:
    script = generate_shift("calm_tuesday", seed)
    assert not any(t.truth.escalation_required for t in script.tickets)


# ------------------------------------------------------- statistical shape
# These aggregate several fixed seeds and use generous tolerances, so they are
# deterministic in CI yet robust to unrelated changes in rng draw order.


def test_fog_misleading_severity_rate_is_near_one_half() -> None:
    scripts = [generate_shift("fog", seed) for seed in STAT_SEEDS]
    assert 0.3 <= misleading_fraction(scripts) <= 0.7


def test_calm_tuesday_severities_are_mostly_honest() -> None:
    scripts = [generate_shift("calm_tuesday", seed) for seed in STAT_SEEDS]
    assert misleading_fraction(scripts) <= 0.3


def test_surge_concentrates_arrivals_midshift() -> None:
    def band_fraction(name: str) -> float:
        minutes = [
            t.created_min for seed in STAT_SEEDS for t in generate_shift(name, seed).tickets
        ]
        in_band = sum(1 for m in minutes if 160 <= m <= 320)
        return in_band / len(minutes)

    surge_frac = band_fraction("surge")
    uniform_frac = band_fraction("fog")  # fog arrives uniformly
    assert surge_frac >= 0.45
    assert surge_frac > uniform_frac + 0.1


@pytest.mark.parametrize("seed", STAT_SEEDS)
def test_cascade_incident_bursts_start_in_the_front_of_the_shift(seed: int) -> None:
    # Anchors land in the first third (<=160) and burst windows add at most 90.
    for members in incidents_of(generate_shift("cascade", seed)).values():
        assert min(t.created_min for t in members) <= 250


def test_cascade_consequences_fill_the_back_of_the_shift() -> None:
    late = [
        t.created_min
        for seed in STAT_SEEDS
        for t in generate_shift("cascade", seed).tickets
        if t.created_min > 300
    ]
    assert late  # singleton fallout keeps arriving well after the early bursts


def test_fog_produces_many_false_alarm_singletons() -> None:
    count = sum(
        1
        for seed in STAT_SEEDS
        for t in generate_shift("fog", seed).tickets
        if t.truth.root_cause == "monitoring_false_alarm" and t.truth.incident_key is None
    )
    assert count >= 10
