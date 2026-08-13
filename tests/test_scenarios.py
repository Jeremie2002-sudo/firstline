"""Tests for the scenario registry in firstline.scenarios."""
from __future__ import annotations

from dataclasses import FrozenInstanceError, fields, is_dataclass

import pytest

from firstline.archetypes import ARCHETYPES
from firstline.scenarios import SCENARIOS, Scenario

#: (total_tickets, n_incidents, misleading_severity_prob, arrival) per DESIGN.md.
EXPECTED = {
    "calm_tuesday": ((22, 30), (1, 2), 0.1, "uniform"),
    "surge": ((60, 80), (3, 5), 0.15, "midshift_surge"),
    "cascade": ((40, 50), (2, 3), 0.15, "cascade_front"),
    "fog": ((30, 40), (2, 3), 0.5, "uniform"),
    "mixed_shift": ((45, 60), (3, 4), 0.25, "midshift_surge"),
}

SCENARIO_NAMES = sorted(SCENARIOS)


def test_registry_has_exactly_the_five_contracted_scenarios() -> None:
    assert set(SCENARIOS) == set(EXPECTED)


@pytest.mark.parametrize("name", SCENARIO_NAMES)
def test_name_field_matches_registry_key(name: str) -> None:
    assert SCENARIOS[name].name == name


@pytest.mark.parametrize("name", sorted(EXPECTED))
def test_contracted_numbers(name: str) -> None:
    totals, incidents, mislead, arrival = EXPECTED[name]
    scen = SCENARIOS[name]
    assert scen.total_tickets == totals
    assert scen.n_incidents == incidents
    assert scen.misleading_severity_prob == pytest.approx(mislead)
    assert scen.arrival == arrival


@pytest.mark.parametrize("name", SCENARIO_NAMES)
def test_description_is_a_nonempty_string(name: str) -> None:
    desc = SCENARIOS[name].description
    assert isinstance(desc, str)
    assert desc.strip()


@pytest.mark.parametrize("name", SCENARIO_NAMES)
def test_bounds_are_ordered_and_positive(name: str) -> None:
    scen = SCENARIOS[name]
    assert 1 <= scen.total_tickets[0] <= scen.total_tickets[1]
    assert 1 <= scen.n_incidents[0] <= scen.n_incidents[1]
    assert 0.0 <= scen.misleading_severity_prob <= 1.0


@pytest.mark.parametrize("name", SCENARIO_NAMES)
def test_arrival_is_a_known_curve(name: str) -> None:
    assert SCENARIOS[name].arrival in {"uniform", "midshift_surge", "cascade_front"}


def test_scenario_is_a_frozen_dataclass() -> None:
    assert is_dataclass(Scenario)
    scen = SCENARIOS["calm_tuesday"]
    with pytest.raises(FrozenInstanceError):
        scen.name = "renamed"  # type: ignore[misc]


def test_field_order_matches_contract() -> None:
    assert [f.name for f in fields(Scenario)] == [
        "name",
        "description",
        "total_tickets",
        "incident_archetypes",
        "n_incidents",
        "singleton_archetypes",
        "misleading_severity_prob",
        "arrival",
    ]


@pytest.mark.parametrize("name", SCENARIO_NAMES)
def test_all_referenced_archetype_ids_exist(name: str) -> None:
    scen = SCENARIOS[name]
    for archetype_id in scen.incident_archetypes + scen.singleton_archetypes:
        assert archetype_id in ARCHETYPES, f"{name} references unknown archetype {archetype_id!r}"


@pytest.mark.parametrize("name", SCENARIO_NAMES)
def test_pools_are_nonempty(name: str) -> None:
    scen = SCENARIOS[name]
    assert scen.incident_archetypes
    assert scen.singleton_archetypes


@pytest.mark.parametrize("name", SCENARIO_NAMES)
def test_incident_pool_supports_max_incident_count(name: str) -> None:
    """The simulator samples incidents without replacement, so the pool must cover the max."""
    scen = SCENARIOS[name]
    assert len(set(scen.incident_archetypes)) >= scen.n_incidents[1]


@pytest.mark.parametrize("name", SCENARIO_NAMES)
def test_incident_pool_has_no_duplicates(name: str) -> None:
    pool = SCENARIOS[name].incident_archetypes
    assert len(pool) == len(set(pool))


@pytest.mark.parametrize("name", SCENARIO_NAMES)
def test_worst_case_clusters_leave_room_for_singletons(name: str) -> None:
    """Even the largest possible incident draw stays below the minimum ticket total."""
    scen = SCENARIOS[name]
    max_sizes = sorted(
        (ARCHETYPES[a].cluster_size[1] for a in set(scen.incident_archetypes)), reverse=True
    )
    worst = sum(max_sizes[: scen.n_incidents[1]])
    assert worst < scen.total_tickets[0]


def test_cascade_incident_pool_is_the_contracted_trio() -> None:
    assert set(SCENARIOS["cascade"].incident_archetypes) == {
        "dns_failure",
        "payment_gateway_timeout",
        "bad_deploy",
    }


def test_fog_singletons_are_weighted_toward_false_alarms() -> None:
    pool = SCENARIOS["fog"].singleton_archetypes
    count = pool.count("monitoring_false_alarm")
    assert count >= 3
    assert count / len(pool) >= 0.25


@pytest.mark.parametrize("name", [n for n in SCENARIO_NAMES if n != "calm_tuesday"])
def test_noncalm_singleton_pools_offer_an_escalation_archetype(name: str) -> None:
    pool = SCENARIOS[name].singleton_archetypes
    assert any(ARCHETYPES[a].escalation_required for a in pool)


def test_calm_tuesday_pools_have_no_escalation_archetypes() -> None:
    scen = SCENARIOS["calm_tuesday"]
    for archetype_id in scen.incident_archetypes + scen.singleton_archetypes:
        assert not ARCHETYPES[archetype_id].escalation_required
