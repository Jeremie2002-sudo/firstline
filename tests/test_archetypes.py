"""Tests for firstline.archetypes: registry integrity and rule_classify."""
from __future__ import annotations

import dataclasses
import itertools
import re

import pytest

from firstline.archetypes import ARCHETYPES, SERVICES_POOL, Archetype, rule_classify
from firstline.models import Channel, Priority

#: id -> (true_priority, escalation_required, cluster_size) straight from DESIGN.md.
EXPECTED: dict[str, tuple[Priority, bool, tuple[int, int]]] = {
    "bad_deploy": (Priority.P1, False, (4, 8)),
    "cert_expiry": (Priority.P0, False, (3, 6)),
    "db_pool_exhaustion": (Priority.P1, False, (3, 7)),
    "disk_full": (Priority.P2, False, (1, 2)),
    "memory_leak": (Priority.P2, False, (1, 3)),
    "dns_failure": (Priority.P0, False, (5, 9)),
    "upstream_rate_limit": (Priority.P2, False, (2, 4)),
    "payment_gateway_timeout": (Priority.P0, False, (4, 8)),
    "cache_stampede": (Priority.P1, False, (2, 5)),
    "config_typo": (Priority.P1, False, (1, 3)),
    "queue_backlog": (Priority.P2, False, (1, 3)),
    "monitoring_false_alarm": (Priority.P3, False, (1, 2)),
    "security_breach": (Priority.P0, True, (1, 2)),
    "data_corruption": (Priority.P0, True, (1, 3)),
    "password_reset_noise": (Priority.P3, False, (1, 1)),
}

ALL_IDS = sorted(EXPECTED)

_PLACEHOLDER = re.compile(r"\{([^{}]*)\}")


def _filled(template: str, service: str) -> str:
    """Substitute {service} the same way the simulator does."""
    return template.replace("{service}", service)


# --------------------------------------------------------------- registry shape


def test_registry_has_exactly_the_fifteen_archetypes() -> None:
    assert sorted(ARCHETYPES) == ALL_IDS


@pytest.mark.parametrize("arch_id", ALL_IDS)
def test_key_id_and_root_cause_agree(arch_id: str) -> None:
    arch = ARCHETYPES[arch_id]
    assert isinstance(arch, Archetype)
    assert arch.id == arch_id
    assert arch.root_cause == arch_id


@pytest.mark.parametrize("arch_id", ALL_IDS)
def test_priority_escalation_and_cluster_match_design(arch_id: str) -> None:
    priority, escalation, cluster = EXPECTED[arch_id]
    arch = ARCHETYPES[arch_id]
    assert arch.true_priority is priority
    assert arch.escalation_required is escalation
    assert arch.cluster_size == cluster


def test_escalation_required_is_exactly_security_and_data() -> None:
    flagged = {a for a, arch in ARCHETYPES.items() if arch.escalation_required}
    assert flagged == {"security_breach", "data_corruption"}


@pytest.mark.parametrize("arch_id", ALL_IDS)
def test_cluster_size_is_a_sane_inclusive_range(arch_id: str) -> None:
    lo, hi = ARCHETYPES[arch_id].cluster_size
    assert 1 <= lo <= hi


@pytest.mark.parametrize("arch_id", ALL_IDS)
def test_services_nonempty_and_within_pool(arch_id: str) -> None:
    services = ARCHETYPES[arch_id].services
    assert services
    assert set(services) <= set(SERVICES_POOL)
    assert len(set(services)) == len(services), "duplicate service entries"


@pytest.mark.parametrize("arch_id", ALL_IDS)
def test_channels_nonempty_and_valid(arch_id: str) -> None:
    channels = ARCHETYPES[arch_id].channels
    assert channels
    assert all(isinstance(c, Channel) for c in channels)
    assert len(set(channels)) == len(channels), "duplicate channel entries"


def test_monitoring_false_alarm_is_monitoring_only() -> None:
    assert ARCHETYPES["monitoring_false_alarm"].channels == (Channel.MONITORING,)


def test_password_reset_noise_is_customer_only() -> None:
    assert ARCHETYPES["password_reset_noise"].channels == (Channel.CUSTOMER,)


# -------------------------------------------------------------------- templates


@pytest.mark.parametrize("arch_id", ALL_IDS)
def test_at_least_three_title_and_body_templates(arch_id: str) -> None:
    arch = ARCHETYPES[arch_id]
    assert len(arch.title_templates) >= 3
    assert len(arch.body_templates) >= 3
    for text in arch.title_templates + arch.body_templates:
        assert isinstance(text, str)
        assert text.strip()


@pytest.mark.parametrize("arch_id", ALL_IDS)
def test_templates_use_only_the_service_placeholder(arch_id: str) -> None:
    arch = ARCHETYPES[arch_id]
    for text in arch.title_templates + arch.body_templates:
        assert set(_PLACEHOLDER.findall(text)) <= {"service"}


@pytest.mark.parametrize("arch_id", ALL_IDS)
def test_keywords_lowercase_and_plentiful(arch_id: str) -> None:
    keywords = ARCHETYPES[arch_id].keywords
    assert len(keywords) >= 3
    for keyword in keywords:
        assert keyword == keyword.lower()
        assert keyword == keyword.strip()
        assert keyword


def test_archetype_is_frozen() -> None:
    arch = ARCHETYPES["bad_deploy"]
    with pytest.raises(dataclasses.FrozenInstanceError):
        arch.id = "renamed"  # type: ignore[misc]


def test_unknown_is_not_a_registry_key() -> None:
    assert "unknown" not in ARCHETYPES


# ---------------------------------------------------------------- rule_classify


@pytest.mark.parametrize("arch_id", ALL_IDS)
def test_round_trip_every_title_body_service_combo(arch_id: str) -> None:
    """Text built from an archetype's own templates must classify back to it."""
    arch = ARCHETYPES[arch_id]
    for title, body, service in itertools.product(
        arch.title_templates, arch.body_templates, arch.services
    ):
        root, confidence = rule_classify(_filled(title, service), _filled(body, service))
        assert root == arch_id, f"{title!r} + {body!r} ({service}) -> {root}"
        assert 0.35 <= confidence <= 1.0


@pytest.mark.parametrize("arch_id", ALL_IDS)
def test_body_alone_classifies_correctly(arch_id: str) -> None:
    arch = ARCHETYPES[arch_id]
    for body, service in itertools.product(arch.body_templates, arch.services):
        root, confidence = rule_classify("", _filled(body, service))
        assert root == arch_id
        assert confidence > 0.0


@pytest.mark.parametrize("arch_id", ALL_IDS)
def test_all_keywords_together_score_full_confidence(arch_id: str) -> None:
    keywords = ARCHETYPES[arch_id].keywords
    assert rule_classify("", " ".join(keywords)) == (arch_id, 1.0)


@pytest.mark.parametrize(
    ("title", "body"),
    [
        ("hello there", "totally routine note"),
        ("", ""),
        ("   ", "\n\t"),
        ("lunch order for the noc", "who took my chair"),
    ],
)
def test_unmatched_text_returns_unknown_zero(title: str, body: str) -> None:
    assert rule_classify(title, body) == ("unknown", 0.0)


def test_matching_is_case_insensitive() -> None:
    root, confidence = rule_classify("TLS HANDSHAKE FAILING", "CERTIFICATE EXPIRED AT 06:00")
    assert root == "cert_expiry"
    assert confidence == 1.0


def test_matching_is_substring_based() -> None:
    # "deployment" contains the keyword "deploy" — stemming for free.
    assert rule_classify("deployment pipeline stalled", "") == ("bad_deploy", pytest.approx(0.25))


def test_confidence_is_fraction_of_matched_keywords() -> None:
    # Exactly two of disk_full's three keywords present.
    root, confidence = rule_classify("disk almost full", "move logs to cold storage")
    assert root == "disk_full"
    assert confidence == pytest.approx(2 / 3)


def test_single_keyword_hit_scores_one_over_len() -> None:
    root, confidence = rule_classify("thundering herd at the origin", "")
    assert root == "cache_stampede"
    assert confidence == pytest.approx(1 / 3)


def test_tie_breaks_go_to_alphabetically_first_archetype() -> None:
    # "timeout" is a keyword of both db_pool_exhaustion and payment_gateway_timeout
    # (1/4 each); the alphabetically-first id must win, deterministically.
    root, confidence = rule_classify("timeout", "")
    assert root == "db_pool_exhaustion"
    assert confidence == pytest.approx(0.25)


def test_higher_score_beats_alphabetical_order() -> None:
    # One payment keyword would lose the tie; two must win outright.
    root, confidence = rule_classify("gateway timeout", "")
    assert root == "payment_gateway_timeout"
    assert confidence == pytest.approx(0.5)


def test_rule_classify_is_deterministic() -> None:
    arch = ARCHETYPES["dns_failure"]
    title = _filled(arch.title_templates[0], arch.services[0])
    body = _filled(arch.body_templates[0], arch.services[0])
    results = {rule_classify(title, body) for _ in range(5)}
    assert len(results) == 1


def test_confidence_always_within_unit_interval() -> None:
    samples = [
        ("", ""),
        ("deploy rollback regression since release", "deploy deploy deploy"),
        ("password locked out reset", "password reset"),
        ("429 rate limit throttled", "grab bag: disk storage queue backlog cache"),
    ]
    for title, body in samples:
        _, confidence = rule_classify(title, body)
        assert 0.0 <= confidence <= 1.0
