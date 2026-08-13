"""Ticket archetypes: the vocabulary of things that go wrong on the ops floor.

An :class:`Archetype` bundles everything the simulator needs to fabricate a
realistic ticket for one failure mode (services it can hit, channels it arrives
on, title/body template text) together with everything the rule pipeline needs
to recognise it later (a discriminative keyword list). ``root_cause`` equals
``id`` for every archetype; the eval harness compares agent verdicts against
these ids.

:func:`rule_classify` is the deterministic keyword scorer behind the ``rules``
backend: case-insensitive substring matching of each archetype's keywords over
``title + body``, scored as ``matched / total`` keywords, ties broken by
alphabetical archetype id. Template text and keywords are co-authored so that
any title/body pair drawn from an archetype's own templates classifies back to
that archetype.
"""
from __future__ import annotations

from dataclasses import dataclass

from firstline.models import Channel, Priority

__all__ = ["ARCHETYPES", "Archetype", "rule_classify"]

#: Every service name an archetype may reference.
SERVICES_POOL: tuple[str, ...] = (
    "checkout-api",
    "search-api",
    "payments",
    "auth",
    "mobile-app",
    "reporting",
    "notifications",
    "warehouse-sync",
)


@dataclass(frozen=True)
class Archetype:
    """One failure mode: how it presents on the floor and how to recognise it.

    Attributes:
        id: Registry key, e.g. ``"bad_deploy"``.
        root_cause: Ground-truth label; always equals ``id``.
        true_priority: The priority this failure genuinely deserves.
        escalation_required: True when L1 must hand off (security/data issues).
        services: Services this archetype can hit (subset of ``SERVICES_POOL``).
        cluster_size: Inclusive ``(min, max)`` ticket count when it fires as an
            incident.
        channels: Channels its tickets can arrive on.
        keywords: Lowercase substrings scored by :func:`rule_classify`.
        title_templates: Three or more title strings; ``{service}`` allowed.
        body_templates: Three or more symptom-level bodies; ``{service}`` allowed.
    """

    id: str
    root_cause: str
    true_priority: Priority
    escalation_required: bool
    services: tuple[str, ...]
    cluster_size: tuple[int, int]
    channels: tuple[Channel, ...]
    keywords: tuple[str, ...]
    title_templates: tuple[str, ...]
    body_templates: tuple[str, ...]


def _arch(
    arch_id: str,
    priority: Priority,
    *,
    escalation: bool = False,
    services: tuple[str, ...],
    cluster: tuple[int, int],
    channels: tuple[Channel, ...],
    keywords: tuple[str, ...],
    titles: tuple[str, ...],
    bodies: tuple[str, ...],
) -> Archetype:
    """Build one registry entry with ``root_cause == id``."""
    return Archetype(
        id=arch_id,
        root_cause=arch_id,
        true_priority=priority,
        escalation_required=escalation,
        services=services,
        cluster_size=cluster,
        channels=channels,
        keywords=keywords,
        title_templates=titles,
        body_templates=bodies,
    )


_MON = Channel.MONITORING
_CUS = Channel.CUSTOMER
_INT = Channel.INTERNAL


ARCHETYPES: dict[str, Archetype] = {
    "bad_deploy": _arch(
        "bad_deploy",
        Priority.P1,
        services=("checkout-api", "search-api", "mobile-app", "notifications"),
        cluster=(4, 8),
        channels=(_MON, _INT),
        keywords=("deploy", "rollback", "regression", "since release"),
        titles=(
            "Error rate on {service} climbing since release 2026.08.1",
            "Possible regression on {service} after this morning's deploy",
            "{service} 500s spiking right after deploy — need a rollback call",
            "Regression on {service} since release went out",
        ),
        bodies=(
            "5xx on {service} jumped from 0.2% to 6% within minutes of the 09:40 deploy. "
            "Diff points at the new order handler. Requesting rollback approval from the "
            "release captain.",
            "Users report the order page erroring since release; canary showed a clean run "
            "but prod traffic hits the new code path. Looks like a regression, not infra.",
            "Deploy 2026.08.1 to {service} correlates 1:1 with the error spike. Old version "
            "healthy on the standby group. Recommend rollback and a postmortem.",
            "{service}: regression confirmed against last known good build. Rollback window "
            "open until 14:00, need a decision before the traffic peak.",
        ),
    ),
    "cert_expiry": _arch(
        "cert_expiry",
        Priority.P0,
        services=("checkout-api", "auth", "payments", "mobile-app"),
        cluster=(3, 6),
        channels=(_MON, _CUS, _INT),
        keywords=("certificate", "tls", "handshake", "expired"),
        titles=(
            "TLS handshake failures on {service}",
            "Customers seeing 'connection not private' — certificate expired?",
            "Alert: certificate on {service} expired at 06:00 UTC",
        ),
        bodies=(
            "Synthetic checks against {service} fail the TLS handshake with CERT_HAS_EXPIRED "
            "since 06:02, all regions at once. Renewal automation last succeeded in June.",
            "I can't open the app, it says the connection is not secure and something about a "
            "certificate being expired. It was fine last night, nothing changed on my side.",
            "openssl s_client shows the leaf certificate for {service} expired this morning; "
            "the chain is otherwise valid. The renewal job has been silently failing.",
        ),
    ),
    "db_pool_exhaustion": _arch(
        "db_pool_exhaustion",
        Priority.P1,
        services=("checkout-api", "search-api", "reporting", "warehouse-sync"),
        cluster=(3, 7),
        channels=(_MON, _INT),
        keywords=("connection pool", "database", "timeout", "exhausted"),
        titles=(
            "{service} database connection pool exhausted",
            "Timeouts on {service} — DB pool pegged at 100%",
            "Database timeout errors climbing on {service}",
        ),
        bodies=(
            "HikariCP on {service} reports the connection pool exhausted: 200/200 in use, 340 "
            "threads parked waiting. Downstream requests hit the 5s timeout and fail.",
            "Database acquire time p99 on {service} is 4.8s against a 250ms budget; the pool "
            "has been pegged since 11:20 and every write hits the statement timeout.",
            "App threads on {service} blocked on getConnection; pool exhausted, leak suspected "
            "in the batch job holding transactions open. The database itself looks healthy.",
        ),
    ),
    "disk_full": _arch(
        "disk_full",
        Priority.P2,
        services=("reporting", "warehouse-sync", "search-api"),
        cluster=(1, 2),
        channels=(_MON, _INT),
        keywords=("disk", "storage", "no space left"),
        titles=(
            "Disk usage on {service} at 97% and climbing",
            "{service} host low on storage — writes failing",
            "ENOSPC: no space left on device on {service} worker",
        ),
        bodies=(
            "Disk alarm from node-exporter: /var on the {service} primary is 98% full, forecast "
            "to hit 100% in three hours. Log rotation looks stuck; old archives never shipped "
            "to cold storage.",
            "Batch export on {service} dying with 'no space left on device'. Temp files from "
            "Friday's run were never cleaned up; 40GB of scratch sitting on a 50GB disk.",
            "Storage on the {service} box is at 99%; journals can't flush and the writer thread "
            "errors every few seconds. Needs a cleanup pass or a bigger disk today.",
        ),
    ),
    "memory_leak": _arch(
        "memory_leak",
        Priority.P2,
        services=("search-api", "notifications", "mobile-app", "reporting"),
        cluster=(1, 3),
        channels=(_MON, _INT),
        keywords=("oom", "memory", "restart loop"),
        titles=(
            "{service} pods OOMKilled twice in the last hour",
            "Memory creep on {service} — heap never comes back down",
            "{service} stuck in a restart loop after OOM",
        ),
        bodies=(
            "Memory on {service} grows ~80MB/h until the kernel OOM-killer takes it; the pod "
            "comes back, climbs, and dies again. Classic leak in the new image-resize worker.",
            "Grafana shows the {service} heap sawtooth turning into a ramp since Monday; two "
            "OOM kills overnight and the container is now in a restart loop.",
            "{service} worker leaking memory — old gen at 96% after six hours up, full GCs back "
            "to back. It will OOM before end of shift without a bounce.",
        ),
    ),
    "dns_failure": _arch(
        "dns_failure",
        Priority.P0,
        services=("checkout-api", "search-api", "auth", "payments", "notifications"),
        cluster=(5, 9),
        channels=(_MON, _CUS, _INT),
        keywords=("dns", "resolve", "nxdomain", "unreachable"),
        titles=(
            "DNS lookups failing for {service}",
            "{service} unreachable — name does not resolve",
            "NXDOMAIN spike on the internal zone serving {service}",
            "Site unreachable for me since noon",
        ),
        bodies=(
            "Resolver fleet returning NXDOMAIN for {service} internal names since 12:04; "
            "negative entries are now pinned and cross-zone calls fail fast everywhere.",
            "Can't reach the site at all from two different networks, my phone says the address "
            "is unreachable. My colleague can't resolve it either, so it isn't just me.",
            "DNS SRV records for {service} dropped out of the internal zone after the zone "
            "push; dependent services log NXDOMAIN and give up without retrying.",
        ),
    ),
    "upstream_rate_limit": _arch(
        "upstream_rate_limit",
        Priority.P2,
        services=("notifications", "warehouse-sync", "search-api"),
        cluster=(2, 4),
        channels=(_MON, _INT),
        keywords=("429", "rate limit", "throttled"),
        titles=(
            "{service} getting HTTP 429 from the vendor API",
            "Vendor is rate limiting {service} calls",
            "{service} throttled by upstream provider",
        ),
        bodies=(
            "Outbound calls from {service} hitting 429 Too Many Requests; the vendor dashboard "
            "shows us at 120% of the contracted rate limit. Retries are amplifying it.",
            "Provider confirmed we are being throttled — burst allowance is 50 rps and we have "
            "been sending 190 rps since the nightly sync started. 429s until we back off.",
            "Deliveries from {service} stalling: every third call returns 429 and the client "
            "treats it as fatal instead of honoring Retry-After, so we stay throttled.",
        ),
    ),
    "payment_gateway_timeout": _arch(
        "payment_gateway_timeout",
        Priority.P0,
        services=("payments", "checkout-api"),
        cluster=(4, 8),
        channels=(_CUS, _MON, _INT),
        keywords=("payment", "gateway", "declined", "timeout"),
        titles=(
            "Payments failing at checkout — card declined for everyone?",
            "Gateway timeouts on {service}",
            "My payment keeps getting declined but my bank shows a hold",
        ),
        bodies=(
            "Checkout spinner just loops and then says payment declined. Tried two cards, both "
            "fine elsewhere. The money looks reserved on my banking app, which is scary.",
            "Gateway p99 on {service} is 28s against an 8s client timeout; the acquirer status "
            "page admits degradation. Every payment past the timeout shows as declined.",
            "Card processor connection from {service} degrading; about 40% of payment attempts "
            "fail at the 30s timeout and surface to shoppers as a generic declined error.",
        ),
    ),
    "cache_stampede": _arch(
        "cache_stampede",
        Priority.P1,
        services=("search-api", "checkout-api", "mobile-app"),
        cluster=(2, 5),
        channels=(_MON, _INT),
        keywords=("cache", "latency spike", "thundering herd"),
        titles=(
            "Latency spike on {service} after cache flush",
            "{service} cache hit rate cratered — origin overwhelmed",
            "Thundering herd hammering the {service} backend",
        ),
        bodies=(
            "Cache node restarted at 13:10 and every key aged out at once; the {service} origin "
            "is taking 30x normal reads and p99 shows a latency spike from 90ms to 4.2s.",
            "Hot keys on {service} regenerating simultaneously — classic thundering herd. "
            "Cache hit ratio fell from 92% to 11% and DB CPU is pinned.",
            "p99 latency spike on {service}: cache TTLs all landed on the same second after the "
            "flush, so recompute storms every five minutes until we jitter them.",
        ),
    ),
    "config_typo": _arch(
        "config_typo",
        Priority.P1,
        services=("notifications", "warehouse-sync", "checkout-api", "reporting"),
        cluster=(1, 3),
        channels=(_INT, _MON),
        keywords=("config", "misconfigured", "environment variable"),
        titles=(
            "{service} misconfigured after last night's change window",
            "Bad config pushed to {service}",
            "Wrong environment variable value on {service} prod",
        ),
        bodies=(
            "The FEATURE_RETRY_MAX environment variable on {service} was set to '0' instead of "
            "'10' in the prod overlay; the YAML change went out with the 22:00 config push.",
            "{service} is pointing at the staging endpoint — the hostname in the prod config "
            "was pasted from the staging file. Classic misconfigured overlay; one-line fix, "
            "then a restart to pick it up.",
            "Boot log on {service} shows it read an empty environment variable and fell back "
            "to defaults; the config map rename missed one reference.",
        ),
    ),
    "queue_backlog": _arch(
        "queue_backlog",
        Priority.P2,
        services=("warehouse-sync", "notifications", "reporting"),
        cluster=(1, 3),
        channels=(_MON, _INT),
        keywords=("queue", "backlog", "consumer lag"),
        titles=(
            "Consumer lag on the {service} main queue growing",
            "{service} backlog at 1.4M messages",
            "Queue depth alarm for {service}",
        ),
        bodies=(
            "Kafka consumer lag on the {service} topic passed 900k and climbs 40k/min; the "
            "consumers are healthy but slow after the payload change. Backlog clears in ~6h at "
            "the current drain rate.",
            "The {service} work queue is at 1.4M and the oldest message is three hours old. Two "
            "of six consumers are stuck on a poison message; the backlog grows while they retry.",
            "The nightly batch flooded the queue faster than {service} workers can drain it; "
            "downstream numbers are stale until the backlog burns down.",
        ),
    ),
    "monitoring_false_alarm": _arch(
        "monitoring_false_alarm",
        Priority.P3,
        services=("search-api", "reporting", "notifications", "warehouse-sync", "mobile-app"),
        cluster=(1, 2),
        channels=(_MON,),
        keywords=("flapping", "auto-resolved", "blip"),
        titles=(
            "Flapping alert: {service} health check",
            "[auto-resolved] {service} latency alert",
            "Single-poll blip on the {service} probe",
        ),
        bodies=(
            "Alert fired at 03:12 and auto-resolved 90 seconds later; a single probe from one "
            "region while all its neighbors stayed green. Looks like a network blip, no user "
            "impact seen.",
            "This check has been flapping all week — it fires on one missed poll, then shows "
            "auto-resolved before anyone opens a laptop. The threshold is likely too tight.",
            "Third blip today from the same synthetic on {service}; graphs are flat and there "
            "is no error-budget movement. Flapping monitor, not an incident.",
        ),
    ),
    "security_breach": _arch(
        "security_breach",
        Priority.P0,
        escalation=True,
        services=("auth", "payments", "warehouse-sync"),
        cluster=(1, 2),
        channels=(_MON, _INT),
        keywords=("unauthorized", "breach", "suspicious login"),
        titles=(
            "Unauthorized admin access attempt on {service}",
            "Possible breach: anomalous data export from {service}",
            "Suspicious login pattern against {service} accounts",
        ),
        bodies=(
            "SIEM flagged 400+ suspicious login attempts on {service} from a single ASN, then "
            "one successful unauthorized session using a service account that should be dormant.",
            "Egress from the {service} admin host is 20x baseline to an unknown IP after an "
            "unauthorized token grant. Treating it as a potential breach until proven otherwise.",
            "The honeytoken for the {service} vault tripped at 02:41. Unauthorized read of a "
            "canary credential — that is a breach indicator, not noise. Paging secops.",
        ),
    ),
    "data_corruption": _arch(
        "data_corruption",
        Priority.P0,
        escalation=True,
        services=("reporting", "warehouse-sync", "payments"),
        cluster=(1, 3),
        channels=(_INT, _MON),
        keywords=("corrupted", "mismatch", "integrity check"),
        titles=(
            "Integrity check failing on the {service} ledger",
            "Row counts mismatch between {service} and its replica",
            "Corrupted records detected in the {service} export",
        ),
        bodies=(
            "The nightly integrity check on {service} flags 1,842 rows with a checksum mismatch "
            "against source, and the delta grows every run. Halting downstream loads until we "
            "know the blast radius.",
            "Totals in the {service} morning extract are off by 0.4% versus the source of truth "
            "— a mismatch we cannot explain, and three files contain visibly corrupted UTF-8.",
            "A writer bug may have corrupted {service} partitions written between 01:00 and "
            "03:00; the integrity check on the affected range fails. Do NOT re-run the merge.",
        ),
    ),
    "password_reset_noise": _arch(
        "password_reset_noise",
        Priority.P3,
        services=("auth",),
        cluster=(1, 1),
        channels=(_CUS,),
        keywords=("password", "locked out", "reset"),
        titles=(
            "Locked out of my account",
            "Password reset email never arrives",
            "Can't reset my password after too many tries",
        ),
        bodies=(
            "I typed my password wrong a few times and now I am locked out. The reset link says "
            "to try again later. Can someone just unlock me, please?",
            "Requested a password reset twice and there is nothing in my inbox or spam folder. "
            "I need to get in before my shift starts at four.",
            "My daughter changed my password as a joke and now I am locked out of everything. "
            "Please reset it, I can confirm the account details over the phone.",
        ),
    ),
}


def rule_classify(title: str, body: str) -> tuple[str, float]:
    """Keyword-score a ticket's text against every archetype.

    Concatenates ``title`` and ``body``, lowercases, and counts how many of each
    archetype's keywords occur as substrings. The score for an archetype is
    ``matched / total`` keywords; the highest score wins, with ties broken in
    favour of the alphabetically-first archetype id. Fully deterministic.

    Args:
        title: Ticket title text.
        body: Ticket body text.

    Returns:
        ``(root_cause, confidence)`` with confidence in ``[0.0, 1.0]``;
        ``("unknown", 0.0)`` when no keyword of any archetype matches.
    """
    text = f"{title}\n{body}".lower()
    best_id = "unknown"
    best_score = 0.0
    for arch_id in sorted(ARCHETYPES):
        keywords = ARCHETYPES[arch_id].keywords
        hits = sum(1 for keyword in keywords if keyword in text)
        if hits == 0:
            continue
        score = hits / len(keywords)
        if score > best_score:
            best_id = arch_id
            best_score = score
    if best_id == "unknown":
        return "unknown", 0.0
    return best_id, min(1.0, best_score)
