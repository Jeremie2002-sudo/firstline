# firstline â€” design contract

AI ops-triage agent: a seeded ops-floor simulator with labeled ground truth, a triage
agent pipeline with pluggable LLM backends, an eval harness that scores the agent
against the truth, and a live FastAPI dashboard. Stdlib-only core; `fastapi` +
`uvicorn` are the only runtime deps. Python 3.10â€“3.13.

**Non-negotiable conventions**
- All sim time = integer minutes from shift start. No wall-clock in core logic.
- Every random draw comes from a `random.Random(seed)` passed in â€” never module-level.
  Same (scenario, seed, backend=rules) â†’ byte-identical event log.
- The agent NEVER reads `Ticket.truth`. Only `evals.py` may.
- LLM output parsing is defensive: strict JSON extraction with regex fallback, and on
  unparseable output fall back to `RuleBackend` for that ticket (recorded via a
  `backend_note` event).
- Type hints everywhere, docstrings on public functions, ruff-clean (line length 100).
- Tests: offline by default (`rules` backend + `MockBackend`); anything needing a live
  Ollama server carries `@pytest.mark.ollama` (deselected by default in pyproject).

Already written (do not modify): `firstline/models.py` â€” read it first; all signatures
below use its types.

## Module: `firstline/archetypes.py`

```python
@dataclass(frozen=True)
class Archetype:
    id: str; root_cause: str          # root_cause == id for simplicity
    true_priority: Priority
    escalation_required: bool
    services: tuple[str, ...]         # services it can hit
    cluster_size: tuple[int, int]     # (min,max) tickets when it fires as an incident
    channels: tuple[Channel, ...]
    keywords: tuple[str, ...]         # for RuleBackend classification
    title_templates: tuple[str, ...]  # >=3 each, {service} placeholder allowed
    body_templates: tuple[str, ...]   # >=3 each, symptom-level language, {service} ok

ARCHETYPES: dict[str, Archetype]      # the registry
def rule_classify(title: str, body: str) -> tuple[str, float]:
    """Keyword-score against all archetypes -> (root_cause, confidence 0..1).
    Deterministic. Unmatched -> ("unknown", 0.0)."""
```

The 15 archetypes (id / priority / escalation / cluster / keywords gist):
bad_deploy P1 4â€“8 (deploy, rollback, regression, "since release");
cert_expiry P0 3â€“6 (certificate, TLS, handshake, expired);
db_pool_exhaustion P1 3â€“7 (connection pool, database, timeout, exhausted);
disk_full P2 1â€“2 (disk, storage, no space left);
memory_leak P2 1â€“3 (OOM, memory, restart loop);
dns_failure P0 5â€“9 (DNS, resolve, NXDOMAIN, unreachable);
upstream_rate_limit P2 2â€“4 (429, rate limit, throttled);
payment_gateway_timeout P0 4â€“8 (payment, gateway, declined, timeout);
cache_stampede P1 2â€“5 (cache, latency spike, thundering herd);
config_typo P1 1â€“3 (config, misconfigured, environment variable);
queue_backlog P2 1â€“3 (queue, backlog, consumer lag);
monitoring_false_alarm P3 1â€“2 (flapping, auto-resolved, blip) MONITORING channel only;
security_breach P0 **escalation_required** 1â€“2 (unauthorized, breach, suspicious login);
data_corruption P0 **escalation_required** 1â€“3 (corrupted, mismatch, integrity check);
password_reset_noise P3 1â€“1 (password, locked out, reset) CUSTOMER channel only.
Services pool: checkout-api, search-api, payments, auth, mobile-app, reporting,
notifications, warehouse-sync. Write realistic Genpact-flavoured template text
(symptoms, not causes â€” customers describe what they see, monitoring quotes metrics).

## Module: `firstline/scenarios.py`

```python
@dataclass(frozen=True)
class Scenario:
    name: str; description: str
    total_tickets: tuple[int, int]        # (min,max) target
    incident_archetypes: tuple[str, ...]  # archetypes that may fire as clustered incidents
    n_incidents: tuple[int, int]
    singleton_archetypes: tuple[str, ...]
    misleading_severity_prob: float       # prob reported_severity contradicts truth
    arrival: str                          # "uniform" | "midshift_surge" | "cascade_front"

SCENARIOS: dict[str, Scenario]  # calm_tuesday, surge, cascade, fog, mixed_shift
```
calm_tuesday 22â€“30 tickets, 1â€“2 incidents, mislead 0.1, uniform;
surge 60â€“80, 3â€“5 incidents, mislead 0.15, midshift_surge;
cascade 40â€“50, 2â€“3 incidents drawn from (dns_failure, payment_gateway_timeout,
bad_deploy) with max cluster sizes, mislead 0.15, cascade_front;
fog 30â€“40, 2â€“3 incidents, mislead 0.5, plenty of monitoring_false_alarm singletons, uniform;
mixed_shift 45â€“60, 3â€“4 incidents, mislead 0.25, midshift_surge. Always ensure â‰¥1
escalation_required singleton in every scenario except calm_tuesday.

## Module: `firstline/simulator.py`

```python
def generate_shift(scenario: str, seed: int = 0) -> ShiftScript
```
Seeded `random.Random(seed)`. Pick incident archetypes and burst sizes; give each
incident an `incident_key` ("K1","K2",...) shared by its tickets and spread its
tickets over a 20â€“90 min window per `arrival` curve; fill with singletons.
`reported_severity`: with `misleading_severity_prob`, shift the honest sevN
(sev = rank+1) by Â±2 clamped to 1..4, else Â±0/1 noise. Ticket ids "T-0001"â€¦ in
creation order; ties broken deterministically. Titles/bodies from templates via rng.

## Module: `firstline/backends.py`

```python
class Backend(Protocol):
    name: str
    def complete(self, system: str, user: str) -> str: ...  # may raise BackendError

class BackendError(RuntimeError): ...

class RuleBackend:      # name "rules". complete() unused; agent calls rule_classify directly when active.
class MockBackend:      # name "mock". __init__(responses: list[str]); returns in order, repeats last forever. For tests.
class OllamaBackend:    # name "ollama:<model>". urllib POST http://localhost:11434/api/chat, stream=False,
                        # options={"temperature":0.2,"seed":<int from __init__>}. 120s timeout. model default "llama3.2".
class GroqBackend:      # name "groq:<model>". urllib POST https://api.groq.com/openai/v1/chat/completions,
                        # Bearer GROQ_API_KEY, temperature 0.2. model default "llama-3.1-8b-instant".

def choose_backend(spec: str | None = None, seed: int = 0) -> Backend
```
`spec` values: "rules", "mock", "ollama", "ollama:<model>", "groq", "groq:<model>",
None â†’ auto: env `FIRSTLINE_BACKEND` if set; else groq if `GROQ_API_KEY` set; else
ollama if `http://localhost:11434/api/tags` answers within 2s; else rules.

## Module: `firstline/agent.py`

```python
class TriageAgent:
    def __init__(self, backend: Backend, seed: int = 0): ...
    def process(self, new_tickets: list[Ticket], queue_view: list[dict], now: int) -> list[TriageDecision]
```
Pipeline per batch: (1) classify each new ticket. LLM backends get ONE ticket per
call: a system prompt naming the allowed root_cause labels (all archetype ids +
"unknown") and demanding strict JSON `{"root_cause": str, "priority": "P0".."P3",
"escalate": bool, "resolve": bool, "rationale": str, "confidence": float}`; the
user msg carries the ticket public_view plus a compact recent-queue digest so the
model can spot clusters. Parse via `json.loads` on the first `{...}` block
(regex `\{.*\}` DOTALL); validate root_cause against the registry (else "unknown"),
`Priority.parse` fallback to rule result; any exception â†’ RuleBackend fallback for
that ticket, `backend="rules-fallback"`. (2) RuleBackend path: `rule_classify`,
priority = archetype true_priority (severity-nudged: if reported sev1 and archetype
P2/P3, bump one level up), escalate = archetype.escalation_required or root_cause
in {security_breach, data_corruption}, resolve = not escalate and confidence >= 0.35,
rationale template, confidence from keyword score. (3) decisions with
root_cause == "unknown" and confidence < 0.2 â†’ escalate=True (honest handoff).
Deterministic: batch processed in ticket-id order.

## Module: `firstline/engine.py`

```python
class ShiftEngine:
    def __init__(self, script: ShiftScript, agent: TriageAgent): ...
    @property now(self) -> int
    @property finished(self) -> bool
    def tick(self) -> list[ShiftEvent]     # advance TICK_MINUTES; deliver, triage, cluster, SLA-check
    def run(self) -> list[ShiftEvent]      # tick until finished; returns full event log
    def state(self) -> dict                # JSON-safe dashboard snapshot (queue, incidents, counters, recent events)
    items: dict[str, QueueItem]; incidents: dict[str, Incident]; events: list[ShiftEvent]
```
Tick order: (1) emit `ticket_created` for arrivals with `created_min <= now`;
(2) `agent.process(...)` on those; apply each decision â€” set status TRIAGED,
`sla_deadline_min = created_min + SLA_RESOLVE_MINUTES[truth.priority if truth else
decision.priority]`, emit `triaged`; escalate=True â†’ status ESCALATED (terminal),
emit `escalated`; else resolve=True â†’ status RESOLVED, emit `resolved`;
(3) clustering: attach ticket to an open incident with same root_cause whose last
activity is within 90 min, else if â‰¥2 open triaged/resolved tickets share the
root_cause create "INC-NN", emit `clustered`; an incident resolves (emit
`rca_written` after `resolved`) when all member tickets are RESOLVED/ESCALATED â€”
RCA text: LLM one-shot for LLM backends (template on failure), template for rules:
summary, timeline (first/last ticket minutes), affected services, root cause,
"suggested corrective action" per archetype; (4) SLA: unresolved un-escalated items
past `sla_deadline_min` â†’ `sla_breached=True`, emit `sla_breach` once; 15 min before
deadline emit `sla_warning` once. Shift ends when `now >= duration_min` AND no
undelivered tickets; emit `shift_end` with summary counts.

## Module: `firstline/evals.py`

```python
@dataclass
class Scorecard:  # every field a float|int; .rows() -> list[tuple[str,str]] pretty, .as_markdown() table
    scenario: str; backend: str; seed: int; tickets: int
    triage_accuracy: float        # decided root_cause == truth (over truth-bearing tickets)
    priority_exact: float; priority_within_one: float
    missed_p0: int                # true-P0 tickets never resolved nor escalated in SLA
    escalation_precision: float; escalation_recall: float
    cluster_accuracy: float       # true multi-ticket incidents where >=60% members share the (correct) decided root_cause
    sla_breach_rate: float; resolved_rate: float
    score: float                  # 0-100 composite: 30*triage_acc + 20*prio_within_one + 15*esc_precision + 15*esc_recall + 20*(1-sla_breach_rate), minus 10 per missed_p0, clamped 0..100

def score_run(engine: ShiftEngine) -> Scorecard
def run_matrix(scenarios: list[str], backends: list[str], seed: int) -> list[Scorecard]  # fresh engine per cell
def matrix_markdown(cards: list[Scorecard]) -> str
```

## Module: `firstline/csvio.py`

```python
def load_csv(path: str) -> ShiftScript
```
Flexible headers (case-insensitive): id/ticket_id, title/subject/summary,
body/description/details, service/component (default "unknown"),
severity/priority (default "sev3"), created/created_at/timestamp (parse ISO or
epoch; map to minutes-from-earliest; missing â†’ arrival order * 5). No truth.
scenario="csv-import".

## Module: `firstline/app.py`

FastAPI app (`app`). Endpoints: `GET /` self-contained dashboard HTML (inline CSS/JS,
dark theme, glassy cards); `GET /api/health` {status, backend_auto: choose_backend(None).name};
`POST /api/shift/start` {scenario, backend?, seed?, tick_ms?} â†’ 409 if running;
`POST /api/shift/stop`; `GET /api/state` (engine.state() + scorecard-so-far when truth
present); `GET /api/scenarios`. Runner = daemon thread calling `engine.tick()` every
`tick_ms` (default 700) until finished; module-level `RunHolder` with a lock.
Dashboard: header (scenario, backend badge, sim clock, composite score), four
priority-column queue board with SLA countdown chips (turn red past deadline),
incidents panel with RCA expanders, live event feed, scorecard strip; start form
(scenario dropdown, backend text input, seed number); poll /api/state every 800 ms.
No external assets. Keep it genuinely handsome â€” dark navy, glass cards, monospace
numerals; this is the screenshot that goes on LinkedIn.

## Module: `firstline/cli.py`

argparse, prog "firstline". Subcommands:
`serve [--port 8000] [--host 127.0.0.1]` â†’ uvicorn.run(app);
`demo [--port 8000]` â†’ serve + webbrowser.open after 1s thread;
`run --scenario mixed_shift [--backend rules] [--seed 0] [--json PATH]` â†’ headless
run, print scorecard rows, optional full JSON dump (events+scorecard);
`eval [--scenarios all|csv-list] [--backends rules] [--seed 0] [--markdown PATH]` â†’
matrix, print markdown table;
`import PATH [--backend rules] [--json PATH]` â†’ load_csv, headless run, print
decisions table (no scorecard);
`list scenarios|backends|archetypes`. `main(argv=None) -> int`.

## Tests (`tests/`)

test_models, test_archetypes (registry integrity, rule_classify hits each archetype
from its own templates), test_scenarios, test_simulator (bounds, determinism:
same seed â†’ identical script; different seeds differ), test_backends (mock, choose_backend
env logic w/ monkeypatch, parse helpers), test_agent (rules pipeline, MockBackend
JSON path, malformed-JSON fallback, unknownâ†’escalate), test_engine (tick mechanics,
SLA warning/breach, clustering, RCA, determinism of full event log), test_evals
(hand-built engines â†’ exact scores; composite bounds), test_csvio (tmp files, header
variants, bad rows), test_app (TestClient: health, start/state/stop lifecycle w/
tick_ms=1, 409 double-start), test_cli (run/eval/list via main(argv), exit codes).
Use tmp_path, no network, no sleeps >0.1s. Target: thorough â€” every public function
touched, ~120+ tests total across files.
