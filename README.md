# FirstLine

**An AI first line of support.** An agentic ops-triage system that works a live incident
queue — classifying root causes, clustering tickets into incidents, judging escalations,
racing SLA clocks, and drafting RCAs — plus the part most agent projects skip: a seeded
simulator with labeled ground truth and an eval harness that **scores the agent's
judgment with real numbers**.

[![CI](https://github.com/Jeremie2002-sudo/firstline/actions/workflows/ci.yml/badge.svg)](https://github.com/Jeremie2002-sudo/firstline/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-blue)
![License](https://img.shields.io/badge/license-MIT-green)

**Live demo:** [firstline-oxqj.onrender.com](https://firstline-oxqj.onrender.com) — pick a
scenario, press Start, and watch the agent work the shift (LLM-backed via Groq; free-tier
instance, so the first load can take up to a minute to wake).

I worked in high-volume operations at Genpact for two years — Buganizer queues, SLA
clocks, root-cause analysis. FirstLine is that job, rebuilt as an agent, with the shift itself
turned into a benchmark: the simulator knows the true root cause and priority of every
ticket it generates, so every run produces a scorecard nobody can argue with.

## What it does

- **Simulates a realistic ops shift.** 15 incident archetypes (cert expiries, bad
  deploys, DNS failures, cascading payment outages, security breaches…) written in real
  ops-floor language — customers describe symptoms, monitoring quotes metrics. Five
  scenarios from `calm_tuesday` to `cascade` and `fog` (misleading severities). Fully
  seeded: same seed, byte-identical shift.
- **Triage agent with pluggable brains.** One decision per ticket: root cause, priority,
  escalate?, resolvable now? Backends: local **Ollama**, free-tier **Groq**, a
  deterministic **rules** engine (also the fallback whenever LLM output doesn't parse),
  or `auto`.
- **A live engine around the agent.** SLA warning and breach clocks per ticket, incident
  clustering with a 90-minute activity window, RCA drafts on incident close, an
  append-only event log.
- **Self-scoring.** Triage accuracy, priority accuracy, missed-P0 count, escalation
  precision/recall, cluster accuracy, SLA breach rate — and one composite score where a
  missed P0 costs 10 points, because that's what it costs on a real floor.
- **A live dashboard.** Four-priority queue board, SLA countdown chips, incident panel
  with RCA expanders, live event feed, scorecard strip. One self-contained page.

## Quickstart

```bash
pip install git+https://github.com/Jeremie2002-sudo/firstline
firstline demo          # opens the dashboard and runs a shift in your browser
```

Headless:

```bash
firstline run --scenario mixed_shift --backend rules --seed 7
firstline eval --scenarios all --backends rules --markdown results.md
firstline import your_queue.csv    # triage a real ticket export (id,title,description,...)
```

With a local [Ollama](https://ollama.com) running (`ollama pull llama3.2`), the agent
becomes a real LLM automatically; `--backend groq` uses Groq's free tier via
`GROQ_API_KEY`.

## The numbers

Seed 7, one full simulated shift per cell. `rules` is the in-distribution baseline — it
knows the archetype taxonomy the simulator draws from, so treat it as the ceiling;
`ollama:llama3.2` (3B, local) is the generalization test the harness exists to measure.

| scenario | backend | tickets | triage_acc | prio_w1 | missed_p0 | esc_prec | esc_recall | cluster_acc | resolved | score |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| calm_tuesday | rules | 27 | 1.000 | 1.000 | 0 | 1.000 | 1.000 | 1.000 | 1.000 | **100.0** |
| surge | rules | 70 | 1.000 | 1.000 | 0 | 1.000 | 1.000 | 1.000 | 0.814 | **100.0** |
| cascade | rules | 45 | 1.000 | 1.000 | 0 | 1.000 | 1.000 | 1.000 | 0.800 | **100.0** |
| fog | rules | 35 | 1.000 | 1.000 | 0 | 1.000 | 1.000 | 1.000 | 0.714 | **100.0** |
| mixed_shift | rules | 55 | 1.000 | 1.000 | 0 | 1.000 | 1.000 | 1.000 | 0.873 | **100.0** |
| calm_tuesday | ollama:llama3.2 | 27 | 0.556 | 0.926 | 0 | 0.000 | 1.000 | 1.000 | 0.296 | **70.2** |
| fog | ollama:llama3.2 | 35 | 0.857 | 0.714 | 0 | 0.529 | 0.900 | 1.000 | 0.514 | **81.4** |
| mixed_shift | ollama:llama3.2 | 55 | 0.564 | 0.709 | 0 | 0.212 | 1.000 | 0.333 | 0.400 | **69.3** |

Reading the scorecard: `triage_acc` = root-cause correctness against hidden ground truth;
`missed_p0` = true-P0 tickets that got neither resolved nor escalated inside their SLA —
the number an ops floor actually gets fired over; `esc_prec/recall` = did it escalate
what needed humans (security breaches, data corruption) without crying wolf.

### What the harness actually caught (seed 7, one shift per cell)

- **Zero missed P0s, at a price.** llama3.2 never dropped a critical ticket — but it got
  there by escalating reflexively. On `mixed_shift` its escalation recall is a perfect
  1.000 with a precision of **0.212**: 100% of the incidents that needed humans reached
  humans, alongside roughly four needless escalations for every warranted one. On a real
  floor that's an L2 team drowning in false alarms. Safety achieved through cowardice is
  a failure mode a demo never shows you and a scorecard makes undeniable.
- **It under-commits.** The 3B model marked only 30–51% of tickets resolvable versus the
  rule baseline's 71–100%, leaving most of the queue parked in `triaged` limbo. SLA
  breaches stayed at zero only because the scenarios' clocks are generous.
- **Misleading severity labels barely hurt it.** Its best run was `fog` (0.857 triage
  accuracy), the scenario where reported severities lie half the time — evidence it reads
  the symptom text rather than trusting the sev label. Its cluster grouping collapsed on
  `mixed_shift` (0.333), though: cross-service cascades got fragmented root causes.
- **The JSON contract held.** 117 LLM calls, 117 parseable strict-JSON decisions, zero
  `rules-fallback` events. A 3B model follows a tight schema reliably; its *judgment*,
  not its formatting, is what needs the harness.
- The `rules` backend scores a flat 100 because it is graded on its home turf — it knows
  the archetype taxonomy the simulator generates from. It exists as a determinism anchor
  and an honest ceiling, not a triumph.

## How it works

```
simulator ──ShiftScript(+hidden truth)──▶ engine ──ticks──▶ agent ──decisions──▶ engine
                                            │                 │
                                            │        backends: ollama │ groq │ rules
                                            ▼
                                     event log ──▶ evals (scorecard) + dashboard + RCA
```

The agent never sees the truth; only the eval harness reads it. LLM backends get one
strict-JSON decision call per ticket with a compact queue digest for cluster awareness;
anything unparseable falls back to the rules engine for that ticket and is recorded as
`rules-fallback` — the agent degrades, it doesn't crash.

## Deploy

One-click on Render (free tier) — without a key the live demo runs the deterministic
backend; add `GROQ_API_KEY` in the dashboard to make it a real LLM:

[![Deploy to Render](https://render.com/images/deploy-to-render-button.svg)](https://render.com/deploy?repo=https://github.com/Jeremie2002-sudo/firstline)

Or Docker: `docker build -t firstline . && docker run -p 8000:8000 firstline`

## Development

```bash
pip install -e .[dev]
pytest            # 768 tests, fully offline, no LLM required
pytest -m ollama  # + live tests against a local Ollama
ruff check .
```

Everything is deterministic by construction: sim time is integer minutes, every random
draw flows from one seed, and the test suite pins full-run event logs byte-for-byte.

## License

MIT
