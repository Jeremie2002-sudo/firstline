# firstline

**An AI first line of support.** An agentic ops-triage system that works a live incident
queue — classifying root causes, clustering tickets into incidents, judging escalations,
racing SLA clocks, and drafting RCAs — plus the part most agent projects skip: a seeded
simulator with labeled ground truth and an eval harness that **scores the agent's
judgment with real numbers**.

[![CI](https://github.com/Jeremie2002-sudo/firstline/actions/workflows/ci.yml/badge.svg)](https://github.com/Jeremie2002-sudo/firstline/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-blue)
![License](https://img.shields.io/badge/license-MIT-green)

I ran high-volume operations at Genpact for two years — Buganizer queues, SLA clocks,
root-cause analysis. firstline is that job, rebuilt as an agent, with the shift itself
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

<!-- RESULTS_TABLE -->

Reading the scorecard: `triage_acc` = root-cause correctness against hidden ground truth;
`missed_p0` = true-P0 tickets that got neither resolved nor escalated inside their SLA —
the number an ops floor actually gets fired over; `esc_prec/recall` = did it escalate
what needed humans (security breaches, data corruption) without crying wolf.

<!-- FINDINGS -->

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
