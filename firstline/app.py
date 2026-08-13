"""FastAPI control plane and live dashboard for firstline.

Endpoints:

- ``GET  /``                self-contained dashboard (inline CSS/JS, no external assets).
- ``GET  /api/health``      liveness + the backend auto-selection would pick right now.
- ``POST /api/shift/start`` start a seeded shift run; 409 if one is already running.
- ``POST /api/shift/stop``  stop the current run (idempotent).
- ``GET  /api/state``       engine snapshot merged with a live scorecard when truth exists.
- ``GET  /api/scenarios``   scenario catalogue for the start form.

A module-level :class:`RunHolder` owns at most one live run: the engine, a daemon
runner thread that calls ``engine.tick()`` every ``tick_ms`` milliseconds until the
shift finishes, and the run metadata. All engine access goes through the holder's
lock so ticks and snapshot reads never interleave.
"""
from __future__ import annotations

import threading
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse

from .agent import TriageAgent
from .backends import BackendError, choose_backend
from .engine import ShiftEngine
from .evals import score_run
from .models import SHIFT_MINUTES, serialize
from .scenarios import SCENARIOS
from .simulator import generate_shift

__all__ = ["DEFAULT_TICK_MS", "HOLDER", "RunActiveError", "RunHolder", "app"]

#: Default wall-clock milliseconds between engine ticks for dashboard runs.
DEFAULT_TICK_MS = 700


class RunActiveError(RuntimeError):
    """Raised by :meth:`RunHolder.start` when a shift is already running."""


class RunHolder:
    """Owns at most one live shift run: engine, runner thread, and metadata.

    Thread-safety: every engine touch (tick, state, scoring) happens under
    ``self.lock``. The runner sleeps on a per-run :class:`threading.Event` so a
    stop request interrupts even very long tick intervals immediately.
    """

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.engine: ShiftEngine | None = None
        self.thread: threading.Thread | None = None
        self.stop_flag = threading.Event()
        self.run_info: dict[str, Any] | None = None
        self.has_truth: bool = False
        self.error: str | None = None

    @property
    def running(self) -> bool:
        """True while the runner thread is alive (shift in progress)."""
        thread = self.thread
        return thread is not None and thread.is_alive()

    def start(self, scenario: str, backend_spec: str | None, seed: int, tick_ms: int) -> dict:
        """Generate a shift and launch the daemon runner thread.

        Args:
            scenario: A key of :data:`SCENARIOS` (caller validates).
            backend_spec: Spec for :func:`choose_backend`; ``None`` means auto.
            seed: Seed for the simulator, backend, and agent.
            tick_ms: Wall-clock milliseconds between engine ticks.

        Returns:
            The run-info dict (scenario, backend, seed, tick_ms, duration_min).

        Raises:
            RunActiveError: if a shift is already running.
            BackendError: if ``backend_spec`` is unrecognised.
        """
        with self.lock:
            if self.thread is not None and self.thread.is_alive():
                raise RunActiveError("a shift is already running; stop it first")
            script = generate_shift(scenario, seed=seed)
            backend = choose_backend(backend_spec, seed=seed)
            agent = TriageAgent(backend, seed=seed)
            self.engine = ShiftEngine(script, agent)
            self.has_truth = any(t.truth is not None for t in script.tickets)
            self.error = None
            self.run_info = {
                "scenario": scenario,
                "backend": backend.name,
                "seed": seed,
                "tick_ms": tick_ms,
                "duration_min": script.duration_min,
            }
            self.stop_flag = threading.Event()
            self.thread = threading.Thread(
                target=self._run_loop,
                args=(self.engine, self.stop_flag, tick_ms),
                name="firstline-runner",
                daemon=True,
            )
            self.thread.start()
            return dict(self.run_info)

    def _run_loop(self, engine: ShiftEngine, stop_flag: threading.Event, tick_ms: int) -> None:
        """Tick ``engine`` every ``tick_ms`` ms until finished or stopped."""
        delay = max(0, tick_ms) / 1000.0
        while not stop_flag.is_set():
            try:
                with self.lock:
                    if engine.finished:
                        break
                    engine.tick()
                    if engine.finished:
                        break
            except Exception as exc:  # surface engine faults on /api/state
                with self.lock:
                    self.error = f"{type(exc).__name__}: {exc}"
                break
            if stop_flag.wait(delay):
                break

    def stop(self) -> bool:
        """Signal the runner to exit and wait briefly for it; return prior liveness."""
        with self.lock:
            # Snapshot under the lock so a concurrent start() cannot hand us the
            # old thread paired with the NEW run's stop flag.
            thread = self.thread
            flag = self.stop_flag
        was_running = thread is not None and thread.is_alive()
        flag.set()
        if thread is not None:
            thread.join(timeout=5.0)
        return was_running

    def reset(self) -> None:
        """Stop any live run and forget all state. Intended for tests."""
        self.stop()
        with self.lock:
            self.engine = None
            self.thread = None
            self.run_info = None
            self.has_truth = False
            self.error = None

    def snapshot(self) -> dict[str, Any]:
        """JSON-safe dashboard payload: engine state + envelope + live scorecard."""
        with self.lock:
            base: dict[str, Any] = {
                "queue": [],
                "incidents": [],
                "events": [],
                "counters": {},
            }
            engine = self.engine
            if engine is None:
                base.update(
                    {
                        "running": False,
                        "finished": False,
                        "now": 0,
                        "duration_min": SHIFT_MINUTES,
                        "run": None,
                        "has_truth": False,
                        "scorecard": None,
                        "error": None,
                    }
                )
                return base
            state = engine.state()
            if isinstance(state, dict):
                base.update(state)
            # engine.state() exposes "recent_events"; the dashboard reads "events".
            base["events"] = base.get("recent_events") or []
            run_info = dict(self.run_info) if self.run_info is not None else None
            base["running"] = self.running
            base["finished"] = bool(engine.finished)
            base["now"] = int(engine.now)
            base["duration_min"] = (
                run_info.get("duration_min", SHIFT_MINUTES) if run_info else SHIFT_MINUTES
            )
            base["run"] = run_info
            base["has_truth"] = self.has_truth
            base["scorecard"] = serialize(score_run(engine)) if self.has_truth else None
            base["error"] = self.error
            return base


#: The module-level holder used by the endpoints below.
HOLDER = RunHolder()

app = FastAPI(
    title="firstline",
    description="An AI first line of support: live ops-triage shifts with SLA clocks and evals.",
    version="0.1.0",
)


@app.get("/", response_class=HTMLResponse)
def dashboard() -> HTMLResponse:
    """Serve the self-contained live dashboard page."""
    return HTMLResponse(DASHBOARD_HTML)


@app.get("/api/health")
def health() -> dict[str, str]:
    """Liveness probe plus the backend that auto-selection would currently pick."""
    return {"status": "ok", "backend_auto": choose_backend(None).name}


@app.get("/api/scenarios")
def list_scenarios() -> list[dict[str, object]]:
    """Scenario catalogue for the start form, in registry order."""
    return [
        {
            "name": sc.name,
            "description": sc.description,
            "total_tickets": list(sc.total_tickets),
            "n_incidents": list(sc.n_incidents),
            "arrival": sc.arrival,
        }
        for sc in SCENARIOS.values()
    ]


@app.post("/api/shift/start")
async def start_shift(request: Request) -> dict[str, object]:
    """Start a shift run; 409 if one is already live.

    Body: ``{"scenario": str, "backend"?: str, "seed"?: int, "tick_ms"?: int}``.
    ``backend`` of ``"auto"`` / ``""`` / absent defers to auto-selection.
    """
    try:
        payload = await request.json()
    except Exception:  # empty or malformed body
        payload = None
    if not isinstance(payload, dict):
        raise HTTPException(status_code=400, detail="request body must be a JSON object")

    scenario = payload.get("scenario")
    if not isinstance(scenario, str) or scenario not in SCENARIOS:
        known = ", ".join(sorted(SCENARIOS))
        raise HTTPException(
            status_code=400,
            detail=f"unknown scenario {scenario!r}; expected one of: {known}",
        )

    backend_spec = payload.get("backend")
    if backend_spec is not None and not isinstance(backend_spec, str):
        raise HTTPException(status_code=400, detail="backend must be a string")
    if isinstance(backend_spec, str) and backend_spec.strip().lower() in ("", "auto"):
        backend_spec = None

    try:
        seed = int(payload.get("seed", 0))
        tick_ms = int(payload.get("tick_ms", DEFAULT_TICK_MS))
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail="seed and tick_ms must be integers") from exc
    tick_ms = max(0, tick_ms)

    try:
        run_info = HOLDER.start(scenario, backend_spec, seed, tick_ms)
    except RunActiveError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except (BackendError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"status": "started", "run": run_info}


@app.post("/api/shift/stop")
def stop_shift() -> dict[str, object]:
    """Stop the current run if one is live. Idempotent."""
    was_running = HOLDER.stop()
    return {"status": "stopped", "was_running": was_running}


@app.get("/api/state")
def get_state() -> dict[str, Any]:
    """Live snapshot: engine state, run metadata, and scorecard-so-far when truth exists."""
    return HOLDER.snapshot()


DASHBOARD_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<meta name="color-scheme" content="dark"/>
<title>firstline &mdash; live ops triage</title>
<style>
:root{
  --bg:#0a0f1e; --ink:#e6ecf7; --muted:#8494b0; --faint:#5c6c8c;
  --line:rgba(255,255,255,.08); --line2:rgba(255,255,255,.14);
  --glass:rgba(19,28,54,.55); --card:rgba(9,14,30,.55);
  --ok:#34d399; --warn:#fbbf24; --bad:#f87171;
  --accent:#60a5fa; --violet:#a78bfa; --cyan:#22d3ee;
  --mono:ui-monospace,"Cascadia Code","SF Mono",Menlo,Consolas,"Liberation Mono",monospace;
}
*{box-sizing:border-box;margin:0;padding:0}
html{-webkit-text-size-adjust:100%}
body{
  min-height:100vh;color:var(--ink);
  font:14px/1.45 system-ui,-apple-system,"Segoe UI",Roboto,Inter,sans-serif;
  background:
    radial-gradient(1100px 620px at 85% -10%, rgba(96,165,250,.14), transparent 60%),
    radial-gradient(900px 540px at -10% 110%, rgba(167,139,250,.11), transparent 60%),
    radial-gradient(700px 420px at 50% 120%, rgba(34,211,238,.06), transparent 60%),
    linear-gradient(180deg,#0a0f1e 0%,#0b1226 100%);
  background-attachment:fixed;
  padding:14px clamp(10px,2.2vw,26px) 40px;
}
.mono{font-family:var(--mono);font-variant-numeric:tabular-nums}
.glass{
  background:linear-gradient(180deg,rgba(255,255,255,.05),rgba(255,255,255,.015)),var(--glass);
  -webkit-backdrop-filter:blur(14px) saturate(140%);backdrop-filter:blur(14px) saturate(140%);
  border:1px solid var(--line);border-radius:16px;
  box-shadow:0 12px 34px rgba(2,6,18,.45);
}
/* ---------- top bar ---------- */
.topbar{display:flex;align-items:center;gap:14px;flex-wrap:wrap;padding:6px 4px 14px}
.brand{font-size:1.22rem;font-weight:700;letter-spacing:.04em}
.brand .dot{display:inline-block;width:9px;height:9px;border-radius:50%;background:var(--faint);
  margin-left:8px;vertical-align:middle;transition:background .3s}
body.running .brand .dot{background:var(--ok);box-shadow:0 0 10px rgba(52,211,153,.8);animation:pulse 1.6s infinite}
@keyframes pulse{0%,100%{opacity:1}50%{opacity:.35}}
.badges{display:flex;gap:8px;flex-wrap:wrap}
.badge{font-size:.72rem;letter-spacing:.06em;text-transform:uppercase;color:var(--muted);
  border:1px solid var(--line);border-radius:999px;padding:3px 11px;background:rgba(255,255,255,.03)}
.badge.live{color:var(--ok);border-color:rgba(52,211,153,.45)}
.badge.done{color:var(--accent);border-color:rgba(96,165,250,.4)}
.badge.backend{color:var(--cyan);border-color:rgba(34,211,238,.35)}
.topbar .clock{margin-left:auto;font-size:1.05rem;color:var(--ink);letter-spacing:.03em}
.score-mini{font-size:1.05rem;color:var(--ok);min-width:3.2em;text-align:right}
/* ---------- controls ---------- */
.controls{display:flex;align-items:flex-end;gap:12px;flex-wrap:wrap;padding:12px 14px;margin-bottom:14px}
.controls label{display:flex;flex-direction:column;gap:4px;font-size:.7rem;letter-spacing:.08em;
  text-transform:uppercase;color:var(--muted)}
.controls select,.controls input{
  background:rgba(8,13,28,.75);border:1px solid var(--line2);border-radius:10px;color:var(--ink);
  padding:7px 10px;font:inherit;min-width:9.5em;outline:none}
.controls input#seed{min-width:5.5em;width:6.5em;font-family:var(--mono)}
.controls select:focus,.controls input:focus{border-color:var(--accent);box-shadow:0 0 0 2px rgba(96,165,250,.2)}
.btn{border-radius:10px;padding:8px 18px;font:inherit;font-weight:600;cursor:pointer;transition:filter .15s}
.btn:hover{filter:brightness(1.25)}
.btn-start{background:rgba(52,211,153,.16);border:1px solid rgba(52,211,153,.5);color:#6ee7b7}
.btn-stop{background:rgba(248,113,113,.12);border:1px solid rgba(248,113,113,.45);color:#fca5a5}
.msg{font-size:.8rem;color:var(--muted);padding-bottom:6px}
.msg.err{color:var(--bad)}
/* ---------- scorecard strip ---------- */
.scorestrip{display:flex;gap:12px;flex-wrap:wrap;margin-bottom:14px}
.tile{flex:1 1 122px;min-width:118px;padding:10px 14px;border-radius:14px}
.tile .lbl{font-size:.66rem;letter-spacing:.09em;text-transform:uppercase;color:var(--muted)}
.tile .val{font-family:var(--mono);font-variant-numeric:tabular-nums;font-size:1.45rem;margin-top:2px}
.tile .val.ok{color:var(--ok)} .tile .val.warn{color:var(--warn)} .tile .val.bad{color:var(--bad)}
.tile .sub{font-size:.68rem;color:var(--faint);font-family:var(--mono)}
.tile.dial-tile{display:flex;align-items:center;gap:14px;flex:0 0 auto}
.dial{width:84px;height:84px;border-radius:50%;display:grid;place-items:center;
  background:conic-gradient(var(--dial-c,var(--ok)) calc(var(--dial-v,0)*1%),rgba(255,255,255,.07) 0)}
.dial-in{width:62px;height:62px;border-radius:50%;background:#0b1126;display:grid;place-items:center;
  border:1px solid var(--line)}
.dial-in span{font-family:var(--mono);font-size:1.15rem;font-weight:700}
/* ---------- layout ---------- */
.layout{display:grid;grid-template-columns:minmax(0,1fr) 350px;gap:14px;align-items:start}
.board{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px}
.col{padding:10px 10px 6px;border-radius:14px;min-height:180px}
.col-head{display:flex;align-items:baseline;justify-content:space-between;padding:2px 4px 10px}
.col-head .pl{font-weight:700;letter-spacing:.05em}
.col-head .cnt{font-family:var(--mono);font-size:.78rem;color:var(--muted)}
.col.p0{border-top:2px solid rgba(248,113,113,.75);
  background:linear-gradient(180deg,rgba(248,113,113,.07),rgba(255,255,255,.012) 42%),var(--glass)}
.col.p0 .pl{color:var(--bad);text-shadow:0 0 14px rgba(248,113,113,.5)}
.col.p1{border-top:2px solid rgba(251,191,36,.65)} .col.p1 .pl{color:var(--warn)}
.col.p2{border-top:2px solid rgba(96,165,250,.6)} .col.p2 .pl{color:var(--accent)}
.col.p3{border-top:2px solid rgba(132,148,176,.5)} .col.p3 .pl{color:var(--muted)}
/* ---------- ticket cards ---------- */
.tcard{background:var(--card);border:1px solid var(--line);border-radius:12px;
  padding:8px 10px;margin-bottom:8px;transition:opacity .25s,border-color .25s}
.tcard.done{opacity:.5}
.tcard.breached{border-color:rgba(248,113,113,.6);
  box-shadow:0 0 0 1px rgba(248,113,113,.25),0 0 18px rgba(248,113,113,.14)}
.trow{display:flex;align-items:center;gap:6px;flex-wrap:wrap}
.tid{font-size:.74rem;color:var(--cyan)}
.ttitle{font-size:.8rem;margin:5px 0 4px;color:var(--ink);overflow-wrap:anywhere}
.tmeta{justify-content:space-between}
.chip{font-size:.66rem;padding:1px 8px;border-radius:999px;border:1px solid var(--line);
  color:var(--muted);background:rgba(255,255,255,.04);white-space:nowrap}
.chip.svc{color:var(--violet);border-color:rgba(167,139,250,.35)}
.chip.rc{color:var(--accent);border-color:rgba(96,165,250,.3)}
.chip.untri{color:var(--faint);border-style:dashed}
.chip.sla{margin-left:auto;font-family:var(--mono);font-variant-numeric:tabular-nums}
.chip.sla.ok{color:var(--ok);border-color:rgba(52,211,153,.4)}
.chip.sla.warn{color:var(--warn);border-color:rgba(251,191,36,.45)}
.chip.sla.bad{color:var(--bad);border-color:rgba(248,113,113,.55);animation:pulse 1.2s infinite}
.tstat{font-size:.66rem;letter-spacing:.05em;text-transform:uppercase;color:var(--faint)}
.tstat.st-resolved{color:var(--ok)} .tstat.st-escalated{color:var(--violet)}
.tstat.st-triaged{color:var(--accent)}
.board-empty{grid-column:1/-1;text-align:center;color:var(--faint);padding:34px 10px;font-size:.85rem}
/* ---------- side panels ---------- */
.side{display:flex;flex-direction:column;gap:14px;min-width:0}
.panel{padding:12px 14px}
.panel h2{font-size:.72rem;letter-spacing:.12em;text-transform:uppercase;color:var(--muted);
  padding-bottom:8px;border-bottom:1px solid var(--line);margin-bottom:8px}
.inc{border:1px solid var(--line);border-radius:12px;background:var(--card);margin-bottom:8px;padding:6px 10px}
.inc summary{cursor:pointer;display:flex;align-items:center;gap:8px;flex-wrap:wrap;list-style:none}
.inc summary::-webkit-details-marker{display:none}
.inc summary::before{content:"\\25B8";color:var(--faint);font-size:.7rem;transition:transform .15s}
.inc[open] summary::before{transform:rotate(90deg)}
.inc-id{color:var(--warn);font-size:.78rem}
.inc-rc{font-size:.8rem;color:var(--ink)}
.inc-state{margin-left:auto;font-size:.66rem;text-transform:uppercase;letter-spacing:.06em;color:var(--warn)}
.inc.inc-done .inc-state{color:var(--ok)}
.rca{white-space:pre-wrap;font-size:.74rem;color:var(--muted);border-left:2px solid var(--line2);
  margin:8px 0 6px;padding:2px 0 2px 10px;overflow-wrap:anywhere}
.inc-tickets{font-size:.68rem;color:var(--faint);overflow-wrap:anywhere;padding-bottom:4px}
.feed-list{max-height:420px;overflow-y:auto;overflow-x:hidden}
.ev{display:flex;gap:8px;align-items:baseline;font-size:.75rem;padding:3px 8px;margin:3px 0;
  border-left:3px solid var(--line);border-radius:0 8px 8px 0;background:rgba(255,255,255,.02)}
.ev .ev-min{color:var(--faint);font-size:.7rem;flex:0 0 3.4em}
.ev .ev-kind{color:var(--muted);font-size:.68rem;letter-spacing:.04em;flex:0 0 auto}
.ev .ev-txt{color:var(--ink);opacity:.85;overflow-wrap:anywhere;min-width:0}
.ev.k-ticket_created{border-left-color:var(--accent)}
.ev.k-triaged{border-left-color:var(--cyan)}
.ev.k-resolved{border-left-color:var(--ok)}
.ev.k-escalated{border-left-color:var(--violet)}
.ev.k-clustered{border-left-color:#818cf8}
.ev.k-sla_warning{border-left-color:var(--warn)}
.ev.k-sla_breach{border-left-color:var(--bad)}
.ev.k-rca_written{border-left-color:#2dd4bf}
.ev.k-shift_start,.ev.k-shift_end{border-left-color:var(--line2)}
.ev.k-backend_note{border-left-color:var(--faint)}
.side-empty{color:var(--faint);font-size:.78rem;padding:6px 2px}
/* ---------- responsive ---------- */
@media (max-width:1120px){
  .layout{grid-template-columns:1fr}
  .board{grid-template-columns:repeat(2,minmax(0,1fr))}
  .side{display:grid;grid-template-columns:1fr 1fr;align-items:start}
}
@media (max-width:760px){
  .board{grid-template-columns:1fr}
  .side{grid-template-columns:1fr}
  .topbar .clock{margin-left:0;flex-basis:100%}
}
@media (max-width:430px){
  body{padding:10px 8px 30px}
  .controls{gap:8px}
  .controls label{flex:1 1 100%}
  .controls select,.controls input{width:100%}
  .btn{flex:1 1 44%}
  .tile{flex:1 1 46%}
}
</style>
</head>
<body>
<header class="topbar">
  <div class="brand">firstline<span class="dot"></span></div>
  <div class="badges">
    <span id="badge-scenario" class="badge">idle</span>
    <span id="badge-backend" class="badge backend">auto</span>
    <span id="badge-status" class="badge">standby</span>
  </div>
  <div class="clock mono" id="clock">--:-- / shift 480m</div>
  <div class="score-mini mono" id="score-mini">&ndash;</div>
</header>

<section class="controls glass">
  <label>scenario <select id="scenario"></select></label>
  <label>backend <input id="backend" value="auto" spellcheck="false"/></label>
  <label>seed <input id="seed" type="number" value="0" step="1"/></label>
  <button id="btn-start" class="btn btn-start">Start shift</button>
  <button id="btn-stop" class="btn btn-stop">Stop</button>
  <span id="msg" class="msg"></span>
</section>

<section id="scorestrip" class="scorestrip"></section>

<main class="layout">
  <section class="board" id="board">
    <div class="col glass p0"><div class="col-head"><span class="pl">P0 &middot; critical</span><span class="cnt" id="count-P0">0</span></div><div id="cards-P0"></div></div>
    <div class="col glass p1"><div class="col-head"><span class="pl">P1 &middot; high</span><span class="cnt" id="count-P1">0</span></div><div id="cards-P1"></div></div>
    <div class="col glass p2"><div class="col-head"><span class="pl">P2 &middot; normal</span><span class="cnt" id="count-P2">0</span></div><div id="cards-P2"></div></div>
    <div class="col glass p3"><div class="col-head"><span class="pl">P3 &middot; low</span><span class="cnt" id="count-P3">0</span></div><div id="cards-P3"></div></div>
  </section>
  <aside class="side">
    <section class="panel glass"><h2>Incidents</h2><div id="incidents"><div class="side-empty">No incidents yet.</div></div></section>
    <section class="panel glass"><h2>Event feed</h2><div class="feed-list" id="events"><div class="side-empty">Waiting for a shift&hellip;</div></div></section>
  </aside>
</main>

<script>
"use strict";
var $ = function(id){ return document.getElementById(id); };
function esc(s){
  return String(s === undefined || s === null ? "" : s).replace(/[&<>"']/g, function(c){
    return {"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c];
  });
}
var PRIOS = ["P0","P1","P2","P3"];
var SEV2P = {sev1:"P0", sev2:"P1", sev3:"P2", sev4:"P3"};
var autoBackend = "auto";

function pad2(n){ return (n < 10 ? "0" : "") + n; }
function fmtClock(min, dur){
  var t = (9 * 60 + (min || 0)) % (24 * 60);   /* shift starts at a nominal 09:00 */
  return pad2(Math.floor(t / 60)) + ":" + pad2(t % 60) + " / shift " + (dur || 480) + "m";
}
function asList(x){
  if (Array.isArray(x)) return x;
  if (x && typeof x === "object") return Object.values(x);
  return [];
}
function normItem(it){
  \\* engine._item_view() returns FLAT rows: id/title/service/status/root_cause/priority/... */
  it = it || {};
  var status = String(it.status || "new").toLowerCase();
  var decided = it.root_cause !== null && it.root_cause !== undefined && it.root_cause !== "";
  var prio = it.priority ? String(it.priority) : (SEV2P[String(it.reported_severity || "").toLowerCase()] || "P2");
  if (PRIOS.indexOf(prio) < 0) prio = "P2";
  return {
    id: it.id || "?", title: it.title || "", service: it.service || "",
    status: status, prio: prio, decided: decided,
    root: decided ? String(it.root_cause) : "",
    deadline: (it.sla_deadline_min !== undefined) ? it.sla_deadline_min : null,
    breached: !!it.sla_breached,
    done: status === "resolved" || status === "escalated"
  };
}
function slaChip(it, now){
  if (it.status === "resolved") return '<span class="chip sla ok">&#10003; res</span>';
  if (it.status === "escalated") return '<span class="chip sla ok">&#9650; esc</span>';
  if (it.deadline === null || it.deadline === undefined) return '<span class="chip sla">&ndash;</span>';
  var rem = it.deadline - now;
  if (rem < 0) return '<span class="chip sla bad">' + (-rem) + 'm over</span>';
  var cls = rem <= 15 ? "warn" : "ok";
  return '<span class="chip sla ' + cls + '">' + rem + 'm</span>';
}
function ticketCard(it, now){
  var cls = "tcard" + (it.done ? " done" : "") + (it.breached && !it.done ? " breached" : "");
  var meta = it.decided
    ? '<span class="chip rc">' + esc(it.root) + '</span>'
    : '<span class="chip untri">untriaged</span>';
  return '<div class="' + cls + '">' +
    '<div class="trow"><span class="tid mono">' + esc(it.id) + '</span>' +
    '<span class="chip svc">' + esc(it.service) + '</span>' + slaChip(it, now) + '</div>' +
    '<div class="ttitle">' + esc(it.title) + '</div>' +
    '<div class="trow tmeta">' + meta +
    '<span class="tstat st-' + esc(it.status) + '">' + esc(it.status) + '</span></div></div>';
}
function renderBoard(items, now){
  var byP = {P0:[], P1:[], P2:[], P3:[]};
  items.forEach(function(it){ byP[it.prio].push(it); });
  PRIOS.forEach(function(p){
    var arr = byP[p];
    arr.sort(function(a, b){
      if (a.done !== b.done) return a.done ? 1 : -1;
      var da = a.deadline === null ? 1e9 : a.deadline, db = b.deadline === null ? 1e9 : b.deadline;
      if (da !== db) return da - db;
      return a.id < b.id ? -1 : 1;
    });
    $("count-" + p).textContent = arr.filter(function(i){ return !i.done; }).length + "/" + arr.length;
    $("cards-" + p).innerHTML = arr.map(function(it){ return ticketCard(it, now); }).join("");
  });
}
function compactData(d){
  if (!d || typeof d !== "object") return "";
  var favored = ["ticket_id","id","incident_id","root_cause","priority","backend","note","title"];
  var parts = [];
  favored.forEach(function(k){
    if (parts.length < 4 && d[k] !== undefined && typeof d[k] !== "object"){
      parts.push((k === "ticket_id" || k === "id" || k === "incident_id") ? String(d[k]) : k + "=" + d[k]);
    }
  });
  if (!parts.length){
    Object.keys(d).forEach(function(k){
      if (parts.length < 3 && typeof d[k] !== "object") parts.push(k + "=" + d[k]);
    });
  }
  return parts.join("  ");
}
function renderEvents(events){
  var el = $("events");
  if (!events.length){ el.innerHTML = '<div class="side-empty">Waiting for a shift&hellip;</div>'; return; }
  var sorted = events.slice().sort(function(a, b){ return (b.seq || 0) - (a.seq || 0); }).slice(0, 80);
  el.innerHTML = sorted.map(function(ev){
    var kind = String(ev.kind || "event");
    var at = (ev.at_min === undefined || ev.at_min === null) ? "?" : String(ev.at_min).padStart(3, "0");
    return '<div class="ev k-' + esc(kind) + '">' +
      '<span class="ev-min mono">t+' + at + '</span>' +
      '<span class="ev-kind">' + esc(kind) + '</span>' +
      '<span class="ev-txt mono">' + esc(compactData(ev.data)) + '</span></div>';
  }).join("");
}
function renderIncidents(incs){
  var el = $("incidents");
  if (!incs.length){ el.innerHTML = '<div class="side-empty">No incidents yet.</div>'; return; }
  el.innerHTML = incs.map(function(inc){
    var ids = asList(inc.ticket_ids);
    var done = inc.resolved_min !== null && inc.resolved_min !== undefined;
    return '<details class="inc' + (done ? " inc-done" : "") + '">' +
      '<summary><span class="inc-id mono">' + esc(inc.id) + '</span>' +
      '<span class="inc-rc">' + esc(inc.root_cause) + '</span>' +
      '<span class="chip">' + ids.length + ' tickets</span>' +
      '<span class="inc-state">' + (done ? "resolved" : "open") + '</span></summary>' +
      '<div class="rca">' + esc(inc.rca || "RCA pending\\u2026") + '</div>' +
      '<div class="inc-tickets mono">' + esc(ids.join("  ")) + '</div></details>';
  }).join("");
}
function tile(lbl, val, cls, sub){
  return '<div class="tile glass"><div class="lbl">' + lbl + '</div>' +
    '<div class="val ' + (cls || "") + '">' + val + '</div>' +
    (sub ? '<div class="sub">' + sub + '</div>' : '') + '</div>';
}
function renderScore(sc, items){
  var el = $("scorestrip");
  var breaches = items.filter(function(i){ return i.breached; }).length;
  if (!sc){
    $("score-mini").textContent = "\\u2013";
    el.innerHTML =
      '<div class="tile glass dial-tile"><div class="dial" style="--dial-v:0"><div class="dial-in"><span>\\u2013</span></div></div>' +
      '<div><div class="lbl">composite score</div><div class="sub">start a shift</div></div></div>' +
      tile("triage acc", "\\u2013") + tile("missed P0", "\\u2013") +
      tile("escalation P", "\\u2013") + tile("escalation R", "\\u2013") + tile("SLA breaches", "\\u2013");
    return;
  }
  var pct = function(v){ return (100 * v).toFixed(0) + "%"; };
  var score = sc.score || 0;
  var scol = score >= 80 ? "var(--ok)" : (score >= 55 ? "var(--warn)" : "var(--bad)");
  $("score-mini").textContent = score.toFixed(1);
  $("score-mini").style.color = scol;
  el.innerHTML =
    '<div class="tile glass dial-tile">' +
    '<div class="dial" style="--dial-v:' + score.toFixed(1) + ';--dial-c:' + scol + '">' +
    '<div class="dial-in"><span style="color:' + scol + '">' + score.toFixed(0) + '</span></div></div>' +
    '<div><div class="lbl">composite score</div><div class="sub">' + esc(sc.tickets) + ' tickets scored</div></div></div>' +
    tile("triage acc", pct(sc.triage_accuracy), sc.triage_accuracy >= 0.7 ? "ok" : "warn") +
    tile("missed P0", sc.missed_p0, sc.missed_p0 > 0 ? "bad" : "ok") +
    tile("escalation P", pct(sc.escalation_precision), sc.escalation_precision >= 0.7 ? "ok" : "warn") +
    tile("escalation R", pct(sc.escalation_recall), sc.escalation_recall >= 0.7 ? "ok" : "warn") +
    tile("SLA breaches", breaches, breaches > 0 ? "bad" : "ok", pct(sc.sla_breach_rate) + " of queue") +
    tile("resolved", pct(sc.resolved_rate), "ok");
}
function render(st){
  var running = !!st.running;
  document.body.classList.toggle("running", running);
  $("clock").textContent = fmtClock(st.now, st.duration_min);
  var run = st.run || null;
  $("badge-scenario").textContent = run ? run.scenario : "idle";
  $("badge-backend").textContent = run ? run.backend : autoBackend;
  var status = $("badge-status");
  status.textContent = running ? "live" : (st.finished ? "finished" : "standby");
  status.className = "badge" + (running ? " live" : (st.finished ? " done" : ""));
  var items = asList(st.queue || st.items).map(normItem);
  renderBoard(items, st.now || 0);
  var board = $("board");
  var empty = document.getElementById("board-empty");
  if (!items.length && !empty){
    board.insertAdjacentHTML("beforeend",
      '<div class="board-empty" id="board-empty">No shift running \\u2014 pick a scenario and press Start.</div>');
  } else if (items.length && empty){ empty.remove(); }
  renderIncidents(asList(st.incidents));
  renderEvents(asList(st.events || st.recent_events || st.event_log));
  renderScore(st.scorecard || null, items);
  if (st.error) showMsg("engine error: " + st.error, true);
}
function showMsg(text, isErr){
  var m = $("msg");
  m.textContent = text || "";
  m.className = "msg" + (isErr ? " err" : "");
}
async function poll(){
  try {
    var r = await fetch("/api/state");
    render(await r.json());
  } catch (e) { /* server restarting; keep last frame */ }
}
async function loadScenarios(){
  try {
    var r = await fetch("/api/scenarios");
    var list = await r.json();
    $("scenario").innerHTML = list.map(function(sc){
      return '<option value="' + esc(sc.name) + '" title="' + esc(sc.description) + '">' + esc(sc.name) + '</option>';
    }).join("");
  } catch (e) { showMsg("could not load scenarios", true); }
}
async function loadHealth(){
  try {
    var r = await fetch("/api/health");
    var h = await r.json();
    autoBackend = h.backend_auto || "auto";
    $("badge-backend").textContent = autoBackend;
  } catch (e) { /* non-fatal */ }
}
async function startShift(){
  showMsg("starting\\u2026");
  var body = {
    scenario: $("scenario").value,
    backend: $("backend").value || "auto",
    seed: parseInt($("seed").value, 10) || 0
  };
  try {
    var r = await fetch("/api/shift/start", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify(body)
    });
    var j = await r.json().catch(function(){ return {}; });
    if (!r.ok) showMsg(j.detail || ("start failed (" + r.status + ")"), true);
    else showMsg("shift started: " + body.scenario + " @ seed " + body.seed);
  } catch (e) { showMsg("start failed: " + e, true); }
  poll();
}
async function stopShift(){
  try { await fetch("/api/shift/stop", {method: "POST"}); showMsg("shift stopped"); }
  catch (e) { showMsg("stop failed: " + e, true); }
  poll();
}
$("btn-start").addEventListener("click", startShift);
$("btn-stop").addEventListener("click", stopShift);
loadScenarios(); loadHealth(); poll();
setInterval(poll, 800);
</script>
</body>
</html>
"""
