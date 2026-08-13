"""Command-line interface for firstline.

``firstline`` exposes six subcommands:

- ``serve``  -- run the live FastAPI dashboard under uvicorn.
- ``demo``   -- serve the dashboard and open a browser tab at it.
- ``run``    -- run one headless seeded shift and print the scorecard.
- ``eval``   -- score a scenario x backend matrix and print a markdown table.
- ``import`` -- triage a real ticket CSV (no ground truth, so no scorecard).
- ``list``   -- show available scenarios, backends, or archetypes.

``main(argv=None) -> int`` is the entry point wired up in ``pyproject.toml``. It
always returns an exit code instead of letting ``SystemExit`` escape, so tests
can call it directly. ``uvicorn`` and the FastAPI app are imported lazily inside
``serve``/``demo`` only, so nothing else ever needs them installed.
"""
from __future__ import annotations

import argparse
import json
import sys

from .agent import TriageAgent
from .archetypes import ARCHETYPES
from .backends import BackendError, choose_backend
from .csvio import load_csv
from .engine import ShiftEngine
from .evals import matrix_markdown, run_matrix, score_run
from .models import ShiftScript, serialize
from .scenarios import SCENARIOS
from .simulator import generate_shift

_PROG = "firstline"

#: Rows for ``firstline list backends`` -- backends are classes, not a registry,
#: so the CLI keeps its own short catalogue of accepted ``--backend`` specs.
_BACKEND_SPECS: tuple[tuple[str, str], ...] = (
    ("rules", "deterministic keyword classifier; offline; the default"),
    ("mock", "canned responses in order; for tests"),
    ("ollama[:MODEL]", "local Ollama server on localhost:11434 (default model: llama3.2)"),
    ("groq[:MODEL]", "Groq cloud API via GROQ_API_KEY (default model: llama-3.1-8b-instant)"),
    ("(auto)", "no spec: FIRSTLINE_BACKEND env, else groq, else ollama, else rules"),
)


def _fail(message: str) -> int:
    """Print an error to stderr and return the conventional usage-error code 2."""
    print(f"{_PROG}: error: {message}", file=sys.stderr)
    return 2


def _print_two_column(rows: list[tuple[str, str]]) -> None:
    """Print ``(label, value)`` rows as an aligned two-column block."""
    if not rows:
        return
    width = max(len(str(label)) for label, _ in rows)
    for label, value in rows:
        print(f"{str(label).ljust(width)}  {value}".rstrip())


def _print_table(headers: tuple[str, ...], rows: list[tuple[str, ...]]) -> None:
    """Print an aligned plain-text table with a dashed rule under the header."""
    widths = [len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(cell))
    print("  ".join(h.ljust(w) for h, w in zip(headers, widths, strict=True)).rstrip())
    print("  ".join("-" * w for w in widths))
    for row in rows:
        print("  ".join(cell.ljust(w) for cell, w in zip(row, widths, strict=True)).rstrip())


def _dump_json(path: str, payload: dict) -> None:
    """Write ``payload`` to ``path`` as pretty UTF-8 JSON with a trailing newline."""
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
        fh.write("\n")


def _run_headless(script: ShiftScript, backend_spec: str, seed: int) -> ShiftEngine:
    """Run one full shift for ``script`` with the given backend spec; return the engine."""
    backend = choose_backend(backend_spec, seed)
    agent = TriageAgent(backend, seed=seed)
    engine = ShiftEngine(script, agent)
    engine.run()
    return engine


def _cmd_serve(args: argparse.Namespace) -> int:
    """Run the FastAPI dashboard under uvicorn (both imported lazily)."""
    import uvicorn

    from .app import app

    uvicorn.run(app, host=args.host, port=args.port)
    return 0


def _cmd_demo(args: argparse.Namespace) -> int:
    """Serve the dashboard and open a browser tab at it after one second."""
    import threading
    import webbrowser

    import uvicorn

    from .app import app

    url = f"http://127.0.0.1:{args.port}/"
    timer = threading.Timer(1.0, webbrowser.open, args=(url,))
    timer.daemon = True
    timer.start()
    try:
        uvicorn.run(app, host="127.0.0.1", port=args.port)
    finally:
        timer.cancel()
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    """Headless seeded shift: print the scorecard, optionally dump events+scorecard JSON."""
    if args.scenario not in SCENARIOS:
        known = ", ".join(sorted(SCENARIOS))
        return _fail(f"unknown scenario {args.scenario!r}; choose from: {known}")
    script = generate_shift(args.scenario, seed=args.seed)
    engine = _run_headless(script, args.backend, args.seed)
    card = score_run(engine)
    _print_two_column(card.rows())
    if args.json:
        _dump_json(args.json, {"events": serialize(engine.events), "scorecard": serialize(card)})
    return 0


def _cmd_eval(args: argparse.Namespace) -> int:
    """Score a scenario x backend matrix; print (and optionally write) markdown."""
    if args.scenarios.strip().lower() == "all":
        names = list(SCENARIOS)
    else:
        names = [s.strip() for s in args.scenarios.split(",") if s.strip()]
        unknown = [s for s in names if s not in SCENARIOS]
        if unknown:
            known = ", ".join(sorted(SCENARIOS))
            return _fail(f"unknown scenario(s) {', '.join(unknown)}; choose from: {known}")
    if not names:
        return _fail("no scenarios given")
    backends = [b.strip() for b in args.backends.split(",") if b.strip()]
    if not backends:
        return _fail("no backends given")
    cards = run_matrix(names, backends, args.seed)
    md = matrix_markdown(cards)
    print(md)
    if args.markdown:
        with open(args.markdown, "w", encoding="utf-8") as fh:
            fh.write(md if md.endswith("\n") else md + "\n")
    return 0


def _cmd_import(args: argparse.Namespace) -> int:
    """Triage a real ticket CSV and print the per-ticket decisions table."""
    try:
        script = load_csv(args.path)
    except OSError as exc:
        return _fail(f"cannot read {args.path}: {exc}")
    except ValueError as exc:
        return _fail(f"bad CSV {args.path}: {exc}")
    engine = _run_headless(script, args.backend, seed=0)
    decisions = [
        item.decision
        for _, item in sorted(engine.items.items())
        if item.decision is not None
    ]
    rows = [
        (d.ticket_id, d.root_cause, d.priority.value, "yes" if d.escalate else "no")
        for d in decisions
    ]
    _print_table(("id", "root_cause", "priority", "escalate"), rows)
    if args.json:
        _dump_json(
            args.json,
            {"events": serialize(engine.events), "decisions": serialize(decisions)},
        )
    return 0


def _cmd_list(args: argparse.Namespace) -> int:
    """List scenarios, backend specs, or archetypes, one per line."""
    if args.what == "scenarios":
        width = max(len(name) for name in SCENARIOS)
        for name in sorted(SCENARIOS):
            print(f"{name.ljust(width)}  {SCENARIOS[name].description}".rstrip())
    elif args.what == "backends":
        width = max(len(spec) for spec, _ in _BACKEND_SPECS)
        for spec, desc in _BACKEND_SPECS:
            print(f"{spec.ljust(width)}  {desc}".rstrip())
    else:  # archetypes
        width = max(len(name) for name in ARCHETYPES)
        for name in sorted(ARCHETYPES):
            arch = ARCHETYPES[name]
            flag = "escalate" if arch.escalation_required else "-"
            print(f"{name.ljust(width)}  {arch.true_priority.value}  {flag}".rstrip())
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Build the ``firstline`` argument parser (exposed for tests and docs)."""
    parser = argparse.ArgumentParser(
        prog=_PROG,
        description=(
            "AI ops-triage agent: seeded shift simulator, triage pipeline with pluggable "
            "LLM backends, self-scoring eval harness, and a live dashboard."
        ),
        epilog="Run 'firstline COMMAND --help' for details on a command.",
    )
    sub = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")

    p = sub.add_parser(
        "serve",
        help="run the live dashboard server",
        description="Run the FastAPI dashboard under uvicorn.",
    )
    p.add_argument("--port", type=int, default=8000, help="TCP port to bind (default: 8000)")
    p.add_argument("--host", default="127.0.0.1", help="interface to bind (default: 127.0.0.1)")
    p.set_defaults(func=_cmd_serve)

    p = sub.add_parser(
        "demo",
        help="serve the dashboard and open a browser tab",
        description="Serve the dashboard on 127.0.0.1 and open a browser tab after one second.",
    )
    p.add_argument("--port", type=int, default=8000, help="TCP port to bind (default: 8000)")
    p.set_defaults(func=_cmd_demo)

    p = sub.add_parser(
        "run",
        help="run one headless shift and print the scorecard",
        description="Run one seeded shift headlessly, score it, and print the scorecard.",
    )
    p.add_argument(
        "--scenario",
        default="mixed_shift",
        help="scenario name; see 'firstline list scenarios' (default: mixed_shift)",
    )
    p.add_argument(
        "--backend",
        default="rules",
        help="backend spec, e.g. rules, mock, ollama:llama3.2, groq (default: rules)",
    )
    p.add_argument("--seed", type=int, default=0, help="random seed (default: 0)")
    p.add_argument(
        "--json",
        metavar="PATH",
        default=None,
        help="also dump the full run as JSON {'events': [...], 'scorecard': {...}} to PATH",
    )
    p.set_defaults(func=_cmd_run)

    p = sub.add_parser(
        "eval",
        help="score a scenario x backend matrix as a markdown table",
        description="Run every (scenario, backend) cell headlessly and print a markdown table.",
    )
    p.add_argument(
        "--scenarios",
        default="all",
        help="'all' or a comma-separated list of scenario names (default: all)",
    )
    p.add_argument(
        "--backends",
        default="rules",
        help="comma-separated backend specs (default: rules)",
    )
    p.add_argument("--seed", type=int, default=0, help="random seed (default: 0)")
    p.add_argument(
        "--markdown",
        metavar="PATH",
        default=None,
        help="also write the markdown table to PATH",
    )
    p.set_defaults(func=_cmd_eval)

    p = sub.add_parser(
        "import",
        help="triage a real ticket CSV (no scorecard)",
        description=(
            "Load a ticket CSV (flexible headers), run the triage agent over it, and print "
            "a decisions table. Imports carry no ground truth, so no scorecard is printed."
        ),
    )
    p.add_argument("path", metavar="PATH", help="CSV file of tickets to triage")
    p.add_argument(
        "--backend",
        default="rules",
        help="backend spec, e.g. rules, ollama:llama3.2 (default: rules)",
    )
    p.add_argument(
        "--json",
        metavar="PATH",
        default=None,
        help="also dump the run as JSON {'events': [...], 'decisions': [...]} to PATH",
    )
    p.set_defaults(func=_cmd_import)

    p = sub.add_parser(
        "list",
        help="list scenarios, backends, or archetypes",
        description="List the available scenarios, backend specs, or ticket archetypes.",
    )
    p.add_argument(
        "what",
        choices=("scenarios", "backends", "archetypes"),
        help="what to list",
    )
    p.set_defaults(func=_cmd_list)

    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point.

    Parses ``argv`` (or ``sys.argv[1:]`` when None), dispatches to the chosen
    subcommand, and returns its exit code. argparse's own exits (``--help``,
    usage errors) are converted into return codes instead of ``SystemExit``.
    """
    parser = build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        if exc.code is None:
            return 0
        if isinstance(exc.code, int):
            return exc.code
        return 2
    try:
        return args.func(args)
    except BackendError as exc:
        # e.g. an unknown --backend spec or an unreachable server: report it the
        # same way as any other usage error instead of a raw traceback.
        return _fail(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
