"""Tests for the firstline CLI (``firstline.cli.main``).

Everything runs offline against the deterministic ``rules`` backend. ``serve``
and ``demo`` are exercised with a fake ``uvicorn`` module injected into
``sys.modules`` so no server ever starts and uvicorn/fastapi are never needed.
"""
from __future__ import annotations

import json
import sys
import threading
import types
import webbrowser

import pytest

from firstline.cli import build_parser, main

# ---------------------------------------------------------------------------
# fixtures and helpers
# ---------------------------------------------------------------------------

CSV_TEXT = """id,title,body,service,severity
101,Payments timing out,Customers report payment gateway timeout and cards declined,payments,sev1
102,DNS lookup failures,NXDOMAIN errors trying to resolve the search host,search-api,sev2
103,Disk almost full,no space left on device on the reporting node,reporting,sev3
"""


@pytest.fixture()
def tickets_csv(tmp_path):
    """A small, well-formed ticket CSV on disk."""
    path = tmp_path / "tickets.csv"
    path.write_text(CSV_TEXT, encoding="utf-8")
    return path


@pytest.fixture()
def fake_uvicorn(monkeypatch):
    """Inject a fake ``uvicorn`` module and a fake ``firstline.app`` module.

    Returns the dict that records the ``uvicorn.run`` call.
    """
    calls: dict[str, object] = {}
    mod = types.ModuleType("uvicorn")

    def run(app, host="127.0.0.1", port=8000, **kwargs):
        calls["app"] = app
        calls["host"] = host
        calls["port"] = port

    mod.run = run
    monkeypatch.setitem(sys.modules, "uvicorn", mod)

    app_mod = types.ModuleType("firstline.app")
    app_mod.app = object()
    monkeypatch.setitem(sys.modules, "firstline.app", app_mod)
    return calls


class FakeTimer:
    """Stand-in for ``threading.Timer`` that never fires."""

    instances: list[FakeTimer] = []

    def __init__(self, interval, function, args=()):
        self.interval = interval
        self.function = function
        self.args = tuple(args)
        self.daemon = False
        self.started = False
        self.cancelled = False
        FakeTimer.instances.append(self)

    def start(self):
        self.started = True

    def cancel(self):
        self.cancelled = True


# ---------------------------------------------------------------------------
# parser structure and defaults
# ---------------------------------------------------------------------------


def test_parser_prog_name():
    assert build_parser().prog == "firstline"


def test_run_defaults():
    args = build_parser().parse_args(["run"])
    assert args.scenario == "mixed_shift"
    assert args.backend == "rules"
    assert args.seed == 0
    assert args.json is None


def test_eval_defaults():
    args = build_parser().parse_args(["eval"])
    assert args.scenarios == "all"
    assert args.backends == "rules"
    assert args.seed == 0
    assert args.markdown is None


def test_import_defaults():
    args = build_parser().parse_args(["import", "x.csv"])
    assert args.path == "x.csv"
    assert args.backend == "rules"
    assert args.json is None


def test_serve_defaults_parsed():
    args = build_parser().parse_args(["serve"])
    assert args.port == 8000
    assert args.host == "127.0.0.1"


def test_demo_defaults_parsed():
    args = build_parser().parse_args(["demo"])
    assert args.port == 8000


# ---------------------------------------------------------------------------
# help and argparse error paths
# ---------------------------------------------------------------------------


def test_top_level_help_lists_subcommands(capsys):
    rc = main(["--help"])
    out = capsys.readouterr().out
    assert rc == 0
    for cmd in ("serve", "demo", "run", "eval", "import", "list"):
        assert cmd in out


@pytest.mark.parametrize("cmd", ["serve", "demo", "run", "eval", "import", "list"])
def test_subcommand_help_returns_zero(cmd, capsys):
    rc = main([cmd, "--help"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "usage" in out.lower()


def test_run_help_mentions_options(capsys):
    rc = main(["run", "--help"])
    out = capsys.readouterr().out
    assert rc == 0
    for opt in ("--scenario", "--backend", "--seed", "--json"):
        assert opt in out


def test_eval_help_mentions_options(capsys):
    rc = main(["eval", "--help"])
    out = capsys.readouterr().out
    assert rc == 0
    for opt in ("--scenarios", "--backends", "--seed", "--markdown"):
        assert opt in out


def test_no_arguments_exits_2(capsys):
    rc = main([])
    captured = capsys.readouterr()
    assert rc == 2
    assert captured.err.strip()


def test_unknown_subcommand_exits_2(capsys):
    rc = main(["frobnicate"])
    captured = capsys.readouterr()
    assert rc == 2
    assert captured.err.strip()


# ---------------------------------------------------------------------------
# run
# ---------------------------------------------------------------------------


def test_run_prints_score_line_and_returns_zero(capsys):
    rc = main(["run", "--scenario", "calm_tuesday", "--backend", "rules", "--seed", "1"])
    captured = capsys.readouterr()
    assert rc == 0
    assert "score" in captured.out.lower()
    lines = [ln for ln in captured.out.splitlines() if ln.strip()]
    assert len(lines) >= 5  # a scorecard is more than a couple of rows
    assert captured.err == ""


def test_run_output_is_deterministic(capsys):
    argv = ["run", "--scenario", "calm_tuesday", "--backend", "rules", "--seed", "1"]
    assert main(argv) == 0
    first = capsys.readouterr().out
    assert main(argv) == 0
    second = capsys.readouterr().out
    assert first == second


def test_run_unknown_scenario_exits_2(capsys):
    rc = main(["run", "--scenario", "not_a_scenario"])
    captured = capsys.readouterr()
    assert rc == 2
    assert "not_a_scenario" in captured.err
    assert captured.out == ""


def test_run_json_dump_has_events_and_scorecard(tmp_path, capsys):
    out_path = tmp_path / "dump.json"
    rc = main(
        [
            "run",
            "--scenario",
            "calm_tuesday",
            "--backend",
            "rules",
            "--seed",
            "1",
            "--json",
            str(out_path),
        ]
    )
    capsys.readouterr()
    assert rc == 0
    payload = json.loads(out_path.read_text(encoding="utf-8"))
    assert set(payload) == {"events", "scorecard"}
    assert isinstance(payload["events"], list)
    assert payload["events"]
    event = payload["events"][0]
    assert {"seq", "at_min", "kind", "data"} <= set(event)
    kinds = {e["kind"] for e in payload["events"]}
    assert "ticket_created" in kinds
    assert isinstance(payload["scorecard"], dict)
    assert "score" in payload["scorecard"]
    assert payload["scorecard"]["scenario"] == "calm_tuesday"


# ---------------------------------------------------------------------------
# eval
# ---------------------------------------------------------------------------


def test_eval_prints_markdown_table(capsys):
    rc = main(["eval", "--scenarios", "calm_tuesday", "--backends", "rules", "--seed", "1"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "|" in out
    assert "calm_tuesday" in out


def test_eval_writes_markdown_file(tmp_path, capsys):
    md_path = tmp_path / "matrix.md"
    rc = main(
        [
            "eval",
            "--scenarios",
            "calm_tuesday",
            "--backends",
            "rules",
            "--seed",
            "1",
            "--markdown",
            str(md_path),
        ]
    )
    out = capsys.readouterr().out
    assert rc == 0
    assert md_path.is_file()
    content = md_path.read_text(encoding="utf-8")
    # a markdown table header row carries pipes between column names
    assert any(line.count("|") >= 2 for line in content.splitlines())
    assert "calm_tuesday" in content
    # the file holds exactly what was printed
    assert content.strip() == out.strip()


def test_eval_multiple_scenarios_csv_list(capsys):
    rc = main(["eval", "--scenarios", "calm_tuesday,fog", "--backends", "rules", "--seed", "2"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "calm_tuesday" in out
    assert "fog" in out


def test_eval_unknown_scenario_exits_2(capsys):
    rc = main(["eval", "--scenarios", "calm_tuesday,nope"])
    captured = capsys.readouterr()
    assert rc == 2
    assert "nope" in captured.err
    assert captured.out == ""


def test_eval_empty_scenarios_exits_2(capsys):
    rc = main(["eval", "--scenarios", ","])
    captured = capsys.readouterr()
    assert rc == 2
    assert "scenario" in captured.err.lower()


def test_eval_empty_backends_exits_2(capsys):
    rc = main(["eval", "--scenarios", "calm_tuesday", "--backends", " "])
    captured = capsys.readouterr()
    assert rc == 2
    assert "backend" in captured.err.lower()


# ---------------------------------------------------------------------------
# import
# ---------------------------------------------------------------------------


def test_import_prints_decisions_table(tickets_csv, capsys):
    rc = main(["import", str(tickets_csv)])
    out = capsys.readouterr().out
    assert rc == 0
    lines = [ln for ln in out.splitlines() if ln.strip()]
    header = lines[0]
    for col in ("id", "root_cause", "priority", "escalate"):
        assert col in header
    assert set(lines[1]) <= {"-", " "}  # dashed rule under the header
    data_rows = lines[2:]
    assert len(data_rows) == 3  # one row per CSV ticket
    for row in data_rows:
        assert any(f"P{i}" in row for i in range(4))  # a decided priority
    assert "triage_accuracy" not in out  # imports carry no scorecard


def test_import_json_dump(tickets_csv, tmp_path, capsys):
    out_path = tmp_path / "import.json"
    rc = main(["import", str(tickets_csv), "--json", str(out_path)])
    capsys.readouterr()
    assert rc == 0
    payload = json.loads(out_path.read_text(encoding="utf-8"))
    assert set(payload) == {"events", "decisions"}
    assert isinstance(payload["events"], list)
    assert payload["events"]
    assert len(payload["decisions"]) == 3
    for decision in payload["decisions"]:
        assert {"ticket_id", "root_cause", "priority", "escalate"} <= set(decision)


def test_import_missing_file_exits_2(tmp_path, capsys):
    rc = main(["import", str(tmp_path / "nope.csv")])
    captured = capsys.readouterr()
    assert rc == 2
    assert captured.err.strip()
    assert captured.out == ""


# ---------------------------------------------------------------------------
# list
# ---------------------------------------------------------------------------


def test_list_scenarios(capsys):
    rc = main(["list", "scenarios"])
    out = capsys.readouterr().out
    assert rc == 0
    for name in ("calm_tuesday", "surge", "cascade", "fog", "mixed_shift"):
        assert name in out


def test_list_backends(capsys):
    rc = main(["list", "backends"])
    out = capsys.readouterr().out
    assert rc == 0
    for spec in ("rules", "mock", "ollama", "groq"):
        assert spec in out


def test_list_archetypes(capsys):
    rc = main(["list", "archetypes"])
    out = capsys.readouterr().out
    assert rc == 0
    for name in ("security_breach", "password_reset_noise", "bad_deploy"):
        assert name in out
    assert "P0" in out


def test_list_archetypes_marks_escalation(capsys):
    rc = main(["list", "archetypes"])
    out = capsys.readouterr().out
    assert rc == 0
    breach_line = next(ln for ln in out.splitlines() if "security_breach" in ln)
    assert "escalate" in breach_line


def test_list_invalid_choice_exits_2(capsys):
    rc = main(["list", "bogus"])
    captured = capsys.readouterr()
    assert rc == 2
    assert captured.err.strip()


# ---------------------------------------------------------------------------
# serve / demo (fake uvicorn; nothing binds a port)
# ---------------------------------------------------------------------------


def test_serve_uses_defaults(fake_uvicorn):
    assert main(["serve"]) == 0
    assert fake_uvicorn["host"] == "127.0.0.1"
    assert fake_uvicorn["port"] == 8000


def test_serve_custom_host_and_port(fake_uvicorn):
    assert main(["serve", "--port", "1234", "--host", "0.0.0.0"]) == 0
    assert fake_uvicorn["host"] == "0.0.0.0"
    assert fake_uvicorn["port"] == 1234


def test_demo_schedules_browser_and_serves(fake_uvicorn, monkeypatch):
    FakeTimer.instances.clear()
    monkeypatch.setattr(threading, "Timer", FakeTimer)
    rc = main(["demo", "--port", "4321"])
    assert rc == 0
    assert fake_uvicorn["host"] == "127.0.0.1"
    assert fake_uvicorn["port"] == 4321
    (timer,) = FakeTimer.instances
    assert timer.started
    assert timer.daemon
    assert timer.interval == pytest.approx(1.0)
    assert timer.function is webbrowser.open
    assert timer.args == ("http://127.0.0.1:4321/",)
    assert timer.cancelled  # cancelled once the (fake) server returns
