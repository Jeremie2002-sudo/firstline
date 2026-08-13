"""Tests for firstline.csvio: flexible-header CSV import into a ShiftScript."""
from __future__ import annotations

import logging
from pathlib import Path

import pytest

from firstline.csvio import load_csv
from firstline.models import SHIFT_MINUTES, TICK_MINUTES, Channel, ShiftScript

# ---------------------------------------------------------------- helpers


def write_csv(
    tmp_path: Path, text: str, name: str = "tickets.csv", encoding: str = "utf-8"
) -> str:
    path = tmp_path / name
    path.write_text(text, encoding=encoding)
    return str(path)


BASIC = (
    "id,title,body,service,severity,created\n"
    "T-1,Login fails,Users cannot log in,auth,sev1,2026-01-01T10:00:00\n"
    "T-2,Search slow,Search takes 30s,search-api,sev2,2026-01-01T10:30:00\n"
)


# ---------------------------------------------------------------- basics


class TestBasics:
    def test_returns_csv_import_script(self, tmp_path: Path) -> None:
        script = load_csv(write_csv(tmp_path, BASIC))
        assert isinstance(script, ShiftScript)
        assert script.scenario == "csv-import"
        assert script.seed == 0

    def test_truth_is_none_on_every_ticket(self, tmp_path: Path) -> None:
        script = load_csv(write_csv(tmp_path, BASIC))
        assert len(script.tickets) == 2
        assert all(ticket.truth is None for ticket in script.tickets)

    def test_fields_mapped_through(self, tmp_path: Path) -> None:
        first = load_csv(write_csv(tmp_path, BASIC)).tickets[0]
        assert first.id == "T-1"
        assert first.title == "Login fails"
        assert first.body == "Users cannot log in"
        assert first.service == "auth"
        assert first.reported_severity == "sev1"
        assert first.created_min == 0

    def test_default_channel_is_customer(self, tmp_path: Path) -> None:
        script = load_csv(write_csv(tmp_path, BASIC))
        assert all(ticket.channel is Channel.CUSTOMER for ticket in script.tickets)

    def test_duration_at_least_one_shift(self, tmp_path: Path) -> None:
        assert load_csv(write_csv(tmp_path, BASIC)).duration_min >= SHIFT_MINUTES

    def test_missing_file_raises(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            load_csv(str(tmp_path / "nope.csv"))


# ---------------------------------------------------------------- header mapping


class TestHeaderMapping:
    def test_ticket_id_subject_description_variant(self, tmp_path: Path) -> None:
        text = (
            "Ticket_ID,Subject,Description,Component,Priority,Created_At\n"
            "INC-9,Checkout down,Cart errors on pay,checkout-api,P1,2026-02-02T08:00:00\n"
        )
        ticket = load_csv(write_csv(tmp_path, text)).tickets[0]
        assert ticket.id == "INC-9"
        assert ticket.title == "Checkout down"
        assert ticket.body == "Cart errors on pay"
        assert ticket.service == "checkout-api"
        assert ticket.reported_severity == "sev2"  # P1 -> rank 1 -> sev2
        assert ticket.created_min == 0

    def test_summary_details_timestamp_variant(self, tmp_path: Path) -> None:
        text = (
            "id,summary,details,timestamp\n"
            "A,DB timeouts,Pool exhausted,2026-02-02T08:00:00\n"
            "B,DB timeouts again,Still exhausted,2026-02-02T08:10:00\n"
        )
        script = load_csv(write_csv(tmp_path, text))
        assert [t.title for t in script.tickets] == ["DB timeouts", "DB timeouts again"]
        assert [t.body for t in script.tickets] == ["Pool exhausted", "Still exhausted"]
        assert [t.created_min for t in script.tickets] == [0, 10]

    def test_headers_are_case_insensitive(self, tmp_path: Path) -> None:
        text = "TICKET_ID,SUBJECT,DESCRIPTION\nX-1,Broken,Very broken\n"
        ticket = load_csv(write_csv(tmp_path, text)).tickets[0]
        assert ticket.id == "X-1"
        assert ticket.title == "Broken"
        assert ticket.body == "Very broken"

    def test_missing_service_defaults_unknown(self, tmp_path: Path) -> None:
        text = "id,title,body\n1,Broken,Very broken\n"
        assert load_csv(write_csv(tmp_path, text)).tickets[0].service == "unknown"

    def test_missing_severity_defaults_sev3(self, tmp_path: Path) -> None:
        text = "id,title,body\n1,Broken,Very broken\n"
        assert load_csv(write_csv(tmp_path, text)).tickets[0].reported_severity == "sev3"

    def test_channel_column_is_honoured_when_present(self, tmp_path: Path) -> None:
        text = (
            "id,title,body,channel\n"
            "1,CPU alert,CPU at 99%,monitoring\n"
            "2,Weird one,Odd report,carrier-pigeon\n"
        )
        script = load_csv(write_csv(tmp_path, text))
        assert script.tickets[0].channel is Channel.MONITORING
        assert script.tickets[1].channel is Channel.CUSTOMER  # unknown value -> default


# ---------------------------------------------------------------- severity


class TestSeverity:
    def one(self, tmp_path: Path, header: str, value: str) -> str:
        text = f"id,title,body,{header}\n1,Broken,Very broken,{value}\n"
        return load_csv(write_csv(tmp_path, text)).tickets[0].reported_severity

    def test_sev_strings_pass_through(self, tmp_path: Path) -> None:
        assert self.one(tmp_path, "severity", "sev4") == "sev4"

    def test_sev_strings_case_insensitive(self, tmp_path: Path) -> None:
        assert self.one(tmp_path, "severity", "SEV1") == "sev1"

    def test_bare_digit_in_severity_column_is_literal(self, tmp_path: Path) -> None:
        assert self.one(tmp_path, "severity", "2") == "sev2"

    def test_priority_column_maps_rank_plus_one(self, tmp_path: Path) -> None:
        assert self.one(tmp_path, "priority", "P0") == "sev1"
        assert self.one(tmp_path, "priority", "P3") == "sev4"

    def test_garbage_defaults_sev3(self, tmp_path: Path) -> None:
        assert self.one(tmp_path, "severity", "very bad") == "sev3"

    def test_empty_cell_defaults_sev3(self, tmp_path: Path) -> None:
        assert self.one(tmp_path, "severity", "") == "sev3"

    def test_severity_column_wins_over_priority(self, tmp_path: Path) -> None:
        text = "id,title,body,severity,priority\n1,Broken,Very broken,sev4,P0\n"
        assert load_csv(write_csv(tmp_path, text)).tickets[0].reported_severity == "sev4"


# ---------------------------------------------------------------- timestamps


class TestTimestamps:
    def test_iso_minutes_from_earliest(self, tmp_path: Path) -> None:
        text = (
            "id,title,body,created\n"
            "1,A,aa,2026-03-01T09:00:00\n"
            "2,B,bb,2026-03-01T09:45:00\n"
            "3,C,cc,2026-03-01T11:00:00\n"
        )
        script = load_csv(write_csv(tmp_path, text))
        assert [t.created_min for t in script.tickets] == [0, 45, 120]

    def test_iso_z_suffix_and_utc_offset_agree(self, tmp_path: Path) -> None:
        text = (
            "id,title,body,created\n"
            "1,A,aa,2026-03-01T10:00:00Z\n"
            "2,B,bb,2026-03-01T15:30:00+05:30\n"  # same instant as row 1
            "3,C,cc,2026-03-01T11:00:00Z\n"
        )
        script = load_csv(write_csv(tmp_path, text))
        assert [t.created_min for t in script.tickets] == [0, 0, 60]

    def test_naive_iso_treated_as_utc(self, tmp_path: Path) -> None:
        text = (
            "id,title,body,created\n"
            "1,A,aa,2026-03-01T00:00:00\n"
            "2,B,bb,2026-03-01T01:00:00Z\n"
        )
        script = load_csv(write_csv(tmp_path, text))
        assert [t.created_min for t in script.tickets] == [0, 60]

    def test_epoch_seconds(self, tmp_path: Path) -> None:
        text = (
            "id,title,body,created\n"
            "1,A,aa,1700000000\n"
            "2,B,bb,1700000600\n"
            "3,C,cc,1700003600\n"
        )
        script = load_csv(write_csv(tmp_path, text))
        assert [t.created_min for t in script.tickets] == [0, 10, 60]

    def test_sub_minute_gaps_floor_to_same_minute(self, tmp_path: Path) -> None:
        text = (
            "id,title,body,created\n"
            "1,A,aa,2026-03-01T10:00:00\n"
            "2,B,bb,2026-03-01T10:00:59\n"
        )
        script = load_csv(write_csv(tmp_path, text))
        assert [t.created_min for t in script.tickets] == [0, 0]
        assert [t.id for t in script.tickets] == ["1", "2"]  # tie keeps file order

    def test_missing_created_column_uses_arrival_order_times_five(self, tmp_path: Path) -> None:
        text = "id,title,body\n1,A,aa\n2,B,bb\n3,C,cc\n"
        script = load_csv(write_csv(tmp_path, text))
        assert [t.created_min for t in script.tickets] == [0, 5, 10]

    def test_blank_timestamp_cell_falls_back_to_arrival_order(self, tmp_path: Path) -> None:
        text = (
            "id,title,body,created\n"
            "1,A,aa,2026-03-01T10:00:00\n"
            "2,B,bb,\n"
            "3,C,cc,2026-03-01T10:20:00\n"
        )
        script = load_csv(write_csv(tmp_path, text))
        # row 2 has file index 1 -> 5 minutes; the others offset from earliest stamp
        assert [(t.id, t.created_min) for t in script.tickets] == [("1", 0), ("2", 5), ("3", 20)]

    def test_unparseable_timestamp_treated_as_missing(self, tmp_path: Path) -> None:
        text = "id,title,body,created\n1,A,aa,yesterday-ish\n2,B,bb,not a date\n"
        script = load_csv(write_csv(tmp_path, text))
        assert [t.created_min for t in script.tickets] == [0, 5]


# ---------------------------------------------------------------- row hygiene


class TestRowHygiene:
    def test_empty_and_malformed_rows_skipped_with_counts(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        text = (
            "id,title,body\n"
            "1,Login broken,Cannot login\n"
            "2,,\n"  # no title/body: malformed
            ",,\n"  # entirely empty
            "3,,Payments failing\n"  # body only: kept
        )
        with caplog.at_level(logging.WARNING, logger="firstline.csvio"):
            script = load_csv(write_csv(tmp_path, text))
        assert len(script.tickets) == 2
        assert [t.id for t in script.tickets] == ["1", "3"]
        assert "skipped 2 of 4" in caplog.text

    def test_no_warning_when_nothing_skipped(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        with caplog.at_level(logging.WARNING, logger="firstline.csvio"):
            load_csv(write_csv(tmp_path, BASIC))
        assert caplog.text == ""

    def test_body_only_row_reuses_body_as_title(self, tmp_path: Path) -> None:
        text = "id,title,body\n1,,Payments failing\n"
        ticket = load_csv(write_csv(tmp_path, text)).tickets[0]
        assert ticket.title == "Payments failing"
        assert ticket.body == "Payments failing"

    def test_title_only_row_reuses_title_as_body(self, tmp_path: Path) -> None:
        text = "id,title,body\n1,Payments failing,\n"
        ticket = load_csv(write_csv(tmp_path, text)).tickets[0]
        assert ticket.title == "Payments failing"
        assert ticket.body == "Payments failing"

    def test_short_row_gets_defaults(self, tmp_path: Path) -> None:
        text = "id,title,body,service,severity,created\n1,Broken\n"
        ticket = load_csv(write_csv(tmp_path, text)).tickets[0]
        assert ticket.title == "Broken"
        assert ticket.service == "unknown"
        assert ticket.reported_severity == "sev3"
        assert ticket.created_min == 0

    def test_overlong_row_extra_cells_ignored(self, tmp_path: Path) -> None:
        text = "id,title,body\n1,Broken,Very broken,extra,cells\n"
        script = load_csv(write_csv(tmp_path, text))
        assert len(script.tickets) == 1
        assert script.tickets[0].body == "Very broken"

    def test_values_are_stripped(self, tmp_path: Path) -> None:
        text = "id,title,body\n 1 ,  Broken  ,  Very broken \n"
        ticket = load_csv(write_csv(tmp_path, text)).tickets[0]
        assert ticket.id == "1"
        assert ticket.title == "Broken"
        assert ticket.body == "Very broken"


# ---------------------------------------------------------------- ids and ordering


class TestIdsAndOrdering:
    def test_generated_ids_when_no_id_column(self, tmp_path: Path) -> None:
        text = "title,body\nA,aa\nB,bb\n"
        script = load_csv(write_csv(tmp_path, text))
        assert [t.id for t in script.tickets] == ["CSV-0001", "CSV-0002"]

    def test_blank_id_cell_generates_id(self, tmp_path: Path) -> None:
        text = "id,title,body\nX-1,A,aa\n,B,bb\n"
        script = load_csv(write_csv(tmp_path, text))
        assert [t.id for t in script.tickets] == ["X-1", "CSV-0002"]

    def test_tickets_sorted_by_created_min(self, tmp_path: Path) -> None:
        text = (
            "id,title,body,created\n"
            "late,A,aa,2026-03-01T10:30:00\n"
            "early,B,bb,2026-03-01T10:00:00\n"
            "mid,C,cc,2026-03-01T10:10:00\n"
        )
        script = load_csv(write_csv(tmp_path, text))
        assert [t.id for t in script.tickets] == ["early", "mid", "late"]
        assert [t.created_min for t in script.tickets] == [0, 10, 30]


# ---------------------------------------------------------------- edges


class TestEdges:
    def test_header_only_file_gives_empty_script(self, tmp_path: Path) -> None:
        script = load_csv(write_csv(tmp_path, "id,title,body\n"))
        assert script.tickets == []
        assert script.scenario == "csv-import"
        assert script.duration_min == SHIFT_MINUTES

    def test_completely_empty_file_gives_empty_script(self, tmp_path: Path) -> None:
        script = load_csv(write_csv(tmp_path, ""))
        assert script.tickets == []
        assert script.duration_min == SHIFT_MINUTES

    def test_utf8_bom_header_is_handled(self, tmp_path: Path) -> None:
        path = write_csv(tmp_path, BASIC, encoding="utf-8-sig")
        script = load_csv(path)
        assert [t.id for t in script.tickets] == ["T-1", "T-2"]

    def test_duration_covers_late_tickets(self, tmp_path: Path) -> None:
        text = (
            "id,title,body,created\n"
            "1,A,aa,2026-03-01T10:00:00\n"
            "2,B,bb,2026-03-02T10:00:00\n"  # 1440 minutes later
        )
        script = load_csv(write_csv(tmp_path, text))
        assert script.tickets[-1].created_min == 1440
        assert script.duration_min == 1440 + TICK_MINUTES

    def test_deterministic_across_loads(self, tmp_path: Path) -> None:
        path = write_csv(tmp_path, BASIC)
        assert load_csv(path) == load_csv(path)
