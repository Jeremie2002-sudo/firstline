"""CSV import: turn an exported ticket dump into a truth-less ``ShiftScript``.

Header matching is flexible and case-insensitive. Imported tickets carry no
``TicketTruth`` (there is nothing to score against) and the script's scenario is
always ``"csv-import"``.
"""
from __future__ import annotations

import csv
import logging
import re
from datetime import datetime, timezone

from .models import SHIFT_MINUTES, TICK_MINUTES, Channel, Priority, ShiftScript, Ticket

logger = logging.getLogger("firstline.csvio")

_ID_HEADERS = ("id", "ticket_id")
_TITLE_HEADERS = ("title", "subject", "summary")
_BODY_HEADERS = ("body", "description", "details")
_SERVICE_HEADERS = ("service", "component")
_SEVERITY_HEADERS = ("severity",)
_PRIORITY_HEADERS = ("priority",)
_CREATED_HEADERS = ("created", "created_at", "timestamp")
_CHANNEL_HEADERS = ("channel", "source")

_SEV_RE = re.compile(r"sev\s*-?\s*([1-4])")
_DIGIT_RE = re.compile(r"\b([1-4])\b")


def _pick(row: dict[str, str], headers: tuple[str, ...]) -> str:
    """First non-empty value among the candidate (normalized) headers."""
    for header in headers:
        value = row.get(header, "")
        if value:
            return value
    return ""


def _parse_timestamp(text: str) -> float | None:
    """Parse an ISO-8601 datetime or a numeric epoch-seconds value.

    Returns epoch seconds (naive datetimes are treated as UTC so the result is
    platform-independent), or None if the value is missing/unparseable.
    """
    text = text.strip()
    if not text:
        return None
    try:
        return float(text)
    except ValueError:
        pass
    iso = text[:-1] + "+00:00" if text.endswith(("Z", "z")) else text
    try:
        parsed = datetime.fromisoformat(iso)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.timestamp()


def _normalize_severity(raw: str, from_priority: bool) -> str:
    """Coerce a severity/priority cell to 'sev1'..'sev4'; default 'sev3'.

    A priority-flavoured value maps via Priority rank + 1 (P0 -> sev1); a bare
    digit in a severity column is taken literally (1 -> sev1).
    """
    text = raw.strip().lower()
    if not text:
        return "sev3"
    match = _SEV_RE.search(text)
    if match:
        return f"sev{match.group(1)}"
    if from_priority:
        priority = Priority.parse(text)
        if priority is not None:
            return f"sev{priority.rank + 1}"
    else:
        match = _DIGIT_RE.search(text)
        if match:
            return f"sev{match.group(1)}"
        priority = Priority.parse(text)
        if priority is not None:
            return f"sev{priority.rank + 1}"
    return "sev3"


def _parse_channel(raw: str) -> Channel:
    """Map an optional channel/source cell to a Channel; default CUSTOMER."""
    if raw:
        try:
            return Channel(raw.strip().lower())
        except ValueError:
            pass
    return Channel.CUSTOMER


def _normalize_row(raw_row: dict) -> dict[str, str]:
    """Lower-case the headers and stringify/strip the values of one CSV row."""
    row: dict[str, str] = {}
    for key, value in raw_row.items():
        if key is None:  # extra unnamed columns from over-long rows
            continue
        norm_key = str(key).strip().lower()
        if not norm_key:
            continue
        row[norm_key] = "" if value is None else str(value).strip()
    return row


def load_csv(path: str) -> ShiftScript:
    """Load a ticket CSV into a ``ShiftScript`` with ``scenario="csv-import"``.

    Recognized headers (case-insensitive): id/ticket_id, title/subject/summary,
    body/description/details, service/component (default "unknown"),
    severity/priority (default "sev3"), created/created_at/timestamp (ISO or
    epoch seconds; mapped to minutes from the earliest timestamp; missing ->
    arrival order * 5), optional channel/source. Rows that are empty or lack
    both a title and a body are skipped (a warning logs the count). Tickets
    carry no truth and are sorted by ``created_min``.
    """
    kept: list[dict[str, str]] = []
    skipped = 0
    total = 0
    with open(path, newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        for raw_row in reader:
            total += 1
            row = _normalize_row(raw_row)
            title = _pick(row, _TITLE_HEADERS)
            body = _pick(row, _BODY_HEADERS)
            if not any(row.values()) or (not title and not body):
                skipped += 1
                continue
            kept.append(row)

    if skipped:
        logger.warning(
            "load_csv: skipped %d of %d row(s) (empty or missing title/body)", skipped, total
        )

    stamps = [_parse_timestamp(_pick(row, _CREATED_HEADERS)) for row in kept]
    known = [stamp for stamp in stamps if stamp is not None]
    earliest = min(known) if known else 0.0

    tickets: list[Ticket] = []
    seen_ids: set[str] = set()
    renamed = 0
    for index, (row, stamp) in enumerate(zip(kept, stamps, strict=True)):
        created_min = index * 5 if stamp is None else int((stamp - earliest) // 60)
        title = _pick(row, _TITLE_HEADERS)
        body = _pick(row, _BODY_HEADERS)
        severity_raw = _pick(row, _SEVERITY_HEADERS)
        if severity_raw:
            severity = _normalize_severity(severity_raw, from_priority=False)
        else:
            severity = _normalize_severity(_pick(row, _PRIORITY_HEADERS), from_priority=True)
        ticket_id = _pick(row, _ID_HEADERS) or f"CSV-{index + 1:04d}"
        if ticket_id in seen_ids:
            # The engine keys its queue by id; a duplicate would silently
            # overwrite the earlier row. Keep both, disambiguated.
            renamed += 1
            suffix = 2
            while f"{ticket_id}-{suffix}" in seen_ids:
                suffix += 1
            ticket_id = f"{ticket_id}-{suffix}"
        seen_ids.add(ticket_id)
        tickets.append(
            Ticket(
                id=ticket_id,
                created_min=created_min,
                title=title or body,
                body=body or title,
                service=_pick(row, _SERVICE_HEADERS) or "unknown",
                channel=_parse_channel(_pick(row, _CHANNEL_HEADERS)),
                reported_severity=severity,
                truth=None,
            )
        )

    if renamed:
        logger.warning("load_csv: renamed %d duplicate ticket id(s)", renamed)

    tickets.sort(key=lambda ticket: ticket.created_min)  # stable: file order breaks ties
    max_created = max((ticket.created_min for ticket in tickets), default=0)
    duration_min = max(SHIFT_MINUTES, max_created + TICK_MINUTES)
    return ShiftScript(
        scenario="csv-import", seed=0, duration_min=duration_min, tickets=tickets
    )
