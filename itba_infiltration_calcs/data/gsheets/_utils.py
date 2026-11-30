"""Internal utilities for parsing Google Sheets responses."""

import json
import re
from datetime import date


def parse_sheet_date(response_text: str) -> date:
    """Parse a Google Visualization JSON response containing one date cell.

    Raises:
        ValueError: If the response is malformed, unsuccessful, or does not
            contain exactly one valid date or datetime cell.
    """
    prefix = "/*O_o*/\ngoogle.visualization.Query.setResponse("
    payload = response_text.strip()
    if not payload.startswith(prefix) or not payload.endswith(");"):
        raise ValueError("Unexpected Google Sheets date response")

    result = json.loads(payload[len(prefix) : -2])
    if result.get("status") != "ok":
        raise ValueError(
            f"Google Sheets date query failed: {result.get('errors')}"
        )

    table = result.get("table", {})
    columns = table.get("cols", [])
    rows = table.get("rows", [])
    if (
        len(columns) != 1
        or columns[0].get("type") not in ("date", "datetime")
        or len(rows) != 1
    ):
        raise ValueError("Date must be a non-empty Google Sheets date cell")

    cells = rows[0].get("c", [])
    value = (cells[0] or {}).get("v") if len(cells) == 1 else None
    match = (
        re.fullmatch(
            r"Date\((\d+),(\d+),(\d+)(?:,\d+,\d+,\d+(?:,\d+)?)?\)",
            value,
        )
        if isinstance(value, str)
        else None
    )
    if not match:
        raise ValueError(f"Invalid underlying Google Sheets date: {value!r}")

    year, month, day = map(int, match.groups())
    return date(year, month + 1, day)
