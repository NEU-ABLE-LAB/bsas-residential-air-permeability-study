import json
import subprocess
import sys
from datetime import date

import pytest

from itba_infiltration_calcs.data.gsheets._utils import parse_sheet_date


@pytest.mark.parametrize(
    "module",
    [
        "itba_infiltration_calcs.display.metadata",
        "itba_infiltration_calcs.data.gsheets.metadata",
        "itba_infiltration_calcs.data.gsheets",
    ],
)
def test_module_import_order(module):
    subprocess.run(
        [
            sys.executable,
            "-c",
            (
                f"import {module}; "
                "from itba_infiltration_calcs.display.metadata import "
                "display_metadata; "
                "from itba_infiltration_calcs.data.gsheets.metadata import "
                "read_metadata_dataframe"
            ),
        ],
        check=True,
    )


def test_parse_sheet_date() -> None:
    response = (
        "/*O_o*/\ngoogle.visualization.Query.setResponse("
        + json.dumps(
            {
                "status": "ok",
                "table": {
                    "cols": [{"type": "date"}],
                    "rows": [{"c": [{"v": "Date(2026,10,17)"}]}],
                },
            }
        )
        + ");"
    )

    assert parse_sheet_date(response) == date(2026, 11, 17)
